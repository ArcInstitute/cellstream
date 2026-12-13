"""The Rust cell encoder runs a multi-chunk pipeline: workers encode chunks, one writer appends
them in row order. These tests drive it with enough rows to span many chunks, compare the output
across thread counts byte for byte, and compare it with the pure-Python encoder, which shares no
code with it (see _assert_matches_python_encoder).
"""

from __future__ import annotations

import functools
import hashlib
import struct

import numpy as np
import pytest
import scipy.sparse as sp
import zstandard

from cellstream.cell._rust_dispatch import encode_cells, encode_cells_block, rust_available
from cellstream.cell.codec import codec_for

# _rust_dispatch.encode_cells* do not check CELLSTREAM_DISABLE_RUST, so gate the file here.
pytestmark = pytest.mark.skipif(not rust_available(), reason="needs the Rust extension")

CODECS = pytest.mark.parametrize(
    ("codec", "value_dtype"), [("pfordelta", "uint32"), ("zstd", "uint32")]
)

N_VARS = 50_000
WIDE = 40_000  # wider than the chunk value cap at 8 threads for the inputs below
BIG_VALUE = 4_000_000_000


def _csr(rng, widths, dtype=np.uint32):
    """CSR in output order: row r holds widths[r] sorted unique columns with integral values."""
    indptr = np.concatenate([[0], np.cumsum(widths)]).astype(np.int64)
    indices = np.empty(indptr[-1], dtype=np.int32)
    for r, w in enumerate(widths):
        if w:
            indices[indptr[r] : indptr[r + 1]] = np.sort(rng.choice(N_VARS, w, replace=False))
    data = rng.integers(1, 1000, size=indices.size).astype(dtype)
    return sp.csr_matrix((data, indices, indptr), shape=(len(widths), N_VARS))


def _oracle(src, perm, codec, value_dtype):
    """Pure-Python encode of src rows taken in `perm` order: (payload bytes, offsets)."""
    enc = codec_for(codec, "uint32", value_dtype).new_encoder()
    payload, offsets = bytearray(), [0]
    for i in perm:
        s, e = src.indptr[i], src.indptr[i + 1]
        frame = enc.encode(src.indices[s:e], src.data[s:e])
        payload += frame
        offsets.append(offsets[-1] + len(frame))
    return bytes(payload), np.asarray(offsets, dtype=np.int64)


def _assert_matches_python_encoder(payload, offsets, src, perm, codec, value_dtype):
    """Check a Rust payload of src rows taken in `perm` order against the pure-Python encoder.

    pfordelta: byte for byte, offsets included. zstd: the offsets cut the payload into one
    non-empty frame per row, and every frame decodes to its source row. Rust's `zstd` crate and
    Python's `zstandard` wrap different libzstd builds, so identical compressed bytes hold for
    the current versions only and are not a contract (test_zstd_rust_encode_kernel.py treats
    them as non-gating); decode identity is. The decoder returns an empty row without reading
    its frame, so each distinct empty-row frame is also checked directly: both of its zstd
    blobs must be one complete zstd frame that decompresses to nothing.
    """
    if codec == "pfordelta":
        expected_payload, expected_offsets = _oracle(src, perm, codec, value_dtype)
        assert payload == expected_payload
        np.testing.assert_array_equal(offsets, expected_offsets)
        return
    out = src[np.asarray(perm, dtype=np.int64)]
    offsets = np.asarray(offsets, dtype=np.int64)
    assert offsets.size == out.shape[0] + 1
    assert offsets[0] == 0 and offsets[-1] == len(payload)
    assert (np.diff(offsets) > 0).all(), "the offsets must cut one non-empty frame per row"
    dec = codec_for(codec, "uint32", value_dtype).new_decoder(N_VARS)
    got_indices, got_values, empty_frames = [], [], set()
    for r in range(out.shape[0]):
        frame = payload[offsets[r] : offsets[r + 1]]
        nnz = out.indptr[r + 1] - out.indptr[r]
        indices, values = dec.decode(frame, nnz)
        got_indices.append(indices)
        got_values.append(values)
        if nnz == 0:
            empty_frames.add(frame)
    np.testing.assert_array_equal(np.concatenate(got_indices), out.indices)
    np.testing.assert_array_equal(np.concatenate(got_values), out.data)
    for frame in empty_frames:
        (idx_len,) = struct.unpack_from("<I", frame, 0)
        for blob in (frame[4 : 4 + idx_len], frame[4 + idx_len :]):
            d = zstandard.ZstdDecompressor().decompressobj()
            assert d.decompress(blob) == b"" and d.eof and not d.unused_data, frame


@functools.cache
def _many_chunks():
    """12000 narrow rows, a run of empty rows longer than one chunk, one row wider than a
    chunk's value cap, then 3000 narrow rows; `src` holds those rows in a shuffled order and
    `perm` restores them: output row r is src row perm[r]. The input must span more than
    `2 * n_threads` chunks so that ring slots are reused."""
    rng = np.random.default_rng(1)
    widths = [20] * 12_000 + [0] * 70_000 + [WIDE] + [20] * 3_000
    out = _csr(rng, widths)
    out.data[5_000 * 20] = BIG_VALUE
    perm = rng.permutation(len(widths)).astype(np.int64)
    src = out[np.argsort(perm)]
    return out, src, perm


@CODECS
def test_multithread_encode_is_byte_identical_and_creates_no_sibling_files(
    tmp_path, codec, value_dtype
):
    out, src, perm = _many_chunks()
    kw = {"codec": codec, "value_dtype_on_disk": value_dtype, "check_duplicates": True}

    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    ref = encode_cells(
        src.data, src.indices, src.indptr, perm, ref_dir / "x_payload", n_threads=1, **kw
    )

    # A directory at worker 0's former scratch path makes creating that file fail; the listing at
    # the end catches any other leftover file.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "x_payload.part0").mkdir()
    got = encode_cells(
        src.data, src.indices, src.indptr, perm, run_dir / "x_payload", n_threads=8, **kw
    )

    payload = (run_dir / "x_payload").read_bytes()
    assert payload == (ref_dir / "x_payload").read_bytes()
    np.testing.assert_array_equal(got[0], ref[0])
    _assert_matches_python_encoder(payload, got[0], src, perm, codec, value_dtype)
    assert got[0][-1] == len(payload)
    expected_indptr = np.concatenate([[0], np.cumsum(np.diff(out.indptr))])
    np.testing.assert_array_equal(got[1], expected_indptr)
    np.testing.assert_array_equal(got[1], ref[1])
    assert got[2] == ref[2] == out.nnz
    assert got[3] == ref[3] == BIG_VALUE
    assert got[4] == ref[4] == hashlib.sha256(payload).hexdigest()
    assert sorted(p.name for p in run_dir.iterdir()) == ["x_payload", "x_payload.part0"]
    assert list((run_dir / "x_payload.part0").iterdir()) == []


@CODECS
@pytest.mark.parametrize("n_obs", [1, 5])
def test_more_threads_than_rows_encodes_every_row(tmp_path, codec, value_dtype, n_obs):
    src = _csr(np.random.default_rng(2), [3] * n_obs)
    perm = np.arange(n_obs - 1, -1, -1, dtype=np.int64)
    got = encode_cells(
        src.data,
        src.indices,
        src.indptr,
        perm,
        tmp_path / "x_payload",
        n_threads=16,
        codec=codec,
        value_dtype_on_disk=value_dtype,
    )
    _assert_matches_python_encoder(
        (tmp_path / "x_payload").read_bytes(), got[0], src, perm, codec, value_dtype
    )
    assert got[2] == src.nnz
    assert got[3] == src.data.max()


@CODECS
def test_encode_cells_block_appends_the_same_frames_at_any_thread_count(
    tmp_path, codec, value_dtype
):
    _, src, _ = _many_chunks()
    block = src[:15_000]
    prefix = bytes(range(256)) * 40

    results, payloads = {}, {}
    for n_threads in (1, 8):
        path = tmp_path / f"payload{n_threads}"
        path.write_bytes(prefix)
        results[n_threads] = encode_cells_block(
            block.data,
            block.indices,
            block.indptr,
            path,
            n_threads=n_threads,
            codec=codec,
            value_dtype_on_disk=value_dtype,
        )
        written = path.read_bytes()
        assert written[: len(prefix)] == prefix
        payloads[n_threads] = written[len(prefix) :]
        assert results[n_threads][0].sum() == path.stat().st_size - len(prefix)

    assert payloads[8] == payloads[1]
    np.testing.assert_array_equal(results[8][0], results[1][0])
    offsets = np.concatenate([[0], np.cumsum(results[1][0])])
    _assert_matches_python_encoder(
        payloads[1], offsets, block, range(block.shape[0]), codec, value_dtype
    )
    assert results[8][1:] == results[1][1:] == (block.nnz, block.data.max())


@functools.cache
def _rejecting_rows(wide_row):
    """Output-order float rows with two errors. Row `wide_row` is wider than a chunk's value cap
    at 8 threads, so it ends its chunk, and its last two columns are equal (a duplicate index).
    The next row, the first of the next chunk, holds a fractional value. Encoding the first
    error costs a whole chunk of rows, the second none, so a pipeline that reports the first
    error to finish reports the wrong one."""
    rng = np.random.default_rng(3)
    widths = [20] * 25_000
    widths[wide_row] = WIDE
    m = _csr(rng, widths, dtype=np.float64)
    last = m.indptr[wide_row + 1] - 1
    m.indices[last] = m.indices[last - 1]
    m.data[m.indptr[wide_row + 1]] = 1.5
    return m


REJECTED = pytest.mark.parametrize(
    ("n_threads", "wide_row"), [(1, 300), (8, 300), (1, 22_000), (8, 22_000)]
)


@REJECTED
def test_rejected_encode_cells_block_leaves_payload_unchanged(tmp_path, n_threads, wide_row):
    m = _rejecting_rows(wide_row)
    path = tmp_path / "x_payload"
    prefix = bytes(range(256)) * 40
    path.write_bytes(prefix)
    with pytest.raises(ValueError, match="duplicate column index"):
        encode_cells_block(
            m.data, m.indices, m.indptr, path, n_threads=n_threads, check_duplicates=True
        )
    assert path.read_bytes() == prefix
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x_payload"]


@REJECTED
def test_rejected_encode_cells_leaves_an_empty_payload(tmp_path, n_threads, wide_row):
    m = _rejecting_rows(wide_row)
    perm = np.arange(m.shape[0], dtype=np.int64)
    path = tmp_path / "x_payload"
    with pytest.raises(ValueError, match="duplicate column index"):
        encode_cells(
            m.data, m.indices, m.indptr, perm, path, n_threads=n_threads, check_duplicates=True
        )
    assert path.stat().st_size == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x_payload"]
