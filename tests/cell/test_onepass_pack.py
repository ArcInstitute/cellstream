"""concat_cell_archives and CellArchiveWriter.finalize write the packed file in one pass, and
CellArchiveWriter writes its payload in place in the packed temp file unless tmp_dir is
elsewhere."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import cellstream.cell._rust_dispatch as rd
import cellstream.cell.archive_writer as aw
import cellstream.cell.writer as cw
from cellstream.cell import CellArchiveWriter, concat_cell_archives
from cellstream.cell import format as fmt
from cellstream.manifest import EDIT_TOKEN
from cellstream.packed.reader import PackedArchive

from ._origin_tail import staging_tail
from .conftest import make_cell_adata
from .test_zstd_writer import _float_adata

_GROUPED = {"group_by": "target_gene", "reference": ["t00"]}


def _push(adata, out, *, n_blocks=2, tmp_dir=None, finalize_kw=None, **writer_kw):
    """Write ``adata`` with CellArchiveWriter in ``n_blocks`` add_block calls; return finalize's
    result."""
    writer_kw.setdefault("codec", "pfordelta")
    writer_kw.setdefault("value_dtype", "uint16")
    w = CellArchiveWriter(out, n_vars=adata.n_vars, tmp_dir=tmp_dir, **writer_kw)
    with w:
        n = adata.n_obs
        bounds = [(k * n) // n_blocks for k in range(n_blocks + 1)] if n_blocks else []
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
            w.add_block(sp.csr_matrix(adata.X[lo:hi]))
        return w.finalize(obs=adata.obs, var=adata.var, **(finalize_kw or {}))


def _presorted(adata):
    """``adata`` with its rows in ``_GROUPED`` storage order, so a grouped finalize keeps them."""
    row_nnz = np.diff(sp.csr_matrix(adata.X).indptr)
    perm, _ = cw._resolve_storage_order(adata.obs, row_nnz, "target_gene", ["t00"], None, None)
    return adata[perm].copy()


def _parts(adata, dst_dir, n_parts=3, **push_kw):
    """Split ``adata`` into ``n_parts`` contiguous row ranges, each pushed as its own archive."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = adata.n_obs
    bounds = [(k * n) // n_parts for k in range(n_parts + 1)]
    paths = []
    for k in range(n_parts):
        p = dst_dir / f"part{k}.shad"
        _push(adata[bounds[k] : bounds[k + 1]].copy(), p, **push_kw)
        paths.append(p)
    return paths


def _leftovers(out, scratch=None):
    """Anything a failed write could strand: the output, its packed tmp files, staging dirs beside
    ``out`` or in ``scratch``."""
    found = [p.name for p in out.parent.glob(out.name + ".*.tmp")]
    found += [out.name] if out.exists() else []
    for d in {out.parent, scratch or out.parent}:
        for pattern in ("cellstream_cellcat_*", "cellstream_cellw_*"):
            found += [p.name for p in d.glob(pattern)]
    return sorted(found)


@pytest.mark.parametrize(
    "exc", [RuntimeError("boom"), KeyboardInterrupt()], ids=["error", "interrupt"]
)
@pytest.mark.parametrize(
    "entry,staging",
    [
        ("concat", False),
        ("grouped", False),
        ("identity", False),
        ("grouped", True),
        ("identity", True),
    ],
    ids=["concat", "finalize_grouped", "finalize_identity", "staging_grouped", "staging_identity"],
)
def test_failure_during_payload_copy_leaves_no_output(tmp_path, monkeypatch, entry, staging, exc):
    """A pack that fails after writing payload bytes removes the packed tmp file and the staging
    directory, publishes nothing, and releases the archive lock. A copying pack fails mid-copy; an
    in-place identity finalize, which copies nothing, fails after x_offsets and x_indptr are
    appended to its temp file. KeyboardInterrupt is included: an interrupt mid-pack is the case
    that would strand an output-sized file."""
    a = make_cell_adata()
    parts = _parts(a, tmp_path / "parts") if entry == "concat" else None
    out = tmp_path / "out" / "o.shad"
    out.parent.mkdir()
    scratch = tmp_path / "scratch" if staging else None

    def write():
        if entry == "concat":
            return concat_cell_archives(parts, out, overwrite=True)
        grouping = _GROUPED if entry == "grouped" else {}
        return _push(a, out, overwrite=True, tmp_dir=scratch, finalize_kw=grouping)

    def copy_boom(fh, sources, in_offsets, perm, *, compute_sha256):
        fh.write(b"partial payload")
        raise exc

    def manifest_boom(*args, **kwargs):
        raise exc

    with monkeypatch.context() as m:
        if entry == "identity" and not staging:
            m.setattr(cw, "dump_manifest", manifest_boom)
        else:
            m.setattr(rd, "copy_frames", copy_boom)
        with pytest.raises(type(exc)):
            write()
    assert _leftovers(out, scratch) == []
    write()  # the lock was released: a second write to the same path goes through
    assert out.exists()


@pytest.mark.parametrize("entry", ["concat", "finalize"])
def test_payload_copy_writes_beside_the_output_never_into_tmp_dir(tmp_path, monkeypatch, entry):
    """With a ``tmp_dir`` in another directory, the payload copy writes straight into the packed
    tmp file beside ``out``: at copy time ``tmp_dir`` holds no ``x_payload`` file (the staging
    write's ``x_payload_staging``, which add_block filled, is expected). Grouped, so frames are
    reordered."""
    a = make_cell_adata()
    out = tmp_path / "out" / "o.shad"
    scratch = tmp_path / "scratch"
    seen = {}
    real = rd.copy_frames

    def spy(fh, sources, in_offsets, perm, *, compute_sha256):
        seen["staged"] = sorted(p.name for d in scratch.iterdir() for p in d.iterdir())
        seen["written_in"] = Path(fh.name).parent
        return real(fh, sources, in_offsets, perm, compute_sha256=compute_sha256)

    if entry == "concat":
        parts = _parts(a, tmp_path / "parts")
        monkeypatch.setattr(rd, "copy_frames", spy)
        concat_cell_archives(parts, out, tmp_dir=scratch, **_GROUPED)
        assert not [n for n in seen["staged"] if n.startswith("x_payload")]
    else:
        monkeypatch.setattr(rd, "copy_frames", spy)
        _push(a, out, tmp_dir=scratch, finalize_kw=_GROUPED)
        assert "x_payload" not in seen["staged"]
        assert "x_payload_staging" in seen["staged"]
    assert seen["written_in"] == out.parent


@pytest.mark.parametrize(
    "where,grouping",
    [
        ("default", "none"),
        ("parent_relative", "presorted"),
        ("default", "grouped"),
        ("other", "none"),
    ],
)
def test_payload_location_follows_tmp_dir(tmp_path, monkeypatch, where, grouping):
    """``tmp_dir`` None or the output's own directory (here also as a relative path) writes the
    frames in place: after add_block the packed temp file beside ``out`` ends where the published
    ``x_payload`` ends, and ``tmp_dir`` holds no payload. An identity finalize, grouped or not,
    publishes that very file; a reordering one publishes a fresh file and removes the first. Any
    other ``tmp_dir`` stages the frames there and creates no temp file beside ``out``."""
    a = _presorted(make_cell_adata()) if grouping == "presorted" else make_cell_adata()
    out = tmp_path / "out" / "o.shad"
    out.parent.mkdir()
    scratch = tmp_path / "scratch"
    tmp_dir = {"default": None, "parent_relative": ".", "other": scratch}[where]
    if where == "parent_relative":
        monkeypatch.chdir(out.parent)
    w = CellArchiveWriter(
        out,
        n_vars=a.n_vars,
        codec="pfordelta",
        value_dtype="uint16",
        encode_block_rows=1,
        tmp_dir=tmp_dir,
    )
    with w:
        w.add_block(sp.csr_matrix(a.X[:100]))
        w.add_block(sp.csr_matrix(a.X[100:]))
        temps = list(out.parent.glob(out.name + ".*.tmp"))
        if where == "other":
            assert temps == []
            [staged] = scratch.iterdir()
            assert [p.name for p in staged.iterdir()] == ["x_payload_staging"]
        else:
            [temp] = temps
            [meta] = out.parent.glob("cellstream_cellw_*")
            assert list(meta.iterdir()) == []
            payload_end, ino = temp.stat().st_size, temp.stat().st_ino
        w.finalize(obs=a.obs, var=a.var, **(_GROUPED if grouping != "none" else {}))
    assert sorted(p.name for p in out.parent.iterdir()) == [out.name]
    if where != "other":
        x = next(m for m in PackedArchive(out).footer["members"] if m["name"] == "x_payload")
        assert payload_end == x["offset"] + x["length"]
        assert (out.stat().st_ino == ino) == (grouping != "grouped")


_TINY_LIMITS = {
    "_COPY_PIECE_BYTES": 7,
    "_COPY_PLAN_FRAMES": 3,
    "_COPY_BATCH_BYTES": 64,
    "_COPY_BATCH_RUNS": 2,
    "_COPY_READ_THREADS": 3,
}


def _kind(kind):
    """(AnnData with target_gene and n_umi obs columns, CellArchiveWriter codec kwargs)."""
    if kind == "int_pfordelta":
        return make_cell_adata(), {"codec": "pfordelta", "value_dtype": "uint16"}
    a = _float_adata(np.float32)
    n = a.n_obs
    a.obs["target_gene"] = [f"t{(i * 7) % 5:02d}" for i in range(n)]
    a.obs["n_umi"] = np.random.default_rng(11).integers(1, 1000, size=n)
    return a, {"codec": "zstd", "value_dtype": "float32", "data_dtype": "float32"}


def _assert_members_match(reference, new):
    """Same footer (members, offsets, lengths, order, shard_region_end); same bytes everywhere
    outside manifest.json; manifests equal apart from created_at and the edit token, which every
    write draws anew (#354) -- at a fixed length, so the footers still agree."""
    footer = PackedArchive(new).footer
    assert PackedArchive(reference).footer == footer
    m = next(e for e in footer["members"] if e["name"] == "manifest.json")
    lo, hi = m["offset"], m["offset"] + m["length"]
    ref_bytes, new_bytes = reference.read_bytes(), new.read_bytes()
    assert ref_bytes[:lo] == new_bytes[:lo]
    assert ref_bytes[hi:] == new_bytes[hi:]
    ref_man, new_man = json.loads(ref_bytes[lo:hi]), json.loads(new_bytes[lo:hi])
    for key in ("created_at", EDIT_TOKEN):
        ref_man.pop(key)
        new_man.pop(key)
    assert ref_man == new_man


def _writer(tmp_path, entry, kind, grouping, *, staging, payload_checksum, member_sha256):
    """(A function out_path -> return value of the entry point, for one case; its tmp_dir or
    None.) A payload_checksum finalize pushes four blocks that flush one by one, so an in-place
    digest spans several read-backs."""
    adata, codec_kw = _kind(kind)
    if entry == "concat":
        part_kw = {"finalize_kw": _GROUPED} if grouping == "inherited" else {}
        parts = _parts(adata, tmp_path / "parts", **codec_kw, **part_kw)
        concat_kw = {**_GROUPED, "sort_within_group": "n_umi"} if grouping == "regrouped" else {}

        def write(out):
            return concat_cell_archives(
                parts,
                out,
                payload_checksum=payload_checksum,
                member_sha256=member_sha256,
                **concat_kw,
            )

        return write, None
    finalize_kw = {**(_GROUPED if grouping in ("grouped", "presorted") else {})}
    finalize_kw["member_sha256"] = member_sha256
    push_kw = {"n_blocks": 4, "encode_block_rows": 1} if payload_checksum else {}
    if grouping == "presorted":
        adata = _presorted(adata)
    elif grouping == "empty":
        adata, push_kw = adata[:0].copy(), {"n_blocks": 0}
    scratch = tmp_path / "scratch" if staging else None

    def write(out):
        return _push(
            adata,
            out,
            tmp_dir=scratch,
            payload_checksum=payload_checksum,
            finalize_kw=finalize_kw,
            **push_kw,
            **codec_kw,
        )

    return write, scratch


# Concat: "regrouped" concatenates ungrouped parts under a new grouping sorted by n_umi, about one
# run per frame. Finalize: "none" and "presorted" (grouped, rows already in storage order) keep the
# input order, so in place nothing is copied; "grouped" reorders; "empty" adds no row. Every
# payload_checksum x member_sha256 pair appears for each entry point and finalize storage order.
# "staging" passes a tmp_dir in another directory. "tiny" shrinks the copy limits so reads split
# frames and runs, batches split runs and hold at most two new runs, and the Rust engine reads each
# batch with three threads.
_MATCH_CASES = [
    # entry, kind, grouping, limits, staging, payload_checksum, member_sha256
    ("concat", "int_pfordelta", "none", "default", False, False, False),
    ("concat", "int_pfordelta", "inherited", "default", False, True, False),
    ("concat", "int_pfordelta", "regrouped", "default", False, False, True),
    ("concat", "int_pfordelta", "regrouped", "tiny", False, False, False),
    ("concat", "float_zstd", "none", "default", False, True, True),
    ("concat", "float_zstd", "inherited", "default", False, False, True),
    ("concat", "float_zstd", "regrouped", "default", False, True, False),
    ("concat", "float_zstd", "regrouped", "tiny", False, True, True),
    ("finalize", "int_pfordelta", "none", "default", False, False, False),
    ("finalize", "float_zstd", "none", "default", False, False, True),
    ("finalize", "int_pfordelta", "none", "default", False, True, False),
    ("finalize", "float_zstd", "none", "default", False, True, True),
    ("finalize", "float_zstd", "grouped", "default", False, False, False),
    ("finalize", "int_pfordelta", "grouped", "default", False, False, True),
    ("finalize", "float_zstd", "grouped", "default", False, True, False),
    ("finalize", "int_pfordelta", "grouped", "default", False, True, True),
    ("finalize", "int_pfordelta", "presorted", "default", False, False, False),
    ("finalize", "float_zstd", "presorted", "default", False, False, True),
    ("finalize", "float_zstd", "presorted", "default", False, True, False),
    ("finalize", "int_pfordelta", "presorted", "default", False, True, True),
    ("finalize", "float_zstd", "none", "tiny", False, True, False),
    ("finalize", "int_pfordelta", "none", "tiny", False, False, True),
    ("finalize", "int_pfordelta", "empty", "default", False, True, False),
    ("finalize", "int_pfordelta", "none", "default", True, False, True),
    ("finalize", "float_zstd", "grouped", "default", True, True, True),
    ("finalize", "float_zstd", "none", "default", True, True, False),
]


def _case_id(case):
    entry, kind, grouping, limits, staging, payload_checksum, member_sha256 = case
    mode = ("staging" if staging else "inplace") if entry == "finalize" else None
    flags = f"cs{int(payload_checksum)}ms{int(member_sha256)}"
    return "-".join(v for v in (entry, kind, grouping, limits, mode, flags) if v)


@pytest.mark.parametrize(
    "entry,kind,grouping,limits,staging,payload_checksum,member_sha256",
    _MATCH_CASES,
    ids=[_case_id(c) for c in _MATCH_CASES],
)
def test_members_match_the_staging_tail(
    tmp_path, monkeypatch, entry, kind, grouping, limits, staging, payload_checksum, member_sha256
):
    """The one-pass tail writes the same packed members as the staging-file tail
    (``_origin_tail.staging_tail``) for the same inputs; manifest.json differs only in created_at
    and the edit token.
    The write leaves only the archive in its directory and nothing in ``tmp_dir``, and each
    ``member_sha256`` digest is the sha256 of that member's stored bytes, in footer order.

    The reference reads the frames the writer encoded, so this does not check the frames; the
    write_cell_archive byte-identity tests do. Runs once per engine, so it covers the Rust kernels
    and their Python twins."""
    if limits == "tiny":
        for name, value in _TINY_LIMITS.items():
            monkeypatch.setattr(cw, name, value)
    write, scratch = _writer(
        tmp_path,
        entry,
        kind,
        grouping,
        staging=staging,
        payload_checksum=payload_checksum,
        member_sha256=member_sha256,
    )
    reference, new = tmp_path / "reference.shad", tmp_path / "new" / "new.shad"
    new.parent.mkdir()
    with monkeypatch.context() as m:
        m.setattr(aw, "_pack_cell_from_sources", staging_tail)
        write(reference)
    digests = write(new)
    _assert_members_match(reference, new)
    assert sorted(p.name for p in new.parent.iterdir()) == [new.name]
    if scratch is not None:
        assert list(scratch.iterdir()) == []
    if member_sha256:
        pa = PackedArchive(new)
        assert list(digests.items()) == [
            (m["name"], hashlib.sha256(pa.member_bytes(m["name"])).hexdigest())
            for m in pa.footer["members"]
        ]
    else:
        assert digests is None


def _set_engine(monkeypatch, disable_rust):
    if disable_rust:
        monkeypatch.setenv("CELLSTREAM_DISABLE_RUST", "1")
    else:
        monkeypatch.delenv("CELLSTREAM_DISABLE_RUST", raising=False)


@pytest.mark.skipif(not rd._HAVE, reason="needs the Rust extension to compare engines")
@pytest.mark.parametrize("member_sha256", [False, True])
def test_part_truncated_during_copy_fails_alike_on_both_engines(
    tmp_path, monkeypatch, member_sha256
):
    """A part that shrinks after concat opened and checked it fails the copy with the same
    ValueError on both engines, naming the part, and leaves no output. Under tiny limits the Rust
    engine reads with three threads; which thread reads the first failing piece varies by run."""
    for name, value in _TINY_LIMITS.items():
        monkeypatch.setattr(cw, name, value)
    adata, codec_kw = _kind("int_pfordelta")
    parts = _parts(adata, tmp_path / "parts", **codec_kw)
    pristine = tmp_path / "pristine"
    shutil.copytree(tmp_path / "parts", pristine)
    out = tmp_path / "out" / "o.shad"
    out.parent.mkdir()
    real = rd.copy_frames

    def truncate_then_copy(fh, sources, in_offsets, perm, *, compute_sha256):
        s = sources[1]
        os.truncate(s.path, s.base + s.length // 2)
        return real(fh, sources, in_offsets, perm, compute_sha256=compute_sha256)

    monkeypatch.setattr(rd, "copy_frames", truncate_then_copy)
    messages = []
    for disable_rust in (False, True):
        _set_engine(monkeypatch, disable_rust)
        for p in parts:
            shutil.copyfile(pristine / p.name, p)
        with pytest.raises(ValueError) as exc:
            concat_cell_archives(
                parts, out, member_sha256=member_sha256, sort_within_group="n_umi", **_GROUPED
            )
        messages.append(str(exc.value))
        assert _leftovers(out) == []
    assert messages[0] == messages[1]
    assert f"({parts[1]})" in messages[0]


def _one_part_payload(tmp_path, monkeypatch):
    """Under tiny limits: (PackedArchive, payload path, base, length, in_offsets, random perm) of a
    one-part archive."""
    for name, value in _TINY_LIMITS.items():
        monkeypatch.setattr(cw, name, value)
    adata, codec_kw = _kind("int_pfordelta")
    (part,) = _parts(adata, tmp_path / "parts", n_parts=1, **codec_kw)
    pa = PackedArchive(part)
    path, base, length = pa.member_location(fmt.PAYLOAD)
    in_offsets = np.frombuffer(pa.member_bytes(fmt.OFFSETS), dtype=np.int64)
    perm = np.random.default_rng(0).permutation(in_offsets.size - 1)
    return pa, path, base, length, in_offsets, perm


@pytest.mark.skipif(not rd._HAVE, reason="needs the Rust extension to compare engines")
@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full")
@pytest.mark.parametrize("compute_sha256", [False, True])
def test_copy_into_a_full_disk_raises_enospc_on_both_engines(tmp_path, monkeypatch, compute_sha256):
    """A disk-full error while writing the payload raises the same OSError with errno ENOSPC on
    both engines."""
    _, path, base, length, in_offsets, perm = _one_part_payload(tmp_path, monkeypatch)
    messages = []
    with open(path, "rb") as src:
        sources = [cw._PayloadSource(path, src.fileno(), base, length)]
        for disable_rust in (False, True):
            _set_engine(monkeypatch, disable_rust)
            with open("/dev/full", "wb", buffering=0) as out, pytest.raises(OSError) as exc:
                rd.copy_frames(out, sources, in_offsets, perm, compute_sha256=compute_sha256)
            assert exc.value.errno == errno.ENOSPC
            messages.append(str(exc.value))
    assert messages[0] == messages[1]
