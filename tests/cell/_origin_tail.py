"""The staging-file tail for CellArchiveWriter.finalize and concat_cell_archives, kept as a
byte-compatibility reference for the one-pass tail (``writer._pack_cell_from_sources``).

It shares no container code with the product: the payload goes through a staging file and
``reorder_frames`` (or a rename), every member is a file in ``tmpd``, and the packing step below is
a private copy of the directory packer, trimmed to the cell layout.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np

from cellstream import header
from cellstream.cell import format as fmt
from cellstream.cell._rust_dispatch import reorder_frames
from cellstream.cell.writer import (
    _build_cell_manifest,
    _file_size,
    _hash_file,
    _resolve_storage_order,
    _validate_in_offsets,
    _write_cell_metadata_files,
)
from cellstream.manifest import dump_manifest
from cellstream.packed import format as pfmt

_METADATA = (
    ("header.h5ad", "header"),
    ("obs.parquet", "obs"),
    ("manifest.json", "manifest"),
    ("groups.json", "groups"),
)
_DATA = (("x_payload", "payload"), ("x_offsets", "offsets"), ("x_indptr", "indptr"))


def _write_member(out, src_path: Path) -> tuple[int, int]:
    pos = out.tell()
    pad = pfmt.align_up(pos) - pos
    if pad:
        out.write(b"\x00" * pad)
    offset = out.tell()
    with src_path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            out.write(chunk)
    return offset, out.tell() - offset


def _pack_cell_directory(src_dir: Path, dst_file: Path) -> None:
    """Head block, the cell-layout members in footer order (4 KB-aligned), footer, trailer."""
    members = [(name, role, src_dir / name) for name, role in _DATA]
    members += [
        (name, role, src_dir / name) for name, role in _METADATA if (src_dir / name).exists()
    ]
    footer_members = []
    shard_region_end = None
    with dst_file.open("wb") as out:
        out.write(pfmt.HEAD_MAGIC)
        out.write(struct.pack("<H", pfmt.CONTAINER_VERSION))
        out.write(b"\x00" * (pfmt.HEAD_BLOCK_SIZE - out.tell()))
        for name, role, path in members:
            offset, length = _write_member(out, path)
            footer_members.append({"name": name, "role": role, "offset": offset, "length": length})
            if role not in ("payload", "offsets", "indptr") and shard_region_end is None:
                shard_region_end = offset
        if shard_region_end is None:
            shard_region_end = out.tell()
        footer_offset = out.tell()
        fbuf = pfmt.serialize_footer(footer_members, shard_region_end=shard_region_end)
        out.write(fbuf)
        out.write(
            pfmt.pack_trailer(
                footer_offset=footer_offset,
                footer_length=len(fbuf),
                shard_region_end=shard_region_end,
                footer_crc32=pfmt.footer_crc32(fbuf),
            )
        )


def staging_tail(
    tmpd,
    sources,
    in_offsets,
    row_nnz,
    *,
    header_mode: str,
    obs,
    var,
    uns,
    group_by,
    reference,
    sort_within_group,
    sort_order,
    codec_meta,
    n_vars,
    out_path,
    overwrite,
    payload_checksum,
    member_sha256=False,
    obsm=None,
    varm=None,
    obsp=None,
    varp=None,
    inplace=None,
    inplace_sha256=None,
):
    """The staging-file tail: byte-copy the sources into one staging file, then identity rename or
    reorder_frames, x_offsets/x_indptr files, a sha256 re-read of x_payload, the metadata member
    files, and the packing step above. Same signature as ``_pack_cell_from_sources`` (``inplace``
    and ``inplace_sha256`` are ignored); returns None.
    """
    tmpd = Path(tmpd)
    staging = tmpd / "x_payload_reference_staging"
    with open(staging, "wb") as sf:
        for s in sources:
            done = 0
            while done < s.length:
                chunk = os.pread(s.fd, min(1 << 20, s.length - done), s.base + done)
                assert chunk, "reference staging: short read"
                sf.write(chunk)
                done += len(chunk)

    in_offsets = np.asarray(in_offsets, dtype=np.int64)
    row_nnz = np.asarray(row_nnz, dtype=np.int64)
    perm, groups_record = _resolve_storage_order(
        obs, row_nnz, group_by, reference, sort_within_group, sort_order
    )
    payload = tmpd / fmt.PAYLOAD
    n = len(obs)
    is_identity = perm.size == n and bool(np.array_equal(perm, np.arange(n, dtype=np.int64)))
    if is_identity:
        _validate_in_offsets(in_offsets, _file_size(staging), n_obs=n)
        os.replace(staging, payload)
        offsets_arr = in_offsets
    else:
        offsets_arr = reorder_frames(staging, payload, in_offsets, perm)
        staging.unlink()
    offsets_arr.astype(np.int64).tofile(tmpd / fmt.OFFSETS)
    np.concatenate([[0], np.cumsum(row_nnz[perm])]).astype(np.int64).tofile(tmpd / fmt.INDPTR)
    payload_sha256 = _hash_file(payload) if payload_checksum else None

    manifest = _build_cell_manifest(
        header_mode=header_mode,
        schema_version=codec_meta["schema_version"],
        codec=codec_meta["codec"],
        n_obs=n,
        n_vars=n_vars,
        total_nnz=codec_meta["total_nnz"],
        value_dtype=codec_meta["value_dtype"],
        index_dtype=codec_meta["index_dtype"],
        x_data_dtype_min=codec_meta["x_data_dtype_min"],
        pyfastpfor_codec=codec_meta["pyfastpfor_codec"],
        group_by=group_by,
        reference=(groups_record or {}).get("reference"),
        sort_within_group=sort_within_group,
        sort_order=sort_order,
        payload_sha256=payload_sha256,
        indices_canonical=codec_meta["indices_canonical"],
    )
    obsm_perm, obsp_perm = header.permute_cell_axis_fields(
        obsm or {}, obsp or {}, None if is_identity else perm
    )
    _write_cell_metadata_files(
        tmpd,
        header_mode=header_mode,
        obs_storage=obs.iloc[perm].copy(),
        var=var,
        uns=uns,
        groups_record=groups_record,
        n_obs=n,
        n_vars=int(n_vars),
        obsm=obsm_perm,
        varm=varm or {},
        obsp=obsp_perm,
        varp=varp or {},
    )
    dump_manifest(tmpd / fmt.MANIFEST, manifest)
    out_path = Path(out_path)
    assert overwrite or not out_path.exists()
    _pack_cell_directory(tmpd, out_path)
