"""Write-side: pack a directory archive into one file, and the reverse."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import shutil
import struct
import tempfile
import uuid
from pathlib import Path

from cellstream import header as _header
from cellstream import lock
from cellstream.errors import ArchiveChangedError, ArchiveExistsError, IncompatibleSchemaError
from cellstream.manifest import (
    EDIT_TOKEN,
    HEADER_FULL,
    HEADER_NO_OBS,
    encode_manifest,
    header_mode_of,
    load_manifest,
    new_edit_token,
    shard_filename,
)
from cellstream.packed import format as fmt
from cellstream.packed.reader import PackedArchive, _apply_recovery


class _NoCheck:
    """The default of the metadata edits' ``expected_token``: the caller read no edit token, so
    the edit compares none (#354). Not ``None``, which is the token of an archive that has none."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<no check>"


_NO_CHECK = _NoCheck()

# Metadata members, in tail order. groups.json is optional.
_METADATA_ORDER = ("header.h5ad", "obs.parquet", "manifest.json", "groups.json")
_METADATA_ROLES = {
    "header.h5ad": "header",
    "obs.parquet": "obs",
    "manifest.json": "manifest",
    "groups.json": "groups",
}
# The cell layout's three immutable data members (name, role), in footer order.
_CELL_DATA_MEMBERS = (("x_payload", "payload"), ("x_offsets", "offsets"), ("x_indptr", "indptr"))
# Roles that live in the immutable (pre-shard_region_end) region and are deleted
# when packing writer-native temp dirs: v2 shards, plus the cell layout's payload/
# offsets/indptr data members.
_IMMUTABLE_ROLES = frozenset({"shard", "payload", "offsets", "indptr"})
_COPY_CHUNK = 1 << 20


def _metadata_members(dir_path: Path) -> list[tuple[str, str, None, None, Path]]:
    """The metadata members present in dir_path, in _METADATA_ORDER."""
    return [
        (name, _METADATA_ROLES[name], None, None, dir_path / name)
        for name in _METADATA_ORDER
        if (dir_path / name).exists()
    ]


def _enumerate_members(dir_path: Path):
    """Return an ordered list of (name, role, shard_idx_or_None, matrix_or_None,
    source_path).

    Shards first (immutable; per-matrix families for v4), then metadata
    (header, obs, manifest, groups).
    """
    man = load_manifest(dir_path / "manifest.json")
    out = []
    if man.get("layout") == "cell":
        # Flat per-cell store: three immutable data members, then the metadata tail.
        out = [(name, role, None, None, dir_path / name) for name, role in _CELL_DATA_MEMBERS]
        return out + _metadata_members(dir_path)
    if man.get("schema_version") == 4:
        for key, md in man["matrices"].items():
            for i in range(man["n_shards"]):
                rel = md["shard_filename_template"].format(i)
                out.append((rel, "shard", i, key, dir_path / rel))
        # per-matrix var sidecars (own-var families only). Dedup by filename:
        # today x/raw own distinct var/<dir>.parquet sidecars, but if a future
        # extension ever pointed two matrices at the same var_filename, appending
        # it twice would put a duplicate member name in the footer (corruption).
        seen_vfs: set[str] = set()
        for md in man["matrices"].values():
            vf = md.get("var_filename")
            if vf and vf not in seen_vfs and (dir_path / vf).exists():
                seen_vfs.add(vf)
                out.append((vf, "var", None, None, dir_path / vf))
        # per-family metadata sidecars (obsm/varm/uns). Same dedup discipline
        # as var sidecars.
        seen_mfs: set[str] = set()
        for md in man["matrices"].values():
            mf = md.get("meta_filename")
            if mf and mf not in seen_mfs and (dir_path / mf).exists():
                seen_mfs.add(mf)
                out.append((mf, "meta", None, None, dir_path / mf))
    else:
        for i in range(man["n_shards"]):
            fn = shard_filename(man, i)
            out.append((fn, "shard", i, None, dir_path / fn))
    return out + _metadata_members(dir_path)


def _pad_to_alignment(out) -> int:
    """Zero-pad ``out`` to fmt.align_up(out.tell()); return the aligned offset."""
    pos = out.tell()
    pad = fmt.align_up(pos) - pos
    if pad:
        out.write(b"\x00" * pad)
    return pos + pad


def _write_footer_and_trailer(out, footer_members, shard_region_end) -> None:
    """serialize_footer + pack_trailer, written at ``out``'s position."""
    footer_offset = out.tell()
    fbuf = fmt.serialize_footer(footer_members, shard_region_end=shard_region_end)
    out.write(fbuf)
    out.write(
        fmt.pack_trailer(
            footer_offset=footer_offset,
            footer_length=len(fbuf),
            shard_region_end=shard_region_end,
            footer_crc32=fmt.footer_crc32(fbuf),
        )
    )


def _write_member(out, src_path: Path, *, delete_after: bool, hasher=None) -> tuple[int, int]:
    """Pad ``out`` to alignment, copy ``src_path`` into it, return (offset, length).
    ``hasher`` (a hashlib object), when given, is updated with every byte copied."""
    offset = _pad_to_alignment(out)
    with src_path.open("rb") as fh:
        while chunk := fh.read(_COPY_CHUNK):
            out.write(chunk)
            if hasher is not None:
                hasher.update(chunk)
    # The bytes ACTUALLY copied, never src_path.stat().st_size (#305). A path stat on an
    # attribute-caching network filesystem (WekaFS on every Arc store, and NFS) can read a
    # stale-SHORT st_size right after the member was written. Recording that value writes a footer
    # entry SHORTER than the member really is: a packed archive that reports a successful write and
    # is wrong on disk. Deriving it from the stream cannot disagree with what was written.
    #
    # No syscall claim: `BufferedWriter.tell()` asks the raw stream for its position, so this trades
    # a stat() for an lseek() rather than saving one. (Copilot.)
    length = out.tell() - offset
    if delete_after:
        src_path.unlink()
    return offset, length


class _PackedFileWriter:
    """Write one packed container front to back into ``<dst>.<pid>.<uuid4 hex>.tmp`` (opened
    ``"xb"``, next to ``dst``); ``commit()`` writes footer + trailer, fsyncs and publishes it with
    ``os.replace``. Leaving the ``with`` block without ``commit()`` -- any exception,
    KeyboardInterrupt included -- removes the tmp file.

    ``hash_members=True`` makes ``commit()`` return ``{member name: sha256 hex}`` in footer order,
    each digest computed from the bytes as they are written, except for a member recorded with
    ``add_appended``, whose digest the caller supplies. It is a plain attribute, so a caller that
    learns the setting late can set it before the first member is added.
    """

    def __init__(self, dst_file, *, overwrite: bool = False, hash_members: bool = False):
        self.dst = Path(dst_file)
        if self.dst.exists() and not overwrite:
            raise ArchiveExistsError(f"{self.dst} already exists. Pass overwrite=True.")
        # Create the destination parent (e.g. an output path /new/path/a.shad),
        # matching header.write_header / v2.writer.write_v2_archive.
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        # Per-call staging name. A fixed "<dst>.tmp" is shared by any two writers targeting the
        # same output: both open it "wb", interleave, and whichever renames first publishes an
        # inode the other is still writing into -- observed to publish one job's data under the
        # other job's name (#280 item 5). pid + a FULL uuid4 (not a 32-bit prefix) makes that
        # structurally impossible, and "xb" (O_EXCL) turns any residual collision into a raise
        # instead of the silent truncation this is fixing. Explicit name rather than
        # tempfile.mkstemp: mkstemp creates 0600 and os.replace would carry that mode onto the
        # published archive, whereas "xb" creates with 0o666 & ~umask exactly like "wb".
        self.tmp = self.dst.parent / f"{self.dst.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        self.hash_members = hash_members
        self.payload_start: int | None = None
        self._members: list[dict] = []
        self._digests: list[str | None] = []
        self._shard_region_end: int | None = None
        self._out = None
        self._committed = False

    def __enter__(self) -> _PackedFileWriter:
        # An "xb" collision raises FileExistsError here, before this writer owns the file, so
        # nothing is removed. Python does not call __exit__ when __enter__ raises, so a failure
        # after the open cleans up here. BaseException: a KeyboardInterrupt must not strand the
        # file either (#280 item 3).
        self._out = self.tmp.open("xb", buffering=1 << 20)
        try:
            self._out.write(fmt.HEAD_MAGIC)
            self._out.write(struct.pack("<H", fmt.CONTAINER_VERSION))
            self._out.write(b"\x00" * (fmt.HEAD_BLOCK_SIZE - self._out.tell()))
            # On disk now, so a payload appended through another handle lands after the head block.
            self._out.flush()
            self.payload_start = self._out.tell()
        except BaseException:
            with contextlib.suppress(OSError):
                self._out.close()
            with contextlib.suppress(OSError):
                self.tmp.unlink()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            # After commit() the file is already closed (commit reports its own close error).
            # Otherwise it is uncommitted and removed next, so a close error (a full-disk flush)
            # must not replace the exception in flight or fail a clean exit.
            with contextlib.suppress(OSError):
                self._out.close()
        finally:
            if not self._committed:
                with contextlib.suppress(OSError):
                    self.tmp.unlink()
        return False

    def _record(self, name, role, offset, length, digest, shard_idx=None, matrix=None) -> None:
        entry = {"name": name, "role": role, "offset": offset, "length": length}
        if shard_idx is not None:
            entry["shard_idx"] = shard_idx
        if matrix is not None:
            entry["matrix"] = matrix
        self._members.append(entry)
        self._digests.append(digest)
        if role not in _IMMUTABLE_ROLES and self._shard_region_end is None:
            self._shard_region_end = offset

    def add_file(self, name, role, path, *, delete_after=False, shard_idx=None, matrix=None):
        """Append the file at ``path`` as a member."""
        hasher = hashlib.sha256() if self.hash_members else None
        offset, length = _write_member(
            self._out, Path(path), delete_after=delete_after, hasher=hasher
        )
        digest = hasher.hexdigest() if hasher is not None else None
        self._record(name, role, offset, length, digest, shard_idx, matrix)

    def add_bytes(self, name, role, data) -> None:
        """Append ``data`` (any C-contiguous bytes-like object) as a member."""
        offset = _pad_to_alignment(self._out)
        self._out.write(data)
        length = self._out.tell() - offset
        digest = hashlib.sha256(data).hexdigest() if self.hash_members else None
        self._record(name, role, offset, length, digest)

    def add_region(self, name, role, fill) -> tuple[int, str | None]:
        """Append a member whose bytes ``fill(out)`` writes at ``out``'s position; ``fill``
        returns the sha256 hex of those bytes, or None. Returns (length, that digest)."""
        offset = _pad_to_alignment(self._out)
        digest = fill(self._out)
        length = self._out.tell() - offset
        self._record(name, role, offset, length, digest if self.hash_members else None)
        return length, digest

    def add_appended(self, name, role, length, digest) -> tuple[int, str | None]:
        """Record as the first member the ``length`` bytes that another handle appended right after
        the head block; ``digest`` is their sha256 hex, or None. Reads and measures nothing: the
        caller sized the bytes through an fd, because a path stat can report a stale-short size.
        Returns (length, digest)."""
        if self._members:
            raise RuntimeError("add_appended: the appended bytes must be the first member")
        self._out.seek(self.payload_start + length)
        self._record(name, role, self.payload_start, length, digest if self.hash_members else None)
        return length, digest

    def commit(self) -> dict[str, str] | None:
        """Footer + trailer, fsync, close, then ``os.replace`` onto ``dst``."""
        out = self._out
        sre = self._shard_region_end if self._shard_region_end is not None else out.tell()
        _write_footer_and_trailer(out, self._members, sre)
        out.flush()
        os.fsync(out.fileno())
        out.close()
        os.replace(self.tmp, self.dst)
        self._committed = True
        if not self.hash_members:
            return None
        return {m["name"]: d for m, d in zip(self._members, self._digests, strict=True)}


def _pack_directory(
    src_dir, dst_file, *, overwrite: bool = False, _delete_sources: bool = False
) -> None:
    """Assemble a v2 directory layout into a single packed file (pure byte concat).

    INTERNAL. The public ``pack``/``unpack`` entry points and the ``cellstream pack``
    CLI were removed with the directory container in #154; this is the assembly
    step ``write_packed`` / ``write_packed_multi`` run over their own temp dir.

    ``_delete_sources``: delete each shard source file immediately after it is
    appended (used by the writer-native path on a temp dir to bound disk use).
    """
    pw = _PackedFileWriter(dst_file, overwrite=overwrite)
    members = _enumerate_members(Path(src_dir))
    with pw:
        for name, role, shard_idx, matrix, src in members:
            pw.add_file(
                name,
                role,
                src,
                delete_after=_delete_sources and role in _IMMUTABLE_ROLES,
                shard_idx=shard_idx,
                matrix=matrix,
            )
        pw.commit()


def write_packed(source, dst_file, *, overwrite=False, unsafe_no_lock=False, **v2_kwargs):
    """Writer-native pack: encode shards to a temp dir (existing v2 writer),
    then concat into ``dst_file`` deleting shard temps as appended (≈1× disk)."""
    from cellstream.v2.writer import write_v2_archive

    dst_file = Path(dst_file)
    if dst_file.exists() and not overwrite:
        raise ArchiveExistsError(f"{dst_file} already exists. Pass overwrite=True.")
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dst_file.with_suffix(dst_file.suffix + ".lock")
    with lock.acquire_write_lock(lock_path, op="write", unsafe_no_lock=unsafe_no_lock):
        tmpdir = Path(tempfile.mkdtemp(prefix=dst_file.name + ".packtmp.", dir=dst_file.parent))
        try:
            write_v2_archive(source, tmpdir, overwrite=True, unsafe_no_lock=True, **v2_kwargs)
            _pack_directory(tmpdir, dst_file, overwrite=overwrite, _delete_sources=True)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


def write_packed_multi(source, dst_file, *, overwrite=False, unsafe_no_lock=False, **multi_kwargs):
    """Writer-native multi-matrix pack: encode a v4 directory to a temp dir
    (write_v2_multi), then concat into ``dst_file`` deleting shard temps."""
    from cellstream.v2.writer import write_v2_multi

    dst_file = Path(dst_file)
    if dst_file.exists() and not overwrite:
        raise ArchiveExistsError(f"{dst_file} already exists. Pass overwrite=True.")
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dst_file.with_suffix(dst_file.suffix + ".lock")
    with lock.acquire_write_lock(lock_path, op="write", unsafe_no_lock=unsafe_no_lock):
        tmpdir = Path(tempfile.mkdtemp(prefix=dst_file.name + ".packtmp.", dir=dst_file.parent))
        try:
            write_v2_multi(source, tmpdir, overwrite=True, unsafe_no_lock=True, **multi_kwargs)
            _pack_directory(tmpdir, dst_file, overwrite=overwrite, _delete_sources=True)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


def _adata_header_bytes(header_adata, *, mode: str = HEADER_FULL, compress: bool = False) -> bytes:
    """Serialize a header AnnData (X empty) to header.h5ad bytes via a temp file.
    ``compress`` is ``write_header``'s: True for a cell archive's header."""
    with tempfile.NamedTemporaryFile(suffix=".h5ad", delete=False) as tf:
        tmpname = tf.name
    try:
        _header.write_header(header_adata, tmpname, mode=mode, compress=compress)
        return Path(tmpname).read_bytes()
    finally:
        Path(tmpname).unlink(missing_ok=True)


def _parquet_obs_index(pa):
    """The index of ``pa``'s obs.parquet -- what a reader's obs returns -- read without its
    columns, through a window over the archive rather than a copy of the whole member. Through
    ``read_obs_parquet_index``, which reads the columns too for an index kept only as pandas
    metadata on pyarrow before 26, where read alone it came back empty: every obs edit relabels
    obs.parquet with this index (codex)."""
    with pa._member_window("obs.parquet") as w:
        return _header.read_obs_parquet_index(w)


def _parquet_obs_column(pa, name):
    """One column of ``pa``'s obs.parquet -- as a reader's obs returns it -- read alone through a
    window over the archive."""
    with pa._member_window("obs.parquet") as w:
        return _header.read_obs_parquet(w, columns=[name])[name]


def _group_labels(col):
    """Each row's group label as the writer names it (stringify_group_labels), except that a
    missing value is None rather than the "nan" sentinel, so it is told apart from that literal.

    To a writer of this version a missing label and the literal "nan" are one group (#294), but a
    writer before it named missing rows 'None' or '<NA>', so swapping the literal in for them
    would give those rows a label no record carries -- and a column holding both is one
    validate_group_label_collision refuses to write at all. Missing flavours still compare equal
    to each other: None, NaN and pd.NA are the same missing label here.
    """
    from cellstream.grouping import stringify_group_labels

    labels = stringify_group_labels(col)
    labels[col.isna().to_numpy()] = None
    return labels


def _shown(label) -> str:
    return "missing" if label is None else repr(label)


def _same_partition(a, b) -> bool:
    """True if label arrays ``a`` and ``b`` group the rows alike: two rows share a label in one
    exactly when they share one in the other."""
    pairs = set(zip(a.tolist(), b.tolist(), strict=True))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


def _refuse_group_by_change(pa, group_by, header_obs, new_obs) -> None:
    """Raise if ``new_obs`` drops the ``group_by`` column or gives any row another group label.

    The tail rewrite carries groups.json over byte-for-byte, and with it the spans read_group()
    and group_spans() serve, so obs must keep the labels those spans were planned from. Accepted
    before this check, a relabelled or dropped column left them serving the stored groups for rows
    obs labelled otherwise, or not at all (#339).

    Labels are compared the way the writer names groups (see _group_labels), not value for value,
    so a dtype change that keeps every label moves no row and is accepted. They are compared with
    the column as the archive stores it, in EITHER copy: the header's obs, already read, or
    obs.parquet's -- what a reader's obs returns -- read only when the header's does not match.
    With ``header_obs=None``, only obs.parquet is compared (no_obs, spec section 6.2).
    The two can name the same groups differently in an archive written before obs.parquet recorded
    its categoricals (#345): an integer categorical with a missing value stays categorical in the
    h5ad ('1') but reads back from that parquet as float64 ('1.0'), so an unchanged column must
    pass from either -- obs.parquet's while it groups the rows as the header's does. Not against
    groups.json's labels: an archive written before #294 can name a missing label 'None' or
    '<NA>' there.
    """
    if group_by not in new_obs.columns:
        raise ValueError(
            f"new_obs has no {group_by!r} column, but the archive is grouped by it: groups.json, "
            "which read_group() and group_spans() serve, is kept as written, so obs must keep "
            "that column. Regrouping needs a re-write."
        )
    new = _group_labels(new_obs[group_by])
    copies = {}
    if header_obs is not None and group_by in header_obs.columns:
        header = _group_labels(header_obs[group_by])
        if (header == new).all():
            return
        copies["header.h5ad"] = header
    if pa.has_member("obs.parquet") and group_by in pa.obs_columns():
        parquet = _group_labels(_parquet_obs_column(pa, group_by))
        # A copy to match only if it groups the rows as the header does. A read-back can be lossy
        # enough to merge groups the header and groups.json keep apart -- integer categories
        # 2**53 and 2**53 + 1 come back as one float64 from an obs.parquet written before #345 --
        # and matching it would write that merge into both copies. (codex.)
        if "header.h5ad" not in copies or _same_partition(copies["header.h5ad"], parquet):
            if (parquet == new).all():
                return
            copies["obs.parquet"] = parquet
    if not copies:
        raise ValueError(
            f"the archive is grouped by {group_by!r}, but its stored obs has no {group_by!r} "
            "column (an update_obs made before #339 could drop it), so new_obs cannot be checked "
            "against the labels groups.json was written from. Re-write the archive."
        )
    # Reported against the copy the new column is closest to, which is named: measured against
    # the other, rows the edit never touched can differ too ('1' against '1.0'). (codex.)
    mismatch = {name: labels != new for name, labels in copies.items()}
    name = min(mismatch, key=lambda k: int(mismatch[k].sum()))
    changed = mismatch[name].nonzero()[0]
    i = int(changed[0])
    raise ValueError(
        f"new_obs[{group_by!r}] changes the group label of {changed.size} of {len(new)} rows "
        f"against the stored column in {name} (first: row {i}, {new_obs.index[i]!r}, "
        f"{_shown(copies[name][i])} -> {_shown(new[i])}), but the archive is grouped by that "
        "column: groups.json, which read_group() and group_spans() serve, is kept as written. "
        "Relabelling needs a re-write."
    )


def _obs_parquet_bytes(obs) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tf:
        tmpname = tf.name
    try:
        _header.write_obs_parquet(obs, tmpname)
        return Path(tmpname).read_bytes()
    finally:
        Path(tmpname).unlink(missing_ok=True)


# The exact member NAMES _update_metadata_packed's tail rewrite re-emits; every member stored
# below shard_region_end is carried over verbatim alongside them. Keep in sync with the
# metadata_blobs list in _update_metadata_packed -- _unpreservable_members reads this to decide
# what the rewrite would destroy.
#
# NAMES, not roles. A role allowlist is not sufficient: the rewrite emits fixed names, so a
# member with an ALLOWED role but a different name (role="manifest", name="manifest2.json")
# passes a role check and is still silently dropped. Not reachable from today's
# _enumerate_members, whose role map is 1:1 with these names -- but the whole point of this
# guard is to fail closed on members it was not written for. (Copilot #259.)
_REWRITTEN_METADATA_NAMES = frozenset(
    {"header.h5ad", "obs.parquet", "manifest.json", "groups.json"}
)


def _below_region_end(member, shard_region_end) -> bool:
    """True if ``member`` lies wholly below ``shard_region_end``. The tail rewrite truncates
    there, so these bytes survive it unchanged and the member's footer entry stays valid as is."""
    return member["offset"] + member["length"] <= shard_region_end


def _unpreservable_members(members, shard_region_end):
    """Names in ``members`` that _update_metadata_packed's tail rewrite would NOT carry over.

    The rewrite keeps every member stored below ``shard_region_end`` -- bytes and footer entry
    unchanged -- and re-emits _REWRITTEN_METADATA_NAMES; anything else is deleted. A member below
    the boundary under one of those names is reported too: the rewrite would emit the name a
    second time, and a footer with a duplicate member name does not open.

    By position, not by role (#338). The packer writes the data members first -- v2 shards, the
    cell layout's payload / offsets / indptr -- and starts shard_region_end at the first member of
    any other role, so on every archive today's writers produce the two rules agree; but the
    position is what the truncation actually preserves. The role rule this replaces kept only
    role == "shard" and so refused every cell archive, and one widened to _IMMUTABLE_ROLES would
    still keep the entry of a data member stored PAST the boundary, whose bytes the truncation
    destroys.

    Split out from the guard so the rule is unit-testable without building an archive.
    """
    kept = {m["name"] for m in members if _below_region_end(m, shard_region_end)}
    lost = {m["name"] for m in members} - kept - _REWRITTEN_METADATA_NAMES
    return sorted(lost | (kept & _REWRITTEN_METADATA_NAMES))


def _finalize_tail(fh, kept_entries, metadata_blobs, shard_region_end):
    """Append metadata members (4 KB-aligned) + footer + trailer to ``fh`` (already
    seeked/truncated to shard_region_end). ``kept_entries`` are the footer entries of the
    members stored below shard_region_end, re-emitted unchanged; ``metadata_blobs`` is a list
    of (name, role, bytes). Returns nothing; fh is fsynced by the caller."""
    footer_members = list(kept_entries)
    for name, role, blob in metadata_blobs:
        offset = _pad_to_alignment(fh)
        fh.write(blob)
        footer_members.append({"name": name, "role": role, "offset": offset, "length": len(blob)})
    _write_footer_and_trailer(fh, footer_members, shard_region_end)


def _same_labels(labels, names):
    """``labels.equals(names)``, but exact.

    pandas compares numbers through numpy, which takes an int64 label to float64 beside a float:
    2**53 + 1 then equals the 2**53 it rounds to, so a frame with two rows swapped and its labels
    cast to float passed as aligned (codex) -- and numpy scalars held in an object index compare
    the same way, so casting to object is not enough. Two indexes of one non-object dtype compare
    exactly as they are. Any other pair is compared label by label, numpy's numbers as Python
    ones, which compare exactly, and a missing label still matches a missing one. A numpy
    datetime / timedelta becomes pandas' Timestamp / Timedelta rather than what ``.item()`` makes
    of a nanosecond one -- a plain integer, which matched integer ids (codex).

    Two object indexes that hold only ``str`` -- pandas 2's string index, the common case --
    are compared as they are too. ``scalar`` below changes numpy scalars alone and a ``str`` is
    none, so the label-by-label path would give the same answer, at ~0.6 s per million labels
    against ~0.03 s. ``inferred_type`` is "string" on an object index only when every label is a
    ``str``: a number -- numpy's above all, which ``equals`` compares by rounding -- or a missing
    label (None, NaN, ``pd.NA``, NaT) makes it "mixed", "mixed-integer" or the like, and keeps the
    pair on that path. Object dtype only: on pandas' ``str`` and "string" dtypes
    ``inferred_type`` is "string" with missing values too.
    """
    import numpy as np
    import pandas as pd

    if labels.dtype == names.dtype and labels.dtype != object:
        return labels.equals(names)
    if (
        labels.dtype == object
        and names.dtype == object
        and labels.inferred_type == "string"
        and names.inferred_type == "string"
    ):
        return labels.equals(names)

    def scalar(x):
        # timedelta64 first: numpy makes it a signedinteger, so the number test would take it.
        if isinstance(x, np.timedelta64):
            return pd.Timedelta(x)
        if isinstance(x, np.datetime64):
            return pd.Timestamp(x)
        if isinstance(x, (np.number, np.bool_)):
            return x.item()
        return x

    def as_python(index):
        return pd.Index([scalar(x) for x in index], dtype=object)

    return as_python(labels).equals(as_python(names))


def _relabelled(frame, index):
    """A shallow copy of ``frame`` -- its columns shared, not copied -- under ``index``, by
    position: never a re-alignment by label.

    Always a copy holding ``index`` itself, even when ``frame`` carries an identical index: never
    the caller's Index object, which AnnData renames in place when an obsm DataFrame labelled
    with it is assigned (``val.index.name = ...``). obs.parquet written from the caller's frame
    then lost an index name the header lacks, such as ``_index``, which anndata reads back as no
    name (codex).

    ``index`` must be as long as ``frame``. pandas lets a frame with no column take an index of
    any length, so an obs.parquet index read short -- see ``_parquet_obs_index`` -- would commit a
    copy with fewer rows than the archive has cells (codex)."""
    if len(index) != len(frame):
        raise ValueError(
            f"the archive stores {len(index)} obs labels in one copy for {len(frame)} rows; its "
            "header.h5ad and obs.parquet disagree on the number of cells, so neither is rewritten."
        )
    out = frame.copy(deep=False)
    out.index = index
    return out


def _labelled_like_the_archive(slot, values, *, accepted, names):
    """``values`` -- a new obsm / varm / obsp / varp dict -- with every DataFrame checked by its
    labels and relabelled with ``names``, header.h5ad's names as this edit leaves them; any other
    value passes as given.

    AnnData checks an obsm / varm DataFrame's index against header.h5ad's names only, and an obsp
    / varp DataFrame's labels not at all: it keeps the values and drops the labels, so a frame
    labelled in another order -- the caller's input order, on a grouped archive -- was stored on
    the wrong cells (all 240 of them in a probe). Here each label axis -- the index, and a
    pairwise frame's columns -- must equal, in order, the names the archive held BEFORE the edit:
    ``accepted`` checks those label sets (spec section 6.2 for no_obs). The full-mode caller
    accepts the header's names or, on the obs axis, obs.parquet's index, read lazily at most once
    per edit. On the var axis ``names`` can differ from the stored names, as a var edit's index
    check is ``Index.equals``: a float NaN passes for a missing gene name, which AnnData then
    stores as the string "nan" (pandas 2; codex). Relabelling with ``names``, the Index the edited
    header holds, lets AnnData's own check pass. A plain array has no labels to check.
    """
    import pandas as pd

    axes = ("index", "columns") if slot in ("obsp", "varp") else ("index",)
    out = {}
    for key, value in values.items():
        if isinstance(value, pd.DataFrame):
            for axis in axes:
                labels = getattr(value, axis)
                if not accepted(labels):
                    raise ValueError(
                        f"{slot}[{key!r}]: the DataFrame's {axis} does not match the "
                        f"archive's {'obs' if slot in ('obsm', 'obsp') else 'var'} names; rows "
                        "must be in the archive's storage order (we don't reorder cells or "
                        "genes)."
                    )
                if not (labels.dtype == names.dtype and labels.equals(names)):
                    value = value.set_axis(names, axis=axis)
        out[key] = value
    return out


def _stored_cell_names(pa, header_names, parquet_index):
    """The stored names, unless they are a placeholder (spec section 6.2)."""
    import h5py
    import numpy as np
    import pandas as pd

    with pa._member_window("header.h5ad") as window, h5py.File(window, "r") as f:
        obs = f["obs"]
        index = obs[obs.attrs["_index"]]
        if isinstance(index, h5py.Dataset) and np.issubdtype(index.dtype, np.integer):
            return None
    # Older editors stringify the placeholder. Different string dtypes still name the same
    # cells, so Index.equals would misclassify it (spec section 6.2).
    if _same_labels(header_names, pd.Index([str(i) for i in range(len(header_names))])):
        try:
            if _same_labels(pd.Index(parquet_index.astype(str)), header_names):
                return header_names
        except Exception:
            pass
        return None
    return header_names


def _anndata_obs_names(parquet_index):
    """Name the cells as AnnData does, or raise its conversion error (spec section 6.2)."""
    import warnings

    import anndata as ad
    import pandas as pd

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Transforming to str index", category=ad.ImplicitModificationWarning
        )
        return ad.AnnData(obs=pd.DataFrame(index=parquet_index)).obs_names


def _relabel_frames(values, names):
    """Relabel carried-over obsm frames by position, including an old editor's placeholders."""
    import pandas as pd

    return {
        key: value.set_axis(names, axis=0) if isinstance(value, pd.DataFrame) else value
        for key, value in values.items()
    }


def _updated_no_obs_header(
    pa, stored, parquet_index, *, new_obs, new_var, new_uns, new_obsm, new_varm, new_obsp, new_varp
):
    """Validate a no_obs edit and build its header and optional parquet obs (spec section 6)."""
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    cell_names = _stored_cell_names(pa, stored.obs_names, parquet_index)

    @functools.cache
    def converted_names():
        # Cache failures too: the third label set is lazy, and needing names later must report
        # the same anndata error without trying to convert again (spec sections 6.2 and 6.4).
        try:
            return _anndata_obs_names(parquet_index), None
        except Exception as exc:
            return None, exc

    def accepted(labels):
        if _same_labels(labels, parquet_index):
            return True
        if cell_names is not None and _same_labels(labels, cell_names):
            return True
        names, _ = converted_names()
        return names is not None and _same_labels(labels, names)

    parquet_obs = None
    if new_obs is not None:
        if len(new_obs) != stored.n_obs:
            raise ValueError(
                f"new_obs has {len(new_obs)} rows but archive has n_obs={stored.n_obs}"
            )
        if not accepted(new_obs.index):
            raise ValueError(
                "new_obs index does not match the archive's obs index; "
                "obs row order must be preserved (we don't reorder cells)."
            )
        parquet_obs = _relabelled(new_obs, parquet_index)
        if pa.manifest.get("group_by") is not None:
            _refuse_group_by_change(pa, pa.manifest["group_by"], None, new_obs)
    if new_var is not None:
        if len(new_var) != stored.n_vars:
            raise ValueError(
                f"new_var has {len(new_var)} rows but archive has n_vars={stored.n_vars}"
            )
        if not new_var.index.equals(stored.var.index):
            raise ValueError(
                "new_var index does not match the archive's var index; "
                "var order must be preserved (we don't reorder genes)."
            )

    obsm = stored.obsm if new_obsm is None else new_obsm
    needs_frame_names = any(isinstance(value, pd.DataFrame) for value in obsm.values())
    index_column = (
        new_obs is not None
        and parquet_index.name is not None
        and parquet_index.name in new_obs.columns
    )
    header_names = cell_names
    if header_names is None:
        if needs_frame_names or index_column:
            header_names, error = converted_names()
            if error is not None:
                if needs_frame_names:
                    message = (
                        "cannot name the cells for header.h5ad's obsm DataFrames; "
                        "nothing was written"
                    )
                else:
                    message = (
                        f"cannot check column {parquet_index.name!r} against the cell names; "
                        "nothing was written"
                    )
                raise ValueError(message) from error
        else:
            header_names = pd.Index([str(i) for i in range(stored.n_obs)])
    # The index's name selects its HDF5 key, even when its labels are placeholders. Keeping it
    # reproduces full-mode validation of overlapping column paths (spec section 6.4).
    header_names = header_names.rename(parquet_index.name)
    obs = (
        _relabelled(new_obs, header_names)
        if new_obs is not None
        else pd.DataFrame(index=header_names)
    )
    h = ad.AnnData(
        X=sp.csr_matrix((stored.n_obs, stored.n_vars), dtype="float32"),
        obs=obs,
        var=stored.var if new_var is None else new_var,
        uns=dict(stored.uns if new_uns is None else new_uns),
    )

    def labelled(slot, values):
        if slot in ("obsm", "obsp"):
            predicate, names = accepted, header_names
        else:
            # The var axis keeps today's check; cell names have no role here (spec section 6.4).
            predicate, names = lambda labels: _same_labels(labels, stored.var_names), h.var_names
        return _labelled_like_the_archive(slot, values, accepted=predicate, names=names)

    # Carried-over frames already have storage order; an old editor may have labelled them
    # with placeholder strings, which the next edit repairs by position (spec section 6.4).
    h.obsm = _relabel_frames(obsm, header_names) if new_obsm is None else labelled("obsm", new_obsm)
    h.varm = dict(stored.varm) if new_varm is None else labelled("varm", new_varm)
    h.obsp = dict(stored.obsp) if new_obsp is None else labelled("obsp", new_obsp)
    h.varp = dict(stored.varp) if new_varp is None else labelled("varp", new_varp)
    return h, parquet_obs


def _update_metadata_packed(
    file,
    *,
    op,
    new_obs=None,
    new_var=None,
    new_uns=None,
    new_obsm=None,
    new_varm=None,
    new_obsp=None,
    new_varp=None,
    unsafe_no_lock=False,
    expected_token=_NO_CHECK,
    _lock_held=False,
):
    # `op` is the public call's name -- update_obs / update_var / update_header -- for the lock
    # body and the refusal below. It used to be inferred from new_var, which named every
    # update_header call that left var alone "update_obs".
    #
    # `expected_token` is the edit token the caller read (#354; see update_obs_packed). Returns
    # the token this edit wrote: a cell archive's new one, or None for the shard layout, whose
    # edits keep no token.
    file = Path(file)
    lock_path = file.with_suffix(file.suffix + ".lock")
    # Acquire the lock BEFORE parsing: a concurrent writer fast-fails with
    # ArchiveLockedError (not a confusing torn-tail CRC error), and parse→rewrite
    # happen atomically under the lock so concurrent edits can't lose updates.
    #
    # Unless the caller holds it already: an exclusive CellStore holds this archive's lock from
    # open to close() (_lock_held, #354). Taking it again would fail against that store itself:
    # flock is per open file description, and acquire_write_lock opens the lock file anew.
    held = (
        contextlib.nullcontext()
        if _lock_held
        else lock.acquire_write_lock(lock_path, op=op, unsafe_no_lock=unsafe_no_lock)
    )
    with held:
        # We hold the lock: finish any prior interrupted edit, then parse the
        # recovered state with open-time recovery disabled (it would re-enter
        # this same flock).
        _apply_recovery(file)
        pa = PackedArchive(file, _recover=False)
        # The edit token (#354), compared before anything else is checked or written -- the
        # .tailbak included -- so a refused edit leaves the archive as it was. Read here, under
        # the lock every edit holds while it rewrites the tail, it is the token of the tail this
        # edit would replace. A caller that read another one read the archive before another
        # handle edited it, or before it was written again at this path, so what it writes back
        # can be older than what is stored: `update_header(update_all=True)` writes back every
        # field the store has loaded, and lost another handle's var column that way. A cell
        # archive written before the token existed has none, and None compares like any token.
        is_cell = pa.manifest.get("layout") == "cell"
        if expected_token is not _NO_CHECK:
            if not is_cell:
                raise ValueError(
                    f"{file}: expected_token applies to a layout='cell' archive; this one "
                    f"(layout={pa.manifest.get('layout')!r}) keeps no edit token."
                )
            if pa.manifest.get(EDIT_TOKEN) != expected_token:
                raise ArchiveChangedError(
                    f"{file}: the archive changed since this store read it -- another handle "
                    "edited it, or it was written again at this path. Reopen it and redo the "
                    "edit; nothing was written."
                )
        mode = header_mode_of(pa.manifest) if is_cell else HEADER_FULL
        # Fail before the tail rewrite. The rewrite below keeps the members stored below
        # shard_region_end and re-emits a FIXED list of four metadata blobs BY NAME, so any other
        # member is dropped when the tail is truncated -- and the .tailbak that could restore it
        # is unlinked on the success path, so the loss is unrecoverable.
        #
        # Reproduced on a v4 multi-matrix archive: update_obs() returned SUCCESSFULLY,
        # destroyed var/x.parquet and var/raw.parquet, removed the .tailbak, and left the
        # archive raising PackedArchiveError: member 'var/raw.parquet' not found. (#254)
        #
        # Carrying the sidecars through metadata_blobs is the real fix and can land when
        # multi-matrix is actually in use; refusing is what makes the destructive path
        # unreachable in the meantime.
        #
        # Scope of the guarantee, precisely: this runs AFTER _apply_recovery and after the
        # lock file is created, so it is not 'no bytes written since call entry'. Recovery
        # completing a previously-interrupted update is correct and happens under this same
        # exclusive flock. What is guaranteed is that the REQUESTED update does not rewrite the
        # tail. On a clean archive -- the case that matters -- the packed archive file itself is
        # not modified; the .lock sidecar this acquired is unlinked on release, so it does not
        # survive the call either. (codex review of #254, updated for ArcInstitute/cellstream#2.)
        sre = pa.shard_region_end
        unpreservable = _unpreservable_members(pa.members, sre)
        if unpreservable:
            # update_obs / update_var keep their message word for word (#349).
            caller = op if op == "update_header" else "update_obs/update_var"
            raise NotImplementedError(
                f"{file}: {caller} does not preserve {unpreservable}. The tail "
                "rewrite keeps only the members stored below shard_region_end and re-emits "
                "header.h5ad, obs.parquet, manifest.json and groups.json by name, so any other "
                "member would be deleted permanently (and one stored below the boundary under one "
                "of those names would be emitted twice). Multi-matrix (v4) archives' per-family "
                "var/ and meta/ sidecars are the known case (project issue #254). The requested "
                "update did not rewrite the tail."
            )
        header_adata = pa.header_adata()
        # What the archive names its cells and genes before this edit, for the DataFrame checks
        # below (_labelled_like_the_archive); obs.parquet's index is read at most once per edit,
        # under this lock. A no_obs edit needs it to classify the header's names (spec section
        # 6.2); a full edit reads it for obs, and otherwise only if a label check needs it.
        stored_obs_names, stored_var_names = header_adata.obs_names, header_adata.var_names
        parquet_obs_index = functools.cache(
            lambda: _parquet_obs_index(pa) if pa.has_member("obs.parquet") else None
        )
        if mode == HEADER_NO_OBS:
            # A no_obs header holds no obs, so obs.parquet is the archive's only copy of it and
            # of the cell names: without it there is nothing to check labels against or to
            # carry over. The full path falls back to the header's copy; this one refuses,
            # before writing anything (Gemini).
            if parquet_obs_index() is None:
                raise IncompatibleSchemaError(
                    f"{file}: corrupt cell archive -- obs.parquet is missing, and its header "
                    "(header='no_obs') holds no obs to fall back on; nothing was written."
                )
            header_adata, parquet_obs = _updated_no_obs_header(
                pa,
                header_adata,
                parquet_obs_index(),
                new_obs=new_obs,
                new_var=new_var,
                new_uns=new_uns,
                new_obsm=new_obsm,
                new_varm=new_varm,
                new_obsp=new_obsp,
                new_varp=new_varp,
            )
        else:
            if new_obs is not None:
                if len(new_obs) != header_adata.n_obs:
                    raise ValueError(
                        f"new_obs has {len(new_obs)} rows "
                        f"but archive has n_obs={header_adata.n_obs}"
                    )
                # Match the directory update path: the index (obs_names / row order)
                # must be preserved — we don't reorder cells, and reordering would
                # misalign obs with the stored X rows.
                #
                # Exactly, against either index the archive stores: the header's obs_names, or
                # obs.parquet's -- what a reader's obs returns. They differ when a writer was handed
                # a non-string index: anndata stringifies the header's names, while obs.parquet
                # keeps the index as given (the push writer stores a default integer index as
                # int64), so `store.obs` plus a column matched neither until it was compared with
                # obs.parquet's (#338). _same_labels, never Index.equals: equals takes an int64
                # index beside a float64 one as float64, so a float index passed as aligned --
                # renaming every cell ('0' -> '0.0') -- and above 2**53, where float64 cannot hold
                # every id, a swap of two rows whose ids round to one float was stored against the
                # wrong X rows (#355). Never a string cast of both either: it makes the label "nan"
                # equal to a missing label, which let a swap of those two rows through. (codex.)
                header_index = header_adata.obs.index
                parquet_index = parquet_obs_index()
                if not _same_labels(new_obs.index, header_index) and not (
                    parquet_index is not None and _same_labels(new_obs.index, parquet_index)
                ):
                    raise ValueError(
                        "new_obs index does not match the archive's obs index; "
                        "obs row order must be preserved (we don't reorder cells)."
                    )
                # Keep the archive's own names, in each copy: header.h5ad's obs is labelled with the
                # header's names and obs.parquet with its own index, whichever of the two the new
                # index matched. A float index that matched only because 0.0 == 0 would otherwise be
                # written straight through -- renaming the cells and making obs.parquet's index
                # float64 (#355) -- and labelling both copies with the matched one wrote that copy's
                # names into the other: an obs carrying only the header's string names, such as
                # cellstream.read_h5ad's, rewrote a push archive's int64 obs.parquet index as
                # strings. As #353 does for the annotation frames. Each copy is shallow -- its
                # columns shared, not copied -- and holds the stored index object itself.
                header_obs = _relabelled(new_obs, header_index)
                parquet_obs = (
                    header_obs if parquet_index is None else _relabelled(new_obs, parquet_index)
                )
                # After the index check, so the stored and new rows line up.
                if pa.manifest.get("group_by") is not None:
                    _refuse_group_by_change(pa, pa.manifest["group_by"], header_adata.obs, new_obs)
                header_adata.obs = header_obs
            if new_var is not None:
                if len(new_var) != header_adata.n_vars:
                    raise ValueError(
                        f"new_var has {len(new_var)} rows "
                        f"but archive has n_vars={header_adata.n_vars}"
                    )
                if not new_var.index.equals(header_adata.var.index):
                    raise ValueError(
                        "new_var index does not match the archive's var index; "
                        "var order must be preserved (we don't reorder genes)."
                    )
                header_adata.var = new_var

            # uns/obsm/varm/obsp/varp live only in header.h5ad, which this tail rewrite regenerates
            # from header_adata -- so replacing them touches neither X nor obs.parquet. Assigned
            # through AnnData, whose own alignment check rejects an obsm/obsp with the wrong n_obs
            # (or varm/varp with the wrong n_vars); no separate shape guard here (#349). A
            # DataFrame's labels are checked first, which AnnData does only in part
            # (_labelled_like_the_archive).
            def labelled(slot, values):
                if slot in ("obsm", "obsp"):
                    stored, parquet_index, names = (
                        stored_obs_names,
                        parquet_obs_index,
                        header_adata.obs_names,
                    )
                else:
                    stored, parquet_index, names = stored_var_names, None, header_adata.var_names

                def accepted(labels):
                    if _same_labels(labels, stored):
                        return True
                    other = parquet_index() if parquet_index is not None else None
                    return other is not None and _same_labels(labels, other)

                return _labelled_like_the_archive(slot, values, accepted=accepted, names=names)

            if new_uns is not None:
                header_adata.uns = dict(new_uns)
            if new_obsm is not None:
                header_adata.obsm = labelled("obsm", new_obsm)
            if new_varm is not None:
                header_adata.varm = labelled("varm", new_varm)
            if new_obsp is not None:
                header_adata.obsp = labelled("obsp", new_obsp)
            if new_varp is not None:
                header_adata.varp = labelled("varp", new_varp)

        # Every member below sre keeps its footer entry: the truncation never touches its bytes.
        # That is v2 shards, and a cell archive's x_payload / x_offsets / x_indptr -- which the
        # role == "shard" filter this replaces left out, so the guard refused every cell archive
        # (#338). Footer order is kept.
        kept_entries = [m for m in pa.members if _below_region_end(m, sre)]
        if new_obs is not None:
            # From the frame as given, like the writers do, under obs.parquet's own index -- not
            # from the header's copy, whose index anndata may have stringified.
            obs_blob = _obs_parquet_bytes(parquet_obs)
        elif pa.has_member("obs.parquet"):
            # An update_var leaves obs alone, so obs.parquet is carried over byte-for-byte.
            # Rebuilding it from header_adata.obs -- the HEADER's copy -- changed its dtypes:
            # anndata stores repeated strings in an h5ad as categoricals, so a string column of
            # obs came back as `category` from an edit that never touched obs (#338).
            obs_blob = pa.member_bytes("obs.parquet")
        else:
            obs_blob = _obs_parquet_bytes(header_adata.obs)
        if is_cell:
            # Every edit of a cell archive replaces the token, so a handle that read the archive
            # before this edit has its own edits refused (#354). The rest of manifest.json is
            # re-emitted as parsed, in the writers' serialization (encode_manifest), which gives
            # back the bytes a cellstream writer stored with only the token's value changed; an
            # archive written before the token existed gets it appended as the last key.
            manifest = json.loads(pa.member_bytes("manifest.json").decode("utf-8"))
            new_token = manifest[EDIT_TOKEN] = new_edit_token()
            manifest_blob = encode_manifest(manifest)
        else:
            # The shard layout keeps no token: its manifest is carried over byte-for-byte.
            new_token = None
            manifest_blob = pa.member_bytes("manifest.json")
        # A cell archive's header is rewritten gzip-compressed, as the cell writers write it,
        # whatever form the edited archive's header was in (docs/format.md section 7).
        metadata_blobs = [
            (
                "header.h5ad",
                "header",
                _adata_header_bytes(header_adata, mode=mode, compress=is_cell),
            ),
            ("obs.parquet", "obs", obs_blob),
            ("manifest.json", "manifest", manifest_blob),
        ]
        if pa.has_member("groups.json"):
            metadata_blobs.append(("groups.json", "groups", pa.member_bytes("groups.json")))

        # Back up the old tail (prefixed with its shard_region_end u64) for rollback. Sized through
        # the fd that reads it, never `file.stat()`: a stale-short size on a network filesystem
        # would back up a TRUNCATED tail, so a crash between here and the rewrite below would
        # recover the archive to a short one (#305). `seek(END)` returns the same number fstat
        # would, on the handle that is being opened anyway -- and unlike `_file_size` elsewhere,
        # this one IS the handle the read uses, so the path cannot be swapped between sizing it and
        # reading it. (Not a guarantee against a concurrent writer on the same inode; nothing here
        # claims one.)
        with file.open("rb") as rfh:
            size = rfh.seek(0, os.SEEK_END)
            rfh.seek(sre)
            old_tail = rfh.read(size - sre)
        tailbak = file.with_suffix(file.suffix + ".tailbak")
        with tailbak.open("wb") as bf:
            bf.write(struct.pack("<Q", sre))
            bf.write(old_tail)
            bf.flush()
            os.fsync(bf.fileno())
        # Truncate the tail and rewrite it.
        with file.open("r+b") as fh:
            fh.seek(sre)
            fh.truncate(sre)
            _finalize_tail(fh, kept_entries, metadata_blobs, sre)
            fh.flush()
            os.fsync(fh.fileno())
        tailbak.unlink(missing_ok=True)
    return new_token


def update_obs_packed(
    file, new_obs, *, unsafe_no_lock=False, expected_token=_NO_CHECK, _lock_held=False
):
    """Replace a packed archive's ``obs`` in place, keeping its rows in order: only the metadata
    tail is rewritten (docs/format.md section 2.4).

    A cell archive keeps its header mode. In ``no_obs`` mode labels are checked against
    obs.parquet's index, stored cell names when present, then anndata's string form of the index;
    a placeholder is not a cell name. The group_by guard uses obs.parquet only. The new columns
    are validated by the header write but are stored only in obs.parquet. An unknown mode raises
    :class:`~cellstream.errors.IncompatibleSchemaError` after the token check, without writing.

    Every edit of a cell archive replaces ``manifest.json``'s edit token, and returns the new one;
    a shard-layout archive keeps no token, and its edit returns None (#354).

    ``expected_token`` is the edit token the caller read -- ``manifest.json``'s ``edit_token``,
    ``None`` for an archive that has none. Given it, the edit compares it with the archive's, under
    the write lock and before writing anything, and raises
    :class:`~cellstream.errors.ArchiveChangedError` if they differ: the archive was edited, or
    written again, since the caller read it. Without it nothing is compared, as before #354, so an
    edit made from a copy of a field read before another handle edited it silently undoes that
    edit. :class:`~cellstream.CellStore`'s edits pass the token the store holds. A shard-layout
    archive refuses ``expected_token`` with ``ValueError``.
    """
    return _update_metadata_packed(
        file,
        op="update_obs",
        new_obs=new_obs,
        unsafe_no_lock=unsafe_no_lock,
        expected_token=expected_token,
        _lock_held=_lock_held,
    )


def update_header_packed(
    file,
    *,
    obs=None,
    var=None,
    uns=None,
    obsm=None,
    varm=None,
    obsp=None,
    varp=None,
    unsafe_no_lock=False,
    expected_token=_NO_CHECK,
    _lock_held=False,
):
    """Replace any subset of header.h5ad fields in place; ``None`` leaves a field as stored.

    Generalizes :func:`update_obs_packed` / :func:`update_var_packed` -- the same tail-only
    rewrite and the same obs / var contract (#349). ``uns`` / ``obsm`` / ``varm`` / ``obsp`` /
    ``varp`` live only in header.h5ad, and an edit that leaves ``obs`` alone carries obs.parquet
    over byte-for-byte. A given field replaces that slot whole: ``obsm={"X_umap": u}`` drops every
    other ``obsm`` key, so add one with ``obsm={**old_obsm, "X_umap": u}``.

    ``obsm`` / ``obsp`` rows must be in the archive's storage order (docs/format.md section 1) --
    on a grouped archive that is group order, not the order of the AnnData it was written from.
    A wrong row count is refused, and so is a DataFrame whose labels -- its index, and an obsp /
    varp frame's columns -- are not the stored names in that order. A plain array carries no
    labels, so one in another order is stored on the wrong cells, silently.

    The header mode and cell-label rules of :func:`update_obs_packed` apply. In ``no_obs`` mode
    an obsm DataFrame requires cell names in the header; removing the last one restores the
    placeholder. Carried-over frames are relabelled by position, repairing an older editor's
    placeholder labels when anndata can build names; explicitly passed frames must pass the
    label checks. Var-axis checks are unchanged.

    The edit token, ``expected_token`` and the return value are as for :func:`update_obs_packed`:
    without ``expected_token`` nothing is compared.
    """
    return _update_metadata_packed(
        file,
        op="update_header",
        new_obs=obs,
        new_var=var,
        new_uns=uns,
        new_obsm=obsm,
        new_varm=varm,
        new_obsp=obsp,
        new_varp=varp,
        unsafe_no_lock=unsafe_no_lock,
        expected_token=expected_token,
        _lock_held=_lock_held,
    )


def update_var_packed(
    file, new_var, *, unsafe_no_lock=False, expected_token=_NO_CHECK, _lock_held=False
):
    """Replace a packed archive's ``var`` in place, keeping its features in order. The edit token,
    ``expected_token`` and the return value are as for :func:`update_obs_packed`: without
    ``expected_token`` nothing is compared. The header mode is preserved, and an unknown mode
    is refused before writing, as for :func:`update_obs_packed`."""
    return _update_metadata_packed(
        file,
        op="update_var",
        new_var=new_var,
        unsafe_no_lock=unsafe_no_lock,
        expected_token=expected_token,
        _lock_held=_lock_held,
    )
