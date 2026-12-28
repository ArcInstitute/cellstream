"""header.h5ad holds var/uns/obsm/varm/obsp/varp with an empty X.

Its obs is a copy ("full") or a placeholder ("no_obs"); cell readers use obs.parquet
for obs and cell names. In "no_obs" mode, an obsm DataFrame requires the header to
keep the cell names instead of an integer placeholder, still without obs columns.
A cell archive's header is written gzip-compressed (``compress=True``).
"""

from __future__ import annotations

import functools
import io
import json
import math
import re
import sys
import warnings
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem, write_elem
from pandas.api.types import infer_dtype, is_numeric_dtype

from cellstream.errors import IncompatibleSchemaError
from cellstream.manifest import HEADER_FULL, check_header_option

# Built-in HDF5 filters keep the header readable without plugins (spec section 4.4).
_BUILTIN_COMPRESSION = {"compression": "gzip", "shuffle": True}

#: The obs.parquet footer key recording the categorical columns parquet stores as plain values,
#: which ``read_obs_parquet`` rebuilds from it (#345).
OBS_CATEGORICALS_KEY = b"cellstream.categoricals"


def permute_cell_axis_fields(obsm: dict, obsp: dict, perm) -> tuple[dict, dict]:
    """Select/reorder cell-axis annotation matrices by a row index array.

    ``perm`` may be a full permutation (a grouped write's storage order) OR a subset of rows (an
    annotated subset read) -- both are fancy-indexing. ``obsm`` entries are row-indexed (per-type
    dispatch: DataFrame/Series -> ``.iloc``; ndarray -> fancy-index; sparse -> explicit 2D
    ``v[perm, :]``; else cast-then-index); ``obsp`` (cell x cell) is indexed on BOTH axes
    (``obsp[perm, :][:, perm]`` -- the induced subgraph when ``perm`` is a subset). ``perm=None``
    returns shallow copies unchanged. Feature-axis fields (``varm``/``varp``) and ``uns`` are never
    permuted -- callers pass them through untouched."""
    import numpy as np
    import scipy.sparse as sp

    if perm is None:
        return dict(obsm), dict(obsp)

    def _perm_rows(v):
        if hasattr(v, "iloc"):  # pandas DataFrame/Series
            return v.iloc[perm]
        if sp.issparse(v):
            return v[perm, :]  # explicit 2D row-index (unambiguous across scipy spmatrix/sparray)
        if isinstance(v, np.ndarray):
            return v[perm]
        return np.asarray(v)[perm]

    return (
        {k: _perm_rows(v) for k, v in obsm.items()},
        {k: v[perm, :][:, perm] for k, v in obsp.items()},
    )


def _container_kind(v):
    """Which of ``permute_cell_axis_fields``' three dispatch arms a value belongs to. pandas is
    tested FIRST, matching ``_perm_rows``' order, so the two functions can never disagree about
    what a value is."""
    if hasattr(v, "iloc"):  # pandas DataFrame/Series
        return "pandas"
    if sp.issparse(v):
        return "sparse"
    return "ndarray"


def _concat_hint(field, key, detail):
    return (
        f"concat: {field}[{key!r}] {detail}; align it across parts or pass "
        f'annotations="drop" to merge X/obs/var/uns only.'
    )


def _require_same_keys(dicts, field):
    keys = set(dicts[0])
    for i, d in enumerate(dicts[1:], start=1):
        if set(d) != keys:
            raise ValueError(
                f"concat: {field} keys differ across parts (part 0: {sorted(keys)}, "
                f'part {i}: {sorted(d)}); align them across parts or pass annotations="drop".'
            )
    return sorted(keys)


def _require_one_kind(blocks, field, key):
    kinds = sorted({_container_kind(v) for v in blocks})
    if len(kinds) != 1:
        raise ValueError(
            _concat_hint(field, key, f"has mixed container kinds across parts {kinds}")
        )
    return kinds[0]


def _concat_obsm_key(blocks, key):
    kind = _require_one_kind(blocks, "obsm", key)
    if kind == "pandas":
        ref = blocks[0]
        for i, v in enumerate(blocks[1:], start=1):
            if hasattr(ref, "columns") != hasattr(v, "columns"):
                raise ValueError(
                    _concat_hint(
                        "obsm",
                        key,
                        f"is a Series in one part and a DataFrame in another (part {i})",
                    )
                )
            same = ref.columns.equals(v.columns) if hasattr(ref, "columns") else ref.name == v.name
            if not same:
                raise ValueError(
                    _concat_hint(
                        "obsm",
                        key,
                        f"has different columns in part {i}; pd.concat would silently NaN-fill "
                        f"the union rather than fail",
                    )
                )
        return pd.concat(blocks)
    if kind == "sparse":
        ref = blocks[0]
        for i, v in enumerate(blocks[1:], start=1):
            if v.shape[1] != ref.shape[1]:
                raise ValueError(
                    _concat_hint(
                        "obsm", key, f"has width {v.shape[1]} in part {i}, {ref.shape[1]} in part 0"
                    )
                )
        return sp.vstack(blocks, format="csr")
    arrs = [np.asarray(v) for v in blocks]
    ref = arrs[0]
    for i, v in enumerate(arrs[1:], start=1):
        if v.shape[1:] != ref.shape[1:]:
            raise ValueError(
                _concat_hint(
                    "obsm",
                    key,
                    f"has trailing shape {v.shape[1:]} in part {i}, {ref.shape[1:]} in part 0",
                )
            )
    return np.concatenate(arrs, axis=0)


def _block_diag_obsp_key(blocks, key):
    kind = _require_one_kind(blocks, "obsp", key)
    if kind == "pandas":
        raise ValueError(
            _concat_hint(
                "obsp", key, "is a pandas object; obsp must be a sparse or dense cell x cell matrix"
            )
        )
    if kind == "ndarray":
        # A key stored dense in EVERY part comes back dense, so concat(parts) equals a single write
        # of the same data (write_cell_archive round-trips a dense obsp). scipy.linalg's block_diag
        # allocates the (sum n_i)^2 output once and copies each block in; routing dense blocks
        # through sp.block_diag(...).toarray() instead measured 11.8x slower at 2.1x the peak memory
        # on 3x(2000x2000) f32, for byte-identical output (Gemini, PR #243). Imported lazily: a
        # dense obsp is rare and header.py is on the package import path.
        from scipy.linalg import block_diag as _dense_block_diag

        return _dense_block_diag(*blocks)
    return sp.block_diag(blocks, format="csr")


def concat_cell_axis_fields(obsm_dicts, obsp_dicts) -> tuple[dict, dict]:
    """Assemble N parts' cell-axis annotation matrices into one pair, in INPUT ROW ORDER (#237).

    ``obsm`` entries are row-concatenated with the same per-type dispatch
    ``permute_cell_axis_fields`` uses (pandas -> ``pd.concat``; sparse -> ``sp.vstack``; else
    ``np.concatenate``). ``obsp`` (cell x cell) is assembled **block-diagonal** -- the semantics of
    ``anndata.concat(..., pairwise=True)``: graphs computed independently per part carry no
    cross-part edges. Sparse blocks go through ``sp.block_diag``, dense ones through
    ``scipy.linalg.block_diag``; both rebase each block's row/column indices by its own offset, so
    no manual cell-offset arithmetic is needed.

    Every part must carry the SAME keys, the same container kind per key, and matching widths;
    anything else raises ``ValueError`` naming the field, key and part (require-equal, never a
    silent drop or NaN-fill). Value dtypes MAY differ and take numpy/pandas natural promotion,
    mirroring ``_widest`` for X's on-disk dtypes.

    The result is UNPERMUTED: the caller passes it to ``permute_cell_axis_fields`` to reach storage
    order. Feature-axis fields (``varm``/``varp``) are not concatenated -- all parts share ``var``,
    so the caller inherits them from part 0 after a require-equal check.
    """
    obsm_keys = _require_same_keys(obsm_dicts, "obsm") if obsm_dicts else []
    obsp_keys = _require_same_keys(obsp_dicts, "obsp") if obsp_dicts else []
    return (
        {k: _concat_obsm_key([d[k] for d in obsm_dicts], k) for k in obsm_keys},
        {k: _block_diag_obsp_key([d[k] for d in obsp_dicts], k) for k in obsp_keys},
    )


def write_header(
    adata: ad.AnnData, path: str | Path, *, mode: str = HEADER_FULL, compress: bool = False
) -> None:
    """Write var/uns/obsm/varm/obsp/varp with empty CSR X and the requested obs mode.

    ``mode="full"`` (default) keeps obs as written by AnnData. ``"no_obs"`` stores no
    obs columns and a compressed integer placeholder index, or the cell names when
    obsm contains a DataFrame (spec section 4.2). Both modes accept and refuse the same obs.

    ``compress=True``, which the cell layout's writers and editors pass, has AnnData write
    every dataset with HDF5's gzip filter, which HDF5 decodes without a plugin
    (docs/format.md section 7); scalars cannot take a filter and stay as they are, and a
    header anndata cannot write so is written uncompressed (``_write_h5ad``). The default,
    the shard layout's header, compresses nothing but a ``"no_obs"`` header's placeholder
    obs and empty X, which take gzip and shuffle in both cases.

    ``obsp``/``varp`` (pairwise graphs) are serialized when non-empty (Bucket 3).
    With ``mode="full"`` and ``compress=False``, a no-graph header is byte-identical
    to the pre-Bucket-3 output — anndata writes no ``obsp``/``varp`` groups for empty
    ``OverloadedDict``s.
    The cell-axis ``obsp`` is expected to already be in partition order: the caller
    permutes it (in-memory grouped writes via ``adata[perm].copy()``; grouped path
    writes via ``_write_permuted_metadata``). ``layers``/``.raw`` are still written
    separately by the multi-matrix writer, not here.
    """
    check_header_option(mode)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if mode == HEADER_FULL:
        _write_h5ad(_header_adata(adata, adata.obs.copy()), path, compress=compress)
        return

    # Have AnnData write a whole header first, so both modes apply the installed anndata's
    # validation, of obs too, and its string-to-categorical conversion (spec section 4.2).
    # Copying every element but obs and X preserves their version-specific encodings and
    # attributes, and their filters.
    tmp = path.with_name(path.name + ".full.tmp")
    try:
        h = _write_validating_header(adata, tmp, compress=compress)
        _write_without_obs(h, tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_without_obs(h: ad.AnnData, full: Path, path: Path) -> None:
    """Write to ``path`` the ``"no_obs"`` form of the header ``h``, which is in ``full``."""
    try:
        with h5py.File(full, "r") as src, h5py.File(path, "w") as dst:
            dst.attrs.update(src.attrs)
            for name in src:
                if name not in ("obs", "X"):
                    src.copy(src[name], dst, name=name)
            write_elem(
                dst,
                "X",
                sp.csr_matrix((h.n_obs, h.n_vars), dtype="float32"),
                dataset_kwargs=_BUILTIN_COMPRESSION,
            )
            # AnnData checks obsm DataFrame labels against obs_names when reading, so
            # those headers must retain names even though readers use obs.parquet for obs.
            obs_frame = pd.DataFrame(
                index=h.obs_names
                if any(isinstance(v, pd.DataFrame) for v in h.obsm.values())
                else pd.RangeIndex(h.n_obs)
            )
            write_elem(dst, "obs", obs_frame, dataset_kwargs=_BUILTIN_COMPRESSION)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _header_adata(adata: ad.AnnData, obs: pd.DataFrame) -> ad.AnnData:
    """The AnnData of ``adata``'s header, with the given ``obs`` and an empty X."""
    h = ad.AnnData(
        X=sp.csr_matrix((adata.n_obs, adata.n_vars), dtype="float32"),
        obs=obs,
        var=adata.var.copy(),
        uns=dict(adata.uns),
        obsm=dict(adata.obsm),
        varm=dict(adata.varm),
    )
    # Attach obsp/varp only when non-empty, so a no-graph, uncompressed full-mode header
    # stays byte-identical to the pre-Bucket-3 output on every anndata version (passing
    # an empty dict to the constructor can still materialize an empty group).
    for k, v in adata.obsp.items():
        h.obsp[k] = v
    for k, v in adata.varp.items():
        h.varp[k] = v
    return h


def _write_validating_header(adata: ad.AnnData, path: Path, *, compress: bool) -> ad.AnnData:
    """Write the header a ``"no_obs"`` one is copied from, and return its AnnData. This raises
    if and only if writing the full header does, and the same error.

    Writing obs itself can take minutes: anndata sorts the distinct values of every text column
    in natural order (#373). ``_obs_stand_in`` takes its place, and if that cannot be written,
    obs itself decides.
    """
    try:
        h = _header_adata(adata, _obs_stand_in(adata.obs))
        _write_h5ad(h, path, compress=compress)
        return h
    except Exception:
        pass
    h = _header_adata(adata, adata.obs.copy())
    _write_h5ad(h, path, compress=compress)
    return h


def _obs_stand_in(obs: pd.DataFrame) -> pd.DataFrame:
    """``obs`` with a constant of the same dtype for each column whose values cannot make
    anndata refuse it. The constant takes the column's path through anndata, so the installed
    version's rules on names and dtypes still apply.

    Replaced are the numeric and boolean columns, which anndata judges by dtype, and the text
    columns that it turns into categoricals and whose values it can write. Text with all values
    distinct stays, because anndata writes it as strings, which has rules of its own (0.12
    refuses pandas' ``string`` dtype there). So does a column named like the index, which anndata
    compares with the index, and one whose name starts with ``/``, which anndata before 0.13
    can store outside obs, in what the finished header keeps.
    """
    stand_in = obs.copy(deep=False)
    for i, name in enumerate(obs.columns):
        col = stand_in.iloc[:, i]
        if name == obs.index.name or str(name).startswith("/"):
            continue
        if infer_dtype(col) == "string":  # anndata's own test for a text column
            if (
                len(col) > 1  # with one row the constant would not become a categorical
                and (col.dtype == object or _writes_categories_as_objects())
                and _becomes_categorical(col)
                and _is_writable_text(col)
            ):
                stand_in.isetitem(i, pd.Series("", index=obs.index, dtype=col.dtype))
        elif is_numeric_dtype(col.dtype):
            stand_in.isetitem(i, pd.Series(0, index=obs.index, dtype=col.dtype))
    return stand_in


def _becomes_categorical(col: pd.Series) -> bool:
    """anndata turns a text column into a categorical if a value is missing or repeated. The
    first rows of most columns show it, which saves hashing the rest."""
    return any(part.isna().any() or not part.is_unique for part in (col.iloc[:1000], col))


@functools.cache
def _writes_categories_as_objects() -> bool:
    """Whether the installed anndata writes a categorical's text as objects whatever its dtype.
    Before 0.12.8 it writes the array pandas holds, and for a dtype other than object that
    changes when it sorts the categories, so there a constant can take another path."""
    with h5py.File(io.BytesIO(), "w") as f:
        try:
            write_elem(f, "text", pd.Categorical(pd.array(["a"], dtype="string")))
        except Exception:  # it refuses that array
            return False
        return isinstance(f.get("text/categories"), h5py.Dataset)


def _is_writable_text(col: pd.Series) -> bool:
    """No value of a text column can make anndata fail to write it as a categorical. h5py refuses
    an embedded NUL and text that is not UTF-8, such as a lone surrogate. anndata's natural sort
    can raise on a number it cannot convert to int: one with more digits than Python converts, or
    one with digits other than 0-9 that natsort does not know."""
    import pyarrow as pa
    import pyarrow.compute as pc

    try:
        text = pa.array(col.array, type=pa.large_string(), from_pandas=True)
        text.validate(full=True)  # Arrow-backed text need not be UTF-8
    except (UnicodeEncodeError, pa.ArrowException):
        return False
    if pc.any(pc.match_substring(text, "\0")).as_py():
        return False
    number = r"[^\D0-9]"
    suspect = pc.invert(pc.string_is_ascii(text))
    max_digits = sys.get_int_max_str_digits()  # 0: no limit
    if max_digits:
        number += rf"|\d{{{max_digits + 1}}}"
        suspect = pc.or_(suspect, pc.greater(pc.binary_length(text), max_digits))
    return not any(re.search(number, value) for value in text.filter(suspect).to_pylist())


def _write_h5ad(h: ad.AnnData, path: Path, *, compress: bool) -> None:
    """``h.write_h5ad(path)``; if ``compress``, first tried with ``compression="gzip"``, which
    anndata applies to every dataset but the scalars and null datasets HDF5 cannot filter.

    gzip at h5py's default level, 4: level 9 saved under 0.2% of a 36,601-gene header and took
    up to five times as long to write. No shuffle: anndata (0.12.19 through 0.14.0) passes it
    on to a string scalar such as an uns entry, which h5py refuses ("Scalar datasets don't
    support chunk/filter options"); it saved at most 0.7% of that header. anndata passes even
    ``compression`` on to a zero-dimensional structured array in uns (TypeError), and h5py on
    an HDF5 built without zlib has no gzip (ValueError, Gemini). A header that cannot be
    written compressed is written uncompressed, as before 0.13.1, rather than not at all. A
    write that fails uncompressed too raises that error.
    """
    if compress:
        try:
            h.write_h5ad(path, compression="gzip")
            return
        except (TypeError, ValueError):
            pass
    h.write_h5ad(path)


def read_header_obs(path: str | Path) -> pd.DataFrame:
    import h5py

    with h5py.File(str(path), "r") as f:
        return read_elem(f["obs"])


def read_header_var(path: str | Path) -> pd.DataFrame:
    import h5py

    with h5py.File(str(path), "r") as f:
        return read_elem(f["var"])


def read_header_full(path: str | Path) -> ad.AnnData:
    """Return the full header AnnData (X empty)."""
    return ad.read_h5ad(str(path))


#: The most the record may hold. The parquet footer is one Thrift message, and pyarrow -- so
#: pd.read_parquet too -- refuses to read a footer string longer than 100 MB, so an unbounded
#: record could leave obs.parquet unreadable by anything (codex).
_MAX_RECORD_BYTES = 16 * 2**20

#: How an infinite float category is spelled in the record: JSON numbers cannot be infinite.
_INFINITIES = {"Infinity": math.inf, "-Infinity": -math.inf}


def _categoricals_record(obs: pd.DataFrame) -> bytes | None:
    """The ``OBS_CATEGORICALS_KEY`` record for ``obs``, or None if there is nothing to record.

    It holds the categorical columns parquet stores as plain values, by column name: each one's
    categories -- in order, unused ones included -- and whether they are ordered. pyarrow keeps a
    pandas Categorical through parquet when its categories are strings or bytes. For integer,
    float or boolean categories it stores the column's values and drops the categories, so
    ``pd.read_parquet`` returns int64 (float64 once a value is missing, which merges integers that
    collide as float64, such as 2**53 and 2**53 + 1), float64 or object (#345).

    A column that would take the record past ``_MAX_RECORD_BYTES`` is left out with a warning,
    and reads back as plain values, as every such column did before the record existed.
    """
    record, size = {}, 0
    for name, dtype in obs.dtypes.items():
        if not (isinstance(dtype, pd.CategoricalDtype) and dtype.categories.dtype.kind in "iufb"):
            continue
        categories = [
            ("Infinity" if c > 0 else "-Infinity") if isinstance(c, float) and math.isinf(c) else c
            for c in dtype.categories.tolist()
        ]
        entry = {"categories": categories, "ordered": bool(dtype.ordered)}
        cost = len(json.dumps({str(name): entry}, allow_nan=False))
        if size + cost > _MAX_RECORD_BYTES:
            warnings.warn(
                f"obs column {name!r} has {len(categories)} categories, too many for obs.parquet "
                f"to record (more than {_MAX_RECORD_BYTES} bytes), so it will read back as plain "
                "values rather than as a categorical.",
                UserWarning,
                stacklevel=3,
            )
            continue
        record[str(name)] = entry
        size += cost
    return json.dumps(record, allow_nan=False).encode() if record else None


def write_obs_parquet(obs: pd.DataFrame, path: str | Path) -> None:
    """Atomic write of obs as zstd parquet.

    A categorical with integer, float or boolean categories would read back as plain values, so
    those columns are recorded in the footer under ``OBS_CATEGORICALS_KEY`` for
    ``read_obs_parquet`` to rebuild (#345). An obs without one is written exactly as before.
    (Parquet keeps a string or bytes categorical itself; datetime and timedelta ones are not
    recorded, and anndata cannot write them to header.h5ad anyway.)
    """
    import os

    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    record = _categoricals_record(obs)
    if record is None:
        obs.to_parquet(tmp, compression="zstd", index=True)
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq

        # What obs.to_parquet does -- Table.from_pandas (pandas 3.1 filtering the deprecation
        # pyarrow triggers on timezone-aware data), df.attrs under PANDAS_ATTRS, write_table --
        # plus the one footer key it has no way to take.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                r"(Series|DatetimeIndex)\.values returning an ndarray that drops timezone",
            )
            table = pa.Table.from_pandas(obs, preserve_index=True)
        meta = dict(table.schema.metadata)
        if obs.attrs:
            meta[b"PANDAS_ATTRS"] = json.dumps(obs.attrs).encode()
        meta[OBS_CATEGORICALS_KEY] = record
        pq.write_table(table.replace_schema_metadata(meta), tmp, compression="zstd")
    os.replace(tmp, path)


def read_obs_parquet(source, columns=None) -> pd.DataFrame:
    """Read an obs.parquet -- a path, or a seekable binary file -- as ``pd.read_parquet`` does,
    then rebuild each categorical ``write_obs_parquet`` recorded: the stored values, with the
    recorded categories in their order, as the type the values are stored as (#345).

    ``columns`` is ``pd.read_parquet``'s: None reads every column, [] the index alone. A file
    without the record -- every obs.parquet written before it existed -- reads exactly as before.
    """
    import pyarrow.parquet as pq

    recorded = _recorded_categoricals(pq.read_schema(_rewound(source)))
    obs = pd.read_parquet(_rewound(source), columns=columns)
    by_name = {str(c): c for c in obs.columns}
    wanted = [name for name in recorded if name in by_name]
    if wanted:
        table = pq.read_table(_rewound(source), columns=wanted)
        for name in wanted:
            obs[by_name[name]] = _rebuilt_categorical(table.column(name), recorded[name], name)
    return obs


def read_obs_parquet_index(source) -> pd.Index:
    """``read_obs_parquet(source).index``, read without the columns (``columns=[]``).

    pyarrow before 26 reads a table of no column as zero rows when the index is kept only as
    pandas metadata -- a RangeIndex written with ``index=None``, which no cellstream writer does --
    so an index read alone came back EMPTY there. One shorter than the file is read again, whole.
    """
    import pyarrow.parquet as pq

    index = read_obs_parquet(source, columns=[]).index
    if len(index) != pq.read_metadata(_rewound(source)).num_rows:
        index = read_obs_parquet(source).index
    return index


def _rewound(source):
    # A file is read several times, each from its start; a path is simply reopened.
    if hasattr(source, "seek"):
        source.seek(0)
    return source


def _recorded_categoricals(schema) -> dict:
    """The ``OBS_CATEGORICALS_KEY`` record, checked against the file's schema; {} without one."""
    import pyarrow as pa

    raw = (schema.metadata or {}).get(OBS_CATEGORICALS_KEY)
    if raw is None:
        return {}
    where = f"obs.parquet's {OBS_CATEGORICALS_KEY.decode()} record"
    try:
        recorded = json.loads(raw)
    except ValueError as e:
        raise IncompatibleSchemaError(f"{where} is not JSON: {e}") from e
    if not isinstance(recorded, dict):
        raise IncompatibleSchemaError(f"{where} is not a JSON object.")
    for name, entry in recorded.items():
        if not (
            isinstance(entry, dict)
            and isinstance(entry.get("categories"), list)
            and isinstance(entry.get("ordered"), bool)
        ):
            raise IncompatibleSchemaError(
                f"{where} for column {name!r} is not an object with a 'categories' list and a "
                "boolean 'ordered'."
            )
        if name not in schema.names:
            raise IncompatibleSchemaError(f"{where} names a column the file lacks: {name!r}.")
        stored = schema.field(name).type
        if pa.types.is_dictionary(stored):  # a pyarrow that keeps the dictionary on its own
            stored = stored.value_type
        if not (
            pa.types.is_integer(stored)
            or pa.types.is_floating(stored)
            or pa.types.is_boolean(stored)
        ):
            raise IncompatibleSchemaError(
                f"{where} names column {name!r}, which is stored as {stored}, not as integer, "
                "float or boolean values."
            )
    return recorded


def _rebuilt_categorical(values, entry: dict, name: str) -> pd.Categorical:
    """The Categorical a recorded column was written from: its stored ``values`` (an Arrow
    column, null where missing) coded against the ``entry``'s categories."""
    import pyarrow as pa
    import pyarrow.compute as pc

    where = f"obs.parquet column {name!r}"
    if pa.types.is_dictionary(values.type):
        # No pyarrow to date reads an integer, float or boolean column back as a dictionary. One
        # that did could not restore the unused categories or their order: only the record has.
        values = values.cast(values.type.value_type)
    recorded = entry["categories"]
    if pa.types.is_floating(values.type):
        recorded = [_INFINITIES.get(c, c) if isinstance(c, str) else c for c in recorded]
    # Checked before Arrow sees them, which converts 1.5 to an int64 1 without a word.
    if pa.types.is_boolean(values.type):
        typed = all(isinstance(c, bool) for c in recorded)
    elif pa.types.is_integer(values.type):
        typed = all(isinstance(c, int) and not isinstance(c, bool) for c in recorded)
    else:
        typed = all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in recorded)
    try:
        if not typed:
            raise TypeError("a category of another type")
        categories = pa.array(recorded, type=values.type)
        if categories.to_pylist() != recorded:
            raise ValueError("a category the type cannot hold exactly")
    except (TypeError, ValueError, pa.ArrowInvalid, OverflowError) as e:
        raise IncompatibleSchemaError(
            f"{where}: its recorded categories are not {values.type} values ({e})."
        ) from e
    codes = pc.index_in(values, value_set=categories)
    # A value missing from the categories would otherwise become a missing value, silently.
    if codes.null_count != values.null_count:
        raise IncompatibleSchemaError(
            f"{where} holds a value that is not one of its recorded categories."
        )
    try:
        return pd.Categorical.from_codes(
            codes.fill_null(-1).to_numpy(),
            categories=pd.Index(categories.to_numpy(zero_copy_only=False)),
            ordered=entry["ordered"],
        )
    except ValueError as e:  # a category recorded twice
        raise IncompatibleSchemaError(f"{where}: {e}") from e


def write_var_parquet(var: pd.DataFrame, path: str | Path) -> None:
    """Atomic write of a matrix family's var as zstd parquet (index preserved)."""
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    var.to_parquet(tmp, compression="zstd", index=True)
    os.replace(tmp, path)


def read_var_parquet(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def write_modality_meta(adata: ad.AnnData, path: str | Path, *, perm=None) -> None:
    """Atomic empty-X h5ad holding a modality's full obs + obsm/varm/uns + obsp/varp.

    The modality's X lives in its shard family and its var in the parquet sidecar,
    so those are not duplicated here; everything else on the cell/feature axes is.
    Written next to that family's shards as its metadata sidecar.

    ``perm``, when given, is the cell-axis row permutation the archive's shared
    partition applies to every family (e.g. from a ``group_by`` write). Cell-axis
    fields are reordered so sidecar row i lines up with the family's on-disk shard
    row i: ``obs`` and ``obsm`` are row-permuted (per-type dispatch: DataFrame/
    Series -> ``.iloc``, ndarray/sparse -> fancy-index, else cast-then-index) and
    ``obsp`` (cell×cell) is permuted on BOTH axes (``obsp[perm][:, perm]``).
    ``varm``/``varp`` (feature axis) and ``uns`` (global) are never permuted.
    ``perm=None`` (default) applies no permutation.

    Backstops the writer's per-modality pre-flight: rejects a modality's own
    ``.raw`` here too (obsp/varp ARE stored — Bucket 3), so it is never silently
    dropped even if a caller skips the pre-flight (mirrors ``write_header``).
    """
    _reject_unsupported_modality_fields(adata)
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    obs = adata.obs.iloc[perm].copy() if perm is not None else adata.obs.copy()
    obsm, obsp = permute_cell_axis_fields(dict(adata.obsm), dict(adata.obsp), perm)
    meta = ad.AnnData(
        X=sp.csr_matrix((adata.n_obs, adata.n_vars), dtype="float32"),
        obs=obs,
        var=pd.DataFrame(index=adata.var_names),
        uns=dict(adata.uns),
        obsm=obsm,
        varm=dict(adata.varm),
    )
    # Attach obsp/varp only when non-empty (no empty groups on any anndata version).
    for k, v in obsp.items():
        meta.obsp[k] = v
    for k, v in adata.varp.items():
        meta.varp[k] = v
    tmp = path.with_suffix(path.suffix + ".tmp")
    meta.write_h5ad(tmp)
    os.replace(tmp, path)


def read_modality_meta(path: str | Path) -> ad.AnnData:
    return ad.read_h5ad(str(path))


def _reject_unsupported_modality_fields(adata: ad.AnnData) -> None:
    """Raise if a modality carries a field the archive cannot store: its own
    ``.raw`` (deferred). ``obsp``/``varp`` ARE stored (Bucket 3)."""
    if adata.raw is not None:
        raise ValueError(
            "a modality's own .raw is not supported (deferred); clear it "
            "(del modality.raw) before writing or file a feature request."
        )
