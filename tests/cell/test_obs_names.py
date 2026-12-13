"""``CellStore.obs_names`` / ``var_names`` and ``AnnDataView.obs_names``.

``obs_names`` used to raise ``RuntimeError`` until ``store.obs`` had been read, and again after
every metadata edit, which reloads the store and drops its cached ``obs``; ``AnnDataView.obs_names``
loaded the whole ``obs`` instead. It now reads obs.parquet's index -- through the reader ``obs``
uses, without its columns but where pyarrow before 26 needs them -- so it is ``store.obs.index``,
identical in dtype and name, without loading ``obs``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import cellstream
from cellstream.cell.archive_writer import CellArchiveWriter
from cellstream.cell.reader import open_cell
from cellstream.cell.writer import write_cell_archive
from cellstream.packed.reader import PackedArchive
from tests.cell.conftest import make_cell_adata


def _one_shot(tmp_path):
    p = tmp_path / "one_shot.csad"
    write_cell_archive(make_cell_adata(annotations=True), p)
    return p


def _grouped(tmp_path):
    # Storage order is group order, not the AnnData's: obs_names must follow storage order.
    p = tmp_path / "grouped.csad"
    write_cell_archive(make_cell_adata(), p, group_by="target_gene", reference=["t00"])
    return p


def _push(tmp_path, index):
    a = make_cell_adata()
    p = tmp_path / "push.csad"
    w = CellArchiveWriter(p, n_vars=a.n_vars, codec="pfordelta", value_dtype="uint16")
    w.add_block(a.X)
    w.finalize(obs=a.obs.set_axis(index), var=a.var)
    return p


_ARCHIVES = {
    "write_cell_archive": _one_shot,
    "write_cell_archive-grouped": _grouped,
    # The push writer keeps the index it is given; a default integer one is stored as int64.
    "push-int64": lambda t: _push(t, pd.RangeIndex(240)),
    "push-named-int64": lambda t: _push(t, pd.Index(np.arange(240) * 3, name="cell_id")),
    "push-float64": lambda t: _push(t, pd.Index(np.arange(240) + 0.5)),
    "push-categorical": lambda t: _push(t, pd.CategoricalIndex([f"c{i}" for i in range(240)])),
}


@pytest.fixture(params=sorted(_ARCHIVES))
def archive(request, tmp_path):
    return _ARCHIVES[request.param](tmp_path)


def _obs_reads(monkeypatch):
    """Record the ``columns`` of every obs.parquet read -- the reader's ``obs`` and
    ``read_obs_parquet_index`` both go through ``read_obs_parquet`` -- and every member read
    whole through PackedArchive.member_bytes."""
    import cellstream.cell.reader as reader
    import cellstream.header as header

    reads = {"columns": [], "members": []}
    real_read, real_bytes = header.read_obs_parquet, PackedArchive.member_bytes

    def read_obs_parquet(source, columns=None):
        reads["columns"].append(columns)
        return real_read(source, columns=columns)

    def member_bytes(self, name):
        reads["members"].append(name)
        return real_bytes(self, name)

    monkeypatch.setattr(header, "read_obs_parquet", read_obs_parquet)
    monkeypatch.setattr(reader, "read_obs_parquet", read_obs_parquet)
    monkeypatch.setattr(PackedArchive, "member_bytes", member_bytes)
    return reads


def test_obs_names_on_a_fresh_store_is_obs_index_without_loading_obs(archive, monkeypatch):
    reads = _obs_reads(monkeypatch)
    store = open_cell(archive)
    try:
        names = store.obs_names
        assert store.obs_names is names  # read once, then kept
        assert reads["columns"] == [[]]  # the index alone, no column
        assert "obs.parquet" not in reads["members"]  # through a window, not a copy of it
        assert store._obs is None  # obs was not loaded
        assert names.identical(store.obs.index)  # dtype and name included
        assert store._obs_names is None  # loading obs let the read go ...
        assert store.obs_names is store.obs.index  # ... for obs's own index
    finally:
        store.close()


def test_obs_names_after_an_edit_is_obs_index(archive):
    other = open_cell(archive)
    try:
        new_obs = other.obs.copy()  # from another handle, so this store never loads obs
    finally:
        other.close()
    new_obs["qc_pass"] = np.arange(len(new_obs)) % 2 == 0
    store = open_cell(archive)
    try:
        before = store.obs_names
        store.update_obs(new_obs)  # reloads the store, dropping its cached names with obs
        assert store._obs is None and store._obs_names is None
        names = store.obs_names  # raised RuntimeError here before
        assert store._obs is None
        assert names.identical(store.obs.index)
        assert names.identical(before)  # an obs edit renames no cell
    finally:
        store.close()


def test_view_obs_names_does_not_load_obs(archive):
    store = open_cell(archive)
    try:
        view = store.to_anndata()
        names = view.obs_names
        assert store._obs is None
        assert names.identical(store.obs.index)
    finally:
        store.close()


def test_push_archive_obs_names_are_obs_parquet_s_not_read_h5ad_s(tmp_path):
    """As the docstring says: the push writer stores a default integer index as int64, which
    obs_names returns, while cellstream.read_h5ad's AnnData names the same cells '0', '1', ..."""
    p = _push(tmp_path, pd.RangeIndex(240))
    store = open_cell(p)
    try:
        assert store.obs_names.dtype == np.int64
        assert list(store.obs_names[:3]) == [0, 1, 2]
    finally:
        store.close()
    assert list(cellstream.read_h5ad(p).obs_names[:3]) == ["0", "1", "2"]


def _parquet_forms():
    """obs.parquet files as each writer stores them -- (name, writer) pairs, a writer taking
    (obs, path)."""
    from cellstream.header import write_obs_parquet
    from tests._archive_helpers import write_obs_parquet_before_345

    def pandas_default(obs, path):  # index=None: a RangeIndex is kept as metadata, no column
        obs.to_parquet(path, compression="zstd")

    n = 6
    cols = {"a": np.arange(n)}
    with_record = {**cols, "k": pd.Categorical.from_codes([0, 1, 1, 0, -1, 1], [10, 20])}
    return {
        "write_obs_parquet-RangeIndex": (write_obs_parquet, pd.DataFrame(cols)),
        "write_obs_parquet-categoricals-record": (write_obs_parquet, pd.DataFrame(with_record)),
        "before-345-categorical-column": (write_obs_parquet_before_345, pd.DataFrame(with_record)),
        "pandas-metadata-RangeIndex": (pandas_default, pd.DataFrame(cols)),
        "pandas-metadata-RangeIndex-named-stepped": (
            pandas_default,
            pd.DataFrame(cols, index=pd.RangeIndex(10, 10 + 3 * n, 3, name="cell")),
        ),
        "MultiIndex": (
            write_obs_parquet,
            pd.DataFrame(cols, index=pd.MultiIndex.from_arrays([list("aabbcc"), range(n)])),
        ),
        "int-CategoricalIndex-with-missing": (
            write_obs_parquet,
            pd.DataFrame(cols, index=pd.CategoricalIndex([1, 2, 3, 4, 5, np.nan])),
        ),
    }


def _index_only_reads_drop_rows(monkeypatch):
    """pyarrow before 26: a parquet read of no column returns zero rows when the index is kept
    only as pandas metadata, so ``pd.read_parquet(columns=[])`` gives an EMPTY index (measured on
    pyarrow 25.0.1 with pandas 2.3.3 and 3.0.6; 26.0.1 reads it right). Simulated here for every
    index-only read, so the fallback runs on any pyarrow."""
    real = pd.read_parquet

    def read_parquet(source, columns=None, **kwargs):
        out = real(source, columns=columns, **kwargs)
        return out.iloc[:0] if columns == [] else out

    monkeypatch.setattr(pd, "read_parquet", read_parquet)


@pytest.mark.parametrize("pyarrow_25", [False, True], ids=["as-read", "pyarrow-25-read"])
@pytest.mark.parametrize("form", sorted(_parquet_forms()))
def test_obs_parquet_index_read_alone_is_the_full_read_s(tmp_path, monkeypatch, form, pyarrow_25):
    """obs_names reads ``read_obs_parquet_index``: its index must be identical to the full read's
    over every way an obs.parquet stores one -- a stored RangeIndex, one kept as pandas metadata
    (which no cellstream writer stores: write_obs_parquet has always passed index=True), a
    MultiIndex, a file with the categoricals record and one written before it, and an index whose
    read-back is lossy (integer categories with a missing value come back as float64 either way)
    -- also where pyarrow reads a table of no column as zero rows (codex)."""
    from cellstream.header import read_obs_parquet, read_obs_parquet_index

    write, obs = _parquet_forms()[form]
    p = tmp_path / "obs.parquet"
    write(obs, p)
    full = read_obs_parquet(p).index
    if pyarrow_25:
        _index_only_reads_drop_rows(monkeypatch)
    assert read_obs_parquet_index(p).identical(full)


def _push_with_a_metadata_index(tmp_path, monkeypatch):
    """A push archive whose obs.parquet keeps its RangeIndex only as pandas metadata -- what
    ``to_parquet(index=None)`` writes. No cellstream writer does; another tool's could."""
    import pyarrow.parquet as pq

    import cellstream.header

    def write_obs_parquet(obs, path):  # the writer's obs.iloc[perm] holds 0..239 as int64
        obs.set_axis(pd.RangeIndex(len(obs)), axis="index").to_parquet(path, compression="zstd")

    with monkeypatch.context() as m:
        m.setattr(cellstream.header, "write_obs_parquet", write_obs_parquet)
        p = _push(tmp_path, pd.RangeIndex(240))
    with PackedArchive(p)._member_window("obs.parquet") as w:
        (index,) = pq.read_schema(w).pandas_metadata["index_columns"]
    assert isinstance(index, dict) and index["kind"] == "range"  # the case: no index column
    return p


@pytest.mark.parametrize("pyarrow_25", [False, True], ids=["as-read", "pyarrow-25-read"])
def test_obs_names_of_an_index_kept_as_parquet_metadata(tmp_path, monkeypatch, pyarrow_25):
    p = _push_with_a_metadata_index(tmp_path, monkeypatch)
    if pyarrow_25:
        _index_only_reads_drop_rows(monkeypatch)
    store = open_cell(p)
    try:
        names = store.obs_names
        assert len(names) == store.n_obs == 240  # read alone it came back empty on pyarrow 25
        assert names.identical(store.obs.index)
    finally:
        store.close()


def test_var_names_is_var_index(archive):
    store = open_cell(archive)
    try:
        assert store.var_names.identical(store.var.index)
        assert list(store.to_anndata().var_names) == list(store.var.index)
    finally:
        store.close()
