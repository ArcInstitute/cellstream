"""Header modes on every cell writer (header-obs spec sections 3 and 4)."""

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata.io import read_elem

from cellstream import write_sharded
from cellstream.cell import CellArchiveWriter, concat_cell_archives, open_cell
from cellstream.cell.writer import write_cell_archive
from cellstream.packed.reader import PackedArchive


def _adata():
    x = sp.csr_matrix(np.arange(120, dtype=np.uint16).reshape(12, 10) % 7)
    return ad.AnnData(
        X=x,
        obs=pd.DataFrame(
            {"grp": ["b", "a", "c"] * 4, "score": np.arange(12)},
            index=pd.Index([f"BC{i:05d}" for i in range(12)], name="barcode"),
        ),
        var=pd.DataFrame(index=[f"g{i}" for i in range(10)]),
    )


def _header_obs(path):
    pa = PackedArchive(path)
    with pa._member_window("header.h5ad") as window, h5py.File(window, "r") as f:
        obs = f["obs"]
        return np.asarray(read_elem(obs[obs.attrs["_index"]])), list(obs.attrs["column-order"])


def _write_adata(tmp_path, adata, **kw):
    out = kw.pop("out_path", tmp_path / "adata.csad")
    write_cell_archive(adata, out, **kw)
    return out


def _write_h5ad_path(tmp_path, adata, **kw):
    source = tmp_path / "source.h5ad"
    adata.write_h5ad(source)
    out = kw.pop("out_path", tmp_path / "h5ad.csad")
    write_cell_archive(source, out, **kw)
    return out


def _write_csad(tmp_path, adata, **kw):
    source = tmp_path / "source.csad"
    write_cell_archive(adata, source)
    out = kw.pop("out_path", tmp_path / "reencoded.csad")
    write_cell_archive(source, out, **kw)
    return out


def _write_sharded_cell(tmp_path, adata, **kw):
    out = kw.pop("out_path", tmp_path / "routed.csad")
    write_sharded(adata, out, layout="cell", **kw)
    return out


def _write_push(tmp_path, adata, **kw):
    out = kw.pop("out_path", tmp_path / "push.csad")
    with CellArchiveWriter(out, n_vars=adata.n_vars, value_dtype=adata.X.dtype, **kw) as writer:
        writer.add_block(adata.X)
        writer.finalize(obs=adata.obs, var=adata.var)
    return out


def _write_concat(tmp_path, adata, **kw):
    parts = []
    for i, part in enumerate((adata[:6], adata[6:])):
        p = tmp_path / f"part{i}.csad"
        write_cell_archive(part.copy(), p)
        parts.append(p)
    out = kw.pop("out_path", tmp_path / "concat.csad")
    concat_cell_archives(parts, out, **kw)
    return out


WRITERS = [
    pytest.param(_write_adata, id="write_cell_archive"),
    pytest.param(_write_h5ad_path, id="write_cell_archive_h5ad_path"),
    pytest.param(_write_csad, id="write_cell_archive_csad"),
    pytest.param(_write_sharded_cell, id="write_sharded_cell"),
    pytest.param(_write_push, id="CellArchiveWriter"),
    pytest.param(_write_concat, id="concat_cell_archives"),
]


def _assert_header_mode(path, mode):
    index, columns = _header_obs(path)
    with open_cell(path) as store:
        assert store.manifest["header"] == mode
        keys = list(store.manifest)
        assert keys.index("header") == keys.index("indices_canonical") + 1
        if mode == "no_obs":
            assert columns == []
            assert index.dtype == np.dtype("int64")
            np.testing.assert_array_equal(index, np.arange(store.n_obs))
        else:
            np.testing.assert_array_equal(index, store.obs.index)
            assert columns == list(store.obs.columns)


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("mode", ["no_obs", "full"])
def test_every_writer_records_and_writes_the_header_mode(tmp_path, writer, mode):
    a = _adata()
    path = writer(tmp_path, a, header=mode)
    _assert_header_mode(path, mode)
    with open_cell(path) as store:
        pd.testing.assert_frame_equal(store.obs, a.obs)


@pytest.mark.parametrize("writer", WRITERS)
def test_every_writer_defaults_to_no_obs(tmp_path, writer):
    """The default itself (spec section 3): every writer with `header` omitted -- concat's parts
    and the re-encode's source included -- stores a no_obs header. (codex: with the defaults
    reverted to "full", every other test in this module still passed.)"""
    a = _adata()
    path = writer(tmp_path, a)
    _assert_header_mode(path, "no_obs")
    with open_cell(path) as store:
        pd.testing.assert_frame_equal(store.obs, a.obs)


def test_write_sharded_header_none_is_the_cell_default(tmp_path):
    a = _adata()
    path = tmp_path / "none.csad"
    write_sharded(a, path, layout="cell", header=None)
    _assert_header_mode(path, "no_obs")


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("bad", ["none", True, None, "NO_OBS"])
def test_a_bad_header_value_raises_before_anything_is_written(tmp_path, writer, bad):
    if writer is _write_sharded_cell and bad is None:
        pytest.skip("write_sharded accepts None as its layout default")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    with pytest.raises(ValueError, match="'no_obs'.*'full'"):
        writer(tmp_path, _adata(), out_path=out_dir / "out.csad", header=bad)
    assert list(out_dir.iterdir()) == []


def test_write_sharded_shard_layout_keeps_its_full_header(tmp_path):
    a = _adata()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    with pytest.raises(ValueError) as exc:
        write_sharded(a, out_dir / "bad.shad", layout="shard", header="no_obs")
    assert str(exc.value) == (
        "header='no_obs' applies to layout='cell' only; layout='shard' reads obs from its header"
    )
    assert list(out_dir.iterdir()) == []
    for mode in (None, "full"):
        path = out_dir / f"{mode}.shad"
        write_sharded(a, path, layout="shard", header=mode, n_shards=1, n_workers=1)
        assert "header" not in PackedArchive(path).manifest
        index, columns = _header_obs(path)
        np.testing.assert_array_equal(index, a.obs_names)
        assert columns == list(a.obs.columns)


def test_output_mode_is_the_option_not_the_input(tmp_path):
    a = _adata()
    parts = []
    for mode, part in zip(("no_obs", "full"), (a[:6], a[6:]), strict=True):
        path = tmp_path / f"{mode}.csad"
        write_cell_archive(part.copy(), path, header=mode)
        parts.append(path)
    for mode in ("no_obs", "full"):
        path = tmp_path / f"concat-{mode}.csad"
        concat_cell_archives(parts, path, header=mode)
        _assert_header_mode(path, mode)
        with open_cell(path) as store:
            pd.testing.assert_frame_equal(store.obs, a.obs)
    path = tmp_path / "reencoded-full.csad"
    write_cell_archive(parts[0], path, header="full")
    _assert_header_mode(path, "full")
    with open_cell(path) as store:
        pd.testing.assert_frame_equal(store.obs, a.obs.iloc[:6])


@pytest.mark.parametrize("case", ["pfordelta_grouped", "zstd_float"])
def test_no_obs_header_on_both_codecs(tmp_path, case):
    a = _adata()
    if case == "zstd_float":
        a.X = a.X.astype(np.float32) / 2
        options = {"codec": "zstd", "data_dtype": "float32"}
    else:
        options = {"codec": "pfordelta", "group_by": "grp"}
    path = tmp_path / "codec.csad"
    write_cell_archive(a, path, header="no_obs", **options)
    _assert_header_mode(path, "no_obs")
    with open_cell(path) as store:
        assert store.manifest["schema_version"] == (6 if case == "zstd_float" else 5)
        assert store.manifest["codec"] == options["codec"]
        order = a.obs_names.get_indexer(store.obs_names)
        np.testing.assert_array_equal(
            store.gather_rows(np.arange(a.n_obs)).toarray(), a.X[order].toarray()
        )


def test_no_obs_header_on_an_empty_archive(tmp_path):
    a = _adata()[:0].copy()
    path = tmp_path / "empty.csad"
    with CellArchiveWriter(path, n_vars=a.n_vars, value_dtype="uint16", header="no_obs") as writer:
        writer.finalize(obs=a.obs, var=a.var)
    _assert_header_mode(path, "no_obs")
    with open_cell(path) as store:
        assert store.n_obs == 0
        assert store.n_vars == a.n_vars
        assert store.obs.empty


def _rich_adata():
    a = ad.AnnData(
        X=sp.csr_matrix(np.arange(1200, dtype=np.uint16).reshape(120, 10) % 7),
        obs=pd.DataFrame(
            {"grp": ["b", "a", "c"] * 40, "score": np.arange(120)},
            index=pd.Index([f"BC{i:05d}" for i in range(120)], name="barcode"),
        ),
        var=pd.DataFrame({"score": np.arange(10)}, index=[f"g{i}" for i in range(10)]),
    )
    a.obsm["X_pca"] = np.arange(240).reshape(120, 2)
    a.obsm["meta"] = pd.DataFrame({"quality": np.arange(120)}, index=a.obs_names)
    a.obsp["conn"] = sp.eye(120, format="csr")
    a.varm["loadings"] = np.arange(20).reshape(10, 2)
    a.varp["corr"] = sp.eye(10, format="csr")
    a.uns["method"] = "pca"
    return a


def _assert_annotations_equal(left, right):
    pd.testing.assert_frame_equal(left.obs, right.obs)
    pd.testing.assert_index_equal(left.obs_names, right.obs_names)
    assert left.obs.index.name == "barcode"
    pd.testing.assert_frame_equal(left.var, right.var)
    assert left.uns == right.uns
    for slot in ("obsm", "varm", "obsp", "varp"):
        actual, expected = getattr(left, slot), getattr(right, slot)
        assert set(actual) == set(expected)
        for key, value in expected.items():
            if isinstance(value, pd.DataFrame):
                pd.testing.assert_frame_equal(actual[key], value)
            elif sp.issparse(value):
                np.testing.assert_array_equal(actual[key].toarray(), value.toarray())
            else:
                np.testing.assert_array_equal(actual[key], value)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("with_frame", [False, True])
def test_reads_match_across_header_modes(tmp_path, grouped, with_frame):
    from cellstream import read_h5ad

    a = _rich_adata()
    if not with_frame:
        del a.obsm["meta"]
    paths = [tmp_path / f"{mode}.csad" for mode in ("full", "no_obs")]
    for path, mode in zip(paths, ("full", "no_obs"), strict=True):
        write_sharded(a, path, layout="cell", header=mode, group_by="grp" if grouped else None)
    with open_cell(paths[0]) as full, open_cell(paths[1]) as no_obs:
        # Check the lazy names path before obs is loaded (spec section 5).
        pd.testing.assert_index_equal(full.obs_names, no_obs.obs_names)
        assert no_obs.obs_names.name == "barcode"
        _assert_annotations_equal(no_obs, full)
        for store in (full, no_obs):
            order = a.obs_names.get_indexer(store.obs_names)
            np.testing.assert_array_equal(
                store.gather_rows(np.arange(120)).toarray(), a.X[order].toarray()
            )
        left, right = no_obs.gather_rows_adata([3, 50, 7]), full.gather_rows_adata([3, 50, 7])
        _assert_annotations_equal(left, right)
        np.testing.assert_array_equal(left.X.toarray(), right.X.toarray())
        if grouped:
            left, right = no_obs.read_group_adata("a"), full.read_group_adata("a")
            _assert_annotations_equal(left, right)
            np.testing.assert_array_equal(left.X.toarray(), right.X.toarray())
        pd.testing.assert_frame_equal(no_obs.to_anndata().obs, full.to_anndata().obs)
        for key in full.obsm:
            left, right = no_obs.to_anndata().obsm[key], full.to_anndata().obsm[key]
            if isinstance(right, pd.DataFrame):
                pd.testing.assert_frame_equal(left, right)
            else:
                np.testing.assert_array_equal(left, right)
    left, right = read_h5ad(paths[1]), read_h5ad(paths[0])
    _assert_annotations_equal(left, right)
    np.testing.assert_array_equal(left.X.toarray(), right.X.toarray())


@pytest.mark.parametrize("fallback", [False, True])
def test_cellstream_reads_a_no_obs_header_silently(tmp_path, monkeypatch, fallback):
    import warnings

    from cellstream import read_h5ad
    from cellstream.packed.reader import _MmapWindow

    a = _adata()
    path = _write_adata(tmp_path, a, header="no_obs")
    original = ad.read_h5ad
    calls = []

    def read(filename, *args, **kwargs):
        calls.append(filename)
        if fallback and isinstance(filename, _MmapWindow):
            raise TypeError("exercise the temporary-file fallback")
        return original(filename, *args, **kwargs)

    monkeypatch.setattr(ad, "read_h5ad", read)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ad.ImplicitModificationWarning)
        with open_cell(path) as store:
            pd.testing.assert_frame_equal(store.var, a.var)
            assert store.uns == {}
            assert dict(store.obsm) == {}
        read_h5ad(path)
    assert any(isinstance(call, _MmapWindow) for call in calls)
    assert any(isinstance(call, str) for call in calls) == fallback


def test_plain_anndata_reads_a_no_obs_header(tmp_path):
    import io

    a = _adata()
    path = _write_adata(tmp_path, a, header="no_obs")
    h = ad.read_h5ad(io.BytesIO(PackedArchive(path).member_bytes("header.h5ad")))
    assert h.n_obs == a.n_obs
    assert h.obs.shape == (a.n_obs, 0)
    pd.testing.assert_frame_equal(h.var, a.var)


def _header_filters(path):
    """{dataset name: (compression, shuffle)} for the datasets of an archive's header.h5ad that
    can take a filter: not a scalar, and not a null dataset (shape None, a None in uns)."""
    found = {}
    with PackedArchive(path)._member_window("header.h5ad") as window, h5py.File(window, "r") as f:

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.shape not in (None, ()):
                found[name] = (obj.compression, bool(obj.shuffle))

        f.visititems(visit)
    return found


def _assert_header_gzipped(path):
    filters = _header_filters(path)
    assert any(name.startswith("var/") for name in filters), filters
    assert {compression for compression, _ in filters.values()} == {"gzip"}, filters


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("mode", ["no_obs", "full"])
def test_every_writer_gzips_the_header(tmp_path, writer, mode):
    """docs/format.md section 7: every cell writer stores each header.h5ad dataset with gzip, in
    both modes. uns holds a string, which a shuffle option would make h5py refuse (the push
    writer stores no uns)."""
    a = _adata()
    a.var["symbol"] = [f"S{i % 3}" for i in range(a.n_vars)]
    a.uns["note"] = "text"
    a.obsm["X_pca"] = np.arange(2 * a.n_obs, dtype=np.float32).reshape(a.n_obs, 2)
    path = writer(tmp_path, a, header=mode)
    _assert_header_gzipped(path)
    _assert_header_mode(path, mode)
    with open_cell(path) as store:
        assert list(store.var["symbol"].astype(str)) == list(a.var["symbol"])
        if writer is not _write_push:
            assert store.uns == {"note": "text"}
            order = a.obs_names.get_indexer(store.obs_names)
            np.testing.assert_array_equal(store.obsm["X_pca"], a.obsm["X_pca"][order])


def test_the_shard_layout_keeps_an_uncompressed_header(tmp_path):
    """The gzip header is the cell layout's: the shard layout writes the header it always
    wrote."""
    path = tmp_path / "a.shad"
    write_sharded(_adata(), path, layout="shard", n_shards=1, n_workers=1)
    filters = _header_filters(path)
    assert filters and set(filters.values()) == {(None, False)}, filters


def test_a_header_anndata_cannot_compress_is_written_uncompressed(tmp_path):
    """A zero-dimensional structured array in uns, to which anndata passes the compression
    option and h5py refuses it (codex): the write and the edits that keep it store the header
    uncompressed, as 0.13.0 did, and the edit that drops it compresses the header again."""
    a = _adata()
    record = np.zeros((), dtype=[("count", "i4")])
    a.uns["record"] = record
    path = _write_adata(tmp_path, a)

    def var_compression():
        return {c for name, (c, _) in _header_filters(path).items() if name.startswith("var/")}

    assert var_compression() == {None}
    _assert_header_mode(path, "no_obs")
    with open_cell(path) as store:
        np.testing.assert_array_equal(store.uns["record"], record)
        # The array itself: some anndata versions read it back as a numpy.void, which anndata
        # cannot write.
        store.update_header(uns={"record": record, "edited": "yes"})
    assert var_compression() == {None}
    with open_cell(path) as store:
        assert store.uns["edited"] == "yes"
        np.testing.assert_array_equal(store.uns["record"], record)
        store.update_header(uns={"edited": "again"})
    _assert_header_gzipped(path)
    _assert_header_mode(path, "no_obs")
