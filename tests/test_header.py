"""header.py: header.h5ad + obs.parquet write/read."""

import numpy as np
import pandas as pd
import pytest


def _make_adata_for_header():
    import anndata as ad
    import scipy.sparse as sp

    rng = np.random.default_rng(1)
    n_obs, n_var = 60, 20
    X = sp.csr_matrix((n_obs, n_var), dtype=np.float32)
    a = ad.AnnData(X=X)
    a.obs["sample"] = ["a"] * 30 + ["b"] * 30
    a.obs["score"] = rng.standard_normal(n_obs)
    a.obs["sample"] = a.obs["sample"].astype("category")
    a.var["gene_id"] = [f"g{i}" for i in range(n_var)]
    a.var["highly_variable"] = rng.random(n_var) > 0.5
    a.uns["pipeline_version"] = "1.0"
    a.obsm["X_pca"] = rng.standard_normal((n_obs, 5))
    a.varm["coef"] = rng.standard_normal((n_var, 3))
    return a


def test_write_read_header_round_trip(tmp_path):
    from cellstream.header import read_header_obs, read_header_var, write_header

    a = _make_adata_for_header()
    path = tmp_path / "header.h5ad"
    write_header(a, path)
    obs = read_header_obs(path)
    var = read_header_var(path)
    assert list(obs["sample"]) == list(a.obs["sample"])
    pd.testing.assert_series_equal(obs["score"], a.obs["score"], check_names=False)
    pd.testing.assert_frame_equal(var, a.var)


def test_write_read_obs_parquet_round_trip(tmp_path):
    from cellstream.header import read_obs_parquet, write_obs_parquet

    a = _make_adata_for_header()
    path = tmp_path / "obs.parquet"
    write_obs_parquet(a.obs, path)
    obs2 = read_obs_parquet(path)
    pd.testing.assert_series_equal(obs2["score"], a.obs["score"], check_names=False)


def test_header_contains_no_x(tmp_path):
    """header.h5ad must not carry X (or X must be empty/zero)."""
    import h5py

    from cellstream.header import write_header

    a = _make_adata_for_header()
    path = tmp_path / "header.h5ad"
    write_header(a, path)
    with h5py.File(path, "r") as f:
        # Empty CSR: X/data exists with shape[0]==0, OR X is absent entirely.
        assert ("X/data" not in f) or (f["X/data"].shape[0] == 0)


def test_permute_cell_axis_fields_rows_and_both_axes():
    import numpy as np
    import scipy.sparse as sp

    from cellstream.header import permute_cell_axis_fields

    perm = np.array([2, 0, 1])
    dense = np.array([[0, 1, 2], [3, 0, 4], [5, 6, 0]], dtype=float)
    obsm_out, obsp_out = permute_cell_axis_fields(
        {"e": np.array([[10.0], [20.0], [30.0]])},
        {"g": sp.csr_matrix(dense)},
        perm,
    )
    np.testing.assert_array_equal(obsm_out["e"], np.array([[30.0], [10.0], [20.0]]))
    np.testing.assert_array_equal(obsp_out["g"].toarray(), dense[perm][:, perm])


def test_permute_cell_axis_fields_none_is_passthrough():
    import numpy as np

    from cellstream.header import permute_cell_axis_fields

    obsm = {"e": np.arange(6).reshape(3, 2)}
    obsm_out, obsp_out = permute_cell_axis_fields(obsm, {}, None)
    np.testing.assert_array_equal(obsm_out["e"], obsm["e"])
    assert obsp_out == {}


def test_permute_cell_axis_fields_dataframe_via_iloc():
    import numpy as np
    import pandas as pd

    from cellstream.header import permute_cell_axis_fields

    obsm_out, _ = permute_cell_axis_fields(
        {"df": pd.DataFrame({"x": [10, 20]})}, {}, np.array([1, 0])
    )
    assert list(obsm_out["df"]["x"]) == [20, 10]


# --- #237: concat_cell_axis_fields ------------------------------------------------------------


def _csr(n, m, seed):
    import scipy.sparse as sp

    return sp.random(n, m, density=0.4, random_state=seed, format="csr", dtype=np.float32)


def test_concat_cell_axis_fields_obsm_containers():
    """obsm row-concatenates per container kind: ndarray, pandas, sparse."""
    import scipy.sparse as sp

    from cellstream.header import concat_cell_axis_fields

    d0 = {
        "arr": np.arange(6.0).reshape(3, 2),
        "df": pd.DataFrame({"s": [1.0, 2.0, 3.0]}, index=["a", "b", "c"]),
        "sp": _csr(3, 4, 1),
    }
    d1 = {
        "arr": np.arange(6.0, 10.0).reshape(2, 2),
        "df": pd.DataFrame({"s": [4.0, 5.0]}, index=["d", "e"]),
        "sp": _csr(2, 4, 2),
    }
    obsm, obsp = concat_cell_axis_fields([d0, d1], [{}, {}])
    assert obsp == {}
    np.testing.assert_array_equal(obsm["arr"], np.arange(10.0).reshape(5, 2))
    pd.testing.assert_frame_equal(
        obsm["df"],
        pd.DataFrame({"s": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=["a", "b", "c", "d", "e"]),
    )
    assert sp.issparse(obsm["sp"]) and obsm["sp"].shape == (5, 4)
    np.testing.assert_array_equal(
        obsm["sp"].toarray(), np.vstack([d0["sp"].toarray(), d1["sp"].toarray()])
    )


def test_concat_cell_axis_fields_obsp_block_diagonal():
    """obsp assembles block-diagonal (anndata.concat(pairwise=True) semantics): each part's graph
    lands on its own diagonal block and cross-part entries are zero. block_diag rebases the
    row/column indices itself."""
    import scipy.sparse as sp

    from cellstream.header import concat_cell_axis_fields

    g0, g1 = _csr(3, 3, 5), _csr(2, 2, 6)
    _, obsp = concat_cell_axis_fields([{}, {}], [{"g": g0}, {"g": g1}])
    got = obsp["g"]
    assert sp.issparse(got) and got.shape == (5, 5)
    dense = got.toarray()
    np.testing.assert_array_equal(dense[:3, :3], g0.toarray())
    np.testing.assert_array_equal(dense[3:, 3:], g1.toarray())
    assert not dense[:3, 3:].any() and not dense[3:, :3].any()


def test_concat_cell_axis_fields_dense_obsp_stays_dense():
    """A key stored dense in EVERY part comes back dense -- concat(parts) must equal a single write
    of the same data, and write_cell_archive round-trips a dense obsp."""
    from cellstream.header import concat_cell_axis_fields

    d0 = np.arange(9.0).reshape(3, 3)
    d1 = np.arange(4.0).reshape(2, 2)
    _, obsp = concat_cell_axis_fields([{}, {}], [{"g": d0}, {"g": d1}])
    assert isinstance(obsp["g"], np.ndarray)
    np.testing.assert_array_equal(obsp["g"][:3, :3], d0)
    np.testing.assert_array_equal(obsp["g"][3:, 3:], d1)
    assert not obsp["g"][:3, 3:].any()


def test_concat_cell_axis_fields_promotes_dtype():
    """Value dtypes MAY differ and take numpy's natural promotion, mirroring _widest for X."""
    from cellstream.header import concat_cell_axis_fields

    obsm, _ = concat_cell_axis_fields(
        [{"a": np.zeros((2, 3), np.float32)}, {"a": np.zeros((3, 3), np.float64)}], [{}, {}]
    )
    assert obsm["a"].dtype == np.float64 and obsm["a"].shape == (5, 3)


def test_concat_cell_axis_fields_zero_row_part():
    """A part with no cells contributes an empty block rather than raising."""
    import scipy.sparse as sp

    from cellstream.header import concat_cell_axis_fields

    obsm, obsp = concat_cell_axis_fields(
        [{"a": np.ones((3, 2))}, {"a": np.ones((0, 2))}],
        [{"g": _csr(3, 3, 7)}, {"g": sp.csr_matrix((0, 0), dtype=np.float32)}],
    )
    assert obsm["a"].shape == (3, 2) and obsp["g"].shape == (3, 3)


def test_concat_cell_axis_fields_single_part_is_identity():
    """One part must round-trip unchanged -- concat_cell_archives accepts a single part."""
    from cellstream.header import concat_cell_axis_fields

    obsm, obsp = concat_cell_axis_fields(
        [{"a": np.arange(6.0).reshape(3, 2)}], [{"g": _csr(3, 3, 8)}]
    )
    np.testing.assert_array_equal(obsm["a"], np.arange(6.0).reshape(3, 2))
    assert obsp["g"].shape == (3, 3)


def test_concat_cell_axis_fields_empty_parts():
    """Parts carrying no annotations produce empty dicts, not errors."""
    from cellstream.header import concat_cell_axis_fields

    assert concat_cell_axis_fields([{}, {}, {}], [{}, {}, {}]) == ({}, {})


@pytest.mark.parametrize(
    "obsm_dicts, obsp_dicts, match",
    [
        ([{"a": np.zeros((2, 2))}, {}], [{}, {}], "obsm keys differ"),
        ([{}, {}], [{"g": np.zeros((2, 2))}, {}], "obsp keys differ"),
        (
            [{"a": np.zeros((2, 3))}, {"a": np.zeros((2, 4))}],
            [{}, {}],
            r"obsm\['a'\].*trailing shape",
        ),
        (
            [{"a": np.zeros((2, 2))}, {"a": pd.DataFrame(np.zeros((2, 2)))}],
            [{}, {}],
            "mixed container kinds",
        ),
        ([{}, {}], [{"g": np.zeros((2, 2))}, {"g": "SPARSE_2x2"}], "mixed container kinds"),
        (
            [{"a": pd.DataFrame({"x": [1.0, 2.0]})}, {"a": pd.DataFrame({"y": [3.0, 4.0]})}],
            [{}, {}],
            "different columns",
        ),
    ],
    ids=["obsm_keys", "obsp_keys", "obsm_width", "obsm_container", "obsp_dense_sparse", "df_cols"],
)
def test_concat_cell_axis_fields_rejects_mismatch(obsm_dicts, obsp_dicts, match):
    """Every cross-part disagreement fails loud, naming field, key and part -- never a silent drop
    or NaN-fill (the failure mode #232's guard exists to prevent)."""
    import scipy.sparse as sp

    from cellstream.header import concat_cell_axis_fields

    obsp_dicts = [
        {
            k: (sp.csr_matrix((2, 2), dtype=np.float32) if isinstance(v, str) else v)
            for k, v in d.items()
        }
        for d in obsp_dicts
    ]
    with pytest.raises(ValueError, match=match):
        concat_cell_axis_fields(obsm_dicts, obsp_dicts)


def test_concat_cell_axis_fields_rejects_pandas_obsp():
    """obsp is a cell x cell matrix; a pandas object there is a caller error, not a container to
    block-diagonalize."""
    from cellstream.header import concat_cell_axis_fields

    with pytest.raises(ValueError, match="pandas"):
        concat_cell_axis_fields([{}, {}], [{"g": pd.DataFrame(np.zeros((2, 2)))}] * 2)


@pytest.mark.parametrize("value", ["no_obs", "full"])
def test_check_header_option_accepts_the_two_modes(value):
    from cellstream.manifest import check_header_option

    assert check_header_option(value) == value


@pytest.mark.parametrize("value", ["none", "NO_OBS", "", True, False, None, 1])
def test_check_header_option_refuses_anything_else(value):
    from cellstream.manifest import check_header_option

    with pytest.raises(ValueError, match="'no_obs'.*'full'") as exc:
        check_header_option(value)
    assert repr(value) in str(exc.value)


def test_header_mode_of_reads_the_manifest():
    from cellstream.errors import IncompatibleSchemaError
    from cellstream.manifest import header_mode_of

    assert header_mode_of({}) == "full"
    assert header_mode_of({"header": "no_obs"}) == "no_obs"
    assert header_mode_of({"header": "full"}) == "full"
    for bad in ("none", None, 1, True, [], {}):
        with pytest.raises(
            IncompatibleSchemaError, match="cannot edit.*nothing was written"
        ) as exc:
            header_mode_of({"header": bad})
        assert repr(bad) in str(exc.value)


def test_write_header_no_obs_writes_a_placeholder_index(tmp_path):
    import anndata as ad
    import h5py
    import scipy.sparse as sp

    from cellstream.header import write_header

    a = _make_adata_for_header()
    a.obs_names = [f"BC{i:05d}" for i in range(a.n_obs)]
    a.obsp["conn"] = sp.eye(a.n_obs, format="csr")
    a.varp["conn"] = sp.eye(a.n_vars, format="csr")
    p = tmp_path / "header.h5ad"
    write_header(a, p, mode="no_obs")
    assert not p.with_name(p.name + ".full.tmp").exists()
    with h5py.File(p, "r") as f:
        assert len(f["obs"].attrs["column-order"]) == 0
        index = f["obs"][f["obs"].attrs["_index"]]
        assert index.dtype == np.dtype("int64")
        np.testing.assert_array_equal(index[:], np.arange(60))
        for dataset in (index, f["X/indptr"], f["X/indices"], f["X/data"]):
            assert dataset.compression == "gzip"
            assert dataset.shuffle
        assert f.attrs["encoding-type"] == "anndata"
    h = ad.read_h5ad(p)
    assert h.n_obs == 60
    assert list(h.obs_names) == [str(i) for i in range(60)]
    assert len(h.obs.columns) == 0
    assert h.X.nnz == 0 and h.X.dtype == np.dtype("float32")
    pd.testing.assert_frame_equal(h.var, a.var)
    assert h.uns == a.uns
    np.testing.assert_array_equal(h.obsm["X_pca"], a.obsm["X_pca"])
    np.testing.assert_array_equal(h.varm["coef"], a.varm["coef"])
    for field in ("obsp", "varp"):
        np.testing.assert_array_equal(
            getattr(h, field)["conn"].toarray(), getattr(a, field)["conn"].toarray()
        )


def test_write_header_no_obs_keeps_the_names_when_obsm_holds_a_dataframe(tmp_path):
    import anndata as ad
    import h5py
    from anndata.io import read_elem

    from cellstream.header import write_header

    a = _make_adata_for_header()
    # Default string dtype exercises nullable-string encodings on pandas 3 (spec section 4.2).
    a.obs_names = pd.Index([f"BC{i:05d}" for i in range(a.n_obs)])
    a.obsm["meta"] = pd.DataFrame({"value": np.arange(a.n_obs)}, index=a.obs_names)
    p = tmp_path / "header.h5ad"
    write_header(a, p, mode="no_obs")
    with h5py.File(p, "r") as f:
        assert len(f["obs"].attrs["column-order"]) == 0
        np.testing.assert_array_equal(read_elem(f["obs"][f["obs"].attrs["_index"]]), a.obs_names)
    h = ad.read_h5ad(p)
    pd.testing.assert_frame_equal(h.obsm["meta"], a.obsm["meta"])
    pd.testing.assert_index_equal(h.obsm["meta"].index, h.obs_names)


def test_write_header_no_obs_with_zero_rows(tmp_path):
    import anndata as ad
    import h5py

    from cellstream.header import write_header

    a = _make_adata_for_header()[:0].copy()
    p = tmp_path / "header.h5ad"
    write_header(a, p, mode="no_obs")
    with h5py.File(p, "r") as f:
        index = f["obs"][f["obs"].attrs["_index"]]
        assert index.shape == (0,)
        assert index.dtype == np.dtype("int64")
    assert ad.read_h5ad(p).shape == (0, 20)


def test_write_header_full_is_what_write_h5ad_writes(tmp_path):
    import anndata as ad
    import h5py
    from anndata.io import read_elem

    from cellstream.header import write_header

    a = _make_adata_for_header()
    reference = tmp_path / "reference.h5ad"
    a.write_h5ad(reference)
    expected = ad.read_h5ad(reference)
    for kwargs in ({"mode": "full"}, {}):
        p = tmp_path / ("full.h5ad" if kwargs else "default.h5ad")
        write_header(a, p, **kwargs)
        with h5py.File(p, "r") as f:
            np.testing.assert_array_equal(read_elem(f["obs/_index"]), a.obs_names)
            assert f["X/indptr"].compression is None
            index = f["obs/_index"]
            # pandas 3 stores its string index in a group, whose arrays remain uncompressed.
            datasets = index.values() if isinstance(index, h5py.Group) else [index]
            assert all(d.compression is None for d in datasets)
        h = ad.read_h5ad(p)
        pd.testing.assert_frame_equal(h.obs, expected.obs)
        pd.testing.assert_frame_equal(h.var, expected.var)
        assert h.uns == expected.uns
        np.testing.assert_array_equal(h.obsm["X_pca"], expected.obsm["X_pca"])
        np.testing.assert_array_equal(h.varm["coef"], expected.varm["coef"])
        np.testing.assert_array_equal(h.X.toarray(), expected.X.toarray())


@pytest.mark.parametrize("bad", ["datetime_categorical", "index_named_column"])
def test_write_header_no_obs_refuses_an_obs_anndata_cannot_write(tmp_path, bad):
    from cellstream.header import write_header

    a = _make_adata_for_header()
    if bad == "datetime_categorical":
        a.obs["when"] = pd.Categorical(pd.date_range("2020-01-01", periods=60))
    else:
        a.obs.index.name = "barcode"
        a.obs["barcode"] = [f"other{i}" for i in range(a.n_obs)]
    with pytest.raises(Exception) as full:
        write_header(a, tmp_path / "full.h5ad", mode="full")
    p = tmp_path / "no_obs.h5ad"
    with pytest.raises(type(full.value)) as no_obs:
        write_header(a, p, mode="no_obs")
    assert type(no_obs.value) is type(full.value)
    assert not p.exists()
    assert not p.with_name(p.name + ".full.tmp").exists()


def test_write_header_no_obs_refuses_what_write_h5ad_refuses(tmp_path):
    import anndata as ad

    from cellstream.header import write_header

    a = _make_adata_for_header()
    a.obsm["bad/key"] = np.zeros((a.n_obs, 2))
    outcomes = []
    for mode in ("full", "no_obs"):
        p = tmp_path / f"{mode}.h5ad"
        try:
            write_header(a, p, mode=mode)
        except Exception as exc:
            outcomes.append(("write", type(exc)))
            if mode == "no_obs":
                assert not p.exists()
                assert not p.with_name(p.name + ".full.tmp").exists()
        else:
            with pytest.raises(Exception) as exc:
                ad.read_h5ad(p)
            outcomes.append(("read", type(exc.value)))
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("mode", ["no_obs", "full"])
def test_write_header_turns_var_strings_into_categoricals(tmp_path, mode):
    import h5py
    from anndata.io import read_elem

    from cellstream.header import write_header

    a = _make_adata_for_header()
    a.var["feature_types"] = ["Gene Expression"] * 20
    p = tmp_path / "header.h5ad"
    write_header(a, p, mode=mode)
    with h5py.File(p, "r") as f:
        assert read_elem(f["var"])["feature_types"].dtype == "category"


@pytest.mark.parametrize("stage", ["copy", "write_elem"])
def test_write_header_no_obs_removes_partial_files(tmp_path, monkeypatch, stage):
    import h5py

    from cellstream import header

    def fail(*args, **kwargs):
        raise OSError("injected header failure")

    if stage == "copy":
        monkeypatch.setattr(h5py.Group, "copy", fail)
    else:
        monkeypatch.setattr(header, "write_elem", fail, raising=False)
    p = tmp_path / "header.h5ad"
    with pytest.raises(OSError, match="injected header failure"):
        header.write_header(_make_adata_for_header(), p, mode="no_obs")
    assert not p.exists()
    assert not p.with_name(p.name + ".full.tmp").exists()


def _assert_header_content_equal(left, right, skip=()):
    """HDF5 message ordering can differ even when the headers have identical content."""
    import h5py

    def compare(a, b):
        assert set(a.attrs) == set(b.attrs), a.name
        for key in a.attrs:
            np.testing.assert_array_equal(a.attrs[key], b.attrs[key], err_msg=f"{a.name}:{key}")
        assert isinstance(a, h5py.Group) == isinstance(b, h5py.Group), a.name
        if isinstance(a, h5py.Group):
            omitted = set(skip) if a.name == "/" else set()
            assert set(a) - omitted == set(b) - omitted, a.name
            for key in set(a) - omitted:
                compare(a[key], b[key])
        else:
            for key in ("dtype", "shape", "chunks", "compression", "compression_opts", "shuffle"):
                assert getattr(a, key) == getattr(b, key), (a.name, key)
            np.testing.assert_array_equal(a[()], b[()], err_msg=a.name)

    with h5py.File(left, "r") as a, h5py.File(right, "r") as b:
        compare(a, b)


def _make_header_adata_from_obs(obs):
    import anndata as ad
    import scipy.sparse as sp

    base = _make_adata_for_header()
    obs = obs.copy()
    obs.index = obs.index.astype(str)
    base.var["symbol"] = [f"s{i % 3}" for i in range(base.n_vars)]
    return ad.AnnData(
        X=sp.csr_matrix((len(obs), base.n_vars), dtype=np.float32),
        obs=obs,
        var=base.var,
        uns={**base.uns, "values": np.arange(4.0)},
        obsm={"embedding": np.arange(len(obs) * 2.0).reshape(len(obs), 2)},
        varm=dict(base.varm),
    )


def _arrow_header_obs(values=None):
    import pyarrow as pa

    if values is not None:
        return pd.DataFrame({"text": pd.Series(values, dtype=pd.ArrowDtype(pa.string()))})
    # Bypass Arrow's UTF-8 validation; pandas can hold this until serialization.
    raw = pa.Array.from_buffers(
        pa.large_string(),
        3,
        [None, pa.py_buffer(np.array([0, 1, 2, 3], dtype=np.int64)), pa.py_buffer(b"\xffxx")],
    )
    array_class = type(pd.array([], dtype="string[pyarrow]"))
    try:
        values = array_class(raw)
    except ValueError:
        # pandas 2.0 requires 32-bit string offsets; the invalid bytes are unchanged.
        values = array_class(raw.cast(pa.string()))
    return pd.DataFrame({"text": values})


def _long_digits_header_obs(extra):
    import sys

    limit = sys.get_int_max_str_digits()
    if not limit:
        pytest.skip("Python's integer string conversion limit is disabled")
    return pd.DataFrame({"text": ["x" + "9" * (limit + extra), "x5", "x5"]})


@pytest.mark.parametrize(
    "make_obs",
    [
        pytest.param(
            lambda values=values, dtype=dtype: pd.DataFrame(
                {"text": pd.Series(values, dtype=dtype)}
            ),
            id=f"{kind}-{dtype}",
        )
        for kind, values in (
            ("repeated", ["x", "y", "x"]),
            ("missing-distinct", ["x", None, "y"]),
            ("missing-repeated", ["x", None, "x"]),
            # anndata before 0.12.8 takes the string dtype only if natsort reorders the values.
            ("natural-order", ["x10", "x9", "x9"]),
            ("distinct", ["x", "y", "z"]),
            ("all-missing", [None, None, None]),
        )
        for dtype in ("object", "str", "string")
    ]
    + [
        pytest.param(lambda: _arrow_header_obs(["x", "y", "x"]), id="arrow-repeated"),
        pytest.param(lambda: _arrow_header_obs(["x", "y", "z"]), id="arrow-distinct"),
        pytest.param(lambda: pd.DataFrame({"text": ["x"]}), id="one-row"),
        pytest.param(
            lambda: pd.DataFrame({"text": pd.Series([None], dtype="string")}),
            id="one-row-missing-string",
        ),
        pytest.param(lambda: pd.DataFrame({"text": pd.Series([], dtype=object)}), id="no-rows"),
        pytest.param(lambda: pd.DataFrame({"text": ["x\0bad", "y", "z"]}), id="nul-distinct"),
        pytest.param(lambda: pd.DataFrame({"text": ["x\0bad", "y", "x\0bad"]}), id="nul-repeated"),
        pytest.param(lambda: pd.DataFrame({"text": ["x"] * 1499 + ["x\0bad"]}), id="nul-last"),
        # Explicit object Series prevents pandas 3 from trying to encode the surrogate.
        pytest.param(
            lambda: pd.DataFrame({"text": pd.Series(["\ud800", "y", "z"], dtype=object)}),
            id="surrogate-distinct",
        ),
        pytest.param(
            lambda: pd.DataFrame({"text": pd.Series(["\ud800", "y", "\ud800"], dtype=object)}),
            id="surrogate-repeated",
        ),
        pytest.param(_arrow_header_obs, id="arrow-invalid-utf8"),
        pytest.param(lambda: _long_digits_header_obs(1), id="digits-over-limit"),
        pytest.param(lambda: _long_digits_header_obs(0), id="digits-at-limit"),
        # Kawi digits: decimal digits to Python from 3.12 on, unknown to natsort 8.4.
        pytest.param(
            lambda: pd.DataFrame({"text": ["x\U00011f51\U00011f52", "x5", "x5"]}),
            id="digits-unknown-to-natsort",
        ),
        pytest.param(lambda: pd.DataFrame({"text": ["x²", "x٣", "x٣"]}), id="digits-not-ascii"),
    ]
    + [
        pytest.param(
            lambda values=values: pd.DataFrame({"barcode": values}).rename_axis("barcode"),
            id=f"index-name-{kind}",
        )
        for kind, values in (
            ("equal", ["0", "1", "2"]),
            ("distinct", ["x", "y", "z"]),
            ("repeated", ["x", "x", "y"]),
            ("numeric", [0, 1, 2]),
        )
    ]
    + [
        pytest.param(
            lambda: pd.DataFrame([["x", 1], ["x", 2]], columns=["a", "a"]),
            id="duplicate-columns",
        ),
        pytest.param(lambda: pd.DataFrame({"a/b": [1, 2, 3]}), id="slash-name"),
        pytest.param(
            lambda: pd.DataFrame({"a": ["x", "y", "z"], "a/b": [1, 2, 3]}),
            id="nested-name-distinct",
        ),
        pytest.param(
            lambda: pd.DataFrame({"a": ["x", "y", "x"], "a/b": [1, 2, 3]}),
            id="nested-name-repeated",
        ),
        # anndata before 0.12.8 sorts these categories and then writes a dataset, not a group.
        pytest.param(
            lambda: pd.DataFrame(
                {"a": pd.Series(["x10", "x9", "x9"], dtype="string"), "a/categories/b": [1, 2, 3]}
            ),
            id="nested-name-natural-order",
        ),
        # One missing value is a categorical, with codes; one "" is not.
        pytest.param(
            lambda: pd.DataFrame({"a": pd.Series([None], dtype="string"), "a/codes/b": [1]}),
            id="nested-name-one-row",
        ),
        # anndata before 0.13 stores this column at the root of the file, outside obs.
        pytest.param(lambda: pd.DataFrame({"/outside": [7, 8, 9]}), id="absolute-name"),
        pytest.param(lambda: pd.DataFrame({"_index": ["x", "x", "y"]}), id="reserved-name"),
        pytest.param(lambda: pd.DataFrame({1: ["x", "x", "y"]}), id="integer-name"),
        pytest.param(
            lambda: pd.DataFrame({"when": pd.date_range("2020-01-01", periods=3)}),
            id="datetime",
        ),
        pytest.param(
            lambda: pd.DataFrame({"when": pd.to_timedelta([1, 2, 3], unit="s")}),
            id="timedelta",
        ),
        pytest.param(
            lambda: pd.DataFrame({"when": pd.Categorical(pd.date_range("2020-01-01", periods=3))}),
            id="datetime-category",
        ),
        pytest.param(
            lambda: pd.DataFrame({"text": pd.Categorical(["x", "y", "x"])}),
            id="text-category",
        ),
        pytest.param(lambda: pd.DataFrame({"mixed": ["x", 1, None]}), id="mixed-objects"),
        pytest.param(lambda: pd.DataFrame({"bytes": [b"x", b"y", b"x"]}), id="bytes"),
    ]
    + [
        pytest.param(
            lambda dtype=dtype, values=values: pd.DataFrame(
                {"number": pd.Series(values, dtype=dtype)}
            ),
            id=dtype,
        )
        for dtype, values in (
            ("float32", [1.5, np.nan, 2.5]),
            ("int64", [1, 2, 3]),
            ("bool", [True, False, True]),
            ("Int64", [1, None, 3]),
            ("boolean", [True, None, False]),
            ("complex128", [1 + 2j, 3j, 4]),
        )
    ]
    + [
        pytest.param(
            lambda order=order: pd.DataFrame(
                {"when": pd.date_range("2020-01-01", periods=3), "text": ["x\0bad", "x\0bad", "y"]}
            )[list(order)],
            id=f"first-error-{order[0]}",
        )
        for order in (("when", "text"), ("text", "when"))
    ],
)
@pytest.mark.parametrize("permissive", [False, True], ids=["default", "permissive"])
def test_write_header_no_obs_matches_full(tmp_path, make_obs, permissive):
    """The installed anndata decides which obs work, including which error comes first."""
    import anndata as ad

    from cellstream.header import write_header

    settings = {"allow_write_nullable_strings": True, "disallow_forward_slash_in_h5ad": False}
    settings = {k: v for k, v in settings.items() if permissive and hasattr(ad.settings, k)}
    a = _make_header_adata_from_obs(make_obs())
    errors = []
    with ad.settings.override(**settings):
        for mode in ("full", "no_obs"):
            try:
                write_header(a, tmp_path / f"{mode}.h5ad", mode=mode, compress=True)
            except Exception as exc:
                errors.append(type(exc))
            else:
                errors.append(None)
    path = tmp_path / "no_obs.h5ad"
    assert not path.with_name(path.name + ".full.tmp").exists()
    assert path.exists() == (errors[1] is None)
    assert errors[0] is errors[1], errors
    if errors[0] is None:
        _assert_header_content_equal(tmp_path / "full.h5ad", path, skip=("obs", "X"))


def test_write_header_no_obs_passes_constants_to_anndata(tmp_path, monkeypatch):
    """Repeated text must be replaced before anndata's expensive natural sort."""
    import anndata as ad

    from cellstream.header import _writes_categories_as_objects, write_header

    n = 1500
    obs = pd.DataFrame(
        {
            "object": pd.Series(["x", "y"] * (n // 2), dtype=object),
            "string": pd.Series(["x", "y"] * (n // 2), dtype="string"),
            "missing": pd.Series(["x", None] * (n // 2), dtype=object),
            "late-repeat": [f"v{i}" for i in range(n - 1)] + ["v1001"],
            "float": np.arange(n, dtype=np.float32),
            "int": np.arange(n, dtype=np.int64),
            "distinct": [f"v{i}" for i in range(n)],
            "barcode": [str(i) for i in range(n)],
        }
    ).rename_axis("barcode")
    a = _make_header_adata_from_obs(obs)
    calls = []
    original = ad.AnnData.write_h5ad

    def record(self, *args, **kwargs):
        calls.append(self.obs.copy(deep=True))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ad.AnnData, "write_h5ad", record)
    # anndata before 0.12.8 requires opt-in even for string-valued categorical categories.
    with ad.settings.override(allow_write_nullable_strings=True):
        write_header(a, tmp_path / "header.h5ad", mode="no_obs", compress=True)
    assert len(calls) == 1
    given = calls[0]
    pd.testing.assert_index_equal(given.columns, a.obs.columns)
    pd.testing.assert_index_equal(given.index, a.obs.index)
    pd.testing.assert_series_equal(given.dtypes, a.obs.dtypes)
    for name in obs:
        kept = name == "string" and not _writes_categories_as_objects()
        if kept or name in ("distinct", "barcode"):
            pd.testing.assert_series_equal(given[name], a.obs[name])
        else:
            assert given[name].nunique(dropna=False) == 1, name


def test_write_header_no_obs_refusal_keeps_an_existing_file(tmp_path):
    """The target is replaced only once anndata has accepted the obs."""
    from cellstream.header import write_header

    a = _make_adata_for_header()
    a.obs["bad"] = "x\0"
    p = tmp_path / "header.h5ad"
    p.write_bytes(b"an earlier header")
    with pytest.raises(ValueError, match="NULL"):
        write_header(a, p, mode="no_obs", compress=True)
    assert p.read_bytes() == b"an earlier header"
    assert not p.with_name(p.name + ".full.tmp").exists()


def test_obs_stand_in_keeps_string_dtypes_that_anndata_writes_two_ways(monkeypatch):
    """Before anndata 0.12.8 the form their categories take depends on the order of the values."""
    from cellstream import header

    obs = pd.DataFrame({"string": pd.Series(["x10", "x9", "x9"], dtype="string")})
    obs["object"] = pd.Series(["x10", "x9", "x9"], dtype=object)
    for one_way in (True, False):
        monkeypatch.setattr(
            header, "_writes_categories_as_objects", lambda one_way=one_way: one_way
        )
        given = header._obs_stand_in(obs)
        assert (given["object"] == "").all()
        assert given["string"].tolist() == ([""] * 3 if one_way else ["x10", "x9", "x9"])


def test_obs_stand_in_keeps_a_column_named_like_the_index():
    """anndata compares it with the index, so a constant could pass where its values do not
    (an index of zeros, which anndata 0.13 keeps with restrict_index_types=False)."""
    from cellstream.header import _obs_stand_in

    index = pd.Index(["a", "b", "c"], name="barcode")
    obs = pd.DataFrame({"barcode": [1, 2, 3], "umis": [1, 2, 3]}, index=index)
    given = _obs_stand_in(obs)
    pd.testing.assert_series_equal(given["barcode"], obs["barcode"])
    assert (given["umis"] == 0).all()


@pytest.mark.parametrize("failure", ["unwritable", "raises"])
def test_write_header_no_obs_stand_in_fallback(tmp_path, monkeypatch, failure):
    """A failed stand-in must retry the caller's obs and preserve the resulting header."""
    import anndata as ad

    from cellstream import header

    a = _make_adata_for_header()
    expected, actual = tmp_path / "expected.h5ad", tmp_path / "actual.h5ad"
    header.write_header(a, expected, mode="no_obs", compress=True)
    calls = []
    written = []
    original = ad.AnnData.write_h5ad

    def record(self, *args, **kwargs):
        written.append(self.obs.copy(deep=True))
        return original(self, *args, **kwargs)

    def bad_stand_in(obs):
        calls.append(obs)
        if failure == "raises":
            raise RuntimeError("injected stand-in failure")
        return obs.assign(bad="x\0")  # h5py refuses it whatever the anndata version

    monkeypatch.setattr(header, "_obs_stand_in", bad_stand_in)
    monkeypatch.setattr(ad.AnnData, "write_h5ad", record)
    header.write_header(a, actual, mode="no_obs", compress=True)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(written[-1], a.obs)
    _assert_header_content_equal(expected, actual)


@pytest.mark.parametrize("refused", [False, True], ids=["accepted", "refused"])
@pytest.mark.parametrize("mode", ["full", "no_obs"])
def test_write_header_preserves_callers_obs(tmp_path, mode, refused):
    """Neither stand-in construction nor anndata's categorical conversion may mutate obs."""
    import anndata as ad

    from cellstream.header import write_header

    a = _make_adata_for_header()
    a.obs["text"] = pd.Series(["x", "y"] * 30, index=a.obs_names, dtype=object)
    a.obs["string"] = pd.Series(["x", "y"] * 30, index=a.obs_names, dtype="string")
    a.obs.index.name = "barcode"
    if refused:
        a.obs["bad"] = "x\0"  # h5py refuses it whatever the anndata version
    before = a.obs.copy(deep=True)
    try:
        with ad.settings.override(allow_write_nullable_strings=True):
            if refused:
                with pytest.raises(ValueError, match="NULL"):
                    write_header(a, tmp_path / "header.h5ad", mode=mode, compress=True)
            else:
                write_header(a, tmp_path / "header.h5ad", mode=mode, compress=True)
    finally:
        pd.testing.assert_frame_equal(a.obs, before)


def _dataset_filters(path):
    """{dataset name: (compression, shuffle)} for every dataset of an h5ad file, as None for a
    scalar or a null dataset (shape None, how anndata stores a None in uns): HDF5 cannot filter
    either."""
    import h5py

    found = {}
    with h5py.File(path, "r") as f:

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                unfilterable = obj.shape in (None, ())
                found[name] = None if unfilterable else (obj.compression, obj.shuffle)

        f.visititems(visit)
    return found


@pytest.mark.parametrize("mode", ["full", "no_obs"])
@pytest.mark.parametrize("obsm_frame", [False, True], ids=["arrays", "frame"])
def test_write_header_compress_gzips_every_dataset(tmp_path, mode, obsm_frame):
    """compress=True, the cell layout's header (docs/format.md section 7): every dataset -- obs
    in full mode, var with a categorical, uns, the annotation matrices and the empty X -- is
    gzip-compressed, the scalars are left unfiltered, and the header reads back as the
    uncompressed one does. The string scalars in uns are the case a shuffle option breaks:
    anndata passes it on to them and h5py refuses a filter on a scalar."""
    import anndata as ad
    import scipy.sparse as sp

    from cellstream.header import write_header

    a = _make_adata_for_header()
    a.obs_names = [f"BC{i:05d}" for i in range(a.n_obs)]
    a.var["symbol"] = [f"S{i % 7}" for i in range(a.n_vars)]  # repeated: stored as a categorical
    a.uns["nested"] = {
        "label": "text",
        "k": 3,
        "flag": True,
        "missing": None,
        "values": np.arange(4.0),
    }
    a.obsp["conn"] = sp.eye(a.n_obs, format="csr")
    a.varp["conn"] = sp.eye(a.n_vars, format="csr")
    if obsm_frame:
        a.obsm["meta"] = pd.DataFrame({"q": np.arange(a.n_obs)}, index=a.obs_names)
    plain, packed = tmp_path / "plain.h5ad", tmp_path / "packed.h5ad"
    write_header(a, plain, mode=mode)
    write_header(a, packed, mode=mode, compress=True)

    filters = _dataset_filters(packed)
    arrays = {name: f for name, f in filters.items() if f is not None}
    assert {compression for compression, _ in arrays.values()} == {"gzip"}, filters
    for name in (
        "X/indptr",
        "var/symbol/codes",
        "var/symbol/categories",
        "uns/nested/values",
        "obsm/X_pca",
        "varm/coef",
        "obsp/conn/data",
        "varp/conn/indptr",
    ):
        assert name in arrays, name
    if mode == "full":
        assert "obs/score" in arrays and "obs/sample/codes" in arrays
    for scalar in (
        "uns/pipeline_version",
        "uns/nested/label",
        "uns/nested/k",
        "uns/nested/missing",
    ):
        assert filters[scalar] is None, scalar
    # compress=False compresses nothing but a no_obs header's placeholder obs and empty X.
    for name, f in _dataset_filters(plain).items():
        placeholder = mode == "no_obs" and name.startswith(("obs/", "X/"))
        assert f in ((None, False), None) or (placeholder and f == ("gzip", True)), (name, f)

    expected, got = ad.read_h5ad(plain), ad.read_h5ad(packed)
    pd.testing.assert_frame_equal(got.obs, expected.obs)
    pd.testing.assert_frame_equal(got.var, expected.var)
    assert got.uns["pipeline_version"] == expected.uns["pipeline_version"]
    assert got.uns["nested"].keys() == expected.uns["nested"].keys()
    for key, value in expected.uns["nested"].items():
        np.testing.assert_array_equal(got.uns["nested"][key], value)
    for field in ("obsm", "varm"):
        assert getattr(got, field).keys() == getattr(expected, field).keys()
        for key, value in getattr(expected, field).items():
            if isinstance(value, pd.DataFrame):
                pd.testing.assert_frame_equal(getattr(got, field)[key], value)
            else:
                np.testing.assert_array_equal(getattr(got, field)[key], value)
    for field in ("obsp", "varp"):
        np.testing.assert_array_equal(
            getattr(got, field)["conn"].toarray(), getattr(expected, field)["conn"].toarray()
        )
    assert got.X.shape == expected.X.shape and got.X.nnz == 0


@pytest.mark.parametrize("mode", ["full", "no_obs"])
def test_write_header_writes_uncompressed_what_anndata_cannot_compress(tmp_path, mode):
    """anndata passes compression on to a zero-dimensional structured array in uns, and h5py
    refuses a filter on a scalar (codex): that header is written uncompressed, as 0.13.0 wrote
    it, rather than not at all."""
    import anndata as ad

    from cellstream.header import write_header

    a = _make_adata_for_header()
    a.uns["record"] = np.zeros((), dtype=[("count", "i4")])
    p = tmp_path / "header.h5ad"
    write_header(a, p, mode=mode, compress=True)
    filters = _dataset_filters(p)
    assert filters["uns/record"] is None
    for name, f in filters.items():
        placeholder = mode == "no_obs" and name.startswith(("obs/", "X/"))
        assert f in ((None, False), None) or (placeholder and f == ("gzip", True)), (name, f)
    got = ad.read_h5ad(p)
    np.testing.assert_array_equal(got.uns["record"], a.uns["record"])
    pd.testing.assert_frame_equal(got.var, a.var)


def test_write_header_writes_uncompressed_without_the_gzip_filter(tmp_path, monkeypatch):
    """h5py raises ValueError for compression="gzip" when its HDF5 was built without zlib
    (Gemini): a full header is then written uncompressed, as 0.13.0 wrote it. (A no_obs header
    needs deflate for its placeholder index, as in 0.13.0.)"""
    import anndata as ad
    from h5py._hl import filters

    from cellstream.header import write_header

    monkeypatch.setattr(filters, "encode", tuple(f for f in filters.encode if f != "gzip"))
    a = _make_adata_for_header()
    p = tmp_path / "header.h5ad"
    write_header(a, p, mode="full", compress=True)
    assert {f for f in _dataset_filters(p).values() if f is not None} == {(None, False)}
    pd.testing.assert_frame_equal(ad.read_h5ad(p).var, a.var)
