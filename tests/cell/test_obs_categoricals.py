"""#344 + #345 through the cell writers and readers.

A cell archive keeps an integer, float or boolean categorical obs column as it was written --
obs.parquet's copy, which every reader returns, now agrees with a full header.h5ad's -- and names the
groups of an integer one as pandas 2 does, on every pandas version: '0', '1', never '0.0'.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import cellstream
import cellstream.header
from cellstream.cell.archive_writer import CellArchiveWriter, concat_cell_archives
from cellstream.cell.reader import open_cell
from cellstream.packed.reader import PackedArchive
from tests._archive_helpers import write_obs_parquet_before_345
from tests.cell.conftest import make_cell_adata

_BIG = [2**53, 2**53 + 1]  # one float64 apart
_CATEGORICALS = ("g", "big", "frac", "flag")


def _adata(seed=7, prefix=None):
    """make_cell_adata plus one categorical per non-string kind, every seventh value missing."""
    a = make_cell_adata(seed=seed)
    if prefix is not None:
        a.obs_names = [f"{prefix}{i}" for i in range(a.n_obs)]
    codes = (np.arange(a.n_obs) % 2).astype(np.int8)
    codes[::7] = -1
    for name, categories, dtype in (
        ("g", [0, 1], "int64"),
        ("big", _BIG, "int64"),
        ("frac", [0.25, 0.5], "float64"),
        ("flag", [False, True], "bool"),
    ):
        a.obs[name] = pd.Categorical.from_codes(codes, categories=pd.Index(categories, dtype=dtype))
    return a


def _labels(p):
    return [g["label"] for g in json.loads(PackedArchive(p).member_bytes("groups.json"))["groups"]]


def _obs(p):
    store = open_cell(p)
    try:
        return store.obs.copy()
    finally:
        store.close()


def _assert_kept(p, written):
    """Every categorical reads back from obs.parquet as ``written``, and as header.h5ad holds it."""
    obs = _obs(p)
    header = PackedArchive(p).header_adata().obs
    for c in _CATEGORICALS:
        pd.testing.assert_series_equal(obs[c], header[c], check_exact=True)
    # Storage order permutes the rows of a grouped archive, so compare cell by cell.
    pd.testing.assert_frame_equal(
        obs[list(_CATEGORICALS)], written.loc[obs.index, list(_CATEGORICALS)], check_exact=True
    )


_NAMES = {
    "g": ["0", "1", "nan"],
    "big": [str(_BIG[0]), str(_BIG[1]), "nan"],
}


@pytest.mark.parametrize("group_by", [None, "g", "big"])
def test_write_sharded_keeps_the_categoricals_and_names_the_groups(tmp_path, group_by):
    a = _adata()
    p = tmp_path / "a.csad"

    cellstream.write_sharded(a, p, layout="cell", group_by=group_by, header="full")

    _assert_kept(p, a.obs)
    if group_by is not None:
        assert _labels(p) == _NAMES[group_by]
        store = open_cell(p)
        try:
            rows = store.read_group_adata("1" if group_by == "g" else str(_BIG[1]))
        finally:
            store.close()
        assert (rows.obs[group_by] == a.obs[group_by].cat.categories[1]).all()


def test_the_push_writer_keeps_the_categoricals(tmp_path):
    a = _adata()
    p = tmp_path / "push.csad"
    w = CellArchiveWriter(
        p, n_vars=a.n_vars, codec="pfordelta", value_dtype="uint16", header="full"
    )
    x = sp.csr_matrix(a.X)
    w.add_block(x[:100])
    w.add_block(x[100:])

    w.finalize(obs=a.obs, var=a.var, group_by="big")

    _assert_kept(p, a.obs)
    assert _labels(p) == _NAMES["big"]


def test_concat_keeps_the_categoricals_and_the_group_names(tmp_path):
    """concat_cell_archives reads each part's obs from obs.parquet, so the parts' integer groups
    came back as float64 and the merged archive was regrouped as '0.0' / '1.0' -- on pandas 2
    too. These parts share the column's categories; for parts that do not, see below."""
    parts = []
    for i in range(2):
        p = tmp_path / f"part{i}.csad"
        cellstream.write_sharded(
            _adata(seed=11 + i, prefix=f"p{i}_"), p, layout="cell", group_by="g"
        )
        parts.append(p)
    out = tmp_path / "concat.csad"

    concat_cell_archives(parts, out, header="full")

    assert _labels(out) == _NAMES["g"]
    _assert_kept(out, pd.concat([_obs(p) for p in parts]))


def _part(tmp_path, i, values, categories, dtype, **write):
    """A part whose obs column 'c' holds ``values`` (cycled) over ``categories``."""
    a = make_cell_adata(seed=11 + i)
    a.obs_names = [f"p{i}_{j}" for j in range(a.n_obs)]
    cycled = [values[j % len(values)] for j in range(a.n_obs)]
    a.obs["c"] = pd.Categorical(cycled, categories=pd.Index(categories, dtype=dtype))
    p = tmp_path / f"part{i}.csad"
    cellstream.write_sharded(a, p, layout="cell", **write)
    return p, a.obs["c"]


@pytest.mark.parametrize(
    "first,second,union",
    [
        # An all-missing subset keeps no categories. Beside it pd.concat picked bool and turned
        # every missing value into True. (codex.)
        pytest.param(
            ([None], [], "bool"), ([False, True], [False, True], "bool"), [False, True], id="empty"
        ),
        pytest.param(
            ([True, None], [True], "bool"), ([False], [False], "bool"), [False, True], id="bool"
        ),
        # Became float64 and, as a group_by column, the groups '0.0' / '1.0'.
        pytest.param(([1, None], [1], "int64"), ([0], [0], "int64"), [0, 1], id="int"),
        pytest.param(
            ([0.5, None], [0.5], "float64"), ([0.25], [0.25], "float64"), [0.25, 0.5], id="float"
        ),
    ],
)
def test_concat_unions_categories_that_differ_across_parts(tmp_path, first, second, union):
    """Parts subset from one AnnData usually differ, since anndata drops unused categories."""
    p0, c0 = _part(tmp_path, 0, *first)
    p1, c1 = _part(tmp_path, 1, *second)
    out = tmp_path / "concat.csad"

    concat_cell_archives([p0, p1], out)

    got = _obs(out)["c"]
    assert list(got.cat.categories) == union
    want = pd.concat([c0.astype(object), c1.astype(object)])
    pd.testing.assert_series_equal(got.astype(object), want.loc[got.index], check_names=False)


def test_concat_names_the_groups_of_an_integer_categorical_whose_categories_differ(tmp_path):
    p0, _ = _part(tmp_path, 0, [1, None], [1], "int64", group_by="c")
    p1, _ = _part(tmp_path, 1, [0, 2], [0, 2], "int64", group_by="c")
    out = tmp_path / "concat.csad"

    concat_cell_archives([p0, p1], out)

    assert _labels(out) == ["0", "1", "2", "nan"]


def test_concat_leaves_other_columns_to_pandas(tmp_path):
    """Only a non-string categorical every part holds is unioned: string categoricals that differ
    come out as plain strings, and categories of different dtypes as plain values, as before."""
    a0, s0 = _part(tmp_path, 0, ["a"], ["a"], object)
    a1, s1 = _part(tmp_path, 1, ["b"], ["b"], object)
    concat_cell_archives([a0, a1], tmp_path / "s.csad")
    b0, _ = _part(tmp_path, 2, [1], [1], "int8")
    b1, _ = _part(tmp_path, 3, [2], [2], "int64")
    concat_cell_archives([b0, b1], tmp_path / "i.csad")

    assert not isinstance(_obs(tmp_path / "s.csad")["c"].dtype, pd.CategoricalDtype)
    assert not isinstance(_obs(tmp_path / "i.csad")["c"].dtype, pd.CategoricalDtype)


def test_concat_of_ordered_categories_in_different_dtypes_does_not_raise(tmp_path):
    """CategoricalDtype calls ordered [0, 1] over int8 and over int64 equal, and pd.concat of
    the two raised "dtype of categories must be the same". (codex.) As plain values, they
    concatenate as they did before #345."""
    p0, c0 = _part(tmp_path, 0, [0, 1], [0, 1], "int8")
    p1, c1 = _part(tmp_path, 1, [1, 0], [0, 1], "int64")
    for p in (p0, p1):  # order the parts' categories, as an ordered column would be written
        store = open_cell(p)
        try:
            store.update_obs(store.obs.assign(c=store.obs["c"].cat.as_ordered()))
        finally:
            store.close()
    out = tmp_path / "concat.csad"

    concat_cell_archives([p0, p1], out)

    got = _obs(out)["c"]
    assert got.dtype == np.int64
    want = pd.concat([c0.astype(np.int64), c1.astype(np.int64)])
    assert (got == want.loc[got.index]).all()


def _cat(values, categories, dtype, ordered=False):
    return pd.Series(
        pd.Categorical(values, categories=pd.Index(categories, dtype=dtype), ordered=ordered)
    )


@pytest.mark.parametrize(
    "first,second",
    [
        # pd.concat of these turned the first part's missing values into True. (codex.)
        pytest.param(
            _cat([None, None], [], "bool", ordered=True),
            _cat([False, True], [False, True], "bool", ordered=True),
            id="ordered-boolean-beside-empty-categories",
        ),
        pytest.param(
            _cat([None, None], [], "bool"), pd.Series([False, True]), id="beside-a-plain-boolean"
        ),
    ],
)
def test_concat_never_turns_a_missing_boolean_into_true(first, second):
    """Whatever the mix, a missing value stays missing: what pd.concat cannot merge safely it
    gets as plain values, as obs.parquet read them before #345."""
    from cellstream.cell.archive_writer import _concat_obs

    parts = [
        pd.DataFrame({"c": first.values}, index=["a0", "a1"]),
        pd.DataFrame({"c": second.values}, index=["b0", "b1"]),
    ]

    got = _concat_obs(parts)["c"]

    assert list(got.isna()) == [True, True, False, False]
    assert list(got.iloc[2:]) == [False, True]


@pytest.mark.parametrize("group_by", ["g", "big"])
def test_update_obs_keeps_the_categoricals(tmp_path, group_by):
    """And is accepted for the store's own obs: on pandas 2 the 'big' archive's obs.parquet copy
    used to merge the two groups, so the guard refused update_obs(store.obs) outright."""
    a = _adata()
    p = tmp_path / "a.csad"
    cellstream.write_sharded(a, p, layout="cell", group_by=group_by, header="full")
    groups = PackedArchive(p).member_bytes("groups.json")

    store = open_cell(p)
    try:
        store.update_obs(store.obs.assign(qc_pass=True))
    finally:
        store.close()

    _assert_kept(p, a.obs)
    assert PackedArchive(p).member_bytes("groups.json") == groups


def test_update_var_carries_the_record_over(tmp_path):
    a = _adata()
    p = tmp_path / "a.csad"
    cellstream.write_sharded(a, p, layout="cell", group_by="g", header="full")
    before = PackedArchive(p).member_bytes("obs.parquet")

    store = open_cell(p)
    try:
        store.update_var(store.var.assign(flagged=False))
    finally:
        store.close()

    assert PackedArchive(p).member_bytes("obs.parquet") == before
    _assert_kept(p, a.obs)


def test_an_archive_written_before_the_record_reads_as_it_always_has(tmp_path, monkeypatch):
    a = _adata()
    p = tmp_path / "old.csad"
    with monkeypatch.context() as m:
        m.setattr(cellstream.header, "write_obs_parquet", write_obs_parquet_before_345)
        cellstream.write_sharded(a, p, layout="cell", group_by="g")

    obs = _obs(p)

    assert obs["g"].dtype == np.float64  # pd.read_parquet's values, as before
    assert _labels(p) == _NAMES["g"]  # written by #344's names
