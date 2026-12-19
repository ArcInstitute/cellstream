"""In-place metadata edits on a layout='cell' archive: obs / var (#338), every header field (#349).

``update_obs_packed`` / ``update_var_packed`` truncate the archive at ``shard_region_end`` and
re-append the metadata tail (docs/format.md section 2.4). A cell archive keeps its matrix in three
members BELOW that boundary -- ``x_payload``, ``x_offsets``, ``x_indptr`` -- so the truncation never
touches their bytes, and an edit has only the tail to rewrite. Every cell archive was refused
instead: the rewrite carried only ``role == "shard"`` members across.
"""

from __future__ import annotations

import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import cellstream
from cellstream.cell.reader import open_cell
from cellstream.manifest import EDIT_TOKEN
from cellstream.packed.writer import (
    update_header_packed,
    update_obs_packed,
    update_var_packed,
)
from tests.cell.conftest import _assert_matrix_equal, make_cell_adata

_DATA_MEMBERS = ("x_payload", "x_offsets", "x_indptr")
_ANNOTATION_SLOTS = ("obsm", "varm", "obsp", "varp")
_GROUPED = {"group_by": "target_gene", "reference": "t00"}
_CASES = {
    "pfordelta": {"codec": "pfordelta"},
    "pfordelta-grouped": {"codec": "pfordelta", **_GROUPED},
    "zstd-grouped": {"codec": "zstd", **_GROUPED},
}


def _write(tmp_path, case, **options):
    a = make_cell_adata(annotations=True)
    # A per-sample QC column, the kind the issue drops so that parts share one var for
    # concat_cell_archives.
    a.var["total_counts"] = np.asarray(a.X.sum(axis=0)).ravel().astype(np.int64)
    p = tmp_path / "a.csad"
    cellstream.write_sharded(a, p, layout="cell", payload_checksum=True, **_CASES[case], **options)
    return p


def _state(p):
    """Everything an obs / var edit must leave alone, plus obs and var themselves.

    Opened through CellStore first, so a pending ``.tailbak`` is recovered by the cell reader's
    own open, and every member is read through that store's footer.
    """
    store = open_cell(p)
    pa = store._packed
    try:
        return {
            "entries": [m for m in pa.members if m["name"] in _DATA_MEMBERS],
            "data": {n: pa.member_bytes(n) for n in _DATA_MEMBERS},
            "manifest": pa.member_bytes("manifest.json"),
            "groups": pa.member_bytes("groups.json") if pa.has_member("groups.json") else None,
            "X": store.gather_rows(np.arange(store.n_obs)),
            "payload_verified": store.verify_payload(),
            "obs": store.obs.copy(),
            "var": store.var.copy(),
            "uns": dict(store.uns),
            **{slot: dict(getattr(store, slot)) for slot in _ANNOTATION_SLOTS},
        }
    finally:
        store.close()


def _assert_only_the_token_changed(before, after):
    """``after``, the bytes of manifest.json after an edit, are ``before``'s with only the edit
    token replaced: every edit gives the archive a new one, and re-emits the rest as it was
    (#354)."""
    old, new = json.loads(before)[EDIT_TOKEN], json.loads(after)[EDIT_TOKEN]
    assert new != old
    assert before.count(old.encode()) == 1
    assert after == before.replace(old.encode(), new.encode())


def _assert_only_edited_changed(p, before, after, edited, *, rolled_back=False):
    # The data region is untouched: same bytes, and the same footer entries -- so the same
    # offsets -- for all three members.
    assert after["entries"] == before["entries"]
    assert after["data"] == before["data"]
    assert before["payload_verified"] and after["payload_verified"]
    _assert_matrix_equal(after["X"], before["X"], "X")
    # The rest of the tail is carried over: manifest.json with a new edit token, or as it was
    # when the edit was rolled back.
    if rolled_back:
        assert after["manifest"] == before["manifest"]
    else:
        _assert_only_the_token_changed(before["manifest"], after["manifest"])
    assert after["groups"] == before["groups"]
    other = "var" if edited == "obs" else "obs"
    pd.testing.assert_frame_equal(after[other], before[other])
    assert after["uns"] == before["uns"]
    for slot in _ANNOTATION_SLOTS:
        assert set(after[slot]) == set(before[slot]), f"{slot} keys"
        for k in before[slot]:
            _assert_matrix_equal(after[slot][k], before[slot][k], f"{slot}[{k!r}]")
    # The edit completed: its crash-rollback backup is gone.
    assert not p.with_suffix(p.suffix + ".tailbak").exists()


@pytest.mark.parametrize("case", sorted(_CASES))
def test_update_var_packed_on_a_cell_archive(tmp_path, case):
    """The issue's repro: drop a var column in place."""
    p = _write(tmp_path, case)
    before = _state(p)
    new_var = before["var"].drop(columns=["total_counts"])

    update_var_packed(p, new_var)

    after = _state(p)
    pd.testing.assert_frame_equal(after["var"], new_var)
    _assert_only_edited_changed(p, before, after, "var")


@pytest.mark.parametrize("case", sorted(_CASES))
def test_update_obs_packed_on_a_cell_archive(tmp_path, case):
    p = _write(tmp_path, case)
    before = _state(p)
    new_obs = before["obs"].copy()
    new_obs["qc_pass"] = np.arange(len(new_obs)) % 2 == 0

    update_obs_packed(p, new_obs)

    after = _state(p)
    pd.testing.assert_frame_equal(after["obs"], new_obs)
    _assert_only_edited_changed(p, before, after, "obs")


def test_update_var_packed_on_an_empty_cell_archive(tmp_path):
    """n_obs == 0: x_payload is 0 bytes long and shares its offset with x_offsets."""
    var = pd.DataFrame({"total_counts": np.arange(30)}, index=[f"g{j}" for j in range(30)])
    p = tmp_path / "empty.csad"
    cellstream.write_sharded(
        ad.AnnData(X=sp.csr_matrix((0, 30), dtype="uint16"), obs=pd.DataFrame(index=[]), var=var),
        p,
        layout="cell",
        codec="pfordelta",
    )
    before = _state(p)
    payload, offsets = before["entries"][:2]
    assert payload["length"] == 0 and payload["offset"] == offsets["offset"]
    new_var = before["var"].drop(columns=["total_counts"])

    update_var_packed(p, new_var)

    after = _state(p)
    pd.testing.assert_frame_equal(after["var"], new_var)
    _assert_only_edited_changed(p, before, after, "var")


def test_update_obs_packed_on_a_push_archive_with_an_integer_obs_index(tmp_path):
    """The push writer stores the obs it is handed: given a default integer index, obs.parquet
    keeps it as int64 while header.h5ad holds anndata's string obs_names. The edit compared the
    two indexes as they were, so it refused ``store.obs`` plus a column as a reordering.
    """
    from cellstream.cell.archive_writer import CellArchiveWriter

    a = make_cell_adata()
    p = tmp_path / "push.csad"
    w = CellArchiveWriter(p, n_vars=a.n_vars, codec="pfordelta", value_dtype="uint16")
    w.add_block(a.X[:100])
    w.add_block(a.X[100:])
    w.finalize(obs=a.obs.reset_index(drop=True), var=a.var)
    before = _state(p)
    assert before["obs"].index.dtype == np.int64  # the case: not anndata's string names
    new_obs = before["obs"].copy()
    new_obs["qc_pass"] = np.arange(len(new_obs)) % 2 == 0

    update_obs_packed(p, new_obs)

    after = _state(p)
    pd.testing.assert_frame_equal(after["obs"], new_obs)
    _assert_only_edited_changed(p, before, after, "obs")


def test_update_obs_packed_refuses_a_reorder_of_labels_equal_as_strings(tmp_path):
    """The index check is exact: cast to strings on pandas 2, the label "nan" and a missing label
    are the same, so a check on string casts let a swap of those two rows through -- obs
    annotations moved onto each other's X rows. Both members keep the distinction, so both
    comparisons can be exact.
    """
    from cellstream.cell.archive_writer import CellArchiveWriter

    a = make_cell_adata(n_obs=6, n_vars=5)
    obs = a.obs.set_axis(pd.CategoricalIndex(["nan", None, "c2", "c3", "c4", "c5"]))
    p = tmp_path / "push.csad"
    w = CellArchiveWriter(p, n_vars=a.n_vars, codec="pfordelta", value_dtype="uint16")
    w.add_block(a.X)
    w.finalize(obs=obs, var=a.var)
    stored = _state(p)["obs"]
    swapped = stored.iloc[[1, 0, 2, 3, 4, 5]]
    # The case: the swap exchanges a missing label and the label "nan". (Not asserted through
    # astype(str), which keeps the missing value on pandas 3. codex.)
    assert pd.isna(swapped.index[0]) and swapped.index[1] == "nan"
    before = p.read_bytes()

    with pytest.raises(ValueError, match="index does not match"):
        update_obs_packed(p, swapped)

    assert p.read_bytes() == before


def test_update_obs_packed_keeps_integer_obs_names_against_a_float_index(tmp_path):
    """A float index whose values equal the archive's integer obs ids is accepted -- 0.0 matches
    0 -- but must NOT rename the cells: the stored names stay integer (obs.parquet int64,
    header.h5ad '0'..), never float ('0.0'). pandas' ``.equals`` took the int64 index beside a
    float64 one as float64 and then wrote the float index straight through, renaming every cell
    (#355).
    """
    from cellstream.cell.archive_writer import CellArchiveWriter
    from cellstream.packed.reader import PackedArchive

    a = make_cell_adata()
    p = tmp_path / "push.csad"
    w = CellArchiveWriter(p, n_vars=a.n_vars, codec="pfordelta", value_dtype="uint16")
    w.add_block(a.X)
    w.finalize(obs=a.obs.reset_index(drop=True), var=a.var)
    before = _state(p)
    before_names = PackedArchive(p).header_adata().obs_names
    assert before["obs"].index.dtype == np.int64  # push writer kept the integer index
    new_obs = before["obs"].copy()
    new_obs["qc_pass"] = np.arange(len(new_obs)) % 2 == 0
    new_obs = new_obs.set_axis(new_obs.index.astype("float64"))  # the case: a float index

    update_obs_packed(p, new_obs)

    after = _state(p)
    assert after["obs"].index.dtype == np.int64  # not renamed to float64
    assert after["obs"].index.equals(before["obs"].index)
    assert list(after["obs"]["qc_pass"]) == list(new_obs["qc_pass"])  # the edit landed
    # header.h5ad keeps '0'.., never '0.0'..
    assert PackedArchive(p).header_adata().obs_names.equals(before_names)
    _assert_only_edited_changed(p, before, after, "obs")


def test_update_obs_packed_refuses_a_float_index_that_collapses_integer_ids(tmp_path):
    """At or above 2**53 float64 cannot hold every integer id, so neighbouring ids round onto one
    float. Compared as float64 (pandas ``.equals``) a swap of two such rows cast to float passed
    the index check and stored obs on the wrong X rows; compared exactly it is refused (#355).
    """
    from cellstream.cell.archive_writer import CellArchiveWriter

    a = make_cell_adata(n_obs=6, n_vars=5)
    base = 2**53
    obs = a.obs.set_axis(pd.Index(base + np.arange(6), dtype="int64"))
    p = tmp_path / "push.csad"
    w = CellArchiveWriter(p, n_vars=a.n_vars, codec="pfordelta", value_dtype="uint16")
    w.add_block(a.X)
    w.finalize(obs=obs, var=a.var)
    stored = _state(p)["obs"]
    assert stored.index.dtype == np.int64
    order = [1, 0, 2, 3, 4, 5]
    swapped = stored.iloc[order].set_axis(stored.index[order].astype("float64"))
    # The case: 2**53 and 2**53+1 both round to 2**53 in float64, so the swap looks aligned.
    assert swapped.index[0] == swapped.index[1]
    before = p.read_bytes()

    with pytest.raises(ValueError, match="index does not match"):
        update_obs_packed(p, swapped)

    assert p.read_bytes() == before


def test_update_obs_packed_keeps_obs_parquet_s_index_given_the_header_s_names(tmp_path):
    """An obs carrying header.h5ad's string names -- here cellstream.read_h5ad's, on a push
    archive whose obs.parquet keeps an int64 index -- matches the header's copy, and was then
    written to obs.parquet under those names: its index became the strings '0', '1', ..., the
    rename #355 fixed for a float index. Each copy keeps its own index."""
    from cellstream.packed.reader import PackedArchive

    p = _write_push(tmp_path, pd.RangeIndex(240))
    before = _state(p)
    header_names = PackedArchive(p).header_adata().obs_names
    new_obs = cellstream.read_h5ad(p).obs.copy()
    assert before["obs"].index.dtype == np.int64  # the case: obs.parquet's own index ...
    assert new_obs.index.equals(header_names)  # ... and an obs carrying the header's names
    new_obs["qc_pass"] = np.arange(len(new_obs)) % 2 == 0

    update_obs_packed(p, new_obs)

    after = _state(p)
    assert after["obs"].index.identical(before["obs"].index)  # still int64 0, 1, ...
    assert PackedArchive(p).header_adata().obs_names.identical(header_names)
    np.testing.assert_array_equal(after["obs"]["qc_pass"], new_obs["qc_pass"])  # the edit landed
    _assert_only_edited_changed(p, before, after, "obs")


def test_update_header_keeps_obs_parquet_s_index_name_beside_a_frame_on_that_index(tmp_path):
    """obs.parquet keeps an index named ``_index``, which header.h5ad reads back unnamed (anndata's
    convention for that name). AnnData renames an obsm DataFrame's index in place to the header's
    name when it is assigned, and a frame built on ``obs.index`` shares that Index object with the
    new obs -- so obs.parquet, written from the caller's frame, lost its name (codex)."""
    a = make_cell_adata()
    a.obs.index = a.obs.index.rename("_index")
    p = tmp_path / "named.csad"
    cellstream.write_sharded(a, p, layout="cell", codec="pfordelta")
    before = _state(p)
    store = open_cell(p)
    try:
        assert store.obs.index.name == "_index"  # the case: obs.parquet's name ...
        assert store._packed.header_adata().obs_names.name is None  # ... which the header lacks
        obs = store.obs.copy()
        obs["qc_pass"] = np.arange(len(obs)) % 2 == 0
        ids = np.arange(len(obs), dtype=np.float64)
        store.update_header(obs=obs, obsm={"k": pd.DataFrame({"u": ids}, index=obs.index)})
    finally:
        store.close()

    after = _state(p)
    assert after["obs"].index.identical(before["obs"].index)  # name '_index' included
    np.testing.assert_array_equal(after["obsm"]["k"]["u"].to_numpy(), ids)


def _index_only_reads_drop_rows(monkeypatch):
    """pyarrow before 26 reads a parquet table of no column as zero rows when the index is kept
    only as pandas metadata: ``pd.read_parquet(columns=[])`` gave an empty index (measured on
    pyarrow 25.0.1). Simulated for every index-only read, so the test runs on any pyarrow."""
    real = pd.read_parquet

    def read_parquet(source, columns=None, **kwargs):
        out = real(source, columns=columns, **kwargs)
        return out.iloc[:0] if columns == [] else out

    monkeypatch.setattr(pd, "read_parquet", read_parquet)


@pytest.mark.parametrize("columns", [True, False], ids=["with-columns", "no-column"])
def test_update_obs_packed_on_an_index_kept_as_parquet_metadata(tmp_path, monkeypatch, columns):
    """An obs.parquet whose RangeIndex is kept only as pandas metadata (``to_parquet(index=None)``,
    which no cellstream writer does) read alone as EMPTY on pyarrow before 26, and every obs edit
    now relabels obs.parquet with that read: one with columns raised a length mismatch, and one
    with no column took the empty index and committed a zero-row obs.parquet beside 240 cells
    (codex). The index is read again, whole, when it comes back short."""
    import cellstream.header

    def write_obs_parquet(obs, path):  # the writer's obs.iloc[perm] holds 0..239 as int64
        obs.set_axis(pd.RangeIndex(len(obs)), axis="index").to_parquet(path, compression="zstd")

    with monkeypatch.context() as m:
        m.setattr(cellstream.header, "write_obs_parquet", write_obs_parquet)
        p = _write_push(tmp_path, pd.RangeIndex(240))
    before = _state(p)
    new_obs = cellstream.read_h5ad(p).obs.copy()  # the header's names, as the fix needs
    if columns:
        new_obs["qc_pass"] = np.arange(len(new_obs)) % 2 == 0
    else:
        new_obs = new_obs.iloc[:, :0]
    _index_only_reads_drop_rows(monkeypatch)

    update_obs_packed(p, new_obs)

    monkeypatch.undo()
    after = _state(p)
    assert len(after["obs"]) == 240
    assert after["obs"].index.equals(before["obs"].index)  # obs.parquet's own labels, 0..239
    assert list(after["obs"].columns) == list(new_obs.columns)
    _assert_only_edited_changed(p, before, after, "obs")


@pytest.mark.parametrize("columns", [True, False], ids=["with-columns", "no-column"])
def test_update_obs_packed_refuses_copies_of_different_lengths(tmp_path, monkeypatch, columns):
    """pandas lets a frame with no column take an index of any length, so an obs.parquet index
    shorter than the archive -- read short, or stored short -- would have been written as a
    copy with fewer rows than cells. The edit refuses before touching the archive (codex)."""
    import cellstream.packed.writer as W

    p = _write_push(tmp_path, pd.RangeIndex(240), header="full")
    new_obs = cellstream.read_h5ad(p).obs  # the header's names: it passes the index check
    new_obs = new_obs.assign(qc_pass=True) if columns else new_obs.iloc[:, :0]
    real = W._parquet_obs_index
    monkeypatch.setattr(W, "_parquet_obs_index", lambda pa: real(pa)[:-1])
    before = p.read_bytes()

    with pytest.raises(ValueError, match="disagree on the number of cells"):
        update_obs_packed(p, new_obs)

    assert p.read_bytes() == before


def test_interrupted_cell_edit_rolls_back_on_open(tmp_path, monkeypatch):
    """A crash mid-rewrite leaves the archive cut at shard_region_end plus its ``.tailbak``; the
    next open restores the old tail (section 2.4). That path could not run on a cell archive
    before #338 -- every edit was refused before the backup was taken.
    """
    import cellstream.packed.writer as W

    p = _write(tmp_path, "pfordelta-grouped")
    before = _state(p)

    def _crash(*args, **kwargs):
        raise RuntimeError("crash mid-rewrite")

    monkeypatch.setattr(W, "_finalize_tail", _crash)
    with pytest.raises(RuntimeError, match="crash mid-rewrite"):
        update_var_packed(p, before["var"].drop(columns=["total_counts"]))
    monkeypatch.undo()
    assert p.with_suffix(p.suffix + ".tailbak").exists()

    after = _state(p)  # CellStore's open recovers the tail
    pd.testing.assert_frame_equal(after["var"], before["var"])
    _assert_only_edited_changed(p, before, after, "var", rolled_back=True)


# ------------------------------------------------- the group_by column (#339)
#
# groups.json -- the spans read_group() / group_spans() serve -- is carried over byte-for-byte, so
# an obs edit must keep the labels those spans were planned from. They are compared the way the
# writer names groups, every missing flavour being one label (#294) -- kept apart from the literal
# "nan" the writer also maps there.


def _rename_a_group(col):
    """The issue's repro: every row of one group relabelled."""
    return col.replace({"t01": "t01_renamed"})


def _move_a_row(col):
    """One row into another existing group: no new label appears, yet the span the row sits in no
    longer holds only its own label."""
    col = col.copy()
    col.iloc[int(np.flatnonzero(col.to_numpy() == "t01")[0])] = "t02"
    return col


def _mark_a_row_missing(col):
    col = col.copy()
    col.iloc[int(np.flatnonzero(col.to_numpy() == "t01")[0])] = None
    return col


@pytest.mark.parametrize(
    "relabel", [_rename_a_group, _move_a_row, _mark_a_row_missing], ids=lambda f: f.__name__
)
def test_update_obs_packed_refuses_relabelling_the_group_by_column(tmp_path, relabel):
    p = _write(tmp_path, "pfordelta-grouped")
    obs = _state(p)["obs"]
    new_obs = obs.assign(target_gene=relabel(obs["target_gene"]))
    before = p.read_bytes()

    with pytest.raises(ValueError, match="changes the group label of"):
        update_obs_packed(p, new_obs)

    assert p.read_bytes() == before


def test_update_obs_packed_refuses_dropping_the_group_by_column(tmp_path):
    p = _write(tmp_path, "pfordelta-grouped")
    obs = _state(p)["obs"]
    before = p.read_bytes()

    with pytest.raises(ValueError, match="has no 'target_gene' column"):
        update_obs_packed(p, obs.drop(columns=["target_gene"]))

    assert p.read_bytes() == before


def test_update_obs_packed_accepts_the_group_by_column_in_another_dtype(tmp_path):
    """Labels are compared, not stored values: a categorical holding the same labels leaves every
    group as it was."""
    p = _write(tmp_path, "pfordelta-grouped")
    before = _state(p)
    new_obs = before["obs"].assign(target_gene=before["obs"]["target_gene"].astype("category"))

    update_obs_packed(p, new_obs)

    after = _state(p)
    pd.testing.assert_frame_equal(after["obs"], new_obs)
    _assert_only_edited_changed(p, before, after, "obs")


def _write_with_t03_as(tmp_path, value):
    """A grouped cell archive whose t03 rows carry ``value`` -- a missing one, or a literal."""
    a = make_cell_adata()
    col = a.obs["target_gene"].astype(object)
    col[col == "t03"] = value
    a.obs["target_gene"] = col
    p = tmp_path / "m.csad"
    cellstream.write_sharded(a, p, layout="cell", codec="pfordelta", **_GROUPED)
    return p


@pytest.mark.parametrize("flavour", [None, np.nan, pd.NA], ids=["None", "NaN", "NA"])
def test_update_obs_packed_accepts_another_missing_flavour_in_the_group_by_column(
    tmp_path, flavour
):
    """#294: the writer names every missing value, whatever its flavour, as the one group "nan",
    so writing a missing label as another flavour moves no row out of that group."""
    p = _write_with_t03_as(tmp_path, None)
    before = _state(p)
    stored = before["obs"]["target_gene"]
    missing = stored.isna().to_numpy()
    assert missing.any()  # the case: the archive has a "nan" group
    new = stored.astype(object)
    new[missing] = flavour

    update_obs_packed(p, before["obs"].assign(target_gene=new))

    _assert_only_edited_changed(p, before, _state(p), "obs")


@pytest.mark.parametrize(
    ("stored_as", "edited_to"), [(None, "nan"), ("nan", None)], ids=["missing-to-literal", "back"]
)
def test_update_obs_packed_refuses_trading_a_missing_label_for_the_literal_nan(
    tmp_path, stored_as, edited_to
):
    """One group to this writer, but not to one before #294, which named missing rows 'None' or
    '<NA>': the literal "nan" would then be a label no record carries. A partial swap would also
    leave a column holding both, which no writer accepts (validate_group_label_collision)."""
    p = _write_with_t03_as(tmp_path, stored_as)
    obs = _state(p)["obs"]
    col = obs["target_gene"]
    rows = (col.isna() if stored_as is None else col == "nan").to_numpy()
    assert rows.any()  # the case: the t03 rows carry stored_as
    new = col.astype(object)
    new[rows] = edited_to
    before = p.read_bytes()

    with pytest.raises(ValueError, match="changes the group label of"):
        update_obs_packed(p, obs.assign(target_gene=new))

    assert p.read_bytes() == before


def _write_int_categorical(tmp_path, monkeypatch):
    """Grouped by an integer categorical with a missing value, and written as before #345:
    header.h5ad keeps it categorical ('1') while that obs.parquet reads it back as float64 ('1.0').
    (An archive written since records the categorical, and its two copies agree.)"""
    import cellstream.header
    from tests._archive_helpers import write_obs_parquet_before_345

    a = make_cell_adata()
    codes = (np.arange(a.n_obs) % 3).astype(np.int8)
    codes[::7] = -1
    a.obs["batch"] = pd.Categorical.from_codes(codes, categories=pd.Index([0, 1, 2], dtype="int64"))
    p = tmp_path / "b.csad"
    with monkeypatch.context() as m:
        m.setattr(cellstream.header, "write_obs_parquet", write_obs_parquet_before_345)
        cellstream.write_sharded(
            a, p, layout="cell", codec="pfordelta", group_by="batch", header="full"
        )
    assert _state(p)["obs"]["batch"].dtype == np.float64  # the case: the copies disagree
    return p


@pytest.mark.parametrize("copy", ["obs.parquet", "header.h5ad"])
def test_update_obs_packed_accepts_the_column_from_either_stored_copy(tmp_path, monkeypatch, copy):
    """The archive stores obs twice, and the copies can name the same groups differently: in an
    archive written before #345, an integer categorical with a missing value stays categorical in
    header.h5ad ('1') but reads back from obs.parquet as float64 ('1.0'). An unchanged column taken
    from either -- the obs a reader returns is obs.parquet's -- keeps every group as written, so
    both pass."""
    from cellstream.packed.reader import PackedArchive

    p = _write_int_categorical(tmp_path, monkeypatch)
    before = _state(p)
    obs = before["obs"] if copy == "obs.parquet" else PackedArchive(p).header_adata().obs

    update_obs_packed(p, obs.assign(qc_pass=True))

    _assert_only_edited_changed(p, before, _state(p), "obs")


def test_update_obs_packed_reports_a_relabel_against_the_closer_copy(tmp_path, monkeypatch):
    """One row relabelled in obs.parquet's copy: the refusal counts that one row and names it.
    Measured against the header's copy instead, every row would differ ('0' against '0.0'), and
    the first one reported would be a row the edit never touched. (codex.)"""
    p = _write_int_categorical(tmp_path, monkeypatch)
    obs = _state(p)["obs"]
    i = int(np.flatnonzero(obs["batch"].to_numpy() == 0)[3])
    new = obs["batch"].copy()
    new.iloc[i] = 1.0
    before = p.read_bytes()

    with pytest.raises(ValueError) as ei:
        update_obs_packed(p, obs.assign(batch=new))

    msg = str(ei.value)
    assert f"changes the group label of 1 of {len(obs)} rows" in msg
    assert f"(first: row {i}, {obs.index[i]!r}," in msg
    assert p.read_bytes() == before


def test_update_obs_packed_refuses_a_match_with_a_copy_that_merges_groups(tmp_path, monkeypatch):
    """obs.parquet's copy counts only while it groups the rows as the header's does. A read-back
    lossy enough to merge two groups -- integer categories 2**53 and 2**53 + 1 come back as one
    float64 from an obs.parquet written before #345 -- would otherwise let an edit write that merge
    into both copies while groups.json still holds the two groups. Simulated here by merging t02
    into t01 on read."""
    import cellstream.packed.writer as W

    p = _write(tmp_path, "pfordelta-grouped", header="full")
    obs = _state(p)["obs"]
    merged = obs["target_gene"].replace({"t02": "t01"})
    real = W._parquet_obs_column
    monkeypatch.setattr(
        W, "_parquet_obs_column", lambda pa, name: real(pa, name).replace({"t02": "t01"})
    )
    before = p.read_bytes()

    with pytest.raises(ValueError, match="against the stored column in header.h5ad"):
        update_obs_packed(p, obs.assign(target_gene=merged))

    assert p.read_bytes() == before


def test_update_obs_packed_on_an_ungrouped_archive_may_drop_any_column(tmp_path):
    """No group_by, no groups.json: nothing in the archive depends on target_gene."""
    p = _write(tmp_path, "pfordelta")
    before = _state(p)
    new_obs = before["obs"].drop(columns=["target_gene"])

    update_obs_packed(p, new_obs)

    after = _state(p)
    pd.testing.assert_frame_equal(after["obs"], new_obs)
    _assert_only_edited_changed(p, before, after, "obs")


def test_update_obs_packed_refuses_an_archive_whose_obs_already_lost_the_column(
    tmp_path, monkeypatch
):
    """An edit made before this check could drop the group_by column. The labels groups.json was
    planned from are then gone, so no new column can be checked against them: refused, even one
    that restores the column."""
    import cellstream.packed.writer as W

    p = _write(tmp_path, "pfordelta-grouped")
    obs = _state(p)["obs"]
    monkeypatch.setattr(W, "_refuse_group_by_change", lambda *a, **k: None)
    update_obs_packed(p, obs.drop(columns=["target_gene"]))  # what an edit before #339 did
    monkeypatch.undo()
    before = p.read_bytes()

    with pytest.raises(ValueError, match="stored obs has no 'target_gene' column"):
        update_obs_packed(p, obs)

    assert p.read_bytes() == before


# ------------------------------------------------- CellStore.update_obs / update_var


def test_cellstore_update_var_refreshes_the_store(tmp_path):
    """The store that made the edit shows it at once, its cached var included, and X keeps
    decoding through the store's existing mmap: nothing below shard_region_end moved."""
    p = _write(tmp_path, "pfordelta-grouped")
    before = _state(p)
    store = open_cell(p)
    try:
        assert "total_counts" in store.var.columns  # cached before the edit
        spans = store.group_spans()

        store.update_var(store.var.drop(columns=["total_counts"]))

        assert "total_counts" not in store.var.columns
        _assert_matrix_equal(store.gather_rows(np.arange(store.n_obs)), before["X"], "X")
        assert store.group_spans() == spans
        pd.testing.assert_frame_equal(store.obs, before["obs"])
    finally:
        store.close()
    after = _state(p)
    pd.testing.assert_frame_equal(after["var"], before["var"].drop(columns=["total_counts"]))
    _assert_only_edited_changed(p, before, after, "var")


def test_cellstore_update_obs_shows_through_its_view(tmp_path):
    """An AnnDataView reads obs through its store, so the store's edit is the view's."""
    p = _write(tmp_path, "pfordelta")
    store = open_cell(p)
    try:
        view = store.to_anndata(backed=True)
        new_obs = view.obs.copy()
        new_obs["qc_pass"] = True

        store.update_obs(new_obs)

        pd.testing.assert_frame_equal(view.obs, new_obs)
    finally:
        store.close()


def test_cellstore_refused_edit_changes_nothing(tmp_path):
    p = _write(tmp_path, "pfordelta")
    store = open_cell(p)
    try:
        obs = store.obs.copy()
        before = p.read_bytes()
        with pytest.raises(ValueError, match="index does not match"):
            store.update_obs(obs.iloc[::-1])
        assert p.read_bytes() == before
        pd.testing.assert_frame_equal(store.obs, obs)
    finally:
        store.close()


def test_cellstore_update_obs_refuses_relabelling_its_groups(tmp_path):
    """#339 through the store: refused before the tail is touched, so the store keeps serving the
    groups and the obs it had."""
    p = _write(tmp_path, "pfordelta-grouped")
    store = open_cell(p)
    try:
        obs = store.obs.copy()
        spans = store.group_spans()
        before = p.read_bytes()
        with pytest.raises(ValueError, match="changes the group label of"):
            store.update_obs(obs.assign(target_gene=_rename_a_group(obs["target_gene"])))
        assert p.read_bytes() == before
        assert store.group_spans() == spans
        pd.testing.assert_frame_equal(store.obs, obs)
    finally:
        store.close()


def test_cellstore_edit_interrupted_mid_rewrite_is_rolled_back(tmp_path, monkeypatch):
    """A crash after the truncation: the store re-reads its footer on the way out, which applies
    the ``.tailbak`` -- so the store keeps serving the old metadata, not a torn tail."""
    import cellstream.packed.writer as W

    p = _write(tmp_path, "pfordelta-grouped")
    before = _state(p)

    def _crash(*args, **kwargs):
        raise RuntimeError("crash mid-rewrite")

    store = open_cell(p)
    try:
        monkeypatch.setattr(W, "_finalize_tail", _crash)
        with pytest.raises(RuntimeError, match="crash mid-rewrite"):
            store.update_var(store.var.drop(columns=["total_counts"]))
        monkeypatch.undo()

        assert not p.with_suffix(p.suffix + ".tailbak").exists()
        pd.testing.assert_frame_equal(store.var, before["var"])
        _assert_matrix_equal(store.gather_rows(np.arange(store.n_obs)), before["X"], "X")
    finally:
        store.close()
    _assert_only_edited_changed(p, before, _state(p), "var", rolled_back=True)


# ------------------------------------------------- update_header (#349)
#
# update_header generalizes the obs/var tail edit to every header.h5ad field
# (uns/obsm/varm/obsp/varp). Those live only in header.h5ad, which the tail rewrite already
# regenerates, so a change there touches neither X nor obs.parquet. update_all writes back the
# fields the store has loaded, and only those.


@pytest.mark.parametrize("case", sorted(_CASES))
def test_update_header_replaces_obsm_leaves_x_obs_var_uns_untouched(tmp_path, case):
    p = _write(tmp_path, case)
    before = _state(p)
    old = before["obsm"]["X_pca"]
    new_pca = np.arange(old.size, dtype=np.float32).reshape(old.shape)

    store = open_cell(p)
    try:
        store.update_header(obsm={"X_pca": new_pca})
    finally:
        store.close()

    after = _state(p)
    _assert_matrix_equal(after["obsm"]["X_pca"], new_pca, "obsm['X_pca']")
    assert after["entries"] == before["entries"]
    assert after["data"] == before["data"]
    assert before["payload_verified"] and after["payload_verified"]
    _assert_matrix_equal(after["X"], before["X"], "X")
    pd.testing.assert_frame_equal(after["obs"], before["obs"])
    pd.testing.assert_frame_equal(after["var"], before["var"])
    assert after["uns"] == before["uns"]
    assert not p.with_suffix(p.suffix + ".tailbak").exists()


def test_update_header_adds_an_obsm_key(tmp_path):
    p = _write(tmp_path, "pfordelta")
    before = _state(p)
    n_obs = len(before["obs"])
    umap = np.linspace(0, 1, n_obs * 2, dtype=np.float32).reshape(n_obs, 2)

    store = open_cell(p)
    try:
        store.update_header(obsm={**store.obsm, "X_umap": umap})
    finally:
        store.close()

    after = _state(p)
    assert set(after["obsm"]) == {"X_pca", "X_umap"}
    _assert_matrix_equal(after["obsm"]["X_umap"], umap, "obsm['X_umap']")
    _assert_matrix_equal(after["obsm"]["X_pca"], before["obsm"]["X_pca"], "obsm['X_pca']")


def test_update_header_replaces_uns(tmp_path):
    p = _write(tmp_path, "pfordelta")
    before = _state(p)

    store = open_cell(p)
    try:
        store.update_header(uns={"method": "umap", "seed": 7})
    finally:
        store.close()

    after = _state(p)
    assert after["uns"]["method"] == "umap" and int(after["uns"]["seed"]) == 7
    _assert_matrix_equal(after["obsm"]["X_pca"], before["obsm"]["X_pca"], "obsm['X_pca']")
    assert after["data"] == before["data"]


def test_update_header_edits_obs_and_var_together(tmp_path):
    p = _write(tmp_path, "pfordelta")
    before = _state(p)
    new_obs = before["obs"].copy()
    new_obs["qc_pass"] = np.arange(len(new_obs)) % 2 == 0
    new_var = before["var"].drop(columns=["total_counts"])

    store = open_cell(p)
    try:
        store.update_header(obs=new_obs, var=new_var)
    finally:
        store.close()

    after = _state(p)
    assert "qc_pass" in after["obs"].columns
    assert "total_counts" not in after["var"].columns
    assert after["data"] == before["data"]
    assert before["payload_verified"] and after["payload_verified"]


def test_update_header_update_all_persists_cached_edits(tmp_path):
    p = _write(tmp_path, "pfordelta")
    store = open_cell(p)
    n_obs = store.n_obs
    store.obs["qc_pass"] = np.arange(n_obs) % 2 == 0
    store.obsm["X_umap"] = np.zeros((n_obs, 2), dtype=np.float32)
    store.uns["method"] = "edited"
    try:
        store.update_header(update_all=True)
    finally:
        store.close()

    after = open_cell(p)
    try:
        np.testing.assert_array_equal(after.obs["qc_pass"].to_numpy(), np.arange(n_obs) % 2 == 0)
        assert "X_umap" in after.obsm
        assert after.uns["method"] == "edited"
    finally:
        after.close()


def test_update_header_update_all_with_explicit_field_raises(tmp_path):
    p = _write(tmp_path, "pfordelta")
    store = open_cell(p)
    try:
        with pytest.raises(ValueError, match="update_all"):
            store.update_header(update_all=True, uns={"x": 1})
    finally:
        store.close()


def test_update_header_packed_obsm_roundtrip(tmp_path):
    p = _write(tmp_path, "pfordelta")
    before = _state(p)
    n_obs = len(before["obs"])
    umap = np.ones((n_obs, 2), dtype=np.float32)

    update_header_packed(p, obsm={**before["obsm"], "X_umap": umap})

    after = _state(p)
    _assert_matrix_equal(after["obsm"]["X_umap"], umap, "obsm['X_umap']")
    assert after["data"] == before["data"]
    _assert_only_the_token_changed(before["manifest"], after["manifest"])


def _obs_parquet(p):
    store = open_cell(p)
    try:
        return store._packed.member_bytes("obs.parquet")
    finally:
        store.close()


def _spy_update_header_packed(monkeypatch):
    """Record the fields each ``update_header_packed`` call is given; the edit still runs. Only
    the header fields: every store edit also passes its edit token and lock state (#354)."""
    import cellstream.packed.writer as W

    calls = []
    real = W.update_header_packed
    fields = ("obs", "var", "uns", "obsm", "varm", "obsp", "varp")

    def spy(file, **kwargs):
        calls.append({k for k in fields if kwargs.get(k) is not None})
        return real(file, **kwargs)

    monkeypatch.setattr(W, "update_header_packed", spy)
    return calls


def test_update_header_update_all_writes_only_the_loaded_fields(tmp_path, monkeypatch):
    """A field the store never read cannot hold an edit, so update_all leaves it to the archive:
    obs.parquet keeps its bytes, and var / varm / obsp / varp come back as stored."""
    calls = _spy_update_header_packed(monkeypatch)
    p = _write(tmp_path, "pfordelta-grouped")
    before = _state(p)
    obs_parquet = _obs_parquet(p)

    store = open_cell(p)
    try:
        store.uns["note"] = "edited"
        store.obsm["X_umap"] = np.zeros((store.n_obs, 2), dtype=np.float32)
        store.update_header(update_all=True)
    finally:
        store.close()

    assert calls == [{"uns", "obsm"}]
    after = _state(p)
    assert after["uns"] == {**before["uns"], "note": "edited"}
    assert set(after["obsm"]) == {"X_pca", "X_umap"}
    assert _obs_parquet(p) == obs_parquet
    pd.testing.assert_frame_equal(after["obs"], before["obs"])
    pd.testing.assert_frame_equal(after["var"], before["var"])
    for slot in ("varm", "obsp", "varp"):
        assert set(after[slot]) == set(before[slot]), slot
        for k in before[slot]:
            _assert_matrix_equal(after[slot][k], before[slot][k], f"{slot}[{k!r}]")
    assert after["data"] == before["data"]


def test_update_header_update_all_writes_back_a_field_it_only_read(tmp_path, monkeypatch):
    """Loaded is not edited: a field read through the store is written back too, as the docstring
    warns. Telling the two apart would take a snapshot of every loaded field."""
    calls = _spy_update_header_packed(monkeypatch)
    p = _write(tmp_path, "pfordelta")

    store = open_cell(p)
    try:
        store.obs.head()
        store.uns["note"] = "edited"
        store.update_header(update_all=True)
    finally:
        store.close()

    assert calls == [{"obs", "uns"}]


def test_update_header_update_all_keeps_a_pre_345_categorical_it_never_read(tmp_path, monkeypatch):
    """Why update_all takes only what was read. On an archive written before #345, obs.parquet
    reads an integer categorical back as plain numbers while header.h5ad keeps the categorical;
    writing obs back from the store's copy replaced header.h5ad's with those plain values, although
    only uns had been edited."""
    from cellstream.packed.reader import PackedArchive

    p = _write_int_categorical(tmp_path, monkeypatch)
    batch = PackedArchive(p).header_adata().obs["batch"]
    assert isinstance(batch.dtype, pd.CategoricalDtype)

    store = open_cell(p)
    try:
        store.uns["note"] = "edited"
        store.update_header(update_all=True)
    finally:
        store.close()

    hdr = PackedArchive(p).header_adata()
    assert hdr.uns["note"] == "edited"
    pd.testing.assert_series_equal(hdr.obs["batch"], batch)


@pytest.mark.parametrize(
    "call", [{}, {"update_all": True}], ids=["no-field", "update_all-nothing-loaded"]
)
def test_update_header_with_nothing_to_write_leaves_the_archive_alone(tmp_path, monkeypatch, call):
    calls = _spy_update_header_packed(monkeypatch)
    p = _write(tmp_path, "pfordelta")
    before = p.read_bytes()

    store = open_cell(p)
    try:
        store.update_header(**call)
    finally:
        store.close()

    assert calls == []
    assert p.read_bytes() == before


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("obsm", lambda n_obs, n_vars: {"X_bad": np.zeros((n_obs - 1, 2), np.float32)}),
        ("obsp", lambda n_obs, n_vars: {"bad": sp.csr_matrix((n_obs, n_obs - 1), dtype="f4")}),
        ("varm", lambda n_obs, n_vars: {"bad": np.zeros((n_vars + 1, 3), np.float32)}),
        ("varp", lambda n_obs, n_vars: {"bad": sp.csr_matrix((n_vars, n_vars + 1), dtype="f4")}),
    ],
    ids=["obsm", "obsp", "varm", "varp"],
)
def test_update_header_refuses_a_misshapen_field_before_touching_the_archive(tmp_path, field, bad):
    """AnnData's own alignment check is the shape guard (#349). It runs before the tail backup, so
    the archive keeps every byte and the store keeps serving what it had."""
    p = _write(tmp_path, "pfordelta")
    before = p.read_bytes()

    store = open_cell(p)
    try:
        stored = set(getattr(store, field))
        with pytest.raises(ValueError, match="shape"):
            store.update_header(**{field: bad(store.n_obs, store.n_vars)})
        assert p.read_bytes() == before
        assert set(getattr(store, field)) == stored
    finally:
        store.close()
    assert not p.with_suffix(p.suffix + ".tailbak").exists()


def test_update_header_refuses_an_unwritable_uns_before_touching_the_archive(tmp_path):
    """header.h5ad is encoded before the tail backup, so anndata's refusal leaves no trace."""
    from anndata._io.specs.registry import IORegistryError

    p = _write(tmp_path, "pfordelta")
    before = p.read_bytes()

    store = open_cell(p)
    try:
        with pytest.raises(IORegistryError):
            store.update_header(uns={"bad": object()})
        assert p.read_bytes() == before
        assert store.uns == {"method": "pca"}
    finally:
        store.close()
    assert not p.with_suffix(p.suffix + ".tailbak").exists()


def test_update_header_round_trips_sparse_and_dense_annotations(tmp_path):
    """obsp / varp sparse -- CSR and CSC -- and varm dense come back equal and of the same type,
    and obs.parquet keeps its bytes, since obs was not given."""
    p = _write(tmp_path, "pfordelta-grouped")
    before = _state(p)
    obs_parquet = _obs_parquet(p)
    n_obs, n_vars = len(before["obs"]), len(before["var"])
    graph = sp.random(n_obs, n_obs, density=0.02, random_state=3, format="csr", dtype=np.float32)
    corr = sp.random(n_vars, n_vars, density=0.1, random_state=4, format="csc", dtype=np.float64)
    loadings = np.arange(n_vars * 2, dtype=np.float64).reshape(n_vars, 2)

    store = open_cell(p)
    try:
        store.update_header(obsp={"graph": graph}, varp={"corr": corr}, varm={"loadings": loadings})
        assert set(store.obsp) == {"graph"}  # the store shows the edit at once
    finally:
        store.close()

    after = _state(p)
    for slot, key, value in (
        ("obsp", "graph", graph),
        ("varp", "corr", corr),
        ("varm", "loadings", loadings),
    ):
        assert set(after[slot]) == {key}, slot
        assert type(after[slot][key]) is type(value), slot
        _assert_matrix_equal(after[slot][key], value, f"{slot}[{key!r}]")
    _assert_matrix_equal(after["obsm"]["X_pca"], before["obsm"]["X_pca"], "obsm['X_pca']")
    assert after["uns"] == before["uns"]
    assert _obs_parquet(p) == obs_parquet
    assert after["data"] == before["data"]


def test_update_header_obsm_from_the_input_order_reordered_as_documented(tmp_path):
    """On a grouped archive storage order is not input order (docs/format.md section 1). An
    embedding computed on the AnnData that was written lands on the right cells once reordered
    the way the update_header docstring shows."""
    a = make_cell_adata(annotations=True)
    p = tmp_path / "g.csad"
    cellstream.write_sharded(a, p, layout="cell", codec="pfordelta", **_GROUPED)
    emb = np.arange(a.n_obs * 2, dtype=np.float32).reshape(a.n_obs, 2)  # row i: a.obs_names[i]

    store = open_cell(p)
    try:
        assert not store.obs.index.equals(a.obs_names)  # the case: the two orders differ
        reordered = emb[a.obs_names.get_indexer(store.obs.index)]
        store.update_header(obsm={**store.obsm, "X_emb": reordered})
    finally:
        store.close()

    store = open_cell(p)
    try:
        by_cell = pd.DataFrame(store.obsm["X_emb"], index=store.obs.index)
        np.testing.assert_array_equal(by_cell.loc[a.obs_names].to_numpy(), emb)
    finally:
        store.close()


def test_update_header_interrupted_mid_rewrite_is_rolled_back(tmp_path, monkeypatch):
    """As for update_var: a crash after the truncation is undone on the way out, and the store
    keeps serving the header it had."""
    import cellstream.packed.writer as W

    p = _write(tmp_path, "pfordelta-grouped")
    before = _state(p)

    def _crash(*args, **kwargs):
        raise RuntimeError("crash mid-rewrite")

    store = open_cell(p)
    try:
        monkeypatch.setattr(W, "_finalize_tail", _crash)
        with pytest.raises(RuntimeError, match="crash mid-rewrite"):
            store.update_header(uns={"note": "lost"}, obsm={})
        monkeypatch.undo()

        assert not p.with_suffix(p.suffix + ".tailbak").exists()
        assert store.uns == before["uns"]
        assert set(store.obsm) == set(before["obsm"])
    finally:
        store.close()
    after = _state(p)
    _assert_only_edited_changed(p, before, after, "var", rolled_back=True)
    pd.testing.assert_frame_equal(after["var"], before["var"])


@pytest.mark.parametrize(
    ("edit", "op"),
    [
        (lambda p, s: update_obs_packed(p, s["obs"]), "update_obs"),
        (lambda p, s: update_var_packed(p, s["var"]), "update_var"),
        (lambda p, s: update_header_packed(p, uns={"k": 1}), "update_header"),
        (lambda p, s: update_header_packed(p, obs=s["obs"]), "update_header"),
    ],
    ids=["update_obs", "update_var", "update_header-uns", "update_header-obs"],
)
def test_the_lock_body_names_the_edit(tmp_path, monkeypatch, edit, op):
    """The lock file's body is what ArchiveLockedError shows a blocked writer. It named every
    update_header call that left var alone "update_obs".

    Read while the edit holds the lock, by a writer it blocks: the lock file is unlinked when the
    edit releases it (ArcInstitute/cellstream#2), so afterwards there is no body to read."""
    import contextlib

    from cellstream import lock as lock_mod
    from cellstream.errors import ArchiveLockedError

    p = _write(tmp_path, "pfordelta")
    state = _state(p)
    acquire = lock_mod.acquire_write_lock
    refusals = []

    @contextlib.contextmanager
    def acquire_then_probe(lock_path, **kwargs):
        with acquire(lock_path, **kwargs):
            with pytest.raises(ArchiveLockedError) as blocked:
                with acquire(lock_path, op="probe"):
                    pass
            refusals.append(str(blocked.value))
            yield

    monkeypatch.setattr(lock_mod, "acquire_write_lock", acquire_then_probe)
    edit(p, state)
    assert len(refusals) == 1
    assert f" op={op} " in refusals[0]
    assert not p.with_suffix(p.suffix + ".lock").exists()


def _write_grouped(tmp_path):
    a = make_cell_adata(annotations=True)
    p = tmp_path / "g.csad"
    cellstream.write_sharded(a, p, layout="cell", codec="pfordelta", **_GROUPED)
    return a, p


def test_update_header_refuses_a_dataframe_labelled_in_another_order(tmp_path):
    """AnnData keeps an obsp / varp DataFrame's values and drops its labels unchecked, so a frame
    labelled in input order -- on a grouped archive, not storage order -- was stored on the wrong
    cells (codex). Every label axis is checked now, a pairwise frame's columns too, before
    anything is written."""
    a, p = _write_grouped(tmp_path)
    before = p.read_bytes()

    store = open_cell(p)
    try:
        cells = store.obs.index
        assert not cells.equals(a.obs_names)  # the case: the two orders differ
        diag = np.diag(np.arange(len(cells), dtype=np.float64))
        genes = store.var.index[::-1]
        refused = [
            ("obsp", pd.DataFrame(diag, index=a.obs_names, columns=a.obs_names), "index"),
            ("obsp", pd.DataFrame(diag, index=cells, columns=a.obs_names), "columns"),
            ("varp", pd.DataFrame(np.eye(len(genes)), index=genes, columns=genes), "index"),
            ("obsm", pd.DataFrame({"u": np.arange(len(cells))}, index=a.obs_names), "index"),
        ]
        for slot, frame, axis in refused:
            with pytest.raises(ValueError, match=rf"{slot}\['k'\]: the DataFrame's {axis}"):
                store.update_header(**{slot: {"k": frame}})
            assert p.read_bytes() == before, slot
    finally:
        store.close()


def test_update_header_stores_a_pairwise_dataframe_by_its_labels(tmp_path):
    a, p = _write_grouped(tmp_path)

    store = open_cell(p)
    try:
        cells = store.obs.index
        ids = np.arange(len(cells), dtype=np.float64)
        store.update_header(obsp={"g": pd.DataFrame(np.diag(ids), index=cells, columns=cells)})
    finally:
        store.close()

    store = open_cell(p)
    try:
        np.testing.assert_array_equal(np.diag(np.asarray(store.obsp["g"])), ids)
    finally:
        store.close()


def _write_push(tmp_path, index, **options):
    """A push-written archive whose obs carries ``index``: obs.parquet keeps it as given.
    With header="full", header.h5ad holds anndata's string names for it (#338)."""
    from cellstream.cell.archive_writer import CellArchiveWriter

    a = make_cell_adata()
    p = tmp_path / "push.csad"
    w = CellArchiveWriter(p, n_vars=a.n_vars, codec="pfordelta", value_dtype="uint16", **options)
    w.add_block(a.X[:100])
    w.add_block(a.X[100:])
    w.finalize(obs=a.obs.set_axis(index), var=a.var)
    return p


def test_update_header_takes_frames_labelled_by_store_obs_index_on_a_push_archive(tmp_path):
    """``store.obs.index`` is the order the docstring says to use. On a push archive handed an
    integer index, obs.parquet keeps it while header.h5ad holds anndata's string names (#338), and
    AnnData's own check refused an obsm DataFrame labelled with it (codex)."""
    p = _write_push(tmp_path, pd.RangeIndex(240))

    store = open_cell(p)
    try:
        cells = store.obs.index
        assert cells.dtype == np.int64  # the case: not anndata's string names
        ids = np.arange(len(cells), dtype=np.float64)
        store.update_header(
            obsm={"X_df": pd.DataFrame({"u": ids}, index=cells)},
            obsp={"g": pd.DataFrame(np.diag(ids), index=cells, columns=cells)},
        )
    finally:
        store.close()

    store = open_cell(p)
    try:
        np.testing.assert_array_equal(store.obsm["X_df"]["u"].to_numpy(), ids)
        np.testing.assert_array_equal(np.diag(np.asarray(store.obsp["g"])), ids)
    finally:
        store.close()


@pytest.mark.parametrize("as_object", [False, True], ids=["float64", "object-of-numpy-floats"])
def test_update_header_refuses_labels_that_only_round_to_the_stored_ones(tmp_path, as_object):
    """pandas compares an int64 index with a float64 one as float64, where 2**53 + 1 rounds to
    2**53: a frame with its first two rows swapped and its labels cast to float passed as aligned
    (codex) -- and the same labels held as numpy scalars in an object index, after the first
    fix (codex). Labels are compared exactly."""
    ids = pd.Index(2**53 + np.arange(240), dtype="int64")
    p = _write_push(tmp_path, ids)
    before = p.read_bytes()

    store = open_cell(p)
    try:
        assert store.obs.index.equals(ids)
        swapped = ids[[1, 0, *range(2, len(ids))]].astype(np.float64)
        if as_object:
            swapped = pd.Index(list(swapped.to_numpy()), dtype=object)  # np.float64 scalars
        frame = pd.DataFrame({"u": np.arange(len(ids))}, index=swapped)
        assert frame.index.equals(store.obs.index)  # the trap: pandas calls them equal
        with pytest.raises(ValueError, match=r"obsm\['k'\]: the DataFrame's index"):
            store.update_header(obsm={"k": frame})
        assert p.read_bytes() == before
        store.update_header(obsm={"k": frame.set_axis(ids)})  # the same rows, labelled exactly
    finally:
        store.close()


_BIG = [2**53, 2**53 + 1]


@pytest.mark.parametrize(
    "names",
    [
        pd.Index(_BIG, dtype="int64"),
        pd.Index(_BIG, dtype=object),
        pd.Index([np.int64(x) for x in _BIG], dtype=object),  # from a list: numpy scalars stay
    ],
    ids=["int64", "object-of-ints", "object-of-numpy-ints"],
)
@pytest.mark.parametrize(
    "labels",
    [
        pd.Index([float(x) for x in _BIG[::-1]]),
        pd.Index([float(x) for x in _BIG[::-1]], dtype=object),
        pd.Index([np.float64(x) for x in _BIG[::-1]], dtype=object),
    ],
    ids=["float64", "object-of-floats", "object-of-numpy-floats"],
)
def test_same_labels_does_not_round(names, labels):
    """The label comparison behind update_header's DataFrame check, over the representations
    pandas compares by rounding: reversed, the two ids still round to one float."""
    from cellstream.packed.writer import _same_labels

    assert not _same_labels(labels, names)
    assert _same_labels(pd.Index(_BIG, dtype="int64"), names)
    assert _same_labels(pd.Index([1.0, 2.0]), pd.Index([1, 2], dtype=object))  # equal is equal


@pytest.mark.parametrize(
    "labels",
    [
        pd.Index([np.datetime64(i, "ns") for i in (1, 2)], dtype=object),
        pd.Index([np.timedelta64(i, "ns") for i in (1, 2)], dtype=object),
        pd.DatetimeIndex(np.array([1, 2], dtype="datetime64[ns]")),
        pd.TimedeltaIndex(np.array([1, 2], dtype="timedelta64[ns]")),
    ],
    ids=["object-of-datetime64", "object-of-timedelta64", "datetime64", "timedelta64"],
)
def test_same_labels_keeps_times_apart_from_integer_ids(labels):
    """``.item()`` makes a nanosecond numpy datetime or timedelta a plain integer, which matched
    integer ids (codex)."""
    from cellstream.packed.writer import _same_labels

    assert not _same_labels(labels, pd.Index([1, 2], dtype="int64"))


_STR_CASES = [
    # (labels, names, the answer), each side an object index -- pandas 2's string index -- and
    # each answer the label-by-label comparison's (this test passes on it alone, too).
    (["a", "b"], ["a", "b"], True),
    (["a", "b"], ["a", "c"], False),
    (["a", "b"], ["b", "a"], False),
    (["a", "nan"], ["a", "nan"], True),  # the literal string
    (["a", "nan"], ["a", np.nan], False),  # ... is not a missing label
    (["a", "nan"], ["a", None], False),
    (["a", "None"], ["a", None], False),
    (["a", None], ["a", None], True),
    (["a", None], ["a", np.nan], True),  # missing flavours match
    (["a", np.nan], ["a", np.nan], True),
    (["a", pd.NA], ["a", pd.NA], True),
    (["a", pd.NA], ["a", None], False),  # pandas keeps pd.NA apart from None
    (["a", pd.NaT], ["a", pd.NaT], True),
    (["1", "2"], [1, 2], False),  # str mixed with numbers
    (["a", "1"], ["a", 1], False),
    (["a", 1], ["a", 1], True),
    (["a", 1.0], ["a", 1], True),
    # numpy scalars beside a str: Index.equals compares these two by rounding to float64.
    (["a", np.int64(2**53 + 1)], ["a", np.float64(2**53)], False),
    ([np.str_("a"), np.str_("b")], ["a", "b"], True),  # numpy strings are str
    ([], [], True),
]


@pytest.mark.parametrize(("labels", "names", "same"), _STR_CASES)
def test_same_labels_on_object_strings_answers_as_label_by_label(labels, names, same):
    """Two object indexes holding only str are compared with Index.equals, not label by label,
    which cost ~0.6 s per million cells. Every pair must get the label-by-label answer either way,
    in both orders: a missing label, a number or the literal 'nan' beside the strings, and str
    beside numbers."""
    from cellstream.packed.writer import _same_labels

    a = pd.Index(list(labels), dtype=object)  # from a list: numpy scalars stay numpy scalars
    b = pd.Index(list(names), dtype=object)
    assert bool(_same_labels(a, b)) == same
    assert bool(_same_labels(b, a)) == same


def test_update_header_refuses_time_labels_on_integer_ids(tmp_path):
    ids = pd.Index(np.arange(1, 241), dtype="int64")
    p = _write_push(tmp_path, ids)
    before = p.read_bytes()

    store = open_cell(p)
    try:
        times = pd.Index([np.datetime64(int(i), "ns") for i in ids], dtype=object)
        frame = pd.DataFrame({"u": np.arange(len(ids))}, index=times)
        with pytest.raises(ValueError, match=r"obsm\['k'\]: the DataFrame's index"):
            store.update_header(obsm={"k": frame})
        assert p.read_bytes() == before
    finally:
        store.close()


@pytest.mark.parametrize("new_index", ["header-names", "float-ids"])
def test_update_header_renames_neither_obs_copy_so_frames_on_either_copy_s_names_land(
    tmp_path, new_index
):
    """An obs edit renames neither stored copy of obs, whichever of the two the new index
    matched, so a frame labelled with either copy's names -- beside the new obs, or in a later
    edit -- is stored on the right cells. Here header.h5ad names the cells "0", "1", ... and
    obs.parquet 0, 1, ... (int64). The new obs carries the header's names, as
    cellstream.read_h5ad's does, or float ids equal to obs.parquet's. Relabelling both copies with
    the index that matched wrote the header's names into obs.parquet; relabelling neither renamed
    the header's cells "0.0", "1.0", ... (#355). Either way a later frame on the renamed copy's
    names was refused."""
    p = _write_push(tmp_path, pd.RangeIndex(240))
    store = open_cell(p)
    try:
        held = store._packed.header_adata().obs_names  # header.h5ad's "0", "1", ...
        cells = store.obs.index  # obs.parquet's int64 0, 1, ...
        if new_index == "header-names":
            new_obs = cellstream.read_h5ad(p).obs  # matches the header's copy only
        else:
            new_obs = store.obs.set_axis(cells.astype(np.float64))  # matches obs.parquet's only
    finally:
        store.close()
    ids = np.arange(240, dtype=np.float64)

    def on_each_copy_s_names(when):
        return {
            f"{when}-header": pd.DataFrame({"u": ids}, index=held),
            f"{when}-parquet": pd.DataFrame({"u": ids}, index=cells),
        }

    store = open_cell(p)
    try:
        store.update_header(obs=new_obs, obsm=on_each_copy_s_names("beside"))
    finally:
        store.close()
    store = open_cell(p)
    try:
        store.update_header(obsm={**store.obsm, **on_each_copy_s_names("later")})
    finally:
        store.close()

    store = open_cell(p)
    try:
        assert store._packed.header_adata().obs_names.identical(held)
        assert store.obs.index.identical(cells)
        assert sorted(store.obsm) == [
            "beside-header",
            "beside-parquet",
            "later-header",
            "later-parquet",
        ]
        for key, frame in store.obsm.items():
            np.testing.assert_array_equal(frame["u"].to_numpy(), ids, err_msg=key)
    finally:
        store.close()


def test_update_header_reads_the_obs_parquet_index_once(tmp_path, monkeypatch):
    """The obs index check and every frame check share one read of obs.parquet's index, made
    under the write lock; it was read once per slot, and again for obs (codex)."""
    import cellstream.packed.writer as W

    p = _write_push(tmp_path, pd.RangeIndex(240))
    reads = []
    real = W._parquet_obs_index

    def counted(pa):
        reads.append(pa)
        return real(pa)

    monkeypatch.setattr(W, "_parquet_obs_index", counted)
    store = open_cell(p)
    try:
        cells = store.obs.index  # obs.parquet's int64 labels, not header.h5ad's names
        store.update_header(
            obs=store.obs.copy(),
            obsm={"k": pd.DataFrame({"u": np.zeros(240)}, index=cells)},
            obsp={"g": pd.DataFrame(np.eye(240), index=cells, columns=cells)},
        )
    finally:
        store.close()
    assert len(reads) == 1
