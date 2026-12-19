"""Metadata edits preserve header modes and cell identity (header-obs spec section 6)."""

import contextlib
import io

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from anndata.io import write_elem

from cellstream import read_h5ad
from cellstream.cell import CellArchiveWriter, concat_cell_archives, open_cell
from cellstream.cell import writer as cell_writer
from cellstream.cell.writer import write_cell_archive
from cellstream.errors import ArchiveChangedError, IncompatibleSchemaError
from cellstream.manifest import EDIT_TOKEN
from cellstream.packed import writer as packed_writer
from cellstream.packed.reader import PackedArchive
from tests.cell.test_header_mode import (
    _adata,
    _assert_header_gzipped,
    _assert_header_mode,
    _header_filters,
    _header_obs,
)

ABSENT = object()


def _record_header(monkeypatch, value):
    original = cell_writer._build_cell_manifest

    def build(*args, **kwargs):
        manifest = original(*args, **kwargs)
        if value is ABSENT:
            manifest.pop("header", None)
        else:
            manifest["header"] = value
        return manifest

    monkeypatch.setattr(cell_writer, "_build_cell_manifest", build)


def _write(tmp_path, *, header="no_obs", frame=False, index=None, grouped=False):
    a = _adata()
    if index is not None:
        a.obs_names = index
    if frame:
        a.obsm["meta"] = _frame(a.obs_names)
    p = tmp_path / "a.csad"
    write_cell_archive(a, p, header=header, group_by="grp" if grouped else None)
    return p


def _push(tmp_path):
    a = _adata()
    p = tmp_path / "push.csad"
    with CellArchiveWriter(p, n_vars=a.n_vars, value_dtype="uint16", header="no_obs") as w:
        w.add_block(a.X)
        w.finalize(obs=a.obs.reset_index(drop=True), var=a.var)
    return p


def _frame(index):
    return pd.DataFrame({"quality": np.arange(len(index))}, index=index)


def _unchanged(p, before):
    assert p.read_bytes() == before
    assert not p.with_suffix(p.suffix + ".tailbak").exists()


def _cannot_convert(index):
    raise AttributeError("anndata cannot convert this index")


class _ConversionSpy:
    """``_cannot_convert`` that counts its calls. A raising stand-in alone cannot show laziness:
    the edit catches the conversion's failure where the third label set is optional, so an eager
    call would pass unseen (codex, checkpoint 2)."""

    def __init__(self):
        self.calls = 0

    def __call__(self, index):
        self.calls += 1
        _cannot_convert(index)


def _older_editor_state(tmp_path, monkeypatch, *, index=None):
    p = _write(tmp_path, index=index)
    with open_cell(p) as store:
        frame = _frame(store.obs.index)
        # Exercise today's full path once, as an older editor does (spec section 7).
        with monkeypatch.context() as patch:
            patch.setattr(packed_writer, "header_mode_of", lambda manifest: "full", raising=False)
            store.update_header(obsm={"meta": frame})
    h = PackedArchive(p).header_adata()
    expected = pd.Index([str(i) for i in range(len(frame))])
    np.testing.assert_array_equal(h.obs_names, expected)
    np.testing.assert_array_equal(h.obsm["meta"].index, expected)
    assert PackedArchive(p).manifest["header"] == "no_obs"
    return p, frame


def test_update_obs_keeps_a_no_obs_header(tmp_path):
    p = _write(tmp_path)
    token = PackedArchive(p).manifest[EDIT_TOKEN]
    with open_cell(p) as store:
        store.update_obs(store.obs.assign(new=1))
        assert (store.obs["new"] == 1).all()
        assert store.manifest[EDIT_TOKEN] != token
    _assert_header_mode(p, "no_obs")


@pytest.mark.parametrize("edit", ["update_var", "update_header_uns", "update_header_obsm_array"])
def test_other_edits_keep_the_mode(tmp_path, edit):
    p = _write(tmp_path)
    obs_blob = PackedArchive(p).member_bytes("obs.parquet")
    with open_cell(p) as store:
        if edit == "update_var":
            store.update_var(store.var.assign(new=1))
            assert (store.var["new"] == 1).all()
        elif edit == "update_header_uns":
            store.update_header(uns={"method": "edited"})
            assert store.uns == {"method": "edited"}
        else:
            arr = np.ones((store.n_obs, 2))
            store.update_header(obsm={"x": arr})
            np.testing.assert_array_equal(store.obsm["x"], arr)
    assert PackedArchive(p).member_bytes("obs.parquet") == obs_blob
    _assert_header_mode(p, "no_obs")


def test_no_obs_edits_refuse_the_placeholder_strings(tmp_path):
    p = _write(tmp_path)
    before = p.read_bytes()
    with open_cell(p) as store:
        names = store.obs.index
        placeholder = pd.Index([str(i) for i in range(store.n_obs)])
        with pytest.raises(ValueError, match="new_obs index does not match"):
            store.update_obs(store.obs.set_axis(placeholder))
        with pytest.raises(ValueError, match="does not match the archive's obs names"):
            store.update_header(obsm={"df": _frame(placeholder)})
        for index, columns in ((placeholder, names), (names, placeholder)):
            with pytest.raises(ValueError, match="does not match the archive's obs names"):
                store.update_header(
                    obsp={"df": pd.DataFrame(np.eye(len(names)), index=index, columns=columns)}
                )
        _unchanged(p, before)


def test_no_obs_edits_accept_the_string_form_of_an_integer_index(tmp_path):
    p = _push(tmp_path)
    with open_cell(p) as store:
        store.update_obs(read_h5ad(p).obs.assign(c=1))
        assert store.obs.index.dtype == np.dtype("int64")
        np.testing.assert_array_equal(store.obs.index, np.arange(store.n_obs))
        assert (store.obs.c == 1).all()
        for labels in (store.obs.index, pd.Index([str(i) for i in range(store.n_obs)])):
            store.update_header(obsm={"df": _frame(labels)})
            np.testing.assert_array_equal(
                read_h5ad(p).obsm["df"].to_numpy(), _frame(labels).to_numpy()
            )


def test_update_all_after_adding_a_frame_to_a_push_archive(tmp_path):
    p = _push(tmp_path)
    with open_cell(p) as store:
        store.update_header(obsm={"df": _frame(store.obs.index)})
    with open_cell(p) as store:
        _ = store.obs, store.var, store.obsm
        store.update_header(update_all=True)
        store.update_header(obsm={**store.obsm, "x": np.ones((store.n_obs, 2))})
    a = read_h5ad(p)
    pd.testing.assert_index_equal(a.obsm["df"].index, a.obs_names)
    np.testing.assert_array_equal(a.obsm["df"].quality, np.arange(a.n_obs))


def test_no_obs_update_obs_refuses_an_obs_anndata_cannot_write(tmp_path):
    errors = []
    for mode in ("full", "no_obs"):
        directory = tmp_path / mode
        directory.mkdir()
        p = _write(directory, header=mode)
        before = p.read_bytes()
        with open_cell(p) as store:
            with pytest.raises(Exception) as exc:
                store.update_obs(
                    store.obs.assign(
                        when=pd.Categorical(pd.date_range("2020-01-01", periods=store.n_obs))
                    )
                )
        errors.append(type(exc.value))
        _unchanged(p, before)
    assert errors[0] is errors[1]


def test_no_obs_group_by_guard_reads_obs_parquet(tmp_path):
    p = _write(tmp_path, grouped=True)
    before = p.read_bytes()
    with open_cell(p) as store:
        with pytest.raises(ValueError, match="obs.parquet"):
            store.update_obs(store.obs.assign(grp="other"))
        _unchanged(p, before)
        store.update_obs(store.obs.assign(grp=store.obs.grp.astype("category")))
    _assert_header_mode(p, "no_obs")


def test_adding_an_obsm_dataframe_switches_to_names_and_back(tmp_path):
    p = _write(tmp_path)
    with open_cell(p) as store:
        frame = _frame(store.obs.index)
        store.update_header(obsm={"df": frame})
        names, columns = _header_obs(p)
        np.testing.assert_array_equal(names, frame.index)
        assert columns == []
        pd.testing.assert_frame_equal(read_h5ad(p).obsm["df"], frame)
        store.update_header(obsm={"x": np.ones((store.n_obs, 2))})
    _assert_header_mode(p, "no_obs")


def test_push_archive_takes_an_obsm_dataframe(tmp_path):
    p = _push(tmp_path)
    with open_cell(p) as store:
        assert store.obs.index.dtype == np.dtype("int64")
        frame = _frame(store.obs.index)
        store.update_header(obsm={"df": frame})
        names, columns = _header_obs(p)
        np.testing.assert_array_equal(names, [str(i) for i in range(store.n_obs)])
        assert columns == []
        np.testing.assert_array_equal(read_h5ad(p).obsm["df"].to_numpy(), frame.to_numpy())


def test_a_frame_an_older_editor_labelled_with_the_placeholder_is_repaired(tmp_path, monkeypatch):
    p, frame = _older_editor_state(tmp_path, monkeypatch)
    # Broken either way, by anndata version: up to 0.13.4 AnnData refuses an obsm frame whose
    # labels are not the cell names; from 0.13.5 it keeps the frame under the placeholder labels
    # (CI's py3.12 / py3.13 jobs). Spec section 7.
    try:
        broken = read_h5ad(p).obsm["meta"]
    except ValueError:
        pass
    else:
        assert list(broken.index) == [str(i) for i in range(len(frame))]
    with open_cell(p) as store:
        store.update_var(store.var.assign(new=1))
    pd.testing.assert_frame_equal(read_h5ad(p).obsm["meta"], frame)
    names, columns = _header_obs(p)
    np.testing.assert_array_equal(names, frame.index)
    assert columns == []


def test_update_all_is_refused_on_the_older_editor_state(tmp_path, monkeypatch):
    p, frame = _older_editor_state(tmp_path, monkeypatch)
    before = p.read_bytes()
    with open_cell(p) as store:
        _ = store.obs, store.obsm
        with pytest.raises(ValueError, match="does not match the archive's obs names"):
            store.update_header(update_all=True)
        _unchanged(p, before)
        store.update_header(uns=store.uns)
    pd.testing.assert_frame_equal(read_h5ad(p).obsm["meta"], frame)


def test_the_older_editor_state_is_harmless_when_the_names_are_the_placeholder(
    tmp_path, monkeypatch
):
    p, frame = _older_editor_state(
        tmp_path, monkeypatch, index=pd.Index([str(i) for i in range(12)])
    )
    pd.testing.assert_frame_equal(read_h5ad(p).obsm["meta"], frame)
    with open_cell(p) as store:
        _ = store.obs, store.obsm
        store.update_header(update_all=True)
    pd.testing.assert_frame_equal(read_h5ad(p).obsm["meta"], frame)


def test_repair_raises_when_the_names_cannot_be_built(tmp_path, monkeypatch):
    p, _ = _older_editor_state(tmp_path, monkeypatch)
    monkeypatch.setattr(packed_writer, "_anndata_obs_names", _cannot_convert, raising=False)
    before = p.read_bytes()
    with (
        open_cell(p) as store,
        pytest.raises(ValueError, match="cannot name the cells.*nothing was written") as exc,
    ):
        store.update_header(uns=store.uns)
    assert isinstance(exc.value.__cause__, AttributeError)
    _unchanged(p, before)


def test_stored_cell_names_compares_with_same_labels():
    class Archive:
        @contextlib.contextmanager
        def _member_window(self, name):
            assert name == "header.h5ad"
            with io.BytesIO() as stream:
                with h5py.File(stream, "w") as f:
                    write_elem(f, "obs", pd.DataFrame(index=pd.Index(["0", "1"])))
                stream.seek(0)
                yield stream

    placeholder = pd.Index(["0", "1"], dtype="string")
    # pandas 2 calls these unequal, pandas 3 equal: classification must work on both
    # without relying on Index.equals across string dtypes (spec section 6.2).
    assert placeholder.dtype != pd.Index(["0", "1"], dtype=object).dtype
    names = pd.Index(["BC0", "BC1"], dtype="string")
    assert packed_writer._stored_cell_names(Archive(), placeholder, names) is None
    assert packed_writer._stored_cell_names(Archive(), names, names) is names
    assert (
        packed_writer._stored_cell_names(Archive(), placeholder, pd.Index(["0", "1"], dtype=object))
        is placeholder
    )


@pytest.mark.parametrize("state", ["full", "no_obs_names", "no_obs_placeholder"])
@pytest.mark.parametrize("same", [True, False])
def test_a_column_named_like_the_index(tmp_path, state, same):
    p = _write(
        tmp_path, header="full" if state == "full" else "no_obs", frame=state == "no_obs_names"
    )
    before = p.read_bytes()
    with open_cell(p) as store:
        values = store.obs.index if same else ["other"] * store.n_obs
        obs = store.obs.assign(barcode=values)
        if same:
            store.update_obs(obs)
            pd.testing.assert_frame_equal(store.obs, obs)
        else:
            with pytest.raises(
                ValueError, match="also used by a column whose values are different"
            ):
                store.update_obs(obs)
            _unchanged(p, before)


@pytest.mark.parametrize("column", ["barcode/score", "_index/score"])
def test_a_column_path_overlapping_the_index_key(tmp_path, column):
    outcomes = []
    for mode in ("full", "no_obs"):
        directory = tmp_path / mode
        directory.mkdir()
        p = _write(directory, header=mode)
        before = p.read_bytes()
        with open_cell(p) as store:
            try:
                store.update_obs(store.obs.assign(**{column: 1.0}))
            except Exception as exc:
                outcomes.append(type(exc))
                _unchanged(p, before)
            else:
                outcomes.append(None)
                assert (store.obs[column] == 1.0).all()
                concat_cell_archives([p], directory / "concat.csad")
                write_cell_archive(p, directory / "reencoded.csad")
    assert outcomes[0] is outcomes[1]


def test_placeholder_edit_rebuilds_names_only_for_an_index_named_column(tmp_path, monkeypatch):
    p = _write(tmp_path)
    spy = _ConversionSpy()
    monkeypatch.setattr(packed_writer, "_anndata_obs_names", spy, raising=False)
    with open_cell(p) as store:
        store.update_obs(store.obs.assign(score=1.0))
        assert spy.calls == 0
        before = p.read_bytes()
        with pytest.raises(
            ValueError, match="cannot check column.*against the cell names; nothing was written"
        ) as exc:
            store.update_obs(store.obs.assign(barcode=store.obs.index))
        assert isinstance(exc.value.__cause__, AttributeError)
        assert spy.calls == 1
        _unchanged(p, before)


def test_older_editor_datetime_state_can_drop_its_frames(tmp_path, monkeypatch):
    # Model anndata 0.13's datetime failure without tying the test to that version (spec section 7).
    for arrays in (False, True):
        directory = tmp_path / str(arrays)
        directory.mkdir()
        p, _ = _older_editor_state(directory, monkeypatch)
        with monkeypatch.context() as patch:
            patch.setattr(packed_writer, "_anndata_obs_names", _cannot_convert, raising=False)
            with open_cell(p) as store:
                before = p.read_bytes()
                with pytest.raises(ValueError, match="cannot name the cells"):
                    store.update_header(uns=store.uns)
                _unchanged(p, before)
                store.update_header(obsm={"x": np.ones((store.n_obs, 2))} if arrays else {})
        _assert_header_mode(p, "no_obs")


@pytest.mark.parametrize("index", ["missing", "float"])
def test_update_all_passes_read_back_frames_whatever_the_index_holds(tmp_path, monkeypatch, index):
    # anndata's own override, not monkeypatch: in CI's py3.11 job, monkeypatch's restoring
    # setattr on anndata's SettingsManager raised AttributeError at teardown.
    stack = contextlib.ExitStack()
    if hasattr(ad.settings, "allow_write_nullable_strings"):
        stack.enter_context(ad.settings.override(allow_write_nullable_strings=True))
    with stack:
        _read_back_frames_pass_update_all(tmp_path, monkeypatch, index)


def _read_back_frames_pass_update_all(tmp_path, monkeypatch, index):
    names = (
        pd.Index([pd.NA, *[f"BC{i}" for i in range(11)]], dtype="string")
        if index == "missing"
        else pd.Index(np.arange(12) / 10 + 1.1)
    )
    a = _adata()
    # Build through AnnData so the frame carries precisely its names, including missing values.
    a = ad.AnnData(X=a.X, obs=a.obs.set_axis(names), var=a.var)
    a.obsm["meta"] = _frame(a.obs_names)
    p = tmp_path / "a.csad"
    write_cell_archive(a, p, header="no_obs")
    expected = PackedArchive(p).header_adata().obsm["meta"].copy()
    spy = _ConversionSpy()
    monkeypatch.setattr(packed_writer, "_anndata_obs_names", spy, raising=False)
    with open_cell(p) as store:
        _ = store.obs, store.obsm
        store.update_header(update_all=True)
        store.update_header(obsm={**store.obsm, "x": np.ones((store.n_obs, 2))})
    # The stored cell names match the read-back frames: nothing is rebuilt (spec section 6.2).
    assert spy.calls == 0
    pd.testing.assert_frame_equal(PackedArchive(p).header_adata().obsm["meta"], expected)
    assert PackedArchive(p).manifest["header"] == "no_obs"


def test_an_edit_that_compares_no_cell_labels_converts_nothing(tmp_path, monkeypatch):
    p = _write(tmp_path)
    spy = _ConversionSpy()
    monkeypatch.setattr(packed_writer, "_anndata_obs_names", spy, raising=False)
    with open_cell(p) as store:
        store.update_header(uns={"method": "edited"})
        store.update_var(store.var.assign(new=1))
        store.update_obs(store.obs.assign(new=1))
        assert spy.calls == 0
        _assert_header_mode(p, "no_obs")
        before = p.read_bytes()
        with pytest.raises(ValueError, match="cannot name the cells"):
            store.update_header(obsm={"df": _frame(store.obs.index)})
        assert spy.calls == 1
        _unchanged(p, before)


def test_no_obs_edit_check_order(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        _record_header(patch, "none")
        p = _write(tmp_path)
    before = p.read_bytes()
    with pytest.raises(ArchiveChangedError):
        packed_writer.update_obs_packed(p, pd.DataFrame(), expected_token="stale")
    with monkeypatch.context() as patch:
        patch.setattr(packed_writer, "_unpreservable_members", lambda *args: ["x"])
        with pytest.raises(IncompatibleSchemaError):
            packed_writer.update_header_packed(p, uns={})
        directory = tmp_path / "known"
        directory.mkdir()
        known = _write(directory)
        known_before = known.read_bytes()
        with pytest.raises(NotImplementedError):
            packed_writer.update_obs_packed(known, pd.DataFrame())
        _unchanged(known, known_before)
    with pytest.raises(IncompatibleSchemaError):
        packed_writer.update_obs_packed(p, pd.DataFrame())
    _unchanged(p, before)


def test_a_full_header_under_a_no_obs_manifest_is_normalized(tmp_path, monkeypatch):
    _record_header(monkeypatch, "no_obs")
    p = _write(tmp_path, header="full")
    pd.testing.assert_frame_equal(read_h5ad(p).obs, _adata().obs)
    assert _header_obs(p)[1] == ["grp", "score"]
    with open_cell(p) as store:
        store.update_header(uns={"method": "edited"})
    _assert_header_mode(p, "no_obs")


def test_update_all_keeps_the_mode(tmp_path):
    p = _write(tmp_path)
    with open_cell(p) as store:
        _ = store.obs, store.var
        store.update_header(update_all=True)
    _assert_header_mode(p, "no_obs")


@pytest.mark.parametrize("recorded", ["none", None, 7])
def test_an_unknown_header_mode_is_refused_before_writing(tmp_path, monkeypatch, recorded):
    _record_header(monkeypatch, recorded)
    p = _write(tmp_path)
    before = p.read_bytes()
    with open_cell(p) as store:
        for edit in (
            lambda: store.update_obs(store.obs.assign(new=1)),
            lambda: store.update_var(store.var.assign(new=1)),
            lambda: store.update_header(uns={"method": "edited"}),
        ):
            with pytest.raises(IncompatibleSchemaError):
                edit()
            _unchanged(p, before)


def test_a_no_obs_edit_refuses_an_archive_without_obs_parquet(tmp_path, monkeypatch):
    """obs.parquet is a no_obs archive's only obs: with it missing (simulated -- CellStore
    refuses such an archive at open), update_*_packed refuses before writing (Gemini)."""
    p = _write(tmp_path)
    before = p.read_bytes()
    has_member = PackedArchive.has_member
    monkeypatch.setattr(
        PackedArchive,
        "has_member",
        lambda self, name: name != "obs.parquet" and has_member(self, name),
    )
    with pytest.raises(IncompatibleSchemaError, match="obs.parquet is missing"):
        packed_writer.update_header_packed(p, uns={"note": "x"})
    _unchanged(p, before)


def test_an_archive_without_the_key_edits_as_full(tmp_path, monkeypatch):
    _record_header(monkeypatch, ABSENT)
    p = _write(tmp_path, header="full")
    with open_cell(p) as store:
        obs = store.obs.assign(new=1)
        store.update_obs(obs)
        assert "header" not in store.manifest
    obs["grp"] = obs["grp"].astype("category")
    pd.testing.assert_frame_equal(PackedArchive(p).header_adata().obs, obs)


@pytest.mark.parametrize("mode", ["no_obs", "full"])
@pytest.mark.parametrize(
    "edit", ["update_obs", "update_var", "update_header_uns", "update_header_obsm_frame"]
)
def test_every_edit_writes_a_gzip_header(tmp_path, mode, edit):
    """docs/format.md section 7: an edit rewrites a cell archive's header gzip-compressed, in its
    mode. uns holds strings, which a shuffle option would make h5py refuse."""
    p = _write(tmp_path, header=mode)
    with open_cell(p) as store:
        if edit == "update_obs":
            store.update_obs(store.obs.assign(new=1))
        elif edit == "update_var":
            store.update_var(store.var.assign(new="x"))
        elif edit == "update_header_uns":
            store.update_header(uns={"method": "edited", "nested": {"by": "test", "k": 1}})
            assert store.uns == {"method": "edited", "nested": {"by": "test", "k": 1}}
        else:
            store.update_header(obsm={"meta": _frame(store.obs.index)})
    _assert_header_gzipped(p)
    if edit != "update_header_obsm_frame":
        _assert_header_mode(p, mode)
    else:  # a no_obs header keeps the cell names while obsm holds a DataFrame
        with open_cell(p) as store:
            assert store.manifest["header"] == mode
            pd.testing.assert_frame_equal(store.obsm["meta"], _frame(store.obs.index))


@pytest.mark.parametrize(
    "fixture", ["0.12.0-pfordelta-grouped.csad", "0.13.0-zstd-plain.csad"], ids=["full", "no_obs"]
)
def test_an_edit_gzips_the_header_an_older_release_wrote(tmp_path, fixture):
    """The committed archives 0.12.0 (full header) and 0.13.0 (no_obs) wrote, headers
    uncompressed: an edit rewrites the header gzip-compressed, in the archive's mode, and keeps
    what it holds, including uns' string scalar."""
    import shutil
    from pathlib import Path

    p = tmp_path / fixture
    shutil.copyfile(Path(__file__).parent / "golden" / fixture, p)
    assert _header_filters(p)["var/symbol"] == (None, False)
    with open_cell(p) as store:
        mode = store.manifest.get("header", "full")
        var, uns, pca = store.var.copy(), dict(store.uns), np.array(store.obsm["X_pca"])
        store.update_header(uns={**uns, "edited": "yes"})
    _assert_header_gzipped(p)
    with open_cell(p) as store:
        assert store.manifest.get("header", "full") == mode
        pd.testing.assert_frame_equal(store.var, var)
        assert store.uns == {**uns, "edited": "yes"}
        np.testing.assert_array_equal(store.obsm["X_pca"], pca)
