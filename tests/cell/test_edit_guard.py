"""#354: a metadata edit must not silently undo another handle's edit.

Two mechanisms. The edit token: every cell writer writes a random ``edit_token`` into
manifest.json, and every metadata edit replaces it; a CellStore's edit compares the token the
store holds with the archive's, under the edit's lock, and raises ArchiveChangedError, writing
nothing, when they differ. And ``cellstream.open(path, exclusive=True)``, a store that holds the
archive's write lock from open to close(), so that every other writer fails at once.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import weakref

import numpy as np
import pandas as pd
import pytest

import cellstream
import cellstream.cell.writer as cw
import cellstream.packed.writer as W
from cellstream.cell.archive_writer import CellArchiveWriter, concat_cell_archives
from cellstream.errors import ArchiveChangedError, ArchiveLockedError, IncompatibleSchemaError
from cellstream.lock import acquire_write_lock
from cellstream.manifest import EDIT_TOKEN
from cellstream.packed.reader import PackedArchive
from cellstream.packed.writer import update_header_packed, update_obs_packed, update_var_packed
from cellstream.read import ShardedArchive

from .conftest import make_cell_adata


def _write(path, adata=None):
    a = make_cell_adata(annotations=True) if adata is None else adata
    cellstream.write_sharded(a, path, layout="cell", overwrite=True)
    return path


def _token(path):
    return PackedArchive(path).manifest.get(EDIT_TOKEN)


def _lock_file(path):
    return path.with_suffix(path.suffix + ".lock")


def _tailbak(path):
    return path.with_suffix(path.suffix + ".tailbak")


def _crash(*args, **kwargs):
    raise RuntimeError("crash mid-rewrite")


def _push_writer(path):
    a = make_cell_adata()
    return CellArchiveWriter(
        path, n_vars=a.n_vars, codec="pfordelta", value_dtype="uint16", overwrite=True
    )


# ------------------------------------------------------------------------- the edit token


def test_update_all_from_a_store_that_read_var_before_another_edit_is_refused(tmp_path):
    """The issue's measured case. Store A reads var; store B adds a var column with
    update_header(var=...); A edits uns and writes back every field it has loaded with
    update_all=True. That wrote A's copy of var over B's column, and nothing raised. Now A's
    edit raises and writes nothing -- not a byte of the archive, no .tailbak -- and B's column
    survives."""
    p = _write(tmp_path / "a.csad")
    a, b = cellstream.open(p), cellstream.open(p)
    try:
        assert "qc" not in a.var.columns  # A reads var
        b.update_header(var=b.var.assign(qc=1))
        before = p.read_bytes()
        a.uns["note"] = "edited"
        with pytest.raises(ArchiveChangedError, match="changed since this store read it"):
            a.update_header(update_all=True)
        assert p.read_bytes() == before
        assert not _tailbak(p).exists()
    finally:
        a.close()
        b.close()
    with cellstream.open(p) as c:
        assert (c.var["qc"] == 1).all()
        assert "note" not in c.uns


def _write_again(path, how):
    """Write the archive at ``path`` again, from the same input, with one of the cell writers."""
    a = make_cell_adata(annotations=True)
    if how == "write_sharded":
        _write(path, a)
    elif how == "CellArchiveWriter":
        w = _push_writer(path)
        w.add_block(a.X)
        w.finalize(obs=a.obs, var=a.var)
    else:
        part = _write(path.with_name("part.csad"), a)
        concat_cell_archives([part], path, overwrite=True)


@pytest.mark.parametrize("how", ["write_sharded", "CellArchiveWriter", "concat_cell_archives"])
def test_a_store_opened_before_the_archive_was_written_again_is_refused(tmp_path, how):
    """The archive a store read was replaced by a new write at the same path -- of the same input,
    even. The new archive carries a new token, so the store's edit is refused."""
    p = _write(tmp_path / "a.csad")
    store = cellstream.open(p)
    try:
        obs = store.obs.copy()
        _write_again(p, how)
        before = p.read_bytes()
        with pytest.raises(ArchiveChangedError):
            store.update_obs(obs.assign(qc=1))
        assert p.read_bytes() == before
    finally:
        store.close()


def test_consecutive_edits_through_one_store_pass(tmp_path):
    """Each edit gives the archive a new token, and the store takes it: its next edit compares
    equal -- update_all included."""
    p = _write(tmp_path / "a.csad")
    tokens = [_token(p)]
    with cellstream.open(p) as store:
        store.update_obs(store.obs.assign(qc=1))
        tokens.append(_token(p))
        store.update_var(store.var.assign(flag=True))
        tokens.append(_token(p))
        store.update_header(uns={**store.uns, "note": "edited"})
        tokens.append(_token(p))
        store.uns["more"] = 2
        store.update_header(update_all=True)
        tokens.append(_token(p))
    assert all(isinstance(t, str) for t in tokens)
    assert len(set(tokens)) == len(tokens)
    with cellstream.open(p) as c:
        assert (c.obs["qc"] == 1).all() and c.var["flag"].all()
        assert c.uns["note"] == "edited" and c.uns["more"] == 2


def test_a_refused_edit_leaves_the_store_as_it_was(tmp_path):
    """ArchiveChangedError changes nothing, the store included. It keeps its cached fields -- what
    the caller edited in place is still there, to redo on a reopened store -- and the token it
    had, so repeating the edit on the same store is refused again rather than let through."""
    p = _write(tmp_path / "a.csad")
    a = cellstream.open(p)
    try:
        a.uns["note"] = "edited"
        update_header_packed(p, uns={"other": 1})  # another handle's edit
        for _ in range(2):
            with pytest.raises(ArchiveChangedError):
                a.update_header(update_all=True)
            assert a.uns["note"] == "edited"
        with pytest.raises(ArchiveChangedError):
            a.update_header(uns=a.uns)
    finally:
        a.close()
    with cellstream.open(p) as c:
        assert c.uns == {"other": 1}


def _write_without_a_token(path, monkeypatch):
    """An archive as cellstream wrote it before #354: manifest.json has no edit token."""
    real = cw._build_cell_manifest
    with monkeypatch.context() as m:
        m.setattr(
            cw,
            "_build_cell_manifest",
            lambda **kw: {k: v for k, v in real(**kw).items() if k != EDIT_TOKEN},
        )
        _write(path)
    assert EDIT_TOKEN not in PackedArchive(path).manifest
    return path


def test_an_archive_without_a_token_is_edited_and_gets_one(tmp_path, monkeypatch):
    """An archive written before the token existed has none, and "none" compares like any token:
    a store that read none edits it, and that edit writes the first token, appended to the
    manifest as it was. Another store that read none is refused from then on."""
    p = _write_without_a_token(tmp_path / "old.csad", monkeypatch)
    before = json.loads(PackedArchive(p).member_bytes("manifest.json"))
    a, b = cellstream.open(p), cellstream.open(p)
    try:
        b_var = b.var.copy()
        a.update_obs(a.obs.assign(qc=1))
        after = json.loads(PackedArchive(p).member_bytes("manifest.json"))
        assert list(after) == [*before, EDIT_TOKEN]
        assert {k: v for k, v in after.items() if k != EDIT_TOKEN} == before
        with pytest.raises(ArchiveChangedError):
            b.update_var(b_var.assign(flag=True))
        a.update_var(a.var.assign(flag=True))  # A holds the token it wrote
    finally:
        a.close()
        b.close()


def test_the_packed_edits_compare_only_a_token_they_are_given(tmp_path):
    """The module-level update_*_packed keep their behaviour when called without expected_token:
    nothing is compared, so an out-of-date caller is not refused. Each edit still writes a new
    token -- which is what refuses the stores that read the archive before it -- and returns it.
    Given a token, they compare it."""
    p = _write(tmp_path / "a.csad")
    stale = _token(p)
    t1 = update_obs_packed(p, PackedArchive(p).obs().assign(qc=1))
    t2 = update_var_packed(p, PackedArchive(p).var().assign(flag=True))
    t3 = update_header_packed(p, uns={"k": 1}, expected_token=t2)
    assert t3 == _token(p)
    assert len({stale, t1, t2, t3}) == 4
    before = p.read_bytes()
    for edit in (
        lambda: update_obs_packed(p, PackedArchive(p).obs(), expected_token=stale),
        lambda: update_var_packed(p, PackedArchive(p).var(), expected_token=None),
        lambda: update_header_packed(p, uns={"k": 2}, expected_token=t2),
    ):
        with pytest.raises(ArchiveChangedError):
            edit()
    assert p.read_bytes() == before


def test_a_shard_archive_s_edits_keep_no_token(tmp_path):
    """The deprecated shard layout is left as it was (#354): its edits carry manifest.json over
    byte-for-byte, return no token, and refuse expected_token."""
    f = tmp_path / "a.shad"
    cellstream.write_sharded(make_cell_adata(), f, format="v2", n_shards=2)
    manifest = PackedArchive(f).member_bytes("manifest.json")
    assert EDIT_TOKEN not in json.loads(manifest)
    sh = ShardedArchive(f)
    sh.update_obs(sh.obs.assign(qc=1))
    sh.update_var(sh.var.assign(flag=True))
    assert update_header_packed(f, uns={"k": 1}) is None
    assert PackedArchive(f).member_bytes("manifest.json") == manifest
    before = f.read_bytes()
    with pytest.raises(ValueError, match="keeps no edit token"):
        update_obs_packed(f, ShardedArchive(f).obs, expected_token=None)
    assert f.read_bytes() == before


def test_an_unsafe_no_lock_edit_still_compares_and_replaces_the_token(tmp_path):
    """unsafe_no_lock=True skips the lock, not the token: an ordinary store's edit still checks it
    and writes a new one, as well as it can without the lock."""
    p = _write(tmp_path / "a.csad")
    a, b = cellstream.open(p), cellstream.open(p)
    try:
        b_obs = b.obs.copy()
        t0 = _token(p)
        a.update_obs(a.obs.assign(qc=1), unsafe_no_lock=True)
        assert _token(p) != t0
        before = p.read_bytes()
        with pytest.raises(ArchiveChangedError):
            b.update_obs(b_obs.assign(qc=2), unsafe_no_lock=True)
        assert p.read_bytes() == before
    finally:
        a.close()
        b.close()


def test_a_store_does_not_take_the_token_of_an_edit_it_did_not_make(tmp_path):
    """After a failed edit the store re-reads the archive, and the re-read can show another
    handle's edit: here an exclusive store's, which held the lock when this store's edit was
    refused with ArchiveLockedError. The store keeps its own token through that re-read, so
    once the lock is free, repeating the edit -- made from var as read before the other edit --
    is refused instead of undoing it."""
    p = _write(tmp_path / "a.csad")
    a = cellstream.open(p)
    try:
        new_var = a.var.assign(flag=True)
        with cellstream.open(p, exclusive=True) as e:
            e.update_var(e.var.assign(qc=1))
            with pytest.raises(ArchiveLockedError):
                a.update_var(new_var)
        before = p.read_bytes()
        with pytest.raises(ArchiveChangedError):
            a.update_var(new_var)
        assert p.read_bytes() == before
    finally:
        a.close()
    with cellstream.open(p) as c:
        assert (c.var["qc"] == 1).all()
        assert "flag" not in c.var.columns


def test_an_edit_between_a_store_s_edit_and_its_reread_refuses_its_next_edit(tmp_path, monkeypatch):
    """What that rule costs: if another handle edits between this store's edit and its re-read
    of the archive, the store takes its own edit's token, not the newer one, and its next edit is
    refused -- the caller reopens -- although the re-read did see the other edit."""
    p = _write(tmp_path / "a.csad")
    a = cellstream.open(p)
    try:
        reread = a._reload_metadata

        def other_edit_then_reread():
            update_header_packed(p, uns={"other": 1})  # another handle, at just this moment
            reread()

        monkeypatch.setattr(a, "_reload_metadata", other_edit_then_reread)
        a.update_obs(a.obs.assign(qc=1))
        monkeypatch.undo()
        assert a.uns == {"other": 1}  # the re-read saw the other edit
        with pytest.raises(ArchiveChangedError):
            a.update_header(uns={"mine": 1})
    finally:
        a.close()


# --------------------------------------------------------------------- exclusive=True


def test_an_exclusive_store_excludes_every_other_writer_but_no_reader(tmp_path):
    p = _write(tmp_path / "a.csad")
    a = make_cell_adata(annotations=True)
    part = _write(tmp_path / "part.csad", a)
    with cellstream.open(p, exclusive=True) as e:
        X = e.gather_rows(np.arange(e.n_obs))
        reader = cellstream.open(p)  # readers are not blocked
        try:
            assert abs(reader.gather_rows(np.arange(reader.n_obs)) - X).nnz == 0
            obs = reader.obs.copy()
            pd.testing.assert_frame_equal(cellstream.read_obs(p), obs)
            before = p.read_bytes()
            for attempt in (
                lambda: cellstream.open(p, exclusive=True),
                lambda: reader.update_obs(obs.assign(qc=1)),
                lambda: update_obs_packed(p, obs),
                lambda: _write(p, a),
                lambda: _push_writer(p),
                lambda: concat_cell_archives([part], p, overwrite=True),
            ):
                with pytest.raises(ArchiveLockedError, match="op=open_exclusive"):
                    attempt()
            assert p.read_bytes() == before
        finally:
            reader.close()


def test_an_exclusive_store_edits_under_the_lock_it_holds(tmp_path):
    """Its edits reuse the lock it holds -- taking it again would fail against the store itself,
    flock being per open file description -- and the lock stays held between them."""
    p = _write(tmp_path / "a.csad")
    with cellstream.open(p, exclusive=True) as e:
        e.update_obs(e.obs.assign(qc=1))
        e.update_var(e.var.assign(flag=True))
        e.uns["note"] = "edited"
        e.update_header(update_all=True)
        with pytest.raises(ArchiveLockedError):
            cellstream.open(p, exclusive=True)
    with cellstream.open(p) as c:
        assert (c.obs["qc"] == 1).all() and c.var["flag"].all() and c.uns["note"] == "edited"


def test_an_exclusive_store_still_compares_the_token(tmp_path):
    """The lock keeps out every writer that takes it. One that does not -- unsafe_no_lock=True --
    can still edit behind an exclusive store, and the token catches that edit too."""
    p = _write(tmp_path / "a.csad")
    with cellstream.open(p, exclusive=True) as e:
        obs = e.obs.copy()
        update_header_packed(p, uns={"behind": 1}, unsafe_no_lock=True)
        before = p.read_bytes()
        with pytest.raises(ArchiveChangedError):
            e.update_obs(obs.assign(qc=1))
        assert p.read_bytes() == before


def test_close_releases_the_lock_once(tmp_path):
    p = _write(tmp_path / "a.csad")
    e = cellstream.open(p, exclusive=True)
    assert _lock_file(p).exists()
    e.close()
    assert not _lock_file(p).exists()  # the release deletes the sidecar (#356)
    e.close()  # again: nothing left to do
    with cellstream.open(p, exclusive=True) as e2:
        assert isinstance(e2, cellstream.CellStore)
    assert not _lock_file(p).exists()  # so did the with block
    with acquire_write_lock(_lock_file(p), op="probe"):
        pass


@pytest.mark.parametrize(
    "edit",
    [
        lambda s: s.update_obs(s.obs, unsafe_no_lock=True),
        lambda s: s.update_var(s.var, unsafe_no_lock=True),
        lambda s: s.update_header(uns={"k": 1}, unsafe_no_lock=True),
        lambda s: s.update_header(unsafe_no_lock=True),
        lambda s: s.update_header(update_all=True, uns={"k": 1}, unsafe_no_lock=True),
    ],
    ids=["update_obs", "update_var", "update_header", "nothing-to-write", "update_all-misused"],
)
def test_an_exclusive_store_refuses_unsafe_no_lock_first(tmp_path, edit):
    """Before anything else, including the checks every edit makes of its arguments."""
    p = _write(tmp_path / "a.csad")
    with cellstream.open(p, exclusive=True) as e:
        before = p.read_bytes()
        with pytest.raises(ValueError, match="unsafe_no_lock=True: this store was opened with"):
            edit(e)
        assert p.read_bytes() == before
        e.update_header(uns={"still": "edits"})


def test_an_exclusive_store_does_not_edit_once_closed(tmp_path):
    p = _write(tmp_path / "a.csad")
    e = cellstream.open(p, exclusive=True)
    obs = e.obs.copy()
    e.close()
    before = p.read_bytes()
    with pytest.raises(ValueError, match="is closed"):
        e.update_obs(obs.assign(qc=1))
    assert p.read_bytes() == before


def test_an_exclusive_store_finishes_its_own_failed_edit_under_its_lock(tmp_path, monkeypatch):
    """A crash after the truncation leaves a torn tail and its .tailbak. An ordinary open recovers
    those only once it holds the lock, and this store holds it, so the store recovers them itself,
    under its lock: it keeps serving the metadata it had, a reader that opens the archive meanwhile
    reads it whole, and the store's next edit runs as usual."""
    p = _write(tmp_path / "a.csad")
    with cellstream.open(p, exclusive=True) as e:
        var, uns = e.var.copy(), dict(e.uns)
        monkeypatch.setattr(W, "_finalize_tail", _crash)
        with pytest.raises(RuntimeError, match="crash mid-rewrite"):
            e.update_var(var.assign(flag=True))
        monkeypatch.undo()
        assert not _tailbak(p).exists()
        pd.testing.assert_frame_equal(e.var, var)
        assert e.uns == uns
        with cellstream.open(p) as reader:
            pd.testing.assert_frame_equal(reader.var, var)
        e.update_var(var.assign(flag=True))
    with cellstream.open(p) as c:
        assert c.var["flag"].all()


def test_an_exclusive_open_finishes_an_interrupted_edit_under_its_lock(tmp_path, monkeypatch):
    """The lock is taken first, then a leftover .tailbak is applied and the footer read under it."""
    p = _write(tmp_path / "a.csad")
    var = PackedArchive(p).var()
    monkeypatch.setattr(W, "_finalize_tail", _crash)
    with pytest.raises(RuntimeError, match="crash mid-rewrite"):
        update_var_packed(p, var.assign(flag=True))
    monkeypatch.undo()
    assert _tailbak(p).exists()
    with cellstream.open(p, exclusive=True) as e:
        assert not _tailbak(p).exists()
        pd.testing.assert_frame_equal(e.var, var)


def test_an_interrupt_just_after_the_lock_is_taken_releases_it(tmp_path, monkeypatch):
    """The lock's generator is on the store before it runs, inside the constructor's cleanup, so
    an interrupt arriving as the acquisition returns -- before anything could note that it had --
    still releases the lock. ``interrupted`` keeps the half-built store alive while that is
    checked, as in the next test."""
    import builtins

    import cellstream.cell.reader as R

    def next_then_interrupt(gen, *default):
        value = builtins.next(gen, *default)
        if getattr(gen, "gi_code", None) is not None and gen.gi_code.co_name == (
            "acquire_write_lock"
        ):
            raise KeyboardInterrupt("just after the lock was taken")
        return value

    p = _write(tmp_path / "a.csad")
    monkeypatch.setattr(R, "next", next_then_interrupt, raising=False)
    with pytest.raises(KeyboardInterrupt, match="just after the lock was taken") as interrupted:
        cellstream.open(p, exclusive=True)
    monkeypatch.undo()
    assert not _lock_file(p).exists()
    with acquire_write_lock(_lock_file(p), op="probe"):
        pass
    del interrupted


def test_a_failed_exclusive_open_releases_the_lock(tmp_path):
    """Released by the failed open itself. ``failed`` keeps the half-built store alive, through
    its traceback, while the lock is checked: dropped, the store would be collected at once, and
    collecting it releases the lock too, which would hide a missing release."""
    f = tmp_path / "a.shad"
    cellstream.write_sharded(make_cell_adata(), f, format="v2", n_shards=2)
    with pytest.raises(IncompatibleSchemaError, match="not a layout='cell' archive") as failed:
        cellstream.open(f, exclusive=True)
    assert not _lock_file(f).exists()
    with acquire_write_lock(_lock_file(f), op="probe"):
        pass
    del failed


def test_an_exclusive_open_of_a_missing_path_creates_nothing(tmp_path):
    missing = tmp_path / "no_such_dir" / "a.csad"
    with pytest.raises(FileNotFoundError):
        cellstream.open(missing, exclusive=True)
    assert not missing.parent.exists()


def test_a_push_writer_and_an_exclusive_store_exclude_each_other(tmp_path):
    """A push writer holds the lock from its construction to finalize() or abort()."""
    p = _write(tmp_path / "a.csad")
    w = _push_writer(p)
    try:
        with pytest.raises(ArchiveLockedError, match="op=write"):
            cellstream.open(p, exclusive=True)
    finally:
        w.abort()
    with cellstream.open(p, exclusive=True):
        with pytest.raises(ArchiveLockedError, match="op=open_exclusive"):
            _push_writer(p)


def test_close_releases_the_lock_even_when_the_mmap_cannot_close(tmp_path):
    """A live view of the payload makes the mmap's close raise BufferError. close() releases the
    lock all the same, so the view does not keep every other writer out; the store still reads
    until a later close() succeeds, but no longer edits."""
    p = _write(tmp_path / "a.csad")
    e = cellstream.open(p, exclusive=True)
    view = memoryview(e._mm)
    with pytest.raises(BufferError):
        e.close()
    with cellstream.open(p, exclusive=True):  # the lock was released
        pass
    assert e.gather_rows([0]).shape == (1, e.n_vars)
    with pytest.raises(ValueError, match="is closed"):
        e.update_header(uns={"k": 1})
    view.release()
    e.close()
    assert e._mm.closed


def test_every_store_is_a_context_manager(tmp_path):
    p = _write(tmp_path / "a.csad")
    with cellstream.open(p) as s:
        assert isinstance(s, cellstream.CellStore)
        assert s.gather_rows([0]).shape == (1, s.n_vars)
    assert s._mm.closed


def test_a_with_block_raises_its_own_error_over_a_failed_close(tmp_path):
    """The block raised while a view of the payload is alive -- an exception from inside
    gather_rows can keep one in its traceback -- so close() fails with BufferError. The with
    statement raises the block's error, not that one, and the lock is released all the same."""
    p = _write(tmp_path / "a.csad")
    with pytest.raises(KeyError, match="the block's own error"):
        with cellstream.open(p, exclusive=True) as e:
            view = memoryview(e._mm)
            raise KeyError("the block's own error")
    with cellstream.open(p, exclusive=True):
        pass
    view.release()
    e.close()
    assert e._mm.closed


# ------------------------------------------------------------------- fork() and the lock


def _start_child(child):
    """Run ``child()`` in a fork()ed child, which exits 0 if it returned and 1 if it raised."""
    pid = os.fork()
    if pid == 0:  # the child
        code = 1
        try:
            child()
            code = 0
        except BaseException as exc:
            os.write(2, f"child: {type(exc).__name__}: {exc}\n".encode())
        finally:
            os._exit(code)
    return pid


def _exit_code(pid):
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


@pytest.mark.parametrize("how", ["close", "collect"])
def test_a_forked_child_neither_edits_through_nor_releases_an_inherited_exclusive_store(
    tmp_path, how
):
    """flock belongs to the open file description, which fork() shares. A child that closes its
    inherited copy of an exclusive store, or drops it, must not delete the parent's lock file or
    unlock it -- the parent goes on editing under that lock -- and cannot edit through it."""
    p = _write(tmp_path / "a.csad")
    e = cellstream.open(p, exclusive=True)
    obs = e.obs.copy()

    def child():
        nonlocal e
        with pytest.raises(ValueError, match="a fork"):
            e.update_obs(obs.assign(qc=1))
        if how == "close":
            e.close()
        else:
            # The last reference: the store is freed at once, and with it the lock's context
            # exits. Not gc.collect(), which could run unrelated finalizers in a forked child.
            freed = weakref.ref(e)
            e = None
            assert freed() is None

    assert _exit_code(_start_child(child)) == 0
    assert _lock_file(p).exists()
    with pytest.raises(ArchiveLockedError, match="op=open_exclusive"):
        cellstream.open(p, exclusive=True)
    e.update_obs(obs.assign(qc=1))
    e.close()
    with acquire_write_lock(_lock_file(p), op="probe"):
        pass


def test_a_forked_child_closing_after_the_parent_leaves_the_next_holder_alone(tmp_path):
    """The other order: the parent releases, another writer takes the lock, and only then does
    the child close its inherited copy -- which must not disturb the new holder."""
    p = _write(tmp_path / "a.csad")
    e = cellstream.open(p, exclusive=True)
    r, w = os.pipe()

    def child():
        os.read(r, 1)  # until the parent has released and the next writer holds the lock
        e.close()

    pid = _start_child(child)
    try:
        e.close()
        with acquire_write_lock(_lock_file(p), op="next"):
            os.write(w, b"x")
            assert _exit_code(pid) == 0
            with pytest.raises(ArchiveLockedError, match="op=next"):
                cellstream.open(p, exclusive=True)
    finally:
        os.close(r)
        os.close(w)


# ------------------------------------------------------- threads sharing an exclusive store


def _run_in_thread(fn):
    """Start ``fn`` in a thread; return the thread and the list its exception lands in."""
    errors = []

    def run():
        try:
            fn()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, errors


def _pause_the_tail_rewrite(monkeypatch):
    """Make the next tail rewrite wait, once the tail is truncated, until ``release`` is set.
    Returns ``(entered, release)``."""
    entered, release = threading.Event(), threading.Event()
    real = W._finalize_tail

    def paused(*args, **kwargs):
        entered.set()
        if not release.wait(timeout=60):
            raise RuntimeError("the paused rewrite was never released")
        return real(*args, **kwargs)

    monkeypatch.setattr(W, "_finalize_tail", paused)
    return entered, release


def test_one_edit_at_a_time_through_an_exclusive_store(tmp_path, monkeypatch):
    """Its edits run under the lock the store holds, not the archive's, so a second edit through
    the same store, from another thread, would rewrite the tail beside the first. It fails at
    once instead, as a second writer does on the archive's lock."""
    p = _write(tmp_path / "a.csad")
    with cellstream.open(p, exclusive=True) as e:
        obs, var = e.obs.copy(), e.var.copy()
        entered, release = _pause_the_tail_rewrite(monkeypatch)
        editor, errors = _run_in_thread(lambda: e.update_obs(obs.assign(qc=1)))
        try:
            assert entered.wait(timeout=60)
            with pytest.raises(ArchiveLockedError, match="in progress in another thread"):
                e.update_var(var.assign(flag=True))
        finally:
            release.set()
            editor.join(timeout=60)
        monkeypatch.undo()
        assert not errors and not editor.is_alive()
        e.update_var(e.var.assign(flag=True))
    with cellstream.open(p) as c:
        assert (c.obs["qc"] == 1).all() and c.var["flag"].all()


def test_close_waits_for_an_edit_running_in_another_thread(tmp_path, monkeypatch):
    """close() releases the lock the edit runs under, so it waits for the edit; the lock stays
    held until then."""
    p = _write(tmp_path / "a.csad")
    e = cellstream.open(p, exclusive=True)
    obs = e.obs.copy()
    entered, release = _pause_the_tail_rewrite(monkeypatch)
    editor, errors = _run_in_thread(lambda: e.update_obs(obs.assign(qc=1)))
    closer, close_errors = None, []
    try:
        assert entered.wait(timeout=60)
        closer, close_errors = _run_in_thread(e.close)
        closer.join(timeout=0.5)
        assert closer.is_alive(), "close() returned while the edit was running"
        with pytest.raises(ArchiveLockedError, match="op=open_exclusive"):
            cellstream.open(p, exclusive=True)
    finally:
        release.set()
        editor.join(timeout=60)
        if closer is not None:
            closer.join(timeout=60)
    monkeypatch.undo()
    assert not errors and not close_errors and not closer.is_alive()
    with cellstream.open(p) as c:
        assert (c.obs["qc"] == 1).all()
    with acquire_write_lock(_lock_file(p), op="probe"):
        pass


@pytest.mark.parametrize("exclusive", [True, False], ids=["exclusive", "ordinary"])
def test_update_all_reads_its_fields_under_the_store_s_guard(tmp_path, monkeypatch, exclusive):
    """update_all writes back the fields the store has loaded. Read before the guard, another
    thread's edit through the same store could land between that read and the rewrite and give
    the store its token -- with which the older copies passed the check and undid that edit. The
    guard covers the read, so the other edit is refused while this one runs."""
    p = _write(tmp_path / "a.csad")
    store = cellstream.open(p, exclusive=exclusive)
    try:
        var = store.var.copy()  # loads var
        store.uns["note"] = "edited"
        read, release = threading.Event(), threading.Event()
        real = store._edit_metadata
        calls = []

        def paused_after_the_read(do_edit):
            calls.append(None)
            if len(calls) == 1:  # update_all's own call: its fields are read by now
                read.set()
                if not release.wait(timeout=60):
                    raise RuntimeError("never released")
            return real(do_edit)

        monkeypatch.setattr(store, "_edit_metadata", paused_after_the_read)
        writer, errors = _run_in_thread(lambda: store.update_header(update_all=True))
        try:
            assert read.wait(timeout=60)
            with pytest.raises(ArchiveLockedError, match="in progress in another thread"):
                store.update_var(var.assign(qc=1))
        finally:
            release.set()
            writer.join(timeout=60)
        monkeypatch.undo()
        assert not errors and not writer.is_alive()
    finally:
        store.close()
    with cellstream.open(p) as c:
        assert c.uns["note"] == "edited"
        assert "qc" not in c.var.columns


@pytest.mark.parametrize("exclusive", [True, False], ids=["exclusive", "ordinary"])
def test_an_edit_landing_before_update_all_takes_the_guard_survives_it(
    tmp_path, monkeypatch, exclusive
):
    """The window itself: update_all paused just before it takes the guard, while another
    thread's edit through the same store runs to the end. update_all reads the loaded fields only
    once it holds the guard -- after that edit's re-read dropped them -- so it writes no older
    copy over the edit."""
    p = _write(tmp_path / "a.csad")
    store = cellstream.open(p, exclusive=exclusive)
    try:
        var = store.var.copy()  # loads var: the copy update_all would write back
        store.uns["note"] = "edited"
        at_guard, release = threading.Event(), threading.Event()
        real_guarded = store._guarded
        calls = []

        @contextlib.contextmanager
        def paused_before_the_guard():
            calls.append(None)
            if len(calls) == 1:  # update_all's
                at_guard.set()
                if not release.wait(timeout=60):
                    raise RuntimeError("never released")
            with real_guarded():
                yield

        monkeypatch.setattr(store, "_guarded", paused_before_the_guard)
        writer, errors = _run_in_thread(lambda: store.update_header(update_all=True))
        try:
            assert at_guard.wait(timeout=60)
            store.update_var(var.assign(qc=1))
        finally:
            release.set()
            writer.join(timeout=60)
        monkeypatch.undo()
        assert not errors and not writer.is_alive()
    finally:
        store.close()
    with cellstream.open(p) as c:
        assert (c.var["qc"] == 1).all(), "update_all wrote an older var over the other edit"


class _FakeModule:
    """A module as ``cellstream.cell.reader`` sees it, with some of its names replaced."""

    def __init__(self, real, **fakes):
        self._real = real
        self.__dict__.update(fakes)

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_threads_making_a_child_s_first_edits_at_once_share_one_guard(tmp_path, monkeypatch):
    """A fork()ed child gets an edit guard of its own, since the inherited one may be held by a
    thread the child does not have, and two threads making the child's first edits at once must
    agree on one. The child's pid is faked, and the guard's construction waits until both threads
    are inside it, so each has found the child without a guard."""
    import cellstream.cell.reader as R

    p = _write(tmp_path / "a.csad")
    store = cellstream.open(p)
    try:
        both_inside = threading.Barrier(2, timeout=60)

        def lock_once_both_are_inside():
            both_inside.wait()
            return threading.RLock()

        monkeypatch.setattr(R, "os", _FakeModule(os, getpid=lambda: -1))
        monkeypatch.setattr(R, "threading", _FakeModule(threading, RLock=lock_once_both_are_inside))
        chosen = []
        threads = [threading.Thread(target=lambda: chosen.append(store._guard())) for _ in "ab"]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        monkeypatch.undo()
        assert len(chosen) == 2
        assert chosen[0] is chosen[1], "each thread installed a guard of its own"
    finally:
        store.close()


class _RLockInterruptedOnce:
    """An RLock that raises KeyboardInterrupt once: ``at="acquire"``, the moment its first
    successful acquire() has taken the lock, before the caller could note that it had; or
    ``at="ownership"``, at the first ownership check, as an interrupt landing at that call."""

    def __init__(self, at="acquire"):
        self._real = threading.RLock()
        self.at = at
        self.fired = False

    def acquire(self, blocking=True, timeout=-1):
        got = self._real.acquire(blocking, timeout)
        if got and self.at == "acquire" and not self.fired:
            self.fired = True
            raise KeyboardInterrupt("just after the guard was taken")
        return got

    def release(self):
        self._real.release()

    def _is_owned(self):
        if self.at == "ownership" and not self.fired:
            self.fired = True
            raise KeyboardInterrupt("at the ownership check")
        return self._real._is_owned()

    def __enter__(self):
        self._real.acquire()
        return self

    def __exit__(self, *exc):
        self._real.release()


@pytest.mark.parametrize("exclusive", [True, False], ids=["exclusive", "ordinary"])
def test_an_interrupt_just_after_the_guard_is_taken_frees_it(tmp_path, exclusive):
    """The edit guard is taken inside the try that releases it, and released if this thread owns
    it, so an interrupt raised the moment acquire() returned still frees it. A guard left held
    refused every later edit through the store from another thread, and an exclusive store's
    close() waited on it forever."""
    p = _write(tmp_path / "a.csad")
    store = cellstream.open(p, exclusive=exclusive)
    guard = _RLockInterruptedOnce()
    store._edit_guards[os.getpid()] = guard
    obs = store.obs.copy()
    with pytest.raises(KeyboardInterrupt, match="just after the guard was taken"):
        store.update_obs(obs.assign(qc=1))
    assert guard.fired
    editor, edit_errors = _run_in_thread(lambda: store.update_obs(obs.assign(qc=2)))
    editor.join(timeout=60)
    assert not edit_errors, edit_errors
    closer, close_errors = _run_in_thread(store.close)
    closer.join(timeout=60)
    assert not closer.is_alive(), "close() hung on the guard"
    assert not close_errors
    with cellstream.open(p) as c:
        assert (c.obs["qc"] == 2).all()


@pytest.mark.parametrize("exclusive", [True, False], ids=["exclusive", "ordinary"])
def test_the_guard_s_release_asks_nothing_first(tmp_path, exclusive):
    """The guard's cleanup releases it in a single call. An ownership check before the release
    would be a call of its own, and an interrupt landing there -- raised here by ``_is_owned`` --
    skipped the release and stranded the guard (codex)."""
    p = _write(tmp_path / "a.csad")
    store = cellstream.open(p, exclusive=exclusive)
    store._edit_guards[os.getpid()] = _RLockInterruptedOnce(at="ownership")
    obs = store.obs.copy()
    try:
        store.update_obs(obs.assign(qc=1))
    except KeyboardInterrupt:  # fail the test, not the whole pytest session
        pytest.fail("the guard's cleanup checked ownership before releasing, and was interrupted")
    editor, edit_errors = _run_in_thread(lambda: store.update_obs(obs.assign(qc=2)))
    editor.join(timeout=60)
    assert not edit_errors, edit_errors
    closer, close_errors = _run_in_thread(store.close)
    closer.join(timeout=60)
    assert not closer.is_alive(), "close() hung on the guard"
    assert not close_errors
    with cellstream.open(p) as c:
        assert (c.obs["qc"] == 2).all()
