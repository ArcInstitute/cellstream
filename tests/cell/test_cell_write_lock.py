"""Concurrent layout='cell' writes to one output must fail loudly (#280 item 5).

Without the lock, two writers share one <dst>.tmp inode: the loser dies on a bare
FileNotFoundError naming an internal staging file, and in one observed race the
WINNER returned success while publishing the other writer's data.

flock is per OPEN FILE DESCRIPTION, not per process -- two separate open() calls in
one process DO contend. That is why these tests can hold the lock through
acquire_write_lock on their own fd and get exactly what a second process sees.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import cellstream
from cellstream.cell import writer as cell_writer
from cellstream.cell.archive_writer import CellArchiveWriter, concat_cell_archives
from cellstream.cell.writer import write_cell_archive
from cellstream.errors import ArchiveLockedError
from cellstream.lock import acquire_write_lock

N_VARS = 16


def _adata(n_obs=24, seed=5):
    rng = np.random.default_rng(seed)
    x = sp.csr_matrix(rng.integers(0, 6, size=(n_obs, N_VARS)).astype(np.int32))
    return ad.AnnData(
        X=x,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(N_VARS)]),
    )


def _obs_var(n_obs):
    return (
        pd.DataFrame(index=[f"c{i}" for i in range(n_obs)]),
        pd.DataFrame(index=[f"g{i}" for i in range(N_VARS)]),
    )


def _held(out):
    return acquire_write_lock(out.with_suffix(out.suffix + ".lock"), op="write")


# --- contention -------------------------------------------------------------


def test_write_cell_archive_blocks_on_held_lock(tmp_path):
    out = tmp_path / "a.shad"
    with _held(out):
        with pytest.raises(ArchiveLockedError):
            write_cell_archive(_adata(), out)
    assert not out.exists()


def test_cell_archive_writer_blocks_on_held_lock(tmp_path):
    out = tmp_path / "b.shad"
    with _held(out):
        with pytest.raises(ArchiveLockedError):
            CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32")


def test_concat_blocks_on_held_lock(tmp_path):
    p1, p2 = tmp_path / "p1.shad", tmp_path / "p2.shad"
    write_cell_archive(_adata(seed=1), p1)
    write_cell_archive(_adata(seed=2), p2)
    out = tmp_path / "m.shad"
    with _held(out):
        with pytest.raises(ArchiveLockedError):
            concat_cell_archives([p1, p2], out)


def test_write_sharded_cell_honours_the_lock_by_default(tmp_path):
    out = tmp_path / "d.shad"
    with _held(out):
        with pytest.raises(ArchiveLockedError):
            cellstream.write_sharded(_adata(), out, layout="cell")


def test_existing_archive_still_reports_exists_not_locked(tmp_path):
    """Ordering matches write_packed: the existence check precedes the acquire, so a
    plainly-existing output keeps its ArchiveExistsError diagnostic."""
    out = tmp_path / "x.shad"
    write_cell_archive(_adata(), out)
    with pytest.raises(cellstream.errors.ArchiveExistsError):
        write_cell_archive(_adata(), out)


def test_existing_archive_reports_exists_even_while_the_lock_is_held(tmp_path):
    """The DISCRIMINATING form of the ordering check.

    The test above passes under BOTH orders -- a lock-first writer would acquire the free
    lock and then raise ArchiveExistsError just the same. Holding the lock while the output
    also exists is what separates them: existence-first raises ArchiveExistsError,
    lock-first raises ArchiveLockedError. (codex, checkpoint 2.)
    """
    part = tmp_path / "xpart.shad"
    write_cell_archive(_adata(seed=7), part)
    out = tmp_path / "xh.shad"
    write_cell_archive(_adata(), out)
    with _held(out):
        with pytest.raises(cellstream.errors.ArchiveExistsError):
            write_cell_archive(_adata(), out)
        with pytest.raises(cellstream.errors.ArchiveExistsError):
            CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32")
        with pytest.raises(cellstream.errors.ArchiveExistsError):
            concat_cell_archives([part], out)


# --- the escape hatch, on all three entry points -----------------------------


def test_write_cell_archive_unsafe_no_lock_bypasses(tmp_path):
    out = tmp_path / "u1.shad"
    with _held(out):
        write_cell_archive(_adata(), out, unsafe_no_lock=True)
    assert out.exists()


def test_cell_archive_writer_unsafe_no_lock_bypasses(tmp_path):
    out = tmp_path / "u2.shad"
    with _held(out):
        w = CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32", unsafe_no_lock=True)
        w.add_block(_adata(n_obs=4).X)
        obs, var = _obs_var(4)
        w.finalize(obs=obs, var=var)
    assert out.exists()


def test_concat_unsafe_no_lock_bypasses(tmp_path):
    p1 = tmp_path / "cp1.shad"
    write_cell_archive(_adata(seed=1), p1)
    out = tmp_path / "u3.shad"
    with _held(out):
        concat_cell_archives([p1], out, unsafe_no_lock=True)
    assert out.exists()


def test_write_sharded_forwards_unsafe_no_lock_to_cell(tmp_path, monkeypatch):
    """Assert the VALUE is forwarded, not merely that the write succeeded: the
    success-only form passes vacuously on the pre-fix baseline, where no cell lock
    exists at all. write_sharded has always accepted this knob and dropped it here
    -- the silently-ignored-knob shape #261 fixed.

    Patch cellstream.cell.writer, NOT cellstream.write: write_sharded does a
    function-local `from cellstream.cell.writer import write_cell_archive`
    (write.py:247), so a module attribute on cellstream.write is never read.
    """
    seen = {}
    real = cell_writer.write_cell_archive

    def spy(adata, out_path, **kw):
        seen.update(kw)
        return real(adata, out_path, **kw)

    monkeypatch.setattr(cell_writer, "write_cell_archive", spy)
    cellstream.write_sharded(_adata(), tmp_path / "f.shad", layout="cell", unsafe_no_lock=True)
    assert seen.get("unsafe_no_lock") is True


# --- lifecycle: released on every exit, held while live ----------------------


def test_lock_released_after_finalize(tmp_path):
    out = tmp_path / "e.shad"
    w = CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32")
    w.add_block(_adata(n_obs=4).X)
    obs, var = _obs_var(4)
    w.finalize(obs=obs, var=var)
    with _held(out):  # must not raise
        pass


@pytest.mark.parametrize("staging", [False, True], ids=["inplace", "staging"])
@pytest.mark.parametrize("end", ["abort", "exit_on_exception", "failed_finalize"])
def test_unfinished_push_writer_leaves_nothing_and_releases_the_lock(tmp_path, end, staging):
    """abort(), a `with` block left by an exception, and a finalize() that fails (here on an obs
    row-count mismatch) each remove the packed temp file and the staging directory and release
    the lock: nothing is left beside the output or in tmp_dir."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = tmp_path / "o.shad"
    w = CellArchiveWriter(
        out,
        n_vars=N_VARS,
        value_dtype="int32",
        encode_block_rows=1,
        tmp_dir=scratch if staging else None,
    )
    if end == "exit_on_exception":
        with pytest.raises(RuntimeError, match="caller blew up"):
            with w:
                w.add_block(_adata(n_obs=4).X)
                raise RuntimeError("caller blew up")
    else:
        w.add_block(_adata(n_obs=4).X)
        if end == "abort":
            w.abort()
        else:
            obs, var = _obs_var(9)
            with pytest.raises(ValueError, match="rows"):
                w.finalize(obs=obs, var=var)
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["scratch"]
    with _held(out):
        pass


def test_lock_released_when_init_fails_after_acquire(tmp_path):
    """A failure later in __init__ -- here an unresolvable value_dtype -- must not
    strand the lock it already took.

    TypeError, not a blind `Exception` (ruff B017 rejects that): _resolve_push_codec
    resolves value_dtype through np.dtype(), which raises TypeError -- and it runs
    after the acquire, which is what makes this a stranded-lock case at all.

    __new__ + an explicit __init__ so the half-built object stays REFERENCED. The
    obvious `CellArchiveWriter(...)` form is vacuous: the failed instance becomes
    garbage immediately, CPython refcounting finalises the ExitStack's generator-backed
    flock context for us, and the lock is free even with the explicit close() deleted.
    (codex, checkpoint 2.)
    """
    out = tmp_path / "i.shad"
    w = CellArchiveWriter.__new__(CellArchiveWriter)
    with pytest.raises(TypeError):
        w.__init__(out, n_vars=N_VARS, value_dtype="not_a_dtype")
    assert w is not None  # keep the reference alive across the acquire below
    with _held(out):
        pass


def test_abort_is_idempotent(tmp_path):
    """A second abort() -- and an __exit__ after one -- must not raise on the released
    ExitStack. contextlib.ExitStack.close() is idempotent; this pins that we rely on it."""
    out = tmp_path / "dab.shad"
    w = CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32")
    w.add_block(_adata(n_obs=4).X)
    w.abort()
    w.abort()
    with _held(out):
        pass


@pytest.mark.parametrize("method", ["abort", "finalize"])
def test_lock_released_even_if_the_staging_rmtree_is_interrupted(tmp_path, monkeypatch, method):
    """The staging removal turns an OSError into a warning but lets KeyboardInterrupt through.

    Without the `finally` around the release, an interrupt landing in the staging removal
    strands the flock for the life of the process -- and the writer is still referenced
    here, so nothing else would free it. (codex, checkpoint 2.)
    """
    out = tmp_path / f"rm_{method}.shad"
    w = CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32")
    w.add_block(_adata(n_obs=4).X)

    def boom(*a, **k):
        raise KeyboardInterrupt("ctrl-c during staging cleanup")

    monkeypatch.setattr(shutil, "rmtree", boom)
    with pytest.raises(KeyboardInterrupt):
        if method == "abort":
            w.abort()
        else:
            obs, var = _obs_var(4)
            w.finalize(obs=obs, var=var)
    monkeypatch.undo()

    assert w is not None  # keep the writer referenced across the acquire below
    with _held(out):
        pass


def test_exit_after_finalize_does_not_double_release(tmp_path):
    """The `finally: self._stack.close()` in __exit__ is unconditional, so the ordinary
    `with ... finalize()` path closes the stack twice. It must stay clean."""
    out = tmp_path / "ef.shad"
    with CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32") as w:
        w.add_block(_adata(n_obs=4).X)
        obs, var = _obs_var(4)
        w.finalize(obs=obs, var=var)
    assert out.exists()
    with _held(out):
        pass


def test_lock_held_while_the_push_writer_is_live(tmp_path):
    """The whole point of the __init__..finalize span: a second writer cannot start
    against the same output midway through a long push write."""
    out = tmp_path / "j.shad"
    w = CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32")
    try:
        w.add_block(_adata(n_obs=4).X)
        with pytest.raises(ArchiveLockedError):
            write_cell_archive(_adata(), out)
    finally:
        w.abort()


def test_failed_write_releases_the_lock(tmp_path):
    """write_cell_archive raising must release the lock, not strand it."""
    out = tmp_path / "k.shad"
    bad = _adata(n_obs=4)
    bad.X = sp.csr_matrix(
        (
            np.array([1, 2], dtype=np.int32),
            np.array([0, N_VARS + 5], dtype=np.int32),  # out of range -> #264 rejects
            np.array([0, 2, 2, 2, 2], dtype=np.int32),
        ),
        shape=(4, N_VARS),
    )
    with pytest.raises(ValueError):
        write_cell_archive(bad, out)
    with _held(out):
        pass


# --- no sidecar left behind (ArcInstitute/cellstream#2) ----------------------


def test_successful_write_leaves_only_the_archive(tmp_path):
    """A finished write must publish ONE file: no <out>.lock, no cellstream_cell_* staging.

    A leftover `.lock` beside the archive is what forced one ``rm`` before every publish in
    arc-vca2, and a leftover staging directory was sealed into an immutable dataset version.
    """
    out = tmp_path / "nosidecar.shad"
    write_cell_archive(_adata(), out)
    assert out.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == [out.name]


def test_failed_write_leaves_no_lock_sidecar(tmp_path):
    out = tmp_path / "faillock.shad"
    bad = _adata(n_obs=4)
    bad.X = sp.csr_matrix(
        (
            np.array([1, 2], dtype=np.int32),
            np.array([0, N_VARS + 5], dtype=np.int32),
            np.array([0, 2, 2, 2, 2], dtype=np.int32),
        ),
        shape=(4, N_VARS),
    )
    with pytest.raises(ValueError):
        write_cell_archive(bad, out)
    assert not out.with_suffix(out.suffix + ".lock").exists()


# --- staging that cannot be removed is named, never raised (ArcInstitute/cellstream#2) ------
#
# rmtree fails as on NFS, where a file still open somewhere is silly-renamed to .nfs* and the
# directory cannot be removed (EBUSY). Raising would replace the write's own outcome; staying
# silent is how such leftovers reached a published dataset version. So each writer warns, says
# whether the archive was written, and names the user's call: warnings.warn's `filename` must
# be this test file, not cellstream's (write.py, archive_writer.py) or contextlib's.


def _busy_rmtree(calls):
    def busy(path, *args, **kwargs):
        calls.append(path)
        raise OSError(16, "Device or resource busy", str(path))

    return busy


def _staging_warning(record, written):
    [w] = [r for r in record if "write staging directory" in str(r.message)]
    message = str(w.message)
    assert ("The archive was written" in message) == written
    assert ("The write did not complete" in message) == (not written)
    assert w.filename == __file__, w.filename
    return message


def _remove_leftover(tmp_path, prefix, message):
    [left] = [p for p in tmp_path.iterdir() if p.name.startswith(prefix)]
    assert str(left) in message
    shutil.rmtree(left)  # what the warning tells the caller to do


def _out_of_range_adata():
    bad = _adata(n_obs=4)
    bad.X = sp.csr_matrix(
        (
            np.array([1, 2], dtype=np.int32),
            np.array([0, N_VARS + 5], dtype=np.int32),  # out of range -> #264 rejects
            np.array([0, 2, 2, 2, 2], dtype=np.int32),
        ),
        shape=(4, N_VARS),
    )
    return bad


def test_staging_leftover_is_named_in_a_warning(tmp_path, monkeypatch):
    """One removal attempt, not a blind second one, and the written archive is kept."""
    out = tmp_path / "busy.shad"
    calls = []
    monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    with pytest.warns(UserWarning, match="could not remove the write staging directory") as rec:
        write_cell_archive(_adata(), out)
    monkeypatch.undo()
    message = _staging_warning(rec, written=True)
    assert len(calls) == 1
    assert out.exists()
    _remove_leftover(tmp_path, cell_writer._STAGING_PREFIX, message)


def test_staging_warning_through_write_sharded_names_the_user_call(tmp_path, monkeypatch):
    """write_sharded(layout="cell") is the documented entry point. Its warning must name this
    line, not cellstream's own call into write_cell_archive."""
    out = tmp_path / "ws.csad"
    calls = []
    monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    with pytest.warns(UserWarning, match="could not remove the write staging directory") as rec:
        cellstream.write_sharded(_adata(), out, layout="cell")
    monkeypatch.undo()
    message = _staging_warning(rec, written=True)
    assert out.exists()
    _remove_leftover(tmp_path, cell_writer._STAGING_PREFIX, message)


def test_staging_leftover_after_a_failed_write_keeps_the_write_error(tmp_path, monkeypatch):
    """The write's own ValueError comes out, not the cleanup's OSError, and the warning does not
    claim an archive was written. (Before ArcInstitute/cellstream#2, TemporaryDirectory raised
    its OSError over it.)"""
    out = tmp_path / "busyfail.shad"
    calls = []
    monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    with pytest.warns(UserWarning, match="could not remove the write staging directory") as rec:
        with pytest.raises(ValueError, match="column index"):
            write_cell_archive(_out_of_range_adata(), out)
    monkeypatch.undo()
    message = _staging_warning(rec, written=False)
    assert not out.exists()
    _remove_leftover(tmp_path, cell_writer._STAGING_PREFIX, message)


def test_a_leftover_that_cannot_be_looked_up_is_still_reported(tmp_path, monkeypatch):
    """When the removal fails and the follow-up lookup fails too (EACCES, EIO), the directory
    may well be there: report it. os.path.lexists said False on any lookup error, hiding it."""
    import os

    out = tmp_path / "unknown.shad"
    staging = os.fspath(tmp_path / cell_writer._STAGING_PREFIX)
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):
        if os.fspath(path).startswith(staging):
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real_lstat(path, *args, **kwargs)

    calls = []
    monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    monkeypatch.setattr(os, "lstat", lstat)
    with pytest.warns(UserWarning, match="could not remove the write staging directory") as rec:
        write_cell_archive(_adata(), out)
    monkeypatch.undo()
    message = _staging_warning(rec, written=True)
    _remove_leftover(tmp_path, cell_writer._STAGING_PREFIX, message)


def test_a_staging_warning_made_an_error_never_replaces_the_write_error(tmp_path, monkeypatch):
    """Under -W error the warning is an exception. With the write's own exception in flight it
    must not replace it: its message becomes a note on that exception instead. With nothing in
    flight -- the archive was written -- it is raised, as the filter asks."""
    calls = []
    monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="layout='cell': could not remove")
        with pytest.raises(ValueError, match="column index") as failed:
            write_cell_archive(_out_of_range_adata(), tmp_path / "failed.shad")
        with pytest.raises(UserWarning, match="The archive was written"):
            write_cell_archive(_adata(), tmp_path / "written.shad")
    monkeypatch.undo()
    [note] = [n for n in getattr(failed.value, "__notes__", []) if "staging directory" in n]
    assert "The write did not complete" in note
    assert (tmp_path / "written.shad").exists()
    for left in [p for p in tmp_path.iterdir() if p.name.startswith(cell_writer._STAGING_PREFIX)]:
        shutil.rmtree(left)


@pytest.mark.parametrize("end", ["finalize", "abort", "exit"])
def test_push_writer_staging_leftover_is_named_in_a_warning(tmp_path, monkeypatch, end):
    """CellArchiveWriter dropped a failed removal silently (rmtree(ignore_errors=True)). Every
    way it ends now warns at the user's call: finalize(), abort(), or the `with` statement that
    an un-finalized writer leaves. The lock is released all the same."""
    out = tmp_path / f"push_{end}.shad"
    w = CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32")
    w.add_block(_adata(n_obs=4).X)
    calls = []
    monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    with pytest.warns(UserWarning, match="could not remove the write staging directory") as rec:
        if end == "finalize":
            obs, var = _obs_var(4)
            w.finalize(obs=obs, var=var)
        elif end == "abort":
            w.abort()
        else:
            with w:
                pass
    monkeypatch.undo()
    message = _staging_warning(rec, written=end == "finalize")
    assert len(calls) == 1
    assert out.exists() == (end == "finalize")
    with _held(out):
        pass
    _remove_leftover(tmp_path, "cellstream_cellw_", message)


def test_push_writer_exited_by_an_exitstack_names_the_user_line(tmp_path, monkeypatch):
    """An ExitStack calls the writer's __exit__ from contextlib.py; the warning must still name
    this file, so that a filter scoped to the user's module matches it. (Copilot, #356.)"""
    out = tmp_path / "es.shad"
    calls = []
    with pytest.warns(UserWarning, match="could not remove the write staging directory") as rec:
        with contextlib.ExitStack() as stack:
            w = stack.enter_context(CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32"))
            w.add_block(_adata(n_obs=4).X)
            monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    monkeypatch.undo()
    message = _staging_warning(rec, written=False)
    assert len(calls) == 1
    _remove_leftover(tmp_path, "cellstream_cellw_", message)


def test_push_writer_warns_once_about_its_staging(tmp_path, monkeypatch):
    """abort() and a `with` exit after a finalize() whose staging could not be removed neither
    retry the removal nor warn again: a second warning would say the write did not complete,
    after it had written the archive."""
    out = tmp_path / "once.shad"
    w = CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32")
    w.add_block(_adata(n_obs=4).X)
    calls = []
    monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    with pytest.warns(UserWarning, match="could not remove the write staging directory") as rec:
        obs, var = _obs_var(4)
        w.finalize(obs=obs, var=var)
        w.abort()
        with w:
            pass
    monkeypatch.undo()
    message = _staging_warning(rec, written=True)  # exactly one staging warning
    assert len(calls) == 1
    _remove_leftover(tmp_path, "cellstream_cellw_", message)


def test_push_writer_names_a_packed_temp_file_it_could_not_remove(tmp_path, monkeypatch):
    """An in-place writer whose packed temp file beside the output cannot be removed names it in
    a warning that says the write did not complete, and releases the lock all the same."""
    out = tmp_path / "stuck.shad"
    w = CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32", encode_block_rows=1)
    w.add_block(_adata(n_obs=4).X)
    [tmp] = tmp_path.glob(out.name + ".*.tmp")
    real_unlink = type(tmp).unlink

    def unlink(self, *args, **kwargs):
        if self == tmp:
            raise PermissionError(13, "Permission denied", os.fspath(self))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(type(tmp), "unlink", unlink)
    with pytest.warns(UserWarning, match="could not remove the packed temp file") as rec:
        w.abort()
    monkeypatch.undo()
    [message] = [str(r.message) for r in rec if "packed temp file" in str(r.message)]
    assert str(tmp) in message and "The write did not complete" in message
    with _held(out):
        pass
    tmp.unlink()


def test_an_exception_handed_to_exit_is_not_replaced_by_an_escalated_warning(tmp_path, monkeypatch):
    """An ExitStack hands __exit__ the exception an earlier callback raised without any except
    clause handling it, so nothing in the removal can see that exception. Under a filter that
    makes the staging warning an error, a writer that did not finish must still not raise it in
    the exception's place. (codex, round 2.)"""
    out = tmp_path / "stack.shad"
    calls = []

    def failing_callback():
        raise RuntimeError("an earlier exit callback failed")

    with warnings.catch_warnings(record=True) as shown:
        warnings.filterwarnings("error", message="layout='cell': could not remove")
        with pytest.raises(RuntimeError, match="earlier exit callback"):
            with contextlib.ExitStack() as stack:
                w = stack.enter_context(CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32"))
                w.add_block(_adata(n_obs=4).X)
                stack.callback(failing_callback)  # exits first, then w.__exit__ gets its error
                monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    monkeypatch.undo()
    assert len(calls) == 1
    _staging_warning(shown, written=False)  # shown at this line, not dropped (Gemini, #356)
    with _held(out):  # the lock was released
        pass
    [left] = [p for p in tmp_path.iterdir() if p.name.startswith("cellstream_cellw_")]
    shutil.rmtree(left)


def test_an_escalated_warning_after_a_deliberate_abort_is_shown_not_dropped(tmp_path, monkeypatch):
    """abort() with no exception anywhere, under a filter that makes the staging warning an
    error: raising is ruled out (above, an ExitStack's pending exception looks just like this
    from inside), and there is no exception to put a note on, so the warning is shown through
    warnings.showwarning at this line instead of vanishing. (Gemini, #356.)"""
    out = tmp_path / "abort_err.shad"
    w = CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32")
    w.add_block(_adata(n_obs=4).X)
    calls = []
    monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    with warnings.catch_warnings(record=True) as shown:
        warnings.filterwarnings("error", message="layout='cell': could not remove")
        w.abort()
    monkeypatch.undo()
    message = _staging_warning(shown, written=False)
    assert len(calls) == 1
    with _held(out):
        pass
    _remove_leftover(tmp_path, "cellstream_cellw_", message)


def test_a_failed_flush_rollback_keeps_the_staging_note_on_the_write_error(tmp_path, monkeypatch):
    """Under a filter that makes the staging warning an error, with the encode, its rollback and
    the staging removal all failing: abort()'s note lands on the rollback's exception, the one
    being handled, while _flush re-raises the encode's -- which must carry the note on, or nothing
    names the leftover directory. (Copilot, #356.)"""
    from cellstream.cell import archive_writer as aw

    out = tmp_path / "rollback.shad"
    w = CellArchiveWriter(out, n_vars=N_VARS, value_dtype="int32", encode_block_rows=1)

    def no_rollback(file, mode="r", *args, **kwargs):
        if mode == "r+b":
            raise OSError(5, "Input/output error", os.fspath(file))
        return open(file, mode, *args, **kwargs)

    calls = []
    monkeypatch.setattr(aw, "open", no_rollback, raising=False)
    monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="layout='cell': could not remove")
        with pytest.raises(ValueError, match="column index") as failed:
            w.add_block(_out_of_range_adata().X)  # encode_block_rows=1: flushes at once
    monkeypatch.undo()
    [note] = [n for n in getattr(failed.value, "__notes__", []) if "staging directory" in n]
    assert "The write did not complete" in note
    assert len(calls) == 1
    with _held(out):  # abort() released the lock
        pass
    _remove_leftover(tmp_path, "cellstream_cellw_", note)


def test_staging_warning_names_code_run_from_a_string(tmp_path, monkeypatch):
    """Code compiled as <string> is the user's even when the current directory is inside the
    package, where os.path.abspath('<string>') would put it. (codex, round 2.)"""
    monkeypatch.chdir(os.path.dirname(cell_writer.__file__))
    calls = []
    monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    names = {"write_cell_archive": write_cell_archive, "a": _adata(), "out": tmp_path / "s.shad"}
    with pytest.warns(UserWarning, match="could not remove the write staging directory") as rec:
        exec(compile("write_cell_archive(a, out)", "<string>", "exec"), names)
    monkeypatch.undo()
    [w] = [r for r in rec if "write staging directory" in str(r.message)]
    assert w.filename == "<string>"
    [left] = [p for p in tmp_path.iterdir() if p.name.startswith(cell_writer._STAGING_PREFIX)]
    shutil.rmtree(left)


def test_concat_staging_leftover_is_named_in_a_warning(tmp_path, monkeypatch):
    """concat_cell_archives dropped a failed removal silently too."""
    p1, p2 = tmp_path / "p1.shad", tmp_path / "p2.shad"
    write_cell_archive(_adata(seed=1), p1)
    write_cell_archive(_adata(seed=2), p2)
    out = tmp_path / "m.shad"
    calls = []
    monkeypatch.setattr(shutil, "rmtree", _busy_rmtree(calls))
    with pytest.warns(UserWarning, match="could not remove the write staging directory") as rec:
        concat_cell_archives([p1, p2], out)
    monkeypatch.undo()
    message = _staging_warning(rec, written=True)
    assert len(calls) == 1
    assert out.exists()
    _remove_leftover(tmp_path, "cellstream_cellcat_", message)


def test_concat_closes_its_parts_when_the_staging_removal_is_interrupted(tmp_path, monkeypatch):
    """The parts concat opened are closed in a finally of their own: an interrupt in the staging
    removal -- or its warning turned into an error -- skipped the closing loop after it."""
    from cellstream.cell.reader import CellStore

    p1, p2 = tmp_path / "p1.shad", tmp_path / "p2.shad"
    write_cell_archive(_adata(seed=1), p1)
    write_cell_archive(_adata(seed=2), p2)
    closed = []
    real_close = CellStore.close

    def spy_close(self):
        closed.append(self)
        return real_close(self)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("ctrl-c during staging cleanup")

    monkeypatch.setattr(CellStore, "close", spy_close)
    monkeypatch.setattr(shutil, "rmtree", interrupted)
    with pytest.raises(KeyboardInterrupt):
        concat_cell_archives([p1, p2], tmp_path / "m.shad")
    monkeypatch.undo()
    assert len(closed) == 2
    with _held(tmp_path / "m.shad"):  # and the lock was released
        pass
    [left] = [p for p in tmp_path.iterdir() if p.name.startswith("cellstream_cellcat_")]
    shutil.rmtree(left)
