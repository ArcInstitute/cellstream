"""lock.py: fcntl.flock-based exclusive write lock with diagnostic body."""

import multiprocessing as mp
import os

import pytest


def _hold_lock(lock_path, started_evt, release_evt):
    """Helper for cross-process tests."""
    from cellstream.lock import acquire_write_lock

    with acquire_write_lock(lock_path, op="write"):
        started_evt.set()
        release_evt.wait(timeout=10)


class _Fake:
    """A module as ``cellstream.lock`` sees it, with some functions replaced.

    Installed as ``cellstream.lock.os`` / ``.fcntl`` / ``.time``, so the fakes reach lock.py and
    nothing else: pytest, other threads and the test body keep the real modules.
    """

    def __init__(self, real, **fakes):
        self._real = real
        self.__dict__.update(fakes)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _fake_clock():
    """(time module stand-in, list of sleeps): monotonic() advances only by the sleeps, so a
    loaded machine cannot run a retry loop out of its budget."""
    import time

    clock, sleeps = [1000.0], []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    return _Fake(time, monotonic=lambda: clock[0], sleep=sleep), sleeps


def _fds_on(path):
    """This process's descriptors open on ``path``, or on the unlinked file once named so."""
    found = set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:  # the listing's own descriptor, already closed
            continue
        if target.removesuffix(" (deleted)") == os.fspath(path):
            found.add(int(fd))
    return found


needs_proc = pytest.mark.skipif(
    not os.path.isdir("/proc/self/fd"),
    reason="finds descriptors, and reopens an unlinked file, through /proc/self/fd",
)


def test_acquire_writes_diagnostic_body(tmp_path):
    from cellstream.lock import acquire_write_lock

    lock = tmp_path / ".cellstream.lock"
    with acquire_write_lock(lock, op="write"):
        body = lock.read_text()
    assert "host=" in body
    assert f"pid={os.getpid()}" in body
    assert "op=write" in body
    assert "started=" in body


def test_lock_released_after_context(tmp_path):
    """Second acquire after first context exits must succeed immediately."""
    from cellstream.lock import acquire_write_lock

    lock = tmp_path / ".cellstream.lock"
    with acquire_write_lock(lock, op="write"):
        pass
    with acquire_write_lock(lock, op="write"):
        pass


def test_lock_file_unlinked_after_release(tmp_path):
    """The sidecar is removed on release: a finished write leaves nothing beside its output
    (ArcInstitute/cellstream#2)."""
    from cellstream.lock import acquire_write_lock

    lock = tmp_path / "out.shad.lock"
    with acquire_write_lock(lock, op="write"):
        # Still present (and readable) while held -- the diagnostic body must not disappear early.
        assert lock.exists()
    assert not lock.exists()
    assert list(tmp_path.iterdir()) == []


def test_lock_file_unlinked_when_the_body_raises(tmp_path):
    """The unlink is in a finally, so an exception in the guarded block must not strand it."""
    from cellstream.lock import acquire_write_lock

    lock = tmp_path / "out.shad.lock"
    with pytest.raises(RuntimeError):
        with acquire_write_lock(lock, op="write"):
            raise RuntimeError("caller blew up")
    assert not lock.exists()


def test_unsafe_no_lock_creates_no_file(tmp_path):
    from cellstream.lock import acquire_write_lock

    lock = tmp_path / "out.shad.lock"
    with acquire_write_lock(lock, op="write", unsafe_no_lock=True):
        assert not lock.exists()
    assert not lock.exists()


def test_acquire_retries_when_the_locked_inode_is_already_dead(tmp_path, monkeypatch):
    """The unlink-vs-flock race, forced deterministically.

    A process that opened the lock file just before the previous holder unlinked it gets a
    descriptor to an inode no path names any more. ``flock`` on that dead inode SUCCEEDS (nobody
    else can even reach it), so only the post-flock inode check can notice -- without it, two
    writers would each "hold" a different inode and both proceed. Here the first ``open`` returns
    exactly that dead descriptor.
    """
    from cellstream import lock as lock_mod

    lock = tmp_path / "out.shad.lock"
    dead = tmp_path / "dead.lock"
    calls = []

    def fake_open(path, flags, mode=0o777):
        calls.append(path)
        if len(calls) == 1:
            fd = os.open(dead, flags, mode)
            os.unlink(dead)  # live descriptor, no longer reachable through any path
            return fd
        return os.open(path, flags, mode)

    monkeypatch.setattr(lock_mod, "os", _Fake(os, open=fake_open))
    with lock_mod.acquire_write_lock(lock, op="write") as _:
        assert len(calls) == 2
        assert lock.exists()
    assert not lock.exists()


def test_locked_file_is_current_tracks_unlink_and_replacement(tmp_path):
    """The check itself, without the surrounding acquire: a locked file is only 'current' while it
    still has a link and is the file the path resolves to."""
    from cellstream.lock import _locked_file_is_current

    lock = tmp_path / "out.shad.lock"
    lock.write_text("held by nobody")
    fd = os.open(lock, os.O_RDWR)
    try:
        assert _locked_file_is_current(fd, lock)
        lock.unlink()
        assert os.fstat(fd).st_nlink == 0
        assert not _locked_file_is_current(fd, lock)  # unlinked, path gone
        lock.write_text("a different inode entirely")
        assert not _locked_file_is_current(fd, lock)  # unlinked, path reused
    finally:
        os.close(fd)

    # Renamed rather than unlinked: still linked, but no longer the file at the path.
    lock.unlink()
    lock.write_text("held by nobody")
    fd = os.open(lock, os.O_RDWR)
    try:
        lock.rename(tmp_path / "moved.lock")
        lock.write_text("a new file at the path")
        assert os.fstat(fd).st_nlink == 1
        assert not _locked_file_is_current(fd, lock)
    finally:
        os.close(fd)


def test_a_stale_path_lookup_cannot_hide_an_unlinked_file(tmp_path, monkeypatch):
    """WekaFS, faked. For about 1 s after ANOTHER HOST unlinks the lock file, a path lookup on this
    host still resolves to the unlinked file. Here os.stat returns exactly that, so comparing the
    descriptor's inode with the path's -- that comparison alone -- says 'current'. st_nlink is asked
    of the descriptor, does not go through the lookup, and says the file is gone."""
    from cellstream import lock as lock_mod

    lock = tmp_path / "out.csad.lock"
    lock.write_text("host=a pid=1 op=write")
    fd = os.open(lock, os.O_RDWR)
    try:
        lock.unlink()  # what the previous holder's release does
        dead = os.fstat(fd)

        def stale_stat(path, *args, **kwargs):
            if os.fspath(path) == os.fspath(lock):
                return dead
            return os.stat(path, *args, **kwargs)

        monkeypatch.setattr(lock_mod, "os", _Fake(os, stat=stale_stat))
        named = lock_mod.os.stat(lock)
        assert (named.st_dev, named.st_ino) == (dead.st_dev, dead.st_ino)  # the lookup is fooled
        assert not lock_mod._locked_file_is_current(fd, lock)  # the descriptor is not
    finally:
        os.close(fd)


@needs_proc
def test_acquire_outlasts_a_stale_lookup_window(tmp_path, monkeypatch):
    """The whole acquire across a stale window, faked: the first `stale` opens of the lock path
    reopen the unlinked file, as a stale lookup does, and os.stat names it too. Each attempt locks
    the dead file, finds st_nlink == 0, and retries after a pause; the first fresh open creates the
    lock file and wins. On WekaFS, two hosts, a fixed count of 8 immediate retries refused 298
    acquisitions this way: every retry landed inside the window."""
    from cellstream import lock as lock_mod

    stale = 10  # longer than the fixed count of 8 that the first version retried
    lock = tmp_path / "out.csad.lock"
    lock.write_text("host=a pid=1 op=write")
    dead_fd = os.open(lock, os.O_RDWR)
    lock.unlink()
    dead = os.fstat(dead_fd)
    opens = []

    def stale_open(path, flags, mode=0o777):
        if os.fspath(path) == os.fspath(lock):
            opens.append(path)
            if len(opens) <= stale:
                return os.open(f"/proc/self/fd/{dead_fd}", flags & ~os.O_CREAT)
        return os.open(path, flags, mode)

    def stale_stat(path, *args, **kwargs):
        if os.fspath(path) == os.fspath(lock) and len(opens) <= stale:
            return dead
        return os.stat(path, *args, **kwargs)

    fake_time, sleeps = _fake_clock()
    try:
        monkeypatch.setattr(lock_mod, "os", _Fake(os, open=stale_open, stat=stale_stat))
        monkeypatch.setattr(lock_mod, "time", fake_time)
        with lock_mod.acquire_write_lock(lock, op="write"):
            assert len(opens) == stale + 1
            assert os.stat(lock).st_nlink == 1
            assert f"pid={os.getpid()}" in lock.read_text()
        assert not lock.exists()
        assert _fds_on(lock) == {dead_fd}  # every descriptor the retries opened was closed
    finally:
        os.close(dead_fd)
    assert sleeps == [min(0.001 * 2**i, lock_mod._RETRY_PAUSE_MAX_S) for i in range(stale)]


@needs_proc
def test_acquire_gives_up_after_the_retry_budget(tmp_path, monkeypatch):
    """A lookup that never turns fresh must end in ArchiveLockedError once the time budget is
    spent: not loop forever, and not take the dead file. The clock is fake; each sleep advances
    it."""
    from cellstream import lock as lock_mod
    from cellstream.errors import ArchiveLockedError

    lock = tmp_path / "out.csad.lock"
    lock.write_text("host=a pid=1 op=write")
    dead_fd = os.open(lock, os.O_RDWR)
    lock.unlink()
    opens = []

    def stale_open(path, flags, mode=0o777):
        if os.fspath(path) == os.fspath(lock):
            opens.append(path)
            return os.open(f"/proc/self/fd/{dead_fd}", flags & ~os.O_CREAT)
        return os.open(path, flags, mode)

    fake_time, sleeps = _fake_clock()
    try:
        monkeypatch.setattr(lock_mod, "os", _Fake(os, open=stale_open))
        monkeypatch.setattr(lock_mod, "time", fake_time)
        with pytest.raises(ArchiveLockedError, match="already released and replaced"):
            with lock_mod.acquire_write_lock(lock, op="write"):
                pytest.fail("acquired a lock file that had already been released")
        assert _fds_on(lock) == {dead_fd}
    finally:
        os.close(dead_fd)
    assert len(opens) == len(sleeps) + 1
    assert sum(sleeps[:-1]) < lock_mod._RETRY_BUDGET_S <= sum(sleeps)
    assert max(sleeps) == lock_mod._RETRY_PAUSE_MAX_S
    assert not lock.exists()


@needs_proc
@pytest.mark.parametrize(
    ("name", "exc"),
    [
        ("fstat", OSError(5, "Input/output error")),
        ("stat", PermissionError(13, "Permission denied")),
        ("fsync", OSError(28, "No space left on device")),
        ("stat", KeyboardInterrupt()),
    ],
    ids=["check-fstat-EIO", "check-stat-EACCES", "body-fsync-ENOSPC", "check-interrupted"],
)
def test_a_failure_after_the_flock_releases_it(tmp_path, monkeypatch, name, exc):
    """Whatever fails between the flock and the return -- the check, the body write, an interrupt
    -- must close the descriptor, and with it the flock. A leaked descriptor holds the flock for
    the life of the process, so every later acquire, in this process or any other, is refused.
    (The first unlinking version closed it on FileNotFoundError only.) And the lock file, ours
    once the flock is held, goes too -- when the release can still tell that it is ours, which a
    failing fstat or stat prevents. (Copilot, #356.)"""
    from cellstream import lock as lock_mod

    lock = tmp_path / "out.csad.lock"
    real = getattr(os, name)
    calls = []

    def fail(arg, *args, **kwargs):
        calls.append(arg)
        # The body's fsync fails; the release's own fsync of the marker must not, or the
        # release would keep the unmarked file locked (test_an_unmarked_release_keeps_...).
        if name == "fsync" and len(calls) > 1:
            return real(arg, *args, **kwargs)
        if name != "stat" or os.fspath(arg) == os.fspath(lock):
            raise exc
        return real(arg, *args, **kwargs)

    monkeypatch.setattr(lock_mod, "os", _Fake(os, **{name: fail}))
    with pytest.raises(type(exc)):
        with lock_mod.acquire_write_lock(lock, op="write"):
            pytest.fail("the guarded block ran although acquiring failed")
    monkeypatch.undo()
    assert _fds_on(lock) == set()
    assert lock.exists() == (name != "fsync")  # the body write failed on a file we could check
    with lock_mod.acquire_write_lock(lock, op="write"):  # refused if the flock had leaked
        pass


def test_release_leaves_a_replacement_lock_file_alone(tmp_path):
    """A lock file deleted by hand while its holder is alive -- what ArchiveLockedError's message
    suggests after a crash -- lets a second writer create a new one and get in. When the FIRST
    writer then releases, it must not unlink the second writer's file, which would let a third
    writer in beside the second. The cellstream 0.11.0 lock refused the third, and so must this."""
    import contextlib

    from cellstream.errors import ArchiveLockedError
    from cellstream.lock import acquire_write_lock

    lock = tmp_path / "out.csad.lock"
    with contextlib.ExitStack() as second, contextlib.ExitStack() as first:
        first.enter_context(acquire_write_lock(lock, op="first"))
        lock.unlink()  # by hand, while the first writer still holds it
        second.enter_context(acquire_write_lock(lock, op="second"))
        first.close()  # the first writer releases while the second still holds its lock
        assert lock.exists()
        assert " op=second " in lock.read_text()
        with pytest.raises(ArchiveLockedError, match="op=second"):
            with acquire_write_lock(lock, op="third"):
                pass
    assert not lock.exists()  # the second writer removes its own file


def test_a_failed_unlink_still_releases_the_lock(tmp_path, monkeypatch):
    """A lock file that cannot be unlinked (a read-only directory, say) stays behind. That is
    not an error, and the flock is released all the same. It is not marked released either --
    the marker comes only after a successful unlink -- or every later writer would take the
    file still at the path for a released one and give up."""
    from cellstream import lock as lock_mod

    lock = tmp_path / "out.csad.lock"

    def refuse(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", os.fspath(path))

    monkeypatch.setattr(lock_mod, "os", _Fake(os, unlink=refuse))
    with lock_mod.acquire_write_lock(lock, op="write"):
        pass
    monkeypatch.undo()
    assert lock.exists()
    assert lock.read_text().startswith("host=")  # the holder's body, not the marker
    with lock_mod.acquire_write_lock(lock, op="write"):  # refused if the flock were still held
        pass
    assert not lock.exists()


def test_release_marks_the_file_a_racer_still_has_open(tmp_path):
    """A process that opened the lock file before the release -- a racing acquirer about to
    flock it -- finds the file unlinked and marked released."""
    from cellstream import lock as lock_mod

    lock = tmp_path / "out.csad.lock"
    with lock_mod.acquire_write_lock(lock, op="write"):
        racer = os.open(lock, os.O_RDWR)
    try:
        assert os.fstat(racer).st_nlink == 0
        assert os.pread(racer, 64, 0) == lock_mod._RELEASED
        assert not lock_mod._locked_file_is_current(racer, lock)
    finally:
        os.close(racer)
    assert not lock.exists()


def test_the_marker_shows_a_release_the_link_count_does_not(tmp_path, monkeypatch):
    """NFS, faked. A client asked to unlink a file it has open renames it (.nfsXXXX) instead, so
    the released file keeps a link count of 1, and a stale lookup can still name it at the path:
    the link count and the path comparison both say 'current'. The marker its holder wrote after
    the unlink, read through the descriptor, says released -- and nothing else does."""
    from cellstream import lock as lock_mod

    lock = tmp_path / "out.csad.lock"
    lock.write_text("host=a pid=1 op=write started=2026-11-27T00:00:00Z")
    fd = os.open(lock, os.O_RDWR)
    try:
        lock.rename(tmp_path / ".nfs000000000000000100000001")  # the client's silly-rename
        renamed = os.fstat(fd)
        assert renamed.st_nlink == 1

        def stale_stat(path, *args, **kwargs):
            if os.fspath(path) == os.fspath(lock):
                return renamed  # the lookup still names the renamed file
            return os.stat(path, *args, **kwargs)

        monkeypatch.setattr(lock_mod, "os", _Fake(os, stat=stale_stat))
        assert lock_mod._locked_file_is_current(fd, lock)  # fooled, before the marker
        os.pwrite(fd, lock_mod._RELEASED, 0)  # what the holder's release writes
        os.ftruncate(fd, len(lock_mod._RELEASED))
        assert not lock_mod._locked_file_is_current(fd, lock)
    finally:
        os.close(fd)


@needs_proc
@pytest.mark.parametrize("failure", ["pwrite-EIO", "pwrite-short", "fsync-EIO", "pwrite-interrupt"])
def test_an_unmarked_release_keeps_the_dead_file_locked(tmp_path, monkeypatch, failure):
    """The holder unlinked its file but could not mark it released (a disk error, a short write,
    an interrupt). Unlocking would let an NFS racer take it -- link count 1 there, and a stale
    lookup can still name it -- so the holder keeps it locked until its process exits: a racer
    that opened it before the release is refused, and the next writer gets a new file.
    (codex, PR4-D1.)"""
    import contextlib
    import errno
    import fcntl

    from cellstream import lock as lock_mod

    lock = tmp_path / "out.csad.lock"

    def pwrite(fd, data, offset):
        if failure == "pwrite-short":
            return os.pwrite(fd, data[:3], offset)
        if failure == "pwrite-interrupt":
            raise KeyboardInterrupt("ctrl-c while marking")
        raise OSError(errno.EIO, "Input/output error")

    def fsync(fd):
        if os.fstat(fd).st_nlink == 0:  # the release's fsync of the marker, not the body's
            raise OSError(errno.EIO, "Input/output error")
        return os.fsync(fd)

    fakes = {"fsync": fsync} if failure == "fsync-EIO" else {"pwrite": pwrite}
    racer = None
    try:
        with contextlib.ExitStack() as stack:
            if failure == "pwrite-interrupt":
                stack.enter_context(pytest.raises(KeyboardInterrupt))
            with lock_mod.acquire_write_lock(lock, op="write"):
                racer = os.open(lock, os.O_RDWR)  # opened before the release
                monkeypatch.setattr(lock_mod, "os", _Fake(os, **fakes))
        monkeypatch.undo()
        assert not lock.exists()  # unlinked
        with pytest.raises(BlockingIOError):  # still locked: the racer cannot take it
            fcntl.flock(racer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert len(_fds_on(lock)) == 2  # the racer's and the kept one
        with lock_mod.acquire_write_lock(lock, op="next"):  # a new file at the path
            pass
    finally:
        monkeypatch.undo()
        for fd in _fds_on(lock):  # the kept descriptor would otherwise live as long as pytest
            os.close(fd)


def test_estale_from_the_descriptor_counts_as_released(tmp_path, monkeypatch):
    """NFS: once the server has deleted the released file, the descriptor a racer still holds
    answers ESTALE. That is a released file -- retry -- not a failed write."""
    import errno

    from cellstream import lock as lock_mod

    lock = tmp_path / "out.csad.lock"
    calls = []

    def stale_once(fd, *args, **kwargs):
        calls.append(fd)
        if len(calls) == 1:
            raise OSError(errno.ESTALE, "Stale file handle")
        return os.fstat(fd, *args, **kwargs)

    fake_time, sleeps = _fake_clock()
    monkeypatch.setattr(lock_mod, "os", _Fake(os, fstat=stale_once))
    monkeypatch.setattr(lock_mod, "time", fake_time)
    with lock_mod.acquire_write_lock(lock, op="write"):
        assert sleeps == [lock_mod._RETRY_PAUSE_MIN_S]  # one retry
        assert f"pid={os.getpid()}" in lock.read_text()
    assert not lock.exists()


def test_estale_from_flock_counts_as_released(tmp_path, monkeypatch):
    """NFS: the server can delete the released file between a racer's open and its flock, and
    the flock then fails with ESTALE. A released file -- retry -- not a failed write.
    (codex, PR4-D1.)"""
    import errno
    import fcntl

    from cellstream import lock as lock_mod

    lock = tmp_path / "out.csad.lock"
    calls = []

    def flock(fd, operation):
        calls.append(operation)
        if len(calls) == 1:
            raise OSError(errno.ESTALE, "Stale file handle")
        return fcntl.flock(fd, operation)

    fake_time, sleeps = _fake_clock()
    monkeypatch.setattr(lock_mod, "fcntl", _Fake(fcntl, flock=flock))
    monkeypatch.setattr(lock_mod, "time", fake_time)
    with lock_mod.acquire_write_lock(lock, op="write"):
        assert sleeps == [lock_mod._RETRY_PAUSE_MIN_S]  # one retry
    assert not lock.exists()


def test_estale_from_the_path_lookup_counts_as_released(tmp_path, monkeypatch):
    """NFS: the stat of the lock path can answer ESTALE when another host deleted the file the
    name pointed to. A released file -- retry -- not a failed write. (Gemini, #356.)"""
    import errno

    from cellstream import lock as lock_mod

    lock = tmp_path / "out.csad.lock"
    calls = []

    def stat(path, *args, **kwargs):
        if os.fspath(path) == os.fspath(lock):
            calls.append(path)
            if len(calls) == 1:
                raise OSError(errno.ESTALE, "Stale file handle")
        return os.stat(path, *args, **kwargs)

    fake_time, sleeps = _fake_clock()
    monkeypatch.setattr(lock_mod, "os", _Fake(os, stat=stat))
    monkeypatch.setattr(lock_mod, "time", fake_time)
    with lock_mod.acquire_write_lock(lock, op="write"):
        assert sleeps == [lock_mod._RETRY_PAUSE_MIN_S]  # one retry
    assert not lock.exists()


@needs_proc
def test_an_interrupted_unlock_still_closes_the_descriptor(tmp_path, monkeypatch):
    """An interrupt landing in the release's flock(LOCK_UN) must not skip the close: a leaked
    descriptor would keep the flock, had the unlock not happened, for the life of the process.
    (codex review: the close had lost the outer finally v0.11.0 gave it.)"""
    import fcntl

    from cellstream import lock as lock_mod

    lock = tmp_path / "out.csad.lock"

    def interrupted_unlock(fd, operation):
        if operation == fcntl.LOCK_UN:
            raise KeyboardInterrupt("ctrl-c during the unlock")
        return fcntl.flock(fd, operation)

    monkeypatch.setattr(lock_mod, "fcntl", _Fake(fcntl, flock=interrupted_unlock))
    with pytest.raises(KeyboardInterrupt):
        with lock_mod.acquire_write_lock(lock, op="write"):
            pass
    monkeypatch.undo()
    assert _fds_on(lock) == set()
    assert not lock.exists()  # unlinked before the unlock was attempted
    with lock_mod.acquire_write_lock(lock, op="write"):  # refused if the flock had leaked
        pass


def test_an_interrupt_at_the_owner_check_leaves_no_lock_held(tmp_path, monkeypatch):
    """acquire_write_lock notes which process takes the lock, since a fork()ed child must not
    release it (#354). The note is taken before the lock: an interrupt there finds nothing held,
    where one between the acquisition and the context's ``try`` left the lock held for good."""
    import sys

    from cellstream import lock as lock_mod

    lock = tmp_path / "out.csad.lock"

    def getpid():
        # Only acquire_write_lock's own call; the diagnostic body's runs as usual.
        if sys._getframe(1).f_code.co_name == "acquire_write_lock":
            raise KeyboardInterrupt("at the owner check")
        return os.getpid()

    monkeypatch.setattr(lock_mod, "os", _Fake(os, getpid=getpid))
    with pytest.raises(KeyboardInterrupt, match="at the owner check"):
        with lock_mod.acquire_write_lock(lock, op="write"):
            pass
    monkeypatch.undo()
    assert _fds_on(lock) == set()
    with lock_mod.acquire_write_lock(lock, op="write"):  # refused if the flock had leaked
        pass


def test_an_interrupt_at_the_release_s_owner_check_still_closes_the_descriptor(
    tmp_path, monkeypatch
):
    """The release asks which process it runs in, since a fork()ed child must not release the
    holder's lock (#354). An interrupt raised at that question must still close the descriptor:
    skipping both branches left the lock held until the process exited (Copilot)."""
    import sys

    from cellstream import lock as lock_mod

    lock = tmp_path / "out.csad.lock"
    calls = []

    def getpid():
        # acquire_write_lock's own calls: the owner noted before the lock, then the release's.
        if sys._getframe(1).f_code.co_name == "acquire_write_lock":
            calls.append(None)
            if len(calls) == 2:
                raise KeyboardInterrupt("at the release's owner check")
        return os.getpid()

    monkeypatch.setattr(lock_mod, "os", _Fake(os, getpid=getpid))
    with pytest.raises(KeyboardInterrupt, match="at the release's owner check"):
        with lock_mod.acquire_write_lock(lock, op="write"):
            pass
    monkeypatch.undo()
    assert _fds_on(lock) == set()
    with lock_mod.acquire_write_lock(lock, op="write"):  # refused if the flock had leaked
        pass


def test_concurrent_writers_fail_loud(tmp_path):
    from cellstream.errors import ArchiveLockedError
    from cellstream.lock import acquire_write_lock

    lock = tmp_path / ".cellstream.lock"
    started = mp.Event()
    release = mp.Event()
    p = mp.get_context("fork").Process(target=_hold_lock, args=(str(lock), started, release))
    p.start()
    try:
        assert started.wait(timeout=5)
        with pytest.raises(ArchiveLockedError) as exc:
            # op= is arbitrary diagnostic text; "update_obs" is a live one (the PACKED
            # mutators, packed/writer.py:309). It used to say "append", which named a v1
            # directory mutator deleted in #154 part A. Deliberately different from the
            # holder's "write" so the two assertions below cannot pass by accident.
            with acquire_write_lock(lock, op="update_obs"):
                pass
        # Diagnostic body from the holder shows up in the error message.
        assert f"pid={p.pid}" in str(exc.value)
        assert "op=write" in str(exc.value)
    finally:
        release.set()
        p.join(timeout=5)


# test_shared_lock_allows_multiple_holders and test_shared_lock_blocks_exclusive_lock stood
# here. They exercised acquire_write_lock's `shared=` (LOCK_SH) arm, which #154 removed: its
# only production caller was the v1->v2 converter, deleted in part A. Having no live caller is
# the whole justification -- the two tests passed, and the synchronization they asserted was
# genuinely correct (LOCK_SH blocked writers until every reader released).
#
# What was NOT multi-holder-safe, and is the reason not to restore the arm unchanged: the
# diagnostic body write is unconditional, so each holder truncates and rewrites the lock file.
# Harmless for LOCK_EX (one holder by definition); with N shared holders the file names only
# the last, and ArchiveLockedError reads that body to report who holds the lock. Measured, not
# inferred: two nested shared holders leave only the second's `op=` in the file. The converter
# was exposed to it too -- it took the shared lock on the v1 SOURCE, so two conversions from
# one source to different destinations would overlap.
