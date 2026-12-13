"""fcntl.flock-based exclusive write lock.

Held by the parent for the duration of a write operation. Workers do
NOT acquire the lock (the parent's lock covers them). On NFSv4 flock
is supported; on older NFS it may silently no-op — documented limitation.

The lock file body contains diagnostic info (host, pid, op, started)
which is read back into ArchiveLockedError when acquisition fails. Because the lock is
always EXCLUSIVE there is exactly one holder writing that body at a time — see the
``shared=`` note on ``acquire_write_lock`` for the multi-holder case that used to exist.

The lock file is a sidecar that its holder unlinks on release, so a finished write leaves
nothing beside its output (ArcInstitute/cellstream#2). Unlinking a file that other processes
may be about to ``flock`` is the classic unlink-vs-flock race: a process that opened the file
before the unlink still holds a descriptor to it, its ``flock`` succeeds because nobody else
can reach that file any more, and meanwhile a third process creates a new file at the path and
locks that one -- two holders. So:

* the holder unlinks the file while it still holds the ``flock``, then writes ``released``
  into it (``_RELEASED``), and only then unlocks;
* every acquirer, once its ``flock`` succeeds, checks that the file it locked is still the lock
  file (``_locked_file_is_current``), and otherwise closes it and retries with a fresh open.
  The check asks the descriptor first, because a path lookup can be stale on a network
  filesystem: on WekaFS, ``os.stat(path)`` and ``os.open(path)`` keep returning the unlinked
  file for about 1 s after another host unlinked it. ``os.fstat(fd).st_nlink == 0`` means the
  file was unlinked. Content reading ``released`` means its holder released it, which is what
  shows it on NFS, where a client asked to unlink a file it has open renames it to
  ``.nfsXXXX`` and so keeps its link count at 1 until the last close; the Linux NFS client
  flushes a file before an unlock and revalidates it after a lock, so the content read after
  ``flock`` is current. ``ESTALE`` from the descriptor means the server deleted the file. (No
  NFS was available to test this.) A retry reopens the path through the same lookup, so
  retries pause between attempts and go on for seconds, not for a fixed count
  (``_RETRY_BUDGET_S``).

Three races remain. They are documented here, not closed:

* Release unlinks the path only if it still names the holder's own file, so a lock file that
  was deleted by hand while its holder was alive, and then recreated by another writer, is not
  removed from under that writer. But the check and the unlink are separate calls, and the
  check looks the path up, which can be stale across hosts: a replacement that lands between
  the two, or that this host cannot see yet, is still removed.
* On NFS an unlinked file whose marker is missing can still be taken by a racer with a stale
  lookup when its lock drops: after an interrupt that lands between the unlink and the start of
  the marker's bookkeeping, and when a process that kept such a file locked exits -- the kernel
  drops the lock before the NFS client deletes the renamed file. A holder whose marker fails to
  be written or flushed keeps the file locked until it exits (``_release``), which narrows that
  window to the exit but does not close it.
* A writer that does not follow this protocol does not exclude one that does. cellstream
  0.11.0 and earlier never unlink the lock file and never check it after ``flock``, so an old
  writer that opened the file just before a new writer unlinked it locks the unlinked file and
  proceeds beside the next new writer. Every writer of an archive must run a version that
  follows this protocol.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import errno
import fcntl
import os
import socket
import time
from pathlib import Path

from cellstream.errors import ArchiveLockedError

# How long an acquire keeps retrying when the file it locked had already been released (see the
# module docstring), and the pause between attempts. On one host the first retry succeeds. Across
# hosts every attempt inside a stale-lookup window reopens the same unlinked file -- about 1 s on
# WekaFS, whose mounts set dentry_max_age_positive=1000 -- so the budget spans several such
# windows, and the pause starts at 1 ms and doubles up to 100 ms, so that a window costs a few
# dozen cheap attempts rather than a busy loop.
_RETRY_BUDGET_S = 5.0
_RETRY_PAUSE_MIN_S = 0.001
_RETRY_PAUSE_MAX_S = 0.1

# What a holder writes into the lock file after unlinking it, before it unlocks: a file that
# reads this was released, whatever its link count says (see the module docstring). A diagnostic
# body begins with "host=", so it never reads this.
_RELEASED = b"released\n"


def _locked_file_is_current(fd: int, lock_path: Path) -> bool:
    """True when the file open on ``fd`` is still the lock file at ``lock_path``.

    Asked of the descriptor first, whose answers do not come from a cache that can lag another
    host's unlink (on WekaFS a path lookup returns the unlinked file for about 1 s): the file is
    not current if ``st_nlink == 0`` (it was unlinked), if it reads ``_RELEASED`` (its holder
    released it -- on NFS the link count of such a file can still be 1), or if the descriptor is
    ``ESTALE`` (an NFS server already deleted it). Then the path must name the same file --
    ``st_dev`` and ``st_ino``, since inode numbers are unique per device only -- which catches a
    lock file that was replaced or renamed rather than unlinked. A missing path, or ``ESTALE``
    from its lookup, is False; any other error propagates.
    """
    try:
        held = os.fstat(fd)
        if held.st_nlink == 0 or os.pread(fd, len(_RELEASED), 0) == _RELEASED:
            return False
    except OSError as exc:
        if exc.errno == errno.ESTALE:
            return False
        raise
    try:
        named = os.stat(lock_path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        if exc.errno == errno.ESTALE:  # NFS: the name's file was deleted by another host
            return False
        raise
    return (held.st_dev, held.st_ino) == (named.st_dev, named.st_ino)


def _open_and_lock(lock_path: Path, *, op: str) -> int:
    """Open ``lock_path``, take the exclusive flock, check it, and write the diagnostic body.

    Returns the descriptor: locked, and checked by ``_locked_file_is_current`` to be the lock
    file rather than one that a previous holder had already released. Raises
    ``ArchiveLockedError`` at once when another process holds the lock (the lock never waits for
    a holder), and after ``_RETRY_BUDGET_S`` when every attempt locked an already-released file.
    Any other failure closes the descriptor, and with it the flock, before it propagates -- once
    our flock is held, through ``_release``, which keeps both in one case: a file it unlinked but
    could not mark released.
    """
    deadline = time.monotonic() + _RETRY_BUDGET_S
    pause = _RETRY_PAUSE_MIN_S
    attempts = 0
    while True:
        attempts += 1
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        locked = False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except BlockingIOError:
                holder = ""
                try:
                    holder = lock_path.read_text().strip()
                except (OSError, UnicodeDecodeError):
                    # A missing or garbled body is diagnostics, never a reason to fail otherwise.
                    pass
                raise ArchiveLockedError(
                    f"cannot acquire write lock on {lock_path}\n"
                    f"  currently held by {holder or '<unknown>'}\n"
                    f"  (the holding process may have crashed; if so, "
                    f"manually delete the lock file)"
                ) from None
            except OSError as exc:
                # NFS: the server deleted the file between our open() and our flock() -- a
                # released file, like one _locked_file_is_current rejects: retry.
                if exc.errno != errno.ESTALE:
                    raise
            if locked and _locked_file_is_current(fd, lock_path):
                # Written under the lock, into the file that is the lock: ArchiveLockedError
                # reads it back by path to name the holder.
                body = (
                    f"host={socket.gethostname()} pid={os.getpid()} "
                    f"op={op} started={_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
                )
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, body.encode())
                os.fsync(fd)
                return fd
        except BaseException:
            # Every failure after the open -- a held lock, a failed check or body write, an
            # interrupt -- closes the descriptor. A leaked one would keep the flock for the life of
            # the process and refuse every later writer, in this process or any other. Once our
            # flock is held, the release does it, so a lock file that is ours does not stay
            # behind either (it keeps an unlinked file it could not mark released; see
            # _release); a held lock is another writer's file, which only the close is for.
            if locked:
                _release(fd, lock_path)
            else:
                os.close(fd)
            raise
        # A previous holder released this file between our open() and our flock(): holding it
        # would exclude nobody. Closing it drops our flock; then reopen the path.
        os.close(fd)
        if time.monotonic() >= deadline:
            raise ArchiveLockedError(
                f"cannot acquire write lock on {lock_path}\n"
                f"  each of {attempts} attempts in {_RETRY_BUDGET_S:g} s locked a lock file that "
                f"its holder had already released and replaced\n"
                f"  (other writers are taking this lock in quick succession; retry later)"
            )
        time.sleep(pause)
        pause = min(2 * pause, _RETRY_PAUSE_MAX_S)


def _release(fd: int, lock_path: Path) -> None:
    """Unlink the lock file if it is still this holder's, then unlock and close.

    The unlink comes before the unlock, while the flock is still held, and after it the holder
    writes ``_RELEASED`` into the file: a process that opened this file and is about to lock it
    then finds, once its flock succeeds, a file with no link -- or, on NFS, one that reads
    released -- and retries (``_locked_file_is_current``). The marker is written only after the
    unlink succeeded, so a file still at the path never reads released.

    The path is unlinked only if it still names this holder's file. A lock file deleted by hand
    while its holder was alive -- which ArchiveLockedError's message suggests after a crash -- is
    recreated by the next writer, and removing THAT file would let a third writer in beside the
    second. The check and the unlink are two calls, and the check looks the path up, which can be
    stale across hosts, so a replacement in between, or one this host does not see yet, is still
    removed. That race is documented, not closed.

    A failed check or unlink (a read-only directory, say) leaves the file behind and is not an
    error: whatever the lock guarded has already succeeded or failed on its own; the unlock and
    the close follow as usual.

    One case does not unlock: the file was unlinked, but writing or flushing the marker failed
    (a disk error, a short write, an interrupt). Unlocked, that file could be taken by a racer on
    NFS, where its link count still reads 1 and a stale lookup can still name it at the path.
    So the holder keeps it -- flock and descriptor -- until its process exits: while it lives a
    racer is refused rather than let in, and nothing is left at the path, so the next writer
    creates a new file. The exit itself drops the lock before the NFS client deletes the renamed
    file, and an interrupt in the few bytecodes between the unlink and the start of that
    bookkeeping unlocks at once; both windows are documented in the module docstring, not
    closed.
    """
    unmarked = False  # unlinked, and not yet marked released
    try:
        with contextlib.suppress(OSError):
            if _locked_file_is_current(fd, lock_path):
                os.unlink(lock_path)
                unmarked = True
                if os.pwrite(fd, _RELEASED, 0) == len(_RELEASED):
                    with contextlib.suppress(OSError):  # the prefix is what is read
                        os.ftruncate(fd, len(_RELEASED))
                    os.fsync(fd)
                    unmarked = False
    finally:
        if not unmarked:
            try:
                # Explicit, not left to the close: a descriptor inherited by a fork()ed child
                # keeps the flock of the shared open file description until every copy is closed.
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)  # even if an interrupt lands in the unlock


@contextlib.contextmanager
def acquire_write_lock(lock_path: str | Path, *, op: str, unsafe_no_lock: bool = False):
    """Acquire an EXCLUSIVE fcntl.flock on ``lock_path`` for the context's duration.

    Parameters
    ----------
    lock_path
        File path to use as the lock target. Created if missing, and **unlinked on release**,
        so an operation leaves no ``*.lock`` sidecar beside its output
        (ArcInstitute/cellstream#2) -- if the path still names this holder's file; see the
        module docstring for the protocol and the races it leaves open. If the directory is
        read-only the unlink fails and the file stays, which is not an error. A process killed
        while holding the lock leaves the file behind too; the next writer reuses it. Only the
        process that took the lock releases it: a fork()ed child that leaves the context -- by
        closing or collecting an inherited holder -- closes its own copy of the descriptor and
        nothing else, since the flock belongs to the open file description it shares with the
        holder (#354).
    op
        Short string written into the diagnostic body for debugging contention. Live
        values: ``'write'`` (every writer), ``'update_obs'`` / ``'update_var'`` /
        ``'update_header'`` (the packed metadata mutators, ``packed/writer.py``),
        ``'open_exclusive'`` (a ``CellStore`` opened with ``exclusive=True``, which holds the
        lock until it is closed and makes its edits under it), and ``'recover'`` (packed footer
        recovery, ``packed/reader.py``). Any string is accepted — it is diagnostics, not a mode.
    unsafe_no_lock
        Escape hatch: skip locking entirely. Documented for emergencies on
        filesystems where flock isn't honored. Default False.

    Always ``LOCK_EX``. A ``shared=True`` (``LOCK_SH``) arm existed for the v1->v2
    converter, which took a shared lock on the v1 *source* while holding an exclusive one on
    the v2 destination — blocking writers on the source during conversion without blocking
    concurrent readers. #154 removed the converter (part A) and then the parameter (part B).
    **Removal is justified by there being no live caller**, nothing more.

    The synchronization itself was correct: ``LOCK_SH`` did block writers until every reader
    released. What was not multi-holder-safe is the *contention diagnostic*: the diagnostic body
    is written **unconditionally**, so each holder truncates and rewrites the file. Harmless with
    one exclusive holder; with N shared holders the body names only the last, and
    ``ArchiveLockedError`` reports whatever it says — a writer blocked by several readers
    would be told about one of them, possibly one that has already gone. (The converter was
    exposed to this: two concurrent conversions from the SAME source to different destinations
    would both hold that source's shared lock.) So a future shared lock is welcome, but it
    should make the body multi-holder-aware rather than restore this as-is.
    """
    lock_path = Path(lock_path)
    if unsafe_no_lock:
        yield
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # Taken before the lock, not after: nothing may run between the acquisition and the `try`,
    # where an interrupt would leave the lock held with no release to come (codex).
    owner = os.getpid()
    fd = _open_and_lock(lock_path, op=op)
    try:
        yield
    finally:
        try:
            mine = os.getpid() == owner
        except BaseException:
            # An interrupt raised at the lookup itself (Copilot): this process's descriptor must
            # still go, or the lock stays held. Closing it without the release is right either
            # way: in the holder it drops the lock (unless a fork()ed child still has a copy), and
            # the lock file stays behind as a killed holder's does, which the next writer reuses;
            # in a fork()ed child it leaves the holder's lock alone.
            os.close(fd)
            raise
        if mine:
            _release(fd, lock_path)
        else:
            # A fork()ed child is leaving the context -- closing an inherited CellStore opened
            # with exclusive=True, say, or collecting it. The flock belongs to the open file
            # description, which the child shares with the holder, so the release would delete
            # the holder's lock file and unlock it under the holder, which still believes it holds
            # it. The child closes only its own copy of the descriptor (#354).
            os.close(fd)
