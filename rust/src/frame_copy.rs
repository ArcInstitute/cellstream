//! Copy encoded cell frames from payload sources into an output file in storage order.
//!
//! Several threads read each batch; writer and hasher threads take the batches in order. Same
//! bytes and error messages as the Python twin `cellstream.cell.writer._copy_frames_python`.

use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, ErrorKind};
use std::mem::ManuallyDrop;
use std::os::unix::fs::FileExt;
use std::os::unix::io::FromRawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Mutex, PoisonError};
use std::thread;

/// Batch buffers in circulation: one being read, one written, one hashed, one spare.
const N_BUFS: usize = 4;

fn overflow() -> PyErr {
    PyValueError::new_err("copy_frames: in_offsets overflow")
}

fn to_u64(v: i64) -> PyResult<u64> {
    u64::try_from(v).map_err(|_| overflow())
}

/// An OS error as `OSError(errno, strerror)`, so that Python picks the subclass and sets `errno`
/// as for the Python engine's errors.
fn os_err(e: io::Error) -> PyErr {
    match e.raw_os_error() {
        Some(code) => {
            let msg = e.to_string();
            let strerror = msg
                .strip_suffix(&format!(" (os error {code})"))
                .unwrap_or(&msg);
            PyOSError::new_err((code, strerror.to_owned()))
        }
        None => e.into(),
    }
}

/// Output and source files, shared read-only by the planner, readers and writer. Fds are
/// borrowed from Python and never closed (`ManuallyDrop`).
struct Io<'a> {
    out: ManuallyDrop<File>,
    srcs: Vec<ManuallyDrop<File>>,
    paths: &'a [String],
    bases: Vec<u64>,
    lens: Vec<u64>,
}

/// Run cursor over `perm`, owned by the planner.
struct Cursor<'a> {
    cum: Vec<u64>,
    in_offsets: &'a [i64],
    perm: &'a [i64],
    n: usize,
    r: usize,
    run_src: usize,
    run_pos: u64,
    run_left: u64,
    piece_bytes: usize,
    batch_runs: usize,
}

/// `len` bytes of source `src` from `pos` (relative to the source region).
struct Piece {
    src: usize,
    pos: u64,
    len: usize,
}

struct Batch {
    buf: Vec<u8>,
    filled: usize,
    out_pos: u64,
}

impl Cursor<'_> {
    /// (start, length) of input frame `perm[k]`.
    fn frame(&self, k: usize) -> PyResult<(u64, u64)> {
        let p = *self.perm.get(k).ok_or_else(overflow)?;
        let oob = || {
            PyValueError::new_err(format!(
                "copy_frames: perm entry {p} out of range for {} frames",
                self.n
            ))
        };
        let i = usize::try_from(p).map_err(|_| oob())?;
        if i >= self.n {
            return Err(oob());
        }
        let a = *self.in_offsets.get(i).ok_or_else(oob)?;
        let b = *self.in_offsets.get(i + 1).ok_or_else(oob)?;
        let len = to_u64(b.checked_sub(a).ok_or_else(overflow)?)?;
        Ok((to_u64(a)?, len))
    }

    /// Start the next run: the next non-empty frame, extended by every following frame that
    /// continues it in the same source. Returns false when `perm` is exhausted.
    fn next_run(&mut self) -> PyResult<bool> {
        while self.r < self.perm.len() {
            let (start, len) = self.frame(self.r)?;
            self.r += 1;
            if len == 0 {
                continue;
            }
            let src = self
                .cum
                .partition_point(|&c| c <= start)
                .checked_sub(1)
                .ok_or_else(overflow)?;
            let src_start = *self.cum.get(src).ok_or_else(overflow)?;
            let src_end = *self.cum.get(src + 1).ok_or_else(overflow)?;
            let mut end = start.checked_add(len).ok_or_else(overflow)?;
            while end < src_end && self.r < self.perm.len() {
                let (s2, l2) = self.frame(self.r)?;
                if l2 != 0 && s2 != end {
                    break;
                }
                end = end.checked_add(l2).ok_or_else(overflow)?;
                self.r += 1;
            }
            self.run_src = src;
            self.run_pos = start.checked_sub(src_start).ok_or_else(overflow)?;
            self.run_left = end - start;
            return Ok(true);
        }
        Ok(false)
    }

    /// Plan the next batch of at most `cap` bytes and `batch_runs` new runs: its pieces, back to
    /// back in output order, and the bytes they fill. A run cut at the batch end resumes in the
    /// next batch. The flag is true once every frame is planned.
    fn plan(&mut self, cap: usize) -> PyResult<(Vec<Piece>, usize, bool)> {
        let mut pieces = Vec::new();
        let mut filled = 0usize;
        let mut runs = 0usize;
        loop {
            if self.run_left == 0 {
                if runs >= self.batch_runs {
                    return Ok((pieces, filled, false));
                }
                if !self.next_run()? {
                    return Ok((pieces, filled, true));
                }
                runs += 1;
            }
            if filled == cap {
                return Ok((pieces, filled, false));
            }
            let left = usize::try_from(self.run_left).unwrap_or(usize::MAX);
            let len = (cap - filled).min(self.piece_bytes).min(left);
            pieces.push(Piece {
                src: self.run_src,
                pos: self.run_pos,
                len,
            });
            filled += len;
            self.run_pos += len as u64;
            self.run_left -= len as u64;
        }
    }
}

/// Fill `dst` from piece `p`; a read past the end of the file is the short-read error.
fn read_piece(io: &Io, p: &Piece, dst: &mut [u8]) -> PyResult<()> {
    let mut got = 0usize;
    while got < dst.len() {
        let rel = p.pos.checked_add(got as u64).ok_or_else(overflow)?;
        let at = io.bases[p.src].checked_add(rel).ok_or_else(overflow)?;
        match io.srcs[p.src].read_at(&mut dst[got..], at) {
            Ok(0) => {
                return Err(PyValueError::new_err(format!(
                    "copy_frames: payload source {} ({}) ends {} bytes into its region, short of \
                     its {}-byte length",
                    p.src, io.paths[p.src], rel, io.lens[p.src]
                )))
            }
            Ok(k) => got += k,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(os_err(e)),
        }
    }
    Ok(())
}

/// Read `pieces` into consecutive slots of `buf` with up to `read_threads` threads, the calling
/// thread included. Returns the error of the lowest failing piece: pieces are claimed in index
/// order and a claimed piece always finishes, so every lower piece has completed.
fn read_pieces(
    io: &Io,
    pieces: &[Piece],
    buf: &mut [u8],
    read_threads: usize,
    abort: &AtomicBool,
) -> PyResult<()> {
    let mut slots = Vec::with_capacity(pieces.len());
    let mut rest = buf;
    for p in pieces {
        let (dst, tail) = rest.split_at_mut(p.len);
        slots.push((p, dst));
        rest = tail;
    }
    let queue = Mutex::new(slots.into_iter().enumerate());
    let first_err: Mutex<Option<(usize, PyErr)>> = Mutex::new(None);
    let stop = AtomicBool::new(false);
    let work = || loop {
        if stop.load(Ordering::Relaxed) || abort.load(Ordering::Relaxed) {
            return;
        }
        let claimed = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
        let Some((i, (p, dst))) = claimed else {
            return;
        };
        if let Err(e) = read_piece(io, p, dst) {
            let mut slot = first_err.lock().unwrap_or_else(PoisonError::into_inner);
            let lower = match slot.as_ref() {
                None => true,
                Some((j, _)) => i < *j,
            };
            if lower {
                *slot = Some((i, e));
            }
            stop.store(true, Ordering::Relaxed);
        }
    };
    let n_readers = read_threads.max(1).min(pieces.len());
    thread::scope(|s| {
        for _ in 0..n_readers.saturating_sub(1) {
            // A failed spawn is not an error: the readers already started do the work.
            let spawned = thread::Builder::new()
                .name("copy-read".into())
                .spawn_scoped(s, work);
            if spawned.is_err() {
                break;
            }
        }
        work();
    });
    let first_err = first_err
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    first_err.map_or(Ok(()), |(_, e)| Err(e))
}

fn write_all_at(out: &File, buf: &[u8], mut pos: u64) -> io::Result<()> {
    let mut off = 0;
    while off < buf.len() {
        match out.write_at(&buf[off..], pos) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    "copy_frames: write returned 0 bytes",
                ))
            }
            Ok(w) => {
                off += w;
                pos += w as u64;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Write the frames of the sources (fd regions whose concatenation is the input-order payload) to
/// `out_fd` from `out_offset` on, in `perm` order; return (bytes written, sha256 hex or None).
/// Each batch (<= `batch_bytes`, <= `batch_runs` new runs) is read by `read_threads` threads in
/// pieces <= `piece_bytes`. The GIL is released for the whole copy; signals are checked per batch.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn copy_frames(
    py: Python<'_>,
    out_fd: i32,
    out_offset: u64,
    src_fds: Vec<i32>,
    src_paths: Vec<String>,
    src_bases: PyReadonlyArray1<i64>,
    src_lens: PyReadonlyArray1<i64>,
    in_offsets: PyReadonlyArray1<i64>,
    perm: PyReadonlyArray1<i64>,
    compute_sha256: bool,
    piece_bytes: usize,
    batch_bytes: u64,
    batch_runs: usize,
    read_threads: usize,
) -> PyResult<(u64, Option<String>)> {
    let contiguous =
        |name: &str| PyValueError::new_err(format!("copy_frames: {name} must be contiguous"));
    let src_bases = src_bases.as_slice().map_err(|_| contiguous("src_bases"))?;
    let src_lens = src_lens.as_slice().map_err(|_| contiguous("src_lens"))?;
    let in_offsets = in_offsets
        .as_slice()
        .map_err(|_| contiguous("in_offsets"))?;
    let perm = perm.as_slice().map_err(|_| contiguous("perm"))?;
    let n_src = src_fds.len();
    if src_paths.len() != n_src || src_bases.len() != n_src || src_lens.len() != n_src {
        return Err(PyValueError::new_err(
            "copy_frames: src_fds, src_paths, src_bases and src_lens differ in length",
        ));
    }
    let bases = src_bases
        .iter()
        .map(|&b| to_u64(b))
        .collect::<PyResult<Vec<_>>>()?;
    let lens = src_lens
        .iter()
        .map(|&l| to_u64(l))
        .collect::<PyResult<Vec<_>>>()?;
    let mut cum = Vec::with_capacity(n_src + 1);
    cum.push(0u64);
    for &l in &lens {
        let last = *cum.last().ok_or_else(overflow)?;
        cum.push(last.checked_add(l).ok_or_else(overflow)?);
    }
    let total = *cum.last().ok_or_else(overflow)?;
    let cap = usize::try_from(batch_bytes.min(total))
        .unwrap_or(usize::MAX)
        .max(1);
    let n = in_offsets.len().checked_sub(1).ok_or_else(overflow)?;
    // SAFETY: the fds are open for the whole call (the caller holds the Python file objects) and
    // ManuallyDrop keeps these File values from closing them.
    let out = ManuallyDrop::new(unsafe { File::from_raw_fd(out_fd) });
    let srcs = src_fds
        .iter()
        .map(|&fd| ManuallyDrop::new(unsafe { File::from_raw_fd(fd) }))
        .collect();
    let io = Io {
        out,
        srcs,
        paths: &src_paths,
        bases,
        lens,
    };
    let mut cur = Cursor {
        cum,
        in_offsets,
        perm,
        n,
        r: 0,
        run_src: 0,
        run_pos: 0,
        run_left: 0,
        piece_bytes: piece_bytes.max(1),
        batch_runs: batch_runs.max(1),
    };
    let read_threads = read_threads.max(1);
    let abort = AtomicBool::new(false);
    py.allow_threads(|| {
        thread::scope(|s| {
            let (io, abort) = (&io, &abort);
            let (free_tx, free_rx) = sync_channel::<Batch>(N_BUFS);
            for _ in 0..N_BUFS {
                let batch = Batch {
                    buf: vec![0u8; cap],
                    filled: 0,
                    out_pos: 0,
                };
                free_tx
                    .send(batch)
                    .expect("the free channel holds N_BUFS batches");
            }
            // The last stage (the hasher, or the writer when hashing is off) returns buffers.
            let (next_tx, hasher) = if compute_sha256 {
                let (hash_tx, hash_rx) = sync_channel::<Batch>(N_BUFS);
                let h = thread::Builder::new()
                    .name("copy-hash".into())
                    .spawn_scoped(s, move || {
                        let mut h = Sha256::new();
                        for b in hash_rx {
                            if !abort.load(Ordering::Relaxed) {
                                h.update(&b.buf[..b.filled]);
                            }
                            let _ = free_tx.send(b);
                        }
                        h
                    })
                    .map_err(os_err)?;
                (hash_tx, Some(h))
            } else {
                (free_tx, None)
            };
            let (work_tx, work_rx) = sync_channel::<Batch>(N_BUFS);
            let writer = thread::Builder::new()
                .name("copy-write".into())
                .spawn_scoped(s, move || -> io::Result<u64> {
                    let mut written = 0u64;
                    for b in work_rx {
                        if abort.load(Ordering::Relaxed) {
                            break;
                        }
                        if let Err(e) = write_all_at(&io.out, &b.buf[..b.filled], b.out_pos) {
                            abort.store(true, Ordering::Relaxed);
                            return Err(e);
                        }
                        written += b.filled as u64;
                        if next_tx.send(b).is_err() {
                            break;
                        }
                    }
                    Ok(written)
                })
                .map_err(os_err)?;

            let mut out_pos = out_offset;
            let mut finished = false;
            let mut interrupt = None;
            let mut copy_err = None;
            loop {
                if abort.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut batch) = free_rx.recv() else {
                    break;
                };
                if abort.load(Ordering::Relaxed) {
                    break;
                }
                let planned = cur.plan(cap).and_then(|(pieces, filled, done)| {
                    if !pieces.is_empty() {
                        read_pieces(io, &pieces, &mut batch.buf[..filled], read_threads, abort)?;
                    }
                    Ok((filled, done))
                });
                let (filled, done) = match planned {
                    Ok(v) => v,
                    Err(e) => {
                        // No abort: the writer still writes the batches queued before this one,
                        // so an error on earlier output bytes wins.
                        copy_err = Some(e);
                        break;
                    }
                };
                batch.filled = filled;
                batch.out_pos = out_pos;
                out_pos = match out_pos.checked_add(filled as u64) {
                    Some(v) => v,
                    None => {
                        copy_err = Some(overflow());
                        break;
                    }
                };
                if work_tx.send(batch).is_err() {
                    break;
                }
                if let Err(e) = Python::with_gil(|py| py.check_signals()) {
                    abort.store(true, Ordering::Relaxed);
                    interrupt = Some(e);
                    break;
                }
                if done {
                    finished = true;
                    break;
                }
            }
            drop(work_tx);
            let written = writer
                .join()
                .unwrap_or_else(|p| std::panic::resume_unwind(p));
            let digest = hasher.map(|h| {
                let h = h.join().unwrap_or_else(|p| std::panic::resume_unwind(p));
                format!("{:x}", h.finalize())
            });
            if let Some(e) = interrupt {
                return Err(e);
            }
            let written = written.map_err(os_err)?;
            if let Some(e) = copy_err {
                return Err(e);
            }
            if !finished {
                return Err(PyRuntimeError::new_err(
                    "copy_frames: pipeline stopped early",
                ));
            }
            Ok((written, digest))
        })
    })
}
