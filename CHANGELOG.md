# Changelog

All notable changes to **cellstream** are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.13.2] — 2026-12-28

**Writing a cell archive no longer takes extra minutes when a large obs has text columns.** With
`header="no_obs"`, the default, every cell write, every concat and every edit that replaces obs
gains. The files are the same as before, so no archive needs to be rewritten.

### Changed

- **A `header="no_obs"` header no longer takes minutes to write for a large obs with text
  columns.** To accept and refuse the same obs as a full header, every cell write
  (`write_cell_archive`, `write_sharded(layout="cell")`, `CellArchiveWriter`), every
  `concat_cell_archives` and every edit that replaces obs (`update_obs`, `update_header(obs=...)`)
  had anndata write the whole obs to a temporary file, and anndata sorts the distinct values of
  each text column in natural order. A constant of the same dtype now stands in for each numeric,
  boolean or text column whose values cannot make anndata refuse it. For 1,000,000 rows of a real
  obs (34 columns, 13 of them text) writing the header takes 3.5 s instead of 66 with anndata
  0.12.19 and 2.4 s instead of 64 with 0.13.4, and adds 0.2 to 0.3 GB of peak memory instead of
  5.3 to 5.8. A text column with all values distinct is still written as it is, about 3 s per
  million rows. So is one of pandas' `string` dtype with anndata before 0.12.8. The obs accepted,
  the errors raised and the content of `header.h5ad` are unchanged, and so is `header="full"`.

## [0.13.1] — 2026-12-19

**Cell archives store `header.h5ad` gzip-compressed, which makes each archive 0.5 to 1.1 MB
smaller for a 36,601-gene table.** cellstream 0.12.0 and 0.13.0 read and edit the archives this
release writes (see Changed).

### Changed

- **Cell archives store `header.h5ad` gzip-compressed.** `write_cell_archive`,
  `CellArchiveWriter`, `concat_cell_archives`, `write_sharded(layout="cell")` and the metadata
  edits (`update_obs`, `update_var`, `update_header`) write every dataset of the header that can
  take a filter (neither a scalar nor a null dataset) with HDF5's gzip filter, in both header
  modes (docs/format.md section 7). The gene table in `var` is written into every file whatever
  its number of cells: for 36,601 genes the header goes from 1.79 to 1.27 MB with gene IDs alone,
  and from 3.56 to 2.47 MB with symbols and feature types. HDF5 keeps the gene names themselves in
  a heap that no filter covers; gzip shrinks their references and the numeric arrays. A
  `header="full"` header of 600,000 cells goes from 37.8 to 22.6 MB. Writing the header takes 5 to
  25 ms longer at 300 cells and 0.1 to 0.15 s longer at 600,000; reading it takes 2 to 4 ms longer
  at 300 cells. HDF5 decodes gzip without a plugin, so cellstream 0.12.0 and 0.13.0 read these
  archives, and edit them; their edits write the header back without this compression, and the
  next edit by this release compresses it again. The filter is gzip without shuffle because
  anndata passes a shuffle option on to a string scalar in `uns`, and h5py refuses any filter on a
  scalar. A header that cannot be written compressed is written uncompressed, as before: anndata
  passes even gzip on to a zero-dimensional structured array in `uns`, and an h5py built without
  zlib has no gzip (a `header="no_obs"` header still needs gzip for its placeholder index, as in
  0.13.0). The shard layout's header is unchanged. The reverse-compatibility test,
  `tests/cell/test_golden_reverse_compat.py`, gains a pair of archives with a gzip-compressed
  header, written by this release.

## [0.13.0] — 2026-12-18

**New cell archives leave the obs copy out of `header.h5ad`, and the per-cell format is no longer
experimental.** cellstream 0.12.0 reads the archives this release writes, and `header="full"`
writes the previous header (see Added and Changed). Every release from 0.13.0 on reads the
per-cell format's `schema_version` 5 and 6. **Upgrade every writer of an archive together:** a
metadata edit by an older release re-inflates the reduced header and accepts its placeholder
names as cell labels; docs/format.md section 11 has the details.

### Added

- **`header="no_obs"` / `"full"` on the four cell writers, and the `header` manifest key.**
  `write_cell_archive`, `CellArchiveWriter`, `concat_cell_archives`, and
  `write_sharded(layout="cell")` record the output mode; an absent key means `"full"`.
  `write_sharded`'s `header=None` selects the layout's default; the shard layout keeps its full
  header and accepts only `None` or `"full"`. Metadata edits preserve the mode. Full-mode edits
  keep both obs copies and their either-copy checks; no-obs edits check labels against
  `obs.parquet`, stored cell names when present, or anndata's string form, check `group_by`
  against parquet, and rebuild the reduced header. Unknown modes refuse an edit before any
  write. The key is additive, with no schema bump: cellstream 0.12.0 reads both modes. Older
  editors re-inflate a reduced header and accept placeholder strings as labels; upgrade every
  writer of an archive together. A later mode-aware edit normalizes the header again.

### Changed

- **`layout="cell"` is no longer experimental.** `write_sharded(layout="cell")` no longer emits
  the `UserWarning` "layout='cell' is an experimental flat per-cell format …". The per-cell format
  now carries a compatibility promise (docs/format.md section 11): every cellstream release from
  0.13.0 on reads `schema_version` 5 (pfordelta) and 6 (zstd), and an incompatible change to the
  layout takes a new `schema_version` while later releases keep reading 5 and 6. A
  reverse-compatibility test, `tests/cell/test_golden_reverse_compat.py`, reads committed archives
  of both versions that 0.9.1, 0.12.0 and 0.13.0 wrote, the last with `header="no_obs"`.
- **New cell archives omit the obs copy from `header.h5ad` by default.** With
  `header="no_obs"`, the header keeps `n_obs` rows, no obs columns, and a compressed integer
  placeholder index (real cell names when `obsm` holds a DataFrame); obs and cell names remain
  in `obs.parquet`, which every reader already uses. On a STARsolo raw matrix with a median
  one value per row, the previous header accounted for about 57% of each row's archive bytes.
  Pass `header="full"` to keep the previous header.

### Fixed

- **NumPy `timedelta64` durations are no longer read as row ids** (ArcInstitute/cellstream#5,
  Ziyan Zhuang). NumPy counts `timedelta64` as an integer type, so
  `CellStore.gather_rows(np.timedelta64(1, "ns"))` returned row 1, an array of 1 ns and 2 ns
  returned rows 1 and 2, and so did a shard archive's `archive[...].to_anndata()`. Both reads now
  raise `TypeError` for a `timedelta64` scalar, 0-D array or non-empty 1-D array, as they do for
  float selectors of those shapes; an empty 1-D array still selects no rows.

## [0.12.0] — 2026-12-12

**Upgrade every writer of an archive together.** Two changes in this release protect an archive
only when every process that writes or edits it runs 0.12.0 or later: the write lock now deletes
its lock file on release (see Fixed), and `CellStore`'s metadata edits check an edit token stored
in the archive (see Added). cellstream 0.11.0 and earlier neither delete the lock file nor check
it, so an old writer and a new one can hold the lock at the same time; and they carry
`manifest.json` over byte-for-byte when they edit, so their edits keep the token, and a newer
store that read the archive before such an edit does not see it. The rule is for writers: 0.11.0
still reads the archives this release writes.

### Added

- **A metadata edit no longer silently undoes another handle's edit: the edit token and
  `ArchiveChangedError`**. Every cell writer -- `write_cell_archive` (and
  `write_sharded(layout="cell")`), `CellArchiveWriter` and `concat_cell_archives` -- stores a
  random `edit_token` in `manifest.json`, and every metadata edit replaces it. A `CellStore` holds
  the token it read when it opened, then the one its own last edit wrote, and its `update_obs`,
  `update_var` and `update_header` compare it with the archive's, under the edit's lock and before
  writing anything. If another handle edited the archive since the store read it, or the archive
  was written again at the same path, the edit raises the new `cellstream.ArchiveChangedError`,
  and nothing is written, the store included: reopen the archive and redo the edit. Before, the
  last edit won: store A read `var`, store B added a `var` column, and A's
  `update_header(update_all=True)`, an edit of `uns`, wrote A's copy of `var` back over B's column
  without an error. An archive written before the token existed has none, which compares like any
  token, so the first edit writes one. `update_obs_packed`, `update_var_packed` and
  `update_header_packed` take the token as `expected_token=` and return the new one; without it
  they compare nothing, as before. A shard-layout archive's edits keep no token and are
  unchanged. docs/format.md section 6.7 specifies the key. Edits through one store run one at a
  time: an edit started from another thread while one runs fails at once with
  `ArchiveLockedError`, since the two would share the store's token. Reads are not synchronized
  with edits, though: do not read through a store while another thread edits through it, or the
  store can cache a field as it was before the edit, and a later `update_header(update_all=True)`
  would write that copy back. Not yet closed: on a network filesystem whose path lookups can keep
  returning a file for a while after another host replaced it -- about 1 s on WekaFS -- an edit
  made in that time after another host wrote the archive again can read the replaced archive,
  pass the check, and rewrite the new one. **Upgrade every writer of an archive together:**
  cellstream 0.11.0 and earlier carry `manifest.json` over byte-for-byte when they edit, so their
  edits keep the token, and a newer store cannot see them -- the same rule as for the lock file
  below, which changes in the same release.
- **`cellstream.open(path, exclusive=True)`** takes the archive's write lock at open, before
  reading anything, and the store holds it until `close()`. Every other writer then fails at once
  with `ArchiveLockedError` -- another exclusive store, an edit through another store, a write to
  the same path, a `CellArchiveWriter` -- and so does the open itself if another writer holds the
  lock; readers are not blocked. The store's own edits run under the lock it holds, and refuse
  `unsafe_no_lock=True` with `ValueError`; once it is closed it edits no more. `close()` releases
  the lock even when the payload mmap cannot be closed (`BufferError`, while a view of it is
  alive), so a lingering view does not keep other writers out. A `fork()`ed child cannot edit
  through a store it inherited, and closing or dropping that copy does not release the parent's
  lock: only the process that takes a write lock releases it, for every lock holder.
- **`CellStore` is a context manager**: `with cellstream.open(path) as store:` closes the store at
  the end of the block, and releases an exclusive store's lock. If the block raises and `close()`
  then fails with `BufferError`, the block's own error is the one raised.
- **`CellStore.obs_names` / `var_names`, and `AnnDataView.obs_names`** (Tiffany Chu) -- anndata's
  names for `obs.index` and `var.index`. `obs_names` reads obs.parquet's index alone -- through the
  reader
  `obs` uses, without loading `obs` or reading any of its columns -- so it is `store.obs.index`
  exactly, dtype and name included. (On pyarrow before 26 an index kept only as pandas metadata,
  which no cellstream writer stores, is read with the columns; read alone it came back empty
  there.) These are obs.parquet's labels, as read back from it: a `CellArchiveWriter` archive
  finalized from a default integer index returns an `int64` index, while `cellstream.read_h5ad`
  names the same cells `'0'`, `'1'`, ... `var_names` loads `var`, as `store.var` does.
- **`member_sha256` on `concat_cell_archives` and `CellArchiveWriter.finalize`** (Joseph Min).
  With `member_sha256=True` both return `{member name: sha256 hex}` for every member of the packed
  file, in footer order, computed from the bytes as they are written (`manifest.json` as stored,
  with its `created_at`). The default, False, returns None and adds no hashing. For an in-place
  `CellArchiveWriter` whose `finalize` copies no frames, the payload digest comes from the
  flushes when `payload_checksum=True`; with `member_sha256=True` and `payload_checksum=False`,
  `finalize` reads the payload once to hash it. Pass `payload_checksum=True` to avoid that read.
- **`CellStore.update_header(...)` / `update_header_packed`** (Tiffany Chu) -- replace any of
  `obs`, `var`, `uns`, `obsm`, `varm`, `obsp` and `varp` in place, through the tail-only rewrite
  `update_obs` /
  `update_var` use: `X` is not touched, and an edit that leaves `obs` alone carries `obs.parquet`
  over byte-for-byte. A given field replaces its slot whole; one not given is kept as stored.
  `obs` / `var` keep their index and `group_by` rules, and AnnData's alignment check refuses a
  misshapen `obsm` / `varm` / `obsp` / `varp` before anything is written. **`obsm` / `obsp` rows
  must be in the store's row order** -- on a grouped archive that is group order, not the order of
  the AnnData that was written -- since a plain array carries no labels: one in the wrong order is
  stored on the wrong cells without an error. A DataFrame is checked by its labels -- its index,
  and an `obsp` / `varp` frame's columns, which AnnData drops unchecked -- and one labelled by
  `store.obs.index` is accepted where `header.h5ad` names the cells differently.
  `update_all=True` writes back the fields the store has loaded (read through `store.obs`,
  `store.uns`, ...), which is how edits made in place to those objects are kept. A field never
  read is kept as stored -- so an archive written by 0.11.0 or earlier does not lose
  `header.h5ad`'s non-string categoricals to `obs.parquet`'s plain values when only `uns` changed
  -- but a loaded field is written back whether or not it was edited. If another handle edited
  the archive since the store read it, the edit raises `ArchiveChangedError` instead (the edit
  token, above). With nothing to write, the archive is not touched. The lock file and the
  multi-matrix refusal name `update_header`.
- **`AnnDataView.X` reports `shape`, `ndim`, `dtype`, `nnz`, `size` and `getnnz()`** (Tiffany
  Chu), as a `csr_matrix` does, from the store's metadata and without decoding a row. `dtype` is the
  numpy
  dtype `X[rows]` returns -- float64 for a float64 archive, float32 otherwise -- not the on-disk
  width. `getnnz` takes scipy's axes, negative ones included; per column (`axis=0`) it raises
  `NotImplementedError`, since a cell's column indices exist only inside its encoded frame and
  counting them would decode the whole matrix.

### Changed

- **The Rust cell encoder writes the payload once** (Joseph Min). `encode_cells` and
  `encode_cells_block` no longer stage one `<payload>.partN` file per worker and re-read them into
  the payload. Worker
  threads encode chunks of rows in memory, and the calling thread appends the chunks to the
  payload in row order, so each encoded byte is written once and never re-read. The output is
  unchanged: payload bytes, offsets, `frame_lens`, `max_value` and the payload checksum match the
  previous encoder at every thread count. Extra memory is bounded by `2 * n_threads` chunks of
  about 512 Ki stored values each (one wider row may exceed that), independent of the row count
  and the block size. A rejected encode now truncates the payload back to its length before the
  call (create mode leaves it empty) and leaves no scratch files. On a 2.4 GiB pfordelta payload
  on a shared filesystem with 16 threads, the encode of the blocks took 4.5 to 6.1 s instead of
  44 to 46 s, and the encoder no longer reads any byte back.
- **`concat_cell_archives` and `CellArchiveWriter.finalize` write the packed file in one pass**
  (Joseph Min). `concat_cell_archives` copies frames in storage order straight from the parts into
  the packed
  temp file beside the output: each part's payload byte is read once and written once, with no
  staging copy of the payload and no `x_payload` temp file; its `tmp_dir` now holds only the
  metadata members (`header.h5ad`, `obs.parquet`, `groups.json`, `manifest.json`), never payload
  data. A killed `concat_cell_archives` therefore leaves its temp file
  `<out>.<pid>.<uuid4 hex>.tmp`, holding up to the whole payload, beside the output; before, the
  payload sat in a staging directory in `tmp_dir` until the final pack copied it beside the
  output. When `CellArchiveWriter.finalize` copies frames (see the next entry), it copies them
  into the packed temp file once, in storage order, instead of first writing a reordered
  `x_payload` file. `payload_sha256` is computed during the copy instead of by re-reading the
  payload. The one-pass copy changes no byte of the archive apart from `manifest.json`'s
  `created_at` and `edit_token`, which are generated afresh for each write. The copy runs in a
  Rust kernel, with a pure-Python twin under `CELLSTREAM_DISABLE_RUST=1`. The Rust kernel
  reads with 32 threads and computes sha256 on its own thread. `concat_cell_archives` wall times
  on node-local SSD RAID0 (8 parts, 53 GiB, 12.8 M cells, page cache evicted, median of 2 runs):
  labels random per cell 82 s, before 221 s; labels sorted inside each part 75 s, before 195 s.
  `member_sha256=True` adds 3-5% (medians). On a shared NFS 4.1 filesystem, same parts, labels
  random per cell (median of 2 runs): 1510.6 s, before 8102.8 s. The thread count was tuned on
  node-local SSDs and used unchanged on NFS; WekaFS was not measured.
- **`CellArchiveWriter` writes the payload in place in the packed file** (Joseph Min). With
  `tmp_dir=None` (the default) or `tmp_dir` set to the output's own directory, the constructor
  creates the packed temp
  file `<out>.<pid>.<uuid4 hex>.tmp` beside the output and `add_block` appends the encoded frames to
  it; `tmp_dir` then holds only the metadata members `finalize` writes. When the storage order is
  the input order (no `group_by`, or rows that already follow the grouping), `finalize` encodes
  the rows still buffered, like any flush, and copies none of the frames already written; it reads
  the whole payload back only to hash it (`member_sha256=True` without `payload_checksum`, above).
  It then appends `x_offsets`, `x_indptr`, the metadata members, the footer and the trailer,
  fsyncs, and renames the file onto the output. A reordering `finalize` copies the frames once
  into a fresh temp file and removes the first one, so it needs two payload-sized files beside the
  output at its peak. The temp file has no trailer until `finalize`, so no reader opens it as an
  archive. A writer that crashes, is killed, or is dropped without `finalize` or `abort` leaves it
  beside the output with every frame written so far, together with its `cellstream_cellw_*`
  metadata directory, which stays empty until `finalize` writes into it; before, the frames sat
  in a staging directory in `tmp_dir` until `finalize`. A writer that cannot remove the temp file
  names it in a warning. Any other `tmp_dir` keeps the previous behavior: frames are staged there
  and `finalize` copies them once. That keeps large scratch, and the leftovers of a writer that
  dies before `finalize`, out of the output directory, at the cost of the copy; a writer that dies
  during `finalize` leaves its packed temp file beside the output in either mode. In place,
  `payload_checksum=True` makes each flush read back and hash the frames it appended, and a
  reordering `finalize` hashes them again during its copy. Writing in place changes no byte of the
  archive apart from `manifest.json`'s `created_at` and `edit_token`, which are generated afresh
  for each write. Measured on a 10 GiB float32/zstd write with no `group_by`, Rust
  engine, on node-local disk (median of 3): `finalize` went from 13.5 s, 10.1 GiB read and 10.2 GiB
  written to 1.2 s, 0.07 GiB read and 0.14 GiB written (offsets, indptr and metadata members); the
  whole write went from 43.6 s to 31.3 s and from 30.2 GiB to 20.2 GiB written. With
  `payload_checksum=True` (one run), `finalize` went from 20.1 s to 1.3 s and the whole write from
  51.3 s to 42.2 s.

### Fixed

- **`update_obs` compares the new index exactly, and each stored copy of `obs` keeps its own cell
  names** (Tiffany Chu). The check that a new `obs` keeps the stored rows in order compared the
  indexes with
  pandas' `Index.equals`, which takes an `int64` index beside a `float64` one as `float64`. A
  float index whose values equal a push archive's integer ids therefore passed and was written as
  given, renaming every cell -- `'0'` became `'0.0'` in `header.h5ad`, and obs.parquet's index
  became `float64` -- and from `2**53`, where `float64` cannot hold every integer, a swap of two
  rows whose ids round to one float passed too, storing their `obs` on each other's `X` rows. The
  indexes are now compared label by label, exactly. (A `MultiIndex` is still compared as
  `Index.equals` compares it, but no cellstream writer can store a `MultiIndex` obs, since anndata
  cannot write one.) An accepted `obs` is stored under the archive's own names, in each copy --
  `header.h5ad` keeps its names and obs.parquet its index -- whichever of the two the new index
  matched. Relabelling both copies with the matched one wrote one copy's names into the other: an
  `obs` carrying only `header.h5ad`'s string names, such as `cellstream.read_h5ad(p).obs` on a push
  archive, rewrote that archive's `int64` obs.parquet index as strings. An archive whose two copies
  hold different numbers of cells is refused before the edit writes any new metadata. This is
  `update_obs_packed`, and so `CellStore.update_obs`, `update_header(obs=...)` and
  `ShardedArchive.update_obs`.
- **A write no longer leaves its lock file behind** (ArcInstitute/cellstream#2, reported by
  @sullivanj91; fixed by @goktugozkanmd in ArcInstitute/cellstream#4). Every write, metadata edit
  and footer recovery left its `flock` sidecar -- `<archive>.lock`, or `.cellstream.lock` inside a
  directory archive -- so an output directory gathered one per write, each to be removed before the
  directory was published. The holder now deletes the sidecar when it releases the lock, while still
  holding the `flock` and only if the path still names its own file, and every acquirer checks, once
  its `flock` succeeds, that the file it locked still has a link and is still the file at the path,
  retrying otherwise. The link count is asked of the descriptor because across hosts of a network
  filesystem a path lookup can return a deleted file for about 1 s (WekaFS), long enough for a path
  check alone to let two writers hold the lock: 7 times in about 6,300 acquisitions, 4 writers on
  each of two hosts. Retries pause, 1 ms doubling to 100 ms, for up to 5 s. After deleting the
  sidecar the holder also writes `released` into it, and an acquirer that reads that through its
  descriptor retries too, as it does on `ESTALE`: an NFS client renames a file it has open instead
  of deleting it (`.nfsXXXX`), so there the link count does not show the release; a holder that
  cannot write the marker keeps the deleted file locked until it exits. docs/format.md section 2.4
  specifies the protocol. A process that is killed still leaves its sidecar, which the next writer
  reuses. **Upgrade every writer of an archive together:** cellstream 0.11.0 and earlier neither
  delete the sidecar nor check it, so an old writer that opened it just before a new writer deleted
  it locks the deleted file and writes beside the next new writer -- 12 times in about 204,000
  acquisitions with 4 old and 4 new writers on one host, never with all old or all new. With all
  new: none in about 65,200 acquisitions over five runs, 4 writers on each of two hosts. Not tested
  on NFS.
- **A staging directory that cannot be removed is named in a warning, and no longer replaces
  the write's outcome** (ArcInstitute/cellstream#2, reported by @sullivanj91; fixed by
  @goktugozkanmd in ArcInstitute/cellstream#4). `write_cell_archive` staged in a
  `TemporaryDirectory`, whose cleanup raises when the removal fails -- on NFS, while a file in
  it is still open -- so a write that had published its archive raised `OSError`, and a write
  that failed lost its own exception to the cleanup's. `CellArchiveWriter` and
  `concat_cell_archives` dropped a failed removal silently. All three now warn, naming the
  leftover directory, saying whether the archive was written, and pointing at the user's line
  (through `write_sharded` too). A killed process still leaves its staging directory; by default
  that is in the output directory, and `tmp_dir=` stages elsewhere.
- **`obs.parquet` keeps integer, float and boolean categoricals**. pyarrow keeps a pandas
  Categorical through parquet when its categories are strings or bytes, not otherwise, so such a
  column read back -- through `CellStore.obs`, `ShardedArchive.obs` and everything built on them
  -- as `int64`, `float64` (an integer column holding a missing value: `1` became `1.0`, and
  `2**53 + 1` became `2**53`) or `object`, disagreeing with `header.h5ad` and `groups.json`. On
  pandas 2 as well as 3 that made `concat_cell_archives`, which reads each part's obs from
  obs.parquet, regroup integer groups as `'0.0'` / `'1.0'` and store `float64` in both copies, and
  made `update_obs(store.obs)` refuse an archive whose integer categories collide as `float64`.
  `write_obs_parquet` now records each such column's categories in the parquet footer, under
  `cellstream.categoricals` (docs/format.md section 7), and every reader rebuilds the categorical
  exactly; a malformed or inconsistent record raises `IncompatibleSchemaError`. The record is
  capped at 16 MiB, since pyarrow will not read a footer string past 100 MB: a column that would
  pass the cap is left out with a warning and reads back as plain values. An obs without such a
  column is written byte-for-byte as before. Archives written earlier carry no record and read as
  they always have. `concat_cell_archives` now also unions such a column's categories when the
  parts' differ -- as parts subset from one AnnData usually do, since anndata drops unused
  categories -- so it stays a categorical. pandas would make plain values of it: `float64` for
  integers with a missing value, regrouped as `'0.0'`; and, beside a part holding only missing
  values, booleans where every missing value became `True`. Ordered categories that differ,
  categories of different dtypes, and a part holding the column otherwise still concatenate as
  plain values, as before.
- **A categorical `group_by` column is labelled alike on pandas 2 and 3**. Group labels came from
  `.astype(str)`, which pandas 3 computes for a Categorical through `np.asarray`: an integer
  categorical holding a missing value named its groups `'0.0'` / `'1.0'` where pandas 2 names them
  `'0'` / `'1'`, and two integer categories that collide as `float64` (`2**53` and `2**53 + 1`)
  were written as ONE group. A categorical is now labelled by its categories, each stringified
  once -- what pandas 2's `.astype(str)` already does -- so no pandas-2 label changes and pandas 3
  writes the same ones. **Compatibility:** an archive written on pandas 3 by an earlier version
  keeps its `'0.0'`-style labels, and `read_group` takes those labels there.

## [0.11.0] — 2026-10-22

### Added

- **`CellStore.update_obs(new_obs)` / `CellStore.update_var(new_var)`** -- edit a cell archive's
  `obs` / `var` in place, the counterparts of `ShardedArchive.update_obs` / `update_var`. Only the
  metadata tail is rewritten; `X` is never decoded or re-encoded. The store then re-reads its
  footer and drops its cached frames, so it -- and an `AnnDataView` over it -- shows the edit at
  once, and its payload mapping stays valid because nothing below `shard_region_end` moves. After
  a failed edit the store also attempts the re-read, best effort; when it succeeds, an edit
  interrupted mid-rewrite is rolled back from its backup. Any other handle opened before an edit
  must be reopened. `new_obs` must keep the stored index and, on a
  grouped archive, the `group_by` column's labels (see Fixed).
- **`repr()` for `CellStore` and `AnnDataView`** -- anndata's backed layout:
  `CellStore with n_obs × n_vars = N × M backed at '<path>'`, then one indented line per non-empty
  slot (`obs`, `var`, `uns`, `obsm`, `varm`, `obsp`, `varp`) with quoted names, and a closing
  line such as `X: uint16 on disk, reads as float32`, because the stored value width can differ
  from what `.X[rows]` returns. The names come from member metadata alone -- the parquet footer for obs,
  HDF5 group listings for header.h5ad (new `PackedArchive.obs_columns()` / `header_keys()`) --
  never from reading obs.parquet or materialising the header AnnData: on a 6.8 M-cell archive those
  two reads cost 29 s and 12.5 GiB, and a notebook runs the repr on every implicit display; the
  metadata path takes ~100 ms there and leaves the store's caches untouched. A slot already cached
  on the store is listed from the cache, so a key added through `store.uns[...]` shows up as it
  would on an AnnData. `AnnDataView` prints the same lines under its own name.

### Fixed

- **`update_obs_packed` / `update_var_packed` work on `layout="cell"` archives.** Both raised
  `NotImplementedError` on every cell archive: the tail rewrite carried only the shard layout's
  data members across, and a cell archive keeps its matrix in `x_payload`, `x_offsets` and
  `x_indptr` -- which lie below `shard_region_end`, where the rewrite truncates, so their bytes
  were never at risk. The rewrite now keeps every member stored wholly below that boundary with
  its footer entry unchanged, and refuses by the same position rule anything the truncation would
  delete, plus a member below the boundary under one of the four re-emitted metadata names, which
  would otherwise appear twice in the footer. Editing a cell archive's `var` or `obs` no longer
  takes a full decode and re-encode; `docs/format.md` section 2.4 now specifies the edit.
  `update_obs` also compares the new index with obs.parquet's, not only with the header's string
  `obs_names`: an archive the push writer finalized from a default integer index stores it as
  `int64` in obs.parquet, and the obs a reader returned for it was refused as a reordering. Both
  comparisons are exact.
- **`update_obs` refuses an edit that would leave a grouped archive's groups stale.** The edit
  carries `groups.json` over unchanged, yet accepted a new `obs` whose `group_by` column was
  relabelled or dropped, so `read_group()` / `group_spans()` kept serving the stored groups for
  rows `obs` now labelled otherwise, or not at all -- on the shard layout all along, and on
  `layout="cell"` once the fix above made its edits work. `update_obs_packed`,
  `ShardedArchive.update_obs` and `CellStore.update_obs` now refuse such an `obs` before the tail
  is rewritten. Labels are compared as the writer names groups -- every missing flavour is one
  label -- so a dtype change that keeps every label is still accepted; a missing value is kept
  apart from the literal `"nan"`, which archives from older writers can name differently. The new
  column passes if it matches either stored copy of `obs` -- on pandas 2 the header's and
  obs.parquet's can name one group `1` and `1.0` -- obs.parquet's only while it groups the rows
  exactly as the header's does, since a lossy read-back can merge two groups. Relabelling or
  regrouping needs a re-write.
- **`update_var` no longer changes `obs`**, on either layout. The tail rewrite rebuilt
  obs.parquet from the header's copy of obs, and anndata stores repeated strings in an h5ad as
  categoricals, so a plain string column of `obs` came back as `category` from an edit that never
  touched it. An `update_var` now carries obs.parquet over byte-for-byte.

## [0.10.0] — 2026-09-04

### Added

- **`AnnDataView` now satisfies the backed row-read contract it was written for** -- the narrow
  one a training dataloader uses (`.X[rows]`, `obs`/`var`, evict by `file.close()`), not the whole
  of backed AnnData. The view returned by `CellStore.to_anndata(backed=True)` is documented as a
  drop-in for that path, but four things such a consumer reaches for were absent and a fifth
  **raised**: `.X[slice]` went straight to `gather_rows`, which has no slice case and rejects one
  with `TypeError`. Added: **slice indexing** on `.X` (bounds clipped, a zero step rejected, a
  negative step preserved as descending row ids), **`var_names`**, **`isbacked`**, a **`file`**
  handle whose `close()` calls the store's `close()` -- best effort: a `BufferError` from an
  in-flight gather that still holds an exported view of the mmap, or an `OSError` for a file that
  is already closed or already gone, is suppressed so an eviction path cannot take the consumer
  down, and the store may then still be open -- and **`n_threads`**, plumbed through
  `CellStore.to_anndata(backed=True, n_threads=1)` so a view's gathers can use the threaded Rust
  decode path. Every addition is additive and defaulted: at `n_threads=1` the view calls
  `gather_rows(rows)` exactly as before, so a duck-typed store written against the old
  one-argument signature keeps working. Selectors other than slices are **delegated** to
  `gather_rows` rather than re-derived, so `view.X[k]` and `store.gather_rows(k)` agree on 0-D
  integer arrays, boolean masks and error types. Not added: `obs_names` (`.obs.index` serves it)
  and two-axis `.X` indexing.

### Changed

- **`bitshuffle` is no longer a dependency; it is the optional `bitshuffle` extra.** Only the
  legacy bitshuffle codec -- SHX2 shards written before v0.3.0, or a codec name that selects it
  (`"bitshuffle"`, `"zstd-1-u16u16-bitshuffle"`, the two `blosc-zstd-1-u16u16*` presets) -- ever
  used the package, and it was reached through a module-scope import that every `cellstream.*`
  import path crosses, including the per-cell layout, which does not use it. The import is now
  lazy, inside that codec's encode and decode, and a missing package raises an `ImportError` there
  naming `pip install "cellstream[bitshuffle]"` -- the same shape as the `cell` extra's
  `pyfastpfor`. **Action for legacy-codec users:** install the extra. A default install now fails
  on the first non-empty legacy-codec stream it reads or writes, with that message, instead of
  importing bitshuffle up front (an empty stream is a bare zstd frame and never needed the
  package). Byte-filter and zstd-only shards, and everything under `layout="cell"`, are
  unaffected. Importing `cellstream`, `cellstream.cell`, the v2 reader and the v2 writer leaves
  `bitshuffle` out of `sys.modules` -- the test suite checks that in a fresh interpreter, and the
  wheel build's test command asserts it for `import cellstream`. The `test` and `dev` extras pull
  `bitshuffle` in through a self-reference, so the legacy-codec tests keep running everywhere.
- **cp313 wheels.** `bitshuffle` publishes no cp313 wheel and was the single dependency keeping a
  cp313 build from offering the all-wheel install the release policy requires; with it out of the
  default set, a cp313 wheel ships alongside cp311 and cp312. On the supported target -- Linux
  x86_64, manylinux_2_28 -- a 3.13 install of this release is therefore all wheels, like 3.11 and
  3.12; 0.9.2 built two sdists there. Other platforms build from the sdist as before.

## [0.9.2] — 2026-08-24

### Fixed

- **A path `stat()` is no longer used to decide how many bytes are on disk.** On a filesystem that
  caches file attributes -- a distributed filesystem such as WekaFS, or NFS -- `stat(path)` can
  report a stale-SHORT `st_size` immediately after an append through a different fd, while `fstat`
  on an open fd, `lseek(SEEK_END)` and the bytes themselves are all already correct. No data is
  lost; only the cached attribute lags, and it settles within a fraction of a second.

  Eight call sites sized a file that way. Seven now measure through an fd rather than the path, and
  the eighth derives its number from the write it just performed. Three of them -- the storage-order
  step in Rust, the archive-open trailer check and the tail backup -- size and read through ONE
  handle, so for those the path cannot be swapped in between; the rest close the fd again. What the
  change buys everywhere is a size that is not a stale cached attribute, which is the whole bug. It
  is not a claim about a concurrent writer on the same inode.

  - the per-cell writer's storage-order step, both on its identity fast-path and in
    `reorder_frames` on both engines. This is where the `reorder_frames: in_offsets[-1] != staging
    file size` failures described under 0.9.1 came from: the staging file was intact and complete,
    and the guard was reading a stale size for it.
  - the push writer's rollback point after a rejected block. A stale-short value truncated away
    bytes belonging to blocks written EARLIER, so one rejected block could destroy a long, healthy
    push write rather than only itself.
  - the packed writer's member length, which went into the archive footer while the copy loop wrote
    the whole file regardless. A stale-short value recorded a member SHORTER than the bytes present
    -- an archive that reported a successful write and was wrong on disk. Both the per-cell and the
    sharded layout go through this packer.
  - the in-place tail-edit backup, where a stale-short size backed up a truncated tail, and the
    archive-open trailer check, where it made a perfectly good, freshly written archive look
    invalid.

  The guards themselves are unchanged: a genuinely wrong offset table still fails loudly. All seven
  Python sites have regression tests that inject the divergence directly -- `os.stat` short,
  `os.fstat` truthful -- so they run anywhere, including on the local disks CI uses, where the real
  staleness never occurs. The Rust site cannot be injected from Python; it is covered by its
  existing corrupt-input tests plus verification against a real distributed filesystem.

- **Dataclasses holding an array, a sparse matrix or a DataFrame compare correctly again on
  CPython 3.13.** 3.13 changed what `@dataclass` generates for `__eq__`. Earlier versions built the
  two field tuples and compared them; 3.13 emits a whole-object `self is other` fast path, an exact
  class check, and then a pairwise `and` chain over the fields. Two properties of tuple comparison
  went with the tuple. `PyObject_RichCompareBool`, which it calls per element, tries IDENTITY FIRST
  -- so a field holding the *same* object on both sides never reached that object's `__eq__` at all
  -- and its answer is always a bool. An `and` chain does neither: it truth-tests every non-final
  result, and it hands back a result OBJECT unchanged as soon as one is falsey, or at the end.

  For a field whose `__eq__` returns an array rather than a bool, that is the difference between
  working and not. Measured with a stock dataclass carrying an array in the next-to-last compared
  field and one in the last, on **numpy alone**, so that no other dependency is involved:

  | construction | 3.11.13 / 3.12.11 | 3.13.4 |
  |---|---|---|
  | next-to-last field is the SAME array object on both sides | `True` | raises `ValueError: The truth value of an array with more than one element is ambiguous` |
  | next-to-last field: distinct, UNEQUAL one-element arrays | `False`, a bool | `array([False])` |
  | LAST field: distinct, EQUAL one-element arrays | `True`, a bool | `array([ True])` |

  3.11 and 3.12 behave identically and 3.13 does not, which is what makes this interpreter codegen
  rather than a dependency. 3.12.11 and 3.13.4 ran the *identical* resolved stack -- numpy 2.5.2,
  scipy 1.18.0, anndata 0.13.2, pandas 3.0.5 -- so nothing but the interpreter differs between
  those two. 3.11.13 cannot run that stack at all (scipy 1.18.0 and anndata 0.13.2 both require
  3.12 or newer), which is exactly why the rows above use numpy and nothing else.

  Five dataclasses in this package hold such a field: `MatrixSpec`, `ShardCSRDLPack`, `ShardPlan`,
  `MmapBundle` and the writer's internal `_GroupedMeta`. All five now carry an explicit field-tuple
  `__eq__` that reproduces the pre-3.13 semantics on every supported interpreter -- identity-first
  per field, always a bool, `NotImplemented` for a foreign class.

  **What this does not change:** comparing two objects whose array-valued fields are DISTINCT
  objects still compares them elementwise, and still raises whenever that elementwise result has
  no unambiguous truth value -- which a multi-element array has not, and a one-element array has,
  as the second row shows. That was true before 3.13 and remains true; it is not a bug and not
  what this fixes. What was lost and is restored is the shortcut for a field that is the *same*
  object on both sides -- the case that actually arises here, since each `decompose_anndata` call
  hands its primary spec the AnnData's own `X` and `var` rather than copies, so corresponding
  specs from two calls share both.

  Present in 0.9.0 and 0.9.1, and unrelated to the write path -- it is the "failure in an unrelated
  subsystem" that the 0.9.1 entry below reports without identifying. Note that `spec == spec` on
  the *identical* object was never affected, thanks to 3.13's whole-object fast path; the failure
  needs two distinct instances.

- **Two error messages no longer point at a repository you cannot reach.** Opening a legacy
  v1/directory archive, and passing `format="v1"` to `write_sharded`, both answered with a
  `pip install` of a git URL for this project's pre-rename repository at tag v0.4.0. That
  instruction could not work for anyone reading it: the repository is not public, and v0.4.0 was
  never uploaded to PyPI either. Both messages now say what is true instead -- no installable
  release can read such an archive, so re-encode from the original source data with the current
  writer -- and `PackedOnlyError`'s docstring no longer promises an install command it does not
  carry. The tooling that assembles this project's public tree gained a check that refuses to
  write it if a non-public repository URL reappears in a file that would ship, including one a
  Python source file assembles from adjacent string literals so that no single line contains it.

### Changed

- **The published wheels are built with a pinned Rust toolchain.** The release workflow used to
  install whatever `stable` was on the day the tag was pushed, from a remote installer script with
  no checksum -- two moving inputs in the toolchain-install path, in a workflow where every action
  is pinned to a SHA and the build container is a pinned image. It now names an exact compiler
  (`rust-toolchain.toml`
  at the repo root, currently 1.98.0) and fetches a versioned `rustup-init` verified by SHA-256, so
  the compiler is a declared input of the binary you download rather than a moving one.

  **Installing from the sdist is deliberately NOT pinned.** `rust-toolchain.toml` is excluded from
  the source archive, so `pip install cellstream` on a platform with no wheel keeps using whatever
  Rust toolchain your machine already has, exactly as before. (Building from a git checkout does
  see the pin, since the file is in the repository -- if you build through `rustup`; a system
  `cargo` ignores the file.) This pin is about the wheels we publish.

  It pins the compiler, not the whole build: the Rust crate graph is still resolved at build time,
  so this is a declared toolchain rather than a bit-for-bit reproducible build.
- **The CPython 3.13 exclusion is lifted; `requires-python` is `>=3.11` again.** 0.9.1's cap rested
  on the intermittent write failures above being a 3.13 defect. They were not. Over 1500 writes per
  arm, **3.11 failed 20 times, 3.12 8 and 3.13 12, and a local disk zero times on every version**
  -- 3.11 was the worst arm, and the filesystem rather than the interpreter is what predicts a
  failure. Two clean 3.11/3.12 runs at roughly one failure per thousand tests were luck, not a
  control.

  3.13 has no `bitshuffle` wheel, so installing there builds that sdist; that is a build cost, not
  a failure. **CI now runs 3.11, 3.12 and 3.13** and the classifiers claim all three; the published
  **wheels** stay cp311/cp312, which is a distribution fact rather than a support one.

  **The yanks on 0.9.0 and the 0.0.1 placeholder stay**, for a better reason than the one they were
  applied for: every *functional* release before this fix carries the stale-`stat()` bug on a
  distributed filesystem, whatever the Python version. (0.0.1 is a name placeholder with no
  working code, so it stays yanked for being unusable rather than for the bug.)

## [0.9.1] — 2026-08-19

### Fixed

- **`requires-python` now excludes CPython 3.13** (`>=3.11,<3.13`). 0.9.0 declared `>=3.11`, so
  pip installed it on 3.13 -- where both this package and `bitshuffle` build from source,
  `import cellstream` succeeds, and `cellstream runtime` reports
  `rust=yes | extension present and enabled`. The test suite then fails **non-deterministically**:
  three runs on 3.13 each failed a different one or two tests, every one of which passes in
  isolation. Two shared a signature in the per-cell write path --
  `ValueError: reorder_frames: in_offsets[-1]=… != staging file size …`, the staged file's size
  disagreeing with the offsets the encoder had accumulated -- and a third run failed in an
  unrelated subsystem, so it is not confined to that path. **The root cause is not diagnosed.**

  One failure seen in that third run has been *excluded* from this evidence rather than counted:
  `tests/test_out_of_shm.py` asserts on machine-global `/dev/shm` state, and it fails from
  contention with any other process on the same machine. It failed identically on **3.12**, and
  passes in isolation on both, so it is environmental and says nothing about 3.13.

  The resolved dependency *versions* do not explain it, which was checked rather than assumed:
  CPython **3.12** with the *identical* resolved stack (pandas 3.0.5, anndata 0.13.2, numpy 2.5.2,
  scipy 1.18.0) runs the per-cell suite clean, and so does 3.11 both from the published wheel and
  from a source build of this package's sdist. One difference is **not** controlled: 3.12 installed
  `bitshuffle` from a wheel, while 3.13 has none and had to build its sdist -- and a build that
  succeeds does not by itself establish runtime correctness. So the supportable statement is
  narrower than "it is 3.13": the failures have been observed only in the 3.13 environments
  tested, and the resolved dependency versions do not account for them.

  A package that installs, imports, and reports a working native extension before intermittently
  failing a write is the wrong thing to leave installable. Nothing changes for 3.11 or 3.12, and
  support can return once the failures are understood -- this is a deliberate stop, not a claim
  that 3.13 is unsupportable.

  **What this bound does and does not do.** Compatibility metadata is per release, so it applies to
  0.9.1 alone. On its own that only makes 3.13 skip 0.9.1 and backtrack to whatever older release
  still accepts 3.13: 0.9.0 (`>=3.11`), and behind that the 0.0.1 name placeholder (`>=3.10`),
  which contains no working code. **Both have therefore been yanked**, so a 3.13 resolver now has
  nothing to fall back to and an unpinned `pip install cellstream` there fails outright, which is
  the intended behaviour. A yank is a soft signal rather than a deletion: an *exact* pin such as
  `pip install cellstream==0.9.0` still installs, and is unsupported.

### Changed

- The *Known limitations* note on CPython 3.13 claimed it was blocked "on a dependency ... rather
  than on anything in this package". **That claim was incorrect when written**, not merely
  outdated, and has been corrected in place.

## [0.9.0] — 2026-08-19

**First public release.** cellstream has a substantial development history in a private
repository, where it was previously named `shardad`; that history is not reproduced here, which
is why this changelog starts partway up rather than at 0.1.0. The version number continues the
internal series (0.8.x), so nothing published under this name goes backwards. A `cellstream 0.0.1`
placeholder was uploaded to PyPI in July 2026 to reserve the name and contains no working code —
0.9.0 is the first real release.

### Added

- **`layout="cell"` — the per-cell store.** An `AnnData` count matrix stored as one flat file of
  independently addressable per-cell frames behind an `int64` offset index, so reading an
  arbitrary set of rows decodes only those rows. `cellstream.open(path)` returns a `CellStore`
  with `gather_rows`, `read_group`, `read_reference`, `group_spans` and lazy
  `to_anndata(backed=True)`; `cellstream.read_h5ad(path)` materializes the whole object and also
  accepts a plain `.h5ad`. `.csad` is the file-name convention; the reader identifies an archive
  from its container magic and manifest, not its extension.
- **Condition grouping as a storage order.** `group_by` (plus an optional `reference`) sorts cells
  before writing and records each group's `[start, stop)` row range, so a grouped read is a
  contiguous frame range with no per-cell lookup and no cost for ungrouped archives.
  `sort_within_group` / `sort_order` set a secondary ordering.
- **Two codecs, chosen by the data.** Integer counts use pfordelta (FastPFor over the delta-coded
  gene indices, then over the values, with no zstd stage); genuine floats use zstd behind a
  byte-plane filter. Each archive names its codec and schema version in `manifest.json`,
  archive-wide — there is deliberately no per-frame marker — and a reader that does not recognize
  either one raises instead of guessing. pfordelta archives are `schema_version` 5, zstd archives 6.
- **A native Rust core** for both encode and decode, vendoring FastPFor, decoding across worker
  threads straight into the output buffer. The pure-Python fallback is byte-identical, and the
  suite runs under both engines.
- **Streaming and incremental writes.** A backed `.h5ad` source is consumed in row blocks, so peak
  memory is `O(block)` rather than `O(nnz)`. `CellArchiveWriter` is an append-only push writer;
  `concat_cell_archives` joins archives N-way by byte-copy, without re-encoding a single frame.
- **Annotation round-trip** for `obs`, `var`, `uns`, `obsm`, `varm`, `obsp` and `varp`. `.layers`
  and `.raw` are **not** stored by the per-cell layout — the writer warns and drops them.
- **Integrity controls.** `require_unique_indices=True` (default) rejects a duplicate
  `(cell, gene)` entry instead of writing a frame that decodes to something else; opt-in
  `payload_checksum=True` plus `store.verify_payload()` re-reads and verifies every frame.
  Narrowing casts raise `LossyCastError` unless `allow_lossy=True`.
- **[`docs/format.md`](docs/format.md) — the on-disk format specification**, container and
  per-cell layout byte for byte: the head block, 4 KB-aligned members, the JSON footer and its
  CRC-32, the trailer, the offset index, both codec framings, the manifest field by field, and a
  compatibility policy. Enough to write an independent reader.
- **A conformance gate for that document.** `tests/cell/test_format_spec_conformance.py`
  implements a reader from the specification text alone — importing none of the library's
  container or codec helpers — and checks it against the real one across every supported
  codec/dtype combination: both codecs × {narrow ints, wide ints, float32, float64} × {grouped,
  ungrouped}, minus the combinations the writer cannot produce (pfordelta stores integers only),
  with negative controls. A change to the library that departs from the documented layout turns
  that test red. It is a drift detector rather than a proof: the independent reader is written
  *from* the prose, not generated from it.
- **`cellstream` console script**: `cellstream runtime` prints one line describing the Rust
  runtime, `cellstream info` prints a packed file's member table.
- **Linux x86_64 wheels for CPython 3.11 and 3.12** (`manylinux_2_28`, so glibc ≥ 2.28; the
  vendored FastPFor also needs SSE4.1, which the wheel tag cannot express — check
  `grep sse4_1 /proc/cpuinfo` rather than assuming, since AMD's K10 line has SSE4a instead),
  carrying the prebuilt
  Rust extension, plus an sdist. Every dependency of a wheel install resolves to a wheel —
  enforced in CI with `PIP_ONLY_BINARY=:all:`, not just intended. See *Known limitations* for what
  the sdist does and does not make possible.

### Known limitations

> ⚠️ **This list describes 0.9.0 and is left as the record of what that release shipped.** Some of
> its entries are no longer true of the current release. **CPython 3.13 is supported from 0.9.2**,
> from the sdist, and has a cp313 wheel from 0.10.0. So the "3.11 or 3.12 is the only supported
> configuration" bullet below, and its **CPython 3.13** sub-entry, describe 0.9.0 only. **The
> per-cell format is no longer experimental from 0.13.0**: every release from 0.13.0 on reads
> `schema_version` 5 and 6, so the first bullet below no longer holds either. Everything else here
> still holds: the x86_64/SSE4.1 floor, glibc ≥ 2.28, aarch64, Windows, `layout="shard"`, and
> `.layers`/`.raw`. See the 0.9.2 and 0.10.0 entries above for the current platform matrix.

- **The per-cell format (`schema_version` 5 and 6) is experimental and may change.** An archive
  names its codec and schema version in `manifest.json` and a reader raises on either being
  unrecognized, so an incompatible change would take a new name or version and leave existing
  archives readable — but the format is not yet frozen.
- **Linux x86_64 with SSE4.1 and glibc ≥ 2.28, CPython 3.11 or 3.12, is the only supported
  configuration.** An sdist ships and does build a working, Rust-enabled install on Linux or
  macOS **x86_64 with SSE4.1**, given both a Rust toolchain and a C++11 compiler (`rust/build.rs`
  drives `cc` over the vendored FastPFor). Building from source does not lower the ISA floor —
  `-msse4.1` is applied either way — and it is not a portability story; the gaps are in the
  package, not in the packaging:
  - **aarch64, including Apple Silicon:** the crate compiles, but `rust/src/cell.rs` is
    `#![cfg(target_arch = "x86_64")]` (the vendored FastPFor is x86 SIMD), so the per-cell entry
    points are absent. `rust_available()` is `False` and a per-cell read raises unless the caller
    opts into the pure-Python fallback. With that opt-in a **zstd** archive decodes, and needs no
    extra; **pfordelta** — the default for integer counts — does not, because its pure-Python path
    needs `pyfastpfor`, itself a binding to the same x86 FastPFor.
  - **Windows:** `import cellstream` fails — `cellstream/lock.py` imports `fcntl` at module scope.
  - **CPython 3.13** is not supported. This entry originally said it was blocked "on a dependency
    (`bitshuffle` publishes no cp313 wheel) rather than on anything in this package", which was
    incorrect: bitshuffle's sdist builds on 3.13, as does this package's, and the result imports
    and reports a working Rust extension. The real blocker is that the suite then fails
    non-deterministically -- see the 0.9.1 entry. Note that **0.9.0's own `requires-python` does
    not exclude 3.13**; 0.9.1 is the release that does.
  Making aarch64 or Windows work is ordinary future work, not a packaging switch.
- **`layout="shard"` is legacy and unsupported.** It remains the `write_sharded` default for
  backwards compatibility, still ships, still imports and is still tested, but it is not
  documented and new work should pass `layout="cell"`. The GPU decode path and multi-modal
  (`mudata`) reads belong to that layout, not to the per-cell store.
- **`.layers` and `.raw` are not stored** by the per-cell layout.

[0.13.2]: https://github.com/ArcInstitute/cellstream/releases/tag/v0.13.2
[0.13.1]: https://github.com/ArcInstitute/cellstream/releases/tag/v0.13.1
[0.13.0]: https://github.com/ArcInstitute/cellstream/releases/tag/v0.13.0
[0.12.0]: https://github.com/ArcInstitute/cellstream/releases/tag/v0.12.0
[0.11.0]: https://github.com/ArcInstitute/cellstream/releases/tag/v0.11.0
[0.10.0]: https://github.com/ArcInstitute/cellstream/releases/tag/v0.10.0
[0.9.2]: https://github.com/ArcInstitute/cellstream/releases/tag/v0.9.2
[0.9.1]: https://github.com/ArcInstitute/cellstream/releases/tag/v0.9.1
[0.9.0]: https://github.com/ArcInstitute/cellstream/releases/tag/v0.9.0
