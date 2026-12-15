//! On-disk identity → latest-ENTRY-position index: memtable + bucketed
//! sorted runs under `<store>/index/`. Keys are identities (`entry.id`),
//! not the VRF labels the forest commits — see
//! [`super::label_index`]; the code below still says "label" for the
//! 16-byte key where the format is what matters.
//!
//! The RAM index ([`super::label_index::LabelIndex`]) is a `HashMap` with
//! one entry per distinct identity, rebuilt by scanning `entry.id` at
//! every open. At the 2^31 design point that scan reads ~96 GB and the map that
//! survives it does not fit beside the filter caches — so this index keeps
//! only recent inserts in RAM and answers everything else from sorted runs
//! on disk.
//!
//! Layout under `<store>/index/`:
//!
//! - `run-{seq_lo:020}-{seq_hi:020}.dat` — fixed 21-byte records
//!   `label[16] | pos u40 LE`, sorted by label, one record per label.
//! - the same stem `.idx` — `u64` LE end-record-index per bucket (the
//!   `BlobLevel` `.idx` convention, counted in records rather than bytes
//!   since these records are fixed-width). A bucket is the top
//!   `bucket_bits` of the label's first 8 bytes read big-endian, which is
//!   monotone in label order, so buckets are contiguous ranges. Sized for
//!   ~256 records per bucket; the offsets are read into RAM at open
//!   (~64 MB at 2^31, against 45 GB of `.dat`), so a probe is one `pread`.
//! - `CURRENT` — the sidecar naming the live runs and the watermark.
//!
//! **The sidecar is deliberately not part of the MANIFEST.** Everything
//! here is derived state: it is reconstructible from `entry.id` alone, and
//! keeping it out of the commit point is what lets flushes and
//! background merges happen without a commit ever waiting on them. The
//! price is the watermark rule below.
//!
//! Durability: a flush writes the run, fsyncs it, fsyncs the directory,
//! and only then swaps the sidecar in (temp file, fsync, rename, dir
//! fsync). A crash in between leaves a run file no sidecar references —
//! an orphan, deleted at the next open. The sidecar's `watermark` is the
//! entry count fully covered by the runs, and it is only ever advanced to
//! an entry count the manifest has already committed (`post_commit` runs
//! after stage 3), so `watermark <= manifest.n_entries` is an invariant.
//! If a reopen finds it violated — the newest manifest was torn and
//! recovery fell back an epoch — the runs describe entries that no longer
//! exist and the whole index is rebuilt from the log.
//!
//! Answers are exact and independent of how the runs happen to be laid
//! out: a probe reads the memtable first, then runs newest-first, and each
//! label appears at most once per run.
//!
//! Ingest goes through [`DiskLabelIndex::insert_batch`], which writes the
//! memtable only. Nothing on the ingest path needs the position a key
//! replaces (labels are `VRF(id, bucket)`, independent of history), so an
//! ingest reads no run at all — the per-entry probe that once cost 36–43%
//! of build wall clock is gone.

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::io::{BufWriter, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crossbeam_channel::{bounded, Receiver, Sender};

use super::entry_log::IdLog;
use super::label_index::IdKey;
use super::{sync_dir, LABEL_LEN};

/// One run record: `label[16] | pos u40 LE`.
pub const RUN_RECORD_LEN: usize = LABEL_LEN + 5;
/// Positions are u40, like `leaf.log`'s `first_entry`.
const MAX_POS: u64 = (1 << 40) - 1;
/// Records per bucket the sizing aims for.
const BUCKET_TARGET: u64 = 256;
/// Ceiling on bucket bits: 2^24 buckets is 128 MB of offsets, well past
/// the 2^31 design point's 2^23.
const MAX_BUCKET_BITS: u32 = 24;
/// Buckets up to this many records are read in one `pread`; beyond it a
/// probe binary-searches with one record-sized read per step.
///
/// Uniform label hashes keep every bucket near [`BUCKET_TARGET`], so this
/// never binds in production. It exists because bucketing is by label
/// prefix: a deployment (or a test) using structured labels that share a
/// long prefix puts every record in one bucket, and reading a whole
/// multi-GB run to answer one lookup is a worse failure than a few extra
/// syscalls.
const BUCKET_READ_MAX: u64 = 1024;
/// Same-tier runs that trigger a merge (4-ary tiered compaction).
const MERGE_FANOUT: usize = 4;
/// Records a merge writes between cancellation checks.
const MERGE_CANCEL_EVERY: u64 = 1 << 16;
/// Records a merge cursor reads per `pread`.
const MERGE_READ_RECORDS: u64 = 1 << 14;

const SIDECAR_NAME: &str = "CURRENT";
const SIDECAR_MAGIC: &[u8; 4] = b"FMNI";
const SIDECAR_VERSION: u32 = 1;
/// `magic | version | watermark | next_seq | n_runs` then the run table.
const SIDECAR_HEADER_LEN: usize = 4 + 4 + 8 + 8 + 4;
/// One run-table entry: `seq_lo | seq_hi | entries | bucket_bits`.
const SIDECAR_RUN_LEN: usize = 8 + 8 + 8 + 4;

/// Bucket bits for a run of `entries` records: enough that a bucket holds
/// ~[`BUCKET_TARGET`] records.
fn bucket_bits_for(entries: u64) -> u32 {
    if entries <= BUCKET_TARGET {
        return 0;
    }
    let q = entries.div_ceil(BUCKET_TARGET); // >= 2
    let bits = u64::BITS - (q - 1).leading_zeros(); // ceil(log2(q))
    bits.min(MAX_BUCKET_BITS)
}

/// The bucket a label falls in. Big-endian over the first 8 bytes, so
/// bucket order matches byte-lexicographic label order.
fn bucket_of(label: &[u8; LABEL_LEN], bits: u32) -> usize {
    if bits == 0 {
        return 0;
    }
    let head = u64::from_be_bytes(label[..8].try_into().unwrap());
    (head >> (u64::BITS - bits)) as usize
}

fn read_pos(rec: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    buf[..5].copy_from_slice(&rec[LABEL_LEN..LABEL_LEN + 5]);
    u64::from_le_bytes(buf)
}

fn run_stem(seq_lo: u64, seq_hi: u64) -> String {
    format!("run-{seq_lo:020}-{seq_hi:020}")
}

fn corrupt(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("label index: {msg}"))
}

/// What the sidecar records about one run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RunMeta {
    /// Oldest and newest flush sequence numbers this run covers. Fresh
    /// flushes have `lo == hi`; a merge spans its inputs' combined range.
    /// Live runs partition `[0, next_seq)`, so ordering them by `seq_hi`
    /// descending orders them newest-first.
    pub(crate) seq_lo: u64,
    pub(crate) seq_hi: u64,
    pub(crate) entries: u64,
    pub(crate) bucket_bits: u32,
}

impl RunMeta {
    fn stem(&self) -> String {
        run_stem(self.seq_lo, self.seq_hi)
    }
}

/// An open run: its metadata, the `.dat` handle, and its bucket offsets
/// pinned in RAM.
struct Run {
    meta: RunMeta,
    dat: File,
    /// End record index per bucket; `len() == 1 << meta.bucket_bits`.
    offsets: Vec<u64>,
}

impl Run {
    fn open(dir: &Path, meta: RunMeta) -> io::Result<Self> {
        let stem = meta.stem();
        let dat = File::open(dir.join(format!("{stem}.dat")))?;
        let idx = File::open(dir.join(format!("{stem}.idx")))?;
        let want_dat = meta.entries * RUN_RECORD_LEN as u64;
        if dat.metadata()?.len() != want_dat {
            return Err(corrupt(format!("{stem}.dat is not {want_dat} bytes")));
        }
        let n_buckets = 1usize << meta.bucket_bits;
        let mut raw = vec![0u8; n_buckets * 8];
        if idx.metadata()?.len() != raw.len() as u64 {
            return Err(corrupt(format!("{stem}.idx is not {} bytes", raw.len())));
        }
        idx.read_exact_at(&mut raw, 0)?;
        let mut offsets = Vec::with_capacity(n_buckets);
        let mut prev = 0u64;
        for chunk in raw.chunks_exact(8) {
            let end = u64::from_le_bytes(chunk.try_into().unwrap());
            if end < prev || end > meta.entries {
                return Err(corrupt(format!("{stem}.idx offsets are not monotone")));
            }
            prev = end;
            offsets.push(end);
        }
        if prev != meta.entries {
            return Err(corrupt(format!(
                "{stem}.idx covers {prev} of {} records",
                meta.entries
            )));
        }
        Ok(Run { meta, dat, offsets })
    }

    /// This run's position for `label`, if it holds one.
    fn lookup(&self, label: &[u8; LABEL_LEN]) -> io::Result<Option<u64>> {
        if self.meta.entries == 0 {
            return Ok(None);
        }
        let b = bucket_of(label, self.meta.bucket_bits);
        let start = if b == 0 { 0 } else { self.offsets[b - 1] };
        let end = self.offsets[b];
        if end <= start {
            return Ok(None);
        }
        if end - start <= BUCKET_READ_MAX {
            let mut buf = vec![0u8; ((end - start) as usize) * RUN_RECORD_LEN];
            self.dat
                .read_exact_at(&mut buf, start * RUN_RECORD_LEN as u64)?;
            let mut lo = 0usize;
            let mut hi = (end - start) as usize;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let rec = &buf[mid * RUN_RECORD_LEN..(mid + 1) * RUN_RECORD_LEN];
                match rec[..LABEL_LEN].cmp(&label[..]) {
                    std::cmp::Ordering::Less => lo = mid + 1,
                    std::cmp::Ordering::Greater => hi = mid,
                    std::cmp::Ordering::Equal => return Ok(Some(read_pos(rec))),
                }
            }
            return Ok(None);
        }
        // Oversized bucket (prefix-heavy labels): probe record by record.
        self.bsearch_range(label, start, end)
    }

    /// Binary-search `label` in the record range `[lo, hi)`, one
    /// record-sized `pread` per step — the fallback for buckets past
    /// [`BUCKET_READ_MAX`].
    fn bsearch_range(&self, label: &[u8; LABEL_LEN], mut lo: u64, mut hi: u64) -> io::Result<Option<u64>> {
        let mut rec = [0u8; RUN_RECORD_LEN];
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            self.dat
                .read_exact_at(&mut rec, mid * RUN_RECORD_LEN as u64)?;
            match rec[..LABEL_LEN].cmp(&label[..]) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Ok(Some(read_pos(&rec))),
            }
        }
        Ok(None)
    }

}

/// Write one sorted, label-unique batch as a run; returns its metadata.
/// The caller fsyncs the directory and swaps the sidecar.
pub(crate) fn write_run(
    dir: &Path,
    seq_lo: u64,
    seq_hi: u64,
    sorted: &[([u8; LABEL_LEN], u64)],
) -> io::Result<RunMeta> {
    let entries = sorted.len() as u64;
    let bits = bucket_bits_for(entries);
    let n_buckets = 1usize << bits;
    let mut dat = Vec::with_capacity(sorted.len() * RUN_RECORD_LEN);
    let mut ends = vec![0u64; n_buckets];
    let mut prev_bucket = 0usize;
    for (i, (label, pos)) in sorted.iter().enumerate() {
        if *pos > MAX_POS {
            return Err(corrupt(format!("leaf position {pos} exceeds the u40 record")));
        }
        let b = bucket_of(label, bits);
        if b < prev_bucket {
            return Err(corrupt("run batch is not sorted by label".into()));
        }
        for end in ends.iter_mut().take(b).skip(prev_bucket) {
            *end = i as u64;
        }
        prev_bucket = b;
        dat.extend_from_slice(label);
        dat.extend_from_slice(&pos.to_le_bytes()[..5]);
    }
    for end in ends.iter_mut().skip(prev_bucket) {
        *end = entries;
    }
    let stem = run_stem(seq_lo, seq_hi);
    let mut idx = Vec::with_capacity(n_buckets * 8);
    for end in &ends {
        idx.extend_from_slice(&end.to_le_bytes());
    }
    write_and_sync(&dir.join(format!("{stem}.dat")), &dat)?;
    write_and_sync(&dir.join(format!("{stem}.idx")), &idx)?;
    Ok(RunMeta { seq_lo, seq_hi, entries, bucket_bits: bits })
}

fn write_and_sync(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let file = File::create(path)?;
    file.write_all_at(bytes, 0)?;
    file.sync_all()
}

/// Which tier a run belongs to: how many 4-ary merges' worth of flushes
/// it holds. A fresh flush is tier 0; four of those merge into a tier-1
/// run, and so on. Four runs of the same tier are the merge trigger, so
/// at most three survive per tier — about 15 live runs at the 2^31 design
/// point, i.e. 15 preads for a probe that misses everything.
fn tier_of(entries: u64, threshold: u64) -> u32 {
    let t = threshold.max(1);
    if entries <= t {
        return 0;
    }
    let q = entries / t;
    (u64::BITS - 1 - q.leading_zeros()) / 2 // floor(log4 q)
}

/// A sequential reader over one run's records, buffered so a merge of
/// multi-GB runs costs one `pread` per 16Ki records rather than per
/// record.
struct RunCursor {
    dat: File,
    entries: u64,
    next: u64,
    buf: Vec<u8>,
    /// Record index the buffer starts at, and how many it holds.
    buf_first: u64,
    buf_recs: u64,
}

impl RunCursor {
    fn open(dir: &Path, meta: &RunMeta) -> io::Result<Self> {
        Ok(RunCursor {
            dat: File::open(dir.join(format!("{}.dat", meta.stem())))?,
            entries: meta.entries,
            next: 0,
            buf: Vec::new(),
            buf_first: 0,
            buf_recs: 0,
        })
    }

    /// The record at the cursor, copied out — 21 bytes, which is cheaper
    /// than the borrow gymnastics of comparing two cursors' heads.
    fn peek(&mut self) -> io::Result<Option<[u8; RUN_RECORD_LEN]>> {
        if self.next >= self.entries {
            return Ok(None);
        }
        if self.next < self.buf_first || self.next >= self.buf_first + self.buf_recs {
            let n = MERGE_READ_RECORDS.min(self.entries - self.next);
            self.buf.resize((n as usize) * RUN_RECORD_LEN, 0);
            self.dat.read_exact_at(&mut self.buf, self.next * RUN_RECORD_LEN as u64)?;
            self.buf_first = self.next;
            self.buf_recs = n;
        }
        let off = ((self.next - self.buf_first) as usize) * RUN_RECORD_LEN;
        Ok(Some(self.buf[off..off + RUN_RECORD_LEN].try_into().unwrap()))
    }

    fn advance(&mut self) {
        self.next += 1;
    }
}

/// Merge `inputs` (newest-first, age-adjacent) into one run.
///
/// A label present in several inputs resolves to the newest one's
/// position: inputs are scanned in order and ties keep the first, which
/// is what makes a merge invisible to `get` — the answer a probe would
/// have found walking the runs newest-first is exactly the record that
/// survives.
///
/// Buckets are sized from the inputs' combined record count rather than
/// the merged total, which is not known until the merge is done. That
/// over-provisions by up to 4x (buckets end up ~64 records instead of
/// ~256), which costs `.idx` bytes and nothing else, and keeps the merge
/// to a single streaming pass.
fn merge_runs(dir: &Path, inputs: &[RunMeta], cancel: &AtomicBool) -> io::Result<RunMeta> {
    let mut cursors: Vec<RunCursor> =
        inputs.iter().map(|m| RunCursor::open(dir, m)).collect::<io::Result<_>>()?;
    let upper: u64 = inputs.iter().map(|m| m.entries).sum();
    let bits = bucket_bits_for(upper);
    let n_buckets = 1usize << bits;
    let mut ends = vec![0u64; n_buckets];
    let seq_lo = inputs.iter().map(|m| m.seq_lo).min().expect("non-empty merge");
    let seq_hi = inputs.iter().map(|m| m.seq_hi).max().expect("non-empty merge");
    let stem = run_stem(seq_lo, seq_hi);

    let dat_path = dir.join(format!("{stem}.dat"));
    let dat = File::create(&dat_path)?;
    let mut out = BufWriter::with_capacity(1 << 20, &dat);
    let mut written = 0u64;
    let mut prev_bucket = 0usize;
    loop {
        if written % MERGE_CANCEL_EVERY == 0 && cancel.load(Ordering::Relaxed) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "index merge cancelled"));
        }
        let mut best: Option<(usize, [u8; RUN_RECORD_LEN])> = None;
        for (i, c) in cursors.iter_mut().enumerate() {
            let Some(rec) = c.peek()? else { continue };
            match &best {
                // Strictly less, so a tie keeps the earlier (newer) input.
                Some((_, b)) if rec[..LABEL_LEN] >= b[..LABEL_LEN] => {}
                _ => best = Some((i, rec)),
            }
        }
        let Some((_, rec)) = best else { break };
        let label: [u8; LABEL_LEN] = rec[..LABEL_LEN].try_into().unwrap();
        for c in cursors.iter_mut() {
            if c.peek()?.is_some_and(|r| r[..LABEL_LEN] == label[..]) {
                c.advance();
            }
        }
        let b = bucket_of(&label, bits);
        for end in ends.iter_mut().take(b).skip(prev_bucket) {
            *end = written;
        }
        prev_bucket = b;
        out.write_all(&rec)?;
        written += 1;
    }
    for end in ends.iter_mut().skip(prev_bucket) {
        *end = written;
    }
    out.flush()?;
    drop(out);
    dat.sync_all()?;

    let mut idx = Vec::with_capacity(n_buckets * 8);
    for end in &ends {
        idx.extend_from_slice(&end.to_le_bytes());
    }
    write_and_sync(&dir.join(format!("{stem}.idx")), &idx)?;
    Ok(RunMeta { seq_lo, seq_hi, entries: written, bucket_bits: bits })
}

/// The background merger: one job at a time, on its own thread.
///
/// It only ever reads immutable input runs and writes a new file, so it
/// needs no lock against the commit path — the sidecar swap that makes
/// its output visible happens on the commit thread, at the next
/// `post_commit`. A commit therefore never waits on a merge, which at
/// 2^31 is the whole point: a top-tier merge moves tens of gigabytes and
/// would otherwise stall the epoch by minutes.
struct MergeWorker {
    jobs: Option<Sender<Vec<RunMeta>>>,
    done: Receiver<(Vec<RunMeta>, io::Result<RunMeta>)>,
    cancel: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl MergeWorker {
    fn spawn(dir: PathBuf) -> io::Result<Self> {
        let (jtx, jrx) = bounded::<Vec<RunMeta>>(1);
        let (dtx, drx) = bounded(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel);
        let handle = std::thread::Builder::new()
            .name("fmn-index-merge".into())
            .spawn(move || {
                for inputs in jrx {
                    let out = merge_runs(&dir, &inputs, &worker_cancel);
                    if dtx.send((inputs, out)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(MergeWorker { jobs: Some(jtx), done: drx, cancel, handle: Some(handle) })
    }
}

impl Drop for MergeWorker {
    fn drop(&mut self) {
        // Cancel first, then close the job channel: a merge in flight
        // gives up promptly instead of holding the drop for minutes, and
        // the partial file it leaves is an orphan the next open removes.
        self.cancel.store(true, Ordering::Relaxed);
        self.jobs = None;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// The `CURRENT` sidecar: what the runs cover, and which they are.
#[derive(Debug, Default, Clone)]
pub(crate) struct Sidecar {
    /// Leaf count fully covered by the runs. Everything at or past this
    /// position is replayed from `entry.log` into the memtable at open.
    pub(crate) watermark: u64,
    pub(crate) next_seq: u64,
    /// Newest-first.
    pub(crate) runs: Vec<RunMeta>,
}

impl Sidecar {
    fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(SIDECAR_HEADER_LEN + self.runs.len() * SIDECAR_RUN_LEN + 4);
        out.extend_from_slice(SIDECAR_MAGIC);
        out.extend_from_slice(&SIDECAR_VERSION.to_le_bytes());
        out.extend_from_slice(&self.watermark.to_le_bytes());
        out.extend_from_slice(&self.next_seq.to_le_bytes());
        out.extend_from_slice(&(self.runs.len() as u32).to_le_bytes());
        for r in &self.runs {
            out.extend_from_slice(&r.seq_lo.to_le_bytes());
            out.extend_from_slice(&r.seq_hi.to_le_bytes());
            out.extend_from_slice(&r.entries.to_le_bytes());
            out.extend_from_slice(&r.bucket_bits.to_le_bytes());
        }
        let crc = crc32fast::hash(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Parse, returning `None` for anything unusable — a torn write, a crc
    /// mismatch, or a format this build does not know. All of those mean
    /// the same thing (rebuild from the log), and none of them is an error
    /// worth failing an open over: no committed state lives here.
    fn from_bytes(data: &[u8]) -> Option<Self> {
        if data.len() < SIDECAR_HEADER_LEN + 4 || &data[..4] != SIDECAR_MAGIC {
            return None;
        }
        let u32_at = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(data[o..o + 8].try_into().unwrap());
        if u32_at(4) != SIDECAR_VERSION {
            return None;
        }
        let n_runs = u32_at(24) as usize;
        let end = SIDECAR_HEADER_LEN + n_runs * SIDECAR_RUN_LEN;
        if data.len() != end + 4 {
            return None;
        }
        if crc32fast::hash(&data[..end]) != u32_at(end) {
            return None;
        }
        let mut runs = Vec::with_capacity(n_runs);
        for i in 0..n_runs {
            let o = SIDECAR_HEADER_LEN + i * SIDECAR_RUN_LEN;
            runs.push(RunMeta {
                seq_lo: u64_at(o),
                seq_hi: u64_at(o + 8),
                entries: u64_at(o + 16),
                bucket_bits: u32_at(o + 24),
            });
        }
        Some(Sidecar { watermark: u64_at(8), next_seq: u64_at(16), runs })
    }

    fn load(dir: &Path) -> io::Result<Option<Self>> {
        let path = dir.join(SIDECAR_NAME);
        match std::fs::read(&path) {
            Ok(data) => Ok(Self::from_bytes(&data)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Publish atomically: temp file, fsync, rename, directory fsync —
    /// the same protocol the manifest uses.
    fn write(&self, dir: &Path) -> io::Result<()> {
        let tmp = dir.join(format!("{SIDECAR_NAME}.tmp"));
        write_and_sync(&tmp, &self.to_bytes())?;
        std::fs::rename(&tmp, dir.join(SIDECAR_NAME))?;
        sync_dir(dir)
    }
}

pub struct DiskLabelIndex {
    dir: PathBuf,
    /// Inserts since the last flush. Answered before any run, so it always
    /// wins.
    memtable: HashMap<[u8; LABEL_LEN], u64>,
    /// Live runs, newest-first.
    runs: Vec<Run>,
    watermark: u64,
    next_seq: u64,
    /// Memtable entries that trigger a flush at the next commit point.
    flush_threshold: usize,
    /// Run the merge on the commit thread and adopt it immediately.
    /// Tests only — it makes the run layout a deterministic function of
    /// the commit sequence.
    merge_inline: bool,
    /// The background merger, absent under `merge_inline`.
    merge: Option<MergeWorker>,
    /// Inputs of the merge currently in flight. At most one runs at a
    /// time, so a scheduled window cannot be invalidated by another
    /// merge — only shifted by intervening flushes, which never remove a
    /// run.
    in_flight: Option<Vec<RunMeta>>,
    /// Merges adopted since this index was opened.
    merges_adopted: u64,
}

impl DiskLabelIndex {
    /// Open the index for a store directory, bringing it up to
    /// `committed_entries`.
    ///
    /// Fast path: adopt the sidecar's runs and replay only
    /// `[watermark, committed_entries)` from the log — bounded by the flush
    /// threshold plus one epoch. Slow path (no sidecar, unreadable
    /// sidecar, or a watermark past what the manifest committed): discard
    /// everything and rebuild from position 0, flushing as it goes so the
    /// rebuild's own memory stays bounded.
    pub fn open(
        store_dir: &Path,
        entries: &IdLog,
        committed_entries: u64,
        flush_threshold: usize,
        merge_inline: bool,
    ) -> io::Result<Self> {
        let dir = store_dir.join("index");
        std::fs::create_dir_all(&dir)?;
        let sidecar = Sidecar::load(&dir)?;
        let usable = sidecar.as_ref().is_some_and(|s| s.watermark <= committed_entries);
        let merge = if merge_inline { None } else { Some(MergeWorker::spawn(dir.clone())?) };
        let mut ix = DiskLabelIndex {
            dir,
            memtable: HashMap::new(),
            runs: Vec::new(),
            watermark: 0,
            next_seq: 0,
            flush_threshold: flush_threshold.max(1),
            merge_inline,
            merge,
            in_flight: None,
            merges_adopted: 0,
        };
        if usable {
            let s = sidecar.expect("checked");
            ix.watermark = s.watermark;
            ix.next_seq = s.next_seq;
            for meta in &s.runs {
                ix.runs.push(Run::open(&ix.dir, *meta)?);
            }
        } else if sidecar.is_some() {
            // The sidecar was readable but describes entries the store no
            // longer has (the newest manifest was torn and recovery fell
            // back). Retract it BEFORE deleting the runs it names, so a
            // crash in between cannot leave a sidecar pointing at files
            // that are gone.
            Sidecar::default().write(&ix.dir)?;
        }
        ix.remove_unreferenced_files()?;
        ix.catch_up(entries, committed_entries)?;
        Ok(ix)
    }

    /// Delete every `run-*` file no live run claims: orphans from a flush
    /// or merge that crashed before its sidecar swap, and everything at
    /// all when the sidecar was discarded.
    fn remove_unreferenced_files(&self) -> io::Result<()> {
        let live: std::collections::HashSet<String> =
            self.runs.iter().map(|r| r.meta.stem()).collect();
        for entry in std::fs::read_dir(&self.dir)? {
            let path = entry?.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name == SIDECAR_NAME {
                continue;
            }
            let stem = name
                .strip_suffix(".dat")
                .or_else(|| name.strip_suffix(".idx"))
                .unwrap_or(name);
            if !live.contains(stem) {
                std::fs::remove_file(&path)?;
            }
        }
        Ok(())
    }

    /// Replay `[watermark, committed_entries)` from the entry log into the
    /// memtable, flushing whenever it reaches the threshold. Scanning in
    /// position order makes the last occurrence of each label win, which
    /// is the definition of the index.
    fn catch_up(&mut self, entries: &IdLog, committed_entries: u64) -> io::Result<()> {
        /// Records per read — 256Ki × 16 B = 4 MiB per syscall.
        const WINDOW: u64 = 1 << 18;
        if self.watermark > committed_entries {
            return Err(corrupt(format!(
                "watermark {} is past the committed entry count {committed_entries}",
                self.watermark
            )));
        }
        let mut pos = self.watermark;
        while pos < committed_entries {
            let n = WINDOW.min(committed_entries - pos);
            for (i, id) in entries.read_window(pos, n as usize)?.into_iter().enumerate() {
                self.memtable.insert(id, pos + i as u64);
            }
            pos += n;
            if self.memtable.len() >= self.flush_threshold {
                self.flush(pos)?;
            }
        }
        Ok(())
    }

    /// The recorded position for `label`, memtable first and then runs
    /// newest-first.
    pub fn get(&self, label: &[u8; LABEL_LEN]) -> io::Result<Option<u64>> {
        self.get_counted(label).map(|(pos, _)| pos)
    }

    /// [`get`](Self::get), also reporting how many runs it had to read —
    /// the cost the RAM index does not have, and the number the tiered
    /// merge exists to keep small.
    pub fn get_counted(&self, label: &[u8; LABEL_LEN]) -> io::Result<(Option<u64>, u32)> {
        if let Some(&pos) = self.memtable.get(label) {
            return Ok((Some(pos), 0));
        }
        let mut read = 0u32;
        for run in &self.runs {
            read += 1;
            if let Some(pos) = run.lookup(label)? {
                return Ok((Some(pos), read));
            }
        }
        Ok((None, read))
    }

    /// Record each key's new latest position. Memtable-only: nothing reads
    /// the position a key replaces, so no run is probed — ingest
    /// pays no per-entry index read. In order, so a key repeated in the
    /// batch ends at its last position.
    pub fn insert_batch(&mut self, items: &[(IdKey, u64)]) {
        for &(key, pos) in items {
            self.memtable.insert(key, pos);
        }
    }

    /// Called once a manifest has been published, with the entry count it
    /// committed. Flushing here and nowhere else is what keeps the
    /// watermark from ever running ahead of the store.
    pub fn post_commit(&mut self, n_entries: u64) -> io::Result<()> {
        self.adopt_finished_merge()?;
        if self.memtable.len() >= self.flush_threshold {
            self.flush(n_entries)?;
        }
        self.schedule_merges()
    }

    /// Take whatever the background merger finished, if anything.
    ///
    /// A failed merge is not an error for the store: the inputs are still
    /// live and still answer every query, and the next `post_commit`
    /// re-proposes the same window. Only the partial output is wasted,
    /// and the next open sweeps it up.
    fn adopt_finished_merge(&mut self) -> io::Result<()> {
        let Some(worker) = &self.merge else { return Ok(()) };
        let Ok((inputs, result)) = worker.done.try_recv() else { return Ok(()) };
        self.in_flight = None;
        match result {
            Ok(meta) => self.adopt(&inputs, meta),
            Err(_) => Ok(()),
        }
    }

    /// Swap a merged run in for its inputs.
    ///
    /// Ordering is what makes this crash-safe: the output is already
    /// fsynced, the directory entry is synced here, the sidecar swap
    /// publishes the new layout, and only then are the inputs unlinked.
    /// A crash at any point leaves either the old layout plus an orphan,
    /// or the new layout plus orphans — never a sidecar naming a file
    /// that is gone.
    fn adopt(&mut self, inputs: &[RunMeta], meta: RunMeta) -> io::Result<()> {
        let Some(pos) = self.runs.iter().position(|r| r.meta == inputs[0]) else {
            return Err(corrupt("merged inputs are no longer live".into()));
        };
        if self.runs.len() < pos + inputs.len()
            || self.runs[pos..pos + inputs.len()].iter().zip(inputs).any(|(r, m)| r.meta != *m)
        {
            return Err(corrupt("merge inputs shifted out from under the merge".into()));
        }
        let run = Run::open(&self.dir, meta)?;
        sync_dir(&self.dir)?;
        self.runs.splice(pos..pos + inputs.len(), [run]);
        self.write_sidecar()?;
        for m in inputs {
            for ext in ["dat", "idx"] {
                let path = self.dir.join(format!("{}.{ext}", m.stem()));
                match std::fs::remove_file(&path) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
        }
        self.merges_adopted += 1;
        Ok(())
    }

    /// The oldest window of [`MERGE_FANOUT`] age-adjacent runs sharing a
    /// tier. Oldest-first because merging the back of the list keeps the
    /// front — the runs a recent-label probe hits first — small.
    fn merge_window(&self) -> Option<std::ops::Range<usize>> {
        let t = self.flush_threshold as u64;
        let tiers: Vec<u32> = self.runs.iter().map(|r| tier_of(r.meta.entries, t)).collect();
        if tiers.len() < MERGE_FANOUT {
            return None;
        }
        (0..=tiers.len() - MERGE_FANOUT)
            .rev()
            .find(|&s| tiers[s..s + MERGE_FANOUT].iter().all(|&x| x == tiers[s]))
            .map(|s| s..s + MERGE_FANOUT)
    }

    fn schedule_merges(&mut self) -> io::Result<()> {
        if self.merge_inline {
            // Cascade: a merged run can complete a window one tier up.
            while let Some(w) = self.merge_window() {
                let inputs: Vec<RunMeta> = self.runs[w].iter().map(|r| r.meta).collect();
                let meta = merge_runs(&self.dir, &inputs, &AtomicBool::new(false))?;
                self.adopt(&inputs, meta)?;
            }
            return Ok(());
        }
        if self.in_flight.is_some() {
            return Ok(());
        }
        let Some(w) = self.merge_window() else { return Ok(()) };
        let inputs: Vec<RunMeta> = self.runs[w].iter().map(|r| r.meta).collect();
        if let Some(worker) = &self.merge {
            if let Some(jobs) = &worker.jobs {
                if jobs.try_send(inputs.clone()).is_ok() {
                    self.in_flight = Some(inputs);
                }
            }
        }
        Ok(())
    }

    /// Persist the memtable as a new run covering leaves up to
    /// `watermark`.
    fn flush(&mut self, watermark: u64) -> io::Result<()> {
        if self.memtable.is_empty() {
            return Ok(());
        }
        let mut sorted: Vec<([u8; LABEL_LEN], u64)> =
            self.memtable.iter().map(|(l, &p)| (*l, p)).collect();
        sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let seq = self.next_seq;
        let meta = write_run(&self.dir, seq, seq, &sorted)?;
        sync_dir(&self.dir)?;
        let run = Run::open(&self.dir, meta)?;
        self.runs.insert(0, run);
        self.next_seq = seq + 1;
        self.watermark = watermark;
        self.write_sidecar()?;
        self.memtable.clear();
        Ok(())
    }

    fn write_sidecar(&self) -> io::Result<()> {
        Sidecar {
            watermark: self.watermark,
            next_seq: self.next_seq,
            runs: self.runs.iter().map(|r| r.meta).collect(),
        }
        .write(&self.dir)
    }

    /// Memtable entries not yet on disk.
    pub fn resident_entries(&self) -> usize {
        self.memtable.len()
    }

    /// Live runs a probe may have to walk.
    pub fn run_count(&self) -> usize {
        self.runs.len()
    }

    /// Merges swapped in since this index was opened.
    pub fn merges_adopted(&self) -> u64 {
        self.merges_adopted
    }

    /// Block until the background merger is idle and its result adopted.
    /// Tests and benchmarks use it to observe a settled run layout; the
    /// serving path never waits on a merge.
    pub fn drain_merges(&mut self) -> io::Result<()> {
        loop {
            if self.in_flight.is_none() {
                self.schedule_merges()?;
            }
            if self.in_flight.is_none() {
                return Ok(());
            }
            let Some(worker) = &self.merge else { return Ok(()) };
            let Ok((inputs, result)) = worker.done.recv() else { return Ok(()) };
            self.in_flight = None;
            // Each adoption drops the run count by MERGE_FANOUT - 1, so
            // `schedule_merges` runs dry and this terminates.
            self.adopt(&inputs, result?)?;
        }
    }

    /// Leaf count covered by the runs.
    pub fn watermark(&self) -> u64 {
        self.watermark
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_sizing_targets_256_records() {
        assert_eq!(bucket_bits_for(0), 0);
        assert_eq!(bucket_bits_for(256), 0);
        assert_eq!(bucket_bits_for(257), 1);
        assert_eq!(bucket_bits_for(512), 1);
        assert_eq!(bucket_bits_for(1024), 2);
        assert_eq!(bucket_bits_for(1 << 31), 23);
        assert_eq!(bucket_bits_for(u64::MAX), MAX_BUCKET_BITS);
    }

    #[test]
    fn buckets_are_monotone_in_label_order() {
        let mut labels: Vec<[u8; LABEL_LEN]> = (0u32..500)
            .map(|i| *blake3::hash(&i.to_le_bytes()).as_bytes().first_chunk::<16>().unwrap())
            .collect();
        labels.sort();
        let bits = bucket_bits_for(labels.len() as u64);
        let mut prev = 0;
        for l in &labels {
            let b = bucket_of(l, bits);
            assert!(b >= prev, "bucket order broke label order");
            prev = b;
        }
    }

    #[test]
    fn sidecar_round_trips_and_rejects_tears() {
        let s = Sidecar {
            watermark: 12345,
            next_seq: 7,
            runs: vec![
                RunMeta { seq_lo: 4, seq_hi: 6, entries: 900, bucket_bits: 2 },
                RunMeta { seq_lo: 0, seq_hi: 3, entries: 4000, bucket_bits: 4 },
            ],
        };
        let bytes = s.to_bytes();
        let back = Sidecar::from_bytes(&bytes).expect("round trip");
        assert_eq!(back.watermark, s.watermark);
        assert_eq!(back.next_seq, s.next_seq);
        assert_eq!(back.runs, s.runs);
        for cut in 0..bytes.len() {
            assert!(Sidecar::from_bytes(&bytes[..cut]).is_none(), "truncation at {cut} accepted");
        }
        let mut flipped = bytes.clone();
        flipped[9] ^= 1;
        assert!(Sidecar::from_bytes(&flipped).is_none(), "crc did not catch a flipped bit");
    }
}
