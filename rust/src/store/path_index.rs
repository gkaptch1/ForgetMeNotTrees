//! Path index: the upward links that let a disk prover resolve a leaf's
//! membership path from stored records — which node-meta record is a
//! node's parent, and which band-floor record a leaf sits under — without
//! rebuilding the forest's shape.
//!
//! - `parents/L{level}.dat` — one u40 LE record per node-meta record at
//!   `level`: the record index of the node's parent at `level + 1`, or
//!   [`REC_NONE`] while the node is a forest root. Appended as `REC_NONE`
//!   when the node is created and backfilled write-once when its parent is
//!   created (a node acquires a parent at most once, ever — nodes are
//!   immutable and merges only create parents).
//! - `leaf.anc` — one u40 LE record per `leaf.log` position: the record
//!   index (at `min_meta_level`) of the leaf's min-level ancestor, or
//!   [`REC_NONE`] while the leaf sits in a forest-tail tree below the
//!   persisted band. Backfilled write-once when that ancestor is created.
//!   Only maintained when `min_meta_level > 0` (at 0, level-0 record `i`
//!   IS leaf `i`).
//! - `runs/L{min}.dat + .idx` — one variable-length record per node-meta
//!   record at `min_meta_level`: the node's leaf-run list, i.e. its leaf
//!   set as maximal contiguous `leaf.log` windows in leaf order; carry
//!   parents concatenate (and coalesce) their children's runs. Only when `min_meta_level > 0`.
//!
//! Crash story: appends are truncated back by the manifest counts like
//! every other store file. Backfills are the subtle part — a crash after an
//! uncommitted backfill leaves a slot pointing at a truncated-away parent.
//! The only slots an uncommitted epoch can backfill belong to the committed
//! forest's roots (parent slots) and the committed tail trees' leaves (anc
//! slots), so `StorePipeline::open` resets exactly those from the manifest
//! before replay.

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use super::filter_store::{BlobLevel, FixedLevel};
use super::node_meta::{get_u40, put_u40};
use super::{open_rw, REC_NONE};

const U40_LEN: usize = 5;

fn corrupt(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

// ---------------------------------------------------------------------------
// ParentStore
// ---------------------------------------------------------------------------

/// Per-level u40 parent-pointer files, record-aligned with `nodes/L*.meta`.
pub struct ParentStore {
    dir: PathBuf,
    files: BTreeMap<u32, FixedLevel>,
}

impl ParentStore {
    fn level_path(dir: &Path, level: u32) -> PathBuf {
        dir.join(format!("L{level}.dat"))
    }

    /// Open the `parents/` directory, discovering existing level files.
    pub fn open(dir: &Path) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let mut files = BTreeMap::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let Some(level) = name
                .strip_prefix('L')
                .and_then(|s| s.strip_suffix(".dat"))
                .and_then(|s| s.parse::<u32>().ok())
            else {
                continue;
            };
            files.insert(level, FixedLevel::open(&entry.path(), U40_LEN)?);
        }
        Ok(ParentStore {
            dir: dir.to_path_buf(),
            files,
        })
    }

    pub fn count(&self, level: u32) -> u64 {
        self.files.get(&level).map_or(0, |f| f.len())
    }

    pub fn levels(&self) -> impl Iterator<Item = u32> + '_ {
        self.files.keys().copied()
    }

    /// Append a fresh slot ([`REC_NONE`] — the new node is a root) and
    /// return its record index; must match the node-meta record index.
    pub fn append_root(&mut self, level: u32) -> io::Result<u64> {
        if !self.files.contains_key(&level) {
            let file = FixedLevel::open(&Self::level_path(&self.dir, level), U40_LEN)?;
            self.files.insert(level, file);
        }
        let mut rec = [0u8; U40_LEN];
        put_u40(&mut rec, REC_NONE);
        self.files.get_mut(&level).unwrap().append(&rec)
    }

    pub fn get(&self, level: u32, rec: u64) -> io::Result<u64> {
        let Some(file) = self.files.get(&level) else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no parent file for level {level}"),
            ));
        };
        Ok(get_u40(&file.read(rec)?))
    }

    /// Write-once backfill: record `rec`'s parent (at `level + 1`) is
    /// `parent_rec`. Errors if the slot is already claimed — parenthood is
    /// unique and permanent, so a non-[`REC_NONE`] slot is a logic bug or
    /// corruption.
    pub fn set_parent(&mut self, level: u32, rec: u64, parent_rec: u64) -> io::Result<()> {
        let current = self.get(level, rec)?;
        if current != REC_NONE {
            return Err(corrupt(format!(
                "parent slot L{level} record {rec} already set to {current} (wanted {parent_rec})"
            )));
        }
        let mut buf = [0u8; U40_LEN];
        put_u40(&mut buf, parent_rec);
        self.files.get_mut(&level).unwrap().write_at(rec, &buf)
    }

    /// Recovery: reset a committed root's slot to [`REC_NONE`], discarding
    /// any uncommitted backfill.
    pub fn reset(&mut self, level: u32, rec: u64) -> io::Result<()> {
        let Some(file) = self.files.get_mut(&level) else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no parent file for level {level}"),
            ));
        };
        let mut buf = [0u8; U40_LEN];
        put_u40(&mut buf, REC_NONE);
        file.write_at(rec, &buf)
    }

    /// Truncate every level to the given record counts (the node-meta
    /// counts); levels absent from `counts` are deleted entirely.
    pub fn truncate_to(&mut self, counts: &BTreeMap<u32, u64>) -> io::Result<()> {
        let existing: Vec<u32> = self.files.keys().copied().collect();
        for level in existing {
            match counts.get(&level) {
                Some(&n) => self.files.get_mut(&level).unwrap().truncate_records(n)?,
                None => {
                    self.files.remove(&level);
                    std::fs::remove_file(Self::level_path(&self.dir, level))?;
                }
            }
        }
        // Levels in the manifest must exist on disk with enough records.
        for (&level, &n) in counts {
            if !self.files.contains_key(&level) {
                if n == 0 {
                    continue;
                }
                return Err(corrupt(format!(
                    "parents/L{level}.dat missing but manifest committed {n} records"
                )));
            }
        }
        Ok(())
    }

    pub fn sync_all(&self) -> io::Result<()> {
        for file in self.files.values() {
            file.sync()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// AncLog
// ---------------------------------------------------------------------------

/// `leaf.anc` — u40 LE min-level-ancestor records, parallel to `leaf.log`.
/// Range operations work on whole leaf runs (one contiguous read/write).
pub struct AncLog {
    file: File,
    n_records: u64,
}

impl AncLog {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = open_rw(path)?;
        let byte_len = file.metadata()?.len();
        // Self-heal a torn trailing record; committed counts are enforced
        // by `truncate_records` afterwards.
        let n_records = byte_len / U40_LEN as u64;
        file.set_len(n_records * U40_LEN as u64)?;
        Ok(AncLog { file, n_records })
    }

    pub fn len(&self) -> u64 {
        self.n_records
    }

    /// Append one slot as [`REC_NONE`] (the new leaf starts in a tail tree).
    pub fn append_none(&mut self) -> io::Result<()> {
        let mut buf = [0u8; U40_LEN];
        put_u40(&mut buf, REC_NONE);
        self.file.write_all_at(&buf, self.n_records * U40_LEN as u64)?;
        self.n_records += 1;
        Ok(())
    }

    pub fn get(&self, pos: u64) -> io::Result<u64> {
        self.check_range(pos, 1)?;
        let mut buf = [0u8; U40_LEN];
        self.file.read_exact_at(&mut buf, pos * U40_LEN as u64)?;
        Ok(get_u40(&buf))
    }

    fn check_range(&self, start: u64, len: u64) -> io::Result<()> {
        if start + len > self.n_records {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "anc range [{start}, {}) out of range ({} records)",
                    start + len,
                    self.n_records
                ),
            ));
        }
        Ok(())
    }

    fn read_range(&self, start: u64, len: u64) -> io::Result<Vec<u8>> {
        self.check_range(start, len)?;
        let mut buf = vec![0u8; len as usize * U40_LEN];
        self.file.read_exact_at(&mut buf, start * U40_LEN as u64)?;
        Ok(buf)
    }

    /// Write-once backfill of a whole run: every slot in
    /// `[start, start + len)` must currently be [`REC_NONE`] (the leaves
    /// were in tail trees) and becomes `anc_rec`.
    pub fn backfill_run(&mut self, start: u64, len: u64, anc_rec: u64) -> io::Result<()> {
        let current = self.read_range(start, len)?;
        for (i, slot) in current.chunks_exact(U40_LEN).enumerate() {
            let v = get_u40(slot);
            if v != REC_NONE {
                return Err(corrupt(format!(
                    "anc slot {} already set to {v} (wanted {anc_rec})",
                    start + i as u64
                )));
            }
        }
        let mut rec = [0u8; U40_LEN];
        put_u40(&mut rec, anc_rec);
        let buf: Vec<u8> = rec.iter().copied().cycle().take(len as usize * U40_LEN).collect();
        self.file.write_all_at(&buf, start * U40_LEN as u64)
    }

    /// Replay verification: every slot in the run must equal `anc_rec`.
    pub fn verify_run(&self, start: u64, len: u64, anc_rec: u64) -> io::Result<()> {
        let current = self.read_range(start, len)?;
        for (i, slot) in current.chunks_exact(U40_LEN).enumerate() {
            let v = get_u40(slot);
            if v != anc_rec {
                return Err(corrupt(format!(
                    "anc slot {} holds {v}, replay derived {anc_rec}",
                    start + i as u64
                )));
            }
        }
        Ok(())
    }

    /// End-of-replay check: a committed tail tree's leaves must all be
    /// unclaimed.
    pub fn verify_run_none(&self, start: u64, len: u64) -> io::Result<()> {
        self.verify_run(start, len, REC_NONE)
            .map_err(|e| corrupt(format!("committed tail leaf claimed by an ancestor: {e}")))
    }

    /// Recovery: reset a committed tail tree's slots to [`REC_NONE`],
    /// discarding any uncommitted backfill.
    pub fn reset_run(&mut self, start: u64, len: u64) -> io::Result<()> {
        self.check_range(start, len)?;
        let mut rec = [0u8; U40_LEN];
        put_u40(&mut rec, REC_NONE);
        let buf: Vec<u8> = rec.iter().copied().cycle().take(len as usize * U40_LEN).collect();
        self.file.write_all_at(&buf, start * U40_LEN as u64)
    }

    pub fn truncate_records(&mut self, n: u64) -> io::Result<()> {
        if n > self.n_records {
            return Err(corrupt("leaf.anc shorter than committed".to_string()));
        }
        self.file.set_len(n * U40_LEN as u64)?;
        self.n_records = n;
        Ok(())
    }

    pub fn sync(&self) -> io::Result<()> {
        self.file.sync_data()
    }
}

// ---------------------------------------------------------------------------
// RunStore
// ---------------------------------------------------------------------------

/// A leaf run: `(first leaf.log position, length)`.
pub type LeafRun = (u64, u32);

/// `runs/L{min}.dat + .idx` — per min-level node, its leaf-run list,
/// record-aligned with `nodes/L{min}.meta`. Encoding: u32 LE run count,
/// then per run u40 LE start + u32 LE length.
pub struct RunStore {
    level: u32,
    blob: BlobLevel,
}

fn encode_runs(runs: &[LeafRun]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(4 + runs.len() * 9);
    buf.extend_from_slice(&(runs.len() as u32).to_le_bytes());
    for &(start, len) in runs {
        let mut s = [0u8; U40_LEN];
        put_u40(&mut s, start);
        buf.extend_from_slice(&s);
        buf.extend_from_slice(&len.to_le_bytes());
    }
    buf
}

fn decode_runs(bytes: &[u8]) -> io::Result<Vec<LeafRun>> {
    if bytes.len() < 4 {
        return Err(corrupt("run record too short".to_string()));
    }
    let n = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
    if bytes.len() != 4 + n * 9 {
        return Err(corrupt(format!(
            "run record length {} does not match count {n}",
            bytes.len()
        )));
    }
    let mut runs = Vec::with_capacity(n);
    for chunk in bytes[4..].chunks_exact(9) {
        let start = get_u40(&chunk[..U40_LEN]);
        let len = u32::from_le_bytes(chunk[U40_LEN..].try_into().unwrap());
        runs.push((start, len));
    }
    Ok(runs)
}

impl RunStore {
    /// Open `runs/L{level}` for the store's `min_meta_level`.
    pub fn open(dir: &Path, level: u32) -> io::Result<Self> {
        let runs_dir = dir.join("runs");
        std::fs::create_dir_all(&runs_dir)?;
        let dat = runs_dir.join(format!("L{level}.dat"));
        let idx = runs_dir.join(format!("L{level}.idx"));
        Ok(RunStore {
            level,
            blob: BlobLevel::open(&dat, &idx)?,
        })
    }

    pub fn level(&self) -> u32 {
        self.level
    }

    pub fn count(&self) -> u64 {
        self.blob.len()
    }

    /// Append a node's run list; the returned record index must equal the
    /// node's meta record index (`rec`).
    pub fn append(&mut self, rec: u64, runs: &[LeafRun]) -> io::Result<()> {
        let got = self.blob.append(&encode_runs(runs))?;
        if got != rec {
            return Err(corrupt(format!(
                "runs L{}: appended record {got}, expected {rec} (misaligned with node metas)",
                self.level
            )));
        }
        Ok(())
    }

    pub fn read(&self, rec: u64) -> io::Result<Vec<LeafRun>> {
        decode_runs(&self.blob.read(rec)?)
    }

    /// Replay verification: the stored record must byte-match `runs`.
    pub fn verify(&self, rec: u64, runs: &[LeafRun]) -> io::Result<()> {
        if self.blob.read(rec)? != encode_runs(runs) {
            return Err(corrupt(format!(
                "replayed run list at L{} record {rec} differs from disk",
                self.level
            )));
        }
        Ok(())
    }

    pub fn truncate_records(&mut self, n: u64) -> io::Result<()> {
        self.blob.truncate_records(n)
    }

    pub fn sync(&self) -> io::Result<()> {
        self.blob.sync()
    }
}

/// Concatenate two ordered run lists (left child's leaves precede the
/// right's), coalescing at the seam so a run list is always maximal.
pub fn concat_runs(mut left: Vec<LeafRun>, right: Vec<LeafRun>) -> Vec<LeafRun> {
    for (start, len) in right {
        match left.last_mut() {
            Some((lstart, llen)) if *lstart + *llen as u64 == start => *llen += len,
            _ => left.push((start, len)),
        }
    }
    left
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concat_runs_coalesces_only_adjacent() {
        assert_eq!(concat_runs(vec![(0, 4)], vec![(4, 4)]), vec![(0, 8)]);
        assert_eq!(concat_runs(vec![(0, 4)], vec![(5, 4)]), vec![(0, 4), (5, 4)]);
        assert_eq!(
            concat_runs(vec![(0, 2), (10, 2)], vec![(12, 2), (20, 2)]),
            vec![(0, 2), (10, 4), (20, 2)]
        );
        assert_eq!(concat_runs(Vec::new(), vec![(3, 1)]), vec![(3, 1)]);
    }

    #[test]
    fn run_record_round_trips() {
        let runs = vec![(0u64, 7u32), ((1 << 39) + 5, 1024)];
        assert_eq!(decode_runs(&encode_runs(&runs)).unwrap(), runs);
        assert_eq!(decode_runs(&encode_runs(&[])).unwrap(), Vec::<LeafRun>::new());
        assert!(decode_runs(&[1, 0, 0, 0, 9]).is_err());
    }
}
