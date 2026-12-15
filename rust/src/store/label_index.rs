//! Identity → latest-ENTRY-position index: the in-RAM map and the
//! [`LabelStore`] facade every caller goes through.
//!
//! The key is the IDENTITY an entry was written under (`entry.id`), not
//! the label the forest commits: labels are VRF outputs per (identity,
//! bucket), so an identity's updates in different buckets share nothing the
//! forest can see, and the index is the one place that links them. Positions here are entry positions,
//! not leaf positions: an entry identifies one op, and several ops share
//! a leaf. Callers that need the leaf go through `EpochIndex::leaf_of_entry`.
//!
//! The RAM index is rebuildable by a linear scan of `entry.id`, which is
//! exactly how it is reconstructed on open — it is never persisted. That
//! scan is O(n) in both wall clock and resident bytes, which is what the
//! disk-backed sibling ([`super::label_index_disk`]) exists to avoid at the
//! 2^31 design point; [`LabelStore`] is the enum both live behind, so the
//! three call sites (two reads in `DiskSource`, one insert on the ingest
//! path) never learn which one they are talking to.

use std::collections::HashMap;
use std::io;
use std::path::Path;

use super::entry_log::IdLog;
use super::label_index_disk::DiskLabelIndex;
use super::LABEL_LEN;

/// An index key: the 16-byte identity an entry was written under. Same
/// width as a label, which is why the record formats never changed.
pub type IdKey = [u8; LABEL_LEN];

#[derive(Default)]
pub struct LabelIndex {
    map: HashMap<[u8; LABEL_LEN], u64>,
}

impl LabelIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record `label`'s latest position; returns the previous position if
    /// the label was already present.
    pub fn insert(&mut self, label: [u8; LABEL_LEN], pos: u64) -> Option<u64> {
        self.map.insert(label, pos)
    }

    pub fn get(&self, label: &[u8; LABEL_LEN]) -> Option<u64> {
        self.map.get(label).copied()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Rebuild from the identity log (positions scanned in order, so the
    /// last occurrence of each identity wins).
    ///
    /// Reads in windows rather than one record at a time: per-record reads
    /// cost one `pread` each, which at the 2^25 design point is 33.6M
    /// syscalls.
    pub fn rebuild(log: &IdLog) -> std::io::Result<Self> {
        /// Records per read — 256Ki × 16 B = 4 MiB per syscall.
        const WINDOW: u64 = 1 << 18;

        let total = log.len();
        let mut index = Self {
            map: HashMap::with_capacity(total as usize),
        };
        let mut pos = 0;
        while pos < total {
            let n = WINDOW.min(total - pos);
            for (i, id) in log.read_window(pos, n as usize)?.into_iter().enumerate() {
                index.insert(id, pos + i as u64);
            }
            pos += n;
        }
        Ok(index)
    }
}

/// Where a store keeps its label → latest-position index.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LabelIndexMode {
    /// One `HashMap` entry per distinct identity, rebuilt by scanning
    /// `entry.id` at open. Simple and fast, but O(n) resident: at 2^31
    /// entries the scan alone reads ~96 GB and the map does not fit beside
    /// the filter caches.
    #[default]
    Ram,
    /// Memtable + bucketed sorted runs under `<store>/index/`, flushed at
    /// commit points — see [`super::label_index_disk`].
    Disk,
}

impl LabelIndexMode {
    /// Parse a CLI/env spec: `ram` or `disk`.
    pub fn parse_spec(spec: &str) -> Result<Self, String> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "ram" => Ok(LabelIndexMode::Ram),
            "disk" => Ok(LabelIndexMode::Disk),
            other => Err(format!("unknown label index mode `{other}` (want `ram` or `disk`)")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            LabelIndexMode::Ram => "ram",
            LabelIndexMode::Disk => "disk",
        }
    }
}

/// The index behind [`StorePipeline`](super::pipeline::StorePipeline),
/// in whichever mode the store was opened with.
///
/// Every method is fallible because the disk implementation reads files;
/// the RAM one simply never fails. Answers are identical in both modes —
/// that parity is what `disk_index_parity_with_ram` pins: the lookup and
/// monitor routes depend on it.
pub enum LabelStore {
    Ram(LabelIndex),
    Disk(DiskLabelIndex),
}

impl LabelStore {
    /// Open the index a store was configured for, brought up to
    /// `committed_entries` (the entry count the manifest committed, which
    /// after recovery is also `entries.len()`).
    pub fn open(
        dir: &Path,
        entries: &IdLog,
        committed_entries: u64,
        mode: LabelIndexMode,
        flush_entries: usize,
        merge_inline: bool,
    ) -> io::Result<Self> {
        match mode {
            LabelIndexMode::Ram => Ok(LabelStore::Ram(LabelIndex::rebuild(entries)?)),
            LabelIndexMode::Disk => Ok(LabelStore::Disk(DiskLabelIndex::open(
                dir,
                entries,
                committed_entries,
                flush_entries,
                merge_inline,
            )?)),
        }
    }

    /// The latest entry position recorded for `label`, if any.
    pub fn get(&self, label: &[u8; LABEL_LEN]) -> io::Result<Option<u64>> {
        self.get_counted(label).map(|(pos, _)| pos)
    }

    /// [`get`](Self::get), also reporting how many on-disk runs it read
    /// (always 0 in `Ram` mode) — what the serving probe counters record.
    pub fn get_counted(&self, label: &[u8; LABEL_LEN]) -> io::Result<(Option<u64>, u32)> {
        match self {
            LabelStore::Ram(ix) => Ok((ix.get(label), 0)),
            LabelStore::Disk(ix) => ix.get_counted(label),
        }
    }

    /// Record each key's new latest position, in order (a key repeated in
    /// the batch ends at its last position). Memtable-only in disk mode:
    /// nothing reads the position a key replaces, so ingest probes no run.
    pub fn insert_batch(&mut self, items: &[(IdKey, u64)]) {
        match self {
            LabelStore::Ram(ix) => {
                for &(k, p) in items {
                    ix.insert(k, p);
                }
            }
            LabelStore::Disk(ix) => ix.insert_batch(items),
        }
    }

    /// Called after a manifest is published, with the store's committed
    /// entry count. The disk index flushes here (never earlier: a
    /// crash-stopped commit must not leave an index ahead of the
    /// manifest); the RAM index has nothing to do.
    pub fn post_commit(&mut self, n_entries: u64) -> io::Result<()> {
        match self {
            LabelStore::Ram(_) => Ok(()),
            LabelStore::Disk(ix) => ix.post_commit(n_entries),
        }
    }

    /// Index entries held in RAM: the whole map in `Ram` mode, the
    /// unflushed memtable in `Disk` mode.
    pub fn resident_entries(&self) -> usize {
        match self {
            LabelStore::Ram(ix) => ix.len(),
            LabelStore::Disk(ix) => ix.resident_entries(),
        }
    }

    /// The disk index, when the store runs one.
    pub fn as_disk(&self) -> Option<&DiskLabelIndex> {
        match self {
            LabelStore::Ram(_) => None,
            LabelStore::Disk(ix) => Some(ix),
        }
    }

    pub fn mode(&self) -> LabelIndexMode {
        match self {
            LabelStore::Ram(_) => LabelIndexMode::Ram,
            LabelStore::Disk(_) => LabelIndexMode::Disk,
        }
    }
}
