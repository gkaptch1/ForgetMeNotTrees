//! Tiered filter store: per-node filter artifacts keyed by
//! creation-order record index, written append-only during `persist_node`'s
//! child-first walk and truncated by recovery to the manifest's lengths.
//!
//! Three artifact kinds, selected per level by [`TierPolicy`]:
//!   * EF anchors (`filters/ef/L{level}.dat` + `.idx`) — the node's sorted
//!     set-bit indices in the frozen Elias-Fano wire format; `.idx` holds
//!     one u64 LE END offset per record (record r's blob spans
//!     `[idx[r-1], idx[r])`, with an implicit leading 0).
//!   * Chunk-tree caches (`filters/cc/L{level}.dat`) — fixed-size zero-mode
//!     deep caches (`compute_chunk_tree_cache_sparse_deep` layout) at the
//!     level's skip.
//!   * Dense band (`filters/dense/L{level}.dat`) — fixed-size records of
//!     the raw `2^m/8` filter bytes followed by the dense-skip deep cache;
//!     pinned in RAM at serve time by the prover.
//!
//! Saturated nodes (canonical `saturated_bloom_root`) store an EMPTY anchor
//! blob and zeroed cc/dense records: provers branch on the canonical root
//! before ever consulting filter artifacts, so the records only exist to
//! keep record indices aligned with the node-meta files.

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use dashmap::DashMap;

use crate::bloom::SimpleBloom;

use super::open_rw;

/// Which filter artifacts each level gets. Levels below `ef_min_level()`
/// store nothing (their filters are recomputed from leaf runs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierPolicy {
    /// Levels that persist an EF anchor (sorted ascending).
    pub anchor_levels: Vec<u32>,
    /// Chunk-tree caches for levels in `[cc_min_level, dense_min_level)`.
    pub cc_min_level: u32,
    /// Dense filter + deep cache for levels `>= dense_min_level`.
    pub dense_min_level: u32,
    /// `(min_level_inclusive, skip)` pairs, ascending by level; a level's
    /// cc skip is the entry with the greatest `min_level <= level`.
    pub cc_skips: Vec<(u32, u32)>,
    /// Deep-cache skip for the dense band.
    pub dense_skip: u32,
    /// The highest level that can hold any artifact: bucket height, because
    /// no node above it carries a filter to derive one from.
    ///
    /// NOT part of a spec string and not a tuning knob — it is derived from
    /// `bucket_leaves` by [`clamped_to_bucket`](Self::clamped_to_bucket),
    /// which the store applies at open. Every predicate below is gated by
    /// it, so a policy naming levels above bucket height simply stores
    /// nothing there rather than being refused: one spec can then describe
    /// a family of stores whose buckets differ, and a level that goes out
    /// of range does so silently in the one way that is always safe.
    ///
    /// `u32::MAX` until the store applies a bucket, so a freshly parsed
    /// policy describes what it says.
    pub max_filter_level: u32,
}

impl TierPolicy {
    /// The 2^31 / m=30 design-point tiers: `graded:0,8,10/0:10,8:8,10:5/10:5`.
    ///
    /// Every level is at or below the design point's bucket height of 11
    /// (`--bucket-leaves 2048`), which is the constraint that reshaped this:
    /// the previous version reached level 24, and since no node above bucket
    /// height carries a filter, everything it named from 12 up described
    /// storage that cannot exist. Anchors at 0, 8 and 10 with the gap levels
    /// served by unions of lower anchors; cc skips deepening as the levels
    /// shallow (10 at level 0, 8 from 8, 5 from 10) because a chunk cache is
    /// level-sized however few bits it holds; dense band from 10.
    pub fn design_point() -> Self {
        TierPolicy {
            anchor_levels: vec![0, 8, 10],
            cc_min_level: 0,
            dense_min_level: 10,
            cc_skips: vec![(0, 10), (8, 8), (10, 5)],
            dense_skip: 5,
            max_filter_level: u32::MAX,
        }
    }

    /// Small-scale policy for differential tests: anchor + cache every
    /// level from `min` up, dense band from `dense_min`.
    pub fn full_coverage(min: u32, dense_min: u32, skip: u32) -> Self {
        TierPolicy {
            anchor_levels: (min..dense_min).collect(),
            cc_min_level: min,
            dense_min_level: dense_min,
            cc_skips: vec![(min, skip)],
            dense_skip: skip,
            max_filter_level: u32::MAX,
        }
    }

    /// This policy with its ceiling set to the bucket height `bucket_leaves`
    /// implies — what the store applies at open.
    ///
    /// The dense band has no upper bound of its own (`is_dense` is
    /// `level >= dense_min_level`), so without this a policy would claim
    /// every level above its floor, including the bare ones where there is
    /// no filter to build an artifact from.
    pub fn clamped_to_bucket(mut self, bucket_leaves: u64) -> Self {
        self.max_filter_level = bucket_leaves.trailing_zeros();
        self
    }

    /// Does this policy store anything at all, given its ceiling? A policy
    /// whose every floor sits above bucket height describes a store with no
    /// filter artifacts, which is almost never what was meant.
    pub fn stores_anything(&self) -> bool {
        (0..=self.max_filter_level)
            .any(|l| self.has_anchor(l) || self.has_cc(l) || self.is_dense(l))
    }

    pub fn has_anchor(&self, level: u32) -> bool {
        level <= self.max_filter_level && self.anchor_levels.binary_search(&level).is_ok()
    }

    pub fn has_cc(&self, level: u32) -> bool {
        level <= self.max_filter_level
            && level >= self.cc_min_level
            && level < self.dense_min_level
    }

    pub fn is_dense(&self, level: u32) -> bool {
        level <= self.max_filter_level && level >= self.dense_min_level
    }

    /// Skip for a cc-tier level; `None` if the level has no cc.
    pub fn cc_skip(&self, level: u32) -> Option<u32> {
        if !self.has_cc(level) {
            return None;
        }
        self.cc_skips
            .iter()
            .rev()
            .find(|&&(min, _)| level >= min)
            .map(|&(_, skip)| skip)
    }

    /// The greatest anchor level `<= level`, if any — the level whose
    /// anchors cover a node's subtree for bit tests / window extraction.
    pub fn covering_anchor_level(&self, level: u32) -> Option<u32> {
        let ceiling = level.min(self.max_filter_level);
        self.anchor_levels.iter().rev().find(|&&a| a <= ceiling).copied()
    }

    /// Parse a tier spec:
    ///
    /// * `none` — no filter artifacts (metas-only store);
    /// * `design` — [`design_point`](Self::design_point);
    /// * `full:MIN:DENSE:SKIP` — [`full_coverage`](Self::full_coverage);
    /// * `bands:ANCHOR:CC:DENSE:SKIP` — anchors from `ANCHOR`, chunk
    ///   caches from `CC`, dense band from `DENSE`. Separating the anchor
    ///   and cc floors is what makes a low `min_meta_level` affordable:
    ///   anchors at a low level are a few hundred bytes per node, while a
    ///   chunk cache is level-sized regardless of how few bits it holds.
    /// * `graded:ANCHORS/CC_SKIPS/DENSE:SKIP` — the fully general form:
    ///   a sparse anchor list and per-band cc skips, e.g.
    ///   `graded:6,10,13,16,19,22/13:10,17:8,20:5/24:5`. `bands` puts an
    ///   anchor at EVERY level in its range and one skip on the whole cc
    ///   band, which is exactly what does not scale to 2^31 (anchors at
    ///   18 levels, 1 MB cc records from level 13); sparse anchors and
    ///   deeper skips at shallower levels are how the design point fits.
    pub fn parse_spec(spec: &str) -> Result<Option<TierPolicy>, String> {
        let nums = |rest: &str, want: usize| -> Result<Vec<u32>, String> {
            let parts: Vec<&str> = rest.split(':').collect();
            if parts.len() != want {
                return Err(format!("`{spec}`: expected {want} numbers"));
            }
            parts
                .iter()
                .map(|s| s.parse::<u32>().map_err(|e| format!("bad tier number `{s}`: {e}")))
                .collect()
        };
        match spec {
            "none" => Ok(None),
            "design" => Ok(Some(TierPolicy::design_point())),
            _ if spec.starts_with("full:") => {
                let p = nums(&spec[5..], 3)?;
                Ok(Some(TierPolicy::full_coverage(p[0], p[1], p[2])))
            }
            _ if spec.starts_with("bands:") => {
                let p = nums(&spec[6..], 4)?;
                let (anchor, cc, dense, skip) = (p[0], p[1], p[2], p[3]);
                if anchor > cc || cc > dense {
                    return Err(format!("`{spec}`: need ANCHOR <= CC <= DENSE"));
                }
                Ok(Some(TierPolicy {
                    anchor_levels: (anchor..dense).collect(),
                    cc_min_level: cc,
                    dense_min_level: dense,
                    cc_skips: vec![(cc, skip)],
                    dense_skip: skip,
                    max_filter_level: u32::MAX,
                }))
            }
            _ if spec.starts_with("graded:") => {
                let one = |s: &str| -> Result<u32, String> {
                    s.parse::<u32>().map_err(|e| format!("`{spec}`: bad tier number `{s}`: {e}"))
                };
                let pair = |s: &str| -> Result<(u32, u32), String> {
                    let (l, k) = s
                        .split_once(':')
                        .ok_or_else(|| format!("`{spec}`: `{s}` is not LEVEL:SKIP"))?;
                    Ok((one(l)?, one(k)?))
                };
                let parts: Vec<&str> = spec[7..].split('/').collect();
                if parts.len() != 3 {
                    return Err(format!("`{spec}`: expected ANCHORS/CC_SKIPS/DENSE:SKIP"));
                }
                let anchor_levels: Vec<u32> =
                    parts[0].split(',').map(one).collect::<Result<_, _>>()?;
                let cc_skips: Vec<(u32, u32)> =
                    parts[1].split(',').map(pair).collect::<Result<_, _>>()?;
                let (dense_min_level, dense_skip) = pair(parts[2])?;
                if !anchor_levels.windows(2).all(|w| w[0] < w[1]) {
                    return Err(format!("`{spec}`: anchor levels must be strictly ascending"));
                }
                if !cc_skips.windows(2).all(|w| w[0].0 < w[1].0) {
                    return Err(format!("`{spec}`: cc skip levels must be strictly ascending"));
                }
                let (Some(&anchor), Some(&(cc, _))) = (anchor_levels.first(), cc_skips.first())
                else {
                    return Err(format!("`{spec}`: need at least one anchor and one cc skip"));
                };
                if anchor > cc || cc > dense_min_level {
                    return Err(format!("`{spec}`: need ANCHOR <= CC <= DENSE"));
                }
                // Anchors and cc skips may sit AT the dense floor, not just
                // below it. The design point does exactly that
                // (`graded:0,8,10/0:10,8:8,10:5/10:5`): an anchor at the
                // dense floor is what serves windowed extraction there, and
                // a cc skip at it is simply shadowed by `dense_skip`. Above
                // the floor they would be, since `has_cc` stops at
                // `dense_min_level` — so that is still refused.
                if let Some(&a) = anchor_levels.last() {
                    if a > dense_min_level {
                        return Err(format!(
                            "`{spec}`: anchor level {a} is above the dense floor {dense_min_level}"
                        ));
                    }
                }
                if let Some(&(l, _)) = cc_skips.last() {
                    if l > dense_min_level {
                        return Err(format!(
                            "`{spec}`: cc skip level {l} is above the dense floor \
                             {dense_min_level}, where `has_cc` is already false"
                        ));
                    }
                }
                Ok(Some(TierPolicy {
                    anchor_levels,
                    cc_min_level: cc,
                    dense_min_level,
                    cc_skips,
                    dense_skip,
                    max_filter_level: u32::MAX,
                }))
            }
            other => Err(format!("unknown tier spec `{other}`")),
        }
    }
}

/// Byte size of a zero-mode deep cache at `skip` for a `2^m`-bit filter.
pub fn cc_record_bytes(m: u32, lam: u32, skip: u32) -> usize {
    let l = ((1usize << m) / lam as usize).trailing_zeros();
    let eff = skip.min(l);
    ((1usize << (l - eff + 1)) - 1) * 32
}

/// Byte size of a dense-band record: raw filter + deep cache.
pub fn dense_record_bytes(m: u32, lam: u32, dense_skip: u32) -> usize {
    (1usize << m) / 8 + cc_record_bytes(m, lam, dense_skip)
}

// ---------------------------------------------------------------------------
// Per-level file primitives
// ---------------------------------------------------------------------------

/// Variable-length blob store: `.dat` (concatenated blobs) + `.idx`
/// (u64 LE end-offset per record). Shared with the path-index stores
/// (`runs/`) — hence `pub(crate)`.
pub(crate) struct BlobLevel {
    dat: File,
    idx: File,
    n_records: u64,
    dat_bytes: u64,
}

impl BlobLevel {
    /// Open, self-healing torn tails: a partial trailing idx entry is
    /// dropped, and records whose blobs extend past the real `.dat` length
    /// are dropped (a crash mid-append can persist idx pages ahead of dat
    /// pages — nothing torn was committed; the manifest-driven
    /// `truncate_to` enforces the committed counts afterwards and treats a
    /// SHORT store as corruption).
    pub(crate) fn open(dat_path: &Path, idx_path: &Path) -> io::Result<Self> {
        let dat = open_rw(dat_path)?;
        let idx = open_rw(idx_path)?;
        let idx_len = idx.metadata()?.len();
        let mut n_records = idx_len / 8; // floor: drops a torn tail entry
        let real_dat = dat.metadata()?.len();
        let end_of = |n: u64| -> io::Result<u64> {
            if n == 0 {
                return Ok(0);
            }
            let mut buf = [0u8; 8];
            idx.read_exact_at(&mut buf, (n - 1) * 8)?;
            Ok(u64::from_le_bytes(buf))
        };
        while n_records > 0 && end_of(n_records)? > real_dat {
            n_records -= 1;
        }
        let dat_bytes = end_of(n_records)?;
        idx.set_len(n_records * 8)?;
        dat.set_len(dat_bytes)?;
        Ok(BlobLevel { dat, idx, n_records, dat_bytes })
    }

    pub(crate) fn len(&self) -> u64 {
        self.n_records
    }

    pub(crate) fn append(&mut self, blob: &[u8]) -> io::Result<u64> {
        let rec = self.n_records;
        self.dat.write_all_at(blob, self.dat_bytes)?;
        self.dat_bytes += blob.len() as u64;
        self.idx.write_all_at(&self.dat_bytes.to_le_bytes(), rec * 8)?;
        self.n_records += 1;
        Ok(rec)
    }

    pub(crate) fn read(&self, rec: u64) -> io::Result<Vec<u8>> {
        if rec >= self.n_records {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("blob record {rec} out of range ({} records)", self.n_records),
            ));
        }
        let start = if rec == 0 {
            0
        } else {
            let mut buf = [0u8; 8];
            self.idx.read_exact_at(&mut buf, (rec - 1) * 8)?;
            u64::from_le_bytes(buf)
        };
        let mut buf = [0u8; 8];
        self.idx.read_exact_at(&mut buf, rec * 8)?;
        let end = u64::from_le_bytes(buf);
        let mut blob = vec![0u8; (end - start) as usize];
        self.dat.read_exact_at(&mut blob, start)?;
        Ok(blob)
    }

    pub(crate) fn truncate_records(&mut self, n: u64) -> io::Result<()> {
        if n > self.n_records {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "blob store shorter than committed",
            ));
        }
        let dat_bytes = if n == 0 {
            0
        } else {
            let mut buf = [0u8; 8];
            self.idx.read_exact_at(&mut buf, (n - 1) * 8)?;
            u64::from_le_bytes(buf)
        };
        self.idx.set_len(n * 8)?;
        self.dat.set_len(dat_bytes)?;
        self.n_records = n;
        self.dat_bytes = dat_bytes;
        Ok(())
    }

    pub(crate) fn sync(&self) -> io::Result<()> {
        self.dat.sync_data()?;
        self.idx.sync_data()
    }
}

/// Fixed-record store. Shared with the path-index stores (`parents/`) —
/// hence `pub(crate)`.
pub(crate) struct FixedLevel {
    file: File,
    record_len: usize,
    n_records: u64,
}

impl FixedLevel {
    /// Open, self-healing a torn tail (partial trailing record dropped;
    /// the manifest-driven `truncate_to` enforces committed counts).
    pub(crate) fn open(path: &Path, record_len: usize) -> io::Result<Self> {
        let file = open_rw(path)?;
        let len = file.metadata()?.len();
        let n_records = len / record_len as u64;
        file.set_len(n_records * record_len as u64)?;
        Ok(FixedLevel { file, record_len, n_records })
    }

    pub(crate) fn len(&self) -> u64 {
        self.n_records
    }

    /// Write `record` at an existing record index (path-index backfills).
    pub(crate) fn write_at(&mut self, rec: u64, record: &[u8]) -> io::Result<()> {
        debug_assert_eq!(record.len(), self.record_len);
        if rec >= self.n_records {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("fixed record {rec} out of range ({} records)", self.n_records),
            ));
        }
        self.file.write_all_at(record, rec * self.record_len as u64)
    }

    pub(crate) fn append(&mut self, record: &[u8]) -> io::Result<u64> {
        debug_assert_eq!(record.len(), self.record_len);
        let rec = self.n_records;
        self.file.write_all_at(record, rec * self.record_len as u64)?;
        self.n_records += 1;
        Ok(rec)
    }

    pub(crate) fn read(&self, rec: u64) -> io::Result<Vec<u8>> {
        if rec >= self.n_records {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("fixed record {rec} out of range ({} records)", self.n_records),
            ));
        }
        let mut buf = vec![0u8; self.record_len];
        self.file.read_exact_at(&mut buf, rec * self.record_len as u64)?;
        Ok(buf)
    }

    pub(crate) fn truncate_records(&mut self, n: u64) -> io::Result<()> {
        if n > self.n_records {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "fixed store shorter than committed",
            ));
        }
        self.file.set_len(n * self.record_len as u64)?;
        self.n_records = n;
        Ok(())
    }

    pub(crate) fn sync(&self) -> io::Result<()> {
        self.file.sync_data()
    }
}

// ---------------------------------------------------------------------------
// FilterStore
// ---------------------------------------------------------------------------

/// Committed per-level record counts, carried by the manifest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FilterCounts {
    /// level → (n_records, dat_bytes) for EF anchors.
    pub ef: BTreeMap<u32, (u64, u64)>,
    /// level → n_records for chunk caches.
    pub cc: BTreeMap<u32, u64>,
    /// level → n_records for the dense band.
    pub dense: BTreeMap<u32, u64>,
}

/// Seek-sample interval for anchor skip indexes (values per sample) — the
/// argument to `ef_build_samples` / the seeded EF queries.
pub const ANCHOR_SAMPLE_EVERY: usize = 4096;

pub struct FilterStore {
    dir: PathBuf,
    m: u32,
    k: u32,
    lam: u32,
    policy: TierPolicy,
    ef: BTreeMap<u32, BlobLevel>,
    /// Seek samples parallel to `ef` (record-aligned; raw u32 LE values).
    skp: BTreeMap<u32, BlobLevel>,
    cc: BTreeMap<u32, FixedLevel>,
    dense: BTreeMap<u32, FixedLevel>,
    /// Decoded artifacts held in RAM for the serving path.
    cache: ArtifactCache,
}

/// A dense-band node's filter, decoded once: the raw bits as a
/// [`SimpleBloom`] plus its deep chunk cache.
pub struct DenseArtifact {
    pub bloom: SimpleBloom,
    pub cache: Vec<[u8; 32]>,
}

/// An EF anchor blob with its seek samples.
pub type AnchorArtifact = (Vec<u8>, Vec<u32>);

/// A node's filter derived from its descendant anchors: the union of
/// their set-bit indices plus a deep chunk cache built over them. Levels
/// with anchors but no stored chunk cache need this, and deriving it is
/// the dominant per-node cost there — so it is cached like a stored
/// artifact. Immutable for the same reason the anchors are.
pub struct SparseArtifact {
    pub indices: Vec<u32>,
    pub cache: Vec<[u8; 32]>,
}

/// Decoded filter artifacts shared by every reader of one store.
///
/// The design point's RAM budget pins the dense band and the chunk caches — at
/// the 2^31 design point a single dense record is 16 MiB, so re-reading
/// and re-decoding one per covering node per request is not a tuning
/// detail but the difference between serving and not. Entries are keyed
/// by `(level, record)`, which is stable for the life of a `FilterStore`:
/// artifact records are append-only and immutable, and the one way an
/// index can be reused — crash, recovery truncation, re-commit — happens
/// during `open`, which builds a fresh store with an empty cache. Only
/// the serving-path `*_artifact` readers populate it; the raw `read_*`
/// methods used by replay verification stay uncached.
///
/// Bounded by decoded bytes and evicted second-chance (CLOCK), like
/// [`SubBandCache`](super::pipeline::SubBandCache): a hit sets the entry's
/// reference bit and an overflow sweep keeps the referenced entries. The
/// three maps are swept together, since they share one byte budget.
///
/// There is no single-flight: two readers that miss one key at once both
/// decode it, and the second insert replaces the first. [`insert`]
/// uncharges the replaced slot so the byte total tracks what the maps
/// hold; `replaced` counts how often that happened.
///
/// [`insert`]: ArtifactCache::insert
#[derive(Default)]
struct ArtifactCache {
    dense: DashMap<(u32, u64), Slot<DenseArtifact>>,
    cc: DashMap<(u32, u64), Slot<Vec<[u8; 32]>>>,
    anchors: DashMap<(u32, u64), Slot<AnchorArtifact>>,
    sparse: DashMap<(u32, u64), Slot<SparseArtifact>>,
    bytes: AtomicUsize,
    cap_bytes: usize,
    hits: AtomicU64,
    misses: AtomicU64,
    /// Eviction sweeps, i.e. charges that crossed the cap.
    sweeps: AtomicU64,
    /// Inserts that found the key already present (a raced miss).
    replaced: AtomicU64,
}

/// Monotone [`ArtifactCache`] counters since the store was opened —
/// [`FilterStore::clear_cache`] does not reset them. A benchmark reads
/// them before and after a cell and reports the difference.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArtifactCacheCounters {
    pub hits: u64,
    pub misses: u64,
    pub sweeps: u64,
    pub replaced: u64,
}

impl ArtifactCacheCounters {
    /// What happened between `start` and `self`.
    pub fn since(&self, start: &Self) -> Self {
        ArtifactCacheCounters {
            hits: self.hits.saturating_sub(start.hits),
            misses: self.misses.saturating_sub(start.misses),
            sweeps: self.sweeps.saturating_sub(start.sweeps),
            replaced: self.replaced.saturating_sub(start.replaced),
        }
    }

    /// Hits over lookups; `None` before any lookup.
    pub fn hit_rate(&self) -> Option<f64> {
        let total = self.hits + self.misses;
        (total > 0).then(|| self.hits as f64 / total as f64)
    }
}

/// A cached artifact with its size and CLOCK reference bit.
struct Slot<T> {
    val: Arc<T>,
    bytes: usize,
    used: AtomicBool,
}

impl<T> Slot<T> {
    fn new(val: Arc<T>, bytes: usize) -> Self {
        Slot { val, bytes, used: AtomicBool::new(true) }
    }

    fn hit(&self) -> Arc<T> {
        self.used.store(true, Ordering::Relaxed);
        Arc::clone(&self.val)
    }
}

/// Keep referenced entries, clear their bits, and total what survives.
fn sweep<K: std::hash::Hash + Eq + Clone, T>(map: &DashMap<K, Slot<T>>) -> usize {
    map.retain(|_, s| s.used.swap(false, Ordering::Relaxed));
    map.iter().map(|s| s.bytes).sum()
}

impl ArtifactCache {
    fn new(cap_bytes: usize) -> Self {
        ArtifactCache { cap_bytes, ..Default::default() }
    }

    /// Account `added` bytes, sweeping if that crosses the cap.
    fn charge(&self, added: usize) {
        if self.cap_bytes == 0 {
            return;
        }
        if self.bytes.fetch_add(added, Ordering::Relaxed) + added > self.cap_bytes {
            self.sweeps.fetch_add(1, Ordering::Relaxed);
            let kept =
                sweep(&self.dense) + sweep(&self.cc) + sweep(&self.anchors) + sweep(&self.sparse);
            self.bytes.store(kept, Ordering::Relaxed);
            if kept > self.cap_bytes {
                // Everything was hot — drop half by key parity.
                self.dense.retain(|k, _| k.1 & 1 == 0);
                self.cc.retain(|k, _| k.1 & 1 == 0);
                self.anchors.retain(|k, _| k.1 & 1 == 0);
                self.sparse.retain(|k, _| k.1 & 1 == 0);
                let left: usize = self.dense.iter().map(|s| s.bytes).sum::<usize>()
                    + self.cc.iter().map(|s| s.bytes).sum::<usize>()
                    + self.anchors.iter().map(|s| s.bytes).sum::<usize>()
                    + self.sparse.iter().map(|s| s.bytes).sum::<usize>();
                self.bytes.store(left, Ordering::Relaxed);
            }
        }
    }

    fn enabled(&self) -> bool {
        self.cap_bytes > 0
    }

    /// Cache a freshly decoded artifact and charge for it — every reader
    /// inserts through here. A replaced slot (two misses on one key raced
    /// and both decoded) is uncharged first; charging both made the total
    /// run ahead of the maps and fired eviction sweeps early. Saturating,
    /// because a concurrent sweep may already have stored a recount that
    /// excludes the old slot; the next sweep recounts anyway.
    fn insert<T>(
        &self,
        map: &DashMap<(u32, u64), Slot<T>>,
        key: (u32, u64),
        val: Arc<T>,
        bytes: usize,
    ) {
        if let Some(old) = map.insert(key, Slot::new(val, bytes)) {
            let _ = self.bytes.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |b| {
                Some(b.saturating_sub(old.bytes))
            });
            self.replaced.fetch_add(1, Ordering::Relaxed);
        }
        self.charge(bytes);
    }

    /// Count one lookup in `map` and return the cached value on a hit.
    fn lookup<T>(&self, map: &DashMap<(u32, u64), Slot<T>>, key: (u32, u64)) -> Option<Arc<T>> {
        match map.get(&key) {
            Some(s) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                Some(s.hit())
            }
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    fn counters(&self) -> ArtifactCacheCounters {
        ArtifactCacheCounters {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            sweeps: self.sweeps.load(Ordering::Relaxed),
            replaced: self.replaced.load(Ordering::Relaxed),
        }
    }
}

impl FilterStore {
    pub fn open(
        dir: &Path,
        m: u32,
        k: u32,
        lam: u32,
        policy: TierPolicy,
        cache_bytes: usize,
    ) -> io::Result<Self> {
        for sub in ["filters/ef", "filters/cc", "filters/dense"] {
            std::fs::create_dir_all(dir.join(sub))?;
        }
        let mut store = FilterStore {
            dir: dir.to_path_buf(),
            m,
            k,
            lam,
            policy,
            cache: ArtifactCache::new(cache_bytes),
            ef: BTreeMap::new(),
            skp: BTreeMap::new(),
            cc: BTreeMap::new(),
            dense: BTreeMap::new(),
        };
        // Discover existing level files.
        for (sub, kind) in [("filters/ef", 0u8), ("filters/cc", 1), ("filters/dense", 2)] {
            for entry in std::fs::read_dir(store.dir.join(sub))? {
                let entry = entry?;
                let name = entry.file_name().to_string_lossy().into_owned();
                let Some(level) = name
                    .strip_prefix('L')
                    .and_then(|s| s.strip_suffix(".dat"))
                    .and_then(|s| s.parse::<u32>().ok())
                else {
                    continue;
                };
                match kind {
                    0 => {
                        store.open_ef_level(level)?;
                        store.open_skp_level(level)?;
                    }
                    1 => {
                        store.open_cc_level(level)?;
                    }
                    _ => {
                        store.open_dense_level(level)?;
                    }
                }
            }
        }
        Ok(store)
    }

    pub fn policy(&self) -> &TierPolicy {
        &self.policy
    }

    fn open_ef_level(&mut self, level: u32) -> io::Result<&mut BlobLevel> {
        if !self.ef.contains_key(&level) {
            let dat = self.dir.join(format!("filters/ef/L{level}.dat"));
            let idx = self.dir.join(format!("filters/ef/L{level}.idx"));
            self.ef.insert(level, BlobLevel::open(&dat, &idx)?);
        }
        Ok(self.ef.get_mut(&level).unwrap())
    }

    fn open_skp_level(&mut self, level: u32) -> io::Result<&mut BlobLevel> {
        if !self.skp.contains_key(&level) {
            let dat = self.dir.join(format!("filters/ef/L{level}.skp"));
            let idx = self.dir.join(format!("filters/ef/L{level}.skpidx"));
            self.skp.insert(level, BlobLevel::open(&dat, &idx)?);
        }
        Ok(self.skp.get_mut(&level).unwrap())
    }

    fn open_cc_level(&mut self, level: u32) -> io::Result<&mut FixedLevel> {
        if !self.cc.contains_key(&level) {
            let skip = self.policy.cc_skip(level).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("cc file exists for level {level} outside the cc tier"),
                )
            })?;
            let path = self.dir.join(format!("filters/cc/L{level}.dat"));
            let rec_len = cc_record_bytes(self.m, self.lam, skip);
            self.cc.insert(level, FixedLevel::open(&path, rec_len)?);
        }
        Ok(self.cc.get_mut(&level).unwrap())
    }

    fn open_dense_level(&mut self, level: u32) -> io::Result<&mut FixedLevel> {
        if !self.dense.contains_key(&level) {
            let path = self.dir.join(format!("filters/dense/L{level}.dat"));
            let rec_len = dense_record_bytes(self.m, self.lam, self.policy.dense_skip);
            self.dense.insert(level, FixedLevel::open(&path, rec_len)?);
        }
        Ok(self.dense.get_mut(&level).unwrap())
    }

    /// Persist the filter artifacts for a node at `(level, rec)` whose
    /// sorted set-bit indices are `indices`. Must be called exactly once
    /// per node-meta append, in the same order (record alignment).
    /// `saturated` marks canonical-root nodes: their artifacts are
    /// placeholders (never read by provers).
    /// Does any tier persist an artifact at this level?
    pub fn stores_level(&self, level: u32) -> bool {
        self.policy.has_anchor(level)
            || self.policy.cc_skip(level).is_some()
            || self.policy.is_dense(level)
    }

    /// Compute the tier artifacts for a node's `indices` at `level`.
    /// Returns `((anchor_blob, samples_bytes), cc_bytes, dense_bytes)`,
    /// each `None` where the tier does not apply.
    #[allow(clippy::type_complexity)]
    fn build_artifacts(
        &self,
        level: u32,
        indices: &[u32],
        saturated: bool,
    ) -> (Option<(Vec<u8>, Vec<u8>)>, Option<Vec<u8>>, Option<Vec<u8>>) {
        let (m, k, lam) = (self.m, self.k, self.lam);
        let anchor = if self.policy.has_anchor(level) {
            if saturated {
                Some((Vec::new(), Vec::new()))
            } else {
                let blob = crate::ef::elias_fano_encode(indices, crate::ef::ef_universe(m));
                let samples = crate::ef::ef_build_samples(indices, ANCHOR_SAMPLE_EVERY);
                let mut sample_bytes = Vec::with_capacity(samples.len() * 4);
                for v in samples {
                    sample_bytes.extend_from_slice(&v.to_le_bytes());
                }
                Some((blob, sample_bytes))
            }
        } else {
            None
        };
        let cc = self.build_cc_record(level, indices, saturated);
        let dense = if self.policy.is_dense(level) {
            let dense_skip = self.policy.dense_skip;
            Some(if saturated {
                vec![0u8; dense_record_bytes(m, lam, dense_skip)]
            } else {
                let bloom = crate::bloom::SimpleBloom::from_sparse(indices, m, k, lam);
                let cache = bloom.compute_chunk_tree_cache(dense_skip);
                let mut rec_bytes = bloom.bits;
                rec_bytes.extend_from_slice(&flatten_cache(&cache));
                rec_bytes
            })
        } else {
            None
        };
        (anchor, cc, dense)
    }

    /// The cc-tier record for a node's indices — the exact bytes
    /// [`append_node`](Self::append_node) writes at a cc level, `None`
    /// outside the cc tier. Public for the backfill surgery
    /// ([`crate::store::backfill`]): sharing this code is what makes a
    /// backfilled record byte-identical to a natively ingested one by
    /// construction rather than by re-derivation.
    pub fn build_cc_record(
        &self,
        level: u32,
        indices: &[u32],
        saturated: bool,
    ) -> Option<Vec<u8>> {
        let skip = self.policy.cc_skip(level)?;
        Some(if saturated {
            vec![0u8; cc_record_bytes(self.m, self.lam, skip)]
        } else {
            let cache = crate::bloom::compute_chunk_tree_cache_sparse_deep(
                indices, self.m, self.lam, skip,
            );
            flatten_cache(&cache)
        })
    }

    /// Append a pre-built cc record (the backfill path). `rec` must be the
    /// next record — cc files are creation-ordered, aligned with the node
    /// metas, exactly as [`append_node`](Self::append_node) keeps them.
    pub fn append_cc_record(&mut self, level: u32, rec: u64, record: &[u8]) -> io::Result<()> {
        let got = self.open_cc_level(level)?.append(record)?;
        check_rec(level, "cc", got, rec)
    }

    /// Records currently in the cc file at `level` (0 for a fresh file).
    /// Opens (creating if absent) the level file, so only call for levels
    /// the policy actually gives a cc tier.
    pub fn cc_len(&mut self, level: u32) -> io::Result<u64> {
        Ok(self.open_cc_level(level)?.len())
    }

    pub fn append_node(
        &mut self,
        level: u32,
        rec: u64,
        indices: &[u32],
        saturated: bool,
    ) -> io::Result<()> {
        let (anchor, cc, dense) = self.build_artifacts(level, indices, saturated);
        if let Some((blob, sample_bytes)) = anchor {
            let got = self.open_ef_level(level)?.append(&blob)?;
            check_rec(level, "ef", got, rec)?;
            let got = self.open_skp_level(level)?.append(&sample_bytes)?;
            check_rec(level, "skp", got, rec)?;
        }
        if let Some(record) = cc {
            let got = self.open_cc_level(level)?.append(&record)?;
            check_rec(level, "cc", got, rec)?;
        }
        if let Some(record) = dense {
            let got = self.open_dense_level(level)?.append(&record)?;
            check_rec(level, "dense", got, rec)?;
        }
        Ok(())
    }

    /// Recompute the node's artifacts and byte-compare against the stored
    /// records (open-replay verification).
    pub fn verify_node(
        &mut self,
        level: u32,
        rec: u64,
        indices: &[u32],
        saturated: bool,
    ) -> io::Result<()> {
        let (anchor, cc, dense) = self.build_artifacts(level, indices, saturated);
        let mismatch = |kind: &str| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("replayed {kind} artifact at level {level} record {rec} differs from disk"),
            )
        };
        if let Some((blob, sample_bytes)) = anchor {
            if self.open_ef_level(level)?.read(rec)? != blob {
                return Err(mismatch("ef"));
            }
            if self.open_skp_level(level)?.read(rec)? != sample_bytes {
                return Err(mismatch("skp"));
            }
        }
        if let Some(record) = cc {
            if self.open_cc_level(level)?.read(rec)? != record {
                return Err(mismatch("cc"));
            }
        }
        if let Some(record) = dense {
            if self.open_dense_level(level)?.read(rec)? != record {
                return Err(mismatch("dense"));
            }
        }
        Ok(())
    }

    /// Read a node's EF anchor blob (empty ⇒ saturated placeholder).
    pub fn read_anchor(&self, level: u32, rec: u64) -> io::Result<Vec<u8>> {
        self.ef
            .get(&level)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, format!("no ef level {level}"))
            })?
            .read(rec)
    }

    /// Read a node's EF anchor blob plus its seek samples.
    pub fn read_anchor_with_samples(
        &self,
        level: u32,
        rec: u64,
    ) -> io::Result<(Vec<u8>, Vec<u32>)> {
        let blob = self.read_anchor(level, rec)?;
        let raw = self
            .skp
            .get(&level)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, format!("no skp level {level}"))
            })?
            .read(rec)?;
        let samples = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Ok((blob, samples))
    }

    /// Read a node's chunk-tree cache as `Vec<[u8; 32]>`.
    pub fn read_cc(&self, level: u32, rec: u64) -> io::Result<Vec<[u8; 32]>> {
        let bytes = self
            .cc
            .get(&level)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, format!("no cc level {level}"))
            })?
            .read(rec)?;
        Ok(unflatten_cache(&bytes))
    }

    /// Read a dense-band node's `(filter_bytes, deep_cache)`.
    pub fn read_dense(&self, level: u32, rec: u64) -> io::Result<(Vec<u8>, Vec<[u8; 32]>)> {
        let bytes = self
            .dense
            .get(&level)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, format!("no dense level {level}"))
            })?
            .read(rec)?;
        let filter_len = (1usize << self.m) / 8;
        let (filter, cache) = bytes.split_at(filter_len);
        Ok((filter.to_vec(), unflatten_cache(cache)))
    }

    // ------------------------------------------------------------------
    // Serving-path readers: decode once, then serve from RAM
    // ------------------------------------------------------------------

    /// A dense-band node's decoded filter + deep cache.
    pub fn dense_artifact(&self, level: u32, rec: u64) -> io::Result<Arc<DenseArtifact>> {
        if let Some(a) = self.cache.lookup(&self.cache.dense, (level, rec)) {
            return Ok(a);
        }
        let (bits, cache) = self.read_dense(level, rec)?;
        let art = Arc::new(DenseArtifact {
            bloom: SimpleBloom::from_bits(bits, self.m, self.k, self.lam),
            cache,
        });
        if self.cache.enabled() {
            let bytes = (1usize << self.m) / 8 + art.cache.len() * 32;
            self.cache.insert(&self.cache.dense, (level, rec), Arc::clone(&art), bytes);
        }
        Ok(art)
    }

    /// A cc-tier node's chunk-tree cache.
    pub fn cc_artifact(&self, level: u32, rec: u64) -> io::Result<Arc<Vec<[u8; 32]>>> {
        if let Some(a) = self.cache.lookup(&self.cache.cc, (level, rec)) {
            return Ok(a);
        }
        let art = Arc::new(self.read_cc(level, rec)?);
        if self.cache.enabled() {
            let bytes = art.len() * 32;
            self.cache.insert(&self.cache.cc, (level, rec), Arc::clone(&art), bytes);
        }
        Ok(art)
    }

    /// An EF anchor blob with its seek samples.
    pub fn anchor_artifact(&self, level: u32, rec: u64) -> io::Result<Arc<AnchorArtifact>> {
        if let Some(a) = self.cache.lookup(&self.cache.anchors, (level, rec)) {
            return Ok(a);
        }
        let art = Arc::new(self.read_anchor_with_samples(level, rec)?);
        if self.cache.enabled() {
            let bytes = art.0.len() + art.1.len() * 4;
            self.cache.insert(&self.cache.anchors, (level, rec), Arc::clone(&art), bytes);
        }
        Ok(art)
    }

    /// A node's anchor-derived filter, built by `build` on a miss. The
    /// caller owns the derivation (it needs the meta walk to find the
    /// covering anchors); this owns the caching.
    pub fn sparse_artifact<F>(
        &self,
        level: u32,
        rec: u64,
        build: F,
    ) -> Result<Arc<SparseArtifact>, crate::fmn::FmnError>
    where
        F: FnOnce() -> Result<SparseArtifact, crate::fmn::FmnError>,
    {
        if let Some(a) = self.cache.lookup(&self.cache.sparse, (level, rec)) {
            return Ok(a);
        }
        let art = Arc::new(build()?);
        if self.cache.enabled() {
            let bytes = art.indices.len() * 4 + art.cache.len() * 32;
            self.cache.insert(&self.cache.sparse, (level, rec), Arc::clone(&art), bytes);
        }
        Ok(art)
    }

    /// Decoded artifact bytes currently held in RAM.
    pub fn cached_bytes(&self) -> usize {
        self.cache.bytes.load(Ordering::Relaxed)
    }

    /// Hits, misses, eviction sweeps and raced inserts of the serving
    /// readers since open. With the cache disabled every read is a miss.
    pub fn cache_counters(&self) -> ArtifactCacheCounters {
        self.cache.counters()
    }

    /// Drop every decoded artifact — what a cold-latency measurement
    /// needs, and the only way back to a just-opened serving state.
    pub fn clear_cache(&self) {
        self.cache.dense.clear();
        self.cache.cc.clear();
        self.cache.anchors.clear();
        self.cache.sparse.clear();
        self.cache.bytes.store(0, Ordering::Relaxed);
    }

    /// Current per-level counts, for the manifest.
    pub fn counts(&self) -> FilterCounts {
        FilterCounts {
            ef: self
                .ef
                .iter()
                .map(|(&l, b)| (l, (b.n_records, b.dat_bytes)))
                .collect(),
            cc: self.cc.iter().map(|(&l, f)| (l, f.n_records)).collect(),
            dense: self.dense.iter().map(|(&l, f)| (l, f.n_records)).collect(),
        }
    }

    /// Truncate every level to the committed counts, deleting levels the
    /// manifest does not list.
    pub fn truncate_to(&mut self, counts: &FilterCounts) -> io::Result<()> {
        // Levels present on disk but absent from the manifest are torn.
        let drop_ef: Vec<u32> =
            self.ef.keys().filter(|l| !counts.ef.contains_key(l)).copied().collect();
        for l in drop_ef {
            self.ef.remove(&l);
            self.skp.remove(&l);
            std::fs::remove_file(self.dir.join(format!("filters/ef/L{l}.dat")))?;
            std::fs::remove_file(self.dir.join(format!("filters/ef/L{l}.idx")))?;
            for f in [format!("filters/ef/L{l}.skp"), format!("filters/ef/L{l}.skpidx")] {
                let p = self.dir.join(f);
                if p.exists() {
                    std::fs::remove_file(p)?;
                }
            }
        }
        let drop_cc: Vec<u32> =
            self.cc.keys().filter(|l| !counts.cc.contains_key(l)).copied().collect();
        for l in drop_cc {
            self.cc.remove(&l);
            std::fs::remove_file(self.dir.join(format!("filters/cc/L{l}.dat")))?;
        }
        let drop_dense: Vec<u32> =
            self.dense.keys().filter(|l| !counts.dense.contains_key(l)).copied().collect();
        for l in drop_dense {
            self.dense.remove(&l);
            std::fs::remove_file(self.dir.join(format!("filters/dense/L{l}.dat")))?;
        }
        for (&level, &(n, _bytes)) in &counts.ef {
            self.open_ef_level(level)?.truncate_records(n)?;
            self.open_skp_level(level)?.truncate_records(n)?;
        }
        for (&level, &n) in &counts.cc {
            self.open_cc_level(level)?.truncate_records(n)?;
        }
        for (&level, &n) in &counts.dense {
            self.open_dense_level(level)?.truncate_records(n)?;
        }
        Ok(())
    }

    pub fn sync_all(&self) -> io::Result<()> {
        for b in self.ef.values().chain(self.skp.values()) {
            b.sync()?;
        }
        for f in self.cc.values().chain(self.dense.values()) {
            f.sync()?;
        }
        Ok(())
    }
}

fn check_rec(level: u32, kind: &str, got: u64, want: u64) -> io::Result<()> {
    if got != want {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{kind} L{level}: appended record {got}, expected {want} (misaligned with node metas)"),
        ));
    }
    Ok(())
}

fn flatten_cache(cache: &[[u8; 32]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(cache.len() * 32);
    for h in cache {
        out.extend_from_slice(h);
    }
    out
}

fn unflatten_cache(bytes: &[u8]) -> Vec<[u8; 32]> {
    debug_assert_eq!(bytes.len() % 32, 0);
    bytes
        .chunks_exact(32)
        .map(|c| {
            let mut h = [0u8; 32];
            h.copy_from_slice(c);
            h
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The whole point of the `graded:` form: it can say what
    /// `design_point()` says, which `bands:` cannot.
    #[test]
    fn graded_spec_expresses_design_point() {
        let parsed = TierPolicy::parse_spec("graded:0,8,10/0:10,8:8,10:5/10:5")
            .expect("parse")
            .expect("some");
        assert_eq!(parsed, TierPolicy::design_point());
    }

    /// The design point has to fit UNDER its own bucket height, or it
    /// describes storage that cannot exist. At `--bucket-leaves 2048`
    /// (height 11) every one of its levels is in range, and each tier is
    /// actually reached.
    #[test]
    fn design_point_fits_under_its_bucket_height() {
        let p = TierPolicy::design_point().clamped_to_bucket(2048);
        assert_eq!(p.max_filter_level, 11);
        assert!(p.stores_anything());
        // Anchors at 0, 8, 10; the levels between are gap levels served by
        // unions of the anchors below them.
        assert!(p.has_anchor(0) && p.has_anchor(8) && p.has_anchor(10));
        assert!(!p.has_anchor(5) && !p.has_anchor(9));
        assert_eq!(p.covering_anchor_level(9), Some(8));
        assert_eq!(p.covering_anchor_level(11), Some(10));
        // cc skips deepen as the levels shallow, and stop at the dense floor.
        assert_eq!(p.cc_skip(0), Some(10));
        assert_eq!(p.cc_skip(7), Some(10));
        assert_eq!(p.cc_skip(8), Some(8));
        assert_eq!(p.cc_skip(9), Some(8));
        assert_eq!(p.cc_skip(10), None, "level 10 is the dense band");
        // Dense from 10 up to bucket height, and nothing above it.
        assert!(p.is_dense(10) && p.is_dense(11));
        assert!(!p.is_dense(12), "nothing is stored above bucket height");
        assert!(!p.has_anchor(12) && !p.has_cc(12));
    }

    /// A tier above bucket height stores nothing rather than being refused:
    /// no node up there carries a filter to build an artifact from, so the
    /// policy's ceiling is the honest way to say it, and one spec can
    /// describe stores whose buckets differ.
    #[test]
    fn levels_above_bucket_height_store_nothing() {
        let spec = TierPolicy::parse_spec("graded:0,8,10/0:10,8:8,10:5/10:5")
            .expect("parse")
            .expect("some");
        // A four-leaf bucket keeps only what sits at or below level 2.
        let tiny = spec.clone().clamped_to_bucket(4);
        assert_eq!(tiny.max_filter_level, 2);
        assert!(tiny.stores_anything(), "the anchor and cc floors are both 0");
        assert!(tiny.has_anchor(0) && !tiny.has_anchor(8));
        assert_eq!(tiny.cc_skip(2), Some(10));
        assert!(!tiny.is_dense(10), "the dense floor is out of range here");
        assert_eq!(tiny.covering_anchor_level(9), Some(0), "gap levels fall back to anchor 0");

        // A policy whose every floor is above the ceiling stores nothing at
        // all — which `StorePipeline::open` refuses, because it is a spec
        // written for a different bucket.
        let lifted = TierPolicy::full_coverage(8, 10, 5).clamped_to_bucket(4);
        assert!(!lifted.stores_anything());
        assert!(TierPolicy::full_coverage(8, 10, 5).clamped_to_bucket(1024).stores_anything());
    }

    /// An unclamped policy describes what its spec says, so that
    /// `stores_anything` and the predicates mean "as written" until a store
    /// binds them to a bucket.
    #[test]
    fn a_parsed_policy_has_no_ceiling_until_a_store_gives_it_one() {
        let p = TierPolicy::parse_spec("full:0:6:3").expect("parse").expect("some");
        assert_eq!(p.max_filter_level, u32::MAX);
        assert!(p.is_dense(1_000_000), "unclamped, the dense band has no top");
        assert!(!p.clone().clamped_to_bucket(64).is_dense(7));
    }

    #[test]
    fn graded_spec_skip_lookup_honors_bands() {
        let p = TierPolicy::parse_spec("graded:6,10,13,16,19,22/13:10,17:8,20:5/24:5")
            .expect("parse")
            .expect("some");
        assert_eq!(p.cc_min_level, 13);
        assert_eq!(p.cc_skip(12), None); // below the cc floor
        assert_eq!(p.cc_skip(13), Some(10));
        assert_eq!(p.cc_skip(16), Some(10));
        assert_eq!(p.cc_skip(17), Some(8));
        assert_eq!(p.cc_skip(19), Some(8));
        assert_eq!(p.cc_skip(20), Some(5));
        assert_eq!(p.cc_skip(23), Some(5));
        assert_eq!(p.cc_skip(24), None); // dense band
        assert!(p.has_anchor(6) && !p.has_anchor(7));
        assert_eq!(p.covering_anchor_level(9), Some(6));
    }

    #[test]
    fn graded_spec_rejects_malformed() {
        for bad in [
            "graded:10,13/13:10",              // missing dense part
            "graded:13,10/13:10/24:5",         // anchors out of order
            "graded:10/17:8,13:10/24:5",       // cc skips out of order
            "graded:10/13:10/24",              // dense without a skip
            "graded:14/13:10/24:5",            // anchor floor above cc floor
            "graded:10/25:10/24:5",            // cc floor above dense
            "graded:10/13:10,25:5/24:5",       // cc entry ABOVE the dense band
            "graded:10,25/13:10/24:5",         // anchor ABOVE the dense band
            "graded:/13:10/24:5",              // empty anchor list
            "graded:10/13:x/24:5",             // non-numeric skip
        ] {
            assert!(TierPolicy::parse_spec(bad).is_err(), "`{bad}` should not parse");
        }
    }

    /// An anchor or a cc skip may sit AT the dense floor — the design point
    /// does — because an anchor there serves windowed extraction and a cc
    /// entry there is simply shadowed by `dense_skip`. Only ABOVE it is
    /// meaningless, since `has_cc` stops at the floor.
    #[test]
    fn graded_spec_allows_anchors_and_cc_at_the_dense_floor() {
        let p = TierPolicy::parse_spec("graded:10,24/13:10,24:5/24:5")
            .expect("parse")
            .expect("some");
        assert!(p.has_anchor(24));
        assert_eq!(p.cc_skip(24), None, "the dense band has no cc, only dense_skip");
        assert_eq!(p.cc_skip(23), Some(10));
    }

    /// Two readers that miss one key both insert it; the bytes must count
    /// the artifact once, or the cache evicts before it is full.
    #[test]
    fn a_raced_insert_is_charged_once() {
        let cache = ArtifactCache::new(1 << 20);
        let art = Arc::new(vec![[0u8; 32]; 4]);
        cache.insert(&cache.cc, (3, 7), Arc::clone(&art), 128);
        cache.insert(&cache.cc, (3, 7), Arc::clone(&art), 128);
        assert_eq!(cache.bytes.load(Ordering::Relaxed), 128, "one artifact's bytes");
        assert_eq!(cache.cc.len(), 1);
        let c = cache.counters();
        assert_eq!((c.replaced, c.sweeps), (1, 0));

        assert!(cache.lookup(&cache.cc, (3, 7)).is_some());
        assert!(cache.lookup(&cache.cc, (3, 8)).is_none());
        let c = cache.counters();
        assert_eq!((c.hits, c.misses), (1, 1));
        assert_eq!(c.hit_rate(), Some(0.5));
    }
}
