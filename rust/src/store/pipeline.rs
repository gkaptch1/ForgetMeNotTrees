//! The epoch pipeline: in-RAM [`KTServer`] engine + durable store.
//!
//! `commit_epoch` follows the three-stage commit protocol from the scale
//! plan:
//!
//! 1. append entries + identities to `entry.log` / `entry.id`, fsync;
//! 2. advance the RAM engine (which builds the epoch's leaves), append
//!    each new leaf's `leaf.log` record + `leaf.anc` slot, the new node
//!    metadata + path-index records + filter artifacts + the serialized
//!    epoch bundle + the epoch index record, fsync;
//! 3. publish `MANIFEST-{epoch}` (temp file, fsync, atomic rename, dir
//!    fsync) — the commit point.
//!
//! Leaf records are written in stage 2 rather than stage 1 because a leaf
//! is not knowable until the engine has built it: its record IS its
//! committed summary (trie root, bloom root, epoch, entry window), and
//! the trie and filter come from the engine. The entries themselves are
//! durable before any of that, which is what stage 1 is for.
//!
//! Every `fsync` above is the one [`StoreConfig::fsync`] gates, and it is
//! on unless a test turns it off: the writes, their order and the
//! rename-published manifest do not change, only whether the commit waits
//! for the drive. Nothing that serves real data may turn it off.
//!
//! A crash anywhere before stage 3 leaves uncommitted tails that
//! [`recovery::recover`] truncates away on the next open; open then rebuilds
//! the RAM engine by replaying the committed epochs from the entry log and
//! verifies the result against the manifest's forest digest.
//!
//! Backfilled slots (parent pointers of nodes merged this epoch, `leaf.anc`
//! of leaves acquiring their min-level ancestor) are the one append-only
//! exception: an uncommitted epoch can only have backfilled the committed
//! forest's root parent-slots and the committed tail trees' anc slots, so
//! `open` resets exactly those from the manifest before replaying.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use dashmap::DashMap;
use rayon::prelude::*;

use crate::buckets::bucket_of;
use crate::fmn::{FMNForest, FMNNode};
use crate::key_transparency::{dedupe_epoch_entries_bytes, EpochBundle, KTServer};
use crate::trie::{key_hash, TrieTop};
use crate::vrf::{self, SecretKey};
use crate::{h3, INNER_HASH_PREFIX};

use super::entry_log::{EntryLog, IdLog};
use super::epoch_log::{serialize_bundle, EpochLog};
use super::filter_store::{ArtifactCacheCounters, FilterCounts, FilterStore, TierPolicy};
use super::label_index::{IdKey, LabelIndexMode, LabelStore};
use super::leaf_log::{LeafLog, LeafRecord};
use super::leaf_trie::LeafTrieLog;
use super::manifest::{Manifest, TailTree};
use super::node_meta::{NodeMeta, NodeMetaStore};
use super::path_index::{concat_runs, AncLog, LeafRun, ParentStore, RunStore};
use super::fast_open;
use super::recovery;
use super::{leaves_for_ops, LABEL_LEN, REC_NONE, VALUE_LEN};

/// How many recent manifests to keep on disk.
const MANIFESTS_KEPT: usize = 2;

/// Cumulative wall-clock per commit stage, for finding where a build or an
/// open actually spends its time.
///
/// Reporting is opt-in via `FMN_STAGE_TIMING=<N>`: a line every N epochs
/// plus one at the end. The counters themselves always run — eight
/// `Instant::now()` reads per epoch, against 65536 leaf builds, is noise.
#[derive(Debug, Clone, Default)]
pub struct CommitTimings {
    /// Epochs (or replayed epochs) folded into these totals.
    pub epochs: u64,
    /// Entries those epochs carried.
    pub entries: u64,
    /// Leaves those entries became.
    pub leaves: u64,
    /// Stage 1: the label-index insert — memtable (or hashmap) writes
    /// only; no run is read.
    pub index_probe: Duration,
    /// Stage 1: the ECVRF proves that turn `(id, bucket)` into labels —
    /// parallel over the batch.
    pub label_derive: Duration,
    /// Stage 1: entry/id record appends.
    pub leaf_append: Duration,
    /// Stage 1 fsyncs.
    pub leaf_sync: Duration,
    /// Stage 2a: the RAM engine (`add_epoch_bytes`) — the parallel-ingest target.
    pub engine: Duration,
    /// Stage 2b: the persist walk (leaf records, node metas, path index,
    /// filter artifacts).
    pub persist_walk: Duration,
    /// Bundle serialization + epoch record append.
    pub epoch_log_append: Duration,
    /// Stage 2 fsyncs.
    pub meta_sync: Duration,
    /// Stage 3: manifest write + prune (the commit point).
    pub manifest: Duration,
    /// Post-commit subtree detach.
    pub detach: Duration,
    /// Post-commit label-index maintenance (disk-mode flushes and sidecar
    /// swaps; zero in RAM mode).
    pub index_maintain: Duration,
    /// Fast open only: reconstructing the forest roots from their metas
    /// and filter artifacts (including the per-root merkleize check).
    pub fast_roots: Duration,
    /// Fast open only: the structural checks replay got by construction.
    pub fast_checks: Duration,
    /// Open only: reading each epoch's entries back out of the log.
    pub replay_read: Duration,
    /// Open only: the one-shot label-index rebuild.
    pub label_index_rebuild: Duration,
}

impl CommitTimings {
    /// Everything accounted for above.
    pub fn total(&self) -> Duration {
        self.index_probe
            + self.label_derive
            + self.leaf_append
            + self.leaf_sync
            + self.engine
            + self.persist_walk
            + self.epoch_log_append
            + self.meta_sync
            + self.manifest
            + self.detach
            + self.index_maintain
            + self.fast_roots
            + self.fast_checks
            + self.replay_read
            + self.label_index_rebuild
    }

    /// One line, percentages against [`total`](Self::total).
    fn report(&self, tag: &str) -> String {
        let total = self.total().as_secs_f64();
        let pct = |d: Duration| {
            if total > 0.0 {
                100.0 * d.as_secs_f64() / total
            } else {
                0.0
            }
        };
        let rate = if total > 0.0 { self.entries as f64 / total } else { 0.0 };
        format!(
            "stage timing [{tag}] {} epochs, {} entries, {} leaves, {total:.1}s total \
             ({rate:.0} entries/s): \
             index-probe {:.1}s ({:.0}%)  label-derive {:.1}s ({:.0}%)  \
             entry-append {:.1}s ({:.0}%)  entry-sync {:.1}s ({:.0}%)  \
             engine {:.1}s ({:.0}%)  \
             persist {:.1}s ({:.0}%)  epoch-log {:.1}s ({:.0}%)  meta-sync {:.1}s ({:.0}%)  \
             manifest {:.1}s ({:.0}%)  detach {:.1}s ({:.0}%)  index-maintain {:.1}s ({:.0}%)  \
             fast-roots {:.1}s ({:.0}%)  fast-checks {:.1}s ({:.0}%)  \
             replay-read {:.1}s ({:.0}%)  label-index {:.1}s ({:.0}%)",
            self.epochs,
            self.entries,
            self.leaves,
            self.index_probe.as_secs_f64(),
            pct(self.index_probe),
            self.label_derive.as_secs_f64(),
            pct(self.label_derive),
            self.leaf_append.as_secs_f64(),
            pct(self.leaf_append),
            self.leaf_sync.as_secs_f64(),
            pct(self.leaf_sync),
            self.engine.as_secs_f64(),
            pct(self.engine),
            self.persist_walk.as_secs_f64(),
            pct(self.persist_walk),
            self.epoch_log_append.as_secs_f64(),
            pct(self.epoch_log_append),
            self.meta_sync.as_secs_f64(),
            pct(self.meta_sync),
            self.manifest.as_secs_f64(),
            pct(self.manifest),
            self.detach.as_secs_f64(),
            pct(self.detach),
            self.index_maintain.as_secs_f64(),
            pct(self.index_maintain),
            self.fast_roots.as_secs_f64(),
            pct(self.fast_roots),
            self.fast_checks.as_secs_f64(),
            pct(self.fast_checks),
            self.replay_read.as_secs_f64(),
            pct(self.replay_read),
            self.label_index_rebuild.as_secs_f64(),
            pct(self.label_index_rebuild),
        )
    }
}

/// Times the persist walk had to rebuild a dense filter because a node's
/// cache could not serve `try_get_sparse` — see [`dense_filter_fallbacks`].
static DENSE_FILTER_FALLBACKS: AtomicUsize = AtomicUsize::new(0);

/// Process-wide count of dense-filter rebuilds in the persist walk.
///
/// Correctness never depends on this — the walk produces the same indices
/// either way — but each one materializes a `2^m/8` filter for a single
/// node, so a nonzero count during ingest means a builder is leaving nodes
/// with a cache the walk cannot read. Tests assert it does not move.
pub fn dense_filter_fallbacks() -> usize {
    DENSE_FILTER_FALLBACKS.load(Ordering::Relaxed)
}

/// Resolve [`StoreConfig::ingest_threads`]: 0 means one per available core.
fn resolve_ingest_threads(configured: usize) -> usize {
    if configured > 0 {
        return configured;
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// `FMN_STAGE_TIMING=<N>`: report every N epochs, and once at the end.
/// Absent, 0, or unparseable disables reporting.
fn stage_timing_every() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("FMN_STAGE_TIMING")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

#[derive(Debug, Clone)]
pub struct StoreConfig {
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    /// Node metadata (and path-index records) are persisted for levels
    /// ≥ this. 0 stores every level including leaves (strongest
    /// differential checking); the 2^31 design point uses 10: lower
    /// levels are recomputed from `leaf.log` runs, and forest roots below
    /// the band live inline in the manifest as [`TailTree`] records.
    pub min_meta_level: u32,
    /// Entries per FMN leaf (0 = one leaf per epoch batch).
    ///
    /// Part of the committed store: it fixes how an epoch's entries slice
    /// into leaves, so the entry → leaf arithmetic every read depends on
    /// (`EpochIndex::leaf_of_entry`) is only correct under the cap the
    /// store was built with. `open` refuses a cap that disagrees with the
    /// manifest. One commit is one leaf, so above 0 this is simply the
    /// largest batch a commit accepts.
    pub max_entries_per_leaf: u32,
    /// Leaves per bucket (`L`): every update of an identity whose leaf
    /// lands in bucket `w = leaf / L` is committed under the label
    /// `ECVRF(sk, id ‖ w)` — one label per identity per bucket. It also
    /// fixes which nodes carry a filter (none above bucket height). Part of
    /// the committed store — it fixes every label — so `open` refuses a
    /// value that disagrees with the manifest. The default is
    /// [`DEFAULT_BUCKET_LEAVES`](super::DEFAULT_BUCKET_LEAVES); the 2^31
    /// build passes 16,384 (5.7 days of 30-second epochs).
    pub bucket_leaves: u64,
    /// The ECVRF secret labels are derived under. Required to commit and
    /// to replay-verify labels; a store can be opened without it (serving
    /// only, or fast open), and `open` refuses a secret whose public key
    /// is not the manifest's.
    pub vrf_secret: Option<SecretKey>,
    /// Depth of the persisted leaf trie tops (0 = none): the top levels
    /// of every leaf's trie kept in `leaf.trie` so a proof rebuilds only
    /// the sub-trie under the key's prefix instead of the whole leaf.
    /// Part of the committed store (it fixes the record size and meaning);
    /// `open` refuses a depth that disagrees with the manifest. Serves
    /// stored level-0 leaves only, so it requires `min_meta_level == 0`,
    /// and is pointless at cap 1 (a one-entry trie has no interior).
    pub trie_top_depth: u32,
    /// During open-replay, re-serialize each replayed epoch's bundle and
    /// compare byte-for-byte against the stored blob (and, when a filter
    /// tier policy is set, recompute and byte-compare the filter
    /// artifacts). Cheap at test scale; disable for bulk builds. Path-index
    /// records are structural and are always verified during replay.
    pub verify_replay: bool,
    /// `fsync` the commit path. **On by default, and it must stay that
    /// way**: this is the flag that makes a committed epoch survive power
    /// loss, so nothing that serves real data may turn it off.
    ///
    /// It exists because the test suite is fsync-bound and nothing else:
    /// measured over 2000 commits, 84.2 s of wall clock was 41.7 s
    /// meta-sync, 23.1 s entry-sync and 17.3 s manifest publish against
    /// ~2 s of label derivation, merkleization and writing. A commit
    /// issues eleven-plus syncs (`sync_all` on metas, parents and filters
    /// fans out per level), so a suite that does hundreds of thousands of
    /// tiny commits spends 98% of its time waiting on the drive to
    /// confirm bytes no test will ever pull the plug on.
    ///
    /// Off, the commit path still *writes* everything in the same order
    /// and the manifest is still published by temp-file-plus-rename, so
    /// every recovery path and every `CommitStage` boundary keeps its
    /// meaning against process death (the page cache survives that) — it
    /// gives up durability against machine death alone. The crash and
    /// torn-tail tests, whose subject *is* the sync protocol, turn it back
    /// on explicitly.
    pub fsync: bool,
    /// Filter tier policy: `None` persists node metas only.
    pub tiers: Option<TierPolicy>,
    /// How many rebuilt sub-band subtrees the serving layer keeps in RAM.
    /// 0 disables the cache; each entry is one `2^min_meta_level`-leaf
    /// subtree, so the RAM cost scales with `min_meta_level`.
    pub subtree_cache: usize,
    /// RAM budget for those subtrees, in bytes — the bound that actually
    /// protects the box, since one entry's size swings by orders of
    /// magnitude with `min_meta_level`. Whichever bound binds first wins.
    pub subtree_cache_bytes: usize,
    /// Decoded filter artifacts (dense records, chunk caches, EF anchors)
    /// the serving layer keeps in RAM, in bytes. 0 disables the cache. The
    /// design point pins the whole dense band plus the chunk caches — set
    /// this to that budget on the big machine.
    pub filter_cache_bytes: usize,
    /// Detach each root's subtree from the in-RAM engine after every
    /// commit, so ingest memory is O(log n) rather than O(n) — see
    /// [`FMNForest::detach_subtrees`]. Required at the 2^31 design point,
    /// where the RAM forest does not fit; measured at 2^23 the forest was
    /// 13-29 GB.
    ///
    /// The engine cannot serve proofs afterwards (the store does,
    /// via `DiskSource`), so this stays off by default: the differential
    /// tests compare disk proofs against that in-RAM oracle. Setting it
    /// also puts the engine in scale-ingest mode
    /// ([`KTServer::set_scale_ingest`]), dropping the per-label index and
    /// retained epoch bundles the store already persists — the same
    /// bargain, and the rest of the per-leaf RAM.
    pub detach_after_commit: bool,
    /// Worker threads that build each epoch's forest, on both the commit
    /// path and open-replay: 0 = one per core, 1 = sequential.
    ///
    /// The committed bytes do not depend on this — N's binary
    /// decomposition fixes the tree shape and segment boundaries are
    /// power-of-2 aligned, so any thread count produces the same node
    /// hashes (pinned by `parallel_ingest_builds_byte_identical_store`).
    /// The work runs under the write lock a commit already holds, so
    /// spending more cores there shortens the window rather than competing
    /// with request threads.
    pub ingest_threads: usize,
    /// Where the label → latest-position index lives. `Ram` rebuilds a
    /// `HashMap` by scanning `leaf.log` at every open — simple, and O(n)
    /// in both open time and resident bytes. `Disk` keeps recent inserts
    /// in a memtable and everything else in sorted runs under
    /// `<store>/index/`; required at the 2^31 design point, where the RAM
    /// map is 50-107 GB and the scan alone reads ~96 GB.
    ///
    /// Both modes give identical answers and the index writes no committed
    /// bytes — the mode is not part of the committed store, so a store can
    /// be reopened in either.
    pub label_index: LabelIndexMode,
    /// `Disk` mode: memtable entries that trigger a flush at the next
    /// commit point. Larger means fewer, bigger runs (fewer probes per
    /// lookup) and more RAM: the default is ~4M entries ≈ 200 MB
    /// resident, 88 MB per run on disk.
    pub label_index_flush_entries: usize,
    /// Reconstruct the forest from the store's own metas and filter
    /// artifacts instead of replaying every committed epoch through the
    /// engine — see [`fast_open`](super::fast_open).
    ///
    /// Off by default, and deliberately: replay is not just how the store
    /// opens, it is the store's deepest integrity check, re-deriving and
    /// byte-comparing every node meta, parent pointer, anc slot, run list
    /// and filter artifact. Fast open verifies the roots it reconstructs
    /// (each filter is merkleized against its committed bloom root) plus
    /// the structural invariants, and reads nothing else. It is the
    /// difference between a four-hour open and a one-minute one at the
    /// 2^31 design point — but the audit should stay one flag away, and
    /// the default is the audit.
    ///
    /// Requires a tier policy: with no filter artifacts there is nothing
    /// to reconstruct a root's filter from.
    pub fast_open: bool,
    /// `Disk` mode: run the tiered merge synchronously inside
    /// `post_commit` instead of on the background worker. Tests use it to
    /// make merge scheduling deterministic; production never should — a
    /// top-tier merge at 2^31 would stall a commit for minutes.
    pub label_index_merge_inline: bool,
}

impl StoreConfig {
    pub fn new(m: u32, k: u32, lam: u32) -> Self {
        StoreConfig {
            m,
            k,
            lam,
            min_meta_level: 0,
            max_entries_per_leaf: 0,
            bucket_leaves: super::DEFAULT_BUCKET_LEAVES,
            vrf_secret: None,
            trie_top_depth: 0,
            verify_replay: true,
            fsync: true,
            tiers: None,
            subtree_cache: 1024,
            subtree_cache_bytes: 4 << 30,
            filter_cache_bytes: 1 << 30,
            detach_after_commit: false,
            ingest_threads: 0,
            label_index: LabelIndexMode::Ram,
            label_index_flush_entries: 4 << 20,
            label_index_merge_inline: false,
            fast_open: false,
        }
    }

    /// See [`fsync`](Self::fsync) — only tests should pass `false`.
    pub fn with_fsync(mut self, fsync: bool) -> Self {
        self.fsync = fsync;
        self
    }

    pub fn with_fast_open(mut self, fast: bool) -> Self {
        self.fast_open = fast;
        self
    }

    pub fn with_label_index(mut self, mode: LabelIndexMode) -> Self {
        self.label_index = mode;
        self
    }

    pub fn with_label_index_flush_entries(mut self, entries: usize) -> Self {
        self.label_index_flush_entries = entries;
        self
    }

    pub fn with_label_index_merge_inline(mut self, inline: bool) -> Self {
        self.label_index_merge_inline = inline;
        self
    }

    pub fn with_ingest_threads(mut self, threads: usize) -> Self {
        self.ingest_threads = threads;
        self
    }

    pub fn with_detach_after_commit(mut self, detach: bool) -> Self {
        self.detach_after_commit = detach;
        self
    }

    pub fn with_subtree_cache(mut self, entries: usize) -> Self {
        self.subtree_cache = entries;
        self
    }

    pub fn with_subtree_cache_bytes(mut self, bytes: usize) -> Self {
        self.subtree_cache_bytes = bytes;
        self
    }

    pub fn with_filter_cache_bytes(mut self, bytes: usize) -> Self {
        self.filter_cache_bytes = bytes;
        self
    }

    pub fn with_tiers(mut self, tiers: TierPolicy) -> Self {
        self.tiers = Some(tiers);
        self
    }

    pub fn with_max_entries_per_leaf(mut self, cap: u32) -> Self {
        self.max_entries_per_leaf = cap;
        self
    }

    pub fn with_bucket_leaves(mut self, leaves: u64) -> Self {
        self.bucket_leaves = leaves;
        self
    }

    pub fn with_vrf_secret(mut self, secret: SecretKey) -> Self {
        self.vrf_secret = Some(secret);
        self
    }

    pub fn with_trie_top_depth(mut self, depth: u32) -> Self {
        self.trie_top_depth = depth;
        self
    }

    pub fn with_min_meta_level(mut self, min: u32) -> Self {
        self.min_meta_level = min;
        self
    }
}

/// Commit-protocol stage boundaries, ordered. `commit_epoch_stop_after`
/// returns right after finishing the given stage with later stages undone —
/// exactly the on-disk state a crash there would leave (modulo OS buffers,
/// which in-process simulation cannot drop). A pipeline stopped early is
/// inconsistent and must be dropped; reopen the store to continue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CommitStage {
    /// Entry + id records written, not fsynced.
    EntriesAppended,
    /// Entry + id records fsynced.
    EntriesSynced,
    /// RAM engine advanced; leaf records, anc slots, node metas, path
    /// index, bundle, epoch record written, not fsynced.
    MetaAppended,
    /// Leaf records, node metas, path index, bundle, epoch record
    /// fsynced. Manifest not yet published.
    MetaSynced,
    /// Manifest published — the epoch is committed.
    Committed,
}

pub struct StorePipeline {
    /// The in-RAM ingest engine (also the differential oracle when its
    /// subtrees are not detached).
    pub server: KTServer,
    config: StoreConfig,
    dir: PathBuf,
    /// `entry.log` — every `(label, value)` op by entry position.
    entries: EntryLog,
    /// `entry.id` — the identity each entry was written under, parallel
    /// to `entry.log`.
    ids: IdLog,
    /// `leaf.log` — one summary record per FMN leaf.
    leaves: LeafLog,
    /// `leaf.trie` — one trie top per FMN leaf, only with
    /// `trie_top_depth > 0`.
    trie_top: Option<LeafTrieLog>,
    epochs: EpochLog,
    metas: NodeMetaStore,
    parents: ParentStore,
    /// `leaf.anc` — only when `min_meta_level > 0` (at 0, level-0 record
    /// `i` IS leaf `i`).
    anc: Option<AncLog>,
    /// `runs/L{min}` — only when `min_meta_level > 0`.
    runs: Option<RunStore>,
    filters: Option<FilterStore>,
    index: LabelStore,
    /// Current forest roots at levels ≥ min: [`RootKey`] → (level, meta
    /// record index). The persist walk stops at these — everything below
    /// is already on disk.
    roots_map: HashMap<RootKey, (u32, u64)>,
    /// Current forest roots in forest order (goes into the manifest);
    /// tail roots carry [`REC_NONE`].
    roots_list: Vec<(u32, u64)>,
    /// Entries under each root, parallel to `roots_list` (goes into the
    /// manifest — node metas do not record entry counts).
    root_entries: Vec<u64>,
    /// Current forest roots below min: [`RootKey`] → inline record. The
    /// persist walk stops at these too, reusing their run lists.
    tails_map: HashMap<RootKey, TailTree>,
    /// Tail records in root-list order (goes into the manifest).
    tails_list: Vec<TailTree>,
    /// Sub-band subtrees materialized by the serving layer. Shared
    /// across requests: a per-request cache re-paid every rebuild, and a
    /// rebuild is the most expensive thing a query can do.
    node_cache: SubBandCache,
    /// Cumulative per-stage wall-clock, reported under `FMN_STAGE_TIMING`.
    timings: CommitTimings,
}

/// Rebuilt sub-band subtrees, shared by every reader of one store.
///
/// Keys are content hashes, so entries are never stale: a min-level node
/// record is immutable once written (node metas are append-only in
/// creation order), and a tail tree is identified by its committed root
/// hash.
///
/// Bounded by BOTH entry count and resident bytes, evicted second-chance
/// (CLOCK): a hit sets the entry's reference bit, and an overflow sweep
/// keeps the referenced entries and clears their bits. Wholesale clearing
/// would be simpler but collapses precisely where it matters — a working
/// set just over the cap then loses every entry each time it fills, so
/// the cache stops paying for itself exactly when the traffic needs it
/// most.
///
/// The byte bound is not belt-and-braces: an entry is a whole
/// `2^min_meta_level`-leaf subtree, so its size varies by three orders of
/// magnitude across sensible configurations. A 2^23 run with 8192 entries
/// at `min_meta_level=10` reached 109 GB resident, which would have
/// exhausted a smaller box; the same entry count at `min_meta_level=6`
/// held 27 GB.
#[derive(Default)]
pub struct SubBandCache {
    trees: DashMap<[u8; 32], CacheSlot<FMNNode>>,
    cap: usize,
    cap_bytes: usize,
    bytes: AtomicUsize,
}

/// A cached value, its resident size, and its CLOCK reference bit.
struct CacheSlot<T> {
    val: Arc<T>,
    bytes: usize,
    used: AtomicBool,
}

impl SubBandCache {
    fn new(cap: usize, cap_bytes: usize) -> Self {
        SubBandCache { trees: DashMap::new(), cap, cap_bytes, bytes: AtomicUsize::new(0) }
    }

    pub fn get(&self, hash: &[u8; 32]) -> Option<Arc<FMNNode>> {
        self.trees.get(hash).map(|e| {
            e.used.store(true, Ordering::Relaxed);
            Arc::clone(&e.val)
        })
    }

    pub fn insert(&self, hash: [u8; 32], tree: Arc<FMNNode>) {
        if self.cap == 0 || self.cap_bytes == 0 {
            return;
        }
        let bytes = subtree_bytes(&tree);
        let over_count = self.trees.len() >= self.cap;
        let over_bytes = self.bytes.load(Ordering::Relaxed) + bytes > self.cap_bytes;
        if over_count || over_bytes {
            self.trees.retain(|_, e| e.used.swap(false, Ordering::Relaxed));
            if self.trees.len() >= self.cap
                || self.resident() + bytes > self.cap_bytes
            {
                // Everything was hot — drop half by key parity.
                self.trees.retain(|k, _| k[0] & 1 == 0);
            }
            let kept = self.resident();
            self.bytes.store(kept, Ordering::Relaxed);
            if kept + bytes > self.cap_bytes {
                return; // one subtree alone exceeds the budget
            }
        }
        if self
            .trees
            .insert(hash, CacheSlot { val: tree, bytes, used: AtomicBool::new(true) })
            .is_none()
        {
            self.bytes.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    fn resident(&self) -> usize {
        self.trees.iter().map(|e| e.bytes).sum()
    }

    /// Resident bytes of the cached subtrees (estimated).
    pub fn cached_bytes(&self) -> usize {
        self.bytes.load(Ordering::Relaxed)
    }

    pub fn clear(&self) {
        self.trees.clear();
        self.bytes.store(0, Ordering::Relaxed);
    }

    pub fn len(&self) -> usize {
        self.trees.len()
    }

    pub fn is_empty(&self) -> bool {
        self.trees.is_empty()
    }
}

/// Resident size of a rebuilt subtree: every node's struct plus whatever
/// its cached filter holds. Walked once at insert — the tree is immutable
/// and this is off the read path.
fn subtree_bytes(root: &Arc<FMNNode>) -> usize {
    let mut total = std::mem::size_of::<FMNNode>();
    total += root.leaf_bytes();
    total += root.bloom_bytes();
    if let (Some(l), Some(r)) = (&root.left, &root.right) {
        total += subtree_bytes(l) + subtree_bytes(r);
    }
    total
}

impl StorePipeline {
    /// Open a store directory: recover to the newest committed manifest,
    /// replay the committed epochs into a fresh in-RAM engine, and verify
    /// the replayed forest digest against the manifest.
    pub fn open(dir: &Path, config: StoreConfig) -> io::Result<Self> {
        // A filter of fewer than MIN_CHUNKS chunks produces chunk proofs
        // the verifiers reject (measured: m=10/lam=256 -> 4 chunks fails,
        // m=11 -> 8 chunks is clean). Nothing at any realistic parameterization comes near
        // this, so it is refused at open rather than diagnosed: a
        // configuration that silently serves unverifiable proofs is the
        // worst way to find out.
        const MIN_CHUNKS: u64 = 8;
        let chunks = (1u64 << config.m) / config.lam.max(1) as u64;
        if chunks < MIN_CHUNKS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "m={} with lam={} gives {chunks} filter chunks; \
                     fewer than {MIN_CHUNKS} yields chunk proofs the verifier rejects",
                    config.m, config.lam
                ),
            ));
        }
        if let Some(policy) = &config.tiers {
            // Filter artifacts below the meta band would have no node
            // record to align with.
            let min = config.min_meta_level;
            let anchor_ok = policy.anchor_levels.first().is_none_or(|&a| a >= min);
            let cc_active = policy.cc_min_level < policy.dense_min_level;
            if !anchor_ok || (cc_active && policy.cc_min_level < min) || policy.dense_min_level < min
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "tier policy stores filter artifacts below min_meta_level",
                ));
            }
            // Nothing is stored above bucket height, where no node has a
            // filter to derive an artifact from. That is enforced by the
            // policy's own ceiling rather than refused here
            // (`TierPolicy::clamped_to_bucket`, applied below), so one spec
            // can describe stores whose buckets differ and a level that goes
            // out of range does so in the one way that is always safe.
            //
            // What IS refused is a policy that stores nothing at all: every
            // floor above bucket height is a spec written for a different
            // bucket, and a store with no filter artifacts would serve every
            // absence query by rebuilding filters from leaf runs.
            let b = config.bucket_leaves.trailing_zeros();
            if !policy.clone().clamped_to_bucket(config.bucket_leaves).stores_anything() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "tier policy stores no filter artifact at or below bucket height {b} \
                         (bucket_leaves {}): its anchor levels are {:?}, cc floor {}, dense \
                         floor {}",
                        config.bucket_leaves,
                        policy.anchor_levels,
                        policy.cc_min_level,
                        policy.dense_min_level
                    ),
                ));
            }
        }
        // Bind the policy to this store's bucket height, once, so that every
        // reader of `config.tiers` from here on sees the same ceiling as the
        // writer. Done after validation and before the config is stored or
        // handed to the filter store.
        let mut config = config;
        if let Some(policy) = config.tiers.take() {
            config.tiers = Some(policy.clamped_to_bucket(config.bucket_leaves));
        }
        if config.fast_open && config.tiers.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "fast_open needs a filter tier policy: without artifacts there is nothing \
                 to reconstruct a root's filter from",
            ));
        }
        if config.trie_top_depth > 0 {
            // The composed prover serves stored level-0 leaf records; a
            // sub-band store rebuilds its leaves whole, so a top there
            // would be dead weight. A one-entry leaf has no interior.
            let refuse = |why: &str| {
                Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("trie_top_depth {}: {why}", config.trie_top_depth),
                ))
            };
            if config.trie_top_depth > TrieTop::MAX_DEPTH {
                return refuse(&format!("deeper than {}", TrieTop::MAX_DEPTH));
            }
            if config.min_meta_level > 0 {
                return refuse("trie tops serve level-0 leaf records; needs min_meta_level 0");
            }
            if config.max_entries_per_leaf == 1 {
                return refuse("one-entry leaves have no trie interior to persist");
            }
        }
        if config.bucket_leaves == 0 || !config.bucket_leaves.is_power_of_two() {
            // A power of two is what makes a closed bucket exactly ONE
            // node and the open bucket exactly the trees of size below L
            // (invariant 3 of the `proofs` module docs). Anything else
            // gives a bucket no single digest covers, so absence could not
            // resolve on one opening.
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "bucket_leaves must be a power of two, got {}",
                    config.bucket_leaves
                ),
            ));
        }
        std::fs::create_dir_all(dir)?;
        let manifest = recovery::recover(dir)?;
        if let Some(man) = &manifest {
            if (
                man.m,
                man.k,
                man.lam,
                man.min_meta_level,
                man.max_entries_per_leaf,
                man.trie_top_depth,
                man.bucket_leaves,
            ) != (
                config.m,
                config.k,
                config.lam,
                config.min_meta_level,
                config.max_entries_per_leaf,
                config.trie_top_depth,
                config.bucket_leaves,
            ) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "store parameters do not match manifest",
                ));
            }
            if let Some(sk) = &config.vrf_secret {
                if sk.public_key().0 != man.vrf_pk {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "VRF secret does not match the manifest's public key",
                    ));
                }
            }
            if config.min_meta_level == 0 && !man.tail_trees.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "manifest has tail trees but min_meta_level is 0",
                ));
            }
        }

        let entries = EntryLog::open(&dir.join("entry.log"))?;
        let ids = IdLog::open(&dir.join("entry.id"))?;
        // Recovery cut the two entry logs to their committed lengths; they
        // must now agree with each other and with the manifest.
        let committed_entries = manifest.as_ref().map_or(0, |m| m.n_entries);
        if entries.len() != committed_entries || ids.len() != committed_entries {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "entry logs hold {} / {} records (log / id), the manifest committed \
                     {committed_entries}",
                    entries.len(),
                    ids.len(),
                ),
            ));
        }
        let mut leaves = LeafLog::open(&dir.join("leaf.log"))?;
        let epochs = EpochLog::open(&dir.join("epochs.idx"), &dir.join("bundles.log"))?;
        let mut metas = NodeMetaStore::open(&dir.join("nodes"))?;

        // Path index + filter files: truncate to the committed counts
        // (recover() handles the non-record files), then discard any
        // uncommitted backfills — the only slots a torn epoch can have
        // touched are the committed roots' parent slots and the committed
        // tail trees' anc slots.
        let committed_levels = manifest
            .as_ref()
            .map(|m| m.level_counts.clone())
            .unwrap_or_default();
        let committed_leaves = manifest.as_ref().map_or(0, |m| m.n_leaves);
        // `recover` already cut `leaf.trie` back to its committed length;
        // the record count must then be the leaf count exactly.
        let mut trie_top = if config.trie_top_depth > 0 {
            let log = LeafTrieLog::open(&dir.join("leaf.trie"), config.trie_top_depth)?;
            if log.len() != committed_leaves {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "leaf.trie holds {} records, the manifest committed {committed_leaves} leaves",
                        log.len()
                    ),
                ));
            }
            Some(log)
        } else {
            None
        };
        let mut parents = ParentStore::open(&dir.join("parents"))?;
        parents.truncate_to(&committed_levels)?;
        let (mut anc, mut runs) = if config.min_meta_level > 0 {
            let mut anc = AncLog::open(&dir.join("leaf.anc"))?;
            anc.truncate_records(committed_leaves)?;
            let mut runs = RunStore::open(dir, config.min_meta_level)?;
            runs.truncate_records(
                committed_levels
                    .get(&config.min_meta_level)
                    .copied()
                    .unwrap_or(0),
            )?;
            (Some(anc), Some(runs))
        } else {
            (None, None)
        };
        if let Some(man) = &manifest {
            for &(level, rec) in &man.roots {
                if rec != REC_NONE {
                    parents.reset(level, rec)?;
                }
            }
            if let Some(anc) = &mut anc {
                for tail in &man.tail_trees {
                    for &(start, len) in &tail.runs {
                        anc.reset_run(start, len as u64)?;
                    }
                }
            }
        }

        let committed_filters = manifest
            .as_ref()
            .map(|m| m.filter_counts.clone())
            .unwrap_or_default();
        let mut filters = match &config.tiers {
            Some(policy) => {
                let mut fs =
                    FilterStore::open(
                        dir,
                        config.m,
                        config.k,
                        config.lam,
                        policy.clone(),
                        config.filter_cache_bytes,
                    )?;
                fs.truncate_to(&committed_filters)?;
                Some(fs)
            }
            None => {
                if committed_filters != FilterCounts::default() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest has filter artifacts but config.tiers is None",
                    ));
                }
                None
            }
        };

        let mut timings = CommitTimings::default();

        // Fork. Everything above is mode-independent — recovery,
        // truncation, and the backfill resets are all manifest-driven, so
        // fast open inherits crash safety by construction rather than by
        // reimplementing it. An empty store (no manifest) falls through:
        // the replay loop below runs zero iterations, which is already
        // the right answer.
        if config.fast_open {
            if let Some(man) = manifest.as_ref() {
                let state = Self::rebuild_from_store(
                    &config,
                    man,
                    &entries,
                    &leaves,
                    &epochs,
                    &metas,
                    &parents,
                    anc.as_ref(),
                    runs.as_ref(),
                    filters.as_ref(),
                    &committed_filters,
                    &mut timings,
                )?;
                let t0 = Instant::now();
                let index = LabelStore::open(
                    dir,
                    &ids,
                    man.n_entries,
                    config.label_index,
                    config.label_index_flush_entries,
                    config.label_index_merge_inline,
                )?;
                timings.label_index_rebuild += t0.elapsed();
                if stage_timing_every() > 0 {
                    eprintln!("{}", timings.report("fast-open"));
                }
                let (cache_entries, cache_bytes) =
                    (config.subtree_cache, config.subtree_cache_bytes);
                return Ok(StorePipeline {
                    server: state.server,
                    config,
                    dir: dir.to_path_buf(),
                    entries,
                    ids,
                    leaves,
                    trie_top,
                    epochs,
                    metas,
                    parents,
                    anc,
                    runs,
                    filters,
                    index,
                    node_cache: SubBandCache::new(cache_entries, cache_bytes),
                    roots_map: state.forest.roots_map,
                    roots_list: state.forest.roots_list,
                    root_entries: state.forest.root_entries,
                    tails_map: state.forest.tails_map,
                    tails_list: state.forest.tails_list,
                    timings,
                });
            }
        }

        // Replay committed epochs into a fresh engine, structurally
        // verifying the on-disk records (the verify walk re-derives the
        // creation order and compares every node meta, parent backfill,
        // anc backfill, and run list) and rebuilding the roots/tails maps
        // as it goes.
        let mut server = KTServer::new(
            config.m,
            config.k,
            config.lam,
            config.max_entries_per_leaf,
            config.bucket_leaves,
        );
        // Before the replay loop: replay rebuilds the forest epoch by epoch
        // through the same engine call a commit uses, so it is the same
        // bottleneck and gets the same parallelism.
        server.epoch_build_threads = resolve_ingest_threads(config.ingest_threads);
        if config.detach_after_commit {
            // Also BEFORE the loop, not after it: every replayed epoch would
            // otherwise build a per-label index entry and retain a bundle
            // that this configuration discards the moment replay ends. The
            // bundle is still CONSTRUCTED and returned each epoch, so the
            // epoch-number check and the `verify_replay` byte-compare below
            // are unaffected — only the retention is dropped.
            server.set_scale_ingest(true);
        }
        let mut forest_state = ForestPersist::default();
        let mut cursors: BTreeMap<u32, u64> = BTreeMap::new();
        for i in 0..epochs.len() {
            let t0 = Instant::now();
            let rec = epochs.read_record(i)?;
            let window = entries.read_window(rec.first_entry, rec.n_ops as usize)?;
            let ops: Vec<(&[u8], &[u8])> = window
                .iter()
                .map(|(label, value)| (label.as_slice(), value.as_slice()))
                .collect();
            timings.replay_read += t0.elapsed();
            if rec.n_leaves != 1 || rec.first_leaf != rec.epoch - 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "epoch {} records {} leaves starting at {}: one commit is one leaf, \
                         and leaf position is epoch",
                        rec.epoch, rec.n_leaves, rec.first_leaf
                    ),
                ));
            }
            // Every stored label must be the VRF of (identity, bucket of
            // its leaf), as the commit derived it. Needs the secret; a store
            // opened without one replays the forest but takes the labels as
            // written.
            if config.verify_replay {
                if let Some(sk) = &config.vrf_secret {
                    let t0 = Instant::now();
                    let id_window = ids.read_window(rec.first_entry, rec.n_ops as usize)?;
                    let w = bucket_of(rec.first_leaf, config.bucket_leaves);
                    let derived = derive_labels(sk, &id_window, w);
                    for (j, (label, (stored, _))) in derived.iter().zip(&window).enumerate() {
                        if label != stored {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "entry {}: stored label is not the VRF of its identity \
                                     and bucket {w}",
                                    rec.first_entry + j as u64
                                ),
                            ));
                        }
                    }
                    timings.label_derive += t0.elapsed();
                }
            }
            let t0 = Instant::now();
            let bundle = server.add_epoch_bytes(&ops);
            timings.engine += t0.elapsed();
            if bundle.epoch != rec.epoch {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("replay produced epoch {}, index says {}", bundle.epoch, rec.epoch),
                ));
            }
            if rec.n_leaves as u64 != leaves_for_ops(rec.n_ops as u64, config.max_entries_per_leaf) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "epoch {} records {} leaves for {} entries, which cap {} does not imply",
                        rec.epoch, rec.n_leaves, rec.n_ops, config.max_entries_per_leaf
                    ),
                ));
            }
            if config.verify_replay {
                let stored = epochs.read_bundle_bytes(&rec)?;
                if serialize_bundle(&bundle) != stored {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("replayed bundle for epoch {} differs from stored bytes", rec.epoch),
                    ));
                }
            }
            let t_walk = Instant::now();
            let _ = server.forest.forest_root(); // drain before walking
            let mut stores = PersistStores {
                metas: &mut metas,
                leaves: &mut leaves,
                trie_top: trie_top.as_mut(),
                parents: &mut parents,
                anc: anc.as_mut(),
                runs: runs.as_mut(),
                filters: &mut filters,
            };
            let mut ctx = PersistCtx {
                old_roots: &forest_state.roots_map,
                old_tails: &forest_state.tails_map,
                min_level: config.min_meta_level,
                mklam: (config.m, config.k, config.lam),
                trie_top_depth: config.trie_top_depth,
                verify_filters: config.verify_replay,
                next_leaf_pos: rec.first_leaf,
                next_entry_pos: rec.first_entry,
            };
            let out = persist_forest_nodes(
                &mut stores,
                &mut ctx,
                &server.forest,
                &mut MetaMode::Verify(&mut cursors),
            )?;
            if ctx.next_leaf_pos != rec.end_leaf() || ctx.next_entry_pos != rec.end_entry() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "epoch {} walk visited {} leaves over {} entries, index says {} and {}",
                        rec.epoch,
                        ctx.next_leaf_pos - rec.first_leaf,
                        ctx.next_entry_pos - rec.first_entry,
                        rec.n_leaves,
                        rec.n_ops
                    ),
                ));
            }
            timings.persist_walk += t_walk.elapsed();
            forest_state = out;
            if config.detach_after_commit {
                // Mirrors the live-commit ordering: strictly AFTER this
                // epoch's verify walk, which descends into the nodes the
                // epoch just created. Replaying without this materializes
                // every leaf of the store at once — O(n), 13-29 GB at 2^23 —
                // to drop it in a single call once the loop ends.
                let t0 = Instant::now();
                server.forest.detach_subtrees();
                timings.detach += t0.elapsed();
            }
            timings.epochs += 1;
            timings.entries += rec.n_ops as u64;
            timings.leaves += rec.n_leaves as u64;
            let every = stage_timing_every();
            if every > 0 && timings.epochs % every == 0 {
                eprintln!("{}", timings.report("replay"));
            }
        }
        // Every committed record must be accounted for by the walk, and
        // the path-index files must line up with the metas.
        for level in metas.levels().collect::<Vec<_>>() {
            if cursors.get(&level).copied().unwrap_or(0) != metas.count(level) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("level {level} has orphan node-meta records"),
                ));
            }
            if parents.count(level) != metas.count(level) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("level {level} parent records diverge from node metas"),
                ));
            }
        }
        for level in parents.levels().collect::<Vec<_>>() {
            if parents.count(level) != metas.count(level) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("level {level} has orphan parent records"),
                ));
            }
        }
        if let Some(rs) = &runs {
            if rs.count() != metas.count(rs.level()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "run records diverge from min-level node metas",
                ));
            }
        }
        // Current roots are unparented; current tail leaves are unclaimed.
        for &(level, rec) in &forest_state.roots_list {
            if rec != REC_NONE && parents.get(level, rec)? != REC_NONE {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("forest root at level {level} record {rec} has a parent pointer"),
                ));
            }
        }
        if let Some(anc) = &anc {
            for tail in &forest_state.tails_list {
                for &(start, len) in &tail.runs {
                    anc.verify_run_none(start, len as u64)?;
                }
            }
        }
        // Filter files must line up with the committed counts.
        if let Some(fs) = &filters {
            if fs.counts() != committed_filters {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "filter-store record counts do not match manifest",
                ));
            }
        }

        let n_leaves = total_leaves(&mut server.forest);
        let n_entries = server.forest.n_entries;
        if let Some(man) = &manifest {
            // The replay carried every leaf, so the running filter came back
            // with the forest; checking it separately from the digest names
            // the open bucket when it is what disagrees.
            if server.forest.running_root() != man.running_root {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "replayed running filter does not match the manifest's running_root",
                ));
            }
            let digest = server.forest.forest_root();
            if digest != man.forest_digest {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "replayed forest digest does not match manifest",
                ));
            }
            if n_leaves != man.n_leaves || n_leaves != leaves.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "leaf count mismatch between manifest, leaf.log, and replayed forest",
                ));
            }
            if n_entries != man.n_entries || n_entries != entries.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "entry count mismatch between manifest, entry.log, and replayed forest",
                ));
            }
            if forest_state.roots_list != man.roots
                || forest_state.root_entries != man.root_entries
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "replayed forest roots do not match manifest root list",
                ));
            }
            if forest_state.tails_list != man.tail_trees {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "replayed tail trees do not match manifest tail records",
                ));
            }
        } else if n_leaves != 0 || leaves.len() != 0 || entries.len() != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "no manifest but store is non-empty after recovery",
            ));
        }
        if let Some(anc) = &anc {
            if anc.len() != n_leaves {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "leaf.anc record count diverged from leaf count",
                ));
            }
        }
        if let Some(log) = &trie_top {
            if log.len() != n_leaves {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "leaf.trie record count diverged from leaf count",
                ));
            }
        }

        // No detach needed here: `set_scale_ingest` ran before the loop and
        // each epoch detached as it was verified.
        let t0 = Instant::now();
        let index = LabelStore::open(
            dir,
            &ids,
            n_entries,
            config.label_index,
            config.label_index_flush_entries,
            config.label_index_merge_inline,
        )?;
        timings.label_index_rebuild += t0.elapsed();
        if stage_timing_every() > 0 {
            eprintln!("{}", timings.report("open"));
        }
        let config_subtree_cache = config.subtree_cache;
        let config_subtree_cache_bytes = config.subtree_cache_bytes;
        Ok(StorePipeline {
            server,
            config,
            dir: dir.to_path_buf(),
            entries,
            ids,
            leaves,
            trie_top,
            epochs,
            metas,
            parents,
            anc,
            runs,
            filters,
            index,
            node_cache: SubBandCache::new(config_subtree_cache, config_subtree_cache_bytes),
            roots_map: forest_state.roots_map,
            roots_list: forest_state.roots_list,
            root_entries: forest_state.root_entries,
            tails_map: forest_state.tails_map,
            tails_list: forest_state.tails_list,
            timings,
        })
    }

    /// Rebuild the engine from the store instead of replaying it, and run
    /// the checks replay would otherwise have got by construction.
    ///
    /// Replay proves the store is consistent by re-deriving all of it. This
    /// reads only the roots and the artifacts beneath them, so what it can
    /// still afford to prove is chosen deliberately:
    ///
    /// - every reconstructed root's filter merkleizes to the `bloom_root`
    ///   the store committed (in `build_fast_state`, per band) — the check
    ///   that stops a wrong index list from silently forking every later
    ///   epoch;
    /// - the forest those roots form digests to `manifest.forest_digest`,
    ///   which binds the root list and every meta record it names;
    /// - the epoch index is contiguous and strictly increasing in BOTH
    ///   coordinate spaces, gives every epoch the leaf count its op count
    ///   and the committed cap imply, and ends exactly at the committed
    ///   entry count, leaf count, and epoch;
    /// - leaf counts agree three ways (manifest, root sizes, `leaf.log`)
    ///   and entry counts three ways (manifest, root sums, `entry.log`);
    /// - record counts line up across metas, parents, runs, `leaf.anc`,
    ///   and the filter store;
    /// - the roots are unparented and the tail leaves unclaimed — the same
    ///   two checks replay ends with, verbatim.
    ///
    /// What it gives up is the per-record byte audit of every meta, parent,
    /// anc, run, and filter artifact in the store. That is a real
    /// difference, and it is why `fast_open` is off by default.
    #[allow(clippy::too_many_arguments)]
    fn rebuild_from_store(
        config: &StoreConfig,
        man: &Manifest,
        entries: &EntryLog,
        leaves: &LeafLog,
        epochs: &EpochLog,
        metas: &NodeMetaStore,
        parents: &ParentStore,
        anc: Option<&AncLog>,
        runs: Option<&RunStore>,
        filters: Option<&FilterStore>,
        committed_filters: &FilterCounts,
        timings: &mut CommitTimings,
    ) -> io::Result<FastRebuild> {
        let bad = |msg: String| io::Error::new(io::ErrorKind::InvalidData, msg);
        let filters = filters.ok_or_else(|| {
            bad("fast open requires a filter store (tier policy checked at entry)".into())
        })?;

        let t0 = Instant::now();
        let index = fast_open::EpochIndex::load(epochs, config.max_entries_per_leaf)?;
        fast_open::verify_epoch_index(&index, man.n_entries, man.n_leaves, man.epoch)?;
        let input = fast_open::FastOpenInput {
            mkl: (config.m, config.k, config.lam),
            cap: config.max_entries_per_leaf,
            min_level: config.min_meta_level,
            manifest: man,
            entries,
            leaves,
            metas,
            filters,
            runs,
        };
        let state = fast_open::build_fast_state(&input)?;
        timings.fast_roots += t0.elapsed();

        let t0 = Instant::now();
        fast_open::verify_root_hashes(&state.roots)?;
        fast_open::verify_counts(&input, |level| parents.count(level), man.n_leaves)?;
        if filters.counts() != *committed_filters {
            return Err(bad("filter-store record counts do not match manifest".into()));
        }
        let root_leaves: u64 = state.roots.iter().map(|r| r.size as u64).sum();
        if root_leaves != man.n_leaves || leaves.len() != man.n_leaves {
            return Err(bad(
                "leaf count mismatch between manifest, leaf.log, and the reconstructed forest"
                    .into(),
            ));
        }
        if entries.len() != man.n_entries {
            return Err(bad(format!(
                "entry.log holds {} entries, the manifest committed {}",
                entries.len(),
                man.n_entries
            )));
        }
        if let Some(anc) = anc {
            if anc.len() != man.n_leaves {
                return Err(bad("leaf.anc record count diverged from leaf count".into()));
            }
            for tail in &man.tail_trees {
                for &(start, len) in &tail.runs {
                    anc.verify_run_none(start, len as u64)?;
                }
            }
        }
        for &(level, rec) in &man.roots {
            if rec != REC_NONE && parents.get(level, rec)? != REC_NONE {
                return Err(bad(format!(
                    "forest root at level {level} record {rec} has a parent pointer"
                )));
            }
        }
        timings.fast_checks += t0.elapsed();

        let mut server = KTServer::new(
            config.m,
            config.k,
            config.lam,
            config.max_entries_per_leaf,
            config.bucket_leaves,
        );
        server.epoch_build_threads = resolve_ingest_threads(config.ingest_threads);
        // Always, regardless of `detach_after_commit`: the reconstructed
        // roots have no subtrees, so this engine cannot serve proofs
        // anyway (the store does, via `DiskSource`), and retaining a
        // per-label index and every epoch bundle would re-introduce the
        // O(n) RAM that fast open exists to avoid.
        server.set_scale_ingest(true);
        server.forest.roots = state.roots;
        server.forest.n_leaves = man.n_leaves as usize;
        // The entry count comes from the roots that were just
        // reconstructed, and must agree with the manifest — the next
        // commit writes it back, so a fast open that disagreed with
        // replay here would publish a different manifest.
        server.forest.n_entries = server.forest.roots.iter().map(|r| r.n_entries).sum();
        if server.forest.n_entries != man.n_entries {
            return Err(bad(format!(
                "reconstructed roots hold {} entries but the manifest says {}",
                server.forest.n_entries, man.n_entries
            )));
        }
        server.forest.current_epoch = man.epoch;
        // The roots were installed directly rather than carried, so nothing
        // has maintained the running filter: rebuild it from the trees below
        // bucket size — its definition — and hold the result to the value the
        // manifest committed. The digest check below would catch a wrong
        // running filter too, since the head folds it in, but only as an
        // unattributed digest mismatch.
        let t0 = Instant::now();
        server.forest.recompute_running();
        if server.forest.running_root() != man.running_root {
            return Err(bad(
                "running filter rebuilt from the open bucket's trees does not match the \
                 manifest's running_root"
                    .into(),
            ));
        }
        if server.forest.forest_root() != man.forest_digest {
            return Err(bad("reconstructed forest digest does not match manifest".into()));
        }
        timings.fast_checks += t0.elapsed();
        if state.gap_roots > 0 && stage_timing_every() > 0 {
            eprintln!(
                "fast open: {} root(s) had no covering filter artifact and were recomputed \
                 from leaf keys",
                state.gap_roots
            );
        }
        timings.epochs = epochs.len();
        timings.entries = man.n_entries;
        timings.leaves = man.n_leaves;
        Ok(FastRebuild { server, forest: state.forest })
    }

    /// Ingest one epoch of `(label, value)` ops durably. Labels must be
    /// exactly [`LABEL_LEN`] bytes and values exactly [`VALUE_LEN`] bytes
    /// (the fixed-record design point); labels are raw bytes — no UTF-8
    /// requirement.
    pub fn commit_epoch(
        &mut self,
        entries: &[(&[u8], &[u8])],
        ts: u64,
    ) -> io::Result<EpochBundle> {
        Ok(self
            .commit_epoch_stop_after(entries, ts, CommitStage::Committed)?
            .expect("full commit always produces a bundle"))
    }

    /// Run the commit protocol up to and including `stop` — crash-simulation
    /// support (see [`CommitStage`]). Returns the bundle if the RAM engine
    /// stage was reached.
    pub fn commit_epoch_stop_after(
        &mut self,
        entries: &[(&[u8], &[u8])],
        ts: u64,
        stop: CommitStage,
    ) -> io::Result<Option<EpochBundle>> {
        // Ingest rule: last write per IDENTITY wins within a batch.
        // Deduping HERE — before the entry-log append — keeps the log 1:1
        // with the forest, and gives each identity at most one entry per
        // commit (KTServer::add_epoch_bytes dedupes by label, a no-op
        // on the distinct labels derived below).
        let deduped = dedupe_epoch_entries_bytes(entries);
        if deduped.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty epoch"));
        }
        // One commit is one leaf: a leaf's position is its epoch and the
        // merge is a canonical append. The cap bounds the batch.
        let cap = self.config.max_entries_per_leaf;
        if crate::fmn::slice_batch(deduped.len(), cap).len() != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a commit is one leaf: {} entries do not fit one leaf at cap {cap}",
                    deduped.len()
                ),
            ));
        }
        for (id, value) in &deduped {
            if id.len() != LABEL_LEN || value.len() != VALUE_LEN {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "entry must be {LABEL_LEN}-byte identity + {VALUE_LEN}-byte value, got {}+{}",
                        id.len(),
                        value.len()
                    ),
                ));
            }
        }
        let sk = self.config.vrf_secret.as_ref().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "commit needs the VRF secret (StoreConfig::with_vrf_secret)",
            )
        })?;

        // Stage 1: labels, then the three entry logs.
        let first_entry_pos = self.entries.len();
        let first_leaf_pos = self.leaves.len();
        let n_ops = deduped.len() as u64;
        let ids: Vec<IdKey> = deduped.iter().map(|(id, _)| (*id).try_into().unwrap()).collect();
        // The batch becomes leaf `first_leaf_pos`, which fixes its bucket,
        // and the bucket alone fixes every label: lab(id, w). No index
        // probe, no history.
        let t0 = Instant::now();
        let w = bucket_of(first_leaf_pos, self.config.bucket_leaves);
        let derived = derive_labels(sk, &ids, w);
        self.timings.label_derive += t0.elapsed();
        // Then the leaf in trie order of its LABELS: the stage-1 append
        // below and the engine both see this one permutation, so an
        // entry's offset in the leaf's window is its rank in the leaf's
        // trie — what lets a persisted trie top name a prefix's entries as
        // one window. One commit is one leaf, so the batch is one slice.
        let mut order: Vec<usize> = (0..deduped.len()).collect();
        order.sort_by_cached_key(|&i| key_hash(&derived[i]));
        let ops: Vec<IngestOp> = order
            .iter()
            .map(|&i| IngestOp {
                id: ids[i],
                label: derived[i],
                value: deduped[i].1.try_into().unwrap(),
            })
            .collect();
        // Entry i lands at first_entry_pos + i by construction; the index
        // learns the positions without reading anything.
        let t0 = Instant::now();
        let items: Vec<(IdKey, u64)> = ops
            .iter()
            .enumerate()
            .map(|(i, op)| (op.id, first_entry_pos + i as u64))
            .collect();
        self.index.insert_batch(&items);
        self.timings.index_probe += t0.elapsed();
        let t0 = Instant::now();
        for (i, op) in ops.iter().enumerate() {
            let pos = self.entries.append(&op.label, &op.value)?;
            debug_assert_eq!(pos, first_entry_pos + i as u64);
            self.ids.append(&op.id)?;
        }
        self.timings.leaf_append += t0.elapsed();
        if stop == CommitStage::EntriesAppended {
            return Ok(None);
        }
        let t0 = Instant::now();
        if self.config.fsync {
            self.entries.sync()?;
            self.ids.sync()?;
        }
        self.timings.leaf_sync += t0.elapsed();
        if stop == CommitStage::EntriesSynced {
            return Ok(None);
        }

        // Stage 2: RAM engine, leaf records, node metas, path index,
        // filters, bundle, epoch record. The engine sees labels only.
        let labelled: Vec<(&[u8], &[u8])> =
            ops.iter().map(|op| (&op.label[..], &op.value[..])).collect();
        let t0 = Instant::now();
        let bundle = self.server.add_epoch_bytes(&labelled);
        let forest_digest = self.server.forest.forest_root();
        self.timings.engine += t0.elapsed();
        let n_leaves = total_leaves(&mut self.server.forest);
        let want_leaves = leaves_for_ops(n_ops, self.config.max_entries_per_leaf);
        if n_leaves != first_leaf_pos + want_leaves {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "epoch of {n_ops} entries at cap {} produced {} leaves, expected {want_leaves}",
                    self.config.max_entries_per_leaf,
                    n_leaves - first_leaf_pos
                ),
            ));
        }
        if self.server.forest.n_entries != first_entry_pos + n_ops {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "forest entry count diverged from entry.log",
            ));
        }
        let mut stores = PersistStores {
            metas: &mut self.metas,
            leaves: &mut self.leaves,
            trie_top: self.trie_top.as_mut(),
            parents: &mut self.parents,
            anc: self.anc.as_mut(),
            runs: self.runs.as_mut(),
            filters: &mut self.filters,
        };
        let mut ctx = PersistCtx {
            old_roots: &self.roots_map,
            old_tails: &self.tails_map,
            min_level: self.config.min_meta_level,
            mklam: (self.config.m, self.config.k, self.config.lam),
            trie_top_depth: self.config.trie_top_depth,
            verify_filters: false,
            next_leaf_pos: first_leaf_pos,
            next_entry_pos: first_entry_pos,
        };
        let t0 = Instant::now();
        let out =
            persist_forest_nodes(&mut stores, &mut ctx, &self.server.forest, &mut MetaMode::Write)?;
        self.timings.persist_walk += t0.elapsed();
        if ctx.next_leaf_pos != n_leaves || ctx.next_entry_pos != first_entry_pos + n_ops {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "persist walk visited a wrong number of new leaves or entries",
            ));
        }
        if self.leaves.len() != n_leaves {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "leaf.log records diverged from the forest's leaf count",
            ));
        }
        if let Some(log) = &self.trie_top {
            if log.len() != n_leaves {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "leaf.trie records diverged from the forest's leaf count",
                ));
            }
        }
        self.roots_list = out.roots_list;
        self.roots_map = out.roots_map;
        self.root_entries = out.root_entries;
        self.tails_list = out.tails_list;
        self.tails_map = out.tails_map;
        if self.config.min_meta_level == 0 && self.metas.count(0) != n_leaves {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "level-0 meta records diverged from leaf count",
            ));
        }
        let t0 = Instant::now();
        let bundle_bytes = serialize_bundle(&bundle);
        self.epochs.append(
            bundle.epoch,
            (first_entry_pos, n_ops as u32),
            (first_leaf_pos, want_leaves as u32),
            ts,
            &bundle_bytes,
        )?;
        self.timings.epoch_log_append += t0.elapsed();
        if stop == CommitStage::MetaAppended {
            return Ok(Some(bundle));
        }
        let t0 = Instant::now();
        if self.config.fsync {
            self.leaves.sync()?;
            if let Some(log) = &self.trie_top {
                log.sync()?;
            }
            self.metas.sync_all()?;
            self.parents.sync_all()?;
            if let Some(anc) = &self.anc {
                anc.sync()?;
            }
            if let Some(rs) = &self.runs {
                rs.sync()?;
            }
            if let Some(fs) = &self.filters {
                fs.sync_all()?;
            }
            self.epochs.sync()?;
        }
        self.timings.meta_sync += t0.elapsed();
        if stop == CommitStage::MetaSynced {
            return Ok(Some(bundle));
        }

        // Stage 3: manifest — the commit point.
        let t_manifest = Instant::now();
        let mut level_counts = BTreeMap::new();
        for level in self.metas.levels() {
            level_counts.insert(level, self.metas.count(level));
        }
        // The running filter over the open bucket. Only its root is stored:
        // the bits are rebuilt at open from the trees below bucket size,
        // which is the definition, and checked against this.
        let running_root = self.server.forest.running_root();
        let manifest = Manifest {
            epoch: bundle.epoch,
            n_leaves,
            n_entries: self.server.forest.n_entries,
            forest_digest,
            m: self.config.m,
            k: self.config.k,
            lam: self.config.lam,
            min_meta_level: self.config.min_meta_level,
            max_entries_per_leaf: self.config.max_entries_per_leaf,
            trie_top_depth: self.config.trie_top_depth,
            bucket_leaves: self.config.bucket_leaves,
            vrf_pk: sk.public_key().0,
            running_root,
            entry_log_bytes: self.entries.byte_len(),
            entry_id_bytes: self.ids.byte_len(),
            leaf_log_bytes: self.leaves.byte_len(),
            epochs_idx_bytes: self.epochs.idx_byte_len(),
            bundles_bytes: self.epochs.bundles_byte_len(),
            trie_top_bytes: self.trie_top.as_ref().map_or(0, |t| t.byte_len()),
            level_counts,
            roots: self.roots_list.clone(),
            root_entries: self.root_entries.clone(),
            filter_counts: self
                .filters
                .as_ref()
                .map(|f| f.counts())
                .unwrap_or_default(),
            tail_trees: self.tails_list.clone(),
        };
        manifest.write_with_fsync(&self.dir, self.config.fsync)?;
        Manifest::prune(&self.dir, MANIFESTS_KEPT)?;
        self.timings.manifest += t_manifest.elapsed();
        // Only once the manifest is published: everything below the roots
        // is now durable and re-readable, so the engine can drop it.
        let t0 = Instant::now();
        if self.config.detach_after_commit {
            self.server.forest.detach_subtrees();
        }
        self.timings.detach += t0.elapsed();
        // Also only once the manifest is published: the index may now
        // persist everything up to the committed entry count. Doing it
        // earlier would let a crash leave an index that claims entries the
        // manifest does not have — and a `commit_epoch_stop_after` that
        // stops before stage 3 never reaches this line, which is exactly
        // the crash it emulates.
        let t0 = Instant::now();
        self.index.post_commit(first_entry_pos + n_ops)?;
        self.timings.index_maintain += t0.elapsed();
        self.timings.epochs += 1;
        self.timings.entries += n_ops;
        self.timings.leaves += want_leaves;
        let every = stage_timing_every();
        if every > 0 && self.timings.epochs % every == 0 {
            eprintln!("{}", self.timings.report("commit"));
        }
        Ok(Some(bundle))
    }

    /// Current forest roots in forest order as `(level, record index)`;
    /// tail roots carry [`REC_NONE`] and appear in [`tail_trees`](Self::tail_trees).
    pub fn forest_roots(&self) -> &[(u32, u64)] {
        &self.roots_list
    }

    /// Sub-band subtrees rebuilt by the serving layer, shared across
    /// requests.
    pub fn node_cache(&self) -> &SubBandCache {
        &self.node_cache
    }

    /// What the serving caches currently hold: `(sub-band subtrees,
    /// their resident bytes, resident bytes of decoded filter artifacts)`.
    ///
    /// A benchmark uses this to decide when a warm-up is *finished*
    /// rather than guessing a duration — a fixed warm-up time is not
    /// comparable across cells, since it delivers proportionally fewer
    /// warming requests the fewer workers (or the slower the
    /// configuration) a cell runs. Compare against the budgets in
    /// [`config`](Self::config) to tell "everything is resident" from
    /// "at capacity and evicting"; both are steady states, and which one
    /// a workload reaches says something about the workload.
    pub fn serving_cache_state(&self) -> (usize, usize, usize) {
        (
            self.node_cache.len(),
            self.node_cache.cached_bytes(),
            self.filters.as_ref().map_or(0, |f| f.cached_bytes()),
        )
    }

    /// The decoded-filter cache's hit/miss/sweep/replaced counters since
    /// open; zeros when the store has no filter store. Monotone: a
    /// benchmark differences two reads around the cell it measures.
    pub fn serving_cache_counters(&self) -> ArtifactCacheCounters {
        self.filters.as_ref().map(|f| f.cache_counters()).unwrap_or_default()
    }

    /// Drop everything the serving layer has cached, returning the store
    /// to the state a fresh open would serve from — what a cold-latency
    /// measurement needs.
    pub fn drop_serving_caches(&self) {
        self.node_cache.clear();
        if let Some(fs) = &self.filters {
            fs.clear_cache();
        }
    }

    pub fn tail_trees(&self) -> &[TailTree] {
        &self.tails_list
    }

    pub fn config(&self) -> &StoreConfig {
        &self.config
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// `entry.log` — the `(label, value)` ops by entry position.
    pub fn entry_log(&self) -> &EntryLog {
        &self.entries
    }

    /// `leaf.log` — one summary record per FMN leaf.
    pub fn leaf_log(&self) -> &LeafLog {
        &self.leaves
    }

    /// `leaf.trie` — the persisted trie tops, when the store keeps them.
    pub fn leaf_trie_log(&self) -> Option<&LeafTrieLog> {
        self.trie_top.as_ref()
    }

    /// Depth of the persisted trie tops (0 = none).
    pub fn trie_top_depth(&self) -> u32 {
        self.config.trie_top_depth
    }

    /// `entry.id` — the identity each entry was written under.
    pub fn id_log(&self) -> &IdLog {
        &self.ids
    }

    /// Leaves per bucket (`L`).
    pub fn bucket_leaves(&self) -> u64 {
        self.config.bucket_leaves
    }

    /// The VRF public key committed labels verify under: the manifest's
    /// once an epoch is committed, else the configured secret's.
    pub fn vrf_pk(&self) -> Option<vrf::PublicKey> {
        if let Some(sk) = &self.config.vrf_secret {
            return Some(sk.public_key());
        }
        Manifest::load_latest(&self.dir).ok().flatten().map(|m| vrf::PublicKey(m.vrf_pk))
    }

    /// The configured VRF secret, when the store has one.
    pub fn vrf_secret(&self) -> Option<&SecretKey> {
        self.config.vrf_secret.as_ref()
    }

    pub fn epoch_log(&self) -> &EpochLog {
        &self.epochs
    }

    pub fn node_metas(&self) -> &NodeMetaStore {
        &self.metas
    }

    pub fn parent_store(&self) -> &ParentStore {
        &self.parents
    }

    /// The `leaf.anc` log, when `min_meta_level > 0`.
    pub fn anc_log(&self) -> Option<&AncLog> {
        self.anc.as_ref()
    }

    /// The `runs/L{min}` store, when `min_meta_level > 0`.
    pub fn run_store(&self) -> Option<&RunStore> {
        self.runs.as_ref()
    }

    pub fn label_index(&self) -> &LabelStore {
        &self.index
    }

    /// Wait for the disk index's background merger to go idle and adopt
    /// what it produced. A no-op in RAM mode. Nothing on the serving or
    /// commit path calls this — it exists so a test or a benchmark can
    /// observe a settled run layout instead of racing one.
    pub fn drain_index_merges(&mut self) -> io::Result<()> {
        match &mut self.index {
            LabelStore::Ram(_) => Ok(()),
            LabelStore::Disk(ix) => ix.drain_merges(),
        }
    }

    /// The filter tier store, when a tier policy is configured.
    pub fn filter_store(&self) -> Option<&FilterStore> {
        self.filters.as_ref()
    }
}

/// One ingested op, resolved: what the two entry logs record for it.
struct IngestOp {
    id: IdKey,
    label: [u8; LABEL_LEN],
    value: [u8; VALUE_LEN],
}

/// The batch's labels: every op of a commit landing in bucket `w` is
/// labelled `lab(id, w) = VRF(sk, id ‖ w)`. ECVRF proves run in parallel
/// over the batch: this is ingest, where parallelism is allowed; proving
/// stays single-threaded.
fn derive_labels(sk: &SecretKey, ids: &[IdKey], w: u64) -> Vec<[u8; LABEL_LEN]> {
    ids.par_iter().map(|id| sk.label(&vrf::bucket_alpha(id, w)).0).collect()
}

/// Total leaf count across the forest (drains any pending build first).
fn total_leaves(forest: &mut FMNForest) -> u64 {
    // forest_root drains pending background builds before we read `roots`.
    let _ = forest.forest_root();
    forest.roots.iter().map(|r| r.size as u64).sum()
}

/// Whether the walk appends fresh records or, during replay, re-derives the
/// creation order and verifies each stored record (per-level cursors track
/// the next expected record index).
enum MetaMode<'a> {
    Write,
    Verify(&'a mut BTreeMap<u32, u64>),
}

/// What the walk produced for one subtree root.
enum NodePersist {
    /// Level ≥ min: the node's meta record index.
    Stored(u64),
    /// Level < min: the node's leaf-run list (nothing persisted per-node).
    Tail(Vec<LeafRun>),
}

/// The mutable stores the walk appends to / verifies against.
struct PersistStores<'a> {
    metas: &'a mut NodeMetaStore,
    leaves: &'a mut LeafLog,
    trie_top: Option<&'a mut LeafTrieLog>,
    parents: &'a mut ParentStore,
    anc: Option<&'a mut AncLog>,
    runs: Option<&'a mut RunStore>,
    filters: &'a mut Option<FilterStore>,
}

/// Walk-wide immutable context plus the new-leaf and new-entry cursors.
struct PersistCtx<'a> {
    old_roots: &'a HashMap<RootKey, (u32, u64)>,
    old_tails: &'a HashMap<RootKey, TailTree>,
    min_level: u32,
    mklam: (u32, u32, u32),
    /// Depth of the trie top written per leaf (0 = none).
    trie_top_depth: u32,
    verify_filters: bool,
    /// Next `leaf.log` position to hand to a newly visited leaf. The walk
    /// (roots in forest order, left-then-right, skipping old subtrees)
    /// visits this epoch's new leaves exactly in insertion order — the
    /// invariant that makes level-0 record `i` leaf position `i`.
    next_leaf_pos: u64,
    /// Next `entry.log` position, advanced by each new leaf's entry count.
    ///
    /// The engine slices a batch into leaves in order and the walk visits
    /// them in that same order, so this cursor reproduces exactly where
    /// stage 1 put each leaf's entries — which is why a leaf record can
    /// name its window without the engine ever knowing about `entry.log`.
    /// The caller checks the final value against the epoch record.
    next_entry_pos: u64,
}

/// What [`StorePipeline::rebuild_from_store`] produces: the engine and the
/// root bookkeeping replay would otherwise have built.
struct FastRebuild {
    server: KTServer,
    forest: ForestPersist,
}

/// The walk's output: the new forest root state.
///
/// `pub(crate)` because [`fast_open`](super::fast_open) produces one
/// without walking anything — reconstructing this from the manifest is
/// most of what open-without-replay means.
/// What identifies a forest root across epochs: `(level, first leaf
/// position)`. NOT its hash. Positions are epochs and no digest carries
/// one, so two epochs whose batches coincide — the same identities under
/// the same per-bucket labels with the same values — commit byte-identical
/// leaves, and a merge of two such leaves is identical to any other. Keyed
/// by hash, the walk took the twin for the root it had already stored and
/// skipped it (2026-10-07; "persist walk visited a wrong number of new
/// leaves"). A root's position is unique by construction.
pub(crate) type RootKey = (u32, u64);

#[derive(Default)]
pub(crate) struct ForestPersist {
    pub(crate) roots_list: Vec<(u32, u64)>,
    /// Entries under each root, parallel to `roots_list`.
    pub(crate) root_entries: Vec<u64>,
    pub(crate) roots_map: HashMap<RootKey, (u32, u64)>,
    pub(crate) tails_list: Vec<TailTree>,
    pub(crate) tails_map: HashMap<RootKey, TailTree>,
}

/// Walk the forest post-order, stopping at subtrees whose roots were forest
/// roots before this epoch — everything else was created this epoch and
/// gets persisted (or verified) child-first, so creation order is
/// deterministic and children always precede parents in the files.
///
/// Per new LEAF: a `leaf.log` record (its committed summary plus the
/// entry window it was built over) and, when `min_meta_level > 0`, a
/// fresh `leaf.anc` slot.
///
/// Per new node at level ≥ min: a node meta + a parent slot (its children's
/// parent slots are backfilled), plus filter artifacts per the tier policy.
/// At level == min > 0: additionally its leaf-run list, and its leaves'
/// `leaf.anc` slots are backfilled. Below min nothing is persisted per
/// node — run lists propagate upward in RAM, and roots below min are
/// returned as inline [`TailTree`] records.
fn persist_forest_nodes(
    stores: &mut PersistStores<'_>,
    ctx: &mut PersistCtx<'_>,
    forest: &FMNForest,
    mode: &mut MetaMode<'_>,
) -> io::Result<ForestPersist> {
    let mut out = ForestPersist::default();
    // Roots are in position order (the MMR's largest-first order IS leaf
    // order), so a running sum of their sizes is each root's first leaf.
    let mut first_leaf = 0u64;
    for root in &forest.roots {
        let level = (root.size as u64).trailing_zeros();
        let n_entries = root.n_entries;
        let key: RootKey = (level, first_leaf);
        match persist_node(stores, ctx, root, first_leaf, mode)? {
            NodePersist::Stored(rec) => {
                out.roots_list.push((level, rec));
                out.root_entries.push(n_entries);
                out.roots_map.insert(key, (level, rec));
            }
            NodePersist::Tail(runs) => {
                // A tail root can survive many epochs, and ingest may have
                // detached its children in between to stay O(log n) in memory
                // (`FMNForest::detach_subtrees`). Its pair hash is then gone
                // from RAM, but the previous manifest recorded it for this
                // exact root — reuse that. Only a tail actually built this
                // epoch still has children to hash.
                let inner = match ctx.old_tails.get(&key) {
                    Some(prev) => prev.inner,
                    None => inner_hash(root)?,
                };
                let tail = TailTree {
                    level,
                    hash: root.hash,
                    bloom_root: root.bloom_root,
                    n_entries,
                    inner,
                    runs,
                };
                out.roots_list.push((level, REC_NONE));
                out.root_entries.push(n_entries);
                out.tails_list.push(tail.clone());
                out.tails_map.insert(key, tail);
            }
        }
        first_leaf += root.size as u64;
    }
    Ok(out)
}

/// The hash an absence-script cover emits for `node`: the pair hash of
/// its children (zero for a leaf). Persisted per record so serving never
/// has to materialize children just to cover a node — see
/// [`NodeMeta::inner`](super::node_meta::NodeMeta::inner).
///
/// Errors rather than guessing when `node` is interior but has no children.
/// That happens after [`FMNForest::detach_subtrees`] drops a persisted
/// subtree to keep ingest memory O(log n), and the pair hash is simply not
/// recoverable from what is left. Returning zeros there — treating a
/// detached interior node as a leaf — would write a cover hash no verifier
/// will accept, so it is better to refuse the commit
/// than to persist a record that serves bad proofs.
fn inner_hash(node: &FMNNode) -> io::Result<[u8; 32]> {
    match (node.left.as_deref(), node.right.as_deref()) {
        (Some(l), Some(r)) => Ok(h3(&[INNER_HASH_PREFIX], &l.hash, &r.hash)),
        // A leaf covers nothing, so zero is its honest value.
        _ if node.size <= 1 => Ok([0u8; 32]),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "inner hash of a detached interior node (size {}); its children \
                 were dropped, so the cover hash cannot be recomputed here",
                node.size
            ),
        )),
    }
}

/// Write (or verify) one new leaf's `leaf.log` record and, above the band
/// floor, its fresh `leaf.anc` slot; returns its leaf position.
///
/// The record's entry window comes from the walk's entry cursor rather
/// than from the node: the engine builds leaves from a batch and knows
/// nothing about `entry.log`, while the walk visits this epoch's leaves
/// in exactly the order stage 1 appended their entries. The record is the
/// leaf's committed summary, so writing it here — after the engine has
/// built the leaf — is what makes the trie root and filter root durable
/// alongside the entries they cover.
fn persist_leaf(
    stores: &mut PersistStores<'_>,
    ctx: &mut PersistCtx<'_>,
    node: &FMNNode,
    mode: &MetaMode<'_>,
) -> io::Result<u64> {
    let pos = ctx.next_leaf_pos;
    let record = LeafRecord::of(node, ctx.next_entry_pos);
    debug_assert_eq!(record.hash(), node.hash, "leaf record must reproduce the leaf hash");
    match mode {
        MetaMode::Write => {
            let got = stores.leaves.append(&record)?;
            if got != pos {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("leaf.log appended record {got}, walk expected {pos}"),
                ));
            }
            if let Some(anc) = stores.anc.as_mut() {
                anc.append_none()?;
            }
        }
        MetaMode::Verify(_) => {
            let stored = stores.leaves.read(pos)?;
            if stored != record {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("replayed leaf record at position {pos} differs from disk"),
                ));
            }
        }
    }
    // The trie top: derived from the trie the engine already built for
    // this leaf, so it costs a walk of 2^(depth+1) nodes and no hashing.
    if let Some(log) = stores.trie_top.as_mut() {
        let body = node.leaf_body().map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidData, format!("leaf {pos} has no body: {e}"))
        })?;
        let top = body.trie().top(ctx.trie_top_depth);
        match mode {
            MetaMode::Write => {
                let got = log.append(&top)?;
                if got != pos {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("leaf.trie appended record {got}, walk expected {pos}"),
                    ));
                }
            }
            MetaMode::Verify(_) => {
                if log.read_raw(pos)? != top.to_bytes() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("replayed leaf trie top at position {pos} differs from disk"),
                    ));
                }
            }
        }
    }
    ctx.next_leaf_pos += 1;
    ctx.next_entry_pos += node.n_entries;
    Ok(pos)
}

/// `first_leaf` is the position of the node's leftmost leaf: with `level`
/// it is the node's [`RootKey`], which is how a subtree that was already a
/// root before this epoch is recognized. Never by hash — see [`RootKey`].
fn persist_node(
    stores: &mut PersistStores<'_>,
    ctx: &mut PersistCtx<'_>,
    node: &FMNNode,
    first_leaf: u64,
    mode: &mut MetaMode<'_>,
) -> io::Result<NodePersist> {
    let level = (node.size as u64).trailing_zeros();
    let key: RootKey = (level, first_leaf);
    if let Some(&(_, rec)) = ctx.old_roots.get(&key) {
        return Ok(NodePersist::Stored(rec));
    }
    if let Some(tail) = ctx.old_tails.get(&key) {
        return Ok(NodePersist::Tail(tail.runs.clone()));
    }
    let structure = |msg: &str| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("persist walk: {msg} at level {level}"),
        )
    };

    let children = match (node.left.as_deref(), node.right.as_deref()) {
        (Some(l), Some(r)) => {
            let half = (node.size as u64) / 2;
            Some((
                persist_node(stores, ctx, l, first_leaf, mode)?,
                persist_node(stores, ctx, r, first_leaf + half, mode)?,
            ))
        }
        _ => None,
    };

    if level < ctx.min_level {
        // Below the persisted band: leaf records plus run lists.
        return Ok(NodePersist::Tail(match children {
            None => vec![(persist_leaf(stores, ctx, node, mode)?, 1)],
            Some((NodePersist::Tail(l), NodePersist::Tail(r))) => concat_runs(l, r),
            Some(_) => return Err(structure("stored child below min_meta_level")),
        }));
    }

    let (left_rec, right_rec, runs) = match children {
        None => {
            // min == 0 leaf: level-0 record index == leaf position, which
            // the meta append below is checked against.
            let leaf_pos = persist_leaf(stores, ctx, node, mode)?;
            if leaf_pos != stores.metas.count(0) && matches!(mode, MetaMode::Write) {
                return Err(structure("level-0 meta records fell out of step with leaf.log"));
            }
            (REC_NONE, REC_NONE, None)
        }
        Some((NodePersist::Stored(l), NodePersist::Stored(r))) => (l, r, None),
        Some((NodePersist::Tail(l), NodePersist::Tail(r))) => {
            if level != ctx.min_level {
                return Err(structure("tail children above min_meta_level"));
            }
            (REC_NONE, REC_NONE, Some(concat_runs(l, r)))
        }
        Some(_) => return Err(structure("mixed stored/tail children")),
    };

    let meta = NodeMeta {
        hash: node.hash,
        // Above bucket height the node has no filter. The record keeps its
        // fixed size with an all-zero slot, which nothing ever reads: the
        // node's digest commits to no filter, and both `fast_open` and
        // `DiskSource` derive the absence from the LEVEL, checking the slot
        // is zero rather than trusting it.
        bloom_root: node.bloom_root.unwrap_or([0u8; 32]),
        left: left_rec,
        right: right_rec,
        inner: inner_hash(node)?,
    };
    let is_verify = matches!(mode, MetaMode::Verify(_));
    let rec = match mode {
        MetaMode::Write => {
            let rec = stores.metas.append(level, &meta)?;
            let prec = stores.parents.append_root(level)?;
            if prec != rec {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "parents L{level}: appended record {prec}, expected {rec} (misaligned with node metas)"
                    ),
                ));
            }
            rec
        }
        MetaMode::Verify(cursors) => {
            let cursor = cursors.entry(level).or_insert(0);
            let rec = *cursor;
            let stored = stores.metas.get(level, rec)?;
            if stored != meta {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("replayed node meta at level {level} record {rec} differs from disk"),
                ));
            }
            *cursor += 1;
            rec
        }
    };

    // Children acquire their (unique, permanent) parent pointer now.
    if left_rec != REC_NONE {
        for child in [left_rec, right_rec] {
            if is_verify {
                let stored = stores.parents.get(level - 1, child)?;
                if stored != rec {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "parent slot L{} record {child} holds {stored}, replay derived {rec}",
                            level - 1
                        ),
                    ));
                }
            } else {
                stores.parents.set_parent(level - 1, child, rec)?;
            }
        }
    }

    // Min-level nodes bind their leaf set: run list + anc backfill.
    if let Some(runs) = &runs {
        let rs = stores.runs.as_mut().ok_or_else(|| structure("no run store"))?;
        let anc = stores.anc.as_mut().ok_or_else(|| structure("no anc log"))?;
        if is_verify {
            rs.verify(rec, runs)?;
            for &(start, len) in runs {
                anc.verify_run(start, len as u64, rec)?;
            }
        } else {
            rs.append(rec, runs)?;
            for &(start, len) in runs {
                anc.backfill_run(start, len as u64, rec)?;
            }
        }
    }

    if let Some(fs) = stores.filters.as_mut() {
        // No filter artifacts above bucket height: there is no filter to
        // write. `stores_level` is already bounded by the policy's own
        // ceiling (`TierPolicy::max_filter_level`, bound to the bucket at
        // open), so the `bloom_root.is_some()` test is the belt to that
        // braces — they must agree, and the node's own form is the truth.
        if fs.stores_level(level)
            && node.bloom_root.is_some()
            && (!is_verify || ctx.verify_filters)
        {
            let (m, k, lam) = ctx.mklam;
            let node_bloom_root = node.bloom_root.expect("checked just above");
            let saturated = node_bloom_root == crate::bloom::saturated_bloom_root(m, lam);
            let indices = if saturated {
                Vec::new()
            } else {
                match node.try_get_sparse(m, k, lam) {
                    Some(v) => v,
                    None => {
                        // Nothing on the ingest path should land here: this
                        // materializes a dense 2^m/8 filter for one node.
                        // A builder that left nodes with an unreadable
                        // cache would still be CORRECT and would silently
                        // cost this on every node, so the counter is the
                        // tripwire (asserted zero in
                        // `parallel_ingest_builds_byte_identical_store`).
                        DENSE_FILTER_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                        node.get_bloom(m, k, lam).to_sparse()
                    }
                }
            };
            if is_verify {
                fs.verify_node(level, rec, &indices, saturated)?;
            } else {
                fs.append_node(level, rec, &indices, saturated)?;
            }
        }
    }
    Ok(NodePersist::Stored(rec))
}
