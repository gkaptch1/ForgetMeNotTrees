//! Disk-backed [`NodeSource`]: proofs generated from the store files
//! alone — entry and leaf records, node metas, parent pointers,
//! `leaf.anc`, run lists, and the filter tiers. The in-RAM forest is
//! never consulted.
//!
//! A lookup crosses both coordinate spaces once: the identity index
//! answers with the newest entry's ENTRY position, and the epoch index
//! maps it to the LEAF that holds it, which is where the membership path
//! starts.
//! Everything above that leaf — run lists, `leaf.anc`, node sizes — is
//! leaf-space throughout. Entries are proven under the label they were
//! committed with, which the entry record carries; a bare label cannot
//! be resolved here, only a position can.
//!
//! With persisted trie tops (`trie_top_depth > 0`) a stored leaf's trie
//! is never rebuilt whole: `leaf_trie` walks the leaf's `leaf.trie`
//! record, re-hashing every node on the key's path against the leaf
//! record's `trie_root`, and rebuilds only the sub-trie under the key's
//! prefix from that frontier slot's `entry.log` window — a few dozen
//! entries — composing the two halves into the proof a full walk would
//! give. The entry's rank comes free from its position, since each leaf
//! slice is stored in trie order. Sub-band rebuilds (`min_meta_level >
//! 0`) keep the whole-leaf path; the store refuses tops there.
//!
//! Node handles are either `Stored` (a node-meta record at a level ≥ the
//! band floor, or a leaf record at `min_meta_level == 0`) or `Ram` (a node
//! of a rebuilt sub-band subtree). Sub-band subtrees (below
//! `min_meta_level`, and the manifest tail trees) are rebuilt from their
//! leaf runs: each leaf comes back from its `leaf.log` record plus the
//! `entry.log` window that record names, checked against the record's own
//! digest, the leaves are carried in their positional (creation) order,
//! and the rebuilt root is verified against the committed meta / tail
//! record.
//!
//! Filter dispatch per stored level:
//! - dense band: stored raw filter + deep cache → `*_deep_cached` provers;
//! - anchor/cc tiers: bit tests OR seeded-EF `contains` over the node's
//!   descendant anchors at the covering anchor level (a node's filter is
//!   the OR of its descendants'), windows are the sorted union of their
//!   seeded range-extracts, proofs via the windowed provers;
//! - covering-anchor levels without a chunk cache: full decode + union,
//!   fresh sparse deep cache, windowed provers over the full range;
//! - no usable artifacts (e.g. a metas-only store): rebuild the filter
//!   from descendant leaf keys and take the native prover path.
//! All of these are byte-identical to the native provers (pinned by the
//! bloom.rs windowed-prover equivalence tests and the differentials).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use crate::bloom::{
    bloom_hashes, compute_chunk_tree_cache_sparse_deep, window_bit_range,
    windowed_bit_set_multi_proof, windowed_zero_chunk_proof, BloomChunkProof, BloomMultiProof,
    ProofWindow,
};
use crate::ef::{elias_fano_contains_seeded, elias_fano_range_extract_seeded};
use crate::fmn::{FMNNode, FmnError, LeafBody};
use crate::store::fast_open::{self, EpochIndex};
use crate::store::filter_store::{AnchorArtifact, DenseArtifact, SparseArtifact};
use crate::store::leaf_log::LeafRecord;
use crate::store::node_meta::NodeMeta;
use crate::store::{
    LeafRun, StorePipeline, TailTree, ANCHOR_SAMPLE_EVERY, LABEL_LEN, REC_NONE,
};
use crate::trie::{
    entry_hash, key_hash, same_prefix, value_hash, Absence, EntryTrie, TopTerminal, TrieError,
    TrieProof,
};
use crate::{h3, INNER_HASH_PREFIX};

pub use super::prover::EntryLocator;
use super::prover::{
    leaf_trie_from_body, AncestorStep, EntryAt, EntryPath, LeafTrieAnswer, NodeInfo, NodeSource,
};

/// Deep-cache skip for caches built on the fly (no stored cc record).
///
/// Any value yields byte-identical proofs — the skip decides how much of the
/// chunk tree the cache materializes, not what the proof says — so this is
/// purely a memory bound, and it has to scale with the filter size. A cache
/// at skip `s` over `l = m − log2(lam)` chunk levels holds
/// `2^(l−s+1) − 1` hashes of 32 B, so a fixed skip of 5 is 8 KiB at m = 20
/// and 128 MiB at the m = 30 design point — per node built on the fly.
///
/// `max(5, l − 14)` holds it at or below ~1 MiB: 8 KiB at m = 20 (skip 5,
/// unchanged, so test-scale behaviour is identical) and 1 MiB at m = 30
/// (l = 22, skip 8).
fn fallback_skip(m: u32, lam: u32) -> u32 {
    let l = ((1u64 << m) / lam.max(1) as u64).trailing_zeros();
    5.max(l.saturating_sub(14))
}

fn corrupt(msg: String) -> FmnError {
    FmnError::LeafNotFound(format!("disk source: {msg}"))
}

/// The entry the index pointed at must actually have been written under
/// the identity that was looked up.
///
/// Nothing downstream re-checks this: the value and its epoch go straight
/// into the answer, and the proof is built for whatever entry the position
/// names — so an index that returned a foreign position would serve one
/// identity's key under another's name, with a proof that verifies. The
/// `entry.id` record is one 16-byte read, so the compare is cheap. It
/// cannot trip while the index is a `HashMap` rebuilt from the same log;
/// it becomes load-bearing once positions come off disk.
fn check_id(want: &[u8; LABEL_LEN], got: &[u8; LABEL_LEN], pos: u64) -> Result<(), FmnError> {
    if want == got {
        return Ok(());
    }
    Err(corrupt(format!(
        "identity index sent identity {want:02x?} to entry {pos}, which holds {got:02x?}"
    )))
}

/// The entry a caller located by position must carry the label it is
/// about to be proven under — the same guard as [`check_id`], one level
/// down: the caller resolved the position from the identity index, and
/// the label is what the forest actually commits.
fn check_label(want: &[u8; LABEL_LEN], got: &[u8; LABEL_LEN], pos: u64) -> Result<(), FmnError> {
    if want == got {
        return Ok(());
    }
    Err(corrupt(format!(
        "entry {pos} was located for label {want:02x?} but holds {got:02x?}"
    )))
}

/// An identity's newest entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatestEntry {
    pub pos: u64,
    pub leaf: u64,
    pub label: [u8; LABEL_LEN],
    pub value: Vec<u8>,
}

impl LatestEntry {
    pub fn epoch(&self) -> u64 {
        self.leaf + 1
    }

    pub fn locator(&self) -> EntryLocator {
        EntryLocator { pos: self.pos, leaf: self.leaf, label: self.label }
    }

    pub fn at(&self) -> EntryAt {
        self.locator().at()
    }
}

#[derive(Clone)]
pub enum DiskNode {
    Stored { level: u32, rec: u64 },
    Ram(Arc<FMNNode>),
}

pub struct DiskSource<'a> {
    store: &'a StorePipeline,
    m: u32,
    k: u32,
    lam: u32,
    min: u32,
    /// Leaves per bucket — the height above which a stored node
    /// carries no filter, and so has no artifact and no `bloom_root`.
    bucket_leaves: u64,
    /// Depth of the store's persisted trie tops (0 = none): above 0, a
    /// stored leaf's trie is served from its top plus one sub-trie.
    trie_top_depth: u32,
    /// Each committed epoch's entry and leaf windows.
    epoch_ranges: EpochRanges,
    /// Node metas already read this request. Records are immutable once
    /// written, so this is pure deduplication: one `dfs_emit` visit asks
    /// for the same meta from `info`, `is_leaf`, `inner_hash`, and
    /// `children`.
    metas: RefCell<HashMap<(u32, u64), NodeMeta>>,
    /// Rebuilt min-level subtrees by meta record.
    subtrees: RefCell<HashMap<u64, Arc<FMNNode>>>,
    /// Rebuilt tail trees by root-list index.
    tails: RefCell<HashMap<usize, Arc<FMNNode>>>,
}

/// Every committed epoch's entry and leaf windows — the one O(#epochs)
/// read a [`DiskSource`] needs, and the only thing that maps an entry
/// position to the leaf holding it. Building a source per request (the
/// service layer does) would otherwise re-read the whole `epochs.idx` every
/// time, so callers that serve many queries between commits load this
/// once and pass it in via [`DiskSource::with_epochs`].
/// Cloning is a refcount bump, so one load can back many sources.
#[derive(Debug, Clone, Default)]
pub struct EpochRanges(Arc<EpochIndex>);

impl EpochRanges {
    pub fn load(store: &StorePipeline) -> std::io::Result<Self> {
        Ok(EpochRanges(Arc::new(EpochIndex::load(
            store.epoch_log(),
            store.config().max_entries_per_leaf,
        )?)))
    }

    pub(crate) fn index(&self) -> &EpochIndex {
        &self.0
    }

    /// Number of committed epochs covered.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<'a> DiskSource<'a> {
    pub fn new(store: &'a StorePipeline) -> std::io::Result<Self> {
        let ranges = EpochRanges::load(store)?;
        Ok(Self::with_epochs(store, ranges))
    }

    /// Build a source over epoch ranges loaded earlier (see
    /// [`EpochRanges`]). The ranges must describe the same committed
    /// epochs the store currently holds — reload them after every commit.
    pub fn with_epochs(store: &'a StorePipeline, ranges: EpochRanges) -> Self {
        let cfg = store.config();
        DiskSource {
            store,
            m: cfg.m,
            k: cfg.k,
            lam: cfg.lam,
            min: cfg.min_meta_level,
            bucket_leaves: cfg.bucket_leaves,
            trie_top_depth: cfg.trie_top_depth,
            epoch_ranges: ranges,
            metas: RefCell::new(HashMap::new()),
            subtrees: RefCell::new(HashMap::new()),
            tails: RefCell::new(HashMap::new()),
        }
    }

    /// The current entry for identity `id`, or `None` if it was never
    /// registered. Reads the identity index for the latest ENTRY
    /// position, checks `entry.id` at that position, then reads the entry
    /// record (its committed label and value) and maps the position to
    /// its leaf — everything [`NodeSource::entry_path`] needs.
    pub fn latest_entry(&self, id: &[u8]) -> Result<Option<LatestEntry>, FmnError> {
        let Ok(id): Result<[u8; LABEL_LEN], _> = id.try_into() else {
            return Ok(None);
        };
        let pos = self
            .store
            .label_index()
            .get(&id)
            .map_err(|e| corrupt(format!("identity index: {e}")))?;
        let Some(pos) = pos else {
            return Ok(None);
        };
        let got = self
            .store
            .id_log()
            .read(pos)
            .map_err(|e| corrupt(format!("entry.id {pos}: {e}")))?;
        check_id(&id, &got, pos)?;
        let (label, value) = self
            .store
            .entry_log()
            .read(pos)
            .map_err(|e| corrupt(format!("entry {pos}: {e}")))?;
        let leaf = self.leaf_of_entry(pos)?;
        Ok(Some(LatestEntry { pos, leaf, label, value: value.to_vec() }))
    }

    /// The leaf holding an entry.
    fn leaf_of_entry(&self, pos: u64) -> Result<u64, FmnError> {
        self.epoch_ranges
            .index()
            .leaf_of_entry(pos)
            .map_err(|e| FmnError::LeafNotFound(e.to_string()))
    }

    /// The entry's rank in its leaf's trie — its offset in the leaf's
    /// window, since the store writes each slice in trie order.
    fn rank_in_leaf(&self, pos: u64) -> Result<u32, FmnError> {
        self.epoch_ranges
            .index()
            .rank_in_leaf(pos)
            .map_err(|e| FmnError::LeafNotFound(e.to_string()))
    }

    /// One leaf's committed record.
    fn leaf_record(&self, pos: u64) -> Result<LeafRecord, FmnError> {
        self.store
            .leaf_log()
            .read(pos)
            .map_err(|e| corrupt(format!("leaf {pos}: {e}")))
    }

    /// One leaf, rebuilt from its record and entry window and verified
    /// against the digest that record commits to.
    ///
    /// Cached by leaf hash in the store's shared node cache: rebuilding
    /// costs a trie build plus `k` hashes per entry, which at a large cap
    /// is the most expensive thing a lookup does, and the result is
    /// immutable.
    fn stored_leaf(&self, pos: u64) -> Result<Arc<FMNNode>, FmnError> {
        let rec = self.leaf_record(pos)?;
        let hash = rec.hash();
        if let Some(node) = self.store.node_cache().get(&hash) {
            return Ok(node);
        }
        let node = fast_open::leaf_from_record(self.store.entry_log(), &rec, (self.m, self.k, self.lam))
            .map_err(|e| corrupt(e.to_string()))?;
        self.store.node_cache().insert(hash, Arc::clone(&node));
        Ok(node)
    }

    /// [`NodeSource::leaf_trie`] for a stored leaf with a persisted trie
    /// top: walk the top (every node on the path re-hashed against the
    /// leaf record's `trie_root`), then finish inside the top or in the
    /// sub-trie rebuilt from the frontier slot's entry window. Every
    /// entry read is checked against a hash the top bound to the root
    /// before anything about it goes into a proof.
    fn composed_leaf_trie(
        &self,
        leaf_pos: u64,
        keyhash: &[u8; 32],
    ) -> Result<LeafTrieAnswer, FmnError> {
        let rec = self.leaf_record(leaf_pos)?;
        let entry_at = |rank: u32| -> Result<([u8; 32], Vec<u8>), FmnError> {
            let pos = rec.first_entry + rank as u64;
            let (label, value) = self
                .store
                .entry_log()
                .read(pos)
                .map_err(|e| corrupt(format!("entry {pos} of leaf {leaf_pos}: {e}")))?;
            Ok((key_hash(&label), value.to_vec()))
        };
        // A one-entry trie is its entry node at the root: nothing to walk.
        if rec.n_entries == 1 {
            let (kh, value) = entry_at(0)?;
            if entry_hash(&kh, &value) != rec.trie_root {
                return Err(corrupt(format!(
                    "leaf {leaf_pos}: its one entry does not hash to its trie root"
                )));
            }
            let proof = TrieProof { anchor_depth: 0, bitmap: [0u8; 32], siblings: Vec::new() };
            return Ok(if kh == *keyhash {
                LeafTrieAnswer::Present { rank: 0, value, proof }
            } else {
                LeafTrieAnswer::Neighbour { keyhash: kh, value_hash: value_hash(&value), proof }
            });
        }
        let log = self
            .store
            .leaf_trie_log()
            .ok_or_else(|| corrupt("trie top depth set but the store has no leaf.trie".into()))?;
        let top = log.read(leaf_pos).map_err(|e| corrupt(e.to_string()))?;
        let walk = top
            .walk(keyhash, &rec.trie_root, rec.n_entries)
            .map_err(|e| corrupt(format!("leaf {leaf_pos}: {e}")))?;
        match walk.terminal {
            TopTerminal::Empty { depth } => Ok(LeafTrieAnswer::Empty { proof: walk.proof_at(depth) }),
            TopTerminal::Entry { depth, rank, hash } => {
                let (kh, value) = entry_at(rank)?;
                if entry_hash(&kh, &value) != hash || !same_prefix(&kh, keyhash, depth as usize) {
                    return Err(corrupt(format!(
                        "leaf {leaf_pos}: entry at rank {rank} does not match its trie top"
                    )));
                }
                let proof = walk.proof_at(depth);
                Ok(if kh == *keyhash {
                    LeafTrieAnswer::Present { rank, value, proof }
                } else {
                    LeafTrieAnswer::Neighbour { keyhash: kh, value_hash: value_hash(&value), proof }
                })
            }
            TopTerminal::Frontier { lo, hi, hash } => {
                let depth = self.trie_top_depth;
                let window = self
                    .store
                    .entry_log()
                    .read_window_owned(rec.first_entry + lo as u64, (hi - lo) as usize)
                    .map_err(|e| corrupt(format!("leaf {leaf_pos} window [{lo}, {hi}): {e}")))?;
                let stored_order: Vec<Vec<u8>> = window.iter().map(|(l, _)| l.clone()).collect();
                let sub = EntryTrie::build_at_depth(window, depth)
                    .map_err(|e| corrupt(format!("leaf {leaf_pos} sub-trie [{lo}, {hi}): {e}")))?;
                // The slot's window must be this sub-trie's entries in trie
                // order — what makes rank == offset — and hash to the
                // frontier the top committed to.
                let in_order = sub.labels().zip(&stored_order).all(|(a, b)| a == b.as_slice());
                if sub.root() != hash || !in_order {
                    return Err(corrupt(format!(
                        "leaf {leaf_pos}: window [{lo}, {hi}) does not reproduce its trie top slot"
                    )));
                }
                match sub.prove_absent(keyhash) {
                    Ok((Absence::Empty, sp)) => Ok(LeafTrieAnswer::Empty { proof: walk.compose(sp) }),
                    Ok((Absence::Neighbour(i), sp)) => Ok(LeafTrieAnswer::Neighbour {
                        keyhash: *sub.keyhash(i),
                        value_hash: sub.value_hash(i),
                        proof: walk.compose(sp),
                    }),
                    Err(TrieError::Present(i)) => Ok(LeafTrieAnswer::Present {
                        rank: lo + i as u32,
                        value: sub.value(i).to_vec(),
                        proof: walk.compose(sub.prove_membership(i)),
                    }),
                    Err(e) => Err(corrupt(format!("leaf {leaf_pos}: {e}"))),
                }
            }
        }
    }

    fn meta(&self, level: u32, rec: u64) -> Result<NodeMeta, FmnError> {
        if let Some(m) = self.metas.borrow().get(&(level, rec)) {
            return Ok(*m);
        }
        let m = self.read_meta(level, rec)?;
        self.metas.borrow_mut().insert((level, rec), m);
        Ok(m)
    }

    fn read_meta(&self, level: u32, rec: u64) -> Result<NodeMeta, FmnError> {
        self.store
            .node_metas()
            .get(level, rec)
            .map_err(|e| corrupt(format!("meta (L{level}, rec {rec}): {e}")))
    }

    /// Rebuild a perfect subtree from its leaf runs by replaying the
    /// leaves through a fresh forest (same construction path as the
    /// native build, so hashes, epoch stamps, and bloom caches match).
    fn rebuild_from_runs(&self, runs: &[LeafRun]) -> Result<Arc<FMNNode>, FmnError> {
        // Shared with `open`'s fast path, which needs the same rebuild
        // before any pipeline exists to hang it off.
        fast_open::rebuild_subtree_from_runs(
            self.store.entry_log(),
            self.store.leaf_log(),
            (self.m, self.k, self.lam),
            self.store.config().max_entries_per_leaf,
            self.bucket_leaves,
            runs,
        )
        .map_err(|e| corrupt(e.to_string()))
    }

    /// The rebuilt subtree under a min-level meta record, verified
    /// against the committed record.
    fn subtree(&self, rec: u64) -> Result<Arc<FMNNode>, FmnError> {
        if let Some(t) = self.subtrees.borrow().get(&rec) {
            return Ok(Arc::clone(t));
        }
        let meta = self.meta(self.min, rec)?;
        if let Some(t) = self.store.node_cache().get(&meta.hash) {
            self.subtrees.borrow_mut().insert(rec, Arc::clone(&t));
            return Ok(t);
        }
        let runs = self
            .store
            .run_store()
            .ok_or_else(|| corrupt("no run store below the band floor".into()))?
            .read(rec)
            .map_err(|e| corrupt(format!("runs rec {rec}: {e}")))?;
        let root = self.rebuild_from_runs(&runs)?;
        // A band-floor node is at `min_meta_level`; its filter slot is only
        // meaningful at or below bucket height.
        let want_bloom = self.level_has_filter(self.min).then_some(meta.bloom_root);
        if (root.hash, root.bloom_root) != (meta.hash, want_bloom) {
            return Err(corrupt(format!("rebuilt subtree at rec {rec} does not match its meta")));
        }
        self.subtrees.borrow_mut().insert(rec, Arc::clone(&root));
        self.store.node_cache().insert(meta.hash, Arc::clone(&root));
        Ok(root)
    }

    /// The rebuilt tail tree for root-list index `idx`, verified against
    /// the manifest tail record.
    /// The manifest tail record backing root-list index `idx`.
    fn tail_record(&self, idx: usize) -> Result<&TailTree, FmnError> {
        let nth = self.store.forest_roots()[..idx]
            .iter()
            .filter(|(_, r)| *r == REC_NONE)
            .count();
        self.store
            .tail_trees()
            .get(nth)
            .ok_or_else(|| corrupt(format!("no tail record for root {idx}")))
    }

    fn tail(&self, idx: usize) -> Result<Arc<FMNNode>, FmnError> {
        if let Some(t) = self.tails.borrow().get(&idx) {
            return Ok(Arc::clone(t));
        }
        let tail = self.tail_record(idx)?;
        if let Some(t) = self.store.node_cache().get(&tail.hash) {
            self.tails.borrow_mut().insert(idx, Arc::clone(&t));
            return Ok(t);
        }
        let root = self.rebuild_from_runs(&tail.runs)?;
        if (root.hash, root.bloom_root) != (tail.hash, tail.bloom_root) {
            return Err(corrupt(format!("rebuilt tail tree {idx} does not match its record")));
        }
        self.tails.borrow_mut().insert(idx, Arc::clone(&root));
        self.store.node_cache().insert(tail.hash, Arc::clone(&root));
        Ok(root)
    }

    /// Descendant meta records of `(level, rec)` at `target` level,
    /// left-to-right.
    fn descendants_at(&self, level: u32, rec: u64, target: u32) -> Result<Vec<u64>, FmnError> {
        if level == target {
            return Ok(vec![rec]);
        }
        let meta = self.meta(level, rec)?;
        if meta.left == REC_NONE {
            return Err(corrupt(format!("no children below (L{level}, rec {rec})")));
        }
        let mut out = self.descendants_at(level - 1, meta.left, target)?;
        out.extend(self.descendants_at(level - 1, meta.right, target)?);
        Ok(out)
    }

    /// Does a stored node at `level` carry a filter? `2^level` leaves
    /// against the bucket size — structural, so it agrees with what the
    /// commit path wrote and with what every verifier derives.
    fn level_has_filter(&self, level: u32) -> bool {
        crate::fmn::size_has_filter(1u64 << level, self.bucket_leaves)
    }

    /// Tier dispatch for a stored node's filter queries.
    ///
    /// Only for levels at or below bucket height: above it there is no
    /// filter, no artifact, and no query to dispatch.
    fn filter_view(&self, level: u32, rec: u64) -> Result<FilterView, FmnError> {
        debug_assert!(self.level_has_filter(level), "filter view above bucket height");
        let fs = self.store.filter_store();
        if let Some(fs) = fs {
            let policy = fs.policy();
            if policy.is_dense(level) {
                let art = fs
                    .dense_artifact(level, rec)
                    .map_err(|e| corrupt(format!("dense (L{level}, {rec}): {e}")))?;
                return Ok(FilterView::Dense { art, skip: policy.dense_skip });
            }
            if let Some(al) = policy.covering_anchor_level(level) {
                if al >= self.min {
                    let mut anchors = Vec::new();
                    for d in self.descendants_at(level, rec, al)? {
                        let art = fs
                            .anchor_artifact(al, d)
                            .map_err(|e| corrupt(format!("anchor (L{al}, {d}): {e}")))?;
                        anchors.push(art);
                    }
                    if let Some(skip) = policy.cc_skip(level) {
                        let cache = fs
                            .cc_artifact(level, rec)
                            .map_err(|e| corrupt(format!("cc (L{level}, {rec}): {e}")))?;
                        return Ok(FilterView::Windowed { anchors, cache, skip });
                    }
                    // Covering anchors but no chunk cache: decode + union
                    // and build the cache, then keep it — the derivation
                    // is immutable, and at a low `min_meta_level` it is
                    // the dominant per-node cost.
                    let art = fs.sparse_artifact(level, rec, || {
                        let mut indices: Vec<u32> = Vec::new();
                        for art in &anchors {
                            indices.extend(
                                crate::ef::elias_fano_decode(&art.0)
                                    .ok_or_else(|| corrupt("anchor blob decode failed".into()))?,
                            );
                        }
                        indices.sort_unstable();
                        indices.dedup();
                        let cache = compute_chunk_tree_cache_sparse_deep(
                            &indices, self.m, self.lam, fallback_skip(self.m, self.lam),
                        );
                        Ok(SparseArtifact { indices, cache })
                    })?;
                    return Ok(FilterView::Sparse { art, skip: fallback_skip(self.m, self.lam) });
                }
            }
        }
        // No usable artifacts: rebuild the filter from descendant leaf
        // keys (test-scale stores without tiers).
        let mut indices: Vec<u32> = Vec::new();
        self.collect_leaf_bits(&DiskNode::Stored { level, rec }, &mut indices)?;
        indices.sort_unstable();
        indices.dedup();
        let cache =
            compute_chunk_tree_cache_sparse_deep(&indices, self.m, self.lam, fallback_skip(self.m, self.lam));
        Ok(FilterView::LeafScan { indices, cache, skip: fallback_skip(self.m, self.lam) })
    }

    /// A rebuilt node's filter in sparse form, with a deep chunk cache —
    /// the serving view of a sub-band node.
    ///
    /// The alternative, `FMNNode::get_bloom`, materializes a dense
    /// `2^m/8` filter AND upgrades the node's cache to hold it. Inside a
    /// subtree the serving layer keeps cached, that upgrade is permanent
    /// and per node: at m=19 a ~100-byte sparse index list becomes 64 KiB,
    /// which is how a 16 GiB subtree budget still reached 107 GiB
    /// resident at 2^23. At the m=27 design point it would be 16 MiB per
    /// probed node. Rebuilt nodes already hold `Sparse`/`EliasFano`
    /// indices, so the windowed provers can work from those directly —
    /// byte-identical output, no dense filter, no upgrade.
    ///
    /// `None` only for a `Full` cache, which holds no index list; that
    /// falls back to the dense path.
    fn ram_sparse_view(&self, node: &Arc<FMNNode>) -> Option<SparseArtifact> {
        let indices = node.try_get_sparse(self.m, self.k, self.lam)?;
        let cache =
            compute_chunk_tree_cache_sparse_deep(&indices, self.m, self.lam, fallback_skip(self.m, self.lam));
        Some(SparseArtifact { indices, cache })
    }

    fn collect_leaf_bits(&self, node: &DiskNode, out: &mut Vec<u32>) -> Result<(), FmnError> {
        match self.children(node) {
            Some((l, r)) => {
                self.collect_leaf_bits(&l, out)?;
                self.collect_leaf_bits(&r, out)
            }
            None => {
                let body = self.leaf_body(node)?;
                for label in body.labels() {
                    for p in bloom_hashes(label, self.m, self.k) {
                        out.push(p as u32);
                    }
                }
                Ok(())
            }
        }
    }
}

/// How a stored node answers filter queries.
enum FilterView {
    /// Dense record decoded once and held by the store's artifact cache.
    Dense { art: Arc<DenseArtifact>, skip: u32 },
    /// Seeded-EF descendant anchors + stored chunk cache.
    Windowed { anchors: Vec<Arc<AnchorArtifact>>, cache: Arc<Vec<[u8; 32]>>, skip: u32 },
    /// Anchor-derived indices + deep cache, from the store's cache.
    Sparse { art: Arc<SparseArtifact>, skip: u32 },
    /// Filter rebuilt from descendant leaf keys (no artifacts at all).
    LeafScan { indices: Vec<u32>, cache: Vec<[u8; 32]>, skip: u32 },
}

impl FilterView {
    fn bit_is_set(&self, pos: usize) -> bool {
        match self {
            FilterView::Dense { art, .. } => art.bloom.bit_is_set(pos),
            FilterView::Windowed { anchors, .. } => anchors.iter().any(|a| {
                elias_fano_contains_seeded(&a.0, &a.1, ANCHOR_SAMPLE_EVERY, pos as u32)
            }),
            FilterView::Sparse { art, .. } => art.indices.binary_search(&(pos as u32)).is_ok(),
            FilterView::LeafScan { indices, .. } => {
                indices.binary_search(&(pos as u32)).is_ok()
            }
        }
    }

    /// The chunk cache and skip backing the windowed provers.
    fn windowed_cache(&self) -> (&[[u8; 32]], u32) {
        match self {
            FilterView::Dense { .. } => unreachable!("dense tier does not use windows"),
            FilterView::Windowed { cache, skip, .. } => (cache, *skip),
            FilterView::Sparse { art, skip } => (&art.cache, *skip),
            FilterView::LeafScan { cache, skip, .. } => (cache, *skip),
        }
    }

    /// The node's sorted set-bit indices within `[lo, hi)`. `hi` is a `u64`
    /// because the last window of a `2^32`-bit filter ends at `2^32`.
    fn window(&self, lo: u32, hi: u64) -> Result<Vec<u32>, FmnError> {
        match self {
            FilterView::Dense { .. } => unreachable!("dense tier does not use windows"),
            FilterView::Windowed { anchors, .. } => {
                let mut w: Vec<u32> = Vec::new();
                for a in anchors {
                    w.extend(
                        elias_fano_range_extract_seeded(&a.0, &a.1, ANCHOR_SAMPLE_EVERY, lo, hi)
                            .ok_or_else(|| corrupt("anchor range extract failed".into()))?,
                    );
                }
                w.sort_unstable();
                w.dedup();
                Ok(w)
            }
            FilterView::Sparse { art, .. } => Ok(window_of(&art.indices, lo, hi)),
            FilterView::LeafScan { indices, .. } => Ok(window_of(indices, lo, hi)),
        }
    }
}

impl NodeSource for DiskSource<'_> {
    type Node = DiskNode;

    fn params(&self) -> (u32, u32, u32) {
        (self.m, self.k, self.lam)
    }

    fn bucket_leaves(&self) -> u64 {
        self.bucket_leaves
    }

    /// From the engine's in-RAM running filter, not from disk.
    ///
    /// Only its ROOT is persisted (in the manifest); the bits are rebuilt at
    /// open from the trees below bucket size and then maintained per commit.
    /// That is deliberate: it is one filter, always resident, and serving a
    /// zero-bit proof from it is what replaces one opening per small tree.
    fn running_root(&self) -> Option<[u8; 32]> {
        Some(self.store.server.forest.running_root_uncached())
    }

    fn prove_zero_running(&self, key: &[u8]) -> Result<Option<BloomChunkProof>, FmnError> {
        Ok(self.store.server.forest.prove_zero_running(key))
    }

    /// From the committed root list: one tree of `2^level` leaves per root.
    fn n_leaves(&self) -> u64 {
        self.store.forest_roots().iter().map(|&(level, _)| 1u64 << level).sum()
    }

    fn roots(&self) -> Vec<DiskNode> {
        self.store
            .forest_roots()
            .iter()
            .enumerate()
            .map(|(idx, &(level, rec))| {
                if rec == REC_NONE {
                    DiskNode::Ram(self.tail(idx).expect("tail tree rebuilds"))
                } else {
                    DiskNode::Stored { level, rec }
                }
            })
            .collect()
    }

    fn info(&self, node: &DiskNode) -> NodeInfo {
        match node {
            DiskNode::Stored { level, rec } => {
                let meta = self.meta(*level, *rec).expect("stored meta readable");
                // Above bucket height the record's `bloom_root` slot is the
                // all-zero placeholder, which no digest commits to. The
                // absence comes from the LEVEL, never from the bytes, so a
                // corrupted slot cannot conjure a filter here.
                let bloom_root = self
                    .level_has_filter(*level)
                    .then_some(meta.bloom_root);
                NodeInfo { hash: meta.hash, bloom_root }
            }
            DiskNode::Ram(n) => NodeInfo { hash: n.hash, bloom_root: n.bloom_root },
        }
    }

    fn is_leaf(&self, node: &DiskNode) -> bool {
        match node {
            // A band-floor record also has REC_NONE children — its
            // subtree is below the persisted band, not absent — so only
            // level 0 (min == 0) is a leaf.
            DiskNode::Stored { level, rec } => {
                *level == 0 && self.meta(*level, *rec).expect("stored meta readable").left == REC_NONE
            }
            DiskNode::Ram(n) => n.is_leaf(),
        }
    }

    /// Read straight off the node record: deriving it from the
    /// children would rebuild the whole sub-band subtree every time a
    /// band-floor node covers.
    fn inner_hash(&self, node: &DiskNode) -> Result<[u8; 32], FmnError> {
        match node {
            DiskNode::Stored { level, rec } => Ok(self.meta(*level, *rec)?.inner),
            DiskNode::Ram(n) => match (n.left.as_deref(), n.right.as_deref()) {
                (Some(l), Some(r)) => Ok(h3(&[INNER_HASH_PREFIX], &l.hash, &r.hash)),
                _ => Err(FmnError::LeafNotFound("inner hash of a leaf".into())),
            },
        }
    }

    fn children(&self, node: &DiskNode) -> Option<(DiskNode, DiskNode)> {
        match node {
            DiskNode::Stored { level, rec } => {
                let meta = self.meta(*level, *rec).expect("stored meta readable");
                if meta.left != REC_NONE {
                    return Some((
                        DiskNode::Stored { level: level - 1, rec: meta.left },
                        DiskNode::Stored { level: level - 1, rec: meta.right },
                    ));
                }
                if *level == 0 {
                    return None; // min == 0 leaf
                }
                // Band floor: children live in the rebuilt subtree.
                let root = self.subtree(*rec).expect("band-floor subtree rebuilds");
                let (l, r) = (root.left.clone()?, root.right.clone()?);
                Some((DiskNode::Ram(l), DiskNode::Ram(r)))
            }
            DiskNode::Ram(n) => n
                .left
                .clone()
                .zip(n.right.clone())
                .map(|(l, r)| (DiskNode::Ram(l), DiskNode::Ram(r))),
        }
    }

    /// Straight off the 81-byte leaf record: a cover that only needs the
    /// digest never reads an entry, let alone builds a trie.
    fn leaf_meta(&self, node: &DiskNode) -> Result<([u8; 32], u32), FmnError> {
        match node {
            DiskNode::Stored { level, rec } => {
                // Only min == 0: level-0 record index IS the leaf position.
                debug_assert_eq!(*level, 0);
                let leaf = self.leaf_record(*rec)?;
                Ok((leaf.trie_root, leaf.n_entries))
            }
            DiskNode::Ram(n) => {
                let trie_root = n.trie_root.ok_or(FmnError::NoStoredKey)?;
                Ok((trie_root, n.n_entries as u32))
            }
        }
    }

    fn leaf_body(&self, node: &DiskNode) -> Result<Arc<LeafBody>, FmnError> {
        match node {
            DiskNode::Stored { level, rec } => {
                debug_assert_eq!(*level, 0);
                Ok(Arc::clone(self.stored_leaf(*rec)?.leaf_body()?))
            }
            DiskNode::Ram(n) => Ok(Arc::clone(n.leaf_body()?)),
        }
    }

    fn leaf_trie(&self, node: &DiskNode, keyhash: &[u8; 32]) -> Result<LeafTrieAnswer, FmnError> {
        match node {
            DiskNode::Stored { level: 0, rec } if self.trie_top_depth > 0 => {
                self.composed_leaf_trie(*rec, keyhash)
            }
            _ => {
                let body = self.leaf_body(node)?;
                Ok(leaf_trie_from_body(&body, keyhash))
            }
        }
    }

    fn prove_zero(
        &self,
        node: &DiskNode,
        key: &[u8],
    ) -> Result<Option<BloomChunkProof>, FmnError> {
        let (level, rec) = match node {
            DiskNode::Ram(n) => {
                if !n.quick_check_bloom_absent(key, self.m, self.k, self.lam) {
                    return Ok(None);
                }
                if let Some(view) = self.ram_sparse_view(n) {
                    let positions = bloom_hashes(key, self.m, self.k);
                    let zero_bit = *positions
                        .iter()
                        .find(|&&p| view.indices.binary_search(&(p as u32)).is_err())
                        .expect("quick check found a zero bit");
                    let (lo, hi) =
                        window_bit_range(zero_bit, self.m, self.lam, fallback_skip(self.m, self.lam));
                    let w = window_of(&view.indices, lo, hi);
                    let win = ProofWindow { chunk_lo: lo as usize / self.lam as usize, indices: &w };
                    return Ok(Some(windowed_zero_chunk_proof(
                        zero_bit,
                        &win,
                        &view.cache,
                        self.m,
                        self.lam,
                        fallback_skip(self.m, self.lam),
                    )));
                }
                // No sparse form available (a `Full` cache): fall back to
                // the dense native path.
                let bloom = n.get_bloom(self.m, self.k, self.lam);
                return Ok(Some(
                    if let Some(ref lc) = n.merkle_layer_cache {
                        bloom.check_and_prove_zero_cached(key, lc)
                    } else {
                        bloom.check_and_prove_zero(key)
                    }
                    .expect("quick check found a zero bit"),
                ));
            }
            DiskNode::Stored { level, rec } => (*level, *rec),
        };
        let view = self.filter_view(level, rec)?;
        let positions = bloom_hashes(key, self.m, self.k);
        let Some(&zero_bit) = positions.iter().find(|&&p| !view.bit_is_set(p)) else {
            return Ok(None);
        };
        Ok(Some(match &view {
            FilterView::Dense { art, skip } => art
                .bloom
                .check_and_prove_zero_deep_cached(key, &art.cache, *skip)
                .expect("dense bit check found a zero bit"),
            _ => {
                let (cache, skip) = view.windowed_cache();
                let (lo, hi) = window_bit_range(zero_bit, self.m, self.lam, skip);
                let w = view.window(lo, hi)?;
                let win = ProofWindow { chunk_lo: lo as usize / self.lam as usize, indices: &w };
                windowed_zero_chunk_proof(zero_bit, &win, cache, self.m, self.lam, skip)
            }
        }))
    }

    fn prove_set_multi(
        &self,
        node: &DiskNode,
        key: &[u8],
    ) -> Result<BloomMultiProof, FmnError> {
        let (level, rec) = match node {
            DiskNode::Ram(n) => {
                if let Some(view) = self.ram_sparse_view(n) {
                    let mut wins: Vec<(usize, Vec<u32>)> = Vec::new();
                    for &bp in &bloom_hashes(key, self.m, self.k) {
                        let (lo, hi) =
                            window_bit_range(bp, self.m, self.lam, fallback_skip(self.m, self.lam));
                        let chunk_lo = lo as usize / self.lam as usize;
                        if !wins.iter().any(|(c, _)| *c == chunk_lo) {
                            wins.push((chunk_lo, window_of(&view.indices, lo, hi)));
                        }
                    }
                    let refs: Vec<ProofWindow> =
                        wins.iter().map(|(c, w)| ProofWindow { chunk_lo: *c, indices: w }).collect();
                    return Ok(windowed_bit_set_multi_proof(
                        key,
                        &refs,
                        &view.cache,
                        self.m,
                        self.k,
                        self.lam,
                        fallback_skip(self.m, self.lam),
                    )?);
                }
                let bloom = n.get_bloom(self.m, self.k, self.lam);
                return Ok(if let Some(ref lc) = n.merkle_layer_cache {
                    bloom.prove_bit_set_multi_cached(key, lc)?
                } else {
                    bloom.prove_bit_set_multi(key)?
                });
            }
            DiskNode::Stored { level, rec } => (*level, *rec),
        };
        let view = self.filter_view(level, rec)?;
        match &view {
            FilterView::Dense { art, skip } => {
                Ok(art.bloom.prove_bit_set_multi_deep_cached(key, &art.cache, *skip)?)
            }
            _ => {
                let (cache, skip) = view.windowed_cache();
                let mut wins: Vec<(usize, Vec<u32>)> = Vec::new();
                for &bp in &bloom_hashes(key, self.m, self.k) {
                    let (lo, hi) = window_bit_range(bp, self.m, self.lam, skip);
                    let chunk_lo = lo as usize / self.lam as usize;
                    if !wins.iter().any(|(c, _)| *c == chunk_lo) {
                        wins.push((chunk_lo, view.window(lo, hi)?));
                    }
                }
                let refs: Vec<ProofWindow> =
                    wins.iter().map(|(c, w)| ProofWindow { chunk_lo: *c, indices: w }).collect();
                Ok(windowed_bit_set_multi_proof(key, &refs, cache, self.m, self.k, self.lam, skip)?)
            }
        }
    }

    fn entry_path(&self, key: &[u8], at: EntryAt) -> Result<EntryPath<DiskNode>, FmnError> {
        let entry_epoch = at.epoch;
        let not_found = || {
            FmnError::LeafNotFound(format!(
                "Claimed latest leaf (key={key:?}, epoch={entry_epoch}) not found in the forest.",
            ))
        };
        if key.len() != LABEL_LEN {
            return Err(not_found());
        }
        let label: [u8; LABEL_LEN] = key.try_into().unwrap();
        // The caller located the entry (identity index →
        // `latest_entry`); there is no label index to resolve a
        // bare label with. The record must carry the label and sit in
        // the epoch's leaf.
        let pos = at.pos.ok_or_else(|| {
            corrupt("a disk source resolves entries by position; EntryAt::pos is required".into())
        })?;
        let (got, value) = self
            .store
            .entry_log()
            .read(pos)
            .map_err(|e| corrupt(format!("entry {pos}: {e}")))?;
        check_label(&label, &got, pos)?;
        // Cross into leaf space: everything from here up — anc slots, run
        // lists, node sizes — counts leaves.
        let leaf_pos = self.leaf_of_entry(pos)?;
        if leaf_pos + 1 != entry_epoch {
            return Err(not_found());
        }
        let rank = self.rank_in_leaf(pos)?;

        // Stored chain bottom: the leaf record (min == 0) or the min-level
        // ancestor / containing tail tree (min > 0).
        let (mut level, mut rec, ram_descent) = if self.min == 0 {
            (0u32, leaf_pos, None)
        } else {
            let anc = self
                .store
                .anc_log()
                .ok_or_else(|| corrupt("no anc log".into()))?
                .get(leaf_pos)
                .map_err(|e| corrupt(format!("anc {leaf_pos}: {e}")))?;
            if anc == REC_NONE {
                // The leaf sits in a tail tree.
                let roots = self.store.forest_roots();
                let mut tail_nth = 0usize;
                for (idx, &(_, r)) in roots.iter().enumerate() {
                    if r != REC_NONE {
                        continue;
                    }
                    let tail = &self.store.tail_trees()[tail_nth];
                    tail_nth += 1;
                    if let Some(local) = local_index_in_runs(&tail.runs, leaf_pos) {
                        let root = self.tail(idx)?;
                        let (steps, leaf) = descend_ram(root, local);
                        return Ok(EntryPath {
                            tree_idx: idx,
                            steps,
                            leaf,
                            value: value.to_vec(),
                            rank,
                        });
                    }
                }
                return Err(corrupt(format!("leaf {leaf_pos} claimed by no ancestor or tail")));
            }
            let runs = self
                .store
                .run_store()
                .ok_or_else(|| corrupt("no run store".into()))?
                .read(anc)
                .map_err(|e| corrupt(format!("runs rec {anc}: {e}")))?;
            let local = local_index_in_runs(&runs, leaf_pos).ok_or_else(|| {
                corrupt(format!("leaf {leaf_pos} missing from its ancestor's runs"))
            })?;
            (self.min, anc, Some((anc, local)))
        };

        // Climb the parent pointers to the root, collecting steps
        // (upward, then reversed to root-first).
        let mut up: Vec<AncestorStep<DiskNode>> = Vec::new();
        loop {
            let parent = self
                .store
                .parent_store()
                .get(level, rec)
                .map_err(|e| corrupt(format!("parent (L{level}, {rec}): {e}")))?;
            if parent == REC_NONE {
                break;
            }
            let pmeta = self.meta(level + 1, parent)?;
            let i_am_left = pmeta.left == rec;
            if !i_am_left && pmeta.right != rec {
                return Err(corrupt(format!(
                    "parent (L{}, {parent}) does not point back at (L{level}, {rec})",
                    level + 1
                )));
            }
            up.push(AncestorStep {
                parent: DiskNode::Stored { level: level + 1, rec: parent },
                i_am_left,
            });
            level += 1;
            rec = parent;
        }
        let tree_idx = self
            .store
            .forest_roots()
            .iter()
            .position(|&(l, r)| l == level && r == rec)
            .ok_or_else(|| corrupt(format!("chain top (L{level}, {rec}) is not a root")))?;
        up.reverse();

        match ram_descent {
            None => Ok(EntryPath {
                tree_idx,
                steps: up,
                leaf: DiskNode::Stored { level: 0, rec: leaf_pos },
                value: value.to_vec(),
                rank,
            }),
            Some((min_rec, local)) => {
                // The min-level ancestor is itself an on-path internal
                // node; descend its rebuilt subtree to the leaf.
                let root = self.subtree(min_rec)?;
                let mut steps = up;
                let (mut ram_steps, leaf) = descend_ram(root, local);
                // The first RAM step's parent is the min-level node — keep
                // it addressed as Stored so tier dispatch applies to it.
                if let Some(first) = ram_steps.first_mut() {
                    first.parent = DiskNode::Stored { level: self.min, rec: min_rec };
                }
                steps.extend(ram_steps);
                Ok(EntryPath { tree_idx, steps, leaf, value: value.to_vec(), rank })
            }
        }
    }
}

/// The slice of sorted `indices` within `[lo, hi)`. `hi` is a `u64` because
/// the last window of a `2^32`-bit filter ends at `2^32`.
fn window_of(indices: &[u32], lo: u32, hi: u64) -> Vec<u32> {
    let a = indices.partition_point(|&v| v < lo);
    let b = indices.partition_point(|&v| (v as u64) < hi);
    indices[a..b].to_vec()
}

/// The leaf-order index of `pos` within a run list, if covered.
fn local_index_in_runs(runs: &[LeafRun], pos: u64) -> Option<usize> {
    let mut base = 0usize;
    for &(start, len) in runs {
        if pos >= start && pos < start + len as u64 {
            return Some(base + (pos - start) as usize);
        }
        base += len as usize;
    }
    None
}

/// Descend a rebuilt subtree by local leaf index, collecting root-first
/// ancestor steps.
fn descend_ram(root: Arc<FMNNode>, local: usize) -> (Vec<AncestorStep<DiskNode>>, DiskNode) {
    let mut steps = Vec::new();
    let mut node = root;
    let mut idx = local;
    while node.left.is_some() {
        let left = node.left.clone().unwrap();
        let right = node.right.clone().unwrap();
        let i_am_left = idx < left.size;
        let next = if i_am_left {
            left
        } else {
            idx -= left.size;
            right
        };
        steps.push(AncestorStep { parent: DiskNode::Ram(Arc::clone(&node)), i_am_left });
        node = next;
    }
    (steps, DiskNode::Ram(node))
}
