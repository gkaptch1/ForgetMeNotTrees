//! Rebuilding the in-RAM forest from the store instead of replaying it,
//! plus the epoch index that maps between the store's two coordinate
//! spaces.
//!
//! `StorePipeline::open` normally reconstructs the engine by re-running
//! every committed epoch through `KTServer::add_epoch_bytes` — the same
//! leaf-build/carry loop a commit runs, over the whole store. That is
//! also the store's deepest integrity check (it re-derives and
//! byte-compares every leaf record, node meta, parent pointer, anc slot,
//! run list and filter artifact), which is why it stays the default. But
//! it is O(n), and at the 2^31 design point it is roughly four hours —
//! per open, and the serving soak restarts the server on purpose.
//!
//! Nothing about that work is needed to *continue* committing. The engine
//! reads exactly six things from each existing forest root: `hash`,
//! `bloom_root`, `epoch`, `size`, `n_entries`, and the filter's set-bit
//! list. The first four are in the root's node-meta record (or the
//! manifest's inline tail record); `n_entries` is in the manifest's root
//! list (node metas do not carry it, and a node's leaf set is not a
//! contiguous window in either coordinate space, so nothing else could
//! recover it); the filter is recoverable from the artifacts the store
//! already keeps, because a node's filter is the OR of its descendants' —
//! so a level with no artifact of its own is the union of its descendant
//! anchors.
//!
//! Every reconstructed root is verified by merkleizing the filter it
//! recovered and comparing against the `bloom_root` the store committed.
//! That is the check that matters. A wrong index list would build a
//! forest that is internally consistent and permanently divergent from
//! the one on disk, and it would not show up until some later epoch's
//! bytes differed — so the filter is never taken on trust, in any band.
//!
//! What fast open gives up against replay is the per-record byte audit:
//! it reads the roots and the artifacts under them, not every record in
//! the store. That audit is one flag away (`fast_open = false`) and
//! remains the default.

use std::collections::HashMap;
use std::io;
use std::sync::Arc;

use rayon::prelude::*;

use crate::bloom::{bloom_hashes, saturated_bloom_root, SimpleBloom};
use crate::ef::{elias_fano_decode, elias_fano_encode};
use crate::fmn::{FMNForest, FMNNode, SummaryCache};

use super::entry_log::EntryLog;
use super::epoch_log::EpochLog;
use super::filter_store::FilterStore;
use super::leaf_log::{LeafLog, LeafRecord};
use super::manifest::{Manifest, TailTree};
use super::node_meta::NodeMetaStore;
use super::path_index::{LeafRun, RunStore};
use super::pipeline::ForestPersist;
use super::{leaves_for_ops, REC_NONE};

fn corrupt(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("fast open: {msg}"))
}

// ---------------------------------------------------------------------------
// EpochIndex — the map between entry space and leaf space
// ---------------------------------------------------------------------------

/// One committed epoch's windows in both coordinate spaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochSpan {
    pub epoch: u64,
    pub first_entry: u64,
    pub end_entry: u64,
    pub first_leaf: u64,
    pub end_leaf: u64,
}

/// Every committed epoch's windows, in commit order — which is position
/// order in both spaces, since epochs append.
///
/// An entry's leaf is arithmetic within its epoch (`offset / cap`) rather
/// than a stored pointer: a per-entry leaf pointer would be another
/// 5 B/entry file — 10.7 GB at 2^31 — to record something the epoch
/// record and the committed cap already determine.
#[derive(Debug, Clone, Default)]
pub struct EpochIndex {
    spans: Vec<EpochSpan>,
    /// The store's committed leaf cap (0 = one leaf per epoch batch).
    cap: u32,
}

impl EpochIndex {
    pub fn load(log: &EpochLog, cap: u32) -> io::Result<Self> {
        let mut spans = Vec::with_capacity(log.len() as usize);
        for i in 0..log.len() {
            let rec = log.read_record(i)?;
            spans.push(EpochSpan {
                epoch: rec.epoch,
                first_entry: rec.first_entry,
                end_entry: rec.end_entry(),
                first_leaf: rec.first_leaf,
                end_leaf: rec.end_leaf(),
            });
        }
        Ok(EpochIndex { spans, cap })
    }

    pub fn spans(&self) -> &[EpochSpan] {
        &self.spans
    }

    pub fn cap(&self) -> u32 {
        self.cap
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    fn span_of_entry(&self, pos: u64) -> io::Result<&EpochSpan> {
        let i = self.spans.partition_point(|s| s.end_entry <= pos);
        match self.spans.get(i) {
            Some(s) if pos >= s.first_entry => Ok(s),
            _ => Err(corrupt(format!("entry position {pos} outside all committed epochs"))),
        }
    }

    /// The leaf holding an entry: its epoch's leaf window, offset by the
    /// entry's position within the batch divided by the cap.
    ///
    /// This is where the committed cap becomes load-bearing at read time:
    /// the epoch record alone fixes both windows but not how entries
    /// distribute across them, so opening a store under a different cap
    /// would resolve entries to the wrong leaves. `StorePipeline::open`
    /// refuses a cap that disagrees with the manifest for exactly that
    /// reason.
    pub fn leaf_of_entry(&self, pos: u64) -> io::Result<u64> {
        let s = *self.span_of_entry(pos)?;
        let offset = pos - s.first_entry;
        let leaf = s.first_leaf + if self.cap == 0 { 0 } else { offset / self.cap as u64 };
        if leaf >= s.end_leaf {
            return Err(corrupt(format!(
                "entry {pos} maps to leaf {leaf}, outside epoch {}'s leaves [{}, {})",
                s.epoch, s.first_leaf, s.end_leaf
            )));
        }
        Ok(leaf)
    }

    /// The entry's offset within its leaf's window — which, with every
    /// leaf slice written in trie order, is its rank in the leaf's trie.
    pub fn rank_in_leaf(&self, pos: u64) -> io::Result<u32> {
        let s = *self.span_of_entry(pos)?;
        let offset = pos - s.first_entry;
        Ok(if self.cap == 0 { offset } else { offset % self.cap as u64 } as u32)
    }
}

// ---------------------------------------------------------------------------
// Rebuilding leaves and subtrees from records
// ---------------------------------------------------------------------------

/// One leaf, rebuilt from its record and the entries that record names,
/// verified against the digest the record commits to.
///
/// The rebuild is the verification: `FMNNode::leaf` recomputes the trie
/// root and the filter from the entry window, so a record whose window
/// holds different entries — or a window read from the wrong offset —
/// produces a different hash and is refused here rather than serving a
/// proof no verifier accepts.
pub(crate) fn leaf_from_record(
    entries: &EntryLog,
    rec: &LeafRecord,
    (m, k, lam): (u32, u32, u32),
) -> io::Result<Arc<FMNNode>> {
    if rec.n_entries == 0 {
        return Err(corrupt("leaf record claims zero entries".into()));
    }
    let window = entries.read_window_owned(rec.first_entry, rec.n_entries as usize)?;
    let node = FMNNode::leaf(window, m, k, lam);
    if node.hash != rec.hash() {
        return Err(corrupt(format!(
            "leaf over entries [{}, {}) does not hash to its leaf.log record",
            rec.first_entry,
            rec.end_entry()
        )));
    }
    Ok(node)
}

/// Rebuild a perfect subtree from its leaf runs by replaying its leaves
/// through a fresh forest.
///
/// Sequential MMR append over the leaves in position order reproduces
/// the committed node hash and bloom root — the caller checks that
/// against the record it came from.
///
/// Extracted from `DiskSource` so `open` can use it before a pipeline
/// exists; the probe counters stay at the `DiskSource` call site.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rebuild_subtree_from_runs(
    entries: &EntryLog,
    leaves: &LeafLog,
    mkl: (u32, u32, u32),
    cap: u32,
    bucket_leaves: u64,
    runs: &[LeafRun],
) -> io::Result<Arc<FMNNode>> {
    let (m, k, lam) = mkl;
    let mut forest = FMNForest::new(m, k, lam, cap, bucket_leaves);
    for &(start, len) in runs {
        for rec in leaves.read_window(start, len as usize)? {
            let node = leaf_from_record(entries, &rec, mkl)?;
            forest.push_leaf(node);
        }
    }
    let _ = forest.forest_root(); // drain
    if forest.roots.len() != 1 {
        return Err(corrupt("run list does not form a perfect subtree".into()));
    }
    Ok(Arc::clone(&forest.roots[0]))
}

// ---------------------------------------------------------------------------
// Fast open
// ---------------------------------------------------------------------------

/// Everything `build_fast_state` reads. All of it is `&`-borrowed and
/// every read is positional (`read_exact_at`), so roots load in parallel.
///
/// No epoch index: a leaf's position is its epoch, so rebuilding a
/// subtree needs no lookup of what epoch each of its leaves belongs to.
/// The index is still verified at open — it is what makes
/// `leaf_of_entry` sound on the serving path — but reconstruction does
/// not consult it.
pub(crate) struct FastOpenInput<'a> {
    pub(crate) mkl: (u32, u32, u32),
    pub(crate) cap: u32,
    pub(crate) min_level: u32,
    pub(crate) manifest: &'a Manifest,
    pub(crate) entries: &'a EntryLog,
    pub(crate) leaves: &'a LeafLog,
    pub(crate) metas: &'a NodeMetaStore,
    pub(crate) filters: &'a FilterStore,
    pub(crate) runs: Option<&'a RunStore>,
}

/// The forest the engine needs, plus the root bookkeeping the persist
/// walk needs — the two things replay would otherwise have produced.
pub(crate) struct FastState {
    pub(crate) roots: Vec<Arc<FMNNode>>,
    pub(crate) forest: ForestPersist,
    /// Roots that had to fall back to recomputing their filter from leaf
    /// keys (a tier policy with a level below its lowest anchor).
    pub(crate) gap_roots: usize,
}

/// What a manifest root entry is: a stored node record, or an inline
/// tail tree.
enum RootKind<'a> {
    Stored { level: u32, rec: u64, n_entries: u64 },
    Tail(&'a TailTree),
}

pub(crate) fn build_fast_state(input: &FastOpenInput<'_>) -> io::Result<FastState> {
    let man = input.manifest;
    if man.root_entries.len() != man.roots.len() {
        return Err(corrupt("manifest root list and entry counts have different lengths".into()));
    }
    let mut kinds: Vec<RootKind<'_>> = Vec::with_capacity(man.roots.len());
    let mut tail_nth = 0usize;
    for (i, &(level, rec)) in man.roots.iter().enumerate() {
        let n_entries = man.root_entries[i];
        if rec == REC_NONE {
            let tail = man
                .tail_trees
                .get(tail_nth)
                .ok_or_else(|| corrupt(format!("manifest root {tail_nth} has no tail record")))?;
            if tail.level != level {
                return Err(corrupt(format!(
                    "tail record is level {} but the root list says {level}",
                    tail.level
                )));
            }
            if tail.n_entries != n_entries {
                return Err(corrupt(format!(
                    "tail record at level {level} holds {} entries but the root list says {n_entries}",
                    tail.n_entries
                )));
            }
            tail_nth += 1;
            kinds.push(RootKind::Tail(tail));
        } else {
            kinds.push(RootKind::Stored { level, rec, n_entries });
        }
    }
    if tail_nth != man.tail_trees.len() {
        return Err(corrupt("manifest has tail records no root claims".into()));
    }

    // Roots are independent: each reads its own metas and artifacts and
    // builds its own node. At the design point a handful of dense roots
    // dominate (a 2^m/8 read plus a merkleize each), so loading them
    // concurrently is most of what makes an open seconds rather than
    // minutes.
    let loaded: Vec<(Arc<FMNNode>, bool)> = kinds
        .par_iter()
        .map(|kind| match kind {
            RootKind::Stored { level, rec, n_entries } => {
                load_stored_root(input, *level, *rec, *n_entries)
            }
            RootKind::Tail(tail) => load_tail_root(input, tail).map(|n| (n, false)),
        })
        .collect::<io::Result<Vec<_>>>()?;

    let mut forest = ForestPersist::default();
    let mut gap_roots = 0usize;
    // The manifest lists roots in position order; a root's key is its
    // level and first leaf (`pipeline::RootKey`), never its hash.
    let mut first_leaf = 0u64;
    for (kind, (node, was_gap)) in kinds.iter().zip(loaded.iter()) {
        if *was_gap {
            gap_roots += 1;
        }
        match kind {
            RootKind::Stored { level, rec, .. } => {
                forest.roots_list.push((*level, *rec));
                forest.root_entries.push(node.n_entries);
                forest.roots_map.insert((*level, first_leaf), (*level, *rec));
                first_leaf += 1u64 << level;
            }
            RootKind::Tail(tail) => {
                forest.roots_list.push((tail.level, REC_NONE));
                forest.root_entries.push(tail.n_entries);
                forest.tails_list.push((*tail).clone());
                forest.tails_map.insert((tail.level, first_leaf), (*tail).clone());
                first_leaf += 1u64 << tail.level;
            }
        }
    }
    Ok(FastState {
        roots: loaded.into_iter().map(|(n, _)| n).collect(),
        forest,
        gap_roots,
    })
}

/// A tail tree: no metas or artifacts exist below `min_meta_level`, so
/// it is genuinely replayed — but only its own leaves, at most
/// `2^min_meta_level` of them across every tail put together.
fn load_tail_root(input: &FastOpenInput<'_>, tail: &TailTree) -> io::Result<Arc<FMNNode>> {
    let root = rebuild_subtree_from_runs(
        input.entries,
        input.leaves,
        input.mkl,
        input.cap,
        input.manifest.bucket_leaves,
        &tail.runs,
    )?;
    if (root.hash, root.bloom_root) != (tail.hash, tail.bloom_root) {
        return Err(corrupt(format!(
            "rebuilt tail tree at level {} does not match its manifest record",
            tail.level
        )));
    }
    if root.n_entries != tail.n_entries {
        return Err(corrupt(format!(
            "rebuilt tail tree at level {} holds {} entries, its record says {}",
            tail.level, root.n_entries, tail.n_entries
        )));
    }
    // Detached: the interior is on disk (as leaf runs) and the persist
    // walk stops at this hash. Keeping it would make open O(n) in memory
    // for no gain — and a carried-over tail's `inner` comes from the
    // previous manifest, not from children (without that, a tail tree that
    // outlives a detached commit was re-recorded with zeroed cover hashes).
    Ok(root.detached())
}

/// Rebuild one stored root; the flag says whether it needed the
/// leaf-recompute fallback.
fn load_stored_root(
    input: &FastOpenInput<'_>,
    level: u32,
    rec: u64,
    n_entries: u64,
) -> io::Result<(Arc<FMNNode>, bool)> {
    let (m, k, lam) = input.mkl;
    let meta = input.metas.get(level, rec)?;
    let size = 1usize << level;
    let summary = |cache| {
        Ok(FMNNode::from_summary(
            meta.hash,
            Some(meta.bloom_root),
            size,
            n_entries,
            cache,
        ))
    };

    // Above bucket height the node carries no filter, so there is nothing
    // to recover and nothing to check it against: its digest commits to
    // `inner` alone. The record's `bloom_root` slot must be the all-zero
    // placeholder `persist_node` wrote — a non-zero slot there means the
    // store and this build disagree about where bucket height falls, which
    // would make every root above it a different committed node.
    if !crate::fmn::size_has_filter(size as u64, input.manifest.bucket_leaves) {
        if meta.bloom_root != [0u8; 32] {
            return Err(corrupt(format!(
                "node meta (L{level}, rec {rec}) is above bucket height but its \
                 bloom_root slot is not zero"
            )));
        }
        return Ok((
            FMNNode::from_summary(meta.hash, None, size, n_entries, SummaryCache::None),
            false,
        ));
    }

    // A level-0 root exists only at min_meta_level 0, where level-0
    // record i IS leaf position i. Rebuilding from the leaf record and
    // its entry window restores the entries, which no summary can — and
    // checks the record's digest against the meta on the way, so this
    // arm needs no separate filter check: the filter IS recomputed from
    // the entries and folded into the hash that must match.
    if level == 0 {
        let leaf_rec = input.leaves.read(rec)?;
        let node = leaf_from_record(input.entries, &leaf_rec, input.mkl)?;
        if node.hash != meta.hash {
            return Err(corrupt(format!("leaf {rec} does not hash to its level-0 meta")));
        }
        if node.n_entries != n_entries {
            return Err(corrupt(format!(
                "leaf {rec} holds {} entries but the manifest root list says {n_entries}",
                node.n_entries
            )));
        }
        return Ok((node, false));
    }

    // Saturation first, and by comparing the committed bloom root against
    // the canonical constant — never by looking at an artifact. A
    // saturated node's anchor blob is empty and its dense record is
    // zero-filled (they are placeholders: proofs against the saturated
    // root are empty and consult nothing), so reading either would yield
    // an all-zero filter. Checking the root also settles the descendants:
    // a parent's filter contains its children's, so a non-saturated root
    // cannot have a saturated descendant, and an empty anchor blob
    // anywhere below is corruption rather than a case to substitute.
    if meta.bloom_root == saturated_bloom_root(m, lam) {
        let bits = vec![0xFFu8; (1usize << m) / 8];
        return summary(SummaryCache::Full(SimpleBloom::from_bits(bits, m, k, lam))).map(|n| (n, false));
    }

    let policy = input.filters.policy();
    if policy.is_dense(level) {
        let (bits, _cache) = input.filters.read_dense(level, rec)?;
        let bloom = SimpleBloom::from_bits(bits, m, k, lam);
        if bloom.merkleize() != meta.bloom_root {
            return Err(corrupt(format!(
                "dense record (L{level}, rec {rec}) does not merkleize to its committed bloom root"
            )));
        }
        // Kept dense rather than re-encoded: `new_parent` and
        // `compress_bloom_from_node` accept any representation, and the
        // index list of a dense-band filter is large enough that
        // round-tripping it through Elias-Fano at open would cost more
        // than it saves.
        return summary(SummaryCache::Full(bloom)).map(|n| (n, false));
    }

    if let Some(al) = policy.covering_anchor_level(level) {
        if al >= input.min_level {
            let descendants = descendants_at(input, level, rec, al)?;
            let mut blobs = Vec::with_capacity(descendants.len());
            for d in &descendants {
                let blob = input.filters.read_anchor(al, *d)?;
                if blob.is_empty() {
                    return Err(corrupt(format!(
                        "anchor (L{al}, rec {d}) is the saturated placeholder, but its \
                         ancestor (L{level}, rec {rec}) is not saturated"
                    )));
                }
                blobs.push(blob);
            }
            if let [blob] = &blobs[..] {
                // The node IS an anchor: its blob is exactly the encoding
                // replay would have produced, so take it verbatim.
                let indices = elias_fano_decode(blob)
                    .ok_or_else(|| corrupt(format!("anchor (L{al}, rec {rec}) failed to decode")))?;
                check_indices(&indices, &meta.bloom_root, level, rec, input.mkl)?;
                return summary(SummaryCache::EliasFano(blob.clone())).map(|n| (n, false));
            }
            let mut indices: Vec<u32> = Vec::new();
            for blob in &blobs {
                indices.extend(
                    elias_fano_decode(blob)
                        .ok_or_else(|| corrupt("descendant anchor failed to decode".into()))?,
                );
            }
            indices.sort_unstable();
            indices.dedup();
            check_indices(&indices, &meta.bloom_root, level, rec, input.mkl)?;
            let blob = elias_fano_encode(&indices, crate::ef::ef_universe(m));
            return summary(SummaryCache::EliasFano(blob)).map(|n| (n, false));
        }
    }

    // No artifact covers this level: it sits between the meta band floor
    // and the lowest anchor. No shipped tier policy leaves such a gap
    // (`design` and `full:`/`bands:` both anchor from the floor up), but
    // a hand-built one can, and failing confusingly there would be worse
    // than paying for the recompute — which is bounded by
    // `2^lowest_anchor` leaves.
    let mut indices = Vec::new();
    collect_leaf_bits(input, level, rec, &mut indices)?;
    indices.sort_unstable();
    indices.dedup();
    check_indices(&indices, &meta.bloom_root, level, rec, input.mkl)?;
    summary(SummaryCache::Sparse(indices)).map(|n| (n, true))
}

/// The check every band shares: the filter this root recovered must be
/// the one it committed to.
fn check_indices(
    indices: &[u32],
    bloom_root: &[u8; 32],
    level: u32,
    rec: u64,
    (m, k, lam): (u32, u32, u32),
) -> io::Result<()> {
    if SimpleBloom::merkleize_sparse(indices, m, k, lam) != *bloom_root {
        return Err(corrupt(format!(
            "reconstructed filter for (L{level}, rec {rec}) does not merkleize to its \
             committed bloom root"
        )));
    }
    Ok(())
}

/// Descendant meta records of `(level, rec)` at `target`, left to right.
fn descendants_at(
    input: &FastOpenInput<'_>,
    level: u32,
    rec: u64,
    target: u32,
) -> io::Result<Vec<u64>> {
    if level == target {
        return Ok(vec![rec]);
    }
    let meta = input.metas.get(level, rec)?;
    if meta.left == REC_NONE {
        return Err(corrupt(format!("no children below (L{level}, rec {rec})")));
    }
    let mut out = descendants_at(input, level - 1, meta.left, target)?;
    out.extend(descendants_at(input, level - 1, meta.right, target)?);
    Ok(out)
}

/// Set bits of a node's filter, recomputed from the labels of every entry
/// under it — the fallback for a level no artifact covers.
fn collect_leaf_bits(
    input: &FastOpenInput<'_>,
    level: u32,
    rec: u64,
    out: &mut Vec<u32>,
) -> io::Result<()> {
    let (m, k, _) = input.mkl;
    if level == input.min_level {
        let runs: Vec<LeafRun> = if input.min_level == 0 {
            vec![(rec, 1)]
        } else {
            input
                .runs
                .ok_or_else(|| corrupt("no run store below the band floor".into()))?
                .read(rec)?
        };
        for (start, len) in runs {
            for leaf_rec in input.leaves.read_window(start, len as usize)? {
                for (label, _) in input
                    .entries
                    .read_window(leaf_rec.first_entry, leaf_rec.n_entries as usize)?
                {
                    out.extend(bloom_hashes(&label, m, k).into_iter().map(|p| p as u32));
                }
            }
        }
        return Ok(());
    }
    let meta = input.metas.get(level, rec)?;
    if meta.left == REC_NONE {
        return Err(corrupt(format!("no children below (L{level}, rec {rec})")));
    }
    collect_leaf_bits(input, level - 1, meta.left, out)?;
    collect_leaf_bits(input, level - 1, meta.right, out)
}

/// Structural checks that replay got for free by re-deriving everything.
///
/// Fast open reads the roots and the artifacts beneath them, so it never
/// touches most of the store — these are the cheap invariants that say
/// the parts it did not read are at least the right shape and the right
/// size. Each is O(levels) or one file-length read; the expensive check
/// (the per-root merkleize) already ran in `build_fast_state`.
pub(crate) fn verify_counts(
    input: &FastOpenInput<'_>,
    parents_count: impl Fn(u32) -> u64,
    n_leaves: u64,
) -> io::Result<()> {
    let man = input.manifest;
    for level in input.metas.levels() {
        if !man.level_counts.contains_key(&level) {
            return Err(corrupt(format!("level {level} has meta records the manifest omits")));
        }
    }
    for (&level, &count) in &man.level_counts {
        if input.metas.count(level) != count {
            return Err(corrupt(format!(
                "level {level} holds {} meta records, manifest says {count}",
                input.metas.count(level)
            )));
        }
        if parents_count(level) != count {
            return Err(corrupt(format!(
                "level {level} parent records diverge from node metas"
            )));
        }
        // Node metas are written in creation order and never discarded,
        // so a level holds exactly one record per node that ever existed
        // at it: n >> level, counted in LEAVES. Validated across the
        // whole differential matrix; it is an arithmetic identity of the
        // forest, not a property of any one policy.
        if count != n_leaves >> level {
            return Err(corrupt(format!(
                "level {level} holds {count} records, but {n_leaves} leaves imply {}",
                n_leaves >> level
            )));
        }
    }
    if let Some(rs) = input.runs {
        let want = man.level_counts.get(&rs.level()).copied().unwrap_or(0);
        if rs.count() != want {
            return Err(corrupt("run records diverge from min-level node metas".into()));
        }
    }
    Ok(())
}

/// Positions and epochs must form one contiguous, strictly increasing
/// chain in BOTH coordinate spaces, ending exactly where the manifest
/// says, with each epoch's leaf count the one its op count and the
/// committed cap imply.
///
/// Replay proved this by construction — it read every epoch record and
/// the entries each one names. Fast open reads none of them, and the
/// engine's `current_epoch` comes straight from the manifest, so a
/// truncated or reordered epoch index would otherwise go unnoticed until
/// it produced a wrong epoch number in a later commit. The
/// `ceil(n_ops / cap)` check is what makes `leaf_of_entry` sound: every
/// entry-to-leaf answer the serving path gives is arithmetic over these
/// windows.
pub(crate) fn verify_epoch_index(
    index: &EpochIndex,
    n_entries: u64,
    n_leaves: u64,
    epoch: u64,
) -> io::Result<()> {
    let (mut next_entry, mut next_leaf) = (0u64, 0u64);
    let mut last_epoch: Option<u64> = None;
    for s in index.spans() {
        if s.first_entry != next_entry {
            return Err(corrupt(format!(
                "epoch {} starts at entry {}, expected {next_entry}",
                s.epoch, s.first_entry
            )));
        }
        if s.first_leaf != next_leaf {
            return Err(corrupt(format!(
                "epoch {} starts at leaf {}, expected {next_leaf}",
                s.epoch, s.first_leaf
            )));
        }
        if s.end_entry <= s.first_entry {
            return Err(corrupt(format!("epoch {} covers no entries", s.epoch)));
        }
        let want_leaves = leaves_for_ops(s.end_entry - s.first_entry, index.cap());
        if s.end_leaf - s.first_leaf != want_leaves {
            return Err(corrupt(format!(
                "epoch {} committed {} leaves for {} entries at cap {}, expected {want_leaves}",
                s.epoch,
                s.end_leaf - s.first_leaf,
                s.end_entry - s.first_entry,
                index.cap()
            )));
        }
        if last_epoch.is_some_and(|p| s.epoch <= p) {
            return Err(corrupt(format!("epoch {} does not increase", s.epoch)));
        }
        last_epoch = Some(s.epoch);
        next_entry = s.end_entry;
        next_leaf = s.end_leaf;
    }
    if next_entry != n_entries || next_leaf != n_leaves {
        return Err(corrupt(format!(
            "epoch index covers {next_entry} entries and {next_leaf} leaves, \
             manifest committed {n_entries} and {n_leaves}"
        )));
    }
    match (last_epoch, index.is_empty()) {
        (Some(last), _) if last == epoch => Ok(()),
        (None, true) if n_leaves == 0 => Ok(()),
        (last, _) => Err(corrupt(format!(
            "epoch index ends at {last:?}, manifest says {epoch}"
        ))),
    }
}

/// Root hashes must be distinct. Roots have pairwise different sizes, so
/// equal hashes mean a corrupt manifest, not a legitimate twin: twins
/// exist (identical epochs commit identical leaves) but never as two
/// roots, and the persist walk keys its stopping set by position
/// (`pipeline::RootKey`), not by hash, so this is a structural check only.
pub(crate) fn verify_root_hashes(roots: &[Arc<FMNNode>]) -> io::Result<()> {
    let mut seen: HashMap<[u8; 32], usize> = HashMap::with_capacity(roots.len());
    for (i, r) in roots.iter().enumerate() {
        if let Some(prev) = seen.insert(r.hash, i) {
            return Err(corrupt(format!("roots {prev} and {i} have the same hash")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(cap: u32, spans: &[(u64, u64, u64, u64, u64)]) -> EpochIndex {
        EpochIndex {
            cap,
            spans: spans
                .iter()
                .map(|&(epoch, first_entry, end_entry, first_leaf, end_leaf)| EpochSpan {
                    epoch,
                    first_entry,
                    end_entry,
                    first_leaf,
                    end_leaf,
                })
                .collect(),
        }
    }

    /// Cap 4, two epochs: entries 0..10 become leaves 0..3 (4+4+2), and
    /// entries 10..13 become leaf 3 alone.
    #[test]
    fn leaf_of_entry_divides_within_the_epoch() {
        let ix = index(4, &[(1, 0, 10, 0, 3), (2, 10, 13, 3, 4)]);
        let want = [0u64, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3];
        for (entry, &leaf) in want.iter().enumerate() {
            assert_eq!(ix.leaf_of_entry(entry as u64).unwrap(), leaf, "entry {entry}");
        }
        assert!(ix.leaf_of_entry(13).is_err(), "past the end");
    }

    /// Cap 0: the whole batch is one leaf, so every entry of an epoch
    /// maps to that epoch's single leaf.
    #[test]
    fn leaf_of_entry_at_cap_zero_is_the_epoch_leaf() {
        let ix = index(0, &[(1, 0, 7, 0, 1), (2, 7, 9, 1, 2)]);
        for entry in 0..7 {
            assert_eq!(ix.leaf_of_entry(entry).unwrap(), 0);
        }
        assert_eq!(ix.leaf_of_entry(7).unwrap(), 1);
        assert_eq!(ix.leaf_of_entry(8).unwrap(), 1);
    }

    #[test]
    fn verify_epoch_index_checks_both_spaces() {
        let ok = index(4, &[(1, 0, 10, 0, 3), (2, 10, 13, 3, 4)]);
        assert!(verify_epoch_index(&ok, 13, 4, 2).is_ok());
        // Wrong totals.
        assert!(verify_epoch_index(&ok, 12, 4, 2).is_err());
        assert!(verify_epoch_index(&ok, 13, 5, 2).is_err());
        // Wrong head epoch.
        assert!(verify_epoch_index(&ok, 13, 4, 3).is_err());
        // A leaf window that does not match ceil(n_ops / cap).
        let bad = index(4, &[(1, 0, 10, 0, 2)]);
        assert!(verify_epoch_index(&bad, 10, 2, 1).is_err());
        // A gap in leaf space, contiguous in entry space.
        let gap = index(4, &[(1, 0, 4, 0, 1), (2, 4, 8, 2, 3)]);
        assert!(verify_epoch_index(&gap, 8, 3, 2).is_err());
        // Empty store.
        assert!(verify_epoch_index(&index(4, &[]), 0, 0, 0).is_ok());
    }
}
