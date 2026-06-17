//! Stage-3 per-probe proof generation. Builds a real `LatestProof` and
//! verifies it through `verify_latest`.
//!
//! Coverage rule per off-path subtree at `(gpos_lo, depth)`:
//!   1. TAG_EPOCH if `node_epoch <= entry_epoch`. Free (garbage `inner_hash` and
//!      `bloom_root` accepted by verifier; we mirror them in our root walker).
//!   2. TAG_LEAF_REVEAL at depth 0.
//!   3. TAG_BLOOM if a quick scan shows at least one of `key`'s `k` hash bits
//!      is unset across the OR'd slot range. Real bloom + chunk proof against
//!      the real bloom_root.
//!   4. TAG_DESCEND otherwise. Garbage `bloom_root` + recurse on children.
//!      The verifier just hashes the bytes back into the parent — it does
//!      not bind `bloom_root` for TAG_DESCEND, so we never compute the
//!      OR'd bloom for nodes we know we'll descend through.

use crate::bloom::{bloom_hashes, BloomMultiProof, SimpleBloom};
use crate::proofs::{
    verify_latest, LatestProof, MembershipLevel, MembershipProof, ScriptWriter,
};
use crate::virtual_latest::forest::VForest;
use crate::virtual_latest::precompute::PrecompTable;
use crate::virtual_latest::small_subtree::SmallCache;
use crate::{h3, h4, INNER_HASH_PREFIX, NODE_PREFIX};
use dashmap::DashMap;
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

/// Cross-epoch cache of OR'd blooms for `(gpos_lo, depth)` with `depth >= d_pre`.
/// Cached only when we actually computed the OR (only happens on the
/// TAG_BLOOM path when the quick-check found a zero bit).
pub struct OrCache {
    pub d_pre: u32,
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    cache: DashMap<(u64, u32), Arc<OrNode>>,
}

pub struct OrNode {
    pub bloom: SimpleBloom,
    /// `merkleize_with_mode(false)`. We never need `use_all_one=true` here
    /// because off-path TAG_BLOOM always uses `false`, and on-path ancestors
    /// recompute their own bloom_root with the right `use_all_one` directly.
    pub bloom_root_zero: [u8; 32],
    /// Deep chunk-tree cache (use_all_one=false). See `PrecompSlot.chunk_tree_cache`.
    pub chunk_tree_cache_zero: Vec<[u8; 32]>,
}

impl OrCache {
    pub fn new(d_pre: u32, m: u32, k: u32, lam: u32) -> Self {
        OrCache { d_pre, m, k, lam, cache: DashMap::new() }
    }

    /// Look up a cached entry. Returns `None` if not present (e.g. depth too
    /// shallow, tree too small to host this depth, or not yet built).
    pub fn get(&self, gpos_lo: u64, depth: u32) -> Option<Arc<OrNode>> {
        self.cache.get(&(gpos_lo, depth)).map(|n| Arc::clone(&n))
    }

    /// Get-or-compute (lazy fallback). Used only as a safety net; the OR-tree
    /// pre-population in `prepopulate` covers every `(gpos_lo, depth)` we
    /// expect the prover to touch. Lazy growth happens only for edge cases.
    pub fn get_or_build(
        &self,
        gpos_lo: u64,
        depth: u32,
        table: &PrecompTable,
        slot_id_lo: usize,
        slot_id_hi: usize,
    ) -> Arc<OrNode> {
        if let Some(existing) = self.cache.get(&(gpos_lo, depth)) {
            return Arc::clone(&existing);
        }
        let mut bf = SimpleBloom::new(self.m, self.k, self.lam);
        for sid in slot_id_lo..slot_id_hi {
            bf.combine_or_into(&table.slots[sid].bloom);
        }
        let bloom_root_zero = bf.merkleize_with_mode(false);
        let chunk_tree_cache_zero =
            bf.compute_chunk_tree_cache_with_mode(false, crate::virtual_latest::LEAF_SKIP_LEVELS);
        let node = Arc::new(OrNode { bloom: bf, bloom_root_zero, chunk_tree_cache_zero });
        match self.cache.entry((gpos_lo, depth)) {
            dashmap::mapref::entry::Entry::Occupied(o) => Arc::clone(o.get()),
            dashmap::mapref::entry::Entry::Vacant(v) => {
                v.insert(Arc::clone(&node));
                node
            }
        }
    }

    /// Pre-populate the OR-tree at all depths `[d_pre+1, tree_depth]` for
    /// every tree of size `>= 2^d_pre`. Bottom-up by depth so each parent's
    /// children are already cached. Each entry costs one byte-OR of two
    /// children (both 16/32 MB) plus merkleize + layer_cache (~50ms each
    /// for non-saturated, ~10ms for sparse via Patricia collapse).
    ///
    /// Memory after this returns: ~32 GB at m=27, ~64 GB at m=28. Combined
    /// with the precomp table (~32 GB), peak is ~64/96 GB. The user's box
    /// has 128 GB.
    pub fn prepopulate(&self, vf: &crate::virtual_latest::forest::VForest, table: &PrecompTable) {
        let d_pre = self.d_pre;
        let max_depth: u32 = vf
            .tree_sizes
            .iter()
            .map(|&s| s.trailing_zeros())
            .max()
            .unwrap_or(d_pre);
        let mut totals_per_depth: Vec<(u32, usize)> = Vec::new();
        for depth in (d_pre + 1)..=max_depth {
            // Collect all (gpos_lo, slot_range) tasks at this depth.
            let mut tasks: Vec<(u64, std::ops::Range<usize>)> = Vec::new();
            for (tree_idx, &tree_sz) in vf.tree_sizes.iter().enumerate() {
                if (1u64 << depth) > tree_sz {
                    continue;
                }
                let tree_lo = vf.tree_gpos_lo[tree_idx];
                let n_at_depth = (tree_sz >> depth) as usize;
                for i in 0..n_at_depth {
                    let gpos_lo = tree_lo + (i as u64) * (1u64 << depth);
                    let slot_range = table.slot_id_range_for_subtree(vf, gpos_lo, depth);
                    tasks.push((gpos_lo, slot_range));
                }
            }
            let n_tasks = tasks.len();
            totals_per_depth.push((depth, n_tasks));
            // Build all entries at this depth in parallel. Children at depth-1
            // are already cached for the recursive case.
            tasks.par_iter().for_each(|(gpos_lo, slot_range)| {
                let bf = if depth == d_pre + 1 {
                    let mut b = SimpleBloom::new(self.m, self.k, self.lam);
                    for sid in slot_range.clone() {
                        b.combine_or_into(&table.slots[sid].bloom);
                    }
                    b
                } else {
                    let half = 1u64 << (depth - 1);
                    let left = self
                        .cache
                        .get(&(*gpos_lo, depth - 1))
                        .expect("OR-tree child at depth-1 was pre-built")
                        .value()
                        .clone();
                    let right = self
                        .cache
                        .get(&(*gpos_lo + half, depth - 1))
                        .expect("OR-tree child at depth-1 was pre-built")
                        .value()
                        .clone();
                    let mut b = left.bloom.clone();
                    b.combine_or_into(&right.bloom);
                    b
                };
                let bloom_root_zero = bf.merkleize_with_mode(false);
                let chunk_tree_cache_zero = bf.compute_chunk_tree_cache_with_mode(
                    false,
                    crate::virtual_latest::LEAF_SKIP_LEVELS,
                );
                let node = Arc::new(OrNode { bloom: bf, bloom_root_zero, chunk_tree_cache_zero });
                self.cache.insert((*gpos_lo, depth), node);
            });
        }
        let total_entries: usize = totals_per_depth.iter().map(|(_, n)| n).sum();
        let bytes_per = (1u64 << self.m) / 8;
        let total_gib = (total_entries as f64) * (bytes_per as f64) / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "[or-tree] pre-built {} entries across depths {}..={} (~{:.1} GiB)",
            total_entries,
            d_pre + 1,
            max_depth,
            total_gib,
        );
    }
}

/// Quick-check across a slot range without computing the OR. Returns
/// `Some(bit_pos)` of the first query-key hash position that is unset in
/// every slot (i.e. unset in the OR), or `None` if all `k` positions are
/// set in at least one slot.
fn quick_find_zero_bit(
    table: &PrecompTable,
    slot_id_lo: usize,
    slot_id_hi: usize,
    key: &[u8],
    m: u32,
    k: u32,
) -> Option<usize> {
    let positions = bloom_hashes(key, m, k);
    for &bp in &positions {
        let byte = bp / 8;
        let bit = (bp % 8) as u8;
        let mut any_set = false;
        for sid in slot_id_lo..slot_id_hi {
            if (table.slots[sid].bloom.bits[byte] >> bit) & 1 == 1 {
                any_set = true;
                break;
            }
        }
        if !any_set {
            return Some(bp);
        }
    }
    None
}

#[derive(Default, Debug, Clone)]
pub struct TagCounts {
    pub descend: u64,
    pub epoch: u64,
    pub bloom: u64,
    pub leaf_reveal: u64,
}

pub struct ProbeResult {
    pub gpos_target: u64,
    pub entry_epoch: u64,
    pub entry_tree_idx: u16,
    pub leaves_since: u64,
    pub proof_bytes: usize,
    pub membership_bytes: usize,
    pub absence_script_bytes: usize,
    pub tag_counts: TagCounts,
    pub gen_us: u128,
    pub verify_us: u128,
    pub verify_ok: bool,
    /// The generated proof itself. Kept on the result so callers (tests,
    /// downstream tooling) can serialize it for byte-equivalence checks
    /// without re-running the prover. Cheap to drop with the result.
    pub proof: crate::proofs::LatestProof,
}

const ZERO32: [u8; 32] = [0u8; 32];

#[inline]
fn node_hash(inner: &[u8; 32], bloom_root: &[u8; 32], epoch: u64) -> [u8; 32] {
    h4(&[NODE_PREFIX], inner, bloom_root, &epoch.to_be_bytes())
}

/// Recursive emitter for one off-path subtree. Returns the synthetic
/// subtree root the verifier will compute when it parses the just-emitted
/// script bytes.
fn build_subtree(
    vf: &VForest,
    table: &PrecompTable,
    small: &SmallCache,
    or_cache: &OrCache,
    gpos_lo: u64,
    depth: u32,
    key: &[u8],
    entry_epoch: u64,
    writer: &mut ScriptWriter,
    counts: &mut TagCounts,
) -> [u8; 32] {
    let node_epoch = vf.node_epoch(gpos_lo, depth);

    // 1. TAG_EPOCH if stale (and not at leaf depth).
    if depth > 0 && node_epoch <= entry_epoch {
        writer.emit_epoch(&ZERO32, &ZERO32, node_epoch);
        counts.epoch += 1;
        return node_hash(&ZERO32, &ZERO32, node_epoch);
    }

    // 2. TAG_LEAF_REVEAL at leaf depth.
    if depth == 0 {
        let lk = vf.leaf_key(gpos_lo);
        let lv = vf.leaf_value(gpos_lo);
        writer.emit_leaf_reveal(node_epoch, &lk, &lv);
        counts.leaf_reveal += 1;
        return vf.leaf_hash(gpos_lo);
    }

    // 3. TAG_BLOOM if bloom misses.
    let skip = crate::virtual_latest::LEAF_SKIP_LEVELS;
    if depth == or_cache.d_pre {
        // Single slot: use directly without going through OR cache. Going via
        // get_or_build here would allocate a 16/32 MB bloom per slot and
        // accumulate cross-epoch — that's the OOM at sweep 5/6.
        let slot_range = table.slot_id_range_for_subtree(vf, gpos_lo, depth);
        if !slot_range.is_empty() {
            let slot = &table.slots[slot_range.start];
            if let Some(zp) = slot
                .bloom
                .check_and_prove_zero_deep_cached(key, &slot.chunk_tree_cache, skip, false)
            {
                writer.emit_bloom(&ZERO32, node_epoch, &zp);
                counts.bloom += 1;
                return node_hash(&ZERO32, &slot.bloom_root, node_epoch);
            }
        }
    } else if depth > or_cache.d_pre {
        // depth > d_pre: pre-built OR-tree should always have this entry.
        let slot_range = table.slot_id_range_for_subtree(vf, gpos_lo, depth);
        if !slot_range.is_empty() {
            if quick_find_zero_bit(table, slot_range.start, slot_range.end, key, vf.m, vf.k).is_some() {
                let or_node = or_cache
                    .get(gpos_lo, depth)
                    .unwrap_or_else(|| panic!(
                        "OR-tree miss at gpos_lo={} depth={} — prepopulate missed this entry",
                        gpos_lo, depth));
                let zp = or_node
                    .bloom
                    .check_and_prove_zero_deep_cached(key, &or_node.chunk_tree_cache_zero, skip, false)
                    .expect("quick_find_zero_bit guarantees a zero bit exists");
                writer.emit_bloom(&ZERO32, node_epoch, &zp);
                counts.bloom += 1;
                return node_hash(&ZERO32, &or_node.bloom_root_zero, node_epoch);
            }
        }
    } else {
        // depth < d_pre: build (or reuse) the small bloom for this subtree
        // and try TAG_BLOOM. Lazy build covers off-path subtrees we
        // descend into that weren't predicted in stage 2.
        let node = small.get_or_build(vf, gpos_lo, depth);
        if let Some(zp) = node
            .bloom
            .check_and_prove_zero_deep_cached(key, &node.chunk_tree_cache, skip, false)
        {
            writer.emit_bloom(&ZERO32, node_epoch, &zp);
            counts.bloom += 1;
            return node_hash(&ZERO32, &node.bloom_root, node_epoch);
        }
    }

    // 4. TAG_DESCEND. bloom_root in the script is NOT bound by the verifier
    // (proofs.rs:839-851 just hashes it into the parent), so we use ZERO32.
    writer.emit_descend(&ZERO32, node_epoch);
    counts.descend += 1;
    let half = 1u64 << (depth - 1);
    let left = build_subtree(vf, table, small, or_cache, gpos_lo, depth - 1, key, entry_epoch, writer, counts);
    let right = build_subtree(vf, table, small, or_cache, gpos_lo + half, depth - 1, key, entry_epoch, writer, counts);
    let inner = h3(&[INNER_HASH_PREFIX], &left, &right);
    node_hash(&inner, &ZERO32, node_epoch)
}

/// On-path bloom material for a single ancestor. All three variants
/// expose a `bloom`, a precomputed `bloom_root` (for `use_all_one=false`
/// — the common case), and a deep `chunk_tree_cache` (also `false`-mode).
/// For ancestors at depth >= m where `use_all_one=true`, the caller must
/// recompute `merkleize_with_mode(true)` and use the uncached chunk-proof
/// path; saturated blooms collapse via Patricia so that's still cheap.
enum AncestorBloomRef<'a> {
    Small(Arc<crate::virtual_latest::small_subtree::SmallNode>),
    Slot(&'a crate::virtual_latest::precompute::PrecompSlot),
    Or(Arc<OrNode>),
}

impl<'a> AncestorBloomRef<'a> {
    fn bloom(&self) -> &SimpleBloom {
        match self {
            Self::Small(n) => &n.bloom,
            Self::Slot(s) => &s.bloom,
            Self::Or(n) => &n.bloom,
        }
    }

    /// Precomputed `(bloom_root, chunk_tree_cache)` for `use_all_one=false`.
    fn cached_root_and_cache(&self) -> (&[u8; 32], &[[u8; 32]]) {
        match self {
            Self::Small(n) => (&n.bloom_root, n.chunk_tree_cache.as_slice()),
            Self::Slot(s) => (&s.bloom_root, s.chunk_tree_cache.as_slice()),
            Self::Or(n) => (&n.bloom_root_zero, n.chunk_tree_cache_zero.as_slice()),
        }
    }
}

fn ancestor_bloom<'a>(
    vf: &VForest,
    table: &'a PrecompTable,
    small: &SmallCache,
    or_cache: &OrCache,
    gpos_lo: u64,
    depth: u32,
) -> AncestorBloomRef<'a> {
    if depth < or_cache.d_pre {
        AncestorBloomRef::Small(small.get_or_build(vf, gpos_lo, depth))
    } else if depth == or_cache.d_pre {
        let slot_id = table.slot_id_for_gpos(vf, gpos_lo)
            .expect("on-path ancestor at depth == d_pre must live in a precomp slot");
        AncestorBloomRef::Slot(&table.slots[slot_id])
    } else {
        // Pre-populated OR-tree must cover every on-path ancestor at
        // depth > d_pre. Panic on miss rather than lazily inserting (which
        // would silently grow memory cross-epoch).
        let or_node = or_cache.get(gpos_lo, depth).unwrap_or_else(|| {
            panic!(
                "OR-tree miss for on-path ancestor at gpos_lo={} depth={} — \
                 prepopulate didn't cover this entry",
                gpos_lo, depth
            )
        });
        AncestorBloomRef::Or(or_node)
    }
}

/// Build the on-path membership path. Returns the path and the synthetic
/// root the verifier will compute when validating the membership.
fn build_membership_path(
    vf: &VForest,
    table: &PrecompTable,
    small: &SmallCache,
    or_cache: &OrCache,
    entry_tree_idx: usize,
    local_pos: u64,
    key: &[u8],
    entry_epoch: u64,
    writer: &mut ScriptWriter,
    counts: &mut TagCounts,
) -> (Vec<MembershipLevel>, [u8; 32]) {
    let tree_lo = vf.tree_gpos_lo[entry_tree_idx];
    let tree_size = vf.tree_sizes[entry_tree_idx];
    let tree_depth = tree_size.trailing_zeros();
    let probe_gpos = tree_lo + local_pos;

    // Start with the leaf hash. Each iteration walks one level toward the root,
    // emitting (a) the sibling's absence sub-script (which doubles as the
    // sibling_hash computation), (b) the on-path bloom proof for this ancestor.
    let mut cur = vf.leaf_hash(probe_gpos);
    let mut path: Vec<MembershipLevel> = Vec::with_capacity(tree_depth as usize);

    for level in 0..tree_depth {
        let ancestor_depth = level + 1;
        // On-path ancestor's gpos_lo, in tree-local coords:
        let onpath_local_lo = (local_pos >> ancestor_depth) << ancestor_depth;
        let onpath_lo = tree_lo + onpath_local_lo;
        // Sibling at depth `level`:
        // The on-path child at depth `level` has gpos_lo = (local_pos >> level) << level.
        // Sibling is its neighbor at depth `level`.
        let onchild_local_lo = (local_pos >> level) << level;
        let i_am_left = (onchild_local_lo & (1u64 << level)) == 0;
        let sibling_local_lo = onchild_local_lo ^ (1u64 << level);
        let sibling_lo = tree_lo + sibling_local_lo;

        // (a) Emit sibling's absence sub-script and capture its synthetic hash.
        let sibling_hash = build_subtree(
            vf, table, small, or_cache,
            sibling_lo, level, key, entry_epoch, writer, counts,
        );

        // (b) On-path bloom proof for the ancestor at depth `ancestor_depth`.
        let parent_epoch = vf.node_epoch(onpath_lo, ancestor_depth);
        let ab = ancestor_bloom(vf, table, small, or_cache, onpath_lo, ancestor_depth);
        let bloom_ref = ab.bloom();
        // Mirror fmn.rs:543 exactly: at ancestors with size >= 2^m the bloom
        // is fully saturated and the live forest uses `use_all_one=true`.
        let use_all_one = (1u64 << ancestor_depth).trailing_zeros() >= vf.m;
        let skip = crate::virtual_latest::LEAF_SKIP_LEVELS;
        let (bloom_root, bloom_proofs): ([u8; 32], BloomMultiProof) = if !use_all_one {
            // Hot path: depth < m. Use the precomputed bloom_root and deep
            // chunk-tree cache from the source struct — no merkleize or
            // layer-cache recomputation per probe.
            let (root, cache) = ab.cached_root_and_cache();
            let proofs = bloom_ref
                .prove_bit_set_multi_deep_cached(key, cache, skip, false)
                .expect("on-path key must be present in ancestor bloom");
            (*root, proofs)
        } else {
            // Cold path: depth >= m, saturated bloom uses `use_all_one=true`.
            // Patricia all-one collapse makes merkleize+chunk-proof fast; no
            // deep cache for this mode (rare, top-of-tree only).
            let root = bloom_ref.merkleize_with_mode(true);
            let layer_cache = bloom_ref
                .compute_layer_cache_with_mode(true)
                .expect("num_chunks >= 4");
            let proofs = bloom_ref
                .prove_bit_set_multi_cached(key, &layer_cache, true)
                .expect("on-path key must be present in ancestor bloom");
            (root, proofs)
        };

        // Mirror verify_membership (proofs.rs:741-748) to chain `cur` upward.
        let inner = if i_am_left {
            h3(&[INNER_HASH_PREFIX], &cur, &sibling_hash)
        } else {
            h3(&[INNER_HASH_PREFIX], &sibling_hash, &cur)
        };
        cur = node_hash(&inner, &bloom_root, parent_epoch);

        path.push(MembershipLevel {
            sibling_hash,
            i_am_left,
            bloom_root,
            bloom_proofs,
            parent_epoch,
        });
    }

    (path, cur)
}

/// Build the absence script for all NON-entry trees (in MMR order, skipping
/// `entry_tree_idx`) and return their synthetic roots in their respective
/// MMR slots. Returns the total synthetic root vector with
/// `entry_tree_root` already filled in.
fn build_other_tree_roots(
    vf: &VForest,
    table: &PrecompTable,
    small: &SmallCache,
    or_cache: &OrCache,
    entry_tree_idx: usize,
    entry_tree_root: [u8; 32],
    key: &[u8],
    entry_epoch: u64,
    writer: &mut ScriptWriter,
    counts: &mut TagCounts,
) -> Vec<[u8; 32]> {
    let mut roots = vec![[0u8; 32]; vf.tree_sizes.len()];
    roots[entry_tree_idx] = entry_tree_root;
    for (idx, &tree_size) in vf.tree_sizes.iter().enumerate() {
        if idx == entry_tree_idx {
            continue;
        }
        let depth = tree_size.trailing_zeros();
        let tree_lo = vf.tree_gpos_lo[idx];
        let synth = build_subtree(
            vf, table, small, or_cache,
            tree_lo, depth, key, entry_epoch, writer, counts,
        );
        roots[idx] = synth;
    }
    roots
}

/// Generate, verify, and instrument a single latest proof.
pub fn generate_latest_proof(
    vf: &VForest,
    table: &PrecompTable,
    small: &SmallCache,
    or_cache: &OrCache,
    gpos_target: u64,
) -> ProbeResult {
    let t_gen_start = Instant::now();
    let (entry_tree_idx, local_pos) = vf.locate_gpos(gpos_target);
    let entry_epoch = vf.leaf_epoch(gpos_target);
    let key = vf.leaf_key(gpos_target);
    let value = vf.leaf_value(gpos_target);

    let mut writer = ScriptWriter::with_capacity(4096);
    let mut counts = TagCounts::default();

    // 1. Membership path (also emits sibling absence scripts inline).
    let (membership_path, entry_tree_root) = build_membership_path(
        vf, table, small, or_cache,
        entry_tree_idx, local_pos, &key, entry_epoch,
        &mut writer, &mut counts,
    );

    // 2. Other-tree absence sub-scripts + their synthetic roots.
    let per_tree_root = build_other_tree_roots(
        vf, table, small, or_cache, entry_tree_idx, entry_tree_root,
        &key, entry_epoch, &mut writer, &mut counts,
    );

    let absence_script = writer.into_bytes();
    let absence_script_bytes = absence_script.len();

    let membership = MembershipProof {
        key: key.to_vec(),
        value: value.to_vec(),
        tree_index: entry_tree_idx as u16,
        leaf_epoch: entry_epoch,
        path: membership_path,
    };
    let membership_bytes = membership.serialize().len();

    let proof = LatestProof { entry_epoch, membership, absence_script };
    let proof_bytes = proof.serialize().len();

    let gen_us = t_gen_start.elapsed().as_micros();

    #[cfg(feature = "verify-timing")]
    crate::bloom::reset_verify_timing();
    let t_verify = Instant::now();
    let verify_ok = verify_latest(&proof, &per_tree_root, vf.n, vf.m, vf.k, vf.lam);
    let verify_us = t_verify.elapsed().as_micros();
    #[cfg(feature = "verify-timing")]
    {
        let s = crate::bloom::snapshot_verify_timing();
        eprintln!(
            "[verify-timing] type=latest m={} verify_us={} membership_bytes={} absence_script_bytes={} proof_bytes={} tags=D{}E{}B{}L{} leaf_bloom_calls={} leaf_bloom_us={} vbm_calls={} vbm_total_us={} vbm_bithashes_us={} vbm_targetcheck_us={} vbm_reconstruct_us={} vbm_aux_total={} vbm_slots_total={} sm_calls={} sm_total_us={} sm_loop_us={} sm_finalflush_us={} flush_iters={} reconstruct_frames={}",
            vf.m, verify_us,
            membership_bytes, absence_script_bytes, proof_bytes,
            counts.descend, counts.epoch, counts.bloom, counts.leaf_reveal,
            s.leaf_bloom_calls, s.leaf_bloom_us,
            s.vbm_calls, s.vbm_total_us, s.vbm_bithashes_us, s.vbm_targetcheck_us, s.vbm_reconstruct_us,
            s.vbm_aux_total, s.vbm_slots_total,
            s.sm_calls, s.sm_total_us, s.sm_loop_us, s.sm_finalflush_us,
            s.flush_iters, s.reconstruct_frames,
        );
    }

    if !verify_ok {
        panic!(
            "verify_latest FAILED: gpos_target={} entry_epoch={} entry_tree_idx={} \
             tags={{D={}, E={}, B={}, L={}}} script_first32={:x?}",
            gpos_target, entry_epoch, entry_tree_idx,
            counts.descend, counts.epoch, counts.bloom, counts.leaf_reveal,
            &proof.absence_script.iter().take(32).copied().collect::<Vec<_>>(),
        );
    }

    let leaves_since = vf.n.saturating_sub((entry_epoch + 1) * vf.leaves_per_epoch);

    ProbeResult {
        gpos_target,
        entry_epoch,
        entry_tree_idx: entry_tree_idx as u16,
        leaves_since,
        proof_bytes,
        membership_bytes,
        absence_script_bytes,
        tag_counts: counts,
        gen_us,
        verify_us,
        verify_ok,
        proof,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tier-2: small forest, real proofs, real verification.
    #[test]
    fn tier2_small_proof_round_trips() {
        // n = 2^16 - 1 = 65535
        let m: u32 = 17;
        let k: u32 = 2;
        let lam: u32 = 256;
        let leaves_per_epoch: u64 = 100;
        let n: u64 = (1u64 << 16) - 1;
        let seed: u64 = 0x5EED_5EED;

        let vf = VForest::new(seed, n, m, k, lam, leaves_per_epoch);
        let table = PrecompTable::build(&vf);
        let or_cache = OrCache::new(table.d_pre, m, k, lam);

        // Probe at epoch 600 (well within range — n/L = 655 epochs total).
        let e_probe: u64 = 600;
        let probe_gposes: Vec<u64> = (0..4u32)
            .map(|i| vf.probe_target_gpos(e_probe, i))
            .collect();
        let small = SmallCache::build(&vf, None, table.d_pre, &probe_gposes);

        for &gpos in &probe_gposes {
            let result = generate_latest_proof(&vf, &table, &small, &or_cache, gpos);
            assert!(result.verify_ok, "verify_latest must succeed");
            assert!(result.proof_bytes > 0);
        }
    }

    /// Regression guard: enabling the DeepCache must not change a single
    /// byte of any latest proof. The DeepCache is a memoization tier —
    /// SmallCache::build_node still has to produce byte-exact
    /// `bloom.bits` and `bloom_root`, and the prover doesn't even know
    /// the DeepCache exists. If this test fails, we've broken the wire-
    /// format contract.
    #[test]
    fn latest_proof_bytes_unchanged_with_deep_cache() {
        use crate::virtual_latest::deep_cache::DeepCache;

        let m: u32 = 17;
        let k: u32 = 2;
        let lam: u32 = 256;
        let leaves_per_epoch: u64 = 100;
        let n: u64 = (1u64 << 16) - 1;
        let seed: u64 = 0xD15EA5ED;

        let vf = VForest::new(seed, n, m, k, lam, leaves_per_epoch);
        let table = PrecompTable::build(&vf);
        let or_cache = OrCache::new(table.d_pre, m, k, lam);
        or_cache.prepopulate(&vf, &table);

        let e_probe: u64 = 500;
        let probe_gposes: Vec<u64> = (0..6u32)
            .map(|i| vf.probe_target_gpos(e_probe, i))
            .collect();

        // Baseline: no DeepCache.
        let small_baseline = SmallCache::build(&vf, None, table.d_pre, &probe_gposes);
        let baseline: Vec<crate::proofs::LatestProof> = probe_gposes
            .iter()
            .map(|&g| {
                let r = generate_latest_proof(&vf, &table, &small_baseline, &or_cache, g);
                assert!(r.verify_ok);
                r.proof
            })
            .collect();

        // Variants: try several deep_cache_leaf_log2 configurations. Each
        // must produce byte-identical proofs to the baseline.
        let variants: &[Vec<u32>] = &[
            vec![3],
            vec![5],
            vec![3, 5],
        ];
        for vs in variants {
            // Skip configs that won't actually attach any layer (v > some
            // d_pre-1) — they degenerate to "no DeepCache" anyway. Here
            // d_pre = m - 4 = 13, and all our test vs are ≤ 5, so fine.
            let dc = Arc::new(DeepCache::build(&vf, vs));
            let small = SmallCache::build(&vf, Some(dc), table.d_pre, &probe_gposes);
            for (i, &g) in probe_gposes.iter().enumerate() {
                let r = generate_latest_proof(&vf, &table, &small, &or_cache, g);
                assert!(r.verify_ok, "DeepCache variant {:?} failed verify", vs);
                let got = r.proof.serialize();
                let want = baseline[i].serialize();
                assert_eq!(
                    got, want,
                    "DeepCache variant {:?} changed proof bytes for gpos={}",
                    vs, g,
                );
            }
        }
    }
}
