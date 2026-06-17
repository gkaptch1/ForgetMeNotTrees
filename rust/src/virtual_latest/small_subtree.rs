//! Stage-2 per-epoch warmup. Lazily caches the bloom for any
//! `(gpos_lo, depth)` with `1 <= depth < d_pre` that the prover needs.
//!
//! `prebuild` populates the cache eagerly for every node on or
//! immediately adjacent to a probe's path (the predicted set). When the
//! prover descends into an off-path subtree and needs a node that wasn't
//! predicted, `get_or_build` builds it on demand — this is rare in our
//! suite parameters but happens whenever TAG_BLOOM at the slot level
//! fails (saturated query) and we have to descend below.
//!
//! When a [`DeepCache`](super::deep_cache::DeepCache) is supplied,
//! `build_node` skips the per-leaf hashing loop for subtrees of size
//! `>= 2^v` (the highest `v` configured) and instead streams the covering
//! EF-compressed children directly into the SmallNode's dense bloom
//! buffer. Peak extra memory beyond the output `SimpleBloom` is one EF
//! iterator's state (O(1)).

use crate::bloom::{bloom_hashes_array, SimpleBloom};
use crate::key_transparency::elias_fano_decode_iter;
use crate::virtual_latest::deep_cache::DeepCache;
use crate::virtual_latest::forest::VForest;
use dashmap::DashMap;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::Arc;

pub struct SmallNode {
    pub bloom: SimpleBloom,
    pub bloom_root: [u8; 32],
    /// Deep chunk-tree cache for `use_all_one=false`. See
    /// `precompute::PrecompSlot.chunk_tree_cache`. For tiny blooms
    /// (`num_chunks < 2^LEAF_SKIP_LEVELS`) the cache may be a single
    /// root entry; deep-cached chunk-proof functions still work because
    /// they fall through to `sparse_chunk_hash` for sub-cap subtrees.
    pub chunk_tree_cache: Vec<[u8; 32]>,
}

pub struct SmallCache {
    pub d_pre: u32,
    /// Cross-epoch DeepCache shared with this SmallCache. When `Some`,
    /// every `build_node` call (eager or lazy) consults it first via the
    /// streaming OR-merge fast path. Held by `Arc` so the prover's
    /// `get_or_build` doesn't need a new parameter — the reference flows
    /// through the SmallCache itself.
    deep: Option<Arc<DeepCache>>,
    nodes: DashMap<(u64, u32), Arc<SmallNode>>,
}

/// Batch size for the flat-par_iter `prebuild`. Tuned to amortize Rayon
/// task overhead and the per-task `SimpleBloom` scratch allocation across
/// many nodes per worker, without making individual tasks so big they
/// stop load-balancing.
const PREBUILD_BATCH: usize = 32;

impl SmallCache {
    pub fn new(d_pre: u32) -> Self {
        SmallCache { d_pre, deep: None, nodes: DashMap::new() }
    }

    /// Variant that attaches a DeepCache to the SmallCache. All subsequent
    /// `prebuild` / `get_or_build` calls automatically use it.
    pub fn new_with_deep(d_pre: u32, deep: Option<Arc<DeepCache>>) -> Self {
        SmallCache { d_pre, deep, nodes: DashMap::new() }
    }

    /// Prebuild blooms for every node on or adjacent to any probe's path.
    /// Uses the streaming OR-merge fast path when this SmallCache was
    /// constructed with a DeepCache attached.
    pub fn prebuild(&self, vf: &VForest, probe_gposes: &[u64]) {
        let deep: Option<&DeepCache> = self.deep.as_deref();
        let needed = collect_needed(vf, self.d_pre, probe_gposes);
        let needed_vec: Vec<(u64, u32)> = needed.into_iter().collect();
        let n = needed_vec.len();
        let n_batches = (n + PREBUILD_BATCH - 1) / PREBUILD_BATCH;
        let needed_arc: Arc<[(u64, u32)]> = needed_vec.into();

        // Build batches in parallel. Each batch task owns one scratch
        // `SimpleBloom` (16-32 MB at m=27/28) that it reuses across all
        // nodes in the batch via `bf.bits.fill(0)`. With ~20K needed nodes
        // and BATCH=32, that's ~625 SimpleBloom allocations per epoch
        // instead of ~20K — enough that jemalloc's allocator-lock
        // overhead stays out of the critical path on 64 cores.
        let batches: Vec<Vec<((u64, u32), Arc<SmallNode>)>> = (0..n_batches)
            .into_par_iter()
            .map(|batch_idx| {
                let start = batch_idx * PREBUILD_BATCH;
                let end = ((batch_idx + 1) * PREBUILD_BATCH).min(n);
                let needed = &needed_arc;
                let mut scratch = SimpleBloom::new(vf.m, vf.k, vf.lam);
                let mut out: Vec<((u64, u32), Arc<SmallNode>)> =
                    Vec::with_capacity(end - start);
                for i in start..end {
                    let (gpos_lo, depth) = needed[i];
                    // Reset scratch bloom for this node.
                    for b in scratch.bits.iter_mut() {
                        *b = 0;
                    }
                    fill_bloom_for(vf, deep, gpos_lo, depth, &mut scratch);
                    let bloom_root = scratch.merkleize_with_mode(false);
                    let chunk_tree_cache = scratch
                        .compute_chunk_tree_cache_with_mode(
                            false,
                            crate::virtual_latest::LEAF_SKIP_LEVELS,
                        );
                    // Clone the scratch SimpleBloom so we can reuse the
                    // scratch buffer on the next iteration. The Vec<u8>
                    // (16-32 MB at m=27/28) is the bulk of the clone cost;
                    // we pay it once per node, same as the old code path.
                    let bloom = scratch.clone();
                    out.push((
                        (gpos_lo, depth),
                        Arc::new(SmallNode { bloom, bloom_root, chunk_tree_cache }),
                    ));
                }
                out
            })
            .collect();

        for batch in batches {
            for (k, v) in batch {
                self.nodes.insert(k, v);
            }
        }
    }

    /// Convenience constructor: new + prebuild in one call. The
    /// `deep` argument is shared with the SmallCache via Arc; the
    /// SmallCache holds the reference for the prover's lazy `get_or_build`
    /// calls.
    pub fn build(
        vf: &VForest,
        deep: Option<Arc<DeepCache>>,
        d_pre: u32,
        probe_gposes: &[u64],
    ) -> Self {
        let cache = Self::new_with_deep(d_pre, deep);
        cache.prebuild(vf, probe_gposes);
        cache
    }

    pub fn get(&self, gpos_lo: u64, depth: u32) -> Option<Arc<SmallNode>> {
        self.nodes.get(&(gpos_lo, depth)).map(|n| Arc::clone(&n))
    }

    /// Get the bloom for `(gpos_lo, depth)`, building it if missing. Safe
    /// to call concurrently from rayon workers; benign double-build under
    /// race (the second insertion wins, but both produce the same bytes).
    /// The DeepCache attached at construction time (if any) is consulted
    /// automatically during the lazy build.
    pub fn get_or_build(
        &self,
        vf: &VForest,
        gpos_lo: u64,
        depth: u32,
    ) -> Arc<SmallNode> {
        if let Some(n) = self.nodes.get(&(gpos_lo, depth)) {
            return Arc::clone(&n);
        }
        let node = Arc::new(build_node(vf, self.deep.as_deref(), gpos_lo, depth));
        match self.nodes.entry((gpos_lo, depth)) {
            dashmap::mapref::entry::Entry::Occupied(o) => Arc::clone(o.get()),
            dashmap::mapref::entry::Entry::Vacant(v) => {
                v.insert(Arc::clone(&node));
                node
            }
        }
    }
}

fn collect_needed(
    vf: &VForest,
    d_pre: u32,
    probe_gposes: &[u64],
) -> HashSet<(u64, u32)> {
    let mut needed = HashSet::new();
    for &gp in probe_gposes {
        let (tree_idx, _) = vf.locate_gpos(gp);
        let tree_lo = vf.tree_gpos_lo[tree_idx];
        let tree_sz = vf.tree_sizes[tree_idx];
        let local = gp - tree_lo;
        let tree_depth = tree_sz.trailing_zeros();
        let max_d_excl = d_pre.min(tree_depth + 1);
        for d in 1..max_d_excl {
            let onpath_local_lo = (local >> d) << d;
            let sibling_local_lo = onpath_local_lo ^ (1u64 << d);
            let onpath_lo = tree_lo + onpath_local_lo;
            let sibling_lo = tree_lo + sibling_local_lo;
            if onpath_local_lo + (1u64 << d) <= tree_sz {
                needed.insert((onpath_lo, d));
            }
            if sibling_local_lo + (1u64 << d) <= tree_sz {
                needed.insert((sibling_lo, d));
            }
        }
    }
    needed
}

/// Build a fresh `SmallNode` for `(gpos_lo, depth)`. Used by `get_or_build`
/// on the rare miss path. For the bulk `prebuild` path we instead reuse a
/// pre-zeroed scratch bloom (see `SmallCache::prebuild`).
fn build_node(
    vf: &VForest,
    deep: Option<&DeepCache>,
    gpos_lo: u64,
    depth: u32,
) -> SmallNode {
    let mut bf = SimpleBloom::new(vf.m, vf.k, vf.lam);
    fill_bloom_for(vf, deep, gpos_lo, depth, &mut bf);
    let bloom_root = bf.merkleize_with_mode(false);
    let chunk_tree_cache =
        bf.compute_chunk_tree_cache_with_mode(false, crate::virtual_latest::LEAF_SKIP_LEVELS);
    SmallNode { bloom: bf, bloom_root, chunk_tree_cache }
}

/// Populate `bf.bits` with the bloom-merge of all leaves in
/// `[gpos_lo, gpos_lo + 2^depth)`, using DeepCache when applicable.
/// Caller must pass a zero-initialized bloom (we do not zero it ourselves
/// so prebuild can amortize the reset across many nodes).
fn fill_bloom_for(
    vf: &VForest,
    deep: Option<&DeepCache>,
    gpos_lo: u64,
    depth: u32,
    bf: &mut SimpleBloom,
) {
    // Try the streaming OR-merge fast path first.
    if let Some(dc) = deep {
        if let Some(layer) = dc.layer_for(depth) {
            if try_fill_from_deep(vf, layer, gpos_lo, depth, bf) {
                return;
            }
        }
    }

    // Fallback: hash every leaf in the subtree.
    let count = 1u64 << depth;
    let end = (gpos_lo + count).min(vf.n);
    let k = vf.k as usize;
    debug_assert!(k <= 2, "build_node specialized for k <= 2");
    for gp in gpos_lo..end {
        let key = vf.leaf_key(gp);
        let positions = bloom_hashes_array::<2>(&key, vf.m, vf.k);
        for i in 0..k {
            let bit_pos = positions[i];
            bf.bits[bit_pos / 8] |= 1u8 << (bit_pos % 8);
        }
    }
}

/// Single-buffer streaming OR-merge of DeepCache children. Returns true
/// when the subtree was fully covered by `layer` (and `bf` now contains
/// the correct bits); false when the subtree fell off the end of any tree
/// (truncation by `vf.n`) and we must fall through to the leaf-hash path
/// to preserve byte-exact equivalence.
fn try_fill_from_deep(
    vf: &VForest,
    layer: &crate::virtual_latest::deep_cache::DeepLayer,
    gpos_lo: u64,
    depth: u32,
    bf: &mut SimpleBloom,
) -> bool {
    if depth < layer.v {
        return false;
    }
    let v = layer.v;
    let slot_size = 1u64 << v;
    let subtree_size = 1u64 << depth;
    let subtree_end = gpos_lo + subtree_size;

    // Conservative: if the subtree extends past `vf.n`, fall back to the
    // leaf-hash loop so we get exactly the same set-bit positions (the
    // leaf-hash loop stops at `vf.n` and we must match it byte-for-byte).
    if subtree_end > vf.n {
        return false;
    }

    let range = layer.slot_id_range_for_subtree(vf, gpos_lo, depth);
    if range.is_empty() {
        // Trees too small for this v have no slots — fall through.
        return false;
    }
    let n_children = (subtree_size / slot_size) as usize;
    if range.end - range.start != n_children {
        // Defensive: range should always cover the full subtree once
        // we've checked the size and tree fits; if it doesn't, fall back.
        return false;
    }

    // OR-merge: for each covering DeepSlot, stream its EF blob and set
    // the corresponding bits in `bf`. No per-child Vec<u32> allocated.
    for sid in range {
        let ef = &layer.slots[sid].ef_blob;
        let iter = match elias_fano_decode_iter(ef) {
            Some(it) => it,
            None => {
                debug_assert!(false, "DeepSlot EF blob malformed at sid={}", sid);
                return false;
            }
        };
        for idx in iter {
            let i = idx as usize;
            bf.bits[i / 8] |= 1u8 << (i % 8);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtual_latest::deep_cache::DeepCache;

    #[test]
    fn collect_needed_for_single_probe() {
        let vf = VForest::new(0, 255, 6, 2, 8, 8);
        let needed = collect_needed(&vf, 2, &[3]);
        assert_eq!(needed.len(), 2);
        assert!(needed.contains(&(2, 1)));
        assert!(needed.contains(&(0, 1)));
    }

    #[test]
    fn build_cache_blooms_match_direct() {
        let vf = VForest::new(7, 255, 8, 2, 32, 8);
        let d_pre = 4;
        let probes = vec![3u64, 9, 17];
        let cache = SmallCache::build(&vf, None, d_pre, &probes);
        let _ = cache.get(0, 0); // suppress unused-method warning, harmless
        for r in cache.nodes.iter() {
            let (gpos_lo, depth) = *r.key();
            let node = r.value();
            let mut bf = SimpleBloom::new(vf.m, vf.k, vf.lam);
            for off in 0..(1u64 << depth) {
                let gp = gpos_lo + off;
                if gp >= vf.n { break; }
                bf.add(&vf.leaf_key(gp));
            }
            assert_eq!(bf.bits, node.bloom.bits, "bloom bits mismatch at ({}, {})", gpos_lo, depth);
            assert_eq!(bf.merkleize(), node.bloom_root);
        }
    }

    #[test]
    fn lazy_build_on_miss() {
        let vf = VForest::new(7, 255, 8, 2, 32, 8);
        let cache = SmallCache::new(4);
        // Nothing prebuilt — get_or_build should still work.
        let node = cache.get_or_build(&vf, 16, 3);
        assert!(node.bloom.bits.iter().any(|&b| b != 0));
        // Second call returns the same Arc.
        let node2 = cache.get_or_build(&vf, 16, 3);
        assert!(Arc::ptr_eq(&node, &node2));
    }

    /// Regression guard: with a DeepCache supplied, `build_node` must
    /// produce the same `bloom.bits` and `bloom_root` it would have
    /// produced from the leaf-hash loop. The whole wire-format contract
    /// rides on this.
    #[test]
    fn or_merge_matches_leaf_loop() {
        let vf = VForest::new(0xC0FFEE, 256, 8, 2, 32, 8);
        let d_pre = 5; // we'll only build below this
        let v = 2;
        let dc = DeepCache::build(&vf, &[v]);

        // For every (gpos_lo, depth) with v <= depth < d_pre that's
        // aligned and fits in some tree:
        for depth in v..d_pre {
            let step = 1u64 << depth;
            let mut gpos_lo = 0u64;
            while gpos_lo + step <= vf.n {
                let (tree_idx, _) = vf.locate_gpos(gpos_lo);
                let tree_end = vf.tree_gpos_lo[tree_idx] + vf.tree_sizes[tree_idx];
                if gpos_lo + step > tree_end {
                    gpos_lo += step;
                    continue;
                }
                let with_deep = build_node(&vf, Some(&dc), gpos_lo, depth);
                let without_deep = build_node(&vf, None, gpos_lo, depth);
                assert_eq!(
                    with_deep.bloom.bits, without_deep.bloom.bits,
                    "bits mismatch at ({}, {})", gpos_lo, depth,
                );
                assert_eq!(
                    with_deep.bloom_root, without_deep.bloom_root,
                    "root mismatch at ({}, {})", gpos_lo, depth,
                );
                gpos_lo += step;
            }
        }
    }

    /// Same regression guard, exercised through the full `prebuild` path
    /// (batched par_iter, scratch reuse).
    #[test]
    fn prebuild_with_deep_matches_without() {
        let vf = VForest::new(0xBADCAFE, 256, 8, 2, 32, 8);
        let d_pre = 5;
        let v = 2;
        let dc = Arc::new(DeepCache::build(&vf, &[v]));

        let probes = vec![5u64, 19, 73, 100, 200];
        let cache_with = SmallCache::build(&vf, Some(Arc::clone(&dc)), d_pre, &probes);
        let cache_without = SmallCache::build(&vf, None, d_pre, &probes);

        // Both caches should have the same key set and same byte-for-byte
        // values.
        let keys_a: std::collections::HashSet<(u64, u32)> =
            cache_with.nodes.iter().map(|r| *r.key()).collect();
        let keys_b: std::collections::HashSet<(u64, u32)> =
            cache_without.nodes.iter().map(|r| *r.key()).collect();
        assert_eq!(keys_a, keys_b, "needed-set mismatch between deep/no-deep");

        for k in &keys_a {
            let a = cache_with.get(k.0, k.1).unwrap();
            let b = cache_without.get(k.0, k.1).unwrap();
            assert_eq!(a.bloom.bits, b.bloom.bits, "bloom bits at {:?}", k);
            assert_eq!(a.bloom_root, b.bloom_root, "bloom_root at {:?}", k);
            assert_eq!(
                a.chunk_tree_cache, b.chunk_tree_cache,
                "chunk_tree_cache at {:?}", k,
            );
        }
    }
}
