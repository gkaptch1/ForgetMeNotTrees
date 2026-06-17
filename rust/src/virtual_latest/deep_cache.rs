//! Opt-in precomputed deep cache for subtrees below `d_pre = m − 4`.
//!
//! Mirrors [`PrecompTable`](super::precompute::PrecompTable)'s shape but at
//! one (or more) caller-configured leaf-count log2 `v` instead of the hard-
//! coded `d_pre`, and stores blooms **Elias-Fano-compressed** rather than as
//! dense `SimpleBloom` bits. Sparse blooms at small `v` (e.g. ~32K set bits
//! at v=14, m=27) compress to a few tens of KB per slot.
//!
//! `SmallCache::build_node` ([`super::small_subtree`]) consults this cache
//! when it needs a bloom for a subtree of size `2^depth` leaves with
//! `depth ≥ v`. Instead of hashing every leaf, it OR-merges the
//! `2^(depth - v)` covering DeepSlot EF blobs into the SmallNode's single
//! dense `SimpleBloom` buffer — peak extra memory is one EF iterator
//! (O(1)), not one Vec<u32> per child.
//!
//! Build path has three load-bearing design choices:
//!   - **Single flat `par_iter` over batches**, not nested per-tree par_iter.
//!     Nested rayon starves outer worker threads when the outer item count
//!     is small relative to core count.
//!   - **Per-task scratch reuse**: one `Vec<u32>` per batch, `clear()`'d
//!     between slots. Avoids ~1M fresh allocations through the global
//!     allocator (which serialized 64 cores into ~1 effective core in
//!     earlier versions, even with jemalloc).
//!   - **No merkleize at build time.** `DeepSlot` stores just the EF blob;
//!     SmallCache computes its own bloom_root from the OR'd dense bloom,
//!     so a per-slot root would be dead weight.

use crate::bloom::bloom_hashes_array;
use crate::key_transparency::elias_fano_encode;
use crate::virtual_latest::forest::VForest;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// One DeepCache slot — an EF-compressed bloom for the subtree of `2^v`
/// leaves starting at `gpos_lo` in tree `tree_idx`.
///
/// Note: no `bloom_root` field. SmallCache's OR-merge fast path streams the
/// EF blob into a dense bloom and computes its own root; nothing downstream
/// reads a per-DeepSlot root, so we don't pay merkleize at build time.
#[derive(Debug, Clone)]
pub struct DeepSlot {
    /// Elias-Fano-encoded sorted set-bit indices (universe = `1u32 << m`).
    pub ef_blob: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct DeepSlotMeta {
    pub tree_idx: usize,
    pub slot_idx: usize,
    pub gpos_lo: u64,
    pub depth: u32, // == v
}

/// All DeepCache slots at one fixed `v`. Per-tree contiguous so a
/// `(tree_idx, slot_idx_within_tree)` is an O(1) index.
pub struct DeepLayer {
    pub v: u32,
    pub slots: Vec<DeepSlot>,
    pub metas: Vec<DeepSlotMeta>,
    /// Per-tree first slot id. Length = `tree_count + 1`; last entry is
    /// total slot count. Mirrors `PrecompTable::tree_first_slot`.
    pub tree_first_slot: Vec<usize>,
}

impl DeepLayer {
    /// Enumerate metadata without building any blooms. Same enumeration
    /// rule as `PrecompTable::enumerate_metas` but with caller-supplied
    /// `v` instead of `d_pre`.
    pub fn enumerate_metas(vf: &VForest, v: u32) -> (Vec<DeepSlotMeta>, Vec<usize>) {
        let slot_size = 1u64 << v;
        let mut metas = Vec::new();
        let mut tree_first = Vec::with_capacity(vf.tree_sizes.len() + 1);
        for (tree_idx, &tree_sz) in vf.tree_sizes.iter().enumerate() {
            tree_first.push(metas.len());
            if tree_sz < slot_size {
                continue;
            }
            let n_slots = (tree_sz / slot_size) as usize;
            let tree_lo = vf.tree_gpos_lo[tree_idx];
            for slot_idx in 0..n_slots {
                metas.push(DeepSlotMeta {
                    tree_idx,
                    slot_idx,
                    gpos_lo: tree_lo + (slot_idx as u64) * slot_size,
                    depth: v,
                });
            }
        }
        tree_first.push(metas.len());
        (metas, tree_first)
    }

    /// Return the slot id covering `gpos`, if any (returns `None` for
    /// trees too small to contain a slot at this `v`).
    pub fn slot_id_for_gpos(&self, vf: &VForest, gpos: u64) -> Option<usize> {
        let (tree_idx, _) = vf.locate_gpos(gpos);
        let tree_sz = vf.tree_sizes[tree_idx];
        let slot_size = 1u64 << self.v;
        if tree_sz < slot_size {
            return None;
        }
        let local = gpos - vf.tree_gpos_lo[tree_idx];
        let slot_within_tree = (local / slot_size) as usize;
        let base = self.tree_first_slot[tree_idx];
        Some(base + slot_within_tree)
    }

    /// Half-open range of slot ids inside the subtree at `(gpos_lo, depth)`.
    /// Empty range when `depth < v` or the containing tree is too small.
    pub fn slot_id_range_for_subtree(
        &self,
        vf: &VForest,
        gpos_lo: u64,
        depth: u32,
    ) -> std::ops::Range<usize> {
        if depth < self.v {
            return 0..0;
        }
        let (tree_idx, _) = vf.locate_gpos(gpos_lo);
        let tree_sz = vf.tree_sizes[tree_idx];
        let slot_size = 1u64 << self.v;
        if tree_sz < slot_size {
            return 0..0;
        }
        let subtree_size = 1u64 << depth;
        let n_slots_in_subtree = (subtree_size / slot_size) as usize;
        let local_lo = gpos_lo - vf.tree_gpos_lo[tree_idx];
        let slot_within_tree = (local_lo / slot_size) as usize;
        let base = self.tree_first_slot[tree_idx];
        (base + slot_within_tree)..(base + slot_within_tree + n_slots_in_subtree)
    }
}

/// One DeepCache holds one or more `DeepLayer`s, sorted ascending by `v`.
pub struct DeepCache {
    pub layers: Vec<DeepLayer>,
    pub m: u32,
    pub k: u32,
    pub lam: u32,
}

impl DeepCache {
    /// Build a DeepCache with one layer per entry in `vs`. Each value is a
    /// subtree leaf-count log2; duplicates are removed and the list is
    /// sorted ascending. Empty `vs` returns an empty DeepCache (caller
    /// should pass `None` to consumers in that case).
    pub fn build(vf: &VForest, vs: &[u32]) -> Self {
        let mut sorted: Vec<u32> = vs.to_vec();
        sorted.sort_unstable();
        sorted.dedup();

        let layers: Vec<DeepLayer> = sorted
            .into_iter()
            .map(|v| build_layer(vf, v))
            .collect();
        DeepCache { layers, m: vf.m, k: vf.k, lam: vf.lam }
    }

    /// Pick the highest-`v` DeepLayer with `v ≤ depth`, if any. Returns
    /// `None` when no layer applies (depth below smallest configured `v`,
    /// or empty DeepCache).
    pub fn layer_for(&self, depth: u32) -> Option<&DeepLayer> {
        self.layers
            .iter()
            .filter(|l| l.v <= depth)
            .max_by_key(|l| l.v)
    }

    /// Total approximate byte footprint of all layers (EF blobs only —
    /// roots aren't stored).
    pub fn approx_bytes(&self) -> u64 {
        self.layers
            .iter()
            .flat_map(|l| l.slots.iter())
            .map(|s| s.ef_blob.len() as u64)
            .sum()
    }

    /// Total slot count across all layers.
    pub fn slot_count(&self) -> usize {
        self.layers.iter().map(|l| l.slots.len()).sum()
    }
}

/// Build one DeepLayer at the given `v`. Logs progress to stderr.
fn build_layer(vf: &VForest, v: u32) -> DeepLayer {
    let (metas, tree_first_slot) = DeepLayer::enumerate_metas(vf, v);
    let n_slots = metas.len();
    eprintln!(
        "  DeepCache: building level v={} ({} slot(s) across {} tree(s))",
        v,
        n_slots,
        vf.tree_sizes.iter().filter(|&&sz| sz >= (1u64 << v)).count(),
    );
    if n_slots == 0 {
        return DeepLayer { v, slots: Vec::new(), metas, tree_first_slot };
    }

    // Flat task list: one task = `BATCH` consecutive slots to build serially
    // inside one rayon worker. Two reasons for batching rather than one-task-
    // per-slot: (a) at 1M+ slots, per-task scheduler overhead would dominate;
    // (b) per-task scratch `Vec<u32>` is reused across the batch's slots —
    // avoids ~1M fresh allocations through the global allocator.
    const BATCH: usize = 128;

    let metas_arc: Arc<[DeepSlotMeta]> = metas.clone().into();
    let n_batches = (n_slots + BATCH - 1) / BATCH;

    // Heartbeat thread — prints task / slot throughput every 30 s so the
    // operator can confirm the build is making progress.
    let done = Arc::new(AtomicU64::new(0));
    let nodes = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicU64::new(0));
    let (hb_done, hb_nodes, hb_stop) = (
        Arc::clone(&done),
        Arc::clone(&nodes),
        Arc::clone(&stop),
    );
    let total_tasks = n_batches as u64;
    let hb_start = Instant::now();
    let heartbeat = std::thread::spawn(move || {
        let mut last_print = Instant::now();
        while hb_stop.load(Ordering::Relaxed) == 0 {
            std::thread::sleep(std::time::Duration::from_millis(200));
            if last_print.elapsed().as_secs() >= 30 {
                let d = hb_done.load(Ordering::Relaxed);
                let nd = hb_nodes.load(Ordering::Relaxed);
                let el = hb_start.elapsed().as_secs_f64();
                let pct = (d as f64 / total_tasks as f64) * 100.0;
                let nps = if el > 0.0 { nd as f64 / el } else { 0.0 };
                eprintln!(
                    "    DeepCache heartbeat t={:.0}s: {} / {} tasks done ({:.1}%), {} slots, {:.0} slots/s",
                    el, d, total_tasks, pct, nd, nps,
                );
                last_print = Instant::now();
            }
        }
    });

    let task_done = Arc::clone(&done);
    let task_nodes = Arc::clone(&nodes);

    // Per-task: build BATCH slots serially, reusing one Vec<u32> scratch.
    // Each task returns its (start_idx, batch_slots). We splice back into
    // a flat `slots` Vec after collect.
    let batches: Vec<(usize, Vec<DeepSlot>)> = (0..n_batches)
        .into_par_iter()
        .map(|batch_idx| {
            let start = batch_idx * BATCH;
            let end = ((batch_idx + 1) * BATCH).min(n_slots);
            let metas = &metas_arc;
            let m = vf.m;
            let k = vf.k as usize;
            debug_assert!(k <= 2, "DeepCache: build_layer specialized for k <= 2");

            // Capacity = expected set-bit count = k * 2^v.
            let cap = ((1usize << v) * k).min(1usize << 24);
            let mut scratch: Vec<u32> = Vec::with_capacity(cap);

            let mut out: Vec<DeepSlot> = Vec::with_capacity(end - start);
            for i in start..end {
                let meta = &metas[i];
                scratch.clear();
                hash_leaves_into(vf, meta, &mut scratch);
                scratch.sort_unstable();
                scratch.dedup();
                let ef_blob = elias_fano_encode(&scratch, 1u32 << m);
                out.push(DeepSlot { ef_blob });
            }

            task_done.fetch_add(1, Ordering::Relaxed);
            task_nodes.fetch_add((end - start) as u64, Ordering::Relaxed);
            (start, out)
        })
        .collect();

    stop.store(1, Ordering::Relaxed);
    let _ = heartbeat.join();

    // Splice into one flat slots Vec.
    let mut slots: Vec<DeepSlot> = Vec::with_capacity(n_slots);
    slots.resize(n_slots, DeepSlot { ef_blob: Vec::new() });
    for (start, batch) in batches {
        for (offset, slot) in batch.into_iter().enumerate() {
            slots[start + offset] = slot;
        }
    }

    DeepLayer { v, slots, metas, tree_first_slot }
}

/// Walk the `2^v` leaves of `meta`'s subtree and push every bloom-hash
/// position into `scratch`. Caller is responsible for sort+dedup (split
/// out so the build loop can time the two phases separately).
fn hash_leaves_into(vf: &VForest, meta: &DeepSlotMeta, scratch: &mut Vec<u32>) {
    let count = 1u64 << meta.depth;
    let k = vf.k as usize;
    debug_assert!(k <= 2, "hash_leaves_into specialized for k <= 2");
    for off in 0..count {
        let gpos = meta.gpos_lo + off;
        if gpos >= vf.n {
            break;
        }
        let key = vf.leaf_key(gpos);
        let positions = bloom_hashes_array::<2>(&key, vf.m, vf.k);
        for i in 0..k {
            scratch.push(positions[i] as u32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bloom::SimpleBloom;
    use crate::key_transparency::elias_fano_decode;

    /// Building one DeepSlot should produce the same set-bit positions as
    /// hashing every leaf into a fresh dense SimpleBloom.
    #[test]
    fn build_slot_matches_dense_recompute() {
        let m = 10u32;
        let k = 2u32;
        let lam = 64u32;
        let v = 4u32;
        let leaves_per_epoch = 8u64;
        let n = 64u64;
        let vf = VForest::new(0xABCD, n, m, k, lam, leaves_per_epoch);

        let dc = DeepCache::build(&vf, &[v]);
        assert_eq!(dc.layers.len(), 1);
        let layer = &dc.layers[0];
        assert_eq!(layer.v, v);

        for (sid, meta) in layer.metas.iter().enumerate() {
            // Dense reference.
            let mut bf = SimpleBloom::new(m, k, lam);
            for off in 0..(1u64 << v) {
                let gp = meta.gpos_lo + off;
                if gp >= n {
                    break;
                }
                bf.add(&vf.leaf_key(gp));
            }
            let dense_indices = bf.to_sparse();
            let ef_indices =
                elias_fano_decode(&layer.slots[sid].ef_blob).expect("decode");
            assert_eq!(
                ef_indices, dense_indices,
                "set-bit positions mismatch at slot {} (gpos_lo={})",
                sid, meta.gpos_lo,
            );
        }
    }

    #[test]
    fn empty_vs_returns_empty_deep_cache() {
        let vf = VForest::new(0x1234, 64, 8, 2, 32, 8);
        let dc = DeepCache::build(&vf, &[]);
        assert!(dc.layers.is_empty());
        assert_eq!(dc.slot_count(), 0);
        assert!(dc.layer_for(5).is_none());
    }

    #[test]
    fn layer_for_picks_highest_v_le_depth() {
        let vf = VForest::new(0xFEED, 256, 8, 2, 32, 8);
        // Layers at v=3 and v=5.
        let dc = DeepCache::build(&vf, &[3, 5]);
        assert_eq!(dc.layers.len(), 2);
        assert!(dc.layer_for(2).is_none());
        assert_eq!(dc.layer_for(3).map(|l| l.v), Some(3));
        assert_eq!(dc.layer_for(4).map(|l| l.v), Some(3));
        assert_eq!(dc.layer_for(5).map(|l| l.v), Some(5));
        assert_eq!(dc.layer_for(6).map(|l| l.v), Some(5));
    }

    #[test]
    fn slot_id_range_covers_full_subtree() {
        let vf = VForest::new(0xAA, 64, 8, 2, 32, 8);
        let dc = DeepCache::build(&vf, &[2]);
        let layer = &dc.layers[0];
        // Tree of size 64 has 16 slots at v=2.
        // Subtree of 64 leaves at gpos_lo=0 should cover all 16.
        let range = layer.slot_id_range_for_subtree(&vf, 0, 6);
        assert_eq!(range.end - range.start, 16);
        // Subtree of 4 leaves at gpos_lo=0 should cover 1 slot.
        let range = layer.slot_id_range_for_subtree(&vf, 0, 2);
        assert_eq!(range.end - range.start, 1);
    }
}
