//! Stage-1 precomputation: dense bloom for every "precomp slot" (subtree
//! of `2^d_pre` leaves). Slots are enumerated across all MMR trees with
//! `tree_size >= 2^d_pre`. Smaller trees have no slot — they're handled
//! per-probe via the small-subtree builder.

use crate::bloom::{bloom_hashes_array, SimpleBloom};
use crate::virtual_latest::forest::VForest;
use rayon::prelude::*;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct SlotMeta {
    pub tree_idx: usize,
    pub slot_idx: usize,
    pub gpos_lo: u64,
    /// Depth above leaves of this slot's subtree (= log2 of slot leaf count).
    pub depth: u32,
}

pub struct PrecompSlot {
    pub bloom_root: [u8; 32],
    pub bloom: SimpleBloom,
    /// Deep chunk-tree cache covering all internal hashes for chunk-merkle
    /// subtrees of size `>= 2^LEAF_SKIP_LEVELS` chunks. ~1 MB per slot at
    /// m=27, lam=256. Used to short-circuit `sparse_make_chunk_proof`
    /// during stage-3 chunk-proof generation.
    pub chunk_tree_cache: Vec<[u8; 32]>,
}

pub struct PrecompTable {
    pub d_pre: u32,
    pub slots: Vec<PrecompSlot>,
    pub metas: Vec<SlotMeta>,
    /// Per-tree first slot id; `tree_first_slot[t] == tree_first_slot[t+1]`
    /// when tree `t` has no slots. `tree_first_slot[tree_count]` is the
    /// total slot count.
    pub tree_first_slot: Vec<usize>,
}

impl PrecompTable {
    /// Enumerate all slots for `vf` at depth `d_pre = vf.m - 4`.
    pub fn enumerate_metas(vf: &VForest) -> (u32, Vec<SlotMeta>, Vec<usize>) {
        let d_pre = vf.m.saturating_sub(4);
        let slot_size = 1u64 << d_pre;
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
                metas.push(SlotMeta {
                    tree_idx,
                    slot_idx,
                    gpos_lo: tree_lo + (slot_idx as u64) * slot_size,
                    depth: d_pre,
                });
            }
        }
        tree_first.push(metas.len());
        (d_pre, metas, tree_first)
    }

    /// Stage-1 driver: build all slot blooms in parallel.
    pub fn build(vf: &VForest) -> Arc<Self> {
        let (d_pre, metas, tree_first) = Self::enumerate_metas(vf);
        let slots: Vec<PrecompSlot> = (0..metas.len())
            .into_par_iter()
            .map(|i| build_slot(vf, &metas[i]))
            .collect();
        Arc::new(PrecompTable { d_pre, slots, metas, tree_first_slot: tree_first })
    }

    /// Find the slot id covering `gpos`, if any (returns `None` for trees
    /// with no slots).
    pub fn slot_id_for_gpos(&self, vf: &VForest, gpos: u64) -> Option<usize> {
        let (tree_idx, _) = vf.locate_gpos(gpos);
        let tree_sz = vf.tree_sizes[tree_idx];
        let slot_size = 1u64 << self.d_pre;
        if tree_sz < slot_size {
            return None;
        }
        let local = gpos - vf.tree_gpos_lo[tree_idx];
        let slot_within_tree = (local / slot_size) as usize;
        let base = self.tree_first_slot[tree_idx];
        Some(base + slot_within_tree)
    }

    /// Range of slot ids fully contained inside `(gpos_lo, depth)`.
    /// Empty range if the subtree spans no precomp slots (depth < d_pre)
    /// or sits inside a tree with no slots.
    pub fn slot_id_range_for_subtree(
        &self,
        vf: &VForest,
        gpos_lo: u64,
        depth: u32,
    ) -> std::ops::Range<usize> {
        if depth < self.d_pre {
            return 0..0;
        }
        let (tree_idx, _) = vf.locate_gpos(gpos_lo);
        let tree_sz = vf.tree_sizes[tree_idx];
        let slot_size = 1u64 << self.d_pre;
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

fn build_slot(vf: &VForest, slot: &SlotMeta) -> PrecompSlot {
    let mut bf = SimpleBloom::new(vf.m, vf.k, vf.lam);
    let count = 1u64 << slot.depth;
    let k = vf.k as usize;
    debug_assert!(k <= 2, "build_slot specialized for k <= 2");
    // Hot loop: same per-leaf optimization as `small_subtree::build_node` —
    // bypass `SimpleBloom::add`'s per-leaf `Vec<usize>` allocation.
    for off in 0..count {
        let gpos = slot.gpos_lo + off;
        if gpos >= vf.n {
            break;
        }
        let key = vf.leaf_key(gpos);
        let positions = bloom_hashes_array::<2>(&key, vf.m, vf.k);
        for i in 0..k {
            let bit_pos = positions[i];
            bf.bits[bit_pos / 8] |= 1u8 << (bit_pos % 8);
        }
    }
    // d_pre < m by construction (d_pre = m - 4), so use_all_one = false.
    let bloom_root = bf.merkleize_with_mode(false);
    let chunk_tree_cache = bf
        .compute_chunk_tree_cache_with_mode(false, crate::virtual_latest::LEAF_SKIP_LEVELS);
    PrecompSlot { bloom_root, bloom: bf, chunk_tree_cache }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerate_slot_metas_for_2pow8_minus_1() {
        // n = 255 = 0b11111111 → trees of sizes 128,64,32,16,8,4,2,1
        // m = 6 → d_pre = 2 → slot_size = 4
        // Trees of size >= 4 produce slots: 128,64,32,16,8,4 → 32+16+8+4+2+1 = 63 slots
        let vf = VForest::new(0xDEAD, 255, 6, 2, 8, 8);
        let (d_pre, metas, tree_first) = PrecompTable::enumerate_metas(&vf);
        assert_eq!(d_pre, 2);
        assert_eq!(metas.len(), 63);
        // tree_first len = 9 (8 trees + sentinel).
        assert_eq!(tree_first.len(), 9);
        // First tree (size 128): 32 slots starting at tree_first[0]=0.
        assert_eq!(tree_first[0], 0);
        assert_eq!(tree_first[1], 32);
        // Spot-check the second slot: tree_idx=0, slot_idx=1, gpos_lo=4, depth=2.
        assert_eq!(metas[1].gpos_lo, 4);
        assert_eq!(metas[1].depth, 2);
    }

    #[test]
    fn slot_id_for_gpos_round_trip() {
        let vf = VForest::new(0xBEEF, 255, 6, 2, 8, 8);
        let table = PrecompTable::build(&vf);
        // Spot-check several gposes.
        for &gpos in &[0u64, 3, 4, 7, 100, 254] {
            if let Some(sid) = table.slot_id_for_gpos(&vf, gpos) {
                let m = &table.metas[sid];
                assert!(gpos >= m.gpos_lo && gpos < m.gpos_lo + (1u64 << m.depth));
            }
        }
    }
}
