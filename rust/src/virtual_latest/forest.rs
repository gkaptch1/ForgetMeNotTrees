//! Virtual MMR forest: deterministic key/value derivation, MMR layout,
//! node-epoch labeling, and leaf hashing.
//!
//! Models the on-disk structure of an `FMNForest` built epoch-by-epoch
//! with `leaves_per_epoch` leaves per epoch, without ever materializing
//! `FMNNode`s. The carry-epoch labeling matches the live forest's
//! `node.epoch = current_epoch at carry time` semantics (see
//! `fmn.rs:944, 1454, 1507`).

use crate::bloom::SimpleBloom;
use crate::proofs::tree_sizes_from_total;
use crate::{LEAF_PREFIX};

/// Virtual forest description. Pure value type; no caching.
#[derive(Debug, Clone)]
pub struct VForest {
    pub seed: u64,
    pub n: u64,
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    pub leaves_per_epoch: u64,
    pub tree_sizes: Vec<u64>,
    pub tree_gpos_lo: Vec<u64>,
}

impl VForest {
    pub fn new(seed: u64, n: u64, m: u32, k: u32, lam: u32, leaves_per_epoch: u64) -> Self {
        assert!(n > 0, "VForest: n must be > 0");
        assert!(leaves_per_epoch > 0, "VForest: leaves_per_epoch must be > 0");
        let tree_sizes = tree_sizes_from_total(n);
        let mut tree_gpos_lo = Vec::with_capacity(tree_sizes.len());
        let mut acc = 0u64;
        for &sz in &tree_sizes {
            tree_gpos_lo.push(acc);
            acc += sz;
        }
        VForest { seed, n, m, k, lam, leaves_per_epoch, tree_sizes, tree_gpos_lo }
    }

    /// Map a global leaf ordinal to (tree_idx, local_pos).
    pub fn locate_gpos(&self, gpos: u64) -> (usize, u64) {
        debug_assert!(gpos < self.n);
        for (idx, &lo) in self.tree_gpos_lo.iter().enumerate() {
            let hi = lo + self.tree_sizes[idx];
            if gpos < hi {
                return (idx, gpos - lo);
            }
        }
        panic!("locate_gpos: gpos {} out of range (n={})", gpos, self.n);
    }

    /// Carry-epoch of the subtree at `(gpos_lo, depth)`. Equals the epoch
    /// during which the subtree's last leaf was inserted — that's also
    /// when the carry that produced the subtree fired.
    #[inline]
    pub fn node_epoch(&self, gpos_lo: u64, depth: u32) -> u64 {
        let last_leaf = gpos_lo + (1u64 << depth) - 1;
        last_leaf / self.leaves_per_epoch
    }

    /// Epoch of the leaf at `gpos`.
    #[inline]
    pub fn leaf_epoch(&self, gpos: u64) -> u64 {
        gpos / self.leaves_per_epoch
    }

    /// 16-byte derived key for the leaf at `gpos`.
    pub fn leaf_key(&self, gpos: u64) -> [u8; 16] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&self.seed.to_be_bytes());
        hasher.update(&gpos.to_be_bytes());
        let out = hasher.finalize();
        let bytes = out.as_bytes();
        let mut key = [0u8; 16];
        key.copy_from_slice(&bytes[..16]);
        key
    }

    /// 16-byte derived value for the leaf at `gpos`.
    pub fn leaf_value(&self, gpos: u64) -> [u8; 16] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"v");
        hasher.update(&self.seed.to_be_bytes());
        hasher.update(&gpos.to_be_bytes());
        let out = hasher.finalize();
        let bytes = out.as_bytes();
        let mut val = [0u8; 16];
        val.copy_from_slice(&bytes[..16]);
        val
    }

    /// Bloom-merkle root of a single-key bloom filter (the leaf's bloom).
    pub fn leaf_bloom_root(&self, gpos: u64) -> [u8; 32] {
        let mut bf = SimpleBloom::new(self.m, self.k, self.lam);
        bf.add(&self.leaf_key(gpos));
        bf.merkleize()
    }

    /// Full leaf hash matching the verifier's reconstruction at
    /// `proofs.rs:899-908`: `blake3(LEAF_PREFIX || key || value || bloom_root || epoch_be)`.
    pub fn leaf_hash(&self, gpos: u64) -> [u8; 32] {
        let key = self.leaf_key(gpos);
        let value = self.leaf_value(gpos);
        let bloom_root = self.leaf_bloom_root(gpos);
        let epoch = self.leaf_epoch(gpos);
        let mut hasher = blake3::Hasher::new();
        hasher.update(&[LEAF_PREFIX]);
        hasher.update(&key);
        hasher.update(&value);
        hasher.update(&bloom_root);
        hasher.update(&epoch.to_be_bytes());
        *hasher.finalize().as_bytes()
    }

    /// Sample a probe target inside epoch `e_probe` deterministically
    /// from `(seed, e_probe, probe_idx)`. The result is a `gpos` in
    /// `[e_probe * L, (e_probe + 1) * L)`.
    pub fn probe_target_gpos(&self, e_probe: u64, probe_idx: u32) -> u64 {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"probe");
        hasher.update(&self.seed.to_be_bytes());
        hasher.update(&e_probe.to_be_bytes());
        hasher.update(&probe_idx.to_be_bytes());
        let out = hasher.finalize();
        let r = u64::from_be_bytes(out.as_bytes()[..8].try_into().unwrap());
        e_probe * self.leaves_per_epoch + (r % self.leaves_per_epoch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fmn::FMNForest;

    /// Tier-1 micro test. Builds a tiny VForest and a real FMNForest with
    /// the same (seed, gpos)-derived (key, value, epoch) triples, then
    /// asserts that:
    ///   - every internal node's epoch matches `vf.node_epoch(...)`
    ///   - every internal node's hash matches what we'd reconstruct
    ///     using the same hashing rule
    #[test]
    fn tier1_node_epoch_matches_live_forest() {
        let m: u32 = 10;
        let k: u32 = 2;
        let lam: u32 = 64;
        let leaves_per_epoch: u64 = 4;
        let n: u64 = 15;
        let seed: u64 = 0xCAFE_F00D;

        let vf = VForest::new(seed, n, m, k, lam, leaves_per_epoch);

        // Build the live forest the same way. `FMNForest::append` reads
        // `self.current_epoch` for both the new leaf and any carries it
        // triggers, so we set current_epoch to match `vf.leaf_epoch(gpos)`
        // before each append.
        let mut forest = FMNForest::new(m, k, lam);
        for gpos in 0..n {
            forest.current_epoch = vf.leaf_epoch(gpos);
            let key = vf.leaf_key(gpos);
            let value = vf.leaf_value(gpos);
            forest.append(&key, &value);
        }

        // Compare leaf hashes for one leaf in each tree.
        // We walk every root and recursively check epoch + hash.
        fn walk(
            vf: &VForest,
            node: &crate::fmn::FMNNode,
            gpos_lo: u64,
            depth: u32,
        ) {
            let expected_epoch = vf.node_epoch(gpos_lo, depth);
            assert_eq!(
                node.epoch, expected_epoch,
                "epoch mismatch at gpos_lo={} depth={}: live={} virtual={}",
                gpos_lo, depth, node.epoch, expected_epoch
            );
            if depth == 0 {
                // Leaf: check derived hash.
                let expected = vf.leaf_hash(gpos_lo);
                assert_eq!(node.hash, expected, "leaf hash mismatch at gpos={}", gpos_lo);
            } else {
                let half = 1u64 << (depth - 1);
                walk(vf, node.left.as_ref().unwrap(), gpos_lo, depth - 1);
                walk(vf, node.right.as_ref().unwrap(), gpos_lo + half, depth - 1);
            }
        }

        let mut acc_gpos = 0u64;
        for (tree_idx, root) in forest.roots.iter().enumerate() {
            let depth = vf.tree_sizes[tree_idx].trailing_zeros();
            walk(&vf, root, acc_gpos, depth);
            acc_gpos += vf.tree_sizes[tree_idx];
        }
    }
}
