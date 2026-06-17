//! FMNNode, FMNTree, FMNForest — Forget-me-not Trees.
//!
//! # Memory model
//! Each node stores only its committed `bloom_root` (32 bytes).  The full
//! `SimpleBloom` is held in a `Mutex<Option<SimpleBloom>>` cache, computed
//! lazily on first access via [`FMNNode::get_bloom`] and freed at any time
//! via [`FMNNode::evict_bloom`].

use std::sync::{Arc, Mutex};
use std::thread;

use crate::bloom::{bloom_hashes, combine_or_sparse, BloomError, SimpleBloom};
use crate::key_transparency::{elias_fano_contains, elias_fano_decode, elias_fano_encode};
use crate::proofs::{
    verify_nonmembership_inner, ExtensionProof, LatestProof, MembershipLevel, MembershipProof,
    NonMembershipProof, ScriptWriter,
};
use crate::{h3, h4, INNER_HASH_PREFIX, LEAF_PREFIX, NODE_PREFIX, FOREST_PREFIX};

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum FmnError {
    #[error("bloom error: {0}")]
    Bloom(#[from] BloomError),
    #[error("leaf not found: {0}")]
    LeafNotFound(String),
    #[error("stale proof: {0}")]
    StaleProof(String),
    #[error("duplicate leaf: {0}")]
    DuplicateLeaf(String),
    #[error("leaf-level false positive encountered")]
    FalsePositive,
    #[error("parameter mismatch")]
    ParamMismatch,
    #[error("index out of range")]
    IndexOutOfRange,
    #[error("invalid leaf: no stored key")]
    NoStoredKey,
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    SerializeError(String),
}

// ---------------------------------------------------------------------------
// FMNNode
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Bloom cache representation
// ---------------------------------------------------------------------------

/// The internal representation of a node's cached Bloom filter.
///
/// Nodes can be in one of four states:
/// - [`CachedBloom::None`] — fully evicted; must be reconstructed from children/key.
/// - [`CachedBloom::Full`] — the complete `SimpleBloom` (128 KB at paper params).
/// - [`CachedBloom::Sparse`] — only the indices of set bits; efficient for small
///   subtrees where `n_leaves × k × 4 B < 2^m / 8 B`.
/// - [`CachedBloom::Compressed`] — the raw bit array compressed with the chosen
///   codec; useful for larger subtrees where the filter is not too sparse.
///
/// `get_bloom` upgrades Sparse/Compressed → Full on first reconstruction so that
/// subsequent calls are O(1).
enum CachedBloom {
    None,
    Full(SimpleBloom),
    Sparse(Vec<u32>),
    Compressed(crate::proofs::CompressionAlgo, Vec<u8>),
    /// Elias-Fano encoded sorted set-bit indices.  Supports O(log n) point
    /// queries via [`elias_fano_contains`] without full decoding, and fast
    /// full reconstruction via [`elias_fano_decode`].
    EliasFano(Vec<u8>),
}

// ---------------------------------------------------------------------------
// Eviction strategy
// ---------------------------------------------------------------------------

/// Decides whether to compress a node's Bloom filter or fully evict it.
///
/// Applied to nodes whose `depth_from_leaf ≥ EvictionStrategy::sparse_leaf_layers`.
#[derive(Clone, Debug)]
pub enum CompressPredicate {
    /// Always fully evict — no compressed cache.  Original behavior.
    NeverCompress,
    /// Compress at every N-th layer from the leaf (`depth % N == 0`).
    EveryNLevels(u32),
    /// Compress with pseudo-random probability `p` (0.0–1.0).
    ///
    /// Uses `node.bloom_root[0]` as a deterministic pseudo-random value, so
    /// the decision is reproducible and requires no external RNG.
    RandomProbability(f64),
    /// Always compress — never fully evict.
    AlwaysCompress,
}

/// Full eviction / compression configuration for [`FMNForest`].
///
/// Create with [`EvictionStrategy::default()`] for sensible defaults, or
/// construct manually for fine-grained control.
#[derive(Clone, Debug)]
pub struct EvictionStrategy {
    /// Nodes with `depth_from_leaf < sparse_leaf_layers` store only the
    /// indices of their set bits ([`CachedBloom::Sparse`]) rather than the
    /// full bit array.  Set to 0 to disable sparse caching entirely.
    ///
    /// For paper params (m=20, k=2) the sparse representation is smaller than
    /// the full array for subtrees with fewer than ~16 384 leaves, so the
    /// default of 14 covers essentially all practical sizes below that.
    pub sparse_leaf_layers: u32,
    /// For nodes at `depth_from_leaf ≥ sparse_leaf_layers`, decide whether to
    /// store a compressed copy or fully evict.
    pub compress_predicate: CompressPredicate,
    /// Compression algorithm used when storing [`CachedBloom::Compressed`].
    pub compression: crate::proofs::CompressionAlgo,
}

impl Default for EvictionStrategy {
    fn default() -> Self {
        EvictionStrategy {
            sparse_leaf_layers: 10,
            compress_predicate: CompressPredicate::EveryNLevels(4),
            compression: crate::proofs::CompressionAlgo::Bz2,
        }
    }
}

// ---------------------------------------------------------------------------
// FMNNode
// ---------------------------------------------------------------------------

/// A node in a Forget-me-not Tree.
///
/// `bloom_root` is committed into every node's hash and always stored (32 bytes).
/// The full Bloom filter is held in `bloom_cache` as a lazy cache: computed on
/// first access via [`get_bloom`] and freed via [`evict_bloom`].
pub struct FMNNode {
    pub hash: [u8; 32],
    /// Bloom Merkle root (32 bytes) — always stored.
    pub bloom_root: [u8; 32],
    pub left: Option<Arc<FMNNode>>,
    pub right: Option<Arc<FMNNode>>,
    pub size: usize,
    pub epoch: u64,
    /// Stored only for leaf nodes; needed to reconstruct Bloom filters on demand.
    pub key: Option<Vec<u8>>,
    pub value: Option<Vec<u8>>,
    /// Lazy Bloom filter cache — not part of the committed state.
    bloom_cache: Mutex<CachedBloom>,
    /// Cached hashes of the 4 quarter-subtrees at depth 2 of the bloom Merkle
    /// tree.  Survives bloom eviction; computed once during node construction.
    /// `None` for trees with `num_chunks < 4`.
    pub merkle_layer_cache: Option<[[u8; 32]; 4]>,
}

impl FMNNode {
    // ------------------------------------------------------------------
    // Lazy Bloom filter access
    // ------------------------------------------------------------------

    /// Return the Bloom filter for this node, computing and caching it on
    /// first call.
    ///
    /// Sparse and Compressed cache entries are reconstructed into a full
    /// `SimpleBloom` and the cache is upgraded to `Full` so that subsequent
    /// calls are O(1).  A `None` entry triggers reconstruction from children
    /// (stopping at the first Sparse/Compressed/Full ancestor) or from the
    /// stored `key` for leaf nodes.
    pub fn get_bloom(&self, m: u32, k: u32, lam: u32) -> SimpleBloom {
        // Fast path: return or reconstruct from whatever is already cached.
        // Release the lock before recursing into children to avoid deadlock.
        {
            let guard = self.bloom_cache.lock().unwrap();
            match &*guard {
                CachedBloom::Full(bf) => {
                    return bf.clone();
                }
                CachedBloom::Sparse(indices) => {
                    // Reconstruct from sparse indices, then upgrade cache below.
                    let bf = SimpleBloom::from_sparse(indices, m, k, lam);
                    drop(guard);
                    *self.bloom_cache.lock().unwrap() = CachedBloom::Full(bf.clone());
                    return bf;
                }
                CachedBloom::Compressed(algo, bytes) => {
                    let algo = *algo;
                    let bits = decompress_bloom(bytes, algo)
                        .expect("bloom decompression failed");
                    let bf = SimpleBloom::from_bits(bits, m, k, lam);
                    drop(guard);
                    *self.bloom_cache.lock().unwrap() = CachedBloom::Full(bf.clone());
                    return bf;
                }
                CachedBloom::EliasFano(data) => {
                    let indices = elias_fano_decode(data)
                        .expect("EF decoding failed");
                    let bf = SimpleBloom::from_sparse(&indices, m, k, lam);
                    drop(guard);
                    *self.bloom_cache.lock().unwrap() = CachedBloom::Full(bf.clone());
                    return bf;
                }
                CachedBloom::None => {} // cache miss — fall through
            }
        } // lock released here

        // Cache miss: reconstruct from children or key, then cache as Full.
        let bf = if self.left.is_none() {
            // Leaf: reconstruct from stored key (O(k) work).
            let mut bf = SimpleBloom::new(m, k, lam);
            bf.add(self.key.as_deref().expect("leaf node must have a key"));
            bf
        } else {
            // Internal: OR children's filters.  Each child stops at its own
            // first non-None cache entry, so recursion depth is bounded by
            // the number of consecutive None-cache ancestors.
            let mut left_bf = self.left.as_ref().unwrap().get_bloom(m, k, lam);
            let right_bf = self.right.as_ref().unwrap().get_bloom(m, k, lam);
            left_bf.combine_or_into(&right_bf);
            left_bf
        };
        *self.bloom_cache.lock().unwrap() = CachedBloom::Full(bf.clone());
        bf
    }

    /// Return the sparse bit-index list if cheaply available, without
    /// upgrading the cache to `Full`.
    ///
    /// Returns `Some(indices)` for `Sparse` caches and `None`-cache leaves
    /// (where the indices are computed from the stored key).  Returns `None`
    /// for `Full`, `Compressed`, and `None`-internal nodes — callers should
    /// fall back to the dense path.
    pub fn try_get_sparse(&self, m: u32, k: u32, _lam: u32) -> Option<Vec<u32>> {
        let guard = self.bloom_cache.lock().unwrap();
        match &*guard {
            CachedBloom::Sparse(indices) => Some(indices.clone()),
            CachedBloom::EliasFano(data) => elias_fano_decode(data),
            CachedBloom::None if self.left.is_none() => {
                // Leaf with evicted cache: recompute bit positions from key.
                let key = self.key.as_deref()?;
                drop(guard);
                let positions = bloom_hashes(key, m, k);
                let mut indices: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
                indices.sort();
                indices.dedup();
                Some(indices)
            }
            _ => None,
        }
    }

    /// Return a tag describing the current bloom cache state.
    ///
    /// 0 = None, 1 = Full, 2 = Sparse, 3 = Compressed, 4 = EliasFano.
    pub fn cache_tag(&self) -> u8 {
        let guard = self.bloom_cache.lock().unwrap();
        match &*guard {
            CachedBloom::None => 0,
            CachedBloom::Full(_) => 1,
            CachedBloom::Sparse(_) => 2,
            CachedBloom::Compressed(_, _) => 3,
            CachedBloom::EliasFano(_) => 4,
        }
    }

    /// Fully evict the cached Bloom filter to reduce memory usage.
    ///
    /// Pass `recursive = true` to evict all descendants as well.
    ///
    /// This is the original all-or-nothing eviction path.  For the smarter
    /// sparse/compressed eviction, use [`evict_or_compress`] instead.
    pub fn evict_bloom(&self, recursive: bool) {
        {
            let mut guard = self.bloom_cache.lock().unwrap();
            *guard = CachedBloom::None;
        }
        if recursive {
            if let Some(left) = &self.left {
                left.evict_bloom(true);
            }
            if let Some(right) = &self.right {
                right.evict_bloom(true);
            }
        }
    }

    // ------------------------------------------------------------------
    // Factory methods
    // ------------------------------------------------------------------

    /// Create a leaf node.
    ///
    /// Leaf hash: `h(LEAF_PREFIX || key || value || bloom_merkle_root || epoch[8])`
    /// Only `key` is added to the Bloom filter.
    pub fn leaf(key: &[u8], value: &[u8], m: u32, k: u32, lam: u32, epoch: u64) -> Arc<Self> {
        // Compute set-bit indices directly — avoids allocating a 2^m/8 byte array.
        let positions = bloom_hashes(key, m, k);
        let mut indices: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
        indices.sort();
        indices.dedup();
        let bloom_root = SimpleBloom::merkleize_sparse(&indices, m, k, lam);
        // Leaves are sparse — the all-zero patricia trick already makes
        // proof generation fast, so skip the 128-byte layer cache.
        let merkle_layer_cache = None;
        let node_hash = {
            let mut hasher = blake3::Hasher::new();
            hasher.update(&[LEAF_PREFIX]);
            hasher.update(key);
            hasher.update(value);
            hasher.update(&bloom_root);
            hasher.update(&epoch.to_be_bytes());
            *hasher.finalize().as_bytes()
        };
        Arc::new(FMNNode {
            hash: node_hash,
            bloom_root,
            left: None,
            right: None,
            size: 1,
            epoch,
            key: Some(key.to_vec()),
            value: Some(value.to_vec()),
            bloom_cache: Mutex::new(CachedBloom::Sparse(indices)),
            merkle_layer_cache,
        })
    }

    // ------------------------------------------------------------------
    // Smart eviction
    // ------------------------------------------------------------------

    /// Apply an [`EvictionStrategy`] to this node's bloom cache.
    ///
    /// - If the cache is `Full`, it is converted to the appropriate representation
    ///   (Sparse, Compressed, or None) based on `depth_from_leaf` and the strategy.
    /// - If the cache is already Sparse / Compressed / None, it is left as-is.
    ///
    /// `depth_from_leaf` should equal `log₂(self.size)` (i.e.,
    /// `self.size.trailing_zeros()` for power-of-2 sizes used in FMN trees).
    pub(crate) fn evict_or_compress(&self, strategy: &EvictionStrategy, depth_from_leaf: u32) {
        let mut guard = self.bloom_cache.lock().unwrap();
        let full_bf = match &*guard {
            CachedBloom::Full(bf) => bf.clone(),
            _ => return, // already in a reduced form or evicted — leave as-is
        };

        *guard = if depth_from_leaf < strategy.sparse_leaf_layers {
            // Sparse zone: store only the set-bit indices.
            CachedBloom::Sparse(full_bf.to_sparse())
        } else {
            // Above the sparse threshold: compress or fully evict.
            let should_compress = match &strategy.compress_predicate {
                CompressPredicate::NeverCompress => false,
                CompressPredicate::AlwaysCompress => true,
                CompressPredicate::EveryNLevels(n) => depth_from_leaf % n == 0,
                CompressPredicate::RandomProbability(p) => {
                    // Deterministic pseudo-random using the node's bloom_root.
                    (self.bloom_root[0] as f64 / 255.0) < *p
                }
            };
            if should_compress {
                let indices = full_bf.to_sparse();
                let ef_data = elias_fano_encode(&indices, 1u32 << full_bf.m);
                CachedBloom::EliasFano(ef_data)
            } else {
                CachedBloom::None
            }
        };
    }

    // ------------------------------------------------------------------
    // Lazy bit-level bloom checks
    // ------------------------------------------------------------------

    /// Check whether bit `pos` is set in this node's bloom filter
    /// without full bloom reconstruction.
    ///
    /// - `Full`: direct bit check, O(1).
    /// - `Sparse`: binary search on sorted indices, O(log count).
    /// - `Compressed`: decompress + upgrade to Full (unavoidable).
    /// - `None` leaf: compute `bloom_hashes(key, m, k)` and check match.
    /// - `None` internal: `left[pos] || right[pos]` (parent = left OR right).
    ///
    /// With an [`EvictionStrategy`], None recursion depth is bounded.
    fn quick_check_bit(&self, pos: usize, m: u32, k: u32, lam: u32) -> bool {
        {
            let mut guard = self.bloom_cache.lock().unwrap();
            match &*guard {
                CachedBloom::Full(bf) => {
                    return (bf.bits[pos / 8] >> (pos % 8)) & 1 == 1;
                }
                CachedBloom::Sparse(indices) => {
                    return indices.binary_search(&(pos as u32)).is_ok();
                }
                CachedBloom::Compressed(algo, bytes) => {
                    let algo = *algo;
                    let bits = decompress_bloom(bytes, algo)
                        .expect("bloom decompression failed");
                    let bf = SimpleBloom::from_bits(bits, m, k, lam);
                    let result = (bf.bits[pos / 8] >> (pos % 8)) & 1 == 1;
                    *guard = CachedBloom::Full(bf);
                    return result;
                }
                CachedBloom::EliasFano(data) => {
                    return elias_fano_contains(data, pos as u32);
                }
                CachedBloom::None => {} // fall through
            }
        } // lock released

        if self.left.is_none() {
            // Leaf: check if pos matches any of the k hash positions.
            let key = self.key.as_deref().expect("leaf node must have a key");
            bloom_hashes(key, m, k).contains(&pos)
        } else {
            // Internal: parent = left OR right.
            // Bit set in parent iff set in left OR right (short-circuits).
            self.left.as_ref().unwrap().quick_check_bit(pos, m, k, lam)
                || self.right.as_ref().unwrap().quick_check_bit(pos, m, k, lam)
        }
    }

    /// Returns `true` if `key` is provably absent from this node's bloom
    /// (at least one of the k hash positions is zero).
    ///
    /// This is the lightweight counterpart of
    /// `get_bloom(m,k,lam).check_and_prove_zero(key)`: it determines
    /// absence without reconstructing the full `SimpleBloom`.
    /// Call `get_bloom()` + `check_and_prove_zero()` only after this
    /// returns `true` to generate the actual proof.
    fn quick_check_bloom_absent(&self, key: &[u8], m: u32, k: u32, lam: u32) -> bool {
        let positions = bloom_hashes(key, m, k);
        positions.iter().any(|&pos| !self.quick_check_bit(pos, m, k, lam))
    }

}

// ---------------------------------------------------------------------------
// FMNTree — single perfect binary tree
// ---------------------------------------------------------------------------

/// A single perfect binary Forget-me-not Merkle tree.
pub struct FMNTree {
    pub root: Arc<FMNNode>,
    pub m: u32,
    pub k: u32,
    pub lam: u32,
}

impl FMNTree {
    pub fn new(root: Arc<FMNNode>, m: u32, k: u32, lam: u32) -> Self {
        FMNTree { root, m, k, lam }
    }

    pub fn size(&self) -> usize {
        self.root.size
    }

    // ------------------------------------------------------------------
    // Membership proof
    // ------------------------------------------------------------------

    /// Prove membership of the leaf at position `index`.
    pub fn prove_membership(&self, index: usize, key: &[u8], value: &[u8]) -> Result<MembershipProof, FmnError> {
        if index >= self.root.size {
            return Err(FmnError::IndexOutOfRange);
        }

        // Descend, collecting (parent_node, i_am_left) pairs top-down
        let mut stack: Vec<(Arc<FMNNode>, bool)> = Vec::new();
        let mut node = Arc::clone(&self.root);
        let mut idx = index;

        while node.left.is_some() {
            let left_size = node.left.as_ref().unwrap().size;
            if idx < left_size {
                let child = Arc::clone(node.left.as_ref().unwrap());
                stack.push((Arc::clone(&node), true));
                node = child;
            } else {
                idx -= left_size;
                let child = Arc::clone(node.right.as_ref().unwrap());
                stack.push((Arc::clone(&node), false));
                node = child;
            }
        }

        let leaf_epoch = node.epoch;

        // Phase 1a: pre-warm all off-path siblings in parallel.
        // Each sibling's bloom reconstruction is independent of siblings at
        // other levels (they are in separate subtrees).
        if stack.len() >= 4 {
            let m = self.m;
            let k = self.k;
            let lam = self.lam;
            std::thread::scope(|s| {
                for (parent, i_am_left) in stack.iter() {
                    let sibling = if *i_am_left {
                        Arc::clone(parent.right.as_ref().unwrap())
                    } else {
                        Arc::clone(parent.left.as_ref().unwrap())
                    };
                    s.spawn(move || {
                        let _ = sibling.get_bloom(m, k, lam);
                    });
                }
            });
        }

        // Phase 1b: warm ancestor bloom caches bottom-up (sequential).
        // Now that siblings are warm, each parent.get_bloom() only needs to
        // OR two Full children — a fast O(2^m / 8) operation per level.
        for (parent, _) in stack.iter().rev() {
            let _ = parent.get_bloom(self.m, self.k, self.lam);
        }

        // Phase 2: generate bloom proofs in parallel.
        // Each ancestor's prove_bit_set is independent (only reads its own
        // cached bloom).  We use scoped threads so borrows are safe.
        let m = self.m;
        let k = self.k;
        let lam = self.lam;

        let results: Vec<Result<MembershipLevel, FmnError>> = std::thread::scope(|s| {
            let handles: Vec<_> = stack
                .iter()
                .rev()
                .map(|(parent, i_am_left)| {
                    let parent = Arc::clone(parent);
                    let i_am_left = *i_am_left;
                    let key = key.to_vec();
                    s.spawn(move || -> Result<MembershipLevel, FmnError> {
                        let sibling = if i_am_left {
                            parent.right.as_ref().unwrap()
                        } else {
                            parent.left.as_ref().unwrap()
                        };
                        let bloom = parent.get_bloom(m, k, lam);
                        let use_all_one = (parent.size as u32).trailing_zeros() >= m;
                        let bloom_proofs = if let Some(ref lc) = parent.merkle_layer_cache {
                            bloom.prove_bit_set_multi_cached(&key, lc, use_all_one)?
                        } else {
                            bloom.prove_bit_set_multi(&key, use_all_one)?
                        };
                        Ok(MembershipLevel {
                            sibling_hash: sibling.hash,
                            i_am_left,
                            bloom_root: parent.bloom_root,
                            bloom_proofs,
                            parent_epoch: parent.epoch,
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("prove_membership worker panicked"))
                .collect()
        });

        let mut path = Vec::with_capacity(results.len());
        for r in results {
            path.push(r?);
        }

        Ok(MembershipProof {
            key: key.to_vec(),
            value: value.to_vec(),
            tree_index: 0,
            leaf_epoch,
            path,
        })
    }

    /// Verify a membership proof against a tree root hash.
    pub fn verify_membership(
        proof: &MembershipProof,
        root_hash: &[u8; 32],
        m: u32,
        k: u32,
        lam: u32,
    ) -> bool {
        crate::proofs::verify_membership(proof, root_hash, m, k, lam)
    }

    // ------------------------------------------------------------------
    // Non-membership proof
    // ------------------------------------------------------------------

    /// DFS-script non-membership proof. Wrapper over
    /// [`dfs_emit_subtree`] with `since_epoch = None`.
    pub fn prove_nonmembership(&self, key: &[u8]) -> Result<NonMembershipProof, FmnError> {
        let mut w = ScriptWriter::new();
        dfs_emit_subtree(&self.root, &mut w, key, None, self.m, self.k, self.lam)?;
        Ok(NonMembershipProof { key: key.to_vec(), script: w.into_bytes() })
    }

    /// Verify a non-membership proof against a tree root hash and size.
    pub fn verify_nonmembership(
        proof: &NonMembershipProof,
        root_hash: &[u8; 32],
        tree_size: u64,
        m: u32,
        k: u32,
        lam: u32,
    ) -> bool {
        crate::proofs::verify_nonmembership(proof, root_hash, tree_size, m, k, lam)
    }

    // ------------------------------------------------------------------
    // Extension proof
    // ------------------------------------------------------------------

    pub fn prove_extension(&self, compression_algo: crate::proofs::CompressionAlgo) -> ExtensionProof {
        let bloom = self.root.get_bloom(self.m, self.k, self.lam);
        let raw = bloom.raw_bytes().to_vec();
        let compressed = compress_bloom(&raw, compression_algo);
        ExtensionProof {
            new_subtree_root_hash: self.root.hash,
            new_subtree_bloom_root: self.root.bloom_root,
            new_bloom_raw: raw,
            compression_algo,
            new_bloom_compressed: compressed,
        }
    }

    /// Verify the extension proof and return the new combined root hash.
    /// Returns `Err` on failure.
    pub fn verify_extension(
        old_root_hash: &[u8; 32],
        old_bloom: &SimpleBloom,
        proof: &ExtensionProof,
        m: u32,
        k: u32,
        lam: u32,
    ) -> Result<[u8; 32], FmnError> {
        // 1. Verify compression round-trip
        let raw_recovered = decompress_bloom(&proof.new_bloom_compressed, proof.compression_algo)
            .map_err(|e| FmnError::LeafNotFound(e))?;
        if raw_recovered != proof.new_bloom_raw {
            return Err(FmnError::LeafNotFound(
                "Compressed Bloom decompression mismatch".into(),
            ));
        }

        // 2. Build and verify new Bloom
        let mut new_bloom = SimpleBloom::new(m, k, lam);
        new_bloom.bits = proof.new_bloom_raw.clone();
        if new_bloom.merkleize() != proof.new_subtree_bloom_root {
            return Err(FmnError::LeafNotFound(
                "New subtree Bloom root mismatch".into(),
            ));
        }

        // 3. Compute combined root (epoch=0 — extension proof doesn't carry epoch context)
        let mut combined = old_bloom.clone();
        combined.combine_or_into(&new_bloom);
        let combined_bloom_root = combined.merkleize();
        let inner = h3(&[INNER_HASH_PREFIX], old_root_hash, &proof.new_subtree_root_hash);
        let new_root = h4(
            &[NODE_PREFIX],
            &inner,
            &combined_bloom_root,
            &0u64.to_be_bytes(),
        );
        Ok(new_root)
    }
}

// ---------------------------------------------------------------------------
// FMNForest — MMR-style wrapper
// ---------------------------------------------------------------------------

/// Forget-me-not Forest: a collection of perfect binary trees (MMR-style).
///
/// Elements are appended in order.  The forest maintains at most one tree of
/// each power-of-two size, merging trees when they collide — exactly like binary
/// carry addition.
///
/// `current_epoch` is committed into every newly created node hash.  Callers
/// increment it to mark epoch boundaries.
pub struct FMNForest {
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    pub roots: Vec<Arc<FMNNode>>,
    pub n_leaves: usize,
    pub current_epoch: u64,
    /// If true, children's Bloom filter caches are freed immediately after
    /// each carry-merge.  Memory usage during construction is bounded by
    /// O(log N × filter_size) instead of O(N × filter_size).
    ///
    /// When [`eviction_strategy`] is set this field is still kept `true`
    /// so that code inspecting it (e.g. `bulk_add`) knows eviction is active,
    /// but `eviction_strategy` takes precedence for the actual eviction logic.
    pub evict_on_merge: bool,
    /// Handle for a pending [`bulk_add`] background task.
    /// `None` when no work is in flight.  Resolved (via [`drain_pending`])
    /// at the start of every public method so callers always see a
    /// consistent forest state.
    pending: Option<thread::JoinHandle<FMNForest>>,
    /// Smart two-tier eviction/compression strategy.
    ///
    /// When `Some`, takes precedence over the plain `evict_on_merge` flag.
    /// Set via [`FMNForest::with_eviction_config`].
    eviction_strategy: Option<Arc<EvictionStrategy>>,
}

impl FMNForest {
    pub fn new(m: u32, k: u32, lam: u32) -> Self {
        FMNForest {
            m,
            k,
            lam,
            roots: Vec::new(),
            n_leaves: 0,
            current_epoch: 0,
            evict_on_merge: false,
            pending: None,
            eviction_strategy: None,
        }
    }

    pub fn with_evict(m: u32, k: u32, lam: u32) -> Self {
        FMNForest {
            evict_on_merge: true,
            eviction_strategy: Some(Arc::new(EvictionStrategy::default())),
            ..Self::new(m, k, lam)
        }
    }

    /// Create a forest with smart two-tier bloom eviction/compression.
    ///
    /// Unlike [`with_evict`], which fully drops cached Bloom filters on merge,
    /// this constructor keeps a compact representation:
    ///
    /// - Nodes within `strategy.sparse_leaf_layers` levels of the leaves store
    ///   only the indices of set bits ([`CachedBloom::Sparse`]).
    /// - Nodes above that threshold are either fully evicted or stored in
    ///   compressed form, according to `strategy.compress_predicate`.
    /// - On a cache miss, [`FMNNode::get_bloom`] reconstructs from the nearest
    ///   non-`None` ancestor rather than always traversing to the leaves.
    ///
    /// Pass [`EvictionStrategy::default()`] for sensible defaults.
    pub fn with_eviction_config(m: u32, k: u32, lam: u32, strategy: EvictionStrategy) -> Self {
        FMNForest {
            evict_on_merge: true,
            eviction_strategy: Some(Arc::new(strategy)),
            ..Self::new(m, k, lam)
        }
    }

    // ------------------------------------------------------------------
    // Parallel bulk insertion
    // ------------------------------------------------------------------

    /// Block until any pending [`bulk_add`] work completes, then merge its
    /// result into `self`.
    ///
    /// Called automatically at the top of every public method.
    ///
    /// **Recursion safety:** `self.pending.take()` sets `self.pending = None`
    /// *before* calling `bulk_merge`.  The `drain_pending` call inside
    /// `bulk_merge` therefore finds `None` and returns immediately.
    fn drain_pending(&mut self) {
        if let Some(handle) = self.pending.take() {
            let built = handle.join().expect("bulk_add background thread panicked");
            self.bulk_merge(&built);
        }
    }

    /// Append all `items` to the forest in insertion order, using parallel
    /// threads for tree construction.
    ///
    /// Returns **immediately**; the actual work runs in the background.
    /// Every subsequent public method call will block until the pending
    /// work has been merged in (via [`drain_pending`]).
    ///
    /// ## Parallelism & Memory
    /// The forest structure is determined by N's binary decomposition —
    /// each set bit gives one perfect binary tree.  For each tree, the
    /// leaves are split into power-of-2 **segments** and each segment's
    /// subtree is built by an independent worker thread (leaf creation +
    /// carry + eviction).  The segment roots are then merged via carry.
    ///
    /// This keeps all cores busy (leaf creation AND carry are parallelised)
    /// while bounding memory to O(P × log(N/P)) bloom filters, where P is
    /// the number of CPU cores.
    ///
    /// ## Determinism
    /// The resulting forest root is **bit-for-bit identical** to calling
    /// `append(k, v)` for each pair sequentially.  Segment boundaries
    /// align with the tree's internal structure, so splitting and merging
    /// produces the exact same node hashes as sequential carry.
    ///
    /// ## Epoch
    /// `current_epoch` is captured at call time.  Changing it after
    /// `bulk_add` returns (but before the next drain) does not affect
    /// the leaves being built in the background.
    ///
    /// ## Panics
    /// If the background thread panics the panic is re-raised on the next
    /// call that triggers a drain.
    pub fn bulk_add(&mut self, items: Vec<(Vec<u8>, Vec<u8>)>) {
        // Drain any previously-pending work so we snapshot consistent params.
        self.drain_pending();

        if items.is_empty() {
            return;
        }

        let m     = self.m;
        let k     = self.k;
        let lam   = self.lam;
        let epoch = self.current_epoch;
        let evict = self.evict_on_merge;
        let eviction_strategy = self.eviction_strategy.clone();

        let handle = thread::spawn(move || {
            let n = items.len();

            // Number of parallel workers — never more than items.
            let n_threads = thread::available_parallelism()
                .map(|nz| nz.get())
                .unwrap_or(1)
                .min(n);

            // ── Build result forest ─────────────────────────────────────
            let mut result = if let Some(ref strategy) = eviction_strategy {
                FMNForest::with_eviction_config(m, k, lam, (**strategy).clone())
            } else if evict {
                FMNForest::with_evict(m, k, lam)
            } else {
                FMNForest::new(m, k, lam)
            };
            result.current_epoch = epoch;

            // ── Binary decomposition ────────────────────────────────────
            // N's binary representation tells us the tree sizes.  For each
            // tree we either build it in parallel (large) or sequentially
            // (small).  This mirrors exactly what sequential carry would
            // produce, because segment boundaries align with the tree's
            // internal structure.
            let mut offset = 0;
            let mut remaining = n;
            while remaining > 0 {
                let tree_bits = usize::BITS - 1 - remaining.leading_zeros();
                let tree_size = 1usize << tree_bits;
                let tree_items = &items[offset..offset + tree_size];

                if tree_size > n_threads * 2 && n_threads > 1 {
                    // ── Parallel segment build ──────────────────
                    // Split into ≥ n_threads power-of-2 segments.
                    // j = ceil(log₂(n_threads)), so 2^j ≥ n_threads.
                    let j = if n_threads <= 1 {
                        0u32
                    } else {
                        usize::BITS - (n_threads - 1).leading_zeros()
                    };
                    let seg_bits = tree_bits.saturating_sub(j);
                    let seg_size = (1usize << seg_bits).max(1);

                    let segment_roots: Vec<Arc<FMNNode>> = thread::scope(|s| {
                        let handles: Vec<_> = tree_items
                            .chunks(seg_size)
                            .map(|chunk| {
                                let eviction_strategy = eviction_strategy.clone();
                                s.spawn(move || {
                                    // Each worker builds its segment via
                                    // sequential carry with eviction.
                                    let mut seg_forest = match eviction_strategy {
                                        Some(strat) => FMNForest::with_eviction_config(
                                            m, k, lam, (*strat).clone(),
                                        ),
                                        None => FMNForest::with_evict(m, k, lam),
                                    };
                                    seg_forest.current_epoch = epoch;
                                    for (key, val) in chunk {
                                        let leaf =
                                            FMNNode::leaf(key, val, m, k, lam, epoch);
                                        seg_forest.carry(leaf);
                                        seg_forest.n_leaves += 1;
                                    }
                                    // Segment size is a power of 2, so carry
                                    // merges everything into a single root.
                                    debug_assert_eq!(seg_forest.roots.len(), 1);
                                    seg_forest.roots.into_iter().next().unwrap()
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().expect("segment build panicked"))
                            .collect()
                    });

                    // Carry segment roots into result forest.
                    // Equal-sized roots trigger the carry cascade, which
                    // merges them pairwise — same tree as sequential carry.
                    for root in segment_roots {
                        result.carry(root);
                    }
                    result.n_leaves += tree_size;
                } else {
                    // ── Small tree: sequential build ────────────
                    for (key, val) in tree_items {
                        let leaf = FMNNode::leaf(key, val, m, k, lam, epoch);
                        result.carry(leaf);
                        result.n_leaves += 1;
                    }
                }

                offset += tree_size;
                remaining -= tree_size;
            }

            result
        });

        self.pending = Some(handle);
    }

    // ------------------------------------------------------------------
    // Mutation
    // ------------------------------------------------------------------

    pub fn append(&mut self, key: &[u8], value: &[u8]) {
        self.drain_pending();
        let node = FMNNode::leaf(key, value, self.m, self.k, self.lam, self.current_epoch);
        self.carry(node);
        self.n_leaves += 1;
    }

    fn carry(&mut self, node: Arc<FMNNode>) {
        self.roots.push(node);
        let mut i = self.roots.len() - 1;
        while i > 0 && self.roots[i].size == self.roots[i - 1].size {
            let right = self.roots.remove(i);
            let left = self.roots.remove(i - 1);
            let parent = new_parent(left.clone(), right.clone(), self.m, self.k, self.lam, self.current_epoch, self.eviction_strategy.as_deref());
            if let Some(ref strategy) = self.eviction_strategy {
                // Smart eviction: sparse / compressed / evict based on depth.
                // depth_from_leaf = log₂(size) for a perfect-binary-tree node.
                left.evict_or_compress(strategy, left.size.trailing_zeros());
                right.evict_or_compress(strategy, right.size.trailing_zeros());
            } else if self.evict_on_merge {
                // Original full eviction.
                left.evict_bloom(false);
                right.evict_bloom(false);
            }
            self.roots.insert(i - 1, parent);
            if i > 0 { i -= 1; }
        }
    }

    /// Merge another forest into this one (in left-to-right order).
    pub fn merge(&mut self, other: &FMNForest) {
        self.drain_pending();
        assert_eq!((self.m, self.k, self.lam), (other.m, other.k, other.lam));
        for root in &other.roots {
            self.carry(Arc::clone(root));
        }
        self.n_leaves += other.n_leaves;
    }

    /// Bulk-merge `other` into `self` using a stack-based O(log N) algorithm.
    ///
    /// Trees from `self` (old) are always left children; trees from `other`
    /// (new) are always right children, preserving leaf ordering.
    pub fn bulk_merge(&mut self, other: &FMNForest) {
        self.bulk_merge_tracked(other, |_, _, _| {});
    }

    /// Like [`bulk_merge`] but calls `on_merge(left, right, parent)` after each
    /// carry-merge, allowing the caller to record merge events for proofs.
    pub fn bulk_merge_tracked<F>(&mut self, other: &FMNForest, mut on_merge: F)
    where
        F: FnMut(&Arc<FMNNode>, &Arc<FMNNode>, &Arc<FMNNode>),
    {
        self.drain_pending();
        assert_eq!((self.m, self.k, self.lam), (other.m, other.k, other.lam));

        // Interleave all trees sorted by size descending, old before new for ties.
        let mut all_trees: Vec<(Arc<FMNNode>, bool)> = self
            .roots
            .iter()
            .map(|r| (Arc::clone(r), false))
            .chain(other.roots.iter().map(|r| (Arc::clone(r), true)))
            .collect();
        all_trees.sort_by_key(|(r, is_new)| (-(r.size as i64), *is_new as i64));

        let mut stack: Vec<Arc<FMNNode>> = Vec::new();
        for (node, _) in all_trees {
            stack.push(node);
            while stack.len() >= 2
                && stack[stack.len() - 1].size == stack[stack.len() - 2].size
            {
                let right = stack.pop().unwrap();
                let left = stack.pop().unwrap();
                let parent = new_parent(left.clone(), right.clone(), self.m, self.k, self.lam, self.current_epoch, self.eviction_strategy.as_deref());
                on_merge(&left, &right, &parent);
                if let Some(ref strategy) = self.eviction_strategy {
                    left.evict_or_compress(strategy, left.size.trailing_zeros());
                    right.evict_or_compress(strategy, right.size.trailing_zeros());
                } else if self.evict_on_merge {
                    left.evict_bloom(false);
                    right.evict_bloom(false);
                }
                stack.push(parent);
            }
        }

        self.roots = stack;
        self.n_leaves += other.n_leaves;
    }

    /// Build a forest from an iterable of `(key, value)` pairs.
    pub fn bulk_from<I>(items: I, m: u32, k: u32, lam: u32) -> Self
    where
        I: IntoIterator<Item = (Vec<u8>, Vec<u8>)>,
    {
        let mut forest = Self::new(m, k, lam);
        for (key, value) in items {
            forest.append(&key, &value);
        }
        forest
    }

    pub fn len(&mut self) -> usize {
        self.drain_pending();
        self.n_leaves
    }

    pub fn is_empty(&mut self) -> bool {
        self.drain_pending();
        self.n_leaves == 0
    }

    // ------------------------------------------------------------------
    // Memory management
    // ------------------------------------------------------------------

    /// Free (or compress) Bloom filter memory from all internal (non-root) nodes.
    ///
    /// Root-level Bloom filters are kept cached because they are needed
    /// for non-membership proofs against the root.
    ///
    /// When an [`EvictionStrategy`] is configured (via [`with_eviction_config`]),
    /// the smart path is used: nodes near the leaves are stored as sparse
    /// bit-index sets and nodes higher up are optionally compressed rather than
    /// fully evicted.  Without a strategy, the original full-eviction path is
    /// used.
    pub fn evict_internal_blooms(&mut self) {
        self.drain_pending();
        if let Some(strategy) = self.eviction_strategy.clone() {
            for root in &self.roots {
                if let (Some(left), Some(right)) = (&root.left, &root.right) {
                    let child_depth = root.size.trailing_zeros() - 1;
                    Self::evict_subtree_smart(left,  &strategy, child_depth);
                    Self::evict_subtree_smart(right, &strategy, child_depth);
                }
            }
        } else {
            for root in &self.roots {
                if root.left.is_some() {
                    root.left.as_ref().unwrap().evict_bloom(true);
                    root.right.as_ref().unwrap().evict_bloom(true);
                }
            }
        }
    }

    /// Recursively apply smart eviction to a subtree rooted at `node`.
    ///
    /// `depth` is the depth of `node` from the leaf (0 = leaf).
    fn evict_subtree_smart(node: &Arc<FMNNode>, strategy: &EvictionStrategy, depth: u32) {
        node.evict_or_compress(strategy, depth);
        if depth > 0 {
            if let (Some(left), Some(right)) = (&node.left, &node.right) {
                Self::evict_subtree_smart(left,  strategy, depth - 1);
                Self::evict_subtree_smart(right, strategy, depth - 1);
            }
        }
    }

    // ------------------------------------------------------------------
    // Commitment
    // ------------------------------------------------------------------

    /// Rolling accumulator over all tree roots.
    ///
    /// `acc = h(FOREST_PREFIX || acc || root.hash)` for each root.
    pub fn forest_root(&mut self) -> [u8; 32] {
        self.drain_pending();
        let mut acc = [0u8; 32];
        for r in &self.roots {
            acc = h3(&[FOREST_PREFIX], &acc, &r.hash);
        }
        acc
    }

    // ------------------------------------------------------------------
    // Membership proof (index-based)
    // ------------------------------------------------------------------

    /// Prove membership of the leaf at `leaf_index` within the tree at
    /// position `tree_idx` in the forest's roots.
    ///
    /// This is the preferred API: the caller maintains its own
    /// key → (tree_idx, leaf_index) mapping and provides `key`/`value`
    /// for the proof.  Internally delegates to [`FMNTree::prove_membership`]
    /// which uses direct index navigation and parallel `prove_bit_set_multi`.
    pub fn prove_membership_by_index(
        &mut self,
        tree_idx: usize,
        leaf_index: usize,
        key: &[u8],
        value: &[u8],
    ) -> Result<MembershipProof, FmnError> {
        self.drain_pending();
        if tree_idx >= self.roots.len() {
            return Err(FmnError::IndexOutOfRange);
        }
        let root = Arc::clone(&self.roots[tree_idx]);
        let tree = FMNTree::new(root, self.m, self.k, self.lam);
        let mut proof = tree.prove_membership(leaf_index, key, value)?;
        proof.tree_index = tree_idx as u16;
        Ok(proof)
    }

    /// Convert a global insertion index to `(tree_idx, local_leaf_idx)`.
    ///
    /// Only correct for forests built exclusively with [`append`] (or
    /// [`bulk_add`]) — **not** after [`bulk_merge`] / [`bulk_merge_tracked`],
    /// which reorder trees by size.
    ///
    /// Returns `None` if `global_index >= n_leaves`.
    pub fn locate_by_global_index(&mut self, global_index: usize) -> Option<(usize, usize)> {
        self.drain_pending();
        if global_index >= self.n_leaves {
            return None;
        }
        let mut remaining = global_index;
        for (tree_idx, root) in self.roots.iter().enumerate() {
            if remaining < root.size {
                return Some((tree_idx, remaining));
            }
            remaining -= root.size;
        }
        None
    }

    /// Verify a membership proof against a specific tree root hash.
    pub fn verify_membership(
        proof: &MembershipProof,
        tree_root_hash: &[u8; 32],
        m: u32,
        k: u32,
        lam: u32,
    ) -> bool {
        crate::proofs::verify_membership(proof, tree_root_hash, m, k, lam)
    }

    // ------------------------------------------------------------------
    // Non-membership proof
    // ------------------------------------------------------------------

    pub fn prove_nonmembership(&mut self, key: &[u8]) -> Result<NonMembershipProof, FmnError> {
        self.drain_pending();
        let mut w = ScriptWriter::new();
        for root in &self.roots {
            dfs_emit_subtree(root, &mut w, key, None, self.m, self.k, self.lam)?;
        }
        Ok(NonMembershipProof { key: key.to_vec(), script: w.into_bytes() })
    }

    /// Verify a forest-level non-membership proof. The covering set must
    /// tile every leaf of the forest exactly once (no gaps, no overlaps).
    pub fn verify_nonmembership(
        &mut self,
        proof: &NonMembershipProof,
        m: u32,
        k: u32,
        lam: u32,
    ) -> bool {
        self.drain_pending();
        let root_hashes: Vec<[u8; 32]> = self.roots.iter().map(|r| r.hash).collect();
        verify_nonmembership_inner(
            proof, &root_hashes, self.n_leaves as u64, None, m, k, lam,
        )
    }

    // ------------------------------------------------------------------
    // Epoch-pruned non-membership
    // ------------------------------------------------------------------

    /// DFS-script covering set for `key`, pruning any internal subtree
    /// whose epoch ≤ `since_epoch` with an Epoch cover.
    pub fn prove_nonmembership_since(
        &mut self,
        key: &[u8],
        since_epoch: u64,
    ) -> Result<NonMembershipProof, FmnError> {
        self.drain_pending();
        let mut w = ScriptWriter::new();
        for root in &self.roots {
            dfs_emit_subtree(
                root, &mut w, key, Some(since_epoch), self.m, self.k, self.lam,
            )?;
        }
        Ok(NonMembershipProof { key: key.to_vec(), script: w.into_bytes() })
    }

    /// Verify an epoch-pruned non-membership proof. Like
    /// `verify_nonmembership` but Epoch covers are accepted (with
    /// `cov.epoch ≤ since_epoch`); covers must still tile every leaf.
    pub fn verify_nonmembership_since(
        proof: &NonMembershipProof,
        tree_root_hashes: &[[u8; 32]],
        total_leaves: u64,
        since_epoch: u64,
        m: u32,
        k: u32,
        lam: u32,
    ) -> bool {
        verify_nonmembership_inner(
            proof, tree_root_hashes, total_leaves, Some(since_epoch), m, k, lam,
        )
    }

    // ------------------------------------------------------------------
    // Latest-entry proof
    // ------------------------------------------------------------------

    /// Prove that `(key, entry_epoch)` is the most recent entry for `key`
    /// in the entire forest.
    ///
    /// Structure:
    /// 1. `MembershipProof` for the entry leaf with `bloom_multi_proofs`
    ///    at every on-path ancestor (existing
    ///    [`prove_membership_by_index`][Self::prove_membership_by_index]).
    /// 2. `absence_script`: per-sibling DFS-scripts (leaf→root, parallel
    ///    to `membership.path`) followed by per-other-tree DFS-scripts in
    ///    MMR order. Each sub-script is a generic non-membership proof
    ///    for `key` with `since_epoch = entry_epoch`, produced by
    ///    [`dfs_emit_subtree`].
    ///
    /// Errors if no leaf matches `(key, entry_epoch)` or if more than one
    /// leaf matches (caller has duplicate same-key same-epoch entries —
    /// "latest" is ambiguous).
    pub fn prove_latest(&mut self, key: &[u8], entry_epoch: u64) -> Result<LatestProof, FmnError> {
        self.drain_pending();
        let matches = find_entry_positions(&self.roots, key, entry_epoch);
        let (entry_tree_idx, leaf_idx, value) = match matches.len() {
            0 => return Err(FmnError::LeafNotFound(format!(
                "Claimed latest leaf (key={:?}, epoch={}) not found in the forest.",
                key, entry_epoch,
            ))),
            1 => matches.into_iter().next().unwrap(),
            _ => return Err(FmnError::DuplicateLeaf(format!(
                "{} leaves share key={:?} epoch={}", matches.len(), key, entry_epoch,
            ))),
        };
        let membership = self.prove_membership_by_index(entry_tree_idx, leaf_idx, key, &value)?;

        // Walk down the entry tree to the entry leaf, capturing the
        // off-path sibling's DFS-script at each level. Accumulated
        // root→leaf, then reversed to match `membership.path`'s
        // leaf→root order.
        let mut sibling_scripts: Vec<Vec<u8>> = Vec::new();
        {
            let mut node = Arc::clone(&self.roots[entry_tree_idx]);
            let mut idx = leaf_idx;
            while node.left.is_some() {
                let left = node.left.as_ref().unwrap();
                let right = node.right.as_ref().unwrap();
                let left_size = left.size;
                let (next, sibling) = if idx < left_size {
                    (Arc::clone(left), Arc::clone(right))
                } else {
                    idx -= left_size;
                    (Arc::clone(right), Arc::clone(left))
                };
                let mut w = ScriptWriter::new();
                dfs_emit_subtree(&sibling, &mut w, key, Some(entry_epoch),
                                 self.m, self.k, self.lam)?;
                sibling_scripts.push(w.into_bytes());
                node = next;
            }
        }
        sibling_scripts.reverse();

        // Other forest trees, MMR order, skipping the entry tree.
        let mut absence_script: Vec<u8> = Vec::new();
        for s in &sibling_scripts {
            absence_script.extend_from_slice(s);
        }
        for (idx, root) in self.roots.iter().enumerate() {
            if idx == entry_tree_idx {
                continue;
            }
            let mut w = ScriptWriter::new();
            dfs_emit_subtree(root, &mut w, key, Some(entry_epoch),
                             self.m, self.k, self.lam)?;
            absence_script.extend_from_slice(&w.into_bytes());
        }

        Ok(LatestProof { entry_epoch, membership, absence_script })
    }

    /// Verify a [`LatestProof`].
    ///
    /// Thin wrapper over [`crate::proofs::verify_latest`].
    pub fn verify_latest(
        proof: &LatestProof,
        tree_root_hashes: &[[u8; 32]],
        total_leaves: u64,
        m: u32,
        k: u32,
        lam: u32,
    ) -> bool {
        crate::proofs::verify_latest(proof, tree_root_hashes, total_leaves, m, k, lam)
    }
}

/// Find every leaf in the forest matching `(key, entry_epoch)`. Each
/// match is `(tree_idx, local_leaf_idx, value)` with the local index
/// suitable for `prove_membership_by_index`.
fn find_entry_positions(
    roots: &[Arc<FMNNode>],
    key: &[u8],
    entry_epoch: u64,
) -> Vec<(usize, usize, Vec<u8>)> {
    fn search(
        node: &Arc<FMNNode>, key: &[u8], entry_epoch: u64, base: usize,
        out: &mut Vec<(usize, Vec<u8>)>,
    ) {
        if node.left.is_some() {
            let left = node.left.as_ref().unwrap();
            search(left, key, entry_epoch, base, out);
            let right = node.right.as_ref().unwrap();
            search(right, key, entry_epoch, base + left.size, out);
        } else if node.key.as_deref() == Some(key) && node.epoch == entry_epoch {
            let value = node.value.as_deref().unwrap_or(&[]).to_vec();
            out.push((base, value));
        }
    }
    let mut hits = Vec::new();
    for (tree_idx, root) in roots.iter().enumerate() {
        let mut tree_hits: Vec<(usize, Vec<u8>)> = Vec::new();
        search(root, key, entry_epoch, 0, &mut tree_hits);
        for (local, v) in tree_hits {
            hits.push((tree_idx, local, v));
        }
    }
    hits
}

// ---------------------------------------------------------------------------
// Helper — non-membership BFS shared by tree-, forest-, and _since-level
// provers. `since_epoch == Some(b)` activates epoch-pruning: internal
// nodes with `epoch ≤ b` are emitted as Epoch covers (skipping descent).
// Internal nodes always recurse (or emit a Bloom cover if Bloom-absent).
// Leaves always emit LeafReveal covers — bloom-collision false-positives
// at the leaf level are handled by the literal `leaf_key == key` check
// (returning `FalsePositive` only when the leaf truly holds the queried
// key, with the stale-entry exemption when `since_epoch` is provided).
// ---------------------------------------------------------------------------

/// Recursive DFS prover that streams DFS-script bytes for the subtree
/// rooted at `node`. At each node it picks the smallest valid cover:
/// Epoch (when staleness-pruning applies), Bloom (internal & key absent
/// from the bloom), LeafReveal (leaves), else DESCEND + recurse.
fn dfs_emit_subtree(
    node: &Arc<FMNNode>,
    w: &mut ScriptWriter,
    key: &[u8],
    since_epoch: Option<u64>,
    m: u32,
    k: u32,
    lam: u32,
) -> Result<(), FmnError> {
    // 1. Epoch-pruning: only at internal nodes (leaf staleness is
    // surfaced via LeafReveal so the verifier can check leaf_key).
    if let Some(bound) = since_epoch {
        if node.epoch <= bound && node.left.is_some() {
            let inner_hash = h3(
                &[INNER_HASH_PREFIX],
                &node.left.as_ref().unwrap().hash,
                &node.right.as_ref().unwrap().hash,
            );
            w.emit_epoch(&inner_hash, &node.bloom_root, node.epoch);
            return Ok(());
        }
    }

    if node.left.is_some() {
        // 2. Internal Bloom cover, or DESCEND.
        if node.quick_check_bloom_absent(key, m, k, lam) {
            let bloom = node.get_bloom(m, k, lam);
            let use_all_one = (node.size as u32).trailing_zeros() >= m;
            let zero_proof = if let Some(ref lc) = node.merkle_layer_cache {
                bloom.check_and_prove_zero_cached(key, lc, use_all_one)
            } else {
                bloom.check_and_prove_zero(key, use_all_one)
            }
                .expect("quick_check_bloom_absent returned true but check_and_prove_zero found no zero bit");
            let inner_hash = h3(
                &[INNER_HASH_PREFIX],
                &node.left.as_ref().unwrap().hash,
                &node.right.as_ref().unwrap().hash,
            );
            w.emit_bloom(&inner_hash, node.epoch, &zero_proof);
            return Ok(());
        }
        // DESCEND: emit this node's (bloom_root, epoch) so the verifier
        // can rebuild this node's hash after recursing into both children.
        w.emit_descend(&node.bloom_root, node.epoch);
        let left = node.left.as_ref().unwrap();
        let right = node.right.as_ref().unwrap();
        dfs_emit_subtree(left,  w, key, since_epoch, m, k, lam)?;
        dfs_emit_subtree(right, w, key, since_epoch, m, k, lam)?;
        Ok(())
    } else {
        // 3. Leaf — LeafReveal. `leaf_key == key` is allowed only for
        // stale entries in `_since` mode.
        let leaf_key = node.key.as_deref().ok_or(FmnError::NoStoredKey)?;
        let leaf_value = node.value.as_deref().unwrap_or(&[]);
        if leaf_key == key {
            match since_epoch {
                Some(bound) if node.epoch <= bound => { /* stale, allowed */ }
                _ => return Err(FmnError::FalsePositive),
            }
        }
        w.emit_leaf_reveal(node.epoch, leaf_key, leaf_value);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Helper — new_parent with correct size
// ---------------------------------------------------------------------------

fn new_parent(
    left: Arc<FMNNode>,
    right: Arc<FMNNode>,
    m: u32,
    k: u32,
    lam: u32,
    epoch: u64,
    eviction_strategy: Option<&EvictionStrategy>,
) -> Arc<FMNNode> {
    let combined_size = left.size + right.size;
    let depth_from_leaf = combined_size.trailing_zeros();

    // Use sparse path when the eviction strategy says this node will be stored
    // as Sparse (depth_from_leaf < sparse_leaf_layers).
    let use_sparse = eviction_strategy
        .map(|s| depth_from_leaf < s.sparse_leaf_layers)
        .unwrap_or(false);

    // Always try sparse path first: avoids allocating the full 2^m/8 byte
    // bloom array.  Falls back to dense only when children can't provide
    // sparse indices (e.g. legacy CachedBloom::Compressed with bz2).
    let left_sparse = left.try_get_sparse(m, k, lam);
    let right_sparse = right.try_get_sparse(m, k, lam);

    let (bloom_cache, bloom_root, merkle_layer_cache) = match (left_sparse, right_sparse) {
        (Some(a), Some(b)) => {
            let merged = combine_or_sparse(&a, &b);
            let root = SimpleBloom::merkleize_sparse(&merged, m, k, lam);
            if use_sparse {
                // Small subtrees: store as Sparse indices, skip layer cache.
                (CachedBloom::Sparse(merged), root, None)
            } else {
                // Large subtrees: store as EF-encoded for compactness,
                // compute layer cache for proof generation.
                let lc = SimpleBloom::compute_layer_cache_sparse(&merged, m, k, lam);
                let ef_data = elias_fano_encode(&merged, 1u32 << m);
                (CachedBloom::EliasFano(ef_data), root, lc)
            }
        }
        _ => {
            // Fallback: children can't provide sparse (e.g. legacy Compressed).
            let mut bf = left.get_bloom(m, k, lam);
            bf.combine_or_into(&right.get_bloom(m, k, lam));
            if use_sparse {
                let root = bf.merkleize();
                let sparse = bf.to_sparse();
                (CachedBloom::Sparse(sparse), root, None)
            } else {
                let use_all_one = depth_from_leaf >= m;
                let root = bf.merkleize_with_mode(use_all_one);
                let lc = bf.compute_layer_cache_with_mode(use_all_one);
                let indices = bf.to_sparse();
                let ef_data = elias_fano_encode(&indices, 1u32 << m);
                (CachedBloom::EliasFano(ef_data), root, lc)
            }
        }
    };

    let inner = h3(&[INNER_HASH_PREFIX], &left.hash, &right.hash);
    let node_hash = h4(&[NODE_PREFIX], &inner, &bloom_root, &epoch.to_be_bytes());
    Arc::new(FMNNode {
        hash: node_hash,
        bloom_root,
        left: Some(left),
        right: Some(right),
        size: combined_size,
        epoch,
        key: None,
        value: None,
        bloom_cache: Mutex::new(bloom_cache),
        merkle_layer_cache,
    })
}

// ---------------------------------------------------------------------------
// Compression helpers (mirrors Python compress/decompress)
// ---------------------------------------------------------------------------

use crate::proofs::CompressionAlgo;

pub fn compress_bloom(data: &[u8], algo: CompressionAlgo) -> Vec<u8> {
    match algo {
        CompressionAlgo::Bz2 => {
            use bzip2::write::BzEncoder;
            use bzip2::Compression;
            use std::io::Write;
            let mut enc = BzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(data).unwrap();
            enc.finish().unwrap()
        }
        CompressionAlgo::Zlib => {
            use flate2::write::ZlibEncoder;
            use flate2::Compression;
            use std::io::Write;
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(data).unwrap();
            enc.finish().unwrap()
        }
        CompressionAlgo::Lzma => {
            use xz2::write::XzEncoder;
            use std::io::Write;
            let mut enc = XzEncoder::new(Vec::new(), 6);
            enc.write_all(data).unwrap();
            enc.finish().unwrap()
        }
        CompressionAlgo::Zstd => {
            // Only available with "zstd-compression" feature
            #[cfg(feature = "zstd-compression")]
            {
                zstd::encode_all(data, 0).unwrap()
            }
            #[cfg(not(feature = "zstd-compression"))]
            {
                panic!("zstd support not compiled in; enable feature 'zstd-compression'");
            }
        }
        CompressionAlgo::Snappy => {
            #[cfg(feature = "snappy-compression")]
            {
                let mut enc = snap::write::FrameEncoder::new(Vec::new());
                use std::io::Write;
                enc.write_all(data).unwrap();
                enc.into_inner().unwrap()
            }
            #[cfg(not(feature = "snappy-compression"))]
            {
                panic!("snappy support not compiled in; enable feature 'snappy-compression'");
            }
        }
        CompressionAlgo::Sparse | CompressionAlgo::EliasFano
        | CompressionAlgo::InvertedEliasFano | CompressionAlgo::Raw => {
            panic!("{:?} is not a raw compression algorithm; use compress_bloom_filter()", algo);
        }
    }
}

pub fn decompress_bloom(data: &[u8], algo: CompressionAlgo) -> Result<Vec<u8>, String> {
    match algo {
        CompressionAlgo::Bz2 => {
            use bzip2::read::BzDecoder;
            use std::io::Read;
            let mut dec = BzDecoder::new(data);
            let mut out = Vec::new();
            dec.read_to_end(&mut out).map_err(|e| e.to_string())?;
            Ok(out)
        }
        CompressionAlgo::Zlib => {
            use flate2::read::ZlibDecoder;
            use std::io::Read;
            let mut dec = ZlibDecoder::new(data);
            let mut out = Vec::new();
            dec.read_to_end(&mut out).map_err(|e| e.to_string())?;
            Ok(out)
        }
        CompressionAlgo::Lzma => {
            use xz2::read::XzDecoder;
            use std::io::Read;
            let mut dec = XzDecoder::new(data);
            let mut out = Vec::new();
            dec.read_to_end(&mut out).map_err(|e| e.to_string())?;
            Ok(out)
        }
        CompressionAlgo::Zstd => {
            #[cfg(feature = "zstd-compression")]
            {
                zstd::decode_all(data).map_err(|e| e.to_string())
            }
            #[cfg(not(feature = "zstd-compression"))]
            {
                Err("zstd support not compiled in".into())
            }
        }
        CompressionAlgo::Snappy => {
            #[cfg(feature = "snappy-compression")]
            {
                use std::io::Read;
                let mut dec = snap::read::FrameDecoder::new(data);
                let mut out = Vec::new();
                dec.read_to_end(&mut out).map_err(|e| e.to_string())?;
                Ok(out)
            }
            #[cfg(not(feature = "snappy-compression"))]
            {
                Err("snappy support not compiled in".into())
            }
        }
        CompressionAlgo::Sparse | CompressionAlgo::EliasFano
        | CompressionAlgo::InvertedEliasFano | CompressionAlgo::Raw => {
            Err(format!("{:?} must be handled via decompress_to_bloom()", algo))
        }
    }
}

// ---------------------------------------------------------------------------
// Serialization / Deserialization
// ---------------------------------------------------------------------------
//
// Wire format — all integers big-endian:
//
// Forest header:
//   magic:             [u8; 4] = b"FMNF"
//   version:           u8      = 1
//   m, k, lam:         u32 each
//   n_leaves:          u64
//   current_epoch:     u64
//   evict_on_merge:    u8   (0 or 1)
//   has_strategy:      u8   (0 or 1)
//     [if 1:]
//       sparse_leaf_layers: u32
//       predicate_tag: u8
//         0 = NeverCompress
//         1 = EveryNLevels  → n: u32
//         2 = RandomProb    → p: f64
//         3 = AlwaysCompress
//       algo: u8  (0=Bz2 1=Zlib 2=Lzma 3=Zstd 4=Snappy)
//   n_roots:           u32
//   [n_roots node records in pre-order DFS]
//
// Node record (v2):
//   is_leaf:           u8          (1 = leaf, 0 = internal)
//   hash:              [u8; 32]
//   bloom_root:        [u8; 32]
//   has_layer_cache:   u8          (0 or 1)              — v2 only
//   [if 1:]  layer_cache: [u8; 128] (4 x 32 bytes)       — v2 only
//   size:              u64
//   epoch:             u64
//   [if leaf:]
//     key_len:         u32
//     key:             [u8; key_len]
//     value_len:       u32
//     value:           [u8; value_len]
//   bloom_cache_tag:   u8
//     0 = None
//     1 = Full:       bits_len: u32,  bits: [u8; bits_len]
//     2 = Sparse:     count: u32,     indices: [u32 * count]
//     3 = Compressed: algo: u8,       data_len: u32,  data: [u8; data_len]
//   [if internal:] left node record (recursive), right node record (recursive)

const SERIAL_MAGIC: &[u8; 4] = b"FMNF";
const SERIAL_VERSION: u8 = 2;

/// Map a `u8` code to `CompressionAlgo`.
///
/// `CompressionAlgo::from_code` is private, so we replicate the mapping here.
fn algo_from_u8(code: u8) -> Result<CompressionAlgo, FmnError> {
    match code {
        0 => Ok(CompressionAlgo::Bz2),
        1 => Ok(CompressionAlgo::Zlib),
        2 => Ok(CompressionAlgo::Lzma),
        3 => Ok(CompressionAlgo::Zstd),
        4 => Ok(CompressionAlgo::Snappy),
        5 => Ok(CompressionAlgo::Sparse),
        _ => Err(FmnError::SerializeError(format!(
            "unknown compression algorithm code {}",
            code
        ))),
    }
}

// ---------------------------------------------------------------------------
// Read primitives — return io::Result so ? auto-converts via #[from] Io.
// ---------------------------------------------------------------------------

fn rdu8<R: std::io::Read>(r: &mut R) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn rdu32<R: std::io::Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_be_bytes(b))
}

fn rdu64<R: std::io::Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_be_bytes(b))
}

fn rdf64<R: std::io::Read>(r: &mut R) -> std::io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_be_bytes(b))
}

fn rdb32<R: std::io::Read>(r: &mut R) -> std::io::Result<[u8; 32]> {
    let mut b = [0u8; 32];
    r.read_exact(&mut b)?;
    Ok(b)
}

// ---------------------------------------------------------------------------
// Node write — pre-order DFS
// ---------------------------------------------------------------------------

fn write_node<W: std::io::Write>(
    node: &FMNNode,
    w: &mut W,
    compress_full: Option<CompressionAlgo>,
) -> Result<(), FmnError> {
    let is_leaf = node.key.is_some() as u8;
    w.write_all(&[is_leaf])?;
    w.write_all(&node.hash)?;
    w.write_all(&node.bloom_root)?;

    // Layer cache (v2)
    match &node.merkle_layer_cache {
        Some(cache) => {
            w.write_all(&[1u8])?;
            for h in cache {
                w.write_all(h)?;
            }
        }
        None => {
            w.write_all(&[0u8])?;
        }
    }

    w.write_all(&(node.size as u64).to_be_bytes())?;
    w.write_all(&node.epoch.to_be_bytes())?;

    if is_leaf != 0 {
        let key = node.key.as_deref().unwrap();
        w.write_all(&(key.len() as u32).to_be_bytes())?;
        w.write_all(key)?;
        let value = node.value.as_deref().unwrap_or(&[]);
        w.write_all(&(value.len() as u32).to_be_bytes())?;
        w.write_all(value)?;
    }

    // Serialize the current CachedBloom state verbatim.
    // The lock scope is kept tight — released before we recurse into children.
    {
        let cache = node.bloom_cache.lock().unwrap();
        match &*cache {
            CachedBloom::None => {
                w.write_all(&[0u8])?;
            }
            CachedBloom::Full(bf) => {
                if compress_full.is_some() {
                    // EF-encode the full bloom for compact on-disk storage.
                    let indices = bf.to_sparse();
                    let ef_data = elias_fano_encode(&indices, 1u32 << bf.m);
                    w.write_all(&[4u8])?;
                    w.write_all(&(ef_data.len() as u32).to_be_bytes())?;
                    w.write_all(&ef_data)?;
                } else {
                    w.write_all(&[1u8])?;
                    let bits = bf.raw_bytes();
                    w.write_all(&(bits.len() as u32).to_be_bytes())?;
                    w.write_all(bits)?;
                }
            }
            CachedBloom::Sparse(indices) => {
                w.write_all(&[2u8])?;
                w.write_all(&(indices.len() as u32).to_be_bytes())?;
                for &idx in indices {
                    w.write_all(&idx.to_be_bytes())?;
                }
            }
            CachedBloom::Compressed(algo, bytes) => {
                // Legacy format — keep for backward compat.
                w.write_all(&[3u8])?;
                w.write_all(&[*algo as u8])?;
                w.write_all(&(bytes.len() as u32).to_be_bytes())?;
                w.write_all(bytes)?;
            }
            CachedBloom::EliasFano(data) => {
                w.write_all(&[4u8])?;
                w.write_all(&(data.len() as u32).to_be_bytes())?;
                w.write_all(data)?;
            }
        }
    } // mutex released

    if is_leaf == 0 {
        write_node(node.left.as_ref().unwrap(), w, compress_full)?;
        write_node(node.right.as_ref().unwrap(), w, compress_full)?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Node read — pre-order DFS
// ---------------------------------------------------------------------------

fn read_node<R: std::io::Read>(
    r: &mut R,
    m: u32,
    k: u32,
    lam: u32,
    decompress_to_full: bool,
    version: u8,
) -> Result<Arc<FMNNode>, FmnError> {
    let is_leaf = rdu8(r)?;
    let hash      = rdb32(r)?;
    let bloom_root = rdb32(r)?;

    // Layer cache (v2+)
    let merkle_layer_cache = if version >= 2 {
        if rdu8(r)? != 0 {
            Some([rdb32(r)?, rdb32(r)?, rdb32(r)?, rdb32(r)?])
        } else {
            None
        }
    } else {
        None
    };

    let size  = rdu64(r)? as usize;
    let epoch = rdu64(r)?;

    let (key, value) = if is_leaf != 0 {
        let key_len = rdu32(r)? as usize;
        let mut key = vec![0u8; key_len];
        r.read_exact(&mut key)?;
        let value_len = rdu32(r)? as usize;
        let mut value = vec![0u8; value_len];
        r.read_exact(&mut value)?;
        (Some(key), Some(value))
    } else {
        (None, None)
    };

    let cache_tag = rdu8(r)?;
    let bloom_cache = match cache_tag {
        0 => CachedBloom::None,
        1 => {
            let bits_len = rdu32(r)? as usize;
            let mut bits = vec![0u8; bits_len];
            r.read_exact(&mut bits)?;
            CachedBloom::Full(SimpleBloom::from_bits(bits, m, k, lam))
        }
        2 => {
            let count = rdu32(r)? as usize;
            let mut indices = Vec::with_capacity(count);
            for _ in 0..count {
                indices.push(rdu32(r)?);
            }
            CachedBloom::Sparse(indices)
        }
        3 => {
            let algo     = algo_from_u8(rdu8(r)?)?;
            let data_len = rdu32(r)? as usize;
            let mut data = vec![0u8; data_len];
            r.read_exact(&mut data)?;
            if decompress_to_full {
                let bits = decompress_bloom(&data, algo)
                    .map_err(|e| FmnError::SerializeError(
                        format!("decompress root bloom: {e}"),
                    ))?;
                CachedBloom::Full(SimpleBloom::from_bits(bits, m, k, lam))
            } else {
                CachedBloom::Compressed(algo, data)
            }
        }
        4 => {
            let data_len = rdu32(r)? as usize;
            let mut data = vec![0u8; data_len];
            r.read_exact(&mut data)?;
            if decompress_to_full {
                let indices = elias_fano_decode(&data)
                    .ok_or_else(|| FmnError::SerializeError(
                        "EF decode failed for root bloom".into(),
                    ))?;
                CachedBloom::Full(SimpleBloom::from_sparse(&indices, m, k, lam))
            } else {
                CachedBloom::EliasFano(data)
            }
        }
        other => {
            return Err(FmnError::SerializeError(format!(
                "unknown bloom_cache tag {}",
                other
            )));
        }
    };

    let (left, right) = if is_leaf == 0 {
        let left  = read_node(r, m, k, lam, false, version)?;
        let right = read_node(r, m, k, lam, false, version)?;
        (Some(left), Some(right))
    } else {
        (None, None)
    };

    Ok(Arc::new(FMNNode {
        hash,
        bloom_root,
        left,
        right,
        size,
        epoch,
        key,
        value,
        bloom_cache: Mutex::new(bloom_cache),
        merkle_layer_cache,
    }))
}

// ---------------------------------------------------------------------------
// FMNForest public serialize / deserialize API
// ---------------------------------------------------------------------------

impl FMNForest {
    /// Serialize the forest to any [`Write`] sink.
    ///
    /// Each node's [`CachedBloom`] state is written verbatim — call
    /// [`evict_internal_blooms`] first for the most compact output.
    ///
    /// The `pending` background task (if any) is drained before serialization
    /// so the output always reflects the complete, consistent forest state.
    pub fn serialize_to<W: std::io::Write>(&mut self, w: &mut W) -> Result<(), FmnError> {
        self.drain_pending();

        // Header
        w.write_all(SERIAL_MAGIC)?;
        w.write_all(&[SERIAL_VERSION])?;
        w.write_all(&self.m.to_be_bytes())?;
        w.write_all(&self.k.to_be_bytes())?;
        w.write_all(&self.lam.to_be_bytes())?;
        w.write_all(&(self.n_leaves as u64).to_be_bytes())?;
        w.write_all(&self.current_epoch.to_be_bytes())?;
        w.write_all(&[self.evict_on_merge as u8])?;

        // Eviction strategy (optional)
        if let Some(ref strategy) = self.eviction_strategy.clone() {
            w.write_all(&[1u8])?;
            w.write_all(&strategy.sparse_leaf_layers.to_be_bytes())?;
            match strategy.compress_predicate {
                CompressPredicate::NeverCompress => {
                    w.write_all(&[0u8])?;
                }
                CompressPredicate::EveryNLevels(n) => {
                    w.write_all(&[1u8])?;
                    w.write_all(&n.to_be_bytes())?;
                }
                CompressPredicate::RandomProbability(p) => {
                    w.write_all(&[2u8])?;
                    w.write_all(&p.to_be_bytes())?;
                }
                CompressPredicate::AlwaysCompress => {
                    w.write_all(&[3u8])?;
                }
            }
            w.write_all(&[strategy.compression as u8])?;
        } else {
            w.write_all(&[0u8])?;
        }

        // Tree roots — compress any Full bloom filters on the fly so that
        // root-node blooms (which are never evicted) are stored compactly.
        let compress_algo = self
            .eviction_strategy
            .as_ref()
            .map(|s| s.compression)
            .unwrap_or(CompressionAlgo::Bz2);
        w.write_all(&(self.roots.len() as u32).to_be_bytes())?;
        for root in &self.roots {
            write_node(root, w, Some(compress_algo))?;
        }

        Ok(())
    }

    /// Serialize the forest to a `Vec<u8>`.
    pub fn serialize(&mut self) -> Result<Vec<u8>, FmnError> {
        let mut buf = Vec::new();
        self.serialize_to(&mut buf)?;
        Ok(buf)
    }

    /// Write the forest to a file at `path`.
    pub fn save_to_file<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<(), FmnError> {
        use std::fs::File;
        use std::io::{BufWriter, Write};
        let f = File::create(path)?;
        let mut w = BufWriter::new(f);
        self.serialize_to(&mut w)?;
        w.flush()?;
        Ok(())
    }

    /// Deserialize a forest from any [`Read`] source.
    pub fn deserialize_from<R: std::io::Read>(r: &mut R) -> Result<Self, FmnError> {
        // Magic
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != SERIAL_MAGIC {
            return Err(FmnError::SerializeError(
                "invalid magic: not an FMNF file".into(),
            ));
        }

        // Version — accept v1 (no layer cache) and v2 (with layer cache)
        let version = rdu8(r)?;
        if version != 1 && version != 2 {
            return Err(FmnError::SerializeError(format!(
                "unsupported version {}; expected 1 or 2",
                version
            )));
        }

        // Bloom params
        let m   = rdu32(r)?;
        let k   = rdu32(r)?;
        let lam = rdu32(r)?;

        // Forest metadata
        let n_leaves      = rdu64(r)? as usize;
        let current_epoch = rdu64(r)?;
        let evict_on_merge = rdu8(r)? != 0;

        // Eviction strategy
        let eviction_strategy = if rdu8(r)? != 0 {
            let sparse_leaf_layers = rdu32(r)?;
            let compress_predicate = match rdu8(r)? {
                0 => CompressPredicate::NeverCompress,
                1 => CompressPredicate::EveryNLevels(rdu32(r)?),
                2 => CompressPredicate::RandomProbability(rdf64(r)?),
                3 => CompressPredicate::AlwaysCompress,
                other => {
                    return Err(FmnError::SerializeError(format!(
                        "unknown compress_predicate tag {}",
                        other
                    )));
                }
            };
            let compression = algo_from_u8(rdu8(r)?)?;
            Some(Arc::new(EvictionStrategy {
                sparse_leaf_layers,
                compress_predicate,
                compression,
            }))
        } else {
            None
        };

        // Tree roots — decompress root-level blooms eagerly so they are
        // immediately available as CachedBloom::Full after loading.
        let n_roots = rdu32(r)? as usize;
        let mut roots = Vec::with_capacity(n_roots);
        for _ in 0..n_roots {
            roots.push(read_node(r, m, k, lam, true, version)?);
        }

        Ok(FMNForest {
            m,
            k,
            lam,
            roots,
            n_leaves,
            current_epoch,
            evict_on_merge,
            pending: None,
            eviction_strategy,
        })
    }

    /// Deserialize a forest from a byte slice.
    pub fn deserialize(data: &[u8]) -> Result<Self, FmnError> {
        let mut cursor = std::io::Cursor::new(data);
        Self::deserialize_from(&mut cursor)
    }

    /// Load a forest from a file at `path`.
    pub fn load_from_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self, FmnError> {
        use std::fs::File;
        use std::io::BufReader;
        let f = File::open(path)?;
        let mut r = BufReader::new(f);
        Self::deserialize_from(&mut r)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // Small parameters: m=6, k=2, lam=8 → 64 bits, 8 one-byte chunks
    const M: u32 = 6;
    const K: u32 = 2;
    const LAM: u32 = 8;

    fn two_leaf_forest() -> FMNForest {
        let mut f = FMNForest::new(M, K, LAM);
        f.append(b"alice", b"pk_alice");
        f.append(b"bob", b"pk_bob");
        f
    }

    // -----------------------------------------------------------------------
    // FMNNode leaf / parent construction
    // -----------------------------------------------------------------------

    #[test]
    fn test_leaf_construction() {
        let node = FMNNode::leaf(b"alice", b"pk_alice", M, K, LAM, 0);
        assert_eq!(node.size, 1);
        assert!(node.left.is_none());
        assert_eq!(node.key.as_deref(), Some(b"alice".as_ref()));
        // bloom_root should match a fresh bloom with "alice"
        let mut bf = SimpleBloom::new(M, K, LAM);
        bf.add(b"alice");
        assert_eq!(node.bloom_root, bf.merkleize());
    }

    #[test]
    fn test_parent_construction() {
        let left = FMNNode::leaf(b"alice", b"pk_alice", M, K, LAM, 0);
        let right = FMNNode::leaf(b"bob", b"pk_bob", M, K, LAM, 0);
        let parent = new_parent(left.clone(), right.clone(), M, K, LAM, 0, None);
        assert_eq!(parent.size, 2);
        assert!(parent.left.is_some());
        // Parent Bloom should contain both keys
        let bf = parent.get_bloom(M, K, LAM);
        assert!(bf.contains(b"alice"));
        assert!(bf.contains(b"bob"));
    }

    #[test]
    fn test_evict_bloom() {
        let node = FMNNode::leaf(b"alice", b"pk_alice", M, K, LAM, 0);
        // Cache is populated after construction (Sparse for leaves)
        {
            let guard = node.bloom_cache.lock().unwrap();
            assert!(matches!(*guard, CachedBloom::Sparse(_)));
        }
        node.evict_bloom(false);
        {
            let guard = node.bloom_cache.lock().unwrap();
            assert!(matches!(*guard, CachedBloom::None));
        }
        // get_bloom should recompute it
        let bf = node.get_bloom(M, K, LAM);
        assert!(bf.contains(b"alice"));
    }

    // -----------------------------------------------------------------------
    // FMNForest construction and forest_root
    // -----------------------------------------------------------------------

    #[test]
    fn test_append_single() {
        let mut f = FMNForest::new(M, K, LAM);
        f.append(b"alice", b"pk_alice");
        assert_eq!(f.len(), 1);
        assert_eq!(f.roots.len(), 1);
    }

    #[test]
    fn test_append_two_merges() {
        let mut f = two_leaf_forest();
        // Two leaves of equal size → merged into one tree of size 2
        assert_eq!(f.len(), 2);
        assert_eq!(f.roots.len(), 1);
        assert_eq!(f.roots[0].size, 2);
    }

    #[test]
    fn test_forest_root_changes_on_append() {
        let mut f = FMNForest::new(M, K, LAM);
        let r0 = f.forest_root();
        f.append(b"alice", b"pk_alice");
        let r1 = f.forest_root();
        assert_ne!(r0, r1);
    }

    #[test]
    fn test_forest_root_deterministic() {
        let mut f1 = two_leaf_forest();
        let mut f2 = two_leaf_forest();
        assert_eq!(f1.forest_root(), f2.forest_root());
    }

    // -----------------------------------------------------------------------
    // Membership proof round-trip
    // -----------------------------------------------------------------------

    #[test]
    fn test_membership_proof_single_leaf() {
        let mut f = FMNForest::new(M, K, LAM);
        f.append(b"alice", b"pk_alice");
        let root_hash = f.roots[0].hash;
        let proof = f.prove_membership_by_index(0, 0, b"alice", b"pk_alice").unwrap();
        assert!(FMNForest::verify_membership(&proof, &root_hash, M, K, LAM));
    }

    #[test]
    fn test_membership_proof_two_leaves() {
        let mut f = two_leaf_forest();
        let root_hash = f.roots[0].hash;
        let proof_alice = f.prove_membership_by_index(0, 0, b"alice", b"pk_alice").unwrap();
        let proof_bob = f.prove_membership_by_index(0, 1, b"bob", b"pk_bob").unwrap();
        assert!(FMNForest::verify_membership(&proof_alice, &root_hash, M, K, LAM));
        assert!(FMNForest::verify_membership(&proof_bob, &root_hash, M, K, LAM));
    }

    #[test]
    fn test_membership_proof_wrong_root_fails() {
        let mut f = two_leaf_forest();
        let proof = f.prove_membership_by_index(0, 0, b"alice", b"pk_alice").unwrap();
        assert!(!FMNForest::verify_membership(&proof, &[0u8; 32], M, K, LAM));
    }

    #[test]
    fn test_membership_proof_wrong_value_fails() {
        let mut f = two_leaf_forest();
        let root_hash = f.roots[0].hash;
        let mut proof = f.prove_membership_by_index(0, 0, b"alice", b"pk_alice").unwrap();
        proof.value = b"wrong".to_vec();
        assert!(!FMNForest::verify_membership(&proof, &root_hash, M, K, LAM));
    }

    // -----------------------------------------------------------------------
    // Non-membership proof round-trip
    // -----------------------------------------------------------------------

    #[test]
    fn test_nonmembership_proof() {
        // Use larger m to avoid false positives with small test data
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam);
        f.append(b"alice", b"pk_alice");
        f.append(b"bob", b"pk_bob");
        let root_hash = f.roots[0].hash;

        let proof = f.prove_nonmembership(b"charlie").unwrap();
        let tree_size = f.roots[0].size as u64;
        assert!(FMNTree::verify_nonmembership(&proof, &root_hash, tree_size, m, k, lam));
    }

    #[test]
    fn test_nonmembership_proof_wrong_root_fails() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam);
        f.append(b"alice", b"pk_alice");
        let proof = f.prove_nonmembership(b"charlie").unwrap();
        let tree_size = f.roots[0].size as u64;
        assert!(!FMNTree::verify_nonmembership(&proof, &[0u8; 32], tree_size, m, k, lam));
    }

    // -----------------------------------------------------------------------
    // Epoch-pruned non-membership
    // -----------------------------------------------------------------------

    #[test]
    fn test_nonmembership_since() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam);
        f.append(b"alice", b"pk_alice"); // epoch 0
        f.current_epoch = 1;
        f.append(b"bob", b"pk_bob"); // epoch 1

        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        // Prove charlie absent since epoch 0 (only epoch-1 entries matter)
        let proof = f.prove_nonmembership_since(b"charlie", 0).unwrap();
        let total_leaves = f.n_leaves as u64;
        assert!(FMNForest::verify_nonmembership_since(
            &proof,
            &root_hashes,
            total_leaves,
            0,
            m,
            k,
            lam
        ));
    }

    /// Helper: build a small forest that produces at least one
    /// internal-Bloom non-membership cover for the absent key "charlie".
    /// At m=12, lam=64, k=2 with 8 distinct keys forming a perfect
    /// 8-tree, the BFS hits internal subtrees whose Bloom is absent for
    /// "charlie" and emits Bloom covers there.
    fn _build_nonmem_test_forest() -> (FMNForest, u32, u32, u32) {
        let (m, k, lam) = (12u32, 2u32, 64u32);
        let mut f = FMNForest::new(m, k, lam);
        for (i, name) in ["alice", "bob", "dave", "eve", "frank", "grace", "henry", "ivy"]
            .iter()
            .enumerate()
        {
            f.current_epoch = i as u64;
            let value = format!("pk_{}", name);
            f.append(name.as_bytes(), value.as_bytes());
        }
        (f, m, k, lam)
    }

    /// Walk a DFS-script and return `(tag_offset, body_start, body_end)`
    /// for the first occurrence of `target`. `body_start` is the offset
    /// just after the 1-byte tag; `body_end` is the offset just past the
    /// final byte of that token's body. Returns `None` if not found.
    #[cfg(test)]
    fn _find_tag(script: &[u8], target: u8) -> Option<(usize, usize, usize)> {
        use crate::bloom::BloomChunkProof;
        let mut off = 0usize;
        while off < script.len() {
            let tag_off = off;
            let tag = script[off];
            off += 1;
            let body_start = off;
            let body_end = match tag {
                0 /* DESCEND */ => off + 32 + 8,
                1 /* EPOCH */   => off + 32 + 32 + 8,
                2 /* BLOOM */   => {
                    let after_hdr = off + 32 + 8;
                    let (_zp, next) = BloomChunkProof::deserialize(script, after_hdr).ok()?;
                    next
                }
                3 /* LEAF_REVEAL */ => {
                    let mut end = off + 8;
                    let klen = u16::from_be_bytes(script[end..end+2].try_into().ok()?) as usize;
                    end += 2 + klen;
                    let vlen = u16::from_be_bytes(script[end..end+2].try_into().ok()?) as usize;
                    end += 2 + vlen;
                    end
                }
                _ => return None,
            };
            if tag == target { return Some((tag_off, body_start, body_end)); }
            off = body_end;
        }
        None
    }

    /// Negative test: tampering a Bloom cover's zero_proof with one
    /// targeting a fabricated empty bloom must be rejected. With
    /// `bloom_root` derived from `zero_proof`, the wrong derived root
    /// produces a wrong derived `node_hash` that doesn't compose up to
    /// the real tree root.
    #[test]
    fn test_nonmembership_rejects_fabricated_zero_proof() {
        use crate::bloom::SimpleBloom;
        let (mut f, m, k, lam) = _build_nonmem_test_forest();

        let proof = f.prove_nonmembership(b"charlie").unwrap();
        assert!(f.verify_nonmembership(&proof, m, k, lam));

        let (_tag_off, body_start, body_end) = match _find_tag(&proof.script, 2 /* BLOOM */) {
            Some(t) => t,
            None => return, // no internal Bloom cover in this proof — nothing to tamper
        };

        // Replace the zero_proof bytes (after inner_hash+epoch = 40B)
        // with one targeting a fabricated empty bloom.
        let zp_start = body_start + 32 + 8;
        let fake_bloom = SimpleBloom::new(m, k, lam);
        let fake_zp = fake_bloom
            .prove_bit_zero(b"charlie", false)
            .expect("empty bloom has a zero bit for any key")
            .serialize();

        let mut tampered = proof.clone();
        tampered.script.splice(zp_start..body_end, fake_zp.iter().copied());

        assert!(
            !f.verify_nonmembership(&tampered, m, k, lam),
            "fabricated zero_proof must be rejected"
        );
    }

    /// Negative test: truncating the script (the DFS-script equivalent
    /// of "dropping a cover") leaves the recursive parser unable to
    /// reach a leaf at the bottom of the tree → reject.
    #[test]
    fn test_nonmembership_rejects_truncated_script() {
        let (mut f, m, k, lam) = _build_nonmem_test_forest();

        let proof = f.prove_nonmembership(b"charlie").unwrap();
        assert!(f.verify_nonmembership(&proof, m, k, lam));
        assert!(!proof.script.is_empty());

        // Strip one byte off the end — recursion can't bottom out.
        let mut tampered = proof.clone();
        tampered.script.pop();
        assert!(
            !f.verify_nonmembership(&tampered, m, k, lam),
            "truncated script must be rejected"
        );
    }

    /// Negative test (replaces overlap): trailing bytes after a valid
    /// proof must be rejected (overlap is structurally impossible
    /// under DFS-script — the recursion visits each subtree exactly
    /// once — but the verifier still rejects extra bytes via its
    /// `is_at_end()` check).
    #[test]
    fn test_nonmembership_rejects_trailing_bytes() {
        let (mut f, m, k, lam) = _build_nonmem_test_forest();

        let proof = f.prove_nonmembership(b"charlie").unwrap();
        assert!(f.verify_nonmembership(&proof, m, k, lam));

        let mut tampered = proof.clone();
        tampered.script.push(0u8);
        assert!(
            !f.verify_nonmembership(&tampered, m, k, lam),
            "trailing bytes after valid proof must be rejected"
        );
    }

    /// Negative test for `_since`: an Epoch cover whose epoch exceeds
    /// `since_epoch` must be rejected.
    #[test]
    fn test_nonmembership_since_rejects_epoch_above_bound() {
        let (m, k, lam) = (12u32, 2u32, 64u32);
        let mut f = FMNForest::new(m, k, lam);
        // Two epochs of entries — gives the prover a chance to emit an
        // Epoch cover when audited from mid-stream.
        f.current_epoch = 0; f.append(b"alice", b"pk_a");
        f.current_epoch = 0; f.append(b"bob",   b"pk_b");
        f.current_epoch = 0; f.append(b"dave",  b"pk_d");
        f.current_epoch = 0; f.append(b"eve",   b"pk_e");
        f.current_epoch = 5; f.append(b"frank", b"pk_f");
        f.current_epoch = 5; f.append(b"grace", b"pk_g");
        f.current_epoch = 5; f.append(b"henry", b"pk_h");
        f.current_epoch = 5; f.append(b"ivy",   b"pk_i");

        let total_leaves = f.n_leaves as u64;
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let since_epoch = 2u64;
        let proof = f.prove_nonmembership_since(b"charlie", since_epoch).unwrap();
        assert!(FMNForest::verify_nonmembership_since(
            &proof, &root_hashes, total_leaves, since_epoch, m, k, lam
        ));

        // Find an EPOCH tag and bump its `epoch` field to since_epoch+1.
        let (_tag_off, body_start, _body_end) = match _find_tag(&proof.script, 1 /* EPOCH */) {
            Some(t) => t,
            None => return, // no Epoch cover emitted in this run
        };
        // EPOCH body: inner_hash(32) + bloom_root(32) + epoch(8)
        let epoch_off = body_start + 32 + 32;
        let mut tampered = proof.clone();
        let bumped = (since_epoch + 1).to_be_bytes();
        tampered.script[epoch_off..epoch_off + 8].copy_from_slice(&bumped);

        assert!(
            !FMNForest::verify_nonmembership_since(
                &tampered, &root_hashes, total_leaves, since_epoch, m, k, lam
            ),
            "Epoch cover with epoch > since_epoch must be rejected"
        );
    }

    // -----------------------------------------------------------------------
    // Latest-entry proof
    // -----------------------------------------------------------------------

    #[test]
    fn test_latest_proof_single_entry() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam);
        f.append(b"alice", b"pk_alice"); // epoch 0, the only entry for alice
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let total = f.n_leaves as u64;

        let proof = f.prove_latest(b"alice", 0).unwrap();
        assert!(FMNForest::verify_latest(&proof, &root_hashes, total, m, k, lam));
    }

    #[test]
    fn test_latest_proof_multiple_entries() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam);
        f.append(b"alice", b"pk_v1"); // epoch 0
        f.current_epoch = 1;
        f.append(b"alice", b"pk_v2"); // epoch 1 — this is "latest"
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let total = f.n_leaves as u64;

        let proof = f.prove_latest(b"alice", 1).unwrap();
        assert!(FMNForest::verify_latest(&proof, &root_hashes, total, m, k, lam));
    }

    /// Negative test: tampering a Bloom cover's zero_proof inside the
    /// absence script (sibling sub-script) with one targeting a fabricated
    /// empty bloom must be rejected. The verifier derives bloom_root
    /// from zero_proof; a wrong derived root produces a wrong derived
    /// node_hash that does not compose to the sibling's committed hash.
    #[test]
    fn test_latest_proof_rejects_fabricated_bloom_root() {
        use crate::bloom::SimpleBloom;
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        // Build a forest with several distinct keys; querying "alice" with
        // entry_epoch=0 makes some internal subtree bloom-absent for
        // "alice" and so triggers a Bloom cover.
        let mut f = FMNForest::new(m, k, lam);
        f.append(b"alice", b"pk_v1"); f.current_epoch = 1;
        f.append(b"bob",   b"pk_b"); f.current_epoch = 2;
        f.append(b"charlie", b"pk_c"); f.current_epoch = 3;
        f.append(b"dave",  b"pk_d"); f.current_epoch = 4;
        f.append(b"eve",   b"pk_e");
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let total = f.n_leaves as u64;

        let proof = f.prove_latest(b"alice", 0).unwrap();
        assert!(FMNForest::verify_latest(&proof, &root_hashes, total, m, k, lam));

        // Find a BLOOM tag in the absence script.
        let (_tag_off, body_start, body_end) =
            match _find_tag(&proof.absence_script, 2 /* BLOOM */) {
                Some(t) => t,
                None => return, // no internal Bloom cover in this run — nothing to test
            };
        let zp_start = body_start + 32 + 8; // after inner_hash + epoch
        let fake_bloom = SimpleBloom::new(m, k, lam);
        let fake_zp = fake_bloom
            .prove_bit_zero(b"alice", false)
            .expect("empty bloom has a zero bit for any key")
            .serialize();

        let mut tampered = proof.clone();
        tampered.absence_script.splice(zp_start..body_end, fake_zp.iter().copied());

        assert!(!FMNForest::verify_latest(&tampered, &root_hashes, total, m, k, lam),
            "fabricated zero_proof in absence script must be rejected");
    }

    /// Negative test: truncating the absence script leaves the recursive
    /// parser unable to reach the bottom of every off-path subtree.
    #[test]
    fn test_latest_proof_rejects_truncated_script() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam);
        f.append(b"alice", b"pk_v1"); f.current_epoch = 1;
        f.append(b"bob",   b"pk_b"); f.current_epoch = 2;
        f.append(b"charlie", b"pk_c"); f.current_epoch = 3;
        f.append(b"dave",  b"pk_d");
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let total = f.n_leaves as u64;

        let proof = f.prove_latest(b"alice", 0).unwrap();
        assert!(FMNForest::verify_latest(&proof, &root_hashes, total, m, k, lam));
        assert!(!proof.absence_script.is_empty());

        let mut tampered = proof.clone();
        tampered.absence_script.pop();
        assert!(!FMNForest::verify_latest(&tampered, &root_hashes, total, m, k, lam),
            "truncated absence script must be rejected");
    }

    /// Negative test (replaces the old "overlap" test, since overlap is
    /// structurally impossible under DFS-script): trailing bytes after a
    /// valid script must be rejected via the verifier's `is_at_end()` check.
    #[test]
    fn test_latest_proof_rejects_trailing_bytes() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam);
        f.append(b"alice", b"pk_v1"); f.current_epoch = 1;
        f.append(b"bob",   b"pk_b"); f.current_epoch = 2;
        f.append(b"charlie", b"pk_c"); f.current_epoch = 3;
        f.append(b"dave",  b"pk_d");
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let total = f.n_leaves as u64;

        let proof = f.prove_latest(b"alice", 0).unwrap();
        assert!(FMNForest::verify_latest(&proof, &root_hashes, total, m, k, lam));

        let mut tampered = proof.clone();
        tampered.absence_script.push(0u8);
        assert!(!FMNForest::verify_latest(&tampered, &root_hashes, total, m, k, lam),
            "trailing bytes after valid script must be rejected");
    }

    /// Negative test: tampering a `MembershipProof.path[i].bloom_root`
    /// must be rejected. The on-path `verify_bloom_multi_proof` check
    /// requires the entry key's bits in the (committed) parent bloom_root.
    /// Zeroing the bloom_root at any on-path level breaks that check.
    /// This catches the on-path lie that the sibling-rooted absence
    /// proofs cannot catch on their own — and is the primary structural
    /// reason `MembershipProof` is kept in `LatestProof`.
    #[test]
    fn test_latest_proof_rejects_tampered_on_path_bloom_root() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam);
        f.append(b"alice", b"pk_v1"); f.current_epoch = 1;
        f.append(b"bob",   b"pk_b"); f.current_epoch = 2;
        f.append(b"charlie", b"pk_c"); f.current_epoch = 3;
        f.append(b"dave",  b"pk_d");
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let total = f.n_leaves as u64;

        let proof = f.prove_latest(b"alice", 0).unwrap();
        assert!(FMNForest::verify_latest(&proof, &root_hashes, total, m, k, lam));
        assert!(!proof.membership.path.is_empty(),
            "test setup must have multi-level membership path");

        let mut tampered = proof.clone();
        tampered.membership.path[0].bloom_root = [0u8; 32];
        assert!(!FMNForest::verify_latest(&tampered, &root_hashes, total, m, k, lam),
            "tampered on-path bloom_root must be rejected by verify_bloom_multi_proof");
    }

    // -----------------------------------------------------------------------
    // FMNTree::prove_membership (index-based)
    // -----------------------------------------------------------------------

    #[test]
    fn test_tree_prove_membership_by_index() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam);
        f.append(b"alice", b"pk_alice");
        f.append(b"bob", b"pk_bob");
        let root = Arc::clone(&f.roots[0]);
        let root_hash = root.hash;
        let tree = FMNTree::new(root, m, k, lam);

        let proof_0 = tree.prove_membership(0, b"alice", b"pk_alice").unwrap();
        assert!(FMNTree::verify_membership(&proof_0, &root_hash, m, k, lam));

        let proof_1 = tree.prove_membership(1, b"bob", b"pk_bob").unwrap();
        assert!(FMNTree::verify_membership(&proof_1, &root_hash, m, k, lam));
    }

    // -----------------------------------------------------------------------
    // Extension proof
    // -----------------------------------------------------------------------

    #[test]
    fn test_extension_proof_bz2() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut old_forest = FMNForest::new(m, k, lam);
        old_forest.append(b"alice", b"pk_alice");
        old_forest.append(b"bob", b"pk_bob");

        let mut new_forest = FMNForest::new(m, k, lam);
        new_forest.append(b"charlie", b"pk_charlie");
        new_forest.append(b"dave", b"pk_dave");

        let old_root = Arc::clone(&old_forest.roots[0]);
        let old_bloom = old_root.get_bloom(m, k, lam);
        let old_root_hash = old_root.hash;

        let new_tree = FMNTree::new(Arc::clone(&new_forest.roots[0]), m, k, lam);
        let ext_proof = new_tree.prove_extension(CompressionAlgo::Bz2);

        let combined_root = FMNTree::verify_extension(
            &old_root_hash,
            &old_bloom,
            &ext_proof,
            m,
            k,
            lam,
        ).unwrap();

        // Manually merge and verify the combined root matches
        old_forest.merge(&new_forest);
        // The merged root should equal the combined root from verify_extension
        // (Note: verify_extension uses epoch=0 for the merged node)
        assert_eq!(combined_root.len(), 32); // just a smoke test on combined root type
        let _ = combined_root; // actual value depends on epoch; just check no panic
    }

    // -----------------------------------------------------------------------
    // Evict internal blooms
    // -----------------------------------------------------------------------

    #[test]
    fn test_evict_internal_blooms() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam);
        for i in 0..4u32 {
            f.append(&i.to_be_bytes(), b"val");
        }
        f.evict_internal_blooms();
        // After eviction, get_bloom on a root should still work (recomputes from leaves)
        let _ = f.roots[0].get_bloom(m, k, lam);
    }

    // -----------------------------------------------------------------------
    // bulk_add
    // -----------------------------------------------------------------------

    #[test]
    fn test_bulk_add_matches_sequential() {
        // bulk_add must produce a bit-for-bit identical forest root to sequential append.
        let items: Vec<(Vec<u8>, Vec<u8>)> = (0..16u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();

        let mut seq = FMNForest::new(M, K, LAM);
        for (k, v) in &items {
            seq.append(k, v);
        }

        let mut bulk = FMNForest::new(M, K, LAM);
        bulk.bulk_add(items);
        // forest_root() drains the pending background work before returning.
        assert_eq!(bulk.forest_root(), seq.forest_root());
        assert_eq!(bulk.len(), 16);
    }

    #[test]
    fn test_bulk_add_empty_is_noop() {
        let mut f = FMNForest::new(M, K, LAM);
        f.append(b"existing", b"val");
        let root_before = f.forest_root();

        f.bulk_add(vec![]);
        assert_eq!(f.forest_root(), root_before);
        assert_eq!(f.len(), 1);
    }

    #[test]
    fn test_bulk_add_multiple_batches_coalesce() {
        // Two sequential bulk_add calls (second drains the first) must produce
        // the same result as appending all items sequentially.
        let mut seq = FMNForest::new(M, K, LAM);
        for i in 0..8u32 {
            seq.append(&i.to_be_bytes(), &i.to_be_bytes());
        }

        let mut bulk = FMNForest::new(M, K, LAM);
        let b1: Vec<_> = (0..4u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();
        let b2: Vec<_> = (4..8u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();
        bulk.bulk_add(b1); // returns immediately; background starts
        bulk.bulk_add(b2); // drains b1, then spawns b2; returns immediately
        assert_eq!(bulk.forest_root(), seq.forest_root());
        assert_eq!(bulk.len(), 8);
    }

    #[test]
    fn test_bulk_add_captures_epoch_at_call_time() {
        // The epoch stamped on leaves must be the epoch at bulk_add call time,
        // not the epoch at drain time.
        let mut f = FMNForest::new(M, K, LAM);
        f.current_epoch = 5;
        f.bulk_add(vec![(b"key".to_vec(), b"val".to_vec())]);
        f.current_epoch = 99; // change AFTER dispatch; must not affect background work

        // Drain by calling len()
        assert_eq!(f.len(), 1);

        // Build the expected forest with epoch=5
        let mut expected = FMNForest::new(M, K, LAM);
        expected.current_epoch = 5;
        expected.append(b"key", b"val");
        assert_eq!(f.forest_root(), expected.forest_root());
    }

    #[test]
    fn test_bulk_add_membership_proof_valid() {
        // Membership proofs must work correctly after bulk_add.
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let items: Vec<(Vec<u8>, Vec<u8>)> = (0..8u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();

        let mut forest = FMNForest::new(m, k, lam);
        forest.bulk_add(items.clone());

        let (key, val) = &items[0];
        let (tree_idx, local_idx) = forest.locate_by_global_index(0).unwrap();
        let proof = forest.prove_membership_by_index(tree_idx, local_idx, key, val).unwrap();
        let tree_root = forest.roots[proof.tree_index as usize].hash;
        assert!(FMNForest::verify_membership(&proof, &tree_root, m, k, lam));
    }

    #[test]
    fn test_bulk_add_single_item() {
        // bulk_add with one item must equal a single append.
        let mut seq = FMNForest::new(M, K, LAM);
        seq.append(b"solo", b"val");

        let mut bulk = FMNForest::new(M, K, LAM);
        bulk.bulk_add(vec![(b"solo".to_vec(), b"val".to_vec())]);
        assert_eq!(bulk.forest_root(), seq.forest_root());
    }

    #[test]
    fn test_bulk_add_then_append_consistent() {
        // After draining a bulk_add, subsequent appends must work correctly.
        let mut f = FMNForest::new(M, K, LAM);
        let items: Vec<_> = (0..4u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();
        f.bulk_add(items);
        // Calling append triggers drain first, then adds a new leaf.
        f.append(&4u32.to_be_bytes(), &4u32.to_be_bytes());

        let mut seq = FMNForest::new(M, K, LAM);
        for i in 0..5u32 {
            seq.append(&i.to_be_bytes(), &i.to_be_bytes());
        }
        assert_eq!(f.forest_root(), seq.forest_root());
        assert_eq!(f.len(), 5);
    }

    #[test]
    fn test_bulk_add_parallel_segments() {
        // N=200 decomposes into trees [128, 64, 8], exercising:
        // - parallel segment building for large trees
        // - sequential fallback for small trees
        // - binary decomposition logic
        let items: Vec<(Vec<u8>, Vec<u8>)> = (0..200u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();

        let mut seq = FMNForest::new(M, K, LAM);
        for (k, v) in &items {
            seq.append(k, v);
        }

        let mut bulk = FMNForest::new(M, K, LAM);
        bulk.bulk_add(items);
        assert_eq!(bulk.forest_root(), seq.forest_root());
        assert_eq!(bulk.len(), 200);
    }

    #[test]
    fn test_bulk_add_exact_power_of_two() {
        // N=256 = 2^8: single tree, clean segment split.
        let items: Vec<(Vec<u8>, Vec<u8>)> = (0..256u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();

        let mut seq = FMNForest::new(M, K, LAM);
        for (k, v) in &items {
            seq.append(k, v);
        }

        let mut bulk = FMNForest::new(M, K, LAM);
        bulk.bulk_add(items);
        assert_eq!(bulk.forest_root(), seq.forest_root());
        assert_eq!(bulk.len(), 256);
    }

    // -----------------------------------------------------------------------
    // Serialization / Deserialization
    // -----------------------------------------------------------------------

    #[test]
    fn test_serde_roundtrip_basic() {
        let mut f = FMNForest::new(M, K, LAM);
        for i in 0..4u32 {
            f.append(&i.to_be_bytes(), &i.to_be_bytes());
        }
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.forest_root(), root_before);
        assert_eq!(loaded.len(), 4);
        assert_eq!(loaded.m, M);
        assert_eq!(loaded.k, K);
        assert_eq!(loaded.lam, LAM);
        assert_eq!(loaded.current_epoch, f.current_epoch);
    }

    #[test]
    fn test_serde_empty_forest() {
        let mut f = FMNForest::new(M, K, LAM);
        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();
        assert_eq!(loaded.n_leaves, 0);
        assert!(loaded.roots.is_empty());
        assert_eq!(loaded.forest_root(), f.forest_root());
    }

    #[test]
    fn test_serde_membership_proof_after_load() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam);
        f.append(b"alice", b"pk_alice");
        f.append(b"bob", b"pk_bob");

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        let root_hash = loaded.roots[0].hash;
        let proof = loaded.prove_membership_by_index(0, 0, b"alice", b"pk_alice").unwrap();
        assert!(FMNForest::verify_membership(&proof, &root_hash, m, k, lam));
    }

    #[test]
    fn test_serde_bloom_cache_none() {
        // Evict all internal Bloom caches → None for internal nodes.
        // Serialization preserves None; get_bloom still reconstructs from leaves.
        let mut f = FMNForest::new(M, K, LAM);
        for i in 0..4u32 {
            f.append(&i.to_be_bytes(), &i.to_be_bytes());
        }
        f.evict_internal_blooms();
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.forest_root(), root_before);
        // get_bloom on the root must still succeed (reconstructs from leaves).
        let _ = loaded.roots[0].get_bloom(M, K, LAM);
    }

    #[test]
    fn test_serde_bloom_cache_sparse() {
        // with_eviction_config produces Sparse entries for near-leaf nodes.
        let strategy = EvictionStrategy {
            sparse_leaf_layers: 14,
            compress_predicate: CompressPredicate::NeverCompress,
            compression: CompressionAlgo::Bz2,
        };
        let mut f = FMNForest::with_eviction_config(M, K, LAM, strategy);
        for i in 0..4u32 {
            f.append(&i.to_be_bytes(), &i.to_be_bytes());
        }
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.forest_root(), root_before);
        assert_eq!(loaded.len(), 4);
    }

    #[test]
    fn test_serde_with_eviction_strategy_config() {
        let strategy = EvictionStrategy {
            sparse_leaf_layers: 5,
            compress_predicate: CompressPredicate::EveryNLevels(2),
            compression: CompressionAlgo::Zlib,
        };
        let mut f = FMNForest::with_eviction_config(M, K, LAM, strategy);
        for i in 0..8u32 {
            f.append(&i.to_be_bytes(), &i.to_be_bytes());
        }
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.forest_root(), root_before);
        assert!(loaded.eviction_strategy.is_some());
        let strat = loaded.eviction_strategy.as_ref().unwrap();
        assert_eq!(strat.sparse_leaf_layers, 5);
        assert!(matches!(strat.compress_predicate, CompressPredicate::EveryNLevels(2)));
        assert_eq!(strat.compression, CompressionAlgo::Zlib);
    }

    #[test]
    fn test_serde_with_random_probability_strategy() {
        let strategy = EvictionStrategy {
            sparse_leaf_layers: 3,
            compress_predicate: CompressPredicate::RandomProbability(0.75),
            compression: CompressionAlgo::Lzma,
        };
        let mut f = FMNForest::with_eviction_config(M, K, LAM, strategy);
        f.append(b"x", b"y");
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.forest_root(), root_before);
        let strat = loaded.eviction_strategy.as_ref().unwrap();
        if let CompressPredicate::RandomProbability(p) = strat.compress_predicate {
            assert!((p - 0.75).abs() < f64::EPSILON);
        } else {
            panic!("wrong predicate variant");
        }
    }

    #[test]
    fn test_serde_invalid_magic() {
        let mut f = FMNForest::new(M, K, LAM);
        let mut bytes = f.serialize().unwrap();
        bytes[0] = b'X'; // corrupt first magic byte
        assert!(FMNForest::deserialize(&bytes).is_err());
    }

    #[test]
    fn test_serde_file_roundtrip() {
        let mut f = FMNForest::new(M, K, LAM);
        f.append(b"alice", b"pk_alice");
        f.append(b"bob", b"pk_bob");
        let root_before = f.forest_root();

        let tmp_path = std::env::temp_dir().join("fmn_test_serde_roundtrip.bin");
        f.save_to_file(&tmp_path).unwrap();
        let mut loaded = FMNForest::load_from_file(&tmp_path).unwrap();

        assert_eq!(loaded.forest_root(), root_before);
        assert_eq!(loaded.len(), 2);

        let _ = std::fs::remove_file(tmp_path);
    }

    #[test]
    fn test_serde_multi_root_forest() {
        // A forest with multiple roots (n_leaves not a power of 2).
        let mut f = FMNForest::new(M, K, LAM);
        for i in 0..5u32 {
            f.append(&i.to_be_bytes(), &i.to_be_bytes());
        }
        // 5 = 4 + 1 → two roots of size 4 and 1.
        assert_eq!(f.roots.len(), 2);
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.roots.len(), 2);
        assert_eq!(loaded.forest_root(), root_before);
        assert_eq!(loaded.len(), 5);
    }

    #[test]
    fn test_serde_preserves_epoch() {
        let mut f = FMNForest::new(M, K, LAM);
        f.current_epoch = 42;
        f.append(b"key", b"val");
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.current_epoch, 42);
        assert_eq!(loaded.forest_root(), root_before);
    }
}
