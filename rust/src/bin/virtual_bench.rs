//! Virtual Forest Benchmarking
//!
//! Generates proofs for forests far larger than can be physically built,
//! using JIT (just-in-time) node computation. Only the nodes on the proof
//! path are materialized; siblings get dummy hashes. Verification uses the
//! real verification interfaces from `merkle_bloom`.
//!
//! Usage:
//!   cargo run --bin virtual_bench --release -- [OPTIONS]

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::File;
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// When true, log a per-batch summary of cross_cache behavior to stderr.
/// Enabled via the `--cache-diag` CLI flag.
static CACHE_DIAG: AtomicBool = AtomicBool::new(false);
use std::time::Instant;

use rayon::prelude::*;


use merkle_bloom::bloom::{
    bloom_hashes, bloom_hashes_array, combine_or_sparse, one_subtree_hash, SimpleBloom,
};
use merkle_bloom::proofs::{
    CompressedBloom, LatestProof, MembershipLevel, MembershipProof, NonMembershipProof,
    ScriptWriter,
};
use merkle_bloom::{
    h3, h4, FMNForest, INNER_HASH_PREFIX, LEAF_PREFIX, NODE_PREFIX,
};

// ============================================================================
// PRF-based leaf generation
// ============================================================================

struct LeafGen {
    seed: [u8; 32],
}

impl LeafGen {
    fn new(seed: [u8; 32]) -> Self {
        Self { seed }
    }

    /// Derive (key, value) for the leaf at global position `index`.
    fn leaf(&self, index: u64) -> (Vec<u8>, Vec<u8>) {
        let mut key_input = Vec::with_capacity(4 + 8);
        key_input.extend_from_slice(b"key\0");
        key_input.extend_from_slice(&index.to_be_bytes());
        let key_hash = blake3::keyed_hash(&self.seed, &key_input);
        let key = key_hash.as_bytes()[..16].to_vec();

        let mut val_input = Vec::with_capacity(4 + 8);
        val_input.extend_from_slice(b"val\0");
        val_input.extend_from_slice(&index.to_be_bytes());
        let val_hash = blake3::keyed_hash(&self.seed, &val_input);
        let value = val_hash.as_bytes().to_vec();

        (key, value)
    }

    /// Derive only the key for a leaf (skips value derivation).
    fn leaf_key_only(&self, index: u64) -> [u8; 16] {
        let mut buf = [0u8; 12]; // "key\0" + 8-byte index
        buf[..4].copy_from_slice(b"key\0");
        buf[4..].copy_from_slice(&index.to_be_bytes());
        let key_hash = blake3::keyed_hash(&self.seed, &buf);
        let mut key = [0u8; 16];
        key.copy_from_slice(&key_hash.as_bytes()[..16]);
        key
    }

    /// Derive a dummy 32-byte hash for a virtual node identified by
    /// (tree_base, level, position_at_level).
    fn dummy_hash(&self, tree_base: u64, level: u32, pos: u64) -> [u8; 32] {
        let mut input = Vec::with_capacity(5 + 8 + 4 + 8);
        input.extend_from_slice(b"dumm\0");
        input.extend_from_slice(&tree_base.to_be_bytes());
        input.extend_from_slice(&level.to_be_bytes());
        input.extend_from_slice(&pos.to_be_bytes());
        *blake3::keyed_hash(&self.seed, &input).as_bytes()
    }

    /// Opaque PRF-derived bloom_root for epoch-cover nodes. The verifier does
    /// not check this against any real bloom for CoverType::Epoch; any
    /// deterministic value works, as long as the prover uses the same value
    /// in compute_node_hash. Using a PRF (not zeros) avoids leaking proof
    /// structure and collisions with legitimate hashes.
    fn dummy_bloom_root(&self, tree_base: u64, level: u32, pos: u64) -> [u8; 32] {
        let mut input = Vec::with_capacity(5 + 8 + 4 + 8);
        input.extend_from_slice(b"dbr\0\0");
        input.extend_from_slice(&tree_base.to_be_bytes());
        input.extend_from_slice(&level.to_be_bytes());
        input.extend_from_slice(&pos.to_be_bytes());
        *blake3::keyed_hash(&self.seed, &input).as_bytes()
    }

    /// Generate an absent key (guaranteed not in the leaf set if the leaf set
    /// uses the "key\0" domain).
    fn absent_key(&self, probe_idx: u64) -> Vec<u8> {
        let mut input = Vec::with_capacity(8 + 8);
        input.extend_from_slice(b"absent\0\0");
        input.extend_from_slice(&probe_idx.to_be_bytes());
        let h = blake3::keyed_hash(&self.seed, &input);
        h.as_bytes()[..16].to_vec()
    }
}

// ============================================================================
// Virtual forest configuration
// ============================================================================

/// Per-sweep "planted" leaves: global leaf index → overriding key.
/// Used by the shared-labels bench scheme, where the same set of fixed
/// keys K₁..K_N is planted at a different set of positions each sweep.
/// Absent (`None`) for all non-shared-labels runs.
type SwapMap = HashMap<u64, [u8; 16]>;

#[derive(Clone)]
struct VirtualForestConfig {
    n_leaves: u64,
    m: u32,
    k: u32,
    lam: u32,
    seed: [u8; 32],
    n_epochs: u64,
    update_rate: f64,
    /// Optional per-sweep label overrides.  When Some, `leaf_key_only` and
    /// `leaf_key_value` return the overriding key for planted positions.
    /// The value field of planted leaves is left as the PRF-derived value
    /// (we only swap keys, not values — simplifies downstream).
    swaps: Option<Arc<SwapMap>>,
}

impl VirtualForestConfig {
    fn leaf_gen(&self) -> LeafGen {
        LeafGen::new(self.seed)
    }

    /// MMR decomposition: sizes of perfect binary trees (largest first).
    fn tree_sizes(&self) -> Vec<u64> {
        let mut sizes = Vec::new();
        for bit in (0..64).rev() {
            if self.n_leaves & (1u64 << bit) != 0 {
                sizes.push(1u64 << bit);
            }
        }
        sizes
    }

    /// Return (tree_index, tree_base_offset, tree_size, local_index) for a
    /// global leaf index.
    fn locate_leaf(&self, global_idx: u64) -> (usize, u64, u64, u64) {
        let mut offset = 0u64;
        for (i, &sz) in self.tree_sizes().iter().enumerate() {
            if global_idx < offset + sz {
                return (i, offset, sz, global_idx - offset);
            }
            offset += sz;
        }
        panic!("global_idx {} out of range (n_leaves={})", global_idx, self.n_leaves);
    }

    /// Epoch for a given global leaf index.
    /// Simple model: leaves in sequential blocks per epoch, with update_rate
    /// fraction of each epoch's entries reusing keys from epoch 0.
    fn leaf_epoch(&self, global_idx: u64) -> u64 {
        if self.n_epochs == 0 {
            return 0;
        }
        let leaves_per_epoch = self.n_leaves / self.n_epochs;
        let epoch = global_idx / leaves_per_epoch;
        epoch.min(self.n_epochs - 1)
    }

    /// For a leaf at `global_idx`, return the key to use. If update_rate > 0
    /// and this leaf is in a later epoch, it may reuse a key from epoch 0.
    /// If swaps are active and this index is planted, the overriding key
    /// replaces the PRF-derived one (value stays PRF-derived).
    fn leaf_key_value(&self, global_idx: u64) -> (Vec<u8>, Vec<u8>, u64) {
        let gen = self.leaf_gen();
        let epoch = self.leaf_epoch(global_idx);

        // Check for planted-key override first.  Value stays PRF-derived.
        if let Some(ref swaps) = self.swaps {
            if let Some(overriding_key) = swaps.get(&global_idx) {
                let (_, value) = gen.leaf(global_idx);
                return (overriding_key.to_vec(), value, epoch);
            }
        }

        if epoch > 0 && self.update_rate > 0.0 {
            // Deterministically decide if this leaf is an update
            let mut update_input = Vec::with_capacity(8 + 8);
            update_input.extend_from_slice(b"upd\0");
            update_input.extend_from_slice(&global_idx.to_be_bytes());
            let h = blake3::keyed_hash(&self.seed, &update_input);
            let r = u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap()) as f64
                / u64::MAX as f64;
            if r < self.update_rate {
                // Reuse a key from epoch 0
                let leaves_per_epoch = self.n_leaves / self.n_epochs;
                let epoch_start = epoch * leaves_per_epoch;
                let orig_idx = global_idx - epoch_start;
                let (key, _) = gen.leaf(orig_idx);
                let (_, value) = gen.leaf(global_idx); // fresh value
                return (key, value, epoch);
            }
        }
        let (key, value) = gen.leaf(global_idx);
        (key, value, epoch)
    }

    /// Key-only variant of leaf_key_value — skips value derivation.
    fn leaf_key_only(&self, global_idx: u64) -> [u8; 16] {
        // Planted-key override takes precedence over PRF derivation.
        if let Some(ref swaps) = self.swaps {
            if let Some(overriding_key) = swaps.get(&global_idx) {
                return *overriding_key;
            }
        }

        let gen = self.leaf_gen();
        let epoch = self.leaf_epoch(global_idx);
        if epoch > 0 && self.update_rate > 0.0 {
            let mut update_input = [0u8; 12];
            update_input[..4].copy_from_slice(b"upd\0");
            update_input[4..].copy_from_slice(&global_idx.to_be_bytes());
            let h = blake3::keyed_hash(&self.seed, &update_input);
            let r = u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap()) as f64
                / u64::MAX as f64;
            if r < self.update_rate {
                let leaves_per_epoch = self.n_leaves / self.n_epochs;
                let epoch_start = epoch * leaves_per_epoch;
                let orig_idx = global_idx - epoch_start;
                return gen.leaf_key_only(orig_idx);
            }
        }
        gen.leaf_key_only(global_idx)
    }

    /// True if any planted-swap position lies in `[base, base+size)`.
    /// O(|swaps|) in the worst case; swaps are small (N ~= suite.probes),
    /// so this is effectively O(1).
    fn subtree_has_swap(&self, base: u64, size: u64) -> bool {
        if let Some(ref swaps) = self.swaps {
            let end = base.saturating_add(size);
            swaps.keys().any(|&p| p >= base && p < end)
        } else {
            false
        }
    }

    /// Compute the max epoch for a subtree covering global leaves [base..base+size).
    fn subtree_epoch(&self, base: u64, size: u64) -> u64 {
        if self.n_epochs == 0 {
            return 0;
        }
        // The max epoch in range [base..base+size) is the epoch of the last leaf
        self.leaf_epoch(base + size - 1)
    }
}

// ============================================================================
// Shared-labels bench: fixed K_i and per-sweep plant positions
// ============================================================================

/// Derive the i-th fixed label K_i for the shared-labels bench.
/// Deterministic in (seed, i).
fn derive_shared_label(seed: &[u8; 32], i: usize) -> [u8; 16] {
    let mut input = [0u8; 20];
    input[..4].copy_from_slice(b"fxk\0");
    input[4..12].copy_from_slice(&(i as u64).to_be_bytes());
    let h = blake3::keyed_hash(seed, &input);
    let mut key = [0u8; 16];
    key.copy_from_slice(&h.as_bytes()[..16]);
    key
}

/// Derive the i-th plant position for sweep s — a global leaf index within
/// the target epoch's leaf range.  Deterministic in (seed, sweep_idx, i).
fn derive_plant_position(
    seed: &[u8; 32],
    sweep_idx: usize,
    i: usize,
    target_epoch: u64,
    leaves_per_epoch: u64,
    epoch_width_or_cap: u64,
) -> u64 {
    let mut input = [0u8; 24];
    input[..4].copy_from_slice(b"fxp\0");
    input[4..12].copy_from_slice(&(sweep_idx as u64).to_be_bytes());
    input[12..20].copy_from_slice(&(i as u64).to_be_bytes());
    let h = blake3::keyed_hash(seed, &input);
    let offset = u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap()) % epoch_width_or_cap;
    target_epoch * leaves_per_epoch + offset
}

/// Build the per-sweep SwapMap: { plant_position_i -> K_i }.  `n_probes`
/// controls how many labels are planted (same value as suite.probes, also
/// the number of probes per sweep).
fn build_sweep_swaps(
    seed: &[u8; 32],
    sweep_idx: usize,
    target_epoch: u64,
    leaves_per_epoch: u64,
    n_probes: usize,
    n_leaves_total: u64,
) -> (SwapMap, Vec<u64>) {
    // The epoch's usable leaf range.  `leaves_per_epoch` can slightly overrun
    // the last epoch; cap at total.
    let epoch_start = target_epoch * leaves_per_epoch;
    let epoch_end = std::cmp::min(epoch_start.saturating_add(leaves_per_epoch), n_leaves_total);
    let width = epoch_end.saturating_sub(epoch_start).max(1);

    let mut swaps: SwapMap = HashMap::with_capacity(n_probes);
    let mut positions: Vec<u64> = Vec::with_capacity(n_probes);
    for i in 0..n_probes {
        // Reject collisions so each probe has a distinct position.  With
        // n_probes << width this terminates fast.
        let mut attempt = i;
        let pos = loop {
            let p = derive_plant_position(seed, sweep_idx, attempt, target_epoch, leaves_per_epoch, width);
            if !swaps.contains_key(&p) { break p; }
            attempt += 1024;  // keep searching with a disjoint hash input
        };
        let key = derive_shared_label(seed, i);
        swaps.insert(pos, key);
        positions.push(pos);
    }
    (swaps, positions)
}

// ============================================================================
// Bloom computation helpers
// ============================================================================

/// Compute the sparse bloom indices for all leaves in [base..base+count).
fn compute_bloom_sparse(
    config: &VirtualForestConfig,
    base: u64,
    count: u64,
) -> Vec<u32> {
    let mut all_indices: Vec<u32> = Vec::with_capacity(count as usize * config.k as usize);
    for i in 0..count {
        let key = config.leaf_key_only(base + i);
        let positions = bloom_hashes_array::<4>(&key, config.m, config.k);
        for &p in &positions[..config.k as usize] {
            all_indices.push(p as u32);
        }
    }
    all_indices.sort_unstable();
    all_indices.dedup();
    all_indices
}

/// Build a dense bloom in parallel, then extract sorted sparse indices.
/// Much faster than compute_bloom_sparse for large trees: avoids sorting O(n*k) entries
/// by setting bits directly in per-thread blooms, OR-ing them together, then scanning bits.
/// Parallel dense bloom computation returning only the SimpleBloom (no index
/// extraction).  Use this in paths where the caller only needs the dense bloom
/// and would discard the indices anyway.
///
/// When called from within a Rayon worker (e.g. inside `latest_recurse` which
/// is dispatched via the probe par_iter), we fall back to a serial scan.
/// Nested Rayon parallelism here would otherwise deadlock: the probe-level
/// workers hold per-key slot mutexes in `BatchCache::get_or_compute`, so the
/// nested tasks spawned by this function can't be stolen by any free worker,
/// and the enclosing thread ends up sleeping in Rayon's scheduler waiting for
/// work that never runs. Going serial when we're already under a Rayon worker
/// preserves forward progress at the cost of in-compute parallelism (which
/// would be contended anyway).
fn compute_bloom_dense_par_no_indices(
    config: &VirtualForestConfig,
    base: u64,
    count: u64,
) -> SimpleBloom {
    if rayon::current_thread_index().is_some() {
        return compute_bloom_dense_serial(config, base, count);
    }
    let chunk_size = 4096u64;
    let n_chunks = (count + chunk_size - 1) / chunk_size;
    (0..n_chunks).into_par_iter()
        .fold(
            || SimpleBloom::new(config.m, config.k, config.lam),
            |mut bloom, c| {
                let start = c * chunk_size;
                let end = (start + chunk_size).min(count);
                for i in start..end {
                    let key = config.leaf_key_only(base + i);
                    let positions = bloom_hashes_array::<4>(&key, config.m, config.k);
                    for &p in &positions[..config.k as usize] {
                        let idx = p as usize;
                        bloom.bits[idx / 8] |= 1 << (idx % 8);
                    }
                }
                bloom
            },
        )
        .reduce(
            || SimpleBloom::new(config.m, config.k, config.lam),
            |mut a, b| { a.combine_or_into(&b); a },
        )
}

/// Serial equivalent of `compute_bloom_dense_par_no_indices`, safe to call
/// from within a Rayon worker (no nested parallelism).
fn compute_bloom_dense_serial(
    config: &VirtualForestConfig,
    base: u64,
    count: u64,
) -> SimpleBloom {
    let mut bloom = SimpleBloom::new(config.m, config.k, config.lam);
    for i in 0..count {
        let key = config.leaf_key_only(base + i);
        let positions = bloom_hashes_array::<4>(&key, config.m, config.k);
        for &p in &positions[..config.k as usize] {
            let idx = p as usize;
            bloom.bits[idx / 8] |= 1 << (idx % 8);
        }
    }
    bloom
}

fn compute_bloom_dense_par(
    config: &VirtualForestConfig,
    base: u64,
    count: u64,
) -> (SimpleBloom, Vec<u32>) {
    let chunk_size = 4096u64;
    let n_chunks = (count + chunk_size - 1) / chunk_size;

    // Each thread builds a local dense bloom, then OR them together
    let merged: SimpleBloom = (0..n_chunks).into_par_iter()
        .fold(
            || SimpleBloom::new(config.m, config.k, config.lam),
            |mut bloom, c| {
                let start = c * chunk_size;
                let end = (start + chunk_size).min(count);
                for i in start..end {
                    let key = config.leaf_key_only(base + i);
                    let positions = bloom_hashes_array::<4>(&key, config.m, config.k);
                    for &p in &positions[..config.k as usize] {
                        let idx = p as usize;
                        bloom.bits[idx / 8] |= 1 << (idx % 8);
                    }
                }
                bloom
            },
        )
        .reduce(
            || SimpleBloom::new(config.m, config.k, config.lam),
            |mut a, b| { a.combine_or_into(&b); a },
        );

    // Extract sorted indices by scanning bits — O(2^m), much faster than sorting O(n*k)
    let mut indices = Vec::new();
    for (byte_idx, &byte) in merged.bits.iter().enumerate() {
        if byte == 0 { continue; }
        for bit in 0..8u32 {
            if byte & (1 << bit) != 0 {
                indices.push((byte_idx as u32) * 8 + bit);
            }
        }
    }

    (merged, indices)
}

/// Compute bloom sparse indices, simultaneously accumulating child blooms
/// for levels down to `cache_depth` below the current node.
/// Returns (this_node_indices, Vec of child-level bloom index lists).
///
/// `cache_depth` is how many levels below to also accumulate.
/// The returned Vec has `cache_depth` entries, each being a Vec of sparse
/// index Vecs for the 2^level nodes at that depth.
#[allow(dead_code)]
fn compute_bloom_with_children(
    config: &VirtualForestConfig,
    base: u64,
    count: u64,
    cache_depth: u32,
) -> (Vec<u32>, Vec<Vec<Vec<u32>>>) {
    let num_children_levels = cache_depth.min(64 - count.leading_zeros());
    // child_accum[level][child_idx] = Vec<u32> of indices
    let mut child_accum: Vec<Vec<Vec<u32>>> = Vec::new();
    for level in 0..num_children_levels {
        let n_children = 1u64 << (level + 1);
        let mut v = Vec::with_capacity(n_children as usize);
        for _ in 0..n_children {
            v.push(Vec::new());
        }
        child_accum.push(v);
    }

    let mut all_indices: Vec<u32> = Vec::new();
    for i in 0..count {
        let (key, _, _) = config.leaf_key_value(base + i);
        let positions = bloom_hashes(&key, config.m, config.k);
        for &p in &positions {
            let p32 = p as u32;
            all_indices.push(p32);
            // Add to child accumulators
            for level in 0..num_children_levels as usize {
                let n_children = 1u64 << (level + 1);
                let child_size = count / n_children;
                if child_size == 0 {
                    break;
                }
                let child_idx = (i / child_size).min(n_children - 1) as usize;
                child_accum[level][child_idx].push(p32);
            }
        }
    }
    all_indices.sort();
    all_indices.dedup();

    // Sort and dedup each child's indices
    for level in &mut child_accum {
        for child in level.iter_mut() {
            child.sort();
            child.dedup();
        }
    }

    (all_indices, child_accum)
}

/// Estimate the BFS depth at which false positives stop for non-membership.
/// Returns the number of levels below the root where FP rate drops below threshold.
#[allow(dead_code)]
fn estimate_fp_depth(n_leaves: u64, m: u32, k: u32, threshold: f64) -> u32 {
    // FP rate at depth d (subtree has n_leaves / 2^d leaves):
    // fp = (1 - exp(-k * n / 2^m))^k
    let filter_size = 1u64 << m;
    for d in 0..64 {
        let subtree_leaves = n_leaves >> d;
        if subtree_leaves == 0 {
            return d;
        }
        let ratio = (k as f64) * (subtree_leaves as f64) / (filter_size as f64);
        let fp = (1.0 - (-ratio).exp()).powi(k as i32);
        if fp < threshold {
            return d;
        }
    }
    64
}

// ============================================================================
// Leaf hash computation
// ============================================================================

fn compute_leaf_hash(key: &[u8], value: &[u8], bloom_root: &[u8; 32], epoch: u64) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[LEAF_PREFIX]);
    hasher.update(key);
    hasher.update(value);
    hasher.update(bloom_root);
    hasher.update(&epoch.to_be_bytes());
    *hasher.finalize().as_bytes()
}

fn compute_node_hash(
    left_hash: &[u8; 32],
    right_hash: &[u8; 32],
    bloom_root: &[u8; 32],
    epoch: u64,
) -> [u8; 32] {
    let inner = h3(&[INNER_HASH_PREFIX], left_hash, right_hash);
    h4(&[NODE_PREFIX], &inner, bloom_root, &epoch.to_be_bytes())
}

// ============================================================================
// Bloom Cache — precompute bloom indices once, reuse across probes
// ============================================================================

/// Hybrid bloom representation: sparse index list, dense bit array, or
/// all-ones marker for fully saturated blooms (all 2^m bits set).
///
/// Saturated is used for blooms whose subtrees contain enough leaves that
/// every bit is set (for k=2, m=27: roughly >= 2^30 leaves). These nodes
/// contribute no pruning information (has_zero is always false) and their
/// merkle root is deterministic (one_subtree_hash), so we avoid storing the
/// 16 MB bit array verbatim.
enum CachedBloomData {
    Sparse(Vec<u32>),
    Dense(SimpleBloom),
    Saturated,
}

/// Number of chunks in a bloom of size 2^m bits with chunk length lam.
#[inline]
fn bloom_num_chunks(m: u32, lam: u32) -> u32 {
    (1u32 << m) / lam
}

/// Materialize an all-ones SimpleBloom (only needed for rare proof-generation
/// fallback on a Saturated variant).
fn simple_bloom_all_ones(m: u32, k: u32, lam: u32) -> SimpleBloom {
    let mut b = SimpleBloom::new(m, k, lam);
    for byte in b.bits.iter_mut() {
        *byte = 0xFF;
    }
    b
}

impl CachedBloomData {
    /// Check if any of the k hash positions for `key` is zero (absent).
    fn has_zero_for_key(&self, key: &[u8], m: u32, k: u32) -> bool {
        let positions = bloom_hashes(key, m, k);
        match self {
            CachedBloomData::Sparse(indices) => {
                positions.iter().any(|&p| indices.binary_search(&(p as u32)).is_err())
            }
            CachedBloomData::Dense(bloom) => {
                positions.iter().any(|&p| {
                    (bloom.bits[p / 8] >> (p % 8)) & 1 == 0
                })
            }
            CachedBloomData::Saturated => false,
        }
    }

    /// Compute the Bloom Merkle root.
    fn merkle_root(&self, m: u32, k: u32, lam: u32) -> [u8; 32] {
        match self {
            CachedBloomData::Sparse(indices) => {
                SimpleBloom::merkleize_sparse(indices, m, k, lam)
            }
            CachedBloomData::Dense(bloom) => bloom.merkleize(),
            CachedBloomData::Saturated => {
                // use_all_one=false: compute the standard (non-patricia) root.
                // Rare fallback — materialize all-ones and merkleize.
                simple_bloom_all_ones(m, k, lam).merkleize()
            }
        }
    }

    /// Compute the Bloom Merkle root with an explicit patricia mode.
    fn merkle_root_with_mode(&self, m: u32, k: u32, lam: u32, use_all_one: bool) -> [u8; 32] {
        if !use_all_one {
            return self.merkle_root(m, k, lam);
        }
        match self {
            CachedBloomData::Sparse(indices) => {
                SimpleBloom::from_sparse(indices, m, k, lam).merkleize_with_mode(true)
            }
            CachedBloomData::Dense(bloom) => bloom.merkleize_with_mode(true),
            CachedBloomData::Saturated => {
                // Full height = log2(num_chunks) = log2(2^m / lam).
                one_subtree_hash(bloom_num_chunks(m, lam).trailing_zeros())
            }
        }
    }

    /// Convert to a SimpleBloom (for proof generation). Free if already dense.
    fn to_simple_bloom(self, m: u32, k: u32, lam: u32) -> SimpleBloom {
        match self {
            CachedBloomData::Sparse(indices) => SimpleBloom::from_sparse(&indices, m, k, lam),
            CachedBloomData::Dense(bloom) => bloom,
            CachedBloomData::Saturated => simple_bloom_all_ones(m, k, lam),
        }
    }

    /// Borrow as SimpleBloom reference, or convert if sparse.
    /// Returns (bloom_ref_or_owned, bloom_root).
    fn as_simple_bloom_and_root(&self, m: u32, k: u32, lam: u32) -> (SimpleBloom, [u8; 32]) {
        match self {
            CachedBloomData::Sparse(indices) => {
                let bloom = SimpleBloom::from_sparse(indices, m, k, lam);
                let root = SimpleBloom::merkleize_sparse(indices, m, k, lam);
                (bloom, root)
            }
            CachedBloomData::Dense(bloom) => {
                let root = bloom.merkleize();
                (bloom.clone(), root)
            }
            CachedBloomData::Saturated => {
                let bloom = simple_bloom_all_ones(m, k, lam);
                let root = bloom.merkleize();
                (bloom, root)
            }
        }
    }

    /// OR-merge two bloom representations. Result is dense if either input is dense
    /// or if the merged sparse result exceeds the threshold.
    fn merge_or(self, other: CachedBloomData, m: u32, k: u32, lam: u32) -> CachedBloomData {
        let threshold = (1u64 << m) / 4;
        match (self, other) {
            // Saturated absorbs anything — OR with all-ones is all-ones.
            (CachedBloomData::Saturated, _) | (_, CachedBloomData::Saturated) => {
                CachedBloomData::Saturated
            }
            (CachedBloomData::Sparse(a), CachedBloomData::Sparse(b)) => {
                let merged = combine_or_sparse(&a, &b);
                if merged.len() as u64 > threshold {
                    CachedBloomData::Dense(SimpleBloom::from_sparse(&merged, m, k, lam))
                } else {
                    CachedBloomData::Sparse(merged)
                }
            }
            (CachedBloomData::Dense(mut a), CachedBloomData::Dense(b)) => {
                a.combine_or_into(&b);
                CachedBloomData::Dense(a)
            }
            (CachedBloomData::Sparse(a), CachedBloomData::Dense(mut b)) => {
                for &idx in &a {
                    b.bits[idx as usize / 8] |= 1 << (idx as usize % 8);
                }
                CachedBloomData::Dense(b)
            }
            (CachedBloomData::Dense(mut a), CachedBloomData::Sparse(b)) => {
                for &idx in &b {
                    a.bits[idx as usize / 8] |= 1 << (idx as usize % 8);
                }
                CachedBloomData::Dense(a)
            }
        }
    }

    /// Check if all 2^m bits are set.
    fn is_saturated(&self, m: u32) -> bool {
        match self {
            CachedBloomData::Sparse(indices) => indices.len() as u64 >= (1u64 << m),
            CachedBloomData::Dense(bloom) => bloom.bits.iter().all(|&b| b == 0xFF),
            CachedBloomData::Saturated => true,
        }
    }
}

impl Clone for CachedBloomData {
    fn clone(&self) -> Self {
        match self {
            CachedBloomData::Sparse(v) => CachedBloomData::Sparse(v.clone()),
            CachedBloomData::Dense(b) => CachedBloomData::Dense(b.clone()),
            CachedBloomData::Saturated => CachedBloomData::Saturated,
        }
    }
}

#[allow(dead_code)]
struct BloomCache {
    cache_level: u32,
    bucket_size: u64,
    /// Sorted, deduped bloom indices for each bucket (always sparse at bucket level).
    buckets: Vec<Vec<u32>>,
    /// Per-tree bloom data + merkle root.
    tree_blooms: Vec<(CachedBloomData, [u8; 32])>,
    tree_bases: Vec<u64>,
    tree_sizes: Vec<u64>,
    /// Coarse buckets: dense SimpleBloom for every 2^20 leaves.
    coarse_buckets: Vec<SimpleBloom>,
    coarse_bucket_size: u64,
    /// Density threshold: when #indices > this, use dense representation.
    density_threshold: u64,
    m: u32, k: u32, lam: u32,
    /// Per-tree hierarchical bloom cache for fast non-membership recursion.
    /// tree_hierarchy[tree_idx][depth] has 2^depth (CachedBloomData, merkle_root) entries.
    /// depth=0 is the root (same as tree_blooms[tree_idx]).
    /// Only populated to the estimated FP depth per tree.
    tree_hierarchy: Vec<Vec<Vec<(CachedBloomData, [u8; 32])>>>,
}

impl BloomCache {
    fn new(config: &VirtualForestConfig, cache_level: u32, parallel: bool, save_memory: bool, membership_only: bool, nonmembership_only: bool, latest_only: bool, max_hierarchy_depth: Option<u32>) -> Self {
        let bucket_size = 1u64 << cache_level;
        let n_buckets = (config.n_leaves + bucket_size - 1) / bucket_size;
        let density_threshold = (1u64 << config.m) / 4;

        // Build fine buckets + coarse buckets in one pass, optionally parallel.
        // Coarse buckets group 2^20 leaves into dense SimpleBlooms for fast large-range lookups.
        // In save_memory mode, skip coarse buckets entirely (get_bloom falls back to fine buckets).
        // In membership_only mode, skip fine buckets too — hierarchy is built directly from
        // compute_bloom_dense_par, and uncached levels recompute on-the-fly.
        let coarse_bucket_size = 1u64 << 20;
        let n_coarse = ((config.n_leaves + coarse_bucket_size - 1) / coarse_bucket_size) as usize;

        let use_parallel = parallel && config.n_leaves >= coarse_bucket_size;

        let (buckets, coarse_buckets) = if membership_only || (save_memory && latest_only) {
            // Skip all bucket storage. Hierarchy built directly below via compute_bloom_dense_par.
            (Vec::new(), Vec::new())
        } else if save_memory {
            // Save-memory path: only build fine buckets, no coarse blooms
            let compute_group = |ci: usize| -> Vec<Vec<u32>> {
                let leaf_start = ci as u64 * coarse_bucket_size;
                let leaf_end = ((ci as u64 + 1) * coarse_bucket_size).min(config.n_leaves);
                let n_fine = ((leaf_end - leaf_start + bucket_size - 1) / bucket_size) as usize;
                let mut local_buckets: Vec<Vec<u32>> = vec![Vec::new(); n_fine];

                for i in leaf_start..leaf_end {
                    let key = config.leaf_key_only(i);
                    let positions = bloom_hashes_array::<4>(&key, config.m, config.k);
                    let local_bucket_id = ((i - leaf_start) / bucket_size) as usize;
                    for &p in &positions[..config.k as usize] {
                        local_buckets[local_bucket_id].push(p as u32);
                    }
                }

                for bucket in &mut local_buckets {
                    bucket.sort();
                    bucket.dedup();
                }
                local_buckets
            };

            let results: Vec<Vec<Vec<u32>>> = if use_parallel {
                (0..n_coarse).into_par_iter().map(compute_group).collect()
            } else {
                (0..n_coarse).map(compute_group).collect()
            };

            let mut buckets: Vec<Vec<u32>> = Vec::with_capacity(n_buckets as usize);
            for local_buckets in results {
                buckets.extend(local_buckets);
            }
            (buckets, Vec::new())
        } else {
            // Normal path: build fine buckets + coarse blooms together
            let compute_group = |ci: usize| -> (Vec<Vec<u32>>, SimpleBloom) {
                let leaf_start = ci as u64 * coarse_bucket_size;
                let leaf_end = ((ci as u64 + 1) * coarse_bucket_size).min(config.n_leaves);
                let n_fine = ((leaf_end - leaf_start + bucket_size - 1) / bucket_size) as usize;
                let mut local_buckets: Vec<Vec<u32>> = vec![Vec::new(); n_fine];
                let mut coarse_bloom = SimpleBloom::new(config.m, config.k, config.lam);

                for i in leaf_start..leaf_end {
                    let key = config.leaf_key_only(i);
                    let positions = bloom_hashes_array::<4>(&key, config.m, config.k);
                    let local_bucket_id = ((i - leaf_start) / bucket_size) as usize;
                    for &p in &positions[..config.k as usize] {
                        local_buckets[local_bucket_id].push(p as u32);
                        coarse_bloom.bits[p / 8] |= 1 << (p % 8);
                    }
                }

                for bucket in &mut local_buckets {
                    bucket.sort();
                    bucket.dedup();
                }
                (local_buckets, coarse_bloom)
            };

            let results: Vec<(Vec<Vec<u32>>, SimpleBloom)> = if use_parallel {
                (0..n_coarse).into_par_iter().map(compute_group).collect()
            } else {
                (0..n_coarse).map(compute_group).collect()
            };

            let mut buckets: Vec<Vec<u32>> = Vec::with_capacity(n_buckets as usize);
            let mut coarse_buckets: Vec<SimpleBloom> = Vec::with_capacity(n_coarse);
            for (local_buckets, coarse_bloom) in results {
                buckets.extend(local_buckets);
                coarse_buckets.push(coarse_bloom);
            }
            (buckets, coarse_buckets)
        };

        // Compute tree root blooms and hierarchical bloom cache
        let tree_sizes_list = config.tree_sizes();
        let mut tree_blooms = Vec::with_capacity(tree_sizes_list.len());
        let mut tree_bases = Vec::with_capacity(tree_sizes_list.len());
        let mut tree_hierarchy: Vec<Vec<Vec<(CachedBloomData, [u8; 32])>>> = Vec::with_capacity(tree_sizes_list.len());
        let mut tree_base = 0u64;

        for &tree_size in &tree_sizes_list {
            tree_bases.push(tree_base);

            // Estimate FP depth: how many levels below root might have false positives.
            // For nonmembership-only: use a lower FP threshold (0.05) so the hierarchy
            // extends deeper for large trees (avoiding expensive cache-miss fallbacks)
            // and stays shallower for small trees (where root FP is already negligible).
            let fp_threshold = if nonmembership_only || latest_only { 0.05 } else { 0.5 };
            let fp_depth = estimate_fp_depth(tree_size, config.m, config.k, fp_threshold);
            // When save_memory is set, skip the +2 margin to avoid excessive
            // hierarchy memory (e.g. 34-tree MMR with depth-9 caps → ~64 GB).
            // At fp_depth the FP rate is already < threshold (~5%), so the
            // margin provides negligible hit-rate improvement.
            let margin = if save_memory { 0 } else { 2 };
            let mut hierarchy_depth = (fp_depth + margin).min(tree_size.trailing_zeros());
            if let Some(cap) = max_hierarchy_depth {
                hierarchy_depth = hierarchy_depth.min(cap);
            }

            // Build hierarchy nodes. Two paths:
            // - membership_only: compute dense blooms directly via parallel hashing (no fine buckets)
            // - normal: merge pre-computed fine buckets (no re-hashing)
            // After building a Dense node, check for saturation (all bits set) and
            // collapse to the `Saturated` marker — saves 16 MB and avoids storing
            // uninformative all-ones bit arrays at the top of large trees.
            let build_node = |node_leaf_start: u64, node_leaf_end: u64| -> CachedBloomData {
                if buckets.is_empty() {
                    // Membership-only: compute dense bloom directly
                    let (bloom, _) = compute_bloom_dense_par(config, node_leaf_start, node_leaf_end - node_leaf_start);
                    if bloom.bits.iter().all(|&b| b == 0xFF) {
                        return CachedBloomData::Saturated;
                    }
                    return CachedBloomData::Dense(bloom);
                }
                let b_start = (node_leaf_start / bucket_size) as usize;
                let b_end = ((node_leaf_end + bucket_size - 1) / bucket_size) as usize;
                let b_end = b_end.min(buckets.len());
                let est_total: u64 = buckets[b_start..b_end].iter().map(|b| b.len() as u64).sum();

                if est_total > density_threshold {
                    let mut bloom = SimpleBloom::new(config.m, config.k, config.lam);
                    for b in b_start..b_end {
                        for &idx in &buckets[b] {
                            bloom.bits[idx as usize / 8] |= 1 << (idx as usize % 8);
                        }
                    }
                    if bloom.bits.iter().all(|&b| b == 0xFF) {
                        CachedBloomData::Saturated
                    } else {
                        CachedBloomData::Dense(bloom)
                    }
                } else {
                    let mut merged = Vec::with_capacity(est_total as usize);
                    for b in b_start..b_end {
                        merged.extend_from_slice(&buckets[b]);
                    }
                    merged.sort_unstable();
                    merged.dedup();
                    CachedBloomData::Sparse(merged)
                }
            };

            // Helper: compute merkle root for a node at a given depth in this tree.
            let node_merkle_root = |data: &CachedBloomData, depth: u32| -> [u8; 32] {
                let node_size = tree_size >> depth;
                let use_all_one = node_size.trailing_zeros() >= config.m;
                data.merkle_root_with_mode(config.m, config.k, config.lam, use_all_one)
            };

            if hierarchy_depth > 0 {
                // Build hierarchy bottom-up: deepest level from fine buckets,
                // then merge pairs of children for each parent level.
                // This scans fine bucket data only ONCE (not once per depth).
                let mut hier: Vec<Vec<(CachedBloomData, [u8; 32])>> = Vec::with_capacity(hierarchy_depth as usize + 1);

                // Step 1: build deepest level from fine buckets (single scan)
                let deepest_n = 1usize << hierarchy_depth;
                let deepest_subtree = tree_size >> hierarchy_depth;
                let deepest_depth = hierarchy_depth;
                let deepest_nodes: Vec<(CachedBloomData, [u8; 32])> = if deepest_n >= 8 {
                    (0..deepest_n).into_par_iter().map(|j| {
                        let s = tree_base + (j as u64) * deepest_subtree;
                        let data = build_node(s, s + deepest_subtree);
                        let mr = node_merkle_root(&data, deepest_depth);
                        (data, mr)
                    }).collect()
                } else {
                    (0..deepest_n).map(|j| {
                        let s = tree_base + (j as u64) * deepest_subtree;
                        let data = build_node(s, s + deepest_subtree);
                        let mr = node_merkle_root(&data, deepest_depth);
                        (data, mr)
                    }).collect()
                };
                hier.push(deepest_nodes);

                // Step 2: build parent levels by merging pairs of children
                for d_from_bottom in 1..=hierarchy_depth as usize {
                    let children = hier.last().unwrap();
                    let n_parents = children.len() / 2;
                    let parent_depth = hierarchy_depth - d_from_bottom as u32;
                    let parents: Vec<(CachedBloomData, [u8; 32])> = if n_parents >= 8 {
                        (0..n_parents).into_par_iter().map(|j| {
                            let data = children[2 * j].0.clone()
                                .merge_or(children[2 * j + 1].0.clone(), config.m, config.k, config.lam);
                            let mr = node_merkle_root(&data, parent_depth);
                            (data, mr)
                        }).collect()
                    } else {
                        (0..n_parents).map(|j| {
                            let data = children[2 * j].0.clone()
                                .merge_or(children[2 * j + 1].0.clone(), config.m, config.k, config.lam);
                            let mr = node_merkle_root(&data, parent_depth);
                            (data, mr)
                        }).collect()
                    };
                    hier.push(parents);
                }

                // Reverse so hier[0] = root (depth 0), hier[hierarchy_depth] = deepest
                hier.reverse();

                let root_merkle = hier[0][0].1;
                tree_blooms.push((hier[0][0].0.clone(), root_merkle));
                tree_hierarchy.push(hier);
            } else {
                // No hierarchy needed (FP rate at root is already low).
                let root_data = build_node(tree_base, tree_base + tree_size);
                let root_merkle = node_merkle_root(&root_data, 0);
                tree_blooms.push((root_data.clone(), root_merkle));
                tree_hierarchy.push(vec![vec![(root_data, root_merkle)]]);
            }
            tree_base += tree_size;
        }

        BloomCache {
            cache_level,
            bucket_size,
            buckets,
            coarse_buckets,
            coarse_bucket_size,
            tree_blooms,
            tree_bases,
            tree_sizes: tree_sizes_list,
            density_threshold,
            m: config.m, k: config.k, lam: config.lam,
            tree_hierarchy,
        }
    }

    /// Get bloom data for a subtree [base, base+size).
    /// Returns sparse or dense depending on estimated fill.
    fn get_bloom(&self, config: &VirtualForestConfig, base: u64, size: u64) -> CachedBloomData {
        if size <= self.bucket_size {
            let indices = compute_bloom_sparse(config, base, size);
            return CachedBloomData::Sparse(indices);
        }

        // Membership-only mode: no fine buckets stored, recompute on-the-fly.
        // Use the no-indices variant since get_bloom callers discard them.
        if self.buckets.is_empty() {
            if size >= (1 << 16) {
                let bloom = compute_bloom_dense_par_no_indices(config, base, size);
                return CachedBloomData::Dense(bloom);
            } else {
                return CachedBloomData::Sparse(compute_bloom_sparse(config, base, size));
            }
        }

        // Use coarse buckets (2^20) when the range is large enough
        if size >= self.coarse_bucket_size && !self.coarse_buckets.is_empty() {
            let coarse_start = (base / self.coarse_bucket_size) as usize;
            let coarse_end = ((base + size) / self.coarse_bucket_size) as usize;
            let coarse_end = coarse_end.min(self.coarse_buckets.len());

            if coarse_start < coarse_end {
                // OR together coarse buckets — fast dense-to-dense merge
                let mut bloom = self.coarse_buckets[coarse_start].clone();
                for ci in (coarse_start + 1)..coarse_end {
                    bloom.combine_or_into(&self.coarse_buckets[ci]);
                }

                // Handle partial coverage at edges using fine buckets
                let coarse_covered_start = coarse_start as u64 * self.coarse_bucket_size;
                let coarse_covered_end = coarse_end as u64 * self.coarse_bucket_size;

                // Left edge: fine buckets for [base, coarse_covered_start) if base < coarse_covered_start
                if base < coarse_covered_start {
                    let fine_start = (base / self.bucket_size) as usize;
                    let fine_end = (coarse_covered_start / self.bucket_size) as usize;
                    for fi in fine_start..fine_end.min(self.buckets.len()) {
                        for &idx in &self.buckets[fi] {
                            bloom.bits[idx as usize / 8] |= 1 << (idx as usize % 8);
                        }
                    }
                }

                // Right edge: fine buckets for [coarse_covered_end, base+size)
                if coarse_covered_end < base + size {
                    let fine_start = (coarse_covered_end / self.bucket_size) as usize;
                    let fine_end = ((base + size) / self.bucket_size) as usize;
                    for fi in fine_start..fine_end.min(self.buckets.len()) {
                        for &idx in &self.buckets[fi] {
                            bloom.bits[idx as usize / 8] |= 1 << (idx as usize % 8);
                        }
                    }
                }

                return CachedBloomData::Dense(bloom);
            }
        }

        // Fall back to fine buckets
        let bucket_start = (base / self.bucket_size) as usize;
        let bucket_end = ((base + size) / self.bucket_size) as usize;
        let bucket_end = bucket_end.min(self.buckets.len());

        if bucket_start >= bucket_end {
            return CachedBloomData::Sparse(Vec::new());
        }

        if bucket_end - bucket_start == 1 {
            return CachedBloomData::Sparse(self.buckets[bucket_start].clone());
        }

        let est_total: u64 = self.buckets[bucket_start..bucket_end]
            .iter()
            .map(|b| b.len() as u64)
            .sum();

        if est_total > self.density_threshold {
            let mut bloom = SimpleBloom::new(self.m, self.k, self.lam);
            for b in bucket_start..bucket_end {
                for &idx in &self.buckets[b] {
                    bloom.bits[idx as usize / 8] |= 1 << (idx as usize % 8);
                }
            }
            CachedBloomData::Dense(bloom)
        } else {
            let mut merged = Vec::with_capacity(est_total as usize);
            for b in bucket_start..bucket_end {
                merged.extend_from_slice(&self.buckets[b]);
            }
            merged.sort_unstable();
            merged.dedup();
            CachedBloomData::Sparse(merged)
        }
    }

    /// Look up a precomputed bloom + merkle root from the per-tree hierarchy. O(1).
    /// Returns None if the node is deeper than the precomputed hierarchy.
    fn get_bloom_hierarchical(&self, tree_idx: usize, base: u64, size: u64) -> Option<(&CachedBloomData, &[u8; 32])> {
        let hier = &self.tree_hierarchy[tree_idx];
        let tree_base = self.tree_bases[tree_idx];
        let tree_size = self.tree_sizes[tree_idx];

        // depth from root: root has depth 0, children depth 1, etc.
        let depth = (tree_size / size).trailing_zeros() as usize;
        if depth >= hier.len() {
            return None;
        }

        let n_nodes = 1u64 << depth;
        let node_idx = ((base - tree_base) * n_nodes / tree_size) as usize;
        if node_idx >= hier[depth].len() {
            return None;
        }

        let (ref data, ref mr) = hier[depth][node_idx];
        Some((data, mr))
    }
}

// ============================================================================
// JIT Membership Proof
// ============================================================================

struct ProofResult {
    prove_ms: f64,
    verify_ms: f64,
    proof_bytes: usize,
    jit_ms: f64,
}

/// Holds proof + root hashes for deferred verification (parallel mode).
enum VerifyContext {
    Membership {
        proof: MembershipProof,
        root: [u8; 32],
        m: u32, k: u32, lam: u32,
    },
    NonMembership {
        proof: NonMembershipProof,
        roots: Vec<[u8; 32]>,
        total_leaves: u64,
        m: u32, k: u32, lam: u32,
    },
    Latest {
        proof: LatestProof,
        roots: Vec<[u8; 32]>,
        total_leaves: u64,
        m: u32, k: u32, lam: u32,
    },
    #[allow(dead_code)]
    Epoch,
}

impl VerifyContext {
    /// Run verification and return verify_ms.
    fn verify(self) -> f64 {
        #[cfg(feature = "verify-timing")]
        let (label, m) = match &self {
            VerifyContext::Membership { m, .. } => ("membership", *m),
            VerifyContext::NonMembership { m, .. } => ("nonmembership", *m),
            VerifyContext::Latest { m, .. } => ("latest", *m),
            VerifyContext::Epoch => ("epoch", 0),
        };
        #[cfg(feature = "verify-timing")]
        merkle_bloom::bloom::reset_verify_timing();

        let start = Instant::now();
        match self {
            VerifyContext::Membership { ref proof, ref root, m, k, lam } => {
                let ok = merkle_bloom::proofs::verify_membership(proof, root, m, k, lam);
                assert!(ok, "Deferred membership proof verification failed!");
            }
            VerifyContext::NonMembership { ref proof, ref roots, total_leaves, m, k, lam } => {
                let ok = merkle_bloom::proofs::verify_nonmembership_inner(
                    proof, roots, total_leaves, None, m, k, lam,
                );
                assert!(ok, "Deferred non-membership proof verification failed!");
            }
            VerifyContext::Latest { ref proof, ref roots, total_leaves, m, k, lam } => {
                let ok = FMNForest::verify_latest(proof, roots, total_leaves, m, k, lam);
                assert!(ok, "Deferred latest proof verification failed!");
            }
            VerifyContext::Epoch => {}
        }
        let verify_ms = start.elapsed().as_secs_f64() * 1000.0;

        #[cfg(feature = "verify-timing")]
        {
            let s = merkle_bloom::bloom::snapshot_verify_timing();
            eprintln!(
                "[verify-timing] type={} m={} verify_us={:.1} leaf_bloom_calls={} leaf_bloom_us={} vbm_calls={} vbm_total_us={} vbm_bithashes_us={} vbm_targetcheck_us={} vbm_reconstruct_us={} vbm_aux_total={} vbm_slots_total={} sm_calls={} sm_total_us={} sm_loop_us={} sm_finalflush_us={} flush_iters={} reconstruct_frames={}",
                label, m, verify_ms * 1000.0,
                s.leaf_bloom_calls, s.leaf_bloom_us,
                s.vbm_calls, s.vbm_total_us, s.vbm_bithashes_us, s.vbm_targetcheck_us, s.vbm_reconstruct_us,
                s.vbm_aux_total, s.vbm_slots_total,
                s.sm_calls, s.sm_total_us, s.sm_loop_us, s.sm_finalflush_us,
                s.flush_iters, s.reconstruct_frames,
            );
        }

        verify_ms
    }
}

fn jit_membership_proof(config: &VirtualForestConfig, global_leaf_idx: u64, cache: Option<&BloomCache>, defer_verify: bool) -> (ProofResult, Option<VerifyContext>) {
    let jit_start = Instant::now();

    let (key, value, leaf_epoch) = config.leaf_key_value(global_leaf_idx);
    let (tree_idx, tree_base, tree_size, local_idx) = config.locate_leaf(global_leaf_idx);
    let gen = config.leaf_gen();
    let depth = tree_size.trailing_zeros(); // tree of size 2^depth

    // Compute bloom indices for the leaf
    let leaf_bloom_indices: Vec<u32> = {
        let positions = bloom_hashes(&key, config.m, config.k);
        let mut v: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
        v.sort();
        v.dedup();
        v
    };
    let leaf_bloom_root = SimpleBloom::merkleize_sparse(&leaf_bloom_indices, config.m, config.k, config.lam);
    let leaf_hash = compute_leaf_hash(&key, &value, &leaf_bloom_root, leaf_epoch);

    // Build bloom filters bottom-up along the path using hybrid sparse/dense.
    let mut path_blooms: Vec<CachedBloomData> = Vec::with_capacity(depth as usize + 1);
    path_blooms.push(CachedBloomData::Sparse(leaf_bloom_indices)); // level 0 = leaf

    let mut sibling_hashes: Vec<[u8; 32]> = Vec::with_capacity(depth as usize);
    let mut is_left_child: Vec<bool> = Vec::with_capacity(depth as usize);

    let mut saturated = false;

    for level in 0..depth {
        let node_size = 1u64 << level;
        let node_pos_at_level = local_idx >> level;
        let i_am_left = node_pos_at_level % 2 == 0;
        is_left_child.push(i_am_left);

        let sibling_pos = if i_am_left { node_pos_at_level + 1 } else { node_pos_at_level - 1 };
        sibling_hashes.push(gen.dummy_hash(tree_base, level, sibling_pos));

        if saturated {
            path_blooms.push(path_blooms.last().unwrap().clone());
        } else {
            // Try direct parent lookup from hierarchy cache.
            // The parent subtree IS the merge of self + sibling, so if cached
            // we skip both sibling retrieval and merge_or entirely.
            let parent_size = 1u64 << (level + 1);
            let parent_pos = local_idx >> (level + 1);
            let parent_base = tree_base + parent_pos * parent_size;

            let parent = if let Some(c) = cache {
                if let Some((cached, _mr)) = c.get_bloom_hierarchical(tree_idx, parent_base, parent_size) {
                    cached.clone()
                } else {
                    // Uncached: merge sibling into path
                    let sibling_base = tree_base + sibling_pos * node_size;
                    let sibling_bloom = if let Some((cached, _mr)) = c.get_bloom_hierarchical(tree_idx, sibling_base, node_size) {
                        cached.clone()
                    } else {
                        c.get_bloom(config, sibling_base, node_size)
                    };
                    path_blooms[level as usize].clone()
                        .merge_or(sibling_bloom, config.m, config.k, config.lam)
                }
            } else {
                let sibling_base = tree_base + sibling_pos * node_size;
                let sibling_bloom = CachedBloomData::Sparse(compute_bloom_sparse(config, sibling_base, node_size));
                path_blooms[level as usize].clone()
                    .merge_or(sibling_bloom, config.m, config.k, config.lam)
            };
            if parent.is_saturated(config.m) {
                saturated = true;
            }
            path_blooms.push(parent);
        }
    }

    let jit_ms = jit_start.elapsed().as_secs_f64() * 1000.0;

    // Now generate real bloom proofs (this is the "prove" step we time)
    let prove_start = Instant::now();

    let mut cached_saturated_bloom: Option<(SimpleBloom, [u8; 32])> = None;

    let mut path_levels: Vec<MembershipLevel> = Vec::with_capacity(depth as usize);
    for level in 0..depth as usize {
        let parent_data = &path_blooms[level + 1];
        let is_sat = parent_data.is_saturated(config.m);
        let use_all_one = false;

        let tmp_bloom;
        let (parent_bloom, parent_bloom_root): (&SimpleBloom, [u8; 32]) = if is_sat {
            if cached_saturated_bloom.is_none() {
                let (bloom, root) = parent_data.as_simple_bloom_and_root(config.m, config.k, config.lam);
                cached_saturated_bloom = Some((bloom, root));
            }
            let (ref bloom, root) = cached_saturated_bloom.as_ref().unwrap();
            (bloom, *root)
        } else {
            // Borrow Dense blooms directly to avoid cloning (saves 67MB per level for m=29)
            match parent_data {
                CachedBloomData::Dense(ref bloom) => {
                    let root = bloom.merkleize_with_mode(use_all_one);
                    (bloom, root)
                }
                CachedBloomData::Sparse(ref indices) => {
                    let root = SimpleBloom::merkleize_sparse(indices, config.m, config.k, config.lam);
                    tmp_bloom = SimpleBloom::from_sparse(indices, config.m, config.k, config.lam);
                    (&tmp_bloom, root)
                }
                CachedBloomData::Saturated => {
                    // is_saturated() returned true for this variant, so this branch
                    // (is_sat == false) is unreachable.
                    unreachable!("Saturated variant in non-saturated branch");
                }
            }
        };

        let bloom_proofs = parent_bloom
            .prove_bit_set_multi(&key, use_all_one)
            .expect("key must be in parent bloom");

        let parent_size = 1u64 << (level + 1);
        let parent_pos_at_level = local_idx >> (level + 1);
        let parent_base = tree_base + parent_pos_at_level * parent_size;
        let parent_epoch = config.subtree_epoch(parent_base, parent_size);

        path_levels.push(MembershipLevel {
            sibling_hash: sibling_hashes[level],
            i_am_left: is_left_child[level],
            bloom_root: parent_bloom_root,
            bloom_proofs,
            parent_epoch,
        });
    }

    let proof = MembershipProof {
        key: key.clone(),
        value: value.clone(),
        tree_index: tree_idx as u16,
        leaf_epoch,
        path: path_levels,
    };

    let prove_ms = prove_start.elapsed().as_secs_f64() * 1000.0;

    // Compute the root hash by walking the path
    let mut cur_hash = leaf_hash;
    for level in 0..depth as usize {
        let inner = if is_left_child[level] {
            h3(&[INNER_HASH_PREFIX], &cur_hash, &sibling_hashes[level])
        } else {
            h3(&[INNER_HASH_PREFIX], &sibling_hashes[level], &cur_hash)
        };
        cur_hash = h4(
            &[NODE_PREFIX],
            &inner,
            &proof.path[level].bloom_root,
            &proof.path[level].parent_epoch.to_be_bytes(),
        );
    }
    let tree_root_hash = cur_hash;

    let proof_bytes = proof.serialize().len();

    if defer_verify {
        let ctx = VerifyContext::Membership {
            proof, root: tree_root_hash,
            m: config.m, k: config.k, lam: config.lam,
        };
        (ProofResult { prove_ms, verify_ms: 0.0, proof_bytes, jit_ms }, Some(ctx))
    } else {
        #[cfg(feature = "verify-timing")]
        merkle_bloom::bloom::reset_verify_timing();
        let verify_start = Instant::now();
        let ok = merkle_bloom::proofs::verify_membership(&proof, &tree_root_hash, config.m, config.k, config.lam);
        let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
        assert!(ok, "Membership proof verification failed!");
        #[cfg(feature = "verify-timing")]
        {
            let s = merkle_bloom::bloom::snapshot_verify_timing();
            eprintln!(
                "[verify-timing] type=membership m={} verify_us={:.1} leaf_bloom_calls={} leaf_bloom_us={} vbm_calls={} vbm_total_us={} vbm_bithashes_us={} vbm_targetcheck_us={} vbm_reconstruct_us={} vbm_aux_total={} vbm_slots_total={} sm_calls={} sm_total_us={} sm_loop_us={} sm_finalflush_us={} flush_iters={} reconstruct_frames={}",
                config.m, verify_ms * 1000.0,
                s.leaf_bloom_calls, s.leaf_bloom_us,
                s.vbm_calls, s.vbm_total_us, s.vbm_bithashes_us, s.vbm_targetcheck_us, s.vbm_reconstruct_us,
                s.vbm_aux_total, s.vbm_slots_total,
                s.sm_calls, s.sm_total_us, s.sm_loop_us, s.sm_finalflush_us,
                s.flush_iters, s.reconstruct_frames,
            );
        }
        (ProofResult { prove_ms, verify_ms, proof_bytes, jit_ms }, None)
    }
}

// ============================================================================
// JIT Non-Membership Proof
// ============================================================================

/// Recursive helper for non-membership proof generation. Streams DFS-script
/// bytes into `w`. Returns `(node_hash, prove_time_ms)`.
///
/// `since_epoch == Some(b)` activates Epoch-cover pruning for stale
/// internal subtrees (`subtree.epoch <= b`) and the
/// stale-`LeafReveal` exemption for leaves whose `leaf_key == absent_key`
/// (allowed if `leaf_epoch <= b`). When `None`, both behaviors are off
/// (matches the prior `_since=None` semantics: no Epoch covers, leaves
/// matching `absent_key` are a fatal error).
fn nonmem_recurse(
    config: &VirtualForestConfig,
    gen: &LeafGen,
    tree_base: u64,
    tree_idx: usize,
    base: u64,
    size: u64,
    absent_key: &[u8],
    cache: Option<&BloomCache>,
    batch_cache: Option<&BatchCache>,
    cross_cache: Option<&BatchCache>,
    nonmembership_only: bool,
    since_epoch: Option<u64>,
    mut diag: Option<&mut LatestDiag>,
    w: &mut ScriptWriter,
    warmup: bool,
) -> ([u8; 32], f64) {
    let epoch = config.subtree_epoch(base, size);

    if size == 1 {
        // Leaf — emit LeafReveal token (skipped in warmup). Stale exemption
        // applies only when `since_epoch.is_some()`.
        let (lk, lv, le) = config.leaf_key_value(base);
        if lk.as_slice() == absent_key {
            let allowed_stale = matches!(since_epoch, Some(b) if le <= b);
            if !allowed_stale {
                panic!("absent_key == leaf_key at base={} — query key is actually present", base);
            }
        }
        if warmup {
            return ([0u8; 32], 0.0);
        }
        let positions = bloom_hashes(&lk, config.m, config.k);
        let mut indices: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
        indices.sort();
        indices.dedup();
        let bloom_root = SimpleBloom::merkleize_sparse(&indices, config.m, config.k, config.lam);
        let leaf_hash = compute_leaf_hash(&lk, &lv, &bloom_root, le);
        w.emit_leaf_reveal(le, &lk, &lv);
        return (leaf_hash, 0.0);
    }

    // Epoch-cover fast path: subtree predates the audit epoch. No bloom
    // fetch, no compute, no cache effect — same in warmup or real mode.
    if let Some(bound) = since_epoch {
        if epoch <= bound {
            if warmup {
                return ([0u8; 32], 0.0);
            }
            let level = size.trailing_zeros();
            let pos = (base - tree_base) / size;
            let bloom_root = gen.dummy_bloom_root(tree_base, level, pos);
            let left_dummy  = gen.dummy_hash(tree_base, level - 1, 2 * pos);
            let right_dummy = gen.dummy_hash(tree_base, level - 1, 2 * pos + 1);
            let inner_hash = h3(&[INNER_HASH_PREFIX], &left_dummy, &right_dummy);
            let node_hash = h4(&[NODE_PREFIX], &inner_hash, &bloom_root, &epoch.to_be_bytes());
            w.emit_epoch(&inner_hash, &bloom_root, epoch);
            return (node_hash, 0.0);
        }
    }

    // Route bloom lookups through the unified fetch_subtree_bloom flow so
    // that off-path siblings + other-tree DFS share single-flight memoization
    // via BatchCache / CrossSweepCache. Always called (warmup or real) so
    // the cache is populated for the subsequent real pass.
    let (bloom_src, bloom_root) = fetch_subtree_bloom(
        config, cache, batch_cache, cross_cache, tree_idx, base, size, diag.as_deref_mut(),
    );
    let use_all_one = size.trailing_zeros() >= config.m;
    let _ = nonmembership_only; // retained for API stability; routing is now uniform
    let has_zero = bloom_src.as_data().has_zero_for_key(absent_key, config.m, config.k);

    if has_zero {
        if warmup {
            // Skip the prove + emit; cache is already filled. Caller does
            // not consume the returned hash in warmup mode.
            return ([0u8; 32], 0.0);
        }
        let prove_start = Instant::now();
        let bloom = bloom_src.into_simple_bloom(config.m, config.k, config.lam);
        let zero_proof = bloom
            .check_and_prove_zero(absent_key, use_all_one)
            .expect("has_zero true but prove failed");
        let prove_ms = prove_start.elapsed().as_secs_f64() * 1000.0;

        let level = size.trailing_zeros();
        let pos = (base - tree_base) / size;
        let left_child_dummy  = gen.dummy_hash(tree_base, level - 1, 2 * pos);
        let right_child_dummy = gen.dummy_hash(tree_base, level - 1, 2 * pos + 1);
        let inner_hash = h3(&[INNER_HASH_PREFIX], &left_child_dummy, &right_child_dummy);
        let node_hash = h4(&[NODE_PREFIX], &inner_hash, &bloom_root, &epoch.to_be_bytes());

        w.emit_bloom(&inner_hash, epoch, &zero_proof);
        return (node_hash, prove_ms);
    }

    // DESCEND token (skipped in warmup), then recurse into both children.
    if !warmup {
        w.emit_descend(&bloom_root, epoch);
    }
    let child_size = size / 2;
    let (left_hash, left_prove_ms) =
        nonmem_recurse(config, gen, tree_base, tree_idx, base, child_size, absent_key,
            cache, batch_cache, cross_cache, nonmembership_only, since_epoch, diag.as_deref_mut(), w, warmup);
    let (right_hash, right_prove_ms) =
        nonmem_recurse(config, gen, tree_base, tree_idx, base + child_size, child_size, absent_key,
            cache, batch_cache, cross_cache, nonmembership_only, since_epoch, diag.as_deref_mut(), w, warmup);

    if warmup {
        return ([0u8; 32], 0.0);
    }
    let node_hash = compute_node_hash(&left_hash, &right_hash, &bloom_root, epoch);
    (node_hash, left_prove_ms + right_prove_ms)
}

fn jit_nonmembership_proof(config: &VirtualForestConfig, absent_key: &[u8], cache: Option<&BloomCache>, defer_verify: bool, nonmembership_only: bool) -> (ProofResult, Option<VerifyContext>) {
    let jit_start = Instant::now();

    let gen = config.leaf_gen();
    let tree_sizes = config.tree_sizes();
    let mut script_w = ScriptWriter::new();
    let mut tree_root_hashes: Vec<[u8; 32]> = Vec::new();
    let mut prove_time_total = 0.0f64;

    let mut tree_base = 0u64;
    for (tree_idx, &tree_size) in tree_sizes.iter().enumerate() {
        // jit_nonmembership_proof has no BatchCache plumbed through (only
        // latest mode allocates them per-batch). Pass None for both cache
        // params; fetch_subtree_bloom's no-cache branch preserves the prior
        // direct-compute semantics.
        let (tree_root, prove_ms) =
            nonmem_recurse(config, &gen, tree_base, tree_idx, tree_base, tree_size, absent_key,
                cache, None, None, nonmembership_only, None, None, &mut script_w, false);

        tree_root_hashes.push(tree_root);
        prove_time_total += prove_ms;
        tree_base += tree_size;
    }

    let jit_ms = jit_start.elapsed().as_secs_f64() * 1000.0 - prove_time_total;

    let proof = NonMembershipProof {
        key: absent_key.to_vec(),
        script: script_w.into_bytes(),
    };

    let proof_bytes = proof.serialize().len();

    let total_leaves: u64 = tree_root_hashes
        .iter()
        .zip(config.tree_sizes())
        .map(|(_, sz)| sz)
        .sum();

    if defer_verify {
        let ctx = VerifyContext::NonMembership {
            proof, roots: tree_root_hashes, total_leaves,
            m: config.m, k: config.k, lam: config.lam,
        };
        (ProofResult { prove_ms: prove_time_total, verify_ms: 0.0, proof_bytes, jit_ms }, Some(ctx))
    } else {
        #[cfg(feature = "verify-timing")]
        merkle_bloom::bloom::reset_verify_timing();
        let verify_start = Instant::now();
        // verify_nonmembership_inner does per-cover binding + path-walk
        // checks plus tile-coverage; subsumes the old "every root touched"
        // completeness check.
        let ok = merkle_bloom::proofs::verify_nonmembership_inner(
            &proof, &tree_root_hashes, total_leaves, None,
            config.m, config.k, config.lam,
        );
        let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
        assert!(ok, "Non-membership proof verification failed!");
        #[cfg(feature = "verify-timing")]
        {
            let s = merkle_bloom::bloom::snapshot_verify_timing();
            eprintln!(
                "[verify-timing] type=nonmembership m={} verify_us={:.1} leaf_bloom_calls={} leaf_bloom_us={} vbm_calls={} vbm_total_us={} vbm_bithashes_us={} vbm_targetcheck_us={} vbm_reconstruct_us={} vbm_aux_total={} vbm_slots_total={} sm_calls={} sm_total_us={} sm_loop_us={} sm_finalflush_us={} flush_iters={} reconstruct_frames={}",
                config.m, verify_ms * 1000.0,
                s.leaf_bloom_calls, s.leaf_bloom_us,
                s.vbm_calls, s.vbm_total_us, s.vbm_bithashes_us, s.vbm_targetcheck_us, s.vbm_reconstruct_us,
                s.vbm_aux_total, s.vbm_slots_total,
                s.sm_calls, s.sm_total_us, s.sm_loop_us, s.sm_finalflush_us,
                s.flush_iters, s.reconstruct_frames,
            );
        }

        (ProofResult { prove_ms: prove_time_total, verify_ms, proof_bytes, jit_ms }, None)
    }
}

// ============================================================================
// JIT Latest Proof
// ============================================================================

// ---- Cross-probe batch cache ----
//
// Two lifetimes share the same `BatchCache` implementation:
//
// 1. Per-batch cache: created fresh for each batch (one sweep) and dropped at
//    batch end. Bounded by single-sweep work. Uses the 30 GB default cap.
// 2. Cross-batch cache: lives for the whole run under latest-only (plus
//    shared-labels). Serves non-swap subtrees that are invariant across
//    batches — in plain latest-only the forest is byte-identical every
//    batch, so every subtree qualifies. Uses a larger cap
//    (`CROSS_CACHE_MAX_BYTES`) since it sustains rather than churns, and
//    is trimmed after each batch via `retain_if` to drop entries whose
//    subtree_epoch has fallen below the current entry_epoch (those are
//    epoch-covered from now on — dead weight).
//
// Value is `Arc<(CachedBloomData, [u8; 32])>` — stored once, shared by all
// probes.  Thread-safe via std Mutex.
//
// Single-flight semantics: the `get_or_compute` API ensures the expensive
// bloom computation runs *at most once per key* across all threads.
// Concurrent callers racing on the same key block on a per-key inner Mutex
// until the first one populates the slot, then read its result.  Different
// keys use different slots, so parallelism across keys is preserved.
//
// Memory control:
// - Per-batch variant: constructed with default cap (30 GB), dropped at batch end.
// - Cross-batch variant: constructed with `CROSS_CACHE_MAX_BYTES`, pruned via
//   `retain_if` after each batch.
// - In either case, if cumulative cache size exceeds the cache's own
//   `max_bytes`, the map is bypassed (compute-and-discard).

const BATCH_CACHE_MAX_BYTES: u64 = 30 * 1024 * 1024 * 1024; // 30 GB default soft cap
const CROSS_CACHE_MAX_BYTES: u64 = 64 * 1024 * 1024 * 1024; // 64 GB cap for cross-batch cache

type CacheEntry = (CachedBloomData, [u8; 32]);
type CacheSlot = Arc<Mutex<Option<Arc<CacheEntry>>>>;
type BatchCacheMap = HashMap<(usize, u64, u64), CacheSlot>;

struct BatchCache {
    map: Mutex<BatchCacheMap>,
    approx_bytes: Mutex<u64>,
    m: u32,
    max_bytes: u64,
    /// Counters for diagnosing hit/miss behavior; reset per batch via
    /// `snapshot_and_reset_counters`. Incremented inside `get_or_compute`.
    n_computed: AtomicU64,
    n_hits: AtomicU64,
    n_bypass: AtomicU64,
}

impl BatchCache {
    fn new(m: u32, lam: u32) -> Self {
        Self::with_max_bytes(m, lam, BATCH_CACHE_MAX_BYTES)
    }

    fn with_max_bytes(m: u32, _lam: u32, max_bytes: u64) -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
            approx_bytes: Mutex::new(0),
            m,
            max_bytes,
            n_computed: AtomicU64::new(0),
            n_hits: AtomicU64::new(0),
            n_bypass: AtomicU64::new(0),
        }
    }

    /// Current number of entries in the map (includes empty slots).
    fn len(&self) -> usize {
        self.map.lock().unwrap().len()
    }

    /// Current approximate byte usage of the cache.
    fn approx_bytes_snapshot(&self) -> u64 {
        *self.approx_bytes.lock().unwrap()
    }

    /// Snapshot (n_computed, n_hits, n_bypass) and reset all to zero.
    /// Called between batches to log per-batch diagnostics.
    fn snapshot_and_reset_counters(&self) -> (u64, u64, u64) {
        let c = self.n_computed.swap(0, Ordering::Relaxed);
        let h = self.n_hits.swap(0, Ordering::Relaxed);
        let b = self.n_bypass.swap(0, Ordering::Relaxed);
        (c, h, b)
    }

    /// Approximate in-memory cost of a CachedBloomData entry (in bytes).
    fn entry_bytes(data: &CachedBloomData, m: u32) -> u64 {
        match data {
            CachedBloomData::Saturated => 64,
            CachedBloomData::Sparse(v) => 64 + (v.capacity() as u64 * 4),
            CachedBloomData::Dense(_) => 64 + (1u64 << m) / 8,
        }
    }

    /// Drop every entry whose key fails `pred`. Called at batch boundaries on
    /// the cross-batch cache to evict subtrees that will be epoch-covered in
    /// all future batches. Skips entries currently being computed (inner slot
    /// locked): those are rare and surviving one extra batch is harmless.
    fn retain_if<F>(&self, pred: F) -> u64
    where
        F: Fn(&(usize, u64, u64)) -> bool,
    {
        let mut map = self.map.lock().unwrap();
        let mut freed: u64 = 0;
        let mut n_evicted: u64 = 0;
        map.retain(|key, slot| {
            if pred(key) {
                return true;
            }
            // Try to read the inner slot without blocking. If we can, sum its
            // bytes into freed before eviction. If the slot is locked (being
            // computed right now), leave the entry alone.
            match slot.try_lock() {
                Ok(guard) => {
                    if let Some(entry) = guard.as_ref() {
                        freed = freed.saturating_add(Self::entry_bytes(&entry.0, self.m));
                    }
                    n_evicted += 1;
                    false
                }
                Err(_) => true,
            }
        });
        if freed > 0 {
            let mut ab = self.approx_bytes.lock().unwrap();
            *ab = ab.saturating_sub(freed);
        }
        n_evicted
    }

    /// Single-flight cache access.  Returns (entry, was_computed_by_this_thread).
    /// The `compute` closure runs at most once per key across all threads —
    /// concurrent callers on the same key block on the inner Mutex until the
    /// first one populates the slot, then read its result.
    fn get_or_compute<F>(&self, key: (usize, u64, u64), compute: F)
        -> (Arc<CacheEntry>, bool)
    where
        F: FnOnce() -> CacheEntry,
    {
        // Over-budget bypass: don't touch the map.  Under budget pressure
        // it's fine to have duplicate work — memory protection is more
        // important than sharing.
        if *self.approx_bytes.lock().unwrap() > self.max_bytes {
            self.n_bypass.fetch_add(1, Ordering::Relaxed);
            return (Arc::new(compute()), true);
        }

        // Phase 1: short outer-lock critical section — get or insert an
        // empty slot.  Release the outer lock before the inner lock.
        let slot: CacheSlot = {
            let mut map = self.map.lock().unwrap();
            map.entry(key)
                .or_insert_with(|| Arc::new(Mutex::new(None)))
                .clone()
        };

        // Phase 2: lock the slot.  Same-key callers block here.
        let mut guard = slot.lock().unwrap();

        // Phase 3: another thread may have computed while we waited.
        if let Some(existing) = guard.as_ref() {
            self.n_hits.fetch_add(1, Ordering::Relaxed);
            return (existing.clone(), false);
        }

        // Phase 4: we're the computer.  Run compute under the slot lock so
        // same-key waiters keep blocking instead of racing us.
        let computed = Arc::new(compute());
        let size = Self::entry_bytes(&computed.0, self.m);
        *self.approx_bytes.lock().unwrap() += size;
        *guard = Some(computed.clone());
        self.n_computed.fetch_add(1, Ordering::Relaxed);
        (computed, true)
    }
}

// ---- Diagnostics for latest proof timing breakdown ----

/// Accumulated timing diagnostics for a single latest proof.
/// All times in seconds.
#[derive(Default)]
struct LatestDiag {
    // Node counts
    nodes_leaf: u64,
    nodes_cached_hit: u64,
    nodes_uncached: u64,
    nodes_epoch_cover: u64,
    nodes_bloom_cover: u64,
    nodes_recurse: u64,       // FP: bloom hit, recurse into both children

    // Accumulated wall time (seconds) for major operations
    get_bloom_s: f64,         // uncached bloom computation (get_bloom / compute_bloom_dense)
    merkle_root_s: f64,       // uncached merkle root (merkle_root_with_mode)
    has_zero_s: f64,          // has_zero_for_key checks (all nodes)
    prove_s: f64,             // check_and_prove_zero (bloom covers) — same as prove_ms

    // Bloom computation stats
    uncached_leaves_total: u64, // total leaves hashed across all uncached bloom computations
}

impl LatestDiag {
    fn csv_header() -> &'static str {
        "probe_idx,sweep_idx,leaves_since,\
         nodes_leaf,nodes_cached,nodes_uncached,nodes_epoch_cover,nodes_bloom_cover,nodes_recurse,\
         get_bloom_s,merkle_root_s,has_zero_s,prove_s,\
         uncached_leaves_total,jit_ms,total_ms"
    }

    fn csv_row(&self, probe_idx: usize, sweep_idx: usize, leaves_since: u64, jit_ms: f64, total_ms: f64) -> String {
        format!(
            "{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{},{:.3},{:.3}",
            probe_idx, sweep_idx, leaves_since,
            self.nodes_leaf, self.nodes_cached_hit, self.nodes_uncached,
            self.nodes_epoch_cover, self.nodes_bloom_cover, self.nodes_recurse,
            self.get_bloom_s, self.merkle_root_s, self.has_zero_s,
            self.prove_s,
            self.uncached_leaves_total, jit_ms, total_ms,
        )
    }
}

/// Bloom data + bloom_root for a subtree. Borrows from caches when possible.
enum BloomSrc<'a> {
    HierCached(&'a CachedBloomData),
    Shared(Arc<(CachedBloomData, [u8; 32])>),
    Computed(CachedBloomData),
}
impl<'a> BloomSrc<'a> {
    fn as_data(&self) -> &CachedBloomData {
        match self {
            BloomSrc::HierCached(r) => r,
            BloomSrc::Shared(arc) => &arc.0,
            BloomSrc::Computed(d) => d,
        }
    }

    fn into_simple_bloom(self, m: u32, k: u32, lam: u32) -> SimpleBloom {
        match self {
            BloomSrc::HierCached(r) => r.clone().to_simple_bloom(m, k, lam),
            BloomSrc::Shared(arc) => arc.0.clone().to_simple_bloom(m, k, lam),
            BloomSrc::Computed(d) => d.to_simple_bloom(m, k, lam),
        }
    }
}

/// Fetch bloom data + root for a subtree using the hierarchical /
/// per-sweep batch / cross-sweep cross_cache pipeline. Updates `diag`
/// counters in place when present.
fn fetch_subtree_bloom<'a>(
    config: &VirtualForestConfig,
    cache: Option<&'a BloomCache>,
    batch_cache: Option<&BatchCache>,
    cross_cache: Option<&BatchCache>,
    tree_idx: usize,
    base: u64,
    size: u64,
    mut diag: Option<&mut LatestDiag>,
) -> (BloomSrc<'a>, [u8; 32]) {
    let hier_hit: Option<(&CachedBloomData, &[u8; 32])> = if let Some(c) = cache {
        match c.get_bloom_hierarchical(tree_idx, base, size) {
            Some((data, mr)) => match data {
                CachedBloomData::Saturated => Some((data, mr)),
                _ if !config.subtree_has_swap(base, size) => Some((data, mr)),
                _ => None,
            },
            None => None,
        }
    } else {
        None
    };
    if let Some((cached, mr)) = hier_hit {
        if let Some(d) = diag.as_deref_mut() { d.nodes_cached_hit += 1; }
        return (BloomSrc::HierCached(cached), *mr);
    }
    if let Some(c) = cache {
        let subtree_modified = config.subtree_has_swap(base, size);
        let picked_cache: Option<&BatchCache> = if subtree_modified {
            batch_cache
        } else {
            cross_cache.or(batch_cache)
        };
        if let Some(bc) = picked_cache {
            let cache_key = (tree_idx, base, size);
            let use_all_one = size.trailing_zeros() >= config.m;
            let mut gb_s = 0.0f64;
            let mut mr_s = 0.0f64;
            let want_diag = diag.is_some();
            let (arc, was_computed) = bc.get_or_compute(cache_key, || {
                let t0 = if want_diag { Some(Instant::now()) } else { None };
                let data = c.get_bloom(config, base, size);
                if let Some(t) = t0 { gb_s = t.elapsed().as_secs_f64(); }
                let t1 = if want_diag { Some(Instant::now()) } else { None };
                let mr = data.merkle_root_with_mode(config.m, config.k, config.lam, use_all_one);
                if let Some(t) = t1 { mr_s = t.elapsed().as_secs_f64(); }
                (data, mr)
            });
            if let Some(d) = diag.as_deref_mut() {
                if was_computed {
                    d.nodes_uncached += 1;
                    d.uncached_leaves_total += size;
                    d.get_bloom_s += gb_s;
                    d.merkle_root_s += mr_s;
                } else {
                    d.nodes_cached_hit += 1;
                }
            }
            let mr = arc.1;
            return (BloomSrc::Shared(arc), mr);
        }
        let want_diag = diag.is_some();
        let t0 = if want_diag { Some(Instant::now()) } else { None };
        let data = c.get_bloom(config, base, size);
        let gb_s = t0.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
        let use_all_one = size.trailing_zeros() >= config.m;
        let t1 = if want_diag { Some(Instant::now()) } else { None };
        let mr = data.merkle_root_with_mode(config.m, config.k, config.lam, use_all_one);
        let mr_s = t1.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
        if let Some(d) = diag.as_deref_mut() {
            d.nodes_uncached += 1;
            d.uncached_leaves_total += size;
            d.get_bloom_s += gb_s;
            d.merkle_root_s += mr_s;
        }
        return (BloomSrc::Computed(data), mr);
    }
    let want_diag = diag.is_some();
    let t0 = if want_diag { Some(Instant::now()) } else { None };
    let data = CachedBloomData::Sparse(compute_bloom_sparse(config, base, size));
    let gb_s = t0.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    let use_all_one = size.trailing_zeros() >= config.m;
    let t1 = if want_diag { Some(Instant::now()) } else { None };
    let mr = data.merkle_root_with_mode(config.m, config.k, config.lam, use_all_one);
    let mr_s = t1.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    if let Some(d) = diag.as_deref_mut() {
        d.nodes_uncached += 1;
        d.uncached_leaves_total += size;
        d.get_bloom_s += gb_s;
        d.merkle_root_s += mr_s;
    }
    (BloomSrc::Computed(data), mr)
}

/// Walk down the entry tree along the path to the entry leaf. At each
/// internal node, materialize the parent's bloom + bloom_root, produce
/// a real `bloom_multi_proof` for `key` against it, and emit a
/// non-membership-since=Some(entry_epoch) DFS-script for the off-path
/// sibling. Pushes a `MembershipLevel` and a sibling-script per level
/// into the output vectors. Push order is leaf→root (recursion bottoms
/// out at the leaf and pushes happen on unwind).
fn walk_down_entry_tree(
    config: &VirtualForestConfig,
    gen: &LeafGen,
    tree_base: u64,
    tree_idx: usize,
    base: u64,
    size: u64,
    leaf_global_idx: u64,
    key: &[u8],
    entry_epoch: u64,
    cache: Option<&BloomCache>,
    batch_cache: Option<&BatchCache>,
    cross_cache: Option<&BatchCache>,
    out_levels: &mut Vec<MembershipLevel>,
    out_sibling_scripts: &mut Vec<Vec<u8>>,
    mut diag: Option<&mut LatestDiag>,
    warmup: bool,
) -> ([u8; 32], f64) {
    let epoch = config.subtree_epoch(base, size);

    if size == 1 {
        // Bottom of the path — must be the entry leaf.
        if let Some(d) = diag.as_deref_mut() { d.nodes_leaf += 1; }
        debug_assert_eq!(base, leaf_global_idx);
        if warmup {
            return ([0u8; 32], 0.0);
        }
        let (lk, lv, le) = config.leaf_key_value(base);
        debug_assert_eq!(lk.as_slice(), key);
        debug_assert_eq!(le, entry_epoch);
        let positions = bloom_hashes(&lk, config.m, config.k);
        let mut idxs: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
        idxs.sort();
        idxs.dedup();
        let leaf_bloom_root = SimpleBloom::merkleize_sparse(&idxs, config.m, config.k, config.lam);
        let leaf_hash = compute_leaf_hash(&lk, &lv, &leaf_bloom_root, le);
        return (leaf_hash, 0.0);
    }

    if let Some(d) = diag.as_deref_mut() { d.nodes_recurse += 1; }

    // Fetch parent bloom + root. Always called (warmup or real) to populate
    // the cache — the side effect is the whole point of warmup.
    let (bloom_src, bloom_root) = fetch_subtree_bloom(
        config, cache, batch_cache, cross_cache, tree_idx, base, size, diag.as_deref_mut(),
    );

    // Materialize parent's SimpleBloom and produce a real bloom_multi_proof
    // for the entry key. (Entry key's bits are necessarily set in any
    // ancestor's bloom — combine_or_sparse propagates them honestly.)
    // Skipped in warmup — the only purpose of warmup is cache fill, and
    // prove_bit_set_multi is the dominant per-probe CPU cost.
    let use_all_one = size.trailing_zeros() >= config.m;
    let bloom_proofs_opt = if warmup {
        None
    } else {
        let prove_start = Instant::now();
        let bloom = bloom_src.into_simple_bloom(config.m, config.k, config.lam);
        let bloom_proofs = bloom
            .prove_bit_set_multi(key, use_all_one)
            .expect("entry key bits must be set in on-path ancestor's bloom");
        let bloom_proofs_ms = prove_start.elapsed().as_secs_f64() * 1000.0;
        if let Some(d) = diag.as_deref_mut() { d.prove_s += bloom_proofs_ms / 1000.0; }
        Some((bloom_proofs, bloom_proofs_ms))
    };

    // Identify on-path child + off-path sibling.
    let child_size = size / 2;
    let on_path_in_left = leaf_global_idx < base + child_size;
    let (on_path_base, off_path_base) = if on_path_in_left {
        (base, base + child_size)
    } else {
        (base + child_size, base)
    };

    // Recurse into on-path child.
    let (on_path_hash, on_path_ms) = walk_down_entry_tree(
        config, gen, tree_base, tree_idx,
        on_path_base, child_size,
        leaf_global_idx, key, entry_epoch,
        cache, batch_cache, cross_cache,
        out_levels, out_sibling_scripts,
        diag.as_deref_mut(),
        warmup,
    );

    // Off-path sibling: DFS-script with since=Some(entry_epoch). In warmup
    // we still run the recursion (to populate cache) but skip emit/prove.
    let mut sibling_w = ScriptWriter::new();
    let (off_path_hash, sibling_ms) = nonmem_recurse(
        config, gen, tree_base, tree_idx,
        off_path_base, child_size,
        key, cache, batch_cache, cross_cache,
        /* nonmembership_only */ false, Some(entry_epoch),
        diag.as_deref_mut(),
        &mut sibling_w,
        warmup,
    );

    if warmup {
        return ([0u8; 32], 0.0);
    }
    let sibling_bytes = sibling_w.into_bytes();

    // Compute parent's hash.
    let (left_hash, right_hash) = if on_path_in_left {
        (on_path_hash, off_path_hash)
    } else {
        (off_path_hash, on_path_hash)
    };
    let inner_hash = h3(&[INNER_HASH_PREFIX], &left_hash, &right_hash);
    let node_hash = h4(&[NODE_PREFIX], &inner_hash, &bloom_root, &epoch.to_be_bytes());

    let (bloom_proofs, bloom_proofs_ms) = bloom_proofs_opt.unwrap();
    // Push leaf→root (we're on the unwind path).
    out_levels.push(MembershipLevel {
        sibling_hash: off_path_hash,
        i_am_left: on_path_in_left,
        bloom_root,
        bloom_proofs,
        parent_epoch: epoch,
    });
    out_sibling_scripts.push(sibling_bytes);

    (node_hash, on_path_ms + sibling_ms + bloom_proofs_ms)
}

fn jit_latest_proof(config: &VirtualForestConfig, global_leaf_idx: u64, cache: Option<&BloomCache>, batch_cache: Option<&BatchCache>, cross_cache: Option<&BatchCache>, want_diag: bool, defer_verify: bool) -> (ProofResult, Option<VerifyContext>, Option<LatestDiag>) {
    let jit_start = Instant::now();

    let (key, value, entry_epoch) = config.leaf_key_value(global_leaf_idx);
    let gen = config.leaf_gen();
    let tree_sizes = config.tree_sizes();

    let mut prove_time_total = 0.0f64;
    let mut diag_opt: Option<LatestDiag> = if want_diag { Some(LatestDiag::default()) } else { None };

    // Locate the entry tree.
    let mut tree_base = 0u64;
    let mut entry_tree_idx: usize = 0;
    let mut entry_tree_size: u64 = 0;
    let mut entry_tree_base: u64 = 0;
    let mut total_leaves: u64 = 0;
    for (idx, &sz) in tree_sizes.iter().enumerate() {
        if entry_tree_size == 0 && global_leaf_idx < tree_base + sz {
            entry_tree_idx = idx;
            entry_tree_size = sz;
            entry_tree_base = tree_base;
        }
        tree_base += sz;
        total_leaves += sz;
    }
    assert!(entry_tree_size > 0, "Target leaf {} out of forest range", global_leaf_idx);

    // Walk the entry tree: collect MembershipLevel + sibling-script per level (leaf→root).
    let mut levels: Vec<MembershipLevel> = Vec::new();
    let mut sibling_scripts: Vec<Vec<u8>> = Vec::new();
    let (entry_tree_root, walk_ms) = walk_down_entry_tree(
        config, &gen, entry_tree_base, entry_tree_idx,
        entry_tree_base, entry_tree_size,
        global_leaf_idx, &key, entry_epoch,
        cache, batch_cache, cross_cache,
        &mut levels, &mut sibling_scripts,
        diag_opt.as_mut(),
        false,
    );
    prove_time_total += walk_ms;

    // Other forest trees: non-membership DFS-script per tree, since=Some(entry_epoch).
    let mut tree_root_hashes: Vec<[u8; 32]> = Vec::with_capacity(tree_sizes.len());
    let mut other_scripts_buf: Vec<u8> = Vec::new();
    let mut tb = 0u64;
    for (idx, &sz) in tree_sizes.iter().enumerate() {
        if idx == entry_tree_idx {
            tree_root_hashes.push(entry_tree_root);
        } else {
            let mut w = ScriptWriter::new();
            let (root, ms) = nonmem_recurse(
                config, &gen, tb, idx, tb, sz,
                &key, cache, batch_cache, cross_cache,
                /* nonmembership_only */ false, Some(entry_epoch),
                diag_opt.as_mut(),
                &mut w,
                false,
            );
            other_scripts_buf.extend_from_slice(&w.into_bytes());
            tree_root_hashes.push(root);
            prove_time_total += ms;
        }
        tb += sz;
    }

    // Assemble absence_script: sibling scripts (leaf→root) || other-tree scripts (MMR order).
    let mut absence_script: Vec<u8> = Vec::new();
    for s in &sibling_scripts {
        absence_script.extend_from_slice(s);
    }
    absence_script.extend_from_slice(&other_scripts_buf);

    let proof = LatestProof {
        entry_epoch,
        membership: MembershipProof {
            key: key.clone(),
            value,
            tree_index: entry_tree_idx as u16,
            leaf_epoch: entry_epoch,
            path: levels,
        },
        absence_script,
    };

    let proof_bytes = proof.serialize().len();
    let jit_ms = jit_start.elapsed().as_secs_f64() * 1000.0 - prove_time_total;

    if defer_verify {
        let ctx = VerifyContext::Latest {
            proof, roots: tree_root_hashes, total_leaves,
            m: config.m, k: config.k, lam: config.lam,
        };
        (ProofResult { prove_ms: prove_time_total, verify_ms: 0.0, proof_bytes, jit_ms }, Some(ctx), diag_opt)
    } else {
        #[cfg(feature = "verify-timing")]
        merkle_bloom::bloom::reset_verify_timing();
        let verify_start = Instant::now();
        let ok = FMNForest::verify_latest(
            &proof, &tree_root_hashes, total_leaves, config.m, config.k, config.lam,
        );
        let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
        assert!(ok, "Latest proof failed FMNForest::verify_latest");
        #[cfg(feature = "verify-timing")]
        {
            let s = merkle_bloom::bloom::snapshot_verify_timing();
            eprintln!(
                "[verify-timing] type=latest m={} verify_us={:.1} leaf_bloom_calls={} leaf_bloom_us={} vbm_calls={} vbm_total_us={} vbm_bithashes_us={} vbm_targetcheck_us={} vbm_reconstruct_us={} vbm_aux_total={} vbm_slots_total={} sm_calls={} sm_total_us={} sm_loop_us={} sm_finalflush_us={} flush_iters={} reconstruct_frames={}",
                config.m, verify_ms * 1000.0,
                s.leaf_bloom_calls, s.leaf_bloom_us,
                s.vbm_calls, s.vbm_total_us, s.vbm_bithashes_us, s.vbm_targetcheck_us, s.vbm_reconstruct_us,
                s.vbm_aux_total, s.vbm_slots_total,
                s.sm_calls, s.sm_total_us, s.sm_loop_us, s.sm_finalflush_us,
                s.flush_iters, s.reconstruct_frames,
            );
        }
        (ProofResult { prove_ms: prove_time_total, verify_ms, proof_bytes, jit_ms }, None, diag_opt)
    }
}

/// Sequential cache-warming pass that mirrors `jit_latest_proof` but skips
/// every expensive proof-generation step. The only side effect that
/// matters is populating `batch_cache` / `cross_cache` for the subsequent
/// parallel pass — once the cache is warm, the parallel pass'
/// `fetch_subtree_bloom` calls become hot reads with no slot-mutex parking.
///
/// Runs on the main thread (NOT inside a Rayon worker), so the
/// `rayon::current_thread_index().is_some()` guard in
/// `compute_bloom_dense_par_no_indices` is bypassed and the heavy bloom
/// compute uses full nested-rayon parallelism. With sequential warmup,
/// no other thread is parked on a slot mutex during a compute closure,
/// so the original deadlock pre-condition (parked workers) does not exist.
///
/// The first probe pays the bulk of the compute cost; probes 2..N hit a
/// hot cache and finish in milliseconds.
fn jit_latest_proof_warmup(
    config: &VirtualForestConfig,
    global_leaf_idx: u64,
    cache: Option<&BloomCache>,
    batch_cache: Option<&BatchCache>,
    cross_cache: Option<&BatchCache>,
) {
    let (key, _value, entry_epoch) = config.leaf_key_value(global_leaf_idx);
    let gen = config.leaf_gen();
    let tree_sizes = config.tree_sizes();

    // Locate the entry tree.
    let mut tree_base = 0u64;
    let mut entry_tree_idx: usize = 0;
    let mut entry_tree_size: u64 = 0;
    let mut entry_tree_base: u64 = 0;
    for (idx, &sz) in tree_sizes.iter().enumerate() {
        if entry_tree_size == 0 && global_leaf_idx < tree_base + sz {
            entry_tree_idx = idx;
            entry_tree_size = sz;
            entry_tree_base = tree_base;
        }
        tree_base += sz;
    }
    assert!(entry_tree_size > 0, "Target leaf {} out of forest range", global_leaf_idx);

    // Walk the entry tree in warmup mode — populates the cache for both
    // on-path ancestors and off-path siblings. Pass throwaway out
    // collectors that warmup never writes to.
    let mut levels: Vec<MembershipLevel> = Vec::new();
    let mut sibling_scripts: Vec<Vec<u8>> = Vec::new();
    let _ = walk_down_entry_tree(
        config, &gen, entry_tree_base, entry_tree_idx,
        entry_tree_base, entry_tree_size,
        global_leaf_idx, &key, entry_epoch,
        cache, batch_cache, cross_cache,
        &mut levels, &mut sibling_scripts,
        None, // diag — let the real pass own the diag accounting
        true, // warmup
    );

    // Other forest trees: warmup walk for each.
    let mut tb = 0u64;
    for (idx, &sz) in tree_sizes.iter().enumerate() {
        if idx != entry_tree_idx {
            let mut w = ScriptWriter::new();
            let _ = nonmem_recurse(
                config, &gen, tb, idx, tb, sz,
                &key, cache, batch_cache, cross_cache,
                /* nonmembership_only */ false, Some(entry_epoch),
                None, // diag
                &mut w,
                true, // warmup
            );
        }
        tb += sz;
    }
}

// ============================================================================
// JIT Epoch Proof
// ============================================================================

/// Which epoch proof variant to benchmark.
#[derive(Clone, Copy, PartialEq)]
enum EpochVariant {
    Stateless,
    Stateful,
}

fn jit_epoch_proof(config: &VirtualForestConfig, variant: EpochVariant) -> (ProofResult, Option<VerifyContext>) {
    use merkle_bloom::key_transparency::{
        verify_digest_only_proof, DigestOnlyExtensionProof, TreeSummary,
        compress_bloom_indices, forest_root_from_summaries,
        simulate_bulk_merge_with_blooms,
    };

    let jit_start = Instant::now();

    // Determine old/new split
    let (old_leaves, new_leaves) = if config.n_epochs == 0 {
        // Special case: old = 1000 leaves, new = n_leaves
        (1000u64, config.n_leaves)
    } else {
        let leaves_per_epoch = config.n_leaves / config.n_epochs;
        let old = leaves_per_epoch * (config.n_epochs - 1);
        (old, config.n_leaves - old)
    };

    // Build old forest summaries
    let old_tree_sizes = {
        let mut sizes = Vec::new();
        for bit in (0..64).rev() {
            if old_leaves & (1u64 << bit) != 0 {
                sizes.push(1u64 << bit);
            }
        }
        sizes
    };

    let gen = config.leaf_gen();
    let mut old_summaries: Vec<TreeSummary> = Vec::new();
    let mut old_bloom_indices: Vec<Vec<u32>> = Vec::new();
    let mut old_base = 0u64;
    for &sz in &old_tree_sizes {
        let (bloom, indices) = compute_bloom_dense_par(config, old_base, sz);
        let bloom_root = bloom.merkleize();
        let epoch = config.subtree_epoch(old_base, sz);
        let tree_hash = gen.dummy_hash(0, 63, old_base);
        old_summaries.push(TreeSummary {
            tree_hash,
            bloom_root,
            epoch,
            size: sz as u32,
        });
        old_bloom_indices.push(indices);
        old_base += sz;
    }

    // Build new forest summaries
    let new_tree_sizes = {
        let mut sizes = Vec::new();
        for bit in (0..64).rev() {
            if new_leaves & (1u64 << bit) != 0 {
                sizes.push(1u64 << bit);
            }
        }
        sizes
    };

    let mut new_summaries: Vec<TreeSummary> = Vec::new();
    let mut new_bloom_indices: Vec<Vec<u32>> = Vec::new();
    let mut new_base = old_leaves;
    let new_epoch = if config.n_epochs == 0 { 1 } else { config.n_epochs - 1 };
    for &sz in &new_tree_sizes {
        let (bloom, indices) = compute_bloom_dense_par(config, new_base, sz);
        let bloom_root = bloom.merkleize();
        let tree_hash = gen.dummy_hash(1, 63, new_base);
        new_summaries.push(TreeSummary {
            tree_hash,
            bloom_root,
            epoch: new_epoch,
            size: sz as u32,
        });
        new_bloom_indices.push(indices);
        new_base += sz;
    }

    // Compress blooms using adaptive compression (EF / inverted-EF / raw)
    let old_compressed: Vec<CompressedBloom> = old_bloom_indices
        .iter()
        .map(|indices| compress_bloom_indices(indices, config.m))
        .collect();

    let new_compressed: Vec<CompressedBloom> = new_bloom_indices
        .iter()
        .map(|indices| compress_bloom_indices(indices, config.m))
        .collect();

    let old_root = forest_root_from_summaries(&old_summaries);

    // Simulate the merge to compute new_root
    let merge_result = simulate_bulk_merge_with_blooms(
        &old_summaries,
        &old_bloom_indices,
        &new_summaries,
        &new_bloom_indices,
        config.m,
        config.k,
        config.lam,
        new_epoch,
    );

    let (final_summaries, _final_indices) = match merge_result {
        Some(r) => r,
        None => {
            eprintln!("WARNING: simulate_bulk_merge_with_blooms failed for virtual epoch proof");
            return (ProofResult { prove_ms: 0.0, verify_ms: 0.0, proof_bytes: 0, jit_ms: 0.0 }, None);
        }
    };
    let new_root = forest_root_from_summaries(&final_summaries);

    let proof = DigestOnlyExtensionProof {
        old_tree_summaries: old_summaries,
        new_tree_summaries: new_summaries,
        old_tree_blooms: old_compressed,
        new_tree_blooms: new_compressed,
    };

    let jit_ms = jit_start.elapsed().as_secs_f64() * 1000.0;

    // Verify
    let verify_start = Instant::now();
    let result = verify_digest_only_proof(
        &old_root,
        &new_root,
        &proof,
        config.m,
        config.k,
        config.lam,
        new_epoch,
    );
    let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;

    match result {
        Some((_new_summaries, _new_indices)) => {}
        None => {
            eprintln!("WARNING: Epoch proof verification failed (expected for virtual forests with dummy tree hashes)");
        }
    }

    // Compute proof size based on variant
    let summary_size = 32 + 32 + 8 + 4; // tree_hash + bloom_root + epoch + size
    let new_bloom_bytes: usize = proof.new_tree_blooms.iter().map(|cb| 1 + 4 + cb.data.len()).sum();
    let proof_bytes = match variant {
        EpochVariant::Stateless => {
            // DigestOnlyExtensionProof: old summaries + old blooms + new summaries + new blooms
            let n_old = proof.old_tree_summaries.len();
            let n_new = proof.new_tree_summaries.len();
            let old_bloom_bytes: usize = proof.old_tree_blooms.iter().map(|cb| 1 + 4 + cb.data.len()).sum();
            (n_old + n_new) * summary_size + old_bloom_bytes + new_bloom_bytes
        }
        EpochVariant::Stateful => {
            // BloomAwareExtensionProof: new summaries + new blooms only
            let n_new = proof.new_tree_summaries.len();
            n_new * summary_size + new_bloom_bytes
        }
    };

    (ProofResult {
        prove_ms: 0.0,
        verify_ms,
        proof_bytes,
        jit_ms,
    }, None)
}

// ============================================================================
// CLI & Driver
// ============================================================================

use serde::Deserialize;

fn parse_size_spec(s: &str) -> u64 {
    let s = s.trim();
    if s.contains('^') {
        let parts: Vec<&str> = s.split('^').collect();
        let base: u64 = parts[0].parse().unwrap();
        let exp: u32 = parts[1].parse().unwrap();
        base.pow(exp)
    } else {
        s.parse().unwrap()
    }
}

fn parse_sizes(s: &str) -> Vec<u64> {
    s.split(',').map(|x| parse_size_spec(x)).collect()
}

// ---- Config file types ----

/// A single size entry in JSON: either an integer or a string like "2^20".
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum SizeSpec {
    Int(u64),
    Str(String),
}

impl SizeSpec {
    fn to_u64(&self) -> u64 {
        match self {
            SizeSpec::Int(n) => *n,
            SizeSpec::Str(s) => parse_size_spec(s),
        }
    }
}

/// A parameter that can be a single value or an array (for sweeping).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum ParamSpec {
    Single(u32),
    Multi(Vec<u32>),
}

impl ParamSpec {
    fn to_vec(&self) -> Vec<u32> {
        match self {
            ParamSpec::Single(v) => vec![*v],
            ParamSpec::Multi(v) => v.clone(),
        }
    }
}

/// One benchmark suite in the config file.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
struct SuiteConfig {
    name: Option<String>,
    sizes: Vec<SizeSpec>,
    m: ParamSpec,
    k: ParamSpec,
    lam: u32,
    probes: usize,
    update_rate: f64,
    leaves_per_epoch: u64,
    parallel: bool,
    save_memory: bool,
    proof_types: Vec<String>,
    seed: u64,
    sweep_epochs: u64,
    max_hierarchy_depth: Option<u32>,
    /// If true, collect per-probe timing diagnostics for latest proofs and
    /// write them to a companion `<csv>.diag.csv` file.  Adds ~50µs/probe
    /// of instrumentation overhead.  Defaults to false.
    diagnostics: bool,
    /// If true (latest-proof suites only), use a fixed set of `probes` keys
    /// K₁..K_N planted at sweep-specific positions rather than fresh random
    /// keys per probe.  Enables cross-sweep reuse of bloom computation for
    /// non-target MMR trees.  Defaults to false.
    shared_labels: bool,
    /// Optional override for the per-batch BatchCache soft cap (bytes).
    /// Defaults to BATCH_CACHE_MAX_BYTES (30 GB).
    #[serde(default)]
    batch_cache_max_bytes: Option<u64>,
    /// Optional override for the cross-batch cache soft cap (bytes). Defaults
    /// to CROSS_CACHE_MAX_BYTES (64 GB). Bump this for larger m values where
    /// Dense entries grow (e.g. 32 MB each at m=28); leaving the cap too low
    /// silently degrades D by triggering compute-and-discard mid-run.
    #[serde(default)]
    cross_cache_max_bytes: Option<u64>,
}

impl Default for SuiteConfig {
    fn default() -> Self {
        Self {
            name: None,
            sizes: vec![SizeSpec::Int(1024), SizeSpec::Int(1 << 16), SizeSpec::Int(1 << 20)],
            m: ParamSpec::Single(27),
            k: ParamSpec::Single(2),
            lam: 256,
            probes: 5,
            update_rate: 0.0,
            leaves_per_epoch: 0,
            proof_types: vec!["membership".into(), "nonmembership".into()],
            seed: 42,
            parallel: false,
            save_memory: false,
            sweep_epochs: 0,
            max_hierarchy_depth: None,
            diagnostics: false,
            shared_labels: false,
            batch_cache_max_bytes: None,
            cross_cache_max_bytes: None,
        }
    }
}

/// Top-level config file.
#[derive(Debug, Clone, Deserialize)]
struct BenchConfig {
    csv: Option<String>,
    suites: Vec<SuiteConfig>,
}

// ---- Suite execution ----

struct RunEntry {
    n_leaves: u64,
    proof_type: String,
    probe_idx: usize,
    result: ProofResult,
    leaves_since: u64,
}

fn run_suite(suite: &SuiteConfig, csv_file: &mut Option<File>, diag_file: &mut Option<File>, completed: &std::collections::HashSet<String>) -> Vec<RunEntry> {
    let sizes: Vec<u64> = suite.sizes.iter().map(|s| s.to_u64()).collect();
    let m_values = suite.m.to_vec();
    let k_values = suite.k.to_vec();
    let seed: [u8; 32] = *blake3::hash(&suite.seed.to_be_bytes()).as_bytes();
    let mut all_results: Vec<RunEntry> = Vec::new();

    let header = format!(
        "{:<14} {:<16} {:>4} {:>4} {:>6} {:>8} {:>10} {:>10} {:>12} {:>12}",
        "n_leaves", "proof_type", "m", "k", "probe", "jit_ms", "prove_ms", "verify_ms", "proof_bytes", "leaves_since"
    );
    eprintln!("{}", header);
    eprintln!("{}", "-".repeat(header.len()));

    for &n_leaves in &sizes {
      for &m_val in &m_values {
        for &k_val in &k_values {
        // Check if ALL probes for this (n_leaves, m, k) combo are already done
        let all_done = suite.proof_types.iter().all(|pt| {
            let latest_only_check = suite.proof_types.iter().all(|p| p == "latest");
            let n_epochs = if suite.leaves_per_epoch == 0 { 0 } else { n_leaves / suite.leaves_per_epoch };
            let sweep_count = if suite.sweep_epochs == 0 { n_epochs } else { suite.sweep_epochs };
            let eff = if pt.starts_with("epoch_") {
                1
            } else if latest_only_check {
                sweep_count as usize * suite.probes
            } else {
                suite.probes
            };
            (0..eff).all(|pi| {
                let key = format!("{},{},{},{},{},{},{},{}",
                    n_leaves, pt, m_val, k_val, suite.lam,
                    suite.update_rate, suite.leaves_per_epoch, pi);
                completed.contains(&key)
            })
        });
        if all_done {
            eprintln!("  n={} m={} k={} — all probes completed, skipping", n_leaves, m_val, k_val);
            continue;
        }

        let config = VirtualForestConfig {
            n_leaves,
            m: m_val,
            k: k_val,
            lam: suite.lam,
            seed,
            n_epochs: if suite.leaves_per_epoch == 0 { 0 } else { n_leaves / suite.leaves_per_epoch },
            update_rate: suite.update_rate,
            swaps: None,
        };

        // Only build cache if non-epoch proof types are present
        let needs_cache = suite.proof_types.iter().any(|pt| !pt.starts_with("epoch_"));
        let membership_only = suite.proof_types.iter()
            .all(|pt| pt == "membership" || pt == "nonmembership");
        let nonmembership_only = suite.proof_types.iter()
            .all(|pt| pt == "nonmembership");
        let latest_only = suite.proof_types.iter()
            .all(|pt| pt == "latest");
        let cache = if needs_cache {
            let cache_start = Instant::now();
            let c = BloomCache::new(&config, 10, suite.parallel, suite.save_memory, membership_only, nonmembership_only, latest_only, suite.max_hierarchy_depth);
            let cache_ms = cache_start.elapsed().as_secs_f64() * 1000.0;
            let mode = if latest_only { " (latest-sweep)" } else if nonmembership_only { " (nonmem-optimized)" } else if membership_only { " (hierarchy-only)" } else { "" };
            eprintln!("  n={} m={} k={} cache built in {:.1}ms{}", n_leaves, m_val, k_val, cache_ms, mode);
            Some(c)
        } else {
            eprintln!("  n={} m={} k={} (epoch-only, no cache needed)", n_leaves, m_val, k_val);
            None
        };

        for proof_type in &suite.proof_types {
            if proof_type == "latest" && config.n_epochs < 2 {
                eprintln!("  latest proofs require n_epochs >= 2; skipping");
                continue;
            }

            // Epoch proofs are deterministic — only run 1 probe.
            // Latest-only sweep: sweep_epochs * probes total (sweep_epochs epoch
            // points, each with `probes` random samples).
            let sweep_count = if suite.sweep_epochs == 0 { config.n_epochs } else { suite.sweep_epochs };
            let effective_probes = if proof_type.starts_with("epoch_") {
                1
            } else if latest_only {
                sweep_count as usize * suite.probes
            } else {
                suite.probes
            };

            // Helper closure to run a single probe.
            // `sweep_ctx`: in shared_labels mode, the batch loop passes a
            // per-sweep (config_with_swaps, planted_positions) to override the
            // target-leaf selection and the config used for bloom ops.
            let want_diag = suite.diagnostics;
            let run_probe = |probe_idx: usize, defer_verify: bool, batch_cache: Option<&BatchCache>, cross_cache: Option<&BatchCache>, sweep_ctx: Option<(&VirtualForestConfig, &[u64])>| -> Option<(usize, ProofResult, Option<VerifyContext>, u64, Option<LatestDiag>)> {
                let probe_seed_input = format!("probe-{}-{}-{}", n_leaves, proof_type, probe_idx);
                let probe_hash = blake3::keyed_hash(&seed, probe_seed_input.as_bytes());
                let probe_val = u64::from_be_bytes(probe_hash.as_bytes()[..8].try_into().unwrap());

                let (result, ctx, leaves_since, diag) = match proof_type.as_str() {
                    "membership" => {
                        let leaf_idx = probe_val % n_leaves;
                        let (r, c) = jit_membership_proof(&config, leaf_idx, cache.as_ref(), defer_verify);
                        (r, c, 0u64, None)
                    }
                    "nonmembership" => {
                        let absent_key = config.leaf_gen().absent_key(probe_val);
                        let (r, c) = jit_nonmembership_proof(&config, &absent_key, cache.as_ref(), defer_verify, nonmembership_only);
                        (r, c, 0u64, None)
                    }
                    "latest" if latest_only => {
                        let sweep_idx = probe_idx / suite.probes;
                        // Linear spacing: sweep 0 → epoch 0 (max leaves_since),
                        // sweep (sweep_count-1) → epoch (n_epochs-1)
                        let target_epoch = if sweep_count <= 1 {
                            0
                        } else {
                            (sweep_idx as u64 * (config.n_epochs - 1)) / (sweep_count - 1)
                        };
                        let leaves_per_epoch = config.n_leaves / config.n_epochs;
                        let leaves_since = config.n_leaves.saturating_sub((target_epoch + 1) * leaves_per_epoch);

                        // Shared-labels mode: pick planted position & K_i for
                        // probe's slot within the sweep, use sweep_config
                        // (with swap map) for all downstream bloom ops.
                        if let Some((sweep_config, positions)) = sweep_ctx {
                            let i_within_sweep = probe_idx % suite.probes;
                            let leaf_idx = positions[i_within_sweep];
                            let (r, c, d) = jit_latest_proof(sweep_config, leaf_idx, cache.as_ref(), batch_cache, cross_cache, want_diag, defer_verify);
                            (r, c, leaves_since, d)
                        } else {
                            let epoch_start = target_epoch * leaves_per_epoch;
                            let epoch_end = if target_epoch == config.n_epochs - 1 {
                                config.n_leaves
                            } else {
                                (target_epoch + 1) * leaves_per_epoch
                            };
                            let leaf_idx = epoch_start + (probe_val % (epoch_end - epoch_start));
                            let (r, c, d) = jit_latest_proof(&config, leaf_idx, cache.as_ref(), batch_cache, cross_cache, want_diag, defer_verify);
                            (r, c, leaves_since, d)
                        }
                    }
                    "latest" => {
                        let leaves_per_epoch = config.n_leaves / config.n_epochs;
                        let latest_start = leaves_per_epoch * (config.n_epochs - 1);
                        let leaf_idx = latest_start + (probe_val % (n_leaves - latest_start));
                        let (r, c, d) = jit_latest_proof(&config, leaf_idx, cache.as_ref(), batch_cache, cross_cache, want_diag, defer_verify);
                        (r, c, 0u64, d)
                    }
                    "epoch_stateless" => {
                        let (r, c) = jit_epoch_proof(&config, EpochVariant::Stateless);
                        (r, c, 0u64, None)
                    }
                    "epoch_stateful" => {
                        let (r, c) = jit_epoch_proof(&config, EpochVariant::Stateful);
                        (r, c, 0u64, None)
                    }
                    _ => return None,
                };
                Some((probe_idx, result, ctx, leaves_since, diag))
            };

            // Sequential warmup: drives the same per-probe recursion as
            // `run_probe`, but skips proof generation. Side effect: fills
            // `batch_cache` + `cross_cache` so the subsequent parallel
            // probe pass hits hot cache. Only applies to latest-only mode;
            // other proof types don't share BatchCache state across probes.
            //
            // Important: this MUST stay sequential (plain `for`/iter, no
            // `into_par_iter`). Inside a Rayon worker,
            // `compute_bloom_dense_par_no_indices` falls back to serial.
            // Sequential warmup runs on the main thread, so nested rayon
            // is enabled and the heavy bloom compute parallelizes
            // internally.
            let run_probe_warmup = |probe_idx: usize, batch_cache: Option<&BatchCache>, cross_cache: Option<&BatchCache>, sweep_ctx: Option<(&VirtualForestConfig, &[u64])>| {
                if !latest_only || proof_type != "latest" {
                    return;
                }
                let probe_seed_input = format!("probe-{}-{}-{}", n_leaves, proof_type, probe_idx);
                let probe_hash = blake3::keyed_hash(&seed, probe_seed_input.as_bytes());
                let probe_val = u64::from_be_bytes(probe_hash.as_bytes()[..8].try_into().unwrap());

                let sweep_idx = probe_idx / suite.probes;
                let target_epoch = if sweep_count <= 1 {
                    0
                } else {
                    (sweep_idx as u64 * (config.n_epochs - 1)) / (sweep_count - 1)
                };
                let leaves_per_epoch = config.n_leaves / config.n_epochs;

                if let Some((sweep_config, positions)) = sweep_ctx {
                    let i_within_sweep = probe_idx % suite.probes;
                    let leaf_idx = positions[i_within_sweep];
                    jit_latest_proof_warmup(sweep_config, leaf_idx, cache.as_ref(), batch_cache, cross_cache);
                } else {
                    let epoch_start = target_epoch * leaves_per_epoch;
                    let epoch_end = if target_epoch == config.n_epochs - 1 {
                        config.n_leaves
                    } else {
                        (target_epoch + 1) * leaves_per_epoch
                    };
                    let leaf_idx = epoch_start + (probe_val % (epoch_end - epoch_start));
                    jit_latest_proof_warmup(&config, leaf_idx, cache.as_ref(), batch_cache, cross_cache);
                }
            };

            if suite.parallel {
                // Filter out already-completed probes
                let pending_probes: Vec<usize> = (0..effective_probes)
                    .filter(|&probe_idx| {
                        let csv_key = format!("{},{},{},{},{},{},{},{}",
                            n_leaves, proof_type, m_val, k_val, suite.lam,
                            suite.update_rate, suite.leaves_per_epoch, probe_idx);
                        !completed.contains(&csv_key)
                    })
                    .collect();

                // Parallel: generate proofs in batches, verify + write after each batch.
                // Batch size = suite.probes so each batch is exactly one sweep — the
                // batch cache is maximally useful within a sweep (probes share the
                // same target epoch and therefore the same non-target trees /
                // shared ancestor subtrees).
                let batch_size = suite.probes.max(1);
                let use_shared_labels = suite.shared_labels && latest_only;

                // Cross-sweep cache: persistent for the duration of this run,
                // populated with unmodified-subtree blooms. In plain latest-only
                // the forest is invariant across batches (leaf keys depend only
                // on global_idx, not on entry_epoch), so every non-swap subtree
                // is reusable. In shared-labels mode, only no-swap subtrees
                // qualify (the routing in latest_recurse handles that via
                // subtree_has_swap). Trimmed after each batch to drop subtrees
                // now guaranteed to be epoch-covered.
                let cross_cache: Option<BatchCache> = if latest_only {
                    Some(BatchCache::with_max_bytes(
                        m_val, suite.lam,
                        suite.cross_cache_max_bytes.unwrap_or(CROSS_CACHE_MAX_BYTES),
                    ))
                } else {
                    None
                };
                let cross_cache_ref = cross_cache.as_ref();
                for batch in pending_probes.chunks(batch_size) {
                    // Fresh batch cache per sweep — drops (with its Arcs) at end of scope.
                    let batch_cache = if latest_only {
                        Some(match suite.batch_cache_max_bytes {
                            Some(v) => BatchCache::with_max_bytes(m_val, suite.lam, v),
                            None => BatchCache::new(m_val, suite.lam),
                        })
                    } else {
                        None
                    };
                    let batch_cache_ref = batch_cache.as_ref();

                    // target_epoch drives both shared-labels swap-map construction
                    // and (in latest-only) cross_cache eviction of now-epoch-covered
                    // subtrees. Computed once per batch.
                    let target_epoch: u64 = if latest_only && !batch.is_empty() {
                        let sweep_idx = batch[0] / suite.probes;
                        if sweep_count <= 1 {
                            0
                        } else {
                            (sweep_idx as u64 * (config.n_epochs - 1)) / (sweep_count - 1)
                        }
                    } else {
                        0
                    };

                    // When shared_labels is active, build a sweep-specific
                    // config (with swap map) + ordered list of plant positions.
                    // All 20 probes in this batch use it.
                    let sweep_state: Option<(VirtualForestConfig, Vec<u64>)> = if use_shared_labels && !batch.is_empty() {
                        let sweep_idx = batch[0] / suite.probes;
                        let leaves_per_epoch = config.n_leaves / config.n_epochs;
                        let (swaps, positions) = build_sweep_swaps(
                            &seed, sweep_idx, target_epoch, leaves_per_epoch,
                            suite.probes, config.n_leaves,
                        );
                        let mut sc = config.clone();
                        sc.swaps = Some(Arc::new(swaps));
                        Some((sc, positions))
                    } else {
                        None
                    };
                    let sweep_ctx_ref = sweep_state.as_ref().map(|(sc, ps)| (sc, ps.as_slice()));

                    let _sweep_idx_for_log = batch[0] / suite.probes;

                    // Sequential warmup pass: populates batch_cache +
                    // cross_cache so the parallel pass below hits the
                    // cache for every fetch_subtree_bloom call. Must NOT
                    // be wrapped in into_par_iter / rayon::scope — that
                    // would re-engage the nested-rayon serial fallback.
                    if latest_only {
                        let warmup_start = Instant::now();
                        for &probe_idx in batch.iter() {
                            run_probe_warmup(probe_idx, batch_cache_ref, cross_cache_ref, sweep_ctx_ref);
                        }
                        eprintln!("[sweep {} warmup wall: {:.1}s]",
                            _sweep_idx_for_log, warmup_start.elapsed().as_secs_f64());
                    }

                    let prove_start = Instant::now();
                    let mut batch_outputs: Vec<(usize, ProofResult, Option<VerifyContext>, u64, Option<LatestDiag>)> =
                        batch
                            .into_par_iter()
                            .filter_map(|&probe_idx| run_probe(probe_idx, true, batch_cache_ref, cross_cache_ref, sweep_ctx_ref))
                            .collect();
                    eprintln!("[sweep {} prove wall: {:.1}s]",
                        _sweep_idx_for_log, prove_start.elapsed().as_secs_f64());
                    batch_outputs.sort_by_key(|(idx, _, _, _, _)| *idx);

                    for (probe_idx, ref mut result, ctx, leaves_since, _) in &mut batch_outputs {
                        if let Some(ctx) = ctx.take() {
                            result.verify_ms = ctx.verify();
                        }

                        eprintln!(
                            "{:<14} {:<16} {:>4} {:>4} {:>6} {:>8.1} {:>10.3} {:>10.3} {:>12} {:>12}",
                            n_leaves, proof_type, m_val, k_val, probe_idx,
                            result.jit_ms, result.prove_ms, result.verify_ms, result.proof_bytes, leaves_since
                        );
                    }

                    for (probe_idx, result, _, leaves_since, diag) in batch_outputs {
                        // Write diagnostics if available (latest proofs only)
                        if let Some(ref d) = diag {
                            if let Some(ref mut df) = diag_file {
                                let sweep_idx = if latest_only { probe_idx / suite.probes } else { 0 };
                                let total_ms = result.jit_ms + result.prove_ms;
                                writeln!(df, "{}", d.csv_row(probe_idx, sweep_idx, leaves_since, result.jit_ms, total_ms)).unwrap();
                                df.flush().unwrap();
                            }
                        }
                        if let Some(ref mut f) = csv_file {
                            writeln!(
                                f,
                                "{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{},{}",
                                n_leaves, proof_type,
                                m_val, k_val, suite.lam, suite.update_rate, suite.leaves_per_epoch,
                                probe_idx,
                                result.jit_ms, result.prove_ms, result.verify_ms, result.proof_bytes,
                                leaves_since
                            )
                            .unwrap();
                            f.flush().unwrap();
                        }
                        all_results.push(RunEntry {
                            n_leaves,
                            proof_type: proof_type.clone(),
                            probe_idx,
                            result,
                            leaves_since,
                        });
                    }

                    // Evict cross_cache entries for subtrees whose epoch is
                    // already below target_epoch — entry_epoch only grows
                    // across batches, so these will be epoch-covered (via the
                    // Optimization A fast path) in every future batch and the
                    // cached bloom is dead weight.
                    if let Some(cc) = cross_cache_ref {
                        let (n_computed, n_hits, n_bypass) = cc.snapshot_and_reset_counters();
                        let cfg = &config;
                        let n_evicted = cc.retain_if(|(_, base, size)| {
                            cfg.subtree_epoch(*base, *size) >= target_epoch
                        });
                        // Opt-in per-batch cache diagnostics. Pass the
                        // `--cache-diag` CLI flag to enable. Off by default
                        // so ordinary runs aren't noisy.
                        if CACHE_DIAG.load(Ordering::Relaxed) {
                            let sweep_idx = batch.first().map(|&p| p / suite.probes).unwrap_or(0);
                            eprintln!(
                                "[cross_cache batch={} target_epoch={} computed={} hits={} bypass={} evicted={} entries={} bytes={:.2}GB cap={:.2}GB]",
                                sweep_idx, target_epoch,
                                n_computed, n_hits, n_bypass, n_evicted,
                                cc.len(),
                                cc.approx_bytes_snapshot() as f64 / (1024.0 * 1024.0 * 1024.0),
                                cc.max_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                            );
                        } else {
                            // Suppress unused-variable warnings when the
                            // diagnostic is disabled.
                            let _ = (n_computed, n_hits, n_bypass, n_evicted);
                        }
                    }
                }
            } else {
                // Sequential: generate + verify inline (accurate prove_ms)
                for probe_idx in 0..effective_probes {
                    // Skip already-completed probes
                    let csv_key = format!("{},{},{},{},{},{},{},{}",
                        n_leaves, proof_type, m_val, k_val, suite.lam,
                        suite.update_rate, suite.leaves_per_epoch, probe_idx);
                    if completed.contains(&csv_key) {
                        continue;
                    }

                    let (probe_idx, result, _, leaves_since, diag) = match run_probe(probe_idx, false, None, None, None) {
                        Some(r) => r,
                        None => continue,
                    };

                    // Write diagnostics if available (latest proofs only)
                    if let Some(ref d) = diag {
                        if let Some(ref mut df) = diag_file {
                            let sweep_idx = if latest_only { probe_idx / suite.probes } else { 0 };
                            let total_ms = result.jit_ms + result.prove_ms;
                            writeln!(df, "{}", d.csv_row(probe_idx, sweep_idx, leaves_since, result.jit_ms, total_ms)).unwrap();
                            df.flush().unwrap();
                        }
                    }

                    eprintln!(
                        "{:<14} {:<16} {:>4} {:>4} {:>6} {:>8.1} {:>10.3} {:>10.3} {:>12} {:>12}",
                        n_leaves, proof_type, m_val, k_val, probe_idx,
                        result.jit_ms, result.prove_ms, result.verify_ms, result.proof_bytes, leaves_since
                    );

                    if let Some(ref mut f) = csv_file {
                        writeln!(
                            f,
                            "{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{},{}",
                            n_leaves, proof_type,
                            m_val, k_val, suite.lam, suite.update_rate, suite.leaves_per_epoch,
                            probe_idx,
                            result.jit_ms, result.prove_ms, result.verify_ms, result.proof_bytes,
                            leaves_since
                        )
                        .unwrap();
                        f.flush().unwrap();
                    }

                    all_results.push(RunEntry {
                        n_leaves,
                        proof_type: proof_type.clone(),
                        probe_idx,
                        result,
                        leaves_since,
                    });
                }
            }
        }
        } // k_val
      } // m_val
    }

    // ---- Per-call results table (stdout) ----
    println!("\n--- Per-call results ---");
    println!(
        "{:>8}  {:<16} {:>8} {:>12} {:>12} {:>10} {:>12}",
        "leaves", "proof_type", "index", "prove_ms", "verify_ms", "proof_KB", "leaves_since"
    );
    println!("{}", "-".repeat(86));
    for entry in &all_results {
        let kb = entry.result.proof_bytes as f64 / 1024.0;
        println!(
            "{:>8}  {:<16} {:>8} {:>12.2} {:>12.3} {:>8.1}KB {:>12}",
            entry.n_leaves, entry.proof_type, entry.probe_idx,
            entry.result.prove_ms, entry.result.verify_ms, kb, entry.leaves_since
        );
    }

    // ---- Summary table (stdout) ----
    // In latest-sweep mode, group by leaves_since; otherwise group by (n_leaves, proof_type).
    let latest_only = suite.proof_types.iter().all(|pt| pt == "latest");
    if latest_only {
        println!("\n--- Summary by leaves_since (avg ± stddev) ---");
        println!(
            "{:>12}  {:>20} {:>20} {:>16}",
            "leaves_since", "prove_ms", "verify_ms", "proof_KB"
        );
        println!("{}", "-".repeat(74));

        // Collect distinct leaves_since values, sorted descending (most leaves_since first)
        let mut ls_values: Vec<u64> = all_results.iter().map(|e| e.leaves_since).collect();
        ls_values.sort();
        ls_values.dedup();
        ls_values.reverse();

        for ls in ls_values {
            let group: Vec<&RunEntry> = all_results.iter()
                .filter(|e| e.leaves_since == ls)
                .collect();
            if group.is_empty() { continue; }
            let count = group.len() as f64;
            let avg_prove: f64 = group.iter().map(|e| e.result.prove_ms).sum::<f64>() / count;
            let avg_verify: f64 = group.iter().map(|e| e.result.verify_ms).sum::<f64>() / count;
            let avg_proof_kb: f64 =
                group.iter().map(|e| e.result.proof_bytes as f64).sum::<f64>() / count / 1024.0;

            let std_prove = (group.iter().map(|e| (e.result.prove_ms - avg_prove).powi(2)).sum::<f64>() / count).sqrt();
            let std_verify = (group.iter().map(|e| (e.result.verify_ms - avg_verify).powi(2)).sum::<f64>() / count).sqrt();
            let std_proof_kb = (group.iter().map(|e| {
                let kb = e.result.proof_bytes as f64 / 1024.0;
                (kb - avg_proof_kb).powi(2)
            }).sum::<f64>() / count).sqrt();

            println!(
                "{:>12}  {:>7.2} ± {:<7.2} ms {:>7.3} ± {:<7.3} ms {:>5.1} ± {:<5.1} KB",
                ls,
                avg_prove, std_prove,
                avg_verify, std_verify,
                avg_proof_kb, std_proof_kb
            );
        }
    } else {
        println!("\n--- Summary (avg ± stddev) ---");
        println!(
            "{:>8}  {:<16} {:>20} {:>20} {:>16}",
            "leaves", "proof_type", "prove_ms", "verify_ms", "proof_KB"
        );
        println!("{}", "-".repeat(82));

        for &n_leaves in &sizes {
            for proof_type in &suite.proof_types {
                let group: Vec<&RunEntry> = all_results
                    .iter()
                    .filter(|e| e.n_leaves == n_leaves && e.proof_type == *proof_type)
                    .collect();
                if group.is_empty() {
                    continue;
                }
                let count = group.len() as f64;
                let avg_prove: f64 = group.iter().map(|e| e.result.prove_ms).sum::<f64>() / count;
                let avg_verify: f64 = group.iter().map(|e| e.result.verify_ms).sum::<f64>() / count;
                let avg_proof_kb: f64 =
                    group.iter().map(|e| e.result.proof_bytes as f64).sum::<f64>() / count / 1024.0;

                let std_prove = (group.iter().map(|e| (e.result.prove_ms - avg_prove).powi(2)).sum::<f64>() / count).sqrt();
                let std_verify = (group.iter().map(|e| (e.result.verify_ms - avg_verify).powi(2)).sum::<f64>() / count).sqrt();
                let std_proof_kb = (group.iter().map(|e| {
                    let kb = e.result.proof_bytes as f64 / 1024.0;
                    (kb - avg_proof_kb).powi(2)
                }).sum::<f64>() / count).sqrt();

                println!(
                    "{:>8}  {:<16} {:>7.2} ± {:<7.2} ms {:>7.3} ± {:<7.3} ms {:>5.1} ± {:<5.1} KB",
                    n_leaves, proof_type,
                    avg_prove, std_prove,
                    avg_verify, std_verify,
                    avg_proof_kb, std_proof_kb
                );
            }
        }
    }

    all_results
}

fn main() {
    let args: Vec<String> = env::args().collect();

    // Check for --config first
    let mut config_path: Option<String> = None;
    let mut cli_sizes: Vec<u64> = vec![1024, 1 << 16, 1 << 20];
    let mut cli_m: u32 = 27;
    let mut cli_k: u32 = 2;
    let mut cli_lam: u32 = 256;
    let mut cli_probes: usize = 5;
    let mut cli_update_rate: f64 = 0.0;
    let mut cli_leaves_per_epoch: u64 = 0;
    let mut cli_proof_types: Vec<String> = vec!["membership".into(), "nonmembership".into()];
    let mut cli_csv: Option<String> = None;
    let mut cli_seed: u64 = 42;
    let mut cli_parallel: bool = false;
    let mut cli_save_memory: bool = false;
    let mut cli_sweep_epochs: u64 = 0;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => { i += 1; config_path = Some(args[i].clone()); }
            "--sizes" => { i += 1; cli_sizes = parse_sizes(&args[i]); }
            "--m" => { i += 1; cli_m = args[i].parse().unwrap(); }
            "--k" => { i += 1; cli_k = args[i].parse().unwrap(); }
            "--lam" => { i += 1; cli_lam = args[i].parse().unwrap(); }
            "--probes" => { i += 1; cli_probes = args[i].parse().unwrap(); }
            "--update-rate" => { i += 1; cli_update_rate = args[i].parse().unwrap(); }
            "--leaves-per-epoch" => { i += 1; cli_leaves_per_epoch = args[i].parse().unwrap(); }
            "--proof-types" => {
                i += 1;
                cli_proof_types = args[i].split(',').map(|s| s.trim().to_string()).collect();
            }
            "--csv" => { i += 1; cli_csv = Some(args[i].clone()); }
            "--seed" => { i += 1; cli_seed = args[i].parse().unwrap(); }
            "--parallel" => { cli_parallel = true; }
            "--save-memory" => { cli_save_memory = true; }
            "--sweep-epochs" => { i += 1; cli_sweep_epochs = args[i].parse().unwrap(); }
            "--cache-diag" => { CACHE_DIAG.store(true, Ordering::Relaxed); }
            "--help" | "-h" => {
                eprintln!("Usage: virtual_bench [OPTIONS]");
                eprintln!("  --config bench.json             Load suite(s) from JSON config file");
                eprintln!("  --sizes 1024,65536,1048576      Forest sizes (comma-separated, supports 2^N)");
                eprintln!("  --m 27                          Bloom filter bit count (log2)");
                eprintln!("  --k 2                           Bloom hash functions");
                eprintln!("  --lam 256                       Bloom chunk size");
                eprintln!("  --probes 5                      Proofs per configuration");
                eprintln!("  --update-rate 0.0               Fraction of keys that are updates");
                eprintln!("  --leaves-per-epoch 0             Leaves per epoch (0 = single epoch)");
                eprintln!("  --proof-types membership,nonmembership,latest,epoch");
                eprintln!("  --csv results.csv               Output CSV file");
                eprintln!("  --seed 42                       PRF seed");
                eprintln!("  --parallel                      Generate proofs in parallel (verify sequentially)");
                eprintln!("  --save-memory                   Skip coarse bucket cache to reduce memory usage");
                eprintln!("  --sweep-epochs 0                Epoch sweep points for latest-only mode (0 = n_epochs)");
                eprintln!("  --cache-diag                    Log per-batch cross_cache stats to stderr");
                return;
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                std::process::exit(1);
            }
        }
        i += 1;
    }

    // Build suite list: either from config file or from CLI args
    let (suites, csv_path) = if let Some(ref path) = config_path {
        let data = std::fs::read_to_string(path)
            .unwrap_or_else(|e| { eprintln!("Failed to read config file '{}': {}", path, e); std::process::exit(1); });
        let bench_config: BenchConfig = serde_json::from_str(&data)
            .unwrap_or_else(|e| { eprintln!("Failed to parse config file '{}': {}", path, e); std::process::exit(1); });
        (bench_config.suites, bench_config.csv)
    } else {
        let suite = SuiteConfig {
            name: None,
            sizes: cli_sizes.iter().map(|&n| SizeSpec::Int(n)).collect(),
            m: ParamSpec::Single(cli_m),
            k: ParamSpec::Single(cli_k),
            lam: cli_lam,
            probes: cli_probes,
            update_rate: cli_update_rate,
            leaves_per_epoch: cli_leaves_per_epoch,
            proof_types: cli_proof_types,
            seed: cli_seed,
            parallel: cli_parallel,
            save_memory: cli_save_memory,
            sweep_epochs: cli_sweep_epochs,
            max_hierarchy_depth: None,
            diagnostics: false,
            shared_labels: false,
            batch_cache_max_bytes: None,
            cross_cache_max_bytes: None,
        };
        (vec![suite], cli_csv)
    };

    // Open CSV file (shared across all suites), with resume support
    let mut completed: HashSet<String> = HashSet::new();
    let mut csv_file: Option<File> = csv_path.as_ref().map(|p| {
        let path = std::path::Path::new(p);
        if path.exists() {
            // Read existing rows to build completed set for resume
            let contents = std::fs::read_to_string(path).expect("Failed to read existing CSV");
            for line in contents.lines().skip(1) { // skip header
                let fields: Vec<&str> = line.splitn(9, ',').collect();
                if fields.len() >= 8 {
                    let key = fields[..8].join(",");
                    completed.insert(key);
                }
            }
            eprintln!("Resuming: {} completed rows found in {}", completed.len(), p);
            std::fs::OpenOptions::new().append(true).open(path)
                .expect("Failed to open CSV for append")
        } else {
            let mut f = File::create(path).expect("Failed to create CSV file");
            writeln!(
                f,
                "n_leaves,proof_type,m,k,lam,update_rate,leaves_per_epoch,probe_idx,jit_ms,prove_ms,verify_ms,proof_bytes,leaves_since"
            )
            .unwrap();
            f.flush().unwrap();
            f
        }
    });

    // Open diagnostics CSV only if any suite opts in via `diagnostics: true`.
    let needs_diag = suites.iter().any(|s| s.diagnostics);
    let mut diag_file: Option<File> = if needs_diag {
        csv_path.as_ref().map(|p| {
            let diag_path = format!("{}.diag.csv", p.trim_end_matches(".csv"));
            let path = std::path::Path::new(&diag_path);
            if path.exists() {
                eprintln!("Appending diagnostics to {}", diag_path);
                std::fs::OpenOptions::new().append(true).open(path)
                    .expect("Failed to open diag CSV for append")
            } else {
                let mut f = File::create(path).expect("Failed to create diag CSV");
                writeln!(f, "{}", LatestDiag::csv_header()).unwrap();
                f.flush().unwrap();
                eprintln!("Diagnostics will be written to {}", diag_path);
                f
            }
        })
    } else {
        None
    };

    let wall_start = Instant::now();

    for (suite_idx, suite) in suites.iter().enumerate() {
        if suites.len() > 1 {
            let default_name = format!("suite-{}", suite_idx);
            let label = suite.name.as_deref().unwrap_or(&default_name);
            println!("\n=== Suite: {} ===", label);
            eprintln!("\n=== Suite: {} ===", label);
        }
        run_suite(suite, &mut csv_file, &mut diag_file, &completed);
    }

    let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    println!("\nTotal wall time: {:.1}ms", wall_ms);

    if let Some(p) = csv_path {
        eprintln!("Results written to {}", p);
    }
}
