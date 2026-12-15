//! Virtual Forest Benchmarking
//!
//! Generates proofs for forests far larger than can be physically built,
//! using JIT (just-in-time) node computation. Only the nodes on the proof
//! path are materialized; siblings get dummy hashes. Verification uses the
//! real verification interfaces from `merkle_bloom`.
//!
//! Proof types: `membership`, `membership_base`, `nonmembership`, `latest`,
//! the bucketed pair `latest_bucketed` / `monitor_bucketed` (one VRF label
//! per identity and leaf bucket — see `docs/virtual_bench_bucketed_spec.md`
//! and the README's "Bucketed labels, buckets, and structural epochs").
//!
//! `membership_base` is the paper's base construction (Algorithm 1), for
//! its Figure 2 only: the `membership` proof plus an opening of the key's
//! `k` bits in every filter on the path. No server sends it. A server's
//! membership proof opens the leaf's filter alone, because the auditor has
//! already checked that each parent's filter is the OR of its children's.
//!
//! One walk serves them all: [`ranged_recurse`], the bench's twin of
//! `prover::dfs_emit_ranged`, which streams the positional multi-label
//! absence script and — the bit a real node source does not need —
//! hashes the pinned leaves' paths for real so their membership proofs
//! rebuild the same roots the script does.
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

/// Entries hashed into a Bloom filter since the process started, counted at
/// every bloom-compute site (`compute_bloom_sparse`, the two dense
/// computes, and the cache's fine/coarse bucket pass). Divided by
/// `n_entries` it answers "how many times over did this run hash the
/// forest" — the number that says whether the reuse machinery is working.
static ENTRIES_HASHED: AtomicU64 = AtomicU64::new(0);

/// How many times a [`RunningView`] — the open bucket's filter, which
/// depends only on the forest config and never on the probe — was computed.
/// One per distinct (config, swap map) is the goal; one per probe was the
/// bug.
static RUNNING_VIEWS_BUILT: AtomicU64 = AtomicU64::new(0);

#[inline]
fn note_entries_hashed(n: u64) {
    ENTRIES_HASHED.fetch_add(n, Ordering::Relaxed);
}
use std::time::Instant;

use rayon::prelude::*;


use merkle_bloom::bloom::{
    bloom_hashes, bloom_hashes_array, combine_or_sparse, compute_chunk_tree_cache_sparse_deep_par,
    saturated_bloom_root, saturated_multi_proof, sparse_bit_set_multi_proof,
    sparse_zero_chunk_proof, verify_bloom_multi_proof, window_bit_range,
    windowed_zero_chunk_proof, BloomChunkProof, BloomMultiProof, ProofWindow, SimpleBloom,
};
use merkle_bloom::buckets::bucket_of;
use merkle_bloom::fmn::{leaf_digest, size_has_filter};
use merkle_bloom::proofs::{
    LabelRange, LatestProof, MembershipLevel, MembershipProof, NonMembershipProof, ScriptWriter,
    TAG_LEAF, TAG_NODE, TAG_RUN,
};
use merkle_bloom::trie::{key_hash, Absence, EntryTrie, TrieError};
use merkle_bloom::bucketed::{
    lookup_absence_set, monitor_absence_set, verify_bucketed_lookup, verify_bucketed_monitor,
    AbsentLabel, BucketedAbsenceProof, BucketedLookupProof,
};
use merkle_bloom::vrf::{self, bucket_alpha};
use merkle_bloom::{h3, FMNForest, INNER_HASH_PREFIX};
/// Deep-cache skip for the bench (was `virtual_latest::LEAF_SKIP_LEVELS`).
const LEAF_SKIP_LEVELS: u32 = 5;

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

    /// Derive (key, value) for the entry at global position `index`.
    fn entry(&self, index: u64) -> (Vec<u8>, Vec<u8>) {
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

    /// Derive only the key for an entry (skips value derivation).
    fn entry_key_only(&self, index: u64) -> [u8; 16] {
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

    /// Opaque PRF-derived `trie_root` for a leaf whose entry trie the
    /// verifier never reconstructs: LEAF_EPOCH and LEAF_BLOOM carry the
    /// trie root verbatim into `leaf_digest` without binding it to
    /// anything, exactly as `dummy_bloom_root` rides an Epoch cover. A
    /// leaf that must show a real trie proof (LEAF_TRIE / LEAF_ENTRY, or
    /// the probed leaf of a membership proof) uses its real root instead.
    fn dummy_trie_root(&self, leaf_idx: u64) -> [u8; 32] {
        let mut input = Vec::with_capacity(5 + 8);
        input.extend_from_slice(b"dtr\0\0");
        input.extend_from_slice(&leaf_idx.to_be_bytes());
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

/// Per-sweep "planted" entries: global entry index → overriding key.
/// Used by the shared-labels bench scheme, where the same set of fixed
/// keys K₁..K_N is planted at a different set of positions each sweep.
/// Absent (`None`) for all non-shared-labels runs.
type SwapMap = HashMap<u64, [u8; 16]>;

#[derive(Clone)]
struct VirtualForestConfig {
    /// Entries (labels) in the forest. This is the "size" a suite names.
    n_entries: u64,
    /// Entries per FMN leaf (C). Always >= 1; 1 reproduces the
    /// one-entry-per-leaf regime the forest used before multi-entry leaves.
    entries_per_leaf: u64,
    /// `ceil(n_entries / entries_per_leaf)` — the MMR counts LEAVES.
    n_leaves: u64,
    m: u32,
    k: u32,
    lam: u32,
    /// Leaves per bucket — a power of two. Nodes of more than this
    /// many leaves carry NO filter, so it decides the shape of every node
    /// this bench hashes and every token it emits.
    bucket_leaves: u64,
    seed: [u8; 32],
    n_epochs: u64,
    /// Entries added per epoch (0 = one epoch covering everything). A
    /// multiple of `entries_per_leaf`, so no leaf straddles an epoch.
    entries_per_epoch: u64,
    update_rate: f64,
    /// Optional per-sweep label overrides.  When Some, `entry_key_only` and
    /// `entry_key_value` return the overriding key for planted positions.
    /// The value field of planted entries is left as the PRF-derived value
    /// (we only swap keys, not values — simplifies downstream).
    swaps: Option<Arc<SwapMap>>,
}

impl VirtualForestConfig {
    /// Derive the entries/leaves split from a suite's `(size, cap,
    /// entries_per_epoch)`. `cap == 0` means "unbounded": one leaf per
    /// epoch, i.e. `C = entries_per_epoch` (or the whole forest when
    /// there is a single epoch).
    fn new(
        n_entries: u64,
        max_entries_per_leaf: u64,
        entries_per_epoch: u64,
        m: u32,
        k: u32,
        lam: u32,
        bucket_leaves: u64,
        seed: [u8; 32],
        update_rate: f64,
    ) -> Self {
        assert!(n_entries > 0, "n_entries must be > 0");
        merkle_bloom::fmn::check_bucket_leaves(bucket_leaves, "VirtualForestConfig::new");
        let c = if max_entries_per_leaf > 0 {
            max_entries_per_leaf
        } else if entries_per_epoch > 0 {
            entries_per_epoch
        } else {
            n_entries
        };
        let c = c.min(n_entries).max(1);
        if entries_per_epoch > 0 {
            assert!(
                entries_per_epoch % c == 0,
                "entries_per_leaf ({}) must divide entries_per_epoch ({}) — \
                 otherwise a leaf would straddle two epochs, which the real \
                 batch slicing never does",
                c, entries_per_epoch,
            );
        }
        VirtualForestConfig {
            n_entries,
            entries_per_leaf: c,
            n_leaves: (n_entries + c - 1) / c,
            m,
            k,
            lam,
            bucket_leaves,
            seed,
            n_epochs: if entries_per_epoch == 0 { 0 } else { n_entries / entries_per_epoch },
            entries_per_epoch,
            update_rate,
            swaps: None,
        }
    }

    fn leaf_gen(&self) -> LeafGen {
        LeafGen::new(self.seed)
    }

    /// Entries `[lo, hi)` held by leaves `[leaf_base, leaf_base + count)`.
    /// The forest's last leaf is short when `C` does not divide `n_entries`.
    #[inline]
    fn entry_range(&self, leaf_base: u64, count: u64) -> (u64, u64) {
        let lo = (leaf_base * self.entries_per_leaf).min(self.n_entries);
        let hi = ((leaf_base + count) * self.entries_per_leaf).min(self.n_entries);
        (lo, hi)
    }

    /// How many entries the leaf at `leaf_idx` holds (>= 1).
    #[inline]
    fn leaf_n_entries(&self, leaf_idx: u64) -> u64 {
        let (lo, hi) = self.entry_range(leaf_idx, 1);
        debug_assert!(hi > lo, "leaf {} holds no entries", leaf_idx);
        hi - lo
    }

    /// The leaf holding the entry at `entry_idx`.
    #[inline]
    fn leaf_of_entry(&self, entry_idx: u64) -> u64 {
        entry_idx / self.entries_per_leaf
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
    /// global leaf index.  Walks the MMR bits directly — no Vec allocation
    /// (this sits on the per-proof path).
    fn locate_leaf(&self, global_idx: u64) -> (usize, u64, u64, u64) {
        let mut offset = 0u64;
        let mut i = 0usize;
        for bit in (0..64).rev() {
            if self.n_leaves & (1u64 << bit) != 0 {
                let sz = 1u64 << bit;
                if global_idx < offset + sz {
                    return (i, offset, sz, global_idx - offset);
                }
                offset += sz;
                i += 1;
            }
        }
        panic!("global_idx {} out of range (n_leaves={})", global_idx, self.n_leaves);
    }

    /// Epoch for a given global ENTRY index.
    /// Simple model: entries in sequential blocks per epoch, with update_rate
    /// fraction of each epoch's entries reusing keys from epoch 0.
    fn entry_epoch(&self, entry_idx: u64) -> u64 {
        if self.n_epochs == 0 {
            return 0;
        }
        let epoch = entry_idx / self.entries_per_epoch;
        epoch.min(self.n_epochs - 1)
    }

    /// Epoch of the leaf at `leaf_idx` — the epoch of its last entry.
    /// `entries_per_leaf` divides `entries_per_epoch`, so every entry of a
    /// leaf shares this epoch.
    #[inline]
    fn leaf_epoch(&self, leaf_idx: u64) -> u64 {
        let (_, hi) = self.entry_range(leaf_idx, 1);
        self.entry_epoch(hi - 1)
    }

    /// For an entry at `entry_idx`, return the key to use. If update_rate > 0
    /// and this entry is in a later epoch, it may reuse a key from epoch 0.
    /// If swaps are active and this index is planted, the overriding key
    /// replaces the PRF-derived one (value stays PRF-derived).
    fn entry_key_value(&self, global_idx: u64) -> (Vec<u8>, Vec<u8>, u64) {
        let gen = self.leaf_gen();
        let epoch = self.entry_epoch(global_idx);

        // Check for planted-key override first.  Value stays PRF-derived.
        if let Some(ref swaps) = self.swaps {
            if let Some(overriding_key) = swaps.get(&global_idx) {
                let (_, value) = gen.entry(global_idx);
                return (overriding_key.to_vec(), value, epoch);
            }
        }

        if epoch > 0 && self.update_rate > 0.0 {
            // Deterministically decide if this entry is an update
            let mut update_input = Vec::with_capacity(8 + 8);
            update_input.extend_from_slice(b"upd\0");
            update_input.extend_from_slice(&global_idx.to_be_bytes());
            let h = blake3::keyed_hash(&self.seed, &update_input);
            let r = u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap()) as f64
                / u64::MAX as f64;
            if r < self.update_rate {
                // Reuse a key from epoch 0
                let epoch_start = epoch * self.entries_per_epoch;
                let orig_idx = global_idx - epoch_start;
                let (key, _) = gen.entry(orig_idx);
                let (_, value) = gen.entry(global_idx); // fresh value
                return (key, value, epoch);
            }
        }
        let (key, value) = gen.entry(global_idx);
        (key, value, epoch)
    }

    /// Key-only variant of entry_key_value — skips value derivation.
    fn entry_key_only(&self, global_idx: u64) -> [u8; 16] {
        // Planted-key override takes precedence over PRF derivation.
        if let Some(ref swaps) = self.swaps {
            if let Some(overriding_key) = swaps.get(&global_idx) {
                return *overriding_key;
            }
        }

        let gen = self.leaf_gen();
        let epoch = self.entry_epoch(global_idx);
        if epoch > 0 && self.update_rate > 0.0 {
            let mut update_input = [0u8; 12];
            update_input[..4].copy_from_slice(b"upd\0");
            update_input[4..].copy_from_slice(&global_idx.to_be_bytes());
            let h = blake3::keyed_hash(&self.seed, &update_input);
            let r = u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap()) as f64
                / u64::MAX as f64;
            if r < self.update_rate {
                let epoch_start = epoch * self.entries_per_epoch;
                let orig_idx = global_idx - epoch_start;
                return gen.entry_key_only(orig_idx);
            }
        }
        gen.entry_key_only(global_idx)
    }

    /// True if any planted-swap entry lies under leaves `[base, base+size)`.
    /// O(|swaps|) in the worst case; swaps are small (N ~= suite.probes),
    /// so this is effectively O(1).
    fn subtree_has_swap(&self, base: u64, size: u64) -> bool {
        if let Some(ref swaps) = self.swaps {
            let (lo, hi) = self.entry_range(base, size);
            swaps.keys().any(|&p| p >= lo && p < hi)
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
        self.leaf_epoch((base + size - 1).min(self.n_leaves - 1))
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

/// Derive the i-th plant position for sweep s — a global ENTRY index within
/// the target epoch's entry range.  Deterministic in (seed, sweep_idx, i).
fn derive_plant_position(
    seed: &[u8; 32],
    sweep_idx: usize,
    i: usize,
    target_epoch: u64,
    entries_per_epoch: u64,
    epoch_width_or_cap: u64,
) -> u64 {
    let mut input = [0u8; 24];
    input[..4].copy_from_slice(b"fxp\0");
    input[4..12].copy_from_slice(&(sweep_idx as u64).to_be_bytes());
    input[12..20].copy_from_slice(&(i as u64).to_be_bytes());
    let h = blake3::keyed_hash(seed, &input);
    let offset = u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap()) % epoch_width_or_cap;
    target_epoch * entries_per_epoch + offset
}

/// Build the per-sweep SwapMap: { plant_position_i -> K_i }.  `n_probes`
/// controls how many labels are planted (same value as suite.probes, also
/// the number of probes per sweep).
fn build_sweep_swaps(
    seed: &[u8; 32],
    sweep_idx: usize,
    target_epoch: u64,
    entries_per_epoch: u64,
    n_probes: usize,
    n_entries_total: u64,
) -> (SwapMap, Vec<u64>) {
    // The epoch's usable entry range.  `entries_per_epoch` can slightly overrun
    // the last epoch; cap at total.
    let epoch_start = target_epoch * entries_per_epoch;
    let epoch_end = std::cmp::min(epoch_start.saturating_add(entries_per_epoch), n_entries_total);
    let width = epoch_end.saturating_sub(epoch_start).max(1);

    let mut swaps: SwapMap = HashMap::with_capacity(n_probes);
    let mut positions: Vec<u64> = Vec::with_capacity(n_probes);
    for i in 0..n_probes {
        // Reject collisions so each probe has a distinct position.  With
        // n_probes << width this terminates fast.
        let mut attempt = i;
        let pos = loop {
            let p = derive_plant_position(seed, sweep_idx, attempt, target_epoch, entries_per_epoch, width);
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

/// Compute the sparse bloom indices for all leaves in [base..base+count) —
/// the OR over every ENTRY those leaves hold.
fn compute_bloom_sparse(
    config: &VirtualForestConfig,
    base: u64,
    count: u64,
) -> Vec<u32> {
    let (lo, hi) = config.entry_range(base, count);
    note_entries_hashed(hi - lo);
    let mut all_indices: Vec<u32> =
        Vec::with_capacity((hi - lo) as usize * config.k as usize);
    for i in lo..hi {
        let key = config.entry_key_only(i);
        let positions = bloom_hashes_array::<4>(&key, config.m, config.k);
        for &p in &positions[..config.k as usize] {
            all_indices.push(p as u32);
        }
    }
    all_indices.sort_unstable();
    all_indices.dedup();
    all_indices
}

/// Above this many entries in one leaf, build the filter densely and read
/// its set bits off the bit array. `compute_bloom_sparse` allocates
/// `k · entries` u32s before deduplicating, which at an unbounded cap
/// (a leaf per epoch) would be far larger than the `2^m` filter itself.
const LEAF_DENSE_THRESHOLD: u64 = 1 << 16;

/// The sparse bloom indices of ONE leaf — its committed filter.
fn leaf_bloom_indices(config: &VirtualForestConfig, leaf_idx: u64) -> Vec<u32> {
    if config.leaf_n_entries(leaf_idx) >= LEAF_DENSE_THRESHOLD {
        return compute_bloom_sparse_par(config, leaf_idx, 1);
    }
    compute_bloom_sparse(config, leaf_idx, 1)
}

/// Entries per parallel block of [`compute_bloom_sparse_par`]: a few
/// milliseconds of hashing each, so a node of 10^5 entries still splits
/// across the machine and a node of 10^7 does not spawn a million tasks.
const SPARSE_PAR_BLOCK_ENTRIES: u64 = 1 << 16;

/// [`compute_bloom_sparse`] in parallel: the same sorted, deduplicated
/// index list, hashed in blocks and merged by one parallel sort.
///
/// This is what a node too big for the serial sparse path and too empty
/// for a dense filter gets. A dense build — hash into per-worker `2^m/8`
/// accumulators, OR them, scan the bits back out — costs the accumulators,
/// not the entries: 24 workers × 128 MB faulted in, OR-ed and scanned for a
/// node of 84,000 entries is ~0.35 s at m = 30, and a grid cell's sweeps
/// compute hundreds of such nodes. Here the work is `k · entries` u32s and their
/// sort, spread over the threads — for that node, a few milliseconds.
fn compute_bloom_sparse_par(
    config: &VirtualForestConfig,
    base: u64,
    count: u64,
) -> Vec<u32> {
    let (lo, hi) = config.entry_range(base, count);
    note_entries_hashed(hi - lo);
    let n_blocks = (hi - lo + SPARSE_PAR_BLOCK_ENTRIES - 1) / SPARSE_PAR_BLOCK_ENTRIES;
    let blocks: Vec<Vec<u32>> = (0..n_blocks)
        .into_par_iter()
        .map(|b| {
            let b_lo = lo + b * SPARSE_PAR_BLOCK_ENTRIES;
            let b_hi = (b_lo + SPARSE_PAR_BLOCK_ENTRIES).min(hi);
            let mut v: Vec<u32> = Vec::with_capacity((b_hi - b_lo) as usize * config.k as usize);
            for i in b_lo..b_hi {
                let key = config.entry_key_only(i);
                let positions = bloom_hashes_array::<4>(&key, config.m, config.k);
                for &p in &positions[..config.k as usize] {
                    v.push(p as u32);
                }
            }
            v.sort_unstable();
            v.dedup();
            v
        })
        .collect();
    let mut all: Vec<u32> = Vec::with_capacity(blocks.iter().map(|b| b.len()).sum());
    for b in blocks {
        all.extend_from_slice(&b);
    }
    all.par_sort_unstable();
    all.dedup();
    all
}

/// Build a dense bloom in parallel, then extract sorted sparse indices.
/// Much faster than compute_bloom_sparse for large trees: avoids sorting O(n*k) entries
/// by setting bits directly in per-thread blooms, OR-ing them together, then scanning bits.
/// Parallel dense bloom computation returning only the SimpleBloom (no index
/// extraction).  Use this in paths where the caller only needs the dense bloom
/// and would discard the indices anyway.
///
/// Safe to call from within a Rayon worker: `BatchCache::get_or_compute` no
/// longer holds any lock while running compute closures (callers that race an
/// in-flight compute duplicate instead of blocking), so the historical
/// nested-rayon deadlock pre-condition — workers parked on a slot mutex the
/// computing thread needs to make progress — cannot arise.
fn compute_bloom_dense_par_no_indices(
    config: &VirtualForestConfig,
    base: u64,
    count: u64,
) -> SimpleBloom {
    dense_or_over_entries(config, base, count)
}

/// Total bytes of per-worker dense accumulators ONE parallel compute may
/// hold. `fold` allocates a fresh `2^m/8` bloom per rayon SPLIT, not per
/// thread — dozens of 537 MB arrays for a single node at `m = 32` — so the
/// split count is fixed here instead, bounded by both the worker count and
/// this budget.
const DENSE_ACCUM_BUDGET_BYTES: u64 = 4 << 30;

/// Entries a dense worker must have to be worth its accumulator: one
/// `2^m/8` array is faulted in, OR-ed into the reduction and dropped per
/// worker, ~40 ms at m = 30 — about what a worker spends hashing this many
/// entries. Below it, another worker costs more than it saves.
const DENSE_MIN_ENTRIES_PER_WORKER: u64 = 1 << 20;

/// The OR of the filters of every entry under leaves `[base, base+count)`,
/// hashed in parallel into a bounded number of dense accumulators.
fn dense_or_over_entries(
    config: &VirtualForestConfig,
    base: u64,
    count: u64,
) -> SimpleBloom {
    let (entry_lo, entry_hi) = config.entry_range(base, count);
    let n_entries = entry_hi - entry_lo;
    note_entries_hashed(n_entries);
    let bloom_bytes = ((1u64 << config.m) / 8).max(1);
    let by_budget = (DENSE_ACCUM_BUDGET_BYTES / bloom_bytes).max(1);
    let by_work = (n_entries / DENSE_MIN_ENTRIES_PER_WORKER).max(1);
    let workers = (rayon::current_num_threads() as u64).max(1).min(by_budget).min(by_work);
    let per_worker = (n_entries + workers - 1) / workers;
    if per_worker == 0 {
        return SimpleBloom::new(config.m, config.k, config.lam);
    }
    (0..workers)
        .into_par_iter()
        .map(|w| {
            let start = w * per_worker;
            let end = (start + per_worker).min(n_entries);
            let mut bloom = SimpleBloom::new(config.m, config.k, config.lam);
            for i in start..end {
                let key = config.entry_key_only(entry_lo + i);
                let positions = bloom_hashes_array::<4>(&key, config.m, config.k);
                for &p in &positions[..config.k as usize] {
                    let idx = p as usize;
                    bloom.bits[idx / 8] |= 1 << (idx % 8);
                }
            }
            bloom
        })
        // `reduce_with` so the identity never allocates another 2^m/8 array.
        .reduce_with(|mut a, b| {
            a.combine_or_into(&b);
            a
        })
        .unwrap_or_else(|| SimpleBloom::new(config.m, config.k, config.lam))
}

/// The filter of leaves `[base, base + count)`, hashed directly — no fine
/// buckets, no hierarchy.
///
/// Dense or sparse by how many ENTRIES the range holds, never by how many
/// LEAVES: `compute_bloom_sparse` pushes `k · entries` u32s and sorts them
/// single-threaded, so one 16,384-leaf sibling of 10,500-entry leaves is
/// 1.7·10^8 entries → 1.4 GB of indices and one sort, where the dense
/// filter is `2^m/8` bytes built in parallel. Both thresholds this replaces
/// were written when a leaf held one entry. The bit set is the same either
/// way, so no proof byte moves — only who computes it and how.
/// `prefer_dense` says which cost matters for this node.
///
/// A DENSE entry can carry the deep chunk-tree cache, which turns an opening
/// from `O(2^m / lam)` hashes into ~31 — and the hierarchy's nodes, the bucket
/// roots above all, are opened once per probe, so they take the memory.
/// Everything else (the nodes an FP descent reaches, cached on demand) is
/// opened rarely and would rather be small: one 8-leaf node at the Feb-2026 rate
/// is 168,000 set bits = 672 KB sparse against `2^m/8` = 268 MB dense at
/// m = 31, and a grid cell caches hundreds of them.
fn direct_bloom(
    config: &VirtualForestConfig,
    base: u64,
    count: u64,
    prefer_dense: bool,
) -> CachedBloomData {
    let (lo, hi) = config.entry_range(base, count);
    let n_entries = hi - lo;
    if !dense_by_entries(config.m, config.k, n_entries, prefer_dense) {
        if n_entries < LEAF_DENSE_THRESHOLD {
            // Small enough that the serial sparse path is the cheap one.
            return CachedBloomData::Sparse(compute_bloom_sparse(config, base, count));
        }
        return CachedBloomData::Sparse(compute_bloom_sparse_par(config, base, count));
    }
    let bloom = dense_or_over_entries(config, base, count);
    if bloom.is_saturated() {
        return CachedBloomData::Saturated;
    }
    CachedBloomData::Dense(bloom)
}

/// Whether a node holding `n_entries` entries takes the DENSE representation
/// — the one rule [`direct_bloom`] and the from-lists builders share, so a
/// node lands in the same form whichever of them computes it.
///
/// `4 · k · entries` bounds the sparse list before dedup, so the choice is
/// made without materializing either representation.
fn dense_by_entries(m: u32, k: u32, n_entries: u64, prefer_dense: bool) -> bool {
    if n_entries < LEAF_DENSE_THRESHOLD {
        return false;
    }
    let dense_bytes = (1u64 << m) / 8;
    prefer_dense || 4 * k as u64 * n_entries >= dense_bytes
}

/// OR a sorted index list into a bit array.
#[inline]
fn or_indices_into(bits: &mut [u8], indices: &[u32]) {
    for &idx in indices {
        bits[idx as usize / 8] |= 1 << (idx as usize % 8);
    }
}

// ============================================================================
// Per-leaf index lists: hash a bucket ONCE, build its nodes by merging
// ============================================================================
//
// What a sweep costs is the in-bucket nodes its probes' paths touch: the
// latest-only cache stores no per-leaf filters (`save_memory`), and the
// target bucket holds the sweep's planted entries, so its hierarchy root
// is bypassed too. The pinned leaves' ancestors and siblings span every
// level of the bucket, so hashing each node from its own entries would hash
// the bucket several times over — billions of entries per sweep at the
// 11.4-day window. The entries never
// change between the levels: a node's filter is the OR of its leaves'
// filters. So hash each leaf of the bucket once into a sorted index list,
// and build every node from the lists — linear merges at the sparse levels,
// bit-sets and dense ORs above. Same bits, no entry hashed twice.

/// Set-bit indices a dense worker should own before it is worth its own
/// `2^m/8` accumulator — the index-list twin of
/// `DENSE_MIN_ENTRIES_PER_WORKER` (k = 2 indices per entry).
const DENSE_MIN_INDICES_PER_WORKER: u64 = 1 << 21;

/// Default byte budget of [`LeafListStore`]: a bucket's lists are
/// `k · entries · 4` bytes — 2.75 GB at the 11.4-day window — and a cell
/// visits ~26 distinct buckets across its three proof types.
const LEAF_LISTS_MAX_BYTES: u64 = 48 << 30;

/// The sorted, deduplicated set-bit indices of every leaf in `[leaf_lo,
/// leaf_hi)` — one bucket, hashed once.
struct LeafLists {
    leaf_lo: u64,
    leaf_hi: u64,
    /// `lists[i]` is the filter of leaf `leaf_lo + i`. Shared pointers, so
    /// re-planting a handful of leaves clones ~45 `Arc`s, not the bucket.
    lists: Vec<Arc<Vec<u32>>>,
}

impl LeafLists {
    /// Hash every leaf of the range, in parallel across leaves. `config`'s
    /// swap map is honoured, as in every other bloom compute.
    fn build(config: &VirtualForestConfig, leaf_lo: u64, leaf_hi: u64) -> Self {
        assert!(leaf_lo < leaf_hi && leaf_hi <= config.n_leaves, "empty or out-of-forest leaf range");
        let lists: Vec<Arc<Vec<u32>>> = (leaf_lo..leaf_hi)
            .into_par_iter()
            .map(|leaf| {
                let mut v = leaf_bloom_indices(config, leaf);
                v.shrink_to_fit();
                Arc::new(v)
            })
            .collect();
        LeafLists { leaf_lo, leaf_hi, lists }
    }

    /// These lists with the leaves `swapped` plants into re-hashed under its
    /// swap map — what a sweep's forest looks like, from the unswapped
    /// bucket. A planted label changes one leaf's filter and nothing else's.
    fn with_swaps(&self, swapped: &VirtualForestConfig) -> Self {
        let mut lists = self.lists.clone();
        if let Some(sw) = &swapped.swaps {
            let mut leaves: Vec<u64> = sw
                .keys()
                .map(|&e| swapped.leaf_of_entry(e))
                .filter(|&l| l >= self.leaf_lo && l < self.leaf_hi)
                .collect();
            leaves.sort_unstable();
            leaves.dedup();
            let fresh: Vec<(u64, Arc<Vec<u32>>)> = leaves
                .par_iter()
                .map(|&l| {
                    let mut v = leaf_bloom_indices(swapped, l);
                    v.shrink_to_fit();
                    (l, Arc::new(v))
                })
                .collect();
            for (l, v) in fresh {
                lists[(l - self.leaf_lo) as usize] = v;
            }
        }
        LeafLists { leaf_lo: self.leaf_lo, leaf_hi: self.leaf_hi, lists }
    }

    fn covers(&self, base: u64, size: u64) -> bool {
        base >= self.leaf_lo && base + size <= self.leaf_hi
    }

    fn bytes(&self) -> u64 {
        self.lists.iter().map(|l| 32 + l.capacity() as u64 * 4).sum()
    }

    fn leaves(&self, base: u64, size: u64) -> &[Arc<Vec<u32>>] {
        assert!(self.covers(base, size), "leaves [{base}, {}) outside the lists", base + size);
        let a = (base - self.leaf_lo) as usize;
        &self.lists[a..a + size as usize]
    }

    /// The dense OR of the leaves' lists, bit-set in parallel into a bounded
    /// number of accumulators — `dense_or_over_entries` without the hashing.
    fn dense_or(&self, base: u64, size: u64, m: u32, k: u32, lam: u32) -> SimpleBloom {
        let leaves = self.leaves(base, size);
        let n_idx: u64 = leaves.iter().map(|l| l.len() as u64).sum();
        let bloom_bytes = ((1u64 << m) / 8).max(1);
        let by_budget = (DENSE_ACCUM_BUDGET_BYTES / bloom_bytes).max(1);
        let by_work = (n_idx / DENSE_MIN_INDICES_PER_WORKER).max(1);
        let workers = (rayon::current_num_threads() as u64)
            .max(1)
            .min(by_budget)
            .min(by_work)
            .min(leaves.len().max(1) as u64) as usize;
        let per_worker = (leaves.len() + workers - 1) / workers;
        leaves
            .par_chunks(per_worker.max(1))
            .map(|chunk| {
                let mut bloom = SimpleBloom::new(m, k, lam);
                for list in chunk {
                    or_indices_into(&mut bloom.bits, list);
                }
                bloom
            })
            .reduce_with(|mut a, b| {
                a.combine_or_into(&b);
                a
            })
            .unwrap_or_else(|| SimpleBloom::new(m, k, lam))
    }

    /// The sorted, deduplicated union of the leaves' lists.
    fn sparse_union(&self, base: u64, size: u64) -> Vec<u32> {
        let leaves = self.leaves(base, size);
        if leaves.len() == 1 {
            return leaves[0].as_ref().clone();
        }
        let total: usize = leaves.iter().map(|l| l.len()).sum();
        let mut all: Vec<u32> = Vec::with_capacity(total);
        for l in leaves {
            all.extend_from_slice(l);
        }
        if all.len() >= SPARSE_PAR_BLOCK_ENTRIES as usize {
            all.par_sort_unstable();
        } else {
            all.sort_unstable();
        }
        all.dedup();
        all.shrink_to_fit();
        all
    }

    /// The filter of leaves `[base, base + size)`, in the representation
    /// [`direct_bloom`] would choose for it — the same bit set, from the
    /// lists instead of the entries.
    fn node_bloom(
        &self,
        config: &VirtualForestConfig,
        base: u64,
        size: u64,
        prefer_dense: bool,
    ) -> CachedBloomData {
        let (lo, hi) = config.entry_range(base, size);
        if !dense_by_entries(config.m, config.k, hi - lo, prefer_dense) {
            return CachedBloomData::Sparse(self.sparse_union(base, size));
        }
        let bloom = self.dense_or(base, size, config.m, config.k, config.lam);
        if bloom.is_saturated() {
            return CachedBloomData::Saturated;
        }
        CachedBloomData::Dense(bloom)
    }
}

/// The UNSWAPPED lists of the buckets a run has visited, kept across sweeps
/// and proof types under a byte budget (insertion order out). The three
/// sweep types of a cell walk the same forest: `latest` and
/// `latest_bucketed` target the same leaf at each sweep point, and the
/// monitor ladder's buckets are the newest few — so a bucket hashed for one
/// type is a lookup for the next. A sweep then re-hashes only the leaves it
/// plants ([`LeafLists::with_swaps`]).
struct LeafListStore {
    inner: Mutex<(HashMap<(u64, u64), Arc<LeafLists>>, std::collections::VecDeque<(u64, u64)>, u64)>,
    max_bytes: u64,
    builds: AtomicU64,
    hits: AtomicU64,
}

impl LeafListStore {
    fn new(max_bytes: u64) -> Self {
        LeafListStore {
            inner: Mutex::new((HashMap::new(), std::collections::VecDeque::new(), 0)),
            max_bytes,
            builds: AtomicU64::new(0),
            hits: AtomicU64::new(0),
        }
    }

    /// The lists of leaves `[lo, hi)` under `base_config`, which must carry
    /// NO swap map — a planted forest's lists are derived from these, never
    /// stored. Returns whether this call built them.
    fn get_or_build(&self, base_config: &VirtualForestConfig, lo: u64, hi: u64) -> (Arc<LeafLists>, bool) {
        assert!(base_config.swaps.is_none(), "the leaf-list store holds unswapped lists only");
        if let Some(l) = self.inner.lock().unwrap().0.get(&(lo, hi)) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return (Arc::clone(l), false);
        }
        // Built outside the lock, as every cache here does.
        let built = Arc::new(LeafLists::build(base_config, lo, hi));
        self.builds.fetch_add(1, Ordering::Relaxed);
        let bytes = built.bytes();
        let mut guard = self.inner.lock().unwrap();
        let (map, order, held) = &mut *guard;
        if let Some(l) = map.get(&(lo, hi)) {
            return (Arc::clone(l), true);
        }
        map.insert((lo, hi), Arc::clone(&built));
        order.push_back((lo, hi));
        *held += bytes;
        while *held > self.max_bytes && order.len() > 1 {
            if let Some(evict) = order.pop_front() {
                if let Some(gone) = map.remove(&evict) {
                    *held = held.saturating_sub(gone.bytes());
                }
            }
        }
        (built, true)
    }

    fn held_bytes(&self) -> u64 {
        self.inner.lock().unwrap().2
    }
}

/// The false-positive rate of a `k`-hash filter of `2^m` bits holding
/// `n_entries` labels: `(1 - exp(-k·n/2^m))^k`.
fn bloom_fp_rate(n_entries: u64, m: u32, k: u32) -> f64 {
    let ratio = (k as f64) * (n_entries as f64) / ((1u64 << m) as f64);
    (1.0 - (-ratio).exp()).powi(k as i32)
}

/// Estimate the BFS depth at which false positives stop for non-membership.
/// Returns the number of levels below the root where FP rate drops below
/// threshold. `n_entries` counts ENTRIES under the root: what fills a
/// filter is labels, not leaves.
#[allow(dead_code)]
fn estimate_fp_depth(n_entries: u64, m: u32, k: u32, threshold: f64) -> u32 {
    // FP rate at depth d (subtree has n_entries / 2^d entries):
    // fp = (1 - exp(-k * n / 2^m))^k
    for d in 0..64 {
        let subtree_leaves = n_entries >> d;
        if subtree_leaves == 0 {
            return d;
        }
        if bloom_fp_rate(subtree_leaves, m, k) < threshold {
            return d;
        }
    }
    64
}

/// Uncached false-positive fetches ONE probe may make below the hierarchy
/// before it is worth another cached level.
///
/// A probe's absence walk opens every bucket root (cached). Each root
/// answers a false positive with probability `fp`, and the walk then fetches
/// BOTH children to prove the label absent there — so the expected fetches
/// at the next level are `2 · fp · fetches at this level`, chained down.
/// The hierarchy stops at the first level whose children would see fewer
/// than this many per probe. Half a fetch per probe is ~10 uncached nodes
/// per 20-probe sweep, each `entries / 2^(d+1)` hashed and merkleized, and
/// they land in the cross-sweep cache for the sweeps after.
const FP_FETCHES_PER_PROBE_THRESHOLD: f64 = 0.5;

/// How many levels below the bucket roots the hierarchy keeps, by the
/// expected number of uncached false-positive fetches a probe would make
/// without them.
///
/// The rule this replaces asked whether a ROOT's own FP rate was under 5%
/// — and stopped at the roots for 2.2%. What that misses is that the
/// forest has `n_buckets` of them: at 2^34 entries over 2.8-day windows a
/// probe opens 200 roots, false-positives into 4.4, and fetches 8.8 of
/// their 4096-leaf children — 43M entries hashed and a `2^m`-bit
/// merkleize each, ~1 s on 24 cores — for nothing the proof needs but two
/// zero proofs. Twenty probes a sweep put 531 such nodes (11·10^9 entries)
/// in one warmup, 500 s, and at 136 MB apiece they overflowed the
/// cross-sweep cache and were computed AGAIN in the probe pass. One more
/// level in the hierarchy (600 nodes instead of 200, 82 GB at m = 30) is
/// the same hashing once, at build time, in parallel.
fn fp_descent_depth(n_buckets: u64, bucket_entries: u64, m: u32, k: u32) -> u32 {
    let mut fetches = n_buckets as f64;
    for d in 0..64 {
        let entries_here = bucket_entries >> d;
        if entries_here == 0 {
            return d;
        }
        let next = fetches * bloom_fp_rate(entries_here, m, k) * 2.0;
        if next < FP_FETCHES_PER_PROBE_THRESHOLD {
            return d;
        }
        fetches = next;
    }
    64
}

// ============================================================================
// Leaf hash computation
// ============================================================================

/// The entries of one FMN leaf, in forest order.
fn leaf_entries(config: &VirtualForestConfig, leaf_idx: u64) -> Vec<(Vec<u8>, Vec<u8>)> {
    let (lo, hi) = config.entry_range(leaf_idx, 1);
    (lo..hi)
        .map(|i| {
            let (key, value, _) = config.entry_key_value(i);
            (key, value)
        })
        .collect()
}

/// Build the leaf's sparse Merkle prefix tree (the CONIKS / IETF KEYTRANS
/// prefix tree). `O(C)` hashes; the
/// caller memoizes through [`BloomCache::leaf_trie`] where a leaf is
/// likely to be revisited.
fn build_leaf_trie(config: &VirtualForestConfig, leaf_idx: u64) -> EntryTrie {
    EntryTrie::build(leaf_entries(config, leaf_idx)).unwrap_or_else(|e| {
        panic!("leaf {} does not form a canonical entry trie: {:?}", leaf_idx, e)
    })
}

/// The probed leaf's trie, from the cache when one is available.
///
/// A leaf holding a planted label is built fresh every time: the memo is
/// keyed by leaf index alone, and the same leaf can carry different
/// planted labels in different sweeps, so a hit would hand back a trie
/// that is missing the label this sweep planted. Unplanted leaves are the
/// same in every sweep and memoize safely.
fn leaf_trie(
    config: &VirtualForestConfig,
    cache: Option<&BloomCache>,
    leaf_idx: u64,
) -> Arc<EntryTrie> {
    match cache {
        Some(c) if !config.subtree_has_swap(leaf_idx, 1) => c.leaf_trie(config, leaf_idx),
        _ => Arc::new(build_leaf_trie(config, leaf_idx)),
    }
}

/// The single Bloom opening of a membership proof: a multi-proof that all
/// `k` of the key's bits are set in its own leaf's filter.
///
/// A leaf filter holds at most `k·C` bits out of `2^m`, so the sparse
/// provers open it for O(set bits) rather than materializing `2^m/8`
/// bytes (16 MB at the design point) per proof.
fn sparse_leaf_multi_proof(
    indices: &[u32],
    key: &[u8],
    m: u32,
    k: u32,
    lam: u32,
) -> BloomMultiProof {
    sparse_bit_set_multi_proof(indices, key, m, k, lam)
        .expect("the probed key is in its own leaf's filter")
}

/// `membership_base`'s opening at one level of the path: the key's `k`
/// bits in that node's filter (Algorithm 1, ProveMembership). A saturated
/// filter commits the canonical constant, and the canonical empty proof
/// opens it.
fn level_opening(data: &CachedBloomData, key: &[u8], m: u32, k: u32, lam: u32) -> BloomMultiProof {
    if data.is_saturated(m) {
        return saturated_multi_proof();
    }
    match data {
        CachedBloomData::Sparse(indices) => sparse_bit_set_multi_proof(indices, key, m, k, lam)
            .expect("the probed key is in every filter on its path"),
        CachedBloomData::Dense(bloom) => bloom
            .prove_bit_set_multi(key)
            .expect("the probed key is in every filter on its path"),
        CachedBloomData::Saturated => unreachable!("is_saturated() covers this variant"),
    }
}

/// Algorithm 1's per-level check (VerifyMembership): the key's `k` bits are
/// set in every filter on the path. `openings` holds one opening per level
/// that carries a filter, bottom-up. Called after `verify_membership`, which
/// binds each of those filter roots into the tree root.
fn verify_level_openings(
    proof: &MembershipProof,
    openings: &[BloomMultiProof],
    m: u32,
    k: u32,
    lam: u32,
) -> bool {
    let roots: Vec<&[u8; 32]> = proof.path.iter().filter_map(|l| l.bloom_root.as_ref()).collect();
    roots.len() == openings.len()
        && roots
            .iter()
            .zip(openings)
            .all(|(root, opening)| verify_bloom_multi_proof(&proof.key, m, k, lam, root, opening))
}

fn compute_node_hash(
    left_hash: &[u8; 32],
    right_hash: &[u8; 32],
    bloom_root: Option<&[u8; 32]>,
) -> [u8; 32] {
    merkle_bloom::fmn::node_digest_opt(left_hash, right_hash, bloom_root)
}

/// The digest of an interior node from its pair hash and, at or below
/// bucket height, its filter root. `None` above it: such a node commits to
/// `inner` alone.
fn node_hash_from_inner(inner_hash: &[u8; 32], bloom_root: Option<&[u8; 32]>) -> [u8; 32] {
    match bloom_root {
        Some(br) => h3(&[merkle_bloom::NODE_PREFIX], inner_hash, br),
        None => merkle_bloom::fmn::bare_node_digest_from_inner(inner_hash),
    }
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
        let positions = bloom_hashes_array::<4>(key, m, k);
        let positions = &positions[..k as usize];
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

    /// Compute the Bloom Merkle root under the saturation rule: zero-mode
    /// uniform collapse everywhere, with fully saturated filters committing to the
    /// canonical `saturated_bloom_root` constant (merkleize/merkleize_sparse
    /// apply the rule internally; the Saturated variant short-circuits).
    fn merkle_root(&self, m: u32, k: u32, lam: u32) -> [u8; 32] {
        match self {
            CachedBloomData::Sparse(indices) => {
                SimpleBloom::merkleize_sparse(indices, m, k, lam)
            }
            CachedBloomData::Dense(bloom) => bloom.merkleize(),
            CachedBloomData::Saturated => saturated_bloom_root(m, lam),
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
    /// How far below the bucket roots the hierarchy goes (the deepest tree's
    /// value), and what it holds — printed once per forest so a cell's
    /// memory is on the record before its sweeps start.
    levels_below_bucket: u32,
    hierarchy_nodes: usize,
    hierarchy_bytes: u64,
    cache_level: u32,
    bucket_size: u64,
    /// Sorted, deduped bloom indices for each bucket (always sparse at bucket level).
    buckets: Vec<Vec<u32>>,
    tree_bases: Vec<u64>,
    tree_sizes: Vec<u64>,
    /// Coarse buckets: dense SimpleBloom for every 2^20 leaves.
    coarse_buckets: Vec<SimpleBloom>,
    coarse_bucket_size: u64,
    /// Density threshold: when #indices > this, use dense representation.
    density_threshold: u64,
    m: u32, k: u32, lam: u32,
    /// Per-tree hierarchical bloom cache for fast non-membership recursion.
    /// tree_hierarchy[tree_idx][depth] has 2^depth (CachedBloomData,
    /// merkle_root, deep chunk-tree cache) entries, depth counted from the
    /// tree ROOT. Levels above bucket height are EMPTY — those nodes carry no
    /// filter — and the levels below the bucket roots go as deep as the FP
    /// estimate asks. A Dense entry carries the deep cache, without which
    /// every opening of it costs `O(2^m / lam)` hashes.
    tree_hierarchy: Vec<Vec<Vec<CacheEntry>>>,
    /// Memoized per-leaf entry tries. A trie costs O(C) hashes to build,
    /// and at large C the forest has few leaves, so probes revisit them:
    /// every probe of a 2^20-entry leaf would otherwise re-hash a million
    /// labels. Bounded by total cached ENTRIES, evicted in insertion order.
    leaf_tries: Mutex<(HashMap<u64, Arc<EntryTrie>>, std::collections::VecDeque<u64>, u64)>,
    /// Cached-entry budget for `leaf_tries`.
    trie_budget_entries: u64,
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

                let (e_lo, e_hi) = config.entry_range(leaf_start, leaf_end - leaf_start);
                note_entries_hashed(e_hi - e_lo);
                for e in e_lo..e_hi {
                    let key = config.entry_key_only(e);
                    let positions = bloom_hashes_array::<4>(&key, config.m, config.k);
                    let local_bucket_id =
                        ((config.leaf_of_entry(e) - leaf_start) / bucket_size) as usize;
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

                let (e_lo, e_hi) = config.entry_range(leaf_start, leaf_end - leaf_start);
                note_entries_hashed(e_hi - e_lo);
                for e in e_lo..e_hi {
                    let key = config.entry_key_only(e);
                    let positions = bloom_hashes_array::<4>(&key, config.m, config.k);
                    let local_bucket_id =
                        ((config.leaf_of_entry(e) - leaf_start) / bucket_size) as usize;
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

        // Compute the hierarchical bloom cache, one per MMR tree.
        let tree_sizes_list = config.tree_sizes();
        let mut tree_bases = Vec::with_capacity(tree_sizes_list.len());
        let mut tree_hierarchy: Vec<Vec<Vec<CacheEntry>>> =
            Vec::with_capacity(tree_sizes_list.len());
        let mut tree_base = 0u64;
        // Bucket roots a probe's absence walk opens, forest-wide: what
        // multiplies a root's FP rate into fetches below the hierarchy.
        let n_buckets = (config.n_leaves + config.bucket_leaves - 1) / config.bucket_leaves;
        let mut levels_below_bucket: u32 = 0;

        for &tree_size in &tree_sizes_list {
            tree_bases.push(tree_base);

            // The hierarchy's TOP is bucket height. A node of more than
            // `bucket_leaves` leaves carries NO filter, so a cached filter
            // there would be a `2^m/8` array nothing can ever open — ~30 GB
            // of dead weight at 2^34 entries and m = 32. `top_depth` is the
            // depth of the bucket
            // ROOTS, which every absence walk does open, so they are in.
            let levels = tree_size.trailing_zeros();
            let top_depth = levels.saturating_sub(config.bucket_leaves.trailing_zeros());
            // Estimate FP depth BELOW the bucket root: how many levels under
            // it might still answer a false positive (the tree root above it
            // has no filter to measure). For nonmembership-only: a lower FP
            // threshold (0.05) so the hierarchy extends deeper for full
            // buckets and stays shallow where the bucket root's own FP is
            // already negligible.
            let fp_threshold = if nonmembership_only || latest_only { 0.05 } else { 0.5 };
            let bucket_entries = tree_size
                .min(config.bucket_leaves)
                .saturating_mul(config.entries_per_leaf);
            // The sweep types ask a different question: not "is this root's
            // FP rate small" but "how many uncached fetches will a probe
            // make below the hierarchy across ALL the roots it opens" — see
            // `fp_descent_depth`.
            let fp_depth = if latest_only {
                fp_descent_depth(n_buckets, bucket_entries, config.m, config.k)
            } else {
                estimate_fp_depth(bucket_entries, config.m, config.k, fp_threshold)
            };
            // When save_memory is set, skip the +2 margin to avoid excessive
            // hierarchy memory (e.g. 34-tree MMR with depth-9 caps → ~64 GB).
            // At fp_depth the FP rate is already < threshold (~5%), so the
            // margin provides negligible hit-rate improvement.
            let margin = if save_memory { 0 } else { 2 };
            let mut hierarchy_depth =
                (top_depth + fp_depth + margin).min(levels);
            if let Some(cap) = max_hierarchy_depth {
                hierarchy_depth = hierarchy_depth.min(cap);
            }
            // The override may trim the levels BELOW the bucket roots; it
            // cannot cut above them, where a cached filter has no meaning
            // and the walk would have nothing to open.
            hierarchy_depth = hierarchy_depth.max(top_depth);
            levels_below_bucket = levels_below_bucket.max(hierarchy_depth - top_depth);

            // Build hierarchy nodes. Two paths:
            // - membership_only: compute dense blooms directly via parallel hashing (no fine buckets)
            // - normal: merge pre-computed fine buckets (no re-hashing)
            // After building a Dense node, check for saturation (all bits set) and
            // collapse to the `Saturated` marker — saves 16 MB and avoids storing
            // uninformative all-ones bit arrays at the top of large trees.
            let build_node = |node_leaf_start: u64, node_leaf_end: u64| -> CachedBloomData {
                if buckets.is_empty() {
                    // No fine buckets stored: hash the node's own range. Dense
                    // by preference — a hierarchy node is opened once per
                    // probe and wants its deep chunk cache.
                    return direct_bloom(
                        config,
                        node_leaf_start,
                        node_leaf_end - node_leaf_start,
                        true,
                    );
                }
                // A node narrower than one fine bucket cannot be
                // assembled out of them — the bucket holds leaves the
                // node does not, and the merged filter would be too full
                // (fewer zero bits, deeper walks, a bloom_root no real
                // forest has). Hash it directly instead. Only reachable
                // when a tree is small enough that the hierarchy reaches
                // below `bucket_size`.
                if node_leaf_end - node_leaf_start < bucket_size {
                    return direct_bloom(
                        config,
                        node_leaf_start,
                        node_leaf_end - node_leaf_start,
                        true,
                    );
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

            // A hierarchy node, finished: its filter, its merkle root, and —
            // for a Dense one — the deep chunk-tree cache.
            //
            // The deep cache is what makes a bucket root's opening cheap. A
            // chunk proof against an UNCACHED dense filter recomputes every
            // sibling subtree hash, which is O(2^m / lam) hashes: measured
            // 0.40 / 1.17 / 4.67 ms per opening at m = 20 / 22 / 24, dead
            // linear in the chunk count, which extrapolates to ~600 ms at
            // m = 31 — and a year-old probe at the 2.8-day window opens 129 of
            // them. With the cache it is ~31 `h2` calls instead. It costs
            // `2^(m-7)` bytes, 16.8 MB at m = 31 against the filter's own
            // 268 MB, and `fetch_subtree_bloom` has always built one for the
            // Dense entries it caches; the hierarchy was the one path that
            // opened a dense filter without it.
            let finish = |data: CachedBloomData| -> CacheEntry {
                match &data {
                    CachedBloomData::Dense(bloom) if bloom.is_saturated() => {
                        (data, saturated_bloom_root(config.m, config.lam), None)
                    }
                    CachedBloomData::Dense(bloom) => {
                        let dc = bloom.compute_chunk_tree_cache(LEAF_SKIP_LEVELS);
                        let root = dc[0];
                        (data, root, Some(Arc::new(dc)))
                    }
                    // A Sparse entry gets the same cache, built from its
                    // index list: the unbucketed `latest` walk descends
                    // INSIDE its own bucket (its label is present at the
                    // root), and every sibling it opens there is one of
                    // these. See `sparse_deep_cache`.
                    CachedBloomData::Sparse(indices) => {
                        let (root, dc) = sparse_deep_cache(indices, config.m, config.lam);
                        (data, root, Some(dc))
                    }
                    CachedBloomData::Saturated => {
                        (data, saturated_bloom_root(config.m, config.lam), None)
                    }
                }
            };

            // Build bottom-up: the deepest level from fine buckets (or
            // directly), then merge pairs of children for each parent level
            // up to `top_depth`. This scans fine bucket data only ONCE (not
            // once per depth).
            let n_built = (hierarchy_depth - top_depth) as usize + 1;
            let mut built: Vec<Vec<CacheEntry>> = Vec::with_capacity(n_built);

            // Step 1: the deepest level.
            let deepest_n = 1usize << hierarchy_depth;
            let deepest_subtree = tree_size >> hierarchy_depth;
            let deepest_nodes: Vec<CacheEntry> = if deepest_n >= 8 {
                (0..deepest_n).into_par_iter().map(|j| {
                    let s = tree_base + (j as u64) * deepest_subtree;
                    finish(build_node(s, s + deepest_subtree))
                }).collect()
            } else {
                (0..deepest_n).map(|j| {
                    let s = tree_base + (j as u64) * deepest_subtree;
                    finish(build_node(s, s + deepest_subtree))
                }).collect()
            };
            built.push(deepest_nodes);

            // Step 2: parent levels by merging pairs of children, stopping at
            // bucket height — nothing above it carries a filter.
            for d_from_bottom in 1..n_built {
                let children = built.last().unwrap();
                let n_parents = children.len() / 2;
                let _ = d_from_bottom;
                let parents: Vec<CacheEntry> = if n_parents >= 8 {
                    (0..n_parents).into_par_iter().map(|j| {
                        finish(children[2 * j].0.clone().merge_or(
                            children[2 * j + 1].0.clone(), config.m, config.k, config.lam,
                        ))
                    }).collect()
                } else {
                    (0..n_parents).map(|j| {
                        finish(children[2 * j].0.clone().merge_or(
                            children[2 * j + 1].0.clone(), config.m, config.k, config.lam,
                        ))
                    }).collect()
                };
                built.push(parents);
            }

            // Reverse so index 0 is the shallowest level built (`top_depth`),
            // then pad the depths above it with empty levels:
            // `get_bloom_hierarchical` indexes by depth from the tree root
            // and returns None on an empty level, which is exactly right for
            // a node that has no filter.
            built.reverse();
            let mut hier: Vec<Vec<CacheEntry>> = vec![Vec::new(); top_depth as usize];
            hier.extend(built);
            tree_hierarchy.push(hier);
            tree_base += tree_size;
        }

        let hierarchy_nodes: usize = tree_hierarchy.iter().flatten().map(|l| l.len()).sum();
        let hierarchy_bytes: u64 = tree_hierarchy
            .iter()
            .flatten()
            .flatten()
            .map(|e| BatchCache::entry_bytes(e, config.m))
            .sum();

        BloomCache {
            levels_below_bucket,
            hierarchy_nodes,
            hierarchy_bytes,
            cache_level,
            bucket_size,
            buckets,
            coarse_buckets,
            coarse_bucket_size,
            tree_bases,
            tree_sizes: tree_sizes_list,
            density_threshold,
            m: config.m, k: config.k, lam: config.lam,
            tree_hierarchy,
            leaf_tries: Mutex::new((HashMap::new(), std::collections::VecDeque::new(), 0)),
            // Room for a handful of leaves at any C, and for many leaves
            // when C is small enough that they are cheap to keep.
            trie_budget_entries: (config.entries_per_leaf * 8).max(65_536),
        }
    }

    /// Memoized entry trie for `leaf_idx`.
    fn leaf_trie(&self, config: &VirtualForestConfig, leaf_idx: u64) -> Arc<EntryTrie> {
        if let Some(hit) = self.leaf_tries.lock().unwrap().0.get(&leaf_idx) {
            return Arc::clone(hit);
        }
        // Build outside the lock: a concurrent probe of the same leaf
        // duplicates the work rather than parking a rayon worker on it.
        let trie = Arc::new(build_leaf_trie(config, leaf_idx));
        let n = trie.len() as u64;
        let mut guard = self.leaf_tries.lock().unwrap();
        let (map, order, cached) = &mut *guard;
        if let Some(hit) = map.get(&leaf_idx) {
            return Arc::clone(hit);
        }
        map.insert(leaf_idx, Arc::clone(&trie));
        order.push_back(leaf_idx);
        *cached += n;
        while *cached > self.trie_budget_entries && order.len() > 1 {
            if let Some(evict) = order.pop_front() {
                if let Some(gone) = map.remove(&evict) {
                    *cached = cached.saturating_sub(gone.len() as u64);
                }
            }
        }
        trie
    }

    /// Get bloom data for a subtree [base, base+size).
    /// Returns sparse or dense depending on estimated fill.
    fn get_bloom(&self, config: &VirtualForestConfig, base: u64, size: u64) -> CachedBloomData {
        // Narrower than one fine bucket (which holds leaves this node does
        // not), or no buckets stored at all: hash the range itself.
        // `direct_bloom` decides dense-vs-sparse by ENTRIES, not leaves: at
        // 10,500-entry leaves a leaf-count threshold would route
        // 1.7·10^8-entry nodes through the serial sparse path.
        // A BUCKET ROOT is what every absence walk opens — including the one
        // whose subtree a probe planted into, which misses the hierarchy and
        // lands here — so it takes the dense form and its deep chunk cache.
        // Below bucket height a node is only reached by a false-positive
        // descent, which is rare at the grid's loads, so those take the
        // smaller representation instead.
        if size <= self.bucket_size || self.buckets.is_empty() {
            return direct_bloom(config, base, size, size >= config.bucket_leaves);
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

    /// Look up a precomputed bloom + merkle root + deep chunk cache from the
    /// per-tree hierarchy. O(1). `None` when the node is above bucket height
    /// (no filter exists) or deeper than the hierarchy goes.
    fn get_bloom_hierarchical(&self, tree_idx: usize, base: u64, size: u64) -> Option<&CacheEntry> {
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

        Some(&hier[depth][node_idx])
    }
}

// ============================================================================
// JIT Membership Proof
// ============================================================================

#[derive(Default)]
struct ProofResult {
    prove_ms: f64,
    verify_ms: f64,
    proof_bytes: usize,
    jit_ms: f64,
    /// Bucketed types only (zero elsewhere, and `bucket_leaves` 0 reads
    /// "unbucketed" in the CSV).
    bucket_leaves: u64,
    /// ECVRF proofs the verifier checks: a lookup's own `π` plus one per
    /// later bucket; a monitor's one per bucket its range meets.
    vrf_count: u32,
    /// Distinct labels in the absence set: a lookup's tail label counts 1
    /// when the tail is non-empty, plus 1 per later bucket.
    absence_labels: usize,
    /// ECVRF proving, already counted inside `prove_ms`.
    vrf_prove_ms: f64,
    /// ECVRF verification, the same work the verifier does inside
    /// `verify_ms`, timed on its own so the CSV answers "how much of the
    /// delta is the VRF".
    vrf_verify_ms: f64,
}

/// Holds proof + root hashes for deferred verification (parallel mode).
enum VerifyContext {
    Membership {
        proof: MembershipProof,
        /// `membership_base` only (`None` for `membership`): one opening per
        /// filtered level, checked by [`verify_level_openings`].
        level_openings: Option<Vec<BloomMultiProof>>,
        root: [u8; 32],
        m: u32, k: u32, lam: u32,
        bucket_leaves: u64,
    },
    NonMembership {
        proof: NonMembershipProof,
        roots: Vec<[u8; 32]>,
        total_leaves: u64,
        /// The head's committed running-filter root — what a `TAG_RUN`
        /// opening over the open bucket is checked against.
        running_root: [u8; 32],
        m: u32, k: u32, lam: u32,
        bucket_leaves: u64,
    },
    Latest {
        proof: LatestProof,
        roots: Vec<[u8; 32]>,
        total_leaves: u64,
        running_root: [u8; 32],
        m: u32, k: u32, lam: u32,
        bucket_leaves: u64,
    },
    BucketedLookup {
        proof: BucketedLookupProof,
        id: [u8; 16],
        pk: vrf::PublicKey,
        bucket_leaves: u64,
        /// What the verifier must return: the newest entry's value and its
        /// leaf position.
        answer: (Vec<u8>, u64),
        roots: Vec<[u8; 32]>,
        total_leaves: u64,
        running_root: [u8; 32],
        m: u32, k: u32, lam: u32,
    },
    BucketedMonitor {
        proof: BucketedAbsenceProof,
        id: [u8; 16],
        pk: vrf::PublicKey,
        bucket_leaves: u64,
        since: u64,
        roots: Vec<[u8; 32]>,
        total_leaves: u64,
        running_root: [u8; 32],
        m: u32, k: u32, lam: u32,
    },
    #[allow(dead_code)]
    Epoch,
}

/// Re-derive the labels a bucketed proof's VRF proofs carry, timing the
/// ECVRF verification the anchored verifier does internally. The buckets
/// are the ones the verifier itself derives, so this is the same work,
/// measured on its own rather than carved out of `verify_ms`.
fn time_vrf_verify(
    pk: &vrf::PublicKey,
    id: &[u8; 16],
    buckets: &[u64],
    proofs: &[vrf::Proof],
) -> f64 {
    assert_eq!(buckets.len(), proofs.len(), "one VRF proof per bucket label");
    let start = Instant::now();
    for (&bucket, pi) in buckets.iter().zip(proofs) {
        let ok = pk.verify_label(&bucket_alpha(id, bucket), pi);
        assert!(ok.is_some(), "a bucketed proof's own VRF proof does not verify");
    }
    start.elapsed().as_secs_f64() * 1000.0
}

impl VerifyContext {
    /// Run verification and return `(verify_ms, vrf_verify_ms)`.
    fn verify(self) -> (f64, f64) {
        #[cfg(feature = "verify-timing")]
        let (label, m) = match &self {
            VerifyContext::Membership { m, level_openings, .. } => {
                (if level_openings.is_some() { "membership_base" } else { "membership" }, *m)
            }
            VerifyContext::NonMembership { m, .. } => ("nonmembership", *m),
            VerifyContext::Latest { m, .. } => ("latest", *m),
            VerifyContext::BucketedLookup { m, .. } => ("latest_bucketed", *m),
            VerifyContext::BucketedMonitor { m, .. } => ("monitor_bucketed", *m),
            VerifyContext::Epoch => ("epoch", 0),
        };
        #[cfg(feature = "verify-timing")]
        merkle_bloom::bloom::reset_verify_timing();

        // The ECVRF share, measured over the same buckets and proofs the
        // verifier derives below: a lookup's own bucket (from the proven
        // position) and every later one; a monitor's whole set.
        let vrf_verify_ms = match &self {
            VerifyContext::BucketedLookup { proof, id, pk, bucket_leaves, total_leaves, .. } => {
                let p = proof
                    .claimed_position(*total_leaves)
                    .expect("a bench lookup's membership names a position");
                let w = bucket_of(p, *bucket_leaves);
                let mut buckets = vec![w];
                buckets.extend(
                    lookup_absence_set(p, *total_leaves, *bucket_leaves)
                        .iter()
                        .map(|a| a.bucket)
                        .filter(|&b| b != w),
                );
                let mut proofs = vec![proof.vrf];
                proofs.extend_from_slice(&proof.absence_vrf);
                time_vrf_verify(pk, id, &buckets, &proofs)
            }
            VerifyContext::BucketedMonitor {
                proof, id, pk, bucket_leaves, since, total_leaves, ..
            } => {
                let buckets: Vec<u64> = monitor_absence_set(*since, *total_leaves, *bucket_leaves)
                    .iter()
                    .map(|a| a.bucket)
                    .collect();
                time_vrf_verify(pk, id, &buckets, &proof.absence_vrf)
            }
            _ => 0.0,
        };

        let start = Instant::now();
        match self {
            VerifyContext::Membership {
                ref proof, ref level_openings, ref root, m, k, lam, bucket_leaves,
            } => {
                let ok = merkle_bloom::proofs::verify_membership(
                    proof, root, m, k, lam, bucket_leaves,
                ) && level_openings
                    .as_ref()
                    .map_or(true, |o| verify_level_openings(proof, o, m, k, lam));
                assert!(ok, "Deferred membership proof verification failed!");
            }
            VerifyContext::NonMembership {
                ref proof, ref roots, total_leaves, ref running_root, m, k, lam,
                bucket_leaves,
            } => {
                let ok = merkle_bloom::proofs::verify_nonmembership_inner(
                    proof, roots, total_leaves, None, Some(running_root), m, k, lam,
                    bucket_leaves,
                );
                assert!(ok, "Deferred non-membership proof verification failed!");
            }
            VerifyContext::Latest {
                ref proof, ref roots, total_leaves, ref running_root, m, k, lam,
                bucket_leaves,
            } => {
                let ok = FMNForest::verify_latest(
                    proof, roots, total_leaves, Some(running_root), m, k, lam,
                    bucket_leaves,
                );
                assert!(ok, "Deferred latest proof verification failed!");
            }
            VerifyContext::BucketedLookup {
                ref proof, ref id, ref pk, bucket_leaves, ref answer, ref roots,
                total_leaves, ref running_root, m, k, lam,
            } => {
                let got = verify_bucketed_lookup(
                    proof, id, pk, bucket_leaves, roots, total_leaves, Some(running_root),
                    m, k, lam,
                );
                assert_eq!(
                    got.as_ref(),
                    Some(answer),
                    "Deferred bucketed lookup verification failed!"
                );
            }
            VerifyContext::BucketedMonitor {
                ref proof, ref id, ref pk, bucket_leaves, since, ref roots,
                total_leaves, ref running_root, m, k, lam,
            } => {
                let ok = verify_bucketed_monitor(
                    proof, id, pk, bucket_leaves, since, roots, total_leaves,
                    Some(running_root), m, k, lam,
                );
                assert!(ok, "Deferred bucketed monitor verification failed!");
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

        (verify_ms, vrf_verify_ms)
    }
}

/// `base`: also open the key's bits in every filter on the path — the
/// `membership_base` proof type.
fn jit_membership_proof(config: &VirtualForestConfig, global_entry_idx: u64, cache: Option<&BloomCache>, defer_verify: bool, base: bool) -> (ProofResult, Option<VerifyContext>) {
    let jit_start = Instant::now();

    let (key, value, _entry_epoch) = config.entry_key_value(global_entry_idx);
    let global_leaf_idx = config.leaf_of_entry(global_entry_idx);
    let (tree_idx, tree_base, tree_size, local_idx) = config.locate_leaf(global_leaf_idx);
    let gen = config.leaf_gen();
    let depth = tree_size.trailing_zeros(); // tree of size 2^depth

    // The probed leaf: its whole batch of entries, its trie, its filter.
    let n_entries = config.leaf_n_entries(global_leaf_idx);
    let trie = leaf_trie(config, cache, global_leaf_idx);
    let trie_idx = trie
        .index_of_label(&key)
        .expect("the probed entry is in its own leaf's trie");
    let trie_proof = trie.prove_membership(trie_idx);

    // The leaf's committed filter is the OR over ALL of its entries, not
    // just the probed one — that is what the ancestors' filters contain.
    let leaf_bloom_indices: Vec<u32> = leaf_bloom_indices(config, global_leaf_idx);
    let leaf_bloom_root = SimpleBloom::merkleize_sparse(&leaf_bloom_indices, config.m, config.k, config.lam);
    let leaf_hash = leaf_digest(&trie.root(), &leaf_bloom_root, n_entries as u32);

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
                if let Some(hit) = c.get_bloom_hierarchical(tree_idx, parent_base, parent_size) {
                    hit.0.clone()
                } else {
                    // Uncached: merge sibling into path
                    let sibling_base = tree_base + sibling_pos * node_size;
                    let sibling_bloom = if let Some(hit) =
                        c.get_bloom_hierarchical(tree_idx, sibling_base, node_size)
                    {
                        hit.0.clone()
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

    // The proof's ONE Bloom opening, at the leaf. Ancestors contribute
    // only their committed root — the auditor has already checked each is
    // the exact OR of its children (see the `proofs` module docs).
    let leaf_bloom_proof = sparse_leaf_multi_proof(
        match &path_blooms[0] {
            CachedBloomData::Sparse(ref indices) => indices,
            _ => unreachable!("the leaf's filter is always sparse"),
        },
        &key,
        config.m,
        config.k,
        config.lam,
    );

    let mut path_levels: Vec<MembershipLevel> = Vec::with_capacity(depth as usize);
    let mut level_openings: Option<Vec<BloomMultiProof>> =
        base.then(|| Vec::with_capacity(depth as usize));
    for level in 0..depth as usize {
        // Level `level` produces the node of `2^(level+1)` leaves, which
        // carries a filter only up to bucket height. Above it the level is
        // the 33-byte form, and there is no root to compute.
        let parent_size = 1u64 << (level + 1);
        if !size_has_filter(parent_size, config.bucket_leaves) {
            path_levels.push(MembershipLevel {
                sibling_hash: sibling_hashes[level],
                i_am_left: is_left_child[level],
                bloom_root: None,
            });
            continue;
        }
        let parent_data = &path_blooms[level + 1];

        // Saturation rule: a fully saturated parent commits the canonical
        // constant — no all-ones materialization needed.
        let parent_bloom_root: [u8; 32] = if parent_data.is_saturated(config.m) {
            saturated_bloom_root(config.m, config.lam)
        } else {
            match parent_data {
                CachedBloomData::Dense(ref bloom) => bloom.merkleize(),
                CachedBloomData::Sparse(ref indices) => {
                    SimpleBloom::merkleize_sparse(indices, config.m, config.k, config.lam)
                }
                CachedBloomData::Saturated => {
                    // is_saturated() returned true for this variant, so this branch
                    // is unreachable.
                    unreachable!("Saturated variant in non-saturated branch");
                }
            }
        };
        if let Some(openings) = level_openings.as_mut() {
            openings.push(level_opening(parent_data, &key, config.m, config.k, config.lam));
        }

        path_levels.push(MembershipLevel {
            sibling_hash: sibling_hashes[level],
            i_am_left: is_left_child[level],
            bloom_root: Some(parent_bloom_root),
        });
    }

    let proof = MembershipProof {
        key: key.clone(),
        value: value.clone(),
        tree_index: tree_idx as u16,
        n_entries: n_entries as u32,
        trie_proof,
        leaf_bloom_root,
        leaf_bloom_proof,
        path: path_levels,
    };

    let prove_ms = prove_start.elapsed().as_secs_f64() * 1000.0;

    // Compute the root hash by walking the path
    let mut cur_hash = leaf_hash;
    for level in 0..depth as usize {
        let br = proof.path[level].bloom_root;
        cur_hash = if is_left_child[level] {
            compute_node_hash(&cur_hash, &sibling_hashes[level], br.as_ref())
        } else {
            compute_node_hash(&sibling_hashes[level], &cur_hash, br.as_ref())
        };
    }
    let tree_root_hash = cur_hash;

    // `membership_base` sends the openings after the proof; each is
    // self-delimiting, so the sum is the exact wire length.
    let proof_bytes = proof.serialize().len()
        + level_openings
            .iter()
            .flatten()
            .map(|o| o.serialize().len())
            .sum::<usize>();

    if defer_verify {
        let ctx = VerifyContext::Membership {
            proof, level_openings, root: tree_root_hash,
            m: config.m, k: config.k, lam: config.lam,
            bucket_leaves: config.bucket_leaves,
        };
        (ProofResult { prove_ms, verify_ms: 0.0, proof_bytes, jit_ms, ..Default::default() }, Some(ctx))
    } else {
        #[cfg(feature = "verify-timing")]
        merkle_bloom::bloom::reset_verify_timing();
        let verify_start = Instant::now();
        let ok = merkle_bloom::proofs::verify_membership(
            &proof, &tree_root_hash, config.m, config.k, config.lam, config.bucket_leaves,
        ) && level_openings
            .as_ref()
            .map_or(true, |o| verify_level_openings(&proof, o, config.m, config.k, config.lam));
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
        (ProofResult { prove_ms, verify_ms, proof_bytes, jit_ms, ..Default::default() }, None)
    }
}

// ============================================================================
// JIT Non-Membership Proof
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn jit_nonmembership_proof(config: &VirtualForestConfig, absent_key: &[u8], cache: Option<&BloomCache>, running: Option<&RunningStore>, defer_verify: bool, nonmembership_only: bool) -> (ProofResult, Option<VerifyContext>) {
    let jit_start = Instant::now();

    let _ = nonmembership_only; // retained for API stability; routing is uniform
    // No BatchCache here: only the sweep types allocate them per batch.
    let ctx = WalkCtx::new(config, cache, None, None, running);
    let tree_sizes = config.tree_sizes();
    let mut script_w = ScriptWriter::new();
    let mut tree_root_hashes: Vec<[u8; 32]> = Vec::new();
    let mut prove_time_total = 0.0f64;

    // Same shape as the bucketed walk: the token goes before the first tree
    // below bucket size, and once it has discharged the label those trees
    // need no sub-script. The real prover does this for `prove_nonmembership`
    // too, so a bench that skipped it would report absence bytes no server
    // produces.
    let ranges = [LabelRange::new(absent_key, 0, config.n_leaves)];
    let running = ctx.running_view();
    let mut live: Vec<usize> = vec![0];
    let mut seen_open = false;
    let mut discharged = false;
    let mut tree_base = 0u64;
    for (tree_idx, &tree_size) in tree_sizes.iter().enumerate() {
        let in_open = tree_size < config.bucket_leaves;
        if in_open && !seen_open {
            seen_open = true;
            let (reduced, emitted) =
                running.emit_token(config, &mut script_w, &ranges, &live, true);
            live = reduced;
            discharged = emitted && running.all_discharged(config, &ranges, &live);
        }
        let (tree_root, prove_ms) = ranged_recurse(
            &ctx,
            tree_base,
            tree_idx,
            tree_base,
            tree_size,
            &ranges,
            &live,
            &[],
            &mut [],
            None,
            &mut script_w,
            !(in_open && discharged),
            false,
        );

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
            running_root: running.root,
            m: config.m, k: config.k, lam: config.lam,
            bucket_leaves: config.bucket_leaves,
        };
        (ProofResult { prove_ms: prove_time_total, verify_ms: 0.0, proof_bytes, jit_ms, ..Default::default() }, Some(ctx))
    } else {
        #[cfg(feature = "verify-timing")]
        merkle_bloom::bloom::reset_verify_timing();
        let verify_start = Instant::now();
        // verify_nonmembership_inner does per-cover binding + path-walk
        // checks plus tile-coverage, which also establishes that every root
        // is touched.
        let ok = merkle_bloom::proofs::verify_nonmembership_inner(
            &proof, &tree_root_hashes, total_leaves, None, Some(&running.root),
            config.m, config.k, config.lam, config.bucket_leaves,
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

        (ProofResult { prove_ms: prove_time_total, verify_ms, proof_bytes, jit_ms, ..Default::default() }, None)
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
// Single-flight semantics: the `get_or_compute` API dedups concurrent
// computes per key WITHOUT ever blocking a caller while another thread
// computes.  The slot is a tri-state (`Empty` → `Computing` → `Done`); the
// first caller claims the slot and runs `compute()` with NO locks held, so
// nested rayon parallelism inside the closure is safe.  A caller that finds
// the slot `Computing` duplicates the work and discards its copy instead of
// waiting: callers are rayon workers, and a blocked stolen task sitting on
// the computing thread's own stack would deadlock it against itself (the
// historical 0%-CPU stall class).  Duplicates are rare — the sequential
// warmup pass populates the caches before the parallel probe pass — and are
// counted in `n_dup`.
//
// Memory control:
// - Per-batch variant: constructed with default cap (30 GB), dropped at batch end.
// - Cross-batch variant: constructed with `CROSS_CACHE_MAX_BYTES`, pruned via
//   `retain_if` after each batch.
// - In either case, if cumulative cache size exceeds the cache's own
//   `max_bytes`, the map is bypassed (compute-and-discard).

const BATCH_CACHE_MAX_BYTES: u64 = 30 * 1024 * 1024 * 1024; // 30 GB default soft cap
const CROSS_CACHE_MAX_BYTES: u64 = 64 * 1024 * 1024 * 1024; // 64 GB cap for cross-batch cache

/// Cached subtree bloom: (bloom data, bloom merkle root, deep chunk-tree
/// cache).  The deep cache (bloom.rs `compute_chunk_tree_cache`,
/// skip = `LEAF_SKIP_LEVELS`) is built once per Dense entry and cuts
/// per-chunk-proof hashing from ~131K to ~31 `h2` calls; `None` for
/// Sparse/Saturated entries.
type CacheEntry = (CachedBloomData, [u8; 32], Option<Arc<Vec<[u8; 32]>>>);

/// Per-key slot state.  The slot Mutex is only ever held for a few
/// instructions — never across a `compute()` call.
enum SlotState {
    Empty,
    Computing,
    Done(Arc<CacheEntry>),
}
type CacheSlot = Arc<Mutex<SlotState>>;
type BatchCacheMap = HashMap<(usize, u64, u64), CacheSlot>;

struct BatchCache {
    map: Mutex<BatchCacheMap>,
    approx_bytes: AtomicU64,
    m: u32,
    max_bytes: u64,
    /// Counters for diagnosing hit/miss behavior; reset per batch via
    /// `snapshot_and_reset_counters`. Incremented inside `get_or_compute`.
    n_computed: AtomicU64,
    n_hits: AtomicU64,
    n_bypass: AtomicU64,
    /// Same-key concurrent misses that computed a duplicate instead of
    /// blocking on the in-flight computer (see module comment).
    n_dup: AtomicU64,
    /// The sweep's per-leaf index lists, one [`LeafLists`] per bucket it
    /// touches. A miss on a node inside one of them is built from the
    /// lists, not hashed — see `fetch_subtree_bloom`. The per-sweep batch
    /// cache is where these live because it IS the per-sweep state every
    /// walk already receives.
    leaf_lists: Mutex<Vec<Arc<LeafLists>>>,
}

impl BatchCache {
    fn new(m: u32, lam: u32) -> Self {
        Self::with_max_bytes(m, lam, BATCH_CACHE_MAX_BYTES)
    }

    fn with_max_bytes(m: u32, _lam: u32, max_bytes: u64) -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
            approx_bytes: AtomicU64::new(0),
            m,
            max_bytes,
            n_computed: AtomicU64::new(0),
            n_hits: AtomicU64::new(0),
            n_bypass: AtomicU64::new(0),
            n_dup: AtomicU64::new(0),
            leaf_lists: Mutex::new(Vec::new()),
        }
    }

    /// Attach a bucket's lists for the rest of this cache's life.
    fn add_leaf_lists(&self, lists: Arc<LeafLists>) {
        self.leaf_lists.lock().unwrap().push(lists);
    }

    /// The attached lists covering leaves `[base, base + size)`, if any.
    fn leaf_lists_covering(&self, base: u64, size: u64) -> Option<Arc<LeafLists>> {
        self.leaf_lists
            .lock()
            .unwrap()
            .iter()
            .find(|l| l.covers(base, size))
            .cloned()
    }

    /// A finished entry, if the key holds one. Counts as a hit.
    fn get(&self, key: (usize, u64, u64)) -> Option<Arc<CacheEntry>> {
        let slot = self.map.lock().unwrap().get(&key).cloned()?;
        let guard = slot.lock().unwrap();
        match &*guard {
            SlotState::Done(entry) => {
                self.n_hits.fetch_add(1, Ordering::Relaxed);
                Some(Arc::clone(entry))
            }
            _ => None,
        }
    }

    /// Publish a precomputed entry under `key`. False — and the entry is
    /// dropped — when the cache is over budget (the same bypass
    /// `get_or_compute` applies) or the key is already claimed or filled.
    fn insert(&self, key: (usize, u64, u64), entry: Arc<CacheEntry>) -> bool {
        if self.approx_bytes.load(Ordering::Relaxed) > self.max_bytes {
            self.n_bypass.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let slot: CacheSlot = {
            let mut map = self.map.lock().unwrap();
            map.entry(key)
                .or_insert_with(|| Arc::new(Mutex::new(SlotState::Empty)))
                .clone()
        };
        let mut guard = slot.lock().unwrap();
        if !matches!(&*guard, SlotState::Empty) {
            return false;
        }
        let size = Self::entry_bytes(&entry, self.m);
        self.approx_bytes.fetch_add(size, Ordering::Relaxed);
        *guard = SlotState::Done(entry);
        self.n_computed.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Replace the entry under `key` with `new`, if the slot still holds
    /// exactly `old`. How a Sparse entry published without its deep cache
    /// (a pinned path's ancestor) gains one once a walk asks it for a zero
    /// proof. Never refused for budget: the walk is holding the cache
    /// either way, and the next probe should find it.
    fn upgrade(&self, key: (usize, u64, u64), old: &Arc<CacheEntry>, new: Arc<CacheEntry>) -> bool {
        let Some(slot) = self.map.lock().unwrap().get(&key).cloned() else { return false };
        let mut guard = slot.lock().unwrap();
        match &*guard {
            SlotState::Done(e) if Arc::ptr_eq(e, old) => {
                let grew = Self::entry_bytes(&new, self.m).saturating_sub(Self::entry_bytes(old, self.m));
                self.approx_bytes.fetch_add(grew, Ordering::Relaxed);
                *guard = SlotState::Done(new);
                true
            }
            _ => false,
        }
    }

    /// Current number of entries in the map (includes empty slots).
    fn len(&self) -> usize {
        self.map.lock().unwrap().len()
    }

    /// Current approximate byte usage of the cache.
    fn approx_bytes_snapshot(&self) -> u64 {
        self.approx_bytes.load(Ordering::Relaxed)
    }

    /// Snapshot (n_computed, n_hits, n_bypass, n_dup) and reset all to zero.
    /// Called between batches to log per-batch diagnostics.
    fn snapshot_and_reset_counters(&self) -> (u64, u64, u64, u64) {
        let c = self.n_computed.swap(0, Ordering::Relaxed);
        let h = self.n_hits.swap(0, Ordering::Relaxed);
        let b = self.n_bypass.swap(0, Ordering::Relaxed);
        let d = self.n_dup.swap(0, Ordering::Relaxed);
        (c, h, b, d)
    }

    /// Approximate in-memory cost of a cache entry (in bytes), including
    /// the deep chunk-tree cache when present.
    fn entry_bytes(entry: &CacheEntry, m: u32) -> u64 {
        let data_bytes = match &entry.0 {
            CachedBloomData::Saturated => 64,
            CachedBloomData::Sparse(v) => 64 + (v.capacity() as u64 * 4),
            CachedBloomData::Dense(_) => 64 + (1u64 << m) / 8,
        };
        let deep_bytes = entry.2.as_ref().map_or(0, |c| c.len() as u64 * 32);
        data_bytes + deep_bytes
    }

    /// Drop every entry whose key fails `pred`. Called at batch boundaries on
    /// the cross-batch cache to evict subtrees that will be epoch-covered in
    /// all future batches. Skips entries currently being computed (state
    /// `Computing`): evicting one would orphan the pending insert and leak
    /// its `approx_bytes` accounting; surviving one extra batch is harmless.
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
            match slot.try_lock() {
                Ok(guard) => match &*guard {
                    SlotState::Computing => true,
                    SlotState::Done(entry) => {
                        freed = freed.saturating_add(Self::entry_bytes(entry, self.m));
                        n_evicted += 1;
                        false
                    }
                    SlotState::Empty => {
                        n_evicted += 1;
                        false
                    }
                },
                Err(_) => true,
            }
        });
        if freed > 0 {
            let _ = self.approx_bytes.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(freed))
            });
        }
        n_evicted
    }

    /// Cache access with non-blocking single-flight dedup.  Returns
    /// (entry, was_computed_by_this_thread).
    ///
    /// The first caller on a key claims the slot (`Empty` → `Computing`) and
    /// runs `compute()` with NO locks held — nested rayon parallelism inside
    /// the closure is safe.  A caller that finds the slot `Computing` does
    /// NOT wait: it computes a duplicate and discards it.  Blocking here
    /// would resurrect the historical deadlock — the computing thread's
    /// nested `par_iter` can steal a same-key probe task onto its own stack,
    /// and any wait (mutex or condvar) in that stolen task can never be
    /// woken by the thread that is blocked in it.
    fn get_or_compute<F>(&self, key: (usize, u64, u64), compute: F)
        -> (Arc<CacheEntry>, bool)
    where
        F: FnOnce() -> CacheEntry,
    {
        // Over-budget bypass: don't touch the map.  Under budget pressure
        // it's fine to have duplicate work — memory protection is more
        // important than sharing.
        if self.approx_bytes.load(Ordering::Relaxed) > self.max_bytes {
            self.n_bypass.fetch_add(1, Ordering::Relaxed);
            return (Arc::new(compute()), true);
        }

        // Short outer-lock critical section — get or insert a slot.
        let slot: CacheSlot = {
            let mut map = self.map.lock().unwrap();
            map.entry(key)
                .or_insert_with(|| Arc::new(Mutex::new(SlotState::Empty)))
                .clone()
        };

        // Short slot-lock critical section — read or claim.
        let claimed = {
            let mut guard = slot.lock().unwrap();
            match &*guard {
                SlotState::Done(existing) => {
                    self.n_hits.fetch_add(1, Ordering::Relaxed);
                    return (existing.clone(), false);
                }
                SlotState::Computing => false,
                SlotState::Empty => {
                    *guard = SlotState::Computing;
                    true
                }
            }
        };

        if !claimed {
            // In-flight compute on another thread: duplicate and discard.
            self.n_dup.fetch_add(1, Ordering::Relaxed);
            return (Arc::new(compute()), true);
        }

        // We own the claim.  Compute unlocked, then publish.
        let computed = Arc::new(compute());
        let size = Self::entry_bytes(&computed, self.m);
        self.approx_bytes.fetch_add(size, Ordering::Relaxed);
        *slot.lock().unwrap() = SlotState::Done(computed.clone());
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
    nodes_multi_active: u64,  // nodes where more than one label was live
    vrf_proves: u64,          // ECVRF proofs generated for this proof

    // Accumulated wall time (seconds) for major operations
    get_bloom_s: f64,         // uncached bloom computation (get_bloom / compute_bloom_dense)
    merkle_root_s: f64,       // uncached merkle root + deep chunk cache build
    has_zero_s: f64,          // has_zero_for_key checks (all nodes)
    prove_s: f64,             // check_and_prove_zero (bloom covers) — same as prove_ms
    /// Time spent obtaining the running view — a build when the store has
    /// none for this forest, a lookup otherwise. Accumulated by the WARMUP
    /// pass only, for the per-sweep line; not in the per-probe CSV.
    running_view_s: f64,

    // Bloom computation stats
    uncached_leaves_total: u64, // total leaves hashed across all uncached bloom computations
    /// Entries hashed into a filter while this probe ran, and running views
    /// built. Both are read off the process-wide counters, so they are this
    /// probe's own work only in SEQUENTIAL mode; in the parallel pass the
    /// probes interleave and the per-(size, m, proof_type) line
    /// `run_suite` prints is the number to read.
    entries_hashed: u64,
    running_views_built: u64,
}

impl LatestDiag {
    fn csv_header() -> &'static str {
        "probe_idx,sweep_idx,leaves_since,\
         nodes_leaf,nodes_cached,nodes_uncached,nodes_epoch_cover,nodes_bloom_cover,nodes_recurse,\
         nodes_multi_active,vrf_proves,\
         get_bloom_s,merkle_root_s,has_zero_s,prove_s,\
         uncached_leaves_total,jit_ms,total_ms,entries_hashed,running_views_built"
    }

    fn csv_row(&self, probe_idx: usize, sweep_idx: usize, leaves_since: u64, jit_ms: f64, total_ms: f64) -> String {
        format!(
            "{},{},{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{},{:.3},{:.3},{},{}",
            probe_idx, sweep_idx, leaves_since,
            self.nodes_leaf, self.nodes_cached_hit, self.nodes_uncached,
            self.nodes_epoch_cover, self.nodes_bloom_cover, self.nodes_recurse,
            self.nodes_multi_active, self.vrf_proves,
            self.get_bloom_s, self.merkle_root_s, self.has_zero_s,
            self.prove_s,
            self.uncached_leaves_total, jit_ms, total_ms,
            self.entries_hashed, self.running_views_built,
        )
    }
}

/// Bloom data + bloom_root for a subtree. Borrows from caches when possible.
enum BloomSrc<'a> {
    HierCached(&'a CacheEntry),
    Shared(Arc<CacheEntry>),
    Computed(CachedBloomData),
}
impl<'a> BloomSrc<'a> {
    fn as_data(&self) -> &CachedBloomData {
        match self {
            BloomSrc::HierCached(e) => &e.0,
            BloomSrc::Shared(arc) => &arc.0,
            BloomSrc::Computed(d) => d,
        }
    }

    fn into_simple_bloom(self, m: u32, k: u32, lam: u32) -> SimpleBloom {
        match self {
            BloomSrc::HierCached(e) => e.0.clone().to_simple_bloom(m, k, lam),
            BloomSrc::Shared(arc) => arc.0.clone().to_simple_bloom(m, k, lam),
            BloomSrc::Computed(d) => d.to_simple_bloom(m, k, lam),
        }
    }

    /// Deep-cached fast path: Some((dense bloom, deep chunk-tree cache))
    /// when this source is a Dense entry carrying its cache — the prove sites
    /// then use the `*_deep_cached` provers (~131K→~31 h2 per chunk proof)
    /// instead of densify + uncached prove.
    ///
    /// Both cached sources qualify, the hierarchy's entries included: the
    /// hierarchy is exactly where the BUCKET ROOTS live, and without a deep
    /// cache every absence opening would pay `O(2^m / lam)` hashes — 4.67 ms
    /// at m = 24 and ~600 ms extrapolated to m = 31, times one per bucket
    /// covered.
    fn deep_cached(&self) -> Option<(&SimpleBloom, &[[u8; 32]])> {
        let entry: &CacheEntry = match self {
            BloomSrc::HierCached(e) => e,
            BloomSrc::Shared(arc) => arc,
            BloomSrc::Computed(_) => return None,
        };
        match (&entry.0, entry.2.as_deref()) {
            (CachedBloomData::Dense(bloom), Some(deep)) => Some((bloom, &deep[..])),
            _ => None,
        }
    }

    /// The Sparse counterpart of [`deep_cached`](Self::deep_cached): the
    /// index list and its deep chunk-tree cache, for
    /// [`sparse_zero_proof_deep`].
    fn deep_cached_sparse(&self) -> Option<(&[u32], &[[u8; 32]])> {
        let entry: &CacheEntry = match self {
            BloomSrc::HierCached(e) => e,
            BloomSrc::Shared(arc) => arc,
            BloomSrc::Computed(_) => return None,
        };
        match (&entry.0, entry.2.as_deref()) {
            (CachedBloomData::Sparse(indices), Some(deep)) => Some((&indices[..], &deep[..])),
            _ => None,
        }
    }
}

/// The zero-mode deep chunk-tree cache of a Sparse entry, straight from its
/// sorted index list, and the filter root that is its slot 0.
///
/// Why a Sparse entry wants one at all: the `latest` and `latest_bucketed`
/// walks' label is PRESENT in its own bucket, so unlike a monitor over a
/// whole bucket (which resolves at a cached bucket root) they descend inside
/// the bucket and open ~`log2(bucket_leaves)` sibling filters per probe.
/// Those siblings are below the dense threshold, so they were Sparse
/// entries with no cache, and each opening materialized a `2^m/8` array and
/// ran the uncached prover: ~150 ms × 13 ≈ 2 s per probe at m = 30 on the
/// first grid cell, against sub-millisecond for the whole-bucket walks. With
/// the cache an opening is a window extract plus ~31 hashes, the same as a
/// Dense entry's.
///
/// Cost: `2^(l - skip + 1)` slots of 32 B whatever the set-bit count —
/// 8 MB at m = 30, 32 MB at m = 32 — counted by `BatchCache::entry_bytes`
/// like a Dense entry's, and built in O(set bits + slots). The bottom cells
/// are hashed in parallel: a node of 10^5 set bits owns nearly every cell,
/// and serially that was ~0.3 s per in-bucket node, half of a sweep's
/// warmup on the first grid cell. Same bytes either way
/// (`sparse_deep_cache_par_matches_serial`).
fn sparse_deep_cache(indices: &[u32], m: u32, lam: u32) -> ([u8; 32], Arc<Vec<[u8; 32]>>) {
    let dc = compute_chunk_tree_cache_sparse_deep_par(indices, m, lam, LEAF_SKIP_LEVELS);
    let root = dc[0];
    (root, Arc::new(dc))
}

/// Zero proof for `key` against a Sparse entry that carries its deep cache.
///
/// Same rule as `SimpleBloom::check_and_prove_zero`: the FIRST of the key's
/// `k` positions that is clear is the one proven, `None` when all are set.
/// The proof itself comes from `windowed_zero_chunk_proof`, which
/// `test_windowed_primitives_match_dense` pins byte-identical to the dense
/// deep-cached prover — so the bytes on the wire do not depend on which
/// representation the cache happened to hold.
fn sparse_zero_proof_deep(
    indices: &[u32],
    deep: &[[u8; 32]],
    key: &[u8],
    m: u32,
    k: u32,
    lam: u32,
) -> Option<BloomChunkProof> {
    let positions = bloom_hashes(key, m, k);
    let zero_bit = *positions
        .iter()
        .find(|&&p| indices.binary_search(&(p as u32)).is_err())?;
    let (lo, hi) = window_bit_range(zero_bit, m, lam, LEAF_SKIP_LEVELS);
    let a = indices.partition_point(|&v| v < lo);
    let b = indices.partition_point(|&v| (v as u64) < hi);
    let win = ProofWindow { chunk_lo: lo as usize / lam as usize, indices: &indices[a..b] };
    Some(windowed_zero_chunk_proof(zero_bit, &win, deep, m, lam, LEAF_SKIP_LEVELS))
}

/// A cache entry's root and deep chunk-tree cache from its filter data.
///
/// A Dense entry's cache is built once here; its root slot IS the bloom
/// merkle root (asserted by the deep-cache tests in bloom.rs), so Dense
/// skips the separate merkleize entirely. Saturation rule: a fully saturated
/// filter commits the canonical constant and never needs a chunk cache
/// (proofs against it are empty). Sparse entries carry the cache too — see
/// `sparse_deep_cache` for why and what it costs.
///
/// Both builders are the PARALLEL ones: this is a cache fill, never a
/// proof. The provers only ever read what is built here, so the per-probe
/// prove and verify times are untouched by how many cores filled the
/// cache — and a sweep builds a dozen dense caches of ~0.55 s each at
/// m = 31, which is why they are built across cores.
fn finish_cache_entry(
    data: &CachedBloomData,
    m: u32,
    lam: u32,
) -> ([u8; 32], Option<Arc<Vec<[u8; 32]>>>) {
    finish_cache_entry_with(data, m, lam, true)
}

/// [`finish_cache_entry`], with the deep cache of a SPARSE entry optional.
///
/// A pinned path's ancestor is fetched for its root alone — the label
/// discharged above it (or present in it, for `latest`), so no zero proof
/// is ever asked of it unless a false positive at a level above descends
/// into it, which the dense levels absorb. Its deep cache is `O(non-empty
/// cells · 2^skip)` hashes, which for a node of a few hundred thousand set
/// bits is ~60 hashes per bit — against ~2 per non-empty chunk for the
/// root. The precompute therefore publishes such a node without the cache,
/// and `ranged_recurse` builds and publishes one the first time a zero
/// proof is wanted against it (`upgrade`). Dense entries always carry it:
/// the bucket roots and the FP levels under them are exactly where zero
/// proofs are made.
fn finish_cache_entry_with(
    data: &CachedBloomData,
    m: u32,
    lam: u32,
    want_deep: bool,
) -> ([u8; 32], Option<Arc<Vec<[u8; 32]>>>) {
    if let CachedBloomData::Sparse(indices) = data {
        if !want_deep {
            // `merkleize_sparse` ignores k: the root is a function of the
            // set bits alone.
            return (SimpleBloom::merkleize_sparse(indices, m, 0, lam), None);
        }
    }
    match data {
        CachedBloomData::Dense(bloom) if bloom.is_saturated() => (saturated_bloom_root(m, lam), None),
        CachedBloomData::Dense(bloom) => {
            let dc = bloom.compute_chunk_tree_cache_par(LEAF_SKIP_LEVELS);
            (dc[0], Some(Arc::new(dc)))
        }
        CachedBloomData::Sparse(indices) => {
            let (root, dc) = sparse_deep_cache(indices, m, lam);
            (root, Some(dc))
        }
        CachedBloomData::Saturated => (saturated_bloom_root(m, lam), None),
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
    let hier_hit: Option<&CacheEntry> = if let Some(c) = cache {
        match c.get_bloom_hierarchical(tree_idx, base, size) {
            Some(entry) => match &entry.0 {
                CachedBloomData::Saturated => Some(entry),
                _ if !config.subtree_has_swap(base, size) => Some(entry),
                _ => None,
            },
            None => None,
        }
    } else {
        None
    };
    if let Some(entry) = hier_hit {
        if let Some(d) = diag.as_deref_mut() { d.nodes_cached_hit += 1; }
        let mr = entry.1;
        return (BloomSrc::HierCached(entry), mr);
    }
    if let Some(c) = cache {
        let cache_key = (tree_idx, base, size);
        let subtree_modified = config.subtree_has_swap(base, size);
        // A node the sweep PRECOMPUTED sits in the batch cache whether or
        // not it holds a swap (`precompute_sweep` puts the whole target
        // bucket there), so an unswapped node looks there before the
        // cross-sweep cache it would otherwise be computed into.
        if !subtree_modified {
            if let Some(arc) = batch_cache.and_then(|bc| bc.get(cache_key)) {
                if let Some(d) = diag.as_deref_mut() { d.nodes_cached_hit += 1; }
                let mr = arc.1;
                return (BloomSrc::Shared(arc), mr);
            }
        }
        let picked_cache: Option<&BatchCache> = if subtree_modified {
            batch_cache
        } else {
            cross_cache.or(batch_cache)
        };
        if let Some(bc) = picked_cache {
            let mut gb_s = 0.0f64;
            let mut mr_s = 0.0f64;
            let want_diag = diag.is_some();
            let (arc, was_computed) = bc.get_or_compute(cache_key, || {
                let t0 = if want_diag { Some(Instant::now()) } else { None };
                // Inside a bucket the sweep hashed into lists, a node is
                // built from them — a false-positive descent the precompute
                // did not reach costs a merge, not a re-hash of its entries.
                let lists = batch_cache.and_then(|b| b.leaf_lists_covering(base, size));
                let data = match lists {
                    Some(l) => l.node_bloom(config, base, size, size >= config.bucket_leaves),
                    None => c.get_bloom(config, base, size),
                };
                if let Some(t) = t0 { gb_s = t.elapsed().as_secs_f64(); }
                let t1 = if want_diag { Some(Instant::now()) } else { None };
                let (mr, deep) = finish_cache_entry(&data, config.m, config.lam);
                if let Some(t) = t1 { mr_s = t.elapsed().as_secs_f64(); }
                (data, mr, deep)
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
        let t1 = if want_diag { Some(Instant::now()) } else { None };
        let mr = data.merkle_root(config.m, config.k, config.lam);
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
    let t1 = if want_diag { Some(Instant::now()) } else { None };
    let mr = data.merkle_root(config.m, config.k, config.lam);
    let mr_s = t1.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    if let Some(d) = diag.as_deref_mut() {
        d.nodes_uncached += 1;
        d.uncached_leaves_total += size;
        d.get_bloom_s += gb_s;
        d.merkle_root_s += mr_s;
    }
    (BloomSrc::Computed(data), mr)
}

// ============================================================================
// The ranged multi-label walk
// ============================================================================

/// A leaf whose membership path this walk has to produce.
///
/// The virtual forest fills every off-path slot with a PRF dummy, so a
/// membership proof only reconstructs the tree root the absence walk
/// claims if the walk itself hashes the pinned leaf and its ancestors for
/// real (dummy on the off-path side) and hands back the levels it used.
/// The disk and in-RAM sources get this for free — their covers carry
/// real inner hashes — which is why `prover::dfs_emit_ranged` has no such
/// parameter.
#[derive(Clone, Copy)]
struct Pin<'a> {
    /// Global leaf position holding the entry.
    leaf: u64,
    /// The label committed at that leaf (present in its filter and trie).
    key: &'a [u8],
}

/// What the walk needs at every node and never changes as it descends.
struct WalkCtx<'a> {
    config: &'a VirtualForestConfig,
    gen: LeafGen,
    cache: Option<&'a BloomCache>,
    batch_cache: Option<&'a BatchCache>,
    cross_cache: Option<&'a BatchCache>,
    /// The shared open-bucket filter. `None` builds one per walk, which is
    /// what the tests do.
    running: Option<&'a RunningStore>,
    /// Hash off-path subtrees for real instead of with PRF dummies. That
    /// makes the virtual forest equal a real one built from the same
    /// entries — the only way a bench proof can be compared byte for byte
    /// against `prover::prove_*` — at O(subtree) per off-path node, so it
    /// is for the differential tests alone.
    exact: bool,
}

impl<'a> WalkCtx<'a> {
    fn new(
        config: &'a VirtualForestConfig,
        cache: Option<&'a BloomCache>,
        batch_cache: Option<&'a BatchCache>,
        cross_cache: Option<&'a BatchCache>,
        running: Option<&'a RunningStore>,
    ) -> Self {
        WalkCtx {
            config,
            gen: config.leaf_gen(),
            cache,
            batch_cache,
            cross_cache,
            running,
            exact: false,
        }
    }

    /// The open bucket's filter: from the shared store when the caller passed
    /// one, otherwise computed for this walk alone.
    fn running_view(&self) -> Arc<RunningView> {
        match self.running {
            Some(store) => store.view(self.config),
            None => Arc::new(RunningView::new(self.config)),
        }
    }
}

/// The digest a subtree really has: every leaf hashed from its own trie
/// and filter, every internal node from its children and its own filter.
/// Only `exact` mode calls this.
fn exact_subtree_hash(ctx: &WalkCtx, tree_idx: usize, base: u64, size: u64) -> [u8; 32] {
    let config = ctx.config;
    if size == 1 {
        let indices = leaf_bloom_indices(config, base);
        let bloom_root =
            SimpleBloom::merkleize_sparse(&indices, config.m, config.k, config.lam);
        let trie_root = leaf_trie(config, ctx.cache, base).root();
        return leaf_digest(&trie_root, &bloom_root, config.leaf_n_entries(base) as u32);
    }
    // Above bucket height there is no filter to fetch — and fetching one
    // would be the expensive part of this walk.
    let bloom_root = size_has_filter(size, config.bucket_leaves).then(|| {
        fetch_subtree_bloom(
            config, ctx.cache, ctx.batch_cache, ctx.cross_cache, tree_idx, base, size, None,
        )
        .1
    });
    let half = size / 2;
    let inner = h3(
        &[INNER_HASH_PREFIX],
        &exact_subtree_hash(ctx, tree_idx, base, half),
        &exact_subtree_hash(ctx, tree_idx, base + half, half),
    );
    node_hash_from_inner(&inner, bloom_root.as_ref())
}

/// One `MembershipLevel` per pin under this node, pushed on the unwind so
/// the collected path reads leaf→root.
fn push_pin_levels(
    pins: &[Pin],
    pin_levels: &mut [Vec<MembershipLevel>],
    mid: u64,
    left_hash: &[u8; 32],
    right_hash: &[u8; 32],
    bloom_root: Option<&[u8; 32]>,
) {
    for (pin, levels) in pins.iter().zip(pin_levels.iter_mut()) {
        let i_am_left = pin.leaf < mid;
        levels.push(MembershipLevel {
            sibling_hash: if i_am_left { *right_hash } else { *left_hash },
            i_am_left,
            // `None` above bucket height, which is the shape
            // `verify_membership_at` requires at that level.
            bloom_root: bloom_root.copied(),
        });
    }
}

/// Stream the script token(s) for the subtree over leaves `[base, base +
/// size)` for the labels in `live`, and collect the membership levels of
/// every pin beneath it. Returns `(node_hash, prove_time_ms)`.
///
/// Mirrors `prover::dfs_emit_ranged` token for token — it is the
/// normative order and `proofs::verify_ranged_subtree` is the parser:
/// tag, a leaf's `n_entries`, the mask over the active labels, their zero
/// proofs, the `bloom_root` when no zero proof was emitted, then the
/// leaf's trie answers (or its `trie_root`) / the inner hash / the two
/// children. Where the real prover reads a committed hash the virtual
/// forest substitutes a PRF dummy, which nothing in those slots binds.
///
/// `pins` (sorted by leaf, all inside this subtree) and `pin_levels` are
/// the bench's extra: see [`Pin`]. `emit` is false below a cover, where
/// the walk still has to hash a pinned path but its tokens are not on the
/// wire. `warmup` skips every proof and hash and keeps only the cache
/// fills.
#[allow(clippy::too_many_arguments)]
fn ranged_recurse(
    ctx: &WalkCtx,
    tree_base: u64,
    tree_idx: usize,
    base: u64,
    size: u64,
    ranges: &[LabelRange],
    live: &[usize],
    pins: &[Pin],
    pin_levels: &mut [Vec<MembershipLevel>],
    mut diag: Option<&mut LatestDiag>,
    w: &mut ScriptWriter,
    emit: bool,
    warmup: bool,
) -> ([u8; 32], f64) {
    let config = ctx.config;
    let gen = &ctx.gen;
    let (m, k, lam) = (config.m, config.k, config.lam);
    let emit = emit && !warmup;
    let active: Vec<usize> =
        live.iter().copied().filter(|&i| ranges[i].meets(base, size)).collect();
    let pinned = !pins.is_empty();
    let level = size.trailing_zeros();
    let pos = (base - tree_base) / size;
    if let Some(d) = diag.as_deref_mut() {
        if active.len() > 1 {
            d.nodes_multi_active += 1;
        }
    }

    if size == 1 {
        if let Some(d) = diag.as_deref_mut() {
            d.nodes_leaf += 1;
        }
        if warmup {
            return ([0u8; 32], 0.0);
        }
        let n_entries = config.leaf_n_entries(base) as u32;
        if emit {
            w.emit_tag(TAG_LEAF);
            w.emit_u32(n_entries);
        }

        // The leaf shows its real filter when a label is live over it or
        // when a membership proof has to rebuild the same digest;
        // otherwise the root rides into `leaf_digest` unbound and a PRF
        // dummy does.
        let real = !active.is_empty() || pinned || ctx.exact;
        let indices = real.then(|| leaf_bloom_indices(config, base));
        let bloom_root = match &indices {
            Some(idx) => SimpleBloom::merkleize_sparse(idx, m, k, lam),
            None => gen.dummy_bloom_root(tree_base, 0, base - tree_base),
        };

        let mut prove_ms = 0.0f64;
        let mut remaining: Vec<usize> = Vec::with_capacity(active.len());
        let mut any_zero = false;
        if !active.is_empty() {
            let idx = indices.as_ref().expect("an active leaf shows its filter");
            let mut mask = vec![false; active.len()];
            let mut zero_proofs = Vec::new();
            let prove_start = Instant::now();
            for (j, &i) in active.iter().enumerate() {
                match sparse_zero_chunk_proof(idx, &ranges[i].key, m, k, lam) {
                    Some(zp) => {
                        mask[j] = true;
                        zero_proofs.push(zp);
                    }
                    None => remaining.push(i),
                }
            }
            prove_ms += prove_start.elapsed().as_secs_f64() * 1000.0;
            if emit {
                w.emit_mask(&mask);
                for zp in &zero_proofs {
                    w.emit_zero_proof(zp);
                }
            }
            any_zero = !zero_proofs.is_empty();
        }
        if !any_zero && emit {
            w.emit_32(&bloom_root);
        }

        // Filter false positives answer from the trie — the only path
        // that needs it, besides a pinned leaf's own root.
        let trie_root = if remaining.is_empty() {
            if pinned || ctx.exact {
                let trie = leaf_trie(config, ctx.cache, base);
                debug_assert!(
                    pins.iter().all(|p| trie.index_of_label(p.key).is_some()),
                    "a pinned label is missing from leaf {base}'s trie",
                );
                trie.root()
            } else {
                gen.dummy_trie_root(base)
            }
        } else {
            let prove_start = Instant::now();
            let trie = leaf_trie(config, ctx.cache, base);
            for &i in &remaining {
                let kh = key_hash(&ranges[i].key);
                match trie.prove_absent(&kh) {
                    Ok((Absence::Empty, tp)) => {
                        if emit {
                            w.emit_trie_absence(None, &tp)
                        }
                    }
                    Ok((Absence::Neighbour(n), tp)) => {
                        if emit {
                            w.emit_trie_absence(
                                Some((trie.keyhash(n), &trie.value_hash(n))),
                                &tp,
                            )
                        }
                    }
                    Err(TrieError::Present(_)) => panic!(
                        "label {:02x?} is present at leaf {} — it is not absent from \
                         the walked range",
                        &ranges[i].key, base
                    ),
                    Err(e) => panic!("leaf {} trie absence proof failed: {:?}", base, e),
                }
            }
            prove_ms += prove_start.elapsed().as_secs_f64() * 1000.0;
            debug_assert!(
                pins.iter().all(|p| trie.index_of_label(p.key).is_some()),
                "a pinned label is missing from leaf {base}'s trie",
            );
            trie.root()
        };
        if remaining.is_empty() && emit {
            w.emit_32(&trie_root);
        }
        return (leaf_digest(&trie_root, &bloom_root, n_entries), prove_ms);
    }

    // Above bucket height the node carries NO filter: no mask, no zero
    // proofs, no `bloom_root` slot, ever. Mirrors the bare arm of
    // `proofs::verify_ranged_subtree` token for token. Nothing is
    // discharged here, so every active label descends — which is also why
    // this arm does no bloom fetch at all.
    if !size_has_filter(size, config.bucket_leaves) {
        let half = size / 2;
        let split = pins.partition_point(|p| p.leaf < base + half);
        let (l_pins, r_pins) = pins.split_at(split);
        let (l_levels, r_levels) = pin_levels.split_at_mut(split);
        let descend = !active.is_empty() || pinned || ctx.exact;
        if emit {
            w.emit_tag(TAG_NODE);
        }
        if !descend {
            // A positional cover: its pair hash only, and nothing binds it,
            // so a PRF dummy stands in exactly as below bucket height.
            if let Some(d) = diag.as_deref_mut() {
                d.nodes_epoch_cover += 1;
            }
            if warmup {
                return ([0u8; 32], 0.0);
            }
            let inner = h3(
                &[INNER_HASH_PREFIX],
                &gen.dummy_hash(tree_base, level - 1, 2 * pos),
                &gen.dummy_hash(tree_base, level - 1, 2 * pos + 1),
            );
            if emit {
                w.emit_32(&inner);
            }
            return (node_hash_from_inner(&inner, None), 0.0);
        }
        // Active labels (or a pinned path) below: emit the two children.
        // A label on the wire here is NOT emitted as a cover — the bare
        // form has no slot for one — so `active`, not `remaining`, goes
        // down both sides.
        if active.is_empty() {
            // Only a pinned path runs through: the children's tokens are
            // not on the wire, but the path still has to hash for real.
            if let Some(d) = diag.as_deref_mut() {
                d.nodes_bloom_cover += 1;
            }
            let (left_hash, l_ms) = if !l_pins.is_empty() {
                ranged_recurse(
                    ctx, tree_base, tree_idx, base, half, ranges, &[], l_pins, l_levels,
                    diag.as_deref_mut(), w, false, warmup,
                )
            } else if ctx.exact {
                (exact_subtree_hash(ctx, tree_idx, base, half), 0.0)
            } else {
                (gen.dummy_hash(tree_base, level - 1, 2 * pos), 0.0)
            };
            let (right_hash, r_ms) = if !r_pins.is_empty() {
                ranged_recurse(
                    ctx, tree_base, tree_idx, base + half, half, ranges, &[], r_pins,
                    r_levels, diag.as_deref_mut(), w, false, warmup,
                )
            } else if ctx.exact {
                (exact_subtree_hash(ctx, tree_idx, base + half, half), 0.0)
            } else {
                (gen.dummy_hash(tree_base, level - 1, 2 * pos + 1), 0.0)
            };
            if warmup {
                return ([0u8; 32], 0.0);
            }
            let inner = h3(&[INNER_HASH_PREFIX], &left_hash, &right_hash);
            if emit {
                w.emit_32(&inner);
            }
            push_pin_levels(pins, pin_levels, base + half, &left_hash, &right_hash, None);
            return (node_hash_from_inner(&inner, None), l_ms + r_ms);
        }
        if let Some(d) = diag.as_deref_mut() {
            d.nodes_recurse += 1;
        }
        let (left_hash, left_ms) = ranged_recurse(
            ctx, tree_base, tree_idx, base, half, ranges, &active, l_pins, l_levels,
            diag.as_deref_mut(), w, emit, warmup,
        );
        let (right_hash, right_ms) = ranged_recurse(
            ctx, tree_base, tree_idx, base + half, half, ranges, &active, r_pins, r_levels,
            diag.as_deref_mut(), w, emit, warmup,
        );
        if warmup {
            return ([0u8; 32], 0.0);
        }
        push_pin_levels(pins, pin_levels, base + half, &left_hash, &right_hash, None);
        return (
            compute_node_hash(&left_hash, &right_hash, None),
            left_ms + right_ms,
        );
    }

    // A node no label is live over and no membership path runs through is
    // a bare positional cover: digest parts only, nothing binding them.
    if active.is_empty() && !pinned && !ctx.exact {
        if let Some(d) = diag.as_deref_mut() {
            d.nodes_epoch_cover += 1;
        }
        if warmup {
            return ([0u8; 32], 0.0);
        }
        let bloom_root = gen.dummy_bloom_root(tree_base, level, pos);
        let inner = h3(
            &[INNER_HASH_PREFIX],
            &gen.dummy_hash(tree_base, level - 1, 2 * pos),
            &gen.dummy_hash(tree_base, level - 1, 2 * pos + 1),
        );
        if emit {
            w.emit_tag(TAG_NODE);
            w.emit_32(&bloom_root);
            w.emit_32(&inner);
        }
        return (node_hash_from_inner(&inner, Some(&bloom_root)), 0.0);
    }

    // Route every bloom lookup through the unified fetch so off-path
    // siblings and other-tree walks share single-flight memoization.
    // Always called (warmup or real): the cache fill is the point.
    let (bloom_src, bloom_root) = fetch_subtree_bloom(
        config,
        ctx.cache,
        ctx.batch_cache,
        ctx.cross_cache,
        tree_idx,
        base,
        size,
        diag.as_deref_mut(),
    );
    if emit {
        w.emit_tag(TAG_NODE);
    }

    // Labels this node's own filter discharges. A saturated filter has no
    // zero bit, and `has_zero_for_key` says so without materializing it.
    let mut mask = vec![false; active.len()];
    let mut zero_slots: Vec<usize> = Vec::new();
    let mut remaining: Vec<usize> = Vec::with_capacity(active.len());
    if !active.is_empty() {
        let has_zero_start = Instant::now();
        let data = bloom_src.as_data();
        for (j, &i) in active.iter().enumerate() {
            if data.has_zero_for_key(&ranges[i].key, m, k) {
                mask[j] = true;
                zero_slots.push(j);
            } else {
                remaining.push(i);
            }
        }
        if let Some(d) = diag.as_deref_mut() {
            d.has_zero_s += has_zero_start.elapsed().as_secs_f64();
        }
    }

    // A Sparse entry the precompute published without its deep cache (a
    // pinned path's ancestor — see `finish_cache_entry_with`) is being asked
    // for a zero proof after all: a false positive above descended into it.
    // Build the cache here, OUTSIDE the prove timer (it is a cache fill the
    // warmup would have done), publish it so the probe pass finds it, and
    // prove against it below exactly as against a precomputed one.
    let lazy_deep: Option<Arc<Vec<[u8; 32]>>> = match (&bloom_src, bloom_src.as_data()) {
        (BloomSrc::Shared(arc), CachedBloomData::Sparse(indices))
            if !zero_slots.is_empty() && arc.2.is_none() =>
        {
            let (root, dc) = sparse_deep_cache(indices, m, lam);
            debug_assert_eq!(root, arc.1, "deep cache root disagrees with the published root");
            let upgraded = Arc::new((arc.0.clone(), arc.1, Some(Arc::clone(&dc))));
            let key = (tree_idx, base, size);
            let _ = [ctx.batch_cache, ctx.cross_cache]
                .into_iter()
                .flatten()
                .any(|bc| bc.upgrade(key, arc, Arc::clone(&upgraded)));
            if let Some(d) = diag.as_deref_mut() {
                d.nodes_uncached += 1;
            }
            Some(dc)
        }
        _ => None,
    };

    let mut prove_ms = 0.0f64;
    let mut zero_proofs: Vec<BloomChunkProof> = Vec::new();
    if !zero_slots.is_empty() && !warmup {
        let prove_start = Instant::now();
        if let (CachedBloomData::Sparse(indices), Some(deep)) = (bloom_src.as_data(), &lazy_deep) {
            for &j in &zero_slots {
                zero_proofs.push(
                    sparse_zero_proof_deep(indices, deep, &ranges[active[j]].key, m, k, lam)
                        .expect("has_zero true but prove failed"),
                );
            }
        } else if let Some((bloom, deep)) = bloom_src.deep_cached() {
            for &j in &zero_slots {
                zero_proofs.push(
                    bloom
                        .check_and_prove_zero_deep_cached(&ranges[active[j]].key, deep, LEAF_SKIP_LEVELS)
                        .expect("has_zero true but prove failed"),
                );
            }
        } else if let Some((indices, deep)) = bloom_src.deep_cached_sparse() {
            for &j in &zero_slots {
                zero_proofs.push(
                    sparse_zero_proof_deep(indices, deep, &ranges[active[j]].key, m, k, lam)
                        .expect("has_zero true but prove failed"),
                );
            }
        } else {
            // Only a `Computed` source (no cache configured) lands here now:
            // both cached forms carry a deep cache.
            let bloom = bloom_src.into_simple_bloom(m, k, lam);
            for &j in &zero_slots {
                zero_proofs.push(
                    bloom
                        .check_and_prove_zero(&ranges[active[j]].key)
                        .expect("has_zero true but prove failed"),
                );
            }
        }
        prove_ms += prove_start.elapsed().as_secs_f64() * 1000.0;
        if let Some(d) = diag.as_deref_mut() {
            d.prove_s += prove_ms / 1000.0;
        }
    }
    if emit {
        if !active.is_empty() {
            w.emit_mask(&mask);
        }
        for zp in &zero_proofs {
            w.emit_zero_proof(zp);
        }
        if zero_proofs.is_empty() {
            w.emit_32(&bloom_root);
        }
    }

    let half = size / 2;
    let split = pins.partition_point(|p| p.leaf < base + half);
    let (l_pins, r_pins) = pins.split_at(split);
    let (l_levels, r_levels) = pin_levels.split_at_mut(split);

    if remaining.is_empty() {
        // A cover: only this node's digest parts go on the wire. A child
        // a membership path runs through is still hashed for real.
        if let Some(d) = diag.as_deref_mut() {
            d.nodes_bloom_cover += 1;
        }
        if warmup {
            if !l_pins.is_empty() {
                ranged_recurse(
                    ctx, tree_base, tree_idx, base, half, ranges, &[], l_pins, l_levels,
                    diag.as_deref_mut(), w, false, true,
                );
            }
            if !r_pins.is_empty() {
                ranged_recurse(
                    ctx, tree_base, tree_idx, base + half, half, ranges, &[], r_pins,
                    r_levels, diag.as_deref_mut(), w, false, true,
                );
            }
            return ([0u8; 32], 0.0);
        }
        let left_hash = if !l_pins.is_empty() {
            ranged_recurse(
                ctx, tree_base, tree_idx, base, half, ranges, &[], l_pins, l_levels,
                diag.as_deref_mut(), w, false, false,
            )
            .0
        } else if ctx.exact {
            exact_subtree_hash(ctx, tree_idx, base, half)
        } else {
            gen.dummy_hash(tree_base, level - 1, 2 * pos)
        };
        let right_hash = if !r_pins.is_empty() {
            ranged_recurse(
                ctx, tree_base, tree_idx, base + half, half, ranges, &[], r_pins,
                r_levels, diag.as_deref_mut(), w, false, false,
            )
            .0
        } else if ctx.exact {
            exact_subtree_hash(ctx, tree_idx, base + half, half)
        } else {
            gen.dummy_hash(tree_base, level - 1, 2 * pos + 1)
        };
        let inner = h3(&[INNER_HASH_PREFIX], &left_hash, &right_hash);
        if emit {
            w.emit_32(&inner);
        }
        push_pin_levels(
            pins, pin_levels, base + half, &left_hash, &right_hash, Some(&bloom_root),
        );
        return (node_hash_from_inner(&inner, Some(&bloom_root)), prove_ms);
    }

    if let Some(d) = diag.as_deref_mut() {
        d.nodes_recurse += 1;
    }
    let (left_hash, left_ms) = ranged_recurse(
        ctx, tree_base, tree_idx, base, half, ranges, &remaining, l_pins, l_levels,
        diag.as_deref_mut(), w, emit, warmup,
    );
    let (right_hash, right_ms) = ranged_recurse(
        ctx, tree_base, tree_idx, base + half, half, ranges, &remaining, r_pins, r_levels,
        diag.as_deref_mut(), w, emit, warmup,
    );
    if warmup {
        return ([0u8; 32], 0.0);
    }
    push_pin_levels(
        pins, pin_levels, base + half, &left_hash, &right_hash, Some(&bloom_root),
    );
    (
        compute_node_hash(&left_hash, &right_hash, Some(&bloom_root)),
        prove_ms + left_ms + right_ms,
    )
}

#[allow(clippy::too_many_arguments)]
fn jit_latest_proof(config: &VirtualForestConfig, global_entry_idx: u64, cache: Option<&BloomCache>, batch_cache: Option<&BatchCache>, cross_cache: Option<&BatchCache>, running: Option<&RunningStore>, want_diag: bool, defer_verify: bool) -> (ProofResult, Option<VerifyContext>, Option<LatestDiag>) {
    let jit_start = Instant::now();

    let (key, value, _) = config.entry_key_value(global_entry_idx);
    let global_leaf_idx = config.leaf_of_entry(global_entry_idx);
    // Positions are epochs: the entry's epoch is its leaf position + 1,
    // and the absence walk covers the leaves from that position on.
    let entry_epoch = global_leaf_idx + 1;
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
    // The proof's one Bloom opening, at the entry's own leaf.
    let entry_leaf_indices: Vec<u32> = leaf_bloom_indices(config, global_leaf_idx);
    let entry_leaf_bloom_root =
        SimpleBloom::merkleize_sparse(&entry_leaf_indices, config.m, config.k, config.lam);
    let entry_leaf_bloom_proof =
        sparse_leaf_multi_proof(&entry_leaf_indices, &key, config.m, config.k, config.lam);
    let entry_trie = leaf_trie(config, cache, global_leaf_idx);
    let entry_trie_proof = entry_trie.prove_membership(
        entry_trie
            .index_of_label(&key)
            .expect("the probed entry is in its own leaf's trie"),
    );
    let entry_leaf_n_entries = config.leaf_n_entries(global_leaf_idx) as u32;

    // The absence script: one walk per tree in MMR order, over the leaves
    // after the entry. The entry tree's walk doubles as the membership
    // descent and yields the path levels.
    let ctx = WalkCtx::new(config, cache, batch_cache, cross_cache, running);
    let ranges = [LabelRange::new(&key, entry_epoch, config.n_leaves)];
    let pins = [Pin { leaf: global_leaf_idx, key: &key }];
    let mut pin_levels: Vec<Vec<MembershipLevel>> = vec![Vec::new()];
    let mut tree_root_hashes: Vec<[u8; 32]> = Vec::with_capacity(tree_sizes.len());
    let mut absence_script: Vec<u8> = Vec::new();
    let mut tb = 0u64;
    // As in the other two walks: the token before the first tree below bucket
    // size, and no sub-script for those trees once it has discharged the
    // label. A `LatestProof`'s absence range is `[entry_epoch, head)`, so the
    // label is active in the open bucket unless the entry IS the head.
    let running = ctx.running_view();
    let mut live: Vec<usize> = vec![0];
    let mut seen_open = false;
    let mut discharged = false;
    for (idx, &sz) in tree_sizes.iter().enumerate() {
        let mut w = ScriptWriter::new();
        // The entry tree's walk doubles as the membership descent: it is
        // the only one carrying the pin.
        let (here, levels_here): (&[Pin], &mut [Vec<MembershipLevel>]) =
            if idx == entry_tree_idx {
                (&pins, &mut pin_levels[..])
            } else {
                (&[], &mut [])
            };
        let in_open = sz < config.bucket_leaves;
        if in_open && !seen_open {
            seen_open = true;
            let (reduced, emitted) = running.emit_token(config, &mut w, &ranges, &live, true);
            live = reduced;
            discharged = emitted && running.all_discharged(config, &ranges, &live);
        }
        // A pinned tree in a discharged open bucket is still WALKED, just not
        // emitted: `ranged_recurse` collects the pin's membership levels as it
        // hashes the path whether or not it writes tokens, which is exactly
        // the real prover's split — the membership proof is its own structure,
        // not part of the absence script.
        let (root, ms) = ranged_recurse(
            &ctx, tb, idx, tb, sz, &ranges, &live, here, levels_here,
            diag_opt.as_mut(), &mut w, !(in_open && discharged), false,
        );
        absence_script.extend_from_slice(&w.into_bytes());
        tree_root_hashes.push(root);
        prove_time_total += ms;
        tb += sz;
    }
    let _ = entry_tree_base;
    let levels = pin_levels.remove(0);

    let proof = LatestProof {
        entry_epoch,
        membership: MembershipProof {
            key: key.clone(),
            value: value.clone(),
            tree_index: entry_tree_idx as u16,
            n_entries: entry_leaf_n_entries,
            trie_proof: entry_trie_proof,
            leaf_bloom_root: entry_leaf_bloom_root,
            leaf_bloom_proof: entry_leaf_bloom_proof,
            path: levels,
        },
        absence_script,
    };

    let proof_bytes = proof.serialize().len();
    let jit_ms = jit_start.elapsed().as_secs_f64() * 1000.0 - prove_time_total;

    if defer_verify {
        let ctx = VerifyContext::Latest {
            proof, roots: tree_root_hashes, total_leaves,
            running_root: running.root,
            m: config.m, k: config.k, lam: config.lam,
            bucket_leaves: config.bucket_leaves,
        };
        (ProofResult { prove_ms: prove_time_total, verify_ms: 0.0, proof_bytes, jit_ms, ..Default::default() }, Some(ctx), diag_opt)
    } else {
        #[cfg(feature = "verify-timing")]
        merkle_bloom::bloom::reset_verify_timing();
        let verify_start = Instant::now();
        let ok = FMNForest::verify_latest(
            &proof, &tree_root_hashes, total_leaves, Some(&running.root), config.m,
            config.k, config.lam, config.bucket_leaves,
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
        (ProofResult { prove_ms: prove_time_total, verify_ms, proof_bytes, jit_ms, ..Default::default() }, None, diag_opt)
    }
}

/// Sequential cache-warming pass that mirrors `jit_latest_proof` but skips
/// every expensive proof-generation step. The only side effect that
/// matters is populating `batch_cache` / `cross_cache` for the subsequent
/// parallel pass — once the cache is warm, the parallel pass'
/// `fetch_subtree_bloom` calls become hot reads.
///
/// Nested rayon inside compute closures is now always safe (get_or_compute
/// holds no lock during compute), but the sequential warmup is still what
/// prevents same-key duplicate computes in the parallel pass: concurrent
/// misses on an in-flight key duplicate the work rather than wait, so
/// warming the cache first keeps the dup count at zero.
///
/// The first probe pays the bulk of the compute cost; probes 2..N hit a
/// hot cache and finish in milliseconds.
fn jit_latest_proof_warmup(
    config: &VirtualForestConfig,
    global_entry_idx: u64,
    cache: Option<&BloomCache>,
    batch_cache: Option<&BatchCache>,
    cross_cache: Option<&BatchCache>,
    running: Option<&RunningStore>,
    mut diag: Option<&mut LatestDiag>,
) {
    let (key, _value, _) = config.entry_key_value(global_entry_idx);
    let global_leaf_idx = config.leaf_of_entry(global_entry_idx);
    let entry_epoch = global_leaf_idx + 1;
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

    // Warmup walk over every tree — populates the cache for on-path
    // ancestors and off-path siblings alike. Throwaway out collectors:
    // warmup never writes to them.
    let _ = (entry_tree_base, entry_tree_size, &gen);
    let ctx = WalkCtx::new(config, cache, batch_cache, cross_cache, running);
    // The open bucket's filter is part of what the warmup exists to build:
    // the probe pass then finds it in the store.
    let rv_start = Instant::now();
    let _ = ctx.running_view();
    if let Some(d) = diag.as_deref_mut() {
        d.running_view_s += rv_start.elapsed().as_secs_f64();
    }
    let ranges = [LabelRange::new(&key, entry_epoch, config.n_leaves)];
    let pins = [Pin { leaf: global_leaf_idx, key: &key }];
    let mut pin_levels: Vec<Vec<MembershipLevel>> = vec![Vec::new()];
    let mut tb = 0u64;
    for (idx, &sz) in tree_sizes.iter().enumerate() {
        let mut w = ScriptWriter::new();
        let (here, levels_here): (&[Pin], &mut [Vec<MembershipLevel>]) =
            if idx == entry_tree_idx {
                (&pins, &mut pin_levels[..])
            } else {
                (&[], &mut [])
            };
        // The warmup's own diag (the per-sweep line); the per-probe CSV is
        // the real pass's.
        let _ = ranged_recurse(
            &ctx, tb, idx, tb, sz, &ranges, &[0], here, levels_here,
            diag.as_deref_mut(),
            &mut w, true, true,
        );
        tb += sz;
    }
}

// ============================================================================
// JIT Bucketed Lookup and Monitor
// ============================================================================
//
// The bench has labels, not identities, so a probe's identity and its
// entries are synthesized: the identity is a PRF of (seed, probe), an entry
// is the ECVRF label of `(id, bucket)` planted at a chosen position through
// the same `SwapMap` override the shared-labels scheme uses. Everything
// else about the forest is untouched — the labels proven absent are VRF
// outputs of the same secret and are absent with overwhelming probability,
// exactly like the random non-membership probes, so the walk's
// false-positive descents are real.
//
// The bench plants ONE entry per probe. A lookup's bytes do not depend on
// how many earlier entries the identity has in its bucket: those leaves lie
// below the served position, outside every range, and are plain covers
// (`earlier_updates_in_the_bucket_do_not_change_the_lookup_bytes`).

/// One planted entry of a probe's identity.
#[derive(Clone, Debug)]
struct EntryPlant {
    /// Global ENTRY index whose key the batch's swap map overrides.
    entry_idx: u64,
    /// The leaf that entry lands in — the position the proof binds.
    leaf: u64,
    /// `lab(id, bucket_of(leaf))`.
    label: [u8; 16],
}

/// What a bucketed probe needs, fixed before the batch's swap map is
/// built (the plants ARE the swap map).
#[derive(Clone, Debug)]
struct ProbePlan {
    id: [u8; 16],
    /// The bucket of the newest plant (0 when nothing is planted).
    bucket: u64,
    /// Oldest first; the last one is the identity's newest entry.
    plants: Vec<EntryPlant>,
    /// Monitor only: the window bound, a 0-based leaf position.
    since: u64,
}

impl ProbePlan {
    /// `{ entry index → planted label }`, this probe's share of the
    /// batch's swap map.
    fn swaps(&self) -> impl Iterator<Item = (u64, [u8; 16])> + '_ {
        self.plants.iter().map(|v| (v.entry_idx, v.label))
    }

    /// The identity's newest entry.
    fn newest(&self) -> &EntryPlant {
        self.plants.last().expect("a lookup probe plants its identity")
    }
}

/// The probed identity — a deterministic 16 bytes from (seed, probe).
fn derive_identity(seed: &[u8; 32], probe_idx: usize) -> [u8; 16] {
    let mut input = [0u8; 12];
    input[..4].copy_from_slice(b"vid\0");
    input[4..].copy_from_slice(&(probe_idx as u64).to_be_bytes());
    let h = blake3::keyed_hash(seed, &input);
    let mut id = [0u8; 16];
    id.copy_from_slice(&h.as_bytes()[..16]);
    id
}

/// A deterministic u64 from (seed, tag, probe, i).
fn derive_u64(seed: &[u8; 32], tag: &[u8; 4], probe_idx: usize, i: u64) -> u64 {
    let mut input = [0u8; 20];
    input[..4].copy_from_slice(tag);
    input[4..12].copy_from_slice(&(probe_idx as u64).to_be_bytes());
    input[12..].copy_from_slice(&i.to_be_bytes());
    let h = blake3::keyed_hash(seed, &input);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap())
}

/// A free entry inside `leaf`, starting from a derived offset — `None`
/// when every entry of the leaf is already planted (only reachable at one
/// entry per leaf, where a leaf holds exactly one).
fn free_entry_in_leaf(
    config: &VirtualForestConfig,
    seed: &[u8; 32],
    probe_idx: usize,
    nth: u32,
    leaf: u64,
    taken: &HashSet<u64>,
) -> Option<u64> {
    let (lo, _) = config.entry_range(leaf, 1);
    let n = config.leaf_n_entries(leaf);
    let start = derive_u64(seed, b"vof\0", probe_idx, u64::from(nth)) % n;
    (0..n)
        .map(|s| lo + (start + s) % n)
        .find(|e| !taken.contains(e))
}

/// Up to `n` distinct leaves from `[lo, hi)`, ascending, skipping leaves
/// every probe in the batch has already filled. Fewer than `n` when the
/// range cannot supply them — the caller reduces `j` to what it got.
/// Collisions are rejected with a disjoint hash input, as
/// `build_sweep_swaps` does.
fn pick_distinct_leaves(
    config: &VirtualForestConfig,
    seed: &[u8; 32],
    probe_idx: usize,
    lo: u64,
    hi: u64,
    n: usize,
    taken: &HashSet<u64>,
) -> Vec<u64> {
    if hi <= lo || n == 0 {
        return Vec::new();
    }
    let width = hi - lo;
    let mut chosen: Vec<u64> = Vec::with_capacity(n);
    for i in 0..n as u64 {
        let mut attempt = i;
        // Bounded: after enough disjoint draws the range is either
        // exhausted or the draw lands free.
        for _ in 0..64 {
            let leaf = lo + derive_u64(seed, b"vlf\0", probe_idx, attempt) % width;
            let usable = !chosen.contains(&leaf)
                && free_entry_in_leaf(config, seed, probe_idx, 1, leaf, taken).is_some();
            if usable {
                chosen.push(leaf);
                break;
            }
            attempt += 1024;
        }
    }
    chosen.sort_unstable();
    chosen
}

/// Plant `id`'s `nth` entry (the counter only spreads the in-leaf offset)
/// in `leaf`, labelled `lab(id, bucket)`, and record the entry it took.
/// `None` when the leaf has no free entry left.
#[allow(clippy::too_many_arguments)]
fn plant_entry(
    config: &VirtualForestConfig,
    seed: &[u8; 32],
    probe_idx: usize,
    label: [u8; 16],
    nth: u32,
    leaf: u64,
    taken: &mut HashSet<u64>,
) -> Option<EntryPlant> {
    let entry_idx = free_entry_in_leaf(config, seed, probe_idx, nth, leaf, taken)?;
    taken.insert(entry_idx);
    Some(EntryPlant { entry_idx, leaf, label })
}

/// The lookup's plan: the identity's newest entry at the probe's target
/// leaf — one plant, what the bench measures.
fn plan_lookup(
    config: &VirtualForestConfig,
    seed: &[u8; 32],
    sk: &vrf::SecretKey,
    probe_idx: usize,
    bucket_leaves: u64,
    newest_entry: u64,
    taken: &mut HashSet<u64>,
) -> ProbePlan {
    plan_lookup_with_earlier(
        config, seed, sk, probe_idx, bucket_leaves, newest_entry, 0, taken,
    )
}

/// [`plan_lookup`] plus up to `n_earlier` earlier entries under the SAME
/// label at distinct leaves strictly before the target in its bucket — the
/// case a lookup's bytes must not depend on (test only).
#[allow(clippy::too_many_arguments)]
fn plan_lookup_with_earlier(
    config: &VirtualForestConfig,
    seed: &[u8; 32],
    sk: &vrf::SecretKey,
    probe_idx: usize,
    bucket_leaves: u64,
    newest_entry: u64,
    n_earlier: usize,
    taken: &mut HashSet<u64>,
) -> ProbePlan {
    let id = derive_identity(seed, probe_idx);
    // The target leaf is where the sweep put it; only a full leaf (one
    // entry per leaf, another probe already there) moves it on.
    let mut newest_leaf = config.leaf_of_entry(newest_entry);
    while free_entry_in_leaf(config, seed, probe_idx, 1, newest_leaf, taken).is_none() {
        newest_leaf += 1;
        assert!(newest_leaf < config.n_leaves, "no free leaf left for the probed identity");
    }
    let bucket = bucket_of(newest_leaf, bucket_leaves);
    let (label, _) = sk.label(&bucket_alpha(&id, bucket));
    let lo = bucket * bucket_leaves;
    let earlier =
        pick_distinct_leaves(config, seed, probe_idx, lo, newest_leaf, n_earlier, taken);
    let mut plants: Vec<EntryPlant> = earlier
        .iter()
        .enumerate()
        .filter_map(|(i, &leaf)| {
            plant_entry(config, seed, probe_idx, label, (i + 1) as u32, leaf, taken)
        })
        .collect();
    let nth = plants.len() as u32 + 1;
    plants.push(
        plant_entry(config, seed, probe_idx, label, nth, newest_leaf, taken)
            .expect("the target leaf was checked free"),
    );
    ProbePlan { id, bucket, plants, since: 0 }
}

/// The monitor's plan: the owner's confirmed entry sits just before the
/// window, at a leaf `< since` inside the bucket holding `since - 1`, so a
/// window starting mid-bucket has the identity's label present below it
/// in the since-bucket (the owner monitoring its own identity).
/// `since == 0` has no "before" and plants nothing — the proven form of
/// "never registered", which is also what the Figure 7 `nonmembership`
/// sweep measures.
fn plan_monitor(
    config: &VirtualForestConfig,
    seed: &[u8; 32],
    sk: &vrf::SecretKey,
    probe_idx: usize,
    bucket_leaves: u64,
    since: u64,
    taken: &mut HashSet<u64>,
) -> ProbePlan {
    let id = derive_identity(seed, probe_idx);
    if since == 0 {
        return ProbePlan { id, bucket: 0, plants: Vec::new(), since: 0 };
    }
    let bucket = bucket_of(since - 1, bucket_leaves);
    let (label, _) = sk.label(&bucket_alpha(&id, bucket));
    let lo = bucket * bucket_leaves;
    let plants: Vec<EntryPlant> = pick_distinct_leaves(config, seed, probe_idx, lo, since, 1, taken)
        .iter()
        .filter_map(|&leaf| plant_entry(config, seed, probe_idx, label, 1, leaf, taken))
        .collect();
    ProbePlan { id, bucket, plants, since }
}

/// The bench's running filter over the OPEN bucket — the mirror of the
/// server's, built from the same leaves.
///
/// The server maintains its copy incrementally across commits; here there
/// are no commits, so it comes from the definition: the OR of the filters of
/// the leaves at `[head & !(L-1), head)`, which is exactly what
/// `compute_bloom_dense_par_no_indices` produces for that leaf range. Same
/// bits either way, which is what keeps the emitted token byte-identical to
/// the real prover's.
struct RunningView {
    /// `None` when the head sits on a bucket boundary: the open bucket is
    /// empty, no token may be emitted, and the committed root is the empty
    /// filter's.
    bloom: Option<SimpleBloom>,
    /// The filter's deep chunk-tree cache, built once with the view. The
    /// token is one zero proof against a dense `2^m`-bit filter on EVERY
    /// probe of every type, and without the cache that is the uncached
    /// prover's `O(2^m / lam)` hashes — ~270 ms at m = 30, which sat in
    /// `jit_ms` (the token is emitted outside `ranged_recurse`) as ~685 ms
    /// per probe on the first grid cell. `None` for an empty or saturated
    /// filter, neither of which emits a proof.
    deep: Option<Vec<[u8; 32]>>,
    root: [u8; 32],
    open_start: u64,
}

/// One [`RunningView`] per forest, shared by every probe.
///
/// `RunningView::new` hashes the whole open bucket — at the Feb-2026 rate
/// up to `bucket_leaves − 1` leaves of 10,500 entries, so ~3·10^8 entries —
/// and merkleizes `2^m` bits. It depends only on the forest config and the
/// batch's planted labels, never on the probe, so building it inside each
/// walk (three proof types × probes × sweeps, warmup included) was the
/// dominant cost of a cell. It is built here instead, at most once per
/// distinct forest, and threaded through [`WalkCtx`].
///
/// Two slots, because two forests are in play: the one whose planted labels
/// all land in CLOSED buckets (its open bucket is the unswapped one, shared
/// by every such batch and every proof type) and the batch currently
/// planting INTO the open bucket. The swapped slot keeps the batch's
/// `Arc<SwapMap>` beside the view, so the pointer it is keyed on cannot be
/// freed and reused by a later map.
///
/// Locks are never held across a build — a racing caller duplicates the work
/// instead, exactly as `BatchCache` does and for the same reason (a rayon
/// worker blocked on a lock the computing thread's nested `par_iter` needs).
struct RunningStore {
    /// `(n_leaves, m, k, lam, bucket_leaves)` — fixed at construction; a
    /// config that disagrees is a wiring bug, not a cache miss.
    shape: (u64, u32, u32, u32, u64),
    base: Mutex<Option<Arc<RunningView>>>,
    swapped: Mutex<Option<(Arc<SwapMap>, Arc<RunningView>)>>,
    /// Views THIS store built. The process-wide `RUNNING_VIEWS_BUILT` is the
    /// run's diagnostic; this one is per store, so a test can assert on it
    /// without another test's forest counting against it.
    builds: AtomicU64,
}

impl RunningStore {
    fn shape_of(config: &VirtualForestConfig) -> (u64, u32, u32, u32, u64) {
        (config.n_leaves, config.m, config.k, config.lam, config.bucket_leaves)
    }

    fn new(config: &VirtualForestConfig) -> Self {
        RunningStore {
            shape: Self::shape_of(config),
            base: Mutex::new(None),
            swapped: Mutex::new(None),
            builds: AtomicU64::new(0),
        }
    }

    /// How many open-bucket filters this store has had to compute. The run's
    /// own reporting uses the process-wide counter; this exists so a test can
    /// assert on one store while others run beside it.
    #[allow(dead_code)]
    fn builds(&self) -> u64 {
        self.builds.load(Ordering::Relaxed)
    }

    fn build(&self, config: &VirtualForestConfig) -> Arc<RunningView> {
        self.builds.fetch_add(1, Ordering::Relaxed);
        Arc::new(RunningView::new(config))
    }

    /// The slot a forest keys to: a planted label outside the open bucket
    /// cannot change its bits, so that forest shares the unswapped view;
    /// one inside it gets its own.
    fn slot_key(&self, config: &VirtualForestConfig) -> Option<Arc<SwapMap>> {
        assert_eq!(
            Self::shape_of(config), self.shape,
            "running-filter store built for a different forest",
        );
        let open_start = config.n_leaves & !(config.bucket_leaves - 1);
        let open_len = config.n_leaves - open_start;
        match &config.swaps {
            Some(s) if open_len > 0 && config.subtree_has_swap(open_start, open_len) => {
                Some(Arc::clone(s))
            }
            _ => None,
        }
    }

    fn lookup(&self, key: &Option<Arc<SwapMap>>) -> Option<Arc<RunningView>> {
        match key {
            None => self.base.lock().unwrap().as_ref().map(Arc::clone),
            Some(swaps) => self.swapped.lock().unwrap().as_ref().and_then(|(k, v)| {
                Arc::ptr_eq(k, swaps).then(|| Arc::clone(v))
            }),
        }
    }

    fn publish(&self, key: Option<Arc<SwapMap>>, v: Arc<RunningView>) {
        match key {
            None => *self.base.lock().unwrap() = Some(v),
            Some(swaps) => *self.swapped.lock().unwrap() = Some((swaps, v)),
        }
    }

    fn view(&self, config: &VirtualForestConfig) -> Arc<RunningView> {
        let key = self.slot_key(config);
        if let Some(v) = self.lookup(&key) {
            return v;
        }
        let v = self.build(config);
        self.publish(key, Arc::clone(&v));
        v
    }

    /// Install the view `build` makes for `config`'s open bucket, unless the
    /// store already holds one for it. True when it built. This is how a
    /// sweep that plants into the open bucket hands over the view it made
    /// from its leaf lists, instead of the walk re-hashing the bucket.
    fn prime<F: FnOnce() -> RunningView>(&self, config: &VirtualForestConfig, build: F) -> bool {
        let key = self.slot_key(config);
        if self.lookup(&key).is_some() {
            return false;
        }
        self.builds.fetch_add(1, Ordering::Relaxed);
        self.publish(key, Arc::new(build()));
        true
    }
}

impl RunningView {
    fn new(config: &VirtualForestConfig) -> Self {
        let head = config.n_leaves;
        let open_start = head & !(config.bucket_leaves - 1);
        if head <= open_start {
            RUNNING_VIEWS_BUILT.fetch_add(1, Ordering::Relaxed);
            return RunningView {
                bloom: None,
                deep: None,
                root: SimpleBloom::merkleize_sparse(&[], config.m, config.k, config.lam),
                open_start,
            };
        }
        let bloom = compute_bloom_dense_par_no_indices(config, open_start, head - open_start);
        Self::finish(config, bloom, open_start)
    }

    /// The view from a bucket's per-leaf lists: the same OR over the same
    /// leaves, no entry hashed. The lists must cover the open bucket.
    fn from_lists(config: &VirtualForestConfig, lists: &LeafLists) -> Self {
        let head = config.n_leaves;
        let open_start = head & !(config.bucket_leaves - 1);
        if head <= open_start {
            return Self::new(config);
        }
        let bloom = lists.dense_or(open_start, head - open_start, config.m, config.k, config.lam);
        Self::finish(config, bloom, open_start)
    }

    /// Root and deep cache of a built open-bucket filter. Parallel builders:
    /// a view is a cache fill, made once per forest, and the token's zero
    /// proof only ever reads it.
    fn finish(config: &VirtualForestConfig, bloom: SimpleBloom, open_start: u64) -> Self {
        RUNNING_VIEWS_BUILT.fetch_add(1, Ordering::Relaxed);
        let root = bloom.merkleize_par();
        // The cache's slot 0 is the zero-mode root, which equals `merkleize`
        // for every filter but a saturated one — and a saturated running
        // filter never emits a token, so it needs no cache.
        let deep = (root != saturated_bloom_root(config.m, config.lam)).then(|| {
            let dc = bloom.compute_chunk_tree_cache_par(LEAF_SKIP_LEVELS);
            debug_assert_eq!(dc[0], root, "deep cache root disagrees with merkleize");
            dc
        });
        RunningView { bloom: Some(bloom), deep, root, open_start }
    }

    /// Emit the `TAG_RUN` token if the running filter discharges anything,
    /// returning the still-live labels and whether a token was written.
    ///
    /// Token for token the same decision `prover::emit_running_token` makes:
    /// only for labels whose range meets the open bucket, only when at least
    /// one resolves, never against a saturated filter.
    fn emit_token(
        &self,
        config: &VirtualForestConfig,
        w: &mut ScriptWriter,
        ranges: &[LabelRange],
        live: &[usize],
        emit: bool,
    ) -> (Vec<usize>, bool) {
        let keep = || (live.to_vec(), false);
        let Some(bloom) = &self.bloom else { return keep() };
        if self.root == saturated_bloom_root(config.m, config.lam) {
            return keep();
        }
        let open_len = config.n_leaves - self.open_start;
        let active: Vec<usize> = live
            .iter()
            .copied()
            .filter(|&i| ranges[i].meets(self.open_start, open_len))
            .collect();
        if active.is_empty() {
            return keep();
        }
        let mut proofs: Vec<(usize, BloomChunkProof)> = Vec::new();
        for &i in &active {
            // Byte-identical either way (`deep_cache_chunk_proofs_byte_identical_to_shallow`);
            // the cache only changes what it costs.
            let zp = match &self.deep {
                Some(deep) => bloom.check_and_prove_zero_deep_cached(&ranges[i].key, deep, LEAF_SKIP_LEVELS),
                None => bloom.check_and_prove_zero(&ranges[i].key),
            };
            if let Some(zp) = zp {
                proofs.push((i, zp));
            }
        }
        if proofs.is_empty() {
            return keep();
        }
        if emit {
            w.emit_tag(TAG_RUN);
            let mask: Vec<bool> =
                active.iter().map(|i| proofs.iter().any(|(j, _)| j == i)).collect();
            w.emit_mask(&mask);
            for (_, zp) in &proofs {
                w.emit_zero_proof(zp);
            }
        }
        let resolved: Vec<usize> = proofs.into_iter().map(|(i, _)| i).collect();
        (live.iter().copied().filter(|i| !resolved.contains(i)).collect(), true)
    }

    /// Does anything still live reach the open bucket? When not — and a token
    /// was emitted — the open bucket's trees need no sub-script at all.
    fn all_discharged(
        &self,
        config: &VirtualForestConfig,
        ranges: &[LabelRange],
        live: &[usize],
    ) -> bool {
        let open_len = config.n_leaves - self.open_start;
        !live.iter().any(|&i| ranges[i].meets(self.open_start, open_len))
    }
}

/// The ranged walk over every root in MMR order: one root token per tree,
/// every label live at every root, and each pin's membership levels
/// collected as the walk hashes its path.
fn bucketed_absence_walk(
    ctx: &WalkCtx,
    ranges: &[LabelRange],
    pins: &[Pin],
    mut diag: Option<&mut LatestDiag>,
    warmup: bool,
) -> (Vec<u8>, Vec<[u8; 32]>, f64, Vec<Vec<MembershipLevel>>, [u8; 32]) {
    let tree_sizes = ctx.config.tree_sizes();
    let mut live: Vec<usize> = (0..ranges.len()).collect();
    let mut pin_levels: Vec<Vec<MembershipLevel>> = vec![Vec::new(); pins.len()];
    let mut script: Vec<u8> = Vec::new();
    let mut roots: Vec<[u8; 32]> = Vec::with_capacity(tree_sizes.len());
    let mut prove_ms = 0.0f64;
    let mut tb = 0u64;
    let mut next = 0usize;
    // The running filter over the open bucket, and the token that discharges
    // the labels reaching it — the whole point of the scheme for a monitor,
    // which otherwise pays one opening per small tree.
    let running = ctx.running_view();
    let mut seen_open = false;
    let mut discharged = false;
    for (idx, &sz) in tree_sizes.iter().enumerate() {
        let first = next;
        while next < pins.len() && pins[next].leaf < tb + sz {
            next += 1;
        }
        let mut w = ScriptWriter::new();
        let in_open = sz < ctx.config.bucket_leaves;
        if in_open && !seen_open {
            seen_open = true;
            let (reduced, emitted) =
                running.emit_token(ctx.config, &mut w, ranges, &live, !warmup);
            live = reduced;
            discharged = emitted && running.all_discharged(ctx.config, ranges, &live);
        }
        // A discharged open bucket needs no sub-script: its roots come from
        // the head's own tree list. The walk still runs, with `emit` off, so
        // the root it returns is the one the verifier will compare against.
        let (root, ms) = ranged_recurse(
            ctx,
            tb,
            idx,
            tb,
            sz,
            ranges,
            &live,
            &pins[first..next],
            &mut pin_levels[first..next],
            diag.as_deref_mut(),
            &mut w,
            !(in_open && discharged),
            warmup,
        );
        script.extend_from_slice(&w.into_bytes());
        roots.push(root);
        prove_ms += ms;
        tb += sz;
    }
    (script, roots, prove_ms, pin_levels, running.root)
}

/// The VRF proofs and label ranges of an absence set, in canonical order
/// — the bench's twin of `prover::absent_labels`. `known` is a lookup's own
/// `(bucket, label)`, whose proof the membership already carries: entries
/// of that bucket reuse it and get no proof of their own.
fn absent_labels(
    sk: &vrf::SecretKey,
    id: &[u8; 16],
    set: &[AbsentLabel],
    known: Option<(u64, [u8; 16])>,
) -> (Vec<vrf::Proof>, Vec<LabelRange>) {
    let mut proofs = Vec::with_capacity(set.len());
    let mut ranges = Vec::with_capacity(set.len());
    for a in set {
        let label = match known {
            Some((w, label)) if w == a.bucket => label,
            _ => {
                let (label, pi) = sk.label(&bucket_alpha(id, a.bucket));
                proofs.push(pi);
                label
            }
        };
        ranges.push(LabelRange::new(&label, a.lo, a.hi));
    }
    (proofs, ranges)
}

/// The leaf-local half of a membership proof: the entry's trie proof, the
/// leaf's one Bloom opening, its value and entry count.
fn leaf_membership_parts(
    config: &VirtualForestConfig,
    cache: Option<&BloomCache>,
    leaf: u64,
    key: &[u8],
) -> (merkle_bloom::trie::TrieProof, [u8; 32], BloomMultiProof, Vec<u8>, u32) {
    let trie = leaf_trie(config, cache, leaf);
    let rank = trie
        .index_of_label(key)
        .expect("the planted entry is in its own leaf's trie");
    let indices = leaf_bloom_indices(config, leaf);
    let leaf_bloom_root =
        SimpleBloom::merkleize_sparse(&indices, config.m, config.k, config.lam);
    let leaf_bloom_proof =
        sparse_leaf_multi_proof(&indices, key, config.m, config.k, config.lam);
    (
        trie.prove_membership(rank),
        leaf_bloom_root,
        leaf_bloom_proof,
        trie.value(rank).to_vec(),
        config.leaf_n_entries(leaf) as u32,
    )
}

/// A bucketed lookup: membership of the identity's newest entry at `p`
/// under `lab(id, w)`, plus one ranged multi-label walk proving that label
/// absent over the rest of bucket `w` after `p` and each later bucket's
/// label absent over that bucket.
#[allow(clippy::too_many_arguments)]
fn jit_bucketed_lookup(
    config: &VirtualForestConfig,
    plan: &ProbePlan,
    sk: &vrf::SecretKey,
    bucket_leaves: u64,
    cache: Option<&BloomCache>,
    batch_cache: Option<&BatchCache>,
    cross_cache: Option<&BatchCache>,
    running: Option<&RunningStore>,
    want_diag: bool,
    // `exact`: hash off-path subtrees for real (see `WalkCtx::exact`).
    // The bench passes false; the differential test passes true.
    exact: bool,
    defer_verify: bool,
) -> (ProofResult, Option<VerifyContext>, Option<LatestDiag>) {
    // The bucket grid and the filter bucket height are one number: it
    // names the absence labels AND decides which nodes carry a filter, so
    // a caller that passes a different value would shape the proof one way
    // and have it verified another.
    assert_eq!(
        bucket_leaves, config.bucket_leaves,
        "bucketed label grid disagrees with the forest's bucket height"
    );
    let jit_start = Instant::now();
    let head = config.n_leaves;
    let newest = plan.newest();
    let w = bucket_of(newest.leaf, bucket_leaves);
    assert_eq!(w, plan.bucket, "the plan's bucket is its newest plant's");
    let mut diag_opt: Option<LatestDiag> =
        if want_diag { Some(LatestDiag::default()) } else { None };

    // ECVRF, on this thread and sequential: proving is single-threaded by
    // design, and the handful of proves per request is the point of the
    // measurement.
    let vrf_start = Instant::now();
    let (label, pi) = sk.label(&bucket_alpha(&plan.id, w));
    assert_eq!(label, newest.label, "planted label is not the VRF of its bucket");
    let set = lookup_absence_set(newest.leaf, head, bucket_leaves);
    let (absence_vrf, ranges) = absent_labels(sk, &plan.id, &set, Some((w, label)));
    let vrf_prove_ms = vrf_start.elapsed().as_secs_f64() * 1000.0;
    let vrf_count = 1 + absence_vrf.len() as u32;
    if let Some(d) = diag_opt.as_mut() {
        d.vrf_proves = u64::from(vrf_count);
    }

    // Only the newest entry is pinned: earlier same-label entries (the test
    // plants some) lie below `p`, outside every range, and are covers.
    let ctx =
        WalkCtx { exact, ..WalkCtx::new(config, cache, batch_cache, cross_cache, running) };
    let pins = [Pin { leaf: newest.leaf, key: &newest.label[..] }];
    let (absence_script, tree_root_hashes, walk_ms, mut pin_levels, running_root) =
        bucketed_absence_walk(&ctx, &ranges, &pins, diag_opt.as_mut(), false);

    let tree_sizes = config.tree_sizes();
    let (tree_idx, _, _, _) = config.locate_leaf(newest.leaf);
    let (trie_proof, leaf_bloom_root, leaf_bloom_proof, value, n_entries) =
        leaf_membership_parts(config, cache, newest.leaf, &newest.label);
    let membership = MembershipProof {
        key: newest.label.to_vec(),
        value,
        tree_index: tree_idx as u16,
        n_entries,
        trie_proof,
        leaf_bloom_root,
        leaf_bloom_proof,
        path: std::mem::take(&mut pin_levels[0]),
    };
    let answer = (membership.value.clone(), newest.leaf);

    let proof = BucketedLookupProof { vrf: pi, membership, absence_vrf, absence_script };
    let proof_bytes = proof.serialize().len();
    let prove_ms = walk_ms + vrf_prove_ms;
    let jit_ms = jit_start.elapsed().as_secs_f64() * 1000.0 - prove_ms;
    let total_leaves: u64 = tree_sizes.iter().sum();
    let result = ProofResult {
        prove_ms,
        verify_ms: 0.0,
        proof_bytes,
        jit_ms,
        bucket_leaves,
        vrf_count,
        absence_labels: set.len(),
        vrf_prove_ms,
        vrf_verify_ms: 0.0,
    };
    let ctx = VerifyContext::BucketedLookup {
        running_root,
        proof,
        id: plan.id,
        pk: sk.public_key(),
        bucket_leaves,
        answer,
        roots: tree_root_hashes,
        total_leaves,
        m: config.m,
        k: config.k,
        lam: config.lam,
    };
    if defer_verify {
        (result, Some(ctx), diag_opt)
    } else {
        let (verify_ms, vrf_verify_ms) = ctx.verify();
        (ProofResult { verify_ms, vrf_verify_ms, ..result }, None, diag_opt)
    }
}

/// A bucketed monitor: absence, over the leaves `[since, head)`, of the
/// since-bucket's label from `since` on and of every later bucket's label
/// over its bucket. The sweep variable is the window — how many leaves the
/// monitor covers — not the client's position.
#[allow(clippy::too_many_arguments)]
fn jit_bucketed_monitor(
    config: &VirtualForestConfig,
    plan: &ProbePlan,
    sk: &vrf::SecretKey,
    bucket_leaves: u64,
    cache: Option<&BloomCache>,
    batch_cache: Option<&BatchCache>,
    cross_cache: Option<&BatchCache>,
    running: Option<&RunningStore>,
    want_diag: bool,
    // `exact`: see `jit_bucketed_lookup`.
    exact: bool,
    defer_verify: bool,
) -> (ProofResult, Option<VerifyContext>, Option<LatestDiag>) {
    // The bucket grid and the filter bucket height are one number: it
    // names the absence labels AND decides which nodes carry a filter, so
    // a caller that passes a different value would shape the proof one way
    // and have it verified another.
    assert_eq!(
        bucket_leaves, config.bucket_leaves,
        "bucketed label grid disagrees with the forest's bucket height"
    );
    let jit_start = Instant::now();
    let head = config.n_leaves;
    let mut diag_opt: Option<LatestDiag> =
        if want_diag { Some(LatestDiag::default()) } else { None };

    let vrf_start = Instant::now();
    let set = monitor_absence_set(plan.since, head, bucket_leaves);
    let (absence_vrf, ranges) = absent_labels(sk, &plan.id, &set, None);
    let vrf_prove_ms = vrf_start.elapsed().as_secs_f64() * 1000.0;
    if let Some(d) = diag_opt.as_mut() {
        d.vrf_proves = set.len() as u64;
    }

    let ctx =
        WalkCtx { exact, ..WalkCtx::new(config, cache, batch_cache, cross_cache, running) };
    let (absence_script, tree_root_hashes, walk_ms, _, running_root) =
        bucketed_absence_walk(&ctx, &ranges, &[], diag_opt.as_mut(), false);

    let proof = BucketedAbsenceProof { absence_vrf, absence_script };
    let proof_bytes = proof.serialize().len();
    let prove_ms = walk_ms + vrf_prove_ms;
    let jit_ms = jit_start.elapsed().as_secs_f64() * 1000.0 - prove_ms;
    let total_leaves: u64 = config.tree_sizes().iter().sum();
    let result = ProofResult {
        prove_ms,
        verify_ms: 0.0,
        proof_bytes,
        jit_ms,
        bucket_leaves,
        vrf_count: set.len() as u32,
        absence_labels: set.len(),
        vrf_prove_ms,
        vrf_verify_ms: 0.0,
    };
    let ctx = VerifyContext::BucketedMonitor {
        running_root,
        proof,
        id: plan.id,
        pk: sk.public_key(),
        bucket_leaves,
        since: plan.since,
        roots: tree_root_hashes,
        total_leaves,
        m: config.m,
        k: config.k,
        lam: config.lam,
    };
    if defer_verify {
        (result, Some(ctx), diag_opt)
    } else {
        let (verify_ms, vrf_verify_ms) = ctx.verify();
        (ProofResult { verify_ms, vrf_verify_ms, ..result }, None, diag_opt)
    }
}

/// The skip-everything pass that warms `BatchCache` / `cross_cache`
/// before the parallel probe pass, for the bucketed types. Sequential by
/// the same rule as [`jit_latest_proof_warmup`]: it runs on the main
/// thread, so the heavy bloom computes inside it still parallelize.
#[allow(clippy::too_many_arguments)]
fn jit_bucketed_warmup(
    config: &VirtualForestConfig,
    plan: &ProbePlan,
    sk: &vrf::SecretKey,
    bucket_leaves: u64,
    lookup: bool,
    cache: Option<&BloomCache>,
    batch_cache: Option<&BatchCache>,
    cross_cache: Option<&BatchCache>,
    running: Option<&RunningStore>,
    mut diag: Option<&mut LatestDiag>,
) {
    let head = config.n_leaves;
    let (set, known, pins) = if lookup {
        let newest = plan.newest();
        (
            lookup_absence_set(newest.leaf, head, bucket_leaves),
            Some((plan.bucket, newest.label)),
            vec![Pin { leaf: newest.leaf, key: &newest.label[..] }],
        )
    } else {
        (monitor_absence_set(plan.since, head, bucket_leaves), None, Vec::new())
    };
    let (_, ranges) = absent_labels(sk, &plan.id, &set, known);
    let ctx = WalkCtx::new(config, cache, batch_cache, cross_cache, running);
    let rv_start = Instant::now();
    let _ = ctx.running_view();
    if let Some(d) = diag.as_deref_mut() {
        d.running_view_s += rv_start.elapsed().as_secs_f64();
    }
    let _ = bucketed_absence_walk(&ctx, &ranges, &pins, diag, true);
}

// ============================================================================
// Sweep precompute: the target bucket's nodes from its lists, before the warmup
// ============================================================================
//
// The warmup walks each probe and computes, one at a time, every node its
// path opens that no cache holds — and in a sweep's target bucket that is
// every ancestor of every pinned leaf, hashed from its own entries. This
// pass runs before it: it names those nodes up front, builds them from the
// bucket's per-leaf lists ([`LeafLists`]) bottom-up — linear merges at the
// sparse levels, dense ORs above, deep caches in parallel across nodes —
// and publishes them into the batch cache. The warmup then finds them. The
// bytes are what the warmup would have computed (`precompute_matches_the_
// walk_node_for_node`); only who computes them, and how many at once, moved.

/// Which siblings of a pinned leaf's path the walk opens, besides the
/// ancestors themselves.
#[derive(Clone, Copy, PartialEq, Debug)]
enum SiblingRule {
    /// Labels discharged at the bucket root (or at a false-positive level
    /// under it, which the dense levels cover): the descent to a pinned
    /// leaf is covers all the way down and opens no sibling. A monitor pins
    /// nothing, so for it this only names "no pins, no siblings".
    None,
    /// `latest` and `latest_bucketed`: the label is PRESENT in its own
    /// bucket, so the walk descends with it live and opens the sibling to
    /// the RIGHT of each ancestor (the range `[entry + 1, …)` meets it); a
    /// left sibling is a positional cover.
    Right,
}

/// What `precompute_sweep` did, for the per-sweep line.
#[derive(Default)]
struct PrecomputeStats {
    lists_built: usize,
    lists_hit: usize,
    lists_s: f64,
    sparse_s: f64,
    dense_s: f64,
    nodes: usize,
    dense_nodes: usize,
    bytes: u64,
    refused: usize,
    running_views: usize,
    running_view_s: f64,
}

/// The perfect subtrees of the MMR that tile leaves `[lo, hi)` at or below
/// bucket height: one block for a closed bucket (an aligned `bucket_leaves`
/// subtree of one tree), one per tree for the open bucket (every tree there
/// is smaller than a bucket).
fn bucket_blocks(config: &VirtualForestConfig, lo: u64, hi: u64) -> Vec<(usize, u64, u64)> {
    let mut out = Vec::new();
    let mut at = lo;
    while at < hi {
        let (tree_idx, tree_base, tree_size, _) = config.locate_leaf(at);
        let mut size = config.bucket_leaves.min(tree_size);
        while size > 1
            && ((at - tree_base) % size != 0
                || at + size > hi
                || at + size > tree_base + tree_size)
        {
            size /= 2;
        }
        out.push((tree_idx, at, size));
        at += size;
    }
    out
}

/// A dense filter with every bit set is kept as the marker, not the array.
fn collapse_saturated(data: CachedBloomData) -> CachedBloomData {
    match data {
        CachedBloomData::Dense(b) if b.is_saturated() => CachedBloomData::Saturated,
        other => other,
    }
}

/// Build the nodes a sweep will open in the bucket(s) it plants into or
/// pins, from the buckets' per-leaf lists, and publish them into `batch`.
///
/// `sweep_config` carries the sweep's swap map; `base_config` is the same
/// forest without it, which is what the list store is keyed on.
/// `pin_leaves` are the leaves whose membership paths the walk hashes
/// (the planted entry of a lookup, the entry leaf of a `latest` probe;
/// none for a monitor, whose walk descends nowhere unless a filter lies).
#[allow(clippy::too_many_arguments)]
fn precompute_sweep(
    sweep_config: &VirtualForestConfig,
    base_config: &VirtualForestConfig,
    cache: &BloomCache,
    batch: &BatchCache,
    running: &RunningStore,
    store: &LeafListStore,
    pin_leaves: &[u64],
    siblings: SiblingRule,
) -> PrecomputeStats {
    let mut stats = PrecomputeStats::default();
    let l = sweep_config.bucket_leaves;
    let head = sweep_config.n_leaves;
    let open_start = head & !(l - 1);

    let mut buckets: Vec<u64> = pin_leaves.iter().map(|&p| p / l).collect();
    if let Some(sw) = &sweep_config.swaps {
        buckets.extend(sw.keys().map(|&e| sweep_config.leaf_of_entry(e) / l));
    }
    buckets.sort_unstable();
    buckets.dedup();

    for b in buckets {
        let lo = b * l;
        let hi = (lo + l).min(head);
        let t = Instant::now();
        let (base_lists, built) = store.get_or_build(base_config, lo, hi);
        let lists = Arc::new(base_lists.with_swaps(sweep_config));
        stats.lists_s += t.elapsed().as_secs_f64();
        if built { stats.lists_built += 1 } else { stats.lists_hit += 1 }
        batch.add_leaf_lists(Arc::clone(&lists));

        let pins_here: Vec<u64> =
            pin_leaves.iter().copied().filter(|&p| p >= lo && p < hi).collect();
        for (tree_idx, bb, bs) in bucket_blocks(sweep_config, lo, hi) {
            let pins_in_block: Vec<u64> =
                pins_here.iter().copied().filter(|&p| p >= bb && p < bb + bs).collect();
            precompute_block(
                sweep_config, &lists, cache, batch, tree_idx, bb, bs, &pins_in_block, siblings,
                &mut stats,
            );
        }

        // A sweep planting into the open bucket needs its own running view;
        // the lists are the open bucket, so the view is one dense OR away.
        if lo >= open_start && sweep_config.subtree_has_swap(lo, hi - lo) {
            let t = Instant::now();
            if running.prime(sweep_config, || RunningView::from_lists(sweep_config, &lists)) {
                stats.running_views += 1;
            }
            stats.running_view_s += t.elapsed().as_secs_f64();
        }
    }
    stats
}

/// One perfect subtree of the target bucket: name the nodes the walk will
/// open, build them level by level from the lists, publish.
#[allow(clippy::too_many_arguments)]
fn precompute_block(
    config: &VirtualForestConfig,
    lists: &LeafLists,
    cache: &BloomCache,
    batch: &BatchCache,
    tree_idx: usize,
    block_base: u64,
    block_size: u64,
    pins: &[u64],
    siblings: SiblingRule,
    stats: &mut PrecomputeStats,
) {
    let h = block_size.trailing_zeros();
    if h == 0 {
        return; // a one-leaf block has no node to build
    }
    let (m, k, lam) = (config.m, config.k, config.lam);
    let level_size = |l: u32| 1u64 << l;
    // Dense or sparse is decided per level by its first node — the only
    // ragged node in the forest is the last leaf's, and ragged only shrinks.
    let level_dense = |l: u32| -> bool {
        let size = level_size(l);
        let (lo, hi) = config.entry_range(block_base, size);
        dense_by_entries(m, k, hi - lo, size >= config.bucket_leaves)
    };
    // The levels the hierarchy holds under a closed bucket's root: a
    // false-positive descent from this (recomputed) root lands there.
    let fp_floor = h.saturating_sub(cache.levels_below_bucket);

    // needed[l]: (node index within the block, wants its deep cache) at
    // level l, sorted by index. An ancestor is fetched for its root alone;
    // a sibling is opened for a zero proof. See `finish_cache_entry_with`.
    let mut needed: Vec<Vec<(u64, bool)>> = vec![Vec::new(); h as usize + 1];
    for &p in pins {
        let rel = p - block_base;
        for l in 1..=h {
            let j = rel >> l;
            needed[l as usize].push((j, false));
            if l < h && siblings == SiblingRule::Right && j % 2 == 0 {
                needed[l as usize].push((j + 1, true));
            }
        }
    }
    for l in 1..=h {
        let v = &mut needed[l as usize];
        if level_dense(l) || l >= fp_floor {
            // Every node, cache and all: the dense levels are few, and the
            // root's FP descents can land on any of them.
            *v = (0..(block_size >> l)).map(|j| (j, true)).collect();
        } else {
            // A node that is both ancestor and sibling wants the cache.
            v.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
            v.dedup_by_key(|e| e.0);
        }
    }
    let top_sparse: Option<u32> = (1..=h).rev().find(|&l| !level_dense(l));
    let first_dense: u32 = top_sparse.map_or(1, |t| t + 1);

    // Roots and deep caches in parallel across the level's nodes (and
    // inside each).
    let finish_many = |items: Vec<(u64, CachedBloomData, bool)>| -> Vec<(u64, Arc<CacheEntry>)> {
        items
            .into_par_iter()
            .map(|(j, data, want_deep)| {
                let (root, deep) = finish_cache_entry_with(&data, m, lam, want_deep);
                (j, Arc::new((data, root, deep)))
            })
            .collect()
    };
    let publish = |l: u32, entries: &[(u64, Arc<CacheEntry>)], stats: &mut PrecomputeStats| {
        let size = level_size(l);
        for (j, entry) in entries {
            stats.nodes += 1;
            stats.bytes += BatchCache::entry_bytes(entry, m);
            if !batch.insert((tree_idx, block_base + j * size, size), Arc::clone(entry)) {
                stats.refused += 1;
            }
        }
    };

    // Sparse levels. Either chain every node of every level up from the
    // leaves (a linear merge per node, the whole bucket's indices once per
    // level) or build just the needed nodes straight from the leaf lists
    // (a sort each). A sort is ~4x a merge per index, so the chain wins once
    // the needed nodes cover more than a quarter of the levels' leaves —
    // ~45 pinned paths do, one does not.
    let t0 = Instant::now();
    let sparse_needed_leaves: u64 =
        (1..first_dense).map(|l| needed[l as usize].len() as u64 * level_size(l)).sum();
    // `VB_SPARSE_CHAIN=0|1` forces the choice, for measuring the two on a
    // given box; unset, the rule above decides.
    let chain = match std::env::var("VB_SPARSE_CHAIN").ok().as_deref() {
        Some("0") => false,
        Some("1") => top_sparse.is_some(),
        _ => top_sparse.is_some_and(|t| 4 * sparse_needed_leaves > t as u64 * block_size),
    };
    let mut prev: Vec<Arc<Vec<u32>>> = lists.leaves(block_base, block_size).to_vec();
    if let Some(top) = top_sparse {
        if chain {
            for l in 1..=top {
                let cur: Vec<Arc<Vec<u32>>> = (0..prev.len() / 2)
                    .into_par_iter()
                    .map(|j| {
                        let mut v = combine_or_sparse(&prev[2 * j], &prev[2 * j + 1]);
                        v.shrink_to_fit();
                        Arc::new(v)
                    })
                    .collect();
                let items: Vec<(u64, CachedBloomData, bool)> = needed[l as usize]
                    .iter()
                    .map(|&(j, deep)| {
                        (j, CachedBloomData::Sparse(cur[j as usize].as_ref().clone()), deep)
                    })
                    .collect();
                let done = finish_many(items);
                publish(l, &done, stats);
                prev = cur;
            }
        } else {
            for l in 1..=top {
                let size = level_size(l);
                let items: Vec<(u64, CachedBloomData, bool)> = needed[l as usize]
                    .par_iter()
                    .map(|&(j, deep)| {
                        (j, lists.node_bloom(config, block_base + j * size, size, false), deep)
                    })
                    .collect();
                let done = finish_many(items);
                publish(l, &done, stats);
            }
        }
    }
    stats.sparse_s += t0.elapsed().as_secs_f64();

    // Dense levels: the first from the lists (the chained top level's, when
    // there is one, else the leaves'), each level above by OR of its two
    // children's arrays.
    let t1 = Instant::now();
    let mut prev_dense: Vec<Arc<CacheEntry>> = Vec::new();
    for l in first_dense..=h {
        let size = level_size(l);
        let n_nodes = (block_size >> l) as usize;
        let items: Vec<(u64, CachedBloomData, bool)> = if l == first_dense {
            (0..n_nodes as u64)
                .into_par_iter()
                .map(|j| {
                    let data = if chain && top_sparse.is_some() {
                        let mut bloom = SimpleBloom::new(m, k, lam);
                        or_indices_into(&mut bloom.bits, &prev[2 * j as usize]);
                        or_indices_into(&mut bloom.bits, &prev[2 * j as usize + 1]);
                        CachedBloomData::Dense(bloom)
                    } else {
                        lists.node_bloom(
                            config, block_base + j * size, size, size >= config.bucket_leaves,
                        )
                    };
                    (j, collapse_saturated(data), true)
                })
                .collect()
        } else {
            (0..n_nodes as u64)
                .into_par_iter()
                .map(|j| {
                    let a = &prev_dense[2 * j as usize].0;
                    let b = &prev_dense[2 * j as usize + 1].0;
                    let data = match (a, b) {
                        (CachedBloomData::Dense(x), CachedBloomData::Dense(y)) => {
                            let mut z = x.clone();
                            z.combine_or_into(y);
                            CachedBloomData::Dense(z)
                        }
                        _ => a.clone().merge_or(b.clone(), m, k, lam),
                    };
                    (j, collapse_saturated(data), true)
                })
                .collect()
        };
        if l == first_dense {
            prev = Vec::new(); // the sparse lists are no longer needed
        }
        let done = finish_many(items);
        publish(l, &done, stats);
        stats.dense_nodes += n_nodes;
        prev_dense = done.into_iter().map(|(_, e)| e).collect();
    }
    stats.dense_s += t1.elapsed().as_secs_f64();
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
    /// Forest sizes in ENTRIES. At `max_entries_per_leaf = 1` an entry is a
    /// leaf and these are the leaf counts the suites always meant.
    sizes: Vec<SizeSpec>,
    m: ParamSpec,
    k: ParamSpec,
    lam: u32,
    probes: usize,
    update_rate: f64,
    /// Entries added per epoch (0 = a single epoch).
    entries_per_epoch: u64,
    /// Entries per FMN leaf (the forest's `max_entries_per_leaf`).
    /// 0 = unbounded: one leaf per epoch.
    max_entries_per_leaf: u64,
    parallel: bool,
    save_memory: bool,
    proof_types: Vec<String>,
    seed: u64,
    sweep_epochs: u64,
    /// Cap on the cached hierarchy's depth below the bucket roots. The
    /// in-module tests pin it at the roots so that every node below them
    /// is fetched through the caches under test.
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
    /// Bucketed types: the bucket grid, in LEAVES (the store's
    /// `--bucket-leaves`).
    bucket_leaves: u64,
    /// Seed of the bench's ECVRF secret. Defaults to `seed`.
    #[serde(default)]
    vrf_seed: Option<u64>,
    /// `monitor_bucketed` ladder, in leaves covered (`since = n_leaves −
    /// x`). Absent falls back to the `sweep_epochs` grid. Give it points
    /// both inside one bucket and across many so the "one or two labels
    /// over a short range" and "one label per bucket" regimes both show.
    #[serde(default)]
    since_leaves: Option<Vec<SizeSpec>>,
    /// Sweep types: hash each sweep's target bucket ONCE into per-leaf index
    /// lists and build the nodes the sweep will open from them before the
    /// warmup (`precompute_sweep`). `false` is the older per-node hashing,
    /// kept for A/B; the bytes are the
    /// same either way. (No field-level default: the struct-level one
    /// supplies `true`; a field-level `#[serde(default)]` would read `false`.)
    sweep_precompute: bool,
    /// Byte budget of the unswapped per-leaf lists kept across sweeps and
    /// proof types. Defaults to `LEAF_LISTS_MAX_BYTES` (48 GB).
    #[serde(default)]
    leaf_lists_max_bytes: Option<u64>,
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
            entries_per_epoch: 0,
            max_entries_per_leaf: 1,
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
            bucket_leaves: 2048,
            vrf_seed: None,
            since_leaves: None,
            sweep_precompute: true,
            leaf_lists_max_bytes: None,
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
    n_entries: u64,
    proof_type: String,
    probe_idx: usize,
    result: ProofResult,
    leaves_since: u64,
    entries_since: u64,
}

/// The types the sweep machinery drives: a ladder of points, `probes`
/// samples at each, a batch cache per point, a warmup pass before it.
fn is_sweep_type(proof_type: &str) -> bool {
    matches!(proof_type, "latest" | "latest_bucketed" | "monitor_bucketed")
}

/// The types that plant an identity's entry and prove over VRF labels.
fn is_bucketed_type(proof_type: &str) -> bool {
    matches!(proof_type, "latest_bucketed" | "monitor_bucketed")
}

/// Where a sweep point sits on the shared x-axis. `latest` and
/// `latest_bucketed` walk the epoch grid; `monitor_bucketed` walks the
/// window ladder when the suite gives one, so a suite listing all three
/// draws them over one x-axis in a single run.
struct SweepPoint {
    /// The epoch a `latest`-style probe targets.
    target_epoch: u64,
    /// The leaf bound of a monitor's window.
    since: u64,
    /// What the CSV records and the summary groups by.
    leaves_since: u64,
}

fn sweep_count_for(
    suite: &SuiteConfig,
    config: &VirtualForestConfig,
    proof_type: &str,
    ladder: Option<&[u64]>,
) -> u64 {
    if proof_type == "monitor_bucketed" {
        if let Some(l) = ladder {
            return l.len() as u64;
        }
    }
    if suite.sweep_epochs == 0 { config.n_epochs } else { suite.sweep_epochs }
}

fn sweep_point(
    config: &VirtualForestConfig,
    proof_type: &str,
    sweep_idx: usize,
    sweep_count: u64,
    ladder: Option<&[u64]>,
) -> SweepPoint {
    if proof_type == "monitor_bucketed" {
        if let Some(l) = ladder {
            let covered = l[sweep_idx.min(l.len() - 1)].min(config.n_leaves);
            return SweepPoint {
                target_epoch: 0,
                since: config.n_leaves - covered,
                leaves_since: covered,
            };
        }
    }
    // Linear spacing: sweep 0 → epoch 0 (the largest window), the last
    // sweep → the newest epoch.
    let target_epoch = if sweep_count <= 1 || config.n_epochs == 0 {
        0
    } else {
        (sweep_idx as u64 * (config.n_epochs - 1)) / (sweep_count - 1)
    };
    let leaves_per_epoch = if config.n_epochs == 0 {
        config.n_leaves
    } else {
        config.entries_per_epoch / config.entries_per_leaf
    };
    let since = ((target_epoch + 1) * leaves_per_epoch).min(config.n_leaves);
    SweepPoint { target_epoch, since, leaves_since: config.n_leaves - since }
}

/// The entry a `latest`-style probe targets inside its sweep's epoch —
/// the same draw the plain `latest` type has always made.
fn target_entry(
    config: &VirtualForestConfig,
    probe_val: u64,
    target_epoch: u64,
) -> u64 {
    if config.n_epochs == 0 {
        return probe_val % config.n_entries;
    }
    let epoch_start = target_epoch * config.entries_per_epoch;
    let epoch_end = if target_epoch == config.n_epochs - 1 {
        config.n_entries
    } else {
        (target_epoch + 1) * config.entries_per_epoch
    };
    epoch_start + (probe_val % (epoch_end - epoch_start))
}

/// Per-sweep planting: the config every bloom op in the batch uses (it
/// carries the swap map) and what each probe planted.
struct SweepState {
    config: VirtualForestConfig,
    /// `shared_labels` plant positions; empty for the bucketed types.
    positions: Vec<u64>,
    /// `(probe_idx, plan)` for the bucketed types.
    plans: Vec<(usize, ProbePlan)>,
}

impl SweepState {
    fn plan(&self, probe_idx: usize) -> &ProbePlan {
        self.plans
            .iter()
            .find(|(i, _)| *i == probe_idx)
            .map(|(_, p)| p)
            .expect("every bucketed probe in the batch has a plan")
    }
}

fn run_suite(suite: &SuiteConfig, csv_file: &mut Option<File>, diag_file: &mut Option<File>, completed: &std::collections::HashSet<String>) -> Vec<RunEntry> {
    let sizes: Vec<u64> = suite.sizes.iter().map(|s| s.to_u64()).collect();
    let m_values = suite.m.to_vec();
    let k_values = suite.k.to_vec();
    let seed: [u8; 32] = *blake3::hash(&suite.seed.to_be_bytes()).as_bytes();
    let mut all_results: Vec<RunEntry> = Vec::new();
    // The bench's ECVRF secret: every bucketed label in the run is an
    // output of it, and the verifiers check against its public key.
    let sk = vrf::SecretKey::derive(b"virtual-bench-vrf", suite.vrf_seed.unwrap_or(suite.seed));
    let since_ladder: Option<Vec<u64>> = suite
        .since_leaves
        .as_ref()
        .map(|v| v.iter().map(|s| s.to_u64()).collect());

    let header = format!(
        "{:<14} {:<16} {:>4} {:>4} {:>6} {:>8} {:>10} {:>10} {:>12} {:>12}",
        "n_leaves", "proof_type", "m", "k", "probe", "jit_ms", "prove_ms", "verify_ms", "proof_bytes", "leaves_since"
    );
    eprintln!("{}", header);
    eprintln!("{}", "-".repeat(header.len()));

    for &n_entries in &sizes {
      for &m_val in &m_values {
        for &k_val in &k_values {
        let config = VirtualForestConfig::new(
            n_entries,
            suite.max_entries_per_leaf,
            suite.entries_per_epoch,
            m_val,
            k_val,
            suite.lam,
            suite.bucket_leaves,
            seed,
            suite.update_rate,
        );
        let n_leaves = config.n_leaves;
        // The base construction has a filter in every node. Below the tree
        // size, the nodes above the bucket would carry none and the proof
        // would not be Algorithm 1's.
        if suite.proof_types.iter().any(|pt| pt == "membership_base") {
            assert!(
                config.bucket_leaves >= n_leaves,
                "membership_base needs bucket_leaves >= the tree size \
                 (got bucket_leaves {} for {} leaves)",
                config.bucket_leaves, n_leaves,
            );
        }

        // Check if ALL probes for this (n_entries, m, k) combo are already done
        let all_done = suite.proof_types.iter().all(|pt| {
            let sweep_mode = suite.proof_types.iter().all(|p| is_sweep_type(p));
            let sweep_count =
                sweep_count_for(suite, &config, pt, since_ladder.as_deref());
            let eff = if pt.starts_with("epoch_") {
                1
            } else if sweep_mode {
                sweep_count as usize * suite.probes
            } else {
                suite.probes
            };
            (0..eff).all(|pi| {
                let key = format!("{},{},{},{},{},{},{},{}",
                    n_leaves, pt, m_val, k_val, suite.lam,
                    suite.update_rate, suite.entries_per_epoch, pi);
                completed.contains(&key)
            })
        });
        if all_done {
            eprintln!("  n={} m={} k={} — all probes completed, skipping", n_leaves, m_val, k_val);
            continue;
        }

        if config.entries_per_leaf > 1 {
            eprintln!(
                "  n_entries={} → {} leaves of {} entries (cap {})",
                config.n_entries, config.n_leaves, config.entries_per_leaf,
                suite.max_entries_per_leaf,
            );
        }

        // Only build cache if non-epoch proof types are present
        let needs_cache = suite.proof_types.iter().any(|pt| !pt.starts_with("epoch_"));
        let membership_only = suite.proof_types.iter()
            .all(|pt| pt == "membership" || pt == "membership_base" || pt == "nonmembership");
        let nonmembership_only = suite.proof_types.iter()
            .all(|pt| pt == "nonmembership");
        // "All proof types are sweep types": what turns on the ladder,
        // the per-batch caches and the warmup pass.
        let latest_only = suite.proof_types.iter().all(|pt| is_sweep_type(pt));
        let cache = if needs_cache {
            let cache_start = Instant::now();
            let c = BloomCache::new(&config, 10, suite.parallel, suite.save_memory, membership_only, nonmembership_only, latest_only, suite.max_hierarchy_depth);
            let cache_ms = cache_start.elapsed().as_secs_f64() * 1000.0;
            let mode = if latest_only { " (sweep)" } else if nonmembership_only { " (nonmem-optimized)" } else if membership_only { " (hierarchy-only)" } else { "" };
            eprintln!(
                "  n={} m={} k={} cache built in {:.1}ms{} | hierarchy: {} nodes, {} levels below the bucket roots, {:.1} GB",
                n_leaves, m_val, k_val, cache_ms, mode,
                c.hierarchy_nodes, c.levels_below_bucket,
                c.hierarchy_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            Some(c)
        } else {
            eprintln!("  n={} m={} k={} (epoch-only, no cache needed)", n_leaves, m_val, k_val);
            None
        };

        // The open bucket's filter, shared by every probe, every sweep and
        // every proof type of this (size, m, k): it depends on the forest,
        // not on the probe. Built lazily on first use.
        let running_store = needs_cache.then(|| RunningStore::new(&config));
        let running_ref = running_store.as_ref();

        // The cross-sweep cache is per (size, m, k), NOT per proof type: the
        // three sweep types walk the same forest and the same non-swapped
        // subtrees, and creating it inside the type loop made each of them
        // recompute what the previous one had just built.
        //
        // Its eviction rule (`subtree_epoch >= target_epoch`) is monotone
        // within ONE type's ladder but not across types — `monitor_bucketed`
        // walks a window ladder whose `target_epoch` is always 0 — so when
        // more than one sweep type shares the cache, eviction is DISABLED and
        // the byte cap is what bounds it. (The alternative, keying eviction to
        // the minimum target epoch across types, evicts almost nothing here
        // anyway, because that minimum is the monitor's 0.)
        let n_sweep_types = suite.proof_types.iter().filter(|pt| is_sweep_type(pt)).count();
        let cross_cache: Option<BatchCache> = if latest_only {
            Some(BatchCache::with_max_bytes(
                m_val, suite.lam,
                suite.cross_cache_max_bytes.unwrap_or(CROSS_CACHE_MAX_BYTES),
            ))
        } else {
            None
        };
        let cross_cache_ref = cross_cache.as_ref();

        // The unswapped per-leaf lists of every bucket a sweep has hashed,
        // shared across sweeps and proof types like the cross cache — see
        // `LeafListStore`.
        let leaf_list_store: Option<LeafListStore> = (latest_only && suite.sweep_precompute)
            .then(|| LeafListStore::new(suite.leaf_lists_max_bytes.unwrap_or(LEAF_LISTS_MAX_BYTES)));

        for proof_type in &suite.proof_types {
            // What this proof type cost in hashing, from the process-wide
            // counters: `entries_hashed / n_entries` is how many times over
            // the run hashed the forest, and `running_views_built` should be
            // one per distinct forest, not one per probe.
            let hashed_at_start = ENTRIES_HASHED.load(Ordering::Relaxed);
            let views_at_start = RUNNING_VIEWS_BUILT.load(Ordering::Relaxed);
            // The epoch grid drives every sweep type but a monitor with
            // its own window ladder.
            let needs_epochs = (proof_type == "latest" || proof_type == "latest_bucketed")
                || (proof_type == "monitor_bucketed" && since_ladder.is_none());
            if needs_epochs && config.n_epochs < 2 {
                eprintln!("  {proof_type} proofs require n_epochs >= 2; skipping");
                continue;
            }

            // Epoch proofs are deterministic — only run 1 probe.
            // Sweep mode: sweep_count * probes total (sweep_count ladder
            // points, each with `probes` random samples).
            let sweep_count =
                sweep_count_for(suite, &config, proof_type, since_ladder.as_deref());
            let effective_probes = if proof_type.starts_with("epoch_") {
                1
            } else if latest_only {
                sweep_count as usize * suite.probes
            } else {
                suite.probes
            };

            // The per-probe draw every path below derives the same way.
            let probe_val_of = |probe_idx: usize| -> u64 {
                let probe_seed_input = format!("probe-{}-{}-{}", n_leaves, proof_type, probe_idx);
                let probe_hash = blake3::keyed_hash(&seed, probe_seed_input.as_bytes());
                u64::from_be_bytes(probe_hash.as_bytes()[..8].try_into().unwrap())
            };

            // The bucketed types always plant, so every batch gets a
            // sweep state; `shared_labels` builds one only for `latest`.
            let build_sweep_state = |batch: &[usize]| -> Option<SweepState> {
                if !is_bucketed_type(proof_type) {
                    return None;
                }
                let mut swaps: SwapMap = HashMap::new();
                let mut taken: HashSet<u64> = HashSet::new();
                let mut plans: Vec<(usize, ProbePlan)> = Vec::with_capacity(batch.len());
                for &probe_idx in batch {
                    let sweep_idx = probe_idx / suite.probes;
                    let point = sweep_point(
                        &config, proof_type, sweep_idx, sweep_count, since_ladder.as_deref(),
                    );
                    let plan = if proof_type == "latest_bucketed" {
                        let probe_seed_input =
                            format!("probe-{}-{}-{}", n_leaves, proof_type, probe_idx);
                        let probe_hash = blake3::keyed_hash(&seed, probe_seed_input.as_bytes());
                        let probe_val =
                            u64::from_be_bytes(probe_hash.as_bytes()[..8].try_into().unwrap());
                        plan_lookup(
                            &config, &seed, &sk, probe_idx, suite.bucket_leaves,
                            target_entry(&config, probe_val, point.target_epoch), &mut taken,
                        )
                    } else {
                        plan_monitor(
                            &config, &seed, &sk, probe_idx, suite.bucket_leaves, point.since,
                            &mut taken,
                        )
                    };
                    swaps.extend(plan.swaps());
                    plans.push((probe_idx, plan));
                }
                let mut sweep_config = config.clone();
                sweep_config.swaps = Some(Arc::new(swaps));
                Some(SweepState { config: sweep_config, positions: Vec::new(), plans })
            };

            // Helper closure to run a single probe.
            // `sweep_ctx`: the batch loop passes the per-sweep state —
            // the config carrying the swap map plus, for shared labels,
            // the plant positions, and for the bucketed types the plans.
            let want_diag = suite.diagnostics;
            let run_probe = |probe_idx: usize, defer_verify: bool, batch_cache: Option<&BatchCache>, cross_cache: Option<&BatchCache>, sweep_ctx: Option<&SweepState>| -> Option<(usize, ProofResult, Option<VerifyContext>, u64, Option<LatestDiag>)> {
                let probe_seed_input = format!("probe-{}-{}-{}", n_leaves, proof_type, probe_idx);
                let probe_hash = blake3::keyed_hash(&seed, probe_seed_input.as_bytes());
                let probe_val = u64::from_be_bytes(probe_hash.as_bytes()[..8].try_into().unwrap());

                let hashed_before = ENTRIES_HASHED.load(Ordering::Relaxed);
                let views_before = RUNNING_VIEWS_BUILT.load(Ordering::Relaxed);
                let (result, ctx, leaves_since, mut diag) = match proof_type.as_str() {
                    "membership" | "membership_base" => {
                        let entry_idx = probe_val % config.n_entries;
                        let base = proof_type.as_str() == "membership_base";
                        let (r, c) = jit_membership_proof(&config, entry_idx, cache.as_ref(), defer_verify, base);
                        (r, c, 0u64, None)
                    }
                    "nonmembership" => {
                        let absent_key = config.leaf_gen().absent_key(probe_val);
                        let (r, c) = jit_nonmembership_proof(&config, &absent_key, cache.as_ref(), running_ref, defer_verify, nonmembership_only);
                        (r, c, 0u64, None)
                    }
                    "latest" if latest_only => {
                        let sweep_idx = probe_idx / suite.probes;
                        let point = sweep_point(
                            &config, proof_type, sweep_idx, sweep_count,
                            since_ladder.as_deref(),
                        );

                        // Shared-labels mode: pick planted position & K_i for
                        // probe's slot within the sweep, use sweep_config
                        // (with swap map) for all downstream bloom ops.
                        if let Some(state) = sweep_ctx.filter(|s| !s.positions.is_empty()) {
                            let i_within_sweep = probe_idx % suite.probes;
                            let entry_idx = state.positions[i_within_sweep];
                            let (r, c, d) = jit_latest_proof(&state.config, entry_idx, cache.as_ref(), batch_cache, cross_cache, running_ref, want_diag, defer_verify);
                            (r, c, point.leaves_since, d)
                        } else {
                            let entry_idx = target_entry(&config, probe_val, point.target_epoch);
                            let (r, c, d) = jit_latest_proof(&config, entry_idx, cache.as_ref(), batch_cache, cross_cache, running_ref, want_diag, defer_verify);
                            (r, c, point.leaves_since, d)
                        }
                    }
                    "latest_bucketed" | "monitor_bucketed" => {
                        let sweep_idx = probe_idx / suite.probes;
                        let point = sweep_point(
                            &config, proof_type, sweep_idx, sweep_count,
                            since_ladder.as_deref(),
                        );
                        // The bucketed types always plant, so the batch
                        // always built a state for them.
                        let state = sweep_ctx.expect("a bucketed probe needs its sweep state");
                        let plan = state.plan(probe_idx);
                        let (r, c, d) = if proof_type == "latest_bucketed" {
                            jit_bucketed_lookup(
                                &state.config, plan, &sk, suite.bucket_leaves, cache.as_ref(),
                                batch_cache, cross_cache, running_ref, want_diag, false,
                                defer_verify,
                            )
                        } else {
                            jit_bucketed_monitor(
                                &state.config, plan, &sk, suite.bucket_leaves, cache.as_ref(),
                                batch_cache, cross_cache, running_ref, want_diag, false,
                                defer_verify,
                            )
                        };
                        (r, c, point.leaves_since, d)
                    }
                    "latest" => {
                        let latest_start = config.entries_per_epoch * (config.n_epochs - 1);
                        let entry_idx = latest_start + (probe_val % (config.n_entries - latest_start));
                        let (r, c, d) = jit_latest_proof(&config, entry_idx, cache.as_ref(), batch_cache, cross_cache, running_ref, want_diag, defer_verify);
                        (r, c, 0u64, d)
                    }
                    _ => return None,
                };
                if let Some(d) = diag.as_mut() {
                    d.entries_hashed = ENTRIES_HASHED
                        .load(Ordering::Relaxed)
                        .saturating_sub(hashed_before);
                    d.running_views_built = RUNNING_VIEWS_BUILT
                        .load(Ordering::Relaxed)
                        .saturating_sub(views_before);
                }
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
            let run_probe_warmup = |probe_idx: usize, batch_cache: Option<&BatchCache>, cross_cache: Option<&BatchCache>, sweep_ctx: Option<&SweepState>, diag: &mut LatestDiag| {
                if !latest_only || !is_sweep_type(proof_type) {
                    return;
                }
                let probe_seed_input = format!("probe-{}-{}-{}", n_leaves, proof_type, probe_idx);
                let probe_hash = blake3::keyed_hash(&seed, probe_seed_input.as_bytes());
                let probe_val = u64::from_be_bytes(probe_hash.as_bytes()[..8].try_into().unwrap());

                let sweep_idx = probe_idx / suite.probes;
                let point = sweep_point(
                    &config, proof_type, sweep_idx, sweep_count, since_ladder.as_deref(),
                );

                if is_bucketed_type(proof_type) {
                    let state = sweep_ctx.expect("a bucketed probe needs its sweep state");
                    jit_bucketed_warmup(
                        &state.config, state.plan(probe_idx), &sk, suite.bucket_leaves,
                        proof_type == "latest_bucketed", cache.as_ref(), batch_cache,
                        cross_cache, running_ref, Some(diag),
                    );
                } else if let Some(state) = sweep_ctx.filter(|s| !s.positions.is_empty()) {
                    let i_within_sweep = probe_idx % suite.probes;
                    let entry_idx = state.positions[i_within_sweep];
                    jit_latest_proof_warmup(&state.config, entry_idx, cache.as_ref(), batch_cache, cross_cache, running_ref, Some(diag));
                } else {
                    let entry_idx = target_entry(&config, probe_val, point.target_epoch);
                    jit_latest_proof_warmup(&config, entry_idx, cache.as_ref(), batch_cache, cross_cache, running_ref, Some(diag));
                }
            };

            if suite.parallel {
                // Filter out already-completed probes
                let pending_probes: Vec<usize> = (0..effective_probes)
                    .filter(|&probe_idx| {
                        let csv_key = format!("{},{},{},{},{},{},{},{}",
                            n_leaves, proof_type, m_val, k_val, suite.lam,
                            suite.update_rate, suite.entries_per_epoch, probe_idx);
                        !completed.contains(&csv_key)
                    })
                    .collect();

                // Parallel: generate proofs in batches, verify + write after each batch.
                // Batch size = suite.probes so each batch is exactly one sweep — the
                // batch cache is maximally useful within a sweep (probes share the
                // same target epoch and therefore the same non-target trees /
                // shared ancestor subtrees).
                let batch_size = suite.probes.max(1);
                let use_shared_labels =
                    suite.shared_labels && latest_only && proof_type == "latest";

                // The cross-sweep cache lives one level up, per (size, m, k):
                // it is populated with unmodified-subtree blooms, and in plain
                // latest-only the forest is invariant across batches (leaf keys
                // depend only on global_idx, not on entry_epoch), so every
                // non-swap subtree is reusable — across proof types too. In
                // shared-labels mode only no-swap subtrees qualify (the routing
                // in `fetch_subtree_bloom` handles that via subtree_has_swap).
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
                    // and (in sweep mode) cross_cache eviction of now-epoch-covered
                    // subtrees. Computed once per batch.
                    let target_epoch: u64 = if latest_only && !batch.is_empty() {
                        let sweep_idx = batch[0] / suite.probes;
                        sweep_point(
                            &config, proof_type, sweep_idx, sweep_count,
                            since_ladder.as_deref(),
                        )
                        .target_epoch
                    } else {
                        0
                    };

                    // Per-sweep planting: shared labels for `latest`, the
                    // probed identities' entries for the bucketed types.
                    // All probes in this batch share the resulting config,
                    // so `subtree_has_swap` routes their modified subtrees
                    // to the batch cache.
                    let sweep_state: Option<SweepState> = if use_shared_labels
                        && !batch.is_empty()
                    {
                        let sweep_idx = batch[0] / suite.probes;
                        let (swaps, positions) = build_sweep_swaps(
                            &seed, sweep_idx, target_epoch, config.entries_per_epoch,
                            suite.probes, config.n_entries,
                        );
                        let mut sc = config.clone();
                        sc.swaps = Some(Arc::new(swaps));
                        Some(SweepState { config: sc, positions, plans: Vec::new() })
                    } else {
                        build_sweep_state(batch)
                    };
                    let sweep_ctx_ref = sweep_state.as_ref();

                    let _sweep_idx_for_log = batch[0] / suite.probes;

                    // Hash the sweep's target bucket once and build the nodes
                    // its probes will open, before the warmup walks them —
                    // see `precompute_sweep`.
                    if latest_only && suite.sweep_precompute {
                        if let (Some(c), Some(bc), Some(rs), Some(ls)) = (
                            cache.as_ref(), batch_cache_ref, running_ref, leaf_list_store.as_ref(),
                        ) {
                            let pre_start = Instant::now();
                            let (sweep_config, pin_leaves, rule): (&VirtualForestConfig, Vec<u64>, SiblingRule) =
                                match sweep_ctx_ref {
                                    // Bucketed: the lookup pins its newest
                                    // entry and, like `latest`, descends its
                                    // bucket with the label live; the
                                    // monitor pins nothing.
                                    Some(s) if !s.plans.is_empty() => {
                                        if proof_type == "latest_bucketed" {
                                            let leaves = s
                                                .plans
                                                .iter()
                                                .map(|(_, p)| p.newest().leaf)
                                                .collect();
                                            (&s.config, leaves, SiblingRule::Right)
                                        } else {
                                            (&s.config, Vec::new(), SiblingRule::None)
                                        }
                                    }
                                    // Shared labels: the planted positions.
                                    Some(s) => (
                                        &s.config,
                                        s.positions.iter().map(|&e| s.config.leaf_of_entry(e)).collect(),
                                        SiblingRule::Right,
                                    ),
                                    // Plain `latest`: each probe's own entry leaf.
                                    None => (
                                        &config,
                                        batch
                                            .iter()
                                            .map(|&pi| {
                                                config.leaf_of_entry(target_entry(
                                                    &config, probe_val_of(pi), target_epoch,
                                                ))
                                            })
                                            .collect(),
                                        SiblingRule::Right,
                                    ),
                                };
                            let st = precompute_sweep(
                                sweep_config, &config, c, bc, rs, ls, &pin_leaves, rule,
                            );
                            eprintln!(
                                "[sweep {} precompute wall: {:.1}s | lists built {} hit {} ({:.1}s, store {:.1} GB) \
                                 | sparse {:.1}s dense {:.1}s | nodes {} ({} dense, {:.2} GB, {} refused) \
                                 | running views {} ({:.1}s)]",
                                _sweep_idx_for_log, pre_start.elapsed().as_secs_f64(),
                                st.lists_built, st.lists_hit, st.lists_s,
                                ls.held_bytes() as f64 / (1u64 << 30) as f64,
                                st.sparse_s, st.dense_s,
                                st.nodes, st.dense_nodes, st.bytes as f64 / (1u64 << 30) as f64, st.refused,
                                st.running_views, st.running_view_s,
                            );
                        }
                    }

                    // Sequential warmup pass: populates batch_cache +
                    // cross_cache so the parallel pass below hits the
                    // cache for every fetch_subtree_bloom call. Keep it
                    // sequential — concurrent same-key misses duplicate
                    // work rather than wait (see BatchCache), so warming
                    // one probe at a time is what keeps dups at zero.
                    if latest_only {
                        let warmup_start = Instant::now();
                        // Where the warmup's time goes, per sweep: the first
                        // grid cell showed 150 s here against ~7 s of proving,
                        // with nothing in the per-probe columns to say why.
                        let mut wd = LatestDiag::default();
                        let hashed_before = ENTRIES_HASHED.load(Ordering::Relaxed);
                        let views_before = RUNNING_VIEWS_BUILT.load(Ordering::Relaxed);
                        for &probe_idx in batch.iter() {
                            run_probe_warmup(probe_idx, batch_cache_ref, cross_cache_ref, sweep_ctx_ref, &mut wd);
                        }
                        let hashed = ENTRIES_HASHED.load(Ordering::Relaxed).saturating_sub(hashed_before);
                        let views = RUNNING_VIEWS_BUILT.load(Ordering::Relaxed).saturating_sub(views_before);
                        eprintln!(
                            "[sweep {} warmup wall: {:.1}s | bloom {:.1}s merkle+deep {:.1}s running_view {:.1}s \
                             | nodes computed {} ({} leaves) cached {} | entries hashed {} running views built {}]",
                            _sweep_idx_for_log, warmup_start.elapsed().as_secs_f64(),
                            wd.get_bloom_s, wd.merkle_root_s, wd.running_view_s,
                            wd.nodes_uncached, wd.uncached_leaves_total, wd.nodes_cached_hit,
                            hashed, views,
                        );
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
                            let (verify_ms, vrf_verify_ms) = ctx.verify();
                            result.verify_ms = verify_ms;
                            result.vrf_verify_ms = vrf_verify_ms;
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
                                "{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{},{},{},{},{},{},{},{},{:.3},{:.3}",
                                n_leaves, proof_type,
                                m_val, k_val, suite.lam, suite.update_rate, suite.entries_per_epoch,
                                probe_idx,
                                result.jit_ms, result.prove_ms, result.verify_ms, result.proof_bytes,
                                leaves_since,
                                config.entries_per_leaf, config.n_entries,
                                leaves_since * config.entries_per_leaf,
                                result.bucket_leaves, result.vrf_count, result.absence_labels,
                                result.vrf_prove_ms, result.vrf_verify_ms
                            )
                            .unwrap();
                            f.flush().unwrap();
                        }
                        all_results.push(RunEntry {
                            n_leaves,
                            n_entries: config.n_entries,
                            proof_type: proof_type.clone(),
                            probe_idx,
                            result,
                            leaves_since,
                            entries_since: leaves_since * config.entries_per_leaf,
                        });
                    }

                    // Evict cross_cache entries for subtrees whose epoch is
                    // already below target_epoch — entry_epoch only grows
                    // across batches, so these will be epoch-covered (via the
                    // Optimization A fast path) in every future batch and the
                    // cached bloom is dead weight.
                    if let Some(cc) = cross_cache_ref {
                        let (n_computed, n_hits, n_bypass, n_dup) = cc.snapshot_and_reset_counters();
                        let cfg = &config;
                        // Only when this type owns the cache: see the comment
                        // where it is created.
                        let n_evicted = if n_sweep_types > 1 {
                            0
                        } else {
                            cc.retain_if(|(_, base, size)| {
                                cfg.subtree_epoch(*base, *size) >= target_epoch
                            })
                        };
                        // Opt-in per-batch cache diagnostics. Pass the
                        // `--cache-diag` CLI flag to enable. Off by default
                        // so ordinary runs aren't noisy.
                        if CACHE_DIAG.load(Ordering::Relaxed) {
                            let sweep_idx = batch.first().map(|&p| p / suite.probes).unwrap_or(0);
                            eprintln!(
                                "[cross_cache batch={} target_epoch={} computed={} hits={} bypass={} dup={} evicted={} entries={} bytes={:.2}GB cap={:.2}GB]",
                                sweep_idx, target_epoch,
                                n_computed, n_hits, n_bypass, n_dup, n_evicted,
                                cc.len(),
                                cc.approx_bytes_snapshot() as f64 / (1024.0 * 1024.0 * 1024.0),
                                cc.max_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                            );
                        } else {
                            // Suppress unused-variable warnings when the
                            // diagnostic is disabled.
                            let _ = (n_computed, n_hits, n_bypass, n_dup, n_evicted);
                        }
                    }
                }
            } else {
                // Sequential: generate + verify inline (accurate prove_ms)
                for probe_idx in 0..effective_probes {
                    // Skip already-completed probes
                    let csv_key = format!("{},{},{},{},{},{},{},{}",
                        n_leaves, proof_type, m_val, k_val, suite.lam,
                        suite.update_rate, suite.entries_per_epoch, probe_idx);
                    if completed.contains(&csv_key) {
                        continue;
                    }

                    // A bucketed probe plants its own identity even when
                    // it is the only one in flight: a batch of one.
                    let seq_state = build_sweep_state(&[probe_idx]);
                    let (probe_idx, result, _, leaves_since, diag) =
                        match run_probe(probe_idx, false, None, None, seq_state.as_ref()) {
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
                            "{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{},{},{},{},{},{},{},{},{:.3},{:.3}",
                            n_leaves, proof_type,
                            m_val, k_val, suite.lam, suite.update_rate, suite.entries_per_epoch,
                            probe_idx,
                            result.jit_ms, result.prove_ms, result.verify_ms, result.proof_bytes,
                            leaves_since,
                            config.entries_per_leaf, config.n_entries,
                            leaves_since * config.entries_per_leaf,
                            result.bucket_leaves, result.vrf_count, result.absence_labels,
                            result.vrf_prove_ms, result.vrf_verify_ms
                        )
                        .unwrap();
                        f.flush().unwrap();
                    }

                    all_results.push(RunEntry {
                        n_leaves,
                        n_entries: config.n_entries,
                        proof_type: proof_type.clone(),
                        probe_idx,
                        result,
                        leaves_since,
                        entries_since: leaves_since * config.entries_per_leaf,
                    });
                }
            }

            // What this type's probes cost in hashing. The ratio is how many
            // times over the run hashed the forest for them: the cache built
            // the hierarchy before the first type ran, so the first type's
            // ratio carries that and the later ones should be near zero.
            let hashed = ENTRIES_HASHED.load(Ordering::Relaxed) - hashed_at_start;
            let views = RUNNING_VIEWS_BUILT.load(Ordering::Relaxed) - views_at_start;
            eprintln!(
                "[hashing n={} m={} k={} type={} entries_hashed={} n_entries={} ratio={:.2} running_views_built={}]",
                n_leaves, m_val, k_val, proof_type, hashed, config.n_entries,
                hashed as f64 / config.n_entries as f64, views,
            );
        }
        } // k_val
      } // m_val
    }

    // ---- Per-call results table (stdout) ----
    println!("\n--- Per-call results ---");
    println!(
        "{:>8}  {:>10}  {:<16} {:>8} {:>12} {:>12} {:>10} {:>12}",
        "leaves", "entries", "proof_type", "index", "prove_ms", "verify_ms", "proof_KB", "leaves_since"
    );
    println!("{}", "-".repeat(98));
    for entry in &all_results {
        let kb = entry.result.proof_bytes as f64 / 1024.0;
        println!(
            "{:>8}  {:>10}  {:<16} {:>8} {:>12.2} {:>12.3} {:>8.1}KB {:>12}",
            entry.n_leaves, entry.n_entries, entry.proof_type, entry.probe_idx,
            entry.result.prove_ms, entry.result.verify_ms, kb, entry.leaves_since
        );
    }

    // ---- Summary table (stdout) ----
    // In latest-sweep mode, group by leaves_since; otherwise group by (n_leaves, proof_type).
    let latest_only = suite.proof_types.iter().all(|pt| is_sweep_type(pt));
    if latest_only {
        println!("\n--- Summary by leaves_since (avg ± stddev) ---");
        println!(
            "{:<18} {:>12}  {:>14}  {:>20} {:>20} {:>16} {:>8}",
            "proof_type", "leaves_since", "entries_since", "prove_ms", "verify_ms",
            "proof_KB", "labels"
        );
        println!("{}", "-".repeat(114));

        for proof_type in &suite.proof_types {
            // Distinct leaves_since values, most covered first.
            let mut ls_values: Vec<u64> = all_results
                .iter()
                .filter(|e| e.proof_type == *proof_type)
                .map(|e| e.leaves_since)
                .collect();
            ls_values.sort();
            ls_values.dedup();
            ls_values.reverse();

            for ls in ls_values {
                let group: Vec<&RunEntry> = all_results.iter()
                    .filter(|e| e.proof_type == *proof_type && e.leaves_since == ls)
                    .collect();
                if group.is_empty() { continue; }
                let count = group.len() as f64;
                let avg_prove: f64 = group.iter().map(|e| e.result.prove_ms).sum::<f64>() / count;
                let avg_verify: f64 = group.iter().map(|e| e.result.verify_ms).sum::<f64>() / count;
                let avg_proof_kb: f64 =
                    group.iter().map(|e| e.result.proof_bytes as f64).sum::<f64>() / count / 1024.0;
                let avg_labels: f64 =
                    group.iter().map(|e| e.result.absence_labels as f64).sum::<f64>() / count;

                let std_prove = (group.iter().map(|e| (e.result.prove_ms - avg_prove).powi(2)).sum::<f64>() / count).sqrt();
                let std_verify = (group.iter().map(|e| (e.result.verify_ms - avg_verify).powi(2)).sum::<f64>() / count).sqrt();
                let std_proof_kb = (group.iter().map(|e| {
                    let kb = e.result.proof_bytes as f64 / 1024.0;
                    (kb - avg_proof_kb).powi(2)
                }).sum::<f64>() / count).sqrt();

                println!(
                    "{:<18} {:>12}  {:>14}  {:>7.2} ± {:<7.2} ms {:>7.3} ± {:<7.3} ms {:>5.1} ± {:<5.1} KB {:>8.1}",
                    proof_type,
                    ls,
                    group[0].entries_since,
                    avg_prove, std_prove,
                    avg_verify, std_verify,
                    avg_proof_kb, std_proof_kb,
                    avg_labels
                );
            }
        }
    } else {
        println!("\n--- Summary (avg ± stddev) ---");
        println!(
            "{:>10}  {:<16} {:>20} {:>20} {:>16}",
            "entries", "proof_type", "prove_ms", "verify_ms", "proof_KB"
        );
        println!("{}", "-".repeat(84));

        for &n_entries in &sizes {
            for proof_type in &suite.proof_types {
                let group: Vec<&RunEntry> = all_results
                    .iter()
                    .filter(|e| e.n_entries == n_entries && e.proof_type == *proof_type)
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
                    "{:>10}  {:<16} {:>7.2} ± {:<7.2} ms {:>7.3} ± {:<7.3} ms {:>5.1} ± {:<5.1} KB",
                    n_entries, proof_type,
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
    let mut cli_entries_per_epoch: u64 = 0;
    let mut cli_max_entries_per_leaf: u64 = 1;
    let mut cli_proof_types: Vec<String> = vec!["membership".into(), "nonmembership".into()];
    let mut cli_csv: Option<String> = None;
    let mut cli_seed: u64 = 42;
    let mut cli_parallel: bool = false;
    let mut cli_save_memory: bool = false;
    let mut cli_sweep_epochs: u64 = 0;
    let mut cli_bucket_leaves: u64 = 2048;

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
            "--entries-per-epoch" | "--leaves-per-epoch" => { i += 1; cli_entries_per_epoch = parse_size_spec(&args[i]); }
            "--max-entries-per-leaf" => { i += 1; cli_max_entries_per_leaf = parse_size_spec(&args[i]); }
            "--proof-types" => {
                i += 1;
                cli_proof_types = args[i].split(',').map(|s| s.trim().to_string()).collect();
            }
            "--csv" => { i += 1; cli_csv = Some(args[i].clone()); }
            "--seed" => { i += 1; cli_seed = args[i].parse().unwrap(); }
            "--parallel" => { cli_parallel = true; }
            "--save-memory" => { cli_save_memory = true; }
            "--sweep-epochs" => { i += 1; cli_sweep_epochs = args[i].parse().unwrap(); }
            "--bucket-leaves" => { i += 1; cli_bucket_leaves = parse_size_spec(&args[i]); }
            "--cache-diag" => { CACHE_DIAG.store(true, Ordering::Relaxed); }
            "--help" | "-h" => {
                eprintln!("Usage: virtual_bench [OPTIONS]");
                eprintln!("  --config bench.json             Load suite(s) from JSON config file");
                eprintln!("  --sizes 1024,65536,1048576      Forest sizes in ENTRIES (comma-separated, supports 2^N)");
                eprintln!("  --m 27                          Bloom filter bit count (log2)");
                eprintln!("  --k 2                           Bloom hash functions");
                eprintln!("  --lam 256                       Bloom chunk size");
                eprintln!("  --probes 5                      Proofs per configuration");
                eprintln!("  --update-rate 0.0               Fraction of keys that are updates");
                eprintln!("  --entries-per-epoch 0           Entries per epoch (0 = single epoch)");
                eprintln!("  --max-entries-per-leaf 1        Entries per FMN leaf (0 = one leaf per epoch)");
                eprintln!("  --proof-types membership,membership_base,nonmembership,latest,latest_bucketed,monitor_bucketed");
                eprintln!("  --bucket-leaves 2048            Label bucket grid, in LEAVES");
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
            entries_per_epoch: cli_entries_per_epoch,
            max_entries_per_leaf: cli_max_entries_per_leaf,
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
            bucket_leaves: cli_bucket_leaves,
            vrf_seed: None,
            since_leaves: None,
            sweep_precompute: true,
            leaf_lists_max_bytes: None,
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
            // A suite may write under a results directory a fresh
            // checkout does not have; a missing directory is not a reason
            // to lose the run before it starts.
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).expect("Failed to create CSV directory");
                }
            }
            let mut f = File::create(path).expect("Failed to create CSV file");
            writeln!(
                f,
                "n_leaves,proof_type,m,k,lam,update_rate,entries_per_epoch,probe_idx,\
                 jit_ms,prove_ms,verify_ms,proof_bytes,leaves_since,entries_per_leaf,\
                 n_entries,entries_since,\
                 bucket_leaves,vrf_count,absence_labels,vrf_prove_ms,vrf_verify_ms"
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

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use merkle_bloom::key_transparency::KTServer;
    use merkle_bloom::server::prover::{self, BucketCtx, EntryLocator, ForestSource};

    const T_M: u32 = 14;
    const T_K: u32 = 2;
    const T_LAM: u32 = 256;
    /// Four leaves per bucket: a probe a few leaves into its bucket can
    /// have earlier same-label entries below it, and a tail after it.
    const T_L: u64 = 4;

    /// A small forest the tests can afford to build for real: 4096
    /// entries in 16-entry epochs.
    fn test_config(n_entries: u64, entries_per_leaf: u64) -> VirtualForestConfig {
        test_config_at(n_entries, entries_per_leaf, T_L)
    }

    /// [`test_config`] with an explicit bucket size, for the tests whose
    /// subject is the walk's byte layout rather than the bucketed
    /// machinery.
    fn test_config_at(
        n_entries: u64,
        entries_per_leaf: u64,
        bucket_leaves: u64,
    ) -> VirtualForestConfig {
        let seed: [u8; 32] = *blake3::hash(&7u64.to_be_bytes()).as_bytes();
        VirtualForestConfig::new(
            n_entries,
            entries_per_leaf,
            256,
            T_M,
            T_K,
            T_LAM,
            bucket_leaves,
            seed,
            0.0,
        )
    }

    fn digest(bytes: &[u8]) -> String {
        blake3::hash(bytes).to_hex().to_string()[..16].to_string()
    }

    /// The reference curves' bytes are frozen: the `latest` and
    /// `nonmembership` scripts a suite writes are what the paper's
    /// unbucketed curves are made of, and a refactor of their walk must
    /// not move a byte.
    ///
    /// No node above bucket height carries a filter, so the walk descends
    /// to the bucket roots rather than discharging a label at the forest
    /// root, and a bare cover is 32 bytes shorter than a filtered one. The
    /// numbers below are captured at
    /// `bucket_leaves = n_leaves / 2` — two buckets per forest, which is
    /// the ratio the design point runs at (2^31 leaves over 2048-leaf
    /// buckets is coarser still, but the SHAPE is the same: a bare root
    /// above filtered bucket roots). At the bucketed tests' own `T_L = 4`
    /// these scripts run to ~190 KB, because 4096 leaves is then 1024
    /// buckets and every one needs an opening — arithmetically right and a
    /// configuration nobody deploys.
    #[test]
    fn unbucketed_proof_bytes_are_frozen() {
        let want: HashMap<u64, Vec<&str>> = HashMap::from([
            (
                1u64,
                vec![
                    "nonmem 575 b7a8ca7f64e8d599",
                    "nonmem 575 5bffc76ead96cde7",
                    "nonmem 575 54c4634b56b70504",
                    "latest 4505 744b3cfe6a94179c",
                    "latest 3218 d7be1251324d502b",
                    "latest 3226 44753bf12938ef85",
                ],
            ),
            (
                // At cap 16 a hierarchy node can be narrower than one fine
                // bucket; `BloomCache::build_node` hashes such a node's own
                // range rather than assembling whole buckets, which would
                // overfill its filter and send the walk into false
                // positives no real forest has. The paper suites'
                // hierarchies stop far above 1024 leaves.
                16u64,
                vec![
                    "nonmem 575 4735cf33f6c13206",
                    "nonmem 575 7ef3362b378fca75",
                    "nonmem 575 7d6686aceaee2499",
                    "latest 3625 e259a9d62ae1f666",
                    "latest 2441 a19fcb9d4c858757",
                    "latest 2571 647c4e9138a57038",
                ],
            ),
        ]);
        for cap in [1u64, 16] {
            // Two buckets per forest: a bare root over filtered bucket
            // roots, so both node forms are in every script here.
            let n_leaves = 4096 / cap;
            let config = test_config_at(4096, cap, n_leaves / 2);
            assert_eq!(config.n_leaves, n_leaves);
            let cache = BloomCache::new(&config, 10, false, false, false, false, false, None);
            let mut got = Vec::new();
            for probe in 0u64..3 {
                let key = config.leaf_gen().absent_key(probe);
                let (r, ctx) =
                    jit_nonmembership_proof(&config, &key, Some(&cache), None, true, false);
                let bytes = match ctx.as_ref().unwrap() {
                    VerifyContext::NonMembership { proof, .. } => proof.serialize(),
                    _ => unreachable!(),
                };
                assert_eq!(bytes.len(), r.proof_bytes);
                ctx.unwrap().verify();
                got.push(format!("nonmem {} {}", r.proof_bytes, digest(&bytes)));
            }
            for probe in 0u64..3 {
                let entry_idx = (probe * 997) % config.n_entries;
                let (r, ctx, _) =
                    jit_latest_proof(&config, entry_idx, Some(&cache), None, None, None, false, true);
                let bytes = match ctx.as_ref().unwrap() {
                    VerifyContext::Latest { proof, .. } => proof.serialize(),
                    _ => unreachable!(),
                };
                assert_eq!(bytes.len(), r.proof_bytes);
                ctx.unwrap().verify();
                got.push(format!("latest {} {}", r.proof_bytes, digest(&bytes)));
            }
            assert_eq!(got, want[&cap], "unbucketed proof bytes moved at cap {cap}");
        }
    }

    /// The running-filter token's bytes, frozen.
    ///
    /// `unbucketed_proof_bytes_are_frozen` cannot cover this: its leaf counts
    /// are powers of two, and every power-of-two bucket divides a power-of-two
    /// head, so the open bucket there is always EMPTY and no token is ever
    /// emitted. 4097 leaves over 2048-leaf buckets puts the head one leaf into
    /// a bucket, which is where the token lives.
    ///
    /// Frozen because the token is the whole point of the scheme: if these
    /// numbers move, either the grammar changed or the open bucket stopped
    /// being answered in one opening.
    #[test]
    fn running_token_bytes_are_frozen() {
        let config = test_config_at(4097, 1, 2048);
        assert_eq!(config.n_leaves, 4097);
        assert_ne!(config.n_leaves % 2048, 0, "the head must sit inside a bucket");
        let cache = BloomCache::new(&config, 10, false, false, false, false, false, None);
        let mut got = Vec::new();
        for probe in 0u64..3 {
            let key = config.leaf_gen().absent_key(probe);
            let (r, ctx) =
                jit_nonmembership_proof(&config, &key, Some(&cache), None, true, false);
            let bytes = match ctx.as_ref().unwrap() {
                VerifyContext::NonMembership { proof, .. } => proof.serialize(),
                _ => unreachable!(),
            };
            assert_eq!(bytes.len(), r.proof_bytes);
            ctx.unwrap().verify();
            got.push(format!("nonmem {} {}", r.proof_bytes, digest(&bytes)));
        }
        for probe in 0u64..3 {
            let entry_idx = (probe * 997) % config.n_entries;
            let (r, ctx, _) =
                jit_latest_proof(&config, entry_idx, Some(&cache), None, None, None, false, true);
            let bytes = match ctx.as_ref().unwrap() {
                VerifyContext::Latest { proof, .. } => proof.serialize(),
                _ => unreachable!(),
            };
            assert_eq!(bytes.len(), r.proof_bytes);
            ctx.unwrap().verify();
            got.push(format!("latest {} {}", r.proof_bytes, digest(&bytes)));
        }
        // 4097 leaves over 2048-leaf buckets: two closed buckets and a
        // one-leaf open bucket, so the token discharges the label over that
        // leaf and its sub-script is omitted entirely.
        //
        // `nonmem` is 622 B here against 575 B at an aligned head, where there
        // is no open bucket at all — so the token is ~47 B, and that is what
        // it costs to answer the whole open bucket WHATEVER its size. The
        // thing it replaces grows with the number of small trees: at the
        // design point's bucket height of 11 the open bucket can hold eleven
        // of them, each otherwise needing its own opening or cover.
        assert_eq!(
            got,
            vec![
                "nonmem 622 639e191cd2888c59",
                "nonmem 622 6d0652feab664f37",
                "nonmem 622 fd069b5916d3175d",
                "latest 4552 c0de42dbdf4d98b5",
                "latest 3265 a84b3db06f8e26a6",
                "latest 3405 fc68140fa9e2ebe8",
            ],
            "running-filter token bytes moved"
        );
    }

    /// The hierarchy's depth below the bucket roots follows the expected
    /// uncached false-positive fetches per probe, forest-wide — and what
    /// that chooses for every grid cell at its larger size fits the 500 GB
    /// machine the cells run on.
    ///
    /// The old rule (a root's own FP under 5%) gave 0 levels for the
    /// 2.8-day m = 30 cell, which then computed 531 uncached children
    /// per sweep. The cells' hierarchies must stay under 180 GiB: one dense
    /// `2^m/8` filter plus a `2^(m-7)` deep cache per node (three of the
    /// 23,000 and 44,700 cells' ~8.5%-FP cells sit at 170-175 GiB at 2^35).
    /// The machine has 500 GB; the Feb worst case ran at ~300 GB
    /// total with 159 GiB of hierarchy, and 175 GiB plus the 144 GiB of
    /// bench caches is ~320 GB.)
    #[test]
    fn hierarchy_depth_follows_expected_fp_fetches() {
        // (rate, bucket_leaves, m, log2 of the larger size, expected levels
        // below the roots there): the Feb-2026 nine at 2^34, then the
        // `grid/rate23000/` and `grid/rate44700/` cells at their second size.
        let cells: &[(u64, u64, u32, u32, u32)] = &[
            (10_500, 8192, 29, 34, 2),
            (10_500, 8192, 30, 34, 1),
            (10_500, 8192, 31, 34, 1),
            (10_500, 16384, 30, 34, 2),
            (10_500, 16384, 31, 34, 1),
            (10_500, 16384, 32, 34, 1),
            (10_500, 32768, 30, 34, 2),
            (10_500, 32768, 31, 34, 1),
            (10_500, 32768, 32, 34, 1),
            (23_000, 4096, 29, 35, 2),
            (23_000, 4096, 30, 35, 1),
            (23_000, 4096, 31, 34, 1),
            (23_000, 8192, 30, 35, 2),
            (23_000, 8192, 31, 35, 1),
            (23_000, 8192, 32, 34, 1),
            (23_000, 16384, 30, 35, 2),
            (23_000, 16384, 31, 35, 2),
            (23_000, 16384, 32, 35, 1),
            (23_000, 32768, 32, 35, 1),
            (44_700, 2048, 29, 35, 2),
            (44_700, 2048, 30, 35, 1),
            (44_700, 2048, 31, 34, 1),
            (44_700, 4096, 30, 35, 2),
            (44_700, 4096, 31, 35, 1),
            (44_700, 4096, 32, 34, 1),
            (44_700, 8192, 30, 35, 2),
            (44_700, 8192, 31, 35, 2),
            (44_700, 8192, 32, 35, 1),
            (44_700, 16384, 32, 35, 1),
        ];
        for &(rate, bl, m, log2, want) in cells {
            let n = 1u64 << log2;
            let n_leaves = (n + rate - 1) / rate;
            let n_buckets = (n_leaves + bl - 1) / bl;
            let d = fp_descent_depth(n_buckets, bl * rate, m, 2);
            assert_eq!(d, want, "rate={rate} bucket_leaves={bl} m={m} 2^{log2}");
            let nodes = n_buckets * ((1u64 << (d + 1)) - 1);
            let bytes = nodes * ((1u64 << m) / 8 + (1u64 << (m - 7)));
            assert!(
                bytes < 180 * (1u64 << 30),
                "rate={rate} bucket_leaves={bl} m={m} 2^{log2}: {} nodes, {:.0} GB",
                nodes,
                bytes as f64 / (1u64 << 30) as f64,
            );
        }
        let rate = 10_500u64;
        // A forest of a few buckets does not descend: the fetch count, not
        // the FP rate, is what asks for a level.
        assert_eq!(fp_descent_depth(3, 2048 * rate, 28, 2), 0);
        // The smoke: 2^20 entries, 16-leaf buckets, tiny filters' loads.
        assert_eq!(fp_descent_depth(7, 16 * rate, 30, 2), 0);
        // Many roots at a high FP rate go deeper than one level.
        assert!(fp_descent_depth(200, 8192 * rate, 28, 2) >= 3);
    }

    /// The three ways a node's set bits get computed agree exactly: the
    /// serial sparse path, the parallel sparse path (blocks + one parallel
    /// sort — what an in-bucket node over the serial threshold now takes),
    /// and the dense accumulators (with the worker count now scaled to the
    /// entry count, so a range this small runs on one accumulator). With a
    /// swap planted in the range, since that is the case the warmup
    /// computes: a dirty node is hashed with its planted label.
    #[test]
    fn sparse_paths_and_dense_accumulators_set_the_same_bits() {
        // 20 leaves of 8192 entries: a 4-leaf range spans one parallel
        // block (2^16) exactly, a 12-leaf range spans several with a
        // ragged tail.
        let seed: [u8; 32] = *blake3::hash(&13u64.to_be_bytes()).as_bytes();
        let mut config =
            VirtualForestConfig::new(8192 * 20, 8192, 8192, T_M, T_K, T_LAM, T_L, seed, 0.0);
        let mut swaps: SwapMap = HashMap::new();
        swaps.insert(8192 * 5 + 17, derive_shared_label(&config.seed, 1));
        swaps.insert(8192 * 9 + 4000, derive_shared_label(&config.seed, 2));
        config.swaps = Some(Arc::new(swaps));
        for (base, count) in [(0u64, 1u64), (4, 4), (2, 12), (5, 1)] {
            let serial = compute_bloom_sparse(&config, base, count);
            let par = compute_bloom_sparse_par(&config, base, count);
            assert_eq!(serial, par, "base={base} count={count}");
            let dense = dense_or_over_entries(&config, base, count);
            assert_eq!(
                dense.bits,
                SimpleBloom::from_sparse(&serial, config.m, config.k, config.lam).bits,
                "base={base} count={count}",
            );
            assert_eq!(serial, dense.to_sparse(), "base={base} count={count}");
        }
        // The planted label's bits are in, so the swap was honoured.
        let planted = derive_shared_label(&config.seed, 1);
        let bits = compute_bloom_sparse_par(&config, 5, 1);
        for p in bloom_hashes(&planted, config.m, config.k) {
            assert!(bits.binary_search(&(p as u32)).is_ok());
        }
    }

    /// Who computes a node's filter, and in which representation, must not
    /// move a byte of the proof.
    ///
    /// The three byte-identity tests above cannot see this: at 4096 entries
    /// no node reaches the dense threshold, so every path through
    /// `direct_bloom` is the sparse one. Here a 2-leaf node holds 65,536
    /// entries, which is exactly the shape the Feb-2026 cells have (10,500
    /// entries per leaf), and the one a leaf-counting threshold would send
    /// through the serial `compute_bloom_sparse` — `k · entries` u32s and a
    /// sort. The same forest is walked three ways:
    ///
    /// 1. fine buckets per leaf, so an in-bucket node is ASSEMBLED by OR-ing
    ///    them (and at these sizes lands in the Sparse representation);
    /// 2. no buckets at all, so the node is hashed directly and lands Dense;
    /// 3. as 2, plus a `BatchCache`, so a Dense entry also carries the deep
    ///    chunk-tree cache and the zero proofs come from
    ///    `check_and_prove_zero_deep_cached` rather than the plain prover.
    ///
    /// All three must serialize identically. The hierarchy is capped to the
    /// bucket roots in every variant so the levels below them really do go
    /// through `get_bloom`, and the proofs are `latest` proofs because a
    /// pinned path descends to its leaf whether or not the filters produce a
    /// false positive — the fetch at each level is then guaranteed, not
    /// probabilistic.
    #[test]
    fn filter_source_and_representation_do_not_move_proof_bytes() {
        // 9 leaves of 32,768 entries over 4-leaf buckets: one 8-leaf bare
        // tree, two closed buckets under it, and a one-leaf open bucket (so
        // the running-filter token is in play too — see the spec's §8.3).
        let cap = 32_768u64;
        let seed: [u8; 32] = *blake3::hash(&11u64.to_be_bytes()).as_bytes();
        let config = VirtualForestConfig::new(
            cap * 9, cap, cap, 19, 2, T_LAM, 4, seed, 0.0,
        );
        assert_eq!(config.n_leaves, 9);
        assert_ne!(config.n_leaves % config.bucket_leaves, 0);
        // The node one level under a bucket root is over the threshold; a
        // single leaf is under it. Both arms of `direct_bloom` run.
        assert!(2 * cap >= LEAF_DENSE_THRESHOLD && cap < LEAF_DENSE_THRESHOLD);

        // Hierarchy capped at the bucket roots in both caches, so everything
        // below them is fetched through `get_bloom`.
        let assembled =
            BloomCache::new(&config, 0, false, false, false, false, false, Some(1));
        let hashed = BloomCache::new(&config, 10, false, true, false, false, true, Some(1));
        let batch = BatchCache::new(config.m, config.lam);

        // The premise, stated rather than hoped for: leaves [2, 4) are one
        // node of 65,536 entries, which the two caches reach by different
        // routes and hold in different representations — and one bit set.
        let a = assembled.get_bloom(&config, 2, 2);
        let h = hashed.get_bloom(&config, 2, 2);
        assert!(
            matches!(a, CachedBloomData::Sparse(_)),
            "expected the assembled node to stay sparse at this density",
        );
        assert!(
            matches!(h, CachedBloomData::Dense(_)),
            "expected the directly hashed node to take the dense arm",
        );
        assert_eq!(
            a.merkle_root(config.m, config.k, config.lam),
            h.merkle_root(config.m, config.k, config.lam),
            "the two routes to one node's filter disagree",
        );

        for probe in 0u64..3 {
            let entry_idx = (probe * 70_001) % config.n_entries;
            let mut seen: Vec<Vec<u8>> = Vec::new();
            for (cache, bc) in [
                (&assembled, None),
                (&hashed, None),
                (&hashed, Some(&batch)),
            ] {
                let (r, ctx, _) = jit_latest_proof(
                    &config, entry_idx, Some(cache), bc, None, None, false, true,
                );
                let ctx = ctx.expect("deferred verify");
                let bytes = match &ctx {
                    VerifyContext::Latest { proof, .. } => proof.serialize(),
                    _ => unreachable!(),
                };
                assert_eq!(bytes.len(), r.proof_bytes);
                ctx.verify();
                seen.push(bytes);
            }
            assert_eq!(seen[0], seen[1], "assembled and directly hashed filters disagree");
            assert_eq!(seen[1], seen[2], "the deep chunk-tree cache moved a zero proof");
        }
    }

    /// A node built from per-leaf index lists is the node hashed from its
    /// entries: the same bits in the representation `direct_bloom` picks,
    /// the same root — with a planted label in the range, both when the
    /// lists are built under the swap map and when the unswapped lists are
    /// patched with it.
    #[test]
    fn leaf_lists_build_the_same_filters_as_hashing() {
        let seed: [u8; 32] = *blake3::hash(&13u64.to_be_bytes()).as_bytes();
        // (m, leaves, entries per leaf): nearly saturated small filters, and
        // the Feb-2026-rate shape where a 2-leaf node crosses the dense line.
        for (m, n_leaves, cap) in [(14u32, 20u64, 8192u64), (19, 9, 32_768)] {
            let base = VirtualForestConfig::new(cap * n_leaves, cap, cap, m, T_K, T_LAM, 4, seed, 0.0);
            let mut swapped = base.clone();
            let mut swaps: SwapMap = HashMap::new();
            swaps.insert(cap * 5 + 17, derive_shared_label(&base.seed, 1));
            swaps.insert(cap * 2 + 4000, derive_shared_label(&base.seed, 2));
            swapped.swaps = Some(Arc::new(swaps));

            let fresh = LeafLists::build(&swapped, 0, n_leaves);
            let patched = LeafLists::build(&base, 0, n_leaves).with_swaps(&swapped);
            assert_eq!(fresh.lists.len(), patched.lists.len());
            for (i, (a, b)) in fresh.lists.iter().zip(&patched.lists).enumerate() {
                assert_eq!(a, b, "m={m}: leaf {i} differs between fresh and patched lists");
            }
            // The planted leaves really did change (where the filter is not
            // so full that the planted label's bits were already set).
            let plain = LeafLists::build(&base, 0, n_leaves);
            if m == 19 {
                assert_ne!(plain.lists[5], fresh.lists[5]);
                assert_ne!(plain.lists[2], fresh.lists[2]);
            }
            assert_eq!(plain.lists[3], fresh.lists[3]);

            for (lo, size) in [(0u64, 1u64), (4, 4), (2, 2), (0, 8), (5, 1), (6, 2)] {
                for prefer_dense in [false, true] {
                    let from_lists = fresh.node_bloom(&swapped, lo, size, prefer_dense);
                    let hashed = direct_bloom(&swapped, lo, size, prefer_dense);
                    assert_eq!(
                        std::mem::discriminant(&from_lists),
                        std::mem::discriminant(&hashed),
                        "m={m} [{lo}, +{size}) prefer_dense={prefer_dense}: representation differs",
                    );
                    assert_eq!(
                        from_lists.merkle_root(m, T_K, T_LAM),
                        hashed.merkle_root(m, T_K, T_LAM),
                        "m={m} [{lo}, +{size}): roots differ",
                    );
                    assert_eq!(
                        from_lists.to_simple_bloom(m, T_K, T_LAM).bits,
                        hashed.to_simple_bloom(m, T_K, T_LAM).bits,
                        "m={m} [{lo}, +{size}): bits differ",
                    );
                }
                let dense = fresh.dense_or(lo, size, m, T_K, T_LAM);
                let union = fresh.sparse_union(lo, size);
                assert_eq!(dense.bits, SimpleBloom::from_sparse(&union, m, T_K, T_LAM).bits);
            }
        }
    }

    /// The store keeps unswapped lists under its budget, oldest out, and
    /// refuses a swapped forest.
    #[test]
    fn leaf_list_store_evicts_oldest_first() {
        let config = test_config_at(4096, 16, 4); // 256 leaves of 16
        let b: Vec<u64> = (0..3).map(|i| LeafLists::build(&config, 4 * i, 4 * i + 4).bytes()).collect();
        let store = LeafListStore::new(b[0] + b[1] + b[2] / 2);
        let (a, built) = store.get_or_build(&config, 0, 4);
        assert!(built);
        let (a2, built) = store.get_or_build(&config, 0, 4);
        assert!(!built && Arc::ptr_eq(&a, &a2));
        store.get_or_build(&config, 4, 8);
        assert_eq!(store.held_bytes(), b[0] + b[1]);
        store.get_or_build(&config, 8, 12);
        // Three would be over budget: the first bucket went.
        assert_eq!(store.held_bytes(), b[1] + b[2]);
        let (a3, built) = store.get_or_build(&config, 0, 4);
        assert!(built && !Arc::ptr_eq(&a, &a3));
        assert_eq!(store.held_bytes(), b[2] + b[0]);
    }

    /// The blocks tile a closed bucket with one aligned subtree and the open
    /// bucket with one block per MMR tree.
    #[test]
    fn bucket_blocks_tile_closed_and_open_buckets() {
        // 4097 leaves of one entry: trees 4096 + 1, buckets of 2048.
        let config = test_config_at(4097, 1, 2048);
        assert_eq!(bucket_blocks(&config, 0, 2048), vec![(0, 0, 2048)]);
        assert_eq!(bucket_blocks(&config, 2048, 4096), vec![(0, 2048, 2048)]);
        assert_eq!(bucket_blocks(&config, 4096, 4097), vec![(1, 4096, 1)]);
        // 7 leaves: trees 4, 2, 1; buckets of 4. The open bucket [4, 7) is
        // the two small trees.
        let config = test_config_at(7, 1, 4);
        assert_eq!(bucket_blocks(&config, 0, 4), vec![(0, 0, 4)]);
        assert_eq!(bucket_blocks(&config, 4, 7), vec![(1, 4, 2), (2, 6, 1)]);
        // 16 leaves, buckets of 4, inside one tree of 16.
        let config = test_config_at(16, 1, 4);
        assert_eq!(bucket_blocks(&config, 8, 12), vec![(0, 8, 4)]);
    }

    /// Every entry the precompute publishes is the entry the walk computes
    /// for that node — data, root and deep cache — and the proofs built
    /// over a precomputed batch cache are byte for byte the proofs built
    /// over an empty one. `latest` probes in a closed and in the open
    /// bucket, and a bucketed sweep with lookups (one planting into the
    /// open bucket, so the primed running view is on the wire) and monitors.
    #[test]
    fn precompute_matches_the_walk_node_for_node() {
        // ---- `latest`, Feb-2026-rate shape: 9 leaves of 32,768 over 4-leaf
        // buckets, hierarchy capped at the bucket roots so everything below
        // them goes through the caches.
        let cap = 32_768u64;
        let seed: [u8; 32] = *blake3::hash(&11u64.to_be_bytes()).as_bytes();
        let config = VirtualForestConfig::new(cap * 9, cap, cap, 19, 2, T_LAM, 4, seed, 0.0);
        let cache = BloomCache::new(&config, 10, false, true, false, false, true, Some(1));
        let store = LeafListStore::new(LEAF_LISTS_MAX_BYTES);
        for leaf in [2u64, 1, 8] {
            let entry_idx = leaf * cap + 7;
            let plain = BatchCache::new(config.m, config.lam);
            let primed = BatchCache::new(config.m, config.lam);
            let running = RunningStore::new(&config);
            let st = precompute_sweep(
                &config, &config, &cache, &primed, &running, &store, &[leaf], SiblingRule::Right,
            );
            // Leaf 8 is the open bucket's only leaf: a one-leaf block has no
            // node to build, and the walk hashes the leaf itself.
            assert_eq!(st.nodes > 0, leaf != 8, "leaf {leaf}: {} nodes", st.nodes);
            assert_eq!(st.refused, 0);
            // Every ancestor of the pinned leaf below bucket height is in.
            let (tree_idx, tree_base, tree_size, _) = config.locate_leaf(leaf);
            let mut size = 2u64;
            while size <= config.bucket_leaves.min(tree_size) {
                let base = tree_base + ((leaf - tree_base) / size) * size;
                assert!(
                    primed.get((tree_idx, base, size)).is_some(),
                    "leaf {leaf}: ancestor [{base}, +{size}) was not precomputed",
                );
                size *= 2;
            }

            let (r_plain, c_plain, _) = jit_latest_proof(
                &config, entry_idx, Some(&cache), Some(&plain), None, None, false, true,
            );
            let (r_primed, c_primed, _) = jit_latest_proof(
                &config, entry_idx, Some(&cache), Some(&primed), None, Some(&running), false, true,
            );
            let bytes = |c: &VerifyContext| match c {
                VerifyContext::Latest { proof, .. } => proof.serialize(),
                _ => unreachable!(),
            };
            let (c_plain, c_primed) = (c_plain.unwrap(), c_primed.unwrap());
            assert_eq!(bytes(&c_plain), bytes(&c_primed), "leaf {leaf}: latest proof bytes moved");
            assert_eq!(r_plain.proof_bytes, r_primed.proof_bytes);
            c_plain.verify();
            c_primed.verify();
            if st.nodes > 0 {
                assert_entries_agree(&plain, &primed, config.m, config.k, config.lam);
            } else {
                assert_eq!(plain.len(), 0, "the walk computed a node the precompute had none of");
            }
        }

        // ---- Bucketed: 4097 entries in 16-entry leaves over 4-leaf
        // buckets, plans as the byte-identity test lays them out, plus a
        // lookup at the head leaf so one plant lands in the open bucket.
        let base = test_config(4097, 16);
        let seed = base.seed;
        let sk = vrf::SecretKey::derive(b"virtual-bench-vrf", 1);
        let head = base.n_leaves;
        assert_ne!(head % T_L, 0, "the open bucket must be non-empty here");
        let mut taken: HashSet<u64> = HashSet::new();
        let mut swaps: SwapMap = HashMap::new();
        let mut lookups: Vec<ProbePlan> = Vec::new();
        for (i, (offset, earlier)) in [(3u64, 0usize), (7, 2), (11, 1), (1, 0)].iter().enumerate() {
            let (entry_lo, _) = base.entry_range(head - offset, 1);
            let plan = plan_lookup_with_earlier(
                &base, &seed, &sk, i, T_L, entry_lo, *earlier, &mut taken,
            );
            swaps.extend(plan.swaps());
            lookups.push(plan);
        }
        let mut monitors: Vec<ProbePlan> = Vec::new();
        for (i, since) in [head - 2, head - 9, head / 2].iter().enumerate() {
            let plan = plan_monitor(&base, &seed, &sk, 100 + i, T_L, *since, &mut taken);
            swaps.extend(plan.swaps());
            monitors.push(plan);
        }
        let mut swapped = base.clone();
        swapped.swaps = Some(Arc::new(swaps));
        let open_start = head & !(T_L - 1);
        assert!(swapped.subtree_has_swap(open_start, head - open_start), "no plant in the open bucket");

        let cache = BloomCache::new(&base, 10, false, true, false, false, true, Some(1));
        let store = LeafListStore::new(LEAF_LISTS_MAX_BYTES);
        let plain = BatchCache::new(base.m, base.lam);
        let primed = BatchCache::new(base.m, base.lam);
        let running = RunningStore::new(&base);
        let pins: Vec<u64> = lookups.iter().map(|p| p.newest().leaf).collect();
        let st = precompute_sweep(
            &swapped, &base, &cache, &primed, &running, &store, &pins, SiblingRule::Right,
        );
        assert_eq!(st.running_views, 1, "the open-bucket plant should have primed a view");
        assert_eq!(st.refused, 0);
        assert!(st.lists_built >= 2);

        for plan in &lookups {
            let (_, a, _) = jit_bucketed_lookup(
                &swapped, plan, &sk, T_L, Some(&cache), Some(&plain), None, None, false, false, true,
            );
            let (_, b, _) = jit_bucketed_lookup(
                &swapped, plan, &sk, T_L, Some(&cache), Some(&primed), None, Some(&running), false,
                false, true,
            );
            let bytes = |c: &VerifyContext| match c {
                VerifyContext::BucketedLookup { proof, .. } => proof.serialize(),
                _ => unreachable!(),
            };
            let (a, b) = (a.unwrap(), b.unwrap());
            assert_eq!(bytes(&a), bytes(&b), "lookup bytes moved ({} plants)", plan.plants.len());
            a.verify();
            b.verify();
        }
        for plan in &monitors {
            let (_, a, _) = jit_bucketed_monitor(
                &swapped, plan, &sk, T_L, Some(&cache), Some(&plain), None, None, false, false, true,
            );
            let (_, b, _) = jit_bucketed_monitor(
                &swapped, plan, &sk, T_L, Some(&cache), Some(&primed), None, Some(&running), false,
                false, true,
            );
            let bytes = |c: &VerifyContext| match c {
                VerifyContext::BucketedMonitor { proof, .. } => proof.serialize(),
                _ => unreachable!(),
            };
            let (a, b) = (a.unwrap(), b.unwrap());
            assert_eq!(bytes(&a), bytes(&b), "monitor bytes moved (since {})", plan.since);
            a.verify();
            b.verify();
        }
        assert_entries_agree(&plain, &primed, base.m, base.k, base.lam);
        // The walks over the primed cache built no second running view.
        assert_eq!(running.builds(), 1);
    }

    /// A Sparse entry published without its deep cache still answers a
    /// zero proof — the walk builds the cache on the spot, outside the
    /// prove timer, and publishes it. Forced here by stripping every deep
    /// cache off a precomputed batch: the `latest` walk then asks each
    /// right sibling for a zero proof. The proofs must be the plain ones,
    /// and after one warmup the stripped entries carry the plain caches.
    #[test]
    fn missing_deep_caches_are_built_on_demand_and_published() {
        // m = 24: a 2-leaf node (65,536 entries) is under the dense line
        // (`4·k·n < 2^m/8`), so the level-1 siblings are Sparse entries.
        let cap = 32_768u64;
        let seed: [u8; 32] = *blake3::hash(&11u64.to_be_bytes()).as_bytes();
        let config = VirtualForestConfig::new(cap * 9, cap, cap, 24, 2, T_LAM, 4, seed, 0.0);
        assert!(!dense_by_entries(config.m, config.k, 2 * cap, false));
        let cache = BloomCache::new(&config, 10, false, true, false, false, true, Some(1));
        let store = LeafListStore::new(LEAF_LISTS_MAX_BYTES);
        let leaf = 1u64;
        let entry_idx = leaf * cap + 7;
        let plain = BatchCache::new(config.m, config.lam);
        let (_, c_plain, _) = jit_latest_proof(
            &config, entry_idx, Some(&cache), Some(&plain), None, None, false, true,
        );
        let plain_bytes = match c_plain.as_ref().unwrap() {
            VerifyContext::Latest { proof, .. } => proof.serialize(),
            _ => unreachable!(),
        };

        let stripped = BatchCache::new(config.m, config.lam);
        let running = RunningStore::new(&config);
        precompute_sweep(
            &config, &config, &cache, &stripped, &running, &store, &[leaf], SiblingRule::Right,
        );
        // Strip: every Done entry loses its deep cache (Sparse ones; Dense
        // ones keep theirs — the walk has no lazy path for them and needs
        // none, they are always published with it).
        let keys: Vec<(usize, u64, u64)> = stripped.map.lock().unwrap().keys().copied().collect();
        let mut n_stripped = 0;
        for key in &keys {
            let old = stripped.get(*key).unwrap();
            if let CachedBloomData::Sparse(_) = old.0 {
                if old.2.is_some() {
                    let bare = Arc::new((old.0.clone(), old.1, None));
                    assert!(stripped.upgrade(*key, &old, bare));
                    n_stripped += 1;
                }
            }
        }
        assert!(n_stripped > 0, "no Sparse sibling to strip — the test is vacuous");

        // The probe pass over the stripped cache: same bytes.
        let (_, c_lazy, _) = jit_latest_proof(
            &config, entry_idx, Some(&cache), Some(&stripped), None, Some(&running), false, true,
        );
        let lazy_bytes = match c_lazy.as_ref().unwrap() {
            VerifyContext::Latest { proof, .. } => proof.serialize(),
            _ => unreachable!(),
        };
        assert_eq!(plain_bytes, lazy_bytes, "a lazily built deep cache moved a zero proof");
        c_lazy.unwrap().verify();

        // And the stripped entries the walk needed now carry the cache
        // the plain walk built.
        let mut republished = 0;
        for key in &keys {
            let (Some(x), Some(y)) = (plain.get(*key), stripped.get(*key)) else { continue };
            if y.2.is_some() {
                assert_eq!(x.2, y.2, "{key:?}: lazily built deep cache differs");
                republished += 1;
            }
        }
        assert!(republished > 0, "no deep cache was republished");
    }

    /// Every key both caches hold has the same entry in each. `b` is the
    /// precomputed cache, whose Sparse ancestors may carry no deep cache
    /// yet (`finish_cache_entry_with`); where it has one it must match.
    fn assert_entries_agree(a: &BatchCache, b: &BatchCache, m: u32, k: u32, lam: u32) {
        let keys: Vec<(usize, u64, u64)> = a.map.lock().unwrap().keys().copied().collect();
        let mut compared = 0;
        for key in keys {
            let (Some(x), Some(y)) = (a.get(key), b.get(key)) else { continue };
            compared += 1;
            assert_eq!(x.1, y.1, "{key:?}: roots differ");
            if y.2.is_some() {
                assert_eq!(x.2, y.2, "{key:?}: deep caches differ");
            } else {
                assert!(matches!(y.0, CachedBloomData::Sparse(_)), "{key:?}: only a Sparse entry may lack its deep cache");
            }
            assert_eq!(
                x.0.clone().to_simple_bloom(m, k, lam).bits,
                y.0.clone().to_simple_bloom(m, k, lam).bits,
                "{key:?}: bits differ",
            );
        }
        assert!(compared > 0, "the two caches share no node — the comparison is vacuous");
    }

    /// The open bucket's filter is the same view however many times it is
    /// asked for, and the store hands back ONE build per forest — the fix
    /// for a `RunningView` per probe.
    #[test]
    fn running_store_builds_one_view_per_forest() {
        let config = test_config_at(4097, 1, 2048);
        let store = RunningStore::new(&config);
        // The store's OWN counter, not the process-wide one: these tests run
        // in parallel and another forest's view is not this store's business.
        let first = store.view(&config);
        assert_eq!(store.builds(), 1);
        for _ in 0..5 {
            let again = store.view(&config);
            assert!(Arc::ptr_eq(&first, &again), "the store rebuilt the open bucket");
        }
        assert_eq!(store.builds(), 1);

        // A planted label OUTSIDE the open bucket cannot change its bits, so
        // that forest shares the view.
        let mut closed = config.clone();
        closed.swaps = Some(Arc::new(HashMap::from([(7u64, [9u8; 16])])));
        assert!(Arc::ptr_eq(&store.view(&closed), &first));

        // One INSIDE it is a different forest: its own view, its own root,
        // and it does not evict the unswapped one.
        let mut open = config.clone();
        let open_entry = 4096u64; // the head leaf, at one entry per leaf
        open.swaps = Some(Arc::new(HashMap::from([(open_entry, [9u8; 16])])));
        let planted = store.view(&open);
        assert_ne!(planted.root, first.root, "the planted label changed no bits");
        assert_eq!(store.builds(), 2);
        assert!(Arc::ptr_eq(&store.view(&open), &planted));
        assert!(Arc::ptr_eq(&store.view(&config), &first));
        assert_eq!(store.builds(), 2);
    }

    /// The same forest the bench generates, built for real: one leaf per
    /// commit, the bench's own entries (planted swaps included).
    fn build_real_forest(config: &VirtualForestConfig) -> KTServer {
        let mut server = KTServer::new(
            config.m,
            config.k,
            config.lam,
            config.entries_per_leaf as u32,
            config.bucket_leaves,
        );
        for leaf in 0..config.n_leaves {
            let entries = leaf_entries(config, leaf);
            let refs: Vec<(&[u8], &[u8])> =
                entries.iter().map(|(k, v)| (k.as_slice(), v.as_slice())).collect();
            server.add_epoch_bytes(&refs);
        }
        server
    }

    fn locator(plan: &ProbePlan) -> EntryLocator {
        let v = plan.newest();
        EntryLocator { pos: v.entry_idx, leaf: v.leaf, label: v.label }
    }

    /// The gate: the bench's ranged walk must mirror
    /// `prover::dfs_emit_ranged` token for token, and its membership
    /// halves must match `prover::prove_membership`. With `exact` hashes
    /// the virtual forest IS the real forest built from the same entries,
    /// so the comparison is the serialized proofs, byte for byte. Two of
    /// the lookups also have earlier entries under the same label in their
    /// bucket, which the tail walk must cover exactly as the prover does.
    #[test]
    fn bucketed_proofs_are_byte_identical_to_the_real_prover() {
        // 4096 entries puts the head on a bucket boundary at both caps
        // (4096 and 256 leaves, both multiples of T_L = 4), where the open
        // bucket is empty and NO running-filter token is emitted. 4097 puts it
        // one leaf in, where one is. Both are needed: with only the aligned
        // case this test passed for years' worth of commits without ever
        // comparing a `TAG_RUN` token against the real prover's.
        for (n_entries, cap) in [(4096u64, 1u64), (4096, 16), (4097, 1), (4097, 16)] {
            let mut config = test_config(n_entries, cap);
            let seed = config.seed;
            let sk = vrf::SecretKey::derive(b"virtual-bench-vrf", 1);
            let head = config.n_leaves;

            // Probes near the head: the absence set is then a handful of
            // buckets, which keeps the ECVRF work (slow in debug) down
            // without changing what the walk does.
            let mut taken: HashSet<u64> = HashSet::new();
            let mut swaps: SwapMap = HashMap::new();
            let mut lookups: Vec<ProbePlan> = Vec::new();
            for (i, (offset, earlier)) in [(3u64, 0usize), (7, 2), (11, 1)].iter().enumerate() {
                let target_leaf = head - offset;
                let (entry_lo, _) = config.entry_range(target_leaf, 1);
                let plan = plan_lookup_with_earlier(
                    &config, &seed, &sk, i, T_L, entry_lo, *earlier, &mut taken,
                );
                swaps.extend(plan.swaps());
                lookups.push(plan);
            }
            let mut monitors: Vec<ProbePlan> = Vec::new();
            for (i, since) in [head - 2, head - 9, head / 2, 0].iter().enumerate() {
                let plan = plan_monitor(&config, &seed, &sk, 100 + i, T_L, *since, &mut taken);
                swaps.extend(plan.swaps());
                monitors.push(plan);
            }
            config.swaps = Some(Arc::new(swaps));

            let mut server = build_real_forest(&config);
            let _ = server.forest.forest_root(); // drain before the immutable borrow
            let src = ForestSource::new(&server.forest);
            let cache =
                BloomCache::new(&config, 10, false, false, false, false, false, None);

            for plan in &lookups {
                let (result, ctx, _) = jit_bucketed_lookup(
                    &config, plan, &sk, T_L, Some(&cache), None, None, None, false, true, true,
                );
                let ctx = ctx.expect("deferred verify");
                let bench = match &ctx {
                    VerifyContext::BucketedLookup { proof, .. } => proof.serialize(),
                    _ => unreachable!(),
                };
                // Is the running-filter token actually in there? Detected
                // without reading the script: a proof that carries one cannot
                // verify against any other running root, and a proof at a
                // bucket boundary carries none and so does not care. Without
                // this, both sides omitting the token would pass the
                // byte-identity comparison below vacuously.
                if let VerifyContext::BucketedLookup {
                    proof, id, pk, roots, total_leaves, running_root, ..
                } = &ctx
                {
                    let mut bad = *running_root;
                    bad[0] ^= 1;
                    let with_bad = verify_bucketed_lookup(
                        proof, id, pk, T_L, roots, *total_leaves, Some(&bad),
                        config.m, config.k, config.lam,
                    );
                    assert_eq!(
                        with_bad.is_none(),
                        head % T_L != 0,
                        "a token is present iff the open bucket is non-empty \
                         (n={n_entries} cap={cap}, head {head})"
                    );
                }
                ctx.verify();
                let bctx = BucketCtx { id: plan.id, bucket_leaves: T_L, sk: &sk };
                let native = prover::prove_bucketed_lookup(&src, &bctx, &locator(plan))
                    .expect("native bucketed lookup");
                assert_eq!(
                    bench,
                    native.serialize(),
                    "bucketed lookup bytes diverge (cap {cap}, {} plants)",
                    plan.plants.len()
                );
                assert_eq!(bench.len(), result.proof_bytes);
                // Every earlier same-label entry is unprovable as latest.
                for old in &plan.plants[..plan.plants.len() - 1] {
                    let at = EntryLocator { pos: old.entry_idx, leaf: old.leaf, label: old.label };
                    assert!(matches!(
                        prover::prove_bucketed_lookup(&src, &bctx, &at),
                        Err(merkle_bloom::fmn::FmnError::LabelPresent)
                    ));
                }
            }

            for plan in &monitors {
                let (result, ctx, _) = jit_bucketed_monitor(
                    &config, plan, &sk, T_L, Some(&cache), None, None, None, false, true, true,
                );
                let ctx = ctx.expect("deferred verify");
                let bench = match &ctx {
                    VerifyContext::BucketedMonitor { proof, .. } => proof.serialize(),
                    _ => unreachable!(),
                };
                ctx.verify();
                let bctx = BucketCtx { id: plan.id, bucket_leaves: T_L, sk: &sk };
                let native = prover::prove_bucketed_monitor(&src, &bctx, plan.since)
                    .expect("native bucketed monitor");
                assert_eq!(
                    bench,
                    native.serialize(),
                    "bucketed monitor bytes diverge (n={n_entries} cap={cap}, since {})",
                    plan.since
                );
                assert_eq!(bench.len(), result.proof_bytes);
            }
        }
    }

    /// Why the bench plants one entry per probe and has no `versions`
    /// ladder: a lookup's cost does not depend on how many EARLIER entries
    /// the identity has in its bucket. They lie below the served position,
    /// outside every absence range, so the walk passes them as fixed-width
    /// covers. The same probe with 0 and with 3 earlier same-label entries
    /// gives a script of the same length, a proof of the same length, the
    /// same absence set and the same VRF count. (Not the same BYTES: the
    /// planted entries change those leaves, so the cover hashes differ.)
    #[test]
    fn earlier_updates_in_the_bucket_do_not_change_the_lookup_bytes() {
        let sk = vrf::SecretKey::derive(b"virtual-bench-vrf", 1);
        for (n_entries, cap) in [(4096u64, 1u64), (4097, 16)] {
            let base = test_config(n_entries, cap);
            let head = base.n_leaves;
            for (probe, offset) in [(0usize, 1u64), (1, 2), (2, 9)] {
                let target = head - offset;
                // At least three leaves before the target in its bucket, or
                // the "3 earlier" case cannot plant them: use a bucket-local
                // position past them.
                let target = if target % T_L < 3 { target - target % T_L + 3 } else { target };
                if target >= head {
                    continue;
                }
                let (entry_lo, _) = base.entry_range(target, 1);
                let run = |earlier: usize| {
                    let mut taken: HashSet<u64> = HashSet::new();
                    let plan = plan_lookup_with_earlier(
                        &base, &base.seed, &sk, probe, T_L, entry_lo, earlier, &mut taken,
                    );
                    assert_eq!(plan.plants.len(), earlier + 1, "plants (target {target})");
                    let mut config = base.clone();
                    config.swaps = Some(Arc::new(plan.swaps().collect()));
                    let cache =
                        BloomCache::new(&config, 10, false, false, false, false, false, None);
                    let (result, ctx, _) = jit_bucketed_lookup(
                        &config, &plan, &sk, T_L, Some(&cache), None, None, None, false, true,
                        true,
                    );
                    let ctx = ctx.expect("deferred verify");
                    let script_len = match &ctx {
                        VerifyContext::BucketedLookup { proof, .. } => {
                            proof.absence_script.len()
                        }
                        _ => unreachable!(),
                    };
                    ctx.verify();
                    (result, script_len)
                };
                let (none, none_script) = run(0);
                let (three, three_script) = run(3);
                let tag = format!("n={n_entries} cap={cap} target={target}");
                assert_eq!(none_script, three_script, "script length moved ({tag})");
                assert_eq!(none.proof_bytes, three.proof_bytes, "proof length moved ({tag})");
                assert_eq!(none.vrf_count, three.vrf_count, "VRF count moved ({tag})");
                assert_eq!(none.absence_labels, three.absence_labels, "absence set moved ({tag})");
            }
        }
    }

    /// The absence set is the canonical one — the tail of the entry's
    /// bucket (when non-empty) plus one label per later bucket — and the
    /// plants sit where the verifier insists: strictly increasing positions
    /// inside the probe's bucket, all under the one label of that bucket.
    #[test]
    fn absence_set_and_plant_positions_are_canonical() {
        let bucket_leaves = 64u64;
        // The bucket grid and the filter bucket height are ONE number: it
        // decides both which labels the absence set names and which nodes
        // carry a filter. Building the config at a different value would
        // shape the proofs one way and verify them another.
        let mut config = test_config_at(4096, 16, bucket_leaves); // 256 leaves, 4 buckets
        let seed = config.seed;
        let sk = vrf::SecretKey::derive(b"virtual-bench-vrf", 1);
        let head = config.n_leaves;
        let last_bucket = bucket_of(head - 1, bucket_leaves);

        let mut taken: HashSet<u64> = HashSet::new();
        let mut swaps: SwapMap = HashMap::new();
        let mut plans: Vec<ProbePlan> = Vec::new();
        // 63 and 255 are the last leaves of a bucket and of the forest: an
        // empty tail, and (at 255) no later bucket either.
        for (i, target_leaf) in [5u64, 70, 140, 250, 63, 255].iter().enumerate() {
            let (entry_lo, _) = config.entry_range(*target_leaf, 1);
            let plan = plan_lookup_with_earlier(
                &config, &seed, &sk, i, bucket_leaves, entry_lo, 2, &mut taken,
            );
            swaps.extend(plan.swaps());
            plans.push(plan);
        }
        config.swaps = Some(Arc::new(swaps));
        let cache = BloomCache::new(&config, 10, false, false, false, false, false, None);

        for plan in &plans {
            let (result, ctx, _) = jit_bucketed_lookup(
                &config, plan, &sk, bucket_leaves, Some(&cache), None, None, None, false,
                false, true,
            );
            ctx.expect("deferred verify").verify();
            let p = plan.newest().leaf;
            let tail = u64::from((p + 1) % bucket_leaves != 0 && p + 1 < head);
            let later = last_bucket - plan.bucket;
            assert_eq!(
                result.absence_labels as u64,
                tail + later,
                "absence set is the bucket's tail plus one label per later bucket (p {p})"
            );
            assert_eq!(u64::from(result.vrf_count), 1 + later, "own π plus one per later bucket");
            let (lo, hi) = (plan.bucket * bucket_leaves, (plan.bucket + 1) * bucket_leaves);
            let label = sk.label(&bucket_alpha(&plan.id, plan.bucket)).0;
            let mut last: Option<u64> = None;
            for e in &plan.plants {
                assert!(e.leaf >= lo && e.leaf < hi, "plant outside its bucket");
                assert!(last.is_none_or(|q| e.leaf > q), "plants must advance");
                assert_eq!(e.label, label, "every plant in a bucket shares its label");
                last = Some(e.leaf);
            }
        }
    }

    /// `membership_base` (Figure 2's membership curves) is the `membership`
    /// proof plus one opening per level, and its verifier checks each
    /// opening against that level's own filter root. Two trees cover the
    /// three kinds of path filter: at m = 2^14 a 1024-leaf tree stays
    /// sparse all the way up; at m = 2^11 a 16384-leaf tree turns dense
    /// part way up and saturates at the root.
    #[test]
    fn membership_base_opens_every_level() {
        let seed: [u8; 32] = *blake3::hash(&7u64.to_be_bytes()).as_bytes();
        for (n, m) in [(1024u64, 14u32), (16384, 11)] {
            // Every node carries a filter: one tree, bucket = the tree.
            let config = VirtualForestConfig::new(n, 1, 0, m, T_K, T_LAM, n, seed, 0.0);
            let depth = n.trailing_zeros() as usize;
            let mut saw_saturated = false;
            for idx in [0u64, 1, n / 3, n - 1] {
                let (kt, _) = jit_membership_proof(&config, idx, None, true, false);
                let (base, ctx) = jit_membership_proof(&config, idx, None, true, true);
                // The non-deferred path verifies inside, and panics on failure.
                jit_membership_proof(&config, idx, None, false, true);

                let ctx = ctx.expect("deferred verify");
                let VerifyContext::Membership { proof, level_openings: Some(openings), .. } = &ctx
                else {
                    panic!("membership_base carries its level openings");
                };
                assert_eq!(openings.len(), depth, "one opening per level (n {n})");
                let opened: usize = openings.iter().map(|o| o.serialize().len()).sum();
                assert_eq!(
                    base.proof_bytes,
                    kt.proof_bytes + opened,
                    "the base proof is the membership proof plus its openings"
                );
                assert!(verify_level_openings(proof, openings, m, T_K, T_LAM));
                saw_saturated |= openings.iter().any(|o| o.targets.is_empty());

                // One opening short, two levels swapped, or another key's
                // bits: each fails.
                assert!(!verify_level_openings(proof, &openings[..depth - 1], m, T_K, T_LAM));
                let mut swapped = openings.clone();
                swapped.swap(0, 1);
                assert!(!verify_level_openings(proof, &swapped, m, T_K, T_LAM));
                let mut other = proof.clone();
                other.key = b"a label that is not in the tree".to_vec();
                assert!(!verify_level_openings(&other, openings, m, T_K, T_LAM));

                ctx.verify();
            }
            assert_eq!(saw_saturated, m == 11, "only the m = 2^11 tree saturates (n {n})");
        }
    }
}
