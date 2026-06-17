//! Bloom filter with sparse Bloom-Merkle tree and Merkle bit proofs.
//!
//! # Key types
//! - [`SimpleBloom`] — the Bloom filter itself
//! - [`BloomChunkProof`] — a Merkle proof for one bit
//! - [`verify_bloom_bit_set`] / [`verify_bloom_bit_zero`] — standalone verifiers
//! - [`reconstruct_bloom_root`] — Merkle path reconstruction (used by FMN verifiers)
//! - [`zero_subtree_hash`] — canonical hash for all-zero subtrees (Patricia shortcut)

use crate::{h, h2, ONE_SUBTREE_PREFIX, ZERO_SUBTREE_PREFIX};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Verify-timing counters (feature = "verify-timing")
// ---------------------------------------------------------------------------
//
// Thread-local accumulators incremented from hot-path verify primitives.
// The bench harness resets via `reset_verify_timing` before a call and reads
// via `snapshot_verify_timing` after, so individual primitives do NOT
// eprintln in their hot path (which would inflate timing 10–100×).

#[cfg(feature = "verify-timing")]
#[derive(Debug, Default, Clone, Copy)]
pub struct VerifyTimingSnapshot {
    pub vbm_calls: u64,
    pub vbm_total_us: u128,
    pub vbm_bithashes_us: u128,
    pub vbm_targetcheck_us: u128,
    pub vbm_reconstruct_us: u128,
    pub vbm_aux_total: u64,
    pub vbm_slots_total: u64,

    pub sm_calls: u64,
    pub sm_total_us: u128,
    pub sm_setup_us: u128,
    pub sm_loop_us: u128,
    pub sm_finalflush_us: u128,

    pub flush_iters: u64,
    pub reconstruct_frames: u64,

    pub leaf_bloom_calls: u64,
    pub leaf_bloom_us: u128,
}

#[cfg(feature = "verify-timing")]
thread_local! {
    pub(crate) static VBM_CALLS: std::cell::Cell<u64> = std::cell::Cell::new(0);
    pub(crate) static VBM_TOTAL_US: std::cell::Cell<u128> = std::cell::Cell::new(0);
    pub(crate) static VBM_BITHASHES_US: std::cell::Cell<u128> = std::cell::Cell::new(0);
    pub(crate) static VBM_TARGETCHECK_US: std::cell::Cell<u128> = std::cell::Cell::new(0);
    pub(crate) static VBM_RECONSTRUCT_US: std::cell::Cell<u128> = std::cell::Cell::new(0);
    pub(crate) static VBM_AUX_TOTAL: std::cell::Cell<u64> = std::cell::Cell::new(0);
    pub(crate) static VBM_SLOTS_TOTAL: std::cell::Cell<u64> = std::cell::Cell::new(0);

    pub(crate) static SM_CALLS: std::cell::Cell<u64> = std::cell::Cell::new(0);
    pub(crate) static SM_TOTAL_US: std::cell::Cell<u128> = std::cell::Cell::new(0);
    pub(crate) static SM_SETUP_US: std::cell::Cell<u128> = std::cell::Cell::new(0);
    pub(crate) static SM_LOOP_US: std::cell::Cell<u128> = std::cell::Cell::new(0);
    pub(crate) static SM_FINALFLUSH_US: std::cell::Cell<u128> = std::cell::Cell::new(0);

    pub(crate) static FLUSH_ITERS: std::cell::Cell<u64> = std::cell::Cell::new(0);
    pub(crate) static RECONSTRUCT_FRAMES: std::cell::Cell<u64> = std::cell::Cell::new(0);

    pub(crate) static LEAF_BLOOM_CALLS: std::cell::Cell<u64> = std::cell::Cell::new(0);
    pub(crate) static LEAF_BLOOM_US: std::cell::Cell<u128> = std::cell::Cell::new(0);
}

#[cfg(feature = "verify-timing")]
pub fn reset_verify_timing() {
    VBM_CALLS.with(|c| c.set(0));
    VBM_TOTAL_US.with(|c| c.set(0));
    VBM_BITHASHES_US.with(|c| c.set(0));
    VBM_TARGETCHECK_US.with(|c| c.set(0));
    VBM_RECONSTRUCT_US.with(|c| c.set(0));
    VBM_AUX_TOTAL.with(|c| c.set(0));
    VBM_SLOTS_TOTAL.with(|c| c.set(0));
    SM_CALLS.with(|c| c.set(0));
    SM_TOTAL_US.with(|c| c.set(0));
    SM_SETUP_US.with(|c| c.set(0));
    SM_LOOP_US.with(|c| c.set(0));
    SM_FINALFLUSH_US.with(|c| c.set(0));
    FLUSH_ITERS.with(|c| c.set(0));
    RECONSTRUCT_FRAMES.with(|c| c.set(0));
    LEAF_BLOOM_CALLS.with(|c| c.set(0));
    LEAF_BLOOM_US.with(|c| c.set(0));
}

#[cfg(feature = "verify-timing")]
pub fn snapshot_verify_timing() -> VerifyTimingSnapshot {
    VerifyTimingSnapshot {
        vbm_calls: VBM_CALLS.with(|c| c.get()),
        vbm_total_us: VBM_TOTAL_US.with(|c| c.get()),
        vbm_bithashes_us: VBM_BITHASHES_US.with(|c| c.get()),
        vbm_targetcheck_us: VBM_TARGETCHECK_US.with(|c| c.get()),
        vbm_reconstruct_us: VBM_RECONSTRUCT_US.with(|c| c.get()),
        vbm_aux_total: VBM_AUX_TOTAL.with(|c| c.get()),
        vbm_slots_total: VBM_SLOTS_TOTAL.with(|c| c.get()),
        sm_calls: SM_CALLS.with(|c| c.get()),
        sm_total_us: SM_TOTAL_US.with(|c| c.get()),
        sm_setup_us: SM_SETUP_US.with(|c| c.get()),
        sm_loop_us: SM_LOOP_US.with(|c| c.get()),
        sm_finalflush_us: SM_FINALFLUSH_US.with(|c| c.get()),
        flush_iters: FLUSH_ITERS.with(|c| c.get()),
        reconstruct_frames: RECONSTRUCT_FRAMES.with(|c| c.get()),
        leaf_bloom_calls: LEAF_BLOOM_CALLS.with(|c| c.get()),
        leaf_bloom_us: LEAF_BLOOM_US.with(|c| c.get()),
    }
}

// ---------------------------------------------------------------------------
// Zero-subtree hash (Patricia optimisation)
// ---------------------------------------------------------------------------

/// Tree heights are bounded by the bloom's chunk count (≤ 2^m / lam ≤ 2^32),
/// so the height arg to `zero_subtree_hash` / `one_subtree_hash` fits in
/// `0..=32`. We size the lookup table generously to 64 to be safe.
const ZERO_ONE_TABLE_SIZE: usize = 64;

/// Lock-free zero-subtree-hash table, populated once on first access.
/// Replaces an earlier `Mutex<HashMap<u32, [u8;32]>>` which was a global
/// serialization point — under 64-core concurrent calls (e.g. from
/// `sparse_merkle_streaming` in `DeepCache::build`), the mutex turned
/// per-call cost from ~50 ns to ~10 μs and dominated wall time.
static ZERO_TABLE: OnceLock<[[u8; 32]; ZERO_ONE_TABLE_SIZE]> = OnceLock::new();

fn zero_table() -> &'static [[u8; 32]; ZERO_ONE_TABLE_SIZE] {
    ZERO_TABLE.get_or_init(|| {
        let mut arr = [[0u8; 32]; ZERO_ONE_TABLE_SIZE];
        for h in 0..ZERO_ONE_TABLE_SIZE {
            arr[h] = h2(&[ZERO_SUBTREE_PREFIX], &(h as u32).to_be_bytes());
        }
        arr
    })
}

/// Same fix for the per-leaf-chunk-size zero-leaf table. In practice
/// `lam` is fixed across a run, so this is a 1-entry warm cache after
/// the first call; but the previous Mutex was on the hot path too.
static ZERO_LEAF_CACHE: OnceLock<Mutex<HashMap<usize, [u8; 32]>>> = OnceLock::new();

/// Canonical hash for an all-zero Bloom-Merkle subtree at the given height.
///
/// `height = log₂(num_chunks_in_subtree)`.  Different heights produce different
/// hashes, preventing second-preimage substitution across tree levels.
///
/// Formula (matches Python):
/// `blake3(ZERO_SUBTREE_PREFIX || height.to_be_bytes::<4>())`
pub fn zero_subtree_hash(height: u32) -> [u8; 32] {
    debug_assert!(
        (height as usize) < ZERO_ONE_TABLE_SIZE,
        "zero_subtree_hash height {} >= table size {}; raise ZERO_ONE_TABLE_SIZE",
        height,
        ZERO_ONE_TABLE_SIZE,
    );
    zero_table()[height as usize]
}

/// Canonical value for an all-zero Bloom-Merkle **leaf** chunk.
///
/// For chunk_byte_len == 32 (LAM=256), returns raw zero bytes (no hash).
/// For other sizes, returns `blake3(zeros)`.
fn zero_leaf_hash(chunk_byte_len: usize) -> [u8; 32] {
    if chunk_byte_len == 32 {
        return [0u8; 32];
    }
    let cache = ZERO_LEAF_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = cache.lock().unwrap();
    if let Some(&v) = map.get(&chunk_byte_len) {
        return v;
    }
    let zeros = vec![0u8; chunk_byte_len];
    let result = h(&zeros);
    map.insert(chunk_byte_len, result);
    result
}

// ---------------------------------------------------------------------------
// One-subtree hash (Patricia optimisation for saturated filters)
// ---------------------------------------------------------------------------

/// Lock-free one-subtree-hash table — same rationale as `ZERO_TABLE`.
static ONE_TABLE: OnceLock<[[u8; 32]; ZERO_ONE_TABLE_SIZE]> = OnceLock::new();

fn one_table() -> &'static [[u8; 32]; ZERO_ONE_TABLE_SIZE] {
    ONE_TABLE.get_or_init(|| {
        let mut arr = [[0u8; 32]; ZERO_ONE_TABLE_SIZE];
        for h in 0..ZERO_ONE_TABLE_SIZE {
            arr[h] = h2(&[ONE_SUBTREE_PREFIX], &(h as u32).to_be_bytes());
        }
        arr
    })
}

/// Canonical hash for an all-one Bloom-Merkle subtree at the given height.
///
/// Mirrors [`zero_subtree_hash`] for saturated subtrees.
/// `height = log₂(num_chunks_in_subtree)`.
///
/// Formula: `blake3(ONE_SUBTREE_PREFIX || height.to_be_bytes::<4>())`
pub fn one_subtree_hash(height: u32) -> [u8; 32] {
    debug_assert!(
        (height as usize) < ZERO_ONE_TABLE_SIZE,
        "one_subtree_hash height {} >= table size {}; raise ZERO_ONE_TABLE_SIZE",
        height,
        ZERO_ONE_TABLE_SIZE,
    );
    one_table()[height as usize]
}

// ---------------------------------------------------------------------------
// Streaming sparse Merkle tree builder (bottom-up, left-to-right)
// ---------------------------------------------------------------------------

/// Compute the Bloom Merkle hash for chunks `[chunk_lo, chunk_hi)` from sorted
/// set-bit indices using a single left-to-right pass with a stack-based
/// bottom-up tree build.  All indices must fall within the bit range
/// `[chunk_lo * lam, chunk_hi * lam)`.
fn sparse_merkle_streaming(
    indices: &[u32],
    chunk_lo: usize,
    chunk_hi: usize,
    chunk_byte_len: usize,
    lam: usize,
) -> [u8; 32] {
    #[cfg(feature = "verify-timing")]
    let t_total = std::time::Instant::now();
    #[cfg(feature = "verify-timing")]
    let t_setup = std::time::Instant::now();

    let num_chunks = chunk_hi - chunk_lo;
    let tree_height = num_chunks.trailing_zeros();

    if indices.is_empty() {
        #[cfg(feature = "verify-timing")]
        {
            SM_CALLS.with(|c| c.set(c.get() + 1));
            SM_TOTAL_US.with(|c| c.set(c.get() + t_total.elapsed().as_micros()));
        }
        return zero_subtree_hash(tree_height);
    }

    let mut stack: Vec<([u8; 32], u32)> = Vec::with_capacity(tree_height as usize + 1);
    let mut next_chunk: usize = chunk_lo;
    let mut cur_chunk_idx: usize = usize::MAX;
    let mut chunk_buf = vec![0u8; chunk_byte_len];

    let mut it = indices.iter().peekable();
    #[cfg(feature = "verify-timing")]
    let t_setup_us = t_setup.elapsed().as_micros();
    #[cfg(feature = "verify-timing")]
    let t_loop = std::time::Instant::now();

    loop {
        let next_set_chunk = it.peek().map(|&&idx| idx as usize / lam);

        // Finalize current chunk if we've moved past it.
        if cur_chunk_idx != usize::MAX
            && (next_set_chunk.is_none() || next_set_chunk.unwrap() != cur_chunk_idx)
        {
            flush_zeros_streaming(&mut stack, next_chunk, cur_chunk_idx, chunk_byte_len);
            let leaf_hash = if chunk_byte_len == 32 {
                chunk_buf.as_slice().try_into().unwrap()
            } else {
                h(&chunk_buf)
            };
            stack_push_and_merge(&mut stack, leaf_hash, 0);
            next_chunk = cur_chunk_idx + 1;
            cur_chunk_idx = usize::MAX;
            chunk_buf.fill(0);
        }

        match it.peek() {
            None => break,
            Some(&&idx) => {
                let ci = idx as usize / lam;
                if cur_chunk_idx == usize::MAX {
                    cur_chunk_idx = ci;
                }
                let bit_in_chunk = idx as usize % lam;
                chunk_buf[bit_in_chunk / 8] |= 1 << (bit_in_chunk % 8);
                it.next();
            }
        }
    }
    #[cfg(feature = "verify-timing")]
    let t_loop_us = t_loop.elapsed().as_micros();

    #[cfg(feature = "verify-timing")]
    let t_ff = std::time::Instant::now();
    flush_zeros_streaming(&mut stack, next_chunk, chunk_hi, chunk_byte_len);
    #[cfg(feature = "verify-timing")]
    let t_final_flush_us = t_ff.elapsed().as_micros();

    debug_assert_eq!(stack.len(), 1);
    debug_assert_eq!(stack[0].1, tree_height);

    #[cfg(feature = "verify-timing")]
    {
        SM_CALLS.with(|c| c.set(c.get() + 1));
        SM_TOTAL_US.with(|c| c.set(c.get() + t_total.elapsed().as_micros()));
        SM_SETUP_US.with(|c| c.set(c.get() + t_setup_us));
        SM_LOOP_US.with(|c| c.set(c.get() + t_loop_us));
        SM_FINALFLUSH_US.with(|c| c.set(c.get() + t_final_flush_us));
    }

    stack[0].0
}

/// Flush zero chunks for the range `[from, to)` by decomposing into maximal
/// power-of-2 aligned blocks, using `zero_subtree_hash` for each.
fn flush_zeros_streaming(
    stack: &mut Vec<([u8; 32], u32)>,
    mut from: usize,
    to: usize,
    chunk_byte_len: usize,
) {
    while from < to {
        #[cfg(feature = "verify-timing")]
        FLUSH_ITERS.with(|c| c.set(c.get() + 1));
        let remaining = to - from;
        let align_bits = if from == 0 { 32 } else { from.trailing_zeros() };
        let size_bits = remaining.ilog2();
        let height = align_bits.min(size_bits);
        let block_size = 1usize << height;
        let zh = if block_size == 1 {
            zero_leaf_hash(chunk_byte_len)
        } else {
            zero_subtree_hash(height)
        };
        stack_push_and_merge(stack, zh, height);
        from += block_size;
    }
}

/// Push a hash at the given height, then merge while the top two entries
/// share the same height (combining siblings into their parent).
fn stack_push_and_merge(stack: &mut Vec<([u8; 32], u32)>, hash: [u8; 32], height: u32) {
    stack.push((hash, height));
    while stack.len() >= 2 {
        let len = stack.len();
        if stack[len - 1].1 == stack[len - 2].1 {
            let (right, rh) = stack.pop().unwrap();
            let (left, _) = stack.pop().unwrap();
            stack.push((h2(&left, &right), rh + 1));
        } else {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Sparse combine
// ---------------------------------------------------------------------------

/// OR-combine two sorted, deduplicated index lists into a single sorted,
/// deduplicated list.  Runs in O(|a| + |b|).
pub fn combine_or_sparse(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut result = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        use std::cmp::Ordering;
        match a[i].cmp(&b[j]) {
            Ordering::Less => {
                result.push(a[i]);
                i += 1;
            }
            Ordering::Greater => {
                result.push(b[j]);
                j += 1;
            }
            Ordering::Equal => {
                result.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    result.extend_from_slice(&a[i..]);
    result.extend_from_slice(&b[j..]);
    result
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

#[derive(Debug, Error, PartialEq, Eq)]
pub enum BloomError {
    #[error("key not in filter — cannot prove bit set")]
    KeyNotInFilter,
    #[error("all k bits are set — false positive, cannot prove non-membership")]
    FalsePositive,
    #[error("deserialization error: {0}")]
    DeserializationError(String),
}

// ---------------------------------------------------------------------------
// BloomChunkProof
// ---------------------------------------------------------------------------

/// Proof that a specific bit in a Bloom filter has a specific value,
/// backed by a Merkle path over the filter's chunks.
///
/// `proof_start_height` implements Patricia shortcuts when `chunk_bytes`
/// is empty: the anchor hash is inferred from proof context (bit-zero
/// proofs use `zero_subtree_hash`, bit-set proofs use `one_subtree_hash`).
///
/// Wire format (all integers big-endian):
/// ```text
/// chunk_index        : u32  (4 bytes)
/// bit_position       : u16  (2 bytes)
/// chunk_len          : u16  (2 bytes)
/// proof_start_height : u16  (2 bytes)
/// chunk_bytes        : [u8; chunk_len]
/// path_len           : u16  (2 bytes)
/// per step           : [u8; 32] sibling_hash + u8 i_am_left
/// ```
///
/// The anchor type is inferred from context:
/// - `chunk_bytes` non-empty → leaf anchor (hash of chunk data).
/// - `chunk_bytes` empty + bit-zero proof → all-zero subtree anchor.
/// - `chunk_bytes` empty + bit-set proof → all-one subtree anchor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloomChunkProof {
    /// Index of the target chunk (leaf index in the Bloom Merkle tree).
    pub chunk_index: u32,
    /// Raw bytes of the target chunk; empty for subtree-anchor proofs.
    pub chunk_bytes: Vec<u8>,
    /// Bit position within the chunk (0..lam-1).
    pub bit_position: u16,
    /// `(sibling_hash, i_am_left)` in **leaf→root** order.
    pub path: Vec<([u8; 32], bool)>,
    /// Height of the subtree anchor; 0 for standard leaf-level proofs.
    pub proof_start_height: u16,
}

impl BloomChunkProof {
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf =
            Vec::with_capacity(10 + self.chunk_bytes.len() + 2 + self.path.len() * 33);
        buf.extend_from_slice(&self.chunk_index.to_be_bytes()); // 4
        buf.extend_from_slice(&self.bit_position.to_be_bytes()); // 2
        buf.extend_from_slice(&(self.chunk_bytes.len() as u16).to_be_bytes()); // 2
        buf.extend_from_slice(&self.proof_start_height.to_be_bytes()); // 2
        buf.extend_from_slice(&self.chunk_bytes);
        buf.extend_from_slice(&(self.path.len() as u16).to_be_bytes()); // 2
        for (sibling, i_am_left) in &self.path {
            buf.extend_from_slice(sibling);
            buf.push(u8::from(*i_am_left));
        }
        buf
    }

    /// Deserialize from `data[offset..]`.  Returns `(proof, new_offset)`.
    pub fn deserialize(data: &[u8], offset: usize) -> Result<(Self, usize), BloomError> {
        if data.len() < offset + 10 {
            return Err(BloomError::DeserializationError("header too short".into()));
        }
        let chunk_index =
            u32::from_be_bytes(data[offset..offset + 4].try_into().unwrap());
        let bit_position =
            u16::from_be_bytes(data[offset + 4..offset + 6].try_into().unwrap());
        let chunk_len =
            u16::from_be_bytes(data[offset + 6..offset + 8].try_into().unwrap()) as usize;
        let proof_start_height =
            u16::from_be_bytes(data[offset + 8..offset + 10].try_into().unwrap());
        let mut off = offset + 10;

        if data.len() < off + chunk_len {
            return Err(BloomError::DeserializationError("chunk_bytes truncated".into()));
        }
        let chunk_bytes = data[off..off + chunk_len].to_vec();
        off += chunk_len;

        if data.len() < off + 2 {
            return Err(BloomError::DeserializationError("path_len truncated".into()));
        }
        let path_len =
            u16::from_be_bytes(data[off..off + 2].try_into().unwrap()) as usize;
        off += 2;

        let mut path = Vec::with_capacity(path_len);
        for _ in 0..path_len {
            if data.len() < off + 33 {
                return Err(BloomError::DeserializationError(
                    "path step truncated".into(),
                ));
            }
            let sibling: [u8; 32] = data[off..off + 32].try_into().unwrap();
            let i_am_left = data[off + 32] != 0;
            path.push((sibling, i_am_left));
            off += 33;
        }

        Ok((
            BloomChunkProof {
                chunk_index,
                chunk_bytes,
                bit_position,
                path,
                proof_start_height,
            },
            off,
        ))
    }
}

// ---------------------------------------------------------------------------
// BloomMultiProof
// ---------------------------------------------------------------------------

/// Combined multi-target Bloom Merkle proof.
///
/// Proves that k bit positions are simultaneously set in the Bloom filter,
/// using a single deduplicated Merkle proof instead of k independent
/// `BloomChunkProof`s.  Auxiliary sibling hashes are listed in DFS traversal
/// order (the order a top-down verifier would consume them).
///
/// One slot in a multi-proof's DFS-ordered target stream.
///
/// A `Raw` slot is the leaf-level chunk bytes for a single chunk that
/// contains at least one target bit — the verifier hashes the bytes
/// and walks back up via `aux_hashes`.
///
/// A Patricia slot (`AllOne` / `AllZero`) covers a uniformly-saturated
/// (or uniformly-empty) `2^height`-chunk-aligned subtree starting at
/// `start_chunk`.  All targets whose `chunk_index` falls in
/// `[start_chunk, start_chunk + 2^height)` are vacuously satisfied —
/// the subtree's hash is `one_subtree_hash(height)` /
/// `zero_subtree_hash(height)` and the verifier consumes no
/// `aux_hashes` inside it.  This mirrors the Patricia shortcut already
/// applied by `merkleize_with_mode`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MultiSlot {
    /// Single-chunk leaf — `bytes.len() == lam/8`.
    Raw     { start_chunk: u32, bytes: Vec<u8> },
    /// `2^height`-chunk subtree, all-`0xFF`.  Targets inside are
    /// vacuously bit-set; subtree hash = `one_subtree_hash(height)`.
    AllOne  { start_chunk: u32, height: u8 },
    /// `2^height`-chunk subtree, all-`0x00`.  Targets inside are
    /// vacuously bit-zero; subtree hash = `zero_subtree_hash(height)`.
    /// Reserved for future multi-target zero proofs; current callers
    /// never emit this variant.
    AllZero { start_chunk: u32, height: u8 },
}

const MULTI_SLOT_TAG_RAW:      u8 = 0;
const MULTI_SLOT_TAG_ALL_ONE:  u8 = 1;
const MULTI_SLOT_TAG_ALL_ZERO: u8 = 2;

impl MultiSlot {
    fn start_chunk(&self) -> u32 {
        match *self {
            MultiSlot::Raw     { start_chunk, .. } => start_chunk,
            MultiSlot::AllOne  { start_chunk, .. } => start_chunk,
            MultiSlot::AllZero { start_chunk, .. } => start_chunk,
        }
    }

    /// Number of chunks this slot spans (1 for Raw, `2^height` for Patricia).
    fn span_chunks(&self) -> u32 {
        match *self {
            MultiSlot::Raw     { .. } => 1,
            MultiSlot::AllOne  { height, .. } => 1u32 << height,
            MultiSlot::AllZero { height, .. } => 1u32 << height,
        }
    }
}

/// Wire format (all integers big-endian):
/// ```text
/// num_targets       : u8
/// per target        : chunk_index (u32) + bit_position (u16)   = 6 bytes each
/// num_slots         : u8
/// per slot          : start_chunk (u32) + tag (u8) + body
///                     tag = 0 (Raw)     → chunk_len (u16) + chunk_bytes
///                     tag = 1 (AllOne)  → height (u8)
///                     tag = 2 (AllZero) → height (u8)
/// num_aux_hashes    : u16
/// per aux hash      : [u8; 32]
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloomMultiProof {
    /// `(chunk_index, bit_position)` for each of the k hash targets,
    /// sorted by `chunk_index` (ties broken by `bit_position`).
    pub targets: Vec<(u32, u16)>,
    /// Slots in DFS order.  Each slot covers ≥1 target chunk; Patricia
    /// slots cover all targets falling in their saturated/empty range.
    pub slots: Vec<MultiSlot>,
    /// Auxiliary sibling hashes consumed in DFS traversal order.
    pub aux_hashes: Vec<[u8; 32]>,
}

impl BloomMultiProof {
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.push(self.targets.len() as u8);
        for &(ci, bp) in &self.targets {
            buf.extend_from_slice(&ci.to_be_bytes());
            buf.extend_from_slice(&bp.to_be_bytes());
        }
        buf.push(self.slots.len() as u8);
        for slot in &self.slots {
            buf.extend_from_slice(&slot.start_chunk().to_be_bytes());
            match slot {
                MultiSlot::Raw { bytes, .. } => {
                    buf.push(MULTI_SLOT_TAG_RAW);
                    buf.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
                    buf.extend_from_slice(bytes);
                }
                MultiSlot::AllOne { height, .. } => {
                    buf.push(MULTI_SLOT_TAG_ALL_ONE);
                    buf.push(*height);
                }
                MultiSlot::AllZero { height, .. } => {
                    buf.push(MULTI_SLOT_TAG_ALL_ZERO);
                    buf.push(*height);
                }
            }
        }
        buf.extend_from_slice(&(self.aux_hashes.len() as u16).to_be_bytes());
        for h in &self.aux_hashes {
            buf.extend_from_slice(h);
        }
        buf
    }

    /// Deserialize from `data[offset..]`.  Returns `(proof, new_offset)`.
    pub fn deserialize(data: &[u8], offset: usize) -> Result<(Self, usize), BloomError> {
        let mut off = offset;
        if data.len() < off + 1 {
            return Err(BloomError::DeserializationError(
                "BloomMultiProof: num_targets truncated".into(),
            ));
        }
        let num_targets = data[off] as usize;
        off += 1;

        let mut targets = Vec::with_capacity(num_targets);
        for _ in 0..num_targets {
            if data.len() < off + 6 {
                return Err(BloomError::DeserializationError(
                    "BloomMultiProof: target truncated".into(),
                ));
            }
            let ci = u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
            let bp = u16::from_be_bytes(data[off + 4..off + 6].try_into().unwrap());
            targets.push((ci, bp));
            off += 6;
        }

        if data.len() < off + 1 {
            return Err(BloomError::DeserializationError(
                "BloomMultiProof: num_slots truncated".into(),
            ));
        }
        let num_slots = data[off] as usize;
        off += 1;

        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            if data.len() < off + 5 {
                return Err(BloomError::DeserializationError(
                    "BloomMultiProof: slot header truncated".into(),
                ));
            }
            let start_chunk = u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
            let tag = data[off + 4];
            off += 5;
            let slot = match tag {
                MULTI_SLOT_TAG_RAW => {
                    if data.len() < off + 2 {
                        return Err(BloomError::DeserializationError(
                            "BloomMultiProof: slot chunk_len truncated".into(),
                        ));
                    }
                    let clen = u16::from_be_bytes(data[off..off + 2].try_into().unwrap()) as usize;
                    off += 2;
                    if data.len() < off + clen {
                        return Err(BloomError::DeserializationError(
                            "BloomMultiProof: slot chunk_bytes truncated".into(),
                        ));
                    }
                    let bytes = data[off..off + clen].to_vec();
                    off += clen;
                    MultiSlot::Raw { start_chunk, bytes }
                }
                MULTI_SLOT_TAG_ALL_ONE | MULTI_SLOT_TAG_ALL_ZERO => {
                    if data.len() < off + 1 {
                        return Err(BloomError::DeserializationError(
                            "BloomMultiProof: slot height truncated".into(),
                        ));
                    }
                    let height = data[off];
                    off += 1;
                    if tag == MULTI_SLOT_TAG_ALL_ONE {
                        MultiSlot::AllOne { start_chunk, height }
                    } else {
                        MultiSlot::AllZero { start_chunk, height }
                    }
                }
                _ => return Err(BloomError::DeserializationError(
                    format!("BloomMultiProof: unknown slot tag {tag}"),
                )),
            };
            slots.push(slot);
        }

        if data.len() < off + 2 {
            return Err(BloomError::DeserializationError(
                "BloomMultiProof: num_aux truncated".into(),
            ));
        }
        let num_aux =
            u16::from_be_bytes(data[off..off + 2].try_into().unwrap()) as usize;
        off += 2;

        let mut aux_hashes = Vec::with_capacity(num_aux);
        for _ in 0..num_aux {
            if data.len() < off + 32 {
                return Err(BloomError::DeserializationError(
                    "BloomMultiProof: aux_hash truncated".into(),
                ));
            }
            aux_hashes.push(data[off..off + 32].try_into().unwrap());
            off += 32;
        }

        Ok((BloomMultiProof { targets, slots, aux_hashes }, off))
    }
}

// ---------------------------------------------------------------------------
// SimpleBloom
// ---------------------------------------------------------------------------

/// Bloom filter with Merklized bits for efficient zero/membership proofs.
///
/// Parameters:
/// - `m`: log₂ of filter size → `2^m` bits total
/// - `k`: number of hash functions
/// - `lam`: chunk size in bits (power of 2, ≥ 8, must divide `2^m`)
#[derive(Clone)]
pub struct SimpleBloom {
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    /// Raw bit array: `2^m / 8` bytes, LSB-first within each byte.
    pub bits: Vec<u8>,
    num_chunks: usize,     // 2^m / lam  (always a power of 2)
    chunk_byte_len: usize, // lam / 8
}

impl SimpleBloom {
    /// Create a new all-zero Bloom filter.
    ///
    /// Panics if `lam` is not a power of 2, is < 8, or doesn't divide `2^m`.
    pub fn new(m: u32, k: u32, lam: u32) -> Self {
        assert!(
            lam >= 8 && lam.is_power_of_two(),
            "lam must be a power of 2 and ≥ 8 bits"
        );
        assert!(
            (1usize << m) % lam as usize == 0,
            "lam must divide 2^m"
        );
        assert!(m <= 63, "m must be ≤ 63");
        let total_bits = 1usize << m;
        let num_chunks = total_bits / lam as usize;
        let chunk_byte_len = lam as usize / 8;
        SimpleBloom {
            m,
            k,
            lam,
            bits: vec![0u8; total_bits / 8],
            num_chunks,
            chunk_byte_len,
        }
    }

    // ------------------------------------------------------------------
    // Core Bloom operations
    // ------------------------------------------------------------------

    /// Compute the `k` bit positions for `key`.
    ///
    /// Computes `[int.from_bytes(h(i.to_bytes(2,"big") + key), "big") % 2^m  for i in range(k)]`.
    ///
    /// No domain-separation prefix: the 2-byte big-endian counter is prepended directly.
    fn hashes(&self, key: &[u8]) -> Vec<usize> {
        bloom_hashes(key, self.m, self.k)
    }

    pub fn add(&mut self, key: &[u8]) {
        for bit_pos in self.hashes(key) {
            self.bits[bit_pos / 8] |= 1 << (bit_pos % 8);
        }
    }

    pub fn contains(&self, key: &[u8]) -> bool {
        self.hashes(key)
            .iter()
            .all(|&bit_pos| (self.bits[bit_pos / 8] >> (bit_pos % 8)) & 1 == 1)
    }

    /// OR-combine two filters with identical `(m, k, lam)`.
    pub fn combine_or(&self, other: &SimpleBloom) -> SimpleBloom {
        assert_eq!(
            (self.m, self.k, self.lam),
            (other.m, other.k, other.lam),
            "combine_or: parameter mismatch"
        );
        let mut result = SimpleBloom::new(self.m, self.k, self.lam);
        for ((r, &a), &b) in result
            .bits
            .iter_mut()
            .zip(self.bits.iter())
            .zip(other.bits.iter())
        {
            *r = a | b;
        }
        result
    }

    /// Return the raw bit array.
    pub fn raw_bytes(&self) -> &[u8] {
        &self.bits
    }

    /// Extract the indices of all set bits.
    ///
    /// Suitable for space-efficient caching of sparse filters: a filter with
    /// N inserted keys and k hash functions has at most N×k set bits, so the
    /// sparse representation costs `N×k×4` bytes vs `2^m / 8` bytes for the
    /// full array.  For the paper parameters (m=20, k=2) the crossover is at
    /// N ≈ 16 384 inserted keys.
    pub fn to_sparse(&self) -> Vec<u32> {
        let mut result = Vec::new();
        for (byte_idx, &byte) in self.bits.iter().enumerate() {
            for bit_idx in 0..8u32 {
                if (byte >> bit_idx) & 1 != 0 {
                    result.push(byte_idx as u32 * 8 + bit_idx);
                }
            }
        }
        result
    }

    /// Reconstruct a `SimpleBloom` from a list of set-bit indices produced by
    /// [`to_sparse`].
    pub fn from_sparse(indices: &[u32], m: u32, k: u32, lam: u32) -> Self {
        let mut bf = Self::new(m, k, lam);
        for &idx in indices {
            bf.bits[idx as usize / 8] |= 1 << (idx as usize % 8);
        }
        bf
    }

    /// Reconstruct a `SimpleBloom` from a raw bit array (e.g. after
    /// decompression).  The caller must supply a byte slice of exactly
    /// `2^m / 8` bytes.
    pub fn from_bits(bits: Vec<u8>, m: u32, k: u32, lam: u32) -> Self {
        let mut bf = Self::new(m, k, lam);
        bf.bits = bits;
        bf
    }

    // ------------------------------------------------------------------
    // Bloom Merkle tree (sparse / Patricia variant)
    // ------------------------------------------------------------------

    /// Recursively compute the Bloom Merkle hash for chunks `[chunk_lo, chunk_hi)`.
    ///
    /// **Patricia optimisation**: an all-zero or all-one internal subtree of `n`
    /// chunks is collapsed to `zero_subtree_hash(log₂ n)` or
    /// `one_subtree_hash(log₂ n)` — a single Blake3 call — rather than recursing.
    /// Leaf nodes (single chunk) use raw bytes when chunk_byte_len == 32,
    /// otherwise `blake3(chunk_bytes)`.
    fn sparse_chunk_hash(&self, chunk_lo: usize, chunk_hi: usize, use_all_one: bool) -> [u8; 32] {
        let n = chunk_hi - chunk_lo;
        let byte_lo = chunk_lo * self.chunk_byte_len;
        let byte_hi = chunk_hi * self.chunk_byte_len;

        if n == 1 {
            return if self.chunk_byte_len == 32 {
                self.bits[byte_lo..byte_hi].try_into().unwrap()
            } else {
                h(&self.bits[byte_lo..byte_hi])
            };
        }

        // Internal node: short-circuit on uniform range.
        if use_all_one {
            if self.bits[byte_lo..byte_hi].iter().all(|&b| b == 0xFF) {
                return one_subtree_hash(n.trailing_zeros());
            }
        } else {
            if self.bits[byte_lo..byte_hi].iter().all(|&b| b == 0) {
                return zero_subtree_hash(n.trailing_zeros());
            }
        }

        let mid = chunk_lo + n / 2;
        let left = self.sparse_chunk_hash(chunk_lo, mid, use_all_one);
        let right = self.sparse_chunk_hash(mid, chunk_hi, use_all_one);
        h2(&left, &right)
    }

    /// Compute the Bloom Merkle root — the committed digest of all chunks.
    pub fn merkleize(&self) -> [u8; 32] {
        self.sparse_chunk_hash(0, self.num_chunks, false)
    }

    /// Compute the Bloom Merkle root with an explicit patricia mode.
    pub fn merkleize_with_mode(&self, use_all_one: bool) -> [u8; 32] {
        self.sparse_chunk_hash(0, self.num_chunks, use_all_one)
    }

    // ------------------------------------------------------------------
    // Layer cache (depth-2 quarter hashes)
    // ------------------------------------------------------------------

    /// Compute the 4 hashes at depth 2 of the bloom Merkle tree (the 4
    /// quarter-subtrees).  Returns `None` if `num_chunks < 4`.
    pub fn compute_layer_cache(&self) -> Option<[[u8; 32]; 4]> {
        self.compute_layer_cache_with_mode(false)
    }

    /// Compute layer cache with an explicit patricia mode.
    pub fn compute_layer_cache_with_mode(&self, use_all_one: bool) -> Option<[[u8; 32]; 4]> {
        if self.num_chunks < 4 {
            return None;
        }
        let q = self.num_chunks / 4;
        Some([
            self.sparse_chunk_hash(0, q, use_all_one),
            self.sparse_chunk_hash(q, 2 * q, use_all_one),
            self.sparse_chunk_hash(2 * q, 3 * q, use_all_one),
            self.sparse_chunk_hash(3 * q, self.num_chunks, use_all_one),
        ])
    }

    /// Compute layer cache from sparse bit indices (no dense allocation).
    ///
    /// Returns `None` if `num_chunks < 4`.
    pub fn compute_layer_cache_sparse(
        indices: &[u32], m: u32, _k: u32, lam: u32,
    ) -> Option<[[u8; 32]; 4]> {
        let total_bits = 1usize << m;
        let num_chunks = total_bits / lam as usize;
        if num_chunks < 4 {
            return None;
        }
        let chunk_byte_len = lam as usize / 8;
        let q = num_chunks / 4;

        // Partition indices into four quarter ranges by chunk index.
        let boundaries = [0, q, 2 * q, 3 * q, num_chunks];
        let mut result = [[0u8; 32]; 4];
        for quarter in 0..4 {
            let chunk_lo = boundaries[quarter];
            let chunk_hi = boundaries[quarter + 1];
            let bit_lo = (chunk_lo * lam as usize) as u32;
            let bit_hi = (chunk_hi * lam as usize) as u32;
            let start = indices.partition_point(|&v| v < bit_lo);
            let end = indices.partition_point(|&v| v < bit_hi);
            result[quarter] = sparse_merkle_streaming(
                &indices[start..end],
                chunk_lo,
                chunk_hi,
                chunk_byte_len,
                lam as usize,
            );
        }
        Some(result)
    }

    // ------------------------------------------------------------------
    // Deep chunk-tree cache (multi-level)
    //
    // The 4-quarter `compute_layer_cache_with_mode` only short-circuits the
    // top 2 levels of the chunk merkle tree. For chunk-proof generation
    // against a 2^m-bit bloom, the remaining sibling subtree hashes
    // dominate runtime (~131K `h2` calls per proof at m=27).
    //
    // The "deep" cache stores all internal hashes for subtrees of size
    // >= 2^leaf_skip_levels chunks, in level-major layout: level d (root
    // at depth 0) has 2^d entries at flat offset 2^d - 1. With
    // `leaf_skip_levels=5`, 32K hashes per entry (~1 MB) covers every
    // sibling above 32 chunks; only the bottom 5 sibling levels (sizes
    // 1..16 chunks, ≤ 31 `h2` total) recurse on the bloom. ~4000× fewer
    // hashes per chunk-proof at the same memory footprint as the bloom's
    // own layer cache.
    // ------------------------------------------------------------------

    /// Compute the deep chunk-tree cache. Stores all internal hashes for
    /// subtrees of size `>= 2^leaf_skip_levels` chunks. Level `d` (root at
    /// depth 0) has `2^d` entries at flat offset `2^d - 1`.
    ///
    /// `leaf_skip_levels` is silently clamped to `log2(num_chunks)` so very
    /// small trees still work (cache will hold just the root).
    pub fn compute_chunk_tree_cache_with_mode(
        &self,
        use_all_one: bool,
        leaf_skip_levels: u32,
    ) -> Vec<[u8; 32]> {
        let l = (self.num_chunks as u64).trailing_zeros();
        let effective_skip = leaf_skip_levels.min(l);
        let max_cached_depth = l - effective_skip;
        let total_entries = (1usize << (max_cached_depth + 1)) - 1;
        let mut cache = vec![[0u8; 32]; total_entries];

        // Bottom level: each entry covers 2^effective_skip chunks.
        // Fall back to the existing recursive helper for these.
        let bottom_count = 1usize << max_cached_depth;
        let bottom_chunk_size = 1usize << effective_skip;
        let bottom_offset = (1usize << max_cached_depth) - 1;
        for i in 0..bottom_count {
            let chunk_lo = i * bottom_chunk_size;
            let chunk_hi = chunk_lo + bottom_chunk_size;
            cache[bottom_offset + i] = self.sparse_chunk_hash(chunk_lo, chunk_hi, use_all_one);
        }

        // Upper levels: bottom-up. Patricia check at each parent because
        // h2(canon_left, canon_right) != canon_parent in general; matching
        // sparse_chunk_hash semantics requires the uniform-range check.
        let sentinel: u8 = if use_all_one { 0xFF } else { 0x00 };
        for d in (0..max_cached_depth).rev() {
            let count = 1usize << d;
            let offset = (1usize << d) - 1;
            let child_offset = (1usize << (d + 1)) - 1;
            // Subtree size in chunks at this depth:
            // depth 0 → num_chunks; depth max → 2^effective_skip.
            let subtree_chunks = 1usize << (effective_skip + (max_cached_depth - d));
            let chunk_byte_len = self.chunk_byte_len;
            for i in 0..count {
                let chunk_lo = i * subtree_chunks;
                let byte_lo = chunk_lo * chunk_byte_len;
                let byte_hi = byte_lo + subtree_chunks * chunk_byte_len;
                if self.bits[byte_lo..byte_hi].iter().all(|&b| b == sentinel) {
                    let height = subtree_chunks.trailing_zeros();
                    cache[offset + i] = if use_all_one {
                        one_subtree_hash(height)
                    } else {
                        zero_subtree_hash(height)
                    };
                } else {
                    let left = cache[child_offset + 2 * i];
                    let right = cache[child_offset + 2 * i + 1];
                    cache[offset + i] = h2(&left, &right);
                }
            }
        }

        cache
    }

    /// Look up the hash of subtree `[chunk_lo, chunk_hi)` from a deep cache.
    /// Falls through to `sparse_chunk_hash` if the subtree is smaller than
    /// the cached cap.
    fn cached_chunk_hash_deep(
        &self,
        chunk_lo: usize,
        chunk_hi: usize,
        cache: &[[u8; 32]],
        leaf_skip_levels: u32,
        use_all_one: bool,
    ) -> [u8; 32] {
        let n = chunk_hi - chunk_lo;
        let l = (self.num_chunks as u64).trailing_zeros();
        let effective_skip = leaf_skip_levels.min(l);
        let min_cached_size = 1usize << effective_skip;
        if n < min_cached_size {
            // Below cache cap: recurse on bloom bytes.
            return self.sparse_chunk_hash(chunk_lo, chunk_hi, use_all_one);
        }
        // size = 2^(L - depth_from_root) → depth_from_root = L - log2(size)
        let depth_from_root = l - n.trailing_zeros();
        let position = chunk_lo / n;
        let offset = (1usize << depth_from_root) - 1;
        cache[offset + position]
    }

    /// Cache-accelerated chunk-proof generator using the deep cache.
    /// Mirrors `sparse_make_chunk_proof_cached` byte-for-byte; only the
    /// sibling-hash lookups differ.
    fn sparse_make_chunk_proof_deep_cached(
        &self,
        bit_pos: usize,
        cache: &[[u8; 32]],
        leaf_skip_levels: u32,
        use_all_one: bool,
    ) -> BloomChunkProof {
        let chunk_idx = bit_pos / self.lam as usize;
        let bit_within_chunk = (bit_pos % self.lam as usize) as u16;
        let sentinel = if use_all_one { 0xFF } else { 0x00 };

        // Special case: entire filter is uniform (matches the existing path).
        if self.num_chunks > 1 && self.bits.iter().all(|&b| b == sentinel) {
            return BloomChunkProof {
                chunk_index: chunk_idx as u32,
                chunk_bytes: vec![],
                bit_position: bit_within_chunk,
                path: vec![],
                proof_start_height: self.num_chunks.trailing_zeros() as u16,
            };
        }

        let mut path_rtl: Vec<([u8; 32], bool)> = Vec::new();
        let (mut lo, mut hi) = (0usize, self.num_chunks);
        let mut chunk_bytes: Vec<u8> = Vec::new();
        let mut proof_start_height: u16 = 0;
        let mut early_exit = false;

        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;

            let (tgt_lo, tgt_hi, sib_lo, sib_hi, i_am_left) = if chunk_idx < mid {
                (lo, mid, mid, hi, true)
            } else {
                (mid, hi, lo, mid, false)
            };

            let tgt_n = tgt_hi - tgt_lo;
            let tgt_byte_lo = tgt_lo * self.chunk_byte_len;
            let tgt_byte_hi = tgt_hi * self.chunk_byte_len;

            if tgt_n > 1
                && self.bits[tgt_byte_lo..tgt_byte_hi]
                    .iter()
                    .all(|&b| b == sentinel)
            {
                proof_start_height = tgt_n.trailing_zeros() as u16;
                path_rtl.push((
                    self.cached_chunk_hash_deep(sib_lo, sib_hi, cache, leaf_skip_levels, use_all_one),
                    i_am_left,
                ));
                early_exit = true;
                break;
            }

            path_rtl.push((
                self.cached_chunk_hash_deep(sib_lo, sib_hi, cache, leaf_skip_levels, use_all_one),
                i_am_left,
            ));
            lo = tgt_lo;
            hi = tgt_hi;
        }

        if !early_exit {
            let byte_lo = chunk_idx * self.chunk_byte_len;
            chunk_bytes = self.bits[byte_lo..byte_lo + self.chunk_byte_len].to_vec();
        }

        path_rtl.reverse();

        BloomChunkProof {
            chunk_index: chunk_idx as u32,
            chunk_bytes,
            bit_position: bit_within_chunk,
            path: path_rtl,
            proof_start_height,
        }
    }

    /// Deep-cached version of `check_and_prove_zero_cached`.
    pub fn check_and_prove_zero_deep_cached(
        &self,
        key: &[u8],
        cache: &[[u8; 32]],
        leaf_skip_levels: u32,
        use_all_one: bool,
    ) -> Option<BloomChunkProof> {
        let positions = self.hashes(key);
        for &bit_pos in &positions {
            if !self.bit_is_set(bit_pos) {
                return Some(self.sparse_make_chunk_proof_deep_cached(
                    bit_pos,
                    cache,
                    leaf_skip_levels,
                    use_all_one,
                ));
            }
        }
        None
    }

    /// Deep-cached version of `prove_bit_set_multi_cached`.
    pub fn prove_bit_set_multi_deep_cached(
        &self,
        key: &[u8],
        cache: &[[u8; 32]],
        leaf_skip_levels: u32,
        use_all_one: bool,
    ) -> Result<BloomMultiProof, BloomError> {
        let bit_positions = self.hashes(key);
        for &bit_pos in &bit_positions {
            if !self.bit_is_set(bit_pos) {
                return Err(BloomError::KeyNotInFilter);
            }
        }

        let mut targets: Vec<(u32, u16)> = bit_positions
            .iter()
            .map(|&bp| {
                let ci = (bp / self.lam as usize) as u32;
                let bw = (bp % self.lam as usize) as u16;
                (ci, bw)
            })
            .collect();
        targets.sort();

        let mut unique_chunks: Vec<u32> = targets.iter().map(|&(ci, _)| ci).collect();
        unique_chunks.dedup();

        let mut aux_hashes: Vec<[u8; 32]> = Vec::new();
        let mut slots: Vec<MultiSlot> = Vec::new();

        self.multi_proof_collect_deep_cached(
            0,
            self.num_chunks,
            &unique_chunks,
            &mut aux_hashes,
            &mut slots,
            cache,
            leaf_skip_levels,
            use_all_one,
        );

        Ok(BloomMultiProof { targets, slots, aux_hashes })
    }

    /// DFS helper for `prove_bit_set_multi_deep_cached`. Mirrors
    /// `multi_proof_collect_cached` but uses the deep cache for auxiliary
    /// sibling hashes.
    fn multi_proof_collect_deep_cached(
        &self,
        chunk_lo: usize,
        chunk_hi: usize,
        target_chunks: &[u32],
        aux_hashes: &mut Vec<[u8; 32]>,
        slots: &mut Vec<MultiSlot>,
        cache: &[[u8; 32]],
        leaf_skip_levels: u32,
        use_all_one: bool,
    ) -> [u8; 32] {
        let n = chunk_hi - chunk_lo;
        let byte_lo = chunk_lo * self.chunk_byte_len;
        let byte_hi = chunk_hi * self.chunk_byte_len;

        if n >= 2 {
            if use_all_one && self.bits[byte_lo..byte_hi].iter().all(|&b| b == 0xFF) {
                let height = n.trailing_zeros() as u8;
                slots.push(MultiSlot::AllOne { start_chunk: chunk_lo as u32, height });
                return one_subtree_hash(height as u32);
            }
            if !use_all_one && self.bits[byte_lo..byte_hi].iter().all(|&b| b == 0) {
                let height = n.trailing_zeros() as u8;
                slots.push(MultiSlot::AllZero { start_chunk: chunk_lo as u32, height });
                return zero_subtree_hash(height as u32);
            }
        }

        if n == 1 {
            let bytes = self.bits[byte_lo..byte_lo + self.chunk_byte_len].to_vec();
            let hash = if self.chunk_byte_len == 32 {
                bytes.as_slice().try_into().unwrap()
            } else {
                h(&bytes)
            };
            slots.push(MultiSlot::Raw { start_chunk: chunk_lo as u32, bytes });
            return hash;
        }

        let mid = chunk_lo + n / 2;
        let split = target_chunks.partition_point(|&ci| (ci as usize) < mid);
        let left_targets = &target_chunks[..split];
        let right_targets = &target_chunks[split..];

        match (left_targets.is_empty(), right_targets.is_empty()) {
            (true, false) => {
                let lh = self.cached_chunk_hash_deep(chunk_lo, mid, cache, leaf_skip_levels, use_all_one);
                aux_hashes.push(lh);
                let rh = self.multi_proof_collect_deep_cached(
                    mid, chunk_hi, right_targets, aux_hashes, slots, cache, leaf_skip_levels, use_all_one,
                );
                h2(&lh, &rh)
            }
            (false, true) => {
                let lh = self.multi_proof_collect_deep_cached(
                    chunk_lo, mid, left_targets, aux_hashes, slots, cache, leaf_skip_levels, use_all_one,
                );
                let rh = self.cached_chunk_hash_deep(mid, chunk_hi, cache, leaf_skip_levels, use_all_one);
                aux_hashes.push(rh);
                h2(&lh, &rh)
            }
            (false, false) => {
                let lh = self.multi_proof_collect_deep_cached(
                    chunk_lo, mid, left_targets, aux_hashes, slots, cache, leaf_skip_levels, use_all_one,
                );
                let rh = self.multi_proof_collect_deep_cached(
                    mid, chunk_hi, right_targets, aux_hashes, slots, cache, leaf_skip_levels, use_all_one,
                );
                h2(&lh, &rh)
            }
            (true, true) => unreachable!("multi_proof_collect_deep_cached with no targets"),
        }
    }

    // ------------------------------------------------------------------
    // Sparse merkleize (no dense allocation)
    // ------------------------------------------------------------------

    /// Compute the Bloom Merkle root directly from a sorted, deduplicated list
    /// of set-bit indices — without allocating the full `2^m / 8` byte array.
    ///
    /// Produces the same root as `SimpleBloom::from_sparse(indices, m, k, lam).merkleize()`.
    ///
    /// Uses a single left-to-right pass with a stack-based bottom-up tree build.
    /// Complexity: O(C × chunk_byte_len) where C = number of non-zero chunks,
    /// vs O(2^m / 8) for the dense path.
    pub fn merkleize_sparse(indices: &[u32], m: u32, _k: u32, lam: u32) -> [u8; 32] {
        let total_bits = 1usize << m;
        let num_chunks = total_bits / lam as usize;
        let chunk_byte_len = lam as usize / 8;
        sparse_merkle_streaming(indices, 0, num_chunks, chunk_byte_len, lam as usize)
    }

    // ------------------------------------------------------------------
    // In-place OR
    // ------------------------------------------------------------------

    /// OR another filter into `self` in-place.
    pub fn combine_or_into(&mut self, other: &SimpleBloom) {
        assert_eq!(
            (self.m, self.k, self.lam),
            (other.m, other.k, other.lam),
            "combine_or_into: parameter mismatch"
        );
        for (a, &b) in self.bits.iter_mut().zip(other.bits.iter()) {
            *a |= b;
        }
    }

    // ------------------------------------------------------------------
    // Bit proofs
    // ------------------------------------------------------------------

    fn bit_is_set(&self, bit_pos: usize) -> bool {
        (self.bits[bit_pos / 8] >> (bit_pos % 8)) & 1 == 1
    }

    /// Build a `BloomChunkProof` for the bit at position `bit_pos`.
    ///
    /// Descends root→leaf, collecting sibling hashes.  Stops early if the
    /// target sub-range is uniformly zero (or one when `use_all_one`) and
    /// size > 1 (Patricia shortcut), anchoring the proof at that subtree.
    fn sparse_make_chunk_proof(&self, bit_pos: usize, use_all_one: bool) -> BloomChunkProof {
        let chunk_idx = bit_pos / self.lam as usize;
        let bit_within_chunk = (bit_pos % self.lam as usize) as u16;
        let sentinel = if use_all_one { 0xFF } else { 0x00 };

        // Special case: entire filter is uniform and has more than one chunk.
        if self.num_chunks > 1 && self.bits.iter().all(|&b| b == sentinel) {
            return BloomChunkProof {
                chunk_index: chunk_idx as u32,
                chunk_bytes: vec![],
                bit_position: bit_within_chunk,
                path: vec![],
                proof_start_height: self.num_chunks.trailing_zeros() as u16,
            };
        }

        // path_rtl: accumulated in root→leaf order; reversed before returning.
        let mut path_rtl: Vec<([u8; 32], bool)> = Vec::new();
        let (mut lo, mut hi) = (0usize, self.num_chunks);
        let mut chunk_bytes: Vec<u8> = Vec::new();
        let mut proof_start_height: u16 = 0;
        let mut early_exit = false;

        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;

            let (tgt_lo, tgt_hi, sib_lo, sib_hi, i_am_left) = if chunk_idx < mid {
                (lo, mid, mid, hi, true)
            } else {
                (mid, hi, lo, mid, false)
            };

            let tgt_n = tgt_hi - tgt_lo;
            let tgt_byte_lo = tgt_lo * self.chunk_byte_len;
            let tgt_byte_hi = tgt_hi * self.chunk_byte_len;

            // If the target sub-range is uniform and size > 1,
            // anchor the proof here instead of descending further.
            if tgt_n > 1
                && self.bits[tgt_byte_lo..tgt_byte_hi]
                    .iter()
                    .all(|&b| b == sentinel)
            {
                proof_start_height = tgt_n.trailing_zeros() as u16;
                path_rtl.push((self.sparse_chunk_hash(sib_lo, sib_hi, use_all_one), i_am_left));
                early_exit = true;
                break;
            }

            // Normal descent.
            path_rtl.push((self.sparse_chunk_hash(sib_lo, sib_hi, use_all_one), i_am_left));
            lo = tgt_lo;
            hi = tgt_hi;
        }

        // Loop exited normally (hi - lo == 1): standard leaf-level proof.
        if !early_exit {
            let byte_lo = chunk_idx * self.chunk_byte_len;
            chunk_bytes = self.bits[byte_lo..byte_lo + self.chunk_byte_len].to_vec();
        }

        // Reverse path from root→leaf order to leaf→root order.
        path_rtl.reverse();

        BloomChunkProof {
            chunk_index: chunk_idx as u32,
            chunk_bytes,
            bit_position: bit_within_chunk,
            path: path_rtl,
            proof_start_height,
        }
    }

    /// Return `k` proofs that `key` IS in the filter (one per hash function).
    pub fn prove_bit_set(&self, key: &[u8], use_all_one: bool) -> Result<Vec<BloomChunkProof>, BloomError> {
        let bit_positions = self.hashes(key);
        for &bit_pos in &bit_positions {
            if !self.bit_is_set(bit_pos) {
                return Err(BloomError::KeyNotInFilter);
            }
        }
        Ok(bit_positions
            .into_iter()
            .map(|bit_pos| self.sparse_make_chunk_proof(bit_pos, use_all_one))
            .collect())
    }

    /// Return a proof that one of the `k` hash positions for `key` is a zero bit.
    pub fn prove_bit_zero(&self, key: &[u8], use_all_one: bool) -> Result<BloomChunkProof, BloomError> {
        for bit_pos in self.hashes(key) {
            if !self.bit_is_set(bit_pos) {
                return Ok(self.sparse_make_chunk_proof(bit_pos, use_all_one));
            }
        }
        Err(BloomError::FalsePositive)
    }

    /// Combined containment check + zero-bit proof in a single pass.
    pub fn check_and_prove_zero(&self, key: &[u8], use_all_one: bool) -> Option<BloomChunkProof> {
        let positions = self.hashes(key);
        for &bit_pos in &positions {
            if !self.bit_is_set(bit_pos) {
                return Some(self.sparse_make_chunk_proof(bit_pos, use_all_one));
            }
        }
        None
    }

    // ------------------------------------------------------------------
    // Cache-accelerated proof generation
    // ------------------------------------------------------------------

    /// Compute a subtree hash using the layer cache when the range matches
    /// a cached quarter or half.  Falls back to `sparse_chunk_hash` otherwise.
    fn cached_chunk_hash(
        &self, chunk_lo: usize, chunk_hi: usize, cache: &[[u8; 32]; 4], use_all_one: bool,
    ) -> [u8; 32] {
        let q = self.num_chunks / 4;
        let n = chunk_hi - chunk_lo;
        // Exact quarter match
        if n == q {
            if chunk_lo == 0     { return cache[0]; }
            if chunk_lo == q     { return cache[1]; }
            if chunk_lo == 2 * q { return cache[2]; }
            if chunk_lo == 3 * q { return cache[3]; }
        }
        // Half match (combine two cached quarters, respecting patricia shortcuts)
        if n == 2 * q {
            let byte_lo = chunk_lo * self.chunk_byte_len;
            let byte_hi = chunk_hi * self.chunk_byte_len;
            // Must check patricia before combining, because
            // patricia_hash(h) != h2(patricia_hash(h-1), patricia_hash(h-1))
            if use_all_one {
                if self.bits[byte_lo..byte_hi].iter().all(|&b| b == 0xFF) {
                    return one_subtree_hash(n.trailing_zeros());
                }
            } else {
                if self.bits[byte_lo..byte_hi].iter().all(|&b| b == 0) {
                    return zero_subtree_hash(n.trailing_zeros());
                }
            }
            if chunk_lo == 0 {
                return h2(&cache[0], &cache[1]);
            }
            if chunk_lo == 2 * q {
                return h2(&cache[2], &cache[3]);
            }
        }
        self.sparse_chunk_hash(chunk_lo, chunk_hi, use_all_one)
    }

    /// Cache-accelerated version of [`sparse_make_chunk_proof`].
    ///
    /// Uses the layer cache for sibling hash lookups, avoiding recomputation
    /// of the top 2 levels of the bloom Merkle tree.
    fn sparse_make_chunk_proof_cached(
        &self, bit_pos: usize, cache: &[[u8; 32]; 4], use_all_one: bool,
    ) -> BloomChunkProof {
        let chunk_idx = bit_pos / self.lam as usize;
        let bit_within_chunk = (bit_pos % self.lam as usize) as u16;
        let sentinel = if use_all_one { 0xFF } else { 0x00 };

        // Special case: entire filter is uniform.
        if self.num_chunks > 1 && self.bits.iter().all(|&b| b == sentinel) {
            return BloomChunkProof {
                chunk_index: chunk_idx as u32,
                chunk_bytes: vec![],
                bit_position: bit_within_chunk,
                path: vec![],
                proof_start_height: self.num_chunks.trailing_zeros() as u16,
            };
        }

        let mut path_rtl: Vec<([u8; 32], bool)> = Vec::new();
        let (mut lo, mut hi) = (0usize, self.num_chunks);
        let mut chunk_bytes: Vec<u8> = Vec::new();
        let mut proof_start_height: u16 = 0;
        let mut early_exit = false;

        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;

            let (tgt_lo, tgt_hi, sib_lo, sib_hi, i_am_left) = if chunk_idx < mid {
                (lo, mid, mid, hi, true)
            } else {
                (mid, hi, lo, mid, false)
            };

            let tgt_n = tgt_hi - tgt_lo;
            let tgt_byte_lo = tgt_lo * self.chunk_byte_len;
            let tgt_byte_hi = tgt_hi * self.chunk_byte_len;

            if tgt_n > 1
                && self.bits[tgt_byte_lo..tgt_byte_hi].iter().all(|&b| b == sentinel)
            {
                proof_start_height = tgt_n.trailing_zeros() as u16;
                path_rtl.push((self.cached_chunk_hash(sib_lo, sib_hi, cache, use_all_one), i_am_left));
                early_exit = true;
                break;
            }

            path_rtl.push((self.cached_chunk_hash(sib_lo, sib_hi, cache, use_all_one), i_am_left));
            lo = tgt_lo;
            hi = tgt_hi;
        }

        if !early_exit {
            let byte_lo = chunk_idx * self.chunk_byte_len;
            chunk_bytes = self.bits[byte_lo..byte_lo + self.chunk_byte_len].to_vec();
        }

        path_rtl.reverse();

        BloomChunkProof {
            chunk_index: chunk_idx as u32,
            chunk_bytes,
            bit_position: bit_within_chunk,
            path: path_rtl,
            proof_start_height,
        }
    }

    /// Cache-accelerated version of [`check_and_prove_zero`].
    pub fn check_and_prove_zero_cached(
        &self, key: &[u8], cache: &[[u8; 32]; 4], use_all_one: bool,
    ) -> Option<BloomChunkProof> {
        let positions = self.hashes(key);
        for &bit_pos in &positions {
            if !self.bit_is_set(bit_pos) {
                return Some(self.sparse_make_chunk_proof_cached(bit_pos, cache, use_all_one));
            }
        }
        None
    }

    /// Cache-accelerated version of [`prove_bit_set_multi`].
    pub fn prove_bit_set_multi_cached(
        &self, key: &[u8], cache: &[[u8; 32]; 4], use_all_one: bool,
    ) -> Result<BloomMultiProof, BloomError> {
        let bit_positions = self.hashes(key);
        for &bit_pos in &bit_positions {
            if !self.bit_is_set(bit_pos) {
                return Err(BloomError::KeyNotInFilter);
            }
        }

        let mut targets: Vec<(u32, u16)> = bit_positions
            .iter()
            .map(|&bp| {
                let ci = (bp / self.lam as usize) as u32;
                let bw = (bp % self.lam as usize) as u16;
                (ci, bw)
            })
            .collect();
        targets.sort();

        let mut unique_chunks: Vec<u32> = targets.iter().map(|&(ci, _)| ci).collect();
        unique_chunks.dedup();

        let mut aux_hashes: Vec<[u8; 32]> = Vec::new();
        let mut slots: Vec<MultiSlot> = Vec::new();

        self.multi_proof_collect_cached(
            0,
            self.num_chunks,
            &unique_chunks,
            &mut aux_hashes,
            &mut slots,
            cache,
            use_all_one,
        );

        Ok(BloomMultiProof { targets, slots, aux_hashes })
    }

    /// Cache-accelerated DFS helper for multi-proof generation.
    ///
    /// Uses the layer cache for auxiliary subtree hashes instead of recursing.
    /// Patricia logic mirrors the non-cached path.
    fn multi_proof_collect_cached(
        &self,
        chunk_lo: usize,
        chunk_hi: usize,
        target_chunks: &[u32],
        aux_hashes: &mut Vec<[u8; 32]>,
        slots: &mut Vec<MultiSlot>,
        cache: &[[u8; 32]; 4],
        use_all_one: bool,
    ) -> [u8; 32] {
        let n = chunk_hi - chunk_lo;
        let byte_lo = chunk_lo * self.chunk_byte_len;
        let byte_hi = chunk_hi * self.chunk_byte_len;

        if n >= 2 {
            if use_all_one && self.bits[byte_lo..byte_hi].iter().all(|&b| b == 0xFF) {
                let height = n.trailing_zeros() as u8;
                slots.push(MultiSlot::AllOne { start_chunk: chunk_lo as u32, height });
                return one_subtree_hash(height as u32);
            }
            if !use_all_one && self.bits[byte_lo..byte_hi].iter().all(|&b| b == 0) {
                let height = n.trailing_zeros() as u8;
                slots.push(MultiSlot::AllZero { start_chunk: chunk_lo as u32, height });
                return zero_subtree_hash(height as u32);
            }
        }

        if n == 1 {
            let bytes = self.bits[byte_lo..byte_lo + self.chunk_byte_len].to_vec();
            let hash = if self.chunk_byte_len == 32 {
                bytes.as_slice().try_into().unwrap()
            } else {
                h(&bytes)
            };
            slots.push(MultiSlot::Raw { start_chunk: chunk_lo as u32, bytes });
            return hash;
        }

        let mid = chunk_lo + n / 2;
        let split = target_chunks.partition_point(|&ci| (ci as usize) < mid);
        let left_targets = &target_chunks[..split];
        let right_targets = &target_chunks[split..];

        match (left_targets.is_empty(), right_targets.is_empty()) {
            (true, false) => {
                // All targets right; left is auxiliary — use cache.
                let lh = self.cached_chunk_hash(chunk_lo, mid, cache, use_all_one);
                aux_hashes.push(lh);
                let rh = self.multi_proof_collect_cached(
                    mid, chunk_hi, right_targets, aux_hashes, slots, cache, use_all_one,
                );
                h2(&lh, &rh)
            }
            (false, true) => {
                // All targets left; right is auxiliary — use cache.
                let lh = self.multi_proof_collect_cached(
                    chunk_lo, mid, left_targets, aux_hashes, slots, cache, use_all_one,
                );
                let rh = self.cached_chunk_hash(mid, chunk_hi, cache, use_all_one);
                aux_hashes.push(rh);
                h2(&lh, &rh)
            }
            (false, false) => {
                let lh = self.multi_proof_collect_cached(
                    chunk_lo, mid, left_targets, aux_hashes, slots, cache, use_all_one,
                );
                let rh = self.multi_proof_collect_cached(
                    mid, chunk_hi, right_targets, aux_hashes, slots, cache, use_all_one,
                );
                h2(&lh, &rh)
            }
            (true, true) => {
                unreachable!("multi_proof_collect_cached called with no targets in range")
            }
        }
    }

    // ------------------------------------------------------------------
    // Combined multi-proof generation
    // ------------------------------------------------------------------

    /// Return a combined proof that all k bits for `key` are set.
    ///
    /// Unlike [`prove_bit_set`] which generates k independent Merkle paths,
    /// this produces a single [`BloomMultiProof`] with deduplicated sibling
    /// hashes, reducing both proof size and prover hash work.
    pub fn prove_bit_set_multi(&self, key: &[u8], use_all_one: bool) -> Result<BloomMultiProof, BloomError> {
        let bit_positions = self.hashes(key);
        for &bit_pos in &bit_positions {
            if !self.bit_is_set(bit_pos) {
                return Err(BloomError::KeyNotInFilter);
            }
        }

        // Build sorted targets and deduplicated chunk indices.
        let mut targets: Vec<(u32, u16)> = bit_positions
            .iter()
            .map(|&bp| {
                let ci = (bp / self.lam as usize) as u32;
                let bw = (bp % self.lam as usize) as u16;
                (ci, bw)
            })
            .collect();
        targets.sort();

        let mut unique_chunks: Vec<u32> = targets.iter().map(|&(ci, _)| ci).collect();
        unique_chunks.dedup();

        let mut aux_hashes: Vec<[u8; 32]> = Vec::new();
        let mut slots: Vec<MultiSlot> = Vec::new();

        self.multi_proof_collect(
            0,
            self.num_chunks,
            &unique_chunks,
            &mut aux_hashes,
            &mut slots,
            use_all_one,
        );

        Ok(BloomMultiProof { targets, slots, aux_hashes })
    }

    /// Recursive DFS helper for multi-proof generation.
    ///
    /// Mirrors `sparse_chunk_hash` exactly on the Patricia-collapse decision:
    /// when entering a target-containing subtree whose bytes are uniformly
    /// `0xFF` (resp. `0x00`) under `use_all_one=true` (resp. `false`), emit
    /// a Patricia slot covering the whole subtree and return the canonical
    /// `one_subtree_hash` / `zero_subtree_hash`.  Without this, the
    /// reconstructed root diverges from `merkleize_with_mode(use_all_one)`
    /// in any saturated regime.
    fn multi_proof_collect(
        &self,
        chunk_lo: usize,
        chunk_hi: usize,
        target_chunks: &[u32],
        aux_hashes: &mut Vec<[u8; 32]>,
        slots: &mut Vec<MultiSlot>,
        use_all_one: bool,
    ) -> [u8; 32] {
        let n = chunk_hi - chunk_lo;
        let byte_lo = chunk_lo * self.chunk_byte_len;
        let byte_hi = chunk_hi * self.chunk_byte_len;

        // Patricia shortcut: a uniformly-saturated/empty target subtree
        // hashes to a Patricia anchor under the canonical merkleization.
        // Emit a Patricia slot covering all targets within and skip
        // descent.  Only fires for n >= 2 (sparse_chunk_hash leaf-level
        // does not apply Patricia at n == 1).
        if n >= 2 {
            if use_all_one && self.bits[byte_lo..byte_hi].iter().all(|&b| b == 0xFF) {
                let height = n.trailing_zeros() as u8;
                slots.push(MultiSlot::AllOne { start_chunk: chunk_lo as u32, height });
                return one_subtree_hash(height as u32);
            }
            if !use_all_one && self.bits[byte_lo..byte_hi].iter().all(|&b| b == 0) {
                let height = n.trailing_zeros() as u8;
                slots.push(MultiSlot::AllZero { start_chunk: chunk_lo as u32, height });
                return zero_subtree_hash(height as u32);
            }
        }

        if n == 1 {
            let bytes = self.bits[byte_lo..byte_lo + self.chunk_byte_len].to_vec();
            let hash = if self.chunk_byte_len == 32 {
                bytes.as_slice().try_into().unwrap()
            } else {
                h(&bytes)
            };
            slots.push(MultiSlot::Raw { start_chunk: chunk_lo as u32, bytes });
            return hash;
        }

        let mid = chunk_lo + n / 2;
        let split = target_chunks.partition_point(|&ci| (ci as usize) < mid);
        let left_targets = &target_chunks[..split];
        let right_targets = &target_chunks[split..];

        match (left_targets.is_empty(), right_targets.is_empty()) {
            (true, false) => {
                let lh = self.sparse_chunk_hash(chunk_lo, mid, use_all_one);
                aux_hashes.push(lh);
                let rh = self.multi_proof_collect(
                    mid, chunk_hi, right_targets, aux_hashes, slots, use_all_one,
                );
                h2(&lh, &rh)
            }
            (false, true) => {
                let lh = self.multi_proof_collect(
                    chunk_lo, mid, left_targets, aux_hashes, slots, use_all_one,
                );
                let rh = self.sparse_chunk_hash(mid, chunk_hi, use_all_one);
                aux_hashes.push(rh);
                h2(&lh, &rh)
            }
            (false, false) => {
                let lh = self.multi_proof_collect(
                    chunk_lo, mid, left_targets, aux_hashes, slots, use_all_one,
                );
                let rh = self.multi_proof_collect(
                    mid, chunk_hi, right_targets, aux_hashes, slots, use_all_one,
                );
                h2(&lh, &rh)
            }
            (true, true) => {
                unreachable!("multi_proof_collect called with no targets in range")
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Standalone verifiers
// ---------------------------------------------------------------------------

/// Reconstruct the Bloom Merkle root by walking `proof.path` from leaf to root.
///
/// `zero_anchor`: when `chunk_bytes` is empty, use `zero_subtree_hash` if true,
/// `one_subtree_hash` if false.  Callers pass `true` for bit-zero proofs and
/// `false` for bit-set proofs.
pub fn reconstruct_bloom_root(proof: &BloomChunkProof, zero_anchor: bool) -> [u8; 32] {
    let mut cur = if !proof.chunk_bytes.is_empty() {
        if proof.chunk_bytes.len() == 32 {
            proof.chunk_bytes.as_slice().try_into().unwrap()
        } else {
            h(&proof.chunk_bytes)
        }
    } else if zero_anchor {
        zero_subtree_hash(proof.proof_start_height as u32)
    } else {
        one_subtree_hash(proof.proof_start_height as u32)
    };
    for (sibling, i_am_left) in &proof.path {
        cur = if *i_am_left {
            h2(&cur, sibling)
        } else {
            h2(sibling, &cur)
        };
    }
    cur
}

/// Compute the `k` bit positions for `key` in a filter of size `2^m`.
///
/// This is the free-function equivalent of `SimpleBloom::hashes`, used by the
/// standalone verifiers where no `SimpleBloom` instance is available.
pub fn bloom_hashes(key: &[u8], m: u32, k: u32) -> Vec<usize> {
    let mask = (1u64 << m) - 1;
    (0..k)
        .map(|i| {
            // Prepend 2-byte big-endian counter — matches Python exactly.
            let mut data = vec![0u8; 2 + key.len()];
            data[0..2].copy_from_slice(&(i as u16).to_be_bytes());
            data[2..].copy_from_slice(key);
            let digest = h(&data);
            // int.from_bytes(digest, "big") % 2^m  =  low m bits of big-endian hash.
            // The low 64 bits live in digest[24..32].
            let low64 = u64::from_be_bytes(digest[24..32].try_into().unwrap());
            (low64 & mask) as usize
        })
        .collect()
}

/// Stack-based variant of `bloom_hashes` that avoids all heap allocation.
/// Returns a fixed-size array; only the first `k` entries are meaningful.
pub fn bloom_hashes_array<const MAX_K: usize>(key: &[u8], m: u32, k: u32) -> [usize; MAX_K] {
    debug_assert!(k as usize <= MAX_K);
    debug_assert!(key.len() <= 32);
    let mask = (1u64 << m) - 1;
    let mut result = [0usize; MAX_K];
    let mut buf = [0u8; 2 + 32];
    let key_len = key.len();
    buf[2..2 + key_len].copy_from_slice(key);
    for i in 0..k as usize {
        buf[0..2].copy_from_slice(&(i as u16).to_be_bytes());
        let digest = h(&buf[..2 + key_len]);
        let low64 = u64::from_be_bytes(digest[24..32].try_into().unwrap());
        result[i] = (low64 & mask) as usize;
    }
    result
}

/// Verify `k` proofs that `key` IS in the Bloom filter committed by `bloom_root`.
pub fn verify_bloom_bit_set(
    key: &[u8],
    m: u32,
    k: u32,
    lam: u32,
    bloom_root: &[u8; 32],
    proofs: &[BloomChunkProof],
) -> bool {
    if proofs.len() != k as usize {
        return false;
    }
    let bit_positions = bloom_hashes(key, m, k);
    for (&bit_pos, proof) in bit_positions.iter().zip(proofs.iter()) {
        let expected_chunk = (bit_pos / lam as usize) as u32;
        let expected_bit = (bit_pos % lam as usize) as u16;
        if proof.chunk_index != expected_chunk || proof.bit_position != expected_bit {
            return false;
        }
        // Empty chunk_bytes → all-one subtree anchor; bit is trivially set.
        if !proof.chunk_bytes.is_empty() {
            let byte_idx = proof.bit_position as usize / 8;
            let bit_idx = proof.bit_position % 8;
            if (proof.chunk_bytes[byte_idx] >> bit_idx) & 1 == 0 {
                return false; // bit is zero — can't be a membership proof
            }
        }
        if &reconstruct_bloom_root(proof, false) != bloom_root {
            return false;
        }
    }
    true
}

/// Verify that one of the `k` hash positions for `key` has a zero bit.
pub fn verify_bloom_bit_zero(
    key: &[u8],
    m: u32,
    k: u32,
    lam: u32,
    bloom_root: &[u8; 32],
    proof: &BloomChunkProof,
) -> bool {
    match derive_bloom_bit_zero(key, m, k, lam, proof) {
        Some(derived) => &derived == bloom_root,
        None => false,
    }
}

/// Derive the bloom root from a zero-bit proof, on success.
///
/// Returns `Some(reconstructed_bloom_root)` when:
/// 1. The proof's `(chunk_index, bit_position)` matches one of the `k`
///    expected bit positions hashed from `key` — binds the proof to
///    *this* query key (without this check, an attacker could ship a
///    zero-bit at any bit position of any bloom).
/// 2. The bit at `bit_position` in `chunk_bytes` is 0 (or trivially 0
///    in the all-zero-subtree case where `chunk_bytes` is empty).
///
/// Returns `None` if either check fails. The caller is then expected to
/// bind the returned bloom root to a real position via the path walk
/// (`h4(NODE, inner_hash, derived_bloom_root, epoch)` → walk to a real
/// tree root) — the explicit bloom_root match step is not needed when
/// the binding goes through the path walk.
pub fn derive_bloom_bit_zero(
    key: &[u8],
    m: u32,
    k: u32,
    lam: u32,
    proof: &BloomChunkProof,
) -> Option<[u8; 32]> {
    let bit_positions = bloom_hashes(key, m, k);

    // (1) Bit-position binding: the proof's (chunk_index, bit_position)
    // must be one of the k positions for this key.
    let matched = bit_positions.iter().any(|&bit_pos| {
        proof.chunk_index == (bit_pos / lam as usize) as u32
            && proof.bit_position == (bit_pos % lam as usize) as u16
    });
    if !matched {
        return None;
    }

    // (2) Bit-is-zero: the specified bit in chunk_bytes must be 0
    // (or trivially 0 when chunk_bytes is empty — all-zero-subtree case).
    if !proof.chunk_bytes.is_empty() {
        let byte_idx = proof.bit_position as usize / 8;
        let bit_idx = proof.bit_position % 8;
        if (proof.chunk_bytes[byte_idx] >> bit_idx) & 1 != 0 {
            return None;
        }
    }

    Some(reconstruct_bloom_root(proof, true))
}

/// Verify a combined multi-proof that all k bits for `key` are set.
///
/// The verifier recomputes the k target positions from `(key, m, k)` and
/// mirrors the prover's DFS traversal to reconstruct the Bloom Merkle root,
/// consuming `slots` and `aux_hashes` in the same deterministic order.
/// Each target is satisfied by either:
///   - a `Raw` slot whose chunk bytes have the target bit set, or
///   - an `AllOne` Patricia slot whose range covers the target chunk
///     (vacuous bit-set by full saturation).
/// `AllZero` Patricia slots are rejected for bit-set proofs.
pub fn verify_bloom_multi_proof(
    key: &[u8],
    m: u32,
    k: u32,
    lam: u32,
    bloom_root: &[u8; 32],
    proof: &BloomMultiProof,
) -> bool {
    #[cfg(feature = "verify-timing")]
    let t_total = std::time::Instant::now();
    #[cfg(feature = "verify-timing")]
    let t_bh = std::time::Instant::now();

    let bit_positions = bloom_hashes(key, m, k);

    // (1) Targets must match the canonical (chunk_index, bit_position) for `key`.
    let mut expected: Vec<(u32, u16)> = bit_positions
        .iter()
        .map(|&bp| {
            let ci = (bp / lam as usize) as u32;
            let bw = (bp % lam as usize) as u16;
            (ci, bw)
        })
        .collect();
    expected.sort();
    #[cfg(feature = "verify-timing")]
    let t_bit_hashes_us = t_bh.elapsed().as_micros();
    if proof.targets != expected {
        return false;
    }

    // (2) Bit-set check per target.  For each target, find the slot whose
    // [start_chunk, start_chunk + span) range contains the target's chunk_index.
    // Slots are emitted in DFS order (ascending, disjoint), so a single
    // sweep is enough.
    #[cfg(feature = "verify-timing")]
    let t_tc = std::time::Instant::now();
    let chunk_byte_len = (lam / 8) as usize;
    let mut slot_iter = proof.slots.iter().peekable();
    let mut active_slot: Option<&MultiSlot> = None;
    for &(ci, bp) in &proof.targets {
        // Advance to the slot whose range contains `ci`.
        loop {
            if let Some(slot) = active_slot {
                let start = slot.start_chunk();
                let end = start + slot.span_chunks();
                if ci >= start && ci < end {
                    break;
                }
            }
            match slot_iter.next() {
                Some(s) => active_slot = Some(s),
                None => return false,
            }
        }
        let slot = active_slot.unwrap();
        match slot {
            MultiSlot::Raw { start_chunk, bytes } => {
                if *start_chunk != ci || bytes.len() != chunk_byte_len {
                    return false;
                }
                let byte_idx = bp as usize / 8;
                if byte_idx >= bytes.len() {
                    return false;
                }
                let bit_idx = bp % 8;
                if (bytes[byte_idx] >> bit_idx) & 1 == 0 {
                    return false;
                }
            }
            MultiSlot::AllOne { .. } => {
                // Vacuously set by saturation; no per-bit check needed.
            }
            MultiSlot::AllZero { .. } => {
                // Cannot satisfy a bit-set claim.
                return false;
            }
        }
    }

    #[cfg(feature = "verify-timing")]
    let t_target_check_us = t_tc.elapsed().as_micros();

    // (3) Reconstruct the bloom root via DFS, consuming slots + aux_hashes
    // in the same order the prover emitted them.
    #[cfg(feature = "verify-timing")]
    let t_rc = std::time::Instant::now();

    let num_chunks = (1usize << m) / lam as usize;
    let mut unique_chunks: Vec<u32> = proof.targets.iter().map(|&(ci, _)| ci).collect();
    unique_chunks.dedup();
    let mut aux_cursor: usize = 0;
    let mut slot_cursor: usize = 0;
    let computed = multi_verify_reconstruct(
        0,
        num_chunks,
        &unique_chunks,
        &proof.aux_hashes,
        &mut aux_cursor,
        &proof.slots,
        &mut slot_cursor,
        chunk_byte_len,
    );

    #[cfg(feature = "verify-timing")]
    {
        let t_reconstruct_us = t_rc.elapsed().as_micros();
        VBM_CALLS.with(|c| c.set(c.get() + 1));
        VBM_TOTAL_US.with(|c| c.set(c.get() + t_total.elapsed().as_micros()));
        VBM_BITHASHES_US.with(|c| c.set(c.get() + t_bit_hashes_us));
        VBM_TARGETCHECK_US.with(|c| c.set(c.get() + t_target_check_us));
        VBM_RECONSTRUCT_US.with(|c| c.set(c.get() + t_reconstruct_us));
        VBM_AUX_TOTAL.with(|c| c.set(c.get() + proof.aux_hashes.len() as u64));
        VBM_SLOTS_TOTAL.with(|c| c.set(c.get() + proof.slots.len() as u64));
    }

    match computed {
        Some(root) => {
            &root == bloom_root
                && aux_cursor == proof.aux_hashes.len()
                && slot_cursor == proof.slots.len()
        }
        None => false,
    }
}

/// Recursive DFS helper for multi-proof verification.
///
/// Mirrors `multi_proof_collect` exactly: same partitioning logic, same
/// traversal order, same Patricia shortcut.  Consumes auxiliary hashes
/// and slots via cursors.
fn multi_verify_reconstruct(
    chunk_lo: usize,
    chunk_hi: usize,
    target_chunks: &[u32],
    aux_hashes: &[[u8; 32]],
    aux_cursor: &mut usize,
    slots: &[MultiSlot],
    slot_cursor: &mut usize,
    chunk_byte_len: usize,
) -> Option<[u8; 32]> {
    #[cfg(feature = "verify-timing")]
    RECONSTRUCT_FRAMES.with(|c| c.set(c.get() + 1));
    let n = chunk_hi - chunk_lo;

    // Check if the next slot exactly matches this frame.  In the prover's
    // DFS, a slot is emitted exactly once per "leaf-of-target-recursion"
    // frame — either a Raw single chunk or a Patricia-collapsed subtree.
    if let Some(slot) = slots.get(*slot_cursor) {
        if slot.start_chunk() as usize == chunk_lo
            && slot.span_chunks() as usize == n
        {
            *slot_cursor += 1;
            return match slot {
                MultiSlot::Raw { bytes, .. } => {
                    if n != 1 || bytes.len() != chunk_byte_len {
                        return None;
                    }
                    Some(if bytes.len() == 32 {
                        bytes.as_slice().try_into().unwrap()
                    } else {
                        h(bytes)
                    })
                }
                MultiSlot::AllOne { height, .. } => {
                    if 1usize << *height != n {
                        return None;
                    }
                    Some(one_subtree_hash(*height as u32))
                }
                MultiSlot::AllZero { height, .. } => {
                    if 1usize << *height != n {
                        return None;
                    }
                    Some(zero_subtree_hash(*height as u32))
                }
            };
        }
    }

    // No matching slot at this frame — must descend.  Cannot be a leaf.
    if n == 1 {
        return None;
    }

    let mid = chunk_lo + n / 2;
    let split = target_chunks.partition_point(|&ci| (ci as usize) < mid);
    let left_targets = &target_chunks[..split];
    let right_targets = &target_chunks[split..];

    match (left_targets.is_empty(), right_targets.is_empty()) {
        (true, false) => {
            if *aux_cursor >= aux_hashes.len() {
                return None;
            }
            let lh = aux_hashes[*aux_cursor];
            *aux_cursor += 1;
            let rh = multi_verify_reconstruct(
                mid, chunk_hi, right_targets,
                aux_hashes, aux_cursor, slots, slot_cursor, chunk_byte_len,
            )?;
            Some(h2(&lh, &rh))
        }
        (false, true) => {
            let lh = multi_verify_reconstruct(
                chunk_lo, mid, left_targets,
                aux_hashes, aux_cursor, slots, slot_cursor, chunk_byte_len,
            )?;
            if *aux_cursor >= aux_hashes.len() {
                return None;
            }
            let rh = aux_hashes[*aux_cursor];
            *aux_cursor += 1;
            Some(h2(&lh, &rh))
        }
        (false, false) => {
            let lh = multi_verify_reconstruct(
                chunk_lo, mid, left_targets,
                aux_hashes, aux_cursor, slots, slot_cursor, chunk_byte_len,
            )?;
            let rh = multi_verify_reconstruct(
                mid, chunk_hi, right_targets,
                aux_hashes, aux_cursor, slots, slot_cursor, chunk_byte_len,
            )?;
            Some(h2(&lh, &rh))
        }
        (true, true) => None,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // Small parameters matching the "SMALL" fixture in test_fmn.py:
    //   m=6, k=2, lam=8 → 64 bits, 8 one-byte chunks → 8 = 2^3 chunks
    const M: u32 = 6;
    const K: u32 = 2;
    const LAM: u32 = 8;

    fn small_bloom() -> SimpleBloom {
        SimpleBloom::new(M, K, LAM)
    }

    // -----------------------------------------------------------------------
    // zero_subtree_hash
    // -----------------------------------------------------------------------

    #[test]
    fn test_zero_subtree_hash_distinct() {
        let hashes: Vec<[u8; 32]> = (0..16).map(zero_subtree_hash).collect();
        for i in 0..hashes.len() {
            for j in (i + 1)..hashes.len() {
                assert_ne!(hashes[i], hashes[j], "heights {i} and {j} collide");
            }
        }
    }

    #[test]
    fn test_zero_subtree_hash_cached() {
        assert_eq!(zero_subtree_hash(7), zero_subtree_hash(7));
    }

    #[test]
    fn test_zero_subtree_hash_formula() {
        // Verify h(ZERO_SUBTREE_PREFIX || height.to_be_bytes()) directly.
        let mut data = [0u8; 5];
        data[0] = ZERO_SUBTREE_PREFIX;
        data[1..5].copy_from_slice(&3u32.to_be_bytes());
        assert_eq!(zero_subtree_hash(3), h(&data));
    }

    // -----------------------------------------------------------------------
    // Construction and basic properties
    // -----------------------------------------------------------------------

    #[test]
    fn test_empty_bloom_is_all_zero() {
        let bf = small_bloom();
        assert!(bf.bits.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_empty_bloom_merkleize_is_zero_subtree_root() {
        // 8 chunks = 2^3 → root should equal zero_subtree_hash(3).
        let bf = small_bloom();
        assert_eq!(bf.merkleize(), zero_subtree_hash(3));
    }

    #[test]
    fn test_merkleize_deterministic() {
        let mut bf1 = small_bloom();
        bf1.add(b"alice");
        let mut bf2 = small_bloom();
        bf2.add(b"alice");
        assert_eq!(bf1.merkleize(), bf2.merkleize());
    }

    #[test]
    fn test_merkleize_changes_after_add() {
        let mut bf = small_bloom();
        let r0 = bf.merkleize();
        bf.add(b"alice");
        assert_ne!(bf.merkleize(), r0);
    }

    // -----------------------------------------------------------------------
    // add / contains
    // -----------------------------------------------------------------------

    #[test]
    fn test_add_contains_basic() {
        let mut bf = small_bloom();
        assert!(!bf.contains(b"alice"));
        bf.add(b"alice");
        assert!(bf.contains(b"alice"));
    }

    #[test]
    fn test_combine_or() {
        let mut bf1 = small_bloom();
        bf1.add(b"alice");
        let mut bf2 = small_bloom();
        bf2.add(b"bob");
        let combined = bf1.combine_or(&bf2);
        assert!(combined.contains(b"alice"));
        assert!(combined.contains(b"bob"));
    }

    // -----------------------------------------------------------------------
    // prove_bit_set / verify_bloom_bit_set
    // -----------------------------------------------------------------------

    #[test]
    fn test_prove_bit_set_round_trip() {
        let mut bf = small_bloom();
        bf.add(b"alice");
        let bloom_root = bf.merkleize();
        let proofs = bf.prove_bit_set(b"alice", false).unwrap();
        assert_eq!(proofs.len(), K as usize);
        assert!(verify_bloom_bit_set(b"alice", M, K, LAM, &bloom_root, &proofs));
    }

    #[test]
    fn test_prove_bit_set_wrong_root_fails() {
        let mut bf = small_bloom();
        bf.add(b"alice");
        let proofs = bf.prove_bit_set(b"alice", false).unwrap();
        assert!(!verify_bloom_bit_set(
            b"alice",
            M,
            K,
            LAM,
            &[0u8; 32],
            &proofs
        ));
    }

    #[test]
    fn test_prove_bit_set_errors_when_key_absent() {
        let bf = small_bloom();
        assert_eq!(bf.prove_bit_set(b"alice", false).unwrap_err(), BloomError::KeyNotInFilter);
    }

    // -----------------------------------------------------------------------
    // prove_bit_zero / verify_bloom_bit_zero
    // -----------------------------------------------------------------------

    #[test]
    fn test_prove_bit_zero_empty_filter() {
        // Any key has zero bits in an empty filter.
        let bf = small_bloom();
        let bloom_root = bf.merkleize();
        let proof = bf.prove_bit_zero(b"alice", false).unwrap();
        assert!(verify_bloom_bit_zero(b"alice", M, K, LAM, &bloom_root, &proof));
    }

    #[test]
    fn test_prove_bit_zero_finds_non_member() {
        let mut bf = small_bloom();
        bf.add(b"alice");
        let bloom_root = bf.merkleize();
        // At least one of these candidates must not be a false positive.
        for key in [b"bob" as &[u8], b"carol", b"dave", b"eve", b"frank"].iter() {
            if let Ok(proof) = bf.prove_bit_zero(key, false) {
                assert!(verify_bloom_bit_zero(key, M, K, LAM, &bloom_root, &proof));
                return;
            }
        }
        panic!("all candidates were false positives — extremely unlikely with m=6");
    }

    #[test]
    fn test_prove_bit_zero_wrong_root_fails() {
        let bf = small_bloom();
        let proof = bf.prove_bit_zero(b"alice", false).unwrap();
        assert!(!verify_bloom_bit_zero(b"alice", M, K, LAM, &[0u8; 32], &proof));
    }

    // -----------------------------------------------------------------------
    // Serialization round-trips
    // -----------------------------------------------------------------------

    #[test]
    fn test_chunk_proof_serialize_deserialize() {
        let mut bf = small_bloom();
        bf.add(b"alice");
        for proof in bf.prove_bit_set(b"alice", false).unwrap() {
            let bytes = proof.serialize();
            let (decoded, off) = BloomChunkProof::deserialize(&bytes, 0).unwrap();
            assert_eq!(proof, decoded);
            assert_eq!(off, bytes.len());
        }
    }

    #[test]
    fn test_chunk_proof_deserialize_at_offset() {
        let mut bf = small_bloom();
        bf.add(b"x");
        let proof = bf.prove_bit_set(b"x", false).unwrap().remove(0);
        let mut data = vec![0xABu8; 10]; // 10-byte preamble
        data.extend(proof.serialize());
        let (decoded, off) = BloomChunkProof::deserialize(&data, 10).unwrap();
        assert_eq!(proof, decoded);
        assert_eq!(off, data.len());
    }

    #[test]
    fn test_zero_subtree_proof_serialize_deserialize() {
        let bf = small_bloom(); // all-zero → bit-zero proof will use Patricia anchor
        let proof = bf.prove_bit_zero(b"alice", false).unwrap();
        // For an all-zero filter the proof should use a zero-subtree anchor.
        assert!(proof.chunk_bytes.is_empty());
        assert!(proof.proof_start_height > 0);
        let bytes = proof.serialize();
        let (decoded, _) = BloomChunkProof::deserialize(&bytes, 0).unwrap();
        assert_eq!(proof, decoded);
    }

    // -----------------------------------------------------------------------
    // Patricia shortcut correctness (standard params m=20 k=3 lam=256)
    // -----------------------------------------------------------------------

    #[test]
    fn test_patricia_shortcut_bit_set() {
        let (m, k, lam) = (20u32, 3u32, 256u32);
        let mut bf = SimpleBloom::new(m, k, lam);
        bf.add(b"alice");
        let bloom_root = bf.merkleize();
        let proofs = bf.prove_bit_set(b"alice", false).unwrap();
        assert_eq!(proofs.len(), k as usize);
        assert!(verify_bloom_bit_set(b"alice", m, k, lam, &bloom_root, &proofs));
    }

    #[test]
    fn test_patricia_shortcut_bit_zero() {
        let (m, k, lam) = (20u32, 3u32, 256u32);
        let mut bf = SimpleBloom::new(m, k, lam);
        bf.add(b"alice");
        let bloom_root = bf.merkleize();
        let proof = bf.prove_bit_zero(b"charlie", false).unwrap();
        assert!(verify_bloom_bit_zero(b"charlie", m, k, lam, &bloom_root, &proof));
    }

    #[test]
    fn test_leaf_value_distinct_from_zero_subtree_hash() {
        // An all-zero leaf chunk is raw bytes [0u8; 32] for LAM=256,
        // which is distinct from zero_subtree_hash(0) = h(ZERO_SUBTREE_PREFIX).
        let leaf_val = zero_leaf_hash(32);
        assert_eq!(leaf_val, [0u8; 32]);
        assert_ne!(leaf_val, zero_subtree_hash(0));
        assert_ne!(leaf_val, zero_subtree_hash(1));
    }

    // -----------------------------------------------------------------------
    // BloomMultiProof tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_multi_proof_serialize_roundtrip() {
        let mut bf = small_bloom();
        bf.add(b"key");
        let proof = bf.prove_bit_set_multi(b"key", false).unwrap();
        let bytes = proof.serialize();
        let (decoded, off) = BloomMultiProof::deserialize(&bytes, 0).unwrap();
        assert_eq!(off, bytes.len());
        assert_eq!(proof, decoded);
    }

    #[test]
    fn test_prove_and_verify_multi() {
        let mut bf = small_bloom();
        bf.add(b"key");
        let bloom_root = bf.merkleize();
        let proof = bf.prove_bit_set_multi(b"key", false).unwrap();
        assert!(verify_bloom_multi_proof(b"key", M, K, LAM, &bloom_root, &proof));
    }

    #[test]
    fn test_multi_proof_wrong_root_fails() {
        let mut bf = small_bloom();
        bf.add(b"key");
        let proof = bf.prove_bit_set_multi(b"key", false).unwrap();
        assert!(!verify_bloom_multi_proof(b"key", M, K, LAM, &[0u8; 32], &proof));
    }

    #[test]
    fn test_multi_proof_wrong_key_fails() {
        let mut bf = small_bloom();
        bf.add(b"key");
        let bloom_root = bf.merkleize();
        let proof = bf.prove_bit_set_multi(b"key", false).unwrap();
        // Wrong key should fail (targets won't match).
        assert!(!verify_bloom_multi_proof(b"other", M, K, LAM, &bloom_root, &proof));
    }

    #[test]
    fn test_multi_proof_absent_key_errors() {
        let mut bf = small_bloom();
        bf.add(b"present");
        assert!(bf.prove_bit_set_multi(b"absent", false).is_err());
    }

    #[test]
    fn test_multi_vs_legacy_same_root() {
        // Both proof methods should reconstruct the same Merkle root.
        let mut bf = small_bloom();
        bf.add(b"alice");
        let bloom_root = bf.merkleize();

        let legacy_proofs = bf.prove_bit_set(b"alice", false).unwrap();
        let multi_proof = bf.prove_bit_set_multi(b"alice", false).unwrap();

        // Legacy: each individual proof reconstructs to bloom_root.
        for p in &legacy_proofs {
            assert_eq!(reconstruct_bloom_root(p, false), bloom_root);
        }
        // Multi: verifies against the same root.
        assert!(verify_bloom_multi_proof(b"alice", M, K, LAM, &bloom_root, &multi_proof));
    }

    #[test]
    fn test_multi_proof_many_keys() {
        let mut bf = small_bloom();
        let keys: Vec<Vec<u8>> = (0..20u32).map(|i| format!("key_{i}").into_bytes()).collect();
        for k in &keys {
            bf.add(k);
        }
        let bloom_root = bf.merkleize();
        for k in &keys {
            let proof = bf.prove_bit_set_multi(k, false).unwrap();
            assert!(
                verify_bloom_multi_proof(k, M, K, LAM, &bloom_root, &proof),
                "multi-proof failed for key {:?}",
                String::from_utf8_lossy(k)
            );
        }
    }

    #[test]
    fn test_multi_proof_paper_params() {
        let (m, k, lam) = (20u32, 2u32, 256u32);
        let mut bf = SimpleBloom::new(m, k, lam);
        bf.add(b"alice");
        bf.add(b"bob");
        let bloom_root = bf.merkleize();

        let proof = bf.prove_bit_set_multi(b"alice", false).unwrap();
        assert!(verify_bloom_multi_proof(b"alice", m, k, lam, &bloom_root, &proof));

        let proof_bob = bf.prove_bit_set_multi(b"bob", false).unwrap();
        assert!(verify_bloom_multi_proof(b"bob", m, k, lam, &bloom_root, &proof_bob));
    }

    #[test]
    fn test_multi_proof_tampered_chunk_fails() {
        let mut bf = small_bloom();
        bf.add(b"key");
        let bloom_root = bf.merkleize();
        let mut proof = bf.prove_bit_set_multi(b"key", false).unwrap();
        // Tamper with the first Raw slot's bytes.
        for slot in &mut proof.slots {
            if let MultiSlot::Raw { bytes, .. } = slot {
                if !bytes.is_empty() {
                    bytes[0] ^= 0xFF;
                    break;
                }
            }
        }
        assert!(!verify_bloom_multi_proof(b"key", M, K, LAM, &bloom_root, &proof));
    }

    #[test]
    fn test_multi_proof_tampered_aux_fails() {
        let mut bf = small_bloom();
        bf.add(b"key");
        let bloom_root = bf.merkleize();
        let mut proof = bf.prove_bit_set_multi(b"key", false).unwrap();
        // Tamper with the first aux hash.
        if !proof.aux_hashes.is_empty() {
            proof.aux_hashes[0] = [0xAA; 32];
        }
        assert!(!verify_bloom_multi_proof(b"key", M, K, LAM, &bloom_root, &proof));
    }

    #[test]
    fn test_multi_proof_saturated_bloom_use_all_one() {
        // Patricia regression: at m=14 with enough keys to saturate every
        // bit, prove_bit_set_multi(use_all_one=true) must verify against
        // merkleize_with_mode(true). The canonical root Patricia-collapses
        // all-0xFF subtrees; the prover and verifier must match.
        let (m, k, lam) = (14u32, 2u32, 256u32);
        let mut bf = SimpleBloom::new(m, k, lam);
        // Drive every byte to 0xFF by adding many keys.
        for i in 0u32..200_000 {
            bf.add(&i.to_be_bytes());
        }
        assert!(bf.bits.iter().all(|&b| b == 0xFF), "bloom not fully saturated");

        let bloom_root = bf.merkleize_with_mode(true);
        let proof = bf.prove_bit_set_multi(b"alice", true).unwrap();
        assert!(
            verify_bloom_multi_proof(b"alice", m, k, lam, &bloom_root, &proof),
            "multi-proof against fully-saturated bloom failed to verify"
        );
    }

    #[test]
    fn test_multi_proof_partially_saturated_use_all_one() {
        // More realistic regression: a high-load bloom where some near-root
        // subtrees are fully saturated but not all. Forces the prover to
        // descend into a target subtree whose bytes are all-0xFF — exactly
        // the case where multi_proof_collect previously diverged from
        // merkleize_with_mode(true).
        let (m, k, lam) = (14u32, 2u32, 256u32);
        let mut bf = SimpleBloom::new(m, k, lam);
        // 50k keys at m=14 saturates most chunks but not all.
        for i in 0u32..50_000 {
            bf.add(&i.to_be_bytes());
        }
        let saturated_chunks = bf
            .bits
            .chunks(lam as usize / 8)
            .filter(|c| c.iter().all(|&b| b == 0xFF))
            .count();
        assert!(saturated_chunks > 0, "test setup must produce some saturated chunks");

        let bloom_root = bf.merkleize_with_mode(true);
        // Try several keys to ensure at least one lands in a saturated subtree.
        let mut covered_saturated = false;
        for i in 0u32..500 {
            let key = format!("absent-{i}").into_bytes();
            if let Ok(proof) = bf.prove_bit_set_multi(&key, true) {
                assert!(
                    verify_bloom_multi_proof(&key, m, k, lam, &bloom_root, &proof),
                    "multi-proof verification failed for key {:?}",
                    String::from_utf8_lossy(&key),
                );
                // Track whether any chunk_index landed in a saturated chunk.
                for (ci, _) in &proof.targets {
                    let chunk_byte_lo = (*ci as usize) * (lam as usize / 8);
                    let chunk = &bf.bits[chunk_byte_lo..chunk_byte_lo + lam as usize / 8];
                    if chunk.iter().all(|&b| b == 0xFF) {
                        covered_saturated = true;
                    }
                }
            }
        }
        assert!(
            covered_saturated,
            "no probe key landed in a saturated chunk — coverage gap"
        );
    }

    #[test]
    fn test_multi_proof_size_savings() {
        // Verify that multi-proof is never larger than the legacy approach.
        let (m, k, lam) = (20u32, 2u32, 256u32);
        let mut bf = SimpleBloom::new(m, k, lam);
        for i in 0..100u32 {
            bf.add(&i.to_be_bytes());
        }
        let bloom_root = bf.merkleize();

        let mut total_legacy = 0usize;
        let mut total_multi = 0usize;
        for i in 0..100u32 {
            let key = i.to_be_bytes();
            let legacy = bf.prove_bit_set(&key, false).unwrap();
            let multi = bf.prove_bit_set_multi(&key, false).unwrap();
            assert!(verify_bloom_multi_proof(&key, m, k, lam, &bloom_root, &multi));
            let legacy_size: usize = legacy.iter().map(|p| p.serialize().len()).sum();
            let multi_size = multi.serialize().len();
            total_legacy += legacy_size;
            total_multi += multi_size;
        }
        // Multi-proof total should be strictly less than or equal to legacy.
        assert!(
            total_multi <= total_legacy,
            "multi ({total_multi} B) should not exceed legacy ({total_legacy} B)"
        );
    }

    // -------------------------------------------------------------------
    // merkleize_sparse / combine_or_sparse / combine_or_into
    // -------------------------------------------------------------------

    #[test]
    fn test_merkleize_sparse_empty() {
        let dense = SimpleBloom::new(M, K, LAM);
        let sparse_root = SimpleBloom::merkleize_sparse(&[], M, K, LAM);
        assert_eq!(dense.merkleize(), sparse_root);
    }

    #[test]
    fn test_merkleize_sparse_single_key() {
        let mut bf = SimpleBloom::new(M, K, LAM);
        bf.add(b"hello");
        let indices = bf.to_sparse();
        let sparse_root = SimpleBloom::merkleize_sparse(&indices, M, K, LAM);
        assert_eq!(bf.merkleize(), sparse_root);
    }

    #[test]
    fn test_merkleize_sparse_multiple_keys() {
        let mut bf = SimpleBloom::new(M, K, LAM);
        for key in [&b"alice"[..], b"bob", b"carol", b"dave"] {
            bf.add(key);
        }
        let indices = bf.to_sparse();
        let sparse_root = SimpleBloom::merkleize_sparse(&indices, M, K, LAM);
        assert_eq!(bf.merkleize(), sparse_root);
    }

    #[test]
    fn test_merkleize_sparse_larger_m() {
        // Test with larger parameters to exercise deeper Patricia trees.
        let m = 14;
        let k = 2;
        let lam = 256;
        let mut bf = SimpleBloom::new(m, k, lam);
        for i in 0u32..10 {
            bf.add(&i.to_be_bytes());
        }
        let indices = bf.to_sparse();
        let sparse_root = SimpleBloom::merkleize_sparse(&indices, m, k, lam);
        assert_eq!(bf.merkleize(), sparse_root);
    }

    #[test]
    fn test_combine_or_sparse_basic() {
        let mut a = SimpleBloom::new(M, K, LAM);
        a.add(b"alice");
        let mut b = SimpleBloom::new(M, K, LAM);
        b.add(b"bob");
        let dense_combined = a.combine_or(&b);

        let merged = combine_or_sparse(&a.to_sparse(), &b.to_sparse());
        assert_eq!(dense_combined.to_sparse(), merged);
    }

    #[test]
    fn test_combine_or_sparse_dedup() {
        // Same key in both → deduplicated in result.
        let mut a = SimpleBloom::new(M, K, LAM);
        a.add(b"alice");
        let merged = combine_or_sparse(&a.to_sparse(), &a.to_sparse());
        assert_eq!(a.to_sparse(), merged);
    }

    #[test]
    fn test_combine_or_into_equivalence() {
        let mut a = SimpleBloom::new(M, K, LAM);
        a.add(b"alice");
        let mut b = SimpleBloom::new(M, K, LAM);
        b.add(b"bob");

        let combined_old = a.combine_or(&b);
        a.combine_or_into(&b);
        assert_eq!(a.bits, combined_old.bits);
    }

    #[test]
    fn test_merkleize_sparse_matches_dense_after_combine() {
        // Verify that sparse combine + sparse merkleize == dense combine + dense merkleize.
        let mut a = SimpleBloom::new(M, K, LAM);
        a.add(b"x");
        let mut b = SimpleBloom::new(M, K, LAM);
        b.add(b"y");

        let dense = a.combine_or(&b);
        let dense_root = dense.merkleize();

        let merged = combine_or_sparse(&a.to_sparse(), &b.to_sparse());
        let sparse_root = SimpleBloom::merkleize_sparse(&merged, M, K, LAM);
        assert_eq!(dense_root, sparse_root);
    }

    // ------------------------------------------------------------------
    // Deep chunk-tree cache equivalence tests
    // ------------------------------------------------------------------

    /// Build a bloom with `n_keys` random-ish keys.
    fn make_test_bloom(m: u32, k: u32, lam: u32, n_keys: usize, seed: u64) -> SimpleBloom {
        let mut bf = SimpleBloom::new(m, k, lam);
        for i in 0..n_keys {
            let key = blake3::hash(&[seed.to_be_bytes().as_ref(), &(i as u64).to_be_bytes()].concat());
            bf.add(key.as_bytes());
        }
        bf
    }

    #[test]
    fn deep_cache_root_matches_merkleize() {
        // Root of cache (depth 0) must equal merkleize_with_mode(false).
        for &n_keys in &[0, 1, 16, 1024, 50_000] {
            let bf = make_test_bloom(20, 2, 256, n_keys, 0xCAFE);
            let cache = bf.compute_chunk_tree_cache_with_mode(false, 5);
            let root = bf.merkleize_with_mode(false);
            assert_eq!(cache[0], root, "cache root mismatch for n_keys={}", n_keys);
        }
    }

    #[test]
    fn deep_cache_chunk_proofs_byte_identical_to_shallow() {
        // Generated chunk proofs must byte-match the existing depth-2 cached path.
        let bf = make_test_bloom(20, 2, 256, 5000, 0xBEEF);
        let layer = bf.compute_layer_cache_with_mode(false).unwrap();
        let deep = bf.compute_chunk_tree_cache_with_mode(false, 5);

        // Sample a bunch of bit positions across the bloom and compare proofs.
        for i in 0..50 {
            // Use both set and unset positions.
            let bit_pos = (i * 37 * (1u64 << 17) as usize) % (1usize << 20);
            let p_shallow = bf.sparse_make_chunk_proof_cached(bit_pos, &layer, false);
            let p_deep = bf.sparse_make_chunk_proof_deep_cached(bit_pos, &deep, 5, false);
            assert_eq!(p_shallow.serialize(), p_deep.serialize(),
                "chunk-proof mismatch at bit_pos={}", bit_pos);
        }
    }

    #[test]
    fn deep_cache_check_and_prove_zero_matches_shallow() {
        let bf = make_test_bloom(20, 2, 256, 1000, 0x1234);
        let layer = bf.compute_layer_cache_with_mode(false).unwrap();
        let deep = bf.compute_chunk_tree_cache_with_mode(false, 5);

        for i in 0..100 {
            let key = format!("query_key_{}", i);
            let p_shallow = bf.check_and_prove_zero_cached(key.as_bytes(), &layer, false);
            let p_deep = bf.check_and_prove_zero_deep_cached(key.as_bytes(), &deep, 5, false);
            match (p_shallow, p_deep) {
                (None, None) => {}
                (Some(a), Some(b)) => assert_eq!(a.serialize(), b.serialize(),
                    "check_and_prove_zero proof mismatch for key={}", key),
                _ => panic!("check_and_prove_zero presence mismatch for key={}", key),
            }
        }
    }

    #[test]
    fn deep_cache_prove_bit_set_multi_matches_shallow() {
        let bf = make_test_bloom(20, 2, 256, 1000, 0x9999);

        // Insert known keys so prove_bit_set_multi succeeds.
        let mut bf2 = bf.clone();
        let known_keys: Vec<Vec<u8>> = (0..50).map(|i| format!("known_key_{}", i).into_bytes()).collect();
        for k in &known_keys { bf2.add(k); }
        let layer2 = bf2.compute_layer_cache_with_mode(false).unwrap();
        let deep2 = bf2.compute_chunk_tree_cache_with_mode(false, 5);

        for k in &known_keys {
            let p_shallow = bf2.prove_bit_set_multi_cached(k, &layer2, false).unwrap();
            let p_deep = bf2.prove_bit_set_multi_deep_cached(k, &deep2, 5, false).unwrap();
            assert_eq!(p_shallow.serialize(), p_deep.serialize(),
                "multi-proof mismatch for key={:?}", k);
        }
    }

    #[test]
    fn deep_cache_handles_use_all_one_mode() {
        // Saturated bloom: use_all_one=true should produce the canonical
        // one_subtree_hash root and chunk proofs that match shallow path.
        let mut bf = SimpleBloom::new(20, 2, 256);
        bf.bits.iter_mut().for_each(|b| *b = 0xFF);
        let layer = bf.compute_layer_cache_with_mode(true).unwrap();
        let deep = bf.compute_chunk_tree_cache_with_mode(true, 5);
        let shallow_root = bf.merkleize_with_mode(true);
        assert_eq!(cache_root(&deep), shallow_root);

        for i in 0..30 {
            let bit_pos = (i * 12345) % (1usize << 20);
            let p_shallow = bf.sparse_make_chunk_proof_cached(bit_pos, &layer, true);
            let p_deep = bf.sparse_make_chunk_proof_deep_cached(bit_pos, &deep, 5, true);
            assert_eq!(p_shallow.serialize(), p_deep.serialize(),
                "use_all_one chunk-proof mismatch at bit_pos={}", bit_pos);
        }
    }

    #[test]
    fn deep_cache_small_tree_clamps_skip() {
        // num_chunks < 2^leaf_skip_levels: cache should still produce correct root.
        // m=10, lam=64 → num_chunks = 1024/8 = 128 = 2^7.
        let bf = make_test_bloom(10, 2, 64, 30, 0x7777);
        let cache = bf.compute_chunk_tree_cache_with_mode(false, 10);
        let root = bf.merkleize_with_mode(false);
        assert_eq!(cache_root(&cache), root);
    }

    fn cache_root(cache: &[[u8; 32]]) -> [u8; 32] {
        cache[0]
    }
}
