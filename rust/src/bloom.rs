//! Bloom filter with sparse Bloom-Merkle tree and Merkle bit proofs.
//!
//! # Key types
//! - [`SimpleBloom`] — the Bloom filter itself
//! - [`BloomChunkProof`] — a Merkle proof for one zero bit; [`BloomMultiProof`] — one
//!   proof that all `k` bits of a key are set
//! - [`derive_bloom_bit_zero`] / [`verify_bloom_multi_proof`] — standalone verifiers
//! - [`reconstruct_bloom_root`] — Merkle path reconstruction (used by FMN verifiers)
//! - [`zero_subtree_hash`] — canonical hash for all-zero subtrees (uniform-subtree collapse, the sparse-Merkle default-hash trick)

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
// Zero-subtree hash (uniform-subtree collapse, the sparse-Merkle default-hash trick)
// ---------------------------------------------------------------------------

/// Tree heights are bounded by the bloom's chunk count (≤ 2^m / lam ≤ 2^32),
/// so the height arg to `zero_subtree_hash` / `one_subtree_hash` fits in
/// `0..=32`. We size the lookup table generously to 64 to be safe.
const ZERO_ONE_TABLE_SIZE: usize = 64;

/// How many levels of the chunk tree [`SimpleBloom::merkleize_par`] splits
/// across cores before handing the rest to the serial recursion.
///
/// 2^6 = 64 tasks fills any core count this runs on while keeping each task
/// large: at the design point's 2^22 chunks a task is 65,536 chunks, so the
/// `rayon::join` overhead is nothing against the work it guards.
const PAR_SPLIT_LEVELS: u32 = 6;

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
/// Formula: `blake3(ZERO_SUBTREE_PREFIX || height.to_be_bytes::<4>())`
pub fn zero_subtree_hash(height: u32) -> [u8; 32] {
    // The table is a cache for the heights real trees use; the formula is
    // the definition and holds for every height. Heights past the table
    // only arrive from malformed proofs (`proof_start_height` is a u16 off
    // the wire) — computing rather than indexing keeps a hostile proof a
    // rejected proof instead of a panicking verifier.
    match zero_table().get(height as usize) {
        Some(h) => *h,
        None => h2(&[ZERO_SUBTREE_PREFIX], &height.to_be_bytes()),
    }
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
// One-subtree hash (uniform-subtree collapse for saturated filters)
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
    // Table is a cache; formula is the definition — see
    // [`zero_subtree_hash`] for why out-of-table heights must not panic.
    match one_table().get(height as usize) {
        Some(h) => *h,
        None => h2(&[ONE_SUBTREE_PREFIX], &height.to_be_bytes()),
    }
}

/// The canonical Bloom Merkle root of a fully saturated filter — every one of
/// the `2^m` bits set: `one_subtree_hash(log₂(num_chunks))`.
///
/// Saturation rule: committed bloom roots use zero-mode uniform collapse
/// everywhere; the ONLY all-one special case is this whole-filter constant.
/// Set-bit proofs against it are the canonical empty proof
/// ([`saturated_multi_proof`]) — saturation implies every bit is set — and
/// zero-bit proofs cannot exist. No intermediate all-one subtree is ever
/// collapsed.
pub fn saturated_bloom_root(m: u32, lam: u32) -> [u8; 32] {
    one_subtree_hash(m - lam.trailing_zeros())
}

/// The canonical bit-set multi-proof for a saturated filter: empty, and valid
/// against [`saturated_bloom_root`] for every key (each bit is vacuously set).
pub fn saturated_multi_proof() -> BloomMultiProof {
    BloomMultiProof {
        targets: Vec::new(),
        slots: Vec::new(),
        aux_hashes: Vec::new(),
    }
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
// Word-batched byte-slice primitives
// ---------------------------------------------------------------------------

/// True iff every byte in `bytes` equals `sentinel`.
///
/// The uniform collapse checks scan up to half a filter (8MiB at m=27) per
/// call; a byte-at-a-time `all()` compiles to a branch per byte because of
/// the early exit. Batching into 64-byte blocks of u64 XOR/OR lets LLVM
/// vectorize the block body while keeping early exit at block granularity.
#[inline]
fn range_is_uniform(bytes: &[u8], sentinel: u8) -> bool {
    let word = u64::from_ne_bytes([sentinel; 8]);
    let mut blocks = bytes.chunks_exact(64);
    for block in &mut blocks {
        let mut acc = 0u64;
        for w in block.chunks_exact(8) {
            acc |= u64::from_ne_bytes(w.try_into().unwrap()) ^ word;
        }
        if acc != 0 {
            return false;
        }
    }
    let rem = blocks.remainder();
    let mut words = rem.chunks_exact(8);
    for w in &mut words {
        if u64::from_ne_bytes(w.try_into().unwrap()) != word {
            return false;
        }
    }
    words.remainder().iter().all(|&b| b == sentinel)
}

/// `dst[i] |= src[i]` over equal-length slices, 8 bytes at a time.
#[inline]
fn or_bytes_into(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    let mut d = dst.chunks_exact_mut(8);
    let mut s = src.chunks_exact(8);
    for (dw, sw) in (&mut d).zip(&mut s) {
        let w = u64::from_ne_bytes(dw.try_into().unwrap())
            | u64::from_ne_bytes(sw.try_into().unwrap());
        dw.copy_from_slice(&w.to_ne_bytes());
    }
    for (db, &sb) in d.into_remainder().iter_mut().zip(s.remainder()) {
        *db |= sb;
    }
}

/// The set-bit positions of a bit array, ascending, allocating nothing.
///
/// Same bit numbering as [`SimpleBloom::to_sparse`] — LSB-first within each
/// byte — and the same word-at-a-time scan, so the two agree by
/// construction. Used where a dense filter has to be re-encoded without
/// paying `4` bytes a set bit for the intermediate list.
pub fn set_bit_positions(bits: &[u8]) -> impl Iterator<Item = u32> + '_ {
    // `chunks(8)` rather than `chunks_exact`, so a trailing partial word is
    // covered by the same code path (zero-padded, so its absent bits read
    // as clear).
    bits.chunks(8).enumerate().flat_map(|(w, bytes)| {
        let mut window = [0u8; 8];
        window[..bytes.len()].copy_from_slice(bytes);
        let mut word = u64::from_le_bytes(window);
        let base = (w as u32) * 64;
        std::iter::from_fn(move || {
            if word == 0 {
                return None;
            }
            let t = word.trailing_zeros();
            word &= word - 1;
            Some(base + t)
        })
    })
}

/// `dst |= ones` over the bit range `[lo, hi)`, LSB-first within each byte.
///
/// Whole bytes are filled with one `fill`; only the two edge bytes are
/// masked. The complement of a short zero list is ORed in this way, which
/// is the only shape where a filter's own encoding names what is NOT set.
pub fn or_bit_range_into(dst: &mut [u8], lo: u64, hi: u64) {
    // Clamped to the array rather than asserted: the range comes from a
    // filter's own encoding, which a state file may have corrupted, and a
    // wrong root is the right answer to that — not a panic.
    let cap = (dst.len() as u64) * 8;
    let hi = hi.min(cap);
    if hi <= lo {
        return;
    }
    let last = hi - 1;
    let (lo_byte, hi_byte) = ((lo / 8) as usize, (last / 8) as usize);
    if lo_byte == hi_byte {
        let mask = (0xFFu8 << (lo % 8)) & (0xFFu8 >> (7 - (last % 8)));
        dst[lo_byte] |= mask;
        return;
    }
    dst[lo_byte] |= 0xFFu8 << (lo % 8);
    dst[lo_byte + 1..hi_byte].fill(0xFF);
    dst[hi_byte] |= 0xFFu8 >> (7 - (last % 8));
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
/// `proof_start_height` implements the uniform collapse when `chunk_bytes`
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
/// A collapsed `AllZero` slot covers a uniformly-empty `2^height`-chunk-aligned
/// subtree starting at `start_chunk`: the subtree's hash is
/// `zero_subtree_hash(height)` and the verifier consumes no `aux_hashes`
/// inside it. This mirrors the uniform collapse `merkleize` applies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MultiSlot {
    /// Single-chunk leaf — `bytes.len() == lam/8`.
    Raw     { start_chunk: u32, bytes: Vec<u8> },
    /// `2^height`-chunk subtree, all-`0x00`; subtree hash =
    /// `zero_subtree_hash(height)`. A bit-set proof's target subtree is
    /// never all-zero, so an honest prover never emits one and the
    /// verifier rejects it; the prover's DFS keeps the arm so that it
    /// mirrors `sparse_chunk_hash` exactly.
    AllZero { start_chunk: u32, height: u8 },
}

const MULTI_SLOT_TAG_RAW:      u8 = 0;
// Wire tag 1 is unassigned.
const MULTI_SLOT_TAG_ALL_ZERO: u8 = 2;

impl MultiSlot {
    fn start_chunk(&self) -> u32 {
        match *self {
            MultiSlot::Raw     { start_chunk, .. } => start_chunk,
            MultiSlot::AllZero { start_chunk, .. } => start_chunk,
        }
    }

    /// Number of chunks this slot spans (1 for Raw, `2^height` for a
    /// collapsed slot). Heights come off the wire, so an over-wide one yields 0
    /// — a span no frame and no target range can match — rather than a
    /// shift overflow.
    fn span_chunks(&self) -> u32 {
        match *self {
            MultiSlot::Raw     { .. } => 1,
            MultiSlot::AllZero { height, .. } => 1u32.checked_shl(height as u32).unwrap_or(0),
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
///                     tag = 2 (AllZero) → height (u8)
/// num_aux_hashes    : u16
/// per aux hash      : [u8; 32]
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloomMultiProof {
    /// `(chunk_index, bit_position)` for each of the k hash targets,
    /// sorted by `chunk_index` (ties broken by `bit_position`).
    pub targets: Vec<(u32, u16)>,
    /// Slots in DFS order.  Each slot covers ≥1 target chunk; collapsed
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
                MULTI_SLOT_TAG_ALL_ZERO => {
                    if data.len() < off + 1 {
                        return Err(BloomError::DeserializationError(
                            "BloomMultiProof: slot height truncated".into(),
                        ));
                    }
                    let height = data[off];
                    off += 1;
                    MultiSlot::AllZero { start_chunk, height }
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
#[derive(Clone, PartialEq, Eq)]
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

    /// OR `other` into this filter in place, without allocating a third.
    ///
    /// The running filter over the open bucket is maintained this way: the
    /// alternative, [`combine_or`](Self::combine_or), allocates and copies
    /// a whole `2^m / 8`-byte array per call, which is 128 MB at the m = 30
    /// design point.
    pub fn or_in(&mut self, other: &SimpleBloom) {
        assert_eq!(
            (self.m, self.k, self.lam),
            (other.m, other.k, other.lam),
            "or_in: parameter mismatch"
        );
        or_bytes_into(&mut self.bits, &other.bits);
    }

    /// Set the bits at `positions` (bit indices into a `2^m`-bit array).
    ///
    /// The sparse counterpart of [`or_in`](Self::or_in): ORing a filter
    /// held as bit indices costs `O(|positions|)` rather than a scan of
    /// `2^m / 8` bytes, which is how a single leaf folds into the running
    /// filter on the commit path.
    pub fn set_positions(&mut self, positions: &[u32]) {
        let n_bits = 1u64 << self.m;
        for &p in positions {
            assert!((p as u64) < n_bits, "bit {p} is outside a 2^{} filter", self.m);
            self.bits[p as usize / 8] |= 1 << (p % 8);
        }
    }

    /// OR-combine two filters with identical `(m, k, lam)`.
    pub fn combine_or(&self, other: &SimpleBloom) -> SimpleBloom {
        assert_eq!(
            (self.m, self.k, self.lam),
            (other.m, other.k, other.lam),
            "combine_or: parameter mismatch"
        );
        let mut result = SimpleBloom::new(self.m, self.k, self.lam);
        result.bits.copy_from_slice(&self.bits);
        or_bytes_into(&mut result.bits, &other.bits);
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
        // Little-endian u64 words keep the bit numbering identical to the
        // byte-at-a-time scan: word bit `t` is byte `t/8`, bit `t%8`, so
        // `base + trailing_zeros` yields indices in ascending order.
        let mut result = Vec::new();
        let mut words = self.bits.chunks_exact(8);
        let mut base: u32 = 0;
        for w in &mut words {
            let mut word = u64::from_le_bytes(w.try_into().unwrap());
            while word != 0 {
                result.push(base + word.trailing_zeros());
                word &= word - 1;
            }
            base += 64;
        }
        for &byte in words.remainder() {
            let mut b = byte;
            while b != 0 {
                result.push(base + b.trailing_zeros());
                b &= b - 1;
            }
            base += 8;
        }
        result
    }

    /// [`to_sparse`](Self::to_sparse) without the vector: the set bits in
    /// ascending order, straight off the bit array.
    ///
    /// For packing a dense filter into its persisted encoding, where
    /// materializing the indices first would cost `4` bytes a bit — 524 MB
    /// for one in-bucket root at the m = 30 design point, against a 134 MB
    /// array and a ~118 MB blob.
    pub fn positions(&self) -> impl Iterator<Item = u32> + '_ {
        set_bit_positions(&self.bits)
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
    // Bloom Merkle tree (sparse / uniform-collapse variant)
    // ------------------------------------------------------------------

    /// Recursively compute the Bloom Merkle hash for chunks `[chunk_lo, chunk_hi)`.
    ///
    /// **Uniform-subtree collapse** (the sparse-Merkle default-hash trick):
    /// an all-zero internal subtree of `n` chunks is collapsed to
    /// `zero_subtree_hash(log₂ n)` — a single Blake3 call — rather than
    /// recursing. Leaf nodes (single chunk) use raw bytes when
    /// chunk_byte_len == 32, otherwise `blake3(chunk_bytes)`.
    fn sparse_chunk_hash(&self, chunk_lo: usize, chunk_hi: usize) -> [u8; 32] {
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

        // Internal node: short-circuit on an all-zero range.
        if range_is_uniform(&self.bits[byte_lo..byte_hi], 0x00) {
            return zero_subtree_hash(n.trailing_zeros());
        }

        let mid = chunk_lo + n / 2;
        let left = self.sparse_chunk_hash(chunk_lo, mid);
        let right = self.sparse_chunk_hash(mid, chunk_hi);
        h2(&left, &right)
    }

    /// True iff every bit of the filter is set.
    pub fn is_saturated(&self) -> bool {
        range_is_uniform(&self.bits, 0xFF)
    }

    /// Compute the Bloom Merkle root — the committed digest of all chunks.
    ///
    /// Applies the saturation rule: a fully saturated filter commits to the
    /// canonical [`saturated_bloom_root`] constant; everything else uses
    /// zero-mode uniform collapse.
    pub fn merkleize(&self) -> [u8; 32] {
        if self.is_saturated() {
            return saturated_bloom_root(self.m, self.lam);
        }
        self.sparse_chunk_hash(0, self.num_chunks)
    }

    /// [`merkleize`](Self::merkleize) across cores — byte-identical, for the
    /// COMMIT path only.
    ///
    /// The running filter's root enters the head, so a commit pays one of
    /// these. Measured at the m = 30 design point it is ~270 ms once the
    /// filter is dense, which is the whole per-epoch budget spent before the
    /// auditor does anything — and it cannot usefully be made incremental
    /// there, because a 65,536-entry leaf touches 3.1% of a 2^22-chunk
    /// filter, so ~98% of the cells at any reasonable cache skip are dirty
    /// every epoch. What it can be is parallel: the chunk tree is a pure
    /// function of the bit array, so the two halves of every internal node
    /// are independent.
    ///
    /// Not for serving or verifying. Proof generation stays single-threaded
    /// by design, and a verifier gets no say in how many cores it has.
    pub fn merkleize_par(&self) -> [u8; 32] {
        if self.is_saturated() {
            return saturated_bloom_root(self.m, self.lam);
        }
        self.par_chunk_hash(0, self.num_chunks, PAR_SPLIT_LEVELS)
    }

    /// The parallel half of [`merkleize_par`](Self::merkleize_par). Splits
    /// the top `depth` levels and hands the rest to the serial form, so the
    /// uniform short-circuit and the hashing are literally the same code
    /// below the split — which is what keeps the root identical.
    fn par_chunk_hash(&self, chunk_lo: usize, chunk_hi: usize, depth: u32) -> [u8; 32] {
        let n = chunk_hi - chunk_lo;
        if depth == 0 || n <= 1 {
            return self.sparse_chunk_hash(chunk_lo, chunk_hi);
        }
        // The same short-circuit the serial form applies at every internal
        // node. Omitting it here would not just be slower: a uniform range
        // hashes to `zero_subtree_hash`, not to the fold of its halves.
        let byte_lo = chunk_lo * self.chunk_byte_len;
        let byte_hi = chunk_hi * self.chunk_byte_len;
        if range_is_uniform(&self.bits[byte_lo..byte_hi], 0x00) {
            return zero_subtree_hash(n.trailing_zeros());
        }
        let mid = chunk_lo + n / 2;
        let (left, right) = rayon::join(
            || self.par_chunk_hash(chunk_lo, mid, depth - 1),
            || self.par_chunk_hash(mid, chunk_hi, depth - 1),
        );
        h2(&left, &right)
    }

    // ------------------------------------------------------------------
    // Layer cache (depth-2 quarter hashes)
    // ------------------------------------------------------------------

    /// Compute the 4 hashes at depth 2 of the bloom Merkle tree (the 4
    /// quarter-subtrees).  Returns `None` if `num_chunks < 4`.
    pub fn compute_layer_cache(&self) -> Option<[[u8; 32]; 4]> {
        if self.num_chunks < 4 {
            return None;
        }
        let q = self.num_chunks / 4;
        Some([
            self.sparse_chunk_hash(0, q),
            self.sparse_chunk_hash(q, 2 * q),
            self.sparse_chunk_hash(2 * q, 3 * q),
            self.sparse_chunk_hash(3 * q, self.num_chunks),
        ])
    }

    /// Compute layer cache from sparse bit indices (no dense allocation).
    ///
    /// Returns `None` if `num_chunks < 4`, or if the filter is fully
    /// saturated (the canonical constant root has no quarter decomposition —
    /// proofs against it are empty and never consult a layer cache).
    pub fn compute_layer_cache_sparse(
        indices: &[u32], m: u32, _k: u32, lam: u32,
    ) -> Option<[[u8; 32]; 4]> {
        let total_bits = 1usize << m;
        if indices.len() == total_bits {
            return None;
        }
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
            // In usize, not u32: the last quarter's EXCLUSIVE bound is `2^m`,
            // which does not fit in a u32 at m = 32 even though every bit
            // POSITION does. As a u32 it wrapped to 0, and the slice below
            // panicked with "slice index starts at N but ends at 0" — the
            // first thing that stops m = 32 on the server's commit path.
            let bit_lo = chunk_lo * lam as usize;
            let bit_hi = chunk_hi * lam as usize;
            let start = indices.partition_point(|&v| (v as usize) < bit_lo);
            let end = indices.partition_point(|&v| (v as usize) < bit_hi);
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
    // The 4-quarter `compute_layer_cache` only short-circuits the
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
    pub fn compute_chunk_tree_cache(&self, leaf_skip_levels: u32) -> Vec<[u8; 32]> {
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
            cache[bottom_offset + i] = self.sparse_chunk_hash(chunk_lo, chunk_hi);
        }

        self.fold_deep_cache_up(&mut cache, max_cached_depth, effective_skip);
        cache
    }

    /// [`compute_chunk_tree_cache`](Self::compute_chunk_tree_cache)
    /// with the bottom cells hashed across cores. Same bytes, slot for slot:
    /// each bottom cell is `sparse_chunk_hash` over its own chunk range, which
    /// reads nothing but the bit array, and the fold above them is the one
    /// serial routine both builders share.
    ///
    /// For PRECOMPUTE only — a bench or a build with the machine to itself.
    /// The serial form stays what serving calls: proving is single-threaded
    /// by design. What this attacks: the bottom level is `2^(l - skip)` cells
    /// of `2^skip` chunks, every chunk hashed once, ~0.55 s at m = 31; a
    /// bench sweep builds a dozen of these, one per dense in-bucket node, and
    /// did so one after another on one core.
    pub fn compute_chunk_tree_cache_par(&self, leaf_skip_levels: u32) -> Vec<[u8; 32]> {
        use rayon::prelude::*;
        let l = (self.num_chunks as u64).trailing_zeros();
        let effective_skip = leaf_skip_levels.min(l);
        let max_cached_depth = l - effective_skip;
        let total_entries = (1usize << (max_cached_depth + 1)) - 1;
        let mut cache = vec![[0u8; 32]; total_entries];

        let bottom_count = 1usize << max_cached_depth;
        let bottom_chunk_size = 1usize << effective_skip;
        let bottom_offset = (1usize << max_cached_depth) - 1;
        cache[bottom_offset..bottom_offset + bottom_count]
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, slot)| {
                let chunk_lo = i * bottom_chunk_size;
                let chunk_hi = chunk_lo + bottom_chunk_size;
                *slot = self.sparse_chunk_hash(chunk_lo, chunk_hi);
            });

        self.fold_deep_cache_up(&mut cache, max_cached_depth, effective_skip);
        cache
    }

    /// The upper levels of a deep chunk-tree cache, from a filled bottom
    /// level: shared by the serial and parallel builders.
    fn fold_deep_cache_up(&self, cache: &mut [[u8; 32]], max_cached_depth: u32, effective_skip: u32) {
        // Upper levels: bottom-up. Collapse check at each parent because
        // h2(canon_left, canon_right) != canon_parent in general; matching
        // sparse_chunk_hash semantics requires the uniform-range check.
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
                if range_is_uniform(&self.bits[byte_lo..byte_hi], 0x00) {
                    cache[offset + i] = zero_subtree_hash(subtree_chunks.trailing_zeros());
                } else {
                    let left = cache[child_offset + 2 * i];
                    let right = cache[child_offset + 2 * i + 1];
                    cache[offset + i] = h2(&left, &right);
                }
            }
        }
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
    ) -> [u8; 32] {
        let n = chunk_hi - chunk_lo;
        let l = (self.num_chunks as u64).trailing_zeros();
        let effective_skip = leaf_skip_levels.min(l);
        let min_cached_size = 1usize << effective_skip;
        if n < min_cached_size {
            // Below cache cap: recurse on bloom bytes.
            return self.sparse_chunk_hash(chunk_lo, chunk_hi);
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
    ) -> BloomChunkProof {
        let chunk_idx = bit_pos / self.lam as usize;
        let bit_within_chunk = (bit_pos % self.lam as usize) as u16;

        // Special case: entire filter is zero (matches the existing path).
        if self.num_chunks > 1 && range_is_uniform(&self.bits, 0x00) {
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

            if tgt_n > 1 && range_is_uniform(&self.bits[tgt_byte_lo..tgt_byte_hi], 0x00) {
                proof_start_height = tgt_n.trailing_zeros() as u16;
                path_rtl.push((
                    self.cached_chunk_hash_deep(sib_lo, sib_hi, cache, leaf_skip_levels),
                    i_am_left,
                ));
                early_exit = true;
                break;
            }

            path_rtl.push((
                self.cached_chunk_hash_deep(sib_lo, sib_hi, cache, leaf_skip_levels),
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
    ) -> Option<BloomChunkProof> {
        let positions = self.hashes(key);
        for &bit_pos in &positions {
            if !self.bit_is_set(bit_pos) {
                return Some(self.sparse_make_chunk_proof_deep_cached(bit_pos, cache, leaf_skip_levels));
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
    ) -> [u8; 32] {
        let n = chunk_hi - chunk_lo;
        let byte_lo = chunk_lo * self.chunk_byte_len;
        let byte_hi = chunk_hi * self.chunk_byte_len;

        if n >= 2 && range_is_uniform(&self.bits[byte_lo..byte_hi], 0x00) {
            let height = n.trailing_zeros() as u8;
            slots.push(MultiSlot::AllZero { start_chunk: chunk_lo as u32, height });
            return zero_subtree_hash(height as u32);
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
                let lh = self.cached_chunk_hash_deep(chunk_lo, mid, cache, leaf_skip_levels);
                aux_hashes.push(lh);
                let rh = self.multi_proof_collect_deep_cached(
                    mid, chunk_hi, right_targets, aux_hashes, slots, cache, leaf_skip_levels,
                );
                h2(&lh, &rh)
            }
            (false, true) => {
                let lh = self.multi_proof_collect_deep_cached(
                    chunk_lo, mid, left_targets, aux_hashes, slots, cache, leaf_skip_levels,
                );
                let rh = self.cached_chunk_hash_deep(mid, chunk_hi, cache, leaf_skip_levels);
                aux_hashes.push(rh);
                h2(&lh, &rh)
            }
            (false, false) => {
                let lh = self.multi_proof_collect_deep_cached(
                    chunk_lo, mid, left_targets, aux_hashes, slots, cache, leaf_skip_levels,
                );
                let rh = self.multi_proof_collect_deep_cached(
                    mid, chunk_hi, right_targets, aux_hashes, slots, cache, leaf_skip_levels,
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
        // Saturation rule: indices are sorted + deduplicated, so a full-length
        // list means every bit is set → the canonical constant.
        if indices.len() == total_bits {
            return saturated_bloom_root(m, lam);
        }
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
        or_bytes_into(&mut self.bits, &other.bits);
    }

    // ------------------------------------------------------------------
    // Bit proofs
    // ------------------------------------------------------------------

    pub(crate) fn bit_is_set(&self, bit_pos: usize) -> bool {
        (self.bits[bit_pos / 8] >> (bit_pos % 8)) & 1 == 1
    }

    /// Build a `BloomChunkProof` for the bit at position `bit_pos`.
    ///
    /// Descends root→leaf, collecting sibling hashes.  Stops early if the
    /// target sub-range is uniformly zero and size > 1 (uniform collapse),
    /// anchoring the proof at that subtree.
    fn sparse_make_chunk_proof(&self, bit_pos: usize) -> BloomChunkProof {
        let chunk_idx = bit_pos / self.lam as usize;
        let bit_within_chunk = (bit_pos % self.lam as usize) as u16;

        // Special case: entire filter is zero and has more than one chunk.
        if self.num_chunks > 1 && range_is_uniform(&self.bits, 0x00) {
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

            // If the target sub-range is all zero and size > 1,
            // anchor the proof here instead of descending further.
            if tgt_n > 1 && range_is_uniform(&self.bits[tgt_byte_lo..tgt_byte_hi], 0x00) {
                proof_start_height = tgt_n.trailing_zeros() as u16;
                path_rtl.push((self.sparse_chunk_hash(sib_lo, sib_hi), i_am_left));
                early_exit = true;
                break;
            }

            // Normal descent.
            path_rtl.push((self.sparse_chunk_hash(sib_lo, sib_hi), i_am_left));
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

    /// A proof that one of the `k` hash positions for `key` is a zero bit —
    /// `None` when every position is set (the key is in the filter, or a
    /// false positive).
    pub fn check_and_prove_zero(&self, key: &[u8]) -> Option<BloomChunkProof> {
        let positions = self.hashes(key);
        for &bit_pos in &positions {
            if !self.bit_is_set(bit_pos) {
                return Some(self.sparse_make_chunk_proof(bit_pos));
            }
        }
        None
    }

    // ------------------------------------------------------------------
    // Cache-accelerated proof generation
    // ------------------------------------------------------------------

    /// Compute a subtree hash using the layer cache when the range matches
    /// a cached quarter or half.  Falls back to `sparse_chunk_hash` otherwise.
    fn cached_chunk_hash(&self, chunk_lo: usize, chunk_hi: usize, cache: &[[u8; 32]; 4]) -> [u8; 32] {
        let q = self.num_chunks / 4;
        let n = chunk_hi - chunk_lo;
        // Exact quarter match
        if n == q {
            if chunk_lo == 0     { return cache[0]; }
            if chunk_lo == q     { return cache[1]; }
            if chunk_lo == 2 * q { return cache[2]; }
            if chunk_lo == 3 * q { return cache[3]; }
        }
        // Half match (combine two cached quarters, respecting the uniform collapse)
        if n == 2 * q {
            let byte_lo = chunk_lo * self.chunk_byte_len;
            let byte_hi = chunk_hi * self.chunk_byte_len;
            // Must check for collapse before combining, because
            // collapsed_hash(h) != h2(collapsed_hash(h-1), collapsed_hash(h-1))
            if range_is_uniform(&self.bits[byte_lo..byte_hi], 0x00) {
                return zero_subtree_hash(n.trailing_zeros());
            }
            if chunk_lo == 0 {
                return h2(&cache[0], &cache[1]);
            }
            if chunk_lo == 2 * q {
                return h2(&cache[2], &cache[3]);
            }
        }
        self.sparse_chunk_hash(chunk_lo, chunk_hi)
    }

    /// Cache-accelerated version of [`sparse_make_chunk_proof`].
    ///
    /// Uses the layer cache for sibling hash lookups, avoiding recomputation
    /// of the top 2 levels of the bloom Merkle tree.
    fn sparse_make_chunk_proof_cached(&self, bit_pos: usize, cache: &[[u8; 32]; 4]) -> BloomChunkProof {
        let chunk_idx = bit_pos / self.lam as usize;
        let bit_within_chunk = (bit_pos % self.lam as usize) as u16;

        // Special case: entire filter is zero.
        if self.num_chunks > 1 && range_is_uniform(&self.bits, 0x00) {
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

            if tgt_n > 1 && range_is_uniform(&self.bits[tgt_byte_lo..tgt_byte_hi], 0x00) {
                proof_start_height = tgt_n.trailing_zeros() as u16;
                path_rtl.push((self.cached_chunk_hash(sib_lo, sib_hi, cache), i_am_left));
                early_exit = true;
                break;
            }

            path_rtl.push((self.cached_chunk_hash(sib_lo, sib_hi, cache), i_am_left));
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
    pub fn check_and_prove_zero_cached(&self, key: &[u8], cache: &[[u8; 32]; 4]) -> Option<BloomChunkProof> {
        let positions = self.hashes(key);
        for &bit_pos in &positions {
            if !self.bit_is_set(bit_pos) {
                return Some(self.sparse_make_chunk_proof_cached(bit_pos, cache));
            }
        }
        None
    }

    /// Cache-accelerated version of [`prove_bit_set_multi`].
    pub fn prove_bit_set_multi_cached(
        &self, key: &[u8], cache: &[[u8; 32]; 4],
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
        );

        Ok(BloomMultiProof { targets, slots, aux_hashes })
    }

    /// Cache-accelerated DFS helper for multi-proof generation.
    ///
    /// Uses the layer cache for auxiliary subtree hashes instead of recursing.
    /// Collapse logic mirrors the non-cached path.
    fn multi_proof_collect_cached(
        &self,
        chunk_lo: usize,
        chunk_hi: usize,
        target_chunks: &[u32],
        aux_hashes: &mut Vec<[u8; 32]>,
        slots: &mut Vec<MultiSlot>,
        cache: &[[u8; 32]; 4],
    ) -> [u8; 32] {
        let n = chunk_hi - chunk_lo;
        let byte_lo = chunk_lo * self.chunk_byte_len;
        let byte_hi = chunk_hi * self.chunk_byte_len;

        if n >= 2 && range_is_uniform(&self.bits[byte_lo..byte_hi], 0x00) {
            let height = n.trailing_zeros() as u8;
            slots.push(MultiSlot::AllZero { start_chunk: chunk_lo as u32, height });
            return zero_subtree_hash(height as u32);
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
                let lh = self.cached_chunk_hash(chunk_lo, mid, cache);
                aux_hashes.push(lh);
                let rh = self.multi_proof_collect_cached(
                    mid, chunk_hi, right_targets, aux_hashes, slots, cache,
                );
                h2(&lh, &rh)
            }
            (false, true) => {
                // All targets left; right is auxiliary — use cache.
                let lh = self.multi_proof_collect_cached(
                    chunk_lo, mid, left_targets, aux_hashes, slots, cache,
                );
                let rh = self.cached_chunk_hash(mid, chunk_hi, cache);
                aux_hashes.push(rh);
                h2(&lh, &rh)
            }
            (false, false) => {
                let lh = self.multi_proof_collect_cached(
                    chunk_lo, mid, left_targets, aux_hashes, slots, cache,
                );
                let rh = self.multi_proof_collect_cached(
                    mid, chunk_hi, right_targets, aux_hashes, slots, cache,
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

    /// Return a combined proof that all k bits for `key` are set: a single
    /// [`BloomMultiProof`] whose k Merkle paths share their sibling hashes.
    pub fn prove_bit_set_multi(&self, key: &[u8]) -> Result<BloomMultiProof, BloomError> {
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

        self.multi_proof_collect(0, self.num_chunks, &unique_chunks, &mut aux_hashes, &mut slots);

        Ok(BloomMultiProof { targets, slots, aux_hashes })
    }

    /// Recursive DFS helper for multi-proof generation.
    ///
    /// Mirrors `sparse_chunk_hash` exactly on the uniform-collapse decision:
    /// when entering a target-containing subtree whose bytes are uniformly
    /// `0x00`, emit a collapsed slot covering the whole subtree and return
    /// the canonical `zero_subtree_hash`. Without this, the reconstructed
    /// root would diverge from `merkleize`.
    fn multi_proof_collect(
        &self,
        chunk_lo: usize,
        chunk_hi: usize,
        target_chunks: &[u32],
        aux_hashes: &mut Vec<[u8; 32]>,
        slots: &mut Vec<MultiSlot>,
    ) -> [u8; 32] {
        let n = chunk_hi - chunk_lo;
        let byte_lo = chunk_lo * self.chunk_byte_len;
        let byte_hi = chunk_hi * self.chunk_byte_len;

        // Uniform collapse: an all-zero target subtree hashes to a collapse
        // anchor under the canonical merkleization. Emit a collapsed slot
        // covering all targets within and skip descent. Only fires for
        // n >= 2 (sparse_chunk_hash leaf-level does not collapse at n == 1).
        if n >= 2 && range_is_uniform(&self.bits[byte_lo..byte_hi], 0x00) {
            let height = n.trailing_zeros() as u8;
            slots.push(MultiSlot::AllZero { start_chunk: chunk_lo as u32, height });
            return zero_subtree_hash(height as u32);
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
                let lh = self.sparse_chunk_hash(chunk_lo, mid);
                aux_hashes.push(lh);
                let rh = self.multi_proof_collect(mid, chunk_hi, right_targets, aux_hashes, slots);
                h2(&lh, &rh)
            }
            (false, true) => {
                let lh = self.multi_proof_collect(chunk_lo, mid, left_targets, aux_hashes, slots);
                let rh = self.sparse_chunk_hash(mid, chunk_hi);
                aux_hashes.push(rh);
                h2(&lh, &rh)
            }
            (false, false) => {
                let lh = self.multi_proof_collect(chunk_lo, mid, left_targets, aux_hashes, slots);
                let rh = self.multi_proof_collect(mid, chunk_hi, right_targets, aux_hashes, slots);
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

/// Is `proof.path` the Merkle path OF `proof.chunk_index`?
///
/// A chunk proof's `(chunk_index, bit_position)` is checked against the
/// key's positions, but the path is what reaches the committed root, and
/// a path says nothing about which leaf it starts from unless its shape
/// is forced: the anchor height plus the number of steps must reach the
/// root (`log2(2^m / lam)` levels), and the step at height `h` must sit on
/// the side `chunk_index`'s bit `h` names. Without this, the honest path
/// of ANY all-zero chunk or all-zero subtree of the filter, relabelled
/// with the key's position, folds to the real root and "proves" a present
/// key absent (2026-10-07; every absence proof was forgeable). Honest
/// provers split on `chunk_idx < mid` at every level, so their paths
/// already have this shape.
pub fn chunk_path_is_bound(proof: &BloomChunkProof, m: u32, lam: u32) -> bool {
    let Some(tree_height) = m.checked_sub(lam.trailing_zeros()) else {
        return false;
    };
    let start = proof.proof_start_height as u32;
    let steps = proof.path.len() as u32;
    if start.checked_add(steps) != Some(tree_height) {
        return false;
    }
    let index = proof.chunk_index as u64;
    if tree_height < 64 && index >> tree_height != 0 {
        return false;
    }
    proof.path.iter().enumerate().all(|(t, &(_, i_am_left))| {
        let h = start + t as u32;
        i_am_left == ((index >> h) & 1 == 0)
    })
}

/// Reconstruct the Bloom Merkle root by walking `proof.path` from leaf to root.
/// Empty `chunk_bytes` mean the proof is anchored at an all-zero subtree of
/// height `proof_start_height`.
///
/// This is a fold, not a check: it accepts whatever path it is given.
/// Verifiers must establish [`chunk_path_is_bound`] first.
pub fn reconstruct_bloom_root(proof: &BloomChunkProof) -> [u8; 32] {
    let mut cur = if !proof.chunk_bytes.is_empty() {
        if proof.chunk_bytes.len() == 32 {
            proof.chunk_bytes.as_slice().try_into().unwrap()
        } else {
            h(&proof.chunk_bytes)
        }
    } else {
        zero_subtree_hash(proof.proof_start_height as u32)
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
            // Prepend the hash index as a 2-byte big-endian counter.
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

// ---------------------------------------------------------------------------
// Windowed (disk-tier) proof primitives
//
// The tiered filter store keeps, per node: an Elias-Fano anchor (the sorted
// set-bit indices) and a deep chunk-tree cache (zero-mode, heap layout,
// bottom cells covering 2^leaf_skip_levels chunks). Chunk proofs are then
// generated WITHOUT ever materializing the 2^m/8-byte filter: sibling
// hashes at or above the window size come from the cache, and everything
// inside the target's bottom-cell window is rebuilt from the indices in
// that window's bit range (`elias_fano_range_extract`).
//
// Byte-identity with the dense provers rests on two exact equivalences
// under the zero-mode saturation rule:
//   * a range at/above window size is uniformly zero  ⟺  its cache entry
//     equals `zero_subtree_hash(height)` (cache entries are exact
//     zero-mode hashes, and the constants are collision-free);
//   * a range below window size is uniformly zero  ⟺  the window's index
//     slice has no entry in the range.
// The functions below mirror their dense counterparts' control flow
// exactly and are differentially tested against them.
// ---------------------------------------------------------------------------

/// Geometry shared by the windowed helpers.
#[derive(Clone, Copy)]
struct WindowGeom {
    num_chunks: usize,
    chunk_byte_len: usize,
    /// Window size in chunks (= 2^effective_skip).
    window_chunks: usize,
}

impl WindowGeom {
    fn new(m: u32, lam: u32, leaf_skip_levels: u32) -> Self {
        let num_chunks = (1usize << m) / lam as usize;
        let l = num_chunks.trailing_zeros();
        let effective_skip = leaf_skip_levels.min(l);
        WindowGeom {
            num_chunks,
            chunk_byte_len: lam as usize / 8,
            window_chunks: 1usize << effective_skip,
        }
    }

    /// Aligned bottom-cell window `[chunk_lo, chunk_hi)` containing `chunk`.
    fn window_of_chunk(&self, chunk: usize) -> (usize, usize) {
        let lo = (chunk / self.window_chunks) * self.window_chunks;
        (lo, lo + self.window_chunks)
    }
}

/// The aligned window's bit range `[lo, hi)` for the window containing
/// `bit_pos` — the argument to feed `elias_fano_range_extract` when
/// preparing a windowed proof.
///
/// `hi` is exclusive and a `u64`: the last window of a `2^32`-bit filter
/// ends at `2^32`, which wrapped to 0 as a `u32` and read as an empty
/// window. `lo` is a position and stays `u32`.
pub fn window_bit_range(bit_pos: usize, m: u32, lam: u32, leaf_skip_levels: u32) -> (u32, u64) {
    let geom = WindowGeom::new(m, lam, leaf_skip_levels);
    let (chunk_lo, chunk_hi) = geom.window_of_chunk(bit_pos / lam as usize);
    ((chunk_lo * lam as usize) as u32, (chunk_hi * lam as usize) as u64)
}

/// One prepared window: its first chunk and the sorted set-bit indices
/// (absolute bit positions) falling inside its bit range.
pub struct ProofWindow<'a> {
    pub chunk_lo: usize,
    pub indices: &'a [u32],
}

/// Resolver over the cache + prepared windows, mirroring the dense
/// provers' `range_is_uniform` / `cached_chunk_hash_deep` / chunk-byte
/// reads without a materialized filter.
struct WindowedSource<'a> {
    geom: WindowGeom,
    cache: &'a [[u8; 32]],
    windows: &'a [ProofWindow<'a>],
    lam: usize,
}

impl<'a> WindowedSource<'a> {
    /// Index slice for the sub-window chunk range `[lo, hi)`. Panics if the
    /// range is not inside a prepared window — the callers' recursions only
    /// touch sub-window ranges inside a target's window.
    fn window_slice(&self, chunk_lo: usize, chunk_hi: usize) -> &'a [u32] {
        let w = self
            .windows
            .iter()
            .find(|w| chunk_lo >= w.chunk_lo && chunk_hi <= w.chunk_lo + self.geom.window_chunks)
            .expect("sub-window range outside every prepared window");
        // Bounds in usize: the last window of a 2^32-bit filter ends at
        // 2^32, which as a u32 wrapped to 0 and sliced `[start..0]`.
        let bit_lo = chunk_lo * self.lam;
        let bit_hi = chunk_hi * self.lam;
        let start = w.indices.partition_point(|&v| (v as usize) < bit_lo);
        let end = w.indices.partition_point(|&v| (v as usize) < bit_hi);
        &w.indices[start..end]
    }

    /// Zero-mode hash of chunk range `[lo, hi)` (any size).
    fn range_hash(&self, chunk_lo: usize, chunk_hi: usize) -> [u8; 32] {
        let n = chunk_hi - chunk_lo;
        if n >= self.geom.window_chunks {
            let l = self.geom.num_chunks.trailing_zeros();
            let depth_from_root = l - n.trailing_zeros();
            let offset = (1usize << depth_from_root) - 1;
            return self.cache[offset + chunk_lo / n];
        }
        if n == 1 {
            // Leaf semantics: a single chunk hashes as its raw bytes (or
            // their blake3) even when empty — the uniform zero collapse
            // only applies at n >= 2. (`sparse_merkle_streaming` returns
            // zero_subtree_hash(0) for an empty 1-chunk range, which is
            // NOT the dense leaf value.)
            let bytes = self.chunk_bytes(chunk_lo);
            return if self.geom.chunk_byte_len == 32 {
                bytes.as_slice().try_into().unwrap()
            } else {
                h(&bytes)
            };
        }
        let sub = self.window_slice(chunk_lo, chunk_hi);
        sparse_merkle_streaming(sub, chunk_lo, chunk_hi, self.geom.chunk_byte_len, self.lam)
    }

    /// Is chunk range `[lo, hi)` uniformly zero?
    fn range_is_zero(&self, chunk_lo: usize, chunk_hi: usize) -> bool {
        let n = chunk_hi - chunk_lo;
        if n >= self.geom.window_chunks {
            return self.range_hash(chunk_lo, chunk_hi) == zero_subtree_hash(n.trailing_zeros());
        }
        self.window_slice(chunk_lo, chunk_hi).is_empty()
    }

    /// Materialize the raw bytes of a single chunk.
    fn chunk_bytes(&self, chunk: usize) -> Vec<u8> {
        let sub = self.window_slice(chunk, chunk + 1);
        let mut buf = vec![0u8; self.geom.chunk_byte_len];
        let base = chunk * self.lam;
        for &idx in sub {
            let bit = idx as usize - base;
            buf[bit / 8] |= 1 << (bit % 8);
        }
        buf
    }
}

/// Compute the zero-mode deep chunk-tree cache directly from sorted
/// set-bit indices — the layout and bytes of
/// `SimpleBloom::compute_chunk_tree_cache(skip)` without
/// materializing the dense filter. Used by the filter store when building
/// a node's cache from its (EF-decoded or merged) index list.
pub fn compute_chunk_tree_cache_sparse_deep(
    indices: &[u32],
    m: u32,
    lam: u32,
    leaf_skip_levels: u32,
) -> Vec<[u8; 32]> {
    let g = SparseDeepGeom::new(m, lam, leaf_skip_levels);
    let mut cache = g.zero_filled();
    let cells = g.cells(indices);
    for (cell, range) in &cells {
        cache[g.bottom_offset() + *cell as usize] =
            g.cell_hash(&indices[range.clone()], *cell);
    }
    g.fold_up(&mut cache, cells.into_iter().map(|(c, _)| c).collect());
    cache
}

/// [`compute_chunk_tree_cache_sparse_deep`] with the bottom cells hashed
/// in parallel. Same bytes, slot for slot — the cells are independent and
/// the fold above them is the serial one — so the two are interchangeable,
/// and which one a caller uses is a question of where it runs.
///
/// This one is for PRECOMPUTE: a bench or a build hashing hundreds of nodes
/// with the machine to itself. The serial form stays what the serving path
/// calls — proving is single-threaded by design, and a node with a few
/// hundred set bits has nothing to split anyway. The cost it attacks: a node
/// with ~10^5 set bits owns nearly every one of the 2^(l−skip) cells, each
/// a streamed hash of its 2^skip chunks, ~0.3 s serial at m = 30 — which,
/// per in-bucket node, was half of a virtual_bench sweep's warmup.
pub fn compute_chunk_tree_cache_sparse_deep_par(
    indices: &[u32],
    m: u32,
    lam: u32,
    leaf_skip_levels: u32,
) -> Vec<[u8; 32]> {
    use rayon::prelude::*;
    let g = SparseDeepGeom::new(m, lam, leaf_skip_levels);
    let mut cache = g.zero_filled();
    let cells = g.cells(indices);
    let hashed: Vec<[u8; 32]> = cells
        .par_iter()
        .map(|(cell, range)| g.cell_hash(&indices[range.clone()], *cell))
        .collect();
    let bottom_offset = g.bottom_offset();
    for ((cell, _), hash) in cells.iter().zip(hashed) {
        cache[bottom_offset + *cell as usize] = hash;
    }
    g.fold_up(&mut cache, cells.into_iter().map(|(c, _)| c).collect());
    cache
}

/// The shape of a zero-mode deep chunk-tree cache built from an index
/// list, and the three steps that build one — shared by the serial and
/// parallel builders so that they cannot drift apart byte-wise.
///
/// The cache is almost entirely zero-subtree constants: a serving-path node
/// holds a few hundred set bits against 2^(l-skip) cells (16K at the m=27
/// design point), and the serial builder runs per FRESH node per request on
/// the uniform-traffic serving path — it must cost O(set bits), not
/// O(cells). So: fill every level with its zero constant in one contiguous
/// pass (the heap layout is level-contiguous), then compute only the
/// nonzero spine. Byte-identical to a per-cell fold — an empty cell's
/// streamed hash IS the level constant, and a parent with a nonzero child
/// reads its empty sibling's slot, which the fill has already stamped with
/// those same bytes. (skip = 0 bottoms use
/// leaf semantics, not the n >= 2 zero collapse — hence `zero_leaf_hash`
/// there.)
struct SparseDeepGeom {
    chunk_byte_len: usize,
    lam: usize,
    effective_skip: u32,
    max_cached_depth: u32,
    /// Chunks per bottom cell: `2^effective_skip`.
    bottom_chunk_size: usize,
    /// Bits per bottom cell, in usize — never u32: at m = 32 a cell
    /// spanning the whole filter is 2^32 bits (a u32 `cell_bits` wrapped to
    /// 0 and divided by it), and the LAST cell's exclusive bound is 2^32 at
    /// any skip (a u32 `bit_hi` wrapped to 0, `partition_point` returned 0,
    /// and the cell loop never advanced). Positions themselves stay u32.
    cell_bits: usize,
}

impl SparseDeepGeom {
    fn new(m: u32, lam: u32, leaf_skip_levels: u32) -> Self {
        let num_chunks = (1usize << m) / lam as usize;
        let l = num_chunks.trailing_zeros();
        let effective_skip = leaf_skip_levels.min(l);
        let bottom_chunk_size = 1usize << effective_skip;
        SparseDeepGeom {
            chunk_byte_len: lam as usize / 8,
            lam: lam as usize,
            effective_skip,
            max_cached_depth: l - effective_skip,
            bottom_chunk_size,
            cell_bits: bottom_chunk_size * lam as usize,
        }
    }

    fn bottom_offset(&self) -> usize {
        (1usize << self.max_cached_depth) - 1
    }

    /// Every slot stamped with its level's zero constant.
    fn zero_filled(&self) -> Vec<[u8; 32]> {
        let total_entries = (1usize << (self.max_cached_depth + 1)) - 1;
        let mut cache = vec![[0u8; 32]; total_entries];
        for d in 0..=self.max_cached_depth {
            let offset = (1usize << d) - 1;
            let count = 1usize << d;
            let z = if d == self.max_cached_depth && self.effective_skip == 0 {
                zero_leaf_hash(self.chunk_byte_len)
            } else {
                zero_subtree_hash(self.effective_skip + (self.max_cached_depth - d))
            };
            cache[offset..offset + count].fill(z);
        }
        cache
    }

    /// The bottom cells owning at least one set bit, in cell order, each
    /// with the sub-range of `indices` that falls in it.
    fn cells(&self, indices: &[u32]) -> Vec<(u32, std::ops::Range<usize>)> {
        let mut cells = Vec::new();
        let mut i = 0usize;
        while i < indices.len() {
            let cell = indices[i] as usize / self.cell_bits;
            let bit_hi = (cell + 1) * self.cell_bits;
            let end = i + indices[i..].partition_point(|&v| (v as usize) < bit_hi);
            cells.push((cell as u32, i..end));
            i = end;
        }
        cells
    }

    /// One bottom cell's hash from its own set bits.
    fn cell_hash(&self, cell_indices: &[u32], cell: u32) -> [u8; 32] {
        let chunk_lo = cell as usize * self.bottom_chunk_size;
        if self.bottom_chunk_size == 1 {
            // skip = 0: cells are single chunks — leaf semantics (raw
            // bytes), not the n >= 2 zero collapse.
            let mut buf = vec![0u8; self.chunk_byte_len];
            let base = chunk_lo * self.lam;
            for &idx in cell_indices {
                let bit = idx as usize - base;
                buf[bit / 8] |= 1 << (bit % 8);
            }
            if self.chunk_byte_len == 32 {
                buf.as_slice().try_into().unwrap()
            } else {
                h(&buf)
            }
        } else {
            sparse_merkle_streaming(
                cell_indices,
                chunk_lo,
                chunk_lo + self.bottom_chunk_size,
                self.chunk_byte_len,
                self.lam,
            )
        }
    }

    /// Upper levels: fold only parents of nonzero cells. An absent sibling
    /// slot already holds its zero constant from the fill pass, so reading
    /// both child slots reproduces the per-cell fold's h2 exactly;
    /// both-empty parents keep their filled constant, which is the
    /// uniform-collapse branch. `nonzero` is the bottom cells in cell order.
    fn fold_up(&self, cache: &mut [[u8; 32]], nonzero: Vec<u32>) {
        let mut cur = nonzero;
        for d in (0..self.max_cached_depth).rev() {
            let offset = (1usize << d) - 1;
            let child_offset = (1usize << (d + 1)) - 1;
            let mut parents: Vec<u32> = Vec::with_capacity(cur.len());
            let mut j = 0usize;
            while j < cur.len() {
                let p = cur[j] >> 1;
                let left = cache[child_offset + 2 * p as usize];
                let right = cache[child_offset + 2 * p as usize + 1];
                cache[offset + p as usize] = h2(&left, &right);
                parents.push(p);
                j += 1;
                if j < cur.len() && cur[j] >> 1 == p {
                    j += 1;
                }
            }
            cur = parents;
        }
    }
}

/// Windowed zero-bit chunk proof: byte-identical to
/// `sparse_make_chunk_proof_deep_cached(bit_pos, cache, skip, false)` on
/// the materialized filter, built from the cache plus the target window's
/// indices only. The caller has already established the bit is zero
/// (e.g. via `elias_fano_contains`); debug-asserted here.
pub fn windowed_zero_chunk_proof(
    bit_pos: usize,
    window: &ProofWindow,
    cache: &[[u8; 32]],
    m: u32,
    lam: u32,
    leaf_skip_levels: u32,
) -> BloomChunkProof {
    let geom = WindowGeom::new(m, lam, leaf_skip_levels);
    let src = WindowedSource {
        geom,
        cache,
        windows: std::slice::from_ref(window),
        lam: lam as usize,
    };
    debug_assert!(
        !src.window_slice(bit_pos / lam as usize, bit_pos / lam as usize + 1)
            .contains(&(bit_pos as u32)),
        "windowed_zero_chunk_proof called for a set bit"
    );

    let chunk_idx = bit_pos / lam as usize;
    let bit_within_chunk = (bit_pos % lam as usize) as u16;

    // Whole-filter-uniform special case (mirrors the dense path).
    if geom.num_chunks > 1 && src.range_is_zero(0, geom.num_chunks) {
        return BloomChunkProof {
            chunk_index: chunk_idx as u32,
            chunk_bytes: vec![],
            bit_position: bit_within_chunk,
            path: vec![],
            proof_start_height: geom.num_chunks.trailing_zeros() as u16,
        };
    }

    let mut path_rtl: Vec<([u8; 32], bool)> = Vec::new();
    let (mut lo, mut hi) = (0usize, geom.num_chunks);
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
        if tgt_n > 1 && src.range_is_zero(tgt_lo, tgt_hi) {
            proof_start_height = tgt_n.trailing_zeros() as u16;
            path_rtl.push((src.range_hash(sib_lo, sib_hi), i_am_left));
            early_exit = true;
            break;
        }

        path_rtl.push((src.range_hash(sib_lo, sib_hi), i_am_left));
        lo = tgt_lo;
        hi = tgt_hi;
    }

    if !early_exit {
        chunk_bytes = src.chunk_bytes(chunk_idx);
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

/// Skip level that makes one window cover the whole filter, collapsing
/// the deep chunk cache to a single entry — the filter's own root.
#[inline]
fn whole_filter_skip(m: u32, lam: u32) -> u32 {
    ((1usize << m) / lam as usize).trailing_zeros()
}

/// Zero-bit chunk proof straight from a filter's sorted, deduplicated
/// set-bit indices — no materialized `2^m/8` filter anywhere.
///
/// Returns `None` when the filter says "maybe" (every one of the key's `k`
/// bits is set). Byte-identical to `check_and_prove_zero(key)` on
/// the materialized filter.
///
/// Intended for genuinely sparse filters — an FMN leaf's, which holds at
/// most `k · entries_per_leaf` bits. Cost is O(set bits · log), against
/// O(2^m) to build and merkleize the dense filter. A near-full filter is
/// better served by the dense deep-cached provers.
pub fn sparse_zero_chunk_proof(
    indices: &[u32],
    key: &[u8],
    m: u32,
    k: u32,
    lam: u32,
) -> Option<BloomChunkProof> {
    let positions = bloom_hashes(key, m, k);
    let zero_bit = *positions
        .iter()
        .find(|&&p| indices.binary_search(&(p as u32)).is_err())?;
    let skip = whole_filter_skip(m, lam);
    let cache = compute_chunk_tree_cache_sparse_deep(indices, m, lam, skip);
    let win = ProofWindow { chunk_lo: 0, indices };
    Some(windowed_zero_chunk_proof(zero_bit, &win, &cache, m, lam, skip))
}

/// Bit-set multi-proof straight from a filter's sorted, deduplicated
/// set-bit indices. The sparse counterpart of
/// [`SimpleBloom::prove_bit_set_multi`], and byte-identical to it. See [`sparse_zero_chunk_proof`] for when to
/// prefer this over the dense provers.
pub fn sparse_bit_set_multi_proof(
    indices: &[u32],
    key: &[u8],
    m: u32,
    k: u32,
    lam: u32,
) -> Result<BloomMultiProof, BloomError> {
    // Saturation rule, mirroring `merkleize_sparse`: a filter with every
    // bit set commits the canonical constant, and the canonical empty
    // proof is what opens it.
    if indices.len() == (1usize << m) {
        return Ok(saturated_multi_proof());
    }
    let skip = whole_filter_skip(m, lam);
    let cache = compute_chunk_tree_cache_sparse_deep(indices, m, lam, skip);
    let win = ProofWindow { chunk_lo: 0, indices };
    windowed_bit_set_multi_proof(key, std::slice::from_ref(&win), &cache, m, k, lam, skip)
}

/// Windowed bit-set multi-proof: byte-identical to
/// `prove_bit_set_multi_deep_cached(key, cache, skip, false)` on the
/// materialized filter. `windows` must contain (deduplicated, any order)
/// the window of every one of the key's k bit positions; each window's
/// indices are the filter's set bits in that window's bit range.
pub fn windowed_bit_set_multi_proof(
    key: &[u8],
    windows: &[ProofWindow],
    cache: &[[u8; 32]],
    m: u32,
    k: u32,
    lam: u32,
    leaf_skip_levels: u32,
) -> Result<BloomMultiProof, BloomError> {
    let geom = WindowGeom::new(m, lam, leaf_skip_levels);
    let src = WindowedSource {
        geom,
        cache,
        windows,
        lam: lam as usize,
    };

    let bit_positions = bloom_hashes(key, m, k);
    for &bit_pos in &bit_positions {
        let chunk = bit_pos / lam as usize;
        if !src.window_slice(chunk, chunk + 1).contains(&(bit_pos as u32)) {
            return Err(BloomError::KeyNotInFilter);
        }
    }

    let mut targets: Vec<(u32, u16)> = bit_positions
        .iter()
        .map(|&bp| {
            let ci = (bp / lam as usize) as u32;
            let bw = (bp % lam as usize) as u16;
            (ci, bw)
        })
        .collect();
    targets.sort();

    let mut unique_chunks: Vec<u32> = targets.iter().map(|&(ci, _)| ci).collect();
    unique_chunks.dedup();

    let mut aux_hashes: Vec<[u8; 32]> = Vec::new();
    let mut slots: Vec<MultiSlot> = Vec::new();
    windowed_multi_collect(&src, 0, geom.num_chunks, &unique_chunks, &mut aux_hashes, &mut slots);

    Ok(BloomMultiProof { targets, slots, aux_hashes })
}

/// DFS helper for `windowed_bit_set_multi_proof`; mirrors
/// `multi_proof_collect_deep_cached` (zero mode).
fn windowed_multi_collect(
    src: &WindowedSource,
    chunk_lo: usize,
    chunk_hi: usize,
    target_chunks: &[u32],
    aux_hashes: &mut Vec<[u8; 32]>,
    slots: &mut Vec<MultiSlot>,
) -> [u8; 32] {
    let n = chunk_hi - chunk_lo;

    if n >= 2 && src.range_is_zero(chunk_lo, chunk_hi) {
        let height = n.trailing_zeros() as u8;
        slots.push(MultiSlot::AllZero { start_chunk: chunk_lo as u32, height });
        return zero_subtree_hash(height as u32);
    }

    if n == 1 {
        let bytes = src.chunk_bytes(chunk_lo);
        let hash = if src.geom.chunk_byte_len == 32 {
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
            let lh = src.range_hash(chunk_lo, mid);
            aux_hashes.push(lh);
            let rh = windowed_multi_collect(src, mid, chunk_hi, right_targets, aux_hashes, slots);
            h2(&lh, &rh)
        }
        (false, true) => {
            let lh = windowed_multi_collect(src, chunk_lo, mid, left_targets, aux_hashes, slots);
            let rh = src.range_hash(mid, chunk_hi);
            aux_hashes.push(rh);
            h2(&lh, &rh)
        }
        (false, false) => {
            let lh = windowed_multi_collect(src, chunk_lo, mid, left_targets, aux_hashes, slots);
            let rh = windowed_multi_collect(src, mid, chunk_hi, right_targets, aux_hashes, slots);
            h2(&lh, &rh)
        }
        (true, true) => unreachable!("windowed_multi_collect with no targets"),
    }
}

/// Stack-based variant of `bloom_hashes` that avoids all heap allocation
/// for keys up to 32 bytes (the common case); longer keys take a cold path
/// that heap-allocates only the hash-input buffer.  Returns a fixed-size
/// array; only the first `k` entries are meaningful.  `k` must be ≤ MAX_K.
pub fn bloom_hashes_array<const MAX_K: usize>(key: &[u8], m: u32, k: u32) -> [usize; MAX_K] {
    debug_assert!(k as usize <= MAX_K);
    let mask = (1u64 << m) - 1;
    let mut result = [0usize; MAX_K];
    if key.len() <= 32 {
        let mut buf = [0u8; 2 + 32];
        let key_len = key.len();
        buf[2..2 + key_len].copy_from_slice(key);
        for i in 0..k as usize {
            buf[0..2].copy_from_slice(&(i as u16).to_be_bytes());
            let digest = h(&buf[..2 + key_len]);
            let low64 = u64::from_be_bytes(digest[24..32].try_into().unwrap());
            result[i] = (low64 & mask) as usize;
        }
    } else {
        let mut data = vec![0u8; 2 + key.len()];
        data[2..].copy_from_slice(key);
        for i in 0..k as usize {
            data[0..2].copy_from_slice(&(i as u16).to_be_bytes());
            let digest = h(&data);
            let low64 = u64::from_be_bytes(digest[24..32].try_into().unwrap());
            result[i] = (low64 & mask) as usize;
        }
    }
    result
}

/// Derive the bloom root from a zero-bit proof, on success.
///
/// Returns `Some(reconstructed_bloom_root)` when:
/// 1. The proof's `(chunk_index, bit_position)` matches one of the `k`
///    expected bit positions hashed from `key` — binds the proof to
///    *this* query key (without this check, an attacker could ship a
///    zero-bit at any bit position of any bloom) — and the Merkle path is
///    the path of that `chunk_index` ([`chunk_path_is_bound`]; without
///    THIS check, an attacker could ship any zero chunk's path under the
///    key's index).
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

    // (1b) Path binding: the path must be the path OF `chunk_index`, or a
    // zero chunk from anywhere in the filter could stand in for the key's.
    if !chunk_path_is_bound(proof, m, lam) {
        return None;
    }

    // (2) Bit-is-zero: the specified bit in chunk_bytes must be 0
    // (or trivially 0 when chunk_bytes is empty — all-zero-subtree case).
    // A non-empty chunk must be exactly one chunk wide: the length comes
    // off the wire, and a short one would otherwise index out of bounds.
    if !proof.chunk_bytes.is_empty() {
        if proof.chunk_bytes.len() != (lam / 8) as usize {
            return None;
        }
        // Canonical form: `proof_start_height` is the subtree-anchor
        // height and is meaningless once explicit chunk bytes are
        // present — provers only set it on the empty-chunk_bytes early
        // exit. Rejecting a nonzero one here costs no honest proof and
        // removes the last field of a chunk proof that could be altered
        // without changing the reconstructed root.
        if proof.proof_start_height != 0 {
            return None;
        }
        let byte_idx = proof.bit_position as usize / 8;
        let bit_idx = proof.bit_position % 8;
        if (proof.chunk_bytes[byte_idx] >> bit_idx) & 1 != 0 {
            return None;
        }
    }

    Some(reconstruct_bloom_root(proof))
}

/// Verify a combined multi-proof that all k bits for `key` are set.
///
/// The verifier recomputes the k target positions from `(key, m, k)` and
/// mirrors the prover's DFS traversal to reconstruct the Bloom Merkle root,
/// consuming `slots` and `aux_hashes` in the same deterministic order.
/// Each target must be satisfied by a `Raw` slot whose chunk bytes have the
/// target bit set; an `AllZero` collapsed slot cannot satisfy a bit-set
/// claim and is rejected. A saturated filter is the one exception: its root
/// is the canonical constant and the only valid proof against it is the
/// canonical empty one.
pub fn verify_bloom_multi_proof(
    key: &[u8],
    m: u32,
    k: u32,
    lam: u32,
    bloom_root: &[u8; 32],
    proof: &BloomMultiProof,
) -> bool {
    // Saturation rule: the canonical constant commits "every bit set", so the
    // only valid proof against it is the canonical empty one
    // (`saturated_multi_proof`) — any key vacuously passes.
    if bloom_root == &saturated_bloom_root(m, lam) {
        return proof.targets.is_empty()
            && proof.slots.is_empty()
            && proof.aux_hashes.is_empty();
    }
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
                let end = start.saturating_add(slot.span_chunks());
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
/// traversal order, same uniform collapse.  Consumes auxiliary hashes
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
    // frame — either a Raw single chunk or a uniformly collapsed subtree.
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
                MultiSlot::AllZero { height, .. } => {
                    if 1usize.checked_shl(*height as u32) != Some(n) {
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

    /// `merkleize_par` must equal `merkleize` bit for bit, at every fill.
    ///
    /// The root goes into the head, so a parallel form that disagreed with
    /// the serial one anywhere would fork the log. The cases that matter are
    /// the short-circuits: an all-zero range collapses to
    /// `zero_subtree_hash` rather than folding its halves, so a split that
    /// forgot the check would differ exactly where most of the tree is — and
    /// a saturated filter commits the canonical constant instead.
    #[test]
    fn parallel_merkleize_equals_the_serial_one() {
        for (m, k, lam) in [(10u32, 2u32, 64u32), (14, 2, 256), (16, 3, 128)] {
            let chunks = (1usize << m) / lam as usize;
            // Empty (every range uniform-zero), one key, sparse, dense, and
            // saturated.
            let mut bloom = SimpleBloom::new(m, k, lam);
            assert_eq!(bloom.merkleize_par(), bloom.merkleize(), "empty m={m}");
            for n in [1usize, 5, 50, 500, 5000] {
                let mut b = SimpleBloom::new(m, k, lam);
                for i in 0..n {
                    b.add(format!("key-{i}").as_bytes());
                }
                assert_eq!(
                    b.merkleize_par(),
                    b.merkleize(),
                    "m={m} lam={lam} with {n} keys ({chunks} chunks)"
                );
            }
            // Saturated: every bit set, so both must take the canonical
            // constant and not the fold.
            for byte in bloom.bits.iter_mut() {
                *byte = 0xFF;
            }
            assert!(bloom.is_saturated());
            assert_eq!(bloom.merkleize_par(), bloom.merkleize(), "saturated m={m}");
            assert_eq!(bloom.merkleize_par(), saturated_bloom_root(m, lam));
        }
    }

    // Small parameters matching the "SMALL" fixture in test_fmn.py:
    //   m=6, k=2, lam=8 → 64 bits, 8 one-byte chunks → 8 = 2^3 chunks
    const M: u32 = 6;
    const K: u32 = 2;
    const LAM: u32 = 8;

    /// The old per-cell fold of `compute_chunk_tree_cache_sparse_deep`,
    /// kept verbatim as the byte-identity reference: the function's output
    /// is store-format material (cc caches are built through it at ingest),
    /// so the sparse-spine rewrite must reproduce it bit for bit.
    fn sparse_deep_reference(
        indices: &[u32],
        m: u32,
        lam: u32,
        leaf_skip_levels: u32,
    ) -> Vec<[u8; 32]> {
        let num_chunks = (1usize << m) / lam as usize;
        let chunk_byte_len = lam as usize / 8;
        let l = num_chunks.trailing_zeros();
        let effective_skip = leaf_skip_levels.min(l);
        let max_cached_depth = l - effective_skip;
        let total_entries = (1usize << (max_cached_depth + 1)) - 1;
        let mut cache = vec![[0u8; 32]; total_entries];
        let bottom_count = 1usize << max_cached_depth;
        let bottom_chunk_size = 1usize << effective_skip;
        let bottom_offset = bottom_count - 1;
        let mut empty = vec![false; bottom_count];
        for i in 0..bottom_count {
            let chunk_lo = i * bottom_chunk_size;
            let chunk_hi = chunk_lo + bottom_chunk_size;
            // usize bounds, as in `compute_layer_cache_sparse`: `2^m` does not
            // fit in a u32 at m = 32.
            let bit_lo = chunk_lo * lam as usize;
            let bit_hi = chunk_hi * lam as usize;
            let start = indices.partition_point(|&v| (v as usize) < bit_lo);
            let end = indices.partition_point(|&v| (v as usize) < bit_hi);
            empty[i] = start == end;
            cache[bottom_offset + i] = if bottom_chunk_size == 1 {
                let mut buf = vec![0u8; chunk_byte_len];
                let base = chunk_lo * lam as usize;
                for &idx in &indices[start..end] {
                    let bit = idx as usize - base;
                    buf[bit / 8] |= 1 << (bit % 8);
                }
                if chunk_byte_len == 32 {
                    buf.as_slice().try_into().unwrap()
                } else {
                    h(&buf)
                }
            } else {
                sparse_merkle_streaming(
                    &indices[start..end],
                    chunk_lo,
                    chunk_hi,
                    chunk_byte_len,
                    lam as usize,
                )
            };
        }
        let mut child_empty = empty;
        for d in (0..max_cached_depth).rev() {
            let count = 1usize << d;
            let offset = (1usize << d) - 1;
            let child_offset = (1usize << (d + 1)) - 1;
            let subtree_chunks = 1usize << (effective_skip + (max_cached_depth - d));
            let mut this_empty = vec![false; count];
            for i in 0..count {
                if child_empty[2 * i] && child_empty[2 * i + 1] {
                    this_empty[i] = true;
                    cache[offset + i] = zero_subtree_hash(subtree_chunks.trailing_zeros());
                } else {
                    let left = cache[child_offset + 2 * i];
                    let right = cache[child_offset + 2 * i + 1];
                    cache[offset + i] = h2(&left, &right);
                }
            }
            child_empty = this_empty;
        }
        cache
    }

    /// The sparse-spine rewrite must be byte-identical to the per-cell
    /// fold for every (m, lam, skip) shape the store uses — including
    /// skip 0 (leaf semantics at the bottom), empty and near-saturated
    /// index lists, and bits at cell boundaries.
    #[test]
    fn sparse_deep_rewrite_is_byte_identical() {
        let mut rng: u64 = 0x5eed;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for &(m, lam) in &[(6u32, 8u32), (10, 8), (14, 256), (19, 256)] {
            for skip in [0u32, 1, 3, 5, 31] {
                for density in [0usize, 1, 3, 40, 400, 5000] {
                    let total_bits = 1u64 << m;
                    let mut indices: Vec<u32> = (0..density)
                        .map(|_| (next() % total_bits) as u32)
                        .collect();
                    // Force cell-boundary bits, the off-by-one hot spots.
                    if density > 0 {
                        indices.push(0);
                        indices.push((total_bits - 1) as u32);
                        indices.push((total_bits / 2) as u32);
                        indices.push((total_bits / 2 - 1) as u32);
                    }
                    indices.sort_unstable();
                    indices.dedup();
                    assert_eq!(
                        compute_chunk_tree_cache_sparse_deep(&indices, m, lam, skip),
                        sparse_deep_reference(&indices, m, lam, skip),
                        "diverged at m={m} lam={lam} skip={skip} density={density}"
                    );
                }
            }
        }
    }

    /// Micro-measurement, not a correctness test: what one
    /// `compute_chunk_tree_cache_sparse_deep` build costs at the m=27
    /// design point vs bench-scale m. The serving layer runs this build
    /// per fresh node per request (`sparse_artifact` misses and every
    /// `ram_sparse_view`), so its constant is a direct component of
    /// per-request latency. Run with:
    ///   cargo test --release sparse_deep_build_cost -- --ignored --nocapture
    #[test]
    #[ignore]
    fn sparse_deep_build_cost() {
        for (m, k_bits) in [(19u32, 256usize), (27, 128), (27, 256), (27, 2048)] {
            // k_bits set bits, spread deterministically over 2^m.
            let stride = (1u64 << m) / k_bits as u64;
            let indices: Vec<u32> =
                (0..k_bits as u64).map(|i| (i * stride + i % 97) as u32).collect();
            let iters = 200;
            let started = std::time::Instant::now();
            let mut sink = 0u8;
            for _ in 0..iters {
                let cache = compute_chunk_tree_cache_sparse_deep(&indices, m, 256, 5);
                sink ^= cache[0][0];
            }
            let us = started.elapsed().as_micros() as f64 / iters as f64;
            println!("m={m} bits={k_bits}: {us:.1} us/build (sink {sink})");
        }
    }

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
    // check_and_prove_zero / derive_bloom_bit_zero
    // -----------------------------------------------------------------------

    #[test]
    fn test_zero_proof_empty_filter() {
        // Any key has zero bits in an empty filter.
        let bf = small_bloom();
        let bloom_root = bf.merkleize();
        let proof = bf.check_and_prove_zero(b"alice").unwrap();
        assert_eq!(derive_bloom_bit_zero(b"alice", M, K, LAM, &proof), Some(bloom_root));
    }

    #[test]
    fn test_zero_proof_finds_non_member() {
        let mut bf = small_bloom();
        bf.add(b"alice");
        let bloom_root = bf.merkleize();
        // At least one of these candidates must not be a false positive.
        for key in [b"bob" as &[u8], b"carol", b"dave", b"eve", b"frank"].iter() {
            if let Some(proof) = bf.check_and_prove_zero(key) {
                assert_eq!(derive_bloom_bit_zero(key, M, K, LAM, &proof), Some(bloom_root));
                return;
            }
        }
        panic!("all candidates were false positives — extremely unlikely with m=6");
    }

    #[test]
    fn test_zero_proof_wrong_root_fails() {
        let bf = small_bloom();
        let proof = bf.check_and_prove_zero(b"alice").unwrap();
        assert_ne!(derive_bloom_bit_zero(b"alice", M, K, LAM, &proof), Some([0u8; 32]));
    }

    #[test]
    fn test_zero_proof_none_when_key_present() {
        let mut bf = small_bloom();
        bf.add(b"alice");
        assert!(bf.check_and_prove_zero(b"alice").is_none());
    }

    // -----------------------------------------------------------------------
    // Serialization round-trips
    // -----------------------------------------------------------------------

    #[test]
    fn test_chunk_proof_serialize_deserialize() {
        let mut bf = small_bloom();
        bf.add(b"alice");
        for bit_pos in bf.hashes(b"alice") {
            let proof = bf.sparse_make_chunk_proof(bit_pos);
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
        let proof = bf.sparse_make_chunk_proof(bf.hashes(b"x")[0]);
        let mut data = vec![0xABu8; 10]; // 10-byte preamble
        data.extend(proof.serialize());
        let (decoded, off) = BloomChunkProof::deserialize(&data, 10).unwrap();
        assert_eq!(proof, decoded);
        assert_eq!(off, data.len());
    }

    #[test]
    fn test_zero_subtree_proof_serialize_deserialize() {
        let bf = small_bloom(); // all-zero → bit-zero proof will use a collapse anchor
        let proof = bf.check_and_prove_zero(b"alice").unwrap();
        // For an all-zero filter the proof should use a zero-subtree anchor.
        assert!(proof.chunk_bytes.is_empty());
        assert!(proof.proof_start_height > 0);
        let bytes = proof.serialize();
        let (decoded, _) = BloomChunkProof::deserialize(&bytes, 0).unwrap();
        assert_eq!(proof, decoded);
    }

    // -----------------------------------------------------------------------
    // Uniform-subtree collapse correctness (standard params m=20 k=3 lam=256)
    // -----------------------------------------------------------------------

    #[test]
    fn test_uniform_collapse_bit_set_at_paper_params() {
        let (m, k, lam) = (20u32, 3u32, 256u32);
        let mut bf = SimpleBloom::new(m, k, lam);
        bf.add(b"alice");
        let bloom_root = bf.merkleize();
        let proof = bf.prove_bit_set_multi(b"alice").unwrap();
        assert!(verify_bloom_multi_proof(b"alice", m, k, lam, &bloom_root, &proof));
    }

    #[test]
    fn test_uniform_collapse_bit_zero_at_paper_params() {
        let (m, k, lam) = (20u32, 3u32, 256u32);
        let mut bf = SimpleBloom::new(m, k, lam);
        bf.add(b"alice");
        let bloom_root = bf.merkleize();
        let proof = bf.check_and_prove_zero(b"charlie").unwrap();
        assert_eq!(derive_bloom_bit_zero(b"charlie", m, k, lam, &proof), Some(bloom_root));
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
        let proof = bf.prove_bit_set_multi(b"key").unwrap();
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
        let proof = bf.prove_bit_set_multi(b"key").unwrap();
        assert!(verify_bloom_multi_proof(b"key", M, K, LAM, &bloom_root, &proof));
    }

    #[test]
    fn test_multi_proof_wrong_root_fails() {
        let mut bf = small_bloom();
        bf.add(b"key");
        let proof = bf.prove_bit_set_multi(b"key").unwrap();
        assert!(!verify_bloom_multi_proof(b"key", M, K, LAM, &[0u8; 32], &proof));
    }

    #[test]
    fn test_multi_proof_wrong_key_fails() {
        let mut bf = small_bloom();
        bf.add(b"key");
        let bloom_root = bf.merkleize();
        let proof = bf.prove_bit_set_multi(b"key").unwrap();
        // Wrong key should fail (targets won't match).
        assert!(!verify_bloom_multi_proof(b"other", M, K, LAM, &bloom_root, &proof));
    }

    #[test]
    fn test_multi_proof_absent_key_errors() {
        let mut bf = small_bloom();
        bf.add(b"present");
        assert!(bf.prove_bit_set_multi(b"absent").is_err());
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
            let proof = bf.prove_bit_set_multi(k).unwrap();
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

        let proof = bf.prove_bit_set_multi(b"alice").unwrap();
        assert!(verify_bloom_multi_proof(b"alice", m, k, lam, &bloom_root, &proof));

        let proof_bob = bf.prove_bit_set_multi(b"bob").unwrap();
        assert!(verify_bloom_multi_proof(b"bob", m, k, lam, &bloom_root, &proof_bob));
    }

    #[test]
    fn test_multi_proof_tampered_chunk_fails() {
        let mut bf = small_bloom();
        bf.add(b"key");
        let bloom_root = bf.merkleize();
        let mut proof = bf.prove_bit_set_multi(b"key").unwrap();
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
        let mut proof = bf.prove_bit_set_multi(b"key").unwrap();
        // Tamper with the first aux hash.
        if !proof.aux_hashes.is_empty() {
            proof.aux_hashes[0] = [0xAA; 32];
        }
        assert!(!verify_bloom_multi_proof(b"key", M, K, LAM, &bloom_root, &proof));
    }

    /// Windowed (disk-tier) primitives are byte-identical to the dense
    /// deep-cached provers: cache build, zero-bit chunk proofs, and
    /// bit-set multiproofs, across densities and skip levels — with the
    /// window indices sourced through a REAL Elias-Fano round-trip
    /// (`elias_fano_range_extract`), i.e. exactly the disk path.
    #[test]
    fn test_windowed_primitives_match_dense() {
        use crate::ef::{elias_fano_encode, elias_fano_range_extract};
        let (m, k, lam) = (14u32, 2u32, 256u32);

        for &n_keys in &[60usize, 800, 5_000, 14_000] {
            let mut bf = SimpleBloom::new(m, k, lam);
            for i in 0..n_keys {
                bf.add(format!("wk-{i}").as_bytes());
            }
            if bf.is_saturated() {
                continue; // canonical-root regime is covered elsewhere
            }
            let indices = bf.to_sparse();
            let ef_blob = elias_fano_encode(&indices, crate::ef::ef_universe(m));
            let root = bf.merkleize();

            for &skip in &[0u32, 2, 3, 5, 10] {
                // Cache build parity.
                let cc_dense = bf.compute_chunk_tree_cache(skip);
                let cc_sparse = compute_chunk_tree_cache_sparse_deep(&indices, m, lam, skip);
                assert_eq!(cc_dense, cc_sparse, "cache mismatch n={n_keys} skip={skip}");

                let extract_window = |bit_pos: usize| -> (usize, Vec<u32>) {
                    let (lo, hi) = window_bit_range(bit_pos, m, lam, skip);
                    let w = elias_fano_range_extract(&ef_blob, lo, hi)
                        .expect("range extract on valid blob");
                    (lo as usize / lam as usize, w)
                };

                let mut zero_checked = 0usize;
                let mut multi_checked = 0usize;
                for p in 0..400usize {
                    let key = format!("probe-{p}");
                    let key = key.as_bytes();
                    let positions = bloom_hashes(key, m, k);
                    // Mirror the dense prover's rule: first zero position.
                    match positions.iter().find(|&&bp| !bf.bit_is_set(bp)) {
                        Some(&zero_bit) => {
                            let dense = bf
                                .check_and_prove_zero_deep_cached(key, &cc_dense, skip)
                                .expect("zero bit exists");
                            let (chunk_lo, w) = extract_window(zero_bit);
                            let win = ProofWindow { chunk_lo, indices: &w };
                            let windowed = windowed_zero_chunk_proof(
                                zero_bit, &win, &cc_sparse, m, lam, skip,
                            );
                            if dense.serialize() != windowed.serialize() {
                                panic!(
                                    "zero proof mismatch n={n_keys} skip={skip} probe={p}\nDENSE:    {dense:?}\nWINDOWED: {windowed:?}"
                                );
                            }
                            zero_checked += 1;
                        }
                        None => {
                            let dense = bf
                                .prove_bit_set_multi_deep_cached(key, &cc_dense, skip)
                                .expect("all bits set");
                            let mut wins: Vec<(usize, Vec<u32>)> = Vec::new();
                            for &bp in &positions {
                                let (chunk_lo, w) = extract_window(bp);
                                if !wins.iter().any(|(lo, _)| *lo == chunk_lo) {
                                    wins.push((chunk_lo, w));
                                }
                            }
                            let win_refs: Vec<ProofWindow> = wins
                                .iter()
                                .map(|(lo, w)| ProofWindow { chunk_lo: *lo, indices: w })
                                .collect();
                            let windowed = windowed_bit_set_multi_proof(
                                key, &win_refs, &cc_sparse, m, k, lam, skip,
                            )
                            .expect("windowed multiproof");
                            assert_eq!(
                                dense.serialize(),
                                windowed.serialize(),
                                "multiproof mismatch n={n_keys} skip={skip} probe={p}"
                            );
                            assert!(verify_bloom_multi_proof(key, m, k, lam, &root, &windowed));
                            multi_checked += 1;
                        }
                    }
                }
                assert!(
                    zero_checked > 0 && multi_checked > 0 || n_keys < 200,
                    "coverage gap n={n_keys} skip={skip}: zero={zero_checked} multi={multi_checked}"
                );
            }
        }
    }

    /// The top of a 2^32-bit filter, where every exclusive bit bound is
    /// 2^32 and would wrap to 0 as a u32: the
    /// single cell of a whole-filter cache (a divide by zero in
    /// `compute_chunk_tree_cache_sparse_deep`), the last cell's bound at
    /// any skip (an infinite loop there in release builds), the last
    /// window's `hi` from `window_bit_range` (an empty extract), and
    /// `window_slice`'s bound (`[start..0]`). The m = 32 grid cells hit all
    /// of them on their first probe. No dense twin exists at this size
    /// (512 MB), so the proofs are checked against the sparse root.
    #[test]
    fn windowed_provers_reach_the_top_of_a_2p32_filter() {
        use crate::ef::{elias_fano_encode, elias_fano_range_extract};
        let (m, k, lam) = (32u32, 2u32, 256u32);
        // Bits spread over the whole universe, with some in the last window.
        let mut indices: Vec<u32> =
            (0..2000u32).map(|i| i.wrapping_mul(2_147_483_659)).collect();
        indices.extend([u32::MAX, u32::MAX - 7, u32::MAX - 300]);
        indices.sort_unstable();
        indices.dedup();
        let root = SimpleBloom::merkleize_sparse(&indices, m, k, lam);
        let ef_blob = elias_fano_encode(&indices, crate::ef::ef_universe(m));

        // Whole-filter skip: one bottom cell spanning 2^32 bits.
        let key = b"absent-at-the-top";
        let sparse = sparse_zero_chunk_proof(&indices, key, m, k, lam).expect("a zero bit");
        assert_eq!(derive_bloom_bit_zero(key, m, k, lam, &sparse), Some(root));

        // A normal skip: the LAST window's `hi` is 2^32 exactly.
        let skip = 5u32;
        let cc = compute_chunk_tree_cache_sparse_deep(&indices, m, lam, skip);
        for zero_bit in [u32::MAX as usize - 1, u32::MAX as usize - 8, (1usize << 32) - 4000] {
            assert!(indices.binary_search(&(zero_bit as u32)).is_err());
            let (lo, hi) = window_bit_range(zero_bit, m, lam, skip);
            assert_eq!(hi, 1u64 << 32, "the last window ends at 2^32");
            let w = elias_fano_range_extract(&ef_blob, lo, hi).unwrap();
            assert!(w.contains(&u32::MAX), "the last window must see its own bits");
            let win = ProofWindow { chunk_lo: lo as usize / lam as usize, indices: &w };
            let proof = windowed_zero_chunk_proof(zero_bit, &win, &cc, m, lam, skip);
            assert_eq!(proof.chunk_index as usize, zero_bit / lam as usize);
            assert_eq!(proof.bit_position as usize, zero_bit % lam as usize);
            assert_eq!(reconstruct_bloom_root(&proof), root, "zero_bit={zero_bit}");
        }
    }

    /// The parallel deep-cache builder is the serial one, slot for slot:
    /// empty, one cell, a few cells, every cell nonzero, and the
    /// whole-filter skip where a single cell spans the filter.
    #[test]
    fn sparse_deep_cache_par_matches_serial() {
        let (m, lam) = (16u32, 256u32);
        let random = |n: usize, salt: u64| -> Vec<u32> {
            let mut v: Vec<u32> = (0..n as u64)
                .map(|i| {
                    let h = blake3::hash(&(i ^ (salt << 40)).to_be_bytes());
                    u32::from_be_bytes(h.as_bytes()[..4].try_into().unwrap()) % (1u32 << m)
                })
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let cases: Vec<Vec<u32>> = vec![
            Vec::new(),
            vec![0],
            vec![(1u32 << m) - 1],
            vec![3, 4, 5, 1000, 1001],
            random(50, 1),
            random(5_000, 2),
            random(60_000, 3),
        ];
        for indices in &cases {
            for &skip in &[0u32, 1, 3, 5, whole_filter_skip(m, lam)] {
                let serial = compute_chunk_tree_cache_sparse_deep(indices, m, lam, skip);
                let par = compute_chunk_tree_cache_sparse_deep_par(indices, m, lam, skip);
                assert_eq!(serial, par, "n={} skip={skip}", indices.len());
                assert_eq!(
                    serial[0],
                    SimpleBloom::merkleize_sparse(indices, m, 2, lam),
                    "root slot n={} skip={skip}",
                    indices.len(),
                );
            }
        }
    }

    /// The index-list provers — what opens an FMN leaf's filter, which
    /// holds only `k · entries_per_leaf` bits and must never be
    /// materialized as `2^m/8` bytes — produce the dense provers' exact
    /// bytes, and honour the saturation rule.
    #[test]
    fn test_sparse_provers_match_dense() {
        let (m, k, lam) = (14u32, 2u32, 256u32);

        for &n_keys in &[1usize, 2, 17, 400, 9_000] {
            let mut bf = SimpleBloom::new(m, k, lam);
            for i in 0..n_keys {
                bf.add(format!("leaf-key-{i}").as_bytes());
            }
            assert!(!bf.is_saturated(), "n={n_keys} unexpectedly saturated");
            let indices = bf.to_sparse();
            let root = bf.merkleize();
            assert_eq!(SimpleBloom::merkleize_sparse(&indices, m, k, lam), root);

            // Present keys: the multi-proof that opens the leaf.
            for i in 0..n_keys.min(50) {
                let key = format!("leaf-key-{i}");
                let key = key.as_bytes();
                let dense = bf.prove_bit_set_multi(key).expect("key is in the filter");
                let sparse = sparse_bit_set_multi_proof(&indices, key, m, k, lam)
                    .expect("key is in the filter");
                assert_eq!(
                    dense.serialize(),
                    sparse.serialize(),
                    "multiproof mismatch at n={n_keys} key={i}"
                );
                assert!(verify_bloom_multi_proof(key, m, k, lam, &root, &sparse));
            }

            // Absent keys: the zero proof that covers the leaf.
            let mut covered = 0usize;
            for p in 0..200usize {
                let key = format!("absent-{p}");
                let key = key.as_bytes();
                match bf.check_and_prove_zero(key) {
                    Some(dense) => {
                        let sparse = sparse_zero_chunk_proof(&indices, key, m, k, lam)
                            .expect("dense found a zero bit, so the index list must too");
                        assert_eq!(
                            dense.serialize(),
                            sparse.serialize(),
                            "zero proof mismatch at n={n_keys} probe={p}"
                        );
                        assert_eq!(
                            derive_bloom_bit_zero(key, m, k, lam, &sparse),
                            Some(root),
                            "zero proof must rebuild the filter's own root"
                        );
                        covered += 1;
                    }
                    None => assert!(
                        sparse_zero_chunk_proof(&indices, key, m, k, lam).is_none(),
                        "index list claims a zero bit the dense filter does not have"
                    ),
                }
            }
            assert!(covered > 0, "no absent probe was covered at n={n_keys}");
        }
    }

    /// A saturated filter has no zero bit to prove, and its bit-set proof
    /// is the canonical empty one — the same rule `merkleize_sparse`
    /// applies to the root.
    #[test]
    fn test_sparse_provers_saturation_rule() {
        let (m, k, lam) = (10u32, 2u32, 64u32);
        let all: Vec<u32> = (0..(1u32 << m)).collect();
        let key = b"anything";
        assert_eq!(
            SimpleBloom::merkleize_sparse(&all, m, k, lam),
            saturated_bloom_root(m, lam)
        );
        assert!(sparse_zero_chunk_proof(&all, key, m, k, lam).is_none());
        assert_eq!(
            sparse_bit_set_multi_proof(&all, key, m, k, lam).unwrap().serialize(),
            saturated_multi_proof().serialize(),
        );
    }

    #[test]
    fn test_saturation_rule_fully_saturated() {
        // Saturation rule: a fully saturated filter commits the
        // canonical constant root, and the only valid bit-set proof against
        // it is the canonical empty one.
        let (m, k, lam) = (14u32, 2u32, 256u32);
        let mut bf = SimpleBloom::new(m, k, lam);
        for i in 0u32..200_000 {
            bf.add(&i.to_be_bytes());
        }
        assert!(bf.is_saturated(), "bloom not fully saturated");

        // merkleize() and merkleize_sparse() both yield the canonical constant.
        let canonical = saturated_bloom_root(m, lam);
        assert_eq!(bf.merkleize(), canonical);
        let all_indices: Vec<u32> = (0..1u32 << m).collect();
        assert_eq!(SimpleBloom::merkleize_sparse(&all_indices, m, k, lam), canonical);
        assert!(SimpleBloom::compute_layer_cache_sparse(&all_indices, m, k, lam).is_none());

        // The canonical empty proof verifies for every key…
        for key in [b"alice".as_slice(), b"bob", b"absent-xyz"] {
            assert!(
                verify_bloom_multi_proof(key, m, k, lam, &canonical, &saturated_multi_proof()),
                "canonical empty proof must verify against the canonical root"
            );
        }
        // …and non-empty proofs against the canonical root are rejected.
        let raw_proof = bf.prove_bit_set_multi(b"alice").unwrap();
        assert!(!verify_bloom_multi_proof(b"alice", m, k, lam, &canonical, &raw_proof));
        // The empty proof is worthless against any non-canonical root.
        let unsaturated_root = {
            let mut small = SimpleBloom::new(m, k, lam);
            small.add(b"alice");
            small.merkleize()
        };
        assert!(!verify_bloom_multi_proof(
            b"alice", m, k, lam, &unsaturated_root, &saturated_multi_proof()
        ));
        // No zero-bit proof can exist for a saturated filter.
        assert!(bf.check_and_prove_zero(b"absent-xyz").is_none());
    }

    #[test]
    fn test_saturation_rule_partial_saturation_zero_mode() {
        // Saturation rule: a partially saturated filter — some all-one
        // chunks, but not all — commits the plain zero-mode root, and
        // zero-mode proofs verify for keys landing in all-one chunks.
        let (m, k, lam) = (14u32, 2u32, 256u32);
        let mut bf = SimpleBloom::new(m, k, lam);
        // 50k keys at m=14 saturates most chunks but not all.
        for i in 0u32..50_000 {
            bf.add(&i.to_be_bytes());
        }
        assert!(!bf.is_saturated(), "test setup must not fully saturate");
        let saturated_chunks = bf
            .bits
            .chunks(lam as usize / 8)
            .filter(|c| c.iter().all(|&b| b == 0xFF))
            .count();
        assert!(saturated_chunks > 0, "test setup must produce some saturated chunks");

        // The committed root is the zero-mode root, not the canonical
        // saturated constant.
        let bloom_root = bf.merkleize();
        assert_ne!(bloom_root, saturated_bloom_root(m, lam));

        // Zero-mode proofs verify, including for keys landing in all-one
        // chunks.
        let mut covered_saturated = false;
        for i in 0u32..500 {
            let key = format!("absent-{i}").into_bytes();
            if let Ok(proof) = bf.prove_bit_set_multi(&key) {
                assert!(
                    verify_bloom_multi_proof(&key, m, k, lam, &bloom_root, &proof),
                    "zero-mode multi-proof verification failed for key {:?}",
                    String::from_utf8_lossy(&key),
                );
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
        // Test with larger parameters to exercise deeper collapsed subtrees.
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
    // Word-batched primitive equivalence
    // ------------------------------------------------------------------

    /// Deterministic pseudo-random bytes.
    fn prng_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut i = 0u64;
        while out.len() < len {
            let block =
                blake3::hash(&[seed.to_be_bytes().as_ref(), &i.to_be_bytes()].concat());
            out.extend_from_slice(block.as_bytes());
            i += 1;
        }
        out.truncate(len);
        out
    }

    #[test]
    fn test_range_is_uniform_equivalence() {
        for sentinel in [0x00u8, 0xFF] {
            for len in [0usize, 1, 7, 8, 9, 63, 64, 65, 127, 128, 1000] {
                let uniform = vec![sentinel; len];
                assert!(range_is_uniform(&uniform, sentinel), "uniform len={len}");
                // A single flipped bit at ANY position must be detected —
                // exercises the 64-byte block path, the u64 tail, and the
                // byte tail.
                for pos in 0..len {
                    let mut bytes = vec![sentinel; len];
                    bytes[pos] ^= 0x10;
                    assert!(
                        !range_is_uniform(&bytes, sentinel),
                        "missed mismatch at {pos}, len={len}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_or_bytes_into_equivalence() {
        for len in [0usize, 1, 7, 8, 9, 63, 64, 65, 1000] {
            let a = prng_bytes(len, 1);
            let b = prng_bytes(len, 2);
            let expected: Vec<u8> = a.iter().zip(&b).map(|(&x, &y)| x | y).collect();
            let mut dst = a.clone();
            or_bytes_into(&mut dst, &b);
            assert_eq!(dst, expected, "len={len}");
        }
    }

    #[test]
    fn test_to_sparse_word_batched_equivalence() {
        let bf = make_test_bloom(M, K, LAM, 200, 7);
        // Naive byte-at-a-time reference (the pre-word-batch implementation).
        let mut expected = Vec::new();
        for (byte_idx, &byte) in bf.raw_bytes().iter().enumerate() {
            for bit_idx in 0..8u32 {
                if (byte >> bit_idx) & 1 != 0 {
                    expected.push(byte_idx as u32 * 8 + bit_idx);
                }
            }
        }
        assert_eq!(bf.to_sparse(), expected);
        let rebuilt = SimpleBloom::from_sparse(&bf.to_sparse(), M, K, LAM);
        assert_eq!(rebuilt.raw_bytes(), bf.raw_bytes());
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

    /// The parallel builder is the serial one slot for slot, at the
    /// densities a bench sweep's dense nodes have and at the degenerate
    /// ends (empty, saturated, a skip clamped by a small tree).
    #[test]
    fn deep_cache_par_matches_serial() {
        for &(m, n_keys, skip) in &[
            (20u32, 0usize, 5u32),
            (20, 1, 5),
            (20, 1024, 5),
            (20, 50_000, 5),
            (20, 400_000, 5),
            (12, 300, 10),
            (14, 7, 0),
        ] {
            let bf = make_test_bloom(m, 2, 256, n_keys, 0xBEEF);
            let serial = bf.compute_chunk_tree_cache(skip);
            let par = bf.compute_chunk_tree_cache_par(skip);
            assert_eq!(serial, par, "m={m} n_keys={n_keys} skip={skip}");
        }
    }

    #[test]
    fn deep_cache_root_matches_merkleize() {
        // Root of cache (depth 0) must equal merkleize().
        for &n_keys in &[0, 1, 16, 1024, 50_000] {
            let bf = make_test_bloom(20, 2, 256, n_keys, 0xCAFE);
            let cache = bf.compute_chunk_tree_cache(5);
            let root = bf.merkleize();
            assert_eq!(cache[0], root, "cache root mismatch for n_keys={}", n_keys);
        }
    }

    #[test]
    fn deep_cache_chunk_proofs_byte_identical_to_shallow() {
        // Generated chunk proofs must byte-match the existing depth-2 cached path.
        let bf = make_test_bloom(20, 2, 256, 5000, 0xBEEF);
        let layer = bf.compute_layer_cache().unwrap();
        let deep = bf.compute_chunk_tree_cache(5);

        // Sample a bunch of bit positions across the bloom and compare proofs.
        for i in 0..50 {
            // Use both set and unset positions.
            let bit_pos = (i * 37 * (1u64 << 17) as usize) % (1usize << 20);
            let p_shallow = bf.sparse_make_chunk_proof_cached(bit_pos, &layer);
            let p_deep = bf.sparse_make_chunk_proof_deep_cached(bit_pos, &deep, 5);
            assert_eq!(p_shallow.serialize(), p_deep.serialize(),
                "chunk-proof mismatch at bit_pos={}", bit_pos);
        }
    }

    #[test]
    fn deep_cache_check_and_prove_zero_matches_shallow() {
        let bf = make_test_bloom(20, 2, 256, 1000, 0x1234);
        let layer = bf.compute_layer_cache().unwrap();
        let deep = bf.compute_chunk_tree_cache(5);

        for i in 0..100 {
            let key = format!("query_key_{}", i);
            let p_shallow = bf.check_and_prove_zero_cached(key.as_bytes(), &layer);
            let p_deep = bf.check_and_prove_zero_deep_cached(key.as_bytes(), &deep, 5);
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
        let layer2 = bf2.compute_layer_cache().unwrap();
        let deep2 = bf2.compute_chunk_tree_cache(5);

        for k in &known_keys {
            let p_shallow = bf2.prove_bit_set_multi_cached(k, &layer2).unwrap();
            let p_deep = bf2.prove_bit_set_multi_deep_cached(k, &deep2, 5).unwrap();
            assert_eq!(p_shallow.serialize(), p_deep.serialize(),
                "multi-proof mismatch for key={:?}", k);
        }
    }

    #[test]
    fn deep_cache_small_tree_clamps_skip() {
        // num_chunks < 2^leaf_skip_levels: cache should still produce correct root.
        // m=10, lam=64 → num_chunks = 1024/8 = 128 = 2^7.
        let bf = make_test_bloom(10, 2, 64, 30, 0x7777);
        let cache = bf.compute_chunk_tree_cache(10);
        let root = bf.merkleize();
        assert_eq!(cache_root(&cache), root);
    }

    fn cache_root(cache: &[[u8; 32]]) -> [u8; 32] {
        cache[0]
    }

    // -----------------------------------------------------------------
    // Hostile-input hardening: proof fields arrive over the network,
    // so a malformed one must be a rejected proof, never a panic.
    // -----------------------------------------------------------------

    /// `proof_start_height` is a u16 off the wire; the subtree-hash tables
    /// only cover the heights real trees use.
    #[test]
    fn subtree_hashes_survive_out_of_table_heights() {
        for height in [0u32, 63, 64, 255, 65_535] {
            assert_eq!(zero_subtree_hash(height), h2(&[ZERO_SUBTREE_PREFIX], &height.to_be_bytes()));
            assert_eq!(one_subtree_hash(height), h2(&[ONE_SUBTREE_PREFIX], &height.to_be_bytes()));
        }
        let proof = BloomChunkProof {
            chunk_index: 0,
            chunk_bytes: Vec::new(),
            bit_position: 0,
            path: Vec::new(),
            proof_start_height: 40_000,
        };
        // Reconstructs *something* — just never panics; the caller's root
        // comparison is what rejects it.
        assert_ne!(reconstruct_bloom_root(&proof), [0u8; 32]);
    }

    /// A truncated `chunk_bytes` must not index past its end.
    #[test]
    fn zero_bit_derivation_rejects_short_chunks() {
        let (m, k, lam) = (14u32, 2u32, 256u32);
        let key = b"hostile-input-key";
        let bit = bloom_hashes(key, m, k)[0];
        let chunk_index = (bit / lam as usize) as u32;
        // A path of the right shape for this chunk (siblings arbitrary):
        // the derivation is structural, so only the shape has to be right.
        let path: Vec<([u8; 32], bool)> = (0..m - lam.trailing_zeros())
            .map(|h| ([0u8; 32], (chunk_index >> h) & 1 == 0))
            .collect();
        let mut proof = BloomChunkProof {
            chunk_index,
            chunk_bytes: vec![0u8; (lam / 8) as usize],
            bit_position: (bit % lam as usize) as u16,
            path,
            proof_start_height: 0,
        };
        // Well-formed (if unanchored) proof derives a root.
        assert!(derive_bloom_bit_zero(key, m, k, lam, &proof).is_some());
        // Any other chunk width is rejected rather than indexed into.
        for len in [1usize, 8, 31, 33, 64] {
            proof.chunk_bytes = vec![0u8; len];
            assert!(
                derive_bloom_bit_zero(key, m, k, lam, &proof).is_none(),
                "chunk_bytes of {len} bytes must be rejected"
            );
        }

        // Canonical form: with explicit chunk bytes the anchor height is
        // unused, so a nonzero one is not an alternative encoding of the
        // same proof — it is not a proof.
        proof.chunk_bytes = vec![0u8; (lam / 8) as usize];
        proof.proof_start_height = 1;
        assert!(derive_bloom_bit_zero(key, m, k, lam, &proof).is_none());
        proof.proof_start_height = 0;
        assert!(derive_bloom_bit_zero(key, m, k, lam, &proof).is_some());
    }

    /// A zero-bit proof must open the chunk at the KEY's position. A path
    /// lifted from any all-zero chunk (or all-zero subtree) of the same
    /// filter and relabelled with the key's `(chunk_index, bit_position)`
    /// folds to the real root, so without path binding it would "prove"
    /// a present key absent. Every such relabelling must be refused, as
    /// must a path of the wrong length or with a flipped side bit.
    #[test]
    fn zero_bit_derivation_binds_the_path_to_the_chunk_index() {
        let mut bf = small_bloom();
        bf.add(b"alice");
        let root = bf.merkleize();
        let alice = bloom_hashes(b"alice", M, K);
        assert!(bf.check_and_prove_zero(b"alice").is_none(), "alice is present");

        let mut forgeries = 0usize;
        for i in 0..64u32 {
            let key = format!("absent-{i}");
            let Some(honest) = bf.check_and_prove_zero(key.as_bytes()) else { continue };
            assert_eq!(derive_bloom_bit_zero(key.as_bytes(), M, K, LAM, &honest), Some(root));
            for &pos in &alice {
                let mut forged = honest.clone();
                forged.chunk_index = (pos / LAM as usize) as u32;
                forged.bit_position = (pos % LAM as usize) as u16;
                if !forged.chunk_bytes.is_empty()
                    && (forged.chunk_bytes[forged.bit_position as usize / 8]
                        >> (forged.bit_position % 8))
                        & 1
                        != 0
                {
                    continue; // the lifted bytes have alice's bit set: not a forgery
                }
                forgeries += 1;
                assert_ne!(
                    derive_bloom_bit_zero(b"alice", M, K, LAM, &forged),
                    Some(root),
                    "relabelled zero proof from {key} verified alice absent"
                );
            }
        }
        assert!(forgeries >= 4, "fixture produced only {forgeries} forgery candidates");

        // Structural malformations of an honest proof are refused before
        // any root comparison: a missing step, an extra step, a flipped side.
        let key = (0..64u32)
            .map(|i| format!("absent-{i}"))
            .find(|k| bf.check_and_prove_zero(k.as_bytes()).is_some())
            .expect("an absent key");
        let honest = bf.check_and_prove_zero(key.as_bytes()).unwrap();
        assert!(derive_bloom_bit_zero(key.as_bytes(), M, K, LAM, &honest).is_some());
        let mut short = honest.clone();
        short.path.pop();
        assert!(derive_bloom_bit_zero(key.as_bytes(), M, K, LAM, &short).is_none());
        let mut long = honest.clone();
        long.path.push(([0u8; 32], true));
        assert!(derive_bloom_bit_zero(key.as_bytes(), M, K, LAM, &long).is_none());
        for t in 0..honest.path.len() {
            let mut flipped = honest.clone();
            flipped.path[t].1 = !flipped.path[t].1;
            assert!(derive_bloom_bit_zero(key.as_bytes(), M, K, LAM, &flipped).is_none(), "step {t}");
        }
    }

    /// Slot heights are u8s off the wire: `2^height` must not overflow.
    #[test]
    fn multi_slot_spans_saturate_instead_of_overflowing() {
        for height in [0u8, 31, 32, 64, 255] {
            let span = MultiSlot::AllZero { start_chunk: 0, height }.span_chunks();
            assert_eq!(span, 1u32.checked_shl(height as u32).unwrap_or(0));
        }
        // A bit-set proof carrying an over-wide slot is simply not valid.
        let proof = BloomMultiProof {
            targets: vec![(0, 0)],
            slots: vec![MultiSlot::AllZero { start_chunk: 0, height: 200 }],
            aux_hashes: Vec::new(),
        };
        assert!(!verify_bloom_multi_proof(b"k", 14, 2, 256, &[0u8; 32], &proof));
    }
}
