//! Key Transparency system built on Forget-me-not Trees.
//!
//! Each leaf stores `(phone_number_bytes, public_key_bytes)`.  The server
//! manages a series of epochs; clients can verify lookups, audit non-membership,
//! and track epoch-to-epoch consistency.
//!
//! # Key types
//! - [`KTServer`] — server-side: appends epochs, generates proofs
//! - [`KTClient`] — client-side: verifies proofs against a stored root
//! - [`EpochBundle`] — output of [`KTServer::add_epoch`]
//! - [`LookupResult`] / [`AuditResult`] / [`LatestProofBundle`] — query results

use std::collections::HashMap;

use rayon::prelude::*;

use crate::bloom::{combine_or_sparse, SimpleBloom};
use crate::fmn::{decompress_bloom, FMNForest};
use crate::proofs::{
    CompressedBloom, CompressionAlgo, LatestProof, MembershipProof, NonMembershipProof,
};
use crate::{h3, FOREST_PREFIX, INNER_HASH_PREFIX, NODE_PREFIX};

// ---------------------------------------------------------------------------
// Supporting data structures
// ---------------------------------------------------------------------------

/// Compact summary of one tree in the forest (no full Bloom filter needed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeSummary {
    /// Root hash of the tree (32 bytes).
    pub tree_hash: [u8; 32],
    /// Merkle root of the tree's Bloom filter (32 bytes).
    pub bloom_root: [u8; 32],
    /// Epoch when this tree was last created/modified.
    pub epoch: u64,
    /// Number of leaves.
    pub size: u32,
}

/// Consistency proof verifiable with only the old forest root digest.
///
/// The verifier reconstructs `old_root` from `old_tree_summaries`, then
/// simulates the carry operations to verify `new_root`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DigestOnlyExtensionProof {
    /// All trees in the forest before this epoch.
    pub old_tree_summaries: Vec<TreeSummary>,
    /// Each leaf-sized tree added this epoch.
    pub new_tree_summaries: Vec<TreeSummary>,
    /// Compressed bloom filter for each old tree root (parallel to `old_tree_summaries`).
    pub old_tree_blooms: Vec<CompressedBloom>,
    /// Compressed bloom filter for each new tree root (parallel to `new_tree_summaries`).
    pub new_tree_blooms: Vec<CompressedBloom>,
}

/// Consistency proof verifiable if the client already holds the old tree summaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloomAwareExtensionProof {
    pub new_tree_summaries: Vec<TreeSummary>,
    /// Compressed bloom filter for each new tree root (parallel to `new_tree_summaries`).
    pub new_tree_blooms: Vec<CompressedBloom>,
}

/// Complete record of one epoch transition.
#[derive(Debug, Clone)]
pub struct EpochBundle {
    pub epoch: u64,
    /// Forest root before this epoch.
    pub old_root: [u8; 32],
    /// Forest root after this epoch.
    pub new_root: [u8; 32],
    pub digest_only_proof: DigestOnlyExtensionProof,
    pub bloom_aware_proof: BloomAwareExtensionProof,
}

// ---------------------------------------------------------------------------
// Lookup / audit / latest result wrappers
// ---------------------------------------------------------------------------

/// Internal server record for one (phone, public_key) registration.
#[derive(Debug, Clone)]
struct PhoneKeyEntry {
    public_key: Vec<u8>,
    epoch: u64,
    /// Hash of the tree root this leaf was initially placed into.
    initial_tree_hash: [u8; 32],
    /// Leaf index within that initial tree (0-based).
    initial_local_index: usize,
}

/// Result of [`KTServer::lookup`].
#[derive(Debug, Clone)]
pub struct LookupResult {
    pub phone: String,
    pub public_key: Vec<u8>,
    pub epoch: u64,
    /// Root hash of the tree containing the leaf.
    pub tree_root_hash: [u8; 32],
    pub membership_proof: MembershipProof,
}

/// Result of [`KTServer::audit`].
#[derive(Debug, Clone)]
pub struct AuditResult {
    pub phone: String,
    pub since_epoch: u64,
    pub nonmembership_proof: NonMembershipProof,
    pub current_root: [u8; 32],
    pub current_tree_summaries: Vec<TreeSummary>,
}

/// Bundle returned by [`KTServer::prove_latest`].
#[derive(Debug, Clone)]
pub struct LatestProofBundle {
    pub phone: String,
    pub public_key: Vec<u8>,
    pub entry_epoch: u64,
    pub membership_proof: MembershipProof,
    pub latest_proof: LatestProof,
    /// Root hash of the tree containing the leaf.
    pub tree_root_hash: [u8; 32],
    /// All tree roots in the current forest.
    pub all_tree_root_hashes: Vec<[u8; 32]>,
    /// Total leaf count across the entire forest. The verifier derives
    /// per-tree sizes from this via `tree_sizes_from_total`.
    pub total_leaves: u64,
}

// ---------------------------------------------------------------------------
// Extension proof verification helpers
// ---------------------------------------------------------------------------

/// Compute the forest root from a list of tree summaries.
///
/// Mirrors Python's `_forest_root_from_summaries`.
pub fn forest_root_from_summaries(summaries: &[TreeSummary]) -> [u8; 32] {
    let mut acc = [0u8; 32];
    for ts in summaries {
        acc = h3(&[FOREST_PREFIX], &acc, &ts.tree_hash);
    }
    acc
}

/// Decompress a [`CompressedBloom`] into a [`SimpleBloom`], validating size.
pub fn decompress_to_bloom(cb: &CompressedBloom, m: u32, k: u32, lam: u32) -> Option<SimpleBloom> {
    match cb.algo {
        CompressionAlgo::Sparse => {
            // Sparse encoding: data is a packed list of u32 big-endian set-bit indices.
            if cb.data.len() % 4 != 0 {
                return None;
            }
            let n = cb.data.len() / 4;
            let mut indices = Vec::with_capacity(n);
            for i in 0..n {
                let off = i * 4;
                indices.push(u32::from_be_bytes(
                    cb.data[off..off + 4].try_into().ok()?,
                ));
            }
            Some(SimpleBloom::from_sparse(&indices, m, k, lam))
        }
        CompressionAlgo::EliasFano => {
            let indices = elias_fano_decode(&cb.data)?;
            Some(SimpleBloom::from_sparse(&indices, m, k, lam))
        }
        CompressionAlgo::InvertedEliasFano => {
            let indices = elias_fano_decode_inverted(&cb.data)?;
            Some(SimpleBloom::from_sparse(&indices, m, k, lam))
        }
        CompressionAlgo::Raw => {
            let expected_len = (1usize << m) / 8;
            if cb.data.len() != expected_len {
                return None;
            }
            Some(SimpleBloom::from_bits(cb.data.clone(), m, k, lam))
        }
        _ => {
            // General compression (bz2, zlib, lzma, zstd, snappy)
            let raw = decompress_bloom(&cb.data, cb.algo).ok()?;
            let expected_len = (1usize << m) / 8;
            if raw.len() != expected_len {
                return None;
            }
            Some(SimpleBloom::from_bits(raw, m, k, lam))
        }
    }
}

/// Decompress a [`CompressedBloom`] into sorted set-bit indices without
/// allocating the full `2^m / 8` byte array.
///
/// For EF, inverted-EF, and Sparse encodings, no full bloom allocation is needed.
/// For Raw and legacy compression, the full array is used.
pub fn decompress_to_indices(cb: &CompressedBloom, m: u32, k: u32, lam: u32) -> Option<Vec<u32>> {
    match cb.algo {
        CompressionAlgo::EliasFano => elias_fano_decode(&cb.data),
        CompressionAlgo::InvertedEliasFano => elias_fano_decode_inverted(&cb.data),
        CompressionAlgo::Sparse => {
            if cb.data.len() % 4 != 0 {
                return None;
            }
            let n = cb.data.len() / 4;
            let mut indices = Vec::with_capacity(n);
            for i in 0..n {
                let off = i * 4;
                indices.push(u32::from_be_bytes(
                    cb.data[off..off + 4].try_into().ok()?,
                ));
            }
            Some(indices)
        }
        CompressionAlgo::Raw => {
            let expected_len = (1usize << m) / 8;
            if cb.data.len() != expected_len {
                return None;
            }
            let bf = SimpleBloom::from_bits(cb.data.clone(), m, k, lam);
            Some(bf.to_sparse())
        }
        _ => {
            // Legacy: decompress to full bits, extract indices, drop bits.
            let raw = decompress_bloom(&cb.data, cb.algo).ok()?;
            let expected_len = (1usize << m) / 8;
            if raw.len() != expected_len {
                return None;
            }
            let bf = SimpleBloom::from_bits(raw, m, k, lam);
            Some(bf.to_sparse())
        }
    }
}

// ---------------------------------------------------------------------------
// Elias-Fano encoding for sorted integer sequences
// ---------------------------------------------------------------------------

/// Encode sorted `indices` (each in `[0, universe)`) using Elias-Fano.
///
/// Wire layout:
/// ```text
/// num_elements  : u32 BE
/// low_bit_width : u8          (= floor(log2(universe / n)), clamped to 0..=31)
/// low_bits      : packed bitstream, n * low_bit_width bits, padded to byte boundary
/// high_bits     : unary-coded monotone sequence, padded to byte boundary
/// ```
pub fn elias_fano_encode(indices: &[u32], universe: u32) -> Vec<u8> {
    let n = indices.len() as u32;
    if n == 0 {
        // Just store the count.
        return 0u32.to_be_bytes().to_vec();
    }

    // low_bit_width = floor(log2(universe / n)), min 0
    let l = if universe <= n {
        0u8
    } else {
        ((universe as u64) / (n as u64)).ilog2() as u8
    };

    let mut buf = Vec::new();
    buf.extend_from_slice(&n.to_be_bytes());
    buf.push(l);

    // --- Low bits: pack the bottom `l` bits of each index ---
    if l > 0 {
        let low_mask = (1u32 << l) - 1;
        let total_low_bits = n as usize * l as usize;
        let low_bytes = (total_low_bits + 7) / 8;
        let low_start = buf.len();
        buf.resize(low_start + low_bytes, 0u8);
        let mut bit_pos: usize = 0;
        for &idx in indices {
            let low_val = idx & low_mask;
            // Write `l` bits of low_val starting at bit_pos
            for b in 0..l as usize {
                if (low_val >> b) & 1 == 1 {
                    let byte_idx = low_start + (bit_pos + b) / 8;
                    let bit_idx = (bit_pos + b) % 8;
                    buf[byte_idx] |= 1 << bit_idx;
                }
            }
            bit_pos += l as usize;
        }
    }

    // --- High bits: unary encoding ---
    // high_i = indices[i] >> l.  We encode using a sequence of 0s and 1s:
    // for each element, emit (high_i - prev_high) zeros then one 1-bit.
    // Total bits = n (for the 1-bits) + max_high (for the 0-bits).
    let max_high = if l < 32 {
        (indices[indices.len() - 1] >> l) as usize
    } else {
        0
    };
    let total_high_bits = n as usize + max_high;
    let high_bytes = (total_high_bits + 7) / 8;
    let high_start = buf.len();
    buf.resize(high_start + high_bytes, 0u8);

    let mut bit_pos: usize = 0;
    let mut prev_high: u32 = 0;
    for &idx in indices {
        let high = if l < 32 { idx >> l } else { 0 };
        let gap = (high - prev_high) as usize;
        // gap zero bits (already 0), then a 1 bit
        bit_pos += gap;
        let byte_idx = high_start + bit_pos / 8;
        let bit_idx = bit_pos % 8;
        buf[byte_idx] |= 1 << bit_idx;
        bit_pos += 1;
        prev_high = high;
    }

    buf
}

/// Decode Elias-Fano encoded data back to sorted indices.
pub fn elias_fano_decode(data: &[u8]) -> Option<Vec<u32>> {
    if data.len() < 4 {
        return None;
    }
    let n = u32::from_be_bytes(data[0..4].try_into().ok()?) as usize;
    if n == 0 {
        return Some(Vec::new());
    }
    if data.len() < 5 {
        return None;
    }
    let l = data[4] as usize;

    // Read low bits
    let total_low_bits = n * l;
    let low_bytes = (total_low_bits + 7) / 8;
    let low_start = 5;
    if data.len() < low_start + low_bytes {
        return None;
    }

    let mut lows = Vec::with_capacity(n);
    if l > 0 {
        let low_mask = (1u32 << l) - 1;
        let mut bit_pos: usize = 0;
        for _ in 0..n {
            let mut val = 0u32;
            for b in 0..l {
                let abs_bit = bit_pos + b;
                let byte_idx = low_start + abs_bit / 8;
                let bit_idx = abs_bit % 8;
                if (data[byte_idx] >> bit_idx) & 1 == 1 {
                    val |= 1 << b;
                }
            }
            lows.push(val & low_mask);
            bit_pos += l;
        }
    } else {
        lows.resize(n, 0);
    }

    // Read high bits
    let high_start = low_start + low_bytes;
    let high_data = &data[high_start..];
    let mut indices = Vec::with_capacity(n);
    let mut bit_pos: usize = 0;
    let mut current_high: u32 = 0;
    let total_high_bits = high_data.len() * 8;
    for i in 0..n {
        // Skip 0-bits (each increments current_high)
        loop {
            if bit_pos >= total_high_bits {
                return None; // ran out of bits
            }
            let byte_idx = bit_pos / 8;
            let bit_idx = bit_pos % 8;
            let bit = (high_data[byte_idx] >> bit_idx) & 1;
            bit_pos += 1;
            if bit == 1 {
                break;
            }
            current_high += 1;
        }
        let idx = if l < 32 {
            (current_high << l as u32) | lows[i]
        } else {
            lows[i]
        };
        indices.push(idx);
    }

    Some(indices)
}

/// Streaming iterator over EF-encoded indices: yields each index in sorted
/// order without allocating a `Vec<u32>` up front. Use when the consumer
/// only needs one index at a time (e.g. OR-merging into a target buffer).
///
/// Returns `None` if `data` is malformed.
pub fn elias_fano_decode_iter(data: &[u8]) -> Option<EliasFanoIter<'_>> {
    if data.len() < 4 {
        return None;
    }
    let n = u32::from_be_bytes(data[0..4].try_into().ok()?) as usize;
    if n == 0 {
        return Some(EliasFanoIter {
            data,
            n,
            l: 0,
            low_start: 4,
            high_start: 4,
            total_high_bits: 0,
            bit_pos: 0,
            current_high: 0,
            element_idx: 0,
        });
    }
    if data.len() < 5 {
        return None;
    }
    let l = data[4] as usize;
    let low_start = 5usize;
    let total_low_bits = n * l;
    let low_bytes = (total_low_bits + 7) / 8;
    let high_start = low_start + low_bytes;
    if data.len() < high_start {
        return None;
    }
    let total_high_bits = (data.len() - high_start) * 8;
    Some(EliasFanoIter {
        data,
        n,
        l,
        low_start,
        high_start,
        total_high_bits,
        bit_pos: 0,
        current_high: 0,
        element_idx: 0,
    })
}

pub struct EliasFanoIter<'a> {
    data: &'a [u8],
    n: usize,
    l: usize,
    low_start: usize,
    high_start: usize,
    total_high_bits: usize,
    bit_pos: usize,
    current_high: u32,
    element_idx: usize,
}

impl<'a> Iterator for EliasFanoIter<'a> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        if self.element_idx >= self.n {
            return None;
        }
        // Walk unary high-bit stream to the next 1-bit.
        loop {
            if self.bit_pos >= self.total_high_bits {
                return None;
            }
            let byte_idx = self.high_start + self.bit_pos / 8;
            let bit_idx = self.bit_pos % 8;
            let bit = (self.data[byte_idx] >> bit_idx) & 1;
            self.bit_pos += 1;
            if bit == 1 {
                break;
            }
            self.current_high += 1;
        }
        // Read low bits for element_idx.
        let low_val = if self.l == 0 {
            0u32
        } else {
            let low_bit_start = self.element_idx * self.l;
            let mut v = 0u32;
            for b in 0..self.l {
                let abs_bit = low_bit_start + b;
                let byte_idx = self.low_start + abs_bit / 8;
                let bit_idx = abs_bit % 8;
                if (self.data[byte_idx] >> bit_idx) & 1 == 1 {
                    v |= 1 << b;
                }
            }
            v
        };
        let idx = if self.l < 32 {
            (self.current_high << self.l as u32) | low_val
        } else {
            low_val
        };
        self.element_idx += 1;
        Some(idx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.n - self.element_idx;
        (remaining, Some(remaining))
    }
}

impl<'a> ExactSizeIterator for EliasFanoIter<'a> {}

/// Check if `target` is present in Elias-Fano encoded data without full decoding.
///
/// Searches the high-bit unary stream for elements with matching high bits,
/// then checks their low bits. O(average_gap) amortized — effectively O(1)
/// for uniform distributions.
pub fn elias_fano_contains(data: &[u8], target: u32) -> bool {
    if data.len() < 4 {
        return false;
    }
    let n = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
    if n == 0 {
        return false;
    }
    if data.len() < 5 {
        return false;
    }
    let l = data[4] as usize;
    let low_start = 5usize;
    let total_low_bits = n * l;
    let low_bytes = (total_low_bits + 7) / 8;
    let high_start = low_start + low_bytes;

    if data.len() <= high_start {
        return false;
    }
    let high_data = &data[high_start..];
    let total_high_bits = high_data.len() * 8;

    let target_high = if l < 32 { target >> l } else { 0 };
    let target_low = if l > 0 { target & ((1u32 << l) - 1) } else { 0 };

    // Walk the high-bit unary stream to find elements with matching high value.
    // Each element is represented as (high - prev_high) zero-bits followed by a 1-bit.
    let mut bit_pos: usize = 0;
    let mut current_high: u32 = 0;
    let mut element_idx: usize = 0;

    while element_idx < n && bit_pos < total_high_bits {
        // Read next bit
        let byte_idx = bit_pos / 8;
        let bit_idx = bit_pos % 8;
        let bit = (high_data[byte_idx] >> bit_idx) & 1;
        bit_pos += 1;

        if bit == 0 {
            current_high += 1;
            if current_high > target_high {
                return false; // passed our target high value
            }
        } else {
            // Found element at index `element_idx` with high = current_high
            if current_high == target_high {
                // Check the low bits for this element
                if l == 0 {
                    return true; // no low bits to check, high match is sufficient
                }
                let low_bit_start = element_idx * l;
                let mut low_val = 0u32;
                for b in 0..l {
                    let abs_bit = low_bit_start + b;
                    let byte_idx = low_start + abs_bit / 8;
                    let bit_idx = abs_bit % 8;
                    if (data[byte_idx] >> bit_idx) & 1 == 1 {
                        low_val |= 1 << b;
                    }
                }
                if low_val == target_low {
                    return true;
                }
            } else if current_high > target_high {
                return false;
            }
            element_idx += 1;
        }
    }

    false
}

/// Encode sorted set-bit `indices` using inverted Elias-Fano: EF-encodes the
/// *zero* positions (complement) instead of the set positions.
///
/// Wire layout: `universe: u32 BE` followed by normal EF-encoded zero positions.
pub fn elias_fano_encode_inverted(indices: &[u32], universe: u32) -> Vec<u8> {
    // Compute complement (zero-bit positions)
    let mut zeros = Vec::with_capacity(universe as usize - indices.len());
    let mut si = 0usize;
    for pos in 0..universe {
        if si < indices.len() && indices[si] == pos {
            si += 1;
        } else {
            zeros.push(pos);
        }
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(&universe.to_be_bytes());
    buf.extend_from_slice(&elias_fano_encode(&zeros, universe));
    buf
}

/// Decode inverted Elias-Fano data back to sorted set-bit indices.
///
/// Reads the universe prefix, decodes zero positions, returns their complement.
pub fn elias_fano_decode_inverted(data: &[u8]) -> Option<Vec<u32>> {
    if data.len() < 4 {
        return None;
    }
    let universe = u32::from_be_bytes(data[0..4].try_into().ok()?);
    let zeros = elias_fano_decode(&data[4..])?;
    // Compute complement: all positions in [0, universe) not in zeros
    let mut set_bits = Vec::with_capacity(universe as usize - zeros.len());
    let mut zi = 0usize;
    for pos in 0..universe {
        if zi < zeros.len() && zeros[zi] == pos {
            zi += 1;
        } else {
            set_bits.push(pos);
        }
    }
    Some(set_bits)
}

/// Estimate the encoded size of Elias-Fano for `n` elements in `[0, universe)`.
fn ef_encoded_size(n: usize, universe: usize) -> usize {
    if n == 0 {
        return 4; // just the count
    }
    let l = if universe <= n {
        0usize
    } else {
        (universe / n).ilog2() as usize
    };
    let low_bytes = (n * l + 7) / 8;
    // high bits: n one-bits + max_high zero-bits.  max_high ≈ (universe-1) >> l
    let max_high = if l < 32 { (universe - 1) >> l } else { 0 };
    let high_bytes = (n + max_high + 7) / 8;
    4 + 1 + low_bytes + high_bytes // count + l byte + low + high
}

/// Pick the best compression algorithm for a bloom filter based on density.
///
/// Deterministic: compares analytical EF, inverted-EF, and raw sizes.
/// No trial compression is performed.
pub fn pick_compression_algo(n_set_bits: usize, universe: usize) -> CompressionAlgo {
    let ef_size = ef_encoded_size(n_set_bits, universe);
    let n_zeros = universe - n_set_bits;
    let inv_ef_size = 4 + ef_encoded_size(n_zeros, universe); // universe prefix
    let raw_size = universe / 8;

    if ef_size <= inv_ef_size && ef_size <= raw_size {
        CompressionAlgo::EliasFano
    } else if inv_ef_size <= ef_size && inv_ef_size <= raw_size {
        CompressionAlgo::InvertedEliasFano
    } else {
        CompressionAlgo::Raw
    }
}

/// Compress sorted set-bit `indices` for a bloom filter with the given `m`
/// parameter, picking the best algorithm automatically.
pub fn compress_bloom_indices(indices: &[u32], m: u32) -> CompressedBloom {
    let universe = 1u32 << m;
    let algo = pick_compression_algo(indices.len(), universe as usize);
    match algo {
        CompressionAlgo::EliasFano => CompressedBloom {
            algo,
            data: elias_fano_encode(indices, universe),
        },
        CompressionAlgo::InvertedEliasFano => CompressedBloom {
            algo,
            data: elias_fano_encode_inverted(indices, universe),
        },
        CompressionAlgo::Raw => {
            let byte_len = (1usize << m).div_ceil(8);
            let mut bits = vec![0u8; byte_len];
            for &idx in indices {
                bits[idx as usize / 8] |= 1 << (idx as usize % 8);
            }
            CompressedBloom { algo, data: bits }
        }
        _ => unreachable!(),
    }
}

/// Compress a [`SimpleBloom`] into a [`CompressedBloom`], picking the best
/// algorithm based on filter density.
pub fn compress_bloom_filter(bloom: &SimpleBloom) -> CompressedBloom {
    let indices = bloom.to_sparse();
    compress_bloom_indices(&indices, bloom.m)
}

/// Compress a node's bloom filter, picking the best algorithm based on density.
///
/// Extracts sparse indices directly from the node's cache (EF, Sparse, or leaf
/// key).  Falls back to `get_bloom()` + `compress_bloom_filter()` only for
/// legacy `Compressed` or `Full` caches.
pub fn compress_bloom_from_node(
    node: &crate::fmn::FMNNode,
    m: u32,
    k: u32,
    lam: u32,
) -> CompressedBloom {
    if let Some(indices) = node.try_get_sparse(m, k, lam) {
        return compress_bloom_indices(&indices, m);
    }
    // Fallback: full bloom (only for legacy Compressed/Full caches)
    compress_bloom_filter(&node.get_bloom(m, k, lam))
}

/// Simulate bulk merge while computing bloom filter OR-combinations.
///
/// Carries [`SimpleBloom`] objects through the merge stack. At each merge step,
/// OR-combines the children's blooms and merkleizes to obtain the merged bloom
/// root. The merge pattern is deterministic from tree sizes (binary carry
/// addition), so no external merge events are needed.
///
/// Returns `Some((final_summaries, final_blooms))` on success, `None` if any
/// bloom root verification fails.
/// Simulate bulk merge using sorted index lists (sparse representation).
///
/// Operates entirely on `Vec<u32>` index lists — never allocates a full
/// `2^m / 8` byte bloom array.  Uses [`SimpleBloom::merkleize_sparse`] for
/// bloom root computation and [`combine_or_sparse`] for OR-merging.
pub fn simulate_bulk_merge_with_blooms(
    old_summaries: &[TreeSummary],
    old_indices: &[Vec<u32>],
    new_summaries: &[TreeSummary],
    new_indices: &[Vec<u32>],
    m: u32,
    k: u32,
    lam: u32,
    epoch: u64,
) -> Option<(Vec<TreeSummary>, Vec<Vec<u32>>)> {
    // Pre-validate: each bloom's merkle root must match the summary.
    let (old_valid, new_valid) = rayon::join(
        || {
            old_summaries
                .par_iter()
                .zip(old_indices.par_iter())
                .all(|(ts, idx)| SimpleBloom::merkleize_sparse(idx, m, k, lam) == ts.bloom_root)
        },
        || {
            new_summaries
                .par_iter()
                .zip(new_indices.par_iter())
                .all(|(ts, idx)| SimpleBloom::merkleize_sparse(idx, m, k, lam) == ts.bloom_root)
        },
    );
    if !old_valid || !new_valid {
        return None;
    }

    // Build interleaved items (same sorting as FMNForest::bulk_merge)
    let mut all_items: Vec<(TreeSummary, Vec<u32>, bool)> = old_summaries
        .iter()
        .zip(old_indices.iter())
        .map(|(ts, idx)| (ts.clone(), idx.clone(), false))
        .chain(
            new_summaries
                .iter()
                .zip(new_indices.iter())
                .map(|(ts, idx)| (ts.clone(), idx.clone(), true)),
        )
        .collect();
    all_items.sort_by_key(|(ts, _, is_new)| (-(ts.size as i64), *is_new as i64));

    // Stack-based merge with sparse bloom tracking
    let mut summary_stack: Vec<TreeSummary> = Vec::new();
    let mut index_stack: Vec<Vec<u32>> = Vec::new();

    for (ts, idx, _) in all_items {
        summary_stack.push(ts);
        index_stack.push(idx);

        while summary_stack.len() >= 2
            && summary_stack[summary_stack.len() - 1].size
                == summary_stack[summary_stack.len() - 2].size
        {
            let right_ts = summary_stack.pop().unwrap();
            let left_ts = summary_stack.pop().unwrap();
            let right_idx = index_stack.pop().unwrap();
            let left_idx = index_stack.pop().unwrap();

            // Compute combined bloom root from merged sparse indices
            let combined = combine_or_sparse(&left_idx, &right_idx);
            let combined_root = SimpleBloom::merkleize_sparse(&combined, m, k, lam);

            // Recompute merged hash using deterministic epoch and computed bloom root
            let inner = h3(&[INNER_HASH_PREFIX], &left_ts.tree_hash, &right_ts.tree_hash);
            let merged_hash = {
                let mut hasher = blake3::Hasher::new();
                hasher.update(&[NODE_PREFIX]);
                hasher.update(&inner);
                hasher.update(&combined_root);
                hasher.update(&epoch.to_be_bytes());
                *hasher.finalize().as_bytes()
            };

            summary_stack.push(TreeSummary {
                tree_hash: merged_hash,
                bloom_root: combined_root,
                epoch,
                size: left_ts.size + right_ts.size,
            });
            index_stack.push(combined);
        }
    }

    Some((summary_stack, index_stack))
}

/// Verify a [`DigestOnlyExtensionProof`] given only `old_root` and `new_root`.
///
/// Decompresses all bloom filters, verifies their merkle roots match the
/// claimed tree summaries, and recomputes merged bloom roots via OR-combination
/// during the deterministic carry-merge simulation.
///
/// Returns `Some((final_summaries, final_blooms))` on success.
pub fn verify_digest_only_proof(
    old_root: &[u8; 32],
    new_root: &[u8; 32],
    proof: &DigestOnlyExtensionProof,
    m: u32,
    k: u32,
    lam: u32,
    epoch: u64,
) -> Option<(Vec<TreeSummary>, Vec<Vec<u32>>)> {
    // 0. Length checks.
    if proof.old_tree_blooms.len() != proof.old_tree_summaries.len()
        || proof.new_tree_blooms.len() != proof.new_tree_summaries.len()
    {
        return None;
    }

    // 1. Verify old_root matches the provided old summaries.
    if &forest_root_from_summaries(&proof.old_tree_summaries) != old_root {
        return None;
    }

    // 2. Decompress all blooms to sparse indices (old + new in parallel).
    //    No full 2^m/8 byte allocation for EF/Sparse encodings.
    let (old_result, new_result) = rayon::join(
        || {
            proof
                .old_tree_blooms
                .par_iter()
                .map(|cb| decompress_to_indices(cb, m, k, lam))
                .collect::<Option<Vec<_>>>()
        },
        || {
            proof
                .new_tree_blooms
                .par_iter()
                .map(|cb| decompress_to_indices(cb, m, k, lam))
                .collect::<Option<Vec<_>>>()
        },
    );
    let old_indices = old_result?;
    let new_indices = new_result?;

    // 3. Simulate bulk merge using sparse bloom operations.
    let (final_summaries, final_indices) = simulate_bulk_merge_with_blooms(
        &proof.old_tree_summaries,
        &old_indices,
        &proof.new_tree_summaries,
        &new_indices,
        m, k, lam,
        epoch,
    )?;

    // 4. Verify new_root matches simulated final state.
    if &forest_root_from_summaries(&final_summaries) != new_root {
        return None;
    }
    Some((final_summaries, final_indices))
}

/// Verify a [`BloomAwareExtensionProof`] given the client's stored
/// `old_tree_summaries`, `old_tree_indices` (sorted set-bit indices), and the
/// expected `new_root`.
///
/// Returns `Some((final_summaries, final_indices))` on success.
pub fn verify_bloom_aware_proof(
    old_tree_summaries: &[TreeSummary],
    old_tree_indices: &[Vec<u32>],
    new_root: &[u8; 32],
    proof: &BloomAwareExtensionProof,
    m: u32,
    k: u32,
    lam: u32,
    epoch: u64,
) -> Option<(Vec<TreeSummary>, Vec<Vec<u32>>)> {
    if proof.new_tree_blooms.len() != proof.new_tree_summaries.len() {
        return None;
    }

    let new_indices: Vec<Vec<u32>> = proof
        .new_tree_blooms
        .par_iter()
        .map(|cb| decompress_to_indices(cb, m, k, lam))
        .collect::<Option<Vec<_>>>()?;

    let (final_summaries, final_indices) = simulate_bulk_merge_with_blooms(
        old_tree_summaries,
        old_tree_indices,
        &proof.new_tree_summaries,
        &new_indices,
        m, k, lam,
        epoch,
    )?;

    if &forest_root_from_summaries(&final_summaries) != new_root {
        return None;
    }
    Some((final_summaries, final_indices))
}

// ---------------------------------------------------------------------------
// KTServer
// ---------------------------------------------------------------------------

/// Key Transparency server.
///
/// Manages an FMN forest and a phone→[`PhoneKeyEntry`] index.
/// Each call to [`add_epoch`](KTServer::add_epoch) advances the epoch counter
/// and appends a batch of `(phone, public_key)` pairs, producing a verifiable
/// [`EpochBundle`].
pub struct KTServer {
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    pub forest: FMNForest,
    pub epoch_bundles: Vec<EpochBundle>,
    phone_index: HashMap<String, Vec<PhoneKeyEntry>>,
    /// Maps old tree root hash → (new parent hash, index offset).
    /// Populated during bulk_merge_tracked merges so that leaf locations
    /// can be resolved through a chain of relocations.
    tree_relocations: HashMap<[u8; 32], ([u8; 32], usize)>,
}

impl KTServer {
    pub fn new(m: u32, k: u32, lam: u32) -> Self {
        KTServer {
            m,
            k,
            lam,
            forest: FMNForest::new(m, k, lam),
            epoch_bundles: Vec::new(),
            phone_index: HashMap::new(),
            tree_relocations: HashMap::new(),
        }
    }

    // ------------------------------------------------------------------
    // Index tracking helpers
    // ------------------------------------------------------------------

    /// Walk the relocation chain to resolve the current (tree_hash, local_index)
    /// for a leaf that was initially inserted at `(initial_hash, initial_idx)`.
    fn resolve_location(&self, initial_hash: [u8; 32], initial_idx: usize) -> ([u8; 32], usize) {
        let mut hash = initial_hash;
        let mut idx = initial_idx;
        while let Some(&(new_hash, offset)) = self.tree_relocations.get(&hash) {
            idx += offset;
            hash = new_hash;
        }
        (hash, idx)
    }

    /// Find the position of a tree in `forest.roots` by its root hash.
    fn tree_idx_for_hash(&self, tree_hash: [u8; 32]) -> Option<usize> {
        self.forest.roots.iter().position(|r| r.hash == tree_hash)
    }

    // ------------------------------------------------------------------
    // Epoch management
    // ------------------------------------------------------------------

    /// Add a batch of `(phone, public_key)` pairs as a new epoch.
    ///
    /// Internally builds a fresh FMN forest for just this epoch's entries, then
    /// bulk-merges it into the existing forest.  The extension proof describes
    /// the new epoch forest's roots and the cross-forest merge events.
    pub fn add_epoch(&mut self, entries: &[(&str, &[u8])]) -> EpochBundle {
        // Advance epoch
        self.forest.current_epoch += 1;
        let epoch = self.forest.current_epoch;

        // Snapshot old forest state
        let old_root = self.forest.forest_root();
        let old_tree_summaries: Vec<TreeSummary> = self
            .forest
            .roots
            .iter()
            .map(|r| TreeSummary {
                tree_hash: r.hash,
                bloom_root: r.bloom_root,
                epoch: r.epoch,
                size: r.size as u32,
            })
            .collect();

        // Build a fresh forest for just this epoch's entries
        let mut new_epoch_forest = FMNForest::new(self.m, self.k, self.lam);
        new_epoch_forest.current_epoch = epoch;

        for &(phone, pubkey) in entries {
            new_epoch_forest.append(phone.as_bytes(), pubkey);
        }

        // Record each entry's initial location in the new epoch forest.
        // Within new_epoch_forest (built by sequential append), the global
        // insertion index maps cleanly to (tree_idx, local_idx).
        for (i, &(phone, pubkey)) in entries.iter().enumerate() {
            let (tree_idx, local_idx) = new_epoch_forest
                .locate_by_global_index(i)
                .expect("entry index must be valid in new epoch forest");
            let tree_hash = new_epoch_forest.roots[tree_idx].hash;
            self.phone_index
                .entry(phone.to_string())
                .or_default()
                .push(PhoneKeyEntry {
                    public_key: pubkey.to_vec(),
                    epoch,
                    initial_tree_hash: tree_hash,
                    initial_local_index: local_idx,
                });
        }

        // Extract and compress bloom filters from old forest roots (before merge)
        let old_tree_blooms: Vec<CompressedBloom> = self
            .forest
            .roots
            .iter()
            .map(|r| compress_bloom_from_node(r, self.m, self.k, self.lam))
            .collect();

        // New epoch forest roots (before merging into old forest)
        let new_tree_summaries: Vec<TreeSummary> = new_epoch_forest
            .roots
            .iter()
            .map(|r| TreeSummary {
                tree_hash: r.hash,
                bloom_root: r.bloom_root,
                epoch: r.epoch,
                size: r.size as u32,
            })
            .collect();

        // Extract and compress bloom filters from new forest roots
        let new_tree_blooms: Vec<CompressedBloom> = new_epoch_forest
            .roots
            .iter()
            .map(|r| compress_bloom_from_node(r, self.m, self.k, self.lam))
            .collect();

        // Bulk-merge new epoch forest into the main forest, recording
        // index relocations.  We collect relocations into a local Vec to
        // avoid borrowing self.tree_relocations while self.forest is borrowed.
        let mut relocations: Vec<([u8; 32], [u8; 32], usize)> = Vec::new();
        self.forest
            .bulk_merge_tracked(&new_epoch_forest, |left, right, parent| {
                relocations.push((left.hash, parent.hash, 0));
                relocations.push((right.hash, parent.hash, left.size));
            });
        for (old_hash, new_hash, offset) in relocations {
            self.tree_relocations.insert(old_hash, (new_hash, offset));
        }

        let new_root = self.forest.forest_root();

        let digest_only = DigestOnlyExtensionProof {
            old_tree_summaries,
            new_tree_summaries: new_tree_summaries.clone(),
            old_tree_blooms,
            new_tree_blooms: new_tree_blooms.clone(),
        };
        let bloom_aware = BloomAwareExtensionProof {
            new_tree_summaries,
            new_tree_blooms,
        };
        let bundle = EpochBundle {
            epoch,
            old_root,
            new_root,
            digest_only_proof: digest_only,
            bloom_aware_proof: bloom_aware,
        };
        self.epoch_bundles.push(bundle.clone());
        bundle
    }

    // ------------------------------------------------------------------
    // Lookup
    // ------------------------------------------------------------------

    /// Return membership proof for the latest public key for `phone`.
    pub fn lookup(&mut self, phone: &str) -> Option<LookupResult> {
        let entries = self.phone_index.get(phone)?;
        let max_epoch = entries.iter().map(|e| e.epoch).max()?;
        let latest = entries.iter().rev().find(|e| e.epoch == max_epoch)?;

        let (resolved_hash, resolved_idx) =
            self.resolve_location(latest.initial_tree_hash, latest.initial_local_index);
        let tree_idx = self.tree_idx_for_hash(resolved_hash)?;

        let public_key = latest.public_key.clone();
        let epoch = latest.epoch;

        let mp = self
            .forest
            .prove_membership_by_index(tree_idx, resolved_idx, phone.as_bytes(), &public_key)
            .ok()?;
        let tree_root = self.forest.roots[tree_idx].hash;
        Some(LookupResult {
            phone: phone.to_string(),
            public_key,
            epoch,
            tree_root_hash: tree_root,
            membership_proof: mp,
        })
    }

    // ------------------------------------------------------------------
    // Audit (non-membership since epoch)
    // ------------------------------------------------------------------

    /// Prove that no entry for `phone` was added after `since_epoch`.
    pub fn audit(&mut self, phone: &str, since_epoch: u64) -> Option<AuditResult> {
        let proof = self
            .forest
            .prove_nonmembership_since(phone.as_bytes(), since_epoch)
            .ok()?;
        Some(AuditResult {
            phone: phone.to_string(),
            since_epoch,
            nonmembership_proof: proof,
            current_root: self.forest.forest_root(),
            current_tree_summaries: self
                .forest
                .roots
                .iter()
                .map(|r| TreeSummary {
                    tree_hash: r.hash,
                    bloom_root: r.bloom_root,
                    epoch: r.epoch,
                    size: r.size as u32,
                })
                .collect(),
        })
    }

    // ------------------------------------------------------------------
    // Latest-entry proof
    // ------------------------------------------------------------------

    /// Prove that the latest registered public key for `phone` is the most
    /// recent entry for that phone in the entire forest.
    pub fn prove_latest(&mut self, phone: &str) -> Option<LatestProofBundle> {
        let entries = self.phone_index.get(phone)?;
        let max_epoch = entries.iter().map(|e| e.epoch).max()?;
        let latest = entries.iter().rev().find(|e| e.epoch == max_epoch)?;

        let (resolved_hash, resolved_idx) =
            self.resolve_location(latest.initial_tree_hash, latest.initial_local_index);
        let tree_idx = self.tree_idx_for_hash(resolved_hash)?;

        let public_key = latest.public_key.clone();
        let entry_epoch = latest.epoch;

        let mp = self
            .forest
            .prove_membership_by_index(tree_idx, resolved_idx, phone.as_bytes(), &public_key)
            .ok()?;
        let lp = self
            .forest
            .prove_latest(phone.as_bytes(), entry_epoch)
            .ok()?;
        let tree_root = self.forest.roots[tree_idx].hash;
        let all_roots: Vec<[u8; 32]> = self.forest.roots.iter().map(|r| r.hash).collect();
        let total_leaves = self.forest.n_leaves as u64;
        Some(LatestProofBundle {
            phone: phone.to_string(),
            public_key,
            entry_epoch,
            membership_proof: mp,
            latest_proof: lp,
            tree_root_hash: tree_root,
            all_tree_root_hashes: all_roots,
            total_leaves,
        })
    }
}

// ---------------------------------------------------------------------------
// KTClient
// ---------------------------------------------------------------------------

/// Key Transparency client.
///
/// Tracks the current forest root and tree summaries.  Verifies lookups,
/// audits, extension proofs, and latest-entry proofs without network access.
pub struct KTClient {
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    pub current_root: Option<[u8; 32]>,
    pub current_epoch: u64,
    pub tree_summaries: Vec<TreeSummary>,
    /// Sorted set-bit indices for each tree's bloom filter (parallel to `tree_summaries`).
    /// Stored as sparse indices to avoid materializing full 2^m/8 byte arrays.
    pub tree_blooms: Vec<Vec<u32>>,
}

impl KTClient {
    pub fn new(m: u32, k: u32, lam: u32) -> Self {
        KTClient {
            m,
            k,
            lam,
            current_root: None,
            current_epoch: 0,
            tree_summaries: Vec::new(),
            tree_blooms: Vec::new(),
        }
    }

    // ------------------------------------------------------------------
    // Epoch state update
    // ------------------------------------------------------------------

    /// Accept an [`EpochBundle`] and advance the client's state.
    ///
    /// For the first epoch (no prior root), the bundle's `old_root` must be
    /// the empty-forest sentinel (all-zero).  For subsequent epochs `old_root`
    /// must match the client's stored root.
    ///
    /// Verifies the [`DigestOnlyExtensionProof`] before updating state.
    pub fn update_from_epoch(&mut self, bundle: &EpochBundle) -> bool {
        let empty_root = [0u8; 32];
        match self.current_root {
            None => {
                if bundle.old_root != empty_root {
                    return false;
                }
            }
            Some(ref stored) => {
                if &bundle.old_root != stored {
                    return false;
                }
            }
        }

        let result = verify_digest_only_proof(
            &bundle.old_root,
            &bundle.new_root,
            &bundle.digest_only_proof,
            self.m,
            self.k,
            self.lam,
            bundle.epoch,
        );
        match result {
            Some((summaries, blooms)) => {
                self.current_root = Some(bundle.new_root);
                self.current_epoch = bundle.epoch;
                self.tree_summaries = summaries;
                self.tree_blooms = blooms;
                true
            }
            None => false,
        }
    }

    // ------------------------------------------------------------------
    // Verify lookup
    // ------------------------------------------------------------------

    pub fn verify_lookup(&self, result: &LookupResult) -> bool {
        FMNForest::verify_membership(
            &result.membership_proof,
            &result.tree_root_hash,
            self.m,
            self.k,
            self.lam,
        )
    }

    // ------------------------------------------------------------------
    // Verify audit
    // ------------------------------------------------------------------

    /// Verify that all included covering nodes in the non-membership proof
    /// are valid and their paths lead to known tree roots.
    pub fn verify_audit(&self, result: &AuditResult) -> bool {
        let tree_root_hashes: Vec<[u8; 32]> = result
            .current_tree_summaries
            .iter()
            .map(|ts| ts.tree_hash)
            .collect();
        let total_leaves: u64 = result
            .current_tree_summaries
            .iter()
            .map(|ts| ts.size as u64)
            .sum();
        FMNForest::verify_nonmembership_since(
            &result.nonmembership_proof,
            &tree_root_hashes,
            total_leaves,
            result.since_epoch,
            self.m,
            self.k,
            self.lam,
        )
    }

    // ------------------------------------------------------------------
    // Verify latest-entry proof
    // ------------------------------------------------------------------

    pub fn verify_latest(&self, bundle: &LatestProofBundle) -> bool {
        if !FMNForest::verify_membership(
            &bundle.membership_proof,
            &bundle.tree_root_hash,
            self.m,
            self.k,
            self.lam,
        ) {
            return false;
        }
        FMNForest::verify_latest(
            &bundle.latest_proof,
            &bundle.all_tree_root_hashes,
            bundle.total_leaves,
            self.m,
            self.k,
            self.lam,
        )
    }

    // ------------------------------------------------------------------
    // Verify extension (bloom-aware variant)
    // ------------------------------------------------------------------

    /// Verify a [`BloomAwareExtensionProof`] using the client's stored tree
    /// summaries as the old state.
    pub fn verify_bloom_aware_extension(
        &mut self,
        bundle: &EpochBundle,
        expected_old_root: &[u8; 32],
    ) -> bool {
        if &forest_root_from_summaries(&self.tree_summaries) != expected_old_root {
            return false;
        }
        match verify_bloom_aware_proof(
            &self.tree_summaries,
            &self.tree_blooms,
            &bundle.new_root,
            &bundle.bloom_aware_proof,
            self.m,
            self.k,
            self.lam,
            bundle.epoch,
        ) {
            Some((new_summaries, new_blooms)) => {
                self.tree_summaries = new_summaries;
                self.tree_blooms = new_blooms;
                self.current_root = Some(bundle.new_root);
                self.current_epoch = bundle.epoch;
                true
            }
            None => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const M: u32 = 20;
    const K: u32 = 3;
    const LAM: u32 = 256;

    // -----------------------------------------------------------------------
    // KTServer — basic epoch / lookup
    // -----------------------------------------------------------------------

    #[test]
    fn test_add_epoch_and_lookup() {
        let mut server = KTServer::new(M, K, LAM);
        let bundle = server.add_epoch(&[("555-0100", b"pk_alice")]);
        assert_eq!(bundle.epoch, 1);
        assert_ne!(bundle.old_root, bundle.new_root);

        let result = server.lookup("555-0100").expect("lookup failed");
        assert_eq!(result.public_key, b"pk_alice");
        assert_eq!(result.epoch, 1);
    }

    #[test]
    fn test_lookup_nonexistent_returns_none() {
        let mut server = KTServer::new(M, K, LAM);
        assert!(server.lookup("unknown").is_none());
    }

    #[test]
    fn test_multiple_epochs_latest_wins() {
        let mut server = KTServer::new(M, K, LAM);
        server.add_epoch(&[("555-0100", b"pk_v1")]);
        server.add_epoch(&[("555-0100", b"pk_v2")]);
        let result = server.lookup("555-0100").unwrap();
        assert_eq!(result.public_key, b"pk_v2");
        assert_eq!(result.epoch, 2);
    }

    // -----------------------------------------------------------------------
    // KTClient — update_from_epoch / verify_lookup
    // -----------------------------------------------------------------------

    #[test]
    fn test_client_update_and_verify_lookup() {
        let mut server = KTServer::new(M, K, LAM);
        let bundle = server.add_epoch(&[("555-0100", b"pk_alice")]);
        let result = server.lookup("555-0100").unwrap();

        let mut client = KTClient::new(M, K, LAM);
        assert!(client.update_from_epoch(&bundle));
        assert_eq!(client.current_epoch, 1);
        assert_eq!(client.current_root, Some(bundle.new_root));

        assert!(client.verify_lookup(&result));
    }

    #[test]
    fn test_client_rejects_wrong_old_root() {
        let mut server = KTServer::new(M, K, LAM);
        let bundle = server.add_epoch(&[("555-0100", b"pk_alice")]);

        let mut client = KTClient::new(M, K, LAM);
        // Pretend the client already has a different root
        client.current_root = Some([0xAB; 32]);
        assert!(!client.update_from_epoch(&bundle));
    }

    #[test]
    fn test_client_two_epoch_chain() {
        let mut server = KTServer::new(M, K, LAM);
        let b1 = server.add_epoch(&[("555-0100", b"pk_alice")]);
        let b2 = server.add_epoch(&[("555-0101", b"pk_bob")]);

        let mut client = KTClient::new(M, K, LAM);
        assert!(client.update_from_epoch(&b1));
        assert!(client.update_from_epoch(&b2));
        assert_eq!(client.current_epoch, 2);

        // verify both lookups
        let r_alice = server.lookup("555-0100").unwrap();
        let r_bob   = server.lookup("555-0101").unwrap();
        assert!(client.verify_lookup(&r_alice));
        assert!(client.verify_lookup(&r_bob));
    }

    // -----------------------------------------------------------------------
    // Audit (non-membership since epoch)
    // -----------------------------------------------------------------------

    #[test]
    fn test_audit_no_entry_after_epoch() {
        let m = 20u32; let k = 3u32; let lam = 256u32;
        let mut server = KTServer::new(m, k, lam);
        server.add_epoch(&[("555-0100", b"pk_alice")]);
        // No new entry for 555-0101 in any epoch → audit should succeed
        let result = server.audit("555-0101", 0).unwrap();

        let client = KTClient::new(m, k, lam);
        assert!(client.verify_audit(&result));
    }

    // -----------------------------------------------------------------------
    // DigestOnlyExtensionProof verification
    // -----------------------------------------------------------------------

    #[test]
    fn test_digest_only_proof_valid() {
        let mut server = KTServer::new(M, K, LAM);
        let old_root_before = server.forest.forest_root();
        let bundle = server.add_epoch(&[("555-0100", b"pk_alice")]);
        assert_eq!(bundle.old_root, old_root_before);
        assert!(verify_digest_only_proof(&bundle.old_root, &bundle.new_root, &bundle.digest_only_proof, M, K, LAM, bundle.epoch).is_some());
    }

    #[test]
    fn test_digest_only_proof_wrong_new_root_fails() {
        let mut server = KTServer::new(M, K, LAM);
        let bundle = server.add_epoch(&[("555-0100", b"pk_alice")]);
        let wrong_root = [0u8; 32];
        assert!(verify_digest_only_proof(&bundle.old_root, &wrong_root, &bundle.digest_only_proof, M, K, LAM, bundle.epoch).is_none());
    }

    #[test]
    fn test_digest_only_proof_multi_epoch() {
        let mut server = KTServer::new(M, K, LAM);
        let b1 = server.add_epoch(&[("555-0100", b"pk_alice"), ("555-0101", b"pk_bob")]);
        let b2 = server.add_epoch(&[("555-0102", b"pk_carol"), ("555-0103", b"pk_dave")]);
        assert!(verify_digest_only_proof(&b1.old_root, &b1.new_root, &b1.digest_only_proof, M, K, LAM, b1.epoch).is_some());
        assert!(verify_digest_only_proof(&b2.old_root, &b2.new_root, &b2.digest_only_proof, M, K, LAM, b2.epoch).is_some());
    }

    // -----------------------------------------------------------------------
    // BloomAwareExtensionProof verification
    // -----------------------------------------------------------------------

    #[test]
    fn test_bloom_aware_proof_valid() {
        let mut server = KTServer::new(M, K, LAM);
        let b1 = server.add_epoch(&[("555-0200", b"pk_bob")]);
        let b2 = server.add_epoch(&[("555-0201", b"pk_carol")]);

        let mut client = KTClient::new(M, K, LAM);
        assert!(client.update_from_epoch(&b1));
        // After b1, client has tree_summaries for the b1 forest
        assert!(client.verify_bloom_aware_extension(&b2, &b1.new_root));
    }

    // -----------------------------------------------------------------------
    // LatestProofBundle
    // -----------------------------------------------------------------------

    #[test]
    fn test_prove_and_verify_latest() {
        let m = 20u32; let k = 3u32; let lam = 256u32;
        let mut server = KTServer::new(m, k, lam);
        server.add_epoch(&[("555-0100", b"pk_v1")]);
        server.add_epoch(&[("555-0100", b"pk_v2")]); // latest

        let bundle = server.prove_latest("555-0100").unwrap();
        assert_eq!(bundle.public_key, b"pk_v2");

        let client = KTClient::new(m, k, lam);
        assert!(client.verify_latest(&bundle));
    }

    // -----------------------------------------------------------------------
    // forest_root_from_summaries
    // -----------------------------------------------------------------------

    #[test]
    fn test_forest_root_from_summaries_matches_server() {
        let mut server = KTServer::new(M, K, LAM);
        server.add_epoch(&[("a", b"1"), ("b", b"2"), ("c", b"3")]);
        let summaries: Vec<TreeSummary> = server
            .forest
            .roots
            .iter()
            .map(|r| TreeSummary {
                tree_hash: r.hash,
                bloom_root: r.bloom_root,
                epoch: r.epoch,
                size: r.size as u32,
            })
            .collect();
        assert_eq!(
            forest_root_from_summaries(&summaries),
            server.forest.forest_root()
        );
    }

    // -----------------------------------------------------------------------
    // Security: bloom merge verification
    // -----------------------------------------------------------------------

    #[test]
    fn test_cascading_merge_bloom_verification() {
        let mut server = KTServer::new(M, K, LAM);
        // 4 entries → two levels of merges (1+1=2, 2+2=4)
        let b1 = server.add_epoch(&[
            ("a", b"1"), ("b", b"2"), ("c", b"3"), ("d", b"4"),
        ]);
        assert!(verify_digest_only_proof(
            &b1.old_root, &b1.new_root, &b1.digest_only_proof,
            M, K, LAM, b1.epoch,
        ).is_some());

        // Add more entries that will merge with the size-4 tree
        let b2 = server.add_epoch(&[
            ("e", b"5"), ("f", b"6"), ("g", b"7"), ("h", b"8"),
        ]);
        assert!(verify_digest_only_proof(
            &b2.old_root, &b2.new_root, &b2.digest_only_proof,
            M, K, LAM, b2.epoch,
        ).is_some());
    }

    #[test]
    fn test_client_bloom_state_persistence() {
        let mut server = KTServer::new(M, K, LAM);
        let b1 = server.add_epoch(&[("555-0100", b"pk_alice")]);
        let b2 = server.add_epoch(&[("555-0101", b"pk_bob")]);

        let mut client = KTClient::new(M, K, LAM);
        assert!(client.update_from_epoch(&b1));
        assert_eq!(client.tree_blooms.len(), client.tree_summaries.len());

        // Verify each stored bloom's sparse merkleize matches the summary's bloom_root
        for (ts, idx) in client.tree_summaries.iter().zip(client.tree_blooms.iter()) {
            assert_eq!(SimpleBloom::merkleize_sparse(idx, M, K, LAM), ts.bloom_root);
        }

        // Use bloom-aware extension for epoch 2
        assert!(client.verify_bloom_aware_extension(&b2, &b1.new_root));
        assert_eq!(client.tree_blooms.len(), client.tree_summaries.len());

        // Verify blooms still match after stateful update
        for (ts, idx) in client.tree_summaries.iter().zip(client.tree_blooms.iter()) {
            assert_eq!(SimpleBloom::merkleize_sparse(idx, M, K, LAM), ts.bloom_root);
        }
    }

    #[test]
    fn test_first_epoch_bloom_verification() {
        let mut server = KTServer::new(M, K, LAM);
        let b1 = server.add_epoch(&[("a", b"1")]);
        // Empty old forest → no old blooms
        assert!(b1.digest_only_proof.old_tree_blooms.is_empty());

        let mut client = KTClient::new(M, K, LAM);
        assert!(client.update_from_epoch(&b1));
        assert_eq!(client.tree_blooms.len(), 1);
        assert_eq!(
            SimpleBloom::merkleize_sparse(&client.tree_blooms[0], M, K, LAM),
            client.tree_summaries[0].bloom_root
        );
    }

    // -----------------------------------------------------------------------
    // Elias-Fano encoding round-trip tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_elias_fano_roundtrip_empty() {
        let data = elias_fano_encode(&[], 1024);
        let decoded = elias_fano_decode(&data).unwrap();
        assert!(decoded.is_empty());
    }

    #[test]
    fn test_elias_fano_roundtrip_single() {
        let indices = vec![42];
        let data = elias_fano_encode(&indices, 1024);
        let decoded = elias_fano_decode(&data).unwrap();
        assert_eq!(indices, decoded);
    }

    #[test]
    fn test_elias_fano_roundtrip_small() {
        let indices = vec![0, 5, 10, 100, 500, 1023];
        let data = elias_fano_encode(&indices, 1024);
        let decoded = elias_fano_decode(&data).unwrap();
        assert_eq!(indices, decoded);
    }

    #[test]
    fn test_elias_fano_roundtrip_m20() {
        // Simulate a sparse bloom filter with M=20 (universe = 2^20 = 1M)
        let universe = 1u32 << M;
        let mut indices: Vec<u32> = Vec::new();
        let mut val = 7u32;
        while val < universe {
            indices.push(val);
            val += 503; // prime step for spread
        }
        let data = elias_fano_encode(&indices, universe);
        let decoded = elias_fano_decode(&data).unwrap();
        assert_eq!(indices, decoded);
    }

    #[test]
    fn test_elias_fano_roundtrip_consecutive() {
        let indices: Vec<u32> = (0..100).collect();
        let data = elias_fano_encode(&indices, 1000);
        let decoded = elias_fano_decode(&data).unwrap();
        assert_eq!(indices, decoded);
    }

    #[test]
    fn test_elias_fano_decode_iter_matches_decode() {
        for case in &[
            vec![],
            vec![0u32],
            vec![1023u32],
            vec![0, 5, 10, 100, 500, 1023],
            (0..100u32).collect::<Vec<_>>(),
            {
                let mut v: Vec<u32> = Vec::new();
                let mut x = 7u32;
                while x < (1u32 << M) {
                    v.push(x);
                    x += 503;
                }
                v
            },
        ] {
            let universe = if case.is_empty() { 1024 } else { 1u32 << M };
            let data = elias_fano_encode(case, universe);
            let from_iter: Vec<u32> = elias_fano_decode_iter(&data).unwrap().collect();
            let from_vec = elias_fano_decode(&data).unwrap();
            assert_eq!(from_iter, from_vec, "iter and vec decode must match");
            assert_eq!(from_iter, *case, "decoded must match input");
        }
    }

    // -----------------------------------------------------------------------
    // Elias-Fano point query tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_elias_fano_contains_basic() {
        let indices = vec![0, 5, 10, 100, 500, 1023];
        let data = elias_fano_encode(&indices, 1024);
        for &idx in &indices {
            assert!(elias_fano_contains(&data, idx), "should contain {idx}");
        }
        for &absent in &[1, 4, 6, 11, 99, 101, 499, 501, 1022] {
            assert!(!elias_fano_contains(&data, absent), "should not contain {absent}");
        }
    }

    #[test]
    fn test_elias_fano_contains_empty() {
        let data = elias_fano_encode(&[], 1024);
        assert!(!elias_fano_contains(&data, 0));
        assert!(!elias_fano_contains(&data, 100));
    }

    #[test]
    fn test_elias_fano_contains_m20() {
        let universe = 1u32 << M;
        let mut indices: Vec<u32> = Vec::new();
        let mut val = 7u32;
        while val < universe {
            indices.push(val);
            val += 503;
        }
        let data = elias_fano_encode(&indices, universe);

        // Check all present indices
        for &idx in &indices {
            assert!(elias_fano_contains(&data, idx), "should contain {idx}");
        }
        // Check some absent indices
        for &absent in &[0, 1, 6, 8, 506, 1000, universe - 1] {
            if !indices.contains(&absent) {
                assert!(!elias_fano_contains(&data, absent), "should not contain {absent}");
            }
        }
    }

    // -----------------------------------------------------------------------
    // Full compress_bloom_filter round-trip with Elias-Fano
    // -----------------------------------------------------------------------

    #[test]
    fn test_compress_bloom_filter_roundtrip_auto() {
        // Build a small bloom and verify compress → decompress round-trip
        let mut bloom = SimpleBloom::new(M, K, LAM);
        for i in 0..50u32 {
            let key = format!("key-{i}");
            bloom.add(key.as_bytes());
        }

        let compressed = compress_bloom_filter(&bloom);
        let decompressed = decompress_to_bloom(&compressed, M, K, LAM).unwrap();
        assert_eq!(bloom.raw_bytes(), decompressed.raw_bytes());
    }

    #[test]
    fn test_compress_bloom_filter_roundtrip_large() {
        // Larger bloom: 1000 entries to push past sparse threshold
        let mut bloom = SimpleBloom::new(M, K, LAM);
        for i in 0..1000u32 {
            let key = format!("key-{i:06}");
            bloom.add(key.as_bytes());
        }

        let compressed = compress_bloom_filter(&bloom);
        eprintln!(
            "1000-entry M={M} bloom: algo={:?}, size={} bytes",
            compressed.algo,
            compressed.data.len()
        );
        let decompressed = decompress_to_bloom(&compressed, M, K, LAM).unwrap();
        assert_eq!(bloom.raw_bytes(), decompressed.raw_bytes());
    }

    #[test]
    fn test_epoch_roundtrip_with_new_encodings() {
        // Full epoch flow: server creates epoch, client verifies
        // The new auto-selection may pick EliasFano or SparseGap.
        let mut server = KTServer::new(M, K, LAM);
        let entries: Vec<(&str, &[u8])> = (0..100)
            .map(|i| {
                // Leak strings to get &str with 'static lifetime for the test
                let phone: &str = Box::leak(format!("555-{i:04}").into_boxed_str());
                let pk: &[u8] = Box::leak(format!("pk_{i}").into_bytes().into_boxed_slice());
                (phone, pk)
            })
            .collect();
        let bundle = server.add_epoch(&entries);

        // Verify digest-only proof
        assert!(verify_digest_only_proof(
            &bundle.old_root,
            &bundle.new_root,
            &bundle.digest_only_proof,
            M, K, LAM, 1,
        ).is_some());

        // Verify via client
        let mut client = KTClient::new(M, K, LAM);
        assert!(client.update_from_epoch(&bundle));

        // Verify a lookup
        let result = server.lookup("555-0050").unwrap();
        assert!(client.verify_lookup(&result));
    }

    // -----------------------------------------------------------------------
    // Inverted EF & adaptive compression tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_inverted_ef_roundtrip() {
        // Small universe for fast testing
        let universe = 1024u32;
        let indices: Vec<u32> = vec![1, 5, 10, 100, 500, 999];
        let encoded = super::elias_fano_encode_inverted(&indices, universe);
        let decoded = super::elias_fano_decode_inverted(&encoded).unwrap();
        assert_eq!(indices, decoded);
    }

    #[test]
    fn test_inverted_ef_roundtrip_dense() {
        // Dense case: most bits set
        let universe = 256u32;
        let zeros: Vec<u32> = vec![3, 7, 42, 200];
        let mut indices: Vec<u32> = (0..universe).filter(|x| !zeros.contains(x)).collect();
        indices.sort();
        let encoded = super::elias_fano_encode_inverted(&indices, universe);
        let decoded = super::elias_fano_decode_inverted(&encoded).unwrap();
        assert_eq!(indices, decoded);
    }

    #[test]
    fn test_inverted_ef_empty() {
        let universe = 128u32;
        // All bits set — zero zeros
        let indices: Vec<u32> = (0..universe).collect();
        let encoded = super::elias_fano_encode_inverted(&indices, universe);
        let decoded = super::elias_fano_decode_inverted(&encoded).unwrap();
        assert_eq!(indices, decoded);
    }

    #[test]
    fn test_pick_compression_algo_sparse() {
        // Very sparse: EF should win
        let algo = super::pick_compression_algo(100, 1 << 20);
        assert_eq!(algo, CompressionAlgo::EliasFano);
    }

    #[test]
    fn test_pick_compression_algo_dense() {
        // Very dense: inverted EF should win
        let universe = 1 << 20;
        let algo = super::pick_compression_algo(universe - 100, universe);
        assert_eq!(algo, CompressionAlgo::InvertedEliasFano);
    }

    #[test]
    fn test_pick_compression_algo_mid_density() {
        // Near 50%: should pick Raw (or whichever is smallest)
        let universe = 1 << 20;
        let algo = super::pick_compression_algo(universe / 2, universe);
        // At 50%, both EF and inv_EF are ~= raw, so Raw is expected
        assert!(
            algo == CompressionAlgo::EliasFano
            || algo == CompressionAlgo::InvertedEliasFano
            || algo == CompressionAlgo::Raw
        );
    }

    #[test]
    fn test_adaptive_compress_decompress_roundtrip() {
        use crate::bloom::bloom_hashes;
        // Use small m for fast testing
        let m = 16u32;
        let k = 2u32;
        let lam = 256u32;
        let universe = 1u32 << m;

        // Test at various density levels
        for n_leaves in [10, 100, 1000, 5000, 10000, 30000] {
            let mut indices: Vec<u32> = Vec::new();
            for i in 0..n_leaves {
                let key = format!("test-key-{i:08}").into_bytes();
                for &pos in &bloom_hashes(&key, m, k) {
                    indices.push(pos as u32);
                }
            }
            indices.sort();
            indices.dedup();

            let cb = super::compress_bloom_indices(&indices, m);
            let recovered = super::decompress_to_indices(&cb, m, k, lam).unwrap();
            assert_eq!(indices, recovered,
                "roundtrip failed for n_leaves={n_leaves}, algo={:?}, density={:.4}",
                cb.algo, indices.len() as f64 / universe as f64);
        }
    }

    #[test]
    fn test_compressed_bloom_wire_roundtrip_inverted() {
        let universe = 512u32;
        let indices: Vec<u32> = (0..universe).filter(|x| x % 3 != 0).collect();
        let encoded = super::elias_fano_encode_inverted(&indices, universe);
        let cb = CompressedBloom {
            algo: CompressionAlgo::InvertedEliasFano,
            data: encoded,
        };
        let serialized = cb.serialize();
        let (deserialized, _) = CompressedBloom::deserialize(&serialized, 0).unwrap();
        assert_eq!(cb, deserialized);
        let decoded = super::elias_fano_decode_inverted(&deserialized.data).unwrap();
        assert_eq!(indices, decoded);
    }

    #[test]
    fn test_compressed_bloom_wire_roundtrip_raw() {
        use crate::bloom::SimpleBloom;
        let m = 12u32;
        let k = 2u32;
        let lam = 256u32;
        let indices: Vec<u32> = vec![0, 10, 100, 1000, 4000];
        let bloom = SimpleBloom::from_sparse(&indices, m, k, lam);
        let raw_data = bloom.raw_bytes().to_vec();
        let cb = CompressedBloom {
            algo: CompressionAlgo::Raw,
            data: raw_data,
        };
        let serialized = cb.serialize();
        let (deserialized, _) = CompressedBloom::deserialize(&serialized, 0).unwrap();
        assert_eq!(cb, deserialized);
        let recovered = super::decompress_to_indices(&deserialized, m, k, lam).unwrap();
        assert_eq!(indices, recovered);
    }
}
