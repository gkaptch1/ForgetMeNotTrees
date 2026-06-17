//! Proof data structures and wire-format serialization.
//!
//! Wire format is big-endian throughout.
//!
//! # Types
//! - [`MembershipLevel`]     — one level of a membership path
//! - [`MembershipProof`]     — full membership proof
//! - [`NonMembershipProof`]  — full non-membership proof (recursive DFS-script)
//! - [`ExtensionProof`]      — bulk merge / extension proof with compressed Bloom bytes
//! - [`LatestProof`]         — full latest-entry proof (membership + nonmembership-since)
//!
//! # Standalone verifiers
//! - [`verify_membership`]
//! - [`verify_nonmembership`]

use crate::{h, h3, h4, INNER_HASH_PREFIX, LEAF_PREFIX, NODE_PREFIX};
use crate::bloom::{
    bloom_hashes, derive_bloom_bit_zero, verify_bloom_multi_proof, BloomChunkProof,
    BloomMultiProof, SimpleBloom,
};

/// Reconstruct a leaf's Bloom Merkle root from just its key, without allocating
/// a dense `2^m / 8` byte array.  Mirrors the prover-side construction in
/// `FMNNode::leaf`.
pub fn leaf_bloom_root(key: &[u8], m: u32, k: u32, lam: u32) -> [u8; 32] {
    let positions = bloom_hashes(key, m, k);
    let mut indices: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
    indices.sort();
    indices.dedup();
    SimpleBloom::merkleize_sparse(&indices, m, k, lam)
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ProofError {
    #[error("deserialization error: {0}")]
    Deserialize(String),
}

fn too_short(msg: &str) -> ProofError {
    ProofError::Deserialize(msg.to_string())
}

/// Decompose a forest's total leaf count into the sequence of perfect-
/// pow-2 tree sizes that an MMR forest holds (`FMNForest::roots`).
///
/// Each set bit `i` of `total_leaves` contributes a tree of size `2^i`.
/// Returned in **strictly decreasing** order, matching the in-memory
/// `roots` ordering produced by `FMNForest::carry`.
///
/// Examples: `11 → [8, 2, 1]`, `8 → [8]`, `0 → []`, `1 → [1]`.
pub fn tree_sizes_from_total(total_leaves: u64) -> Vec<u64> {
    let mut sizes = Vec::with_capacity(total_leaves.count_ones() as usize);
    let mut remaining = total_leaves;
    while remaining != 0 {
        // Highest set bit.
        let i = 63 - remaining.leading_zeros();
        let size = 1u64 << i;
        sizes.push(size);
        remaining &= !size;
    }
    sizes
}

// ---------------------------------------------------------------------------
// DFS-script primitives
// ---------------------------------------------------------------------------
//
// `NonMembershipProof` is encoded as a recursive traversal-script: a stream
// of one-byte tags, each followed by a tag-specific body.  The verifier
// parses it via recursive descent — the call stack *is* the path from
// the current subtree up to the tree root.  No `PathStep`, no
// `i_am_left`, no `sibling_hash`: traversal order (left, then right)
// is fixed, and the verifier has both children's hashes in scope by
// the time it computes a parent's hash.
//
// Tag bodies (all big-endian; recursive — `verify_subtree(...)` after
// a `DESCEND` tag parses two more `verify_subtree(...)`s from the same
// stream):
//
//   DESCEND     : bloom_root(32) + epoch(8) + verify_subtree(left) + verify_subtree(right)
//   EPOCH       : inner_hash(32) + bloom_root(32) + epoch(8)
//   BLOOM       : inner_hash(32) + epoch(8) + zero_proof
//   LEAF_REVEAL : epoch(8) + len-prefixed leaf_key + len-prefixed leaf_value
//
// `DESCEND` carries `(bloom_root, epoch)` because the parent's
// `node_hash = h4(NODE, h3(INNER, left, right), bloom_root, epoch)`
// depends on quantities the verifier can't derive from children
// alone:
//   - `bloom_root` is a fresh Patricia-merkleization over
//     `combine_or_sparse(left.bloom_indices, right.bloom_indices)`,
//     not `h(left.bloom_root, right.bloom_root)`.
//   - `epoch` is set to the forest's current epoch at carry time,
//     not `max(left.epoch, right.epoch)`.

pub const TAG_DESCEND:     u8 = 0;
pub const TAG_EPOCH:       u8 = 1;
pub const TAG_BLOOM:       u8 = 2;
pub const TAG_LEAF_REVEAL: u8 = 3;

/// Reader over a DFS-script byte stream.
///
/// Wraps a borrowed buffer and an offset; provides typed reads that
/// advance the offset and bubble up `ProofError::Deserialize` on
/// truncation.  Exposes the underlying `(data, offset)` so existing
/// `BloomChunkProof::deserialize`-style helpers can be reused without
/// modification.
pub struct ScriptCursor<'a> {
    data: &'a [u8],
    off: usize,
}

impl<'a> ScriptCursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, off: 0 }
    }

    pub fn offset(&self) -> usize { self.off }

    pub fn is_at_end(&self) -> bool { self.off == self.data.len() }

    pub fn read_byte(&mut self) -> Result<u8, ProofError> {
        if self.data.len() < self.off + 1 {
            return Err(too_short("script byte truncated"));
        }
        let b = self.data[self.off];
        self.off += 1;
        Ok(b)
    }

    pub fn read_u64(&mut self) -> Result<u64, ProofError> {
        if self.data.len() < self.off + 8 {
            return Err(too_short("script u64 truncated"));
        }
        let v = u64::from_be_bytes(self.data[self.off..self.off + 8].try_into().unwrap());
        self.off += 8;
        Ok(v)
    }

    pub fn read_32(&mut self) -> Result<[u8; 32], ProofError> {
        if self.data.len() < self.off + 32 {
            return Err(too_short("script [u8; 32] truncated"));
        }
        let v: [u8; 32] = self.data[self.off..self.off + 32].try_into().unwrap();
        self.off += 32;
        Ok(v)
    }

    pub fn read_len_prefixed_u16(&mut self) -> Result<Vec<u8>, ProofError> {
        read_len_prefixed_u16(self.data, &mut self.off)
    }

    /// Read a `BloomChunkProof` via its existing `(data, offset)` deserializer.
    pub fn read_bloom_chunk_proof(&mut self) -> Result<BloomChunkProof, ProofError> {
        let (zp, next) = BloomChunkProof::deserialize(self.data, self.off)
            .map_err(|e| ProofError::Deserialize(e.to_string()))?;
        self.off = next;
        Ok(zp)
    }
}

/// Append-only writer over a DFS-script byte stream.
///
/// Each `emit_*` method appends one fully-formed token (tag + body).
/// Recursive emission (DESCEND followed by two child sub-scripts) is
/// the caller's responsibility — it just calls `emit_descend` and then
/// invokes the recursive prover for each child.
pub struct ScriptWriter {
    buf: Vec<u8>,
}

impl ScriptWriter {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self { buf: Vec::with_capacity(cap) }
    }

    pub fn into_bytes(self) -> Vec<u8> { self.buf }

    pub fn emit_descend(&mut self, bloom_root: &[u8; 32], epoch: u64) {
        self.buf.push(TAG_DESCEND);
        self.buf.extend_from_slice(bloom_root);
        self.buf.extend_from_slice(&epoch.to_be_bytes());
    }

    pub fn emit_epoch(
        &mut self,
        inner_hash: &[u8; 32],
        bloom_root: &[u8; 32],
        epoch: u64,
    ) {
        self.buf.push(TAG_EPOCH);
        self.buf.extend_from_slice(inner_hash);
        self.buf.extend_from_slice(bloom_root);
        self.buf.extend_from_slice(&epoch.to_be_bytes());
    }

    pub fn emit_bloom(
        &mut self,
        inner_hash: &[u8; 32],
        epoch: u64,
        zero_proof: &BloomChunkProof,
    ) {
        self.buf.push(TAG_BLOOM);
        self.buf.extend_from_slice(inner_hash);
        self.buf.extend_from_slice(&epoch.to_be_bytes());
        self.buf.extend_from_slice(&zero_proof.serialize());
    }

    pub fn emit_leaf_reveal(&mut self, epoch: u64, leaf_key: &[u8], leaf_value: &[u8]) {
        self.buf.push(TAG_LEAF_REVEAL);
        self.buf.extend_from_slice(&epoch.to_be_bytes());
        self.buf.extend_from_slice(&(leaf_key.len() as u16).to_be_bytes());
        self.buf.extend_from_slice(leaf_key);
        self.buf.extend_from_slice(&(leaf_value.len() as u16).to_be_bytes());
        self.buf.extend_from_slice(leaf_value);
    }
}

// ---------------------------------------------------------------------------
// MembershipLevel
// ---------------------------------------------------------------------------

/// One level of a membership proof path (leaf→root direction).
///
/// Wire format (all big-endian):
/// ```text
/// sibling_hash  : [u8; 32]
/// i_am_left     : u8
/// bloom_root    : [u8; 32]
/// bloom_proofs  : BloomMultiProof  (variable length)
/// parent_epoch  : u64             (8 bytes BE)
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MembershipLevel {
    pub sibling_hash: [u8; 32],
    pub i_am_left: bool,
    pub bloom_root: [u8; 32],
    pub bloom_proofs: BloomMultiProof,
    pub parent_epoch: u64,
}

impl MembershipLevel {
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&self.sibling_hash);
        buf.push(u8::from(self.i_am_left));
        buf.extend_from_slice(&self.bloom_root);
        buf.extend_from_slice(&self.bloom_proofs.serialize());
        buf.extend_from_slice(&self.parent_epoch.to_be_bytes());
        buf
    }

    pub fn deserialize(data: &[u8], offset: usize) -> Result<(Self, usize), ProofError> {
        if data.len() < offset + 65 {
            return Err(too_short("MembershipLevel header too short"));
        }
        let sibling_hash: [u8; 32] = data[offset..offset + 32].try_into().unwrap();
        let i_am_left = data[offset + 32] != 0;
        let bloom_root: [u8; 32] = data[offset + 33..offset + 65].try_into().unwrap();
        let off = offset + 65;
        let (bloom_proofs, off) = BloomMultiProof::deserialize(data, off)
            .map_err(|e| ProofError::Deserialize(e.to_string()))?;
        if data.len() < off + 8 {
            return Err(too_short("MembershipLevel parent_epoch truncated"));
        }
        let parent_epoch = u64::from_be_bytes(data[off..off + 8].try_into().unwrap());
        Ok((
            MembershipLevel { sibling_hash, i_am_left, bloom_root, bloom_proofs, parent_epoch },
            off + 8,
        ))
    }
}

// ---------------------------------------------------------------------------
// MembershipProof
// ---------------------------------------------------------------------------

/// Proof that `(key, value)` is committed in a tree at `tree_index`.
///
/// Wire format (all big-endian):
/// ```text
/// key_len     : u16
/// key         : [u8; key_len]
/// val_len     : u16
/// val         : [u8; val_len]
/// tree_index  : u16
/// leaf_epoch  : u64
/// path_len    : u16
/// path        : MembershipLevel × path_len
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MembershipProof {
    pub key: Vec<u8>,
    pub value: Vec<u8>,
    pub tree_index: u16,
    pub leaf_epoch: u64,
    pub path: Vec<MembershipLevel>,
}

impl MembershipProof {
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(self.key.len() as u16).to_be_bytes());
        buf.extend_from_slice(&self.key);
        buf.extend_from_slice(&(self.value.len() as u16).to_be_bytes());
        buf.extend_from_slice(&self.value);
        buf.extend_from_slice(&self.tree_index.to_be_bytes());
        buf.extend_from_slice(&self.leaf_epoch.to_be_bytes());
        buf.extend_from_slice(&(self.path.len() as u16).to_be_bytes());
        for level in &self.path {
            buf.extend_from_slice(&level.serialize());
        }
        buf
    }

    pub fn deserialize(data: &[u8], offset: usize) -> Result<(Self, usize), ProofError> {
        let mut off = offset;
        let key = read_len_prefixed_u16(data, &mut off)?;
        let value = read_len_prefixed_u16(data, &mut off)?;
        if data.len() < off + 12 {
            return Err(too_short("MembershipProof header truncated"));
        }
        let tree_index = u16::from_be_bytes(data[off..off + 2].try_into().unwrap()); off += 2;
        let leaf_epoch = u64::from_be_bytes(data[off..off + 8].try_into().unwrap()); off += 8;
        let path_len = u16::from_be_bytes(data[off..off + 2].try_into().unwrap()) as usize; off += 2;
        let mut path = Vec::with_capacity(path_len);
        for _ in 0..path_len {
            let (level, next) = MembershipLevel::deserialize(data, off)?;
            path.push(level);
            off = next;
        }
        Ok((MembershipProof { key, value, tree_index, leaf_epoch, path }, off))
    }
}

// ---------------------------------------------------------------------------
// NonMembershipProof
// ---------------------------------------------------------------------------

/// Proof that `key` is absent from a forest (or a tree).
///
/// The proof body is a recursive DFS-traversal script — see the
/// "DFS-script primitives" section above for the tag layout.  The
/// verifier replays the traversal via [`verify_nonmembership_inner`];
/// no per-cover `path_to_root` rides on the wire.
///
/// Wire format (all big-endian):
/// ```text
/// key_len     : u16
/// key         : [u8; key_len]
/// script_len  : u32
/// script      : [u8; script_len]
/// ```
///
/// `script` is the concatenation of one `verify_subtree(root)` worth
/// of bytes per MMR tree, in MMR order (matching `FMNForest::roots`,
/// derived by the verifier from `total_leaves`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonMembershipProof {
    pub key: Vec<u8>,
    pub script: Vec<u8>,
}

impl NonMembershipProof {
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(2 + self.key.len() + 4 + self.script.len());
        buf.extend_from_slice(&(self.key.len() as u16).to_be_bytes());
        buf.extend_from_slice(&self.key);
        buf.extend_from_slice(&(self.script.len() as u32).to_be_bytes());
        buf.extend_from_slice(&self.script);
        buf
    }

    pub fn deserialize(data: &[u8], offset: usize) -> Result<(Self, usize), ProofError> {
        let mut off = offset;
        let key = read_len_prefixed_u16(data, &mut off)?;
        if data.len() < off + 4 {
            return Err(too_short("NonMembershipProof script_len truncated"));
        }
        let script_len = u32::from_be_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if data.len() < off + script_len {
            return Err(too_short("NonMembershipProof script bytes truncated"));
        }
        let script = data[off..off + script_len].to_vec();
        off += script_len;
        Ok((NonMembershipProof { key, script }, off))
    }
}

// ---------------------------------------------------------------------------
// ExtensionProof — with compression algorithm enum
// ---------------------------------------------------------------------------

/// Compression algorithm used in [`ExtensionProof`].
///
/// Wire byte codes match Python's `_ALGO_CODES` dictionary:
/// `bz2=0, zlib=1, lzma=2, zstd=3, snappy=4`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CompressionAlgo {
    Bz2    = 0,
    Zlib   = 1,
    Lzma   = 2,
    Zstd   = 3,
    Snappy = 4,
    Sparse = 5,
    EliasFano = 6,
    InvertedEliasFano = 7,
    Raw = 8,
}

impl CompressionAlgo {
    fn from_code(code: u8) -> Self {
        match code {
            0 => Self::Bz2,
            1 => Self::Zlib,
            2 => Self::Lzma,
            3 => Self::Zstd,
            4 => Self::Snappy,
            5 => Self::Sparse,
            6 => Self::EliasFano,
            7 => Self::InvertedEliasFano,
            8 => Self::Raw,
            _ => Self::Bz2, // default, matches Python
        }
    }
}

/// A compressed Bloom filter with its compression algorithm.
///
/// Wire format (all big-endian):
/// ```text
/// algo_code : u8
/// comp_len  : u32
/// data      : [u8; comp_len]
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedBloom {
    pub algo: CompressionAlgo,
    pub data: Vec<u8>,
}

impl CompressedBloom {
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(1 + 4 + self.data.len());
        buf.push(self.algo as u8);
        buf.extend_from_slice(&(self.data.len() as u32).to_be_bytes());
        buf.extend_from_slice(&self.data);
        buf
    }

    pub fn deserialize(data: &[u8], offset: usize) -> Result<(Self, usize), ProofError> {
        if data.len() < offset + 5 {
            return Err(too_short("CompressedBloom header too short"));
        }
        let algo_code = data[offset];
        let comp_len = u32::from_be_bytes(data[offset + 1..offset + 5].try_into().unwrap()) as usize;
        let off = offset + 5;
        if data.len() < off + comp_len {
            return Err(too_short("CompressedBloom data truncated"));
        }
        Ok((
            CompressedBloom {
                algo: CompressionAlgo::from_code(algo_code),
                data: data[off..off + comp_len].to_vec(),
            },
            off + comp_len,
        ))
    }
}

/// Proof that a new subtree can be bulk-merged into an existing tree.
///
/// Wire format (all big-endian):
/// ```text
/// new_subtree_root_hash  : [u8; 32]
/// new_subtree_bloom_root : [u8; 32]
/// raw_len                : u32
/// new_bloom_raw          : [u8; raw_len]
/// algo_code              : u8
/// comp_len               : u32
/// new_bloom_compressed   : [u8; comp_len]
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtensionProof {
    pub new_subtree_root_hash: [u8; 32],
    pub new_subtree_bloom_root: [u8; 32],
    pub new_bloom_raw: Vec<u8>,
    pub compression_algo: CompressionAlgo,
    pub new_bloom_compressed: Vec<u8>,
}

impl ExtensionProof {
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&self.new_subtree_root_hash);
        buf.extend_from_slice(&self.new_subtree_bloom_root);
        buf.extend_from_slice(&(self.new_bloom_raw.len() as u32).to_be_bytes());
        buf.extend_from_slice(&self.new_bloom_raw);
        buf.push(self.compression_algo as u8);
        buf.extend_from_slice(&(self.new_bloom_compressed.len() as u32).to_be_bytes());
        buf.extend_from_slice(&self.new_bloom_compressed);
        buf
    }

    pub fn deserialize(data: &[u8], offset: usize) -> Result<(Self, usize), ProofError> {
        if data.len() < offset + 64 {
            return Err(too_short("ExtensionProof header too short"));
        }
        let root_hash: [u8; 32] = data[offset..offset + 32].try_into().unwrap();
        let bloom_root: [u8; 32] = data[offset + 32..offset + 64].try_into().unwrap();
        let mut off = offset + 64;
        if data.len() < off + 4 {
            return Err(too_short("ExtensionProof raw_len truncated"));
        }
        let raw_len = u32::from_be_bytes(data[off..off + 4].try_into().unwrap()) as usize; off += 4;
        if data.len() < off + raw_len {
            return Err(too_short("ExtensionProof raw bytes truncated"));
        }
        let new_bloom_raw = data[off..off + raw_len].to_vec(); off += raw_len;
        if data.len() < off + 5 {
            return Err(too_short("ExtensionProof algo/comp_len truncated"));
        }
        let algo_code = data[off]; off += 1;
        let comp_len = u32::from_be_bytes(data[off..off + 4].try_into().unwrap()) as usize; off += 4;
        if data.len() < off + comp_len {
            return Err(too_short("ExtensionProof compressed bytes truncated"));
        }
        let new_bloom_compressed = data[off..off + comp_len].to_vec(); off += comp_len;
        Ok((
            ExtensionProof {
                new_subtree_root_hash: root_hash,
                new_subtree_bloom_root: bloom_root,
                new_bloom_raw,
                compression_algo: CompressionAlgo::from_code(algo_code),
                new_bloom_compressed,
            },
            off,
        ))
    }
}

// ---------------------------------------------------------------------------
// LatestProof  =  MembershipProof  +  NonMembershipProof-since
// ---------------------------------------------------------------------------

/// Proof that the entry at `entry_epoch` is the most recent for `key`.
///
/// Structure:
/// 1. A [`MembershipProof`] for the entry leaf at
///    `(key, value, entry_epoch)`. Its `path[i].bloom_proofs` certify
///    that `key` is *present* in every on-path ancestor's bloom — this
///    is what locks down the on-path commitments under a possibly
///    dishonest committer (a lie about an on-path bloom_root would
///    omit `key`'s bits and the `verify_bloom_multi_proof` check
///    would fail).
/// 2. `absence_script`: a concatenation of DFS-scripts witnessing
///    *absence* of `key` (with `since_epoch = entry_epoch`) over
///    every off-path subtree. Layout:
///    - Sibling subtrees along the membership path, leaf→root,
///      parallel to `membership.path`. Sibling at index `i` has
///      depth-from-leaf == `i`. Each script verifies against
///      `membership.path[i].sibling_hash`.
///    - Forest trees other than the entry's tree, in MMR order
///      (skipping `membership.tree_index`). Each script verifies
///      against the corresponding `tree_root_hashes[tree_idx]` at
///      that tree's full depth.
///
/// Each sibling/tree script is a fully general non-membership proof:
/// the prover may use Epoch covers, Bloom covers, or recursive
/// descent at any node inside it.
///
/// Wire format (all big-endian):
/// ```text
/// entry_epoch    : u64
/// membership     : MembershipProof
/// absence_len    : u32
/// absence_script : [u8; absence_len]
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatestProof {
    pub entry_epoch: u64,
    pub membership: MembershipProof,
    pub absence_script: Vec<u8>,
}

impl LatestProof {
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&self.entry_epoch.to_be_bytes());
        buf.extend_from_slice(&self.membership.serialize());
        buf.extend_from_slice(&(self.absence_script.len() as u32).to_be_bytes());
        buf.extend_from_slice(&self.absence_script);
        buf
    }

    pub fn deserialize(data: &[u8], offset: usize) -> Result<(Self, usize), ProofError> {
        let mut off = offset;
        if data.len() < off + 8 {
            return Err(too_short("LatestProof entry_epoch truncated"));
        }
        let entry_epoch = u64::from_be_bytes(data[off..off + 8].try_into().unwrap());
        off += 8;
        let (membership, next) = MembershipProof::deserialize(data, off)?;
        off = next;
        if data.len() < off + 4 {
            return Err(too_short("LatestProof absence_len truncated"));
        }
        let absence_len = u32::from_be_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if data.len() < off + absence_len {
            return Err(too_short("LatestProof absence_script truncated"));
        }
        let absence_script = data[off..off + absence_len].to_vec();
        off += absence_len;
        Ok((LatestProof { entry_epoch, membership, absence_script }, off))
    }
}

/// Verify a [`LatestProof`] against a forest's per-tree root hashes.
///
/// 1. On-path presence: `verify_membership` walks the entry leaf's
///    path-to-root, with `verify_bloom_multi_proof` at each ancestor
///    locking down the on-path bloom commitments.
/// 2. Off-path absence: walk `absence_script` once, recovering one
///    sub-script per off-path subtree:
///    - First, sibling subtrees in leaf→root order (parallel to
///      `membership.path`); each verifies against
///      `membership.path[i].sibling_hash` at depth `i`.
///    - Then, forest trees other than the entry's tree, in MMR order;
///      each verifies against its `tree_root_hashes[idx]` at
///      `log2(tree_size)` depth.
///   All sibling/tree scripts are non-membership proofs for
///   `membership.key` with `since_epoch = Some(entry_epoch)` — the
///   prover is free to use Epoch covers, Bloom covers, or descent
///   per node inside.
pub fn verify_latest(
    proof: &LatestProof,
    tree_root_hashes: &[[u8; 32]],
    total_leaves: u64,
    m: u32,
    k: u32,
    lam: u32,
) -> bool {
    let tree_sizes = tree_sizes_from_total(total_leaves);
    if tree_sizes.len() != tree_root_hashes.len() {
        return false;
    }
    let entry_tree_idx = proof.membership.tree_index as usize;
    if entry_tree_idx >= tree_sizes.len() {
        return false;
    }
    // 1. On-path presence.
    if !verify_membership(
        &proof.membership, &tree_root_hashes[entry_tree_idx], m, k, lam,
    ) {
        return false;
    }
    if proof.membership.leaf_epoch != proof.entry_epoch {
        return false;
    }
    let entry_tree_depth = tree_sizes[entry_tree_idx].trailing_zeros() as usize;
    if proof.membership.path.len() != entry_tree_depth {
        return false;
    }

    // 2. Off-path absence.
    let mut cur = ScriptCursor::new(&proof.absence_script);
    // 2a. Sibling subtrees, leaf→root.
    for i in 0..proof.membership.path.len() {
        let target = proof.membership.path[i].sibling_hash;
        let root = match verify_subtree(
            &mut cur, 0, i,
            &proof.membership.key, Some(proof.entry_epoch), m, k, lam,
        ) {
            Ok(h) => h,
            Err(_) => return false,
        };
        if root != target {
            return false;
        }
    }
    // 2b. Other forest trees, MMR order, skipping the entry tree.
    for (idx, &tree_size) in tree_sizes.iter().enumerate() {
        if idx == entry_tree_idx {
            continue;
        }
        let depth = tree_size.trailing_zeros() as usize;
        let root = match verify_subtree(
            &mut cur, 0, depth,
            &proof.membership.key, Some(proof.entry_epoch), m, k, lam,
        ) {
            Ok(h) => h,
            Err(_) => return false,
        };
        if root != tree_root_hashes[idx] {
            return false;
        }
    }
    cur.is_at_end()
}

// ---------------------------------------------------------------------------
// Standalone verifiers
// ---------------------------------------------------------------------------

/// Verify a membership proof against a tree root hash.
///
/// Mirrors `FMNTree.verify_membership` in Python.
pub fn verify_membership(
    proof: &MembershipProof,
    root_hash: &[u8; 32],
    m: u32,
    k: u32,
    lam: u32,
) -> bool {
    // Recompute leaf Bloom root (leaf contains only the key) via the sparse
    // path — avoids a `2^m / 8` byte allocation that dominates verify time at
    // realistic m values.
    #[cfg(feature = "verify-timing")]
    let t_lb = std::time::Instant::now();
    let bloom_root = leaf_bloom_root(&proof.key, m, k, lam);
    #[cfg(feature = "verify-timing")]
    {
        crate::bloom::LEAF_BLOOM_CALLS.with(|c| c.set(c.get() + 1));
        crate::bloom::LEAF_BLOOM_US.with(|c| c.set(c.get() + t_lb.elapsed().as_micros()));
    }

    // Leaf hash: h(LEAF_PREFIX || key || value || bloom_root || leaf_epoch)
    let mut cur = {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&[LEAF_PREFIX]);
        hasher.update(&proof.key);
        hasher.update(&proof.value);
        hasher.update(&bloom_root);
        hasher.update(&proof.leaf_epoch.to_be_bytes());
        *hasher.finalize().as_bytes()
    };

    let mut current_epoch = proof.leaf_epoch;

    for level in &proof.path {
        // Monotonicity: child epoch must not exceed parent epoch
        if current_epoch > level.parent_epoch {
            return false;
        }
        // Bloom bit-set proofs for the parent's filter
        if !verify_bloom_multi_proof(&proof.key, m, k, lam, &level.bloom_root, &level.bloom_proofs) {
            return false;
        }
        // Reconstruct parent hash
        let inner = if level.i_am_left {
            h(&[&[INNER_HASH_PREFIX], cur.as_ref(), level.sibling_hash.as_ref()].concat())
        } else {
            h(&[&[INNER_HASH_PREFIX], level.sibling_hash.as_ref(), cur.as_ref()].concat())
        };
        cur = h(&[&[NODE_PREFIX], inner.as_ref(), level.bloom_root.as_ref(),
                  &level.parent_epoch.to_be_bytes()].concat());
        current_epoch = level.parent_epoch;
    }

    &cur == root_hash
}

/// Verify a non-membership proof for a single tree.
///
/// Wrapper that delegates to [`verify_nonmembership_inner`] with a
/// single-tree root list, the tree's leaf count as `total_leaves`, and
/// no `since_epoch` (so Epoch covers are rejected).
pub fn verify_nonmembership(
    proof: &NonMembershipProof,
    root_hash: &[u8; 32],
    tree_size: u64,
    m: u32,
    k: u32,
    lam: u32,
) -> bool {
    verify_nonmembership_inner(
        proof,
        std::slice::from_ref(root_hash),
        tree_size,
        None,
        m, k, lam,
    )
}

/// Inner non-membership verifier, shared by:
///
/// * single-tree [`verify_nonmembership`] (`tree_root_hashes = &[root]`,
///   `total_leaves = tree_size`, `since_epoch = None`),
/// * forest-level `FMNForest::verify_nonmembership`
///   (`since_epoch = None`),
/// * epoch-pruned `FMNForest::verify_nonmembership_since`
///   (`since_epoch = Some(k)`).
///
/// Parses the proof's recursive DFS-script via [`verify_subtree`],
/// recomputing each tree's root hash and matching it against the
/// caller-supplied list.  Tile-coverage is enforced **structurally**:
/// the recursive parser visits every leaf position in
/// `[0, total_leaves)` exactly once.  Truncated scripts fail to bottom
/// out at the right depth; doubled covers are impossible by
/// construction.
pub fn verify_nonmembership_inner(
    proof: &NonMembershipProof,
    tree_root_hashes: &[[u8; 32]],
    total_leaves: u64,
    since_epoch: Option<u64>,
    m: u32,
    k: u32,
    lam: u32,
) -> bool {
    let tree_sizes = tree_sizes_from_total(total_leaves);
    if tree_sizes.len() != tree_root_hashes.len() {
        return false;
    }
    let mut cur = ScriptCursor::new(&proof.script);
    for (tree_idx, &tree_size) in tree_sizes.iter().enumerate() {
        let tree_depth = tree_size.trailing_zeros() as usize;
        let root = match verify_subtree(
            &mut cur, 0, tree_depth, &proof.key, since_epoch, m, k, lam,
        ) {
            Ok(h) => h,
            Err(_) => return false,
        };
        if root != tree_root_hashes[tree_idx] {
            return false;
        }
    }
    cur.is_at_end()
}

/// Recursive-descent over a DFS-script subtree; returns the recomputed
/// `node_hash` for the subtree rooted at the current cursor position.
///
/// `pub` so callers (e.g. the virtual benches) can verify a single
/// sub-script against a known target hash without going through the
/// full forest-wide [`verify_nonmembership_inner`] entry point.
pub fn verify_subtree(
    cur: &mut ScriptCursor,
    depth: usize,
    tree_depth: usize,
    query_key: &[u8],
    since_epoch: Option<u64>,
    m: u32,
    k: u32,
    lam: u32,
) -> Result<[u8; 32], ProofError> {
    let tag = cur.read_byte()?;
    match tag {
        TAG_DESCEND => {
            if depth >= tree_depth {
                return Err(ProofError::Deserialize(
                    "DESCEND past tree_depth".into()));
            }
            let bloom_root = cur.read_32()?;
            let epoch = cur.read_u64()?;
            let left = verify_subtree(cur, depth + 1, tree_depth, query_key,
                                      since_epoch, m, k, lam)?;
            let right = verify_subtree(cur, depth + 1, tree_depth, query_key,
                                       since_epoch, m, k, lam)?;
            let inner = h3(&[INNER_HASH_PREFIX], &left, &right);
            Ok(h4(&[NODE_PREFIX], &inner, &bloom_root, &epoch.to_be_bytes()))
        }
        TAG_EPOCH => {
            if depth >= tree_depth {
                return Err(ProofError::Deserialize(
                    "EPOCH cover at leaf depth".into()));
            }
            let bound = since_epoch.ok_or_else(||
                ProofError::Deserialize("EPOCH cover not allowed without since_epoch".into()))?;
            let inner_hash = cur.read_32()?;
            let bloom_root = cur.read_32()?;
            let epoch = cur.read_u64()?;
            if epoch > bound {
                return Err(ProofError::Deserialize(
                    "EPOCH cover above since_epoch".into()));
            }
            Ok(h4(&[NODE_PREFIX], &inner_hash, &bloom_root, &epoch.to_be_bytes()))
        }
        TAG_BLOOM => {
            if depth >= tree_depth {
                return Err(ProofError::Deserialize(
                    "BLOOM cover at leaf depth".into()));
            }
            let inner_hash = cur.read_32()?;
            let epoch = cur.read_u64()?;
            let zp = cur.read_bloom_chunk_proof()?;
            let derived_bloom_root = derive_bloom_bit_zero(query_key, m, k, lam, &zp)
                .ok_or_else(|| ProofError::Deserialize(
                    "BLOOM zero_proof failed binding".into()))?;
            Ok(h4(&[NODE_PREFIX], &inner_hash, &derived_bloom_root, &epoch.to_be_bytes()))
        }
        TAG_LEAF_REVEAL => {
            if depth != tree_depth {
                return Err(ProofError::Deserialize(
                    "LEAF_REVEAL at non-leaf depth".into()));
            }
            let epoch = cur.read_u64()?;
            let leaf_key = cur.read_len_prefixed_u16()?;
            let leaf_value = cur.read_len_prefixed_u16()?;
            // Strict-absence check: a revealed leaf with `leaf_key == query_key`
            // is only acceptable in `_since` mode, and only if it's stale.
            if leaf_key.as_slice() == query_key {
                match since_epoch {
                    Some(bound) if epoch <= bound => {}
                    _ => return Err(ProofError::Deserialize(
                        "LEAF_REVEAL key matches query".into())),
                }
            }
            #[cfg(feature = "verify-timing")]
            let t_lb = std::time::Instant::now();
            let leaf_bloom_root = leaf_bloom_root(&leaf_key, m, k, lam);
            #[cfg(feature = "verify-timing")]
            {
                crate::bloom::LEAF_BLOOM_CALLS.with(|c| c.set(c.get() + 1));
                crate::bloom::LEAF_BLOOM_US.with(|c| c.set(c.get() + t_lb.elapsed().as_micros()));
            }
            let mut hasher = blake3::Hasher::new();
            hasher.update(&[LEAF_PREFIX]);
            hasher.update(&leaf_key);
            hasher.update(&leaf_value);
            hasher.update(&leaf_bloom_root);
            hasher.update(&epoch.to_be_bytes());
            Ok(*hasher.finalize().as_bytes())
        }
        other => Err(ProofError::Deserialize(format!(
            "unknown DFS-script tag {}", other))),
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Read a u16-length-prefixed byte slice and advance `*off`.
fn read_len_prefixed_u16<'a>(data: &'a [u8], off: &mut usize) -> Result<Vec<u8>, ProofError> {
    if data.len() < *off + 2 {
        return Err(too_short("length prefix truncated"));
    }
    let len = u16::from_be_bytes(data[*off..*off + 2].try_into().unwrap()) as usize;
    *off += 2;
    if data.len() < *off + len {
        return Err(too_short("byte slice truncated"));
    }
    let v = data[*off..*off + len].to_vec();
    *off += len;
    Ok(v)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------------
    // MembershipLevel round-trip
    // -----------------------------------------------------------------------

    #[test]
    fn test_membership_level_roundtrip() {
        // Build a real BloomMultiProof for the round-trip
        let mut bf = SimpleBloom::new(10, 2, 64);
        bf.add(b"testkey");
        let proofs = bf.prove_bit_set_multi(b"testkey", false).unwrap();

        let level = MembershipLevel {
            sibling_hash: [0x11; 32],
            i_am_left: true,
            bloom_root: bf.merkleize(),
            bloom_proofs: proofs,
            parent_epoch: 7,
        };
        let bytes = level.serialize();
        let (decoded, off) = MembershipLevel::deserialize(&bytes, 0).unwrap();
        assert_eq!(off, bytes.len());
        assert_eq!(level, decoded);
    }

    // -----------------------------------------------------------------------
    // MembershipProof round-trip
    // -----------------------------------------------------------------------

    #[test]
    fn test_membership_proof_roundtrip() {
        let mut bf = SimpleBloom::new(10, 2, 64);
        bf.add(b"alice");
        let proofs = bf.prove_bit_set_multi(b"alice", false).unwrap();

        let level = MembershipLevel {
            sibling_hash: [0x22; 32],
            i_am_left: false,
            bloom_root: bf.merkleize(),
            bloom_proofs: proofs,
            parent_epoch: 1,
        };
        let proof = MembershipProof {
            key: b"alice".to_vec(),
            value: b"pk_alice".to_vec(),
            tree_index: 3,
            leaf_epoch: 0,
            path: vec![level],
        };
        let bytes = proof.serialize();
        let (decoded, off) = MembershipProof::deserialize(&bytes, 0).unwrap();
        assert_eq!(off, bytes.len());
        assert_eq!(proof, decoded);
    }

    // -----------------------------------------------------------------------
    // NonMembershipProof round-trip
    // -----------------------------------------------------------------------

    #[test]
    fn test_nonmembership_proof_roundtrip() {
        // Build a small DFS-script: one BLOOM cover at the root.
        let mut bf = SimpleBloom::new(10, 2, 64);
        bf.add(b"alice");
        let zero_proof = bf.prove_bit_zero(b"charlie", false).unwrap();
        let mut w = ScriptWriter::new();
        w.emit_bloom(&[0xAA; 32], 3, &zero_proof);

        let nm = NonMembershipProof {
            key: b"charlie".to_vec(),
            script: w.into_bytes(),
        };
        let bytes = nm.serialize();
        let (decoded, off) = NonMembershipProof::deserialize(&bytes, 0).unwrap();
        assert_eq!(off, bytes.len());
        assert_eq!(nm, decoded);
    }

    // -----------------------------------------------------------------------
    // ExtensionProof round-trip
    // -----------------------------------------------------------------------

    #[test]
    fn test_extension_proof_roundtrip() {
        let ep = ExtensionProof {
            new_subtree_root_hash: [0x01; 32],
            new_subtree_bloom_root: [0x02; 32],
            new_bloom_raw: vec![0xAA, 0xBB, 0xCC],
            compression_algo: CompressionAlgo::Zlib,
            new_bloom_compressed: vec![0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
        };
        let bytes = ep.serialize();
        let (decoded, off) = ExtensionProof::deserialize(&bytes, 0).unwrap();
        assert_eq!(off, bytes.len());
        assert_eq!(ep, decoded);
    }

    // -----------------------------------------------------------------------
    // LatestProof round-trip
    // -----------------------------------------------------------------------

    #[test]
    fn test_latest_proof_roundtrip() {
        // Empty membership path + non-empty absence_script — the
        // wrapper's serialization path is what's under test here.
        let lp = LatestProof {
            entry_epoch: 5,
            membership: MembershipProof {
                key: b"alice".to_vec(),
                value: b"pk_alice".to_vec(),
                tree_index: 0,
                leaf_epoch: 5,
                path: vec![],
            },
            absence_script: vec![0xDE, 0xAD, 0xBE, 0xEF],
        };
        let bytes = lp.serialize();
        let (decoded, off) = LatestProof::deserialize(&bytes, 0).unwrap();
        assert_eq!(off, bytes.len());
        assert_eq!(lp, decoded);
    }

    // -----------------------------------------------------------------------
    // verify_membership — single-leaf tree
    // -----------------------------------------------------------------------

    #[test]
    fn test_verify_membership_single_leaf() {
        use crate::LEAF_PREFIX;

        let m = 10u32;
        let k = 2u32;
        let lam = 64u32;
        let key = b"alice";
        let val = b"pk_alice";
        let epoch = 0u64;

        // Build the leaf hash the same way FMNNode::leaf would
        let mut leaf_bf = SimpleBloom::new(m, k, lam);
        leaf_bf.add(key);
        let bloom_root = leaf_bf.merkleize();
        let mut hasher = blake3::Hasher::new();
        hasher.update(&[LEAF_PREFIX]);
        hasher.update(key);
        hasher.update(val);
        hasher.update(&bloom_root);
        hasher.update(&epoch.to_be_bytes());
        let root_hash: [u8; 32] = *hasher.finalize().as_bytes();

        // A single-leaf tree has no path levels
        let proof = MembershipProof {
            key: key.to_vec(),
            value: val.to_vec(),
            tree_index: 0,
            leaf_epoch: epoch,
            path: vec![],
        };

        assert!(verify_membership(&proof, &root_hash, m, k, lam));

        // Tampered value must fail
        let bad_proof = MembershipProof {
            value: b"wrong".to_vec(),
            ..proof.clone()
        };
        assert!(!verify_membership(&bad_proof, &root_hash, m, k, lam));
    }
}
