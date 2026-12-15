//! Proof data structures and wire-format serialization.
//!
//! Wire format is big-endian throughout.
//!
//! # Types
//! - [`MembershipLevel`]     — one level of a membership path
//! - [`MembershipProof`]     — full membership proof
//! - [`NonMembershipProof`]  — non-membership proof (a positional DFS script)
//! - [`LatestProof`]         — latest-entry proof (membership + absence after it)
//! - [`LabelRange`]          — one label × leaf range the absence walk covers
//!
//! # Standalone verifiers
//! - [`verify_membership`] / [`verify_membership_at`]
//! - [`verify_nonmembership`] / [`verify_ranged_absence`]
//!
//! # Positions are epochs
//!
//! Every commit appends exactly one leaf, so a leaf's position in the
//! forest IS its epoch and every node's leaf range `[a, a + 2^h)` follows
//! from where it sits: the tree sizes come from the leaf count
//! ([`tree_sizes_from_total`]) and the path from the proof. No digest
//! carries an epoch. "Since epoch `s`" means the leaf positions `[s, head)`
//! — the leaves committed after the client last saw head `s` — and the
//! entry committed in epoch `e` sits at position `e − 1`.
//!
//! # Why a membership proof opens one Bloom filter, not `log n` of them
//!
//! An FMN leaf is a whole epoch batch: its entries live in the
//! sparse Merkle prefix tree (the CONIKS / IETF KEYTRANS prefix tree) of
//! [`crate::trie`], and the leaf's filter
//! covers all of their labels. The leaf's commitment is
//! [`crate::fmn::leaf_digest`] over `(trie_root, bloom_root, n_entries)`.
//! Four invariants make that sound:
//!
//! 1. **Binding.** Inside the leaf, an entry's position is fixed by
//!    `keyhash = blake3(TRIE_KEY_PREFIX ‖ label)`; empty subtrees are
//!    height-tagged and entry/inner hashes are domain-separated, so an
//!    inner node cannot pose as a neighbour entry. Above the leaf, the
//!    audited merge path binds `leaf_digest` to the tree root.
//! 2. **No fake boundary.** A verifier switches from FMN node hashing to
//!    leaf hashing exactly at `tree_depth = log2(tree_size)`, derived from
//!    [`tree_sizes_from_total`]. A leaf token at any other depth, or a
//!    node token at leaf depth, is rejected — so a server cannot pass a
//!    subtree off as a leaf (hiding entries) or a leaf off as a subtree.
//! 3. **No per-level openings needed.** The auditor recomputes every
//!    internal `bloom_root` as the exact OR of its children — including the
//!    batch's own carries — and recomputes every new leaf's digest from
//!    `(trie_root, bloom_root, n_entries)`. A label proven present in its
//!    leaf's filter is therefore present in every ancestor filter.
//! 4. **Absence never reveals a value.** A trie non-membership proof that
//!    bottoms out on a neighbouring entry reveals that entry's keyhash and
//!    value HASH (the entry commits to `H(value)`), never its public key;
//!    and a label that is present inside the range it is being proven
//!    absent from has no admissible token at all.
//!
//! # Why no filter exists above bucket height
//!
//! Labels are VRF outputs per (identity, leaf-position bucket) for buckets
//! of `bucket_leaves = L` leaves (`b = log2 L`), so no filter spanning more
//! than one bucket can discharge a label: each later bucket needs a
//! different label. A node of more than `L` leaves therefore carries no
//! filter at all — it hashes `H(BARE_NODE_PREFIX ‖ inner)` instead of
//! `H(NODE_PREFIX ‖ inner ‖ bloom_root)` — and the auditor can forget a
//! bucket's filter once its root is verified. Four further invariants make
//! that sound; they hold alongside the four above.
//!
//! 1. **Binding.** The leaf filter (of size `2^m`) is what a membership
//!    proof opens; the auditor recomputed it from the leaf's published
//!    positions and checked `leaf_digest`. Every in-bucket ancestor filter
//!    is the auditor's own exact OR at the same size. So a present label's
//!    bits are set in every filter a proof may open, and no zero-bit proof
//!    for it exists anywhere.
//! 2. **No filter enters the parse above height `b`.** Above it a token
//!    carries no mask and no `bloom_root` slot, ever. Heights are
//!    structural — [`tree_sizes_from_total`] fixes every tree's size and
//!    membership paths are bottom-anchored — so a node presented in the
//!    wrong form mis-parses and cannot reproduce the committed root. This
//!    is what stops a server opening a filter no digest binds:
//!    [`crate::bloom::derive_bloom_bit_zero`] checks only the position and
//!    the bit, and DERIVES the root it was proven against, so a mask slot
//!    above `b` would be a free-standing claim.
//! 3. **`bucket_leaves` is a power of two**, so every closed bucket is
//!    exactly one height-`b` node and the open bucket is exactly the set of
//!    trees of size below `L`.
//! 4. **A published leaf may not carry more than `n_entries · k`
//!    positions** — the auditor's bound on what one leaf can flip.
//!
//! # Why the open bucket answers in one opening
//!
//! A closed bucket is one height-`b` node, so absence over it is one filter
//! opening. The OPEN bucket is up to `b` separate small trees, and opening
//! each of them is what made a monitor over recent history expensive. The
//! running filter — the OR of the filters of every tree of size below `L`,
//! folded into the head as `H(HEAD_PREFIX ‖ rolling_roots ‖ running_root)` —
//! collapses that to one opening, carried by [`TAG_RUN`]. Two more
//! invariants, alongside the ones above:
//!
//! 5. **[`TAG_RUN`] is accepted only against the head's own committed
//!    `running_root`**, only while the open bucket is non-empty, and only
//!    for labels whose range meets it. The running filter is not a thing the
//!    server asserts: it is the OR of the open bucket's lists, which the
//!    auditor already holds, so it recomputes the same value every epoch and
//!    the head comparison holds the server to it
//!    ([`crate::key_transparency::running_root_from_roots`]). A saturated
//!    running filter is refused outright — it has no zero bit, so any proof
//!    of one is a forgery. What the token licenses is omitting the open
//!    bucket's sub-scripts, and only because it covers exactly those
//!    positions: with no token they are walked as any other tree would be.
//! 6. **A token may discharge a SUB-range of the open bucket.** A range
//!    may start mid-bucket (a lookup's tail after its entry, a monitor's
//!    `since`), and the token is accepted for any label whose range merely
//!    meets the open bucket. A zero bit in the running filter — the OR of
//!    every open-bucket tree — proves the label absent from every
//!    open-bucket leaf, hence from any subset of them; and the token is
//!    read only after every closed tree has been walked with the label
//!    live, so it can only ever stand in for open-bucket positions
//!    ([`crate::bucketed`]).

use crate::bloom::{
    derive_bloom_bit_zero, verify_bloom_multi_proof, BloomChunkProof, BloomMultiProof,
};
use crate::fmn::{bare_node_digest_from_inner, leaf_digest};
use crate::trie::{key_hash, root_from_proof, Anchor, TrieProof};
use crate::{h3, INNER_HASH_PREFIX, NODE_PREFIX};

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

fn bad(msg: &str) -> ProofError {
    ProofError::Deserialize(msg.to_string())
}

/// Decompose a forest's total leaf count into the sequence of perfect-
/// pow-2 tree sizes that an MMR forest holds (`FMNForest::roots`).
///
/// Each set bit `i` of `total_leaves` contributes a tree of size `2^i`.
/// Returned in **strictly decreasing** order, matching the in-memory
/// `roots` ordering produced by `FMNForest::carry` — which, with one leaf
/// per commit, is also creation order: the biggest tree holds the oldest
/// leaves.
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

/// Global leaf position of local index `local` in tree `tree_idx` of a
/// forest with these tree sizes.
pub fn global_position(tree_sizes: &[u64], tree_idx: usize, local: u64) -> u64 {
    tree_sizes[..tree_idx].iter().sum::<u64>() + local
}

/// `(tree_idx, local_index)` of a global leaf position, or `None` past
/// the end of the forest.
pub fn locate_position(tree_sizes: &[u64], pos: u64) -> Option<(usize, u64)> {
    let mut rest = pos;
    for (idx, &size) in tree_sizes.iter().enumerate() {
        if rest < size {
            return Some((idx, rest));
        }
        rest -= size;
    }
    None
}

// ---------------------------------------------------------------------------
// DFS-script primitives
// ---------------------------------------------------------------------------
//
// An absence proof is a recursive traversal script over one or more labels,
// each with its own half-open leaf-position range. The verifier walks it by
// recursive descent — the call stack *is* the path from the current subtree
// up to the tree root — and knows at every node, from structure alone,
// which leaves the node covers. From that it computes the ACTIVE label set:
// the labels still live (not resolved at an ancestor) whose range meets the
// node's leaf range. A node with no active label is a positional cover and
// carries nothing but the parts of its digest. Every other node resolves
// each active label either by a zero bit in its own filter (any node) or by
// a trie non-membership proof (a leaf), or descends with the unresolved
// labels.
//
// Token layout (all big-endian). `active` is the verifier's own computation;
// `mask` has one bit per active label (bit j of byte j/8, LSB first, padding
// zero) and marks the labels this node's filter resolves.
//
//   NODE (size <= L, i.e. height <= b — carries a filter):
//          mask(ceil(|active|/8))                        [absent when |active| = 0]
//          zero_proof × popcount(mask)                    (one per marked label, in order)
//          bloom_root(32)                                 [only when popcount = 0; else derived]
//          if every active label is marked (or none is active):
//              inner_hash(32)
//          else:
//              NODE/LEAF (left)  NODE/LEAF (right)        (live = active − marked)
//          digest = h3(NODE, inner, bloom_root)
//
//   NODE (size > L, i.e. height > b — carries NO filter):
//          no mask, no zero proofs, no bloom_root slot — EVER
//          if no label is active:
//              inner_hash(32)
//          else:
//              NODE/LEAF (left)  NODE/LEAF (right)        (live = active)
//          digest = h2(BARE_NODE, inner)
//
//   Which of the two a node uses is not a choice the script encodes: it
//   follows from the node's size, which the verifier derives from where it
//   sits. A filter offered above height b has nowhere to go in the parse.
//
//   LEAF : n_entries(4)
//          mask + zero proofs + [bloom_root] as above
//          for each active label NOT marked: anchor + trie_proof
//              anchor = EMPTY | NEIGHBOUR keyhash(32) value_hash(32)
//          trie_root(32)                                  [only when no trie proof; else derived]
//          digest = leaf_digest(trie_root, bloom_root, n_entries)
//
//   RUN  : at most once per script, and not inside the subtree walk — it
//          sits in the per-tree loop, immediately before the FIRST tree of
//          size < L, i.e. at the start of the open bucket:
//          mask(ceil(|active_open|/8))                     `active_open` = still-live
//                                                          labels whose range meets
//                                                          [head & !(L-1), head)
//          zero_proof × popcount(mask)                     (all against the RUNNING filter)
//          Every proof must derive the same root and it must be the head's
//          `running_root`. Once the token has discharged every label active
//          in the open bucket, the sub-scripts of ALL trees of size < L are
//          omitted — their roots come from the head's tree list, and the
//          token covers exactly those positions. Absent a token they are
//          walked normally.
//
// All zero proofs at one node must reconstruct the same bloom root and all
// trie proofs the same trie root; a label present in the leaf inside its
// range has no token — the prover fails instead of revealing it.

/// An internal node token.
pub const TAG_NODE: u8 = 1;
/// A leaf token.
pub const TAG_LEAF: u8 = 2;
/// The running-filter token, discharging labels against the OPEN bucket in
/// one opening instead of one per small tree.
///
/// It appears at most once, in the top-level per-tree loop rather than in
/// the subtree walk, immediately before the first tree of fewer than
/// `bucket_leaves` leaves:
///
/// ```text
/// TAG_RUN mask(ceil(|active_open| / 8)) BloomChunkProof × popcount(mask)
/// ```
///
/// `active_open` is the still-live labels whose range meets the open bucket
/// `[head & !(L−1), head)` — in practice one, since a label's range is its
/// own bucket. Every proof must derive the same root and it must be the
/// head's committed `running_root`.
///
/// Once the token has discharged every label active in the open bucket, the
/// sub-scripts of ALL trees below bucket size are omitted: their root hashes
/// come from the head's tree list, and positional completeness still holds
/// because the token covers exactly those positions. That is the saving —
/// a monitor over recent history stops paying one opening per small tree.
pub const TAG_RUN: u8 = 3;

/// `LEAF` anchor codes — which kind of [`Anchor`] a trie non-membership
/// proof bottoms out on.
pub const TRIE_ANCHOR_EMPTY:     u8 = 1;
pub const TRIE_ANCHOR_NEIGHBOUR: u8 = 2;

/// One label the absence walk covers, over the half-open leaf-position
/// range `[lo, hi)`. An empty range (`lo >= hi`) is never active.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelRange {
    pub key: Vec<u8>,
    pub lo: u64,
    pub hi: u64,
}

impl LabelRange {
    pub fn new(key: &[u8], lo: u64, hi: u64) -> Self {
        LabelRange { key: key.to_vec(), lo, hi }
    }

    /// Does the range meet the leaves `[first, first + size)`?
    #[inline]
    pub fn meets(&self, first: u64, size: u64) -> bool {
        self.lo < first + size && self.hi > first
    }
}

/// Bytes a mask over `n` active labels occupies.
#[inline]
pub fn mask_len(n: usize) -> usize {
    n.div_ceil(8)
}

/// Reader over a DFS-script byte stream.
///
/// Wraps a borrowed buffer and an offset; provides typed reads that
/// advance the offset and bubble up `ProofError::Deserialize` on
/// truncation.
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

    /// The next tag byte without consuming it — how the optional
    /// [`TAG_RUN`] token is distinguished from the tree token that would
    /// otherwise be there. `None` at end of script.
    pub fn peek_byte(&self) -> Option<u8> {
        self.data.get(self.off).copied()
    }

    pub fn read_byte(&mut self) -> Result<u8, ProofError> {
        if self.data.len() < self.off + 1 {
            return Err(too_short("script byte truncated"));
        }
        let b = self.data[self.off];
        self.off += 1;
        Ok(b)
    }

    pub fn read_u32(&mut self) -> Result<u32, ProofError> {
        if self.data.len() < self.off + 4 {
            return Err(too_short("script u32 truncated"));
        }
        let v = u32::from_be_bytes(self.data[self.off..self.off + 4].try_into().unwrap());
        self.off += 4;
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

    /// A mask over `n` active labels; padding bits must be zero.
    pub fn read_mask(&mut self, n: usize) -> Result<Vec<bool>, ProofError> {
        let len = mask_len(n);
        if self.data.len() < self.off + len {
            return Err(too_short("script mask truncated"));
        }
        let bytes = &self.data[self.off..self.off + len];
        self.off += len;
        let mut out = Vec::with_capacity(n);
        for j in 0..len * 8 {
            let set = (bytes[j / 8] >> (j % 8)) & 1 == 1;
            if j < n {
                out.push(set);
            } else if set {
                return Err(bad("script mask has padding bits set"));
            }
        }
        Ok(out)
    }

    /// Read a `BloomChunkProof` via its existing `(data, offset)` deserializer.
    pub fn read_bloom_chunk_proof(&mut self) -> Result<BloomChunkProof, ProofError> {
        let (zp, next) = BloomChunkProof::deserialize(self.data, self.off)
            .map_err(|e| ProofError::Deserialize(e.to_string()))?;
        self.off = next;
        Ok(zp)
    }

    /// Read a [`TrieProof`] via its own `(data, offset)` deserializer.
    pub fn read_trie_proof(&mut self) -> Result<TrieProof, ProofError> {
        let (tp, next) = TrieProof::deserialize(self.data, self.off)
            .map_err(|e| ProofError::Deserialize(e.to_string()))?;
        self.off = next;
        Ok(tp)
    }
}

/// Append-only writer over a DFS-script byte stream.
///
/// The prover composes each token from these primitives in the order the
/// layout above fixes; the verifier's recursive descent is the only parser.
pub struct ScriptWriter {
    buf: Vec<u8>,
}

impl Default for ScriptWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptWriter {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self { buf: Vec::with_capacity(cap) }
    }

    pub fn into_bytes(self) -> Vec<u8> { self.buf }

    pub fn len(&self) -> usize { self.buf.len() }

    pub fn is_empty(&self) -> bool { self.buf.is_empty() }

    pub fn emit_tag(&mut self, tag: u8) {
        self.buf.push(tag);
    }

    pub fn emit_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    pub fn emit_32(&mut self, h: &[u8; 32]) {
        self.buf.extend_from_slice(h);
    }

    /// One bit per active label, LSB first, zero padding.
    pub fn emit_mask(&mut self, bits: &[bool]) {
        let mut bytes = vec![0u8; mask_len(bits.len())];
        for (j, &b) in bits.iter().enumerate() {
            if b {
                bytes[j / 8] |= 1 << (j % 8);
            }
        }
        self.buf.extend_from_slice(&bytes);
    }

    pub fn emit_zero_proof(&mut self, zero_proof: &BloomChunkProof) {
        self.buf.extend_from_slice(&zero_proof.serialize());
    }

    /// A trie non-membership answer for one label: the anchor the query's
    /// path bottoms out on, then the proof. `neighbour` is
    /// `Some((keyhash, value_hash))` for a neighbouring entry.
    pub fn emit_trie_absence(
        &mut self,
        neighbour: Option<(&[u8; 32], &[u8; 32])>,
        trie_proof: &TrieProof,
    ) {
        match neighbour {
            None => self.buf.push(TRIE_ANCHOR_EMPTY),
            Some((keyhash, value_hash)) => {
                self.buf.push(TRIE_ANCHOR_NEIGHBOUR);
                self.buf.extend_from_slice(keyhash);
                self.buf.extend_from_slice(value_hash);
            }
        }
        self.buf.extend_from_slice(&trie_proof.serialize());
    }
}

// ---------------------------------------------------------------------------
// MembershipLevel
// ---------------------------------------------------------------------------

/// One level of a membership proof path (leaf→root direction).
///
/// Two shapes, chosen structurally by the level's height, never by a tag
/// on the wire: 65 bytes at or below bucket height (`bloom_root` rides
/// along because the parent's hash commits to it) and 33 bytes above it,
/// where the parent has no filter. Level `i` from the leaf produces the
/// node of height `i + 1`, so the level is filtered iff `i < b`.
///
/// There is no per-level Bloom *opening* in either shape: the auditor
/// recomputes each in-bucket `bloom_root` as the exact OR of its children,
/// so presence in the leaf's filter already implies presence in every
/// in-bucket ancestor's (see the module docs). The side bits ARE the
/// leaf's position inside its tree.
///
/// Wire format, height <= b:
/// ```text
/// sibling_hash  : [u8; 32]
/// i_am_left     : u8
/// bloom_root    : [u8; 32]
/// ```
/// Wire format, height > b: the same without `bloom_root`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MembershipLevel {
    pub sibling_hash: [u8; 32],
    pub i_am_left: bool,
    /// `Some` at or below bucket height, `None` above it. The verifier
    /// checks this against the height the level sits at and rejects a
    /// disagreement, so it is not a field the prover gets to choose.
    pub bloom_root: Option<[u8; 32]>,
}

/// Serialized size of one [`MembershipLevel`] at or below bucket height.
pub const MEMBERSHIP_LEVEL_BYTES: usize = 65;
/// Serialized size of one [`MembershipLevel`] above bucket height.
pub const BARE_MEMBERSHIP_LEVEL_BYTES: usize = 33;

impl MembershipLevel {
    /// Bytes this level occupies, from its own shape.
    pub fn serialized_len(&self) -> usize {
        if self.bloom_root.is_some() {
            MEMBERSHIP_LEVEL_BYTES
        } else {
            BARE_MEMBERSHIP_LEVEL_BYTES
        }
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.serialized_len());
        buf.extend_from_slice(&self.sibling_hash);
        buf.push(u8::from(self.i_am_left));
        if let Some(br) = &self.bloom_root {
            buf.extend_from_slice(br);
        }
        buf
    }

    /// Read one level. `filtered` comes from the level's HEIGHT, which the
    /// caller derives from the path index and the bucket height — never
    /// from the bytes, so a prover cannot pick the cheaper shape.
    pub fn deserialize(
        data: &[u8],
        offset: usize,
        filtered: bool,
    ) -> Result<(Self, usize), ProofError> {
        let len = if filtered {
            MEMBERSHIP_LEVEL_BYTES
        } else {
            BARE_MEMBERSHIP_LEVEL_BYTES
        };
        if data.len() < offset + len {
            return Err(too_short("MembershipLevel truncated"));
        }
        let sibling_hash: [u8; 32] = data[offset..offset + 32].try_into().unwrap();
        let i_am_left = data[offset + 32] != 0;
        let bloom_root = filtered
            .then(|| -> [u8; 32] { data[offset + 33..offset + 65].try_into().unwrap() });
        Ok((MembershipLevel { sibling_hash, i_am_left, bloom_root }, offset + len))
    }
}

/// Is the membership-path level at index `i` (0 = the leaf's parent)
/// filtered? Level `i` produces the node of height `i + 1`, which carries
/// a filter iff `i + 1 <= b`.
#[inline]
pub fn level_is_filtered(i: usize, bucket_leaves: u64) -> bool {
    (i as u64) < bucket_leaves.trailing_zeros() as u64
}

// ---------------------------------------------------------------------------
// MembershipProof
// ---------------------------------------------------------------------------

/// Proof that `(key, value)` is committed in a tree at `tree_index`.
///
/// Three pieces of evidence, in the order the verifier consumes them: the
/// entry's place in its leaf's trie (`trie_proof`), the label's presence
/// in that leaf's Bloom filter (`leaf_bloom_proof` against
/// `leaf_bloom_root` — the proof's *only* Bloom opening), and the audited
/// path from `leaf_digest` to the tree root (`path`), whose side bits fix
/// the leaf's position.
///
/// Wire format (all big-endian):
/// ```text
/// key_len          : u16
/// key              : [u8; key_len]
/// val_len          : u16
/// val              : [u8; val_len]
/// tree_index       : u16
/// n_entries        : u32
/// trie_proof       : TrieProof        (variable length)
/// leaf_bloom_root  : [u8; 32]
/// leaf_bloom_proof : BloomMultiProof  (variable length)
/// path_len         : u16
/// path             : MembershipLevel × path_len   (65 B up to height b,
///                                                  33 B above it)
/// ```
///
/// Reading the path needs `bucket_leaves`: the shape of level `i` follows
/// from its height, not from the bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MembershipProof {
    pub key: Vec<u8>,
    pub value: Vec<u8>,
    pub tree_index: u16,
    /// Entries in the leaf holding this entry — committed in `leaf_digest`.
    pub n_entries: u32,
    /// `key`'s entry in its leaf's prefix tree.
    pub trie_proof: TrieProof,
    pub leaf_bloom_root: [u8; 32],
    /// `key`'s k bits in the leaf's own filter.
    pub leaf_bloom_proof: BloomMultiProof,
    pub path: Vec<MembershipLevel>,
}

impl MembershipProof {
    /// The leaf's index inside its tree, read off the path's side bits
    /// (level `i` from the leaf contributes bit `i`).
    pub fn local_index(&self) -> u64 {
        self.path
            .iter()
            .enumerate()
            .map(|(i, level)| if level.i_am_left { 0 } else { 1u64 << i })
            .sum()
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(self.key.len() as u16).to_be_bytes());
        buf.extend_from_slice(&self.key);
        buf.extend_from_slice(&(self.value.len() as u16).to_be_bytes());
        buf.extend_from_slice(&self.value);
        buf.extend_from_slice(&self.tree_index.to_be_bytes());
        buf.extend_from_slice(&self.n_entries.to_be_bytes());
        buf.extend_from_slice(&self.trie_proof.serialize());
        buf.extend_from_slice(&self.leaf_bloom_root);
        buf.extend_from_slice(&self.leaf_bloom_proof.serialize());
        buf.extend_from_slice(&(self.path.len() as u16).to_be_bytes());
        for level in &self.path {
            buf.extend_from_slice(&level.serialize());
        }
        buf
    }

    pub fn deserialize(
        data: &[u8],
        offset: usize,
        bucket_leaves: u64,
    ) -> Result<(Self, usize), ProofError> {
        if bucket_leaves == 0 || !bucket_leaves.is_power_of_two() {
            return Err(bad("bucket_leaves is not a power of two"));
        }
        let mut off = offset;
        let key = read_len_prefixed_u16(data, &mut off)?;
        let value = read_len_prefixed_u16(data, &mut off)?;
        if data.len() < off + 6 {
            return Err(too_short("MembershipProof header truncated"));
        }
        let tree_index = u16::from_be_bytes(data[off..off + 2].try_into().unwrap()); off += 2;
        let n_entries = u32::from_be_bytes(data[off..off + 4].try_into().unwrap()); off += 4;
        let (trie_proof, next) = TrieProof::deserialize(data, off)
            .map_err(|e| ProofError::Deserialize(e.to_string()))?;
        off = next;
        if data.len() < off + 32 {
            return Err(too_short("MembershipProof leaf_bloom_root truncated"));
        }
        let leaf_bloom_root: [u8; 32] = data[off..off + 32].try_into().unwrap(); off += 32;
        let (leaf_bloom_proof, next) = BloomMultiProof::deserialize(data, off)
            .map_err(|e| ProofError::Deserialize(e.to_string()))?;
        off = next;
        if data.len() < off + 2 {
            return Err(too_short("MembershipProof path_len truncated"));
        }
        let path_len = u16::from_be_bytes(data[off..off + 2].try_into().unwrap()) as usize; off += 2;
        let mut path = Vec::with_capacity(path_len.min(64));
        for i in 0..path_len {
            let (level, next) =
                MembershipLevel::deserialize(data, off, level_is_filtered(i, bucket_leaves))?;
            path.push(level);
            off = next;
        }
        Ok((
            MembershipProof {
                key,
                value,
                tree_index,
                n_entries,
                trie_proof,
                leaf_bloom_root,
                leaf_bloom_proof,
                path,
            },
            off,
        ))
    }
}

// ---------------------------------------------------------------------------
// NonMembershipProof
// ---------------------------------------------------------------------------

/// Proof that `key` is absent from a forest (or a tree) over some leaf
/// range the verifier supplies.
///
/// The proof body is a recursive DFS-traversal script — see the
/// "DFS-script primitives" section above for the token layout, with a
/// single label. The verifier replays the traversal via
/// [`verify_ranged_absence`].
///
/// Wire format (all big-endian):
/// ```text
/// key_len     : u16
/// key         : [u8; key_len]
/// script_len  : u32
/// script      : [u8; script_len]
/// ```
///
/// `script` is the concatenation of one root token's worth of bytes per
/// MMR tree, in MMR order (matching `FMNForest::roots`, derived by the
/// verifier from `total_leaves`).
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
// CompressedBloom — a filter's set bits in one of the wire encodings
// ---------------------------------------------------------------------------

/// How a [`CompressedBloom`] encodes a filter's set bits.
///
/// `key_transparency::pick_compression_algo` chooses by density: Elias-Fano
/// over the set positions when the filter is sparse, over the zero
/// positions when it is nearly full, and the raw bit array in between.
/// Wire codes 0–5 are unassigned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CompressionAlgo {
    EliasFano = 6,
    InvertedEliasFano = 7,
    Raw = 8,
    /// Not an encoding: the marker for a filter whose BITS are never read
    /// again, carried with empty `data`.
    ///
    /// Written only by the client state file, for the root of a CLOSED
    /// bucket: nothing above bucket height carries a filter, so once that
    /// root's own filter root is verified no proof and no carry can ever
    /// open it. See `key_transparency::PendingFilter::Sealed`.
    ///
    /// A bundle or a snapshot may NEVER carry it — `decompress_to_indices`
    /// returns `None` — because there it would mean "take my word for this
    /// filter's root", which is the one thing the auditor exists not to do.
    Sealed = 9,
}

impl CompressionAlgo {
    fn from_code(code: u8) -> Option<Self> {
        match code {
            6 => Some(Self::EliasFano),
            7 => Some(Self::InvertedEliasFano),
            8 => Some(Self::Raw),
            9 => Some(Self::Sealed),
            _ => None,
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
                algo: CompressionAlgo::from_code(algo_code)
                    .ok_or_else(|| bad("CompressedBloom: unknown encoding code"))?,
                data: data[off..off + comp_len].to_vec(),
            },
            off + comp_len,
        ))
    }
}

// ---------------------------------------------------------------------------
// LatestProof  =  MembershipProof  +  absence after the entry
// ---------------------------------------------------------------------------

/// Proof that the entry committed in `entry_epoch` is the most recent for
/// `key`.
///
/// 1. A [`MembershipProof`] for the entry leaf; its path fixes the leaf's
///    position `p`, and `entry_epoch` must be `p + 1`.
/// 2. `absence_script`: one absence walk over EVERY forest tree, in MMR
///    order, for `key` over the leaf range `[entry_epoch, head)` — the
///    leaves committed after the entry. The entry's own leaf and
///    everything before it are positional covers.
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

    /// Reading needs `bucket_leaves`: the membership path's level shapes
    /// follow from their heights, not from the bytes.
    pub fn deserialize(
        data: &[u8],
        offset: usize,
        bucket_leaves: u64,
    ) -> Result<(Self, usize), ProofError> {
        let mut off = offset;
        if data.len() < off + 8 {
            return Err(too_short("LatestProof entry_epoch truncated"));
        }
        let entry_epoch = u64::from_be_bytes(data[off..off + 8].try_into().unwrap());
        off += 8;
        let (membership, next) = MembershipProof::deserialize(data, off, bucket_leaves)?;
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
/// 1. Membership of `(key, value)` in tree `tree_index`; the path's side
///    bits give the leaf's position, which must be `entry_epoch − 1`.
/// 2. Absence of `key` over the leaves `[entry_epoch, total_leaves)`,
///    walked over every tree.
#[allow(clippy::too_many_arguments)]
pub fn verify_latest(
    proof: &LatestProof,
    tree_root_hashes: &[[u8; 32]],
    total_leaves: u64,
    running_root: Option<&[u8; 32]>,
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
) -> bool {
    let tree_sizes = tree_sizes_from_total(total_leaves);
    if tree_sizes.len() != tree_root_hashes.len() {
        return false;
    }
    let entry_tree_idx = proof.membership.tree_index as usize;
    if entry_tree_idx >= tree_sizes.len() {
        return false;
    }
    let entry_tree_depth = tree_sizes[entry_tree_idx].trailing_zeros() as usize;
    if proof.membership.path.len() != entry_tree_depth {
        return false;
    }
    let Some(local) = verify_membership_at(
        &proof.membership,
        &tree_root_hashes[entry_tree_idx],
        m,
        k,
        lam,
        bucket_leaves,
    ) else {
        return false;
    };
    let position = global_position(&tree_sizes, entry_tree_idx, local);
    if proof.entry_epoch != position + 1 {
        return false;
    }
    let ranges = [LabelRange::new(&proof.membership.key, proof.entry_epoch, total_leaves)];
    verify_ranged_absence(
        &proof.absence_script,
        &ranges,
        tree_root_hashes,
        total_leaves,
        running_root,
        m,
        k,
        lam,
        bucket_leaves,
    )
}

// ---------------------------------------------------------------------------
// Standalone verifiers
// ---------------------------------------------------------------------------

/// Verify a membership proof against a tree root hash.
pub fn verify_membership(
    proof: &MembershipProof,
    root_hash: &[u8; 32],
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
) -> bool {
    verify_membership_at(proof, root_hash, m, k, lam, bucket_leaves).is_some()
}

/// Verify a membership proof against a tree root hash and return the
/// leaf's index inside that tree.
///
/// Three checks, in order: the entry sits at its keyhash's place in the
/// leaf's trie; the label's k bits are set in the leaf's own filter (the
/// single Bloom opening); and the audited path carries `leaf_digest` to
/// `root_hash`. See the module docs for why the ancestors need no
/// openings of their own.
///
/// Every level must be in the shape its HEIGHT gives it: `bloom_root`
/// present up to bucket height, absent above it. A level in the wrong
/// shape is REJECTED here rather than hashed the other way, which is what
/// keeps a filter out of a height no digest binds (invariant 2 of the
/// module docs).
pub fn verify_membership_at(
    proof: &MembershipProof,
    root_hash: &[u8; 32],
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
) -> Option<u64> {
    // A leaf holds at least the entry being proven.
    if proof.n_entries < 1 {
        return None;
    }
    if bucket_leaves == 0 || !bucket_leaves.is_power_of_two() {
        return None;
    }

    // 1. The entry's place inside the leaf.
    let trie_root = root_from_proof(
        &key_hash(&proof.key),
        Anchor::Entry(&proof.value),
        &proof.trie_proof,
    )?;

    // 2. The label's bits in the leaf's filter (saturation rule is built
    //    into `verify_bloom_multi_proof`).
    #[cfg(feature = "verify-timing")]
    let t_lb = std::time::Instant::now();
    let bloom_ok = verify_bloom_multi_proof(
        &proof.key,
        m,
        k,
        lam,
        &proof.leaf_bloom_root,
        &proof.leaf_bloom_proof,
    );
    #[cfg(feature = "verify-timing")]
    {
        crate::bloom::LEAF_BLOOM_CALLS.with(|c| c.set(c.get() + 1));
        crate::bloom::LEAF_BLOOM_US.with(|c| c.set(c.get() + t_lb.elapsed().as_micros()));
    }
    if !bloom_ok {
        return None;
    }

    // 3. The audited path to the tree root, each level in the form its
    //    height fixes.
    let mut cur = leaf_digest(&trie_root, &proof.leaf_bloom_root, proof.n_entries);
    for (i, level) in proof.path.iter().enumerate() {
        let filtered = level_is_filtered(i, bucket_leaves);
        if filtered != level.bloom_root.is_some() {
            return None;
        }
        let inner = if level.i_am_left {
            h3(&[INNER_HASH_PREFIX], &cur, &level.sibling_hash)
        } else {
            h3(&[INNER_HASH_PREFIX], &level.sibling_hash, &cur)
        };
        cur = match &level.bloom_root {
            Some(br) => h3(&[NODE_PREFIX], &inner, br),
            None => bare_node_digest_from_inner(&inner),
        };
    }
    (&cur == root_hash).then(|| proof.local_index())
}

/// Verify a non-membership proof for a single tree over all its leaves.
pub fn verify_nonmembership(
    proof: &NonMembershipProof,
    root_hash: &[u8; 32],
    tree_size: u64,
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
) -> bool {
    verify_nonmembership_inner(
        proof,
        std::slice::from_ref(root_hash),
        tree_size,
        None,
        // A single tree's root commits no running filter, so the token has
        // nothing to be checked against and must not parse here.
        None,
        m, k, lam,
        bucket_leaves,
    )
}

/// Forest-level single-label absence: `since = None` covers every leaf,
/// `Some(s)` the leaves `[s, total_leaves)` — those committed after the
/// caller last saw head `s`.
#[allow(clippy::too_many_arguments)]
pub fn verify_nonmembership_inner(
    proof: &NonMembershipProof,
    tree_root_hashes: &[[u8; 32]],
    total_leaves: u64,
    since: Option<u64>,
    running_root: Option<&[u8; 32]>,
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
) -> bool {
    let ranges = [LabelRange::new(&proof.key, since.unwrap_or(0), total_leaves)];
    verify_ranged_absence(
        &proof.script,
        &ranges,
        tree_root_hashes,
        total_leaves,
        running_root,
        m,
        k,
        lam,
        bucket_leaves,
    )
}

/// Verify an absence walk over a whole forest for a set of labels, each
/// over its own leaf range.
///
/// The script holds one root token per MMR tree, in MMR order. Tile
/// coverage is structural: the recursive parser visits every leaf position
/// in `[0, total_leaves)` exactly once, and a label is discharged at a node
/// only by a zero bit in that node's committed filter or by that leaf's
/// committed trie. Truncated scripts fail to bottom out at the right depth;
/// doubled covers are impossible by construction.
#[allow(clippy::too_many_arguments)]
pub fn verify_ranged_absence(
    script: &[u8],
    ranges: &[LabelRange],
    tree_root_hashes: &[[u8; 32]],
    total_leaves: u64,
    running_root: Option<&[u8; 32]>,
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
) -> bool {
    if bucket_leaves == 0 || !bucket_leaves.is_power_of_two() {
        return false;
    }
    let tree_sizes = tree_sizes_from_total(total_leaves);
    if tree_sizes.len() != tree_root_hashes.len() {
        return false;
    }
    let mut live: Vec<usize> = (0..ranges.len()).collect();
    let mut cur = ScriptCursor::new(script);
    let mut first_leaf = 0u64;
    // The open bucket is `[open_start, total_leaves)`. Because the bucket
    // size is a power of two, a tree of fewer than `bucket_leaves` leaves
    // lies inside it and every other tree is whole closed buckets — so
    // "size < bucket_leaves" and "inside the open bucket" are the same
    // test, and the open bucket is empty exactly when no such tree exists.
    let open_start = total_leaves & !(bucket_leaves - 1);
    let mut seen_open_bucket = false;
    // Set once the running-filter token has discharged every label that was
    // active in the open bucket: the small trees then need no sub-script.
    let mut open_bucket_discharged = false;

    for (tree_idx, &tree_size) in tree_sizes.iter().enumerate() {
        let in_open_bucket = tree_size < bucket_leaves;
        if in_open_bucket && !seen_open_bucket {
            seen_open_bucket = true;
            match read_running_token(
                &mut cur,
                ranges,
                &live,
                open_start,
                total_leaves,
                running_root,
                m,
                k,
                lam,
            ) {
                // A token was present and accepted. What licenses omitting
                // the open bucket's sub-scripts is that the token covers
                // exactly those positions — so the omission is gated on the
                // token, and on it having left nothing there to discharge.
                Ok(Some(reduced)) => {
                    live = reduced;
                    open_bucket_discharged = !live
                        .iter()
                        .any(|&i| ranges[i].meets(open_start, total_leaves - open_start));
                }
                // No token: nothing covers the open bucket, so its trees are
                // walked as any others would be.
                Ok(None) => {}
                Err(_) => return false,
            }
        }
        if in_open_bucket && open_bucket_discharged {
            first_leaf += tree_size;
            continue;
        }
        let tree_depth = tree_size.trailing_zeros() as usize;
        let root = match verify_ranged_subtree(
            &mut cur, 0, tree_depth, first_leaf, ranges, &live, m, k, lam, bucket_leaves,
        ) {
            Ok(h) => h,
            Err(_) => return false,
        };
        if root != tree_root_hashes[tree_idx] {
            return false;
        }
        first_leaf += tree_size;
    }
    cur.is_at_end()
}

/// Read the optional [`TAG_RUN`] token, if the cursor holds one.
///
/// Returns `Ok(Some(live))` with the labels the token discharged removed,
/// `Ok(None)` when there is no token, and `Err` when there is one and it is
/// not acceptable.
///
/// The token is only ever accepted against the head's own `running_root`,
/// only while the open bucket is non-empty, and only for labels whose range
/// actually meets the open bucket — so it cannot be used to skip a range it
/// does not cover, and it cannot be replayed at a head that committed a
/// different open bucket.
#[allow(clippy::too_many_arguments)]
fn read_running_token(
    cur: &mut ScriptCursor,
    ranges: &[LabelRange],
    live: &[usize],
    open_start: u64,
    total_leaves: u64,
    running_root: Option<&[u8; 32]>,
    m: u32,
    k: u32,
    lam: u32,
) -> Result<Option<Vec<usize>>, ProofError> {
    if cur.peek_byte() != Some(TAG_RUN) {
        return Ok(None);
    }
    cur.read_byte()?;
    // No head here commits a running filter — a single-tree absence proof,
    // say — so there is nothing the token could be checked against and it is
    // refused outright rather than checked against a placeholder.
    let Some(running_root) = running_root else {
        return Err(bad("RUN token where no running filter is committed"));
    };
    // Callers only reach this at the first tree below bucket size, which
    // exists exactly when the open bucket is non-empty; belt and braces,
    // because accepting a token against an empty bucket would mean
    // accepting one whose filter no head commits.
    if total_leaves <= open_start {
        return Err(bad("RUN token with an empty open bucket"));
    }
    // A saturated running filter proves nothing: every bit is set, so no
    // zero-bit proof can exist and a root claiming one is a forgery.
    if *running_root == crate::bloom::saturated_bloom_root(m, lam) {
        return Err(bad("RUN token against a saturated running filter"));
    }
    let open_len = total_leaves - open_start;
    let active_open: Vec<usize> = live
        .iter()
        .copied()
        .filter(|&i| ranges[i].meets(open_start, open_len))
        .collect();
    if active_open.is_empty() {
        return Err(bad("RUN token with no label active in the open bucket"));
    }
    let mask = cur.read_mask(active_open.len())?;
    let mut resolved: Vec<usize> = Vec::new();
    let mut derived: Option<[u8; 32]> = None;
    for (j, &i) in active_open.iter().enumerate() {
        if !mask[j] {
            continue;
        }
        let zp = cur.read_bloom_chunk_proof()?;
        let root = derive_bloom_bit_zero(&ranges[i].key, m, k, lam, &zp)
            .ok_or_else(|| bad("RUN zero proof failed binding"))?;
        match derived {
            None => derived = Some(root),
            Some(r) if r == root => {}
            Some(_) => return Err(bad("RUN zero proofs disagree on the running root")),
        }
        resolved.push(i);
    }
    // A token that resolves nothing is not a shorter proof, it is a
    // different grammar for the same script — refuse it so there is one
    // encoding per statement.
    let Some(derived) = derived else {
        return Err(bad("RUN token resolved no label"));
    };
    if derived != *running_root {
        return Err(bad("RUN token does not open the head's running filter"));
    }
    Ok(Some(live.iter().copied().filter(|i| !resolved.contains(i)).collect()))
}

/// Recursive descent over one subtree of a DFS script; returns the
/// recomputed digest of the node at the cursor.
///
/// `first_leaf` is the position of the subtree's leftmost leaf and `live`
/// the labels not yet resolved above it; the node covers `2^(tree_depth −
/// depth)` leaves. See the layout in the "DFS-script primitives" section.
///
/// A node of more than `bucket_leaves` leaves takes the bare form: no
/// mask, no `bloom_root` slot, and every active label descends.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub fn verify_ranged_subtree(
    cur: &mut ScriptCursor,
    depth: usize,
    tree_depth: usize,
    first_leaf: u64,
    ranges: &[LabelRange],
    live: &[usize],
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
) -> Result<[u8; 32], ProofError> {
    if depth > tree_depth {
        return Err(bad("descent past tree_depth"));
    }
    let size = 1u64 << (tree_depth - depth);
    let at_leaf = depth == tree_depth;
    let active: Vec<usize> = live
        .iter()
        .copied()
        .filter(|&i| ranges[i].meets(first_leaf, size))
        .collect();

    let tag = cur.read_byte()?;
    match (tag, at_leaf) {
        (TAG_NODE, false) | (TAG_LEAF, true) => {}
        (TAG_NODE, true) => return Err(bad("NODE token at leaf depth")),
        (TAG_LEAF, false) => return Err(bad("LEAF token above leaf depth")),
        (other, _) => return Err(ProofError::Deserialize(format!("unknown DFS-script tag {other}"))),
    }

    // Above bucket height the node has NO filter: no mask, no zero
    // proofs, no bloom_root slot, ever. The shape follows from `size`,
    // which is structural, so there is no byte here a prover could set to
    // get a filter read at this height. Every active label descends.
    if !crate::fmn::size_has_filter(size, bucket_leaves) {
        // A bare node is never a leaf: a leaf is size 1, and
        // `bucket_leaves >= 1`.
        debug_assert!(!at_leaf);
        if active.is_empty() {
            let inner = cur.read_32()?;
            return Ok(bare_node_digest_from_inner(&inner));
        }
        let half = size / 2;
        let left = verify_ranged_subtree(
            cur, depth + 1, tree_depth, first_leaf, ranges, &active, m, k, lam, bucket_leaves,
        )?;
        let right = verify_ranged_subtree(
            cur,
            depth + 1,
            tree_depth,
            first_leaf + half,
            ranges,
            &active,
            m,
            k,
            lam,
            bucket_leaves,
        )?;
        let inner = h3(&[INNER_HASH_PREFIX], &left, &right);
        return Ok(bare_node_digest_from_inner(&inner));
    }

    let n_entries = if at_leaf { read_n_entries(cur)? } else { 0 };

    // Labels this node's own filter discharges.
    let mask = if active.is_empty() { Vec::new() } else { cur.read_mask(active.len())? };
    let mut derived_bloom: Option<[u8; 32]> = None;
    let mut remaining: Vec<usize> = Vec::with_capacity(active.len());
    for (j, &i) in active.iter().enumerate() {
        if mask[j] {
            let zp = cur.read_bloom_chunk_proof()?;
            let root = derive_bloom_bit_zero(&ranges[i].key, m, k, lam, &zp)
                .ok_or_else(|| bad("zero proof failed binding"))?;
            match derived_bloom {
                None => derived_bloom = Some(root),
                Some(r) if r == root => {}
                Some(_) => return Err(bad("zero proofs disagree on the bloom root")),
            }
        } else {
            remaining.push(i);
        }
    }
    let bloom_root = match derived_bloom {
        Some(r) => r,
        None => cur.read_32()?,
    };

    if at_leaf {
        // The rest of the active labels answer from the leaf's trie.
        let mut trie_root: Option<[u8; 32]> = None;
        for &i in &remaining {
            let anchor_code = cur.read_byte()?;
            let (nkh, nvh) = match anchor_code {
                TRIE_ANCHOR_EMPTY => ([0u8; 32], [0u8; 32]),
                TRIE_ANCHOR_NEIGHBOUR => (cur.read_32()?, cur.read_32()?),
                other => {
                    return Err(ProofError::Deserialize(format!(
                        "unknown LEAF anchor code {other}"
                    )))
                }
            };
            let tp = cur.read_trie_proof()?;
            let anchor = match anchor_code {
                TRIE_ANCHOR_EMPTY => Anchor::Empty,
                _ => Anchor::Neighbour { keyhash: &nkh, value_hash: &nvh },
            };
            let root = root_from_proof(&key_hash(&ranges[i].key), anchor, &tp)
                .ok_or_else(|| bad("LEAF absence proof malformed"))?;
            match trie_root {
                None => trie_root = Some(root),
                Some(r) if r == root => {}
                Some(_) => return Err(bad("trie proofs disagree on the trie root")),
            }
        }
        let trie_root = match trie_root {
            Some(r) => r,
            None => cur.read_32()?,
        };
        return Ok(leaf_digest(&trie_root, &bloom_root, n_entries));
    }

    if remaining.is_empty() {
        let inner = cur.read_32()?;
        return Ok(h3(&[NODE_PREFIX], &inner, &bloom_root));
    }
    let half = size / 2;
    let left = verify_ranged_subtree(
        cur, depth + 1, tree_depth, first_leaf, ranges, &remaining, m, k, lam, bucket_leaves,
    )?;
    let right = verify_ranged_subtree(
        cur,
        depth + 1,
        tree_depth,
        first_leaf + half,
        ranges,
        &remaining,
        m,
        k,
        lam,
        bucket_leaves,
    )?;
    let inner = h3(&[INNER_HASH_PREFIX], &left, &right);
    Ok(h3(&[NODE_PREFIX], &inner, &bloom_root))
}

/// The `n_entries` field every leaf token carries. A leaf holds at least
/// one entry — it exists because a batch put entries in it.
fn read_n_entries(cur: &mut ScriptCursor) -> Result<u32, ProofError> {
    let n = cur.read_u32()?;
    if n < 1 {
        return Err(bad("leaf with zero entries"));
    }
    Ok(n)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Read a u16-length-prefixed byte slice and advance `*off`.
fn read_len_prefixed_u16(data: &[u8], off: &mut usize) -> Result<Vec<u8>, ProofError> {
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
    use crate::bloom::SimpleBloom;
    use crate::trie::EntryTrie;

    /// Leaves per bucket for the hand-built trees here: 2, so a
    /// two-leaf tree's root is exactly the bucket root and carries a
    /// filter — the shape these scripts are written by hand against.
    const L: u64 = 2;

    /// A one-entry leaf's parts: its trie, its filter, and the proof
    /// material a membership proof carries for it.
    fn leaf_parts(
        key: &[u8],
        value: &[u8],
        m: u32,
        k: u32,
        lam: u32,
    ) -> (EntryTrie, TrieProof, [u8; 32], BloomMultiProof) {
        let trie = EntryTrie::build(vec![(key.to_vec(), value.to_vec())]).unwrap();
        let tp = trie.prove_membership(0);
        let mut bf = SimpleBloom::new(m, k, lam);
        bf.add(key);
        let proof = bf.prove_bit_set_multi(key).unwrap();
        (trie, tp, bf.merkleize(), proof)
    }

    /// The running-filter token, byte by byte: what it must accept and
    /// every way it must be refused.
    ///
    /// Hand-built rather than taken from the prover so that each rejection
    /// is reached for the stated reason. The tree here has two leaves and
    /// the bucket is four, so the whole tree lies inside the OPEN bucket
    /// and the token covers exactly it — which is what lets the tree's
    /// sub-script be omitted entirely.
    #[test]
    fn running_token_matrix() {
        const BL: u64 = 4;
        let (m, k, lam) = (10u32, 2u32, 64u32);
        let (trie_a, _, bloom_a, _) = leaf_parts(b"alice", b"pk_a", m, k, lam);
        let (trie_b, _, bloom_b, _) = leaf_parts(b"bob", b"pk_b", m, k, lam);
        let leaf_a = leaf_digest(&trie_a.root(), &bloom_a, 1);
        let leaf_b = leaf_digest(&trie_b.root(), &bloom_b, 1);
        let inner = h3(&[INNER_HASH_PREFIX], &leaf_a, &leaf_b);
        // The running filter over the open bucket is the OR of its leaves'
        // filters, which for this two-leaf bucket is also the tree's own.
        let mut running = SimpleBloom::new(m, k, lam);
        running.add(b"alice");
        running.add(b"bob");
        let running_root = running.merkleize();
        let root = h3(&[NODE_PREFIX], &inner, &running_root);

        let absent = (0u32..)
            .map(|i| format!("nobody{i}").into_bytes())
            .find(|key| running.check_and_prove_zero(key).is_some())
            .unwrap();
        let zp = running.check_and_prove_zero(&absent).unwrap();

        // The token alone IS the whole script: one opening discharges the
        // label over the open bucket, and the tree's root comes from the
        // head's own list.
        let token = {
            let mut w = ScriptWriter::new();
            w.emit_tag(TAG_RUN);
            w.emit_mask(&[true]);
            w.emit_zero_proof(&zp);
            w.into_bytes()
        };
        let ranges = [LabelRange::new(&absent, 0, 2)];
        let ok = |script: &[u8], ranges: &[LabelRange], rr: Option<&[u8; 32]>, total: u64| {
            verify_ranged_absence(script, ranges, &[root], total, rr, m, k, lam, BL)
        };
        assert!(ok(&token, &ranges, Some(&running_root), 2), "a well-formed token must verify");

        // Against a running root the head does not commit.
        let mut wrong = running_root;
        wrong[0] ^= 1;
        assert!(!ok(&token, &ranges, Some(&wrong), 2), "token accepted against a foreign root");

        // Where no running filter is committed at all.
        assert!(!ok(&token, &ranges, None, 2), "token accepted with nothing to check it against");

        // A saturated running filter has no zero bit, so a proof of one is a
        // forgery whatever it derives.
        let sat = crate::bloom::saturated_bloom_root(m, lam);
        assert!(!ok(&token, &ranges, Some(&sat), 2), "token accepted against a saturated filter");

        // For a label whose range does not meet the open bucket.
        let elsewhere = [LabelRange::new(&absent, 2, 2)];
        assert!(
            !ok(&token, &elsewhere, Some(&running_root), 2),
            "token accepted for a label it does not cover"
        );

        // popcount 0: a token that discharges nothing is not a shorter
        // proof, it is a second encoding of the same statement.
        let empty_mask = {
            let mut w = ScriptWriter::new();
            w.emit_tag(TAG_RUN);
            w.emit_mask(&[false]);
            w.into_bytes()
        };
        assert!(!ok(&empty_mask, &ranges, Some(&running_root), 2), "empty token accepted");

        // A zero proof for a DIFFERENT label does not bind: it derives some
        // root, but not one that is both this label's and the head's.
        let other = (0u32..)
            .map(|i| format!("stranger{i}").into_bytes())
            .find(|key| {
                running.check_and_prove_zero(key).is_some()
                    && crate::bloom::bloom_hashes(key, m, k)
                        != crate::bloom::bloom_hashes(&absent, m, k)
            })
            .unwrap();
        let other_token = {
            let mut w = ScriptWriter::new();
            w.emit_tag(TAG_RUN);
            w.emit_mask(&[true]);
            w.emit_zero_proof(&running.check_and_prove_zero(&other).unwrap());
            w.into_bytes()
        };
        assert!(
            !ok(&other_token, &ranges, Some(&running_root), 2),
            "a zero proof for another label discharged this one"
        );

        // Truncation anywhere in the token is a parse failure, and trailing
        // bytes after it are refused rather than ignored.
        for cut in 1..token.len() {
            assert!(!ok(&token[..cut], &ranges, Some(&running_root), 2), "truncated at {cut}");
        }
        let mut trailing = token.clone();
        trailing.push(0);
        assert!(!ok(&trailing, &ranges, Some(&running_root), 2), "trailing byte accepted");

        // With an EMPTY open bucket there is no tree below bucket size, so
        // the token's position never comes: a script starting with one is
        // read as a tree token and rejected as an unknown tag. (The explicit
        // `head % L == 0` check inside the token reader is unreachable for
        // that reason — a power-of-two bucket cannot leave a small tree at a
        // boundary — and is kept as a guard, not as the check that fires.)
        let at_boundary = h3(&[NODE_PREFIX], &inner, &running_root);
        assert!(
            !verify_ranged_absence(
                &token,
                &[LabelRange::new(&absent, 0, 2)],
                &[at_boundary],
                2,
                Some(&running_root),
                m,
                k,
                lam,
                2,
            ),
            "token accepted where the bucket closes exactly at the tree"
        );
    }

    #[test]
    fn positions_from_tree_sizes() {
        assert_eq!(tree_sizes_from_total(11), vec![8, 2, 1]);
        let sizes = tree_sizes_from_total(11);
        assert_eq!(global_position(&sizes, 0, 5), 5);
        assert_eq!(global_position(&sizes, 1, 1), 9);
        assert_eq!(global_position(&sizes, 2, 0), 10);
        assert_eq!(locate_position(&sizes, 9), Some((1, 1)));
        assert_eq!(locate_position(&sizes, 10), Some((2, 0)));
        assert_eq!(locate_position(&sizes, 11), None);
    }

    #[test]
    fn masks_round_trip_and_reject_padding() {
        let mut w = ScriptWriter::new();
        let bits = [true, false, false, true, true, false, false, false, true];
        w.emit_mask(&bits);
        let bytes = w.into_bytes();
        assert_eq!(bytes.len(), 2);
        let mut cur = ScriptCursor::new(&bytes);
        assert_eq!(cur.read_mask(9).unwrap(), bits);
        assert!(cur.is_at_end());
        let mut padded = bytes.clone();
        padded[1] |= 0x80;
        assert!(ScriptCursor::new(&padded).read_mask(9).is_err());
    }

    /// Both level shapes round-trip, and each is read under the
    /// `filtered` flag its HEIGHT would give it — never under a tag in the
    /// bytes. Reading one shape as the other must not silently succeed.
    #[test]
    fn test_membership_level_roundtrip() {
        let filtered = MembershipLevel {
            sibling_hash: [0x11; 32],
            i_am_left: true,
            bloom_root: Some([0x33; 32]),
        };
        let bytes = filtered.serialize();
        assert_eq!(bytes.len(), MEMBERSHIP_LEVEL_BYTES);
        let (decoded, off) = MembershipLevel::deserialize(&bytes, 0, true).unwrap();
        assert_eq!(off, bytes.len());
        assert_eq!(filtered, decoded);

        let bare = MembershipLevel {
            sibling_hash: [0x11; 32],
            i_am_left: true,
            bloom_root: None,
        };
        let bare_bytes = bare.serialize();
        assert_eq!(bare_bytes.len(), BARE_MEMBERSHIP_LEVEL_BYTES);
        let (decoded, off) = MembershipLevel::deserialize(&bare_bytes, 0, false).unwrap();
        assert_eq!(off, bare_bytes.len());
        assert_eq!(bare, decoded);

        // The bare encoding is a prefix of the filtered one, so reading it
        // as filtered must run out of bytes rather than inventing a root.
        assert!(MembershipLevel::deserialize(&bare_bytes, 0, true).is_err());
        // And reading a filtered level as bare consumes only 33 bytes,
        // leaving the rest — which is why the caller derives `filtered`
        // from the height and the proof's total length is checked.
        let (short, off) = MembershipLevel::deserialize(&bytes, 0, false).unwrap();
        assert_eq!(off, BARE_MEMBERSHIP_LEVEL_BYTES);
        assert_eq!(short.bloom_root, None);
    }

    /// Which levels are filtered follows from the bucket height alone.
    #[test]
    fn level_shapes_follow_from_bucket_height() {
        // b = 2: levels 0 and 1 produce nodes of 2 and 4 leaves (filtered);
        // level 2 produces 8 leaves (bare).
        assert!(level_is_filtered(0, 4));
        assert!(level_is_filtered(1, 4));
        assert!(!level_is_filtered(2, 4));
        // b = 0: only the leaf itself has a filter, every level is bare.
        assert!(!level_is_filtered(0, 1));
    }

    #[test]
    fn test_membership_proof_roundtrip() {
        let (_, trie_proof, leaf_bloom_root, leaf_bloom_proof) =
            leaf_parts(b"alice", b"pk_alice", 10, 2, 64);

        let level = MembershipLevel {
            sibling_hash: [0x22; 32],
            i_am_left: false,
            bloom_root: Some([0x44; 32]),
        };
        let proof = MembershipProof {
            key: b"alice".to_vec(),
            value: b"pk_alice".to_vec(),
            tree_index: 3,
            n_entries: 1,
            trie_proof,
            leaf_bloom_root,
            leaf_bloom_proof,
            path: vec![level],
        };
        assert_eq!(proof.local_index(), 1);
        let bytes = proof.serialize();
        let (decoded, off) = MembershipProof::deserialize(&bytes, 0, L).unwrap();
        assert_eq!(off, bytes.len());
        assert_eq!(proof, decoded);
    }

    #[test]
    fn test_nonmembership_proof_roundtrip() {
        let nm = NonMembershipProof {
            key: b"charlie".to_vec(),
            script: vec![TAG_NODE, 1, 2, 3],
        };
        let bytes = nm.serialize();
        let (decoded, off) = NonMembershipProof::deserialize(&bytes, 0).unwrap();
        assert_eq!(off, bytes.len());
        assert_eq!(nm, decoded);
    }

    #[test]
    fn test_latest_proof_roundtrip() {
        let (_, trie_proof, leaf_bloom_root, leaf_bloom_proof) =
            leaf_parts(b"alice", b"pk_alice", 10, 2, 64);
        let lp = LatestProof {
            entry_epoch: 5,
            membership: MembershipProof {
                key: b"alice".to_vec(),
                value: b"pk_alice".to_vec(),
                tree_index: 0,
                n_entries: 1,
                trie_proof,
                leaf_bloom_root,
                leaf_bloom_proof,
                path: vec![],
            },
            absence_script: vec![0xDE, 0xAD, 0xBE, 0xEF],
        };
        let bytes = lp.serialize();
        let (decoded, off) = LatestProof::deserialize(&bytes, 0, L).unwrap();
        assert_eq!(off, bytes.len());
        assert_eq!(lp, decoded);
    }

    #[test]
    fn test_verify_membership_single_leaf() {
        let (m, k, lam) = (10u32, 2u32, 64u32);
        let key = b"alice";
        let val = b"pk_alice";

        let (trie, trie_proof, leaf_bloom_root, leaf_bloom_proof) =
            leaf_parts(key, val, m, k, lam);
        let root_hash = leaf_digest(&trie.root(), &leaf_bloom_root, 1);

        // A single-leaf tree has no path levels
        let proof = MembershipProof {
            key: key.to_vec(),
            value: val.to_vec(),
            tree_index: 0,
            n_entries: 1,
            trie_proof,
            leaf_bloom_root,
            leaf_bloom_proof,
            path: vec![],
        };

        assert_eq!(verify_membership_at(&proof, &root_hash, m, k, lam, L), Some(0));

        let bad_value = MembershipProof { value: b"wrong".to_vec(), ..proof.clone() };
        assert!(!verify_membership(&bad_value, &root_hash, m, k, lam, L));

        let bad_count = MembershipProof { n_entries: 2, ..proof.clone() };
        assert!(!verify_membership(&bad_count, &root_hash, m, k, lam, L));
        let no_entries = MembershipProof { n_entries: 0, ..proof.clone() };
        assert!(!verify_membership(&no_entries, &root_hash, m, k, lam, L));

        let mut other = SimpleBloom::new(m, k, lam);
        other.add(b"bob");
        let bad_bloom =
            MembershipProof { leaf_bloom_root: other.merkleize(), ..proof.clone() };
        assert!(!verify_membership(&bad_bloom, &root_hash, m, k, lam, L));
    }

    /// A hand-built two-leaf tree: the positional walk resolves a label
    /// by a zero bit at the root, by trie proofs at the leaves, or covers
    /// a leaf outside the range with nothing but its digest parts.
    #[test]
    fn ranged_walk_over_a_two_leaf_tree() {
        let (m, k, lam) = (10u32, 2u32, 64u32);
        let (trie_a, _, bloom_a, _) = leaf_parts(b"alice", b"pk_a", m, k, lam);
        let (trie_b, _, bloom_b, _) = leaf_parts(b"bob", b"pk_b", m, k, lam);
        let leaf_a = leaf_digest(&trie_a.root(), &bloom_a, 1);
        let leaf_b = leaf_digest(&trie_b.root(), &bloom_b, 1);
        let mut bf = SimpleBloom::new(m, k, lam);
        bf.add(b"alice");
        bf.add(b"bob");
        let root_bloom = bf.merkleize();
        let inner = h3(&[INNER_HASH_PREFIX], &leaf_a, &leaf_b);
        let root = h3(&[NODE_PREFIX], &inner, &root_bloom);

        // A label the root filter rejects: one zero proof at the root.
        let absent = (0u32..)
            .map(|i| format!("nobody{i}").into_bytes())
            .find(|key| bf.check_and_prove_zero(key).is_some())
            .unwrap();
        let zp = bf.check_and_prove_zero(&absent).unwrap();
        let mut w = ScriptWriter::new();
        w.emit_tag(TAG_NODE);
        w.emit_mask(&[true]);
        w.emit_zero_proof(&zp);
        w.emit_32(&inner);
        let script = w.into_bytes();
        let ranges = [LabelRange::new(&absent, 0, 2)];
        assert!(verify_ranged_absence(&script, &ranges, &[root], 2, None, m, k, lam, L));
        // Wrong label: the zero proof does not bind.
        let other = [LabelRange::new(b"someone-else", 0, 2)];
        assert!(!verify_ranged_absence(&script, &other, &[root], 2, None, m, k, lam, L));
        // An empty range makes the root a pure cover: mask absent.
        let mut w = ScriptWriter::new();
        w.emit_tag(TAG_NODE);
        w.emit_32(&root_bloom);
        w.emit_32(&inner);
        let cover = w.into_bytes();
        assert!(verify_ranged_absence(&cover, &[LabelRange::new(&absent, 2, 2)], &[root], 2, None, m, k, lam, L));
        assert!(!verify_ranged_absence(&cover, &ranges, &[root], 2, None, m, k, lam, L));

        // "bob" over [1, 2): leaf A is out of range (pure cover), leaf B
        // holds bob — no admissible token, so a trie proof for a label
        // that IS present cannot be built; over [0, 1) instead: leaf A's
        // filter has a zero bit for bob or its trie answers.
        let ranges = [LabelRange::new(b"bob", 0, 1)];
        let mut w = ScriptWriter::new();
        w.emit_tag(TAG_NODE);
        // Root filter contains bob: not resolved here, descend.
        w.emit_mask(&[false]);
        w.emit_32(&root_bloom);
        // Leaf A: bob active.
        w.emit_tag(TAG_LEAF);
        w.emit_u32(1);
        let mut bfa = SimpleBloom::new(m, k, lam);
        bfa.add(b"alice");
        match bfa.check_and_prove_zero(b"bob") {
            Some(zp) => {
                w.emit_mask(&[true]);
                w.emit_zero_proof(&zp);
                w.emit_32(&trie_a.root());
            }
            None => {
                w.emit_mask(&[false]);
                w.emit_32(&bloom_a);
                let (kind, tp) = trie_a.prove_absent(&key_hash(b"bob")).unwrap();
                match kind {
                    crate::trie::Absence::Empty => w.emit_trie_absence(None, &tp),
                    crate::trie::Absence::Neighbour(i) => {
                        w.emit_trie_absence(Some((trie_a.keyhash(i), &trie_a.value_hash(i))), &tp)
                    }
                }
            }
        }
        // Leaf B: out of range — digest parts only.
        w.emit_tag(TAG_LEAF);
        w.emit_u32(1);
        w.emit_32(&bloom_b);
        w.emit_32(&trie_b.root());
        let script = w.into_bytes();
        assert!(verify_ranged_absence(&script, &ranges, &[root], 2, None, m, k, lam, L));
        // The same script cannot pass for a range that reaches leaf B.
        let wider = [LabelRange::new(b"bob", 0, 2)];
        assert!(!verify_ranged_absence(&script, &wider, &[root], 2, None, m, k, lam, L));
    }
}
