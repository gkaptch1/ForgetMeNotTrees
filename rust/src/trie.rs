//! Label-addressed entry trie: the interior of an FMN leaf.
//!
//! An FMN leaf holds the entries of one epoch batch (or a bounded slice of
//! one). Inside the leaf, entries live in a sparse Merkle prefix tree (the
//! CONIKS / IETF KEYTRANS prefix tree) keyed by
//! `keyhash = blake3(TRIE_KEY_PREFIX ‖ label)` so that an entry's position is
//! fixed by its label: the server cannot hide an entry by misplacing it, and
//! non-membership inside a leaf is an ordinary trie proof.
//!
//! # Shape (canonical, deterministic)
//!
//! Depth 0 is the root; bit `d` of the keyhash (MSB first, `0` = left) chooses
//! the child at depth `d`. Over the sorted keyhashes, `build(lo, hi, depth)`:
//!
//! * one entry → the **entry node** sits at `depth` (its hash is used
//!   directly as the child of the branch above it);
//! * otherwise an **inner node** whose children are built recursively at
//!   `depth + 1`, an absent half being the **empty subtree** of height
//!   `255 − depth`.
//!
//! So a lone entry is hoisted to the shallowest depth that distinguishes it,
//! as in CONIKS and KEYTRANS; chains above a branch point are not compressed,
//! so this is not a Patricia trie. This is the Merkle prefix tree of CONIKS
//! (Melara et al., USENIX Security 2015) and the "prefix tree" of the IETF
//! `draft-ietf-keytrans-protocol`.
//!
//! Hashing mirrors the sparse Bloom Merklization in `bloom.rs` (height-tagged
//! constants for empty subtrees, domain-separated leaf/inner hashes):
//!
//! ```text
//! entry(kh, value)  = blake3(TRIE_LEAF_PREFIX  ‖ kh ‖ value)
//! inner(l, r)       = blake3(TRIE_INNER_PREFIX ‖ l ‖ r)
//! empty(height)     = blake3(TRIE_EMPTY_PREFIX ‖ height:u32 BE)
//! ```
//!
//! # Proofs
//!
//! A [`TrieProof`] names the depth of its anchor (an entry node, an empty
//! subtree, or a *neighbour* entry on the query's path), a 32-byte bitmap with
//! bit `d` set iff the sibling consumed while rebuilding the node at depth `d`
//! is non-empty, and only those non-empty siblings (deepest first). The
//! verifier ([`root_from_proof`]) rebuilds the root from the anchor upwards,
//! substituting `empty(255 − d)` wherever the bitmap bit is clear. Domain
//! separation guarantees an inner node can never pose as a neighbour entry, so
//! a neighbour reveal really does bottom out the query's path.
//!
//! Expected size: `37 + 32 · (log₂ C + ~1)` bytes for a leaf of `C` entries.
//!
//! # Trie tops
//!
//! A durable store keeps the top `d` levels of every leaf's trie as a
//! [`TrieTop`] so a prover never rebuilds a whole leaf: it walks the stored
//! levels (re-hashing them against the leaf's committed root), rebuilds only
//! the sub-trie under the key's `d`-bit prefix with
//! [`EntryTrie::build_at_depth`], and composes the two halves into the same
//! [`TrieProof`] a full walk would produce — depths are absolute everywhere,
//! and only empty subtrees are height-tagged, so the halves simply union.

use std::sync::OnceLock;

use crate::{h2, h3, TRIE_EMPTY_PREFIX, TRIE_INNER_PREFIX, TRIE_KEY_PREFIX, TRIE_LEAF_PREFIX};

/// Keyhashes are 256 bits, so depths run `0..=256`.
pub const KEY_BITS: u32 = 256;

// ---------------------------------------------------------------------------
// Hash primitives
// ---------------------------------------------------------------------------

/// The trie key of a label.
#[inline]
pub fn key_hash(label: &[u8]) -> [u8; 32] {
    h2(&[TRIE_KEY_PREFIX], label)
}

/// The committed hash of a value: what an entry node binds instead of the
/// value itself, so a neighbour reveal discloses no public key.
#[inline]
pub fn value_hash(value: &[u8]) -> [u8; 32] {
    h2(&[crate::VALUE_PREFIX], value)
}

/// Hash of an entry node from its value.
#[inline]
pub fn entry_hash(keyhash: &[u8; 32], value: &[u8]) -> [u8; 32] {
    entry_hash_vh(keyhash, &value_hash(value))
}

/// Hash of an entry node from its value's hash.
#[inline]
pub fn entry_hash_vh(keyhash: &[u8; 32], vh: &[u8; 32]) -> [u8; 32] {
    h3(&[TRIE_LEAF_PREFIX], keyhash, vh)
}

/// Hash of an inner node from its two children.
#[inline]
pub fn inner_hash(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    h3(&[TRIE_INNER_PREFIX], left, right)
}

static EMPTY_TABLE: OnceLock<[[u8; 32]; KEY_BITS as usize + 1]> = OnceLock::new();

/// Canonical hash of an empty subtree of the given height (`0..=256`).
///
/// A node at depth `d` has height `256 − d`; the empty sibling consumed while
/// rebuilding the node at depth `d` therefore has height `255 − d`. Heights
/// past the table only arrive from malformed proofs; the formula is the
/// definition, so they are computed rather than indexed (never a panic).
pub fn empty_hash(height: u32) -> [u8; 32] {
    let table = EMPTY_TABLE.get_or_init(|| {
        let mut arr = [[0u8; 32]; KEY_BITS as usize + 1];
        for (h, slot) in arr.iter_mut().enumerate() {
            *slot = h2(&[TRIE_EMPTY_PREFIX], &(h as u32).to_be_bytes());
        }
        arr
    });
    match table.get(height as usize) {
        Some(h) => *h,
        None => h2(&[TRIE_EMPTY_PREFIX], &height.to_be_bytes()),
    }
}

/// Bit `d` of a keyhash, MSB first. `d < 256`.
#[inline]
pub fn key_bit(keyhash: &[u8; 32], d: usize) -> bool {
    (keyhash[d / 8] >> (7 - (d % 8))) & 1 == 1
}

/// Do two keyhashes agree on their first `d` bits?
pub(crate) fn same_prefix(a: &[u8; 32], b: &[u8; 32], d: usize) -> bool {
    let full = d / 8;
    if a[..full] != b[..full] {
        return false;
    }
    let rem = d % 8;
    if rem == 0 {
        return true;
    }
    let mask = 0xFFu8 << (8 - rem);
    (a[full] & mask) == (b[full] & mask)
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum TrieError {
    #[error("duplicate keyhash in trie build")]
    DuplicateKey,
    #[error("entry is present at index {0}")]
    Present(usize),
    #[error("trie has no entries")]
    Empty,
    #[error("trie proof deserialization: {0}")]
    Deserialize(String),
    /// A persisted [`TrieTop`] that does not hash back to its leaf's root,
    /// or a sub-trie that does not hash to its frontier slot.
    #[error("trie top corrupt: {0}")]
    Corrupt(String),
}

// ---------------------------------------------------------------------------
// Proof
// ---------------------------------------------------------------------------

/// Path evidence from an anchor node up to the trie root.
///
/// Wire format (big-endian):
/// ```text
/// anchor_depth : u16          (0..=256)
/// bitmap       : [u8; 32]     bit d set ⇔ the sibling consumed at depth d is non-empty
/// n_sib        : u16          == popcount(bitmap)
/// siblings     : [u8; 32] × n_sib, deepest first
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrieProof {
    pub anchor_depth: u16,
    pub bitmap: [u8; 32],
    pub siblings: Vec<[u8; 32]>,
}

impl TrieProof {
    /// Is bitmap bit `d` set?
    #[inline]
    pub fn has_sibling(&self, d: usize) -> bool {
        key_bit(&self.bitmap, d)
    }

    pub fn serialized_len(&self) -> usize {
        2 + 32 + 2 + 32 * self.siblings.len()
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.serialized_len());
        buf.extend_from_slice(&self.anchor_depth.to_be_bytes());
        buf.extend_from_slice(&self.bitmap);
        buf.extend_from_slice(&(self.siblings.len() as u16).to_be_bytes());
        for s in &self.siblings {
            buf.extend_from_slice(s);
        }
        buf
    }

    /// Deserialize from `data[offset..]`; returns `(proof, new_offset)`.
    pub fn deserialize(data: &[u8], offset: usize) -> Result<(Self, usize), TrieError> {
        let short = |what: &str| TrieError::Deserialize(format!("{what} truncated"));
        if data.len() < offset + 36 {
            return Err(short("TrieProof header"));
        }
        let anchor_depth = u16::from_be_bytes(data[offset..offset + 2].try_into().unwrap());
        let bitmap: [u8; 32] = data[offset + 2..offset + 34].try_into().unwrap();
        let n_sib = u16::from_be_bytes(data[offset + 34..offset + 36].try_into().unwrap()) as usize;
        let mut off = offset + 36;
        if data.len() < off + 32 * n_sib {
            return Err(short("TrieProof siblings"));
        }
        let mut siblings = Vec::with_capacity(n_sib);
        for _ in 0..n_sib {
            siblings.push(data[off..off + 32].try_into().unwrap());
            off += 32;
        }
        Ok((TrieProof { anchor_depth, bitmap, siblings }, off))
    }
}

/// What a [`TrieProof`] is anchored on.
#[derive(Debug, Clone, Copy)]
pub enum Anchor<'a> {
    /// The query's own entry node, with its value (membership).
    Entry(&'a [u8]),
    /// An empty subtree on the query's path (non-membership).
    Empty,
    /// A different entry sitting on the query's path (non-membership). Its
    /// keyhash must differ from the query's and agree with it on the first
    /// `anchor_depth` bits. Only the neighbour's value HASH is revealed.
    Neighbour { keyhash: &'a [u8; 32], value_hash: &'a [u8; 32] },
}

/// Rebuild the trie root implied by `proof` for the query `keyhash`.
///
/// Returns `None` for a malformed proof (anchor past depth 256, bitmap bits
/// at or beyond the anchor, sibling count mismatch, a neighbour that is the
/// query itself or is off the query's path). A well-formed proof always
/// yields *some* root; the caller compares it with the committed one.
pub fn root_from_proof(keyhash: &[u8; 32], anchor: Anchor, proof: &TrieProof) -> Option<[u8; 32]> {
    let d = proof.anchor_depth as usize;
    if d > KEY_BITS as usize {
        return None;
    }
    // No siblings at or beyond the anchor.
    for bit in d..KEY_BITS as usize {
        if key_bit(&proof.bitmap, bit) {
            return None;
        }
    }
    let popcount: u32 = proof.bitmap.iter().map(|b| b.count_ones()).sum();
    if popcount as usize != proof.siblings.len() {
        return None;
    }
    let mut cur = match anchor {
        Anchor::Entry(value) => entry_hash(keyhash, value),
        Anchor::Empty => empty_hash(KEY_BITS - d as u32),
        Anchor::Neighbour { keyhash: other, value_hash: vh } => {
            if other == keyhash || !same_prefix(other, keyhash, d) {
                return None;
            }
            entry_hash_vh(other, vh)
        }
    };
    let mut next = 0usize;
    for depth in (0..d).rev() {
        let sib = if proof.has_sibling(depth) {
            let s = proof.siblings[next];
            next += 1;
            s
        } else {
            empty_hash(KEY_BITS - 1 - depth as u32)
        };
        cur = if key_bit(keyhash, depth) { inner_hash(&sib, &cur) } else { inner_hash(&cur, &sib) };
    }
    Some(cur)
}

// ---------------------------------------------------------------------------
// Trie
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Child {
    Empty,
    Entry(u32),
    Inner(u32),
}

#[derive(Debug, Clone)]
struct Inner {
    left: Child,
    right: Child,
    hash: [u8; 32],
}

/// How a non-membership walk bottomed out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Absence {
    /// The query's path reached an empty subtree.
    Empty,
    /// The query's path reached a different entry (trie index).
    Neighbour(usize),
}

/// The entries of one FMN leaf, in keyhash order, with their prefix tree.
#[derive(Debug, Clone)]
pub struct EntryTrie {
    keyhashes: Vec<[u8; 32]>,
    labels: Vec<Vec<u8>>,
    values: Vec<Vec<u8>>,
    entry_hashes: Vec<[u8; 32]>,
    inners: Vec<Inner>,
    root_child: Child,
    root: [u8; 32],
    /// Depth of this trie's root: 0 for a whole leaf, `d` for the subtree
    /// under a [`TrieTop`] frontier slot. Every depth inside is absolute.
    base_depth: u32,
}

impl EntryTrie {
    /// Build the canonical trie over `(label, value)` entries. Labels must be
    /// distinct (equal keyhashes are rejected); order of input is irrelevant.
    pub fn build(entries: Vec<(Vec<u8>, Vec<u8>)>) -> Result<Self, TrieError> {
        Self::build_at_depth(entries, 0)
    }

    /// Build the canonical subtree that sits at `base_depth`, over entries
    /// that all share their first `base_depth` keyhash bits — the trie a
    /// [`TrieTop`] frontier slot covers. Bits below `base_depth` are never
    /// examined, and only empty subtrees are height-tagged, so the hashes
    /// (and proofs, whose bitmap bits are absolute depths) are exactly those
    /// of the same subtree inside the whole leaf's trie.
    pub fn build_at_depth(
        entries: Vec<(Vec<u8>, Vec<u8>)>,
        base_depth: u32,
    ) -> Result<Self, TrieError> {
        if entries.is_empty() {
            return Err(TrieError::Empty);
        }
        if base_depth > KEY_BITS || (entries.len() > 1 && base_depth == KEY_BITS) {
            return Err(TrieError::Corrupt(format!(
                "{} entries cannot form a subtree at depth {base_depth}",
                entries.len()
            )));
        }
        let mut items: Vec<([u8; 32], Vec<u8>, Vec<u8>)> = entries
            .into_iter()
            .map(|(label, value)| (key_hash(&label), label, value))
            .collect();
        items.sort_by(|a, b| a.0.cmp(&b.0));
        for w in items.windows(2) {
            if w[0].0 == w[1].0 {
                return Err(TrieError::DuplicateKey);
            }
        }
        let n = items.len();
        let mut keyhashes = Vec::with_capacity(n);
        let mut labels = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);
        let mut entry_hashes = Vec::with_capacity(n);
        for (kh, label, value) in items {
            entry_hashes.push(entry_hash(&kh, &value));
            keyhashes.push(kh);
            labels.push(label);
            values.push(value);
        }
        let mut trie = EntryTrie {
            keyhashes,
            labels,
            values,
            entry_hashes,
            inners: Vec::with_capacity(2 * n),
            root_child: Child::Empty,
            root: empty_hash(KEY_BITS),
            base_depth,
        };
        trie.root_child = trie.build_range(0, n, base_depth as usize);
        trie.root = trie.child_hash(trie.root_child, base_depth as usize);
        Ok(trie)
    }

    /// Recursive canonical construction over the sorted range `[lo, hi)`,
    /// whose node sits at `depth`. Inner nodes are pushed in post-order.
    fn build_range(&mut self, lo: usize, hi: usize, depth: usize) -> Child {
        debug_assert!(hi > lo);
        if hi - lo == 1 {
            return Child::Entry(lo as u32);
        }
        debug_assert!(depth < KEY_BITS as usize, "distinct keyhashes diverge within 256 bits");
        let mid = lo + self.keyhashes[lo..hi].partition_point(|kh| !key_bit(kh, depth));
        let left = if mid > lo { self.build_range(lo, mid, depth + 1) } else { Child::Empty };
        let right = if hi > mid { self.build_range(mid, hi, depth + 1) } else { Child::Empty };
        let hash = inner_hash(&self.child_hash(left, depth + 1), &self.child_hash(right, depth + 1));
        self.inners.push(Inner { left, right, hash });
        Child::Inner((self.inners.len() - 1) as u32)
    }

    /// Hash of a child that sits at `depth`.
    #[inline]
    fn child_hash(&self, child: Child, depth: usize) -> [u8; 32] {
        match child {
            Child::Empty => empty_hash(KEY_BITS - depth as u32),
            Child::Entry(i) => self.entry_hashes[i as usize],
            Child::Inner(i) => self.inners[i as usize].hash,
        }
    }

    pub fn root(&self) -> [u8; 32] {
        self.root
    }

    /// Depth of the root: 0 for a whole leaf (see [`Self::build_at_depth`]).
    pub fn base_depth(&self) -> u32 {
        self.base_depth
    }

    pub fn len(&self) -> usize {
        self.keyhashes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keyhashes.is_empty()
    }

    pub fn keyhash(&self, idx: usize) -> &[u8; 32] {
        &self.keyhashes[idx]
    }

    pub fn label(&self, idx: usize) -> &[u8] {
        &self.labels[idx]
    }

    pub fn value(&self, idx: usize) -> &[u8] {
        &self.values[idx]
    }

    /// The committed hash of the entry's value — what a neighbour anchor
    /// reveals in place of the value.
    pub fn value_hash(&self, idx: usize) -> [u8; 32] {
        value_hash(&self.values[idx])
    }

    /// Labels in trie (keyhash) order.
    pub fn labels(&self) -> impl Iterator<Item = &[u8]> {
        self.labels.iter().map(|l| l.as_slice())
    }

    /// `(label, value)` pairs in trie (keyhash) order.
    pub fn entries(&self) -> impl Iterator<Item = (&[u8], &[u8])> {
        self.labels.iter().zip(self.values.iter()).map(|(l, v)| (l.as_slice(), v.as_slice()))
    }

    /// Trie index of the entry with this keyhash, if present.
    pub fn index_of(&self, keyhash: &[u8; 32]) -> Option<usize> {
        self.keyhashes.binary_search(keyhash).ok()
    }

    /// Trie index of the entry with this label, if present.
    pub fn index_of_label(&self, label: &[u8]) -> Option<usize> {
        self.index_of(&key_hash(label))
    }

    /// Walk the query's path from the root, collecting the proof, until it
    /// bottoms out on an entry or an empty subtree.
    fn walk(&self, keyhash: &[u8; 32]) -> (Child, TrieProof) {
        let mut bitmap = [0u8; 32];
        let mut siblings: Vec<[u8; 32]> = Vec::new(); // shallow first, reversed at the end
        let mut cur = self.root_child;
        let mut depth = self.base_depth as usize;
        while let Child::Inner(i) = cur {
            let node = &self.inners[i as usize];
            let go_right = key_bit(keyhash, depth);
            let (next, sib) = if go_right { (node.right, node.left) } else { (node.left, node.right) };
            if sib != Child::Empty {
                bitmap[depth / 8] |= 1 << (7 - (depth % 8));
                siblings.push(self.child_hash(sib, depth + 1));
            }
            cur = next;
            depth += 1;
        }
        siblings.reverse();
        (cur, TrieProof { anchor_depth: depth as u16, bitmap, siblings })
    }

    /// Membership proof for the entry at trie index `idx`.
    pub fn prove_membership(&self, idx: usize) -> TrieProof {
        let (child, proof) = self.walk(&self.keyhashes[idx]);
        debug_assert_eq!(child, Child::Entry(idx as u32));
        proof
    }

    /// Non-membership proof for `keyhash`, or `TrieError::Present(idx)` when
    /// the entry exists.
    pub fn prove_absent(&self, keyhash: &[u8; 32]) -> Result<(Absence, TrieProof), TrieError> {
        let (child, proof) = self.walk(keyhash);
        match child {
            Child::Empty => Ok((Absence::Empty, proof)),
            Child::Entry(i) => {
                if &self.keyhashes[i as usize] == keyhash {
                    Err(TrieError::Present(i as usize))
                } else {
                    Ok((Absence::Neighbour(i as usize), proof))
                }
            }
            Child::Inner(_) => unreachable!("walk stops at a non-inner child"),
        }
    }

    /// The top `depth` levels of a whole-leaf trie as a [`TrieTop`]: what a
    /// durable store persists per leaf so a prover can serve this trie
    /// without rebuilding it. `depth` is `1..=TrieTop::MAX_DEPTH`.
    pub fn top(&self, depth: u32) -> TrieTop {
        assert_eq!(self.base_depth, 0, "tops are taken from whole-leaf tries");
        assert!(
            (1..=TrieTop::MAX_DEPTH).contains(&depth),
            "trie top depth {depth} outside 1..={}",
            TrieTop::MAX_DEPTH
        );
        let slots = 1usize << depth;
        let mut top = TrieTop {
            depth,
            boundaries: vec![0u32; slots + 1],
            hashes: vec![[0u8; 32]; 2 * slots - 2],
        };
        self.fill_top(self.root_child, 0, self.len(), 0, 0, &mut top);
        top.boundaries[slots] = self.len() as u32;
        top
    }

    /// Walk the trie's top the way `build_range` shaped it, recording the
    /// child hash at every position of depth `1..=top.depth` and the rank
    /// where every depth-`top.depth` slot starts. An entry hoisted above the
    /// frontier is carried down as a count-1 chain (the entry's own hash at
    /// every position it covers), so the record is a pure function of the
    /// sorted entries and a replay can compare it byte for byte.
    fn fill_top(&self, child: Child, lo: usize, hi: usize, t: usize, slot: usize, top: &mut TrieTop) {
        if t >= 1 {
            top.hashes[TrieTop::index(t, slot)] = match child {
                Child::Empty => [0u8; 32],
                Child::Entry(r) => self.entry_hashes[r as usize],
                Child::Inner(i) => self.inners[i as usize].hash,
            };
        }
        if t == top.depth as usize {
            top.boundaries[slot] = lo as u32;
            return;
        }
        let (left, mid, right) = match child {
            Child::Inner(i) => {
                let node = &self.inners[i as usize];
                let mid = lo + self.keyhashes[lo..hi].partition_point(|kh| !key_bit(kh, t));
                (node.left, mid, node.right)
            }
            Child::Entry(r) => {
                debug_assert_eq!(hi - lo, 1);
                if key_bit(&self.keyhashes[r as usize], t) {
                    (Child::Empty, lo, Child::Entry(r))
                } else {
                    (Child::Entry(r), lo + 1, Child::Empty)
                }
            }
            Child::Empty => {
                debug_assert_eq!(hi, lo);
                (Child::Empty, lo, Child::Empty)
            }
        };
        self.fill_top(left, lo, mid, t + 1, 2 * slot, top);
        self.fill_top(right, mid, hi, t + 1, 2 * slot + 1, top);
    }

    /// Approximate resident bytes (for byte-bounded caches).
    pub fn approx_bytes(&self) -> usize {
        let per_entry = 32 + 32 + std::mem::size_of::<Vec<u8>>() * 2;
        let payload: usize = self.labels.iter().map(|l| l.len()).sum::<usize>()
            + self.values.iter().map(|v| v.len()).sum::<usize>();
        self.len() * per_entry + payload + self.inners.len() * std::mem::size_of::<Inner>()
    }
}

// ---------------------------------------------------------------------------
// Trie tops
// ---------------------------------------------------------------------------

/// The top `depth` levels of one leaf's trie, as a durable store keeps them.
///
/// Rebuilding a whole leaf's trie for every proof costs `O(C)` hashes and
/// allocations per request — at `C = 65536` about 100–200 ms, which no
/// cache can hide across tens of thousands of leaves. A top is the leaf
/// analogue of the forest's node metas: with it, a prover walks the first
/// `depth` levels from stored hashes and rebuilds only the sub-trie under
/// the key's `depth`-bit prefix (`C / 2^depth` entries), then composes the
/// two halves into the very same [`TrieProof`] a full walk would emit.
///
/// Layout, all little-endian, fixed size for a given depth:
///
/// ```text
/// boundaries : (2^depth + 1) × u32    b[j] = entries whose top `depth` keyhash
///                                     bits are < j; b[0] = 0, b[2^depth] = n
/// hashes     : (2^(depth+1) − 2) × [u8; 32]
///              level order over the complete binary tree, depths 1..=depth;
///              node (t, j) at index 2^t − 2 + j, covering slots
///              [j·2^(depth−t), (j+1)·2^(depth−t)) and therefore
///              count(t, j) = b[(j+1)·2^(depth−t)] − b[j·2^(depth−t)]:
///                count 0  → zeros (never read: the reader uses empty(256 − t))
///                count 1  → the entry's own hash, at EVERY position the
///                           hoisted entry covers down to the frontier
///                count ≥2 → that subtree's inner hash
/// ```
///
/// Depth 0 is not stored — its count is `n` and its hash is the leaf's
/// committed `trie_root`. Child kinds at every depth follow from the counts,
/// so the record carries no tags. The record is derived state: nothing in it
/// is trusted until [`TrieTop::walk`] has hashed it back to `trie_root`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrieTop {
    depth: u32,
    boundaries: Vec<u32>,
    hashes: Vec<[u8; 32]>,
}

/// Where a walk over a [`TrieTop`] bottomed out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopTerminal {
    /// An empty subtree on the key's path at this depth (`1..=depth`).
    Empty { depth: u16 },
    /// The single entry on the key's path, at this depth (`0..=depth`): the
    /// key itself if its keyhash matches, else its neighbour. `hash` is the
    /// entry hash the top committed to, for the caller to check the entry
    /// it reads against.
    Entry { depth: u16, rank: u32, hash: [u8; 32] },
    /// A subtree of ≥ 2 entries at the frontier (`depth`), over trie ranks
    /// `[lo, hi)`; `hash` is its inner hash, which the rebuilt sub-trie's
    /// root must reproduce.
    Frontier { lo: u32, hi: u32, hash: [u8; 32] },
}

/// The proof half a [`TrieTop`] contributes: siblings for every depth above
/// the terminal, shallow first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopWalk {
    pub bitmap: [u8; 32],
    pub siblings: Vec<[u8; 32]>,
    pub terminal: TopTerminal,
}

impl TopWalk {
    /// The whole proof, when the walk ended inside the top (an `Empty` or
    /// `Entry` terminal at `anchor_depth`).
    pub fn proof_at(&self, anchor_depth: u16) -> TrieProof {
        TrieProof {
            anchor_depth,
            bitmap: self.bitmap,
            siblings: self.siblings.iter().rev().copied().collect(),
        }
    }

    /// The whole proof, when the walk reached a `Frontier` and `sub` is the
    /// proof from the sub-trie built at that depth (absolute bitmap bits, so
    /// the halves simply union).
    pub fn compose(&self, sub: TrieProof) -> TrieProof {
        let mut bitmap = sub.bitmap;
        for (b, t) in bitmap.iter_mut().zip(&self.bitmap) {
            *b |= t;
        }
        let mut siblings = sub.siblings;
        siblings.extend(self.siblings.iter().rev());
        TrieProof { anchor_depth: sub.anchor_depth, bitmap, siblings }
    }
}

impl TrieTop {
    /// `record_len(16)` is already 4.5 MB per leaf.
    pub const MAX_DEPTH: u32 = 16;

    /// Serialized size of a top of this depth.
    pub fn record_len(depth: u32) -> usize {
        let slots = 1usize << depth;
        4 * (slots + 1) + 32 * (2 * slots - 2)
    }

    pub fn depth(&self) -> u32 {
        self.depth
    }

    /// Entries in the leaf this top was taken from.
    pub fn n_entries(&self) -> u32 {
        *self.boundaries.last().expect("a top has 2^depth + 1 boundaries")
    }

    /// Index into `hashes` of node `(t, j)`, `1 <= t <= depth`.
    #[inline]
    fn index(t: usize, j: usize) -> usize {
        (1usize << t) - 2 + j
    }

    /// First rank covered by node `(t, j)`.
    #[inline]
    fn slot_lo(&self, t: usize, j: usize) -> u32 {
        self.boundaries[j << (self.depth as usize - t)]
    }

    /// One past the last rank covered by node `(t, j)`.
    #[inline]
    fn slot_hi(&self, t: usize, j: usize) -> u32 {
        self.boundaries[(j + 1) << (self.depth as usize - t)]
    }

    /// Entries under node `(t, j)`, `0 <= t <= depth`.
    pub fn count(&self, t: usize, j: usize) -> u32 {
        self.slot_hi(t, j) - self.slot_lo(t, j)
    }

    /// Stored hash of node `(t, j)`, `1 <= t <= depth`; meaningful only when
    /// `count(t, j) > 0`.
    pub fn hash(&self, t: usize, j: usize) -> &[u8; 32] {
        &self.hashes[Self::index(t, j)]
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(Self::record_len(self.depth));
        for b in &self.boundaries {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        for h in &self.hashes {
            buf.extend_from_slice(h);
        }
        buf
    }

    /// Parse a record of `depth`; only the length is checked here — the
    /// contents are checked against the leaf's root by [`Self::walk`].
    pub fn from_bytes(depth: u32, bytes: &[u8]) -> Result<Self, TrieError> {
        if !(1..=Self::MAX_DEPTH).contains(&depth) {
            return Err(TrieError::Corrupt(format!("trie top depth {depth}")));
        }
        if bytes.len() != Self::record_len(depth) {
            return Err(TrieError::Corrupt(format!(
                "trie top record of {} bytes, depth {depth} needs {}",
                bytes.len(),
                Self::record_len(depth)
            )));
        }
        let slots = 1usize << depth;
        let (b, h) = bytes.split_at(4 * (slots + 1));
        let boundaries = b
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let hashes = h.chunks_exact(32).map(|c| c.try_into().unwrap()).collect();
        Ok(TrieTop { depth, boundaries, hashes })
    }

    /// Walk the key's path down the stored levels, re-deriving each node
    /// from its two children so that every sibling handed out is bound to
    /// `trie_root` (the leaf's committed root). `n_entries` is the leaf's
    /// committed count. Any disagreement is [`TrieError::Corrupt`]: a
    /// damaged top produces an error, never a proof.
    pub fn walk(
        &self,
        keyhash: &[u8; 32],
        trie_root: &[u8; 32],
        n_entries: u32,
    ) -> Result<TopWalk, TrieError> {
        let d = self.depth as usize;
        let slots = 1usize << d;
        let corrupt = |what: String| TrieError::Corrupt(what);
        if self.boundaries.len() != slots + 1
            || self.hashes.len() != 2 * slots - 2
            || self.boundaries[0] != 0
            || self.boundaries[slots] != n_entries
            || self.boundaries.windows(2).any(|w| w[0] > w[1])
        {
            return Err(corrupt(format!("trie top boundaries do not describe {n_entries} entries")));
        }
        let mut bitmap = [0u8; 32];
        let mut siblings: Vec<[u8; 32]> = Vec::new();
        if n_entries == 0 {
            return Err(corrupt("trie top over an empty leaf".into()));
        }
        if n_entries == 1 {
            // A one-entry trie is its entry node at the root.
            return Ok(TopWalk {
                bitmap,
                siblings,
                terminal: TopTerminal::Entry { depth: 0, rank: 0, hash: *trie_root },
            });
        }
        let mut cur_hash = *trie_root;
        let mut j = 0usize;
        for t in 0..d {
            let (lj, rj) = (2 * j, 2 * j + 1);
            let (lc, rc) = (self.count(t + 1, lj), self.count(t + 1, rj));
            let child_hash = |count: u32, jj: usize| -> [u8; 32] {
                if count == 0 {
                    empty_hash(KEY_BITS - (t as u32 + 1))
                } else {
                    *self.hash(t + 1, jj)
                }
            };
            let (lh, rh) = (child_hash(lc, lj), child_hash(rc, rj));
            if inner_hash(&lh, &rh) != cur_hash {
                return Err(corrupt(format!("trie top node at depth {t} does not hash to its parent")));
            }
            let (next_j, next_c, next_h, sib_c, sib_h) = if key_bit(keyhash, t) {
                (rj, rc, rh, lc, lh)
            } else {
                (lj, lc, lh, rc, rh)
            };
            if sib_c > 0 {
                bitmap[t / 8] |= 1 << (7 - (t % 8));
                siblings.push(sib_h);
            }
            let depth = (t + 1) as u16;
            match next_c {
                0 => {
                    return Ok(TopWalk { bitmap, siblings, terminal: TopTerminal::Empty { depth } })
                }
                1 => {
                    let rank = self.slot_lo(t + 1, next_j);
                    return Ok(TopWalk {
                        bitmap,
                        siblings,
                        terminal: TopTerminal::Entry { depth, rank, hash: next_h },
                    });
                }
                _ if t + 1 == d => {
                    let (lo, hi) = (self.slot_lo(d, next_j), self.slot_hi(d, next_j));
                    return Ok(TopWalk {
                        bitmap,
                        siblings,
                        terminal: TopTerminal::Frontier { lo, hi, hash: next_h },
                    });
                }
                _ => {}
            }
            cur_hash = next_h;
            j = next_j;
        }
        Err(corrupt("trie top walk ran past its frontier".into()))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, RngCore, SeedableRng};

    fn entries(n: usize, seed: u64) -> Vec<(Vec<u8>, Vec<u8>)> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n)
            .map(|i| {
                let mut label = vec![0u8; 16];
                rng.fill_bytes(&mut label);
                label[..4].copy_from_slice(&(i as u32).to_be_bytes()); // guarantee distinct labels
                let mut value = vec![0u8; 32];
                rng.fill_bytes(&mut value);
                (label, value)
            })
            .collect()
    }

    /// Reference root: a full 256-level sparse Merkle fold with lone entries
    /// hoisted, written independently of `build_range`.
    fn naive_root(sorted: &[([u8; 32], Vec<u8>)], depth: usize) -> [u8; 32] {
        if sorted.is_empty() {
            return empty_hash(KEY_BITS - depth as u32);
        }
        if sorted.len() == 1 {
            return entry_hash(&sorted[0].0, &sorted[0].1);
        }
        let mid = sorted.partition_point(|(kh, _)| !key_bit(kh, depth));
        inner_hash(&naive_root(&sorted[..mid], depth + 1), &naive_root(&sorted[mid..], depth + 1))
    }

    #[test]
    fn empty_heights_are_distinct_and_tabled() {
        assert_ne!(empty_hash(0), empty_hash(1));
        assert_ne!(empty_hash(255), empty_hash(256));
        assert_eq!(empty_hash(300), h2(&[TRIE_EMPTY_PREFIX], &300u32.to_be_bytes()));
        assert_eq!(empty_hash(7), h2(&[TRIE_EMPTY_PREFIX], &7u32.to_be_bytes()));
    }

    #[test]
    fn root_matches_naive_reference() {
        for &n in &[1usize, 2, 3, 17, 1000] {
            let es = entries(n, n as u64);
            let trie = EntryTrie::build(es.clone()).unwrap();
            let mut sorted: Vec<([u8; 32], Vec<u8>)> =
                es.into_iter().map(|(l, v)| (key_hash(&l), v)).collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            assert_eq!(trie.root(), naive_root(&sorted, 0), "n={n}");
            assert_eq!(trie.len(), n);
        }
    }

    #[test]
    fn single_entry_root_is_the_entry_hash() {
        let es = entries(1, 9);
        let trie = EntryTrie::build(es.clone()).unwrap();
        assert_eq!(trie.root(), entry_hash(&key_hash(&es[0].0), &es[0].1));
        let p = trie.prove_membership(0);
        assert_eq!(p.anchor_depth, 0);
        assert!(p.siblings.is_empty());
        assert_eq!(root_from_proof(&key_hash(&es[0].0), Anchor::Entry(&es[0].1), &p), Some(trie.root()));
    }

    #[test]
    fn every_entry_proves_membership() {
        for &n in &[2usize, 3, 17, 1000] {
            let trie = EntryTrie::build(entries(n, 100 + n as u64)).unwrap();
            for i in 0..n {
                let p = trie.prove_membership(i);
                let got = root_from_proof(trie.keyhash(i), Anchor::Entry(trie.value(i)), &p);
                assert_eq!(got, Some(trie.root()), "n={n} i={i}");
                // Wire round trip.
                let bytes = p.serialize();
                let (back, off) = TrieProof::deserialize(&bytes, 0).unwrap();
                assert_eq!(back, p);
                assert_eq!(off, bytes.len());
            }
        }
    }

    #[test]
    fn absent_keys_prove_both_anchor_kinds() {
        let trie = EntryTrie::build(entries(300, 5)).unwrap();
        let mut rng = StdRng::seed_from_u64(77);
        let (mut empties, mut neighbours) = (0, 0);
        for _ in 0..500 {
            let mut label = vec![0u8; 16];
            rng.fill_bytes(&mut label);
            let kh = key_hash(&label);
            if trie.index_of(&kh).is_some() {
                continue;
            }
            let (kind, p) = trie.prove_absent(&kh).unwrap();
            let anchor = match kind {
                Absence::Empty => {
                    empties += 1;
                    Anchor::Empty
                }
                Absence::Neighbour(i) => {
                    neighbours += 1;
                    Anchor::Neighbour { keyhash: trie.keyhash(i), value_hash: &trie.value_hash(i) }
                }
            };
            assert_eq!(root_from_proof(&kh, anchor, &p), Some(trie.root()));
        }
        assert!(empties > 0 && neighbours > 0, "empties={empties} neighbours={neighbours}");
    }

    #[test]
    fn absent_proof_of_present_key_is_refused() {
        let trie = EntryTrie::build(entries(50, 3)).unwrap();
        assert_eq!(trie.prove_absent(trie.keyhash(7)), Err(TrieError::Present(7)));
        assert_eq!(trie.index_of_label(trie.label(7)), Some(7));
    }

    #[test]
    fn duplicate_label_rejected_and_empty_rejected() {
        let mut es = entries(4, 1);
        es.push((es[1].0.clone(), vec![9u8; 32]));
        assert_eq!(EntryTrie::build(es).err(), Some(TrieError::DuplicateKey));
        assert_eq!(EntryTrie::build(Vec::new()).err(), Some(TrieError::Empty));
    }

    #[test]
    fn wrong_value_or_misplaced_entry_mismatches() {
        let trie = EntryTrie::build(entries(64, 11)).unwrap();
        let p = trie.prove_membership(10);
        let root = trie.root();
        // Wrong value.
        let mut bad = trie.value(10).to_vec();
        bad[0] ^= 1;
        assert_ne!(root_from_proof(trie.keyhash(10), Anchor::Entry(&bad), &p), Some(root));
        // Entry 10's evidence presented for entry 11's key (misplaced entry).
        assert_ne!(root_from_proof(trie.keyhash(11), Anchor::Entry(trie.value(11)), &p), Some(root));
        // Tampered sibling.
        if !p.siblings.is_empty() {
            let mut q = p.clone();
            q.siblings[0][3] ^= 0x80;
            assert_ne!(root_from_proof(trie.keyhash(10), Anchor::Entry(trie.value(10)), &q), Some(root));
        }
    }

    #[test]
    fn empty_constant_misuse_mismatches() {
        let trie = EntryTrie::build(entries(64, 12)).unwrap();
        let root = trie.root();
        let p = trie.prove_membership(3);
        // Membership evidence re-anchored as an empty subtree at the same depth.
        assert_ne!(root_from_proof(trie.keyhash(3), Anchor::Empty, &p), Some(root));
        // Empty anchor at a depth where the subtree is not empty (one level up).
        let mut q = p.clone();
        q.anchor_depth -= 1;
        // Drop the deepest sibling if the bitmap had it at the removed depth.
        let removed = q.anchor_depth as usize;
        if key_bit(&q.bitmap, removed) {
            q.bitmap[removed / 8] &= !(1 << (7 - removed % 8));
            q.siblings.remove(0);
        }
        assert_ne!(root_from_proof(trie.keyhash(3), Anchor::Empty, &q), Some(root));
        // A sibling replaced by the empty constant of the wrong height.
        let mut r = p.clone();
        if let Some(d) = (0..p.anchor_depth as usize).find(|&d| p.has_sibling(d)) {
            let pos = (d + 1..p.anchor_depth as usize).filter(|&e| p.has_sibling(e)).count();
            r.siblings[pos] = empty_hash(KEY_BITS - 2 - d as u32);
            assert_ne!(root_from_proof(trie.keyhash(3), Anchor::Entry(trie.value(3)), &r), Some(root));
        }
    }

    #[test]
    fn neighbour_anchor_checks_identity_and_prefix() {
        let trie = EntryTrie::build(entries(8, 21)).unwrap();
        let root = trie.root();
        // Find an absent key that bottoms out on a neighbour.
        let mut rng = StdRng::seed_from_u64(4);
        loop {
            let mut label = vec![0u8; 16];
            rng.fill_bytes(&mut label);
            let kh = key_hash(&label);
            if let Ok((Absence::Neighbour(i), p)) = trie.prove_absent(&kh) {
                let vh = trie.value_hash(i);
                let good = Anchor::Neighbour { keyhash: trie.keyhash(i), value_hash: &vh };
                assert_eq!(root_from_proof(&kh, good, &p), Some(root));
                // Neighbour equal to the query.
                let same = Anchor::Neighbour { keyhash: &kh, value_hash: &vh };
                assert_eq!(root_from_proof(&kh, same, &p), None);
                // Neighbour off the query's path: flip a bit inside the shared prefix.
                if p.anchor_depth > 0 {
                    let mut off = *trie.keyhash(i);
                    off[0] ^= 0x80;
                    let bad = Anchor::Neighbour { keyhash: &off, value_hash: &vh };
                    assert_eq!(root_from_proof(&kh, bad, &p), None);
                }
                // An inner-node hash cannot pose as a neighbour: presenting the
                // neighbour's *subtree parent* hash as its value hash fails.
                let bogus = trie.root();
                let posed = Anchor::Neighbour { keyhash: trie.keyhash(i), value_hash: &bogus };
                assert_ne!(root_from_proof(&kh, posed, &p), Some(root));
                // The raw value is not what the entry commits to.
                let raw: [u8; 32] = trie.value(i).try_into().unwrap_or([0u8; 32]);
                let raw_anchor = Anchor::Neighbour { keyhash: trie.keyhash(i), value_hash: &raw };
                assert_ne!(root_from_proof(&kh, raw_anchor, &p), Some(root));
                break;
            }
        }
    }

    #[test]
    fn malformed_proofs_are_rejected() {
        let trie = EntryTrie::build(entries(32, 8)).unwrap();
        let p = trie.prove_membership(5);
        let kh = *trie.keyhash(5);
        let v = trie.value(5);
        // Anchor past 256.
        let mut q = p.clone();
        q.anchor_depth = 257;
        assert_eq!(root_from_proof(&kh, Anchor::Entry(v), &q), None);
        // Bitmap bit at/after the anchor.
        let mut q = p.clone();
        let d = q.anchor_depth as usize;
        q.bitmap[d / 8] |= 1 << (7 - d % 8);
        q.siblings.push([1u8; 32]);
        assert_eq!(root_from_proof(&kh, Anchor::Entry(v), &q), None);
        // Sibling count mismatch.
        let mut q = p.clone();
        q.siblings.push([2u8; 32]);
        assert_eq!(root_from_proof(&kh, Anchor::Entry(v), &q), None);
        // Truncated wire.
        let bytes = p.serialize();
        assert!(TrieProof::deserialize(&bytes[..bytes.len() - 1], 0).is_err());
        assert!(TrieProof::deserialize(&bytes[..10], 0).is_err());
        // Deserializer reports where it stopped, so trailing bytes are the caller's to reject.
        let mut with_trailer = bytes.clone();
        with_trailer.push(0xEE);
        let (_, off) = TrieProof::deserialize(&with_trailer, 0).unwrap();
        assert_eq!(off, bytes.len());
    }

    #[test]
    fn build_is_order_independent_and_sizes_are_logarithmic() {
        let es = entries(1024, 42);
        let a = EntryTrie::build(es.clone()).unwrap();
        let mut shuffled = es.clone();
        let mut rng = StdRng::seed_from_u64(1);
        for i in (1..shuffled.len()).rev() {
            let j = rng.gen_range(0..=i);
            shuffled.swap(i, j);
        }
        let b = EntryTrie::build(shuffled).unwrap();
        assert_eq!(a.root(), b.root());
        let avg: f64 =
            (0..1024).map(|i| a.prove_membership(i).serialized_len() as f64).sum::<f64>() / 1024.0;
        // 36 B header + ~ (log2 1024 + 1) siblings.
        assert!(avg > 36.0 + 32.0 * 9.0 && avg < 36.0 + 32.0 * 14.0, "avg proof {avg} B");
    }

    // -----------------------------------------------------------------------
    // Trie tops
    // -----------------------------------------------------------------------

    #[test]
    fn top_record_len_matches_layout_and_round_trips() {
        assert_eq!(TrieTop::record_len(10), 69_572);
        for d in 1..=TrieTop::MAX_DEPTH {
            let trie = EntryTrie::build(entries(37, d as u64)).unwrap();
            let top = trie.top(d);
            let bytes = top.to_bytes();
            assert_eq!(bytes.len(), TrieTop::record_len(d), "d={d}");
            assert_eq!(TrieTop::from_bytes(d, &bytes).unwrap(), top, "d={d}");
            assert_eq!(top.n_entries(), 37);
            assert_eq!(top.count(0, 0), 37);
        }
        assert!(TrieTop::from_bytes(3, &[0u8; 10]).is_err());
        assert!(TrieTop::from_bytes(0, &[]).is_err());
        assert!(TrieTop::from_bytes(TrieTop::MAX_DEPTH + 1, &[]).is_err());
    }

    #[test]
    fn sub_trie_at_depth_reproduces_the_subtree() {
        let trie = EntryTrie::build(entries(500, 3)).unwrap();
        let all: Vec<(Vec<u8>, Vec<u8>)> =
            trie.entries().map(|(l, v)| (l.to_vec(), v.to_vec())).collect();
        let d = 3;
        let top = trie.top(d);
        for slot in 0..(1usize << d) {
            let (lo, hi) = (top.slot_lo(d as usize, slot) as usize, top.slot_hi(d as usize, slot) as usize);
            if hi - lo < 2 {
                continue;
            }
            let sub = EntryTrie::build_at_depth(all[lo..hi].to_vec(), d).unwrap();
            assert_eq!(sub.base_depth(), d);
            assert_eq!(&sub.root(), top.hash(d as usize, slot), "slot {slot}");
            // A whole-leaf build of the same entries is a different (deeper) tree.
            assert_ne!(EntryTrie::build(all[lo..hi].to_vec()).unwrap().root(), sub.root());
        }
        assert!(matches!(
            EntryTrie::build_at_depth(all[..2].to_vec(), KEY_BITS),
            Err(TrieError::Corrupt(_))
        ));
    }

    /// The persisted top plus a sub-trie rebuilt at the frontier depth must
    /// reproduce the full walk's proof byte for byte, for every way a path
    /// can bottom out: empty or entry above the frontier, entry exactly at
    /// it, and each of the three sub-trie outcomes below it.
    #[test]
    fn composed_walk_equals_full_walk() {
        let mut seen = std::collections::HashMap::<&'static str, usize>::new();
        let mut rng = StdRng::seed_from_u64(2024);
        for &n in &[1usize, 2, 3, 5, 17, 100, 1000] {
            let trie = EntryTrie::build(entries(n, 7 + n as u64)).unwrap();
            let all: Vec<(Vec<u8>, Vec<u8>)> =
                trie.entries().map(|(l, v)| (l.to_vec(), v.to_vec())).collect();
            for &d in &[1u32, 2, 3, 5, 8, 12] {
                let top = TrieTop::from_bytes(d, &trie.top(d).to_bytes()).unwrap();
                let mut queries: Vec<[u8; 32]> = (0..n).map(|i| *trie.keyhash(i)).collect();
                for _ in 0..500 {
                    let mut label = vec![0u8; 16];
                    rng.fill_bytes(&mut label);
                    queries.push(key_hash(&label));
                }
                for kh in &queries {
                    let expected = match trie.prove_absent(kh) {
                        Err(TrieError::Present(i)) => (Some(i), None, trie.prove_membership(i)),
                        Ok((Absence::Empty, p)) => (None, None, p),
                        Ok((Absence::Neighbour(i), p)) => (None, Some(i), p),
                        Err(e) => panic!("{e}"),
                    };
                    let walk = top.walk(kh, &trie.root(), n as u32).unwrap();
                    let (present, neighbour, proof) = match walk.terminal {
                        TopTerminal::Empty { depth } => {
                            *seen.entry("empty above frontier").or_default() += 1;
                            (None, None, walk.proof_at(depth))
                        }
                        TopTerminal::Entry { depth, rank, hash } => {
                            let r = rank as usize;
                            assert_eq!(hash, entry_hash(trie.keyhash(r), trie.value(r)));
                            assert!(same_prefix(trie.keyhash(r), kh, depth as usize));
                            let kind = if depth as u32 == d {
                                "entry at frontier"
                            } else {
                                "entry above frontier"
                            };
                            *seen.entry(kind).or_default() += 1;
                            if trie.keyhash(r) == kh {
                                (Some(r), None, walk.proof_at(depth))
                            } else {
                                (None, Some(r), walk.proof_at(depth))
                            }
                        }
                        TopTerminal::Frontier { lo, hi, hash } => {
                            let (lo, hi) = (lo as usize, hi as usize);
                            let sub = EntryTrie::build_at_depth(all[lo..hi].to_vec(), d).unwrap();
                            assert_eq!(sub.root(), hash, "sub-trie root vs frontier hash");
                            match sub.prove_absent(kh) {
                                Err(TrieError::Present(i)) => {
                                    *seen.entry("frontier present").or_default() += 1;
                                    (Some(lo + i), None, walk.compose(sub.prove_membership(i)))
                                }
                                Ok((Absence::Empty, sp)) => {
                                    *seen.entry("frontier empty").or_default() += 1;
                                    (None, None, walk.compose(sp))
                                }
                                Ok((Absence::Neighbour(i), sp)) => {
                                    *seen.entry("frontier neighbour").or_default() += 1;
                                    assert_eq!(sub.keyhash(i), trie.keyhash(lo + i));
                                    assert_eq!(sub.value(i), trie.value(lo + i));
                                    (None, Some(lo + i), walk.compose(sp))
                                }
                                Err(e) => panic!("{e}"),
                            }
                        }
                    };
                    assert_eq!((present, neighbour), (expected.0, expected.1), "n={n} d={d}");
                    assert_eq!(proof.serialize(), expected.2.serialize(), "n={n} d={d}");
                    let anchor = match (present, neighbour) {
                        (Some(i), _) => Anchor::Entry(trie.value(i)),
                        (None, Some(i)) => {
                            Anchor::Neighbour { keyhash: trie.keyhash(i), value_hash: &trie.value_hash(i) }
                        }
                        (None, None) => Anchor::Empty,
                    };
                    assert_eq!(root_from_proof(kh, anchor, &proof), Some(trie.root()));
                }
            }
        }
        for kind in [
            "empty above frontier",
            "entry above frontier",
            "entry at frontier",
            "frontier present",
            "frontier empty",
            "frontier neighbour",
        ] {
            assert!(seen.get(kind).copied().unwrap_or(0) > 0, "never saw `{kind}`: {seen:?}");
        }
    }

    #[test]
    fn top_walk_rejects_tampering() {
        let n = 300u32;
        let trie = EntryTrie::build(entries(n as usize, 11)).unwrap();
        let d = 4u32;
        let top = trie.top(d);
        let kh = *trie.keyhash(42);
        assert!(top.walk(&kh, &trie.root(), n).is_ok());
        let get = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        let set = |b: &mut [u8], i: usize, v: u32| b[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());

        // Wrong root or wrong count for the record.
        assert!(matches!(top.walk(&kh, &[0u8; 32], n), Err(TrieError::Corrupt(_))));
        assert!(matches!(top.walk(&kh, &trie.root(), n + 1), Err(TrieError::Corrupt(_))));

        // A hash on the key's own path flipped: the depth-1 node on its side.
        let mut bytes = top.to_bytes();
        let hashes_off = 4 * ((1usize << d) + 1);
        let j = usize::from(key_bit(&kh, 0));
        bytes[hashes_off + 32 * j] ^= 1;
        let bad = TrieTop::from_bytes(d, &bytes).unwrap();
        assert!(matches!(bad.walk(&kh, &trie.root(), n), Err(TrieError::Corrupt(_))));

        // Boundaries that no longer describe the leaf.
        let mut bytes = top.to_bytes();
        let past_next = get(&bytes, 4) + 1;
        set(&mut bytes, 3, past_next); // non-monotone
        let bad = TrieTop::from_bytes(d, &bytes).unwrap();
        assert!(matches!(bad.walk(&kh, &trie.root(), n), Err(TrieError::Corrupt(_))));
        let mut bytes = top.to_bytes();
        set(&mut bytes, 1 << d, n - 1); // wrong total
        let bad = TrieTop::from_bytes(d, &bytes).unwrap();
        assert!(matches!(bad.walk(&kh, &trie.root(), n), Err(TrieError::Corrupt(_))));

        // A boundary nudged within a still-valid structure does not change
        // any stored hash, so the walk cannot see it — the frontier window it
        // names is wrong, and the sub-trie root check is what catches it.
        let all: Vec<(Vec<u8>, Vec<u8>)> =
            trie.entries().map(|(l, v)| (l.to_vec(), v.to_vec())).collect();
        let top2 = trie.top(2);
        let mut bytes = top2.to_bytes();
        let nudge = get(&bytes, 1) + 1;
        set(&mut bytes, 1, nudge);
        let nudged = TrieTop::from_bytes(2, &bytes).unwrap();
        let kh0 = *trie.keyhash(0); // rank 0 lives in slot 0
        match nudged.walk(&kh0, &trie.root(), n).unwrap().terminal {
            TopTerminal::Frontier { lo, hi, hash } => {
                let sub = EntryTrie::build_at_depth(all[lo as usize..hi as usize].to_vec(), 2).unwrap();
                assert_ne!(sub.root(), hash, "the nudged window must not hash to the frontier");
            }
            other => panic!("expected a frontier terminal, got {other:?}"),
        }
    }
}
