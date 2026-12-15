//! Forget-me-not Trees with sparse Bloom-Merkle filters and key transparency.
//!
//! # Module structure
//! - [`bloom`] — `SimpleBloom`, `BloomChunkProof`, sparse Merkle helpers
//! - [`fmn`] — `FMNNode`, `FMNTree`, `FMNForest`
//! - [`proofs`] — all proof types and their serialization
//! - [`key_transparency`] — `KTServer`, `KTClient`, epoch bundles
//! - [`ef`] — Elias-Fano codec for sorted index sequences
//! - [`store`] — persistent storage foundation (leaf log, node meta, manifests)
//! - [`server`] — `NodeSource`-generic proof generation and the
//!   HTTP service around it
//! - [`vrf`] — ECVRF (RFC 9381) for the per-(identity, bucket) labels;
//!   [`buckets`] — the leaf-position grid they are pinned to; [`bucketed`]
//!   — the lookup and monitor proofs over them

pub mod bloom;
pub mod bucketed;
pub mod buckets;
pub mod client;
pub mod ef;
pub mod fmn;
pub mod key_transparency;
pub mod loadgen;
pub mod proofs;
pub mod scenario;
pub mod server;
pub mod store;
pub mod trie;
pub mod vrf;

// Domain-separation prefixes. Part of every committed digest: changing one
// changes every root.
pub const LEAF_PREFIX: u8 = 0x00;
pub const INNER_HASH_PREFIX: u8 = 0x01;
pub const NODE_PREFIX: u8 = 0x02;
pub const FOREST_PREFIX: u8 = 0x03;
// 0x04 and 0x05 are unassigned.
pub const ZERO_SUBTREE_PREFIX: u8 = 0x06;
pub const ONE_SUBTREE_PREFIX: u8 = 0x07;
// Entry-trie prefixes (the sparse Merkle prefix tree inside an FMN leaf — the
// CONIKS / IETF KEYTRANS prefix tree).
pub const TRIE_LEAF_PREFIX: u8 = 0x08;
pub const TRIE_INNER_PREFIX: u8 = 0x09;
pub const TRIE_EMPTY_PREFIX: u8 = 0x0A;
pub const TRIE_KEY_PREFIX: u8 = 0x0B;
/// Hash of a value inside a trie entry: the entry commits to `H(value)`
/// so a non-membership proof that bottoms out on a neighbour reveals the
/// neighbour's keyhash and value HASH, never its public key.
pub const VALUE_PREFIX: u8 = 0x0C;
/// An FMN node ABOVE bucket height, which carries no Bloom filter:
/// `H(BARE_NODE_PREFIX ‖ inner)`, against [`NODE_PREFIX`]'s
/// `H(NODE_PREFIX ‖ inner ‖ bloom_root)` at or below it.
///
/// Under the bucketed-label protocol no filter above bucket height can
/// discharge a label — each later bucket needs a different label — so
/// carrying one there costs the auditor its whole retained state and buys
/// nothing. The separate prefix is what makes the two forms
/// non-interchangeable: a node presented in the wrong shape mis-parses
/// and fails to reproduce the committed root, so no filter can enter an
/// absence script above bucket height. See the `proofs` module docs.
pub const BARE_NODE_PREFIX: u8 = 0x0D;
/// The head digest: `H(HEAD_PREFIX ‖ rolling_roots ‖ running_root)`, where
/// `rolling_roots` is the [`FOREST_PREFIX`] fold over the MMR roots and
/// `running_root` commits the running filter over the open bucket.
///
/// A separate prefix because the head commits strictly more than the
/// roots: folding `running_root` in with [`FOREST_PREFIX`] would make a
/// head indistinguishable from a forest with one extra root whose hash
/// happened to be that value. Since an epoch bundle's `old_root`/`new_root`
/// ARE this digest, the running filter is auditable per epoch without any
/// new bundle field.
pub const HEAD_PREFIX: u8 = 0x0E;

/// Blake3 hash of one slice: the `H(·)` of every digest in the design.
#[inline]
pub fn h(data: &[u8]) -> [u8; 32] {
    *blake3::hash(data).as_bytes()
}

/// Blake3 hash of two concatenated slices (avoids allocating a temporary Vec).
#[inline]
pub fn h2(a: &[u8], b: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(a);
    hasher.update(b);
    *hasher.finalize().as_bytes()
}

/// Blake3 hash of three concatenated slices.
#[inline]
pub fn h3(a: &[u8], b: &[u8], c: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(a);
    hasher.update(b);
    hasher.update(c);
    *hasher.finalize().as_bytes()
}

/// Blake3 hash of four concatenated slices.
#[inline]
pub fn h4(a: &[u8], b: &[u8], c: &[u8], d: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(a);
    hasher.update(b);
    hasher.update(c);
    hasher.update(d);
    *hasher.finalize().as_bytes()
}

// Re-exports.
pub use fmn::{FMNForest, FMNNode, FMNTree};
