//! Forget-me-not Trees with sparse Bloom-Merkle filters and key transparency.
//!
//! # Module structure
//! - [`bloom`] — `SimpleBloom`, `BloomChunkProof`, sparse Merkle helpers
//! - [`fmn`] — `FMNNode`, `FMNTree`, `FMNForest`
//! - [`proofs`] — all proof types and their serialization
//! - [`key_transparency`] — `KTServer`, `KTClient`, epoch bundles

pub mod bloom;
pub mod fmn;
pub mod key_transparency;
pub mod proofs;
pub mod scenario;
pub mod virtual_latest;

// Domain-separation prefixes — must match Python exactly.
pub const LEAF_PREFIX: u8 = 0x00;
pub const INNER_HASH_PREFIX: u8 = 0x01;
pub const NODE_PREFIX: u8 = 0x02;
pub const FOREST_PREFIX: u8 = 0x03;
pub const BLOOM_LEAF_PREFIX: u8 = 0x04;
pub const BLOOM_INNER_PREFIX: u8 = 0x05;
pub const ZERO_SUBTREE_PREFIX: u8 = 0x06;
pub const ONE_SUBTREE_PREFIX: u8 = 0x07;

/// Blake3 hash helper — mirrors Python's `h(data)`.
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
#[cfg(feature = "trace-prove")]
pub use fmn::tracer;
