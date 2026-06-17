//! Fresh latest-proof virtual benchmark.
//!
//! Generates real `LatestProof`s over a virtual MMR forest of `N = 2^34 - 1`
//! leaves without materializing `FMNNode`s. Exploits the verifier's
//! acceptance of arbitrary `inner_hash` (and `bloom_root`, for `TAG_EPOCH`)
//! to skip computing subtrees the verifier won't reason about. See
//! `~/.claude/plans/i-would-like-to-humming-pnueli.md` for the design.

pub mod deep_cache;
pub mod forest;
pub mod precompute;
pub mod prover;
pub mod small_subtree;

/// Depth of the deep chunk-tree cache, expressed as "skip the bottom N
/// levels of the chunk merkle tree". Cached entries cover subtrees of
/// `>= 2^LEAF_SKIP_LEVELS` chunks; smaller subtrees fall through to
/// `sparse_chunk_hash` on the bloom bytes. With this default,
/// per-entry storage is ~`2^(L - LEAF_SKIP_LEVELS + 1) * 32` bytes ≈ 1 MB
/// at m=27, lam=256 — about 3 GB total across slots + OR-tree.
pub const LEAF_SKIP_LEVELS: u32 = 5;

pub use deep_cache::{DeepCache, DeepLayer, DeepSlot, DeepSlotMeta};
pub use forest::VForest;
pub use precompute::{PrecompSlot, PrecompTable, SlotMeta};
pub use prover::{generate_latest_proof, ProbeResult};
pub use small_subtree::SmallCache;
