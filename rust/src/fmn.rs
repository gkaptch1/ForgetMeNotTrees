//! FMNNode, FMNTree, FMNForest — Forget-me-not Trees.
//!
//! # What a leaf is
//! A leaf holds one epoch batch: its entries live in the sparse Merkle
//! prefix tree (the CONIKS / IETF KEYTRANS prefix tree) of [`crate::trie`]
//! and its Bloom filter covers all of
//! their labels. The leaf commits to [`leaf_digest`] over `(trie_root,
//! bloom_root, n_entries)`. Sizes throughout — `FMNNode::size`,
//! `FMNForest::n_leaves`, the verifiers' `total_leaves` — count LEAVES;
//! entries are tracked separately in `n_entries` and never shape the MMR.
//!
//! # Positions are epochs
//! Every commit appends exactly one leaf, so a leaf's position in the
//! forest is its epoch and every node's leaf range follows from where it
//! sits. No digest carries an epoch: the sequential MMR append fixes the
//! order, and the auditor checks each commit is one canonical append.
//!
//! # Memory model
//! Each node stores only its committed `bloom_root` (32 bytes).  The full
//! `SimpleBloom` is held in a `Mutex<Option<SimpleBloom>>` cache, computed
//! lazily on first access via [`FMNNode::get_bloom`] and freed at any time
//! via [`FMNNode::evict_bloom`].

use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

use crate::bloom::{
    bloom_hashes_array, combine_or_sparse, saturated_bloom_root, saturated_multi_proof,
    BloomChunkProof, BloomError, SimpleBloom,
};
use crate::ef::ef_universe;
use crate::ef::{elias_fano_contains, elias_fano_decode, elias_fano_encode};
use crate::proofs::{
    verify_nonmembership_inner, LatestProof, MembershipLevel, MembershipProof, NonMembershipProof,
};
use crate::server::prover::{self, ForestSource};
use crate::trie::{key_hash, EntryTrie};
use crate::{h2, h3, BARE_NODE_PREFIX, HEAD_PREFIX, INNER_HASH_PREFIX, LEAF_PREFIX, NODE_PREFIX, FOREST_PREFIX};

// ---------------------------------------------------------------------------
// Leaf commitment
// ---------------------------------------------------------------------------

/// The committed hash of an FMN leaf.
///
/// `blake3(LEAF_PREFIX ‖ trie_root ‖ bloom_root ‖ n_entries:u32be)` — the
/// single definition used by the provers, every verifier, and the auditor.
/// The auditor recomputing this from a bundle's leaf summary is what stops
/// a server committing a leaf over one filter and handing the auditor
/// another; see the `proofs` module docs.
pub fn leaf_digest(trie_root: &[u8; 32], bloom_root: &[u8; 32], n_entries: u32) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[LEAF_PREFIX]);
    hasher.update(trie_root);
    hasher.update(bloom_root);
    hasher.update(&n_entries.to_be_bytes());
    *hasher.finalize().as_bytes()
}

/// The committed hash of an interior FMN node AT OR BELOW bucket height,
/// which carries a Bloom filter.
///
/// `blake3(NODE_PREFIX ‖ h3(INNER_HASH_PREFIX, left, right) ‖ bloom_root)`.
pub fn node_digest(left: &[u8; 32], right: &[u8; 32], bloom_root: &[u8; 32]) -> [u8; 32] {
    let inner = h3(&[INNER_HASH_PREFIX], left, right);
    h3(&[NODE_PREFIX], &inner, bloom_root)
}

/// The committed hash of an interior FMN node ABOVE bucket height, which
/// carries no Bloom filter: `blake3(BARE_NODE_PREFIX ‖ inner)`.
pub fn bare_node_digest(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    bare_node_digest_from_inner(&h3(&[INNER_HASH_PREFIX], left, right))
}

/// [`bare_node_digest`] from an already-computed `inner` — what an
/// absence-script cover recomputes.
pub fn bare_node_digest_from_inner(inner: &[u8; 32]) -> [u8; 32] {
    h2(&[BARE_NODE_PREFIX], inner)
}

/// The digest of an interior node in whichever form its height gives it:
/// `Some(bloom_root)` at or below bucket height, `None` above it.
pub fn node_digest_opt(
    left: &[u8; 32],
    right: &[u8; 32],
    bloom_root: Option<&[u8; 32]>,
) -> [u8; 32] {
    match bloom_root {
        Some(br) => node_digest(left, right, br),
        None => bare_node_digest(left, right),
    }
}

/// Does a node of `size` leaves carry a Bloom filter? True for every leaf
/// and every node up to and including the bucket root; false above it.
#[inline]
pub fn size_has_filter(size: u64, bucket_leaves: u64) -> bool {
    size <= bucket_leaves
}

/// Reject a `bucket_leaves` that is not a power of two, naming the
/// caller. Invariant 3 of the `proofs` module docs rests on it: only then
/// is a closed bucket exactly one node and the open bucket exactly the
/// trees of size below `L`.
pub fn check_bucket_leaves(bucket_leaves: u64, who: &str) {
    assert!(
        bucket_leaves >= 1 && bucket_leaves.is_power_of_two(),
        "{who}: bucket_leaves must be a power of two, got {bucket_leaves}"
    );
}

// ---------------------------------------------------------------------------
// LeafBody — the entries inside one leaf
// ---------------------------------------------------------------------------

/// A leaf's entries and their trie.
///
/// `labels` and `values` are in **slice order**: the order the epoch batch
/// presented them. The trie orders the same entries by `key_hash(label)`
/// and is built on first use — a leaf read back only to serve a Bloom
/// cover never pays for it. A durable store writes each leaf's entries in
/// trie order, so for a stored leaf the two orders coincide.
pub struct LeafBody {
    labels: Vec<Vec<u8>>,
    values: Vec<Vec<u8>>,
    view: OnceLock<TrieView>,
}

/// The trie over a [`LeafBody`], built on first use.
struct TrieView {
    trie: EntryTrie,
}

impl LeafBody {
    /// Entries in slice order. Labels must be distinct — epoch batches are
    /// deduplicated per label before they reach a leaf.
    pub fn new(labels: Vec<Vec<u8>>, values: Vec<Vec<u8>>) -> Self {
        assert_eq!(labels.len(), values.len(), "leaf labels and values must be parallel");
        assert!(!labels.is_empty(), "a leaf holds at least one entry");
        LeafBody { labels, values, view: OnceLock::new() }
    }

    pub fn from_entries(entries: Vec<(Vec<u8>, Vec<u8>)>) -> Self {
        let (labels, values) = entries.into_iter().unzip();
        Self::new(labels, values)
    }

    fn view(&self) -> &TrieView {
        self.view.get_or_init(|| {
            let entries: Vec<(Vec<u8>, Vec<u8>)> = self
                .labels
                .iter()
                .cloned()
                .zip(self.values.iter().cloned())
                .collect();
            let trie = EntryTrie::build(entries)
                .expect("leaf entries are deduplicated by label before construction");
            TrieView { trie }
        })
    }

    /// The label-addressed trie over these entries.
    pub fn trie(&self) -> &EntryTrie {
        &self.view().trie
    }

    pub fn labels(&self) -> &[Vec<u8>] {
        &self.labels
    }

    pub fn values(&self) -> &[Vec<u8>] {
        &self.values
    }

    /// Value for `label`, in slice order lookup — no trie build.
    pub fn value_of(&self, label: &[u8]) -> Option<&[u8]> {
        let i = self.labels.iter().position(|l| l == label)?;
        Some(&self.values[i])
    }

    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    /// Approximate resident bytes, for byte-bounded caches.
    pub fn approx_bytes(&self) -> usize {
        let payload: usize = self.labels.iter().map(|l| l.len()).sum::<usize>()
            + self.values.iter().map(|v| v.len()).sum::<usize>();
        let vecs = self.labels.len() * 2 * std::mem::size_of::<Vec<u8>>();
        // The built trie holds its own copy of the entries.
        let trie = self.view.get().map_or(0, |v| v.trie.approx_bytes());
        payload + vecs + trie
    }
}

impl std::fmt::Debug for LeafBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LeafBody").field("n_entries", &self.labels.len()).finish()
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum FmnError {
    #[error("bloom error: {0}")]
    Bloom(#[from] BloomError),
    #[error("leaf not found: {0}")]
    LeafNotFound(String),
    #[error("stale proof: {0}")]
    StaleProof(String),
    #[error("duplicate leaf: {0}")]
    DuplicateLeaf(String),
    /// A label the prover was asked to show absent is present inside its
    /// range: the statement is false, so no proof exists. (Not a Bloom
    /// false positive — those are resolved by descending.)
    #[error("a label to be proven absent is present in its range")]
    LabelPresent,
    #[error("parameter mismatch")]
    ParamMismatch,
    #[error("index out of range")]
    IndexOutOfRange,
    #[error("invalid leaf: no stored key")]
    NoStoredKey,
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    SerializeError(String),
}

// ---------------------------------------------------------------------------
// FMNNode
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Bloom cache representation
// ---------------------------------------------------------------------------

/// The internal representation of a node's cached Bloom filter.
///
/// Nodes can be in one of four states:
/// - [`CachedBloom::None`] — fully evicted; must be reconstructed from children/key.
/// - [`CachedBloom::Full`] — the complete `SimpleBloom` (`2^m / 8` bytes).
/// - [`CachedBloom::Sparse`] — only the indices of set bits; efficient for small
///   subtrees where `n_leaves × k × 4 B < 2^m / 8 B`.
/// - [`CachedBloom::EliasFano`] — the set-bit indices Elias-Fano encoded, the
///   compact form for larger subtrees.
///
/// `get_bloom` upgrades Sparse/EliasFano → Full on first reconstruction so that
/// subsequent calls are O(1).
enum CachedBloom {
    None,
    Full(SimpleBloom),
    Sparse(Vec<u32>),
    /// Elias-Fano encoded sorted set-bit indices.  Supports O(log n) point
    /// queries via [`elias_fano_contains`] without full decoding, and fast
    /// full reconstruction via [`elias_fano_decode`].
    EliasFano(Vec<u8>),
}

fn clone_cache(cache: &CachedBloom) -> CachedBloom {
    match cache {
        CachedBloom::None => CachedBloom::None,
        CachedBloom::Full(b) => CachedBloom::Full(b.clone()),
        CachedBloom::Sparse(v) => CachedBloom::Sparse(v.clone()),
        CachedBloom::EliasFano(v) => CachedBloom::EliasFano(v.clone()),
    }
}

fn cache_from_summary(cache: SummaryCache) -> CachedBloom {
    match cache {
        SummaryCache::Sparse(v) => CachedBloom::Sparse(v),
        SummaryCache::EliasFano(v) => CachedBloom::EliasFano(v),
        SummaryCache::Full(b) => CachedBloom::Full(b),
        SummaryCache::None => CachedBloom::None,
    }
}

/// The filter a reconstructed node carries into
/// [`FMNNode::from_summary`], in whichever form the store had it.
///
/// A public mirror of the three [`CachedBloom`] variants that can serve
/// set-bit indices, so `CachedBloom` itself stays private. All three are
/// equivalent to the engine — the store picks whichever avoids a
/// re-encode: an anchor blob is already Elias-Fano, a dense band record
/// is already a bit array.
pub enum SummaryCache {
    /// Sorted set-bit indices.
    Sparse(Vec<u32>),
    /// Elias-Fano encoded sorted set-bit indices — an anchor artifact
    /// verbatim.
    EliasFano(Vec<u8>),
    /// The whole bit array, as a dense-band record decodes to (and the
    /// all-ones filter of a saturated root, which no artifact stores).
    Full(SimpleBloom),
    /// No filter at all — a node above bucket height. Not an evicted
    /// cache to be recomputed on demand: there is nothing to recompute,
    /// and `bloom_root` is `None` beside it.
    None,
}

// ---------------------------------------------------------------------------
// Eviction strategy
// ---------------------------------------------------------------------------

/// Decides whether to compress a node's Bloom filter or fully evict it.
///
/// Applied to nodes whose `depth_from_leaf ≥ EvictionStrategy::sparse_leaf_layers`.
#[derive(Clone, Debug)]
pub enum CompressPredicate {
    /// Always fully evict — no compressed cache.  Original behavior.
    NeverCompress,
    /// Compress at every N-th layer from the leaf (`depth % N == 0`).
    EveryNLevels(u32),
    /// Compress with pseudo-random probability `p` (0.0–1.0).
    ///
    /// Uses `node.bloom_root[0]` as a deterministic pseudo-random value, so
    /// the decision is reproducible and requires no external RNG.
    RandomProbability(f64),
    /// Always compress — never fully evict.
    AlwaysCompress,
}

/// Full eviction / compression configuration for [`FMNForest`].
///
/// Create with [`EvictionStrategy::default()`] for sensible defaults, or
/// construct manually for fine-grained control.
#[derive(Clone, Debug)]
pub struct EvictionStrategy {
    /// Nodes with `depth_from_leaf < sparse_leaf_layers` store only the
    /// indices of their set bits ([`CachedBloom::Sparse`]) rather than the
    /// full bit array.  Set to 0 to disable sparse caching entirely.
    ///
    /// For paper params (m=20, k=2) the sparse representation is smaller than
    /// the full array for subtrees with fewer than ~16 384 leaves, so the
    /// default of 14 covers essentially all practical sizes below that.
    pub sparse_leaf_layers: u32,
    /// For nodes at `depth_from_leaf ≥ sparse_leaf_layers`, decide whether to
    /// keep an Elias-Fano copy or fully evict.
    pub compress_predicate: CompressPredicate,
}

impl Default for EvictionStrategy {
    fn default() -> Self {
        EvictionStrategy {
            sparse_leaf_layers: 10,
            compress_predicate: CompressPredicate::EveryNLevels(4),
        }
    }
}

// ---------------------------------------------------------------------------
// FMNNode
// ---------------------------------------------------------------------------

/// A node in a Forget-me-not Tree.
///
/// `bloom_root` is committed into the node's hash and stored (32 bytes)
/// for every node AT OR BELOW bucket height; above it the node carries no
/// filter at all and `bloom_root` is `None`. The full Bloom filter is held
/// in `bloom_cache` as a lazy cache: computed on first access via
/// [`get_bloom`] and freed via [`evict_bloom`].
///
/// The `None` case is not an evicted cache. There is no filter to
/// recompute, `get_bloom` must never be called on such a node, and the
/// node's digest comes from [`bare_node_digest`] instead of
/// [`node_digest`] — which is what stops a filter entering a proof at a
/// height no digest binds.
pub struct FMNNode {
    pub hash: [u8; 32],
    /// Bloom Merkle root (32 bytes) — `Some` at or below bucket height,
    /// `None` above it.
    pub bloom_root: Option<[u8; 32]>,
    pub left: Option<Arc<FMNNode>>,
    pub right: Option<Arc<FMNNode>>,
    /// Leaves under this node. `1` means this node IS a leaf.
    pub size: usize,
    /// Entries under this node — summed over the subtree. Never shapes the
    /// MMR; `size` does.
    pub n_entries: u64,
    /// Root of the leaf's entry trie. `Some` exactly for leaves.
    pub trie_root: Option<[u8; 32]>,
    /// The leaf's entries. `None` for interior nodes, and for a leaf
    /// reconstructed from its summary alone (fast open), which can serve
    /// covers from its filter but cannot open its trie.
    pub body: Option<Arc<LeafBody>>,
    /// Lazy Bloom filter cache — not part of the committed state.
    bloom_cache: Mutex<CachedBloom>,
    /// Cached hashes of the 4 quarter-subtrees at depth 2 of the bloom Merkle
    /// tree.  Survives bloom eviction; computed once during node construction.
    /// `None` for trees with `num_chunks < 4`.
    pub merkle_layer_cache: Option<[[u8; 32]; 4]>,
}

impl FMNNode {
    /// Is this node a leaf?
    ///
    /// Size, not the presence of children: a detached root or one rebuilt
    /// from its summary has no children either, and calling that a leaf is
    /// how a whole subtree could pass itself off as one.
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.size == 1
    }

    /// The leaf's entries, or an error naming what is missing. Leaves
    /// rebuilt from a summary carry a filter but no body.
    pub fn leaf_body(&self) -> Result<&Arc<LeafBody>, FmnError> {
        if !self.is_leaf() {
            return Err(FmnError::LeafNotFound("entries of an interior node".into()));
        }
        self.body.as_ref().ok_or(FmnError::NoStoredKey)
    }

    /// Approximate resident bytes of this node's entries — what a
    /// byte-bounded subtree cache must count alongside [`bloom_bytes`].
    pub fn leaf_bytes(&self) -> usize {
        self.body.as_ref().map_or(0, |b| b.approx_bytes())
    }
    /// This node with its subtree detached: same committed identity
    /// (`hash`, `bloom_root`, `size`) and the same filter cache, but no
    /// children.
    ///
    /// For an ingest path whose subtrees are already durable, the interior
    /// of a persisted tree is dead weight — everything the next epoch
    /// needs from an existing root is its summary and its filter (to
    /// union into a new parent), and the persist walk stops at known roots
    /// rather than descending. Detaching lets ingest memory scale with the
    /// number of roots, O(log n), instead of the leaf count.
    ///
    /// The result must NOT be used to serve proofs — those come from the
    /// store — and callers must keep the filter cache, or the parent built
    /// from this node cannot compute its own bloom.
    pub fn detached(&self) -> Arc<FMNNode> {
        let cache = {
            let guard = self.bloom_cache.lock().expect("bloom cache lock");
            clone_cache(&guard)
        };
        Arc::new(FMNNode {
            hash: self.hash,
            bloom_root: self.bloom_root,
            left: None,
            right: None,
            size: self.size,
            n_entries: self.n_entries,
            trie_root: self.trie_root,
            body: self.body.clone(),
            bloom_cache: Mutex::new(cache),
            merkle_layer_cache: self.merkle_layer_cache,
        })
    }

    /// An interior node rebuilt from its committed summary plus a filter
    /// recovered from storage — the detached shape [`detached`](Self::detached)
    /// produces, without ever having built the subtree underneath.
    ///
    /// This is what lets a store open without replaying its epochs. A
    /// commit needs exactly three things from each existing forest root:
    /// its `hash`, `bloom_root`, and `size` (which go into the next
    /// parent and the epoch bundle), and its filter's set-bit list
    /// (which `new_parent` unions and `compress_bloom_from_node` emits).
    /// All four are recoverable from the store's own node metas and
    /// filter artifacts, so the forest the engine needs can be
    /// reconstructed directly instead of rebuilt leaf by leaf.
    ///
    /// **`cache` must decode to exactly the set-bit list of the filter
    /// `bloom_root` commits to.** Nothing downstream re-derives it: the
    /// indices flow into the next epoch's parents, its bloom roots, and
    /// its committed bundle bytes, so a wrong list produces a forest that
    /// is internally consistent and permanently divergent. Callers verify
    /// by merkleizing the recovered filter and comparing against
    /// `bloom_root` BEFORE calling this.
    ///
    /// Which variant the cache uses is not load-bearing — `new_parent`'s
    /// sparse and dense branches agree on `bloom_root` and `hash`, and
    /// `compress_bloom_from_node` routes every variant through
    /// `compress_bloom_indices` on the same list. `merkle_layer_cache` is
    /// `None`: it is a proving accelerator, never read on a detached
    /// root, and never part of committed state.
    ///
    /// Above bucket height there is no filter: `bloom_root` is `None` and
    /// `cache` is [`SummaryCache::None`]. Nothing unions such a root into
    /// a parent's filter, because its parent has none either.
    ///
    /// Interior nodes only; a leaf is rebuilt from its record and entry
    /// window by `store::fast_open::leaf_from_record`.
    pub fn from_summary(
        hash: [u8; 32],
        bloom_root: Option<[u8; 32]>,
        size: usize,
        n_entries: u64,
        cache: SummaryCache,
    ) -> Arc<FMNNode> {
        debug_assert!(size > 1, "from_summary is for interior nodes");
        Arc::new(FMNNode {
            hash,
            bloom_root,
            left: None,
            right: None,
            size,
            n_entries,
            trie_root: None,
            body: None,
            bloom_cache: Mutex::new(cache_from_summary(cache)),
            merkle_layer_cache: None,
        })
    }

    /// Resident bytes of this node's cached filter, whatever form it is
    /// in. For callers holding many nodes in RAM (the serving layer's
    /// sub-band subtree cache) this is what makes a byte budget possible:
    /// the same node count spans orders of magnitude depending on filter
    /// density and the eviction state.
    pub fn bloom_bytes(&self) -> usize {
        match &*self.bloom_cache.lock().expect("bloom cache lock") {
            CachedBloom::None => 0,
            CachedBloom::Full(b) => b.bits.len(),
            CachedBloom::Sparse(v) => v.len() * 4,
            CachedBloom::EliasFano(v) => v.len(),
        }
    }

    // ------------------------------------------------------------------
    // Lazy Bloom filter access
    // ------------------------------------------------------------------

    /// Return the Bloom filter for this node, computing and caching it on
    /// first call.
    ///
    /// Sparse and EliasFano cache entries are reconstructed into a full
    /// `SimpleBloom` and the cache is upgraded to `Full` so that subsequent
    /// calls are O(1).  A `None` entry triggers reconstruction from children
    /// (stopping at the first Sparse/EliasFano/Full ancestor) or from the
    /// stored `key` for leaf nodes.
    ///
    /// # Panics
    /// A node above bucket height has no filter and never had one — there
    /// is nothing to reconstruct, and reconstructing the OR of its
    /// descendants would produce a filter no digest commits to. Every
    /// caller reaches this node only through a path that already branched
    /// on `bloom_root`, so arriving here is a bug, not a cache miss.
    pub fn get_bloom(&self, m: u32, k: u32, lam: u32) -> SimpleBloom {
        assert!(
            self.bloom_root.is_some(),
            "get_bloom on a node above bucket height, which carries no filter"
        );
        // Fast path: return or reconstruct from whatever is already cached.
        // Release the lock before recursing into children to avoid deadlock.
        {
            let guard = self.bloom_cache.lock().unwrap();
            match &*guard {
                CachedBloom::Full(bf) => {
                    return bf.clone();
                }
                CachedBloom::Sparse(indices) => {
                    // Reconstruct from sparse indices, then upgrade cache below.
                    let bf = SimpleBloom::from_sparse(indices, m, k, lam);
                    drop(guard);
                    *self.bloom_cache.lock().unwrap() = CachedBloom::Full(bf.clone());
                    return bf;
                }
                CachedBloom::EliasFano(data) => {
                    let indices = elias_fano_decode(data)
                        .expect("EF decoding failed");
                    let bf = SimpleBloom::from_sparse(&indices, m, k, lam);
                    drop(guard);
                    *self.bloom_cache.lock().unwrap() = CachedBloom::Full(bf.clone());
                    return bf;
                }
                CachedBloom::None => {} // cache miss — fall through
            }
        } // lock released here

        // Cache miss: reconstruct from children or entries, then cache as Full.
        let bf = if self.is_leaf() {
            // Leaf: reconstruct from its entries' labels (O(C·k) work).
            let body = self.body.as_ref().expect("leaf without a filter must have entries");
            let mut bf = SimpleBloom::new(m, k, lam);
            for label in body.labels() {
                bf.add(label);
            }
            bf
        } else {
            // Internal: OR children's filters.  Each child stops at its own
            // first non-None cache entry, so recursion depth is bounded by
            // the number of consecutive None-cache ancestors.
            let mut left_bf = self.left.as_ref().unwrap().get_bloom(m, k, lam);
            let right_bf = self.right.as_ref().unwrap().get_bloom(m, k, lam);
            left_bf.combine_or_into(&right_bf);
            left_bf
        };
        *self.bloom_cache.lock().unwrap() = CachedBloom::Full(bf.clone());
        bf
    }

    /// Return the sparse bit-index list if cheaply available, without
    /// upgrading the cache to `Full`.
    ///
    /// Returns `Some(indices)` for `Sparse` and `EliasFano` caches and for
    /// `None`-cache leaves (where the indices are computed from the stored
    /// key).  Returns `None` for `Full` and `None`-internal nodes — callers
    /// should fall back to the dense path.
    ///
    /// Also `None` for a node above bucket height, which has no filter to
    /// return. Such a node's only `None`-cache sibling case (a leaf) is
    /// excluded by the `bloom_root` check, so a caller that treats `None`
    /// as "fall back to the dense path" must itself have branched on
    /// `bloom_root` first.
    pub fn try_get_sparse(&self, m: u32, k: u32, _lam: u32) -> Option<Vec<u32>> {
        self.bloom_root?;
        let guard = self.bloom_cache.lock().unwrap();
        match &*guard {
            CachedBloom::Sparse(indices) => Some(indices.clone()),
            CachedBloom::EliasFano(data) => elias_fano_decode(data),
            CachedBloom::None if self.is_leaf() => {
                // Leaf with evicted cache: recompute bit positions from its
                // entries' labels.
                let body = self.body.as_ref()?;
                let mut indices: Vec<u32> = Vec::with_capacity(body.len() * k as usize);
                for label in body.labels() {
                    let positions = bloom_hashes_array::<8>(label, m, k);
                    indices.extend(positions[..k as usize].iter().map(|&p| p as u32));
                }
                drop(guard);
                indices.sort_unstable();
                indices.dedup();
                Some(indices)
            }
            _ => None,
        }
    }

    /// Return a tag describing the current bloom cache state.
    ///
    /// 0 = None, 1 = Full, 2 = Sparse, 4 = EliasFano (3 is unassigned).
    pub fn cache_tag(&self) -> u8 {
        let guard = self.bloom_cache.lock().unwrap();
        match &*guard {
            CachedBloom::None => 0,
            CachedBloom::Full(_) => 1,
            CachedBloom::Sparse(_) => 2,
            CachedBloom::EliasFano(_) => 4,
        }
    }

    /// Fully evict the cached Bloom filter to reduce memory usage.
    ///
    /// Pass `recursive = true` to evict all descendants as well.
    ///
    /// This is the original all-or-nothing eviction path.  For the smarter
    /// sparse/compressed eviction, use [`evict_or_compress`] instead.
    pub fn evict_bloom(&self, recursive: bool) {
        {
            let mut guard = self.bloom_cache.lock().unwrap();
            *guard = CachedBloom::None;
        }
        if recursive {
            if let Some(left) = &self.left {
                left.evict_bloom(true);
            }
            if let Some(right) = &self.right {
                right.evict_bloom(true);
            }
        }
    }

    // ------------------------------------------------------------------
    // Factory methods
    // ------------------------------------------------------------------

    /// Create a leaf node over one batch slice.
    ///
    /// The leaf's filter is the OR of every entry's label bits, its trie is
    /// the label-addressed trie over those entries, and its hash is
    /// [`leaf_digest`]. Labels must be distinct — epoch batches are
    /// deduplicated per label before they get here.
    pub fn leaf(entries: Vec<(Vec<u8>, Vec<u8>)>, m: u32, k: u32, lam: u32) -> Arc<Self> {
        let body = Arc::new(LeafBody::from_entries(entries));
        let n_entries = body.len();

        // Set-bit indices directly — avoids allocating a 2^m/8 byte array.
        let mut indices: Vec<u32> = Vec::with_capacity(n_entries * k as usize);
        for label in body.labels() {
            let positions = bloom_hashes_array::<8>(label, m, k);
            indices.extend(positions[..k as usize].iter().map(|&p| p as u32));
        }
        indices.sort_unstable();
        indices.dedup();
        let bloom_root = SimpleBloom::merkleize_sparse(&indices, m, k, lam);

        // A one-entry leaf sets k bits: the all-zero uniform collapse already
        // makes its proofs fast, so it keeps the plain sparse cache and no
        // layer cache. A full batch's filter is dense enough to want both,
        // in the same forms `new_parent` picks for an interior node.
        let (cache, merkle_layer_cache) = if n_entries == 1 {
            (CachedBloom::Sparse(indices), None)
        } else {
            let lc = if bloom_root == saturated_bloom_root(m, lam) {
                None
            } else {
                SimpleBloom::compute_layer_cache_sparse(&indices, m, k, lam)
            };
            (CachedBloom::EliasFano(elias_fano_encode(&indices, ef_universe(m))), lc)
        };

        let trie_root = body.trie().root();
        Arc::new(FMNNode {
            hash: leaf_digest(&trie_root, &bloom_root, n_entries as u32),
            bloom_root: Some(bloom_root),
            left: None,
            right: None,
            size: 1,
            n_entries: n_entries as u64,
            trie_root: Some(trie_root),
            body: Some(body),
            bloom_cache: Mutex::new(cache),
            merkle_layer_cache,
        })
    }

    // ------------------------------------------------------------------
    // Smart eviction
    // ------------------------------------------------------------------

    /// Apply an [`EvictionStrategy`] to this node's bloom cache.
    ///
    /// - If the cache is `Full`, it is converted to the appropriate representation
    ///   (Sparse, EliasFano, or None) based on `depth_from_leaf` and the strategy.
    /// - If the cache is already Sparse / EliasFano / None, it is left as-is.
    ///
    /// `depth_from_leaf` should equal `log₂(self.size)` (i.e.,
    /// `self.size.trailing_zeros()` for power-of-2 sizes used in FMN trees).
    pub(crate) fn evict_or_compress(&self, strategy: &EvictionStrategy, depth_from_leaf: u32) {
        let mut guard = self.bloom_cache.lock().unwrap();
        let full_bf = match &*guard {
            CachedBloom::Full(bf) => bf.clone(),
            _ => return, // already in a reduced form or evicted — leave as-is
        };

        *guard = if depth_from_leaf < strategy.sparse_leaf_layers {
            // Sparse zone: store only the set-bit indices.
            CachedBloom::Sparse(full_bf.to_sparse())
        } else {
            // Above the sparse threshold: compress or fully evict.
            let should_compress = match &strategy.compress_predicate {
                CompressPredicate::NeverCompress => false,
                CompressPredicate::AlwaysCompress => true,
                CompressPredicate::EveryNLevels(n) => depth_from_leaf % n == 0,
                CompressPredicate::RandomProbability(p) => {
                    // Deterministic pseudo-random using the node's bloom_root.
                    // A bare node never reaches here: its cache is `None`,
                    // so the `Full` match above already returned.
                    let byte = self.bloom_root.map_or(0, |r| r[0]);
                    (byte as f64 / 255.0) < *p
                }
            };
            if should_compress {
                let indices = full_bf.to_sparse();
                let ef_data = elias_fano_encode(&indices, ef_universe(full_bf.m));
                CachedBloom::EliasFano(ef_data)
            } else {
                CachedBloom::None
            }
        };
    }

    // ------------------------------------------------------------------
    // Lazy bit-level bloom checks
    // ------------------------------------------------------------------

    /// Check whether bit `pos` is set in this node's bloom filter
    /// without full bloom reconstruction.
    ///
    /// - `Full`: direct bit check, O(1).
    /// - `Sparse`: binary search on sorted indices, O(log count).
    /// - `EliasFano`: a point query on the encoding, no decoding.
    /// - `None` leaf: compute `bloom_hashes(key, m, k)` and check match.
    /// - `None` internal: `left[pos] || right[pos]` (parent = left OR right).
    ///
    /// With an [`EvictionStrategy`], None recursion depth is bounded.
    fn quick_check_bit(&self, pos: usize, m: u32, k: u32, lam: u32) -> bool {
        {
            let guard = self.bloom_cache.lock().unwrap();
            match &*guard {
                CachedBloom::Full(bf) => {
                    return (bf.bits[pos / 8] >> (pos % 8)) & 1 == 1;
                }
                CachedBloom::Sparse(indices) => {
                    return indices.binary_search(&(pos as u32)).is_ok();
                }
                CachedBloom::EliasFano(data) => {
                    return elias_fano_contains(data, pos as u32);
                }
                CachedBloom::None => {} // fall through
            }
        } // lock released

        if self.is_leaf() {
            // Leaf: set iff pos is one of some entry's k hash positions.
            let body = self.body.as_ref().expect("leaf without a filter must have entries");
            body.labels()
                .iter()
                .any(|label| bloom_hashes_array::<8>(label, m, k)[..k as usize].contains(&pos))
        } else {
            // Internal: parent = left OR right.
            // Bit set in parent iff set in left OR right (short-circuits).
            self.left.as_ref().unwrap().quick_check_bit(pos, m, k, lam)
                || self.right.as_ref().unwrap().quick_check_bit(pos, m, k, lam)
        }
    }

    /// Returns `true` if `key` is provably absent from this node's bloom
    /// (at least one of the k hash positions is zero).
    ///
    /// This is the lightweight counterpart of
    /// `get_bloom(m,k,lam).check_and_prove_zero(key)`: it determines
    /// absence without reconstructing the full `SimpleBloom`.
    /// Call `get_bloom()` + `check_and_prove_zero()` only after this
    /// returns `true` to generate the actual proof.
    ///
    /// # Panics
    /// Only nodes that have a filter can discharge a label; a caller must
    /// branch on `bloom_root` before asking.
    pub(crate) fn quick_check_bloom_absent(&self, key: &[u8], m: u32, k: u32, lam: u32) -> bool {
        assert!(
            self.bloom_root.is_some(),
            "bloom check on a node above bucket height, which carries no filter"
        );
        let positions = bloom_hashes_array::<8>(key, m, k);
        positions[..k as usize].iter().any(|&pos| !self.quick_check_bit(pos, m, k, lam))
    }

}

// ---------------------------------------------------------------------------
// FMNTree — single perfect binary tree
// ---------------------------------------------------------------------------

/// A single perfect binary Forget-me-not Merkle tree.
pub struct FMNTree {
    pub root: Arc<FMNNode>,
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    /// Leaves per bucket — the height above which nodes carry no filter.
    /// Must be a power of two.
    pub bucket_leaves: u64,
}

impl FMNTree {
    pub fn new(root: Arc<FMNNode>, m: u32, k: u32, lam: u32, bucket_leaves: u64) -> Self {
        check_bucket_leaves(bucket_leaves, "FMNTree::new");
        FMNTree { root, m, k, lam, bucket_leaves }
    }

    pub fn size(&self) -> usize {
        self.root.size
    }

    // ------------------------------------------------------------------
    // Membership proof
    // ------------------------------------------------------------------

    /// Prove membership of `label` in the leaf at position `leaf_index`.
    ///
    /// One Bloom opening, at the leaf. The ancestors contribute 65 bytes
    /// each — sibling hash, side, bloom root — because the auditor has
    /// already checked that every ancestor filter is the exact OR of its
    /// children's (see the `proofs` module docs). The value is taken from
    /// the leaf rather than supplied: the caller cannot pick it.
    pub fn prove_membership(
        &self,
        leaf_index: usize,
        label: &[u8],
    ) -> Result<MembershipProof, FmnError> {
        if leaf_index >= self.root.size {
            return Err(FmnError::IndexOutOfRange);
        }

        // Descend, collecting (parent_node, i_am_left) pairs top-down
        let mut stack: Vec<(Arc<FMNNode>, bool)> = Vec::new();
        let mut node = Arc::clone(&self.root);
        let mut idx = leaf_index;

        while !node.is_leaf() {
            let left = node
                .left
                .as_ref()
                .ok_or_else(|| FmnError::LeafNotFound("interior node without children".into()))?;
            let left_size = left.size;
            if idx < left_size {
                let child = Arc::clone(left);
                stack.push((Arc::clone(&node), true));
                node = child;
            } else {
                idx -= left_size;
                let child = Arc::clone(node.right.as_ref().unwrap());
                stack.push((Arc::clone(&node), false));
                node = child;
            }
        }
        let leaf = node;

        // Inside the leaf: the entry's place in the trie, and its value.
        let body = leaf.leaf_body()?;
        let trie = body.trie();
        let trie_idx = trie.index_of(&key_hash(label)).ok_or_else(|| {
            FmnError::LeafNotFound(format!("label {label:?} is not in leaf {leaf_index}"))
        })?;
        let value = trie.value(trie_idx).to_vec();
        let trie_proof = trie.prove_membership(trie_idx);

        // The proof's one Bloom opening. Saturation rule: a canonical
        // saturated root takes the canonical empty proof.
        let leaf_bloom_root = leaf.bloom_root.ok_or_else(|| {
            FmnError::LeafNotFound("leaf without a filter".into())
        })?;
        let leaf_bloom_proof = if leaf_bloom_root == saturated_bloom_root(self.m, self.lam) {
            saturated_multi_proof()
        } else {
            let bloom = leaf.get_bloom(self.m, self.k, self.lam);
            if let Some(ref lc) = leaf.merkle_layer_cache {
                bloom.prove_bit_set_multi_cached(label, lc)?
            } else {
                bloom.prove_bit_set_multi(label)?
            }
        };

        let path: Vec<MembershipLevel> = stack
            .iter()
            .rev()
            .map(|(parent, i_am_left)| {
                let sibling = if *i_am_left {
                    parent.right.as_ref().unwrap()
                } else {
                    parent.left.as_ref().unwrap()
                };
                MembershipLevel {
                    sibling_hash: sibling.hash,
                    i_am_left: *i_am_left,
                    bloom_root: parent.bloom_root,
                }
            })
            .collect();

        Ok(MembershipProof {
            key: label.to_vec(),
            value,
            tree_index: 0,
            n_entries: leaf.n_entries as u32,
            trie_proof,
            leaf_bloom_root,
            leaf_bloom_proof,
            path,
        })
    }

    /// Verify a membership proof against a tree root hash.
    pub fn verify_membership(
        proof: &MembershipProof,
        root_hash: &[u8; 32],
        m: u32,
        k: u32,
        lam: u32,
        bucket_leaves: u64,
    ) -> bool {
        crate::proofs::verify_membership(proof, root_hash, m, k, lam, bucket_leaves)
    }

    // ------------------------------------------------------------------
    // Non-membership proof
    // ------------------------------------------------------------------

    /// DFS-script non-membership proof over every leaf of this tree.
    pub fn prove_nonmembership(&self, key: &[u8]) -> Result<NonMembershipProof, FmnError> {
        let roots = [Arc::clone(&self.root)];
        let src =
            ForestSource::from_roots(&roots, self.m, self.k, self.lam, self.bucket_leaves);
        prover::prove_nonmembership(&src, key)
    }

    /// Verify a non-membership proof against a tree root hash and size.
    pub fn verify_nonmembership(
        proof: &NonMembershipProof,
        root_hash: &[u8; 32],
        tree_size: u64,
        m: u32,
        k: u32,
        lam: u32,
        bucket_leaves: u64,
    ) -> bool {
        crate::proofs::verify_nonmembership(
            proof, root_hash, tree_size, m, k, lam, bucket_leaves,
        )
    }

}

// ---------------------------------------------------------------------------
// FMNForest — MMR-style wrapper
// ---------------------------------------------------------------------------

/// Forget-me-not Forest: a collection of perfect binary trees (MMR-style).
///
/// Elements are appended in order.  The forest maintains at most one tree of
/// each power-of-two size, merging trees when they collide — exactly like binary
/// carry addition.
///
/// `current_epoch` counts commits for the epoch bundles; it enters no
/// digest. With one leaf per commit it equals `n_leaves`, and a leaf's
/// position is its epoch.
pub struct FMNForest {
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    /// Leaves per bucket — a power of two, so `b = log2(L)` is the
    /// bucket height and a closed bucket is exactly one node. Nodes of
    /// more than `L` leaves carry no Bloom filter.
    ///
    /// Part of what the forest COMMITS, not a tuning knob: it decides
    /// which nodes hash with [`node_digest`] and which with
    /// [`bare_node_digest`], so two forests built over the same leaves
    /// with different `bucket_leaves` have different roots.
    pub bucket_leaves: u64,
    /// Maximum entries in one leaf; `0` = unbounded (one leaf per epoch
    /// batch). A batch of N entries becomes `ceil(N / cap)` consecutive
    /// slices, one leaf each, carried in slice order. Cap 1 reproduces
    /// one-entry leaves as a regime.
    pub max_entries_per_leaf: u32,
    pub roots: Vec<Arc<FMNNode>>,
    /// FMN leaves — what the MMR shape is made of.
    pub n_leaves: usize,
    /// Entries across all leaves. Never shapes the MMR.
    pub n_entries: u64,
    pub current_epoch: u64,
    /// If true, children's Bloom filter caches are freed immediately after
    /// each carry-merge.  Memory usage during construction is bounded by
    /// O(log N × filter_size) instead of O(N × filter_size).
    ///
    /// When [`eviction_strategy`] is set this field is still kept `true`
    /// so that code inspecting it (e.g. `bulk_add`) knows eviction is active,
    /// but `eviction_strategy` takes precedence for the actual eviction logic.
    pub evict_on_merge: bool,
    /// Handle for a pending [`bulk_add`] background task.
    /// `None` when no work is in flight.  Resolved (via [`drain_pending`])
    /// at the start of every public method so callers always see a
    /// consistent forest state.
    pending: Option<thread::JoinHandle<FMNForest>>,
    /// Smart two-tier eviction/compression strategy.
    ///
    /// When `Some`, takes precedence over the plain `evict_on_merge` flag.
    /// Set via [`FMNForest::with_eviction_config`].
    eviction_strategy: Option<Arc<EvictionStrategy>>,
    /// Running filter over the OPEN bucket — see [`RunningFilter`].
    running: RunningFilter,
}

/// The running filter: the OR of the filters of every MMR tree of size
/// `< bucket_leaves`, equivalently of the leaves at positions
/// `[head & !(L−1), head)`.
///
/// It exists because a closed bucket answers an absence query in one
/// opening (its height-b node's filter covers the whole bucket) but the
/// OPEN bucket is up to `b` separate small trees, and opening each of them
/// is what made a monitor over recent history expensive. One committed
/// filter over the open bucket collapses that back to one opening, and
/// because it enters the head digest it is auditable per epoch with no new
/// bundle field.
///
/// It is fully DERIVED from the forest — [`FMNForest::recompute_running`]
/// rebuilds it from those trees, which is what open and fast open do — but
/// it is maintained incrementally on the commit path: re-ORing the open
/// bucket would move `O(b · 2^m)` bits per commit (1.4 GB at the m = 30
/// design point) where folding in one leaf's positions costs `O(k)`.
#[derive(Default)]
struct RunningFilter {
    /// Dense bits, allocated on first use. `None` IS the empty filter, not
    /// "unknown": an open bucket with no leaves in it has no set bits, and
    /// a scratch forest (one epoch's leaves, a deserialization target)
    /// must not pay `2^m / 8` bytes it will never read.
    bits: Option<SimpleBloom>,
    /// Memoised `merkleize` of `bits`, dropped on every change. Computing
    /// it is `O(2^m / lam)` chunk hashes, paid once per commit because it
    /// enters the head digest.
    root: Option<[u8; 32]>,
    /// Deep chunk-tree cache of `bits` at [`RUNNING_DEEP_SKIP`], built with
    /// `root` and dropped with it. Every proof that reaches the head opens
    /// the running filter, and without this each opening re-hashed the
    /// whole `2^m / lam`-chunk tree: ~0.3 s at m = 30 on the laptop, ~0.8 s
    /// on the serving machine, per lookup.
    deep: Option<Vec<[u8; 32]>>,
}

/// Skip levels of the running filter's deep cache: `2^(m - log2 lam - 5 + 1)`
/// hashes, 8.4 MB at m = 30, and at most 31 `h2` per opening below it.
pub const RUNNING_DEEP_SKIP: u32 = 5;

/// [`FMNForest::prove_zero_running`] for a caller that holds the running
/// filter's bits and cache apart from the forest.
pub fn prove_zero_running_with(
    bits: &SimpleBloom,
    deep: Option<&[[u8; 32]]>,
    key: &[u8],
) -> Option<BloomChunkProof> {
    match deep {
        Some(cache) => bits.check_and_prove_zero_deep_cached(key, cache, RUNNING_DEEP_SKIP),
        None => bits.check_and_prove_zero(key),
    }
}

impl FMNForest {
    /// A forest with the given Bloom parameters, leaf cap
    /// (`max_entries_per_leaf`; 0 = one leaf per batch) and bucket size.
    ///
    /// `bucket_leaves` must be a power of two and is passed explicitly at
    /// every construction site on purpose: it is part of what the forest
    /// commits (see the field), so a default would silently build a
    /// different forest than the caller's store, client, or bundle
    /// expects.
    pub fn new(m: u32, k: u32, lam: u32, max_entries_per_leaf: u32, bucket_leaves: u64) -> Self {
        check_bucket_leaves(bucket_leaves, "FMNForest::new");
        FMNForest {
            m,
            k,
            lam,
            bucket_leaves,
            max_entries_per_leaf,
            roots: Vec::new(),
            n_leaves: 0,
            n_entries: 0,
            current_epoch: 0,
            evict_on_merge: false,
            pending: None,
            eviction_strategy: None,
            running: RunningFilter::default(),
        }
    }

    pub fn with_evict(
        m: u32,
        k: u32,
        lam: u32,
        max_entries_per_leaf: u32,
        bucket_leaves: u64,
    ) -> Self {
        FMNForest {
            evict_on_merge: true,
            eviction_strategy: Some(Arc::new(EvictionStrategy::default())),
            ..Self::new(m, k, lam, max_entries_per_leaf, bucket_leaves)
        }
    }

    /// Create a forest with smart two-tier bloom eviction/compression.
    ///
    /// Unlike [`with_evict`], which fully drops cached Bloom filters on merge,
    /// this constructor keeps a compact representation:
    ///
    /// - Nodes within `strategy.sparse_leaf_layers` levels of the leaves store
    ///   only the indices of set bits ([`CachedBloom::Sparse`]).
    /// - Nodes above that threshold are either fully evicted or stored in
    ///   compressed form, according to `strategy.compress_predicate`.
    /// - On a cache miss, [`FMNNode::get_bloom`] reconstructs from the nearest
    ///   non-`None` ancestor rather than always traversing to the leaves.
    ///
    /// Pass [`EvictionStrategy::default()`] for sensible defaults.
    pub fn with_eviction_config(
        m: u32,
        k: u32,
        lam: u32,
        max_entries_per_leaf: u32,
        bucket_leaves: u64,
        strategy: EvictionStrategy,
    ) -> Self {
        FMNForest {
            evict_on_merge: true,
            eviction_strategy: Some(Arc::new(strategy)),
            ..Self::new(m, k, lam, max_entries_per_leaf, bucket_leaves)
        }
    }

    // ------------------------------------------------------------------
    // Parallel bulk insertion
    // ------------------------------------------------------------------

    /// Block until any pending [`bulk_add`] work completes, then merge its
    /// result into `self`.
    ///
    /// Called automatically at the top of every public method.
    ///
    /// **Recursion safety:** `self.pending.take()` sets `self.pending = None`
    /// *before* calling `bulk_merge`.  The `drain_pending` call inside
    /// `bulk_merge` therefore finds `None` and returns immediately.
    fn drain_pending(&mut self) {
        if let Some(handle) = self.pending.take() {
            let built = handle.join().expect("bulk_add background thread panicked");
            self.bulk_merge(&built);
        }
    }

    /// Append all `items` to the forest in insertion order, using parallel
    /// threads for tree construction.
    ///
    /// Returns **immediately**; the actual work runs in the background.
    /// Every subsequent public method call will block until the pending
    /// work has been merged in (via [`drain_pending`]).
    ///
    /// ## Parallelism & Memory
    /// The forest structure is determined by N's binary decomposition —
    /// each set bit gives one perfect binary tree.  For each tree, the
    /// leaves are split into power-of-2 **segments** and each segment's
    /// subtree is built by an independent worker thread (leaf creation +
    /// carry + eviction).  The segment roots are then merged via carry.
    ///
    /// This keeps all cores busy (leaf creation AND carry are parallelised)
    /// while bounding memory to O(P × log(N/P)) bloom filters, where P is
    /// the number of CPU cores.
    ///
    /// ## Determinism
    /// The resulting forest root is **bit-for-bit identical** to calling
    /// `append(k, v)` for each pair sequentially.  Segment boundaries
    /// align with the tree's internal structure, so splitting and merging
    /// produces the exact same node hashes as sequential carry.
    ///
    /// ## Panics
    /// If the background thread panics the panic is re-raised on the next
    /// call that triggers a drain.
    pub fn bulk_add(&mut self, items: Vec<(Vec<u8>, Vec<u8>)>) {
        // Drain any previously-pending work so we snapshot consistent params.
        self.drain_pending();

        if items.is_empty() {
            return;
        }

        let m     = self.m;
        let k     = self.k;
        let lam   = self.lam;
        let cap   = self.max_entries_per_leaf;
        let bl    = self.bucket_leaves;
        let evict = self.evict_on_merge;
        let eviction_strategy = self.eviction_strategy.clone();

        let handle = thread::spawn(move || {
            let n_threads = thread::available_parallelism()
                .map(|nz| nz.get())
                .unwrap_or(1);
            let leaves = build_leaves(items, m, k, lam, cap, n_threads);
            build_forest_bulk(leaves, m, k, lam, cap, bl, n_threads, evict, eviction_strategy)
        });

        self.pending = Some(handle);
    }

    /// [`bulk_add`](Self::bulk_add) without the background thread: builds
    /// with `n_threads` workers and merges the result before returning.
    ///
    /// The epoch pipeline needs this form. `bulk_add` publishes its work as
    /// a pending handle that only *public* methods drain, but the ingest
    /// path reads `forest.roots` directly and merges via `bulk_merge_tracked`
    /// (which drains `self`, not the forest it is merging FROM) — so an
    /// undrained handle there silently merges an empty forest.
    ///
    /// `n_threads <= 1` takes the sequential branch of the builder, which is
    /// `FMNNode::leaf` + `carry` — the same operations, in the same order,
    /// as [`append`](Self::append) — so it is a byte- and cache-exact
    /// escape hatch.
    pub fn bulk_add_sync(&mut self, items: Vec<(Vec<u8>, Vec<u8>)>, n_threads: usize) {
        self.drain_pending();
        if items.is_empty() {
            return;
        }
        let leaves =
            build_leaves(items, self.m, self.k, self.lam, self.max_entries_per_leaf, n_threads);
        self.bulk_add_leaves_sync(leaves, n_threads);
    }

    /// [`bulk_add_sync`](Self::bulk_add_sync) over leaves the caller
    /// already built (see [`build_leaves`]).
    ///
    /// The epoch pipeline needs this split: it persists each leaf and its
    /// summary before the leaves are carried into the forest, so it must
    /// hold them in slice order first.
    pub fn bulk_add_leaves_sync(&mut self, leaves: Vec<Arc<FMNNode>>, n_threads: usize) {
        self.drain_pending();
        if leaves.is_empty() {
            return;
        }
        let built = build_forest_bulk(
            leaves,
            self.m,
            self.k,
            self.lam,
            self.max_entries_per_leaf,
            self.bucket_leaves,
            n_threads,
            self.evict_on_merge,
            self.eviction_strategy.clone(),
        );
        self.bulk_merge(&built);
    }

    // ------------------------------------------------------------------
    // Mutation
    // ------------------------------------------------------------------

    /// Carry one already-built leaf into the forest.
    ///
    /// The counterpart of [`append`](Self::append) for a caller that
    /// reconstructs leaves rather than building them from a batch — the
    /// store's sub-band rebuilds, which read each leaf's entries back from
    /// disk. Leaves must arrive in position order.
    pub fn push_leaf(&mut self, leaf: Arc<FMNNode>) {
        self.drain_pending();
        debug_assert!(leaf.is_leaf(), "push_leaf takes a leaf");
        self.n_entries += leaf.n_entries;
        self.carry_leaf_at_head(leaf);
        self.n_leaves += 1;
    }

    /// Append a one-entry batch: a leaf holding just `(label, value)`.
    pub fn append(&mut self, label: &[u8], value: &[u8]) {
        self.drain_pending();
        let node = FMNNode::leaf(vec![(label.to_vec(), value.to_vec())], self.m, self.k, self.lam);
        self.carry_leaf_at_head(node);
        self.n_leaves += 1;
        self.n_entries += 1;
    }

    // ------------------------------------------------------------------
    // Running filter (over the open bucket)
    // ------------------------------------------------------------------

    /// The committed running-filter root, memoised.
    ///
    /// An empty open bucket — which is what a head at a bucket boundary
    /// has — commits `merkleize_sparse(&[])`, the same value an all-zero
    /// filter of these parameters produces. There is no separate "no
    /// running filter" encoding, so a verifier never has to decide between
    /// two representations of nothing.
    pub fn running_root(&mut self) -> [u8; 32] {
        self.drain_pending();
        self.running_root_now()
    }

    /// [`running_root`](Self::running_root) without draining pending work —
    /// for use from inside the carry paths, which have already drained and
    /// must not re-enter.
    fn running_root_now(&mut self) -> [u8; 32] {
        if let Some(root) = self.running.root {
            return root;
        }
        let root = match &self.running.bits {
            // Across cores: this is the commit path (every caller either
            // appended a leaf or is taking the head to publish), and at the
            // m = 30 design point the serial form is ~270 ms once the filter
            // is dense — the whole per-epoch budget. See `merkleize_par` for
            // why the incremental alternative does not pay.
            //
            // The deep cache is that same tree with its upper levels kept,
            // so building it IS the merkleize: its top cell is the root,
            // collapsed exactly as `merkleize` collapses (pinned by
            // `running_deep_cache_matches_merkleize_and_proofs`). Only the
            // saturated filter commits a constant instead.
            Some(bits) => {
                let deep = bits.compute_chunk_tree_cache_par(RUNNING_DEEP_SKIP);
                let root = if bits.is_saturated() {
                    saturated_bloom_root(self.m, self.lam)
                } else {
                    deep[0]
                };
                self.running.deep = Some(deep);
                root
            }
            None => SimpleBloom::merkleize_sparse(&[], self.m, self.k, self.lam),
        };
        self.running.root = Some(root);
        root
    }

    /// The running filter's deep chunk-tree cache (at
    /// [`RUNNING_DEEP_SKIP`]), for serving a zero-bit proof against it.
    /// `None` until the root has been memoised since the last change — the
    /// commit path and open both do that — and the caller then proves
    /// uncached, with the same bytes.
    pub fn running_deep_cache(&self) -> Option<&[[u8; 32]]> {
        self.running.root?;
        self.running.deep.as_deref()
    }

    /// Zero-bit chunk proof for `key` against the running filter: from the
    /// deep cache when there is one, otherwise by walking the bits. The two
    /// are byte-identical. `None` when the open bucket is empty, or when
    /// every one of the key's positions is set (a present label or a false
    /// positive — either way the caller falls back to the trees).
    pub fn prove_zero_running(&self, key: &[u8]) -> Option<BloomChunkProof> {
        prove_zero_running_with(self.running_bloom()?, self.running_deep_cache(), key)
    }

    /// [`running_root`](Self::running_root) for a caller holding the forest
    /// immutably: same value, but recomputed rather than memoised, and it
    /// does not drain pending bulk work (neither does reading `roots`, which
    /// such callers do already).
    pub fn running_root_uncached(&self) -> [u8; 32] {
        if let Some(root) = self.running.root {
            return root;
        }
        match &self.running.bits {
            Some(bits) => bits.merkleize(),
            None => SimpleBloom::merkleize_sparse(&[], self.m, self.k, self.lam),
        }
    }

    /// The running filter's bits, for serving a zero-bit proof against it.
    /// `None` when the open bucket is empty — there is nothing to prove
    /// absence in, and the caller must fall back to the trees.
    pub fn running_bloom(&self) -> Option<&SimpleBloom> {
        self.running.bits.as_ref()
    }

    /// True when the head sits on a bucket boundary, so the open bucket is
    /// empty and no `TAG_RUN` token may be emitted or expected.
    pub fn open_bucket_is_empty(&self) -> bool {
        self.n_leaves as u64 % self.bucket_leaves == 0
    }

    /// Rebuild the running filter from the open bucket's trees — its
    /// definition. Used where the incremental history is not available:
    /// after deserializing, after a fast open, and after a multi-leaf
    /// merge.
    pub fn recompute_running(&mut self) {
        self.running = RunningFilter::default();
        let (m, k, lam, l) = (self.m, self.k, self.lam, self.bucket_leaves);
        let small: Vec<Arc<FMNNode>> = self
            .roots
            .iter()
            .filter(|r| (r.size as u64) < l)
            .map(Arc::clone)
            .collect();
        for node in small {
            self.running_or_node(&node);
        }
        debug_assert_eq!((m, k, lam), (self.m, self.k, self.lam));
    }

    /// OR one node's filter into the running filter. The node must lie
    /// entirely inside the open bucket, i.e. have fewer than
    /// `bucket_leaves` leaves — a bigger node spans whole closed buckets
    /// and contributes nothing to the open one.
    fn running_or_node(&mut self, node: &FMNNode) {
        debug_assert!(
            (node.size as u64) < self.bucket_leaves,
            "only a tree inside the open bucket belongs to the running filter"
        );
        let (m, k, lam) = (self.m, self.k, self.lam);
        self.running.root = None;
        self.running.deep = None;
        let bits = self
            .running
            .bits
            .get_or_insert_with(|| SimpleBloom::new(m, k, lam));
        // Sparse when the node can offer it — one leaf's positions are k
        // per entry, against a 2^m/8-byte scan for the dense form.
        match node.try_get_sparse(m, k, lam) {
            Some(positions) => bits.set_positions(&positions),
            None => bits.or_in(&node.get_bloom(m, k, lam)),
        }
    }

    /// A bucket just closed: `node` is the height-b node covering it, so
    /// the running filter must be exactly that node's filter. Check it and
    /// reset, leaving the next bucket's filter empty.
    ///
    /// This is the server's own consistency check, not a security check —
    /// the auditor recomputes the same equality from the published leaf
    /// positions (its bucket-close check). It is an assertion because a mismatch means the
    /// incremental maintenance has diverged from the tree the forest
    /// committed, and every head published after that point would be
    /// wrong.
    fn running_close_bucket(&mut self, node: &FMNNode) {
        let running = self.running_root_now();
        let committed = node
            .bloom_root
            .expect("a height-b node is at bucket height and carries a filter");
        assert_eq!(
            running, committed,
            "running filter disagrees with the {}-leaf bucket it just closed",
            node.size
        );
        self.running = RunningFilter::default();
    }

    /// Carry `node` into the roots, returning the node of exactly
    /// `bucket_leaves` leaves the cascade created, if it created one — that
    /// is a bucket closing, and the caller folds the running filter into it
    /// (see [`running_close_bucket`](Self::running_close_bucket)).
    ///
    /// The running filter is the caller's business rather than this
    /// function's because only the caller knows what it appended: one leaf
    /// at the head (so the accumulated bits are that bucket's) or a whole
    /// subtree from another forest (so they are not).
    #[must_use = "a closed bucket must be folded into the running filter"]
    fn carry(&mut self, node: Arc<FMNNode>) -> Option<Arc<FMNNode>> {
        let mut closed: Option<Arc<FMNNode>> = None;
        self.roots.push(node);
        let mut i = self.roots.len() - 1;
        while i > 0 && self.roots[i].size == self.roots[i - 1].size {
            let right = self.roots.remove(i);
            let left = self.roots.remove(i - 1);
            let parent = new_parent(left.clone(), right.clone(), self.m, self.k, self.lam, self.bucket_leaves, self.eviction_strategy.as_deref());
            if parent.size as u64 == self.bucket_leaves {
                closed = Some(Arc::clone(&parent));
            }
            if let Some(ref strategy) = self.eviction_strategy {
                // Smart eviction: sparse / compressed / evict based on depth.
                // depth_from_leaf = log₂(size) for a perfect-binary-tree node.
                left.evict_or_compress(strategy, left.size.trailing_zeros());
                right.evict_or_compress(strategy, right.size.trailing_zeros());
            } else if self.evict_on_merge {
                // Original full eviction.
                left.evict_bloom(false);
                right.evict_bloom(false);
            }
            self.roots.insert(i - 1, parent);
            if i > 0 { i -= 1; }
        }
        closed
    }

    /// Append one leaf at the head and keep the running filter with it: OR
    /// the leaf in, and if that leaf completed the bucket, check the
    /// accumulated bits against the bucket's own node and start the next
    /// one empty.
    fn carry_leaf_at_head(&mut self, leaf: Arc<FMNNode>) {
        // At `bucket_leaves == 1` every leaf is its own bucket, so the open
        // bucket is always empty and there is nothing to accumulate.
        let in_open_bucket = (leaf.size as u64) < self.bucket_leaves;
        if in_open_bucket {
            self.running_or_node(&leaf);
        }
        let closed = self.carry(leaf);
        if let (true, Some(bucket)) = (in_open_bucket, closed) {
            self.running_close_bucket(&bucket);
        }
    }

    /// Merge another forest into this one (in left-to-right order).
    pub fn merge(&mut self, other: &FMNForest) {
        self.drain_pending();
        assert_eq!(
            (self.m, self.k, self.lam, self.max_entries_per_leaf, self.bucket_leaves),
            (other.m, other.k, other.lam, other.max_entries_per_leaf, other.bucket_leaves),
        );
        for root in &other.roots {
            let _ = self.carry(Arc::clone(root));
        }
        self.n_leaves += other.n_leaves;
        self.n_entries += other.n_entries;
        // Whole subtrees were carried, not leaves at the head, so there is
        // no incremental history to extend: take the running filter from the
        // definition instead.
        self.recompute_running();
    }

    /// Bulk-merge `other` into `self` using a stack-based O(log N) algorithm.
    ///
    /// All roots are interleaved by size (old before new on ties) and
    /// carried, so when `other` holds a single leaf this is exactly the
    /// sequential MMR append and leaf order is creation order — the
    /// invariant every commit path keeps. Merging a multi-leaf forest can
    /// interleave old and new subtrees; such forests are only built by
    /// tests.
    pub fn bulk_merge(&mut self, other: &FMNForest) {
        self.bulk_merge_tracked(other, |_, _, _| {});
    }

    /// Like [`bulk_merge`] but calls `on_merge(left, right, parent)` after each
    /// carry-merge, allowing the caller to record merge events for proofs.
    pub fn bulk_merge_tracked<F>(&mut self, other: &FMNForest, mut on_merge: F)
    where
        F: FnMut(&Arc<FMNNode>, &Arc<FMNNode>, &Arc<FMNNode>),
    {
        self.drain_pending();
        assert_eq!(
            (self.m, self.k, self.lam, self.max_entries_per_leaf, self.bucket_leaves),
            (other.m, other.k, other.lam, other.max_entries_per_leaf, other.bucket_leaves),
        );

        // Interleave all trees sorted by size descending, old before new for ties.
        let mut all_trees: Vec<(Arc<FMNNode>, bool)> = self
            .roots
            .iter()
            .map(|r| (Arc::clone(r), false))
            .chain(other.roots.iter().map(|r| (Arc::clone(r), true)))
            .collect();
        all_trees.sort_by_key(|(r, is_new)| (-(r.size as i64), *is_new as i64));

        // One appended leaf at the head is the commit path, and the only
        // shape whose running filter can be extended incrementally: fold it
        // in now, and below check it against the bucket it closes. Anything
        // wider interleaves old and new subtrees, so the running filter is
        // taken from its definition afterwards instead.
        let appended_leaf: Option<Arc<FMNNode>> = (other.n_leaves == 1
            && other.roots.len() == 1
            && other.roots[0].is_leaf())
        .then(|| Arc::clone(&other.roots[0]));
        if let Some(leaf) = &appended_leaf {
            if (leaf.size as u64) < self.bucket_leaves {
                self.running_or_node(leaf);
            }
        }
        let mut closed: Option<Arc<FMNNode>> = None;

        let mut stack: Vec<Arc<FMNNode>> = Vec::new();
        for (node, _) in all_trees {
            stack.push(node);
            while stack.len() >= 2
                && stack[stack.len() - 1].size == stack[stack.len() - 2].size
            {
                let right = stack.pop().unwrap();
                let left = stack.pop().unwrap();
                let parent = new_parent(left.clone(), right.clone(), self.m, self.k, self.lam, self.bucket_leaves, self.eviction_strategy.as_deref());
                if parent.size as u64 == self.bucket_leaves {
                    closed = Some(Arc::clone(&parent));
                }
                on_merge(&left, &right, &parent);
                if let Some(ref strategy) = self.eviction_strategy {
                    left.evict_or_compress(strategy, left.size.trailing_zeros());
                    right.evict_or_compress(strategy, right.size.trailing_zeros());
                } else if self.evict_on_merge {
                    left.evict_bloom(false);
                    right.evict_bloom(false);
                }
                stack.push(parent);
            }
        }

        self.roots = stack;
        self.n_leaves += other.n_leaves;
        self.n_entries += other.n_entries;
        match appended_leaf {
            Some(leaf) if (leaf.size as u64) < self.bucket_leaves => {
                if let Some(bucket) = closed {
                    self.running_close_bucket(&bucket);
                }
            }
            // A bucket of one leaf never accumulates, and a multi-leaf merge
            // has no single-leaf history to extend.
            Some(_) => {}
            None if other.n_leaves > 0 => self.recompute_running(),
            None => {}
        }
    }

    /// Build a forest by appending each `(label, value)` pair as its own
    /// one-entry batch.
    pub fn bulk_from<I>(
        items: I,
        m: u32,
        k: u32,
        lam: u32,
        max_entries_per_leaf: u32,
        bucket_leaves: u64,
    ) -> Self
    where
        I: IntoIterator<Item = (Vec<u8>, Vec<u8>)>,
    {
        let mut forest = Self::new(m, k, lam, max_entries_per_leaf, bucket_leaves);
        for (label, value) in items {
            forest.append(&label, &value);
        }
        forest
    }

    pub fn len(&mut self) -> usize {
        self.drain_pending();
        self.n_leaves
    }

    pub fn is_empty(&mut self) -> bool {
        self.drain_pending();
        self.n_leaves == 0
    }

    // ------------------------------------------------------------------
    // Memory management
    // ------------------------------------------------------------------

    /// Free (or compress) Bloom filter memory from all internal (non-root) nodes.
    ///
    /// Root-level Bloom filters are kept cached because they are needed
    /// for non-membership proofs against the root.
    ///
    /// When an [`EvictionStrategy`] is configured (via [`with_eviction_config`]),
    /// the smart path is used: nodes near the leaves are stored as sparse
    /// bit-index sets and nodes higher up are optionally compressed rather than
    /// fully evicted.  Without a strategy, the original full-eviction path is
    /// used.
    pub fn evict_internal_blooms(&mut self) {
        self.drain_pending();
        if let Some(strategy) = self.eviction_strategy.clone() {
            for root in &self.roots {
                if let (Some(left), Some(right)) = (&root.left, &root.right) {
                    let child_depth = root.size.trailing_zeros() - 1;
                    Self::evict_subtree_smart(left,  &strategy, child_depth);
                    Self::evict_subtree_smart(right, &strategy, child_depth);
                }
            }
        } else {
            for root in &self.roots {
                if root.left.is_some() {
                    root.left.as_ref().unwrap().evict_bloom(true);
                    root.right.as_ref().unwrap().evict_bloom(true);
                }
            }
        }
    }

    /// Recursively apply smart eviction to a subtree rooted at `node`.
    ///
    /// `depth` is the depth of `node` from the leaf (0 = leaf).
    fn evict_subtree_smart(node: &Arc<FMNNode>, strategy: &EvictionStrategy, depth: u32) {
        node.evict_or_compress(strategy, depth);
        if depth > 0 {
            if let (Some(left), Some(right)) = (&node.left, &node.right) {
                Self::evict_subtree_smart(left,  strategy, depth - 1);
                Self::evict_subtree_smart(right, strategy, depth - 1);
            }
        }
    }

    // ------------------------------------------------------------------
    // Commitment
    // ------------------------------------------------------------------

    /// Rolling accumulator over all tree roots.
    ///
    /// `acc = h(FOREST_PREFIX || acc || root.hash)` for each root.
    pub fn forest_root(&mut self) -> [u8; 32] {
        self.drain_pending();
        let mut acc = [0u8; 32];
        for r in &self.roots {
            acc = h3(&[FOREST_PREFIX], &acc, &r.hash);
        }
        let running = self.running_root_now();
        h3(&[HEAD_PREFIX], &acc, &running)
    }

    /// The [`FOREST_PREFIX`] fold over the roots alone, without the running
    /// filter — the inner half of [`forest_root`](Self::forest_root).
    ///
    /// Exposed because the auditor rebuilds the head from tree summaries and
    /// its own running filter, and both sides must fold identically.
    pub fn rolling_roots(&mut self) -> [u8; 32] {
        self.drain_pending();
        let mut acc = [0u8; 32];
        for r in &self.roots {
            acc = h3(&[FOREST_PREFIX], &acc, &r.hash);
        }
        acc
    }

    /// Detach every root's subtree, keeping only the roots themselves
    /// (see [`FMNNode::detached`]). Forest identity is unchanged — the
    /// root hashes, sizes, epochs, and filters are all preserved — so
    /// `forest_root`, epoch-bundle construction, and the next
    /// `bulk_merge` behave identically.
    ///
    /// For an ingest pipeline that has already persisted those subtrees,
    /// this turns memory from O(n) into O(log n): at 2^23 leaves the RAM
    /// forest was 13-29 GB, and at the 2^31 design point it would not fit
    /// at all. Proofs must come from the store afterwards — the interior
    /// nodes are gone.
    pub fn detach_subtrees(&mut self) {
        self.drain_pending();
        for root in &mut self.roots {
            if root.left.is_some() {
                *root = root.detached();
            }
        }
    }

    // ------------------------------------------------------------------
    // Membership proof (index-based)
    // ------------------------------------------------------------------

    /// Prove membership of `label` in the leaf at `leaf_index` within the
    /// tree at position `tree_idx` in the forest's roots.
    ///
    /// This is the preferred API: the caller maintains its own
    /// label → (tree_idx, leaf_index) mapping. The value comes from the
    /// leaf itself. Internally delegates to [`FMNTree::prove_membership`].
    pub fn prove_membership_by_index(
        &mut self,
        tree_idx: usize,
        leaf_index: usize,
        label: &[u8],
    ) -> Result<MembershipProof, FmnError> {
        self.drain_pending();
        if tree_idx >= self.roots.len() {
            return Err(FmnError::IndexOutOfRange);
        }
        let root = Arc::clone(&self.roots[tree_idx]);
        let tree = FMNTree::new(root, self.m, self.k, self.lam, self.bucket_leaves);
        let mut proof = tree.prove_membership(leaf_index, label)?;
        proof.tree_index = tree_idx as u16;
        Ok(proof)
    }

    /// Convert a global insertion index to `(tree_idx, local_leaf_idx)`.
    ///
    /// Only correct for forests built exclusively with [`append`] (or
    /// [`bulk_add`]) — **not** after [`bulk_merge`] / [`bulk_merge_tracked`],
    /// which reorder trees by size.
    ///
    /// Returns `None` if `global_index >= n_leaves`.
    pub fn locate_by_global_index(&mut self, global_index: usize) -> Option<(usize, usize)> {
        self.drain_pending();
        if global_index >= self.n_leaves {
            return None;
        }
        let mut remaining = global_index;
        for (tree_idx, root) in self.roots.iter().enumerate() {
            if remaining < root.size {
                return Some((tree_idx, remaining));
            }
            remaining -= root.size;
        }
        None
    }

    /// Verify a membership proof against a specific tree root hash.
    pub fn verify_membership(
        proof: &MembershipProof,
        tree_root_hash: &[u8; 32],
        m: u32,
        k: u32,
        lam: u32,
        bucket_leaves: u64,
    ) -> bool {
        crate::proofs::verify_membership(proof, tree_root_hash, m, k, lam, bucket_leaves)
    }

    // ------------------------------------------------------------------
    // Non-membership proof
    // ------------------------------------------------------------------

    pub fn prove_nonmembership(&mut self, key: &[u8]) -> Result<NonMembershipProof, FmnError> {
        self.drain_pending();
        prover::prove_nonmembership(&ForestSource::new(self), key)
    }

    /// Verify a forest-level non-membership proof. The covering set must
    /// tile every leaf of the forest exactly once (no gaps, no overlaps).
    pub fn verify_nonmembership(
        &mut self,
        proof: &NonMembershipProof,
        m: u32,
        k: u32,
        lam: u32,
    ) -> bool {
        self.drain_pending();
        let running = self.running_root();
        let root_hashes: Vec<[u8; 32]> = self.roots.iter().map(|r| r.hash).collect();
        verify_nonmembership_inner(
            proof,
            &root_hashes,
            self.n_leaves as u64,
            None,
            Some(&running),
            m,
            k,
            lam,
            self.bucket_leaves,
        )
    }

    // ------------------------------------------------------------------
    // Epoch-pruned non-membership
    // ------------------------------------------------------------------

    /// Absence of `key` from every leaf committed after epoch
    /// `since_epoch` (positions `[since_epoch, n_leaves)`); every earlier
    /// node is a positional cover.
    pub fn prove_nonmembership_since(
        &mut self,
        key: &[u8],
        since_epoch: u64,
    ) -> Result<NonMembershipProof, FmnError> {
        self.drain_pending();
        prover::prove_nonmembership_since(&ForestSource::new(self), key, since_epoch)
    }

    /// Verify an absence proof over the leaves committed after epoch
    /// `since_epoch`. Covers must still tile every leaf; the verifier
    /// decides from position alone which ones may be bare.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_nonmembership_since(
        proof: &NonMembershipProof,
        tree_root_hashes: &[[u8; 32]],
        total_leaves: u64,
        since_epoch: u64,
        running_root: Option<&[u8; 32]>,
        m: u32,
        k: u32,
        lam: u32,
        bucket_leaves: u64,
    ) -> bool {
        verify_nonmembership_inner(
            proof,
            tree_root_hashes,
            total_leaves,
            Some(since_epoch),
            running_root,
            m,
            k,
            lam,
            bucket_leaves,
        )
    }

    // ------------------------------------------------------------------
    // Latest-entry proof
    // ------------------------------------------------------------------

    /// Prove that the entry for `key` committed in `entry_epoch` (the leaf
    /// at position `entry_epoch − 1`) is the most recent one: membership
    /// of the entry plus absence of `key` over every later leaf.
    ///
    /// Errors if that leaf does not hold `key`.
    pub fn prove_latest(&mut self, key: &[u8], entry_epoch: u64) -> Result<LatestProof, FmnError> {
        self.drain_pending();
        prover::prove_latest(&ForestSource::new(self), key, prover::EntryAt::epoch(entry_epoch))
    }

    /// Verify a [`LatestProof`].
    ///
    /// Thin wrapper over [`crate::proofs::verify_latest`].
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
        crate::proofs::verify_latest(
            proof, tree_root_hashes, total_leaves, running_root, m, k, lam, bucket_leaves,
        )
    }
}

// ---------------------------------------------------------------------------
// Helper — parallel bulk forest construction
// ---------------------------------------------------------------------------

/// Split a batch of `n` entries into the leaf slices a cap implies.
///
/// `cap == 0` is unbounded: the whole batch is one leaf. Otherwise the
/// batch becomes `ceil(n / cap)` consecutive slices, every one but the
/// last holding exactly `cap` entries — the canonical shape a client
/// checks. An empty batch produces no slices.
pub fn slice_batch(n: usize, cap: u32) -> Vec<(usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    let step = if cap == 0 { n } else { cap as usize };
    let mut out = Vec::with_capacity(n.div_ceil(step));
    let mut lo = 0;
    while lo < n {
        let hi = (lo + step).min(n);
        out.push((lo, hi));
        lo = hi;
    }
    out
}

/// Build one leaf per slice of `entries`, in slice order.
///
/// Leaves are independent of each other, so the slices are built on up to
/// `n_threads` workers; the returned order is the batch's order regardless
/// of thread count, which is what keeps the forest identical across
/// ingest widths.
pub fn build_leaves(
    entries: Vec<(Vec<u8>, Vec<u8>)>,
    m: u32,
    k: u32,
    lam: u32,
    cap: u32,
    n_threads: usize,
) -> Vec<Arc<FMNNode>> {
    let slices = slice_batch(entries.len(), cap);
    if slices.is_empty() {
        return Vec::new();
    }
    let build_one = |(lo, hi): (usize, usize)| -> Arc<FMNNode> {
        FMNNode::leaf(entries[lo..hi].to_vec(), m, k, lam)
    };
    if n_threads <= 1 || slices.len() == 1 {
        return slices.into_iter().map(build_one).collect();
    }
    // One chunk of consecutive slices per worker; concatenating the
    // chunks restores slice order.
    let per_worker = slices.len().div_ceil(n_threads.min(slices.len()));
    let entries = &entries;
    thread::scope(|s| {
        let handles: Vec<_> = slices
            .chunks(per_worker)
            .map(|chunk| {
                s.spawn(move || {
                    chunk
                        .iter()
                        .map(|&(lo, hi)| FMNNode::leaf(entries[lo..hi].to_vec(), m, k, lam))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("leaf build worker panicked"))
            .collect()
    })
}

/// Build a forest from already-built `leaves` using up to `n_threads`
/// workers.
///
/// Shared by [`FMNForest::bulk_add`] (on a background thread) and
/// [`FMNForest::bulk_add_leaves_sync`] (inline). The result is bit-for-bit
/// identical to carrying the leaves one at a time: N's binary
/// decomposition fixes the tree shape, and segment boundaries are
/// power-of-2 aligned, so splitting and re-carrying produces the same node
/// hashes as sequential carry — independent of `n_threads`.
///
/// Segment forests mirror the caller's eviction configuration. Hard-coding
/// `with_evict` when the caller has none would leave segment-internal nodes
/// below `sparse_leaf_layers` holding [`CachedBloom::Sparse`] with no
/// `merkle_layer_cache`, where sequential append leaves
/// [`CachedBloom::EliasFano`] plus a layer cache (the `use_sparse` branch
/// of [`new_parent`]). Both forms serve
/// `try_get_sparse`, so nothing was incorrect — but the cache state a
/// caller gets should not depend on which builder ran.
#[allow(clippy::too_many_arguments)]
fn build_forest_bulk(
    leaves: Vec<Arc<FMNNode>>,
    m: u32,
    k: u32,
    lam: u32,
    cap: u32,
    bucket_leaves: u64,
    n_threads: usize,
    evict: bool,
    eviction_strategy: Option<Arc<EvictionStrategy>>,
) -> FMNForest {
    let items = leaves;
    let n = items.len();
    // Never more workers than leaves.
    let n_threads = n_threads.max(1).min(n.max(1));

    let make_forest = |strategy: &Option<Arc<EvictionStrategy>>| match strategy {
        Some(s) => {
            FMNForest::with_eviction_config(m, k, lam, cap, bucket_leaves, (**s).clone())
        }
        None if evict => FMNForest::with_evict(m, k, lam, cap, bucket_leaves),
        None => FMNForest::new(m, k, lam, cap, bucket_leaves),
    };

    let mut result = make_forest(&eviction_strategy);

    // ── Binary decomposition ────────────────────────────────────────────
    // N's binary representation tells us the tree sizes. For each tree we
    // either build it in parallel (large) or sequentially (small). This
    // mirrors exactly what sequential carry would produce, because segment
    // boundaries align with the tree's internal structure.
    let mut offset = 0;
    let mut remaining = n;
    while remaining > 0 {
        let tree_bits = usize::BITS - 1 - remaining.leading_zeros();
        let tree_size = 1usize << tree_bits;
        let tree_items = &items[offset..offset + tree_size];

        if tree_size > n_threads * 2 && n_threads > 1 {
            // ── Parallel segment build ──────────────────
            // Split into ≥ n_threads power-of-2 segments.
            // j = ceil(log₂(n_threads)), so 2^j ≥ n_threads.
            let j = usize::BITS - (n_threads - 1).leading_zeros();
            let seg_bits = tree_bits.saturating_sub(j);
            let seg_size = (1usize << seg_bits).max(1);

            let segment_roots: Vec<Arc<FMNNode>> = thread::scope(|s| {
                let handles: Vec<_> = tree_items
                    .chunks(seg_size)
                    .map(|chunk| {
                        let eviction_strategy = eviction_strategy.clone();
                        s.spawn(move || {
                            // Each worker builds its segment via sequential
                            // carry, under the caller's cache configuration.
                            let mut seg_forest = match &eviction_strategy {
                                Some(strat) => FMNForest::with_eviction_config(
                                    m,
                                    k,
                                    lam,
                                    cap,
                                    bucket_leaves,
                                    (**strat).clone(),
                                ),
                                None if evict => {
                                    FMNForest::with_evict(m, k, lam, cap, bucket_leaves)
                                }
                                None => FMNForest::new(m, k, lam, cap, bucket_leaves),
                            };
                            for leaf in chunk {
                                seg_forest.n_entries += leaf.n_entries;
                                let _ = seg_forest.carry(Arc::clone(leaf));
                                seg_forest.n_leaves += 1;
                            }
                            // Segment size is a power of 2, so carry merges
                            // everything into a single root.
                            debug_assert_eq!(seg_forest.roots.len(), 1);
                            seg_forest.roots.into_iter().next().unwrap()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("segment build panicked"))
                    .collect()
            });

            // Carry segment roots into result forest. Equal-sized roots
            // trigger the carry cascade, which merges them pairwise — same
            // tree as sequential carry.
            for root in segment_roots {
                result.n_entries += root.n_entries;
                let _ = result.carry(root);
            }
            result.n_leaves += tree_size;
        } else {
            // ── Small tree: sequential build ────────────
            for leaf in tree_items {
                result.n_entries += leaf.n_entries;
                let _ = result.carry(Arc::clone(leaf));
                result.n_leaves += 1;
            }
        }

        offset += tree_size;
        remaining -= tree_size;
    }

    // The segment builders carried into scratch forests, so nothing has kept
    // this one's running filter: derive it from the roots, so that every
    // FMNForest in existence has a running filter matching its own trees.
    result.recompute_running();
    result
}

// ---------------------------------------------------------------------------
// Helper — new_parent with correct size
// ---------------------------------------------------------------------------

/// The parent of two equal-sized siblings.
///
/// Branches on the RESULTING size, not the children's: a parent of more
/// than `bucket_leaves` leaves carries no filter, hashes with
/// [`bare_node_digest`], and — the point of the whole design — never
/// computes the OR of its children at all. The OR of two 2^27-bit filters
/// per merge, and the auditor state to keep them, is exactly what carrying
/// filters above bucket height costs.
///
/// A closing cascade switches form mid-cascade: merging two `L/2` trees
/// gives the filtered bucket root, and the very next carry gives a bare
/// node above it.
#[allow(clippy::too_many_arguments)]
fn new_parent(
    left: Arc<FMNNode>,
    right: Arc<FMNNode>,
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
    eviction_strategy: Option<&EvictionStrategy>,
) -> Arc<FMNNode> {
    let combined_size = left.size + right.size;
    let depth_from_leaf = combined_size.trailing_zeros();

    if !size_has_filter(combined_size as u64, bucket_leaves) {
        // Above bucket height: no filter is computed, cached, or
        // committed. The children keep whatever filters their own heights
        // give them (the bucket roots below still have theirs); nothing
        // here reads them.
        let hash = bare_node_digest(&left.hash, &right.hash);
        let n_entries = left.n_entries + right.n_entries;
        return Arc::new(FMNNode {
            hash,
            bloom_root: None,
            left: Some(left),
            right: Some(right),
            size: combined_size,
            n_entries,
            trie_root: None,
            body: None,
            bloom_cache: Mutex::new(CachedBloom::None),
            merkle_layer_cache: None,
        });
    }

    // Use sparse path when the eviction strategy says this node will be stored
    // as Sparse (depth_from_leaf < sparse_leaf_layers).
    let use_sparse = eviction_strategy
        .map(|s| depth_from_leaf < s.sparse_leaf_layers)
        .unwrap_or(false);

    // Always try sparse path first: avoids allocating the full 2^m/8 byte
    // bloom array.  Falls back to dense only when a child holds a `Full`
    // cache and cannot provide sparse indices.
    let left_sparse = left.try_get_sparse(m, k, lam);
    let right_sparse = right.try_get_sparse(m, k, lam);

    let (bloom_cache, bloom_root, merkle_layer_cache) = match (left_sparse, right_sparse) {
        (Some(a), Some(b)) => {
            let merged = combine_or_sparse(&a, &b);
            let root = SimpleBloom::merkleize_sparse(&merged, m, k, lam);
            if use_sparse {
                // Small subtrees: store as Sparse indices, skip layer cache.
                (CachedBloom::Sparse(merged), root, None)
            } else {
                // Large subtrees: store as EF-encoded for compactness,
                // compute layer cache for proof generation.
                let lc = SimpleBloom::compute_layer_cache_sparse(&merged, m, k, lam);
                let ef_data = elias_fano_encode(&merged, ef_universe(m));
                (CachedBloom::EliasFano(ef_data), root, lc)
            }
        }
        _ => {
            // Fallback: a child holds a `Full` cache.
            let mut bf = left.get_bloom(m, k, lam);
            bf.combine_or_into(&right.get_bloom(m, k, lam));
            if use_sparse {
                let root = bf.merkleize();
                let sparse = bf.to_sparse();
                (CachedBloom::Sparse(sparse), root, None)
            } else {
                // Saturation rule: merkleize() yields the canonical constant
                // for a fully saturated filter; proofs against it are empty
                // and never consult a layer cache.
                let root = bf.merkleize();
                let lc = if root == saturated_bloom_root(m, lam) {
                    None
                } else {
                    bf.compute_layer_cache()
                };
                let indices = bf.to_sparse();
                let ef_data = elias_fano_encode(&indices, ef_universe(m));
                (CachedBloom::EliasFano(ef_data), root, lc)
            }
        }
    };

    let node_hash = node_digest(&left.hash, &right.hash, &bloom_root);
    let n_entries = left.n_entries + right.n_entries;
    Arc::new(FMNNode {
        hash: node_hash,
        bloom_root: Some(bloom_root),
        left: Some(left),
        right: Some(right),
        size: combined_size,
        n_entries,
        trie_root: None,
        body: None,
        bloom_cache: Mutex::new(bloom_cache),
        merkle_layer_cache,
    })
}

// ---------------------------------------------------------------------------
// Serialization / Deserialization
// ---------------------------------------------------------------------------
//
// The FMNF forest file: an in-RAM forest written out whole, for fixtures
// and laptop-scale benchmarks (the persistent store is `crate::store`).
// All integers big-endian:
//
// Forest header:
//   magic:             [u8; 4] = b"FMNF"
//   version:           u8      = 6
//   m, k, lam:         u32 each
//   max_entries_per_leaf: u32
//   bucket_leaves:     u64
//   n_leaves:          u64
//   n_entries:         u64
//   current_epoch:     u64
//   evict_on_merge:    u8   (0 or 1)
//   has_strategy:      u8   (0 or 1)
//     [if 1:]
//       sparse_leaf_layers: u32
//       predicate_tag: u8
//         0 = NeverCompress
//         1 = EveryNLevels  → n: u32
//         2 = RandomProb    → p: f64
//         3 = AlwaysCompress
//   n_roots:           u32
//   [n_roots node records in pre-order DFS]
//
// Node record:
//   is_leaf:           u8          (1 = leaf, 0 = internal; == size == 1)
//   hash:              [u8; 32]
//   has_bloom_root:    u8          (1 = filtered node, 0 = above bucket height)
//   [if 1:] bloom_root: [u8; 32]
//   has_layer_cache:   u8          (0 or 1)
//   [if 1:]  layer_cache: [u8; 128] (4 x 32 bytes)
//   size:              u64
//   n_entries:         u64
//   [if leaf:]
//     trie_root:       [u8; 32]
//     n:               u32         (entries in this leaf)
//     n × { label_len: u32, label, value_len: u32, value }
//   bloom_cache_tag:   u8
//     0 = None
//     2 = Sparse:     count: u32,     indices: [u32 * count]
//     4 = EliasFano:  data_len: u32,  data: [u8; data_len]
//     (a `Full` cache is written as 4; tags 1 and 3 are unassigned)
//   [if internal:] left node record (recursive), right node record (recursive)
//
// A file of any other version is refused: it describes a differently
// committed forest, not an older encoding of this one.

const SERIAL_MAGIC: &[u8; 4] = b"FMNF";
const SERIAL_VERSION: u8 = 6;

// ---------------------------------------------------------------------------
// Read primitives — return io::Result so ? auto-converts via #[from] Io.
// ---------------------------------------------------------------------------

fn rdu8<R: std::io::Read>(r: &mut R) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn rdu32<R: std::io::Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_be_bytes(b))
}

fn rdu64<R: std::io::Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_be_bytes(b))
}

fn rdf64<R: std::io::Read>(r: &mut R) -> std::io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_be_bytes(b))
}

fn rdb32<R: std::io::Read>(r: &mut R) -> std::io::Result<[u8; 32]> {
    let mut b = [0u8; 32];
    r.read_exact(&mut b)?;
    Ok(b)
}

// ---------------------------------------------------------------------------
// Node write — pre-order DFS
// ---------------------------------------------------------------------------

fn write_node<W: std::io::Write>(node: &FMNNode, w: &mut W) -> Result<(), FmnError> {
    let is_leaf = node.is_leaf() as u8;
    w.write_all(&[is_leaf])?;
    w.write_all(&node.hash)?;
    match &node.bloom_root {
        Some(br) => {
            w.write_all(&[1u8])?;
            w.write_all(br)?;
        }
        None => w.write_all(&[0u8])?,
    }

    // Layer cache (v2)
    match &node.merkle_layer_cache {
        Some(cache) => {
            w.write_all(&[1u8])?;
            for h in cache {
                w.write_all(h)?;
            }
        }
        None => {
            w.write_all(&[0u8])?;
        }
    }

    w.write_all(&(node.size as u64).to_be_bytes())?;
    w.write_all(&node.n_entries.to_be_bytes())?;

    if is_leaf != 0 {
        let trie_root = node.trie_root.ok_or_else(|| {
            FmnError::SerializeError("leaf without a trie root".into())
        })?;
        let body = node.body.as_ref().ok_or_else(|| {
            FmnError::SerializeError("leaf without its entries".into())
        })?;
        w.write_all(&trie_root)?;
        w.write_all(&(body.len() as u32).to_be_bytes())?;
        for (label, value) in body.labels().iter().zip(body.values()) {
            w.write_all(&(label.len() as u32).to_be_bytes())?;
            w.write_all(label)?;
            w.write_all(&(value.len() as u32).to_be_bytes())?;
            w.write_all(value)?;
        }
    }

    // Serialize the current CachedBloom state verbatim.
    // The lock scope is kept tight — released before we recurse into children.
    {
        let cache = node.bloom_cache.lock().unwrap();
        match &*cache {
            CachedBloom::None => {
                w.write_all(&[0u8])?;
            }
            CachedBloom::Full(bf) => {
                // EF-encode the full bloom for compact on-disk storage.
                let indices = bf.to_sparse();
                let ef_data = elias_fano_encode(&indices, ef_universe(bf.m));
                w.write_all(&[4u8])?;
                w.write_all(&(ef_data.len() as u32).to_be_bytes())?;
                w.write_all(&ef_data)?;
            }
            CachedBloom::Sparse(indices) => {
                w.write_all(&[2u8])?;
                w.write_all(&(indices.len() as u32).to_be_bytes())?;
                for &idx in indices {
                    w.write_all(&idx.to_be_bytes())?;
                }
            }
            CachedBloom::EliasFano(data) => {
                w.write_all(&[4u8])?;
                w.write_all(&(data.len() as u32).to_be_bytes())?;
                w.write_all(data)?;
            }
        }
    } // mutex released

    if is_leaf == 0 {
        write_node(node.left.as_ref().unwrap(), w)?;
        write_node(node.right.as_ref().unwrap(), w)?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Node read — pre-order DFS
// ---------------------------------------------------------------------------

fn read_node<R: std::io::Read>(
    r: &mut R,
    m: u32,
    k: u32,
    lam: u32,
    decompress_to_full: bool,
) -> Result<Arc<FMNNode>, FmnError> {
    let is_leaf = rdu8(r)?;
    let hash      = rdb32(r)?;
    let bloom_root = match rdu8(r)? {
        0 => None,
        1 => Some(rdb32(r)?),
        other => {
            return Err(FmnError::SerializeError(format!(
                "unknown has_bloom_root tag {other}"
            )))
        }
    };

    let merkle_layer_cache = if rdu8(r)? != 0 {
        Some([rdb32(r)?, rdb32(r)?, rdb32(r)?, rdb32(r)?])
    } else {
        None
    };

    let size  = rdu64(r)? as usize;
    let n_entries = rdu64(r)?;

    let (trie_root, body) = if is_leaf != 0 {
        let trie_root = rdb32(r)?;
        let n = rdu32(r)? as usize;
        let mut labels = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);
        for _ in 0..n {
            let label_len = rdu32(r)? as usize;
            let mut label = vec![0u8; label_len];
            r.read_exact(&mut label)?;
            let value_len = rdu32(r)? as usize;
            let mut value = vec![0u8; value_len];
            r.read_exact(&mut value)?;
            labels.push(label);
            values.push(value);
        }
        if n as u64 != n_entries {
            return Err(FmnError::SerializeError(format!(
                "leaf claims {n_entries} entries but carries {n}"
            )));
        }
        // The trie itself is rebuilt on first use — a forest loaded to
        // serve covers never pays for it.
        (Some(trie_root), Some(Arc::new(LeafBody::new(labels, values))))
    } else {
        (None, None)
    };

    let cache_tag = rdu8(r)?;
    let bloom_cache = match cache_tag {
        0 => CachedBloom::None,
        2 => {
            let count = rdu32(r)? as usize;
            let mut indices = Vec::with_capacity(count);
            for _ in 0..count {
                indices.push(rdu32(r)?);
            }
            CachedBloom::Sparse(indices)
        }
        4 => {
            let data_len = rdu32(r)? as usize;
            let mut data = vec![0u8; data_len];
            r.read_exact(&mut data)?;
            if decompress_to_full {
                let indices = elias_fano_decode(&data)
                    .ok_or_else(|| FmnError::SerializeError(
                        "EF decode failed for root bloom".into(),
                    ))?;
                CachedBloom::Full(SimpleBloom::from_sparse(&indices, m, k, lam))
            } else {
                CachedBloom::EliasFano(data)
            }
        }
        other => {
            return Err(FmnError::SerializeError(format!(
                "unknown bloom_cache tag {}",
                other
            )));
        }
    };

    let (left, right) = if is_leaf == 0 {
        let left  = read_node(r, m, k, lam, false)?;
        let right = read_node(r, m, k, lam, false)?;
        (Some(left), Some(right))
    } else {
        (None, None)
    };

    Ok(Arc::new(FMNNode {
        hash,
        bloom_root,
        left,
        right,
        size,
        n_entries,
        trie_root,
        body,
        bloom_cache: Mutex::new(bloom_cache),
        merkle_layer_cache,
    }))
}

// ---------------------------------------------------------------------------
// FMNForest public serialize / deserialize API
// ---------------------------------------------------------------------------

impl FMNForest {
    /// Serialize the forest to any [`Write`] sink.
    ///
    /// Each node's [`CachedBloom`] state is written verbatim — call
    /// [`evict_internal_blooms`] first for the most compact output.
    ///
    /// The `pending` background task (if any) is drained before serialization
    /// so the output always reflects the complete, consistent forest state.
    pub fn serialize_to<W: std::io::Write>(&mut self, w: &mut W) -> Result<(), FmnError> {
        self.drain_pending();

        // Header
        w.write_all(SERIAL_MAGIC)?;
        w.write_all(&[SERIAL_VERSION])?;
        w.write_all(&self.m.to_be_bytes())?;
        w.write_all(&self.k.to_be_bytes())?;
        w.write_all(&self.lam.to_be_bytes())?;
        w.write_all(&self.max_entries_per_leaf.to_be_bytes())?;
        w.write_all(&self.bucket_leaves.to_be_bytes())?;
        w.write_all(&(self.n_leaves as u64).to_be_bytes())?;
        w.write_all(&self.n_entries.to_be_bytes())?;
        w.write_all(&self.current_epoch.to_be_bytes())?;
        w.write_all(&[self.evict_on_merge as u8])?;

        // Eviction strategy (optional)
        if let Some(ref strategy) = self.eviction_strategy.clone() {
            w.write_all(&[1u8])?;
            w.write_all(&strategy.sparse_leaf_layers.to_be_bytes())?;
            match strategy.compress_predicate {
                CompressPredicate::NeverCompress => {
                    w.write_all(&[0u8])?;
                }
                CompressPredicate::EveryNLevels(n) => {
                    w.write_all(&[1u8])?;
                    w.write_all(&n.to_be_bytes())?;
                }
                CompressPredicate::RandomProbability(p) => {
                    w.write_all(&[2u8])?;
                    w.write_all(&p.to_be_bytes())?;
                }
                CompressPredicate::AlwaysCompress => {
                    w.write_all(&[3u8])?;
                }
            }
        } else {
            w.write_all(&[0u8])?;
        }

        // Tree roots — a `Full` cache is Elias-Fano encoded on the way out,
        // so root-node blooms (which are never evicted) are stored compactly.
        w.write_all(&(self.roots.len() as u32).to_be_bytes())?;
        for root in &self.roots {
            write_node(root, w)?;
        }

        Ok(())
    }

    /// Serialize the forest to a `Vec<u8>`.
    pub fn serialize(&mut self) -> Result<Vec<u8>, FmnError> {
        let mut buf = Vec::new();
        self.serialize_to(&mut buf)?;
        Ok(buf)
    }

    /// Write the forest to a file at `path`.
    pub fn save_to_file<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<(), FmnError> {
        use std::fs::File;
        use std::io::{BufWriter, Write};
        let f = File::create(path)?;
        let mut w = BufWriter::new(f);
        self.serialize_to(&mut w)?;
        w.flush()?;
        Ok(())
    }

    /// Deserialize a forest from any [`Read`] source.
    pub fn deserialize_from<R: std::io::Read>(r: &mut R) -> Result<Self, FmnError> {
        // Magic
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != SERIAL_MAGIC {
            return Err(FmnError::SerializeError(
                "invalid magic: not an FMNF file".into(),
            ));
        }

        // One version only; a file of any other version describes a
        // differently committed forest, not an older encoding of this one.
        let version = rdu8(r)?;
        if version != SERIAL_VERSION {
            return Err(FmnError::SerializeError(format!(
                "unsupported version {version}; expected {SERIAL_VERSION}",
            )));
        }

        // Bloom params
        let m   = rdu32(r)?;
        let k   = rdu32(r)?;
        let lam = rdu32(r)?;
        let max_entries_per_leaf = rdu32(r)?;
        let bucket_leaves = rdu64(r)?;
        if bucket_leaves == 0 || !bucket_leaves.is_power_of_two() {
            return Err(FmnError::SerializeError(format!(
                "bucket_leaves {bucket_leaves} is not a power of two"
            )));
        }

        // Forest metadata
        let n_leaves      = rdu64(r)? as usize;
        let n_entries     = rdu64(r)?;
        let current_epoch = rdu64(r)?;
        let evict_on_merge = rdu8(r)? != 0;

        // Eviction strategy
        let eviction_strategy = if rdu8(r)? != 0 {
            let sparse_leaf_layers = rdu32(r)?;
            let compress_predicate = match rdu8(r)? {
                0 => CompressPredicate::NeverCompress,
                1 => CompressPredicate::EveryNLevels(rdu32(r)?),
                2 => CompressPredicate::RandomProbability(rdf64(r)?),
                3 => CompressPredicate::AlwaysCompress,
                other => {
                    return Err(FmnError::SerializeError(format!(
                        "unknown compress_predicate tag {}",
                        other
                    )));
                }
            };
            Some(Arc::new(EvictionStrategy { sparse_leaf_layers, compress_predicate }))
        } else {
            None
        };

        // Tree roots — decompress root-level blooms eagerly so they are
        // immediately available as CachedBloom::Full after loading.
        let n_roots = rdu32(r)? as usize;
        let mut roots = Vec::with_capacity(n_roots);
        for _ in 0..n_roots {
            roots.push(read_node(r, m, k, lam, true)?);
        }

        let mut forest = FMNForest {
            m,
            k,
            lam,
            bucket_leaves,
            max_entries_per_leaf,
            roots,
            n_leaves,
            n_entries,
            current_epoch,
            evict_on_merge,
            pending: None,
            eviction_strategy,
            running: RunningFilter::default(),
        };
        // The running filter is derived, so it is not in the format: rebuild
        // it from the open bucket's trees rather than trusting a stored copy
        // that could disagree with them.
        forest.recompute_running();
        Ok(forest)
    }

    /// Deserialize a forest from a byte slice.
    pub fn deserialize(data: &[u8]) -> Result<Self, FmnError> {
        let mut cursor = std::io::Cursor::new(data);
        Self::deserialize_from(&mut cursor)
    }

    /// Load a forest from a file at `path`.
    pub fn load_from_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self, FmnError> {
        use std::fs::File;
        use std::io::BufReader;
        let f = File::open(path)?;
        let mut r = BufReader::new(f);
        Self::deserialize_from(&mut r)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod summary_tests {
    use super::*;
    use crate::key_transparency::compress_bloom_from_node;

    /// A node reconstructed from its summary must be indistinguishable to
    /// the engine from the detached node it replaces — in every filter
    /// representation the store might hand it.
    ///
    /// This is the load-bearing claim of fast open. Everything else the
    /// feature does is recovering the right bits off disk; this is the
    /// assertion that having them is enough. What "indistinguishable"
    /// means is specific: the two things a commit does with an existing
    /// root are feed it to `new_parent` and to `compress_bloom_from_node`,
    /// and both must produce identical output, because both flow into
    /// bytes the store commits.
    ///
    /// `bucket_leaves` must be at least `n_leaves / 2`, so the root's two
    /// children — the nodes this checks — are at or below bucket height and
    /// genuinely have filters. The bare case is
    /// [`from_summary_of_a_bare_node_carries_no_filter`].
    fn assert_summary_twin_matches(
        m: u32,
        k: u32,
        lam: u32,
        n_leaves: usize,
        bucket_leaves: u64,
    ) {
        assert!(
            bucket_leaves >= n_leaves as u64 / 2,
            "the fixture's children must be in-bucket, or there is no filter to compare"
        );
        let mut forest = FMNForest::new(m, k, lam, 1, bucket_leaves);
        for i in 0..n_leaves {
            forest.append(format!("key-{i:08}").as_bytes(), format!("val-{i:08}").as_bytes());
        }
        let _ = forest.forest_root();
        let root = Arc::clone(&forest.roots[0]);
        let (left, right) = (root.left.clone().unwrap(), root.right.clone().unwrap());

        let variants = |node: &Arc<FMNNode>| -> Vec<(&'static str, SummaryCache)> {
            let idx = node.try_get_sparse(m, k, lam).expect("engine node serves sparse");
            vec![
                ("sparse", SummaryCache::Sparse(idx.clone())),
                ("elias-fano", SummaryCache::EliasFano(elias_fano_encode(&idx, ef_universe(m)))),
                ("full", SummaryCache::Full(SimpleBloom::from_sparse(&idx, m, k, lam))),
            ]
        };

        for ((ltag, lcache), (_, rcache)) in variants(&left).into_iter().zip(variants(&right)) {
            let twin_l = FMNNode::from_summary(
                left.hash, left.bloom_root, left.size, left.n_entries, lcache,
            );
            let twin_r = FMNNode::from_summary(
                right.hash, right.bloom_root, right.size, right.n_entries, rcache,
            );
            for (twin, real) in [(&twin_l, &left), (&twin_r, &right)] {
                assert_eq!(twin.hash, real.hash, "{ltag}: hash");
                assert_eq!(twin.bloom_root, real.bloom_root, "{ltag}: bloom_root");
                assert_eq!(twin.size, real.size, "{ltag}: size");
                assert_eq!(
                    compress_bloom_from_node(twin, m, k, lam).map(|cb| cb.data),
                    compress_bloom_from_node(&real.detached(), m, k, lam).map(|cb| cb.data),
                    "{ltag}: committed bundle bytes differ"
                );
            }

            // The other thing a commit does with an existing root.
            let want =
                new_parent(left.detached(), right.detached(), m, k, lam, bucket_leaves, None);
            let got = new_parent(twin_l, twin_r, m, k, lam, bucket_leaves, None);
            assert_eq!(got.hash, want.hash, "{ltag}: parent hash");
            assert_eq!(got.bloom_root, want.bloom_root, "{ltag}: parent bloom_root");
            assert_eq!(got.size, want.size, "{ltag}: parent size");
            assert_eq!(
                got.try_get_sparse(m, k, lam),
                want.try_get_sparse(m, k, lam),
                "{ltag}: parent set bits"
            );
            assert_eq!(
                got.merkle_layer_cache, want.merkle_layer_cache,
                "{ltag}: parent layer cache"
            );
            assert_eq!(
                compress_bloom_from_node(&got, m, k, lam).map(|cb| cb.data),
                compress_bloom_from_node(&want, m, k, lam).map(|cb| cb.data),
                "{ltag}: parent bundle bytes"
            );
        }
    }

    #[test]
    fn from_summary_feeds_engine_identically() {
        assert_summary_twin_matches(14, 2, 256, 64, 32);
    }

    /// The same, on roots whose filter is fully saturated — the case
    /// where the bloom root is the canonical all-ones constant, the layer
    /// cache is `None` on both sides, and a `Full` cache is the only
    /// sensible representation (the sparse list is every bit).
    #[test]
    fn from_summary_matches_on_saturated_roots() {
        // m=11 with lam=256 is the smallest legal filter (8 chunks).
        // 32768 leaves at k=2 is 65536 draws over 2048 bits, so both
        // children of the root are saturated too, not just the root.
        assert_summary_twin_matches(11, 2, 256, 32768, 16384);
    }

    /// Non-vacuity: the saturated case above must actually be saturated,
    /// or it is just another copy of the first test.
    #[test]
    fn saturated_fixture_really_saturates() {
        let (m, k, lam) = (11u32, 2u32, 256u32);
        let mut forest = FMNForest::new(m, k, lam, 1, 16384);
        for i in 0..32768 {
            forest.append(format!("key-{i:08}").as_bytes(), format!("val-{i:08}").as_bytes());
        }
        let _ = forest.forest_root();
        let root = &forest.roots[0];
        // The root itself is above bucket height (32768 leaves against a
        // 16384-leaf bucket) and so has no filter at all; saturation is a
        // claim about the two children, which is what the parity test
        // compares.
        assert!(root.bloom_root.is_none(), "the fixture's root should be bare");
        for (tag, node) in
            [("left", root.left.as_ref().unwrap()), ("right", root.right.as_ref().unwrap())]
        {
            assert_eq!(
                node.bloom_root,
                Some(saturated_bloom_root(m, lam)),
                "{tag} is not saturated — pick more leaves or a smaller m"
            );
            assert!(node.merkle_layer_cache.is_none(), "saturated {tag} kept a layer cache");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Small parameters: m=6, k=2, lam=8 → 64 bits, 8 one-byte chunks
    const M: u32 = 6;
    const K: u32 = 2;
    const LAM: u32 = 8;
    /// Leaves per bucket for the unit tests. Small enough that a forest of
    /// a few dozen leaves has BOTH filtered nodes (sizes 1..=4) and bare
    /// ones above them, so every test here exercises the boundary rather
    /// than only one side of it.
    const L: u64 = 4;

    fn two_leaf_forest() -> FMNForest {
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        f.append(b"alice", b"pk_alice");
        f.append(b"bob", b"pk_bob");
        f
    }

    // -----------------------------------------------------------------------
    // FMNNode leaf / parent construction
    // -----------------------------------------------------------------------

    #[test]
    fn test_leaf_construction() {
        let node = FMNNode::leaf(vec![(b"alice".to_vec(), b"pk_alice".to_vec())], M, K, LAM);
        assert_eq!(node.size, 1);
        assert!(node.is_leaf());
        assert!(node.left.is_none());
        assert_eq!(node.n_entries, 1);
        let body = node.leaf_body().expect("a leaf built here keeps its entries");
        assert_eq!(body.labels(), &[b"alice".to_vec()]);
        assert_eq!(body.values(), &[b"pk_alice".to_vec()]);
        // bloom_root should match a fresh bloom with "alice"
        let mut bf = SimpleBloom::new(M, K, LAM);
        bf.add(b"alice");
        assert_eq!(node.bloom_root, Some(bf.merkleize()));
        // And the hash is the leaf digest over its own commitments.
        assert_eq!(
            node.hash,
            leaf_digest(&node.trie_root.unwrap(), &node.bloom_root.unwrap(), 1)
        );
    }

    #[test]
    fn leaf_with_many_entries_membership_all_entries() {
        // One leaf holding a whole batch: every entry proves against the
        // leaf's own digest, with a single Bloom opening.
        let entries: Vec<(Vec<u8>, Vec<u8>)> = (0..37usize)
            .map(|i| (format!("label-{i:04}").into_bytes(), format!("value-{i:04}").into_bytes()))
            .collect();
        let leaf = FMNNode::leaf(entries.clone(), M, K, LAM);
        assert_eq!(leaf.size, 1, "a batch leaf is still ONE leaf");
        assert_eq!(leaf.n_entries, 37);

        let tree = FMNTree::new(Arc::clone(&leaf), M, K, LAM, L);
        for (label, value) in &entries {
            let proof = tree.prove_membership(0, label).expect("entry proves");
            assert_eq!(&proof.value, value);
            assert_eq!(proof.n_entries, 37);
            assert!(
                crate::proofs::verify_membership(&proof, &leaf.hash, M, K, LAM, L),
                "membership failed for {label:?}"
            );
        }

        // A label the leaf does not hold cannot be proven into it.
        assert!(tree.prove_membership(0, b"absent").is_err());
    }

    #[test]
    fn cap_slicing_shapes_forest() {
        // 10 entries at cap 3 → leaves of 3, 3, 3, 1.
        let entries: Vec<(Vec<u8>, Vec<u8>)> = (0..10usize)
            .map(|i| (format!("l{i}").into_bytes(), format!("v{i}").into_bytes()))
            .collect();
        assert_eq!(slice_batch(10, 3), vec![(0, 3), (3, 6), (6, 9), (9, 10)]);
        let leaves = build_leaves(entries.clone(), M, K, LAM, 3, 1);
        assert_eq!(
            leaves.iter().map(|l| l.n_entries).collect::<Vec<_>>(),
            vec![3, 3, 3, 1]
        );

        // Cap 0 is the unbounded regime: the whole batch is one leaf.
        assert_eq!(slice_batch(10, 0), vec![(0, 10)]);
        let one = build_leaves(entries, M, K, LAM, 0, 1);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].n_entries, 10);
    }

    #[test]
    fn append_is_batch_of_one() {
        let mut f = FMNForest::new(M, K, LAM, 0, L);
        f.append(b"alice", b"pk_alice");
        assert_eq!(f.n_leaves, 1);
        assert_eq!(f.n_entries, 1);
        assert_eq!(f.roots[0].n_entries, 1);
        assert_eq!(
            f.roots[0].hash,
            FMNNode::leaf(vec![(b"alice".to_vec(), b"pk_alice".to_vec())], M, K, LAM).hash,
        );
    }

    #[test]
    fn build_leaves_thread_count_invariant() {
        let entries: Vec<(Vec<u8>, Vec<u8>)> = (0..200usize)
            .map(|i| (format!("label-{i:04}").into_bytes(), format!("value-{i:04}").into_bytes()))
            .collect();
        let one = build_leaves(entries.clone(), M, K, LAM, 7, 1);
        for threads in [2usize, 3, 8] {
            let many = build_leaves(entries.clone(), M, K, LAM, 7, threads);
            assert_eq!(many.len(), one.len(), "threads={threads}");
            for (a, b) in one.iter().zip(&many) {
                assert_eq!(a.hash, b.hash, "threads={threads}: leaf order or content differs");
            }
        }
    }

    #[test]
    fn test_parent_construction() {
        let left = FMNNode::leaf(vec![(b"alice".to_vec(), b"pk_alice".to_vec())], M, K, LAM);
        let right = FMNNode::leaf(vec![(b"bob".to_vec(), b"pk_bob".to_vec())], M, K, LAM);
        let parent = new_parent(left.clone(), right.clone(), M, K, LAM, L, None);
        assert_eq!(parent.size, 2);
        assert!(parent.left.is_some());
        // Parent Bloom should contain both keys
        let bf = parent.get_bloom(M, K, LAM);
        assert!(bf.contains(b"alice"));
        assert!(bf.contains(b"bob"));
    }

    #[test]
    fn test_evict_bloom() {
        let node = FMNNode::leaf(vec![(b"alice".to_vec(), b"pk_alice".to_vec())], M, K, LAM);
        // Cache is populated after construction (Sparse for leaves)
        {
            let guard = node.bloom_cache.lock().unwrap();
            assert!(matches!(*guard, CachedBloom::Sparse(_)));
        }
        node.evict_bloom(false);
        {
            let guard = node.bloom_cache.lock().unwrap();
            assert!(matches!(*guard, CachedBloom::None));
        }
        // get_bloom should recompute it
        let bf = node.get_bloom(M, K, LAM);
        assert!(bf.contains(b"alice"));
    }

    // -----------------------------------------------------------------------
    // FMNForest construction and forest_root
    // -----------------------------------------------------------------------

    #[test]
    fn test_append_single() {
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        f.append(b"alice", b"pk_alice");
        assert_eq!(f.len(), 1);
        assert_eq!(f.roots.len(), 1);
    }

    #[test]
    fn test_append_two_merges() {
        let mut f = two_leaf_forest();
        // Two leaves of equal size → merged into one tree of size 2
        assert_eq!(f.len(), 2);
        assert_eq!(f.roots.len(), 1);
        assert_eq!(f.roots[0].size, 2);
    }

    #[test]
    fn test_forest_root_changes_on_append() {
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        let r0 = f.forest_root();
        f.append(b"alice", b"pk_alice");
        let r1 = f.forest_root();
        assert_ne!(r0, r1);
    }

    #[test]
    fn test_forest_root_deterministic() {
        let mut f1 = two_leaf_forest();
        let mut f2 = two_leaf_forest();
        assert_eq!(f1.forest_root(), f2.forest_root());
    }

    // -----------------------------------------------------------------------
    // Membership proof round-trip
    // -----------------------------------------------------------------------

    #[test]
    fn test_membership_proof_single_leaf() {
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        f.append(b"alice", b"pk_alice");
        let root_hash = f.roots[0].hash;
        let proof = f.prove_membership_by_index(0, 0, b"alice").unwrap();
        assert!(FMNForest::verify_membership(&proof, &root_hash, M, K, LAM, L));
    }

    #[test]
    fn test_membership_proof_two_leaves() {
        let mut f = two_leaf_forest();
        let root_hash = f.roots[0].hash;
        let proof_alice = f.prove_membership_by_index(0, 0, b"alice").unwrap();
        let proof_bob = f.prove_membership_by_index(0, 1, b"bob").unwrap();
        assert!(FMNForest::verify_membership(&proof_alice, &root_hash, M, K, LAM, L));
        assert!(FMNForest::verify_membership(&proof_bob, &root_hash, M, K, LAM, L));
    }

    #[test]
    fn test_membership_proof_wrong_root_fails() {
        let mut f = two_leaf_forest();
        let proof = f.prove_membership_by_index(0, 0, b"alice").unwrap();
        assert!(!FMNForest::verify_membership(&proof, &[0u8; 32], M, K, LAM, L));
    }

    #[test]
    fn test_membership_proof_wrong_value_fails() {
        let mut f = two_leaf_forest();
        let root_hash = f.roots[0].hash;
        let mut proof = f.prove_membership_by_index(0, 0, b"alice").unwrap();
        proof.value = b"wrong".to_vec();
        assert!(!FMNForest::verify_membership(&proof, &root_hash, M, K, LAM, L));
    }

    // -----------------------------------------------------------------------
    // Non-membership proof round-trip
    // -----------------------------------------------------------------------

    /// The single-TREE verifier over a forest-level proof.
    ///
    /// The two agree only when the forest's one tree is a CLOSED bucket:
    /// a tree inside the open bucket is covered by the running-filter
    /// token, which a tree root commits nothing about — so the forest
    /// prover emits a token the tree verifier must refuse. Four leaves at
    /// `L = 4` is exactly one bucket, so there is no open bucket and the
    /// two proofs coincide.
    #[test]
    fn test_nonmembership_proof() {
        // Use larger m to avoid false positives with small test data
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam, 1, L);
        for (label, value) in [
            (b"alice".as_slice(), b"pk_alice".as_slice()),
            (b"bob".as_slice(), b"pk_bob".as_slice()),
            (b"carol".as_slice(), b"pk_carol".as_slice()),
            (b"dave".as_slice(), b"pk_dave".as_slice()),
        ] {
            f.append(label, value);
        }
        assert_eq!(f.roots.len(), 1, "four leaves at L = 4 is one closed bucket");
        assert!(f.open_bucket_is_empty(), "no open bucket, so no RUN token");
        let root_hash = f.roots[0].hash;

        let proof = f.prove_nonmembership(b"charlie").unwrap();
        let tree_size = f.roots[0].size as u64;
        assert!(FMNTree::verify_nonmembership(&proof, &root_hash, tree_size, m, k, lam, L));
        // And the forest-level verifier, which is what a client uses.
        assert!(f.verify_nonmembership(&proof, m, k, lam));
    }

    #[test]
    fn test_nonmembership_proof_wrong_root_fails() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam, 1, L);
        // One closed bucket, so the forest proof and the tree proof are the
        // same script (see `test_nonmembership_proof`). Without this the
        // proof would carry a running-filter token and the tree verifier
        // would refuse it — rejecting for a reason that has nothing to do
        // with the wrong root this test is about.
        for (label, value) in [
            (b"alice".as_slice(), b"pk_alice".as_slice()),
            (b"bob".as_slice(), b"pk_bob".as_slice()),
            (b"carol".as_slice(), b"pk_carol".as_slice()),
            (b"dave".as_slice(), b"pk_dave".as_slice()),
        ] {
            f.append(label, value);
        }
        let proof = f.prove_nonmembership(b"charlie").unwrap();
        let tree_size = f.roots[0].size as u64;
        let root_hash = f.roots[0].hash;
        assert!(
            FMNTree::verify_nonmembership(&proof, &root_hash, tree_size, m, k, lam, L),
            "the proof must verify against the RIGHT root, or the negative below proves nothing"
        );
        assert!(!FMNTree::verify_nonmembership(&proof, &[0u8; 32], tree_size, m, k, lam, L));
    }

    // -----------------------------------------------------------------------
    // Epoch-pruned non-membership
    // -----------------------------------------------------------------------

    /// The running filter is MAINTAINED incrementally but DEFINED as the OR
    /// of the trees below bucket size. Those must never disagree: the
    /// incremental step is an optimization, and every head the server
    /// publishes commits its result.
    ///
    /// Checked after every append across several bucket closes, including the
    /// cascades where a close happens mid-cascade, and against the empty
    /// filter's root at each boundary.
    #[test]
    fn running_filter_incremental_matches_its_definition() {
        let (m, k, lam) = (12u32, 2u32, 64u32);
        let mut f = FMNForest::new(m, k, lam, 1, L);
        let empty = SimpleBloom::merkleize_sparse(&[], m, k, lam);
        let mut closes = 0usize;
        for i in 0..40u32 {
            f.append(format!("label-{i:04}").as_bytes(), b"v");
            let incremental = f.running_root();
            // Recompute from the roots — the definition — and compare.
            f.recompute_running();
            assert_eq!(
                incremental,
                f.running_root(),
                "incremental running filter diverged from the open bucket at {} leaves",
                f.n_leaves
            );
            if f.open_bucket_is_empty() {
                assert_eq!(
                    incremental, empty,
                    "a head on a bucket boundary must commit the empty running filter"
                );
                closes += 1;
            } else {
                assert_ne!(
                    incremental, empty,
                    "a non-empty open bucket must commit bits at {} leaves",
                    f.n_leaves
                );
            }
        }
        assert_eq!(closes, 10, "40 leaves at L = 4 closes ten buckets");
    }

    /// The running filter's deep cache is built in place of the merkleize,
    /// so its top cell must BE the root, and a proof served from it must be
    /// the proof the bits give uncached — from nearly empty to dense.
    #[test]
    fn running_deep_cache_matches_merkleize_and_proofs() {
        // 512 chunks, so the skip-5 cache has four levels above its cells;
        // a bucket bigger than the run, so the open bucket only grows.
        let (m, k, lam) = (14u32, 2u32, 32u32);
        let mut f = FMNForest::new(m, k, lam, 1, 4096);
        let checkpoints = [1u32, 5, 50, 500, 2500];
        let mut i = 0u32;
        for &upto in &checkpoints {
            while i < upto {
                f.append(format!("member-{i:05}").as_bytes(), b"v");
                i += 1;
            }
            let root = f.running_root();
            let bits = f.running_bloom().expect("the open bucket has leaves");
            let deep = f.running_deep_cache().expect("memoising the root builds the cache");
            assert_eq!(root, bits.merkleize(), "running root at {upto} leaves");
            assert_eq!(deep[0], root, "cache top cell at {upto} leaves");
            let (mut proved, mut fell_back) = (0, 0);
            for j in 0..300u32 {
                let key = format!("absent-{j:05}");
                let cached = f.prove_zero_running(key.as_bytes());
                assert_eq!(
                    cached,
                    bits.check_and_prove_zero(key.as_bytes()),
                    "{key} at {upto} leaves"
                );
                if cached.is_some() { proved += 1 } else { fell_back += 1 }
            }
            assert!(proved > 0, "no zero-bit proof exercised at {upto} leaves");
            if upto == 2500 {
                assert!(fell_back > 0, "the dense point should hit false positives too");
            }
        }
        // A change drops the cache with the root, so a stale cache is never
        // served; the next memoise rebuilds it.
        f.recompute_running();
        assert!(f.running_deep_cache().is_none(), "a rebuilt filter must not keep the old cache");
        let root = f.running_root();
        assert_eq!(f.running_deep_cache().unwrap()[0], root);
    }

    #[test]
    fn test_nonmembership_since() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam, 1, L);
        f.append(b"alice", b"pk_alice"); // epoch 0
        f.current_epoch = 1;
        f.append(b"bob", b"pk_bob"); // epoch 1

        let running = f.running_root();
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        // Prove charlie absent since epoch 0 (only epoch-1 entries matter)
        let proof = f.prove_nonmembership_since(b"charlie", 0).unwrap();
        let total_leaves = f.n_leaves as u64;
        assert!(FMNForest::verify_nonmembership_since(
            &proof,
            &root_hashes,
            total_leaves,
            0,
            Some(&running),
            m,
            k,
            lam,
            L,
        ));
    }

    /// Helper: build a small forest that produces at least one
    /// internal-Bloom non-membership cover for the absent key "charlie".
    /// At m=12, lam=64, k=2 with 8 distinct keys forming a perfect
    /// 8-tree, the BFS hits internal subtrees whose Bloom is absent for
    /// "charlie" and emits Bloom covers there.
    fn _build_nonmem_test_forest() -> (FMNForest, u32, u32, u32) {
        let (m, k, lam) = (12u32, 2u32, 64u32);
        let mut f = FMNForest::new(m, k, lam, 1, L);
        for (i, name) in ["alice", "bob", "dave", "eve", "frank", "grace", "henry", "ivy"]
            .iter()
            .enumerate()
        {
            f.current_epoch = i as u64;
            let value = format!("pk_{}", name);
            f.append(name.as_bytes(), value.as_bytes());
        }
        (f, m, k, lam)
    }

    /// The byte span of the zero proof a root token discharges its one
    /// label with, if the root's filter had a zero bit: the token is
    /// `tag ‖ mask(1) ‖ zero_proof ‖ inner_hash`, so the proof starts at
    /// offset 2. `None` when the root descended instead.
    #[cfg(test)]
    fn _root_zero_proof_span(script: &[u8]) -> Option<(usize, usize)> {
        use crate::bloom::BloomChunkProof;
        if script.len() < 2 || script[0] != crate::proofs::TAG_NODE || script[1] & 1 == 0 {
            return None;
        }
        let (_zp, next) = BloomChunkProof::deserialize(script, 2).ok()?;
        Some((2, next))
    }

    /// The first `NODE` token in `script` that discharges its label with
    /// a zero proof, as the proof's byte span. Tokens are found by their
    /// shape (a tag byte, a one-bit mask, a decodable chunk proof), which
    /// is enough for a tamper test: any byte the splice lands on is part
    /// of a proof that must not verify afterwards.
    #[cfg(test)]
    fn _some_zero_proof_span(script: &[u8]) -> Option<(usize, usize)> {
        use crate::bloom::BloomChunkProof;
        (0..script.len().saturating_sub(2))
            .filter(|&i| script[i] == crate::proofs::TAG_NODE && script[i + 1] == 1)
            .find_map(|i| BloomChunkProof::deserialize(script, i + 2).ok().map(|(_, n)| (i + 2, n)))
    }

    /// Negative test: tampering a Bloom cover's zero_proof with one
    /// targeting a fabricated empty bloom must be rejected. With
    /// `bloom_root` derived from `zero_proof`, the wrong derived root
    /// produces a wrong derived `node_hash` that doesn't compose up to
    /// the real tree root.
    #[test]
    fn test_nonmembership_rejects_fabricated_zero_proof() {
        use crate::bloom::SimpleBloom;
        let (mut f, m, k, lam) = _build_nonmem_test_forest();

        let proof = f.prove_nonmembership(b"charlie").unwrap();
        assert!(f.verify_nonmembership(&proof, m, k, lam));

        let (zp_start, zp_end) = match _root_zero_proof_span(&proof.script) {
            Some(t) => t,
            None => return, // the root descended — nothing to tamper here
        };
        let fake_bloom = SimpleBloom::new(m, k, lam);
        let fake_zp = fake_bloom
            .check_and_prove_zero(b"charlie")
            .expect("empty bloom has a zero bit for any key")
            .serialize();

        let mut tampered = proof.clone();
        tampered.script.splice(zp_start..zp_end, fake_zp.iter().copied());

        assert!(
            !f.verify_nonmembership(&tampered, m, k, lam),
            "fabricated zero_proof must be rejected"
        );
    }

    /// Negative test: truncating the script (the DFS-script equivalent
    /// of "dropping a cover") leaves the recursive parser unable to
    /// reach a leaf at the bottom of the tree → reject.
    #[test]
    fn test_nonmembership_rejects_truncated_script() {
        let (mut f, m, k, lam) = _build_nonmem_test_forest();

        let proof = f.prove_nonmembership(b"charlie").unwrap();
        assert!(f.verify_nonmembership(&proof, m, k, lam));
        assert!(!proof.script.is_empty());

        // Strip one byte off the end — recursion can't bottom out.
        let mut tampered = proof.clone();
        tampered.script.pop();
        assert!(
            !f.verify_nonmembership(&tampered, m, k, lam),
            "truncated script must be rejected"
        );
    }

    /// Negative test (replaces overlap): trailing bytes after a valid
    /// proof must be rejected (overlap is structurally impossible
    /// under DFS-script — the recursion visits each subtree exactly
    /// once — but the verifier still rejects extra bytes via its
    /// `is_at_end()` check).
    #[test]
    fn test_nonmembership_rejects_trailing_bytes() {
        let (mut f, m, k, lam) = _build_nonmem_test_forest();

        let proof = f.prove_nonmembership(b"charlie").unwrap();
        assert!(f.verify_nonmembership(&proof, m, k, lam));

        let mut tampered = proof.clone();
        tampered.script.push(0u8);
        assert!(
            !f.verify_nonmembership(&tampered, m, k, lam),
            "trailing bytes after valid proof must be rejected"
        );
    }

    /// The verifier decides from position alone which nodes may be bare
    /// covers, so a script is read under the bound it was built for: a
    /// walk that discharged the label somewhere does not pass as the
    /// all-covers script of an empty range, and the all-covers script
    /// does not pass where the label is live.
    #[test]
    fn test_nonmembership_since_is_bound_to_its_range() {
        let (m, k, lam) = (12u32, 2u32, 64u32);
        let mut f = FMNForest::new(m, k, lam, 1, L);
        for name in ["alice", "bob", "dave", "eve", "frank", "grace", "henry", "ivy"] {
            f.append(name.as_bytes(), format!("pk_{name}").as_bytes());
        }
        let total_leaves = f.n_leaves as u64;
        let running = f.running_root();
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let since_epoch = 2u64;
        let proof = f.prove_nonmembership_since(b"charlie", since_epoch).unwrap();
        assert!(FMNForest::verify_nonmembership_since(
            &proof, &root_hashes, total_leaves, since_epoch, Some(&running), m, k, lam, L
        ));
        assert!(
            !FMNForest::verify_nonmembership_since(
                &proof, &root_hashes, total_leaves, total_leaves, Some(&running), m, k, lam, L
            ),
            "a walk with live labels verified as an empty-range script"
        );
        let empty = f.prove_nonmembership_since(b"charlie", total_leaves).unwrap();
        // One cover for the single 8-leaf root. That root is ABOVE bucket
        // height (L = 4), so its token is tag + inner and carries no
        // `bloom_root` slot: 33 bytes where a filtered cover would be 65.
        // Re-pinned from 65 by the bucket-scoped filter change.
        assert!(f.roots[0].bloom_root.is_none(), "the fixture's root must be bare");
        assert_eq!(empty.script.len(), 1 + 32, "one bare root cover");
        assert!(FMNForest::verify_nonmembership_since(
            &empty, &root_hashes, total_leaves, total_leaves, Some(&running), m, k, lam, L
        ));
        assert!(
            !FMNForest::verify_nonmembership_since(
                &empty, &root_hashes, total_leaves, since_epoch, Some(&running), m, k, lam, L
            ),
            "an empty-range script verified where the label is live"
        );
    }

    // -----------------------------------------------------------------------
    // Latest-entry proof
    // -----------------------------------------------------------------------

    #[test]
    fn test_latest_proof_single_entry() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam, 1, L);
        f.append(b"alice", b"pk_alice"); // position 0 = epoch 1, the only entry for alice
        let running = f.running_root();
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let total = f.n_leaves as u64;

        let proof = f.prove_latest(b"alice", 1).unwrap();
        assert!(FMNForest::verify_latest(&proof, &root_hashes, total, Some(&running), m, k, lam, L));
    }

    #[test]
    fn test_latest_proof_multiple_entries() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam, 1, L);
        f.append(b"alice", b"pk_v1"); // position 0
        f.append(b"alice", b"pk_v2"); // position 1 = epoch 2 — this is "latest"
        let running = f.running_root();
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let total = f.n_leaves as u64;

        let proof = f.prove_latest(b"alice", 2).unwrap();
        assert!(FMNForest::verify_latest(&proof, &root_hashes, total, Some(&running), m, k, lam, L));
        assert!(f.prove_latest(b"alice", 1).is_err(), "the older entry is not latest");
    }

    /// Saturation rule, end-to-end at small m: build a forest whose
    /// upper nodes' filters are fully saturated. Their committed bloom_roots
    /// must be the canonical constant, membership proofs through them carry
    /// the canonical empty multiproof, and latest / non-membership proofs
    /// still round-trip. This pins that `new_parent`'s sparse path and the
    /// provers agree on the root of a saturated node.
    #[test]
    fn test_forest_with_saturated_nodes_round_trips() {
        use crate::bloom::saturated_bloom_root;
        let (m, k, lam) = (6u32, 2u32, 8u32);
        // A bucket that holds the whole forest: this test is about
        // SATURATED ancestor filters, so every ancestor has to have one.
        // With a small bucket the upper nodes would be bare and there
        // would be nothing to saturate.
        const BL: u64 = 512;
        let mut f = FMNForest::new(m, k, lam, 1, BL);
        for i in 0u32..512 {
            f.current_epoch = (i / 64) as u64; // 8 epochs of 64 appends
            f.append(format!("key-{i:04}").as_bytes(), b"v");
        }
        let canonical = saturated_bloom_root(m, lam);
        assert_eq!(f.roots.len(), 1, "512 appends must carry into one tree");
        assert_eq!(
            f.roots[0].bloom_root, Some(canonical),
            "root filter must saturate in this setup (bump the key count if not)"
        );
        let running = f.running_root();
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let root_hash = root_hashes[0];
        let total = f.n_leaves as u64;

        // Membership through saturated ancestors. Ancestors carry only
        // their committed root now, so the saturated ones are simply the
        // canonical constant; the single opening is at the leaf, whose
        // filter here is far from saturated.
        let proof = f
            .prove_membership_by_index(0, 17, b"key-0017")
            .expect("membership proof");
        assert!(
            proof.path.iter().any(|lvl| lvl.bloom_root == Some(canonical)),
            "path must traverse at least one saturated ancestor"
        );
        assert!(
            proof.path.iter().any(|lvl| lvl.bloom_root != Some(canonical)),
            "path must also traverse unsaturated ancestors"
        );
        assert_ne!(
            proof.leaf_bloom_root, canonical,
            "the leaf's own filter is not saturated at these params"
        );
        assert!(FMNForest::verify_membership(&proof, &root_hash, m, k, lam, BL));

        // Latest proof for a mid-history key round-trips.
        let lp = f.prove_latest(b"key-0100", 101).expect("latest proof");
        assert!(FMNForest::verify_latest(&lp, &root_hashes, total, Some(&running), m, k, lam, BL));

        // Non-membership for an absent key: saturated nodes can never take a
        // Bloom cover (no zero bits), so the prover descends through them.
        let np = f.prove_nonmembership(b"nope-9999").expect("nonmembership proof");
        assert!(f.verify_nonmembership(&np, m, k, lam));
    }

    /// Negative test: tampering a Bloom cover's zero_proof inside the
    /// absence script (sibling sub-script) with one targeting a fabricated
    /// empty bloom must be rejected. The verifier derives bloom_root
    /// from zero_proof; a wrong derived root produces a wrong derived
    /// node_hash that does not compose to the sibling's committed hash.
    #[test]
    fn test_latest_proof_rejects_fabricated_bloom_root() {
        use crate::bloom::SimpleBloom;
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        // Build a forest with several distinct keys; querying "alice" with
        // entry_epoch=0 makes some internal subtree bloom-absent for
        // "alice" and so triggers a Bloom cover.
        let mut f = FMNForest::new(m, k, lam, 1, L);
        f.append(b"alice", b"pk_v1"); f.current_epoch = 1;
        f.append(b"bob",   b"pk_b"); f.current_epoch = 2;
        f.append(b"charlie", b"pk_c"); f.current_epoch = 3;
        f.append(b"dave",  b"pk_d"); f.current_epoch = 4;
        f.append(b"eve",   b"pk_e");
        let running = f.running_root();
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let total = f.n_leaves as u64;

        let proof = f.prove_latest(b"alice", 1).unwrap();
        assert!(FMNForest::verify_latest(&proof, &root_hashes, total, Some(&running), m, k, lam, L));

        // Find a node that discharged the label with a zero proof.
        let (zp_start, body_end) = match _some_zero_proof_span(&proof.absence_script) {
            Some(t) => t,
            None => return, // no Bloom cover in this run — nothing to test
        };
        let fake_bloom = SimpleBloom::new(m, k, lam);
        let fake_zp = fake_bloom
            .check_and_prove_zero(b"alice")
            .expect("empty bloom has a zero bit for any key")
            .serialize();

        let mut tampered = proof.clone();
        tampered.absence_script.splice(zp_start..body_end, fake_zp.iter().copied());

        assert!(!FMNForest::verify_latest(&tampered, &root_hashes, total, Some(&running), m, k, lam, L),
            "fabricated zero_proof in absence script must be rejected");
    }

    /// Negative test: truncating the absence script leaves the recursive
    /// parser unable to reach the bottom of every off-path subtree.
    #[test]
    fn test_latest_proof_rejects_truncated_script() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam, 1, L);
        f.append(b"alice", b"pk_v1"); f.current_epoch = 1;
        f.append(b"bob",   b"pk_b"); f.current_epoch = 2;
        f.append(b"charlie", b"pk_c"); f.current_epoch = 3;
        f.append(b"dave",  b"pk_d");
        let running = f.running_root();
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let total = f.n_leaves as u64;

        let proof = f.prove_latest(b"alice", 1).unwrap();
        assert!(FMNForest::verify_latest(&proof, &root_hashes, total, Some(&running), m, k, lam, L));
        assert!(!proof.absence_script.is_empty());

        let mut tampered = proof.clone();
        tampered.absence_script.pop();
        assert!(!FMNForest::verify_latest(&tampered, &root_hashes, total, Some(&running), m, k, lam, L),
            "truncated absence script must be rejected");
    }

    /// Negative test: trailing bytes after a valid script must be rejected
    /// via the verifier's `is_at_end()` check.
    #[test]
    fn test_latest_proof_rejects_trailing_bytes() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam, 1, L);
        f.append(b"alice", b"pk_v1"); f.current_epoch = 1;
        f.append(b"bob",   b"pk_b"); f.current_epoch = 2;
        f.append(b"charlie", b"pk_c"); f.current_epoch = 3;
        f.append(b"dave",  b"pk_d");
        let running = f.running_root();
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let total = f.n_leaves as u64;

        let proof = f.prove_latest(b"alice", 1).unwrap();
        assert!(FMNForest::verify_latest(&proof, &root_hashes, total, Some(&running), m, k, lam, L));

        let mut tampered = proof.clone();
        tampered.absence_script.push(0u8);
        assert!(!FMNForest::verify_latest(&tampered, &root_hashes, total, Some(&running), m, k, lam, L),
            "trailing bytes after valid script must be rejected");
    }

    /// Negative test: tampering a `MembershipProof.path[i].bloom_root`
    /// must be rejected. The on-path `verify_bloom_multi_proof` check
    /// requires the entry key's bits in the (committed) parent bloom_root.
    /// Zeroing the bloom_root at any on-path level breaks that check.
    /// This catches the on-path lie that the sibling-rooted absence
    /// proofs cannot catch on their own — and is the primary structural
    /// reason `MembershipProof` is kept in `LatestProof`.
    #[test]
    fn test_latest_proof_rejects_tampered_on_path_bloom_root() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam, 1, L);
        f.append(b"alice", b"pk_v1"); f.current_epoch = 1;
        f.append(b"bob",   b"pk_b"); f.current_epoch = 2;
        f.append(b"charlie", b"pk_c"); f.current_epoch = 3;
        f.append(b"dave",  b"pk_d");
        let running = f.running_root();
        let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
        let total = f.n_leaves as u64;

        let proof = f.prove_latest(b"alice", 1).unwrap();
        assert!(FMNForest::verify_latest(&proof, &root_hashes, total, Some(&running), m, k, lam, L));
        assert!(!proof.membership.path.is_empty(),
            "test setup must have multi-level membership path");

        let mut tampered = proof.clone();
        tampered.membership.path[0].bloom_root = Some([0u8; 32]);
        assert!(!FMNForest::verify_latest(&tampered, &root_hashes, total, Some(&running), m, k, lam, L),
            "tampered on-path bloom_root must be rejected by verify_bloom_multi_proof");
    }

    // -----------------------------------------------------------------------
    // FMNTree::prove_membership (index-based)
    // -----------------------------------------------------------------------

    #[test]
    fn test_tree_prove_membership_by_index() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam, 1, L);
        f.append(b"alice", b"pk_alice");
        f.append(b"bob", b"pk_bob");
        let root = Arc::clone(&f.roots[0]);
        let root_hash = root.hash;
        let tree = FMNTree::new(root, m, k, lam, L);

        let proof_0 = tree.prove_membership(0, b"alice").unwrap();
        assert!(FMNTree::verify_membership(&proof_0, &root_hash, m, k, lam, L));

        let proof_1 = tree.prove_membership(1, b"bob").unwrap();
        assert!(FMNTree::verify_membership(&proof_1, &root_hash, m, k, lam, L));
    }

    // -----------------------------------------------------------------------
    // Evict internal blooms
    // -----------------------------------------------------------------------

    #[test]
    fn test_evict_internal_blooms() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam, 1, L);
        for i in 0..4u32 {
            f.append(&i.to_be_bytes(), b"val");
        }
        f.evict_internal_blooms();
        // After eviction, get_bloom on a root should still work (recomputes from leaves)
        let _ = f.roots[0].get_bloom(m, k, lam);
    }

    // -----------------------------------------------------------------------
    // bulk_add
    // -----------------------------------------------------------------------

    #[test]
    fn test_bulk_add_matches_sequential() {
        // bulk_add must produce a bit-for-bit identical forest root to
        // sequential append. 5000 items, not 16: the parallel branch needs
        // `tree_size > n_threads * 2`, so a small batch on a many-core box
        // silently tests only the sequential fallback.
        let items: Vec<(Vec<u8>, Vec<u8>)> = (0..5000u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();

        let mut seq = FMNForest::new(M, K, LAM, 1, L);
        for (k, v) in &items {
            seq.append(k, v);
        }

        let mut bulk = FMNForest::new(M, K, LAM, 1, L);
        bulk.bulk_add(items);
        // forest_root() drains the pending background work before returning.
        assert_eq!(bulk.forest_root(), seq.forest_root());
        assert_eq!(bulk.len(), 5000);
    }

    /// `bulk_add_sync` must match sequential `append` node for node — the
    /// hashes AND the cache state, at every thread count.
    ///
    /// Cache state is not committed state, but the store's persist walk
    /// reads it: a node whose filter cache cannot serve `try_get_sparse`
    /// sends the walk down the dense `get_bloom` path, which materializes a
    /// 2^m/8 filter per node. A builder that quietly changed the
    /// representation would keep every test green and make ingest slower.
    #[test]
    fn bulk_add_sync_matches_sequential_including_caches() {
        // Non-power-of-2, so the binary decomposition yields several trees
        // of different sizes (4096 + 512 + 256 + 128 + 8).
        let items: Vec<(Vec<u8>, Vec<u8>)> = (0..5000u32)
            .map(|i| (i.to_be_bytes().to_vec(), (i * 7).to_be_bytes().to_vec()))
            .collect();

        let mut seq = FMNForest::new(M, K, LAM, 1, L);
        for (k, v) in &items {
            seq.append(k, v);
        }

        // Pinned counts, so the parallel branch runs regardless of how many
        // cores the host has.
        for threads in [1usize, 2, 3, 4] {
            let mut bulk = FMNForest::new(M, K, LAM, 1, L);
            bulk.bulk_add_sync(items.clone(), threads);

            assert_eq!(
                bulk.forest_root(),
                seq.forest_root(),
                "forest root differs at {threads} threads"
            );
            assert_eq!(bulk.len(), seq.len(), "leaf count differs at {threads} threads");
            assert_eq!(
                bulk.roots.len(),
                seq.roots.len(),
                "root count differs at {threads} threads"
            );
            for (i, (a, b)) in bulk.roots.iter().zip(seq.roots.iter()).enumerate() {
                assert_nodes_identical(a, b, threads, &format!("root {i}"));
            }
        }
    }

    /// Recursive per-node comparison: identity, then cache representation.
    fn assert_nodes_identical(a: &Arc<FMNNode>, b: &Arc<FMNNode>, threads: usize, path: &str) {
        assert_eq!(a.hash, b.hash, "{path}: hash differs at {threads} threads");
        assert_eq!(a.size, b.size, "{path}: size differs at {threads} threads");
        assert_eq!(
            a.bloom_root, b.bloom_root,
            "{path}: bloom root differs at {threads} threads"
        );
        assert_eq!(
            a.cache_tag(),
            b.cache_tag(),
            "{path}: cache representation differs at {threads} threads"
        );
        assert_eq!(
            a.merkle_layer_cache.is_some(),
            b.merkle_layer_cache.is_some(),
            "{path}: layer-cache presence differs at {threads} threads"
        );
        assert_eq!(
            a.try_get_sparse(M, K, LAM),
            b.try_get_sparse(M, K, LAM),
            "{path}: cached filter contents differ at {threads} threads"
        );
        match (&a.left, &b.left) {
            (Some(x), Some(y)) => assert_nodes_identical(x, y, threads, &format!("{path}.L")),
            (None, None) => {}
            _ => panic!("{path}: left-child presence differs at {threads} threads"),
        }
        match (&a.right, &b.right) {
            (Some(x), Some(y)) => assert_nodes_identical(x, y, threads, &format!("{path}.R")),
            (None, None) => {}
            _ => panic!("{path}: right-child presence differs at {threads} threads"),
        }
    }

    #[test]
    fn test_bulk_add_empty_is_noop() {
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        f.append(b"existing", b"val");
        let root_before = f.forest_root();

        f.bulk_add(vec![]);
        assert_eq!(f.forest_root(), root_before);
        assert_eq!(f.len(), 1);
    }

    #[test]
    fn test_bulk_add_multiple_batches_coalesce() {
        // Two sequential bulk_add calls (second drains the first) must produce
        // the same result as appending all items sequentially.
        let mut seq = FMNForest::new(M, K, LAM, 1, L);
        for i in 0..8u32 {
            seq.append(&i.to_be_bytes(), &i.to_be_bytes());
        }

        let mut bulk = FMNForest::new(M, K, LAM, 1, L);
        let b1: Vec<_> = (0..4u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();
        let b2: Vec<_> = (4..8u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();
        bulk.bulk_add(b1); // returns immediately; background starts
        bulk.bulk_add(b2); // drains b1, then spawns b2; returns immediately
        assert_eq!(bulk.forest_root(), seq.forest_root());
        assert_eq!(bulk.len(), 8);
    }

    #[test]
    fn test_bulk_add_captures_epoch_at_call_time() {
        // The epoch stamped on leaves must be the epoch at bulk_add call time,
        // not the epoch at drain time.
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        f.current_epoch = 5;
        f.bulk_add(vec![(b"key".to_vec(), b"val".to_vec())]);
        f.current_epoch = 99; // change AFTER dispatch; must not affect background work

        // Drain by calling len()
        assert_eq!(f.len(), 1);

        // Build the expected forest with epoch=5
        let mut expected = FMNForest::new(M, K, LAM, 1, L);
        expected.current_epoch = 5;
        expected.append(b"key", b"val");
        assert_eq!(f.forest_root(), expected.forest_root());
    }

    #[test]
    fn test_bulk_add_membership_proof_valid() {
        // Membership proofs must work correctly after bulk_add.
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let items: Vec<(Vec<u8>, Vec<u8>)> = (0..8u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();

        let mut forest = FMNForest::new(m, k, lam, 1, L);
        forest.bulk_add(items.clone());

        let (key, _val) = &items[0];
        let (tree_idx, local_idx) = forest.locate_by_global_index(0).unwrap();
        let proof = forest.prove_membership_by_index(tree_idx, local_idx, key).unwrap();
        let tree_root = forest.roots[proof.tree_index as usize].hash;
        assert!(FMNForest::verify_membership(&proof, &tree_root, m, k, lam, L));
    }

    #[test]
    fn test_bulk_add_single_item() {
        // bulk_add with one item must equal a single append.
        let mut seq = FMNForest::new(M, K, LAM, 1, L);
        seq.append(b"solo", b"val");

        let mut bulk = FMNForest::new(M, K, LAM, 1, L);
        bulk.bulk_add(vec![(b"solo".to_vec(), b"val".to_vec())]);
        assert_eq!(bulk.forest_root(), seq.forest_root());
    }

    #[test]
    fn test_bulk_add_then_append_consistent() {
        // After draining a bulk_add, subsequent appends must work correctly.
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        let items: Vec<_> = (0..4u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();
        f.bulk_add(items);
        // Calling append triggers drain first, then adds a new leaf.
        f.append(&4u32.to_be_bytes(), &4u32.to_be_bytes());

        let mut seq = FMNForest::new(M, K, LAM, 1, L);
        for i in 0..5u32 {
            seq.append(&i.to_be_bytes(), &i.to_be_bytes());
        }
        assert_eq!(f.forest_root(), seq.forest_root());
        assert_eq!(f.len(), 5);
    }

    #[test]
    fn test_bulk_add_parallel_segments() {
        // N=200 decomposes into trees [128, 64, 8], exercising:
        // - parallel segment building for large trees
        // - sequential fallback for small trees
        // - binary decomposition logic
        let items: Vec<(Vec<u8>, Vec<u8>)> = (0..200u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();

        let mut seq = FMNForest::new(M, K, LAM, 1, L);
        for (k, v) in &items {
            seq.append(k, v);
        }

        let mut bulk = FMNForest::new(M, K, LAM, 1, L);
        bulk.bulk_add(items);
        assert_eq!(bulk.forest_root(), seq.forest_root());
        assert_eq!(bulk.len(), 200);
    }

    #[test]
    fn test_bulk_add_exact_power_of_two() {
        // N=256 = 2^8: single tree, clean segment split.
        let items: Vec<(Vec<u8>, Vec<u8>)> = (0..256u32)
            .map(|i| (i.to_be_bytes().to_vec(), i.to_be_bytes().to_vec()))
            .collect();

        let mut seq = FMNForest::new(M, K, LAM, 1, L);
        for (k, v) in &items {
            seq.append(k, v);
        }

        let mut bulk = FMNForest::new(M, K, LAM, 1, L);
        bulk.bulk_add(items);
        assert_eq!(bulk.forest_root(), seq.forest_root());
        assert_eq!(bulk.len(), 256);
    }

    // -----------------------------------------------------------------------
    // Serialization / Deserialization
    // -----------------------------------------------------------------------

    #[test]
    fn test_serde_roundtrip_basic() {
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        for i in 0..4u32 {
            f.append(&i.to_be_bytes(), &i.to_be_bytes());
        }
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.forest_root(), root_before);
        assert_eq!(loaded.len(), 4);
        assert_eq!(loaded.m, M);
        assert_eq!(loaded.k, K);
        assert_eq!(loaded.lam, LAM);
        assert_eq!(loaded.current_epoch, f.current_epoch);
    }

    #[test]
    fn test_serde_empty_forest() {
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();
        assert_eq!(loaded.n_leaves, 0);
        assert!(loaded.roots.is_empty());
        assert_eq!(loaded.forest_root(), f.forest_root());
    }

    #[test]
    fn test_serde_membership_proof_after_load() {
        let m = 12u32;
        let k = 2u32;
        let lam = 64u32;
        let mut f = FMNForest::new(m, k, lam, 1, L);
        f.append(b"alice", b"pk_alice");
        f.append(b"bob", b"pk_bob");

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        let root_hash = loaded.roots[0].hash;
        let proof = loaded.prove_membership_by_index(0, 0, b"alice").unwrap();
        assert!(FMNForest::verify_membership(&proof, &root_hash, m, k, lam, L));
    }

    #[test]
    fn test_serde_bloom_cache_none() {
        // Evict all internal Bloom caches → None for internal nodes.
        // Serialization preserves None; get_bloom still reconstructs from leaves.
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        for i in 0..4u32 {
            f.append(&i.to_be_bytes(), &i.to_be_bytes());
        }
        f.evict_internal_blooms();
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.forest_root(), root_before);
        // get_bloom on the root must still succeed (reconstructs from leaves).
        let _ = loaded.roots[0].get_bloom(M, K, LAM);
    }

    #[test]
    fn test_serde_bloom_cache_sparse() {
        // with_eviction_config produces Sparse entries for near-leaf nodes.
        let strategy = EvictionStrategy {
            sparse_leaf_layers: 14,
            compress_predicate: CompressPredicate::NeverCompress,
        };
        let mut f = FMNForest::with_eviction_config(M, K, LAM, 1, L, strategy);
        for i in 0..4u32 {
            f.append(&i.to_be_bytes(), &i.to_be_bytes());
        }
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.forest_root(), root_before);
        assert_eq!(loaded.len(), 4);
    }

    #[test]
    fn test_serde_with_eviction_strategy_config() {
        let strategy = EvictionStrategy {
            sparse_leaf_layers: 5,
            compress_predicate: CompressPredicate::EveryNLevels(2),
        };
        let mut f = FMNForest::with_eviction_config(M, K, LAM, 1, L, strategy);
        for i in 0..8u32 {
            f.append(&i.to_be_bytes(), &i.to_be_bytes());
        }
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.forest_root(), root_before);
        assert!(loaded.eviction_strategy.is_some());
        let strat = loaded.eviction_strategy.as_ref().unwrap();
        assert_eq!(strat.sparse_leaf_layers, 5);
        assert!(matches!(strat.compress_predicate, CompressPredicate::EveryNLevels(2)));
    }

    #[test]
    fn test_serde_with_random_probability_strategy() {
        let strategy = EvictionStrategy {
            sparse_leaf_layers: 3,
            compress_predicate: CompressPredicate::RandomProbability(0.75),
        };
        let mut f = FMNForest::with_eviction_config(M, K, LAM, 1, L, strategy);
        f.append(b"x", b"y");
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.forest_root(), root_before);
        let strat = loaded.eviction_strategy.as_ref().unwrap();
        if let CompressPredicate::RandomProbability(p) = strat.compress_predicate {
            assert!((p - 0.75).abs() < f64::EPSILON);
        } else {
            panic!("wrong predicate variant");
        }
    }

    #[test]
    fn test_serde_invalid_magic() {
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        let mut bytes = f.serialize().unwrap();
        bytes[0] = b'X'; // corrupt first magic byte
        assert!(FMNForest::deserialize(&bytes).is_err());
    }

    #[test]
    fn test_serde_file_roundtrip() {
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        f.append(b"alice", b"pk_alice");
        f.append(b"bob", b"pk_bob");
        let root_before = f.forest_root();

        let tmp_path = std::env::temp_dir().join("fmn_test_serde_roundtrip.bin");
        f.save_to_file(&tmp_path).unwrap();
        let mut loaded = FMNForest::load_from_file(&tmp_path).unwrap();

        assert_eq!(loaded.forest_root(), root_before);
        assert_eq!(loaded.len(), 2);

        let _ = std::fs::remove_file(tmp_path);
    }

    #[test]
    fn test_serde_multi_root_forest() {
        // A forest with multiple roots (n_leaves not a power of 2).
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        for i in 0..5u32 {
            f.append(&i.to_be_bytes(), &i.to_be_bytes());
        }
        // 5 = 4 + 1 → two roots of size 4 and 1.
        assert_eq!(f.roots.len(), 2);
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.roots.len(), 2);
        assert_eq!(loaded.forest_root(), root_before);
        assert_eq!(loaded.len(), 5);
    }

    #[test]
    fn test_serde_preserves_epoch() {
        let mut f = FMNForest::new(M, K, LAM, 1, L);
        f.current_epoch = 42;
        f.append(b"key", b"val");
        let root_before = f.forest_root();

        let bytes = f.serialize().unwrap();
        let mut loaded = FMNForest::deserialize(&bytes).unwrap();

        assert_eq!(loaded.current_epoch, 42);
        assert_eq!(loaded.forest_root(), root_before);
    }
}
