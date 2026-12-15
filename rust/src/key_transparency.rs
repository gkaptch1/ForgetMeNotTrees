//! Key Transparency on Forget-me-not Trees: the in-RAM engine and the
//! auditing client.
//!
//! A leaf is one epoch's batch of `(label, value)` entries, held in the
//! leaf's prefix tree and covered by its Bloom filter. The server appends
//! one leaf per epoch and emits an [`EpochBundle`]; a client audits the
//! chain of bundles into its own copy of the forest's tree summaries and
//! in-bucket filter lists, and checks every served proof against that
//! state and nothing else.
//!
//! # Key types
//! - [`KTServer`] — the in-RAM engine: appends epochs, holds the forest
//! - [`KTClient`] — the auditor: accepts bundles, verifies bucketed lookups
//!   and monitors against its own state
//! - [`EpochBundle`] — output of [`KTServer::add_epoch_bytes`]

use std::collections::HashMap;

use rayon::prelude::*;

use crate::bloom::{combine_or_sparse, SimpleBloom};
use crate::fmn::{
    bare_node_digest, build_leaves, check_bucket_leaves, leaf_digest, node_digest,
    size_has_filter, slice_batch, FMNForest,
};
use crate::proofs::{CompressedBloom, CompressionAlgo};
use crate::bucketed::{BucketedAbsenceProof, BucketedLookupProof};
use crate::vrf;
use crate::{h3, FOREST_PREFIX, HEAD_PREFIX};

// ---------------------------------------------------------------------------
// Supporting data structures
// ---------------------------------------------------------------------------

/// Compact summary of one tree in the forest (no full Bloom filter needed).
///
/// Also the shape of a single FMN LEAF in an epoch bundle (`size == 1`),
/// where `trie_root` is what lets the auditor recompute the leaf's
/// committed digest instead of taking `tree_hash` on faith.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeSummary {
    /// Root hash of the tree (32 bytes).
    pub tree_hash: [u8; 32],
    /// Merkle root of the tree's Bloom filter (32 bytes) — `Some` at or
    /// below bucket height, `None` above it, where the tree carries no
    /// filter and hashes with [`bare_node_digest`].
    pub bloom_root: Option<[u8; 32]>,
    /// Number of leaves.
    pub size: u32,
    /// Number of entries under this tree.
    pub n_entries: u64,
    /// Root of the leaf's entry trie — `Some` exactly when `size == 1`.
    pub trie_root: Option<[u8; 32]>,
}

impl TreeSummary {
    /// Summarize a forest root (or any interior node).
    pub fn of(node: &crate::fmn::FMNNode) -> Self {
        TreeSummary {
            tree_hash: node.hash,
            bloom_root: node.bloom_root,
            size: node.size as u32,
            n_entries: node.n_entries,
            trie_root: node.trie_root,
        }
    }

    /// Is this a well-formed leaf summary whose `tree_hash` really is the
    /// digest of its own `(trie_root, bloom_root, n_entries)`?
    ///
    /// The auditor's one defence against a server committing a leaf over
    /// one filter and describing it with another: before this existed,
    /// `tree_hash` was taken on faith and the per-level Bloom openings in
    /// every membership proof were what covered the gap.
    pub fn is_valid_leaf(&self) -> bool {
        let Some(trie_root) = self.trie_root else {
            return false;
        };
        // Every leaf has a filter — a leaf is one leaf, always at or below
        // bucket height — so a leaf summary without one is malformed.
        let Some(bloom_root) = self.bloom_root else {
            return false;
        };
        self.size == 1
            && self.n_entries >= 1
            && self.n_entries <= u32::MAX as u64
            && self.tree_hash == leaf_digest(&trie_root, &bloom_root, self.n_entries as u32)
    }

    /// Does this summary describe a tree that carries a filter, given the
    /// bucket size? The answer comes from `size`, so a summary whose
    /// `bloom_root` disagrees with its own size is rejected by
    /// [`shape_is_consistent`](Self::shape_is_consistent).
    pub fn has_filter(&self, bucket_leaves: u64) -> bool {
        size_has_filter(self.size as u64, bucket_leaves)
    }

    /// Is this summary's `bloom_root` present exactly when its size says it
    /// should be?
    ///
    /// The auditor's guard against a server describing a bare node with a
    /// filter (a filter no digest binds) or a bucket root without one (a
    /// tree whose filter it could then never check).
    pub fn shape_is_consistent(&self, bucket_leaves: u64) -> bool {
        self.bloom_root.is_some() == self.has_filter(bucket_leaves)
    }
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
    /// Compressed bloom filter for each old tree root (parallel to
    /// `old_tree_summaries`); `None` for a root above bucket height, which
    /// has no filter.
    pub old_tree_blooms: Vec<Option<CompressedBloom>>,
    /// Compressed bloom filter for each new tree root (parallel to
    /// `new_tree_summaries`). Always present: the new side is this epoch's
    /// single LEAF.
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
///
/// The digest-only (stateless) proof is `Some` only on the in-RAM oracle
/// path, for the paper benchmarks and tests that measure it. It is a
/// BOOTSTRAP object — a new verifier joining at some epoch needs exactly
/// one — so it is never persisted per epoch (a root filter of a
/// mid-density tree at m=27 is ~16 MB, and persisting one per tree per
/// epoch is what filled a 400 GB disk at 23% of a 2^31 build) and the
/// steady-state audit path never reads it: a stateful verifier checks
/// the merge from its own retained summaries + bloom indices plus only
/// the new epoch's root blooms.
#[derive(Debug, Clone)]
pub struct EpochBundle {
    pub epoch: u64,
    /// Forest root before this epoch.
    pub old_root: [u8; 32],
    /// Forest root after this epoch.
    pub new_root: [u8; 32],
    pub digest_only_proof: Option<DigestOnlyExtensionProof>,
    pub bloom_aware_proof: BloomAwareExtensionProof,
}

// ---------------------------------------------------------------------------
// The in-RAM engine's label locator
// ---------------------------------------------------------------------------

/// Where an entry's leaf went into the forest: the tree it was first
/// committed under and its leaf index there. Merges move the leaf; the
/// server's relocation chain resolves its current position from this.
#[derive(Debug, Clone)]
struct LabelPosition {
    epoch: u64,
    /// Hash of the tree root this entry's leaf was initially placed into.
    initial_tree_hash: [u8; 32],
    /// Index of the LEAF holding this entry within that initial tree
    /// (0-based). Entries within the leaf are addressed by label, through
    /// the leaf's trie.
    initial_leaf_index: usize,
}

// ---------------------------------------------------------------------------
// Extension proof verification helpers
// ---------------------------------------------------------------------------

/// Deduplicate an epoch batch per label — last write wins.
///
/// An epoch is a map label → value, so within a batch only each label's
/// final write survives, in the order of the surviving (final)
/// occurrences. This is what makes the strict since-epoch verification
/// bound complete for honest servers: at most one entry per (label, epoch)
/// ever exists. Labels are opaque bytes and need not be valid UTF-8.
pub fn dedupe_epoch_entries_bytes<'a>(
    entries: &[(&'a [u8], &'a [u8])],
) -> Vec<(&'a [u8], &'a [u8])> {
    let mut last: std::collections::HashMap<&[u8], usize> =
        std::collections::HashMap::with_capacity(entries.len());
    for (i, &(label, _)) in entries.iter().enumerate() {
        last.insert(label, i);
    }
    entries
        .iter()
        .enumerate()
        .filter(|&(i, &(label, _))| last[label] == i)
        .map(|(_, &e)| e)
        .collect()
}

/// Compute the head digest from a list of tree summaries and the running
/// filter's root — the auditor's half of [`FMNForest::forest_root`].
///
/// `running_root` is what makes the running filter auditable per epoch: an
/// epoch bundle's `old_root`/`new_root` are this digest, so a client that
/// recomputed the open bucket's filter itself checks the server's copy of it
/// by reproducing the bundle's roots, with no extra field to tamper with.
/// The empty open bucket commits `merkleize_sparse(&[])`, never a zero
/// digest, so "no running filter" is not expressible.
pub fn forest_root_from_summaries(
    summaries: &[TreeSummary],
    running_root: &[u8; 32],
) -> [u8; 32] {
    let mut acc = [0u8; 32];
    for ts in summaries {
        acc = h3(&[FOREST_PREFIX], &acc, &ts.tree_hash);
    }
    h3(&[HEAD_PREFIX], &acc, running_root)
}

/// One retained filter in the auditor's state, in whichever representation
/// is smaller.
///
/// A root's filter is a set of bits in a `2^m`-bit universe. Sorted indices
/// cost 4 bytes each and win while the set is sparse; the bit array costs
/// `2^m / 8` however full it is. The crossover is at `2^m / 32` set bits,
/// and at the design point both sides of it occur in the SAME state: the
/// open bucket's roots run from one leaf (~131k bits, 512 KB sparse) to
/// 1024 leaves (~126M bits, 503 MB sparse against 134 MB dense).
///
/// Between epochs a retained list rests in the state file's own encoding
/// (`Packed`), and a closed bucket's root keeps only its filter root
/// (`Sealed`): worst case, just before a bucket closes at m = 30, the
/// eleven in-bucket roots come to ~194 MB (`docs/virtual_bench_bucketed_spec.md`
/// §9).
#[derive(Clone, PartialEq, Eq)]
pub enum PendingFilter {
    /// Sorted, deduplicated set-bit indices.
    Sparse(Vec<u32>),
    /// The whole bit array. Carried as a [`SimpleBloom`] so that the merkle
    /// root and the in-place OR are the same code the server uses.
    Dense(SimpleBloom),
    /// An IDLE list, in the encoding the state file stores — Elias-Fano,
    /// inverted Elias-Fano, or the raw array, whichever
    /// [`pick_compression_algo`] chooses.
    ///
    /// This is what the auditor keeps BETWEEN epochs. A retained root's list
    /// is read only when a carry reaches it, which for level `j` is once
    /// every `2^(j+1)` epochs, so the state that dominates the auditor's
    /// memory is also the coldest thing in it. At the m = 30 design point a
    /// full open bucket is about 195 MB in this form against 534 MB as
    /// `Sparse`/`Dense` — and because it is the state file's own encoding,
    /// saving and loading are moves rather than conversions.
    Packed(CompressedBloom),
    /// The list of a CLOSED bucket's root: gone, with its filter root kept.
    ///
    /// Nothing reads it again. No node above bucket height carries a
    /// filter, so the only ways a filter is read are a carry at or below
    /// bucket height (and this root's parent is bare — [`carry_pair`]
    /// returns before touching children for a bare result) and the running
    /// filter's OR (which is only over roots of size BELOW `bucket_leaves`).
    /// That is the whole point of the bucket cut: the auditor forgets a
    /// bucket once its root is verified.
    ///
    /// Reading one is a bug, not a malformed input, so [`n_set`](Self::n_set),
    /// [`or`](Self::or), [`or_into`](Self::or_into) and
    /// [`to_sparse`](Self::to_sparse) panic rather than return something
    /// plausible.
    Sealed([u8; 32]),
}

impl std::fmt::Debug for PendingFilter {
    /// Prints the shape, never the bits: a dense arm is `2^m / 8` bytes and
    /// a sparse one can be hundreds of megabytes of indices.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PendingFilter::Sparse(v) => write!(f, "PendingFilter::Sparse({} bits set)", v.len()),
            PendingFilter::Dense(b) => {
                write!(f, "PendingFilter::Dense(2^{} bits)", b.m)
            }
            PendingFilter::Packed(cb) => write!(
                f,
                "PendingFilter::Packed({:?}, {} bytes)",
                cb.algo,
                cb.data.len()
            ),
            PendingFilter::Sealed(_) => write!(f, "PendingFilter::Sealed"),
        }
    }
}

impl PendingFilter {
    /// Wrap a sorted, deduplicated index list, switching to the bit array
    /// when that is smaller.
    pub fn from_sparse(indices: Vec<u32>, m: u32, k: u32, lam: u32) -> Self {
        if Self::dense_is_smaller(indices.len(), m) {
            let mut bloom = SimpleBloom::new(m, k, lam);
            bloom.set_positions(&indices);
            PendingFilter::Dense(bloom)
        } else {
            PendingFilter::Sparse(indices)
        }
    }

    /// `4 · n > 2^m / 8` — four bytes an index against the flat array.
    fn dense_is_smaller(n_set: usize, m: u32) -> bool {
        (n_set as u64).saturating_mul(4) > (1u64 << m) / 8
    }

    /// Pack an idle list into the state file's own encoding.
    ///
    /// `Sparse` goes through [`compress_bloom_indices`]; `Dense` through the
    /// streaming encoder, so a bucket-close carry never materializes its
    /// result as indices (that would be ~950 MB transient at m = 30 for a
    /// value about to become a ~118 MB blob); `Packed` and `Sealed` are
    /// already idle.
    pub fn pack(self, m: u32) -> Self {
        match self {
            PendingFilter::Sparse(v) => PendingFilter::Packed(compress_bloom_indices(&v, m)),
            PendingFilter::Dense(b) => {
                let universe = crate::ef::ef_universe(m);
                let n = b.raw_bytes().iter().map(|x| x.count_ones() as usize).sum::<usize>();
                // A saturated 2^32-bit array has 2^32 set bits — one more
                // than the EF header's `n: u32` can name. `pick` never
                // chooses EF for it (a full universe is `Raw` by size), so
                // the cast below is never reached with that value.
                let algo = pick_compression_algo(n, universe as usize);
                let data = match algo {
                    CompressionAlgo::EliasFano => {
                        crate::ef::elias_fano_encode_iter(n, b.positions(), universe)
                    }
                    // Both of the others need the whole set in hand anyway,
                    // and the raw array IS the encoding — move it.
                    CompressionAlgo::Raw => b.bits,
                    _ => elias_fano_encode_inverted(&b.to_sparse(), universe),
                };
                PendingFilter::Packed(CompressedBloom { algo, data })
            }
            already => already,
        }
    }

    /// Does this representation already hold the whole bit space, so that an
    /// OR involving it should go dense without consulting set-bit counts?
    ///
    /// Asking `n_set` first would be the wrong order: counting a dense arm's
    /// bits, or a raw-packed one's, is a popcount of `2^m / 8` bytes for a
    /// number that cannot change the answer.
    fn wants_dense(&self) -> bool {
        match self {
            PendingFilter::Sparse(_) => false,
            PendingFilter::Dense(_) => true,
            PendingFilter::Packed(cb) => !matches!(cb.algo, CompressionAlgo::EliasFano),
            PendingFilter::Sealed(_) => sealed_is_never_read(),
        }
    }

    /// Number of set bits. `O(1)` for a sparse list and for the Elias-Fano
    /// packing (its header carries the count); a popcount otherwise.
    pub fn n_set(&self) -> usize {
        match self {
            PendingFilter::Sparse(v) => v.len(),
            PendingFilter::Dense(b) => b.raw_bytes().iter().map(|x| x.count_ones() as usize).sum(),
            PendingFilter::Packed(cb) => packed_n_set(cb),
            PendingFilter::Sealed(_) => sealed_is_never_read(),
        }
    }

    /// The committed merkle root of this filter.
    ///
    /// The two arms MUST agree for the same bit set — the auditor compares
    /// this against a summary a server produced from the other
    /// representation — which they do because both walk the same chunk tree
    /// with the same zero-collapse and the same saturation rule.
    pub fn merkleize(&self, m: u32, k: u32, lam: u32) -> [u8; 32] {
        match self {
            PendingFilter::Sparse(v) => SimpleBloom::merkleize_sparse(v, m, k, lam),
            PendingFilter::Dense(b) => b.merkleize(),
            // The root IS what a sealed list keeps, so this is the one
            // operation it answers.
            PendingFilter::Sealed(root) => *root,
            // Through the bit array: one `2^m / 8` transient on a cold path
            // (the disk boundary check, and an `Untrusted` old side), and no
            // index vector whatever the encoding.
            PendingFilter::Packed(_) => {
                let mut b = SimpleBloom::new(m, k, lam);
                self.or_into(&mut b);
                b.merkleize()
            }
        }
    }

    /// The union of two filters, re-choosing the representation for the
    /// result — a carry is where a set crosses the threshold.
    ///
    /// The result is `Sparse` or `Dense`: it is about to be merkleized and,
    /// if it survives the epoch as a root, packed. Packing every
    /// intermediate of a cascade would encode values nothing keeps.
    pub fn or(&self, other: &Self, m: u32, k: u32, lam: u32) -> Self {
        // Sparse only while both sides are sparse AND the union still fits
        // under the crossover. Otherwise a fresh bit array, ORed into from
        // each side — which for a packed side streams its encoding and never
        // expands it to indices.
        let both_sparse = !self.wants_dense() && !other.wants_dense();
        if both_sparse && !Self::dense_is_smaller(self.n_set() + other.n_set(), m) {
            if let (PendingFilter::Sparse(a), PendingFilter::Sparse(b)) = (self, other) {
                return Self::from_sparse(combine_or_sparse(a, b), m, k, lam);
            }
            // One side is EF-packed: decode both and take the same path.
            // The bound above says the union is under the crossover, so the
            // index vectors here are the smaller representation.
            return Self::from_sparse(
                combine_or_sparse(&self.to_sparse(), &other.to_sparse()),
                m,
                k,
                lam,
            );
        }
        let mut bloom = SimpleBloom::new(m, k, lam);
        self.or_into(&mut bloom);
        other.or_into(&mut bloom);
        PendingFilter::Dense(bloom)
    }

    /// OR into a bit array — how the running filter is accumulated over the
    /// open bucket's roots without materializing their union as indices, and
    /// how a packed list is read at all.
    ///
    /// A malformed packed encoding sets fewer bits (or none), never panics:
    /// it can only have come from a state file, and the result is a filter
    /// root that does not match the summary it is checked against.
    pub fn or_into(&self, dst: &mut SimpleBloom) {
        match self {
            PendingFilter::Sparse(v) => dst.set_positions(v),
            PendingFilter::Dense(b) => dst.or_in(b),
            PendingFilter::Sealed(_) => sealed_is_never_read(),
            PendingFilter::Packed(cb) => packed_or_into(cb, dst),
        }
    }

    /// Bytes this filter's representation occupies — what the auditor's
    /// retained state actually costs, independent of what the OS reports.
    ///
    /// `capacity`, not `len`: a carry's result comes out of
    /// [`combine_or_sparse`], which reserves `a.len() + b.len()` and never
    /// shrinks, so a list that overlaps its sibling holds more allocation
    /// than it has indices. Reporting `len` under-counts every
    /// carry-produced list in the auditor's state.
    pub fn heap_bytes(&self) -> usize {
        match self {
            PendingFilter::Sparse(v) => v.capacity() * 4,
            PendingFilter::Dense(b) => b.raw_bytes().len(),
            PendingFilter::Packed(cb) => cb.data.capacity(),
            // A sealed root's 32 bytes live inline in the enum.
            PendingFilter::Sealed(_) => 0,
        }
    }

    /// Whether this arm is the dense one — for reporting which side of the
    /// crossover a retained root landed on.
    pub fn is_dense(&self) -> bool {
        matches!(self, PendingFilter::Dense(_))
    }

    /// A one-word label for reporting what a retained root is held as.
    pub fn kind(&self) -> &'static str {
        match self {
            PendingFilter::Sparse(_) => "sparse",
            PendingFilter::Dense(_) => "dense",
            PendingFilter::Sealed(_) => "sealed",
            PendingFilter::Packed(cb) => match cb.algo {
                CompressionAlgo::EliasFano => "ef",
                CompressionAlgo::InvertedEliasFano => "inv-ef",
                CompressionAlgo::Raw => "raw",
                _ => "packed?",
            },
        }
    }

    /// The address of the backing allocation.
    ///
    /// For asserting that an untouched root's filter was MOVED across an
    /// epoch rather than copied — the property `take_merged_bits` exists for,
    /// and worth ~1.4 GB of memcpy per epoch at the design point.
    pub fn alloc_ptr(&self) -> *const u8 {
        match self {
            PendingFilter::Sparse(v) => v.as_ptr() as *const u8,
            PendingFilter::Dense(b) => b.raw_bytes().as_ptr(),
            PendingFilter::Packed(cb) => cb.data.as_ptr(),
            // Nothing to track: a sealed root has no allocation.
            PendingFilter::Sealed(_) => std::ptr::null(),
        }
    }

    /// The set as sorted indices — what the persisted form compresses.
    ///
    /// A malformed packed encoding yields an empty list rather than
    /// panicking; see [`or_into`](Self::or_into).
    pub fn to_sparse(&self) -> Vec<u32> {
        match self {
            PendingFilter::Sparse(v) => v.clone(),
            PendingFilter::Dense(b) => b.to_sparse(),
            PendingFilter::Sealed(_) => sealed_is_never_read(),
            PendingFilter::Packed(cb) => match cb.algo {
                CompressionAlgo::EliasFano => elias_fano_decode(&cb.data).unwrap_or_default(),
                CompressionAlgo::InvertedEliasFano => {
                    elias_fano_decode_inverted(&cb.data).unwrap_or_default()
                }
                // The raw array IS the bits; anything else cannot appear in
                // a retained list and reads as empty.
                CompressionAlgo::Raw => crate::bloom::set_bit_positions(&cb.data).collect(),
                _ => Vec::new(),
            },
        }
    }
}

/// The message every read of a sealed list carries. A separate function so
/// the invariant is stated once.
#[cold]
fn sealed_is_never_read() -> ! {
    panic!(
        "a sealed bucket root's filter was read: nothing above bucket height carries a \
         filter, so no carry and no running-filter OR can reach a closed bucket's root"
    )
}

/// Set bits of a packed encoding into a bit array.
fn packed_or_into(cb: &CompressedBloom, dst: &mut SimpleBloom) {
    packed_or_into_bytes(cb, &mut dst.bits)
}

/// The byte-level half of [`packed_or_into`], so a raw arm can be read into
/// a plain buffer as well as into a [`SimpleBloom`].
fn packed_or_into_bytes(cb: &CompressedBloom, dst: &mut [u8]) {
    let n_bits = (dst.len() as u64) * 8;
    match cb.algo {
        CompressionAlgo::EliasFano => {
            let Some(it) = elias_fano_decode_iter(&cb.data) else {
                return;
            };
            for idx in it {
                // A position past the array can only come from a corrupted
                // blob; skipping it leaves a root that will not match.
                if (idx as u64) < n_bits {
                    dst[idx as usize / 8] |= 1 << (idx % 8);
                }
            }
        }
        CompressionAlgo::InvertedEliasFano => {
            // The encoding names the ZEROS, and wins only when they are
            // few — so decoding THEM is the cheap direction, and the set
            // bits go in as the ranges between them.
            if cb.data.len() < 4 {
                return;
            }
            let universe = u32::from_be_bytes(cb.data[0..4].try_into().unwrap()) as u64;
            let Some(zeros) = elias_fano_decode(&cb.data[4..]) else {
                return;
            };
            let mut next: u64 = 0;
            for z in zeros {
                let z = z as u64;
                if z < next {
                    return;
                }
                crate::bloom::or_bit_range_into(dst, next, z.min(universe));
                next = z + 1;
            }
            crate::bloom::or_bit_range_into(dst, next, universe);
        }
        CompressionAlgo::Raw => {
            if cb.data.len() == dst.len() {
                for (d, s) in dst.iter_mut().zip(cb.data.iter()) {
                    *d |= *s;
                }
            }
        }
        // `Sealed` never reaches here (it is a separate arm), and no other
        // algorithm may appear in a retained list: `ClientState::to_auditor`
        // refuses them by name.
        _ => {}
    }
}

/// Set-bit count of a packed encoding, from its header where it has one.
fn packed_n_set(cb: &CompressedBloom) -> usize {
    match cb.algo {
        CompressionAlgo::EliasFano => {
            if cb.data.len() < 4 {
                0
            } else {
                u32::from_be_bytes(cb.data[0..4].try_into().unwrap()) as usize
            }
        }
        CompressionAlgo::InvertedEliasFano => {
            if cb.data.len() < 8 {
                0
            } else {
                let universe = u32::from_be_bytes(cb.data[0..4].try_into().unwrap()) as usize;
                let zeros = u32::from_be_bytes(cb.data[4..8].try_into().unwrap()) as usize;
                universe.saturating_sub(zeros)
            }
        }
        CompressionAlgo::Raw => cb.data.iter().map(|x| x.count_ones() as usize).sum(),
        _ => 0,
    }
}

/// Wrap already-decoded index lists as [`PendingFilter`]s — the conversion
/// at the boundary, for callers that build sparse lists themselves (the
/// benches and the model bins) and hand them to the auditor.
pub fn pending_from_sparse_lists(
    lists: &[Option<Vec<u32>>],
    m: u32,
    k: u32,
    lam: u32,
) -> Vec<Option<PendingFilter>> {
    lists
        .iter()
        .map(|o| o.as_ref().map(|v| PendingFilter::from_sparse(v.clone(), m, k, lam)))
        .collect()
}

/// The running filter's committed root for a forest given as
/// `(leaf count, set-bit list)` per root.
///
/// The running filter is the OR of the filters of every tree of fewer than
/// `bucket_leaves` leaves — exactly the open bucket, since a power-of-two
/// bucket makes every closed one a single height-b node. So it is a
/// FUNCTION of state the auditor already holds: nothing to persist, nothing
/// for a server to assert, and no way for the two sides to drift apart. The
/// server maintains its copy incrementally only because re-ORing the open
/// bucket every commit would move `O(b · 2^m)` bits.
///
/// `None` when a tree inside the open bucket has no list, which means the
/// caller cannot compute the head at all (an [`adopt_head`] client, say) —
/// distinct from an open bucket that is empty, which commits
/// `merkleize_sparse(&[])`.
///
/// [`adopt_head`]: KTClient::adopt_head
/// The running-filter root of an EMPTY open bucket — what a head sitting on
/// a bucket boundary commits, and where each bucket starts.
///
/// It is the merkleization of no set bits, not a zero digest: "no running
/// filter" has no encoding, so a verifier never has to choose between two
/// representations of nothing.
pub fn empty_running_root(m: u32, k: u32, lam: u32) -> [u8; 32] {
    SimpleBloom::merkleize_sparse(&[], m, k, lam)
}

/// The head digest of the empty forest — the `old_root` of epoch 1.
///
/// Not all-zero: the head folds the running filter in, and an empty open
/// bucket commits [`empty_running_root`].
pub fn genesis_root(m: u32, k: u32, lam: u32) -> [u8; 32] {
    forest_root_from_summaries(&[], &empty_running_root(m, k, lam))
}

pub fn running_root_from_roots<'a>(
    roots: impl IntoIterator<Item = (u32, Option<&'a PendingFilter>)>,
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
) -> Option<[u8; 32]> {
    let mut open: Vec<&PendingFilter> = Vec::new();
    for (size, list) in roots {
        if size as u64 >= bucket_leaves {
            continue;
        }
        open.push(list?);
    }
    // Nothing, one root, or a union. The cases are separated so the common
    // ones cost nothing: an empty open bucket allocates no filter at all,
    // and a single root is merkleized where it lies rather than copied.
    // Only a real union allocates, and then into ONE accumulator — the
    // earlier form concatenated every root's indices into a single `Vec`,
    // which at the design point is over a gigabyte of copy per epoch to
    // produce a root it then throws away.
    match open.as_slice() {
        [] => Some(empty_running_root(m, k, lam)),
        [only] => Some(only.merkleize(m, k, lam)),
        // The set-bit total decides sparse-vs-dense, but ONLY when every
        // side is sparse — and only then is it free (`n_set` on a sparse
        // list is its length). A dense side settles the question on its
        // own, and counting its bits would popcount `2^m / 8` bytes per
        // root per call for a number the next line discards: 134 MB a root
        // at the design point.
        many if many.iter().any(|f| f.wants_dense()) => {
            let mut acc = SimpleBloom::new(m, k, lam);
            for f in many {
                f.or_into(&mut acc);
            }
            Some(acc.merkleize())
        }
        many => {
            let total: usize = many.iter().map(|f| f.n_set()).sum();
            if PendingFilter::dense_is_smaller(total, m) {
                let mut acc = SimpleBloom::new(m, k, lam);
                for f in many {
                    f.or_into(&mut acc);
                }
                Some(acc.merkleize())
            } else {
                let mut union: Vec<u32> = Vec::with_capacity(total);
                for f in many {
                    match f {
                        PendingFilter::Sparse(v) => union.extend_from_slice(v),
                        // EF-packed, and under the crossover by the check
                        // above: decoding it is the smaller representation.
                        PendingFilter::Packed(_) => union.extend_from_slice(&f.to_sparse()),
                        PendingFilter::Dense(_) | PendingFilter::Sealed(_) => {
                            unreachable!("checked above")
                        }
                    }
                }
                union.sort_unstable();
                union.dedup();
                Some(SimpleBloom::merkleize_sparse(&union, m, k, lam))
            }
        }
    }
}

/// Decode a [`CompressedBloom`] into sorted set-bit indices. The Elias-Fano
/// forms decode directly; only `Raw` materializes the `2^m / 8` byte array.
pub fn decompress_to_indices(cb: &CompressedBloom, m: u32, k: u32, lam: u32) -> Option<Vec<u32>> {
    match cb.algo {
        CompressionAlgo::EliasFano => elias_fano_decode(&cb.data),
        CompressionAlgo::InvertedEliasFano => elias_fano_decode_inverted(&cb.data),
        CompressionAlgo::Raw => {
            let expected_len = (1usize << m) / 8;
            if cb.data.len() != expected_len {
                return None;
            }
            let bf = SimpleBloom::from_bits(cb.data.clone(), m, k, lam);
            Some(bf.to_sparse())
        }
        // A sealed marker carries no bits. Only the client's own state file
        // may hold one; a bundle or snapshot claiming one is claiming a
        // filter root the auditor may not check, which is refused here.
        CompressionAlgo::Sealed => None,
    }
}

use crate::ef::{
    ef_encoded_size, elias_fano_decode, elias_fano_decode_inverted, elias_fano_decode_iter,
    elias_fano_encode, elias_fano_encode_inverted,
};

/// Pick the best compression algorithm for a bloom filter based on density.
///
/// Deterministic: compares analytical EF, inverted-EF, and raw sizes.
/// No trial compression is performed.
pub fn pick_compression_algo(n_set_bits: usize, universe: usize) -> CompressionAlgo {
    let ef_size = ef_encoded_size(n_set_bits, universe);
    let n_zeros = universe - n_set_bits;
    // The inverted arm writes its universe into a frozen 4-byte prefix, so a
    // universe that does not fit one (`2^32`) is simply not on offer. Nothing
    // is lost: inverted EF wins only past half density, where a k = 2 filter
    // has a false-positive rate above 25% and no cell of the grid goes.
    let inv_ef_size = if universe <= u32::MAX as usize {
        4 + ef_encoded_size(n_zeros, universe) // universe prefix
    } else {
        usize::MAX
    };
    let raw_size = universe / 8;

    if ef_size <= inv_ef_size && ef_size <= raw_size {
        CompressionAlgo::EliasFano
    } else if inv_ef_size <= ef_size && inv_ef_size <= raw_size {
        CompressionAlgo::InvertedEliasFano
    } else {
        CompressionAlgo::Raw
    }
}

/// The `data` bytes [`compress_bloom_indices`] would produce for a filter
/// with `n_set_bits` set bits at this `m`, without materializing one.
///
/// Analytic, and by construction the same algorithm choice
/// [`pick_compression_algo`] makes — so a MODEL of what the auditor retains
/// (or of how large a state file will be) and the encoder that actually
/// writes it cannot drift apart. The 1-byte algo tag and 4-byte length a
/// [`CompressedBloom`] carries on the wire are the caller's to add.
///
/// Never an under-estimate, and within a couple of bytes of what the
/// encoder writes: the high-bit array's length depends on the LARGEST set
/// index, which this takes to be near `2^m` — true of a Bloom filter, whose
/// bits are spread over the whole universe.
/// `packed_bloom_bytes_is_what_the_encoder_writes` pins both halves of that
/// across the density range.
pub fn packed_bloom_bytes(n_set_bits: usize, m: u32) -> usize {
    let universe = 1usize << m;
    let n = n_set_bits.min(universe);
    match pick_compression_algo(n, universe) {
        CompressionAlgo::EliasFano => ef_encoded_size(n, universe),
        // The inverted arm writes a 4-byte universe prefix, then encodes the
        // ZEROS.
        CompressionAlgo::InvertedEliasFano => 4 + ef_encoded_size(universe - n, universe),
        _ => universe.div_ceil(8),
    }
}

/// Compress sorted set-bit `indices` for a bloom filter with the given `m`
/// parameter, picking the best algorithm automatically.
pub fn compress_bloom_indices(indices: &[u32], m: u32) -> CompressedBloom {
    let universe = crate::ef::ef_universe(m);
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
/// key).  Falls back to `get_bloom()` + `compress_bloom_filter()` only for a
/// `Full` cache.
/// `None` for a node above bucket height, which has no filter to compress.
pub fn compress_bloom_from_node(
    node: &crate::fmn::FMNNode,
    m: u32,
    k: u32,
    lam: u32,
) -> Option<CompressedBloom> {
    node.bloom_root?;
    if let Some(indices) = node.try_get_sparse(m, k, lam) {
        return Some(compress_bloom_indices(&indices, m));
    }
    // Fallback: a `Full` cache.
    Some(compress_bloom_filter(&node.get_bloom(m, k, lam)))
}

/// Who vouches for the OLD side of a merge simulation.
///
/// The old-side blooms are re-merkleized against their summaries before
/// every simulated merge. That check is meaningful only when the old state
/// came from somewhere the caller cannot vouch for; when it is the caller's
/// own audited state it is pure cost, paid once per epoch over a walk that
/// can be tens of thousands of epochs long.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OldBloomTrust {
    /// Old summaries + indices are the caller's own audited state:
    /// produced by the previous epoch's verified
    /// merge, or loaded through the checked path in
    /// [`ClientState::to_auditor`](crate::client::ClientState::to_auditor).
    /// Skip re-merkleizing them.
    ClientAudited,
    /// Old state arrived from outside — embedded in a proof, supplied
    /// by a bench or test. Re-merkleize every old bloom.
    Untrusted,
}

/// One merge step — `new_parent` in summary form.
///
/// Branches on the RESULTING size, exactly as
/// [`crate::fmn::new_parent`](crate::fmn) does: at or below bucket height
/// the parent is the OR of the children's filters, its Bloom root (with the
/// uniform-subtree collapse), and
/// the filtered digest; above it the parent has no filter, so no OR is
/// computed, no list is returned, and the digest is
/// [`bare_node_digest`]. The auditor's whole retained state is the set of
/// in-bucket lists, and this is where it stops growing.
#[allow(clippy::too_many_arguments)]
fn carry_pair(
    left_ts: &TreeSummary,
    left_idx: Option<&PendingFilter>,
    right_ts: &TreeSummary,
    right_idx: Option<&PendingFilter>,
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
) -> (TreeSummary, Option<PendingFilter>) {
    let size = left_ts.size + right_ts.size;
    if !size_has_filter(size as u64, bucket_leaves) {
        return (
            TreeSummary {
                tree_hash: bare_node_digest(&left_ts.tree_hash, &right_ts.tree_hash),
                bloom_root: None,
                size,
                n_entries: left_ts.n_entries + right_ts.n_entries,
                trie_root: None,
            },
            None,
        );
    }
    // At or below bucket height both children must have brought lists —
    // their own heights are lower still. A missing one is a malformed old
    // state or a bundle the shape checks should already have refused.
    let (Some(left_idx), Some(right_idx)) = (left_idx, right_idx) else {
        panic!("carry at or below bucket height with a child that has no filter list");
    };
    let combined = left_idx.or(right_idx, m, k, lam);
    let combined_root = combined.merkleize(m, k, lam);
    let merged_hash = node_digest(&left_ts.tree_hash, &right_ts.tree_hash, &combined_root);
    (
        TreeSummary {
            tree_hash: merged_hash,
            bloom_root: Some(combined_root),
            size,
            n_entries: left_ts.n_entries + right_ts.n_entries,
            trie_root: None,
        },
        Some(combined),
    )
}

/// One root's set-bit list as a simulated merge leaves it: either an OLD
/// root the merge did not touch — named by its position in the caller's
/// old list, and NOT copied — or a list the merge built (a carry, or one
/// of this epoch's leaves).
///
/// The distinction is the whole cost of a long audit. At the design point
/// a retained root runs to 2^27 set bits (512 MB as a `Vec<u32>`), most
/// epochs carry into none of the big ones, and copying every retained
/// list per epoch was measured at ~1.4 GB of memcpy — 0.67 s of a 0.67 s
/// epoch on the 2^31 store. Callers that own their old lists hand them
/// over with [`take_merged_bits`]; the rest use [`clone_merged_bits`].
/// A root above bucket height has NO list — `Built(None)` — and that is
/// distinct from a root whose filter happens to be empty. Keeping them
/// apart is what stops a bare node's absent filter being read as an
/// all-zero one.
#[derive(Debug)]
pub enum MergedBits {
    Old(usize),
    Built(Option<PendingFilter>),
}

impl MergedBits {
    /// The list itself, borrowing an untouched root from `old`; `None` for
    /// a root above bucket height.
    pub fn as_slice<'a>(
        &'a self,
        old: &'a [Option<PendingFilter>],
    ) -> Option<&'a PendingFilter> {
        match self {
            MergedBits::Old(i) => old[*i].as_ref(),
            MergedBits::Built(v) => v.as_ref(),
        }
    }
}

/// Owned lists for a merge result, MOVING each untouched root out of
/// `old` — the caller's previous state, consumed. Nothing is copied.
pub fn take_merged_bits(
    merged: Vec<MergedBits>,
    old: Vec<Option<PendingFilter>>,
) -> Vec<Option<PendingFilter>> {
    let mut old: Vec<Option<Option<PendingFilter>>> = old.into_iter().map(Some).collect();
    merged
        .into_iter()
        .map(|b| match b {
            MergedBits::Old(i) => old[i].take().expect("an old root is referenced at most once"),
            MergedBits::Built(v) => v,
        })
        .collect()
}

/// Owned lists for a merge result when the caller keeps its old state:
/// untouched roots are cloned. Stateful clients use [`take_merged_bits`].
pub fn clone_merged_bits(
    merged: Vec<MergedBits>,
    old: &[Option<PendingFilter>],
) -> Vec<Option<PendingFilter>> {
    merged
        .into_iter()
        .map(|b| match b {
            MergedBits::Old(i) => old[i].clone(),
            MergedBits::Built(v) => v,
        })
        .collect()
}

/// Where a stack item's set-bit list lives during the merge.
enum Bits {
    Old(usize),
    New(usize),
    Built(Option<PendingFilter>),
}

impl Bits {
    fn slice<'a>(
        &'a self,
        old: &'a [Option<PendingFilter>],
        new: &'a [Option<PendingFilter>],
    ) -> Option<&'a PendingFilter> {
        match self {
            Bits::Old(i) => old[*i].as_ref(),
            Bits::New(j) => new[*j].as_ref(),
            Bits::Built(v) => v.as_ref(),
        }
    }
}

/// `old_trust` says who vouches for the OLD side; see [`OldBloomTrust`].
/// The NEW side is always checked — it arrives from the server, as this
/// epoch's leaves.
///
/// Returns the final root summaries; per root, either the position of an
/// untouched OLD list or the list the merge built (see [`MergedBits`]); and
/// the filter root of the node of exactly `bucket_leaves` leaves this merge
/// created, if it created one.
///
/// That third value is a bucket CLOSING. The node it names may not survive
/// as a root — at head 8 with `L = 4` the cascade builds the 4-leaf bucket
/// and immediately folds it into an 8-leaf bare node — so it cannot be
/// recovered from the final summaries, and it is the only thing the
/// accumulated running filter can be held to before it is reset. Same rule
/// as the server's (`FMNForest::bulk_merge_tracked`).
#[allow(clippy::too_many_arguments)]
pub fn simulate_bulk_merge_with_blooms(
    old_summaries: &[TreeSummary],
    old_indices: &[Option<PendingFilter>],
    new_leaves: &[TreeSummary],
    new_leaf_indices: &[Option<PendingFilter>],
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
    old_trust: OldBloomTrust,
) -> Option<(Vec<TreeSummary>, Vec<MergedBits>, Option<[u8; 32]>)> {
    if !bucket_leaves.is_power_of_two() {
        return None;
    }
    if old_summaries.len() != old_indices.len() {
        return None;
    }
    // Every summary must be in the shape its own SIZE gives it, on both
    // sides. Without this a server could describe a bare root with a
    // filter — a filter nothing binds, which would then be ORed into the
    // next bucket root and diverge the auditor permanently — or a bucket
    // root without one, which the auditor could never check again.
    if !old_summaries.iter().all(|ts| ts.shape_is_consistent(bucket_leaves))
        || !new_leaves.iter().all(|ts| ts.shape_is_consistent(bucket_leaves))
    {
        return None;
    }
    // A filter list must accompany exactly the roots that have a filter.
    if old_summaries
        .iter()
        .zip(old_indices)
        .any(|(ts, idx)| ts.bloom_root.is_some() != idx.is_some())
        || new_leaves
            .iter()
            .zip(new_leaf_indices)
            .any(|(ts, idx)| ts.bloom_root.is_some() != idx.is_some())
    {
        return None;
    }
    // One commit is one leaf: that is what makes a leaf's position its
    // epoch and the merge a canonical append. Anything else is refused
    // before a single hash is checked.
    if new_leaves.len() != 1 || new_leaf_indices.len() != 1 {
        return None;
    }
    // Pre-validate: each bloom's merkle root must match the summary.
    //
    // The NEW side is checked unconditionally: those blooms came off the
    // wire in this epoch's bundle. The OLD side is checked only when it
    // is [`OldBloomTrust::Untrusted`] — under `ClientAudited` the old
    // summaries and indices are the caller's own audited state and the
    // check is vacuous, so skipping it saves one full re-merkleize of
    // every retained root bloom PER EPOCH (the dominant cost of a long
    // catch-up walk).
    //
    // The new side gets a second check the old side does not need: each
    // entry must be a well-formed LEAF whose `tree_hash` is the digest of
    // its own `(trie_root, bloom_root, n_entries)`. Without it a server
    // could commit a leaf over one filter and hand the auditor another,
    // and nothing downstream would notice.
    let (old_valid, new_valid) = rayon::join(
        || match old_trust {
            OldBloomTrust::ClientAudited => true,
            OldBloomTrust::Untrusted => old_summaries
                .par_iter()
                .zip(old_indices.par_iter())
                .all(|(ts, idx)| match (&ts.bloom_root, idx) {
                    // Above bucket height there is nothing to check: the
                    // digest commits to no filter.
                    (None, None) => true,
                    (Some(root), Some(idx)) => idx.merkleize(m, k, lam) == *root,
                    _ => false,
                }),
        },
        || {
            new_leaves
                .par_iter()
                .zip(new_leaf_indices.par_iter())
                .all(|(ts, idx)| {
                    let Some(idx) = idx else { return false };
                    // A published leaf may not claim more positions than
                    // its entries could have set (invariant 4 of the
                    // `proofs` module docs). Without it a leaf could flip
                    // arbitrarily many bits, saturating its bucket's
                    // filters and killing absence for everyone in it.
                    if idx.n_set() as u64 > ts.n_entries.saturating_mul(k as u64) {
                        return false;
                    }
                    ts.is_valid_leaf() && ts.bloom_root == Some(idx.merkleize(m, k, lam))
                })
        },
    );
    if !old_valid || !new_valid {
        return None;
    }

    // The new side is this epoch's single leaf (the check above refuses
    // anything wider). On its own it carries into nothing, so no bucket can
    // close here: a bucket of one leaf is closed by the append itself, not
    // by a carry.
    let (new_summaries, new_indices) = (new_leaves.to_vec(), new_leaf_indices.to_vec());

    // Build interleaved items (same sorting as FMNForest::bulk_merge). The
    // lists are named, not copied: an old root that no carry reaches goes
    // back to the caller as the same allocation it came in as.
    let mut all_items: Vec<(TreeSummary, Bits, bool)> = old_summaries
        .iter()
        .enumerate()
        .map(|(i, ts)| (ts.clone(), Bits::Old(i), false))
        .chain(
            new_summaries
                .iter()
                .enumerate()
                .map(|(j, ts)| (ts.clone(), Bits::New(j), true)),
        )
        .collect();
    all_items.sort_by_key(|(ts, _, is_new)| (-(ts.size as i64), *is_new as i64));

    // Stack-based merge with sparse bloom tracking
    let mut summary_stack: Vec<TreeSummary> = Vec::new();
    let mut bits_stack: Vec<Bits> = Vec::new();
    // The bucket this merge closed, if it closed one. Recorded as the
    // cascade passes through bucket height, because the node may be merged
    // away in the same cascade.
    let mut closed: Option<[u8; 32]> = None;

    for (ts, bits, _) in all_items {
        summary_stack.push(ts);
        bits_stack.push(bits);

        while summary_stack.len() >= 2
            && summary_stack[summary_stack.len() - 1].size
                == summary_stack[summary_stack.len() - 2].size
        {
            let right_ts = summary_stack.pop().unwrap();
            let left_ts = summary_stack.pop().unwrap();
            let right = bits_stack.pop().unwrap();
            let left = bits_stack.pop().unwrap();
            let (parent, combined) = carry_pair(
                &left_ts,
                left.slice(old_indices, &new_indices),
                &right_ts,
                right.slice(old_indices, &new_indices),
                m,
                k,
                lam,
                bucket_leaves,
            );
            if parent.size as u64 == bucket_leaves {
                // A power-of-two bucket makes this node unique per merge:
                // one cascade passes bucket height at most once.
                closed = parent.bloom_root;
            }
            summary_stack.push(parent);
            bits_stack.push(Bits::Built(combined));
        }
    }

    // The batch's own lists are this call's to give away; only the old
    // side stays a reference into the caller's state.
    let mut new_indices: Vec<Option<Option<PendingFilter>>> =
        new_indices.into_iter().map(Some).collect();
    let merged = bits_stack
        .into_iter()
        .map(|b| match b {
            Bits::Old(i) => MergedBits::Old(i),
            Bits::New(j) => MergedBits::Built(
                new_indices[j].take().expect("a batch root is referenced at most once"),
            ),
            Bits::Built(v) => MergedBits::Built(v),
        })
        .collect();

    Some((summary_stack, merged, closed))
}

/// Verify a [`DigestOnlyExtensionProof`] given only `old_root` and `new_root`.
///
/// Decompresses all bloom filters, verifies their merkle roots match the
/// claimed tree summaries, and recomputes merged bloom roots via OR-combination
/// during the deterministic carry-merge simulation.
///
/// Returns `Some((final_summaries, final_blooms))` on success.
#[allow(clippy::too_many_arguments)]
pub fn verify_digest_only_proof(
    old_root: &[u8; 32],
    new_root: &[u8; 32],
    proof: &DigestOnlyExtensionProof,
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
) -> Option<(Vec<TreeSummary>, Vec<Option<PendingFilter>>)> {
    // 0. Length checks.
    if proof.old_tree_blooms.len() != proof.old_tree_summaries.len()
        || proof.new_tree_blooms.len() != proof.new_tree_summaries.len()
    {
        return None;
    }

    // 1. Decompress all blooms to sparse indices (old + new in parallel).
    //    No full 2^m/8 byte allocation for EF/Sparse encodings.
    let (old_result, new_result) = rayon::join(
        || {
            proof
                .old_tree_blooms
                .par_iter()
                .map(|cb| match cb {
                    None => Some(None),
                    Some(cb) => decompress_to_indices(cb, m, k, lam)
                        .map(|v| Some(PendingFilter::from_sparse(v, m, k, lam))),
                })
                .collect::<Option<Vec<_>>>()
        },
        || {
            proof
                .new_tree_blooms
                .par_iter()
                .map(|cb| {
                    decompress_to_indices(cb, m, k, lam)
                        .map(|v| Some(PendingFilter::from_sparse(v, m, k, lam)))
                })
                .collect::<Option<Vec<_>>>()
        },
    );
    let old_indices = old_result?;
    let new_indices = new_result?;

    // 2. Verify old_root matches the provided old summaries. The head folds
    //    in the running filter, which is the OR of the open bucket's lists —
    //    so this check needs the decoded lists and cannot come first.
    let old_running = running_root_from_roots(
        proof
            .old_tree_summaries
            .iter()
            .zip(old_indices.iter())
            .map(|(ts, bits)| (ts.size, bits.as_ref())),
        m,
        k,
        lam,
        bucket_leaves,
    )?;
    if &forest_root_from_summaries(&proof.old_tree_summaries, &old_running) != old_root {
        return None;
    }

    // 3. Simulate bulk merge using sparse bloom operations. The old state
    //    here is embedded in the proof — server-supplied — so it gets the
    //    full check.
    let (final_summaries, merged, _closed) = simulate_bulk_merge_with_blooms(
        &proof.old_tree_summaries,
        &old_indices,
        &proof.new_tree_summaries,
        &new_indices,
        m, k, lam,
        bucket_leaves,
        OldBloomTrust::Untrusted,
    )?;

    // 4. Verify new_root matches simulated final state, running filter
    //    included: the server's published head commits the open bucket's
    //    filter, and this is where it is held to the auditor's own OR of it.
    let new_running = running_root_from_roots(
        final_summaries
            .iter()
            .zip(merged.iter())
            .map(|(ts, b)| (ts.size, b.as_slice(&old_indices))),
        m,
        k,
        lam,
        bucket_leaves,
    )?;
    if &forest_root_from_summaries(&final_summaries, &new_running) != new_root {
        return None;
    }
    // The old lists were decoded above and are this call's to give away.
    Some((final_summaries, take_merged_bits(merged, old_indices)))
}

/// Verify a [`BloomAwareExtensionProof`] given the client's stored
/// `old_tree_summaries`, `old_tree_indices` (sorted set-bit indices), and the
/// expected `new_root`.
///
/// `old_trust` says who vouches for the old side; see [`OldBloomTrust`].
///
/// The running filter is DERIVED here, from the merge's own final in-bucket
/// lists — the definition in [`running_root_from_roots`]. That is the right
/// form for a stateless caller (a bench, a test, a one-shot check) and the
/// wrong one for a client walking the chain, which would pay one OR of the
/// whole open bucket per epoch for a value it could carry forward instead:
/// see [`KTClient::accept_epoch`], which keeps the accumulator.
///
/// Returns `Some((final_summaries, final_indices))` on success.
#[allow(clippy::too_many_arguments)]
pub fn verify_bloom_aware_proof(
    old_tree_summaries: &[TreeSummary],
    old_tree_indices: &[Option<PendingFilter>],
    new_root: &[u8; 32],
    proof: &BloomAwareExtensionProof,
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
    old_trust: OldBloomTrust,
) -> Option<(Vec<TreeSummary>, Vec<Option<PendingFilter>>)> {
    if proof.new_tree_blooms.len() != proof.new_tree_summaries.len() {
        return None;
    }

    let new_indices: Vec<Option<PendingFilter>> = proof
        .new_tree_blooms
        .par_iter()
        .map(|cb| {
            decompress_to_indices(cb, m, k, lam)
                .map(|v| Some(PendingFilter::from_sparse(v, m, k, lam)))
        })
        .collect::<Option<Vec<_>>>()?;

    let (final_summaries, merged, _closed) = simulate_bulk_merge_with_blooms(
        old_tree_summaries,
        old_tree_indices,
        &proof.new_tree_summaries,
        &new_indices,
        m, k, lam,
        bucket_leaves,
        old_trust,
    )?;

    // The head commits the running filter over the open bucket, which is the
    // OR of the lists of the final roots below bucket size — the auditor's
    // own, so a server that published any other running filter fails here.
    let running_root = running_root_from_roots(
        final_summaries
            .iter()
            .zip(merged.iter())
            .map(|(ts, b)| (ts.size, b.as_slice(old_tree_indices))),
        m,
        k,
        lam,
        bucket_leaves,
    )?;
    if &forest_root_from_summaries(&final_summaries, &running_root) != new_root {
        return None;
    }
    // This caller keeps its old state, so untouched roots are copied here.
    Some((final_summaries, clone_merged_bits(merged, old_tree_indices)))
}

// ---------------------------------------------------------------------------
// KTServer
// ---------------------------------------------------------------------------

/// The in-RAM Key Transparency engine.
///
/// Holds the FMN forest. Each call to
/// [`add_epoch_bytes`](KTServer::add_epoch_bytes) appends one leaf holding
/// the epoch's `(label, value)` batch and produces the [`EpochBundle`] an
/// auditor verifies it from. Standing alone it also keeps a label locator
/// ([`locate_latest`](KTServer::locate_latest)) for the plain-reference
/// proofs; under a store the store's own index does that job, and
/// [`set_scale_ingest`](KTServer::set_scale_ingest) turns this one off.
pub struct KTServer {
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    /// Leaves per bucket — mirrors `forest.bucket_leaves` and is
    /// what every proof and bundle this server produces is shaped by.
    pub bucket_leaves: u64,
    pub forest: FMNForest,
    pub epoch_bundles: Vec<EpochBundle>,
    /// Each label's newest entry, by raw label bytes.
    latest_positions: HashMap<Vec<u8>, LabelPosition>,
    /// Maps old tree root hash → (new parent hash, index offset).
    /// Populated during bulk_merge_tracked merges so that leaf locations
    /// can be resolved through a chain of relocations.
    tree_relocations: HashMap<[u8; 32], ([u8; 32], usize)>,
    /// Scale-ingest mode: stop retaining what a durable store already
    /// keeps — the per-label index and every epoch bundle. See
    /// [`set_scale_ingest`](Self::set_scale_ingest).
    scale_ingest: bool,
    /// Worker threads used to build each epoch's forest
    /// ([`FMNForest::bulk_add_sync`]). 1 is plain sequential append.
    ///
    /// Defaults to 1 for a bare engine; the store pipeline raises it from
    /// [`StoreConfig::ingest_threads`]. The built
    /// forest is bit-identical either way — this only decides how many
    /// cores build it.
    pub epoch_build_threads: usize,
}

impl KTServer {
    /// `max_entries_per_leaf` = 0 puts each epoch batch in one leaf; any
    /// other value caps a leaf and splits the batch into that many
    /// consecutive slices.
    pub fn new(
        m: u32,
        k: u32,
        lam: u32,
        max_entries_per_leaf: u32,
        bucket_leaves: u64,
    ) -> Self {
        check_bucket_leaves(bucket_leaves, "KTServer::new");
        KTServer {
            m,
            k,
            lam,
            bucket_leaves,
            forest: FMNForest::new(m, k, lam, max_entries_per_leaf, bucket_leaves),
            epoch_bundles: Vec::new(),
            latest_positions: HashMap::new(),
            tree_relocations: HashMap::new(),
            scale_ingest: false,
            epoch_build_threads: 1,
        }
    }

    /// Stop retaining state a durable store already holds: the label
    /// locator and the epoch bundles.
    ///
    /// Both are duplicates when this engine drives a [`StorePipeline`] —
    /// bundles go to `bundles.log` and entries are located through the
    /// store's own identity index — and both scale with the leaf count,
    /// which is what a 2^31 ingest cannot afford. Measured at 2^20: they
    /// are most of the ~500 B/leaf that remained after the forest interior
    /// was detached.
    ///
    /// In exchange this engine can no longer locate its own entries, so it
    /// stops being usable as the differential oracle. Off by default for
    /// exactly that reason.
    pub fn set_scale_ingest(&mut self, on: bool) {
        self.scale_ingest = on;
        if on {
            self.latest_positions = HashMap::new();
            self.latest_positions.shrink_to_fit();
            self.epoch_bundles = Vec::new();
            self.epoch_bundles.shrink_to_fit();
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

    /// Where `label`'s newest entry sits in the current forest:
    /// `(tree_idx, local_leaf_idx, epoch)`, resolved through the relocation
    /// chain. `None` for a label never committed, or under scale ingest.
    pub fn locate_latest(&self, label: &[u8]) -> Option<(usize, usize, u64)> {
        let pos = self.latest_positions.get(label)?;
        let (hash, idx) = self.resolve_location(pos.initial_tree_hash, pos.initial_leaf_index);
        Some((self.tree_idx_for_hash(hash)?, idx, pos.epoch))
    }

    // ------------------------------------------------------------------
    // Epoch management
    // ------------------------------------------------------------------

    /// Add a batch of `(label, value)` pairs as a new epoch. Labels are raw
    /// bytes.
    ///
    /// The batch is deduplicated per label first — last write wins (see
    /// [`dedupe_epoch_entries_bytes`]): an epoch is a map label → value.
    ///
    /// Internally builds a fresh FMN forest for just this epoch's entries, then
    /// bulk-merges it into the existing forest.  The extension proof describes
    /// the new epoch forest's roots and the cross-forest merge events.
    pub fn add_epoch_bytes(&mut self, entries: &[(&[u8], &[u8])]) -> EpochBundle {
        let deduped = dedupe_epoch_entries_bytes(entries);
        let entries: &[(&[u8], &[u8])] = &deduped;
        assert!(!entries.is_empty(), "an epoch commits at least one entry");

        // Advance epoch. One commit is one leaf, so the new leaf's position
        // is the leaf count before it and its epoch is the count after.
        self.forest.current_epoch += 1;
        let epoch = self.forest.current_epoch;
        debug_assert_eq!(
            epoch as usize,
            self.forest.n_leaves + 1,
            "epoch counter and leaf count disagree"
        );

        // Snapshot old forest state
        let old_root = self.forest.forest_root();
        let old_tree_summaries: Vec<TreeSummary> =
            self.forest.roots.iter().map(|r| TreeSummary::of(r)).collect();

        // Build this epoch's leaf.
        let items: Vec<(Vec<u8>, Vec<u8>)> = entries
            .iter()
            .map(|&(label, value)| (label.to_vec(), value.to_vec()))
            .collect();
        let cap = self.forest.max_entries_per_leaf;
        let leaves =
            build_leaves(items, self.m, self.k, self.lam, cap, self.epoch_build_threads);
        assert_eq!(
            leaves.len(),
            1,
            "a batch of {} entries does not fit one leaf at cap {cap}",
            entries.len()
        );

        // The bundle's "new" side IS that leaf: the auditor validates it and
        // carries it in itself, so it never takes a batch-internal node on
        // faith.
        let new_tree_summaries: Vec<TreeSummary> =
            leaves.iter().map(|l| TreeSummary::of(l)).collect();
        // Every leaf has a filter, so this never drops one; the
        // `expect` is the assertion that it cannot.
        let new_tree_blooms: Vec<CompressedBloom> = leaves
            .iter()
            .map(|l| {
                compress_bloom_from_node(l, self.m, self.k, self.lam)
                    .expect("a leaf always has a filter")
            })
            .collect();

        // Carry the leaves into a fresh forest for this epoch. Bit-identical
        // to carrying them one at a time (segment boundaries are power-of-2
        // aligned), but built on as many cores as `epoch_build_threads`
        // allows. Synchronous by necessity: the code below reads
        // `new_epoch_forest.roots` directly, which the async `bulk_add`
        // would not have populated yet.
        let mut new_epoch_forest =
            FMNForest::new(self.m, self.k, self.lam, cap, self.bucket_leaves);
        new_epoch_forest.bulk_add_leaves_sync(leaves, self.epoch_build_threads);

        // Record each entry's initial LEAF in the new epoch forest. Within
        // new_epoch_forest the leaf index maps cleanly to (tree_idx,
        // local_leaf_idx); which entry inside the leaf is resolved by label
        // through the leaf's trie.
        // Skipped under scale ingest: this index costs per label what the
        // store's own index already covers.
        if !self.scale_ingest {
            for (leaf_no, (lo, hi)) in slice_batch(entries.len(), cap).into_iter().enumerate() {
                let (tree_idx, local_leaf_idx) = new_epoch_forest
                    .locate_by_global_index(leaf_no)
                    .expect("leaf index must be valid in new epoch forest");
                let tree_hash = new_epoch_forest.roots[tree_idx].hash;
                for &(label, _) in &entries[lo..hi] {
                    self.latest_positions.insert(
                        label.to_vec(),
                        LabelPosition {
                            epoch,
                            initial_tree_hash: tree_hash,
                            initial_leaf_index: local_leaf_idx,
                        },
                    );
                }
            }
        }

        // Extract and compress bloom filters from old forest roots (before
        // merge) — the stateless-bootstrap proof's payload, and the reason
        // it is oracle-path only: at m=27 a mid-density root filter is
        // ~16 MB, per tree, per epoch. Under scale ingest, neither built
        // nor paid for.
        let old_tree_blooms: Option<Vec<Option<CompressedBloom>>> =
            (!self.scale_ingest).then(|| {
                self.forest
                    .roots
                    .iter()
                    .map(|r| compress_bloom_from_node(r, self.m, self.k, self.lam))
                    .collect()
            });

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

        let digest_only = old_tree_blooms.map(|old_tree_blooms| DigestOnlyExtensionProof {
            old_tree_summaries,
            new_tree_summaries: new_tree_summaries.clone(),
            old_tree_blooms,
            new_tree_blooms: new_tree_blooms.clone(),
        });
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
        // Under scale ingest the caller persists this bundle; keeping a
        // second copy per epoch in RAM is exactly the duplication that
        // does not fit at 2^31.
        if !self.scale_ingest {
            self.epoch_bundles.push(bundle.clone());
        }
        bundle
    }

    /// The stateless-bootstrap snapshot at the CURRENT epoch: every
    /// tree's summary and its compressed root bloom. Regenerated from
    /// live state on demand — one download for a client joining at head
    /// (see [`KTClient::bootstrap_at`]) — never persisted per epoch.
    pub fn forest_snapshot(&self) -> (Vec<TreeSummary>, Vec<Option<CompressedBloom>>) {
        let summaries = self.forest.roots.iter().map(|r| TreeSummary::of(r)).collect();
        let blooms = self
            .forest
            .roots
            .iter()
            .map(|r| compress_bloom_from_node(r, self.m, self.k, self.lam))
            .collect();
        (summaries, blooms)
    }

}

// ---------------------------------------------------------------------------
// KTClient
// ---------------------------------------------------------------------------

/// The auditor: the client's own copy of the forest's tree summaries and
/// in-bucket filter lists, built by accepting the chain of
/// [`EpochBundle`]s, plus the running filter over the open bucket. Every
/// served proof is verified against this state and nothing else.
pub struct KTClient {
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    /// The server's leaf cap, as the client believes it (0 = one leaf per
    /// batch). Every epoch's leaves are checked against it.
    pub max_entries_per_leaf: u32,
    /// Leaves per bucket, as the client believes it — a power of
    /// two. It decides which nodes a proof may carry a filter for, so a
    /// client with the wrong value rejects the server's honest proofs
    /// rather than accepting dishonest ones.
    pub bucket_leaves: u64,
    pub current_root: Option<[u8; 32]>,
    pub current_epoch: u64,
    pub tree_summaries: Vec<TreeSummary>,
    /// Sorted set-bit indices for each tree's bloom filter (parallel to
    /// `tree_summaries`), `None` for a tree above bucket height. Stored as
    /// sparse indices to avoid materializing full 2^m/8 byte arrays.
    ///
    /// The `None`s are the point of the design: once a bucket's root is
    /// verified the auditor keeps no filter for anything above it, so its
    /// retained state stops growing with the log.
    pub tree_blooms: Vec<Option<PendingFilter>>,
    /// Can this client audit merges at all?
    ///
    /// False after [`adopt_head`](Self::adopt_head), which deliberately
    /// takes no blooms. An explicit flag rather than a length comparison:
    /// `None` entries are legitimate (roots above bucket height), so
    /// comparing `tree_blooms.len()` with `tree_summaries.len()` cannot
    /// distinguish "adopted a head" from "holds the in-bucket lists it
    /// should".
    pub can_audit: bool,
    /// The running filter's root as of `current_root` — the value the head
    /// commits, and what an absence script's `TAG_RUN` token is checked
    /// against.
    ///
    /// An auditing client DERIVES this from its own in-bucket lists every
    /// epoch ([`running_root_from_roots`]), so it is not something the
    /// server tells it. A client that only adopted a head is given the
    /// value and cannot check it, which is the same trade `adopt_head`
    /// already makes for the summaries.
    pub running_root: [u8; 32],
    /// The open bucket's filter itself, as bits — the ACCUMULATOR behind
    /// `running_root`.
    ///
    /// `Some` exactly when [`can_audit`](Self::can_audit) is true: a client
    /// that holds the in-bucket lists holds their OR too. Keeping it is what
    /// makes an epoch cost ONE merkleize of `2^m` bits instead of re-ORing
    /// every open-bucket root and merkleizing that — eleven lists and
    /// ~2.7e8 positions at the design point, twice per epoch in the form
    /// this replaces. A leaf ORs into it in `O(k · entries)`; the bits it
    /// adds are the only ones that change.
    ///
    /// Dense, always: it is touched every epoch and merkleized every epoch,
    /// so a packed form would be decoded and re-encoded for no saving. At
    /// m = 30 that is 134 MB resident, and it is the auditor's single
    /// largest allocation.
    pub running: Option<SimpleBloom>,
}

impl KTClient {
    pub fn new(
        m: u32,
        k: u32,
        lam: u32,
        max_entries_per_leaf: u32,
        bucket_leaves: u64,
    ) -> Self {
        check_bucket_leaves(bucket_leaves, "KTClient::new");
        KTClient {
            m,
            k,
            lam,
            max_entries_per_leaf,
            bucket_leaves,
            current_root: None,
            current_epoch: 0,
            tree_summaries: Vec::new(),
            tree_blooms: Vec::new(),
            // A fresh client at genesis holds the (empty) list set that
            // matches its (empty) summaries, so it can audit forward.
            can_audit: true,
            running_root: empty_running_root(m, k, lam),
            // Empty open bucket, empty accumulator — and allocated now
            // rather than on first use, so that `Some` means "can audit"
            // with no third state to reason about.
            running: Some(SimpleBloom::new(m, k, lam)),
        }
    }

    /// A client for QUERY verification only: no filter lists, no running
    /// accumulator, [`can_audit`](Self::can_audit) false.
    ///
    /// Separate from [`new`](Self::new) because the accumulator is
    /// `2^m / 8` bytes — 134 MB at the design point — and this is the form
    /// [`ClientState::to_kt_client`](crate::client::ClientState::to_kt_client)
    /// builds per REQUEST. Allocating and dropping the open bucket's bit
    /// array to verify one lookup is pure waste; a lookup checks proofs
    /// against `tree_summaries` and `running_root`, never against bits.
    pub fn new_query_only(
        m: u32,
        k: u32,
        lam: u32,
        max_entries_per_leaf: u32,
        bucket_leaves: u64,
    ) -> Self {
        check_bucket_leaves(bucket_leaves, "KTClient::new_query_only");
        KTClient {
            m,
            k,
            lam,
            max_entries_per_leaf,
            bucket_leaves,
            current_root: None,
            current_epoch: 0,
            tree_summaries: Vec::new(),
            tree_blooms: Vec::new(),
            can_audit: false,
            running_root: empty_running_root(m, k, lam),
            running: None,
        }
    }

    /// Is this epoch exactly one leaf holding a batch that fits the cap?
    ///
    /// One commit is one leaf — that is what makes a leaf's position its
    /// epoch. A cap bounds the batch: `cap == 0` is unbounded. Without this
    /// a server could slice a batch however it liked — including one leaf
    /// per entry — and every other check would still pass.
    fn canonical_slicing(&self, leaves: &[TreeSummary]) -> bool {
        let [leaf] = leaves else {
            return false;
        };
        leaf.n_entries >= 1
            && (self.max_entries_per_leaf == 0
                || leaf.n_entries <= self.max_entries_per_leaf as u64)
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
    /// Verifies the [`BloomAwareExtensionProof`] before updating state.
    pub fn update_from_epoch(&mut self, bundle: &EpochBundle) -> bool {
        self.accept_epoch(bundle)
    }

    /// Rebuild the running accumulator from the retained in-bucket lists —
    /// the definition, applied to state this client already audited.
    ///
    /// Two callers, both cold: loading state from disk, and the failure
    /// path of [`accept_epoch`](Self::accept_epoch) after the rejected
    /// epoch's leaf was already ORed in. Costs one pass over the open
    /// bucket (`O(b · 2^m)` at worst); a client on the failure path is
    /// about to stop, and one on the load path does this once per sync.
    ///
    /// `false` — and a client that can no longer audit — if a tree inside
    /// the open bucket has no list, which is not a state this client can
    /// derive a head from.
    fn rebuild_running(&mut self) -> bool {
        let mut acc = SimpleBloom::new(self.m, self.k, self.lam);
        for (ts, list) in self.tree_summaries.iter().zip(self.tree_blooms.iter()) {
            if (ts.size as u64) >= self.bucket_leaves {
                continue;
            }
            let Some(list) = list else {
                self.running = None;
                self.can_audit = false;
                return false;
            };
            list.or_into(&mut acc);
        }
        self.running = Some(acc);
        true
    }

    /// Accept one epoch — the body of
    /// [`update_from_epoch`](Self::update_from_epoch).
    ///
    /// The order is what makes one merkleize per epoch enough:
    ///
    /// 1. the cheap structural checks, including that this extends the
    ///    stored head;
    /// 2. decode the leaf's positions, ONCE;
    /// 3. simulate the merge, which validates the leaf (count bound, its
    ///    own digest, its filter's root) and replays the carries;
    /// 4. only then OR the leaf into the accumulator — a valid leaf's bits
    ///    are the only ones that may enter it;
    /// 5. merkleize the accumulator for the head's running root (or, when
    ///    this epoch closed the bucket, take the empty one, which is what
    ///    the server commits there);
    /// 6. hold the server's `new_root` to the summaries AND that running
    ///    root together;
    /// 7. on a close, hold the accumulated bits to the closing bucket
    ///    node's own filter root, then reset.
    ///
    /// Step 4 dirties state before step 6 can reject the epoch, so a
    /// rejection after it rebuilds the accumulator from the retained lists
    /// (which have not moved — step 8 is the only thing that touches them).
    fn accept_epoch(&mut self, bundle: &EpochBundle) -> bool {
        // Epochs advance by exactly one along the audited chain.
        if bundle.epoch != self.current_epoch + 1 {
            return false;
        }
        // The old forest state is the CLIENT'S OWN — summaries and bloom
        // indices it audited into existence — anchoring in its strongest
        // form: there are no server-supplied old fields
        // left to cross-check. The bundle carries only the new epoch's
        // root summaries and root blooms; the merged trees' filters are
        // recomputed locally by simulating the deterministic carry-merge.
        // (A fresh client at genesis starts from the empty forest; a
        // client joining mid-chain arrives via `bootstrap_at`.)
        //
        // Hence `OldBloomTrust::ClientAudited` below: the old-side
        // re-merkleize is SKIPPED here. It would be checking the client's
        // own last output against the client's own summaries — vacuous in
        // memory, and over a long catch-up walk the dominant cost (one
        // full re-merkleize of every retained root bloom, per epoch).
        // Where those blooms come off DISK, the boundary is checked once
        // per sync in `ClientState::to_auditor` instead. The new side is
        // still checked on every epoch, and any corruption of the client's
        // own state still fails closed at the `new_root` comparison below.
        // The empty forest's head folds in the running filter: an empty open
        // bucket commits `empty_running_root`, not a zero digest.
        match self.current_root {
            None => {
                let empty_root = genesis_root(self.m, self.k, self.lam);
                if bundle.old_root != empty_root || !self.tree_summaries.is_empty() {
                    return false;
                }
            }
            Some(ref stored) => {
                if &bundle.old_root != stored {
                    return false;
                }
            }
        }
        // The new side is this epoch's LEAF: a well-formed leaf
        // (`is_valid_leaf` also recomputes its digest) holding one batch
        // that fits the cap. Exactly one, so that the leaf's position is
        // its epoch.
        let new_leaves = &bundle.bloom_aware_proof.new_tree_summaries;
        if !new_leaves.iter().all(|ts| ts.is_valid_leaf()) {
            return false;
        }
        if !self.canonical_slicing(new_leaves) {
            return false;
        }
        // A client that adopted a head via `adopt_head` holds summaries with
        // no blooms. Simulating a merge from that state would silently drop
        // the old side and derive a wrong forest, which would surface as a
        // root mismatch — i.e. as an accusation of server fraud. Refuse the
        // operation instead: this client cannot audit merges, and saying so
        // is not the same as catching a liar.
        if !self.can_audit || self.tree_blooms.len() != self.tree_summaries.len() {
            return false;
        }
        // The accumulator is `Some` exactly when `can_audit` is; a client
        // without it cannot derive the head at all.
        if self.running.is_none() {
            return false;
        }
        let proof = &bundle.bloom_aware_proof;
        if proof.new_tree_blooms.len() != new_leaves.len() {
            return false;
        }

        // 2. The leaf's positions, decoded once, here rather than inside the
        //    merge verifier, so the accumulator's OR in step 4 reuses them.
        let Some(new_indices) = proof
            .new_tree_blooms
            .par_iter()
            .map(|cb| {
                decompress_to_indices(cb, self.m, self.k, self.lam)
                    .map(|v| Some(PendingFilter::from_sparse(v, self.m, self.k, self.lam)))
            })
            .collect::<Option<Vec<Option<PendingFilter>>>>()
        else {
            return false;
        };

        // 3. The merge. This is where the leaf is VALIDATED — its count
        //    bound, its own digest, its filter's root — and where the
        //    carries rebuild every in-bucket ancestor's filter.
        let merge = simulate_bulk_merge_with_blooms(
            &self.tree_summaries,
            &self.tree_blooms,
            new_leaves,
            &new_indices,
            self.m,
            self.k,
            self.lam,
            self.bucket_leaves,
            OldBloomTrust::ClientAudited,
        );
        let Some((summaries, merged, closed)) = merge else {
            return false;
        };

        // 4. The leaf is valid, so its bits may enter the accumulator. A
        //    bucket of one leaf has no open bucket to accumulate into — the
        //    same guard the server's commit path applies.
        let leaf_in_bucket = new_leaves.iter().all(|ts| (ts.size as u64) < self.bucket_leaves);
        if leaf_in_bucket {
            let running = self.running.as_mut().expect("checked above");
            for list in new_indices.iter().flatten() {
                list.or_into(running);
            }
        }

        // 5. The head's running root. The open bucket is empty exactly when
        //    the new head sits on a bucket boundary, and then the server
        //    commits the empty root — `FMNForest::running_close_bucket`'s
        //    rule, in the auditor's terms.
        let head: u64 = summaries.iter().map(|ts| ts.size as u64).sum();
        let open_empty = head % self.bucket_leaves == 0;
        let running_root = if open_empty {
            empty_running_root(self.m, self.k, self.lam)
        } else {
            self.running.as_ref().expect("checked above").merkleize()
        };

        // 6. The server's head, held to the summaries and that running root
        //    together. Everything the auditor derived is on the line here.
        if forest_root_from_summaries(&summaries, &running_root) != bundle.new_root {
            // Step 4 already folded this epoch's leaf in. The retained
            // lists have not moved, so they still describe the open bucket
            // as it was.
            self.rebuild_running();
            return false;
        }

        // 7. On a close, the accumulated bits meet the bucket they filled.
        //    The head committed the EMPTY running root above, so without
        //    this the accumulator would never be held to anything: it is
        //    the one place a drift between "ORed leaf by leaf" and "ORed up
        //    the carries" would show.
        if open_empty && self.bucket_leaves > 1 {
            let Some(closed_root) = closed else {
                // A head on a bucket boundary is reached by a cascade that
                // passed through bucket height. Fail closed rather than
                // skip the check.
                self.rebuild_running();
                return false;
            };
            if self.running.as_ref().expect("checked above").merkleize() != closed_root {
                self.rebuild_running();
                return false;
            }
        }

        // 8. Commit. Only now does the old state move: untouched roots are
        //    handed over, not copied.
        //
        //    Which lists this epoch BUILT has to be read off `merged` before
        //    it is consumed: those are the ones to pack, and the old ones
        //    are already packed (or sealed) and must not be touched at all.
        let built: Vec<bool> =
            merged.iter().map(|b| matches!(b, MergedBits::Built(_))).collect();
        let old = std::mem::take(&mut self.tree_blooms);
        self.tree_blooms = take_merged_bits(merged, old);
        for (i, list) in self.tree_blooms.iter_mut().enumerate() {
            if summaries[i].size as u64 == self.bucket_leaves {
                // A closed bucket's root: nothing reads its bits again, so
                // keep only what its digest committed.
                *list = Some(PendingFilter::Sealed(
                    summaries[i].bloom_root.expect("a root at bucket height has a filter"),
                ));
            } else if built[i] {
                if let Some(l) = list.take() {
                    *list = Some(l.pack(self.m));
                }
            }
        }
        if open_empty {
            // Each bucket starts empty. Zeroed in place rather than
            // reallocated: at the design point this is 134 MB either way.
            self.running.as_mut().expect("checked above").bits.fill(0);
        }
        self.running_root = running_root;
        self.current_root = Some(bundle.new_root);
        self.current_epoch = bundle.epoch;
        self.tree_summaries = summaries;
        true
    }

    /// Adopt a verified forest snapshot — the stateless-bootstrap path. A
    /// new client joining at epoch `epoch` trusts `root` (from wherever it
    /// gets its digests) and receives one snapshot: the forest's tree
    /// summaries and their root blooms. Verification recomputes each
    /// bloom's merkle root against its summary and the forest root against
    /// `root`; from then on the client audits forward statefully.
    /// Adopt a claimed head for QUERY verification only — trust on first
    /// use, without walking the epoch chain.
    ///
    /// The only thing checked is that `summaries` hash to `root`; where
    /// `root` came from is taken on faith. That is the whole trade: every
    /// lookup, monitor, and latest proof is still verified against these
    /// summaries, so a server whose answers disagree with its own claimed
    /// head is caught exactly as under a full audit — but a head that no legitimate
    /// epoch chain could have produced is not.
    ///
    /// Unlike [`bootstrap_at`](Self::bootstrap_at) this takes no blooms and
    /// clears any it held, because it deliberately does not pay for them
    /// (a single root filter's index list is hundreds of MB at the design
    /// point). The resulting client therefore CANNOT audit merges:
    /// [`update_from_epoch`](Self::update_from_epoch) refuses rather than
    /// mis-simulating. To audit forward, sync from genesis or `bootstrap_at`
    /// with blooms.
    /// Takes `running_root` from the claimed head as well, because without
    /// blooms it cannot derive the open bucket's filter — the same faith it
    /// already places in the summaries. Checking that the two together hash
    /// to `root` is what stops the two halves being mixed and matched.
    pub fn adopt_head(
        &mut self,
        epoch: u64,
        root: &[u8; 32],
        summaries: Vec<TreeSummary>,
        running_root: &[u8; 32],
    ) -> bool {
        if &forest_root_from_summaries(&summaries, running_root) != root {
            return false;
        }
        self.current_epoch = epoch;
        self.current_root = Some(*root);
        self.tree_summaries = summaries;
        self.tree_blooms.clear();
        self.can_audit = false;
        // No lists means no accumulator either: there is nothing to build it
        // from, and holding an empty one would claim an empty open bucket.
        self.running = None;
        self.running_root = *running_root;
        true
    }

    pub fn bootstrap_at(
        &mut self,
        epoch: u64,
        root: &[u8; 32],
        summaries: Vec<TreeSummary>,
        blooms: &[Option<CompressedBloom>],
    ) -> bool {
        if blooms.len() != summaries.len() {
            return false;
        }
        // Each summary must be in the shape its size gives it, and carry a
        // bloom exactly when it has a filter.
        if !summaries.iter().all(|ts| ts.shape_is_consistent(self.bucket_leaves)) {
            return false;
        }
        if summaries.iter().zip(blooms).any(|(ts, cb)| ts.bloom_root.is_some() != cb.is_some()) {
            return false;
        }
        let indices: Option<Vec<Option<PendingFilter>>> = blooms
            .par_iter()
            .map(|cb| match cb {
                None => Some(None),
                Some(cb) => decompress_to_indices(cb, self.m, self.k, self.lam)
                    .map(|v| Some(PendingFilter::from_sparse(v, self.m, self.k, self.lam))),
            })
            .collect();
        let Some(mut indices) = indices else {
            return false;
        };
        for (ts, idx) in summaries.iter().zip(&indices) {
            match (&ts.bloom_root, idx) {
                (None, None) => {}
                (Some(root), Some(idx)) => {
                    if idx.merkleize(self.m, self.k, self.lam) != *root {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        // Unlike `adopt_head`, this client holds the open bucket's lists, so
        // it DERIVES the running filter rather than being told it — and the
        // head check below is then a check on the snapshot's filters too. It
        // comes after decompression for that reason.
        //
        // Built as the ACCUMULATOR the client will carry forward, not just
        // as a root: the same OR, kept instead of discarded, so every later
        // epoch costs one merkleize rather than one full re-OR.
        let mut acc = SimpleBloom::new(self.m, self.k, self.lam);
        for (ts, bits) in summaries.iter().zip(indices.iter()) {
            if (ts.size as u64) >= self.bucket_leaves {
                continue;
            }
            let Some(bits) = bits else {
                return false;
            };
            bits.or_into(&mut acc);
        }
        let running_root = acc.merkleize();
        if &forest_root_from_summaries(&summaries, &running_root) != root {
            return false;
        }
        // Every retained list is now checked, so it can go to rest in the
        // form the auditor keeps it in: packed, or — for a closed bucket's
        // root, whose bits nothing reads again — sealed.
        for (ts, idx) in summaries.iter().zip(indices.iter_mut()) {
            if ts.size as u64 == self.bucket_leaves {
                *idx = Some(PendingFilter::Sealed(
                    ts.bloom_root.expect("a root at bucket height has a filter"),
                ));
            } else if let Some(l) = idx.take() {
                *idx = Some(l.pack(self.m));
            }
        }
        self.current_epoch = epoch;
        self.current_root = Some(*root);
        self.tree_summaries = summaries;
        self.tree_blooms = indices;
        self.can_audit = true;
        self.running_root = running_root;
        self.running = Some(acc);
        true
    }

    // ------------------------------------------------------------------
    // Bucketed lookups and monitors (one VRF label per identity and bucket)
    // ------------------------------------------------------------------

    /// Verify a [`BucketedLookupProof`] for identity `id` against the
    /// client's OWN audited state: every label is recomputed from its VRF
    /// proof under `vrf_pk`, so the answer is bound to the identity asked
    /// about. Returns the newest entry's `(value, leaf position)`.
    pub fn verify_bucketed_lookup_bytes(
        &self,
        id: &[u8],
        proof: &BucketedLookupProof,
        vrf_pk: &vrf::PublicKey,
        bucket_leaves: u64,
    ) -> Option<(Vec<u8>, u64)> {
        // The caller's pinned grid and the client's own audited one must be
        // the same number. If they differ, the proof was shaped for one and
        // would be checked against the other — refuse rather than pick.
        if bucket_leaves != self.bucket_leaves {
            return None;
        }
        let id: [u8; 16] = id.try_into().ok()?;
        let roots: Vec<[u8; 32]> = self.tree_summaries.iter().map(|ts| ts.tree_hash).collect();
        let head: u64 = self.tree_summaries.iter().map(|ts| ts.size as u64).sum();
        crate::bucketed::verify_bucketed_lookup(
            proof,
            &id,
            vrf_pk,
            bucket_leaves,
            &roots,
            head,
            Some(&self.running_root),
            self.m,
            self.k,
            self.lam,
        )
    }

    /// Verify a [`BucketedAbsenceProof`] answering "no entry for `id` at
    /// any leaf position `≥ since`" against the client's OWN audited state
    /// (whose leaf count is the head the statement is about).
    pub fn verify_bucketed_monitor_bytes(
        &self,
        id: &[u8],
        since: u64,
        proof: &BucketedAbsenceProof,
        vrf_pk: &vrf::PublicKey,
        bucket_leaves: u64,
    ) -> bool {
        if bucket_leaves != self.bucket_leaves {
            return false;
        }
        let Ok(id): Result<[u8; 16], _> = id.try_into() else {
            return false;
        };
        let roots: Vec<[u8; 32]> = self.tree_summaries.iter().map(|ts| ts.tree_hash).collect();
        let head: u64 = self.tree_summaries.iter().map(|ts| ts.size as u64).sum();
        crate::bucketed::verify_bucketed_monitor(
            proof,
            &id,
            vrf_pk,
            bucket_leaves,
            since,
            &roots,
            head,
            Some(&self.running_root),
            self.m,
            self.k,
            self.lam,
        )
    }

}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ef::elias_fano_contains;

    const M: u32 = 20;
    const K: u32 = 3;
    const LAM: u32 = 256;
    /// Leaves per bucket: 4, so the forests here cross bucket
    /// height and the auditor paths under test see both node forms.
    const L: u64 = 4;

    // -----------------------------------------------------------------------
    // KTServer — basic epoch / lookup
    // -----------------------------------------------------------------------

    #[test]
    fn test_add_epoch_and_locate() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        let bundle = server.add_epoch_bytes(&[(b"555-0100".as_slice(), b"pk_alice".as_slice())]);
        assert_eq!(bundle.epoch, 1);
        assert_ne!(bundle.old_root, bundle.new_root);

        let (tree, local, epoch) = server.locate_latest(b"555-0100").expect("located");
        assert_eq!((tree, local, epoch), (0, 0, 1));
    }

    #[test]
    fn test_locate_nonexistent_returns_none() {
        let server = KTServer::new(M, K, LAM, 0, L);
        assert!(server.locate_latest(b"unknown").is_none());
    }

    #[test]
    fn test_multiple_epochs_latest_wins() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        server.add_epoch_bytes(&[(b"555-0100".as_slice(), b"pk_v1".as_slice())]);
        server.add_epoch_bytes(&[(b"555-0100".as_slice(), b"pk_v2".as_slice())]);
        let (tree, local, epoch) = server.locate_latest(b"555-0100").unwrap();
        assert_eq!(epoch, 2);
        // Two single-leaf trees merged into one; the newest leaf is its
        // right child, and the locator follows it through the merge.
        assert_eq!((tree, local), (0, 1));
        let proof = server
            .forest
            .prove_membership_by_index(tree, local, b"555-0100")
            .expect("the located leaf holds the label");
        assert_eq!(proof.value, b"pk_v2");
    }

    // -----------------------------------------------------------------------
    // Byte-label ingest
    // -----------------------------------------------------------------------

    #[test]
    fn test_dedupe_epoch_entries_bytes_last_write_wins() {
        let label_a: &[u8] = &[0xff, 0xfe, 0x01];
        let label_b: &[u8] = b"555-0100";
        let v1: &[u8] = b"pk_1";
        let v2: &[u8] = b"pk_2";
        let v3: &[u8] = b"pk_3";
        let entries: Vec<(&[u8], &[u8])> = vec![(label_a, v1), (label_b, v2), (label_a, v3)];
        // Only the final write per label survives, ordered by final occurrence.
        assert_eq!(
            dedupe_epoch_entries_bytes(&entries),
            vec![(label_b, v2), (label_a, v3)]
        );
    }

    #[test]
    fn test_add_epoch_bytes_non_utf8_label() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        // Not valid UTF-8; label length is not enforced at this layer.
        let raw: &[u8] = &[
            0xff, 0xfe, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
            0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
        ];
        let b1 = server.add_epoch_bytes(&[
            (raw, b"pk_raw_v1".as_slice()),
            (b"555-0100".as_slice(), b"pk_alice".as_slice()),
        ]);
        assert_eq!(b1.epoch, 1);
        assert_ne!(b1.old_root, b1.new_root);

        // Both labels are located, whatever their bytes.
        assert_eq!(server.locate_latest(b"555-0100").map(|(_, _, e)| e), Some(1));
        assert_eq!(server.locate_latest(raw).map(|(_, _, e)| e), Some(1));

        // Updating the non-UTF-8 label advances the forest digest.
        let root_before = server.forest.forest_root();
        let b2 = server.add_epoch_bytes(&[(raw, b"pk_raw_v2".as_slice())]);
        assert_eq!(b2.epoch, 2);
        assert_eq!(b2.old_root, root_before);
        let root_after = server.forest.forest_root();
        assert_ne!(root_after, root_before);
        assert_eq!(b2.new_root, root_after);
    }

    // -----------------------------------------------------------------------
    // KTClient — update_from_epoch
    // -----------------------------------------------------------------------

    #[test]
    fn test_client_update_advances_state() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        let b1 = server.add_epoch_bytes(&[(b"555-0100".as_slice(), b"pk_alice".as_slice())]);
        let b2 = server.add_epoch_bytes(&[(b"555-0101".as_slice(), b"pk_bob".as_slice())]);

        let mut client = KTClient::new(M, K, LAM, 0, L);
        assert!(client.update_from_epoch(&b1));
        assert_eq!(client.current_epoch, 1);
        assert_eq!(client.current_root, Some(b1.new_root));
        assert!(client.update_from_epoch(&b2));
        assert_eq!(client.current_epoch, 2);
        assert_eq!(client.current_root, Some(b2.new_root));
    }

    #[test]
    fn test_client_rejects_wrong_old_root() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        let bundle = server.add_epoch_bytes(&[(b"555-0100".as_slice(), b"pk_alice".as_slice())]);

        let mut client = KTClient::new(M, K, LAM, 0, L);
        // Pretend the client already has a different root
        client.current_root = Some([0xAB; 32]);
        assert!(!client.update_from_epoch(&bundle));
    }

    // -----------------------------------------------------------------------
    // DigestOnlyExtensionProof verification
    // -----------------------------------------------------------------------

    #[test]
    fn test_digest_only_proof_valid() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        let old_root_before = server.forest.forest_root();
        let bundle = server.add_epoch_bytes(&[(b"555-0100".as_slice(), b"pk_alice".as_slice())]);
        assert_eq!(bundle.old_root, old_root_before);
        assert!(verify_digest_only_proof(&bundle.old_root, &bundle.new_root, bundle.digest_only_proof.as_ref().unwrap(), M, K, LAM, L).is_some());
    }

    #[test]
    fn test_digest_only_proof_wrong_new_root_fails() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        let bundle = server.add_epoch_bytes(&[(b"555-0100".as_slice(), b"pk_alice".as_slice())]);
        let wrong_root = [0u8; 32];
        assert!(verify_digest_only_proof(&bundle.old_root, &wrong_root, bundle.digest_only_proof.as_ref().unwrap(), M, K, LAM, L).is_none());
    }

    #[test]
    fn test_digest_only_proof_multi_epoch() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        let b1 = server.add_epoch_bytes(&[
            (b"555-0100".as_slice(), b"pk_alice".as_slice()),
            (b"555-0101".as_slice(), b"pk_bob".as_slice()),
        ]);
        let b2 = server.add_epoch_bytes(&[
            (b"555-0102".as_slice(), b"pk_carol".as_slice()),
            (b"555-0103".as_slice(), b"pk_dave".as_slice()),
        ]);
        assert!(verify_digest_only_proof(&b1.old_root, &b1.new_root, b1.digest_only_proof.as_ref().unwrap(), M, K, LAM, L).is_some());
        assert!(verify_digest_only_proof(&b2.old_root, &b2.new_root, b2.digest_only_proof.as_ref().unwrap(), M, K, LAM, L).is_some());
    }

    // -----------------------------------------------------------------------
    // BloomAwareExtensionProof verification
    // -----------------------------------------------------------------------

    #[test]
    fn test_bloom_aware_proof_valid() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        let b1 = server.add_epoch_bytes(&[(b"555-0200".as_slice(), b"pk_bob".as_slice())]);
        let b2 = server.add_epoch_bytes(&[(b"555-0201".as_slice(), b"pk_carol".as_slice())]);

        let mut client = KTClient::new(M, K, LAM, 0, L);
        assert!(client.update_from_epoch(&b1));
        // After b1, client has tree_summaries for the b1 forest
        assert!(client.update_from_epoch(&b2));
    }

    // -----------------------------------------------------------------------
    // forest_root_from_summaries
    // -----------------------------------------------------------------------

    #[test]
    fn pending_filter_representations_agree() {
        // Around the crossover in both directions: the auditor compares a
        // root it built one way against a summary a server built the other,
        // so the two arms must merkleize identically at every size. m = 14
        // puts the threshold (2^m / 32) at 512 set bits.
        let (m, k, lam) = (14u32, 2u32, 256u32);
        let threshold = (1usize << m) / 32;
        for n in [0usize, 1, 7, threshold - 1, threshold, threshold + 1, 4 * threshold] {
            let idx: Vec<u32> = (0..n).map(|i| (i * 7 % (1usize << m)) as u32).collect();
            let mut idx = idx;
            idx.sort_unstable();
            idx.dedup();
            let sparse = PendingFilter::Sparse(idx.clone());
            let mut bloom = SimpleBloom::new(m, k, lam);
            bloom.set_positions(&idx);
            let dense = PendingFilter::Dense(bloom);
            assert_eq!(
                sparse.merkleize(m, k, lam),
                dense.merkleize(m, k, lam),
                "representations disagree at {} set bits",
                idx.len()
            );
            assert_eq!(sparse.n_set(), dense.n_set());
            assert_eq!(sparse.to_sparse(), dense.to_sparse());
            // And the constructor picks the smaller one.
            let chosen = PendingFilter::from_sparse(idx.clone(), m, k, lam);
            assert_eq!(chosen.merkleize(m, k, lam), sparse.merkleize(m, k, lam));
            assert_eq!(
                matches!(chosen, PendingFilter::Dense(_)),
                idx.len() * 4 > (1usize << m) / 8,
                "wrong representation chosen at {} set bits",
                idx.len()
            );
        }
        // A union crossing the threshold must come back dense, and equal the
        // same set built either way.
        let a: Vec<u32> = (0..threshold as u32).map(|i| i * 2).collect();
        let b: Vec<u32> = (0..threshold as u32).map(|i| i * 2 + 1).collect();
        let joined = PendingFilter::from_sparse(a.clone(), m, k, lam)
            .or(&PendingFilter::from_sparse(b.clone(), m, k, lam), m, k, lam);
        let mut all = a;
        all.extend_from_slice(&b);
        all.sort_unstable();
        assert_eq!(joined.to_sparse(), all);
        assert_eq!(
            joined.merkleize(m, k, lam),
            PendingFilter::Sparse(all).merkleize(m, k, lam)
        );
    }

    /// The packed arm is the same filter as the live ones, at every density
    /// where a different encoding wins — EF while the set is sparse,
    /// inverted EF and raw as it fills. The auditor merkleizes and ORs
    /// packed lists directly, so an encoding that read back as a different
    /// set would diverge it from the server silently.
    #[test]
    fn packed_representations_agree_across_the_encodings() {
        let (m, k, lam) = (14u32, 2u32, 256u32);
        let universe = 1usize << m;
        let mut seen: Vec<CompressionAlgo> = Vec::new();
        // Densities from one bit to all but one: `pick_compression_algo`
        // walks EF → raw → inverted EF across this range.
        for num in [0usize, 1, 7, 100, 512, 513, 2048, 4096, 8192, 12288, 16000, universe - 1] {
            let idx: Vec<u32> = (0..num as u32).map(|i| (i as u64 * 7919 % universe as u64) as u32)
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            let sparse = PendingFilter::Sparse(idx.clone());
            let mut bloom = SimpleBloom::new(m, k, lam);
            bloom.set_positions(&idx);
            let dense = PendingFilter::Dense(bloom);

            let packed_from_sparse = sparse.clone().pack(m);
            let packed_from_dense = dense.clone().pack(m);
            if let PendingFilter::Packed(cb) = &packed_from_sparse {
                if !seen.contains(&cb.algo) {
                    seen.push(cb.algo);
                }
            }
            // Packing a bit array and packing an index list must produce the
            // SAME bytes: the state file's tamper checks compare them.
            assert_eq!(
                packed_from_sparse, packed_from_dense,
                "packing differs by source at {} set bits",
                idx.len()
            );
            for (name, f) in [
                ("packed", &packed_from_sparse),
                ("dense", &dense),
            ] {
                assert_eq!(
                    f.merkleize(m, k, lam),
                    sparse.merkleize(m, k, lam),
                    "{name} disagrees at {} set bits",
                    idx.len()
                );
                assert_eq!(f.n_set(), idx.len(), "{name} n_set at {} bits", idx.len());
                assert_eq!(f.to_sparse(), idx, "{name} to_sparse at {} bits", idx.len());
                let mut acc = SimpleBloom::new(m, k, lam);
                f.or_into(&mut acc);
                assert_eq!(acc.to_sparse(), idx, "{name} or_into at {} bits", idx.len());
            }

            // An OR with a packed side is the same set as the sparse OR,
            // whichever arms it is spelled with.
            let other: Vec<u32> = (0..64u32).map(|i| i * 251).collect();
            let other_pf = PendingFilter::from_sparse(other.clone(), m, k, lam);
            let mut expect: Vec<u32> = idx.iter().copied().chain(other.iter().copied()).collect();
            expect.sort_unstable();
            expect.dedup();
            for left in [&packed_from_sparse, &sparse, &dense] {
                for right in [&other_pf, &other_pf.clone().pack(m)] {
                    assert_eq!(
                        left.or(right, m, k, lam).to_sparse(),
                        expect,
                        "or disagrees at {} set bits",
                        idx.len()
                    );
                }
            }
        }
        // The point of the sweep: it really did exercise more than one
        // encoding.
        assert!(
            seen.contains(&CompressionAlgo::EliasFano)
                && seen.contains(&CompressionAlgo::Raw)
                && seen.contains(&CompressionAlgo::InvertedEliasFano),
            "the density sweep did not reach every encoding: {seen:?}"
        );
    }

    /// A sealed root answers with the filter root it was sealed on, costs no
    /// heap, and panics rather than pretend to have bits.
    #[test]
    #[should_panic(expected = "sealed bucket root")]
    fn reading_a_sealed_filter_panics() {
        let sealed = PendingFilter::Sealed([7u8; 32]);
        assert_eq!(sealed.merkleize(20, 2, 256), [7u8; 32]);
        assert_eq!(sealed.heap_bytes(), 0);
        let _ = sealed.n_set();
    }

    /// `Sealed` is the state file's marker and nothing else's: a bundle or
    /// snapshot bloom carrying algo 9 decodes to nothing, so the leaf it
    /// describes fails its filter-root check.
    #[test]
    fn a_sealed_marker_is_refused_off_the_wire() {
        let cb = CompressedBloom { algo: CompressionAlgo::Sealed, data: Vec::new() };
        assert!(decompress_to_indices(&cb, M, K, LAM).is_none());

        let mut server = KTServer::new(M, K, LAM, 0, L);
        let b1 = server.add_epoch_bytes(&[(b"a".as_slice(), b"1".as_slice())]);
        let mut forged = b1.clone();
        forged.bloom_aware_proof.new_tree_blooms[0] = cb;
        let mut client = KTClient::new(M, K, LAM, 0, L);
        assert!(!client.update_from_epoch(&forged), "a sealed leaf bloom was accepted");
        assert!(client.update_from_epoch(&b1));
    }

    #[test]
    fn test_forest_root_from_summaries_matches_server() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        server.add_epoch_bytes(&[
            (b"a".as_slice(), b"1".as_slice()),
            (b"b".as_slice(), b"2".as_slice()),
            (b"c".as_slice(), b"3".as_slice()),
        ]);
        let summaries: Vec<TreeSummary> = server
            .forest
            .roots
            .iter()
            .map(|r| TreeSummary::of(r))
            .collect();
        let running = server.forest.running_root();
        assert_eq!(
            forest_root_from_summaries(&summaries, &running),
            server.forest.forest_root()
        );
    }

    // -----------------------------------------------------------------------
    // Security: bloom merge verification
    // -----------------------------------------------------------------------

    #[test]
    fn test_cascading_merge_bloom_verification() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        // 4 entries → two levels of merges (1+1=2, 2+2=4)
        let b1 = server.add_epoch_bytes(&[
            (b"a".as_slice(), b"1".as_slice()),
            (b"b".as_slice(), b"2".as_slice()),
            (b"c".as_slice(), b"3".as_slice()),
            (b"d".as_slice(), b"4".as_slice()),
        ]);
        assert!(verify_digest_only_proof(
            &b1.old_root, &b1.new_root, b1.digest_only_proof.as_ref().unwrap(),
            M, K, LAM, L,
        ).is_some());

        // Add more entries that will merge with the size-4 tree
        let b2 = server.add_epoch_bytes(&[
            (b"e".as_slice(), b"5".as_slice()),
            (b"f".as_slice(), b"6".as_slice()),
            (b"g".as_slice(), b"7".as_slice()),
            (b"h".as_slice(), b"8".as_slice()),
        ]);
        assert!(verify_digest_only_proof(
            &b2.old_root, &b2.new_root, b2.digest_only_proof.as_ref().unwrap(),
            M, K, LAM, L,
        ).is_some());
    }

    #[test]
    fn test_client_bloom_state_persistence() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        let b1 = server.add_epoch_bytes(&[(b"555-0100".as_slice(), b"pk_alice".as_slice())]);
        let b2 = server.add_epoch_bytes(&[(b"555-0101".as_slice(), b"pk_bob".as_slice())]);

        let mut client = KTClient::new(M, K, LAM, 0, L);
        assert!(client.update_from_epoch(&b1));
        assert_eq!(client.tree_blooms.len(), client.tree_summaries.len());

        // Every retained list must merkleize to its summary's root — and a
        // root ABOVE bucket height must have no list at all, which is the
        // shape the auditor's state now takes.
        let check = |client: &KTClient| {
            for (ts, idx) in client.tree_summaries.iter().zip(client.tree_blooms.iter()) {
                match (&ts.bloom_root, idx) {
                    (Some(root), Some(idx)) => assert_eq!(
                        idx.merkleize(M, K, LAM),
                        *root
                    ),
                    (None, None) => {}
                    _ => panic!("filter list and bloom_root disagree at size {}", ts.size),
                }
            }
        };
        check(&client);

        // Epoch 2 carries into epoch 1's leaf.
        assert!(client.update_from_epoch(&b2));
        assert_eq!(client.tree_blooms.len(), client.tree_summaries.len());
        check(&client);
    }

    #[test]
    fn test_first_epoch_bloom_verification() {
        let mut server = KTServer::new(M, K, LAM, 0, L);
        let b1 = server.add_epoch_bytes(&[(b"a".as_slice(), b"1".as_slice())]);
        // Empty old forest → no old blooms
        assert!(b1.digest_only_proof.as_ref().unwrap().old_tree_blooms.is_empty());

        let mut client = KTClient::new(M, K, LAM, 0, L);
        assert!(client.update_from_epoch(&b1));
        assert_eq!(client.tree_blooms.len(), 1);
        // One leaf: at or below bucket height, so it has a list.
        let idx = client.tree_blooms[0].as_ref().expect("a leaf has a filter list");
        assert_eq!(
            Some(idx.merkleize(M, K, LAM)),
            client.tree_summaries[0].bloom_root
        );
    }

    /// A `2^32`-bit filter compresses: its positions fill the `u32` exactly,
    /// its universe is a `u64` the codec never writes, and the blob is the
    /// same format every smaller `m` produces. Before the universe was
    /// widened, `1u32 << 32` wrapped to 1 in release builds and every
    /// retained root at m = 32 silently became a 537 MB `Raw` array —
    /// measurements included — so this pins the whole path: the pick, the
    /// bytes, the round trip, and the model the tradeoff grid is built on.
    #[test]
    fn a_2p32_filter_compresses_and_round_trips() {
        // Spread over the whole universe, both ends included: the model's
        // "largest index near the top" assumption is exactly true here.
        let mut indices: Vec<u32> = (0..4096u32).map(|i| i.wrapping_mul(1_048_583)).collect();
        indices.push(0);
        indices.push(u32::MAX);
        indices.sort_unstable();
        indices.dedup();
        let packed = compress_bloom_indices(&indices, 32);
        assert_eq!(packed.algo, CompressionAlgo::EliasFano);
        assert_eq!(
            decompress_to_indices(&packed, 32, K, LAM).unwrap(),
            indices,
            "a 2^32 universe's round trip must be exact, u32::MAX included",
        );
        let model = packed_bloom_bytes(indices.len(), 32);
        assert!(model >= packed.data.len(), "the model under-states m = 32");
        assert!(model - packed.data.len() <= 2, "the model is loose at m = 32");
        // A saturated 2^32 array is `Raw`: EF cannot name 2^32 elements in
        // a u32 header, and inverted EF cannot write the universe.
        assert_eq!(pick_compression_algo(1usize << 32, 1usize << 32), CompressionAlgo::Raw);
        // Past half density the inverted arm is off the table above u32.
        assert_eq!(
            pick_compression_algo((1usize << 32) - 1000, 1usize << 32),
            CompressionAlgo::Raw,
        );
        assert_eq!(pick_compression_algo((1usize << 31) - 1000, 1usize << 31), CompressionAlgo::InvertedEliasFano);
    }

    /// m = 33 is the position width's ceiling and the refusal stays LOUD.
    #[test]
    #[should_panic(expected = "bit positions are u32")]
    fn a_2p33_filter_refuses_to_compress() {
        let _ = compress_bloom_indices(&[1, 2, 3], 33);
    }

    /// m = 31 compresses, decodes and is tiny.
    #[test]
    fn m31_compresses() {
        let indices: Vec<u32> = (0..1000u32).map(|i| i * 1_000_003).collect();
        let packed = compress_bloom_indices(&indices, 31);
        assert_eq!(packed.algo, CompressionAlgo::EliasFano);
        assert!(
            packed.data.len() < 4000,
            "1000 indices in a 2^31 universe should be ~3 KB, got {}",
            packed.data.len(),
        );
        assert_eq!(
            crate::ef::elias_fano_decode(&packed.data).unwrap(),
            indices,
            "the ceiling's round trip must be exact",
        );
    }

    /// `packed_bloom_bytes` is a MODEL of the encoder, and the only thing
    /// that makes it worth having is that it agrees with the encoder: the
    /// auditor's retained state and `tradeoff_grid`'s prediction of it are
    /// then the same number by construction.
    ///
    /// Two properties, across the density range and both sides of the
    /// EF/inverted/raw crossovers: it never UNDER-states what the auditor
    /// will hold, and it is within two bytes of the encoder — the slack
    /// being the high-bit array's dependence on the largest set index, which
    /// the model takes to be the top of the universe.
    #[test]
    fn packed_bloom_bytes_is_what_the_encoder_writes() {
        for m in [10u32, 12, 14, 16] {
            let universe = 1usize << m;
            for pct in [0usize, 1, 5, 20, 40, 60, 80, 95, 99, 100] {
                // Bits spread over the WHOLE universe, which is how a Bloom
                // filter's are — so that both the set bits and the zeros
                // reach the top, as the model assumes of whichever side
                // Elias-Fano ends up encoding. (A contiguous block would
                // break that assumption, and nothing in this crate produces
                // one.)
                let indices: Vec<u32> = (0..universe as u32)
                    .filter(|i| {
                        let h = blake3::hash(&i.to_be_bytes());
                        (h.as_bytes()[0] as usize) * 100 / 256 < pct
                    })
                    .collect();
                let model = packed_bloom_bytes(indices.len(), m);
                let written = compress_bloom_indices(&indices, m).data.len();
                assert!(
                    model >= written,
                    "the model UNDER-states the encoder at m={m}, {} set bits: \
                     {model} < {written}",
                    indices.len(),
                );
                assert!(
                    model - written <= 2,
                    "the model is {} bytes over the encoder at m={m}, {} set bits",
                    model - written,
                    indices.len(),
                );
            }
        }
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
        let data = elias_fano_encode(&indices, universe as u64);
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
            let universe = if case.is_empty() { 1024 } else { 1u64 << M };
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
        let data = elias_fano_encode(&indices, universe as u64);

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
        let indices = decompress_to_indices(&compressed, M, K, LAM).unwrap();
        assert_eq!(bloom.to_sparse(), indices);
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
        let indices = decompress_to_indices(&compressed, M, K, LAM).unwrap();
        assert_eq!(bloom.to_sparse(), indices);
    }

    #[test]
    fn test_epoch_roundtrip_with_new_encodings() {
        // Full epoch flow: server creates epoch, client verifies
        // The new auto-selection may pick EliasFano or SparseGap.
        let mut server = KTServer::new(M, K, LAM, 0, L);
        let items: Vec<(Vec<u8>, Vec<u8>)> = (0..100)
            .map(|i| (format!("555-{i:04}").into_bytes(), format!("pk_{i}").into_bytes()))
            .collect();
        let entries: Vec<(&[u8], &[u8])> =
            items.iter().map(|(l, v)| (l.as_slice(), v.as_slice())).collect();
        let bundle = server.add_epoch_bytes(&entries);

        // Verify digest-only proof
        assert!(verify_digest_only_proof(
            &bundle.old_root,
            &bundle.new_root,
            bundle.digest_only_proof.as_ref().unwrap(),
            M, K, LAM, L,
        ).is_some());

        // Verify via client
        let mut client = KTClient::new(M, K, LAM, 0, L);
        assert!(client.update_from_epoch(&bundle));

        // The engine locates every entry in the one leaf.
        assert_eq!(server.locate_latest(b"555-0050").map(|(_, _, e)| e), Some(1));
    }

    // -----------------------------------------------------------------------
    // Inverted EF & adaptive compression tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_inverted_ef_roundtrip() {
        // Small universe for fast testing
        let universe = 1024u32;
        let indices: Vec<u32> = vec![1, 5, 10, 100, 500, 999];
        let encoded = super::elias_fano_encode_inverted(&indices, universe as u64);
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
        let encoded = super::elias_fano_encode_inverted(&indices, universe as u64);
        let decoded = super::elias_fano_decode_inverted(&encoded).unwrap();
        assert_eq!(indices, decoded);
    }

    #[test]
    fn test_inverted_ef_empty() {
        let universe = 128u32;
        // All bits set — zero zeros
        let indices: Vec<u32> = (0..universe).collect();
        let encoded = super::elias_fano_encode_inverted(&indices, universe as u64);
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
        let encoded = super::elias_fano_encode_inverted(&indices, universe as u64);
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
