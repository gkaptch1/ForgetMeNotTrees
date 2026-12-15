//! Generic proof generation over a [`NodeSource`].
//!
//! One prover for every source of node data — the in-RAM forest
//! ([`ForestSource`]) and the disk-backed store — so proofs are
//! byte-identical by construction (`tests/test_node_source.rs` and
//! `tests/test_disk_verify.rs` pin it). The absence walk is the positional
//! multi-label script of [`crate::proofs`]: at every node the prover knows
//! the node's leaf range from where it sits, computes the active labels
//! exactly as the verifier will, and
//!
//! - discharges each active label whose Bloom bit is zero at this node
//!   (never on a saturated filter — the canonical `saturated_bloom_root`
//!   has no zero bits), the chunk proof being for the FIRST zero bit in
//!   `bloom_hashes` order (the source owns that choice);
//! - answers the rest from a leaf's trie (`EMPTY` or `NEIGHBOUR` anchor);
//!   a label that is present inside its range is an error — there is no
//!   reveal token;
//! - descends with the unresolved labels otherwise.
//!
//! A node with no active label is a positional cover: its digest parts
//! only. Positions are epochs (one leaf per commit), so "since epoch `s`"
//! is the leaf range `[s, head)`.
//!
//! Above bucket height there is no filter to discharge anything with, so
//! such a node emits no mask, no zero proof and no `bloom_root` — just its
//! cover hash, or its two children. The prover branches on the node's
//! SIZE, exactly as the verifier does, so neither side can be talked into
//! the other shape.

use std::sync::Arc;

use crate::bloom::{
    saturated_bloom_root, saturated_multi_proof, BloomChunkProof, BloomMultiProof, SimpleBloom,
};
use crate::bucketed::{self, AbsentLabel, BucketedAbsenceProof, BucketedLookupProof};
use crate::buckets::bucket_of;
use crate::fmn::{FMNForest, FMNNode, FmnError, LeafBody};
use crate::proofs::{
    global_position, locate_position, tree_sizes_from_total, LabelRange, LatestProof,
    MembershipLevel, MembershipProof, NonMembershipProof, ScriptWriter, TAG_LEAF, TAG_NODE,
};
use crate::store::LABEL_LEN;
use crate::trie::{key_hash, Absence, TrieError, TrieProof};
use crate::vrf::{self, SecretKey};
use crate::{h3, INNER_HASH_PREFIX};

/// The committed fields of one node.
///
/// `bloom_root` is `Some` at or below bucket height and `None` above it,
/// where the node carries no filter and hashes with
/// [`crate::fmn::bare_node_digest`]. Every prover branches on it rather
/// than on a level number, so the two node shapes cannot be confused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeInfo {
    pub hash: [u8; 32],
    pub bloom_root: Option<[u8; 32]>,
}

/// One step of a root→leaf descent: the ancestor and which child the
/// entry leaf lies under.
pub struct AncestorStep<N> {
    pub parent: N,
    pub i_am_left: bool,
}

/// Where an entry sits: the epoch it was committed in (its leaf position
/// plus one) and, for sources that keep an entry log, its global entry
/// position. The in-RAM forest resolves by epoch alone and ignores `pos`;
/// a disk source has no label index (its index is keyed by identity) and
/// requires it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntryAt {
    pub epoch: u64,
    pub pos: Option<u64>,
}

impl EntryAt {
    /// By epoch only — enough for the in-RAM forest.
    pub fn epoch(epoch: u64) -> Self {
        EntryAt { epoch, pos: None }
    }

    /// The leaf position: epochs are leaf positions plus one.
    pub fn leaf(&self) -> Option<u64> {
        self.epoch.checked_sub(1)
    }
}

/// A resolved entry leaf: its tree, its root-first ancestor chain, the
/// leaf itself, and the leaf's value.
pub struct EntryPath<N> {
    pub tree_idx: usize,
    pub steps: Vec<AncestorStep<N>>,
    pub leaf: N,
    pub value: Vec<u8>,
    /// The entry's rank in its leaf's trie. The membership prover checks
    /// the trie's own answer against it.
    pub rank: u32,
}

impl<N> EntryPath<N> {
    /// The leaf's index inside its tree, from the descent's side bits.
    pub fn local_index(&self) -> u64 {
        let mut local = 0u64;
        for (i, step) in self.steps.iter().rev().enumerate() {
            if !step.i_am_left {
                local |= 1 << i;
            }
        }
        local
    }
}

/// What a leaf's trie says about one key — the three ways a leaf-level
/// query bottoms out, each with its trie proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LeafTrieAnswer {
    /// The key is in the leaf: its trie rank, its value, its membership
    /// proof.
    Present { rank: u32, value: Vec<u8>, proof: TrieProof },
    /// Absent; the path bottomed out on an empty subtree.
    Empty { proof: TrieProof },
    /// Absent; the path bottomed out on another entry, revealed as the
    /// proof's anchor by its keyhash and value HASH.
    Neighbour { keyhash: [u8; 32], value_hash: [u8; 32], proof: TrieProof },
}

/// [`NodeSource::leaf_trie`] over a materialized body: the whole-trie walk.
pub fn leaf_trie_from_body(body: &LeafBody, keyhash: &[u8; 32]) -> LeafTrieAnswer {
    let trie = body.trie();
    match trie.prove_absent(keyhash) {
        Ok((Absence::Empty, proof)) => LeafTrieAnswer::Empty { proof },
        Ok((Absence::Neighbour(i), proof)) => LeafTrieAnswer::Neighbour {
            keyhash: *trie.keyhash(i),
            value_hash: trie.value_hash(i),
            proof,
        },
        Err(TrieError::Present(i)) => LeafTrieAnswer::Present {
            rank: i as u32,
            value: trie.value(i).to_vec(),
            proof: trie.prove_membership(i),
        },
        Err(e) => unreachable!("prove_absent fails only with Present: {e}"),
    }
}

/// Node data access for the generic provers.
///
/// `prove_zero` / `prove_set_multi` must be byte-identical across
/// sources on the same filter (materialized bloom, deep cache, EF window,
/// leaf-run recompute — the source's own business).
pub trait NodeSource {
    type Node: Clone;

    /// `(m, k, lam)`.
    fn params(&self) -> (u32, u32, u32);
    /// Leaves per label bucket — a power of two. Fixes the height above
    /// which nodes carry no filter, so both provers and their verifiers
    /// derive the token shapes from the same number.
    fn bucket_leaves(&self) -> u64;
    /// Leaves in the forest — fixes every tree's size and position.
    fn n_leaves(&self) -> u64;
    /// Current forest roots in MMR order.
    fn roots(&self) -> Vec<Self::Node>;
    fn info(&self, node: &Self::Node) -> NodeInfo;
    /// `None` for leaves. May be expensive — a disk source can have to
    /// materialize a whole sub-band subtree — so callers that only need
    /// to know leaf-vs-internal use [`is_leaf`](Self::is_leaf), and
    /// callers that only need the cover hash use
    /// [`inner_hash`](Self::inner_hash).
    fn children(&self, node: &Self::Node) -> Option<(Self::Node, Self::Node)>;
    /// Leaf test that never materializes children.
    fn is_leaf(&self, node: &Self::Node) -> bool {
        self.children(node).is_none()
    }
    /// `h3(INNER_HASH_PREFIX, left.hash, right.hash)` — the hash a cover
    /// emits for an internal node. The default derives it from the
    /// children; sources that persist it override this, which is what
    /// keeps a cover at the band floor from rebuilding a subtree.
    fn inner_hash(&self, node: &Self::Node) -> Result<[u8; 32], FmnError> {
        let (l, r) = self
            .children(node)
            .ok_or_else(|| FmnError::LeafNotFound("inner hash of a leaf".into()))?;
        Ok(h3(&[INNER_HASH_PREFIX], &self.info(&l).hash, &self.info(&r).hash))
    }
    /// A leaf's committed `(trie_root, n_entries)`. Cheap: it comes off
    /// the leaf's own record, so a cover that only needs the digest never
    /// loads the entries.
    fn leaf_meta(&self, node: &Self::Node) -> Result<([u8; 32], u32), FmnError>;
    /// A leaf's entries, for opening its trie.
    fn leaf_body(&self, node: &Self::Node) -> Result<Arc<LeafBody>, FmnError>;
    /// What the leaf's trie says about `keyhash`. The default opens the
    /// whole leaf through `leaf_body`; a source with persisted trie tops
    /// overrides it to walk the top and rebuild only the sub-trie under
    /// the key's prefix. Either way the proof bytes are identical.
    fn leaf_trie(
        &self,
        node: &Self::Node,
        keyhash: &[u8; 32],
    ) -> Result<LeafTrieAnswer, FmnError> {
        let body = self.leaf_body(node)?;
        Ok(leaf_trie_from_body(&body, keyhash))
    }
    /// The committed running-filter root over the open bucket, or `None`
    /// when this source is not a forest head and so commits none (a bare
    /// root list, or a single tree).
    ///
    /// A source that returns `None` emits no [`TAG_RUN`] token, and its
    /// verifier refuses one — the two sides agree on that from the same
    /// fact, rather than from a flag on the wire.
    ///
    /// [`TAG_RUN`]: crate::proofs::TAG_RUN
    fn running_root(&self) -> Option<[u8; 32]>;
    /// Zero-mode chunk proof for the first zero bit among `key`'s k bloom
    /// positions in the RUNNING filter — one opening that discharges the
    /// label over the whole open bucket, instead of one per small tree.
    ///
    /// `None` when there is no running filter, when every one of `key`'s
    /// positions is set in it (a present label, or a false positive, so the
    /// script must fall back to walking the small trees), or when it is
    /// saturated.
    fn prove_zero_running(&self, key: &[u8]) -> Result<Option<BloomChunkProof>, FmnError>;
    /// Zero-mode chunk proof for the first zero bit among `key`'s k bloom
    /// positions; `None` if all are set. Never called on saturated nodes.
    fn prove_zero(
        &self,
        node: &Self::Node,
        key: &[u8],
    ) -> Result<Option<BloomChunkProof>, FmnError>;
    /// Zero-mode set-bit multiproof for `key`'s k bloom positions. Never
    /// called on saturated nodes.
    fn prove_set_multi(
        &self,
        node: &Self::Node,
        key: &[u8],
    ) -> Result<BloomMultiProof, FmnError>;
    /// Resolve the leaf holding `key` that was committed in `entry_epoch`
    /// (the leaf at position `entry_epoch − 1`). `LeafNotFound` when the
    /// leaf does not hold the key.
    fn entry_path(&self, key: &[u8], at: EntryAt) -> Result<EntryPath<Self::Node>, FmnError>;
}

/// The off-path child of an ancestor step.
fn sibling_of<S: NodeSource>(src: &S, step: &AncestorStep<S::Node>) -> S::Node {
    let (l, r) = src
        .children(&step.parent)
        .expect("ancestor step must have children");
    if step.i_am_left {
        r
    } else {
        l
    }
}

/// Stream the script token(s) for the subtree at `node`, which covers the
/// leaves `[first_leaf, first_leaf + size)`, for the labels in `live`.
/// Mirrors `proofs::verify_ranged_subtree` token for token.
pub fn dfs_emit_ranged<S: NodeSource>(
    src: &S,
    node: &S::Node,
    w: &mut ScriptWriter,
    first_leaf: u64,
    size: u64,
    ranges: &[LabelRange],
    live: &[usize],
) -> Result<(), FmnError> {
    let (m, _, lam) = src.params();
    let bucket_leaves = src.bucket_leaves();
    let info = src.info(node);
    let leaf = size == 1;
    debug_assert_eq!(leaf, src.is_leaf(node), "structural leaf test disagrees with the source");
    let active: Vec<usize> = live
        .iter()
        .copied()
        .filter(|&i| ranges[i].meets(first_leaf, size))
        .collect();

    // Above bucket height: no filter exists, so nothing is discharged
    // here and nothing about a filter is emitted. Mirrors the bare arm of
    // `verify_ranged_subtree` token for token.
    if !crate::fmn::size_has_filter(size, bucket_leaves) {
        debug_assert!(info.bloom_root.is_none(), "node above bucket height carries a filter");
        w.emit_tag(TAG_NODE);
        if active.is_empty() {
            w.emit_32(&src.inner_hash(node)?);
            return Ok(());
        }
        let (l, r) = src.children(node).expect("internal node has children");
        let half = size / 2;
        dfs_emit_ranged(src, &l, w, first_leaf, half, ranges, &active)?;
        return dfs_emit_ranged(src, &r, w, first_leaf + half, half, ranges, &active);
    }
    let bloom_root = info
        .bloom_root
        .ok_or_else(|| FmnError::LeafNotFound("node at bucket height has no filter".into()))?;

    w.emit_tag(if leaf { TAG_LEAF } else { TAG_NODE });
    let trie_root = if leaf {
        let (trie_root, n_entries) = src.leaf_meta(node)?;
        w.emit_u32(n_entries);
        Some(trie_root)
    } else {
        None
    };

    // Labels this node's own filter discharges.
    let mut remaining: Vec<usize> = Vec::with_capacity(active.len());
    let mut any_zero = false;
    if !active.is_empty() {
        let saturated = bloom_root == saturated_bloom_root(m, lam);
        let mut mask = vec![false; active.len()];
        let mut zero_proofs: Vec<BloomChunkProof> = Vec::new();
        for (j, &i) in active.iter().enumerate() {
            if !saturated {
                if let Some(zp) = src.prove_zero(node, &ranges[i].key)? {
                    mask[j] = true;
                    zero_proofs.push(zp);
                    continue;
                }
            }
            remaining.push(i);
        }
        w.emit_mask(&mask);
        for zp in &zero_proofs {
            w.emit_zero_proof(zp);
        }
        any_zero = !zero_proofs.is_empty();
    }
    if !any_zero {
        w.emit_32(&bloom_root);
    }

    if let Some(trie_root) = trie_root {
        // The rest of the active labels answer from the leaf's trie.
        for &i in &remaining {
            match src.leaf_trie(node, &key_hash(&ranges[i].key))? {
                LeafTrieAnswer::Empty { proof } => w.emit_trie_absence(None, &proof),
                LeafTrieAnswer::Neighbour { keyhash, value_hash, proof } => {
                    w.emit_trie_absence(Some((&keyhash, &value_hash)), &proof)
                }
                LeafTrieAnswer::Present { .. } => return Err(FmnError::LabelPresent),
            }
        }
        if remaining.is_empty() {
            w.emit_32(&trie_root);
        }
        return Ok(());
    }

    if remaining.is_empty() {
        w.emit_32(&src.inner_hash(node)?);
        return Ok(());
    }
    let (l, r) = src.children(node).expect("internal node has children");
    let half = size / 2;
    dfs_emit_ranged(src, &l, w, first_leaf, half, ranges, &remaining)?;
    dfs_emit_ranged(src, &r, w, first_leaf + half, half, ranges, &remaining)
}

/// The absence walk over every root for a set of labels, each over its
/// own leaf range: one root token per tree, MMR order.
pub fn prove_ranged_absence<S: NodeSource>(
    src: &S,
    ranges: &[LabelRange],
) -> Result<Vec<u8>, FmnError> {
    let sizes = tree_sizes_from_total(src.n_leaves());
    let roots = src.roots();
    if roots.len() != sizes.len() {
        return Err(FmnError::LeafNotFound(format!(
            "{} roots for {} leaves",
            roots.len(),
            src.n_leaves()
        )));
    }
    let mut live: Vec<usize> = (0..ranges.len()).collect();
    let mut w = ScriptWriter::new();
    let mut first_leaf = 0u64;
    let bucket_leaves = src.bucket_leaves();
    let head = src.n_leaves();
    // The open bucket is exactly the trees below bucket size (a power-of-two
    // bucket makes every other tree whole closed buckets), so the running
    // filter's token goes immediately before the first such tree.
    let open_start = head & !(bucket_leaves - 1);
    let mut seen_open_bucket = false;
    let mut open_bucket_discharged = false;

    for (root, &size) in roots.iter().zip(&sizes) {
        let in_open_bucket = size < bucket_leaves;
        if in_open_bucket && !seen_open_bucket {
            seen_open_bucket = true;
            let (reduced, emitted) =
                emit_running_token(src, &mut w, ranges, &live, open_start, head)?;
            live = reduced;
            // Only a token emitted here licenses omitting the open bucket's
            // sub-scripts — it is what covers those positions. Without one
            // they are walked like any closed tree.
            open_bucket_discharged = emitted
                && !live.iter().any(|&i| ranges[i].meets(open_start, head - open_start));
        }
        // Once nothing live reaches the open bucket, its trees need no
        // sub-script at all: the verifier takes their roots from the head's
        // own tree list. That is the whole saving — a monitor over recent
        // history pays one opening instead of one per small tree.
        if in_open_bucket && open_bucket_discharged {
            first_leaf += size;
            continue;
        }
        dfs_emit_ranged(src, root, &mut w, first_leaf, size, ranges, &live)?;
        first_leaf += size;
    }
    Ok(w.into_bytes())
}

/// Emit the [`TAG_RUN`] token if the running filter can discharge anything.
///
/// Returns the labels still live and whether a token was written. A token is
/// emitted only when at least one label resolves against it, so a script has
/// one encoding per statement: a token that discharged nothing would be pure
/// overhead the verifier would then have to accept or reject arbitrarily.
///
/// [`TAG_RUN`]: crate::proofs::TAG_RUN
fn emit_running_token<S: NodeSource>(
    src: &S,
    w: &mut ScriptWriter,
    ranges: &[LabelRange],
    live: &[usize],
    open_start: u64,
    head: u64,
) -> Result<(Vec<usize>, bool), FmnError> {
    let keep = || (live.to_vec(), false);
    if head <= open_start {
        return Ok(keep());
    }
    let (m, _, lam) = src.params();
    let Some(running_root) = src.running_root() else {
        return Ok(keep());
    };
    // A saturated running filter has no zero bit to open, so no token can
    // exist against it; the verifier refuses one outright.
    if running_root == crate::bloom::saturated_bloom_root(m, lam) {
        return Ok(keep());
    }
    let open_len = head - open_start;
    let active_open: Vec<usize> =
        live.iter().copied().filter(|&i| ranges[i].meets(open_start, open_len)).collect();
    if active_open.is_empty() {
        return Ok(keep());
    }
    let mut proofs: Vec<(usize, BloomChunkProof)> = Vec::new();
    for &i in &active_open {
        if let Some(zp) = src.prove_zero_running(&ranges[i].key)? {
            proofs.push((i, zp));
        }
    }
    if proofs.is_empty() {
        return Ok(keep());
    }
    w.emit_tag(crate::proofs::TAG_RUN);
    let mask: Vec<bool> =
        active_open.iter().map(|i| proofs.iter().any(|(j, _)| j == i)).collect();
    w.emit_mask(&mask);
    for (_, zp) in &proofs {
        w.emit_zero_proof(zp);
    }
    let resolved: Vec<usize> = proofs.into_iter().map(|(i, _)| i).collect();
    Ok((live.iter().copied().filter(|i| !resolved.contains(i)).collect(), true))
}

/// Absence of `key` from every leaf.
pub fn prove_nonmembership<S: NodeSource>(
    src: &S,
    key: &[u8],
) -> Result<NonMembershipProof, FmnError> {
    let ranges = [LabelRange::new(key, 0, src.n_leaves())];
    Ok(NonMembershipProof { key: key.to_vec(), script: prove_ranged_absence(src, &ranges)? })
}

/// Absence of `key` from the leaves committed after epoch `since_epoch`
/// (positions `[since_epoch, head)`).
pub fn prove_nonmembership_since<S: NodeSource>(
    src: &S,
    key: &[u8],
    since_epoch: u64,
) -> Result<NonMembershipProof, FmnError> {
    let ranges = [LabelRange::new(key, since_epoch, src.n_leaves())];
    Ok(NonMembershipProof { key: key.to_vec(), script: prove_ranged_absence(src, &ranges)? })
}

/// Membership over a resolved [`EntryPath`]: the entry's trie proof, the
/// leaf's one Bloom opening, then one [`MembershipLevel`] per ancestor,
/// leaf→root.
pub fn prove_membership<S: NodeSource>(
    src: &S,
    path: &EntryPath<S::Node>,
    key: &[u8],
) -> Result<MembershipProof, FmnError> {
    let (m, _, lam) = src.params();
    let leaf_info = src.info(&path.leaf);
    let (_, n_entries) = src.leaf_meta(&path.leaf)?;

    // The path resolved the entry by position; the trie must agree on
    // where it sits and what it holds before its proof goes out.
    let trie_proof = match src.leaf_trie(&path.leaf, &key_hash(key))? {
        LeafTrieAnswer::Present { rank, value, proof } => {
            if rank != path.rank || value != path.value {
                return Err(FmnError::LeafNotFound(format!(
                    "label {key:?}: trie rank {rank} disagrees with entry path rank {}",
                    path.rank
                )));
            }
            proof
        }
        _ => {
            return Err(FmnError::LeafNotFound(format!("label {key:?} is not in its own leaf")))
        }
    };

    let leaf_bloom_root = leaf_info
        .bloom_root
        .ok_or_else(|| FmnError::LeafNotFound("leaf without a filter".into()))?;
    let leaf_bloom_proof = if leaf_bloom_root == saturated_bloom_root(m, lam) {
        saturated_multi_proof()
    } else {
        src.prove_set_multi(&path.leaf, key)?
    };

    // Each level takes the shape its own height gives it: `info` carries
    // `Some` up to bucket height and `None` above, so the two forms come
    // straight off the committed node and cannot be chosen here.
    let mut levels = Vec::with_capacity(path.steps.len());
    for step in path.steps.iter().rev() {
        let info = src.info(&step.parent);
        levels.push(MembershipLevel {
            sibling_hash: src.info(&sibling_of(src, step)).hash,
            i_am_left: step.i_am_left,
            bloom_root: info.bloom_root,
        });
    }
    Ok(MembershipProof {
        key: key.to_vec(),
        value: path.value.clone(),
        tree_index: path.tree_idx as u16,
        n_entries,
        trie_proof,
        leaf_bloom_root,
        leaf_bloom_proof,
        path: levels,
    })
}

/// Latest-entry proof: membership of `key` in the leaf committed in
/// `entry_epoch`, plus absence of `key` over every leaf after it.
pub fn prove_latest<S: NodeSource>(
    src: &S,
    key: &[u8],
    at: EntryAt,
) -> Result<LatestProof, FmnError> {
    let entry_epoch = at.epoch;
    let path = src.entry_path(key, at)?;
    let membership = prove_membership(src, &path, key)?;
    let sizes = tree_sizes_from_total(src.n_leaves());
    let position = global_position(&sizes, path.tree_idx, path.local_index());
    if position + 1 != entry_epoch {
        return Err(FmnError::LeafNotFound(format!(
            "entry path for epoch {entry_epoch} landed at position {position}"
        )));
    }
    let ranges = [LabelRange::new(key, entry_epoch, src.n_leaves())];
    let absence_script = prove_ranged_absence(src, &ranges)?;
    Ok(LatestProof { entry_epoch, membership, absence_script })
}

// ---------------------------------------------------------------------------
// In-RAM source
// ---------------------------------------------------------------------------

/// [`NodeSource`] over in-RAM nodes: a forest's roots, or any root list
/// whose sizes decompose a leaf count (a single tree included).
pub struct ForestSource<'a> {
    roots: &'a [Arc<FMNNode>],
    m: u32,
    k: u32,
    lam: u32,
    bucket_leaves: u64,
    n_leaves: u64,
    /// The forest's running filter over the open bucket, when this source
    /// came from a whole forest. `None` for a bare root list, which commits
    /// no head and so can open no running filter.
    running: Option<(&'a SimpleBloom, [u8; 32])>,
    /// The running filter's deep cache, when the forest has one memoised.
    running_deep: Option<&'a [[u8; 32]]>,
}

impl<'a> ForestSource<'a> {
    /// The forest must be drained first (call `forest_root()` on it) —
    /// this borrows immutably and cannot drain pending builds itself.
    pub fn new(forest: &'a FMNForest) -> Self {
        let mut src = Self::from_roots(
            &forest.roots,
            forest.m,
            forest.k,
            forest.lam,
            forest.bucket_leaves,
        );
        // Only when the open bucket has bits: an empty one has no zero-bit
        // proof to give that is worth anything, and `prove_zero_running`
        // would be asked for one over a filter no label is in.
        src.running = forest
            .running_bloom()
            .map(|bits| (bits, forest.running_root_uncached()));
        src.running_deep = forest.running_deep_cache();
        src
    }

    /// A source over these roots, in MMR order. Carries no running filter:
    /// a root list is not a head.
    pub fn from_roots(
        roots: &'a [Arc<FMNNode>],
        m: u32,
        k: u32,
        lam: u32,
        bucket_leaves: u64,
    ) -> Self {
        let n_leaves = roots.iter().map(|r| r.size as u64).sum();
        ForestSource { roots, m, k, lam, bucket_leaves, n_leaves, running: None, running_deep: None }
    }
}

impl NodeSource for ForestSource<'_> {
    type Node = Arc<FMNNode>;

    fn params(&self) -> (u32, u32, u32) {
        (self.m, self.k, self.lam)
    }

    fn bucket_leaves(&self) -> u64 {
        self.bucket_leaves
    }

    fn n_leaves(&self) -> u64 {
        self.n_leaves
    }

    fn roots(&self) -> Vec<Arc<FMNNode>> {
        self.roots.to_vec()
    }

    fn info(&self, node: &Arc<FMNNode>) -> NodeInfo {
        NodeInfo { hash: node.hash, bloom_root: node.bloom_root }
    }

    fn children(&self, node: &Arc<FMNNode>) -> Option<(Arc<FMNNode>, Arc<FMNNode>)> {
        node.left.clone().zip(node.right.clone())
    }

    fn is_leaf(&self, node: &Arc<FMNNode>) -> bool {
        node.is_leaf()
    }

    fn leaf_meta(&self, node: &Arc<FMNNode>) -> Result<([u8; 32], u32), FmnError> {
        let trie_root = node.trie_root.ok_or(FmnError::NoStoredKey)?;
        Ok((trie_root, node.n_entries as u32))
    }

    fn leaf_body(&self, node: &Arc<FMNNode>) -> Result<Arc<LeafBody>, FmnError> {
        Ok(Arc::clone(node.leaf_body()?))
    }

    fn running_root(&self) -> Option<[u8; 32]> {
        self.running.map(|(_, root)| root)
    }

    fn prove_zero_running(&self, key: &[u8]) -> Result<Option<BloomChunkProof>, FmnError> {
        let Some((bits, _)) = self.running else {
            return Ok(None);
        };
        // The first zero among the key's k positions, or `None` when all are
        // set — a present label or a false positive, either way the script
        // falls back to the trees. From the deep cache when there is one.
        Ok(crate::fmn::prove_zero_running_with(bits, self.running_deep, key))
    }

    fn prove_zero(
        &self,
        node: &Arc<FMNNode>,
        key: &[u8],
    ) -> Result<Option<BloomChunkProof>, FmnError> {
        let (m, k, lam) = self.params();
        if !node.quick_check_bloom_absent(key, m, k, lam) {
            return Ok(None);
        }
        let bloom = node.get_bloom(m, k, lam);
        let proof = if let Some(ref lc) = node.merkle_layer_cache {
            bloom.check_and_prove_zero_cached(key, lc)
        } else {
            bloom.check_and_prove_zero(key)
        }
        .expect("quick_check_bloom_absent returned true but check_and_prove_zero found no zero bit");
        Ok(Some(proof))
    }

    fn prove_set_multi(
        &self,
        node: &Arc<FMNNode>,
        key: &[u8],
    ) -> Result<BloomMultiProof, FmnError> {
        let (m, k, lam) = self.params();
        let bloom = node.get_bloom(m, k, lam);
        Ok(if let Some(ref lc) = node.merkle_layer_cache {
            bloom.prove_bit_set_multi_cached(key, lc)?
        } else {
            bloom.prove_bit_set_multi(key)?
        })
    }

    fn entry_path(&self, key: &[u8], at: EntryAt) -> Result<EntryPath<Arc<FMNNode>>, FmnError> {
        let entry_epoch = at.epoch;
        let not_found = || {
            FmnError::LeafNotFound(format!(
                "Claimed latest leaf (key={key:?}, epoch={entry_epoch}) not found in the forest.",
            ))
        };
        let position = at.leaf().ok_or_else(not_found)?;
        let sizes = tree_sizes_from_total(self.n_leaves);
        let (tree_idx, local) = locate_position(&sizes, position).ok_or_else(not_found)?;
        let (steps, leaf) = descend(Arc::clone(&self.roots[tree_idx]), local);
        let body = leaf.body.as_ref().ok_or_else(not_found)?;
        let trie = body.trie();
        let rank = trie.index_of(&key_hash(key)).ok_or_else(not_found)?;
        Ok(EntryPath {
            tree_idx,
            steps,
            leaf: Arc::clone(&leaf),
            value: trie.value(rank).to_vec(),
            rank: rank as u32,
        })
    }
}

/// Root→leaf descent to local leaf index `idx`, collecting the ancestor
/// steps root-first.
pub fn descend(root: Arc<FMNNode>, idx: u64) -> (Vec<AncestorStep<Arc<FMNNode>>>, Arc<FMNNode>) {
    let mut steps = Vec::new();
    let mut node = root;
    let mut idx = idx;
    while !node.is_leaf() {
        let left = node.left.clone().expect("interior node has children");
        let right = node.right.clone().expect("interior node has children");
        let i_am_left = idx < left.size as u64;
        let next = if i_am_left {
            left
        } else {
            idx -= left.size as u64;
            right
        };
        steps.push(AncestorStep { parent: Arc::clone(&node), i_am_left });
        node = next;
    }
    (steps, node)
}
// ---------------------------------------------------------------------------
// Bucketed lookups and monitors
// ---------------------------------------------------------------------------

/// One located entry of an identity: its entry position, the leaf holding
/// it, and the label it is committed under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntryLocator {
    pub pos: u64,
    pub leaf: u64,
    pub label: [u8; LABEL_LEN],
}

impl EntryLocator {
    /// The epoch the entry was committed in.
    pub fn epoch(&self) -> u64 {
        self.leaf + 1
    }

    /// What [`NodeSource::entry_path`] takes.
    pub fn at(&self) -> EntryAt {
        EntryAt { epoch: self.epoch(), pos: Some(self.pos) }
    }
}

/// What a bucketed proof is about: the identity, the bucket grid, and the
/// secret its labels derive from. Proving runs single-threaded — the
/// handful of ECVRF proves per request are sequential by design.
pub struct BucketCtx<'a> {
    pub id: [u8; LABEL_LEN],
    pub bucket_leaves: u64,
    pub sk: &'a SecretKey,
}

impl BucketCtx<'_> {
    /// `lab(id, w)` and its VRF proof.
    fn label(&self, w: u64) -> ([u8; LABEL_LEN], vrf::Proof) {
        self.sk.label(&vrf::bucket_alpha(&self.id, w))
    }

    /// The source must be on the same grid: the absence sets and the token
    /// shapes are both derived from this one number.
    fn check_grid<S: NodeSource>(&self, src: &S) -> Result<(), FmnError> {
        if self.bucket_leaves != src.bucket_leaves() {
            return Err(FmnError::ParamMismatch);
        }
        Ok(())
    }
}

/// The VRF proofs and label ranges of an absence set, in its canonical
/// order. `known` is a `(bucket, label)` pair already proven elsewhere in
/// the same proof (a lookup's own bucket): entries of that bucket reuse it
/// and get no VRF proof of their own — mirroring
/// [`crate::bucketed::absence_ranges`].
fn absent_labels(
    ctx: &BucketCtx,
    set: &[AbsentLabel],
    known: Option<(u64, [u8; LABEL_LEN])>,
) -> Result<(Vec<vrf::Proof>, Vec<LabelRange>), FmnError> {
    let mut proofs = Vec::with_capacity(set.len());
    let mut ranges = Vec::with_capacity(set.len());
    for a in set {
        let label = match known {
            Some((w, label)) if w == a.bucket => label,
            _ => {
                let (label, pi) = ctx.label(a.bucket);
                proofs.push(pi);
                label
            }
        };
        ranges.push(LabelRange::new(&label, a.lo, a.hi));
    }
    if proofs.len() > u16::MAX as usize {
        return Err(FmnError::SerializeError(format!(
            "{} absence labels exceed the wire's u16 count",
            proofs.len()
        )));
    }
    Ok((proofs, ranges))
}

/// The bucketed latest-entry proof for an identity whose newest entry is
/// `latest` (what the identity index returns): membership of that entry
/// under `lab(id, bucket_of(latest.leaf))`, then the ranged absence walk of
/// that label over the rest of its bucket and of each later bucket's label
/// over that bucket ([`lookup_absence_set`](crate::bucketed::lookup_absence_set)).
///
/// Errors if the stored label is not the VRF of `(id, bucket)` (the store
/// and the secret disagree), if the entry resolves at another position, or —
/// `LabelPresent` — if a label proven absent is present: `latest` is not the
/// newest entry.
pub fn prove_bucketed_lookup<S: NodeSource>(
    src: &S,
    ctx: &BucketCtx,
    latest: &EntryLocator,
) -> Result<BucketedLookupProof, FmnError> {
    ctx.check_grid(src)?;
    let head = src.n_leaves();
    let w = bucket_of(latest.leaf, ctx.bucket_leaves);
    let (label, pi) = ctx.label(w);
    if label != latest.label {
        return Err(FmnError::LeafNotFound(format!(
            "stored label at leaf {} is not the VRF of (id, {w})",
            latest.leaf
        )));
    }
    let path = src.entry_path(&label, latest.at())?;
    let membership = prove_membership(src, &path, &label)?;
    let sizes = tree_sizes_from_total(head);
    let position = global_position(&sizes, path.tree_idx, path.local_index());
    if position != latest.leaf {
        return Err(FmnError::LeafNotFound(format!(
            "entry resolved at position {position}, expected leaf {}",
            latest.leaf
        )));
    }
    let set = bucketed::lookup_absence_set(position, head, ctx.bucket_leaves);
    let (absence_vrf, ranges) = absent_labels(ctx, &set, Some((w, label)))?;
    let absence_script = prove_ranged_absence(src, &ranges)?;
    Ok(BucketedLookupProof { vrf: pi, membership, absence_vrf, absence_script })
}

/// The bucketed monitor's "unchanged" proof: no entry of the identity at any
/// position in `[since, head)`
/// ([`monitor_absence_set`](crate::bucketed::monitor_absence_set)).
/// `LabelPresent` if there is one — the identity changed, and the caller
/// should serve the change instead. `since > head` is refused.
pub fn prove_bucketed_monitor<S: NodeSource>(
    src: &S,
    ctx: &BucketCtx,
    since: u64,
) -> Result<BucketedAbsenceProof, FmnError> {
    ctx.check_grid(src)?;
    let head = src.n_leaves();
    if since > head {
        return Err(FmnError::IndexOutOfRange);
    }
    let set = bucketed::monitor_absence_set(since, head, ctx.bucket_leaves);
    let (absence_vrf, ranges) = absent_labels(ctx, &set, None)?;
    let absence_script = prove_ranged_absence(src, &ranges)?;
    Ok(BucketedAbsenceProof { absence_vrf, absence_script })
}
