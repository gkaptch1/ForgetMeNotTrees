//! Bucketed lookups and monitors: the proof types a client verifies when
//! labels are VRF outputs per (identity, leaf-bucket).
//!
//! Every update of identity `id` whose commit lands at leaf position `p` is
//! committed under `lab(id, w) = ECVRF(sk, id ‖ w)[..16]` with
//! `w = p / bucket_leaves`. Inside one bucket an identity's updates share a
//! label (an auditor can link them there, which is accepted); across buckets
//! they are unlinkable. A querier learns at most one bucket each way.
//!
//! "Latest" is POSITIONAL: the newest entry is the one at the highest leaf
//! position. Positions are
//! 0-based leaf indices and `head` is the leaf count.
//!
//! **Lookup.** The server sends the membership of the identity's newest
//! entry and the VRF proof of its bucket's label. The verifier derives the
//! position `p` from the membership path, the bucket `w` from `p`, checks the
//! label against the VRF proof for `(id, w)`, and then — in ONE ranged
//! multi-label walk ([`crate::proofs::verify_ranged_absence`]) — checks that
//! `lab(id, w)` is absent from `[p+1, end of bucket w)` and `lab(id, w')`
//! from every later bucket `w'`, all clipped to `[0, head)`
//! ([`lookup_absence_set`]). The tail starts mid-bucket; positional pruning
//! makes everything below `p+1` a cover. Two entries under one label are
//! therefore never both servable: the earlier one fails the tail.
//!
//! **Monitor.** "Any entry at position `≥ since`?" The query carries only
//! `since`: the absence set
//! ([`monitor_absence_set`]) is `lab(id, bucket_of(since))` over
//! `[since, end of that bucket)` and `lab(id, w')` over every later bucket,
//! clipped to `[0, head)`. Empty when `since == head` (vacuous and true).
//!
//! **The open bucket.** Its running filter is the OR of the open bucket's
//! trees, committed in the head. A zero bit in it proves a label absent from
//! every open-bucket leaf, hence from any sub-range of the open bucket — so
//! the verifier accepts a [`crate::proofs::TAG_RUN`] token for a label whose
//! range merely MEETS the open bucket, and drops the label for the rest of
//! the walk. That is sound because the token is read only after every
//! closed tree has been walked with the label live: it can discharge only
//! open-bucket positions. When the identity HAS an entry in the open bucket
//! its bits are set there, no token is emitted, and the open bucket's trees
//! are walked like any others.
//!
//! The absence sets are canonical: prover and verifier derive them from
//! `(p | since, head, bucket_leaves)` alone — never from the wire — and the
//! proofs carry one VRF proof per label, in that order. The lookup's tail
//! label is the membership's own label, so its VRF proof is not repeated.

use crate::buckets::bucket_of;
use crate::proofs::{
    global_position, tree_sizes_from_total, verify_membership_at, verify_ranged_absence,
    LabelRange, MembershipProof, ProofError,
};
use crate::vrf::{self, Proof, PublicKey, PROOF_LEN};

/// One label the absence walk covers: the bucket it is the label of, and
/// the leaf range `[lo, hi)` it must be absent from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbsentLabel {
    pub bucket: u64,
    pub lo: u64,
    pub hi: u64,
}

/// `[w·L, (w+1)·L) ∩ [lo, head)`, or `None` when empty. Saturating: `w`
/// is always derived from a position below `head`, but nothing here may
/// panic on arithmetic.
fn bucket_part(w: u64, lo: u64, head: u64, bucket_leaves: u64) -> Option<AbsentLabel> {
    let start = w.saturating_mul(bucket_leaves).max(lo);
    let end = w.saturating_mul(bucket_leaves).saturating_add(bucket_leaves).min(head);
    (start < end).then_some(AbsentLabel { bucket: w, lo: start, hi: end })
}

/// The labels a lookup answering position `p` at `head` leaves proves
/// absent, in canonical order: `lab(id, w)` over `[p+1, end of w)` —
/// dropped when empty — then `lab(id, w')` over each later bucket, every
/// range clipped to `[0, head)`. `w = bucket_of(p)`. Empty if `p ≥ head`.
pub fn lookup_absence_set(p: u64, head: u64, bucket_leaves: u64) -> Vec<AbsentLabel> {
    let mut out = Vec::new();
    if p >= head {
        return out;
    }
    let w = bucket_of(p, bucket_leaves);
    out.extend(bucket_part(w, p + 1, head, bucket_leaves));
    let last = bucket_of(head - 1, bucket_leaves);
    for later in w + 1..=last {
        out.extend(bucket_part(later, 0, head, bucket_leaves));
    }
    out
}

/// The labels a monitor "any entry at position `≥ since`?" proves absent,
/// in canonical order: `lab(id, s)` over `[since, end of s)` with
/// `s = bucket_of(since)`, then `lab(id, w')` over each later bucket, every
/// range clipped to `[0, head)`. Empty when `since ≥ head`.
pub fn monitor_absence_set(since: u64, head: u64, bucket_leaves: u64) -> Vec<AbsentLabel> {
    let mut out = Vec::new();
    if since >= head {
        return out;
    }
    let s = bucket_of(since, bucket_leaves);
    out.extend(bucket_part(s, since, head, bucket_leaves));
    let last = bucket_of(head - 1, bucket_leaves);
    for later in s + 1..=last {
        out.extend(bucket_part(later, 0, head, bucket_leaves));
    }
    out
}

/// Recompute the labels of an absence set and the ranges the walk is
/// verified over. `known` is a `(bucket, label)` pair whose VRF proof the
/// caller has ALREADY checked (a lookup's own bucket): every entry of that
/// bucket uses it. Every other entry consumes the next of `proofs`, checked
/// against `vrf_pk` for `(id, bucket)`. `None` if any proof fails or the
/// counts disagree — every proof must be consumed, none may be missing.
pub fn absence_ranges(
    id: &[u8; 16],
    vrf_pk: &PublicKey,
    set: &[AbsentLabel],
    proofs: &[Proof],
    known: Option<(u64, [u8; 16])>,
) -> Option<Vec<LabelRange>> {
    let mut next = proofs.iter();
    let mut ranges = Vec::with_capacity(set.len());
    for a in set {
        let label = match known {
            Some((w, label)) if w == a.bucket => label,
            _ => vrf_pk.verify_label(&vrf::bucket_alpha(id, a.bucket), next.next()?)?,
        };
        ranges.push(LabelRange::new(&label, a.lo, a.hi));
    }
    next.next().is_none().then_some(ranges)
}

// ---------------------------------------------------------------------------
// BucketedLookupProof
// ---------------------------------------------------------------------------

/// A bucketed latest-entry proof — see the module doc.
///
/// Wire format (all big-endian):
/// ```text
/// vrf_proof      : [u8; 80]                 (π for (id, bucket of the entry))
/// membership     : MembershipProof          (the newest entry)
/// n_absent       : u16                      (later buckets)
/// absence_vrf    : vrf_proof[80] × n_absent (canonical order)
/// absence_len    : u32
/// absence_script : [u8; absence_len]
/// ```
/// No bucket and no count ride on the wire: the verifier derives both from
/// the membership's proven position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BucketedLookupProof {
    /// VRF proof of the label of `(id, bucket_of(p))`.
    pub vrf: Proof,
    /// Membership of the identity's newest entry.
    pub membership: MembershipProof,
    /// VRF proofs of the later buckets' labels, in
    /// [`lookup_absence_set`] order (the tail reuses `vrf`).
    pub absence_vrf: Vec<Proof>,
    pub absence_script: Vec<u8>,
}

impl BucketedLookupProof {
    /// The leaf position the membership CLAIMS, read off its path's side
    /// bits for a forest of `head` leaves — unverified bookkeeping (what a
    /// load driver compares against its own ledger); the verifier derives
    /// the same number and checks it.
    pub fn claimed_position(&self, head: u64) -> Option<u64> {
        let m = &self.membership;
        let sizes = tree_sizes_from_total(head);
        let idx = m.tree_index as usize;
        if idx >= sizes.len() || m.path.len() != sizes[idx].trailing_zeros() as usize {
            return None;
        }
        Some(global_position(&sizes, idx, m.local_index()))
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&self.vrf.0);
        buf.extend_from_slice(&self.membership.serialize());
        write_absence(&mut buf, &self.absence_vrf, &self.absence_script);
        buf
    }

    /// Reading needs `bucket_leaves`: a membership path's level shapes
    /// follow from their heights, not from the bytes.
    pub fn deserialize(
        data: &[u8],
        offset: usize,
        bucket_leaves: u64,
    ) -> Result<(Self, usize), ProofError> {
        let mut off = offset;
        let vrf = read_vrf_proof(data, &mut off, "BucketedLookupProof vrf")?;
        let (membership, next) = MembershipProof::deserialize(data, off, bucket_leaves)?;
        off = next;
        let (absence_vrf, absence_script) = read_absence(data, &mut off)?;
        Ok((BucketedLookupProof { vrf, membership, absence_vrf, absence_script }, off))
    }
}

/// Verify a [`BucketedLookupProof`] for identity `id` against a forest's
/// per-tree root hashes (`head` leaves in total). On success returns the
/// newest entry's `(value, leaf position)`.
///
/// In order: the membership verifies against its tree root at the depth its
/// tree has, giving the position `p < head`; `w = bucket_of(p)`; the VRF
/// proof yields `lab(id, w)` and the membership's key must equal it; the
/// absence set derived from `(p, head)` is walked.
#[allow(clippy::too_many_arguments)]
pub fn verify_bucketed_lookup(
    proof: &BucketedLookupProof,
    id: &[u8; 16],
    vrf_pk: &PublicKey,
    bucket_leaves: u64,
    tree_root_hashes: &[[u8; 32]],
    head: u64,
    running_root: Option<&[u8; 32]>,
    m: u32,
    k: u32,
    lam: u32,
) -> Option<(Vec<u8>, u64)> {
    if !bucket_leaves.is_power_of_two() {
        return None;
    }
    let tree_sizes = tree_sizes_from_total(head);
    if tree_sizes.len() != tree_root_hashes.len() {
        return None;
    }
    // 1. The position, from the membership alone.
    let membership = &proof.membership;
    let tree_idx = membership.tree_index as usize;
    if tree_idx >= tree_sizes.len()
        || membership.path.len() != tree_sizes[tree_idx].trailing_zeros() as usize
    {
        return None;
    }
    let local =
        verify_membership_at(membership, &tree_root_hashes[tree_idx], m, k, lam, bucket_leaves)?;
    let p = global_position(&tree_sizes, tree_idx, local);
    if p >= head {
        return None;
    }
    // 2. The label of THAT position's bucket — the bucket is derived, never
    // read off the wire.
    let w = bucket_of(p, bucket_leaves);
    let label = vrf_pk.verify_label(&vrf::bucket_alpha(id, w), &proof.vrf)?;
    if membership.key != label {
        return None;
    }
    // 3–4. Nothing newer under this label in the rest of the bucket, nothing
    // under any later bucket's label.
    let set = lookup_absence_set(p, head, bucket_leaves);
    let ranges = absence_ranges(id, vrf_pk, &set, &proof.absence_vrf, Some((w, label)))?;
    verify_ranged_absence(
        &proof.absence_script,
        &ranges,
        tree_root_hashes,
        head,
        running_root,
        m,
        k,
        lam,
        bucket_leaves,
    )
    .then(|| (membership.value.clone(), p))
}

// ---------------------------------------------------------------------------
// BucketedAbsenceProof (monitor)
// ---------------------------------------------------------------------------

/// A bucketed monitor's "unchanged" proof — see the module doc.
///
/// Wire format (all big-endian):
/// ```text
/// n_absent       : u16
/// absence_vrf    : vrf_proof[80] × n_absent   (canonical order)
/// absence_len    : u32
/// absence_script : [u8; absence_len]
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BucketedAbsenceProof {
    /// VRF proofs of the labels proven absent, in
    /// [`monitor_absence_set`] order.
    pub absence_vrf: Vec<Proof>,
    pub absence_script: Vec<u8>,
}

impl BucketedAbsenceProof {
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        write_absence(&mut buf, &self.absence_vrf, &self.absence_script);
        buf
    }

    pub fn deserialize(data: &[u8], offset: usize) -> Result<(Self, usize), ProofError> {
        let mut off = offset;
        let (absence_vrf, absence_script) = read_absence(data, &mut off)?;
        Ok((BucketedAbsenceProof { absence_vrf, absence_script }, off))
    }
}

/// Verify a [`BucketedAbsenceProof`] answering "no entry for `id` at any
/// position in `[since, head)`" against a forest's per-tree root hashes
/// (`head` leaves in total). `since > head` is refused: it is a statement
/// about positions this head does not have.
#[allow(clippy::too_many_arguments)]
pub fn verify_bucketed_monitor(
    proof: &BucketedAbsenceProof,
    id: &[u8; 16],
    vrf_pk: &PublicKey,
    bucket_leaves: u64,
    since: u64,
    tree_root_hashes: &[[u8; 32]],
    head: u64,
    running_root: Option<&[u8; 32]>,
    m: u32,
    k: u32,
    lam: u32,
) -> bool {
    if !bucket_leaves.is_power_of_two() || since > head {
        return false;
    }
    let set = monitor_absence_set(since, head, bucket_leaves);
    let Some(ranges) = absence_ranges(id, vrf_pk, &set, &proof.absence_vrf, None) else {
        return false;
    };
    verify_ranged_absence(
        &proof.absence_script,
        &ranges,
        tree_root_hashes,
        head,
        running_root,
        m,
        k,
        lam,
        bucket_leaves,
    )
}

// ---------------------------------------------------------------------------
// Codec helpers
// ---------------------------------------------------------------------------

fn too_short(what: &str) -> ProofError {
    ProofError::Deserialize(format!("{what} truncated"))
}

fn write_absence(buf: &mut Vec<u8>, absence_vrf: &[Proof], script: &[u8]) {
    let n = u16::try_from(absence_vrf.len()).expect("absence set exceeds u16 labels");
    buf.extend_from_slice(&n.to_be_bytes());
    for pi in absence_vrf {
        buf.extend_from_slice(&pi.0);
    }
    let len = u32::try_from(script.len()).expect("absence script exceeds u32 bytes");
    buf.extend_from_slice(&len.to_be_bytes());
    buf.extend_from_slice(script);
}

fn read_u16(data: &[u8], off: &mut usize, what: &str) -> Result<u16, ProofError> {
    if data.len() < *off + 2 {
        return Err(too_short(what));
    }
    let v = u16::from_be_bytes(data[*off..*off + 2].try_into().unwrap());
    *off += 2;
    Ok(v)
}

fn read_u32(data: &[u8], off: &mut usize, what: &str) -> Result<u32, ProofError> {
    if data.len() < *off + 4 {
        return Err(too_short(what));
    }
    let v = u32::from_be_bytes(data[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_vrf_proof(data: &[u8], off: &mut usize, what: &str) -> Result<Proof, ProofError> {
    if data.len() < *off + PROOF_LEN {
        return Err(too_short(what));
    }
    let mut p = [0u8; PROOF_LEN];
    p.copy_from_slice(&data[*off..*off + PROOF_LEN]);
    *off += PROOF_LEN;
    Ok(Proof(p))
}

fn read_absence(data: &[u8], off: &mut usize) -> Result<(Vec<Proof>, Vec<u8>), ProofError> {
    let n_absent = read_u16(data, off, "absence n_absent")? as usize;
    let mut absence_vrf = Vec::with_capacity(n_absent.min(64));
    for _ in 0..n_absent {
        absence_vrf.push(read_vrf_proof(data, off, "absence vrf")?);
    }
    let len = read_u32(data, off, "absence_len")? as usize;
    if data.len() < *off + len {
        return Err(too_short("absence_script"));
    }
    let script = data[*off..*off + len].to_vec();
    *off += len;
    Ok((absence_vrf, script))
}

#[cfg(test)]
mod tests {
    use super::*;

    const L: u64 = 4;

    fn a(bucket: u64, lo: u64, hi: u64) -> AbsentLabel {
        AbsentLabel { bucket, lo, hi }
    }

    /// 11 leaves of 4-leaf buckets: buckets 0, 1 closed, bucket 2 = [8, 11)
    /// open.
    #[test]
    fn lookup_set_is_the_bucket_tail_then_every_later_bucket() {
        // Mid-bucket: the tail [2, 4), then buckets 1 and 2 whole (2 clipped).
        assert_eq!(lookup_absence_set(1, 11, L), vec![a(0, 2, 4), a(1, 4, 8), a(2, 8, 11)]);
        // R5: p + 1 == bucket end — the tail is empty and dropped; only the
        // later buckets remain.
        assert_eq!(lookup_absence_set(3, 11, L), vec![a(1, 4, 8), a(2, 8, 11)]);
        // At the bucket start the tail is the rest of the bucket.
        assert_eq!(lookup_absence_set(4, 11, L), vec![a(1, 5, 8), a(2, 8, 11)]);
        // R5: p + 1 == head — nothing at all to prove absent.
        assert!(lookup_absence_set(10, 11, L).is_empty());
        // Inside the open bucket: the tail is clipped to the head.
        assert_eq!(lookup_absence_set(8, 11, L), vec![a(2, 9, 11)]);
        // Head on a bucket boundary: the last bucket is whole.
        assert_eq!(lookup_absence_set(1, 12, L), vec![a(0, 2, 4), a(1, 4, 8), a(2, 8, 12)]);
        assert!(lookup_absence_set(11, 12, L).is_empty());
        assert_eq!(lookup_absence_set(7, 12, L), vec![a(2, 8, 12)]);
        // A position at or past the head has no set.
        assert!(lookup_absence_set(11, 11, L).is_empty());
        assert!(lookup_absence_set(0, 0, L).is_empty());
    }

    #[test]
    fn monitor_set_starts_at_since_and_takes_later_buckets_whole() {
        // since mid-bucket: clipped from `since`, NOT widened to the bucket.
        assert_eq!(monitor_absence_set(5, 11, L), vec![a(1, 5, 8), a(2, 8, 11)]);
        // since at a bucket start (s·L): that bucket whole.
        assert_eq!(monitor_absence_set(4, 11, L), vec![a(1, 4, 8), a(2, 8, 11)]);
        // since at the last position of a bucket.
        assert_eq!(monitor_absence_set(7, 11, L), vec![a(1, 7, 8), a(2, 8, 11)]);
        // since mid-open-bucket.
        assert_eq!(monitor_absence_set(9, 11, L), vec![a(2, 9, 11)]);
        // since == head − 1: the last leaf alone.
        assert_eq!(monitor_absence_set(10, 11, L), vec![a(2, 10, 11)]);
        // since == head: vacuous; past the head: also empty (the verifier
        // refuses that case before it gets here).
        assert!(monitor_absence_set(11, 11, L).is_empty());
        assert!(monitor_absence_set(20, 11, L).is_empty());
        // since == 0: every bucket, whole — the never-registered form.
        assert_eq!(monitor_absence_set(0, 11, L), vec![a(0, 0, 4), a(1, 4, 8), a(2, 8, 11)]);
        // Head on a boundary.
        assert_eq!(monitor_absence_set(6, 12, L), vec![a(1, 6, 8), a(2, 8, 12)]);
    }

    /// The owner who confirmed position `p` monitors from `p + 1`; on an
    /// unchanged identity that is exactly the statement the lookup at `p`
    /// already proved — the two sets agree for every `p`.
    #[test]
    fn monitor_from_p_plus_one_is_the_lookup_set() {
        for head in 1..=13u64 {
            for p in 0..head {
                assert_eq!(
                    monitor_absence_set(p + 1, head, L),
                    lookup_absence_set(p, head, L),
                    "p {p} head {head}"
                );
            }
        }
    }

    /// Every set tiles: ranges in increasing, disjoint order, one per
    /// bucket, inside `[start, head)`, covering it exactly.
    #[test]
    fn sets_tile_their_range_exactly() {
        for head in 0..=13u64 {
            for since in 0..=head {
                let set = monitor_absence_set(since, head, L);
                let mut at = since;
                for r in &set {
                    assert_eq!(r.lo, at, "gap at {at} (since {since}, head {head})");
                    assert!(r.lo < r.hi);
                    assert_eq!(r.bucket, r.lo / L);
                    assert_eq!((r.hi - 1) / L, r.bucket, "range crosses a bucket");
                    at = r.hi;
                }
                assert_eq!(at, head.max(since));
            }
        }
    }

    #[test]
    fn absence_proof_round_trips_and_every_truncation_fails() {
        let p = BucketedAbsenceProof {
            absence_vrf: vec![Proof([1u8; PROOF_LEN]), Proof([2u8; PROOF_LEN])],
            absence_script: vec![9, 8, 7],
        };
        let bytes = p.serialize();
        let (back, off) = BucketedAbsenceProof::deserialize(&bytes, 0).unwrap();
        assert_eq!(back, p);
        assert_eq!(off, bytes.len());
        for cut in 0..bytes.len() {
            assert!(BucketedAbsenceProof::deserialize(&bytes[..cut], 0).is_err());
        }
        // Empty set, empty script.
        let e = BucketedAbsenceProof { absence_vrf: vec![], absence_script: vec![] };
        assert_eq!(e.serialize().len(), 6);
        assert_eq!(BucketedAbsenceProof::deserialize(&e.serialize(), 0).unwrap().0, e);
    }

    /// The known label stands in for its bucket's proof; every other entry
    /// needs exactly one proof, in order.
    #[test]
    fn absence_ranges_consume_exactly_one_proof_per_unknown_bucket() {
        let sk = vrf::SecretKey::from_seed([3u8; 32]);
        let pk = sk.public_key();
        let id = [7u8; 16];
        let (l0, _) = sk.label(&vrf::bucket_alpha(&id, 0));
        let (l1, p1) = sk.label(&vrf::bucket_alpha(&id, 1));
        let (l2, p2) = sk.label(&vrf::bucket_alpha(&id, 2));
        let set = lookup_absence_set(1, 11, L);
        let ranges = absence_ranges(&id, &pk, &set, &[p1, p2], Some((0, l0))).unwrap();
        let keys: Vec<&[u8]> = ranges.iter().map(|r| r.key.as_slice()).collect();
        assert_eq!(keys, vec![&l0[..], &l1[..], &l2[..]]);
        // Short, long, swapped: all refused.
        assert!(absence_ranges(&id, &pk, &set, &[p1], Some((0, l0))).is_none());
        assert!(absence_ranges(&id, &pk, &set, &[p1, p2, p2], Some((0, l0))).is_none());
        assert!(absence_ranges(&id, &pk, &set, &[p2, p1], Some((0, l0))).is_none());
        // Without the known label the tail needs its own proof.
        assert!(absence_ranges(&id, &pk, &set, &[p1, p2], None).is_none());
    }
}
