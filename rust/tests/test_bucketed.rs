//! Bucketed lookups and monitors (one VRF label per identity and leaf
//! bucket): latest is positional, so a server that commits one label twice
//! with two values has no verifying answer for the earlier one, and every
//! boundary of the
//! canonical absence sets proves and verifies. The store-backed half checks
//! that the disk prover and the in-RAM prover produce byte-identical proofs,
//! that the anchored client verifiers accept them and reject every
//! tampering, and that superseded entries and overwritten identities are
//! caught.

use std::path::PathBuf;

use merkle_bloom::bucketed::{
    verify_bucketed_lookup, verify_bucketed_monitor, BucketedAbsenceProof, BucketedLookupProof,
};
use merkle_bloom::fmn::FmnError;
use merkle_bloom::key_transparency::{KTClient, KTServer};
use merkle_bloom::server::disk::DiskSource;
use merkle_bloom::server::prover::{self, BucketCtx, EntryAt, EntryLocator, ForestSource};
use merkle_bloom::store::{StoreConfig, StorePipeline, TierPolicy};
use merkle_bloom::vrf;

mod common;
use common::Oracle;

const M: u32 = 14;
const K: u32 = 2;
const LAM: u32 = 256;
const BL: u64 = common::BL;

fn id_of(i: usize) -> [u8; 16] {
    format!("I{i:015}").into_bytes().try_into().unwrap()
}

fn value(tag: &str) -> Vec<u8> {
    format!("V-{tag:<30}").into_bytes()
}

fn filler(i: usize) -> (Vec<u8>, Vec<u8>) {
    (format!("F{i:015}").into_bytes(), value(&format!("filler-{i}")))
}

/// A hand-labelled forest: one leaf per element of `leaves`, each leaf's
/// `(label, value)` pairs taken as given (labels are NOT derived here, so a
/// test can commit whatever a misbehaving server would).
struct Hand {
    server: KTServer,
    client: KTClient,
}

impl Hand {
    fn build(leaves: &[Vec<(Vec<u8>, Vec<u8>)>]) -> Self {
        let mut server = KTServer::new(M, K, LAM, 0, BL);
        let mut client = KTClient::new(M, K, LAM, 0, BL);
        for ops in leaves {
            let entries: Vec<(&[u8], &[u8])> =
                ops.iter().map(|(l, v)| (l.as_slice(), v.as_slice())).collect();
            let bundle = server.add_epoch_bytes(&entries);
            assert!(client.update_from_epoch(&bundle));
        }
        let _ = server.forest.forest_root();
        Hand { server, client }
    }

    fn head(&self) -> u64 {
        self.client.tree_summaries.iter().map(|t| t.size as u64).sum()
    }

    fn roots(&self) -> Vec<[u8; 32]> {
        self.client.tree_summaries.iter().map(|t| t.tree_hash).collect()
    }

    fn lookup(
        &self,
        proof: &BucketedLookupProof,
        id: &[u8; 16],
        running: Option<&[u8; 32]>,
    ) -> Option<(Vec<u8>, u64)> {
        let pk = common::vrf_secret().public_key();
        verify_bucketed_lookup(proof, id, &pk, BL, &self.roots(), self.head(), running, M, K, LAM)
    }

    fn lookup_ok(&self, proof: &BucketedLookupProof, id: &[u8; 16]) -> Option<(Vec<u8>, u64)> {
        self.lookup(proof, id, Some(&self.client.running_root))
    }

    fn monitor(
        &self,
        proof: &BucketedAbsenceProof,
        id: &[u8; 16],
        since: u64,
        running: Option<&[u8; 32]>,
    ) -> bool {
        let pk = common::vrf_secret().public_key();
        verify_bucketed_monitor(
            proof,
            id,
            &pk,
            BL,
            since,
            &self.roots(),
            self.head(),
            running,
            M,
            K,
            LAM,
        )
    }

    fn monitor_ok(&self, proof: &BucketedAbsenceProof, id: &[u8; 16], since: u64) -> bool {
        self.monitor(proof, id, since, Some(&self.client.running_root))
    }
}

fn lab(sk: &vrf::SecretKey, id: &[u8; 16], w: u64) -> [u8; 16] {
    sk.label(&vrf::bucket_alpha(id, w)).0
}

fn at(leaf: u64, label: [u8; 16]) -> EntryLocator {
    // A forest source resolves by epoch alone; `pos` is the disk's business.
    EntryLocator { pos: 0, leaf, label }
}

/// The bug that started this: one identity committed twice under ONE label
/// in one bucket — `p = 2` (v1) and `q = 5` (v2). Only the later entry has
/// a proof; the earlier one fails on its own tail, and a script lifted from
/// the later proof does not rescue it. The monitor form fails the same way:
/// an owner who confirmed `p` cannot be told "unchanged" from `p + 1`.
#[test]
fn duplicate_label_in_one_bucket_has_exactly_one_verifying_answer() {
    let sk = common::vrf_secret();
    let id = id_of(1);
    let l0 = lab(&sk, &id, 0);
    let (p, q) = (2u64, 5u64);
    // 21 leaves: bucket 0 = [0, 16) closed, bucket 1 = [16, 21) open.
    let leaves: Vec<Vec<(Vec<u8>, Vec<u8>)>> = (0..21usize)
        .map(|i| {
            let mut ops = vec![filler(i)];
            if i as u64 == p {
                ops.push((l0.to_vec(), value("v1")));
            }
            if i as u64 == q {
                ops.push((l0.to_vec(), value("v2")));
            }
            ops
        })
        .collect();
    let h = Hand::build(&leaves);
    let src = ForestSource::new(&h.server.forest);
    let ctx = BucketCtx { id, bucket_leaves: BL, sk: &sk };

    // The newest entry by position proves and verifies.
    let good = prover::prove_bucketed_lookup(&src, &ctx, &at(q, l0)).expect("q is the latest");
    assert_eq!(h.lookup_ok(&good, &id), Some((value("v2"), q)));
    assert_eq!(good.absence_vrf.len(), 1, "one later bucket");

    // The older one has no proof: its label is present at q, inside its tail.
    assert!(matches!(
        prover::prove_bucketed_lookup(&src, &ctx, &at(p, l0)),
        Err(FmnError::LabelPresent)
    ));
    // Splice: p's genuine membership with q's absence material.
    let path = src_entry(&src, &l0, p);
    let p_membership = prover::prove_membership(&src, &path, &l0).expect("p is a member");
    let spliced = BucketedLookupProof { membership: p_membership, ..good.clone() };
    assert!(h.lookup_ok(&spliced, &id).is_none(), "the older duplicate verified");

    // Monitor form: the owner confirmed p and monitors from p + 1.
    assert!(matches!(
        prover::prove_bucketed_monitor(&src, &ctx, p + 1),
        Err(FmnError::LabelPresent)
    ));
    // Every since at or below q is caught; past q it is genuinely unchanged.
    for since in 0..=q {
        assert!(matches!(
            prover::prove_bucketed_monitor(&src, &ctx, since),
            Err(FmnError::LabelPresent)
        ));
    }
    let after = prover::prove_bucketed_monitor(&src, &ctx, q + 1).expect("nothing after q");
    assert!(h.monitor_ok(&after, &id, q + 1));
    // The Changed answer is q's lookup, and q ≥ since — the value differs
    // from what the owner confirmed, which is the hijack signal.
    let (v, pos) = h.lookup_ok(&good, &id).unwrap();
    assert!(pos > p && v != value("v1"));
}

/// The forgery a zero-bit proof without path binding allows, at the
/// protocol level: the owner confirmed `p = 2`, the identity was overwritten
/// at `q = 5` in the same closed bucket, and the server wants to tell the
/// owner "unchanged since 3". The honest prover cannot (the label is present
/// at `q`), so the server lifts the Merkle path of an all-zero chunk of the
/// bucket's filter, relabels it as the label's chunk, and discharges the
/// label at the bucket root in one token. That script must not verify.
#[test]
fn a_relabelled_zero_proof_cannot_hide_an_overwrite() {
    use merkle_bloom::proofs::{ScriptWriter, TAG_NODE};
    use merkle_bloom::server::prover::NodeSource;

    let sk = common::vrf_secret();
    let id = id_of(6);
    let l0 = lab(&sk, &id, 0);
    let (p, q) = (2u64, 5u64);
    // Exactly one closed bucket, head on the boundary: the whole absence
    // set is one label over one height-b node.
    let leaves: Vec<Vec<(Vec<u8>, Vec<u8>)>> = (0..BL as usize)
        .map(|i| {
            let mut ops = vec![filler(i)];
            if i as u64 == p {
                ops.push((l0.to_vec(), value("v1")));
            }
            if i as u64 == q {
                ops.push((l0.to_vec(), value("v2")));
            }
            ops
        })
        .collect();
    let h = Hand::build(&leaves);
    let src = ForestSource::new(&h.server.forest);
    let ctx = BucketCtx { id, bucket_leaves: BL, sk: &sk };
    assert!(matches!(
        prover::prove_bucketed_monitor(&src, &ctx, p + 1),
        Err(FmnError::LabelPresent)
    ));

    let roots = src.roots();
    assert_eq!(roots.len(), 1);
    let bucket = &roots[0];
    let filter = bucket.get_bloom(M, K, LAM);
    assert!(filter.check_and_prove_zero(&l0).is_none(), "l0 is in the bucket filter");
    let positions = merkle_bloom::bloom::bloom_hashes(&l0, M, K);
    let pi0 = sk.label(&vrf::bucket_alpha(&id, 0)).1;
    let pk = sk.public_key();
    let inner = src.inner_hash(bucket).expect("inner hash");

    let mut tried = 0usize;
    for i in 0..256u32 {
        let decoy = format!("decoy-{i:03}");
        let Some(honest) = filter.check_and_prove_zero(decoy.as_bytes()) else { continue };
        for &pos in &positions {
            let mut forged = honest.clone();
            forged.chunk_index = (pos / LAM as usize) as u32;
            forged.bit_position = (pos % LAM as usize) as u16;
            if !forged.chunk_bytes.is_empty()
                && (forged.chunk_bytes[forged.bit_position as usize / 8] >> (forged.bit_position % 8))
                    & 1
                    != 0
            {
                continue;
            }
            tried += 1;
            // TAG_NODE, mask "discharged here", the forged opening, then the
            // node's inner hash — the verifier folds the derived bloom root
            // into the node digest and compares with the audited tree root.
            let mut w = ScriptWriter::new();
            w.emit_tag(TAG_NODE);
            w.emit_mask(&[true]);
            w.emit_zero_proof(&forged);
            w.emit_32(&inner);
            let proof = BucketedAbsenceProof { absence_vrf: vec![pi0], absence_script: w.into_bytes() };
            assert!(
                !verify_bucketed_monitor(
                    &proof, &id, &pk, BL, p + 1, &h.roots(), h.head(),
                    Some(&h.client.running_root), M, K, LAM
                ),
                "forged monitor (decoy {decoy}, position {pos}) verified: the overwrite is hidden"
            );
        }
    }
    assert!(tried >= 4, "only {tried} forgery candidates");
}

fn src_entry(
    src: &ForestSource,
    label: &[u8; 16],
    leaf: u64,
) -> prover::EntryPath<std::sync::Arc<merkle_bloom::fmn::FMNNode>> {
    use merkle_bloom::server::prover::NodeSource;
    src.entry_path(label, EntryAt::epoch(leaf + 1)).expect("entry path")
}

/// `p + 1 == head`: the absence set is empty, the script is pure covers,
/// no VRF proof rides along and no `TAG_RUN` token exists — the running
/// root is irrelevant to the proof.
#[test]
fn lookup_of_the_last_leaf_has_an_empty_absence_set() {
    let sk = common::vrf_secret();
    let id = id_of(2);
    let leaves: Vec<Vec<(Vec<u8>, Vec<u8>)>> = (0..21usize)
        .map(|i| {
            let mut ops = vec![filler(i)];
            if i == 20 {
                ops.push((lab(&sk, &id, 1).to_vec(), value("last")));
            }
            ops
        })
        .collect();
    let h = Hand::build(&leaves);
    let src = ForestSource::new(&h.server.forest);
    let ctx = BucketCtx { id, bucket_leaves: BL, sk: &sk };
    let proof =
        prover::prove_bucketed_lookup(&src, &ctx, &at(20, lab(&sk, &id, 1))).expect("lookup");
    assert!(proof.absence_vrf.is_empty());
    let mut bad = h.client.running_root;
    bad[0] ^= 1;
    for rr in [Some(&h.client.running_root), Some(&bad), None] {
        assert_eq!(h.lookup(&proof, &id, rr), Some((value("last"), 20)), "{rr:?}");
    }
    // Pure covers: one token per tree (sizes 16, 4, 1), nothing else
    // decides the bytes — and it is tiny.
    assert!(proof.absence_script.len() < 3 * 80, "{} B", proof.absence_script.len());
    // Codec round trip, and every truncation is an error, never a panic.
    let bytes = proof.serialize();
    let (back, off) = BucketedLookupProof::deserialize(&bytes, 0, BL).expect("decodes");
    assert_eq!((back, off), (proof.clone(), bytes.len()));
    for cut in 0..bytes.len() {
        assert!(BucketedLookupProof::deserialize(&bytes[..cut], 0, BL).is_err());
    }
    // A monitor from the head is vacuous and true; past the head it is
    // refused by both sides.
    let empty = prover::prove_bucketed_monitor(&src, &ctx, 21).expect("since == head");
    assert!(empty.absence_vrf.is_empty());
    assert!(h.monitor_ok(&empty, &id, 21));
    assert!(!h.monitor_ok(&empty, &id, 22));
    assert!(prover::prove_bucketed_monitor(&src, &ctx, 22).is_err());
}

/// The open bucket two ways. An identity with an entry IN the open bucket
/// has its bits set in the running filter: no token, the open trees are
/// walked, and the running root does not matter. An identity with no entry
/// there gets a token, and the running root is load-bearing.
#[test]
fn open_bucket_is_walked_when_the_identity_is_in_it_and_tokened_when_not() {
    let sk = common::vrf_secret();
    let inside = id_of(3);
    let outside = id_of(4);
    // inside: an entry in closed bucket 0 (leaf 4) AND in the open bucket
    // (leaf 17); outside: only leaf 6.
    let leaves: Vec<Vec<(Vec<u8>, Vec<u8>)>> = (0..21usize)
        .map(|i| {
            let mut ops = vec![filler(i)];
            match i {
                4 => ops.push((lab(&sk, &inside, 0).to_vec(), value("in-old"))),
                6 => ops.push((lab(&sk, &outside, 0).to_vec(), value("out"))),
                17 => ops.push((lab(&sk, &inside, 1).to_vec(), value("in-new"))),
                _ => {}
            }
            ops
        })
        .collect();
    let h = Hand::build(&leaves);
    let src = ForestSource::new(&h.server.forest);
    let mut bad = h.client.running_root;
    bad[0] ^= 1;

    let c_in = BucketCtx { id: inside, bucket_leaves: BL, sk: &sk };
    let proof = prover::prove_bucketed_lookup(&src, &c_in, &at(17, lab(&sk, &inside, 1))).unwrap();
    assert!(proof.absence_vrf.is_empty(), "the open bucket is the newest bucket");
    for rr in [Some(&h.client.running_root), Some(&bad)] {
        assert_eq!(h.lookup(&proof, &inside, rr), Some((value("in-new"), 17)));
    }
    // The superseded entry in bucket 0 is NOT the latest: its later-bucket
    // label is present in the open bucket.
    assert!(matches!(
        prover::prove_bucketed_lookup(&src, &c_in, &at(4, lab(&sk, &inside, 0))),
        Err(FmnError::LabelPresent)
    ));
    // Monitoring from mid-open-bucket past the entry: no token either.
    let mon = prover::prove_bucketed_monitor(&src, &c_in, 18).unwrap();
    for rr in [Some(&h.client.running_root), Some(&bad)] {
        assert!(h.monitor(&mon, &inside, 18, rr));
    }

    let c_out = BucketCtx { id: outside, bucket_leaves: BL, sk: &sk };
    let proof = prover::prove_bucketed_lookup(&src, &c_out, &at(6, lab(&sk, &outside, 0))).unwrap();
    assert_eq!(proof.absence_vrf.len(), 1);
    assert_eq!(h.lookup_ok(&proof, &outside), Some((value("out"), 6)));
    assert!(h.lookup(&proof, &outside, Some(&bad)).is_none(), "token not load-bearing");
    assert!(h.lookup(&proof, &outside, None).is_none(), "token accepted with no running root");
    // Wrong identity, tampered fields: all refused.
    assert!(h.lookup_ok(&proof, &inside).is_none());
    let mut t = proof.clone();
    t.vrf.0[5] ^= 1;
    assert!(h.lookup_ok(&t, &outside).is_none());
    let mut t = proof.clone();
    t.membership.value[0] ^= 1;
    assert!(h.lookup_ok(&t, &outside).is_none());
    let mut t = proof.clone();
    t.absence_vrf[0].0[40] ^= 1;
    assert!(h.lookup_ok(&t, &outside).is_none());
    let mut t = proof.clone();
    t.absence_vrf.clear();
    assert!(h.lookup_ok(&t, &outside).is_none());
    let mut t = proof.clone();
    t.absence_vrf.push(t.absence_vrf[0]);
    assert!(h.lookup_ok(&t, &outside).is_none());
    let mut t = proof.clone();
    let last = t.absence_script.len() - 1;
    t.absence_script[last] ^= 1;
    assert!(h.lookup_ok(&t, &outside).is_none());

    // Monitors from every boundary since (R5) for the outside identity,
    // whose only entry is at 6: 6 itself is Changed, 7 onward Unchanged.
    let p = 6u64;
    assert!(matches!(
        prover::prove_bucketed_monitor(&src, &c_out, p),
        Err(FmnError::LabelPresent)
    ));
    for since in [p + 1, BL - 1, BL, BL + 2, h.head() - 1, h.head()] {
        let mon = prover::prove_bucketed_monitor(&src, &c_out, since).expect("unchanged");
        assert!(h.monitor_ok(&mon, &outside, since), "since {since}");
        // Bound to the identity. (Not to `since` as such: a zero bit high
        // in the tree may discharge a wider range than asked, and a proof
        // that also verifies from an earlier `since` proves the stronger
        // statement — true here, since nothing lies after p.)
        if since < h.head() {
            assert!(!h.monitor_ok(&mon, &inside, since), "since {since}");
        }
        let bytes = mon.serialize();
        assert_eq!(BucketedAbsenceProof::deserialize(&bytes, 0).unwrap().0, mon);
    }
    // A never-registered identity: since = 0 covers every bucket whole.
    let ghost = id_of(99);
    let c_ghost = BucketCtx { id: ghost, bucket_leaves: BL, sk: &sk };
    let mon = prover::prove_bucketed_monitor(&src, &c_ghost, 0).expect("never registered");
    assert_eq!(mon.absence_vrf.len(), 2);
    assert!(h.monitor_ok(&mon, &ghost, 0));
    assert!(!h.monitor(&mon, &ghost, 0, Some(&bad)), "ghost token not load-bearing");
    assert!(!h.monitor_ok(&mon, &outside, 0));
}

/// A grid mismatch between the context and the source is refused before
/// anything is proven.
#[test]
fn prover_refuses_a_foreign_bucket_grid() {
    let sk = common::vrf_secret();
    let id = id_of(5);
    let h = Hand::build(&[vec![(lab(&sk, &id, 0).to_vec(), value("x"))]]);
    let src = ForestSource::new(&h.server.forest);
    let ctx = BucketCtx { id, bucket_leaves: BL * 2, sk: &sk };
    assert!(matches!(
        prover::prove_bucketed_lookup(&src, &ctx, &at(0, lab(&sk, &id, 0))),
        Err(FmnError::ParamMismatch)
    ));
    assert!(matches!(prover::prove_bucketed_monitor(&src, &ctx, 0), Err(FmnError::ParamMismatch)));
}

// ---------------------------------------------------------------------------
// Store-backed: disk prover vs in-RAM prover, anchored client verifiers
// ---------------------------------------------------------------------------

/// Eight leaves per bucket for the store fixture: the 41-commit fixture
/// spans six buckets, and identities updated in consecutive commits get
/// several entries under one label in one bucket.
///
/// Eight and not four because `bucket_leaves` also fixes which nodes carry a
/// filter, and a tier floor may not sit above bucket height. The lifted-band
/// config below stores metas from level 2 up, which four-leaf buckets
/// (height 2) could not host a dense band above.
const SL: u64 = 8;

fn store_dir(name: &str) -> PathBuf {
    common::scratch_dir("test-bucketed", name)
}

fn configs() -> Vec<(&'static str, StoreConfig)> {
    vec![
        (
            "min0-tops",
            common::store_config(M, K, LAM)
                .with_bucket_leaves(SL)
                .with_trie_top_depth(3)
                .with_tiers(TierPolicy::full_coverage(0, 3, 3)),
        ),
        (
            "min2-tiers",
            common::store_config(M, K, LAM)
                .with_bucket_leaves(SL)
                .with_min_meta_level(2)
                .with_tiers(TierPolicy::full_coverage(2, 3, 3)),
        ),
    ]
}

fn sid(i: usize) -> Vec<u8> {
    format!("I{i:015}").into_bytes()
}

fn svalue(e: usize, i: usize) -> Vec<u8> {
    format!("V-e{e:06}-i{i:06}-{:014}", 0).into_bytes()
}

/// FORTY-ONE commits, not forty: `41 % SL == 1`, so the head sits one leaf
/// into a bucket and the open bucket is never empty (the boundary case has
/// its own test). 1–5 ops each over 12 identities, several updated in
/// consecutive commits; a commit may name one identity twice (R4: the last
/// write wins).
const N_COMMITS: usize = 41;

fn commits() -> Vec<Vec<(Vec<u8>, Vec<u8>)>> {
    (0..N_COMMITS)
        .map(|e| {
            let r = blake3::hash(format!("vl-{e}").as_bytes());
            let n = 1 + (r.as_bytes()[0] % 5) as usize;
            (0..n)
                .map(|i| {
                    let pick = if e < 12 && i == 0 { e } else { (r.as_bytes()[1 + i] % 12) as usize };
                    (sid(pick), svalue(e, i))
                })
                .collect()
        })
        .collect()
}

struct Fixture {
    pipeline: StorePipeline,
    oracle: Oracle,
    client: KTClient,
    ids: Vec<Vec<u8>>,
}

fn build_n(dir: &PathBuf, cfg: StoreConfig, n: usize) -> Fixture {
    let mut pipeline = StorePipeline::open(dir, cfg.clone()).expect("open");
    let mut oracle = Oracle::new(&cfg);
    let mut client = KTClient::new(M, K, LAM, cfg.max_entries_per_leaf, cfg.bucket_leaves);
    for (e, ops) in commits().iter().take(n).enumerate() {
        let entries: Vec<(&[u8], &[u8])> =
            ops.iter().map(|(l, v)| (l.as_slice(), v.as_slice())).collect();
        let bundle = pipeline.commit_epoch(&entries, e as u64).expect("commit");
        oracle.add_epoch_bytes(&entries);
        assert!(client.update_from_epoch(&bundle), "audit epoch {e}");
    }
    assert_eq!(pipeline.server.forest.forest_root(), oracle.forest.forest_root());
    Fixture { pipeline, oracle, client, ids: (0..12).map(sid).collect() }
}

fn sctx<'a>(id: &[u8], sk: &'a vrf::SecretKey) -> BucketCtx<'a> {
    BucketCtx { id: id.try_into().expect("16-byte id"), bucket_leaves: SL, sk }
}

#[test]
fn bucketed_lookups_are_byte_identical_verify_and_reject_tampering() {
    for (tag, cfg) in configs() {
        let dir = store_dir(&format!("lookup-{tag}"));
        let mut f = build_n(&dir, cfg, N_COMMITS);
        let sk = common::vrf_secret();
        let pk = sk.public_key();
        let head = f.pipeline.leaf_log().len();
        let _ = f.oracle.forest.forest_root(); // drain before the immutable borrow
        let forest = ForestSource::new(&f.oracle.forest);
        let disk = DiskSource::new(&f.pipeline).expect("disk source");
        let roots: Vec<[u8; 32]> = f.client.tree_summaries.iter().map(|t| t.tree_hash).collect();
        let running = f.client.running_root;
        let mut repeated_in_bucket = 0usize;
        for id in &f.ids {
            let chain = f.oracle.ledger.chain(id).to_vec();
            let want = chain.last().expect("registered").clone();
            let latest = disk.latest_entry(id).expect("lookup").expect("registered");
            assert_eq!((latest.leaf, latest.label), (want.leaf, want.label), "{tag}");

            let c = sctx(id, &sk);
            let proof = prover::prove_bucketed_lookup(&disk, &c, &latest.locator()).expect("disk");
            let native =
                prover::prove_bucketed_lookup(&forest, &c, &latest.locator()).expect("forest");
            assert_eq!(proof.serialize(), native.serialize(), "proof bytes differ ({tag})");
            assert_eq!(proof.claimed_position(head), Some(want.leaf));
            assert_eq!(proof.absence_vrf.len() as u64, (head - 1) / SL - want.leaf / SL);

            // Wire round trip, then the anchored verifier.
            let bytes = proof.serialize();
            let (back, off) = BucketedLookupProof::deserialize(&bytes, 0, SL).expect("decodes");
            assert_eq!((back, off), (proof.clone(), bytes.len()));
            assert_eq!(
                f.client.verify_bucketed_lookup_bytes(id, &proof, &pk, SL),
                Some((want.value.clone(), want.leaf)),
                "anchored lookup for {id:?} ({tag})"
            );
            // The client refuses a grid other than its own.
            assert!(f.client.verify_bucketed_lookup_bytes(id, &proof, &pk, SL * 2).is_none());
            let id16: [u8; 16] = id.as_slice().try_into().unwrap();
            let verify = |p: &BucketedLookupProof, who: &[u8; 16]| {
                verify_bucketed_lookup(p, who, &pk, SL, &roots, head, Some(&running), M, K, LAM)
            };
            assert!(verify(&proof, &id16).is_some());
            let mut other = id16;
            other[15] ^= 1;
            assert!(verify(&proof, &other).is_none(), "wrong identity accepted ({tag})");

            // Every field is load-bearing.
            let mut bad = proof.clone();
            bad.vrf.0[0] ^= 1;
            assert!(verify(&bad, &id16).is_none(), "tampered VRF accepted ({tag})");
            let mut bad = proof.clone();
            bad.membership.value[0] ^= 1;
            assert!(verify(&bad, &id16).is_none(), "tampered value accepted ({tag})");
            let mut bad = proof.clone();
            bad.membership.key[0] ^= 1;
            assert!(verify(&bad, &id16).is_none(), "tampered key accepted ({tag})");
            for i in 0..proof.absence_vrf.len() {
                let mut bad = proof.clone();
                bad.absence_vrf[i].0[40] ^= 1;
                assert!(verify(&bad, &id16).is_none(), "tampered absence VRF accepted ({tag})");
            }
            if !proof.absence_vrf.is_empty() {
                let mut bad = proof.clone();
                bad.absence_vrf.pop();
                assert!(verify(&bad, &id16).is_none(), "short absence set accepted ({tag})");
            }
            let mut bad = proof.clone();
            bad.absence_vrf.push(proof.vrf);
            assert!(verify(&bad, &id16).is_none(), "long absence set accepted ({tag})");
            let mut bad = proof.clone();
            let last = bad.absence_script.len() - 1;
            bad.absence_script[last] ^= 1;
            assert!(verify(&bad, &id16).is_none(), "tampered script accepted ({tag})");
            for cut in 0..bytes.len() {
                assert!(BucketedLookupProof::deserialize(&bytes[..cut], 0, SL).is_err());
            }

            // Every superseded entry is unprovable: its own label is present
            // later in its bucket, or a later bucket's label is present.
            for old in &chain[..chain.len() - 1] {
                if old.leaf / SL == want.leaf / SL {
                    repeated_in_bucket += 1;
                }
                let at = EntryLocator { pos: 0, leaf: old.leaf, label: old.label };
                assert!(
                    matches!(
                        prover::prove_bucketed_lookup(&forest, &c, &at),
                        Err(FmnError::LabelPresent)
                    ),
                    "superseded entry at {} of {id:?} proved latest ({tag})",
                    old.leaf
                );
            }
        }
        assert!(repeated_in_bucket >= 3, "too few same-bucket updates ({repeated_in_bucket})");
    }
}

/// Monitors from every interesting `since`, byte-identical across provers;
/// an overwrite is caught from the owner's `p + 1`.
#[test]
fn bucketed_monitors_cover_since_onward_and_catch_an_overwrite() {
    for (tag, cfg) in configs() {
        let dir = store_dir(&format!("monitor-{tag}"));
        let mut f = build_n(&dir, cfg, N_COMMITS);
        let sk = common::vrf_secret();
        let pk = sk.public_key();
        let head = f.pipeline.leaf_log().len();
        let _ = f.oracle.forest.forest_root();
        let forest = ForestSource::new(&f.oracle.forest);
        let disk = DiskSource::new(&f.pipeline).expect("disk source");
        for id in &f.ids {
            let p = f.oracle.ledger.latest(id).unwrap().leaf;
            let c = sctx(id, &sk);
            let bucket_start = p / SL * SL;
            for since in [0, bucket_start, p, p + 1, (p + 1) / SL * SL + SL, head - 1, head] {
                if since > head {
                    continue;
                }
                let got = prover::prove_bucketed_monitor(&disk, &c, since);
                if since <= p {
                    assert!(matches!(got, Err(FmnError::LabelPresent)), "since {since} ≤ p {p}");
                    continue;
                }
                let proof = got.expect("disk monitor");
                let native = prover::prove_bucketed_monitor(&forest, &c, since).expect("forest");
                assert_eq!(proof.serialize(), native.serialize(), "monitor bytes ({tag})");
                let (back, _) = BucketedAbsenceProof::deserialize(&proof.serialize(), 0).unwrap();
                assert_eq!(back, proof);
                assert!(
                    f.client.verify_bucketed_monitor_bytes(id, since, &proof, &pk, SL),
                    "anchored monitor since {since} for {id:?} ({tag})"
                );
                assert!(!f.client.verify_bucketed_monitor_bytes(id, since, &proof, &pk, SL * 2));
                if let Some(pi) = proof.absence_vrf.first() {
                    let mut bad = proof.clone();
                    bad.absence_vrf[0] = vrf::Proof({
                        let mut b = pi.0;
                        b[3] ^= 1;
                        b
                    });
                    assert!(!f.client.verify_bucketed_monitor_bytes(id, since, &bad, &pk, SL));
                }
            }
        }
        // A never-registered identity: unchanged from 0, over every bucket.
        let ghost = sid(999);
        let c = sctx(&ghost, &sk);
        let proof = prover::prove_bucketed_monitor(&disk, &c, 0).expect("never registered");
        assert_eq!(proof.absence_vrf.len() as u64, (head - 1) / SL + 1);
        assert!(f.client.verify_bucketed_monitor_bytes(&ghost, 0, &proof, &pk, SL));
        assert!(!f.client.verify_bucketed_monitor_bytes(&f.ids[0], 0, &proof, &pk, SL));

        // The owner of `ids[3]` confirmed p and monitors from p + 1. The
        // identity is overwritten: from p + 1 there is now an entry, so no
        // "unchanged" proof exists, and the change notice is the new entry
        // at a position ≥ p + 1 with a value the owner did not submit.
        let victim = f.ids[3].clone();
        let mine = f.oracle.ledger.latest(&victim).unwrap().clone();
        let hijack: Vec<(&[u8], &[u8])> =
            vec![(victim.as_slice(), b"V-hijacked-value-000000000000000")];
        drop(disk);
        drop(forest);
        let bundle = f.pipeline.commit_epoch(&hijack, 99).expect("hijack commit");
        f.oracle.add_epoch_bytes(&hijack);
        assert!(f.client.update_from_epoch(&bundle));
        let new_leaf = f.pipeline.leaf_log().len() - 1;
        let disk = DiskSource::new(&f.pipeline).expect("disk source");
        let c = sctx(&victim, &sk);
        assert!(matches!(
            prover::prove_bucketed_monitor(&disk, &c, mine.leaf + 1),
            Err(FmnError::LabelPresent)
        ));
        let vacuous =
            prover::prove_bucketed_monitor(&disk, &c, new_leaf + 1).expect("since == head");
        assert!(f.client.verify_bucketed_monitor_bytes(&victim, new_leaf + 1, &vacuous, &pk, SL));
        let latest = disk.latest_entry(&victim).expect("lookup").expect("present");
        let proof = prover::prove_bucketed_lookup(&disk, &c, &latest.locator()).expect("lookup");
        let (value, pos) =
            f.client.verify_bucketed_lookup_bytes(&victim, &proof, &pk, SL).expect("verifies");
        assert_eq!((value.as_slice(), pos), (hijack[0].1, new_leaf));
        assert!(pos > mine.leaf && value != mine.value, "the owner sees a hijack ({tag})");
    }
}

/// The running-filter token is load-bearing exactly when it is emitted: an
/// identity whose newest entry is NOT in the open bucket gets a token (the
/// open bucket's later-bucket label is discharged by the running filter),
/// so a foreign running root breaks its proof; an identity with an entry IN
/// the open bucket gets none, so the running root is irrelevant to it.
#[test]
fn running_token_is_load_bearing_exactly_when_emitted() {
    for (tag, cfg) in configs() {
        let dir = store_dir(&format!("runtoken-{tag}"));
        let mut f = build_n(&dir, cfg, N_COMMITS);
        let sk = common::vrf_secret();
        let pk = sk.public_key();
        let head = f.pipeline.leaf_log().len();
        assert_ne!(head % SL, 0, "the head must sit inside a bucket ({tag})");
        let roots: Vec<[u8; 32]> = f.client.tree_summaries.iter().map(|t| t.tree_hash).collect();
        let good = f.client.running_root;
        let mut bad = good;
        bad[0] ^= 1;
        let _ = f.oracle.forest.forest_root();
        assert_eq!(f.oracle.forest.running_root_uncached(), good, "server/auditor disagree");
        let disk = DiskSource::new(&f.pipeline).expect("disk source");
        let open_start = head / SL * SL;
        let (mut tokened, mut walked) = (0usize, 0usize);
        for id in &f.ids {
            let id16: [u8; 16] = id.as_slice().try_into().unwrap();
            let latest = disk.latest_entry(id).expect("lookup").expect("registered");
            let proof =
                prover::prove_bucketed_lookup(&disk, &sctx(id, &sk), &latest.locator()).unwrap();
            let v = |rr| verify_bucketed_lookup(&proof, &id16, &pk, SL, &roots, head, rr, M, K, LAM);
            assert!(v(Some(&good)).is_some(), "{id:?} ({tag})");
            if latest.leaf >= open_start {
                assert!(v(Some(&bad)).is_some(), "no token, yet the running root mattered");
                walked += 1;
            } else {
                assert!(v(Some(&bad)).is_none(), "token not load-bearing for {id:?} ({tag})");
                assert!(v(None).is_none(), "token accepted with no running root ({tag})");
                tokened += 1;
            }
        }
        assert!(tokened > 0 && walked > 0, "fixture exercises {tokened} tokened / {walked} walked");
    }
}

/// With the head ON a bucket boundary the open bucket is empty: no token,
/// and nothing depends on `running_root`.
#[test]
fn head_on_a_bucket_boundary_emits_no_running_token() {
    let n = (N_COMMITS / SL as usize) * SL as usize;
    for (tag, cfg) in configs() {
        let dir = store_dir(&format!("boundary-{tag}"));
        let f = build_n(&dir, cfg, n);
        let sk = common::vrf_secret();
        let pk = sk.public_key();
        let head = f.pipeline.leaf_log().len();
        assert_eq!(head % SL, 0);
        assert_eq!(
            f.client.running_root,
            merkle_bloom::key_transparency::empty_running_root(M, K, LAM),
            "an empty open bucket commits the empty running filter ({tag})"
        );
        let roots: Vec<[u8; 32]> = f.client.tree_summaries.iter().map(|t| t.tree_hash).collect();
        let mut bad = f.client.running_root;
        bad[0] ^= 1;
        let disk = DiskSource::new(&f.pipeline).expect("disk source");
        for id in &f.ids {
            let id16: [u8; 16] = id.as_slice().try_into().unwrap();
            let c = sctx(id, &sk);
            let latest = disk.latest_entry(id).expect("lookup").expect("registered");
            let proof = prover::prove_bucketed_lookup(&disk, &c, &latest.locator()).unwrap();
            let mon = prover::prove_bucketed_monitor(&disk, &c, latest.leaf + 1).unwrap();
            for rr in [Some(&f.client.running_root), Some(&bad), None] {
                assert!(
                    verify_bucketed_lookup(&proof, &id16, &pk, SL, &roots, head, rr, M, K, LAM)
                        .is_some(),
                    "boundary lookup depends on {rr:?} ({tag})"
                );
                assert!(
                    verify_bucketed_monitor(
                        &mon, &id16, &pk, SL, latest.leaf + 1, &roots, head, rr, M, K, LAM
                    ),
                    "boundary monitor depends on {rr:?} ({tag})"
                );
            }
        }
    }
}
