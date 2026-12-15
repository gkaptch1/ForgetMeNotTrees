//! The in-process service layer, differentially tested.
//!
//! Every response the service produces is checked three ways:
//!
//! 1. **byte-identity** against the native `FMNForest` prover on an
//!    oracle `KTServer` fed the same ops (the proof formats are frozen —
//!    the service must not perturb a single byte);
//! 2. **wire round-trip**: encode → decode → re-encode is byte-identical,
//!    and the decoded message verifies exactly like the original;
//! 3. **anchored verification** by a `KTClient` whose state advances ONLY
//!    by auditing epoch bundles fetched from the service — the client
//!    never takes a root from a query response.
//!
//! Labels here are raw 16-byte values that are deliberately NOT valid
//! UTF-8, which is the case the byte-label client API exists for.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use common::{Oracle, RefVerify};
use merkle_bloom::bucketed::{BucketedAbsenceProof, BucketedLookupProof};
use merkle_bloom::key_transparency::KTClient;
use merkle_bloom::server::prover::{self, BucketCtx, EntryLocator, ForestSource};
use merkle_bloom::server::service::{KtService, ServiceError};
use merkle_bloom::server::wire::{
    decode, encode, BundlesResponse, Head, LookupResponse, MonitorResponse, SnapshotResponse,
    UpdateRequest,
};
use merkle_bloom::store::epoch_log::deserialize_bundle;
use merkle_bloom::store::{StoreConfig, StorePipeline, TierPolicy};

const M: u32 = 14;
const K: u32 = 2;
const LAM: u32 = 256;
/// Entries per leaf — pinned small-but-multi so the service fixture
/// keeps a forest deep enough for its band floor of 3, and so lookups
/// resolve an entry position to a leaf position rather than the two
/// being the same number.
const CAP: u32 = 3;
/// Leaves per label bucket: 64, which is bucket height 6 — exactly the
/// top of `rich_config`'s tier stack.
///
/// `bucket_leaves` is ONE number doing two jobs: it is the label grid AND
/// the height above which nodes carry no filter. This file wants a deep
/// tier stack (band floor 3, dense band at 6) so service queries hit every
/// `DiskSource` dispatch path, and a tier only exists at or below bucket
/// height — so the grid has to reach level 6. The fixture's ~90 leaves then
/// span two buckets, which still gives identities updated across the run
/// several entries under one label inside one.
const L: u64 = 64;

mod common;

fn test_dir(name: &str) -> PathBuf {
    common::scratch_dir("test-service", name)
}

/// min3 + full tiers — the store shape with manifest tail trees, run
/// lists, EF anchors, chunk caches and a dense band, so service queries
/// exercise every tier-dispatch path in `DiskSource`.
fn rich_config() -> StoreConfig {
    common::store_config(M, K, LAM)
        .with_max_entries_per_leaf(CAP)
        .with_bucket_leaves(L)
        .with_min_meta_level(3)
        .with_tiers(TierPolicy::full_coverage(3, 6, 3))
}

/// A 16-byte label whose leading byte is outside ASCII: the raw-bytes
/// design point, not text.
fn label_of(id: usize) -> Vec<u8> {
    let mut l = vec![0x80 | (id % 64) as u8];
    l.extend_from_slice(&blake3::hash(format!("svc-label-{id}").as_bytes()).as_bytes()[..15]);
    assert_eq!(l.len(), 16);
    assert!(String::from_utf8(l.clone()).is_err(), "label must not be UTF-8");
    l
}

fn value_of(epoch: usize, id: usize) -> Vec<u8> {
    blake3::hash(format!("svc-value-{epoch}-{id}").as_bytes())
        .as_bytes()
        .to_vec()
}

/// Ops for one epoch: a mix of fresh labels and updates to existing ones,
/// with intra-epoch duplicates so the dedupe rule is exercised.
fn epoch_ops(epoch: usize, n_ops: usize, n_labels: &mut usize) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut ops = Vec::with_capacity(n_ops);
    for i in 0..n_ops {
        let r = blake3::hash(format!("svc-op-{epoch}-{i}").as_bytes()).as_bytes()[0] as usize;
        let id = if *n_labels > 4 && r % 10 < 6 {
            r % *n_labels
        } else {
            *n_labels += 1;
            *n_labels - 1
        };
        ops.push((label_of(id), value_of(epoch, i)));
    }
    ops
}

/// Service + oracle + audited client, driven in lockstep.
struct Harness {
    service: KtService,
    oracle: Oracle,
    client: KTClient,
    /// Latest committed `(value, entry_epoch)` per label.
    latest: HashMap<Vec<u8>, (Vec<u8>, u64)>,
    labels: Vec<Vec<u8>>,
}

impl Harness {
    fn build(dir: &Path) -> Harness {
        let mut h = Harness {
            service: KtService::open(dir, rich_config()).expect("open service"),
            oracle: Oracle::new(&rich_config()),
            client: KTClient::new(M, K, LAM, CAP, L),
            latest: HashMap::new(),
            labels: Vec::new(),
        };
        let sizes = [40usize, 3, 25, 48, 1, 30, 7, 40, 2, 25, 11];
        let mut n_labels = 0usize;
        let mut n_epochs = 0u64;
        // One commit is one leaf: each logical epoch's ops commit in
        // cap-sized chunks.
        for (e, ops) in sizes
            .iter()
            .enumerate()
            .flat_map(|(e, &n_ops)| {
                common::chunk_for_cap(&epoch_ops(e, n_ops, &mut n_labels), CAP)
                    .into_iter()
                    .map(move |ops| (e, ops))
            })
            .collect::<Vec<_>>()
        {
            // Alternate the two ingest paths: queued (the 202 API) and
            // direct batch commit (bulk / loadgen).
            let info = if e % 2 == 0 {
                for (label, value) in &ops {
                    h.service.submit(label, value).expect("submit");
                }
                assert_eq!(h.service.queue_depth(), ops.len() as u64);
                h.service
                    .commit_pending(e as u64)
                    .expect("commit")
                    .expect("queue was not empty")
            } else {
                h.service.commit_epoch(&ops, e as u64).expect("commit")
            };
            n_epochs += 1;
            assert_eq!(h.service.queue_depth(), 0);
            assert_eq!(info.n_submitted, ops.len() as u64);
            assert_eq!(info.epoch, n_epochs);

            let entries: Vec<(&[u8], &[u8])> =
                ops.iter().map(|(l, v)| (l.as_slice(), v.as_slice())).collect();
            h.oracle.add_epoch_bytes(&entries);
            for (label, value) in &ops {
                h.latest.insert(label.clone(), (value.clone(), n_epochs));
            }

            h.catch_up_client();
            let head = h.service.head();
            assert_eq!(head.epoch, n_epochs);
            assert_eq!(head.root, h.oracle.forest.forest_root(), "epoch {e} root");
            assert_eq!(h.client.current_root, Some(head.root), "epoch {e} audited root");
            assert_eq!(info.root, head.root);
            assert_eq!(info.n_leaves, head.n_leaves);
        }
        h.labels = (0..n_labels).map(label_of).collect();
        h
    }

    /// The VRF public key the store's labels verify under.
    fn pk(&self) -> merkle_bloom::vrf::PublicKey {
        common::vrf_secret().public_key()
    }

    /// The native prover's lookup for an identity's newest entry, as the
    /// ledger derived it.
    fn native_lookup(&mut self, id: &[u8]) -> BucketedLookupProof {
        let last = self.oracle.ledger.latest(id).expect("registered").clone();
        let at = EntryLocator { pos: 0, leaf: last.leaf, label: last.label };
        let sk = common::vrf_secret();
        let ctx = BucketCtx { id: id.try_into().unwrap(), bucket_leaves: L, sk: &sk };
        let _ = self.oracle.forest.forest_root();
        let src = ForestSource::new(&self.oracle.forest);
        prover::prove_bucketed_lookup(&src, &ctx, &at).expect("native lookup")
    }

    /// The native prover's monitor for an identity from position `since`.
    fn native_monitor(&mut self, id: &[u8], since: u64) -> BucketedAbsenceProof {
        let sk = common::vrf_secret();
        let ctx = BucketCtx { id: id.try_into().unwrap(), bucket_leaves: L, sk: &sk };
        let _ = self.oracle.forest.forest_root();
        let src = ForestSource::new(&self.oracle.forest);
        prover::prove_bucketed_monitor(&src, &ctx, since).expect("native monitor")
    }

    /// Advance the client to the service's head using only audited epoch
    /// bundles, fetched through the wire codec.
    fn catch_up_client(&mut self) {
        let head = self.service.head();
        while self.client.current_epoch < head.epoch {
            let from = self.client.current_epoch + 1;
            let resp = self.service.bundles(from, head.epoch).expect("bundles");
            let resp: BundlesResponse =
                decode(&encode(&resp).expect("encode bundles"), L).expect("decode bundles");
            assert!(!resp.bundles.is_empty(), "no bundles for {from}..{}", head.epoch);
            for (epoch, blob) in &resp.bundles {
                let bundle = deserialize_bundle(blob).expect("bundle decodes");
                assert_eq!(bundle.epoch, *epoch);
                assert!(
                    self.client.update_from_epoch(&bundle),
                    "client rejected audited bundle for epoch {epoch}"
                );
            }
        }
    }
}

/// Encode → decode → re-encode must be byte-identical, and the decoded
/// message must equal the original.
fn wire_round_trip<T>(msg: &T) -> T
where
    T: merkle_bloom::server::wire::Wire + PartialEq + std::fmt::Debug,
{
    let bytes = encode(msg).expect("encode");
    let back: T = decode(&bytes, L).expect("decode");
    assert_eq!(&back, msg, "wire round-trip changed the message");
    assert_eq!(encode(&back).expect("re-encode"), bytes, "re-encode differs");
    back
}

#[test]
fn service_answers_match_the_oracle_and_verify_anchored() {
    let dir = test_dir("answers");
    let mut h = Harness::build(&dir);
    let head = h.service.head();

    // Sample present labels across the label space (old leaves first —
    // they take the deepest absence scripts).
    let sample: Vec<Vec<u8>> = h
        .labels
        .iter()
        .step_by(5)
        .chain(h.labels.iter().rev().take(3))
        .cloned()
        .collect();
    assert!(sample.len() >= 8, "sample too small");

    let pk = h.pk();
    for label in &sample {
        let (want_value, want_epoch) =
            h.latest.get(label).cloned().expect("sampled label is present");
        let (want_value, want_epoch) = (&want_value, &want_epoch);
        // The entry's 0-based leaf position.
        let p = *want_epoch - 1;

        // ---- lookup -------------------------------------------------
        let resp = h.service.lookup(label).expect("lookup");
        let resp: LookupResponse = wire_round_trip(&resp);
        assert_eq!(&resp.id, label);
        assert_eq!(&resp.value, want_value);
        assert_eq!(resp.head_epoch, head.epoch);
        assert_eq!(resp.proof.claimed_position(head.epoch), Some(p));

        // The proof is the native prover's for the ledger's newest entry,
        // and it verifies anchored.
        let native = h.native_lookup(label);
        assert_eq!(
            resp.proof.serialize(),
            native.serialize(),
            "service lookup diverged from the native prover"
        );
        assert_eq!(
            h.client.verify_bucketed_lookup_bytes(label, &resp.proof, &pk, L),
            Some((want_value.clone(), p)),
            "anchored lookup failed"
        );
        // Bound to the identity: another identity cannot claim the proof.
        assert!(h
            .client
            .verify_bucketed_lookup_bytes(&label_of(999_999), &resp.proof, &pk, L)
            .is_none());

        // ---- monitor from p + 1 (the owner's confirmed mark) ---------
        let mon = h
            .service
            .monitor(label, p + 1)
            .expect("monitor")
            .unchanged()
            .expect("nothing at or past p + 1");
        let mon: MonitorResponse = wire_round_trip(&mon);
        assert_eq!(&mon.id, label);
        assert_eq!(mon.since, p + 1);
        let native_mon = h.native_monitor(label, p + 1);
        assert_eq!(
            mon.proof.serialize(),
            native_mon.serialize(),
            "service monitoring proof diverged from the native prover"
        );
        assert!(
            h.client.verify_bucketed_monitor_bytes(label, p + 1, &mon.proof, &pk, L),
            "anchored monitor failed"
        );
        // The bound is a verification parameter: a walk that proved labels
        // absent is not the all-covers script of an empty range.
        if !mon.proof.absence_vrf.is_empty() {
            assert!(
                !h.client.verify_bucketed_monitor_bytes(label, head.epoch, &mon.proof, &pk, L),
                "a script built for one bound verified as an empty-range one"
            );
            assert!(
                !h.client.verify_bucketed_monitor_bytes(&label_of(999_998), p + 1, &mon.proof, &pk, L),
                "absence proof for another identity accepted"
            );
        }

        // ---- monitor from the head: vacuous, and still a proof --------
        if p + 1 < head.epoch {
            let mon = h
                .service
                .monitor(label, head.epoch)
                .expect("monitor at head")
                .unchanged()
                .expect("an entry below the bound is not a change");
            let native = h.native_monitor(label, head.epoch);
            assert_eq!(mon.proof.serialize(), native.serialize());
            assert!(mon.proof.absence_vrf.is_empty());
            assert!(h.client.verify_bucketed_monitor_bytes(label, head.epoch, &mon.proof, &pk, L));
        }
        // ---- monitor from at or below p: the entry IS the change ------
        for since in [p, p / L * L, 0] {
            let changed = h
                .service
                .monitor(label, since)
                .expect("monitor")
                .changed()
                .expect("an entry at or past the bound is a change");
            assert_eq!(changed.proof.serialize(), resp.proof.serialize());
            assert_eq!(
                h.client.verify_bucketed_lookup_bytes(label, &changed.proof, &pk, L),
                Some((want_value.clone(), p))
            );
        }
    }
}

#[test]
fn absent_labels_and_bad_requests() {
    let dir = test_dir("absent");
    let mut h = Harness::build(&dir);

    let absent = label_of(900_001);
    assert!(matches!(h.service.lookup(&absent), Err(ServiceError::NotFound)));

    // Monitoring an absent identity is answerable, and it must verify at
    // any since-bound; from 0 it is the proven form of "never registered".
    let pk = h.pk();
    let head = h.service.head().epoch;
    for since in [0u64, 3, L, head - 1, head] {
        let mon = h
            .service
            .monitor(&absent, since)
            .expect("monitor absent")
            .unchanged()
            .expect("an absent label never changed");
        let mon: MonitorResponse = wire_round_trip(&mon);
        assert_eq!(mon.since, since);
        let native = h.native_monitor(&absent, since);
        assert_eq!(mon.proof.serialize(), native.serialize());
        assert!(
            h.client.verify_bucketed_monitor_bytes(&absent, since, &mon.proof, &pk, L),
            "absent-label monitoring failed to verify at since={since}"
        );
    }
    // Past the head there is nothing to state: refused, not vacuous.
    assert!(matches!(h.service.monitor(&absent, head + 1), Err(ServiceError::BadRequest(_))));

    // Size rules (the fixed-record design point).
    assert!(matches!(h.service.lookup(b"short"), Err(ServiceError::BadRequest(_))));
    assert!(matches!(h.service.monitor(b"short", 0), Err(ServiceError::BadRequest(_))));
    // A label with a newer entry cannot be proved absent — the honest
    // answer is the change itself, with its proof.
    let (changed_label, (value, epoch)) = h
        .latest
        .iter()
        .find(|(_, (_, e))| *e > 1)
        .map(|(l, ve)| (l.clone(), ve.clone()))
        .expect("some label was updated after epoch 1");
    let changed = h
        .service
        .monitor(&changed_label, epoch - 1)
        .expect("monitor")
        .changed()
        .expect("an entry at the bound is a change");
    assert_eq!(changed.id, changed_label);
    assert_eq!(changed.value, value);
    assert_eq!(
        h.client.verify_bucketed_lookup_bytes(&changed_label, &changed.proof, &pk, L),
        Some((value.clone(), epoch - 1))
    );
    assert!(matches!(
        h.service.submit(b"short", &value_of(0, 0)),
        Err(ServiceError::BadRequest(_))
    ));
    assert!(matches!(
        h.service.submit(&label_of(1), b"short value"),
        Err(ServiceError::BadRequest(_))
    ));
    assert_eq!(h.service.queue_depth(), 0, "rejected updates must not queue");
    assert!(h.service.commit_pending(99).expect("empty tick").is_none());

    // Epoch ranges.
    assert!(matches!(h.service.bundles(5, 4), Err(ServiceError::BadRequest(_))));
    let past_head = h.service.bundles(h.service.head().epoch + 1, u64::MAX).expect("beyond head");
    assert!(past_head.bundles.is_empty());
}

/// Exhaustive single-bit mutation of a response. Two properties:
///
/// - **no panic**: proof bytes are hostile input, so a malformed one must
///   be a rejected proof, not a crashed client (`proof_start_height` and
///   the multi-proof slot heights are unvalidated wire integers — see the
///   hardening tests in `bloom.rs`);
/// - **answer-invariance**: any mutation that still verifies must not have
///   changed the answer. Bit-identity is deliberately NOT claimed: a
///   chunk proof's `i_am_left` flags are free where both children hash
///   equal (adjacent all-zero subtrees), and `proof_start_height` is
///   ignored when the proof carries explicit chunk bytes. Neither can
///   move the reconstructed root, which is what binds the answer.
#[test]
fn mutated_responses_never_panic_and_never_change_the_answer() {
    let dir = test_dir("tamper");
    let h = Harness::build(&dir);
    let label = h.labels[3].clone();
    let (_value, epoch) = h.latest.get(&label).expect("present").clone();

    let pk = h.pk();
    // The harness's head must sit inside a bucket, so the absence scripts in
    // these responses carry a running-filter token and the sweep below
    // mutates it along with everything else. On a bucket boundary there is no
    // token and that whole grammar would go untested here.
    let head = h.client.tree_summaries.iter().map(|ts| ts.size as u64).sum::<u64>();
    assert_ne!(head % L, 0, "harness head is bucket-aligned: no RUN token to mutate");
    let lookup = h.service.lookup(&label).expect("lookup");
    // From the position after the entry: unchanged.
    let mon = h
        .service
        .monitor(&label, epoch)
        .expect("monitor")
        .unchanged()
        .expect("nothing at or past the position after the entry");
    let silence = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));

    // Failures are collected, not asserted in place: the panic hook is
    // muted here, so an assertion inside the loop would report nothing.
    let mut panics: Vec<(&str, usize, u32)> = Vec::new();
    let mut changed: Vec<(&str, usize, u32, String)> = Vec::new();
    let mut verified = 0usize;

    let good = encode(&lookup).expect("encode lookup");
    for i in 0..good.len() {
        for bit in 0..8u32 {
            let mut bad = good.clone();
            bad[i] ^= 1 << bit;
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let msg = decode::<LookupResponse>(&bad, L).ok()?;
                // Client discipline: the echoed identity is checked
                // against what was asked, and the query's own identity —
                // not the response's — goes into the verifier, which
                // must then prove exactly the value the response names.
                let ok = msg.id == label
                    && h.client
                        .verify_bucketed_lookup_bytes(&label, &msg.proof, &pk, L)
                        .is_some_and(|(v, _)| v == msg.value);
                Some((ok, msg))
            }));
            match outcome {
                Err(_) => panics.push(("lookup", i, bit)),
                Ok(Some((true, msg))) => {
                    verified += 1;
                    if msg.value != lookup.value {
                        changed.push(("lookup", i, bit, "value".into()));
                    }
                    let (m, m0) = (&msg.proof.membership, &lookup.proof.membership);
                    if msg.proof.vrf != lookup.proof.vrf
                        || m.key != m0.key
                        || m.value != m0.value
                        || m.path != m0.path
                    {
                        changed.push(("lookup", i, bit, "membership".into()));
                    }
                    if msg.proof.absence_vrf != lookup.proof.absence_vrf {
                        changed.push(("lookup", i, bit, "absence vrf".into()));
                    }
                }
                Ok(_) => {}
            }
        }
    }

    let good = encode(&mon).expect("encode monitor");
    for i in 0..good.len() {
        for bit in 0..8u32 {
            let mut bad = good.clone();
            bad[i] ^= 1 << bit;
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let msg = decode::<MonitorResponse>(&bad, L).ok()?;
                // Same discipline: the bound and the identity handed to
                // the verifier are the client's, and the echoes must match.
                let ok = msg.id == label
                    && msg.since == epoch
                    && h.client.verify_bucketed_monitor_bytes(&label, epoch, &msg.proof, &pk, L);
                Some((ok, msg))
            }));
            match outcome {
                Err(_) => panics.push(("monitor", i, bit)),
                Ok(Some((true, msg))) => {
                    // Whatever survived must still answer this question:
                    // the VRF proofs fix which labels were walked.
                    if msg.proof.absence_vrf != mon.proof.absence_vrf {
                        changed.push(("monitor", i, bit, "absence vrf".into()));
                    }
                }
                Ok(_) => {}
            }
        }
    }
    std::panic::set_hook(silence);

    assert!(panics.is_empty(), "verifier panicked on mutations: {panics:?}");
    assert!(changed.is_empty(), "mutations changed a verified answer: {changed:?}");
    assert!(verified > 0, "no mutation even reached the verifier");

    // The since-bound is a verification parameter, not proof content: the
    // verifier decides from position which nodes may be bare, so a script
    // answers exactly the bound it was built for.
    assert!(h.client.verify_bucketed_monitor_bytes(&label, epoch, &mon.proof, &pk, L));
}

#[test]
fn reopen_preserves_head_and_proofs() {
    let dir = test_dir("reopen");
    let (head, client, label, value, epoch) = {
        let h = Harness::build(&dir);
        let label = h.labels[1].clone();
        let (value, epoch) = h.latest.get(&label).expect("present").clone();
        (h.service.head(), h.client, label, value, epoch)
    };

    // Reopen the same directory: recovery + replay must land on exactly
    // the head the client audited, and still serve verifying proofs.
    let service = KtService::open(&dir, rich_config()).expect("reopen");
    let reopened: Head = wire_round_trip(&service.head());
    assert_eq!(reopened, head);
    assert_eq!(client.current_root, Some(reopened.root));

    let resp = service.lookup(&label).expect("lookup after reopen");
    assert_eq!(resp.value, value);
    assert_eq!(
        client.verify_bucketed_lookup_bytes(&label, &resp.proof, &common::vrf_secret().public_key(), L),
        Some((value.clone(), epoch - 1))
    );

    let m = service.metrics();
    assert_eq!(m.lookup.ok, 1);
    assert_eq!(m.lookup.client_err, 0);
    assert_eq!(m.lookup.server_err, 0);
    assert_eq!(m.epochs_committed, 0, "reopen commits nothing");
}

#[test]
fn service_store_matches_a_directly_replayed_store() {
    let dir = test_dir("replay");
    let h = Harness::build(&dir);
    let head = h.service.head();
    let n_leaves = h.service.with_store(|p| p.leaf_log().len());
    assert_eq!(n_leaves, head.n_leaves);
    drop(h);

    // The store the service wrote is an ordinary store: opening it
    // directly replays to the same forest.
    let mut pipeline = StorePipeline::open(&dir, rich_config()).expect("open store directly");
    assert_eq!(pipeline.server.forest.forest_root(), head.root);
    assert_eq!(pipeline.leaf_log().len(), head.n_leaves);
    assert_eq!(pipeline.forest_roots().len() as u32, head.n_trees);
}

#[test]
fn update_requests_round_trip_over_the_wire() {
    let dir = test_dir("update-wire");
    let h = Harness::build(&dir);

    // The ingest path as a client would drive it: encode the request,
    // decode it server-side, submit, tick.
    let label = label_of(500_000);
    let value = value_of(42, 7);
    let req = UpdateRequest { label: label.clone(), value: value.clone() };
    let req: UpdateRequest = wire_round_trip(&req);

    let ack = h.service.submit(&req.label, &req.value).expect("submit");
    assert_eq!(ack.head_epoch, h.service.head().epoch);
    assert_eq!(ack.queued, 1);

    let info = h.service.commit_pending(1234).expect("tick").expect("one op");
    assert_eq!(info.n_ops, 1);
    assert_eq!(info.n_submitted, 1);
    assert_eq!(info.epoch, h.service.head().epoch);

    let pk = h.pk();
    let mut client = h.client;
    let resp = h.service.bundles(info.epoch, info.epoch).expect("bundle");
    let bundle = deserialize_bundle(&resp.bundles[0].1).expect("decode bundle");
    assert!(client.update_from_epoch(&bundle), "client audits the new epoch");

    // The owner's own-update check: the entry the lookup proves must sit at
    // the epoch just audited.
    let lookup = h.service.lookup(&label).expect("lookup new label");
    assert_eq!(lookup.id, label);
    let (proven_value, position) = client
        .verify_bucketed_lookup_bytes(&label, &lookup.proof, &pk, L)
        .expect("own update verifies");
    assert_eq!(proven_value, value);
    assert_eq!(position + 1, client.current_epoch);
    // The membership is under lab(id, bucket of its position), which the
    // proof's VRF proof yields; the epoch-binding own-update check holds
    // for that label alone.
    let membership = &lookup.proof.membership;
    let id16: [u8; 16] = label.as_slice().try_into().unwrap();
    let vrf_label = pk
        .verify_label(&merkle_bloom::vrf::bucket_alpha(&id16, position / L), &lookup.proof.vrf)
        .expect("VRF proof verifies");
    assert_eq!(membership.key, vrf_label);
    assert!(client.verify_own_update_bytes(&vrf_label, &value, position + 1, membership));
    assert!(!client.verify_own_update_bytes(&vrf_label, &value, position, membership));
    assert!(!client.verify_own_update_bytes(&label, &value, position + 1, membership));
}

/// Trust on first use: adopting the served snapshot must land on exactly
/// the state a full genesis audit derives, and must verify real answers.
///
/// This is the property that makes `--auditor-bootstrap` usable for
/// benchmarking. Against an honest server the two paths are
/// indistinguishable in their result — they differ only in what a
/// DIShonest server could get away with, which is why the adopted client
/// must also refuse to audit merges rather than pretend it can.
#[test]
fn adopted_snapshot_matches_the_audited_state_and_verifies_answers() {
    let dir = test_dir("snapshot-tofu");
    let mut h = Harness::build(&dir);

    let snap: SnapshotResponse = wire_round_trip(&h.service.snapshot());
    let mut tofu = KTClient::new(M, K, LAM, CAP, L);
    assert!(
        tofu.adopt_head(snap.epoch, &snap.root, snap.summaries.clone(), &snap.running_root),
        "an honest server's snapshot must be internally consistent"
    );

    // The audited client (h.client) walked every bundle from genesis. The
    // adopted one asked once. They must agree completely.
    assert_eq!(tofu.current_epoch, h.client.current_epoch);
    assert_eq!(tofu.current_root, h.client.current_root);
    assert_eq!(tofu.tree_summaries, h.client.tree_summaries);
    assert_eq!(snap.epoch, h.service.head().epoch);
    assert_eq!(snap.root, h.service.head().root);

    // The snapshot also names the VRF key and bucket size every answer
    // verifies under.
    assert_eq!(snap.vrf_pk, h.pk().0);
    assert_eq!(snap.bucket_leaves, L);
    let pk = merkle_bloom::vrf::PublicKey(snap.vrf_pk);

    // And it verifies real proofs — the whole point of adopting at all.
    let mut checked = 0;
    for label in h.labels.iter().step_by(7) {
        let resp = h.service.lookup(label).expect("lookup");
        let proven = tofu.verify_bucketed_lookup_bytes(label, &resp.proof, &pk, snap.bucket_leaves);
        assert!(proven.is_some(), "adopted client failed to verify an honest lookup");
        assert_eq!(proven.map(|(v, _)| v), Some(resp.value.clone()));
        checked += 1;
    }
    assert!(checked >= 4, "sampled too few labels ({checked})");

    // It holds no root blooms, so it must REFUSE to audit a merge rather
    // than simulate one from a missing old side and report the resulting
    // root mismatch as server fraud.
    let ops = vec![(label_of(4242), value_of(99, 4242))];
    h.service.commit_epoch(&ops, 99).expect("commit");
    let next = h.service.bundle(tofu.current_epoch + 1).expect("bundle");
    assert!(
        !tofu.update_from_epoch(&next),
        "an adopted client must not claim to audit merges"
    );

    // After a further commit, a fresh adopt must again equal a fresh
    // audit — the snapshot has to track the same state the bundle chain
    // derives, not merely agree once at startup.
    h.catch_up_client();
    let snap2 = h.service.snapshot();
    let mut tofu2 = KTClient::new(M, K, LAM, CAP, L);
    assert!(tofu2.adopt_head(snap2.epoch, &snap2.root, snap2.summaries, &snap2.running_root));
    assert_eq!(tofu2.current_epoch, h.client.current_epoch, "epoch diverged");
    assert_eq!(tofu2.tree_summaries, h.client.tree_summaries, "summaries diverged");
    assert_eq!(tofu2.current_root, h.client.current_root, "root diverged");

    // A snapshot whose summaries do not fold to the claimed root is
    // refused outright — that check is all TOFU has, so it must bite.
    let mut forged = h.service.snapshot();
    forged.root[0] ^= 1;
    let mut victim = KTClient::new(M, K, LAM, CAP, L);
    assert!(!victim.adopt_head(forged.epoch, &forged.root, forged.summaries, &forged.running_root));
    let mut forged = h.service.snapshot();
    forged.summaries.pop();
    let mut victim = KTClient::new(M, K, LAM, CAP, L);
    assert!(!victim.adopt_head(forged.epoch, &forged.root, forged.summaries, &forged.running_root));
}

/// Dedupe (last write wins per label) must hold through the queue.
#[test]
fn queued_duplicates_dedupe_within_an_epoch() {
    let dir = test_dir("dedupe");
    let service = KtService::open(&dir, rich_config()).expect("open");
    let label = label_of(7);
    for i in 0..5u64 {
        service.submit(&label, &value_of(0, i as usize)).expect("submit");
    }
    service.submit(&label_of(8), &value_of(0, 99)).expect("submit");
    let info = service.commit_pending(0).expect("tick").expect("ops queued");
    assert_eq!(info.n_submitted, 6);
    assert_eq!(info.n_ops, 2, "duplicate labels must collapse to one entry each");
    // Two entries at cap 3 is a single leaf: dedupe is an entry-space
    // rule, and how many leaves those entries land in is the cap's
    // business.
    assert_eq!(info.n_entries, 2);
    assert_eq!(info.n_leaves, 1);

    let resp = service.lookup(&label).expect("lookup");
    assert_eq!(resp.value, value_of(0, 4), "last write must win");
}
