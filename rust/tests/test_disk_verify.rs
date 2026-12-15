//! Disk-generated proofs through the ANCHORED client verifiers,
//! plus label fuzzing (absent / present / adversarial). Every proof is
//! byte-compared to the native `FMNForest` prover AND verified against a
//! `KTClient` whose state comes only from the audited epoch-bundle chain —
//! the client never sees a server-supplied root.

use std::collections::HashSet;
use std::path::PathBuf;

use merkle_bloom::bloom::bloom_hashes;
use merkle_bloom::fmn::FmnError;
use merkle_bloom::key_transparency::KTClient;
use common::{Audit, Oracle, RefVerify};
use merkle_bloom::server::disk::DiskSource;
use merkle_bloom::server::prover;
use merkle_bloom::store::{StoreConfig, StorePipeline, TierPolicy};

const M: u32 = 14;
const K: u32 = 2;
const LAM: u32 = 256;
/// Entries per leaf — pinned small-but-multi so the fixture keeps a
/// forest deep enough for a band floor of 3, and so every disk proof
/// opens a leaf with a real trie under it rather than a single entry.
const CAP: u32 = 3;

mod common;

fn test_dir(name: &str) -> PathBuf {
    common::scratch_dir("test-disk-verify", name)
}

/// Bucket height, from `common::BL` (16 leaves). Tier levels must sit at
/// or below it — above bucket height no node has a filter, so there is
/// nothing for an artifact to be derived from and `open` refuses the
/// policy. The forests here grow past 16 leaves, so bare nodes are in
/// every proof these tests compare.
const B: u32 = 4;

/// min3 + full tiers — the richest store shape (manifest tail trees, run
/// lists, EF anchors, chunk caches, dense band), so disk proofs exercise
/// every tier-dispatch path.
fn rich_config() -> StoreConfig {
    common::store_config(M, K, LAM)
        .with_max_entries_per_leaf(CAP)
        .with_min_meta_level(3)
        .with_tiers(TierPolicy::full_coverage(3, B, 3))
}

/// Level 0 stored with persisted trie tops: the shape whose disk prover
/// walks a top and rebuilds one sub-trie instead of the whole leaf.
fn trie_top_config(cap: u32, depth: u32) -> StoreConfig {
    common::store_config(M, K, LAM)
        .with_max_entries_per_leaf(cap)
        .with_min_meta_level(0)
        .with_tiers(TierPolicy::full_coverage(0, B, 3))
        .with_trie_top_depth(depth)
}

/// Every store shape the disk prover must match the native one on: the
/// rich sub-band shape, and trie-top stores at several cap/depth pairs —
/// small leaves against a deeper top put entry and empty terminals above
/// the frontier; cap 0 puts a whole epoch in one leaf; cap 64 does too at
/// these epoch sizes, with a shallower top and busier frontier slots.
fn configs() -> Vec<(&'static str, StoreConfig)> {
    vec![
        ("rich", rich_config()),
        ("top-c3-d3", trie_top_config(3, 3)),
        ("top-c7-d4", trie_top_config(7, 4)),
        ("top-c64-d6", trie_top_config(64, 6)),
        ("top-c0-d5", trie_top_config(0, 5)),
    ]
}

/// Build pipeline, oracle, and an audited client in lockstep: the client's
/// state advances ONLY by verifying the bundle each commit returns.
fn build(dir: &PathBuf, cfg: StoreConfig) -> (StorePipeline, Oracle, KTClient, Vec<String>) {
    let cap = cfg.max_entries_per_leaf;
    let cfg_bucket_leaves = cfg.bucket_leaves;
    let mut oracle = Oracle::new(&cfg);
    let mut pipeline = StorePipeline::open(dir, cfg).expect("open");
    let mut client = KTClient::new(M, K, LAM, cap, cfg_bucket_leaves);
    let sizes = [40usize, 3, 25, 48, 1, 30, 7, 40, 2, 25, 11];
    let mut n_labels = 0usize;
    for (e, &n_ops) in sizes.iter().enumerate() {
        let mut ops: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(n_ops);
        for i in 0..n_ops {
            let r = blake3::hash(format!("dv-op-{e}-{i}").as_bytes()).as_bytes()[0] as usize;
            let label_id = if n_labels > 4 && r % 10 < 6 {
                r % n_labels
            } else {
                n_labels += 1;
                n_labels - 1
            };
            let label = format!("D{label_id:015}").into_bytes();
            let value = format!("V-e{e:06}-i{i:06}-{label_id:014}").into_bytes();
            ops.push((label, value));
        }
        // One commit is one leaf: a logical epoch is committed in
        // cap-sized chunks, store, oracle and client alike.
        for chunk in common::chunk_for_cap(&ops, cap) {
            let entries: Vec<(&[u8], &[u8])> =
                chunk.iter().map(|(l, v)| (l.as_slice(), v.as_slice())).collect();
            let bundle = pipeline.commit_epoch(&entries, e as u64).expect("commit");
            oracle.add_epoch_bytes(&entries);
            assert!(client.update_from_epoch(&bundle), "audited bundle for epoch {e}");
        }
    }
    assert_eq!(client.current_root, Some(oracle.forest.forest_root()));
    let labels = (0..n_labels).map(|id| format!("D{id:015}")).collect();
    (pipeline, oracle, client, labels)
}

/// Anchored monitoring/absence verification through the client wrapper.
///
/// Byte-label form: the fuzz corpus contains keys that are not valid
/// UTF-8, so the `String`-keyed [`Audit`] path cannot carry them —
/// `from_utf8_lossy` would rewrite the key and the anchoring check that
/// binds the proof to the audited label would (correctly) reject it. For
/// UTF-8 labels the two paths are the same call.
fn audit_verifies(
    client: &KTClient,
    key: &[u8],
    since: u64,
    proof: merkle_bloom::proofs::NonMembershipProof,
) -> bool {
    let via_bytes = client.verify_audit_bytes(key, since, &proof);
    if let Ok(label) = String::from_utf8(key.to_vec()) {
        let audit = Audit {
            label,
            since_epoch: since,
            nonmembership_proof: proof,
        };
        assert_eq!(
            client.verify_audit(&audit),
            via_bytes,
            "String and byte audit paths disagree"
        );
    }
    via_bytes
}

/// Disk proofs must satisfy the anchored client verifiers end to end, and
/// the strict since-bound / known-entry machinery must behave
/// identically on disk-generated scripts.
#[test]
fn disk_proofs_pass_anchored_client_verifiers() {
    for (tag, cfg) in configs() {
        anchored_client_verifiers(&test_dir(&format!("anchored-{tag}")), cfg);
    }
}

fn anchored_client_verifiers(dir: &PathBuf, cfg: StoreConfig) {
    let (mut pipeline, mut oracle, client, labels) = build(dir, cfg);
    assert_eq!(pipeline.server.forest.forest_root(), oracle.forest.forest_root());
    let current_epoch = client.current_epoch;

    // Native inputs first (value + entry epoch need `&mut oracle`).
    let sample: Vec<String> = labels
        .iter()
        .step_by(6)
        .chain(labels.iter().rev().take(2))
        .cloned()
        .collect();
    let mut inputs: Vec<(String, [u8; 16], Vec<u8>, u64)> = Vec::new();
    for l in &sample {
        let (label, value, entry, _) = oracle.latest(l.as_bytes()).expect("present id proves");
        inputs.push((l.clone(), label, value, entry));
    }
    assert!(inputs.len() >= 10, "sample too small");

    let pipeline: &StorePipeline = &pipeline;
    let src = DiskSource::new(pipeline).expect("disk source");

    for (id, label, value, entry) in &inputs {
        // Latest proof: verifies anchored; tampering with the answer value
        // or with a single absence-script byte must break it.
        let e = src.latest_entry(id.as_bytes()).expect("lookup").expect("present");
        assert_eq!((&e.label, e.epoch()), (label, *entry), "store located {id} elsewhere");
        let disk = prover::prove_latest(&src, label, e.at()).expect("disk latest");
        assert!(client.verify_latest_bytes(label, value, &disk), "anchored verify_latest for {id}");

        let mut bad_value = value.clone();
        bad_value[0] ^= 1;
        assert!(
            !client.verify_latest_bytes(label, &bad_value, &disk),
            "tampered value accepted for {id}"
        );

        let mut bad_script = disk;
        let last = bad_script.absence_script.len() - 1;
        bad_script.absence_script[last] ^= 1;
        assert!(
            !client.verify_latest_bytes(label, value, &bad_script),
            "tampered script accepted for {id}"
        );

        // Monitoring since the entry's own epoch: the entry's leaf is
        // before the walked range, so the proof verifies with nothing
        // but the client's roots — and only at the bound it was built for.
        let mon = prover::prove_nonmembership_since(&src, label, *entry).expect("disk monitoring");
        assert!(
            audit_verifies(&client, label, *entry, mon.clone()),
            "anchored monitoring for {id}"
        );
        if *entry < current_epoch {
            assert!(
                !audit_verifies(&client, label, current_epoch, mon.clone()),
                "a walk with live labels verified as an empty-range script for {id}"
            );
        }
        // From one epoch earlier the entry's own leaf is walked and the
        // label is present: no proof can be built.
        assert!(
            prover::prove_nonmembership_since(&src, label, *entry - 1).is_err(),
            "{id} is present at its own position"
        );

        // Any later bound verifies too.
        if *entry < current_epoch {
            let mon2 = prover::prove_nonmembership_since(&src, label, *entry + 1)
                .expect("disk monitoring past entry");
            assert!(
                audit_verifies(&client, label, *entry + 1, mon2),
                "later bound rejected for {id}"
            );
        }
    }

    // Absent labels: anchored absence over the whole forest.
    for key in ["A000000000000000", "B000000000000000", "C000000000000000"] {
        let p = prover::prove_nonmembership_since(&src, key.as_bytes(), 0)
            .expect("disk absent script");
        assert!(
            audit_verifies(&client, key.as_bytes(), 0, p),
            "anchored absence for {key}"
        );
    }
}

/// Fuzz the disk prover across the full present set and an adversarial
/// absent corpus: fresh labels, single-byte mutants (including non-UTF-8),
/// truncations/extensions, and labels CRAFTED to collide with the largest
/// tree's bloom filter (forced false-positive descent). Everything must be
/// byte-identical to the native prover and verify anchored.
#[test]
fn disk_fuzz_absent_present_adversarial_labels() {
    let mut any_bare_root = false;
    for (tag, cfg) in configs() {
        any_bare_root |= fuzz_absent_present(&test_dir(&format!("fuzz-{tag}")), cfg);
    }
    // Non-vacuity for the bucket-scoped shape: at least one of these
    // forests must grow past bucket height, or none of this fuzzing walks a
    // bare node. Not every config can — the cap-0 shapes commit one leaf
    // per epoch, so their eleven-leaf forests stay inside a 16-leaf bucket.
    assert!(
        any_bare_root,
        "no config produced a forest above bucket height — the bare-node \
         parse is unexercised here"
    );
}

/// Returns whether this forest grew past bucket height (has a root that
/// carries no filter).
fn fuzz_absent_present(dir: &PathBuf, cfg: StoreConfig) -> bool {
    let (mut pipeline, mut oracle, client, labels) = build(dir, cfg);
    assert_eq!(pipeline.server.forest.forest_root(), oracle.forest.forest_root());

    // --- Absent corpus -------------------------------------------------
    let present: HashSet<&[u8]> = labels.iter().map(|l| l.as_bytes()).collect();
    let mut fresh: Vec<Vec<u8>> = Vec::new();
    for i in 0..20 {
        fresh.push(format!("F{i:015}").into_bytes());
    }
    let mut mutants: Vec<Vec<u8>> = Vec::new();
    for (i, l) in labels.iter().take(10).enumerate() {
        let b = l.as_bytes();
        let mut flip = b.to_vec();
        flip[i % b.len()] ^= 0x80; // non-UTF-8 mutant
        mutants.push(flip);
        mutants.push(b[..b.len() - 1].to_vec()); // truncation
        let mut ext = b.to_vec();
        ext.push(b'z'); // extension
        mutants.push(ext);
    }
    // Adversarial: both bloom positions set in the largest FILTERED
    // node's filter, so the walk is forced below it.
    //
    // Nodes above bucket height carry no filter at all, so descent through
    // them is automatic and needs no crafting; the interesting case is the
    // deepest node that can still discharge a label — the bucket root under
    // the largest tree. Walking left from that tree's root until a filter
    // appears lands exactly there.
    let biggest = oracle
        .forest
        .roots
        .iter()
        .max_by_key(|r| r.size)
        .expect("nonempty forest");
    let had_bare_root = oracle.forest.roots.iter().any(|r| r.bloom_root.is_none());
    let mut filtered = std::sync::Arc::clone(biggest);
    while filtered.bloom_root.is_none() {
        filtered = filtered.left.clone().expect("a bare node has children");
    }
    let filter = filtered.get_bloom(M, K, LAM);
    let bit = |p: usize| filter.bits[p / 8] >> (p % 8) & 1 == 1;
    let mut crafted: Vec<Vec<u8>> = Vec::new();
    let mut i = 0u64;
    while crafted.len() < 20 {
        let cand = format!("Q{i:015}").into_bytes();
        i += 1;
        if bloom_hashes(&cand, M, K).iter().all(|&p| bit(p)) && !present.contains(cand.as_slice())
        {
            crafted.push(cand);
        }
    }
    for m in &mutants {
        assert!(!present.contains(m.as_slice()), "mutant collided with a present label");
    }

    // --- Native proofs first -------------------------------------------
    let corpus: Vec<(&'static str, &Vec<u8>)> = fresh
        .iter()
        .map(|k| ("fresh", k))
        .chain(mutants.iter().map(|k| ("mutant", k)))
        .chain(crafted.iter().map(|k| ("crafted", k)))
        .collect();
    let sinces = [0u64, 6, u64::MAX];
    let mut native_absent: Vec<Vec<u8>> = Vec::new();
    for (_, key) in &corpus {
        for since in sinces {
            let p = oracle
                .forest
                .prove_nonmembership_since(key, since)
                .expect("native absent script");
            native_absent.push(p.serialize());
        }
    }
    let mut native_latest: Vec<(String, [u8; 16], Vec<u8>, Vec<u8>)> = Vec::new();
    for l in &labels {
        let (label, value, _, proof) = oracle.latest(l.as_bytes()).expect("every id has an entry");
        native_latest.push((l.clone(), label, value, proof.serialize()));
    }

    // --- Disk proofs: byte-identical + anchored-verified ---------------
    let pipeline: &StorePipeline = &pipeline;
    let src = DiskSource::new(pipeline).expect("disk source");

    let mut max_len = std::collections::HashMap::new();
    let mut n = 0usize;
    for (kind, key) in &corpus {
        for since in sinces {
            let disk = prover::prove_nonmembership_since(&src, key, since)
                .expect("disk absent script");
            let bytes = disk.serialize();
            assert_eq!(bytes, native_absent[n], "absent script diverges ({kind}, since {since})");
            n += 1;
            assert!(
                audit_verifies(&client, key, since, disk),
                "anchored absence failed ({kind}, since {since})"
            );
            if since == 0 {
                let e = max_len.entry(*kind).or_insert(0usize);
                *e = (*e).max(bytes.len());
            }
        }
    }
    // The crafted class must actually have forced descent: strictly larger
    // worst-case scripts than structureless fresh labels (deterministic —
    // the corpus is seed-fixed).
    assert!(
        max_len["crafted"] > max_len["fresh"],
        "crafted labels did not force false-positive descent ({} <= {})",
        max_len["crafted"],
        max_len["fresh"]
    );

    for (id, label, value, native_bytes) in &native_latest {
        let e = src.latest_entry(id.as_bytes()).expect("lookup").expect("present");
        let disk = prover::prove_latest(&src, label, e.at()).expect("disk latest");
        assert_eq!(&disk.serialize(), native_bytes, "latest diverges for {id}");
        assert!(client.verify_latest_bytes(label, value, &disk), "anchored verify_latest for {id}");
    }

    had_bare_root
}

/// Error parity: the disk prover fails exactly where the native prover
/// fails (wrong entry epoch, plain non-membership of a present key, since
/// bound below the newest entry).
#[test]
fn disk_prover_error_parity() {
    for (tag, cfg) in configs() {
        error_parity(&test_dir(&format!("errors-{tag}")), cfg);
    }
}

fn error_parity(dir: &PathBuf, cfg: StoreConfig) {
    let (mut pipeline, mut oracle, _client, labels) = build(dir, cfg);
    let id = &labels[0];
    let (label, _, entry, _) = oracle.latest(id.as_bytes()).expect("present id");

    // Native errors first (they need `&mut` on the oracle forest).
    let native_missing = oracle.forest.prove_latest(&label, entry + 40);
    let native_fp = oracle.forest.prove_nonmembership(&label);
    let native_since_is_err =
        (entry > 1).then(|| oracle.forest.prove_nonmembership_since(&label, entry - 1).is_err());

    assert_eq!(pipeline.server.forest.forest_root(), oracle.forest.forest_root());
    let pipeline: &StorePipeline = &pipeline;
    let src = DiskSource::new(pipeline).expect("disk source");
    let e = src.latest_entry(id.as_bytes()).expect("lookup").expect("present");

    // A locator naming the wrong epoch: leaf not found, both sides.
    assert!(matches!(native_missing, Err(FmnError::LeafNotFound(_))));
    let wrong = prover::EntryAt { epoch: entry + 40, pos: Some(e.pos) };
    assert!(matches!(
        prover::prove_latest(&src, &label, wrong),
        Err(FmnError::LeafNotFound(_))
    ));
    // A disk source has no label index: without a position it cannot
    // locate the entry at all.
    assert!(matches!(
        prover::prove_latest(&src, &label, prover::EntryAt::epoch(entry)),
        Err(FmnError::LeafNotFound(_))
    ));
    // The position must carry the label it is proven under.
    let other = src.latest_entry(labels[1].as_bytes()).expect("lookup").expect("present");
    assert!(matches!(
        prover::prove_latest(&src, &label, other.at()),
        Err(FmnError::LeafNotFound(_))
    ));

    assert!(matches!(native_fp, Err(FmnError::LabelPresent)));
    assert!(matches!(prover::prove_nonmembership(&src, &label), Err(FmnError::LabelPresent)));

    if let Some(native_is_err) = native_since_is_err {
        let disk = prover::prove_nonmembership_since(&src, &label, entry - 1);
        assert_eq!(native_is_err, disk.is_err(), "since-bound error parity");
    }
}
