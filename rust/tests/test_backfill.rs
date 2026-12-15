//! Store surgery (`store::backfill`), differentially tested.
//!
//! The gold standard: a store BUILT lean and backfilled to the rich spec
//! must be byte-identical, cc file for cc file, to a store BUILT rich
//! from the same ops — and a full verify-replay open under the rich
//! policy must accept every artifact. Anything less than byte-identity
//! would fork the store format by construction path.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use merkle_bloom::server::KtService;
use merkle_bloom::store::backfill::{self, Options};
use merkle_bloom::store::{recovery, StoreConfig, StorePipeline, TierPolicy};

const M: u32 = 14;
const K: u32 = 2;
const LAM: u32 = 256;
const MIN_META: u32 = 3;
/// Entries per leaf. Pinned rather than defaulted: this fixture needs
/// many LEAVES (levels 3 and 4 must hold nodes for there to be anything
/// to backfill), and at the default cap an epoch is a single leaf, so
/// eight epochs would build an eight-leaf forest. A small cap keeps the
/// forest deep while still slicing each batch across several leaves.
const CAP: u32 = 4;

const LEAN: &str = "graded:3,5/5:2/6:1";
const RICH: &str = "graded:3,5/3:4,5:2/6:1";
/// Leaves per bucket: 64, so bucket height is 6 and both specs'
/// top tier (the dense band at level 6) sits AT it. No filter exists above
/// it, so a policy reaching higher is refused at open — and the forest
/// built below still grows past level 6, which keeps bare nodes in the
/// picture.
const BUCKET_LEAVES: u64 = 64;

mod common;

fn test_dir(name: &str) -> PathBuf {
    common::scratch_dir("test-backfill", name)
}

fn policy(spec: &str) -> TierPolicy {
    TierPolicy::parse_spec(spec).unwrap().unwrap()
}

fn config(spec: &str) -> StoreConfig {
    common::store_config(M, K, LAM)
        .with_bucket_leaves(BUCKET_LEAVES)
        .with_max_entries_per_leaf(CAP)
        .with_min_meta_level(MIN_META)
        .with_tiers(policy(spec))
}

fn label_of(id: usize) -> Vec<u8> {
    blake3::hash(format!("bf-label-{id}").as_bytes()).as_bytes()[..16].to_vec()
}

fn value_of(epoch: usize, id: usize) -> Vec<u8> {
    blake3::hash(format!("bf-value-{epoch}-{id}").as_bytes()).as_bytes().to_vec()
}

/// Build a store with enough epochs that levels 3 and 4 hold many nodes
/// (mergers included), then close it.
fn build_store(dir: &Path, spec: &str) {
    let service = KtService::open(dir, config(spec)).expect("open");
    let mut next = 0usize;
    // Uneven epoch sizes force carry-merges at several levels; each is
    // committed in cap-sized chunks (one commit is one leaf).
    for (e, n) in [700usize, 90, 300, 33, 500, 260, 128, 77].into_iter().enumerate() {
        let ops: Vec<(Vec<u8>, Vec<u8>)> = (0..n)
            .map(|_| {
                let l = label_of(next);
                let v = value_of(e, next);
                next += 1;
                (l, v)
            })
            .collect();
        for chunk in common::chunk_for_cap(&ops, CAP) {
            service.commit_epoch(&chunk, e as u64).expect("commit");
        }
    }
}

fn cc_counts(dir: &Path) -> BTreeMap<u32, u64> {
    recovery::recover(dir).expect("recover").expect("manifest").filter_counts.cc
}

fn read_cc_file(dir: &Path, level: u32) -> Vec<u8> {
    std::fs::read(dir.join(format!("filters/cc/L{level}.dat"))).expect("cc file")
}

#[test]
fn backfilled_store_is_byte_identical_to_natively_rich_build() {
    let lean_dir = test_dir("gold-lean");
    let rich_dir = test_dir("gold-rich");
    build_store(&lean_dir, LEAN);
    build_store(&rich_dir, RICH);

    // Same ops, different specs: node metas agree, cc coverage differs.
    let lean_cc = cc_counts(&lean_dir);
    let rich_cc = cc_counts(&rich_dir);
    assert!(!lean_cc.contains_key(&3) && !lean_cc.contains_key(&4));
    assert!(rich_cc.contains_key(&3) && rich_cc.contains_key(&4));

    let report = backfill::run(
        &lean_dir,
        &policy(LEAN),
        &policy(RICH),
        &Options { verify_every: 1, ..Options::default() },
    )
    .expect("backfill");
    assert!(report.manifest_published);
    assert_eq!(report.levels.len(), 2, "levels 3 and 4");
    assert!(report.appended > 0);
    assert_eq!(report.verified, report.appended, "verify_every=1 re-derives all");

    // The gold check: byte-identical cc files and matching manifest counts.
    assert_eq!(cc_counts(&lean_dir), rich_cc);
    for level in [3u32, 4] {
        assert_eq!(
            read_cc_file(&lean_dir, level),
            read_cc_file(&rich_dir, level),
            "cc L{level} differs from the natively built store"
        );
    }

    // Full verify-replay open under the rich policy: every artifact —
    // backfilled ones included — is recomputed and byte-compared.
    let mut cfg = config(RICH);
    cfg.verify_replay = true;
    StorePipeline::open(&lean_dir, cfg).expect("verify-replay open under rich policy");

    // And the store still serves: lookups verify through the service.
    let service = KtService::open(&lean_dir, config(RICH)).expect("reopen");
    for id in [0usize, 699, 700, 1500, 2087] {
        let resp = service.lookup(&label_of(id)).expect("lookup");
        assert!(resp.proof.membership.key.len() == 16 && !resp.proof.absence_script.is_empty());
    }

    // Idempotent: after publish the store IS the rich store, so a re-run
    // states RICH as what it expects — and finds nothing to do. Re-running
    // with the stale LEAN expectation is refused (checked in the refusal
    // test): the expectation check is the only tier-spec validation a
    // store ever gets, so it must bite exactly here.
    let again = backfill::run(&lean_dir, &policy(RICH), &policy(RICH), &Options::default())
        .expect("re-run");
    assert!(again.levels.is_empty(), "re-run after publish must be a no-op");
    assert!(
        backfill::run(&lean_dir, &policy(LEAN), &policy(RICH), &Options::default()).is_err(),
        "stale --expect-tiers after publish must be refused"
    );
}

/// Crash-shaped resume: records appended but manifest not yet published,
/// including a torn trailing record. The re-run must resume, complete,
/// and still match the native build byte for byte.
#[test]
fn backfill_resumes_after_interrupt_and_torn_tail() {
    let lean_dir = test_dir("resume-lean");
    let rich_dir = test_dir("resume-rich");
    build_store(&lean_dir, LEAN);
    build_store(&rich_dir, RICH);

    backfill::run(&lean_dir, &policy(LEAN), &policy(RICH), &Options::default())
        .expect("first pass");

    // Simulate a crash BEFORE publish: restore the pre-backfill manifest
    // state by removing the levels from the manifest again, and tear the
    // L3 file mid-record.
    let mut manifest = recovery::recover(&lean_dir).unwrap().unwrap();
    manifest.filter_counts.cc.remove(&3);
    manifest.filter_counts.cc.remove(&4);
    manifest.write(&lean_dir).expect("rewrite manifest");
    let l3 = lean_dir.join("filters/cc/L3.dat");
    let len = std::fs::metadata(&l3).unwrap().len();
    let f = std::fs::OpenOptions::new().write(true).open(&l3).unwrap();
    f.set_len(len / 2 + 3).expect("tear mid-record");
    drop(f);

    let report = backfill::run(
        &lean_dir,
        &policy(LEAN),
        &policy(RICH),
        &Options { verify_every: 1, ..Options::default() },
    )
    .expect("resume");
    assert!(report.manifest_published);
    assert!(report.appended > 0, "resume must append the torn-off records");

    assert_eq!(cc_counts(&lean_dir), cc_counts(&rich_dir));
    for level in [3u32, 4] {
        assert_eq!(
            read_cc_file(&lean_dir, level),
            read_cc_file(&rich_dir, level),
            "cc L{level} differs after resume"
        );
    }
}

/// Anything that is not a pure addition is refused before touching disk.
#[test]
fn non_additive_changes_are_refused() {
    let dir = test_dir("refuse");
    build_store(&dir, LEAN);

    let cases: [(&str, &str); 4] = [
        // changed skip on an existing cc level
        ("graded:3,5/5:2/6:1", "graded:3,5/3:4,5:3/6:1"),
        // changed anchors
        ("graded:3,5/5:2/6:1", "graded:3,4,5/3:4,5:2/6:1"),
        // changed dense band
        ("graded:3,5/5:2/6:1", "graded:3,5/3:4,5:2/6:2"),
        // wrong --expect-tiers (store has no cc at 3, this claims it does)
        ("graded:3,5/3:4,5:2/6:1", "graded:3,5/3:4,5:2/6:1"),
    ];
    for (old, new) in cases {
        let err = backfill::run(&dir, &policy(old), &policy(new), &Options::default());
        assert!(err.is_err(), "must refuse: expect `{old}` -> target `{new}`");
    }
    // And nothing was created by the refusals.
    assert!(!dir.join("filters/cc/L3.dat").exists());
    assert!(!dir.join("filters/cc/L4.dat").exists());
}
