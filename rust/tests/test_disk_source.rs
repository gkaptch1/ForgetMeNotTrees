//! Disk differential: proofs generated purely from the store files
//! (via `DiskSource`) must be byte-identical to the native `FMNForest`
//! provers on the oracle forest.

use std::path::PathBuf;

use common::Oracle;
use merkle_bloom::server::disk::DiskSource;
use merkle_bloom::server::prover;
use merkle_bloom::store::{StoreConfig, StorePipeline, TierPolicy};

const M: u32 = 14;
const K: u32 = 2;
const LAM: u32 = 256;
/// Entries per leaf. Pinned to a small multi-entry value rather than
/// defaulted: these fixtures need a forest several levels deep (the
/// band floor is 3), and at the default cap each of the eleven epochs
/// would be a single leaf. It also puts the disk prover on the
/// multi-entry path, where a leaf opening has a real trie under it.
const CAP: u32 = 3;
/// Bucket height, from `common::BL` (16 leaves). Every tier level below
/// must sit at or under it: above bucket height no node has a filter, so
/// an artifact there would have nothing to be derived from, and `open`
/// refuses such a policy. The forest these tests build reaches 64 leaves,
/// so it still has bare nodes above the dense band — which is what makes
/// the parity claim cover BOTH node forms.
const B: u32 = 4;

mod common;

fn test_dir(name: &str) -> PathBuf {
    common::scratch_dir("test-disk-source", name)
}

/// Build the same forest through the pipeline (disk) and a bare KTServer
/// (oracle), with epoch sizes straddling the band floor.
fn build(dir: &PathBuf, cfg: StoreConfig) -> (StorePipeline, Oracle, Vec<String>) {
    // The oracle must run at the store's own cap: at a different one it
    // would slice each batch into different leaves and build an unrelated
    // forest.
    let cap = cfg.max_entries_per_leaf;
    let mut oracle = Oracle::new(&cfg);
    let mut pipeline = StorePipeline::open(dir, cfg).expect("open");
    let sizes = [40usize, 3, 25, 48, 1, 30, 7, 40, 2, 25, 11];
    let mut n_labels = 0usize;
    for (e, &n_ops) in sizes.iter().enumerate() {
        let mut ops: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(n_ops);
        for i in 0..n_ops {
            let r = blake3::hash(format!("ds-op-{e}-{i}").as_bytes()).as_bytes()[0] as usize;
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
        // cap-sized chunks, store and oracle alike.
        for chunk in common::chunk_for_cap(&ops, cap) {
            let entries: Vec<(&[u8], &[u8])> =
                chunk.iter().map(|(l, v)| (l.as_slice(), v.as_slice())).collect();
            pipeline.commit_epoch(&entries, e as u64).expect("commit");
            oracle.add_epoch_bytes(&entries);
        }
    }
    let labels = (0..n_labels).map(|id| format!("D{id:015}")).collect();
    (pipeline, oracle, labels)
}

fn assert_disk_matches_native(
    pipeline: &mut StorePipeline,
    oracle: &mut Oracle,
    labels: &[String],
) {
    assert_eq!(
        pipeline.server.forest.forest_root(),
        oracle.forest.forest_root(),
        "pipeline and oracle forests diverge"
    );
    let pipeline: &StorePipeline = pipeline;

    // Native proofs first (need &mut oracle).
    let sample: Vec<String> = labels
        .iter()
        .step_by(5)
        .chain(labels.iter().rev().take(3))
        .cloned()
        .collect();
    let mut native_latest: Vec<(String, [u8; 16], u64, Vec<u8>)> = Vec::new();
    for l in &sample {
        if let Some((label, _, entry_epoch, proof)) = oracle.latest(l.as_bytes()) {
            native_latest.push((l.clone(), label, entry_epoch, proof.serialize()));
        }
    }
    assert!(native_latest.len() >= 5, "too few latest proofs in the sample");

    let absent = ["A000000000000000", "B000000000000000", "C000000000000000"];
    let mut native_nonmem: Vec<(Vec<u8>, u64, Vec<u8>)> = Vec::new();
    for key in absent {
        for since in [0u64, 4, 9, u64::MAX] {
            let p = oracle
                .forest
                .prove_nonmembership_since(key.as_bytes(), since)
                .expect("native nonmembership");
            native_nonmem.push((key.as_bytes().to_vec(), since, p.serialize()));
        }
    }
    for (_, label, entry_epoch, _) in &native_latest {
        let p = oracle
            .forest
            .prove_nonmembership_since(label, *entry_epoch)
            .expect("native since at entry epoch");
        native_nonmem.push((label.to_vec(), *entry_epoch, p.serialize()));
    }

    // Disk proofs from the store files alone: the identity index locates
    // the entry, the proof is for its committed label.
    let src = DiskSource::new(pipeline).expect("disk source");
    for (id, label, entry_epoch, native_bytes) in &native_latest {
        let e = src.latest_entry(id.as_bytes()).expect("lookup").expect("present");
        assert_eq!(&e.label, label, "committed label for {id}");
        assert_eq!(e.epoch(), *entry_epoch, "entry epoch for {id}");
        let disk = prover::prove_latest(&src, label, e.at()).expect("disk prove_latest");
        assert_eq!(&disk.serialize(), native_bytes, "latest proof diverges for {id}");
    }
    for (key, since, native_bytes) in &native_nonmem {
        let disk =
            prover::prove_nonmembership_since(&src, key, *since).expect("disk nonmembership");
        assert_eq!(
            &disk.serialize(),
            native_bytes,
            "nonmembership script diverges (since {since})"
        );
    }
}

#[test]
fn disk_proofs_min0_with_tiers() {
    let dir = test_dir("min0-tiers");
    let cfg = common::store_config(M, K, LAM)
        .with_max_entries_per_leaf(CAP)
        .with_tiers(TierPolicy::full_coverage(1, B, 3));
    let (mut pipeline, mut oracle, labels) = build(&dir, cfg);
    assert_disk_matches_native(&mut pipeline, &mut oracle, &labels);
}

#[test]
fn disk_proofs_min3_with_tiers() {
    let dir = test_dir("min3-tiers");
    let cfg = common::store_config(M, K, LAM).with_max_entries_per_leaf(CAP)
        .with_min_meta_level(3)
        .with_tiers(TierPolicy::full_coverage(3, B, 3));
    let (mut pipeline, mut oracle, labels) = build(&dir, cfg);
    assert_disk_matches_native(&mut pipeline, &mut oracle, &labels);
}

/// Sparse anchors (not at every level) force the descendant-anchor union
/// paths: bit tests OR several anchors, windows merge their extracts.
#[test]
fn disk_proofs_sparse_anchor_levels() {
    let dir = test_dir("sparse-anchors");
    let policy = TierPolicy {
        anchor_levels: vec![1, 3],
        cc_min_level: 3,
        dense_min_level: B,
        cc_skips: vec![(3, 3)],
        dense_skip: 3,
        // Bound to the store\'s bucket height at open; a literal policy
        // states no ceiling of its own.
        max_filter_level: u32::MAX,
    };
    let cfg = common::store_config(M, K, LAM).with_max_entries_per_leaf(CAP).with_tiers(policy);
    let (mut pipeline, mut oracle, labels) = build(&dir, cfg);
    assert_disk_matches_native(&mut pipeline, &mut oracle, &labels);
}

/// A metas-only store (no tiers): every stored filter query falls back to
/// leaf-key recompute.
#[test]
fn disk_proofs_metas_only() {
    let dir = test_dir("metas-only");
    let (mut pipeline, mut oracle, labels) = build(&dir, common::store_config(M, K, LAM).with_max_entries_per_leaf(CAP));
    assert_disk_matches_native(&mut pipeline, &mut oracle, &labels);
}
