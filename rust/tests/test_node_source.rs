//! Differential: the `NodeSource`-generic provers must be byte-identical
//! to the native `FMNForest` provers on identical forests.

mod common;

use common::RefServer;
use merkle_bloom::fmn::FmnError;
use merkle_bloom::server::prover::{self, ForestSource};

const M: u32 = 14;
const K: u32 = 2;
const LAM: u32 = 256;
/// Leaves per bucket. Small enough that the forests these tests
/// build span the boundary, so the byte-identity checks cover BOTH node
/// forms — which is the whole point of pinning them.
const BL: u64 = 16;

/// Deterministic workload mirroring test_store's: ~60% updates once
/// enough labels exist, mixed epoch sizes so the forest has several trees
/// and deep absence scripts.
fn build_server(n_epochs: usize, sizes: &[usize]) -> (RefServer, Vec<String>) {
    let mut server = RefServer::new(M, K, LAM, 0, BL);
    let mut labels: Vec<String> = Vec::new();
    let mut n_labels = 0usize;
    for e in 0..n_epochs {
        let n_ops = sizes[e % sizes.len()];
        let mut ops: Vec<(String, Vec<u8>)> = Vec::with_capacity(n_ops);
        for i in 0..n_ops {
            let r = blake3::hash(format!("ns-op-{e}-{i}").as_bytes()).as_bytes()[0] as usize;
            let label_id = if n_labels > 4 && r % 10 < 6 {
                r % n_labels
            } else {
                n_labels += 1;
                n_labels - 1
            };
            let label = format!("N{label_id:015}");
            let value = format!("V-e{e:06}-i{i:06}-{label_id:014}");
            ops.push((label, value.into_bytes()));
        }
        let entries: Vec<(&str, &[u8])> =
            ops.iter().map(|(l, v)| (l.as_str(), v.as_slice())).collect();
        server.add_epoch(&entries);
    }
    for id in 0..n_labels {
        labels.push(format!("N{id:015}"));
    }
    (server, labels)
}

#[test]
fn generic_provers_byte_identical_to_native() {
    let (mut server, labels) = build_server(11, &[40, 3, 25, 48, 1, 30, 7, 40, 2, 25, 11]);

    // Native proofs first (they need &mut forest); the generic run
    // borrows the drained forest immutably afterwards.
    let sample: Vec<String> = labels
        .iter()
        .step_by(7)
        .chain(labels.iter().rev().take(3))
        .cloned()
        .collect();
    let mut native_latest: Vec<(String, u64, Vec<u8>)> = Vec::new();
    for l in &sample {
        if let Some(bundle) = server.prove_latest(l) {
            native_latest.push((
                l.clone(),
                bundle.latest_proof.entry_epoch,
                bundle.latest_proof.serialize(),
            ));
        }
    }
    assert!(native_latest.len() >= 5, "sample produced too few latest proofs");

    let absent = ["X000000000000000", "Y000000000000000", "Z000000000000000"];
    let mut native_nonmem: Vec<(String, u64, Vec<u8>)> = Vec::new();
    for key in absent {
        for since in [0u64, 3, 8, u64::MAX] {
            let p = server
                .forest
                .prove_nonmembership_since(key.as_bytes(), since)
                .expect("native nonmembership");
            native_nonmem.push((key.to_string(), since, p.serialize()));
        }
        let p = server.forest.prove_nonmembership(key.as_bytes()).expect("native plain");
        native_nonmem.push((key.to_string(), u64::MAX - 1, p.serialize()));
    }
    // Present keys with a since-bound at their entry epoch (the monitoring
    // shape: every reveal of the key is stale-or-exact).
    for (l, entry_epoch, _) in &native_latest {
        let p = server
            .forest
            .prove_nonmembership_since(l.as_bytes(), *entry_epoch)
            .expect("native since at entry epoch");
        native_nonmem.push((l.clone(), *entry_epoch, p.serialize()));
    }

    let _ = server.forest.forest_root(); // drain before immutable borrow
    let src = ForestSource::new(&server.forest);

    for (label, entry_epoch, native_bytes) in &native_latest {
        let generic = prover::prove_latest(&src, label.as_bytes(), prover::EntryAt::epoch(*entry_epoch))
            .expect("generic prove_latest");
        assert_eq!(
            &generic.serialize(),
            native_bytes,
            "latest proof bytes diverge for {label}"
        );
    }
    for (key, since, native_bytes) in &native_nonmem {
        let generic = if *since == u64::MAX - 1 {
            prover::prove_nonmembership(&src, key.as_bytes())
        } else {
            prover::prove_nonmembership_since(&src, key.as_bytes(), *since)
        }
        .expect("generic nonmembership");
        assert_eq!(
            &generic.serialize(),
            native_bytes,
            "nonmembership script diverges for {key} since {since}"
        );
    }
}

#[test]
fn generic_prover_error_parity() {
    let (mut server, labels) = build_server(5, &[30, 4, 25, 9, 30]);
    let label = &labels[0];
    let bundle = server.prove_latest(label).expect("present label");
    let entry_epoch = bundle.latest_proof.entry_epoch;

    // Native errors first (they need &mut forest).
    let native_missing = server.forest.prove_latest(label.as_bytes(), entry_epoch + 40);
    let native_fp = server.forest.prove_nonmembership(label.as_bytes());
    let native_since_err = if entry_epoch > 1 {
        Some(
            server
                .forest
                .prove_nonmembership_since(label.as_bytes(), entry_epoch - 1)
                .is_err(),
        )
    } else {
        None
    };

    let _ = server.forest.forest_root();
    let src = ForestSource::new(&server.forest);

    // Wrong entry epoch: leaf not found, both sides.
    assert!(matches!(native_missing, Err(FmnError::LeafNotFound(_))));
    assert!(matches!(
        prover::prove_latest(&src, label.as_bytes(), prover::EntryAt::epoch(entry_epoch + 40)),
        Err(FmnError::LeafNotFound(_))
    ));

    // Plain non-membership of a present key: LabelPresent, both sides.
    assert!(matches!(native_fp, Err(FmnError::LabelPresent)));
    assert!(matches!(
        prover::prove_nonmembership(&src, label.as_bytes()),
        Err(FmnError::LabelPresent)
    ));

    // A since-bound below the newest entry trips on the newer leaf the
    // same way on both sides.
    if let Some(native_is_err) = native_since_err {
        let generic =
            prover::prove_nonmembership_since(&src, label.as_bytes(), entry_epoch - 1);
        assert_eq!(native_is_err, generic.is_err(), "since-bound error parity");
    }
}
