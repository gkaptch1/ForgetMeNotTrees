//! Fixture-based correctness tests for FMNForest at paper params (M=20, K=2, LAM=256).
//!
//! Uses pre-serialized forests from `rust/fixtures/` to avoid paying the
//! expensive tree-generation cost on every test run.  Fixtures are generated
//! automatically on first use via lazy serialization.
//!
//! Leaf count 1000 (binary 1111101000) creates 6 trees in the MMR, exercising
//! the full multi-tree forest behaviour.

mod common;

use merkle_bloom::fmn::FMNForest;
use common::{M, K, LAM};

// 1000 leaves: 6-tree MMR, both evicted and full variants available.
const N: usize = 1000;

// ---------------------------------------------------------------------------
// Proof generation + verification on an evicted forest
// ---------------------------------------------------------------------------

#[test]
fn fixture_membership_proof() {
    let mut forest = common::load_or_generate(N, true);
    let i = N / 2;
    let (tree_idx, local_idx) = forest.locate_by_global_index(i).unwrap();
    let proof = forest
        .prove_membership_by_index(tree_idx, local_idx, &common::fixture_key(i), &common::fixture_val(i))
        .unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    assert!(
        FMNForest::verify_membership(&proof, &tree_root, M, K, LAM),
        "membership proof failed for leaf {i}"
    );
}

#[test]
fn fixture_nonmembership_proof() {
    let mut forest = common::load_or_generate(N, true);
    let proof = forest
        .prove_nonmembership(b"this-key-is-never-inserted")
        .unwrap();
    assert!(
        forest.verify_nonmembership(&proof, M, K, LAM),
        "non-membership proof failed"
    );
}

#[test]
fn fixture_latest_proof() {
    let mut forest = common::load_or_generate(N, true);
    let proof = forest.prove_latest(&common::fixture_key(0), 0).unwrap();
    let tree_roots: Vec<[u8; 32]> = forest.roots.iter().map(|r| r.hash).collect();
    let total = forest.n_leaves as u64;
    assert!(
        FMNForest::verify_latest(&proof, &tree_roots, total, M, K, LAM),
        "latest proof failed"
    );
}

// ---------------------------------------------------------------------------
// Serialization round-trip on a full (non-evicted) forest
// ---------------------------------------------------------------------------

#[test]
fn fixture_serialization_round_trip() {
    // Use the full variant so bloom caches are present before and after.
    let mut forest = common::load_or_generate(N, false);
    let root_before = forest.forest_root();

    // Serialize to bytes and back.
    let bytes = forest.serialize().unwrap();
    let mut forest2 = FMNForest::deserialize(&bytes).unwrap();

    assert_eq!(
        root_before,
        forest2.forest_root(),
        "forest root changed after serialize/deserialize round-trip"
    );

    // Membership proof should still work on the deserialized forest.
    let i = N / 4;
    let (tree_idx, local_idx) = forest2.locate_by_global_index(i).unwrap();
    let proof = forest2
        .prove_membership_by_index(tree_idx, local_idx, &common::fixture_key(i), &common::fixture_val(i))
        .unwrap();
    let tree_root = forest2.roots[proof.tree_index as usize].hash;
    assert!(
        FMNForest::verify_membership(&proof, &tree_root, M, K, LAM),
        "membership proof on deserialized forest failed for leaf {i}"
    );
}

// ---------------------------------------------------------------------------
// Larger fixture smoke tests (8K leaves, evicted only)
// ---------------------------------------------------------------------------

#[test]
fn fixture_8k_membership_proof() {
    let mut forest = common::load_or_generate(8000, true);
    let i = 4000;
    let (tree_idx, local_idx) = forest.locate_by_global_index(i).unwrap();
    let proof = forest
        .prove_membership_by_index(tree_idx, local_idx, &common::fixture_key(i), &common::fixture_val(i))
        .unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    assert!(FMNForest::verify_membership(&proof, &tree_root, M, K, LAM));
}

#[test]
fn fixture_8k_nonmembership_proof() {
    let mut forest = common::load_or_generate(8000, true);
    let proof = forest
        .prove_nonmembership(b"this-key-is-never-inserted")
        .unwrap();
    assert!(forest.verify_nonmembership(&proof, M, K, LAM));
}

#[test]
fn fixture_49k_membership_proof() {
    // 49151 = 0b1011111111111111 → 15-tree MMR, maximally fragmented for this size.
    let mut forest = common::load_or_generate(49151, true);
    let i = 24575;
    let (tree_idx, local_idx) = forest.locate_by_global_index(i).unwrap();
    let proof = forest
        .prove_membership_by_index(tree_idx, local_idx, &common::fixture_key(i), &common::fixture_val(i))
        .unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    assert!(FMNForest::verify_membership(&proof, &tree_root, M, K, LAM));
}

#[test]
fn fixture_65k_membership_proof() {
    let mut forest = common::load_or_generate(65582, true);
    let i = 32791;
    let (tree_idx, local_idx) = forest.locate_by_global_index(i).unwrap();
    let proof = forest
        .prove_membership_by_index(tree_idx, local_idx, &common::fixture_key(i), &common::fixture_val(i))
        .unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    assert!(FMNForest::verify_membership(&proof, &tree_root, M, K, LAM));
}

#[test]
fn fixture_115k_membership_proof() {
    let mut forest = common::load_or_generate(115011, true);
    let i = 57505;
    let (tree_idx, local_idx) = forest.locate_by_global_index(i).unwrap();
    let proof = forest
        .prove_membership_by_index(tree_idx, local_idx, &common::fixture_key(i), &common::fixture_val(i))
        .unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    assert!(FMNForest::verify_membership(&proof, &tree_root, M, K, LAM));
}
