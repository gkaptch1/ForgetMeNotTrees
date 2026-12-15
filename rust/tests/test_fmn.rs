//! Correctness tests for Bloom filter + FMN tree.

use merkle_bloom::bloom::{derive_bloom_bit_zero, zero_subtree_hash, BloomChunkProof, SimpleBloom};
use merkle_bloom::fmn::{leaf_digest, FMNForest, FMNNode, FMNTree};
use merkle_bloom::trie::EntryTrie;
use merkle_bloom::proofs::{MembershipProof, NonMembershipProof};
use merkle_bloom::{h, INNER_HASH_PREFIX, LEAF_PREFIX, NODE_PREFIX};

// Small params, so filters stay tiny and saturate quickly.
const M: u32 = 6;
const K: u32 = 2;
const LAM: u32 = 8;
/// Leaves per bucket: 4, so a forest of a dozen leaves has both
/// filtered nodes (sizes 1..=4) and bare ones above them.
const L: u64 = 4;


fn make_forest(n: usize) -> FMNForest {
    let mut f = FMNForest::new(M, K, LAM, 1, L);
    for i in 0..n {
        f.append(
            format!("key-{i}").as_bytes(),
            format!("val-{i}").as_bytes(),
        );
    }
    f
}

// ---------------------------------------------------------------------------
// SimpleBloom
// ---------------------------------------------------------------------------

#[test]
fn bloom_add_contains() {
    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(b"hello");
    bf.add(b"world");
    assert!(bf.contains(b"hello"));
    assert!(bf.contains(b"world"));
    assert!(!bf.contains(b"nope"));
}

#[test]
fn bloom_combine_or_no_shadowing() {
    let mut bf1 = SimpleBloom::new(M, K, LAM);
    let mut bf2 = SimpleBloom::new(M, K, LAM);
    bf1.add(b"a");
    bf2.add(b"b");
    let combined = bf1.combine_or(&bf2);
    assert!(combined.contains(b"a"));
    assert!(combined.contains(b"b"));
    // Verify bits are ORed correctly
    let expected: Vec<u8> = bf1.bits.iter().zip(bf2.bits.iter()).map(|(a, b)| a | b).collect();
    assert_eq!(combined.bits, expected);
}

#[test]
fn bloom_combine_or_is_union() {
    let mut bf1 = SimpleBloom::new(M, K, LAM);
    let mut bf2 = SimpleBloom::new(M, K, LAM);
    for i in 0..5usize {
        bf1.add(format!("k{i}").as_bytes());
    }
    for i in 5..10usize {
        bf2.add(format!("k{i}").as_bytes());
    }
    let combined = bf1.combine_or(&bf2);
    for i in 0..10usize {
        assert!(combined.contains(format!("k{i}").as_bytes()), "missing k{i}");
    }
}

#[test]
fn bloom_copy_is_independent() {
    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(b"x");
    let mut cp = bf.clone();
    cp.add(b"y");
    assert!(!bf.contains(b"y"));
    assert!(cp.contains(b"x"));
}

#[test]
fn bloom_raw_bytes_length() {
    let bf = SimpleBloom::new(M, K, LAM);
    assert_eq!(bf.raw_bytes().len(), (1 << M) / 8);
}

// ---------------------------------------------------------------------------
// Bloom-Merkle tree and zero-bit proofs
// ---------------------------------------------------------------------------

#[test]
fn bloom_merkleize_consistent() {
    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(b"foo");
    let r1 = bf.merkleize();
    let r2 = bf.merkleize();
    assert_eq!(r1, r2);
    assert_eq!(r1.len(), 32);
}

#[test]
fn bloom_merkleize_changes_with_bits() {
    let mut bf = SimpleBloom::new(M, K, LAM);
    let r1 = bf.merkleize();
    bf.add(b"change");
    let r2 = bf.merkleize();
    assert_ne!(r1, r2);
}

#[test]
fn bloom_sparse_zero_subtrees() {
    // SMALL: m=6, k=2, lam=8 → 8 chunks = 2^3, so root height = 3
    let bf = SimpleBloom::new(M, K, LAM); // empty → all-zero
    assert_eq!(bf.merkleize(), zero_subtree_hash(3));

    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(b"key");
    let bloom_root = bf.merkleize();
    assert_ne!(bloom_root, zero_subtree_hash(3));

    // A zero-bit proof for an absent key reconstructs the committed root.
    let proof = bf.check_and_prove_zero(b"absent").expect("a zero bit for an absent key");
    assert_eq!(derive_bloom_bit_zero(b"absent", M, K, LAM, &proof), Some(bloom_root));
}

#[test]
fn bloom_zero_proof_and_derive() {
    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(b"present");
    let bloom_root = bf.merkleize();
    let proof = bf.check_and_prove_zero(b"absent").unwrap();
    assert_eq!(derive_bloom_bit_zero(b"absent", M, K, LAM, &proof), Some(bloom_root));
}

#[test]
fn bloom_zero_proof_none_for_present_key() {
    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(b"key");
    assert!(bf.check_and_prove_zero(b"key").is_none());
}

#[test]
fn bloom_zero_proof_wrong_root_fails() {
    let bf = SimpleBloom::new(M, K, LAM);
    let proof = bf.check_and_prove_zero(b"absent").unwrap();
    assert_ne!(derive_bloom_bit_zero(b"absent", M, K, LAM, &proof), Some([0u8; 32]));
}

#[test]
fn bloom_chunk_proof_serialization() {
    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(b"test");
    let bloom_root = bf.merkleize();
    let proof = bf.check_and_prove_zero(b"absent").unwrap();
    let raw = proof.serialize();
    let (proof2, _) = BloomChunkProof::deserialize(&raw, 0).unwrap();
    assert_eq!(proof2.chunk_index, proof.chunk_index);
    assert_eq!(proof2.chunk_bytes, proof.chunk_bytes);
    assert_eq!(proof2.bit_position, proof.bit_position);
    assert_eq!(proof2.path, proof.path);
    assert_eq!(derive_bloom_bit_zero(b"absent", M, K, LAM, &proof2), Some(bloom_root));
}

// ---------------------------------------------------------------------------
// FMN node hashes
// ---------------------------------------------------------------------------

#[test]
fn fmn_leaf_hash_formula() {
    // A leaf commits to its trie root, its filter and its entry count —
    // not to any one entry's bytes, and not to an epoch: its position in
    // the forest is its epoch.
    let entries: Vec<(Vec<u8>, Vec<u8>)> =
        vec![(b"k".to_vec(), b"v".to_vec()), (b"k2".to_vec(), b"v2".to_vec())];
    let node = FMNNode::leaf(entries.clone(), M, K, LAM);

    let mut bf = SimpleBloom::new(M, K, LAM);
    for (label, _) in &entries {
        bf.add(label);
    }
    let bloom_root = bf.merkleize();
    let trie_root = EntryTrie::build(entries).unwrap().root();

    let mut data = vec![LEAF_PREFIX];
    data.extend_from_slice(&trie_root);
    data.extend_from_slice(&bloom_root);
    data.extend_from_slice(&2u32.to_be_bytes());
    assert_eq!(node.hash, h(&data));
    assert_eq!(node.hash, leaf_digest(&trie_root, &bloom_root, 2));
}

#[test]
fn fmn_parent_hash_formula() {
    // Build a 2-leaf forest; roots[0] is the parent node.
    let mut f = FMNForest::new(M, K, LAM, 1, L);
    f.append(b"a", b"va");
    f.append(b"b", b"vb");
    let parent = &f.roots[0];
    let left = parent.left.as_ref().unwrap();
    let right = parent.right.as_ref().unwrap();

    let bf = left.get_bloom(M, K, LAM).combine_or(&right.get_bloom(M, K, LAM));
    let bloom_root = bf.merkleize();

    let mut inner_data = vec![INNER_HASH_PREFIX];
    inner_data.extend_from_slice(&left.hash);
    inner_data.extend_from_slice(&right.hash);
    let inner = h(&inner_data);

    let mut node_data = vec![NODE_PREFIX];
    node_data.extend_from_slice(&inner);
    node_data.extend_from_slice(&bloom_root);
    assert_eq!(parent.hash, h(&node_data));
}

#[test]
fn fmn_kv_key_tracked_not_value() {
    let node = FMNNode::leaf(vec![(b"key".to_vec(), b"value".to_vec())], M, K, LAM);
    assert!(node.get_bloom(M, K, LAM).contains(b"key"));
    assert!(!node.get_bloom(M, K, LAM).contains(b"value"));
}

#[test]
fn fmn_different_values_different_hashes() {
    let n1 = FMNNode::leaf(vec![(b"k".to_vec(), b"v1".to_vec())], M, K, LAM);
    let n2 = FMNNode::leaf(vec![(b"k".to_vec(), b"v2".to_vec())], M, K, LAM);
    assert_ne!(n1.hash, n2.hash);
    // Bloom filters are identical (only key tracked)
    assert_eq!(n1.bloom_root, n2.bloom_root);
}

// ---------------------------------------------------------------------------
// FMN tree membership
// ---------------------------------------------------------------------------

#[test]
fn membership_single_leaf() {
    let mut forest = make_forest(1);
    let proof = forest.prove_membership_by_index(0, 0, b"key-0").unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    assert!(FMNTree::verify_membership(&proof, &tree_root, M, K, LAM, L));
}

#[test]
fn membership_power_of_two() {
    let mut forest = make_forest(8);
    for i in 0..8usize {
        let (tree_idx, local_idx) = forest.locate_by_global_index(i).unwrap();
        let proof = forest
            .prove_membership_by_index(tree_idx, local_idx, format!("key-{i}").as_bytes())
            .unwrap();
        let tree_root = forest.roots[proof.tree_index as usize].hash;
        assert!(
            FMNTree::verify_membership(&proof, &tree_root, M, K, LAM, L),
            "failed for i={i}"
        );
    }
}

#[test]
fn membership_non_power_of_two() {
    let mut forest = make_forest(10); // trees of size 8 + 2
    for i in 0..10usize {
        let (tree_idx, local_idx) = forest.locate_by_global_index(i).unwrap();
        let proof = forest
            .prove_membership_by_index(tree_idx, local_idx, format!("key-{i}").as_bytes())
            .unwrap();
        let tree_root = forest.roots[proof.tree_index as usize].hash;
        assert!(
            FMNTree::verify_membership(&proof, &tree_root, M, K, LAM, L),
            "failed for i={i}"
        );
    }
}

#[test]
fn membership_wrong_key_fails() {
    let mut forest = make_forest(4);
    let proof = forest.prove_membership_by_index(0, 0, b"key-0").unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    let bad_proof = MembershipProof { key: b"wrong-key".to_vec(), ..proof.clone() };
    assert!(!FMNTree::verify_membership(&bad_proof, &tree_root, M, K, LAM, L));
}

#[test]
fn membership_wrong_value_fails() {
    let mut forest = make_forest(4);
    let proof = forest.prove_membership_by_index(0, 0, b"key-0").unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    let bad_proof = MembershipProof { value: b"wrong-val".to_vec(), ..proof.clone() };
    assert!(!FMNTree::verify_membership(&bad_proof, &tree_root, M, K, LAM, L));
}

#[test]
fn membership_proof_serialization() {
    let mut forest = make_forest(4);
    let (tree_idx, local_idx) = forest.locate_by_global_index(2).unwrap();
    let proof = forest.prove_membership_by_index(tree_idx, local_idx, b"key-2").unwrap();
    let raw = proof.serialize();
    let (proof2, _) = MembershipProof::deserialize(&raw, 0, L).unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    assert!(FMNTree::verify_membership(&proof2, &tree_root, M, K, LAM, L));
    // Serialization is deterministic
    assert_eq!(proof.serialize().len(), proof2.serialize().len());
}

// ---------------------------------------------------------------------------
// FMN tree non-membership
// ---------------------------------------------------------------------------

#[test]
fn nonmembership_absent_key() {
    let mut forest = make_forest(8);
    let proof = forest.prove_nonmembership(b"not-in-forest").unwrap();
    // make_forest(8) builds a single perfect-pow-2 tree of size 8, so the
    // forest-level proof and the per-tree proof are identical.
    assert_eq!(forest.roots.len(), 1);
    let root = &forest.roots[0];
    assert!(FMNTree::verify_nonmembership(&proof, &root.hash, root.size as u64, M, K, LAM, L));
}

#[test]
fn nonmembership_multi_tree_absent() {
    let mut forest = make_forest(10); // 8+2 trees
    let proof = forest.prove_nonmembership(b"not-in-forest").unwrap();
    assert!(forest.verify_nonmembership(&proof, M, K, LAM));
}

#[test]
fn nonmembership_present_key_proof_rejects() {
    let mut forest = make_forest(4);
    match forest.prove_nonmembership(b"key-0") {
        Err(_) => {} // leaf false positive — acceptable
        Ok(proof) => assert!(!forest.verify_nonmembership(&proof, M, K, LAM)),
    }
}

#[test]
fn nonmembership_proof_serialization() {
    let mut forest = make_forest(4);
    let proof = forest.prove_nonmembership(b"absent").unwrap();
    let raw = proof.serialize();
    let (proof2, _) = NonMembershipProof::deserialize(&raw, 0).unwrap();
    assert!(forest.verify_nonmembership(&proof2, M, K, LAM));
}

// ---------------------------------------------------------------------------
// FMN forest
// ---------------------------------------------------------------------------

#[test]
fn forest_root_deterministic() {
    let mut f1 = make_forest(7);
    let mut f2 = make_forest(7);
    assert_eq!(f1.forest_root(), f2.forest_root());
}

#[test]
fn forest_root_changes_on_append() {
    let mut f = make_forest(4);
    let r1 = f.forest_root();
    f.append(b"new-key", b"new-val");
    assert_ne!(f.forest_root(), r1);
}

#[test]
fn forest_merge_consistency() {
    // Power-of-two aligned splits must produce the same root as sequential append.
    let mut f_seq = FMNForest::new(M, K, LAM, 1, L);
    for i in 0..8usize {
        f_seq.append(format!("k{i}").as_bytes(), format!("v{i}").as_bytes());
    }

    let mut f1 = FMNForest::new(M, K, LAM, 1, L);
    let mut f2 = FMNForest::new(M, K, LAM, 1, L);
    for i in 0..4usize {
        f1.append(format!("k{i}").as_bytes(), format!("v{i}").as_bytes());
    }
    for i in 4..8usize {
        f2.append(format!("k{i}").as_bytes(), format!("v{i}").as_bytes());
    }

    let mut f_merged = FMNForest::new(M, K, LAM, 1, L);
    f_merged.merge(&f1);
    f_merged.merge(&f2);
    assert_eq!(f_seq.forest_root(), f_merged.forest_root());
}

#[test]
fn forest_bulk_from() {
    let items: Vec<(Vec<u8>, Vec<u8>)> = (0..8usize)
        .map(|i| {
            (
                format!("key-{i}").into_bytes(),
                format!("val-{i}").into_bytes(),
            )
        })
        .collect();
    let mut f1 = FMNForest::bulk_from(items, M, K, LAM, 1, L);
    let mut f2 = make_forest(8);
    assert_eq!(f1.forest_root(), f2.forest_root());
}

#[test]
fn forest_len() {
    let mut f = make_forest(5);
    assert_eq!(f.len(), 5);
}

#[test]
fn forest_nonmembership_covers_all_trees() {
    let mut forest = make_forest(10); // 8+2 trees
    assert_eq!(forest.roots.len(), 2);
    let proof = forest.prove_nonmembership(b"absent-key").unwrap();
    assert!(forest.verify_nonmembership(&proof, M, K, LAM));
}
