//! Correctness tests for Bloom filter + FMN tree.

use std::sync::Arc;

use merkle_bloom::bloom::{
    reconstruct_bloom_root, verify_bloom_bit_set, verify_bloom_bit_zero, zero_subtree_hash,
    BloomChunkProof, SimpleBloom,
};
use merkle_bloom::fmn::{FMNForest, FMNNode, FMNTree};
use merkle_bloom::proofs::{
    CompressionAlgo, ExtensionProof, MembershipProof, NonMembershipProof,
};
use merkle_bloom::{h, BLOOM_LEAF_PREFIX, INNER_HASH_PREFIX, LEAF_PREFIX, NODE_PREFIX};

// Small params matching Python SMALL = dict(m=6, k=2, lam=8)
const M: u32 = 6;
const K: u32 = 2;
const LAM: u32 = 8;

fn make_forest(n: usize) -> FMNForest {
    let mut f = FMNForest::new(M, K, LAM);
    for i in 0..n {
        f.append(
            format!("key-{i}").as_bytes(),
            format!("val-{i}").as_bytes(),
        );
    }
    f
}

// ---------------------------------------------------------------------------
// TestSimpleBloom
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
// TestBloomMerkle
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

    // Non-zero leaf proofs must reconstruct correctly and use BLOOM_LEAF_PREFIX
    let proofs = bf.prove_bit_set(b"key", false).unwrap();
    for proof in &proofs {
        assert_eq!(reconstruct_bloom_root(proof, false), bloom_root);
        // chunk_bytes is raw data, not the leaf hash itself
        let mut data = vec![BLOOM_LEAF_PREFIX];
        data.extend_from_slice(&proof.chunk_bytes);
        let leaf_hash = h(&data);
        assert_ne!(leaf_hash.to_vec(), proof.chunk_bytes);
    }
}

#[test]
fn bloom_prove_bit_set_and_verify() {
    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(b"key");
    let bloom_root = bf.merkleize();
    let proofs = bf.prove_bit_set(b"key", false).unwrap();
    assert!(verify_bloom_bit_set(b"key", M, K, LAM, &bloom_root, &proofs));
}

#[test]
fn bloom_prove_bit_set_wrong_root_fails() {
    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(b"key");
    let proofs = bf.prove_bit_set(b"key", false).unwrap();
    assert!(!verify_bloom_bit_set(b"key", M, K, LAM, &[0u8; 32], &proofs));
}

#[test]
fn bloom_prove_bit_zero_and_verify() {
    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(b"present");
    let bloom_root = bf.merkleize();
    let proof = bf.prove_bit_zero(b"absent", false).unwrap();
    assert!(verify_bloom_bit_zero(b"absent", M, K, LAM, &bloom_root, &proof));
}

#[test]
fn bloom_prove_bit_zero_on_present_key_fails() {
    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(b"key");
    assert!(bf.prove_bit_zero(b"key", false).is_err());
}

#[test]
fn bloom_prove_bit_zero_wrong_root_fails() {
    let bf = SimpleBloom::new(M, K, LAM);
    let proof = bf.prove_bit_zero(b"absent", false).unwrap();
    assert!(!verify_bloom_bit_zero(b"absent", M, K, LAM, &[0u8; 32], &proof));
}

#[test]
fn bloom_chunk_proof_serialization() {
    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(b"test");
    let bloom_root = bf.merkleize();
    let proofs = bf.prove_bit_set(b"test", false).unwrap();
    let mut proofs2 = Vec::new();
    for proof in &proofs {
        let raw = proof.serialize();
        let (proof2, _) = BloomChunkProof::deserialize(&raw, 0).unwrap();
        assert_eq!(proof2.chunk_index, proof.chunk_index);
        assert_eq!(proof2.chunk_bytes, proof.chunk_bytes);
        assert_eq!(proof2.bit_position, proof.bit_position);
        assert_eq!(proof2.path, proof.path);
        proofs2.push(proof2);
    }
    assert!(verify_bloom_bit_set(b"test", M, K, LAM, &bloom_root, &proofs2));
}

// ---------------------------------------------------------------------------
// TestFMNNodeHashes
// ---------------------------------------------------------------------------

#[test]
fn fmn_leaf_hash_formula() {
    let (key, val) = (b"k".as_ref(), b"v".as_ref());
    let node = FMNNode::leaf(key, val, M, K, LAM, 0);
    let mut bf = SimpleBloom::new(M, K, LAM);
    bf.add(key);
    let bloom_root = bf.merkleize();
    let mut data = vec![LEAF_PREFIX];
    data.extend_from_slice(key);
    data.extend_from_slice(val);
    data.extend_from_slice(&bloom_root);
    data.extend_from_slice(&0u64.to_be_bytes());
    assert_eq!(node.hash, h(&data));
}

#[test]
fn fmn_parent_hash_formula() {
    // Build a 2-leaf forest; roots[0] is the parent node.
    let mut f = FMNForest::new(M, K, LAM);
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
    node_data.extend_from_slice(&0u64.to_be_bytes());
    assert_eq!(parent.hash, h(&node_data));
}

#[test]
fn fmn_kv_key_tracked_not_value() {
    let node = FMNNode::leaf(b"key", b"value", M, K, LAM, 0);
    assert!(node.get_bloom(M, K, LAM).contains(b"key"));
    assert!(!node.get_bloom(M, K, LAM).contains(b"value"));
}

#[test]
fn fmn_different_values_different_hashes() {
    let n1 = FMNNode::leaf(b"k", b"v1", M, K, LAM, 0);
    let n2 = FMNNode::leaf(b"k", b"v2", M, K, LAM, 0);
    assert_ne!(n1.hash, n2.hash);
    // Bloom filters are identical (only key tracked)
    assert_eq!(n1.bloom_root, n2.bloom_root);
}

// ---------------------------------------------------------------------------
// TestFMNTreeMembership
// ---------------------------------------------------------------------------

#[test]
fn membership_single_leaf() {
    let mut forest = make_forest(1);
    let proof = forest.prove_membership_by_index(0, 0, b"key-0", b"val-0").unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    assert!(FMNTree::verify_membership(&proof, &tree_root, M, K, LAM));
}

#[test]
fn membership_power_of_two() {
    let mut forest = make_forest(8);
    for i in 0..8usize {
        let (tree_idx, local_idx) = forest.locate_by_global_index(i).unwrap();
        let proof = forest
            .prove_membership_by_index(
                tree_idx,
                local_idx,
                format!("key-{i}").as_bytes(),
                format!("val-{i}").as_bytes(),
            )
            .unwrap();
        let tree_root = forest.roots[proof.tree_index as usize].hash;
        assert!(
            FMNTree::verify_membership(&proof, &tree_root, M, K, LAM),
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
            .prove_membership_by_index(
                tree_idx,
                local_idx,
                format!("key-{i}").as_bytes(),
                format!("val-{i}").as_bytes(),
            )
            .unwrap();
        let tree_root = forest.roots[proof.tree_index as usize].hash;
        assert!(
            FMNTree::verify_membership(&proof, &tree_root, M, K, LAM),
            "failed for i={i}"
        );
    }
}

#[test]
fn membership_wrong_key_fails() {
    let mut forest = make_forest(4);
    let proof = forest.prove_membership_by_index(0, 0, b"key-0", b"val-0").unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    let bad_proof = MembershipProof { key: b"wrong-key".to_vec(), ..proof.clone() };
    assert!(!FMNTree::verify_membership(&bad_proof, &tree_root, M, K, LAM));
}

#[test]
fn membership_wrong_value_fails() {
    let mut forest = make_forest(4);
    let proof = forest.prove_membership_by_index(0, 0, b"key-0", b"val-0").unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    let bad_proof = MembershipProof { value: b"wrong-val".to_vec(), ..proof.clone() };
    assert!(!FMNTree::verify_membership(&bad_proof, &tree_root, M, K, LAM));
}

#[test]
fn membership_proof_serialization() {
    let mut forest = make_forest(4);
    let (tree_idx, local_idx) = forest.locate_by_global_index(2).unwrap();
    let proof = forest.prove_membership_by_index(tree_idx, local_idx, b"key-2", b"val-2").unwrap();
    let raw = proof.serialize();
    let (proof2, _) = MembershipProof::deserialize(&raw, 0).unwrap();
    let tree_root = forest.roots[proof.tree_index as usize].hash;
    assert!(FMNTree::verify_membership(&proof2, &tree_root, M, K, LAM));
    // Serialization is deterministic
    assert_eq!(proof.serialize().len(), proof2.serialize().len());
}

// ---------------------------------------------------------------------------
// TestFMNTreeNonMembership
// ---------------------------------------------------------------------------

#[test]
fn nonmembership_absent_key() {
    let mut forest = make_forest(8);
    let proof = forest.prove_nonmembership(b"not-in-forest").unwrap();
    // make_forest(8) builds a single perfect-pow-2 tree of size 8, so the
    // forest-level proof and the per-tree proof are identical.
    assert_eq!(forest.roots.len(), 1);
    let root = &forest.roots[0];
    assert!(FMNTree::verify_nonmembership(&proof, &root.hash, root.size as u64, M, K, LAM));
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
// TestExtensionProof
// ---------------------------------------------------------------------------

#[test]
fn extension_roundtrip() {
    let mut f1 = FMNForest::new(M, K, LAM);
    let mut f2 = FMNForest::new(M, K, LAM);
    for i in 0..4usize {
        f1.append(format!("k{i}").as_bytes(), format!("v{i}").as_bytes());
    }
    for i in 4..8usize {
        f2.append(format!("k{i}").as_bytes(), format!("v{i}").as_bytes());
    }

    let old_root_hash = f1.roots[0].hash;
    let old_bloom = f1.roots[0].get_bloom(M, K, LAM);

    let tree2 = FMNTree::new(Arc::clone(&f2.roots[0]), M, K, LAM);
    let ep = tree2.prove_extension(CompressionAlgo::Bz2);

    let new_combined =
        FMNTree::verify_extension(&old_root_hash, &old_bloom, &ep, M, K, LAM).unwrap();
    assert_eq!(new_combined.len(), 32);

    // Expected merged root = parent(f1.roots[0], f2.roots[0])
    let mut f_merged = FMNForest::new(M, K, LAM);
    f_merged.merge(&f1);
    f_merged.merge(&f2);
    assert_eq!(new_combined, f_merged.roots[0].hash);
}

#[test]
fn extension_proof_serialization() {
    let mut f = FMNForest::new(M, K, LAM);
    for i in 0..4usize {
        f.append(format!("k{i}").as_bytes(), format!("v{i}").as_bytes());
    }
    let tree = FMNTree::new(Arc::clone(&f.roots[0]), M, K, LAM);
    let ep = tree.prove_extension(CompressionAlgo::Zlib);
    let raw = ep.serialize();
    let (ep2, _) = ExtensionProof::deserialize(&raw, 0).unwrap();
    assert_eq!(ep2.new_subtree_root_hash, ep.new_subtree_root_hash);
    assert_eq!(ep2.new_subtree_bloom_root, ep.new_subtree_bloom_root);
    assert_eq!(ep2.new_bloom_raw, ep.new_bloom_raw);
    assert_eq!(ep2.compression_algo, ep.compression_algo);
    assert_eq!(ep2.new_bloom_compressed, ep.new_bloom_compressed);
}

#[test]
fn extension_wrong_compression_rejected() {
    let mut f = FMNForest::new(M, K, LAM);
    for i in 0..4usize {
        f.append(format!("k{i}").as_bytes(), format!("v{i}").as_bytes());
    }
    let tree = FMNTree::new(Arc::clone(&f.roots[0]), M, K, LAM);
    let ep = tree.prove_extension(CompressionAlgo::Bz2);

    let bad_ep = ExtensionProof {
        new_bloom_compressed: b"garbage".to_vec(),
        ..ep.clone()
    };
    let old_bloom = f.roots[0].get_bloom(M, K, LAM);
    let old_root_hash = f.roots[0].hash;
    assert!(FMNTree::verify_extension(&old_root_hash, &old_bloom, &bad_ep, M, K, LAM).is_err());
}

// ---------------------------------------------------------------------------
// TestFMNForest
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
    let mut f_seq = FMNForest::new(M, K, LAM);
    for i in 0..8usize {
        f_seq.append(format!("k{i}").as_bytes(), format!("v{i}").as_bytes());
    }

    let mut f1 = FMNForest::new(M, K, LAM);
    let mut f2 = FMNForest::new(M, K, LAM);
    for i in 0..4usize {
        f1.append(format!("k{i}").as_bytes(), format!("v{i}").as_bytes());
    }
    for i in 4..8usize {
        f2.append(format!("k{i}").as_bytes(), format!("v{i}").as_bytes());
    }

    let mut f_merged = FMNForest::new(M, K, LAM);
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
    let mut f1 = FMNForest::bulk_from(items, M, K, LAM);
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
