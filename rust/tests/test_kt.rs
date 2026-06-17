//! End-to-end correctness tests for the Key Transparency system.

use merkle_bloom::fmn::FMNForest;
use merkle_bloom::key_transparency::{
    verify_bloom_aware_proof, verify_digest_only_proof, KTClient, KTServer,
};
use merkle_bloom::proofs::{LatestProof, MembershipProof};

// Small params matching Python SMALL = dict(m=6, k=2, lam=8)
const M: u32 = 6;
const K: u32 = 2;
const LAM: u32 = 8;

// Fake public keys (32 raw bytes each)
const PK1: &[u8] = b"pubkey-alice-version-1-----------";
const PK2: &[u8] = b"pubkey-alice-version-2-----------";
const PK3: &[u8] = b"pubkey-bob-version-1-------------";
const PK4: &[u8] = b"pubkey-carol-version-1-----------";
const PK5: &[u8] = b"pubkey-dave-version-1------------";

fn make_server() -> KTServer {
    KTServer::new(M, K, LAM)
}

fn make_client() -> KTClient {
    KTClient::new(M, K, LAM)
}

// ---------------------------------------------------------------------------
// 1. Single-epoch lookup
// ---------------------------------------------------------------------------

#[test]
fn lookup_after_single_epoch() {
    let mut server = make_server();
    let mut client = make_client();

    let bundle = server.add_epoch(&[("555-0001", PK1)]);
    assert!(client.update_from_epoch(&bundle));

    let result = server.lookup("555-0001").unwrap();
    assert_eq!(result.public_key, PK1);
    assert!(client.verify_lookup(&result));
}

#[test]
fn lookup_unknown_phone_returns_none() {
    let mut server = make_server();
    server.add_epoch(&[("555-0001", PK1)]);
    assert!(server.lookup("999-9999").is_none());
}

#[test]
fn lookup_wrong_root_fails() {
    let mut server = make_server();
    server.add_epoch(&[("555-0001", PK1)]);
    let result = server.lookup("555-0001").unwrap();
    // Tamper the tree root
    use merkle_bloom::key_transparency::LookupResult;
    let bad_result = LookupResult {
        phone: result.phone.clone(),
        public_key: result.public_key.clone(),
        epoch: result.epoch,
        tree_root_hash: [0u8; 32],
        membership_proof: result.membership_proof.clone(),
    };
    let client = make_client();
    assert!(!client.verify_lookup(&bad_result));
}

#[test]
fn lookup_multiple_phones_in_one_epoch() {
    let mut server = make_server();
    let mut client = make_client();

    let bundle = server.add_epoch(&[("alice", PK1), ("bob", PK3), ("carol", PK4)]);
    assert!(client.update_from_epoch(&bundle));

    for (phone, pk) in &[("alice", PK1), ("bob", PK3), ("carol", PK4)] {
        let result = server.lookup(phone).unwrap();
        assert_eq!(result.public_key.as_slice(), *pk);
        assert!(client.verify_lookup(&result));
    }
}

// ---------------------------------------------------------------------------
// 2. Multi-epoch lookup — key rotation
// ---------------------------------------------------------------------------

#[test]
fn latest_key_returned_after_rotation() {
    let mut server = make_server();
    let mut client = make_client();

    let b1 = server.add_epoch(&[("alice", PK1)]);
    let b2 = server.add_epoch(&[("alice", PK2)]);

    assert!(client.update_from_epoch(&b1));
    assert!(client.update_from_epoch(&b2));

    let result = server.lookup("alice").unwrap();
    assert_eq!(result.public_key, PK2);
    assert_eq!(result.epoch, 2);
    assert!(client.verify_lookup(&result));
}

#[test]
fn lookup_across_many_epochs() {
    let mut server = make_server();
    let mut client = make_client();

    for i in 0u8..5 {
        let pk = vec![i; 32];
        let bundle = server.add_epoch(&[("user-x", pk.as_slice())]);
        assert!(client.update_from_epoch(&bundle));
    }

    let result = server.lookup("user-x").unwrap();
    assert_eq!(result.public_key, vec![4u8; 32]);
    assert_eq!(result.epoch, 5);
    assert!(client.verify_lookup(&result));
}

// ---------------------------------------------------------------------------
// 3. Audit (non-membership since epoch)
// ---------------------------------------------------------------------------

#[test]
fn audit_no_new_entries() {
    let mut server = make_server();

    let phone_keys: Vec<(String, Vec<u8>)> = (0..15usize)
        .map(|i| (format!("phone-{i}"), vec![(i % 256) as u8; 32]))
        .collect();
    let entries: Vec<(&str, &[u8])> = phone_keys
        .iter()
        .map(|(p, k)| (p.as_str(), k.as_slice()))
        .collect();

    let b1 = server.add_epoch(&entries[0..8]);   // epoch 1 → 8-tree
    let b2 = server.add_epoch(&entries[8..12]);  // epoch 2 → 4-tree
    let b3 = server.add_epoch(&entries[12..15]); // epoch 3 → 2-tree + 1-tree

    let mut client = make_client();
    assert!(client.update_from_epoch(&b1));
    assert!(client.update_from_epoch(&b2));
    assert!(client.update_from_epoch(&b3));

    // Snapshot forest metadata before calling mutable methods.
    assert_eq!(server.forest.roots.len(), 4);
    assert_eq!(server.forest.roots[0].size, 8);
    assert_eq!(server.forest.roots[0].epoch, 1);
    assert_eq!(server.forest.roots[1].size, 4);
    assert_eq!(server.forest.roots[1].epoch, 2);
    assert_eq!(server.forest.roots[2].size, 2);
    assert_eq!(server.forest.roots[2].epoch, 3);
    assert_eq!(server.forest.roots[3].size, 1);
    assert_eq!(server.forest.roots[3].epoch, 3);
    // Copy old root hashes before audit() takes &mut server.
    let old_root_hashes: [u8; 64] = {
        let mut buf = [0u8; 64];
        buf[..32].copy_from_slice(&server.forest.roots[0].hash);
        buf[32..].copy_from_slice(&server.forest.roots[1].hash);
        buf
    };

    let audit = server.audit("alice", 2).unwrap();
    assert!(client.verify_audit(&audit));

    // Sanity check: at least one Epoch cover should appear for the
    // older trees (epochs 1 and 2 ≤ since_epoch = 2). The newer
    // epoch-3 trees should be covered by Bloom or LeafReveal covers.
    // Tile-coverage and epoch-bound validation for those Epoch covers
    // is already enforced by verify_audit above; this check just asserts
    // the prover used the pruning path rather than emitting Bloom-cover
    // work for the stale subtrees.
    let _ = old_root_hashes; // retained for diagnostic reference
    // The DFS-script for pruned-stale subtrees emits EPOCH tokens.
    // Confirm at least one EPOCH token appears, indicating staleness pruning
    // happened rather than full Bloom-cover descent.
    let n_epoch_covers = walk_count_tag(&audit.nonmembership_proof.script,
                                        merkle_bloom::proofs::TAG_EPOCH);
    assert!(
        n_epoch_covers >= 1,
        "expected ≥1 EPOCH cover for the stale subtrees pruned by since_epoch=2"
    );
}

/// Walk a DFS-script and count tokens with the given tag.
fn walk_count_tag(script: &[u8], target: u8) -> usize {
    use merkle_bloom::bloom::BloomChunkProof;
    let mut off = 0usize;
    let mut count = 0usize;
    while off < script.len() {
        let tag = script[off];
        off += 1;
        let body_end = match tag {
            0 /* DESCEND */     => off + 32 + 8,
            1 /* EPOCH */       => off + 32 + 32 + 8,
            2 /* BLOOM */       => {
                let after = off + 32 + 8;
                match BloomChunkProof::deserialize(script, after) {
                    Ok((_, next)) => next,
                    Err(_) => return count,
                }
            }
            3 /* LEAF_REVEAL */ => {
                let mut e = off + 8;
                if e + 2 > script.len() { return count; }
                let klen = u16::from_be_bytes(script[e..e+2].try_into().unwrap()) as usize;
                e += 2 + klen;
                if e + 2 > script.len() { return count; }
                let vlen = u16::from_be_bytes(script[e..e+2].try_into().unwrap()) as usize;
                e + 2 + vlen
            }
            _ => return count,
        };
        if tag == target { count += 1; }
        off = body_end;
    }
    count
}

#[test]
fn audit_covers_empty_forest_segment() {
    let mut server = make_server();
    let b1 = server.add_epoch(&[("alice", PK1)]);
    let mut client = make_client();
    assert!(client.update_from_epoch(&b1));

    let since = server.forest.current_epoch;
    let audit = server.audit("alice", since).unwrap();
    assert!(client.verify_audit(&audit));
    // Tile-coverage requires every leaf to be covered, even those
    // predating `since`. With one tree and one leaf, the prover emits
    // exactly one token (a stale LeafReveal); the verify_audit above
    // confirms the script terminates cleanly.
    let total_tokens = walk_count_tag(&audit.nonmembership_proof.script, 0)
        + walk_count_tag(&audit.nonmembership_proof.script, 1)
        + walk_count_tag(&audit.nonmembership_proof.script, 2)
        + walk_count_tag(&audit.nonmembership_proof.script, 3);
    assert_eq!(total_tokens, 1);
}

#[test]
fn audit_detects_existing_entry() {
    let mut server = make_server();
    server.add_epoch(&[("alice", PK1)]);
    server.add_epoch(&[("alice", PK2)]);
    // Alice IS in epoch-2 nodes, so prove_nonmembership_since must fail
    assert!(server.audit("alice", 1).is_none());
}

#[test]
fn audit_separate_from_membership() {
    let mut server = make_server();
    let b1 = server.add_epoch(&[("alice", PK1), ("bob", PK3)]);
    let mut client = make_client();
    assert!(client.update_from_epoch(&b1));

    let audit = server.audit("nobody", 0).unwrap();
    assert!(client.verify_audit(&audit));
}

// ---------------------------------------------------------------------------
// 4. Extension proof — digest-only
// ---------------------------------------------------------------------------

#[test]
fn verify_digest_only_first_epoch() {
    let mut server = make_server();
    let bundle = server.add_epoch(&[("alice", PK1), ("bob", PK3)]);
    assert!(verify_digest_only_proof(
        &bundle.old_root,
        &bundle.new_root,
        &bundle.digest_only_proof,
        M, K, LAM,
        bundle.epoch,
    ).is_some());
}

#[test]
fn verify_digest_only_second_epoch() {
    let mut server = make_server();
    let b1 = server.add_epoch(&[("alice", PK1)]);
    let b2 = server.add_epoch(&[("bob", PK3), ("carol", PK4)]);
    assert!(verify_digest_only_proof(&b1.old_root, &b1.new_root, &b1.digest_only_proof, M, K, LAM, b1.epoch).is_some());
    assert!(verify_digest_only_proof(&b2.old_root, &b2.new_root, &b2.digest_only_proof, M, K, LAM, b2.epoch).is_some());
}

#[test]
fn digest_only_wrong_new_root_fails() {
    let mut server = make_server();
    let bundle = server.add_epoch(&[("alice", PK1)]);
    assert!(verify_digest_only_proof(
        &bundle.old_root,
        &[0u8; 32],
        &bundle.digest_only_proof,
        M, K, LAM,
        bundle.epoch,
    ).is_none());
}

#[test]
fn digest_only_wrong_old_root_fails() {
    let mut server = make_server();
    server.add_epoch(&[("alice", PK1)]);
    let bundle = server.add_epoch(&[("bob", PK3)]);
    assert!(verify_digest_only_proof(
        &[0u8; 32],
        &bundle.new_root,
        &bundle.digest_only_proof,
        M, K, LAM,
        bundle.epoch,
    ).is_none());
}

#[test]
fn client_digest_only_via_update() {
    let mut server = make_server();
    let mut client = make_client();
    let b1 = server.add_epoch(&[("alice", PK1)]);
    let b2 = server.add_epoch(&[("bob", PK3)]);
    assert!(client.update_from_epoch(&b1));
    assert!(client.update_from_epoch(&b2));
    assert_eq!(client.current_root, Some(b2.new_root));
}

// ---------------------------------------------------------------------------
// 5. Extension proof — bloom-aware
// ---------------------------------------------------------------------------

#[test]
fn verify_bloom_aware_first_epoch() {
    let mut server = make_server();
    let bundle = server.add_epoch(&[("alice", PK1)]);
    let empty_indices: Vec<Vec<u32>> = vec![];
    assert!(verify_bloom_aware_proof(
        &[],
        &empty_indices,
        &bundle.new_root,
        &bundle.bloom_aware_proof,
        M, K, LAM,
        bundle.epoch,
    ).is_some());
}

#[test]
fn verify_bloom_aware_second_epoch() {
    let mut server = make_server();
    let b1 = server.add_epoch(&[("alice", PK1)]);
    let b2 = server.add_epoch(&[("bob", PK3)]);

    // Use verify_digest_only_proof to get summaries AND blooms for b1
    let (old_summaries_for_b2, old_blooms_for_b2) = verify_digest_only_proof(
        &b1.old_root,
        &b1.new_root,
        &b1.digest_only_proof,
        M, K, LAM,
        b1.epoch,
    ).unwrap();

    assert!(verify_bloom_aware_proof(
        &old_summaries_for_b2,
        &old_blooms_for_b2,
        &b2.new_root,
        &b2.bloom_aware_proof,
        M, K, LAM,
        b2.epoch,
    ).is_some());
}

#[test]
fn client_bloom_aware_verify() {
    let mut server = make_server();
    let mut client = make_client();
    let b1 = server.add_epoch(&[("alice", PK1)]);
    assert!(client.update_from_epoch(&b1));

    let old_root = client.current_root.unwrap();
    let b2 = server.add_epoch(&[("bob", PK3)]);
    assert!(client.verify_bloom_aware_extension(&b2, &old_root));
}

#[test]
fn bloom_aware_wrong_summaries_fails() {
    let mut server = make_server();
    let mut client = make_client();
    let b1 = server.add_epoch(&[("alice", PK1)]);
    assert!(client.update_from_epoch(&b1));

    let b2 = server.add_epoch(&[("bob", PK3)]);
    assert!(!client.verify_bloom_aware_extension(&b2, &[0u8; 32]));
}

// ---------------------------------------------------------------------------
// 6. Latest-entry proof
// ---------------------------------------------------------------------------

#[test]
fn latest_single_entry_is_latest() {
    let mut server = make_server();
    let mut client = make_client();
    let b1 = server.add_epoch(&[("alice", PK1)]);
    assert!(client.update_from_epoch(&b1));

    let bundle = server.prove_latest("alice").unwrap();
    assert_eq!(bundle.public_key, PK1);
    assert!(client.verify_latest(&bundle));
}

#[test]
fn latest_after_rotation() {
    let mut server = make_server();
    let mut client = make_client();

    let b1 = server.add_epoch(&[("alice", PK1), ("bob", PK3), ("carol", PK4), ("dave", PK5)]);
    assert!(client.update_from_epoch(&b1));
    let b2 = server.add_epoch(&[("alice", PK2)]);
    assert!(client.update_from_epoch(&b2));

    let bundle = server.prove_latest("alice").unwrap();
    assert_eq!(bundle.public_key, PK2);
    assert_eq!(bundle.entry_epoch, 2);
    assert!(client.verify_latest(&bundle));
}

#[test]
fn latest_proof_for_unknown_phone_is_none() {
    let mut server = make_server();
    server.add_epoch(&[("alice", PK1)]);
    assert!(server.prove_latest("nobody").is_none());
}

#[test]
fn stale_entry_cannot_be_proved_latest() {
    let mut server = make_server();
    server.add_epoch(&[("alice", PK1), ("bob", PK3), ("carol", PK4), ("dave", PK5)]);
    server.add_epoch(&[("alice", PK2)]);
    // Epoch-1 alice entry is stale — BFS finds the epoch-2 leaf
    assert!(server.forest.prove_latest(b"alice", 1).is_err());
}

#[test]
fn latest_proof_serialization() {
    let mut server = make_server();
    server.add_epoch(&[("alice", PK1)]);

    let bundle = server.prove_latest("alice").unwrap();
    let raw = bundle.latest_proof.serialize();
    let (lp2, _) = LatestProof::deserialize(&raw, 0).unwrap();
    assert_eq!(lp2, bundle.latest_proof);
}

#[test]
fn same_phone_twice_in_same_epoch() {
    let mut server = make_server();
    let b1 = server.add_epoch(&[("alice", PK1), ("alice", PK2)]);

    // Lookup returns the later entry
    let result = server.lookup("alice").unwrap();
    assert_eq!(result.public_key, PK2);

    let mut client = make_client();
    assert!(client.update_from_epoch(&b1));
    assert!(client.verify_lookup(&result));

    // prove_latest fails: duplicate same-epoch entries
    assert!(server.prove_latest("alice").is_none());
    assert!(server.forest.prove_latest(b"alice", 1).is_err());
}

#[test]
fn latest_multi_tree_forest() {
    let mut server = make_server();
    let mut client = make_client();

    let b1 = server.add_epoch(&[("alice", PK1)]);
    assert!(client.update_from_epoch(&b1));
    let b2 = server.add_epoch(&[("bob", PK3), ("carol", PK4), ("dave", PK5)]);
    assert!(client.update_from_epoch(&b2));

    let bundle = server.prove_latest("alice").unwrap();
    assert_eq!(bundle.public_key, PK1);
    assert!(client.verify_latest(&bundle));
}

// ---------------------------------------------------------------------------
// 7. Epoch monotonicity in membership
// ---------------------------------------------------------------------------

#[test]
fn tampered_leaf_epoch_fails_membership() {
    let mut server = make_server();
    server.add_epoch(&[("alice", PK1)]);
    let result = server.lookup("alice").unwrap();
    let tree_root = result.tree_root_hash;
    let mp = result.membership_proof;

    let bad_mp = MembershipProof {
        leaf_epoch: mp.leaf_epoch + 1,
        ..mp.clone()
    };
    assert!(!FMNForest::verify_membership(&bad_mp, &tree_root, M, K, LAM));
}

#[test]
fn tampered_parent_epoch_fails_membership() {
    let mut server = make_server();
    server.add_epoch(&[("alice", PK1), ("bob", PK3)]);
    let result = server.lookup("alice").unwrap();
    let tree_root = result.tree_root_hash;
    let mp = result.membership_proof;

    if mp.path.is_empty() {
        return; // single leaf, skip
    }

    // Tamper: set parent_epoch of the first level to 0, but set leaf_epoch higher
    let mut bad_path = mp.path.clone();
    use merkle_bloom::proofs::MembershipLevel;
    bad_path[0] = MembershipLevel {
        parent_epoch: 0,
        ..bad_path[0].clone()
    };
    let bad_mp = MembershipProof {
        leaf_epoch: mp.leaf_epoch + 5, // leaf > parent → monotonicity violation
        path: bad_path,
        ..mp.clone()
    };
    assert!(!FMNForest::verify_membership(&bad_mp, &tree_root, M, K, LAM));
}

// ---------------------------------------------------------------------------
// 8. Client state machine
// ---------------------------------------------------------------------------

#[test]
fn sequential_epoch_updates() {
    let mut server = make_server();
    let mut client = make_client();

    for i in 0..3usize {
        let pk = vec![i as u8; 32];
        let bundle = server.add_epoch(&[(&format!("user-{i}"), pk.as_slice())]);
        assert!(client.update_from_epoch(&bundle), "failed at epoch {}", i + 1);
        assert_eq!(client.current_epoch, (i + 1) as u64);
    }
}

#[test]
fn out_of_order_epoch_rejected() {
    let mut server = make_server();
    let mut client = make_client();

    let b1 = server.add_epoch(&[("alice", PK1)]);
    server.add_epoch(&[("bob", PK3)]);

    assert!(client.update_from_epoch(&b1));
    // Replaying b1 should fail: old_root no longer matches
    assert!(!client.update_from_epoch(&b1));
}

#[test]
fn genesis_epoch_accepted() {
    let mut server = make_server();
    let mut client = make_client();
    let bundle = server.add_epoch(&[("alice", PK1)]);
    assert_eq!(bundle.old_root, [0u8; 32]);
    assert!(client.update_from_epoch(&bundle));
}

#[test]
fn client_root_matches_server() {
    let mut server = make_server();
    let mut client = make_client();
    for i in 0..4usize {
        let pk = vec![i as u8; 32];
        let bundle = server.add_epoch(&[(&format!("phone-{i}"), pk.as_slice())]);
        client.update_from_epoch(&bundle);
    }
    assert_eq!(client.current_root, Some(server.forest.forest_root()));
}

#[test]
fn full_workflow() {
    let mut server = make_server();
    let mut client = make_client();

    let b1 = server.add_epoch(&[("alice", PK1), ("bob", PK3), ("carol", PK4), ("dave", PK5)]);
    assert!(client.update_from_epoch(&b1));
    let b2 = server.add_epoch(&[("alice", PK2)]);
    assert!(client.update_from_epoch(&b2));

    let lookup = server.lookup("alice").unwrap();
    assert_eq!(lookup.public_key, PK2);
    assert!(client.verify_lookup(&lookup));

    // Alice IS in epoch-2 nodes → audit since epoch 1 must fail
    assert!(server.audit("alice", 1).is_none());

    // Audit since epoch 2 → no newer alice entries
    let audit = server.audit("alice", 2).unwrap();
    assert!(client.verify_audit(&audit));

    // Latest proof for alice
    let latest = server.prove_latest("alice").unwrap();
    assert_eq!(latest.public_key, PK2);
    assert!(client.verify_latest(&latest));
}
