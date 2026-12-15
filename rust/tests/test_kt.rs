//! End-to-end correctness tests for the Key Transparency system.

mod common;

use common::{RefServer, RefVerify};
use merkle_bloom::fmn::FMNForest;
use merkle_bloom::key_transparency::{
    verify_bloom_aware_proof, verify_digest_only_proof, KTClient, OldBloomTrust, PendingFilter,
};
use merkle_bloom::proofs::{LatestProof, MembershipProof};

// Small params (m=6, k=2, lam=8)
const M: u32 = 6;
const K: u32 = 2;
const LAM: u32 = 8;
/// Leaves per bucket: 4, so the forests here span the boundary —
/// sizes 1..=4 carry a filter, anything above is bare. Every auditor test
/// in this file therefore exercises both node forms and the switch
/// mid-cascade.
const L: u64 = 4;

// Fake public keys (32 raw bytes each)
const PK1: &[u8] = b"pubkey-alice-version-1-----------";
const PK2: &[u8] = b"pubkey-alice-version-2-----------";
const PK3: &[u8] = b"pubkey-bob-version-1-------------";
const PK4: &[u8] = b"pubkey-carol-version-1-----------";
const PK5: &[u8] = b"pubkey-dave-version-1------------";

// One commit is one leaf, so an epoch batch is one multi-entry leaf.
fn make_server() -> RefServer {
    RefServer::new(M, K, LAM, 0, L)
}

fn make_client() -> KTClient {
    KTClient::new(M, K, LAM, 0, L)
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
    assert_eq!(result.value, PK1);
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
    // Anchoring: lookups verify against the client's OWN audited
    // roots. An unsynced client rejects everything; a synced client
    // rejects a proof aimed at the wrong tree or mismatched answer fields.
    let mut server = make_server();
    let bundle = server.add_epoch(&[("555-0001", PK1)]);
    let result = server.lookup("555-0001").unwrap();

    // Unsynced client: no audited roots → reject.
    let unsynced = make_client();
    assert!(!unsynced.verify_lookup(&result));

    let mut client = make_client();
    assert!(client.update_from_epoch(&bundle));
    assert!(client.verify_lookup(&result));

    // Out-of-range tree_index → reject.
    let mut bad = result.clone();
    bad.membership_proof.tree_index = 7;
    assert!(!client.verify_lookup(&bad));

    // Answer fields not matching the proof's contents → reject.
    let mut bad = result.clone();
    bad.value = PK2.to_vec();
    assert!(!client.verify_lookup(&bad));
    let mut bad = result.clone();
    bad.epoch += 1;
    assert!(!client.verify_lookup(&bad));
}

#[test]
fn lookup_multiple_phones_in_one_epoch() {
    let mut server = make_server();
    let mut client = make_client();

    let bundle = server.add_epoch(&[("alice", PK1), ("bob", PK3), ("carol", PK4)]);
    assert!(client.update_from_epoch(&bundle));

    for (phone, pk) in &[("alice", PK1), ("bob", PK3), ("carol", PK4)] {
        let result = server.lookup(phone).unwrap();
        assert_eq!(result.value.as_slice(), *pk);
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
    assert_eq!(result.value, PK2);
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
    assert_eq!(result.value, vec![4u8; 32]);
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

    // Fifteen epochs of one entry each: 15 leaves = 8-tree + 4-tree +
    // 2-tree + 1-tree.
    let mut client = make_client();
    for entry in &entries {
        let bundle = server.add_epoch(std::slice::from_ref(entry));
        assert!(client.update_from_epoch(&bundle));
    }

    // Snapshot forest metadata before calling mutable methods.
    assert_eq!(server.forest.roots.len(), 4);
    assert_eq!(server.forest.roots[0].size, 8);
    assert_eq!(server.forest.roots[1].size, 4);
    assert_eq!(server.forest.roots[2].size, 2);
    assert_eq!(server.forest.roots[3].size, 1);
    // Copy old root hashes before audit() takes &mut server.
    let old_root_hashes: [u8; 64] = {
        let mut buf = [0u8; 64];
        buf[..32].copy_from_slice(&server.forest.roots[0].hash);
        buf[32..].copy_from_slice(&server.forest.roots[1].hash);
        buf
    };

    // "alice" has no entry anywhere; monitoring since epoch 2 walks the
    // leaves at positions >= 2 and covers the rest positionally.
    let audit = server.audit("alice", 2).unwrap();
    assert!(client.verify_audit(&audit));
    let _ = old_root_hashes; // retained for diagnostic reference

    // The whole-forest walk verifies too, and the two answer different
    // questions: neither passes under the other's bound once the bound
    // empties the range.
    let full = server.audit("alice", 0).unwrap();
    assert!(client.verify_audit(&full));
    let head = server.forest.current_epoch;
    let mut empty = full.clone();
    empty.since_epoch = head;
    assert!(!client.verify_audit(&empty), "a live walk passed as an empty-range script");
}

/// A leaf token with no active label: tag, `n_entries`, then the two
/// digest parts. The exact byte count of a bare leaf cover.
const BARE_LEAF_COVER_BYTES: usize = 1 + 4 + 32 + 32;

#[test]
fn audit_covers_empty_forest_segment() {
    let mut server = make_server();
    let b1 = server.add_epoch(&[("alice", PK1)]);
    let mut client = make_client();
    assert!(client.update_from_epoch(&b1));

    // Monitoring one's own entry since its epoch: the walked range starts
    // right after alice's leaf, so the whole forest is one positional
    // cover and no known entry is needed.
    let since = server.forest.current_epoch;
    let audit = server.audit("alice", since).unwrap();
    assert!(client.verify_audit(&audit));
    let script = &audit.nonmembership_proof.script;
    assert_eq!(script.len(), BARE_LEAF_COVER_BYTES);
    assert_eq!(script[0], merkle_bloom::proofs::TAG_LEAF);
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
        bundle.digest_only_proof.as_ref().unwrap(),
        M, K, LAM, L
    ).is_some());
}

#[test]
fn verify_digest_only_second_epoch() {
    let mut server = make_server();
    let b1 = server.add_epoch(&[("alice", PK1)]);
    let b2 = server.add_epoch(&[("bob", PK3), ("carol", PK4)]);
    assert!(verify_digest_only_proof(&b1.old_root, &b1.new_root, b1.digest_only_proof.as_ref().unwrap(), M, K, LAM, L).is_some());
    assert!(verify_digest_only_proof(&b2.old_root, &b2.new_root, b2.digest_only_proof.as_ref().unwrap(), M, K, LAM, L).is_some());
}

#[test]
fn digest_only_wrong_new_root_fails() {
    let mut server = make_server();
    let bundle = server.add_epoch(&[("alice", PK1)]);
    assert!(verify_digest_only_proof(
        &bundle.old_root,
        &[0u8; 32],
        bundle.digest_only_proof.as_ref().unwrap(),
        M, K, LAM, L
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
        bundle.digest_only_proof.as_ref().unwrap(),
        M, K, LAM, L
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
    let empty_indices: Vec<Option<merkle_bloom::key_transparency::PendingFilter>> = vec![];
    assert!(verify_bloom_aware_proof(
        &[],
        &empty_indices,
        &bundle.new_root,
        &bundle.bloom_aware_proof,
        M, K, LAM, L,
        OldBloomTrust::Untrusted,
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
        b1.digest_only_proof.as_ref().unwrap(),
        M, K, LAM, L
    ).unwrap();

    assert!(verify_bloom_aware_proof(
        &old_summaries_for_b2,
        &old_blooms_for_b2,
        &b2.new_root,
        &b2.bloom_aware_proof,
        M, K, LAM, L,
        OldBloomTrust::Untrusted,
    ).is_some());
}

/// `Untrusted` keeps the full old-side re-merkleize, and this pins it: the
/// stateless/bootstrap callers hand in old state they cannot vouch for, and
/// a bloom that disagrees with its summary must be refused up front rather
/// than silently steering the merge.
#[test]
fn verify_bloom_aware_untrusted_rejects_corrupt_old_bloom() {
    let mut server = make_server();
    let b1 = server.add_epoch(&[("alice", PK1)]);
    let b2 = server.add_epoch(&[("bob", PK3)]);

    let (old_summaries_for_b2, old_blooms_for_b2) = verify_digest_only_proof(
        &b1.old_root,
        &b1.new_root,
        b1.digest_only_proof.as_ref().unwrap(),
        M, K, LAM, L
    ).unwrap();

    // Flip one bit ON in the first old filter — still a well-formed sorted
    // index list, just not the one the summary committed to.
    let mut corrupt = old_blooms_for_b2.clone();
    // The first old root is a leaf-sized tree, well below bucket height,
    // so it has a filter list to corrupt. Corrupted as indices and wrapped
    // back up, since the representation is the auditor's business.
    let mut first = corrupt[0].as_ref().expect("the first old root has a filter").to_sparse();
    let extra = (0..(1u32 << M))
        .find(|c| !first.contains(c))
        .expect("filter is not saturated");
    first.push(extra);
    first.sort_unstable();
    corrupt[0] =
        Some(merkle_bloom::key_transparency::PendingFilter::from_sparse(first, M, K, LAM));

    assert!(verify_bloom_aware_proof(
        &old_summaries_for_b2,
        &corrupt,
        &b2.new_root,
        &b2.bloom_aware_proof,
        M, K, LAM, L,
        OldBloomTrust::Untrusted,
    ).is_none());
}

#[test]
fn client_accepts_a_carry_into_its_own_state() {
    let mut server = make_server();
    let mut client = make_client();
    let b1 = server.add_epoch(&[("alice", PK1)]);
    assert!(client.update_from_epoch(&b1));

    let b2 = server.add_epoch(&[("bob", PK3)]);
    assert!(client.update_from_epoch(&b2));
}

#[test]
fn client_rejects_an_epoch_extending_another_head() {
    let mut server = make_server();
    let mut client = make_client();
    let b1 = server.add_epoch(&[("alice", PK1)]);
    assert!(client.update_from_epoch(&b1));

    let mut b2 = server.add_epoch(&[("bob", PK3)]);
    b2.old_root = [0u8; 32];
    assert!(!client.update_from_epoch(&b2));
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
    assert_eq!(bundle.value, PK1);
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
    assert_eq!(bundle.value, PK2);
    assert_eq!(bundle.latest_proof.entry_epoch, 2);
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
    let (lp2, _) = LatestProof::deserialize(&raw, 0, L).unwrap();
    assert_eq!(lp2, bundle.latest_proof);
}

#[test]
fn same_phone_twice_in_same_epoch() {
    // Ingest rule: the batch is deduplicated per phone, last write
    // wins — an epoch is a map phone → key. Only PK2 lands in the forest,
    // so the latest proof for alice exists and verifies.
    let mut server = make_server();
    let b1 = server.add_epoch(&[("alice", PK1), ("alice", PK2)]);

    // Lookup returns the surviving (last) entry
    let result = server.lookup("alice").unwrap();
    assert_eq!(result.value, PK2);

    let mut client = make_client();
    assert!(client.update_from_epoch(&b1));
    assert!(client.verify_lookup(&result));

    // prove_latest succeeds and proves the surviving entry
    let latest = server.prove_latest("alice").expect("deduped epoch proves latest");
    assert_eq!(latest.value, PK2);
    assert!(client.verify_latest(&latest));
    assert!(server.forest.prove_latest(b"alice", 1).is_ok());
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
    assert_eq!(bundle.value, PK1);
    assert!(client.verify_latest(&bundle));
}

// ---------------------------------------------------------------------------
// 7. Epoch monotonicity in membership
// ---------------------------------------------------------------------------

/// The epoch a lookup claims is the leaf's position, read off the path's
/// side bits; a claim that disagrees with the path is rejected.
#[test]
fn lookup_epoch_is_the_leaf_position() {
    let mut server = make_server();
    let mut client = make_client();
    for (i, (label, pk)) in [("alice", PK1), ("bob", PK3), ("carol", PK4)].iter().enumerate() {
        let bundle = server.add_epoch(&[(label, pk)]);
        assert!(client.update_from_epoch(&bundle));
        let result = server.lookup(label).unwrap();
        assert_eq!(result.epoch, i as u64 + 1, "epoch of {label}");
        assert!(client.verify_lookup(&result));
        for wrong in [result.epoch + 1, result.epoch.saturating_sub(1)] {
            if wrong != result.epoch {
                assert!(
                    !client.verify_lookup_bytes(label.as_bytes(), pk, wrong, &result.membership_proof),
                    "{label}: epoch {wrong} accepted for position {}",
                    result.epoch - 1
                );
            }
        }
    }
}

/// Flipping a side bit moves the leaf to another position and breaks the
/// hash chain to the root.
#[test]
fn tampered_side_bit_fails_membership() {
    let mut server = make_server();
    server.add_epoch(&[("alice", PK1)]);
    server.add_epoch(&[("bob", PK3)]);
    let result = server.lookup("alice").unwrap();
    let tree_root =
        server.forest.roots[result.membership_proof.tree_index as usize].hash;
    let mp = result.membership_proof;
    assert!(!mp.path.is_empty(), "two leaves share one tree");
    let mut bad_path = mp.path.clone();
    bad_path[0].i_am_left = !bad_path[0].i_am_left;
    let bad_mp = MembershipProof { path: bad_path, ..mp.clone() };
    assert!(!FMNForest::verify_membership(&bad_mp, &tree_root, M, K, LAM, L));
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
    // The empty forest's head is not a zero digest: it folds in the running
    // filter over the open bucket, and an empty bucket still commits
    // `merkleize_sparse(&[])`. Compared against the function rather than a
    // literal, so this stays a statement about genesis.
    assert_eq!(
        bundle.old_root,
        merkle_bloom::key_transparency::genesis_root(M, K, LAM),
        "epoch 1 extends the empty forest's head"
    );
    assert_ne!(bundle.old_root, [0u8; 32], "the empty head commits an empty running filter");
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
    assert_eq!(lookup.value, PK2);
    assert!(client.verify_lookup(&lookup));

    // Alice IS in epoch-2 nodes → audit since epoch 1 must fail
    assert!(server.audit("alice", 1).is_none());

    // Audit since epoch 2 → no newer alice entries; alice's own leaf is
    // before the walked range.
    let audit = server.audit("alice", 2).unwrap();
    assert!(client.verify_audit(&audit));

    // Latest proof for alice
    let latest = server.prove_latest("alice").unwrap();
    assert_eq!(latest.value, PK2);
    assert!(client.verify_latest(&latest));
}

// ---------------------------------------------------------------------------
// 9. Adversarial coverage — strict bounds, anchoring, self-enforcement
// ---------------------------------------------------------------------------

/// A malicious server appends a second leaf for a label it already
/// holds. Positions are epochs, so the twin is simply a later entry: the
/// older entry can no longer be proven latest (the twin sits inside the
/// walked range and there is no reveal token), monitoring the older
/// entry since its epoch fails for the same reason, and only the newer
/// entry proves latest.
#[test]
fn adversarial_twin_is_just_a_later_entry() {
    let (m, k, lam) = (12u32, 2u32, 64u32);

    let mut f = FMNForest::new(m, k, lam, 1, L);
    f.append(b"alice", b"pk-honest"); // position 0, epoch 1
    f.append(b"bob", b"pk-b");
    f.append(b"carol", b"pk-c");
    f.append(b"alice", b"pk-evil"); // position 3, epoch 4

    let f_running = f.running_root();
    let root_hashes: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
    let total = f.n_leaves as u64;

    assert!(f.prove_latest(b"alice", 1).is_err(), "the older entry is not latest");
    assert!(f.prove_nonmembership_since(b"alice", 1).is_err(), "alice reappears after epoch 1");
    let latest = f.prove_latest(b"alice", 4).unwrap();
    assert_eq!(latest.membership.value, b"pk-evil");
    assert!(FMNForest::verify_latest(&latest, &root_hashes, total, Some(&f_running), m, k, lam, L));

    // Control: without the twin the older entry is latest and monitoring
    // since its epoch verifies with no known entry.
    let mut g = FMNForest::new(m, k, lam, 1, L);
    g.append(b"alice", b"pk-honest");
    g.append(b"bob", b"pk-b");
    g.append(b"carol", b"pk-c");
    let g_running = g.running_root();
    let g_roots: Vec<[u8; 32]> = g.roots.iter().map(|r| r.hash).collect();
    let g_total = g.n_leaves as u64;
    let np2 = g.prove_nonmembership_since(b"alice", 1).unwrap();
    assert!(FMNForest::verify_nonmembership_since(&np2, &g_roots, g_total, 1, Some(&g_running), m, k, lam, L));
    let latest = g.prove_latest(b"alice", 1).unwrap();
    assert!(FMNForest::verify_latest(&latest, &g_roots, g_total, Some(&g_running), m, k, lam, L));
    // A latest proof is bound to its claimed epoch.
    let mut wrong = latest.clone();
    wrong.entry_epoch = 2;
    assert!(!FMNForest::verify_latest(&wrong, &g_roots, g_total, Some(&g_running), m, k, lam, L));
}

/// Anchoring: proofs generated against a FORKED forest (not the chain
/// the client audited) are rejected even though they are internally valid.
#[test]
fn adversarial_forked_forest_rejected() {
    let mut honest = make_server();
    let b1 = honest.add_epoch(&[("alice", PK1), ("bob", PK3)]);
    let mut client = make_client();
    assert!(client.update_from_epoch(&b1));

    // Fork: same phones, different key material. Enough to forge a lookup
    // or a latest proof, both of which bind the values through the leaf's
    // trie.
    let mut fork = make_server();
    fork.add_epoch(&[("alice", PK2), ("bob", PK3)]);

    let forged_lookup = fork.lookup("alice").unwrap();
    assert!(!client.verify_lookup(&forged_lookup));
    let forged_latest = fork.prove_latest("alice").unwrap();
    assert!(!client.verify_latest(&forged_latest));

    // A pure ABSENCE proof depends on the LABEL set and nothing else, so a
    // fork that changed only values is not a different forest as far as one
    // is concerned: its answer is a true statement about the honest forest
    // too, and accepting it is correct. (The open bucket's absence is
    // discharged by one running-filter opening that never reaches a leaf's
    // trie, which is where values would have entered.) To
    // forge an absence answer the fork has to differ in labels — and then
    // the head it is anchored to differs, and the client refuses it.
    let mut label_fork = make_server();
    label_fork.add_epoch(&[("alice", PK1), ("bob", PK3), ("mallory", PK2)]);
    let forged_audit = label_fork.audit("nobody", 0).unwrap();
    assert!(!client.verify_audit(&forged_audit));

    // Control: the honest server's answers verify.
    let ok = honest.lookup("alice").unwrap();
    assert!(client.verify_lookup(&ok));
}

/// Anchoring in update_from_epoch: the client's old forest state is its
/// OWN — the bundle carries no old-side summaries for the server to
/// re-declare. What is checkable on the wire: epochs advance by exactly
/// one, every new leaf's summary hashes to its own digest, and the
/// new-tree blooms must actually merge to the claimed new root.
#[test]
fn adversarial_tampered_bundle_metadata_rejected() {
    let mut server = make_server();
    let b1 = server.add_epoch(&[("alice", PK1), ("bob", PK3)]);
    let b2 = server.add_epoch(&[("carol", PK4)]);

    // Swapped new-tree bloom: content from a DIFFERENT tree, so the
    // simulated merge cannot reproduce the claimed roots. Non-vacuity of
    // the stateful verifier — it must actually read the bloom bytes.
    let mut client = make_client();
    assert!(client.update_from_epoch(&b1));
    let mut tampered = b2.clone();
    tampered.bloom_aware_proof.new_tree_blooms[0] =
        b1.bloom_aware_proof.new_tree_blooms[0].clone();
    assert!(!client.update_from_epoch(&tampered), "swapped new-tree bloom must be rejected");

    // A new leaf whose summary disagrees with its own digest.
    let mut tampered = b2.clone();
    tampered.bloom_aware_proof.new_tree_summaries[0].n_entries += 1;
    assert!(!client.update_from_epoch(&tampered), "mis-described new leaf must be rejected");

    // Replay and skip.
    assert!(client.update_from_epoch(&b2));
    assert!(!client.update_from_epoch(&b2), "replayed epoch must be rejected");
    let b3 = server.add_epoch(&[("dave", PK5)]);
    let b4 = server.add_epoch(&[("eve", PK1)]);
    assert!(!client.update_from_epoch(&b4), "skipped epoch must be rejected");
    assert!(client.update_from_epoch(&b3));
    assert!(client.update_from_epoch(&b4));
}

/// The own-update inclusion check: the audited owner accepts exactly its
/// (phone, key, epoch) and rejects stale or substituted answers. This is
/// the client-side half of what makes an entry's epoch self-enforcing.
#[test]
fn adversarial_own_update_check() {
    let mut server = make_server();
    let b1 = server.add_epoch(&[("alice", PK1), ("bob", PK3)]);
    let b2 = server.add_epoch(&[("alice", PK2)]);
    let mut client = make_client();
    assert!(client.update_from_epoch(&b1));
    assert!(client.update_from_epoch(&b2));

    // Honest: alice's update landed in the epoch the client audited.
    let result = server.lookup("alice").unwrap();
    assert!(client.verify_own_update("alice", PK2, &result));

    // Wrong expected key (server substituted a value) → reject.
    assert!(!client.verify_own_update("alice", PK1, &result));

    // Stale answer: a result whose leaf sits before the audited
    // epoch → reject (result.epoch != current audited epoch).
    let mut stale = result.clone();
    stale.epoch = 1;
    assert!(!client.verify_own_update("alice", PK2, &stale));
}

// ---------------------------------------------------------------------------
// 10. Lean bundles and the stateless bootstrap
// ---------------------------------------------------------------------------

/// A PERSISTED bundle carries only what a stateful verifier needs — the
/// new epoch's LEAF summaries and leaf blooms — so its size tracks the
/// epoch, not the forest. Also embedding one root bloom per OLD tree (the
/// bootstrap snapshot) would add ~16 MB per epoch at m=27 for a
/// mid-density tree, forever: enough to fill a 400 GB disk a quarter of
/// the way into a 2^31 build.
///
/// Run at cap 0, the deployment shape: one leaf per epoch batch, so a
/// bundle is one summary and one filter however many entries the epoch
/// carried. A cap of C instead makes it `ceil(entries / C)` of each —
/// which is the whole reason the cap is a tuning knob.
#[test]
fn persisted_bundle_size_does_not_grow_with_the_forest() {
    use merkle_bloom::store::epoch_log::serialize_bundle;

    // A filter big enough that a saturated old-forest snapshot would
    // dwarf a per-epoch one, and enough epochs to build a real forest.
    // A bucket bigger than this forest, so EVERY old root carries a filter
    // and the old-forest snapshot this test measures against is the full
    // one. `snapshot_stops_growing_past_bucket_height`
    // pins the other half — what a production-sized bucket does to it.
    let mut server = RefServer::new(14, K, LAM, 0, 128);
    let mut sizes = Vec::new();
    let mut old_snapshot_sizes = Vec::new();
    let mut label = 0u32;
    for _ in 0..64 {
        let entries: Vec<(String, Vec<u8>)> = (0..8)
            .map(|_| {
                label += 1;
                (format!("user-{label}"), vec![(label % 251) as u8; 32])
            })
            .collect();
        let refs: Vec<(&[u8], &[u8])> = entries
            .iter()
            .map(|(l, v)| (l.as_bytes(), v.as_slice()))
            .collect();
        let bundle = server.add_epoch_bytes(&refs);
        // Cap 0: the whole batch is one leaf, so one summary rides along.
        assert_eq!(bundle.bloom_aware_proof.new_tree_summaries.len(), 1);
        assert_eq!(bundle.bloom_aware_proof.new_tree_summaries[0].n_entries, 8);
        sizes.push(serialize_bundle(&bundle).len());
        // What a bundle does NOT persist: the old-forest snapshot, one
        // root bloom per OLD tree. The in-RAM oracle builds it (the
        // bootstrap payload), so the two costs are measurable
        // side by side — which is what makes the assertion below
        // non-vacuous rather than merely satisfied.
        old_snapshot_sizes.push(
            bundle
                .digest_only_proof
                .as_ref()
                .expect("oracle path keeps the bootstrap proof")
                .old_tree_blooms
                .iter()
                .map(|cb| cb.as_ref().map_or(0, |cb| cb.serialize().len()))
                .sum::<usize>(),
        );
    }

    // Every epoch commits the same number of entries, so every persisted
    // bundle should be about the same size regardless of how much forest
    // sits behind it.
    let (first, last) = (sizes[0], *sizes.last().unwrap());
    assert!(
        last <= first * 2,
        "bundle grew with the forest: first {first} B, last {last} B, all {sizes:?}"
    );

    // ...and the part left out is exactly the part that grows: the
    // old-forest snapshot. If this stopped growing, the test above would prove nothing and the scale
    // this all guards against would need re-deriving.
    let (snap_first, snap_last) = (old_snapshot_sizes[0], *old_snapshot_sizes.last().unwrap());
    assert!(
        snap_last > snap_first.max(1) * 4,
        "the omitted old-forest snapshot did not grow ({snap_first} B -> {snap_last} B), \
         so this test no longer demonstrates the regression it guards"
    );
    assert!(
        snap_last > last * 4,
        "old-forest snapshot ({snap_last} B) should dwarf the persisted bundle ({last} B)"
    );
}

/// A stateless verifier joins at head from one snapshot, then audits
/// forward statefully — the consumer of the digest-only payload, which is
/// served on demand rather than persisted per epoch.
#[test]
fn bootstrap_at_head_then_audit_forward() {
    let mut server = make_server();
    for e in 0..6 {
        server.add_epoch(&[(&format!("user-{e}"), PK1)]);
    }
    let head_epoch = server.forest.current_epoch;
    let head_root = server.forest.forest_root();
    let (summaries, blooms) = server.forest_snapshot();

    let mut client = make_client();
    assert!(
        client.bootstrap_at(head_epoch, &head_root, summaries.clone(), &blooms),
        "honest snapshot must verify"
    );
    assert_eq!(client.current_epoch, head_epoch);
    assert_eq!(client.current_root, Some(head_root));

    // Auditing continues from the adopted state — the stateful path, with
    // no digest-only proof anywhere in sight.
    let next = server.add_epoch(&[("after-bootstrap", PK3)]);
    assert!(client.update_from_epoch(&next), "must audit forward from a bootstrap");

    // A lookup verifies against the bootstrapped-then-audited state.
    let result = server.lookup("user-3").expect("lookup");
    assert!(client.verify_lookup(&result));

    // Sabotage 1: a snapshot pinned to the wrong root is refused.
    let mut c2 = make_client();
    assert!(!c2.bootstrap_at(head_epoch, &[0xAA; 32], summaries.clone(), &blooms));

    // Sabotage 2: honest root, but a bloom that does not match its
    // summary's bloom_root — the check that makes the adopted filters
    // trustworthy rather than merely well-formed.
    if blooms.len() >= 2 {
        let mut swapped = blooms.clone();
        swapped.swap(0, 1);
        let mut c3 = make_client();
        assert!(
            !c3.bootstrap_at(head_epoch, &head_root, summaries.clone(), &swapped),
            "mismatched root bloom must be rejected"
        );
    }

    // Sabotage 3: count mismatch.
    let mut c4 = make_client();
    assert!(!c4.bootstrap_at(head_epoch, &head_root, summaries, &blooms[..blooms.len() - 1]));
}

/// Measured, not modelled: what one epoch's persisted bundle costs at the
/// 2^31 design point (m=27, 65536-entry build epochs). Ignored by default
/// — it is a measurement, not an assertion — but it is the number the
/// capacity budget for a full build rests on. Run: cargo test --release --test test_kt -- --ignored --nocapture
#[test]
#[ignore]
fn measure_bundle_bytes_at_the_design_point() {
    use merkle_bloom::store::epoch_log::serialize_bundle;

    const EPOCH_OPS: usize = 65536;
    let mut server = RefServer::new(27, 2, 256, 1, 2048);
    server.set_scale_ingest(true); // as the real build runs it
    let mut label = 0u64;
    for e in 0..4 {
        let entries: Vec<(String, Vec<u8>)> = (0..EPOCH_OPS)
            .map(|_| {
                label += 1;
                (format!("user-{label}"), vec![(label % 251) as u8; 32])
            })
            .collect();
        let refs: Vec<(&[u8], &[u8])> = entries
            .iter()
            .map(|(l, v)| (l.as_bytes(), v.as_slice()))
            .collect();
        let bytes = serialize_bundle(&server.add_epoch_bytes(&refs)).len();
        println!(
            "epoch {}: bundle {} B = {:.2} B/leaf  -> 2^31 build ≈ {:.1} GB",
            e + 1,
            bytes,
            bytes as f64 / EPOCH_OPS as f64,
            bytes as f64 / EPOCH_OPS as f64 * 2147483648.0 / 1e9,
        );
    }
}

// ---------------------------------------------------------------------------
// 11. Multi-entry leaves: what the auditor checks for itself
// ---------------------------------------------------------------------------
//
// An FMN leaf holds a whole epoch batch (or a bounded slice of one), so a
// bundle's "new" side is its LEAVES. That puts three obligations on the
// auditor: every leaf summary must hash to its own digest, the leaves must
// be the canonical slicing of one batch, and the batch's own carries must
// be replayed rather than taken on faith.

/// A leaf's `tree_hash` is not taken on faith: it must be the digest of
/// the very `(trie_root, bloom_root, n_entries)` the summary carries. Without this a server could commit a leaf over one filter and
/// describe it to the auditor with another.
#[test]
fn auditor_rejects_leaf_with_wrong_tree_hash() {
    let mut server = RefServer::new(M, K, LAM, 0, L);
    let good = server.add_epoch(&[("alice", PK1), ("bob", PK3)]);
    assert!(KTClient::new(M, K, LAM, 0, L).update_from_epoch(&good));

    // The filter still merkleizes against its summary — only the trie root
    // the digest was taken over is swapped out.
    let mut forged = good.clone();
    forged.bloom_aware_proof.new_tree_summaries[0].trie_root = Some([0xAB; 32]);
    assert!(!KTClient::new(M, K, LAM, 0, L).update_from_epoch(&forged));

    // An interior-shaped summary (no trie root at all) is not a leaf.
    let mut rootish = good.clone();
    rootish.bloom_aware_proof.new_tree_summaries[0].trie_root = None;
    assert!(!KTClient::new(M, K, LAM, 0, L).update_from_epoch(&rootish));
}

/// `n_entries` is inside the digest, so a leaf cannot claim to hold more
/// (or fewer) entries than it committed to.
#[test]
fn auditor_rejects_wrong_n_entries() {
    let mut server = RefServer::new(M, K, LAM, 0, L);
    let good = server.add_epoch(&[("alice", PK1), ("bob", PK3)]);
    assert_eq!(good.bloom_aware_proof.new_tree_summaries[0].n_entries, 2);

    for claimed in [1u64, 3, 0] {
        let mut forged = good.clone();
        forged.bloom_aware_proof.new_tree_summaries[0].n_entries = claimed;
        assert!(
            !KTClient::new(M, K, LAM, 0, L).update_from_epoch(&forged),
            "a leaf claiming {claimed} entries was accepted"
        );
    }
}

/// An epoch is exactly one leaf holding a batch that fits the client's
/// cap. The same bundle is valid in every other respect — only the
/// client's expected cap differs — so this isolates the cap check itself.
#[test]
fn auditor_rejects_a_leaf_over_the_cap() {
    // Seven entries in one leaf.
    let mut server = RefServer::new(M, K, LAM, 0, L);
    let bundle = server.add_epoch(&[
        ("u1", PK1), ("u2", PK2), ("u3", PK3), ("u4", PK4),
        ("u5", PK5), ("u6", PK1), ("u7", PK2),
    ]);
    assert_eq!(bundle.bloom_aware_proof.new_tree_summaries.len(), 1);
    assert_eq!(bundle.bloom_aware_proof.new_tree_summaries[0].n_entries, 7);

    // Unbounded and generous caps accept it...
    assert!(KTClient::new(M, K, LAM, 0, L).update_from_epoch(&bundle));
    assert!(KTClient::new(M, K, LAM, 7, L).update_from_epoch(&bundle));
    // ...while a tighter cap refuses a leaf this big.
    assert!(!KTClient::new(M, K, LAM, 3, L).update_from_epoch(&bundle));
    assert!(!KTClient::new(M, K, LAM, 1, L).update_from_epoch(&bundle));
}

/// One commit is one leaf — what makes a leaf's position its epoch. A
/// bundle carrying two well-formed leaves is refused whatever the cap.
#[test]
fn auditor_rejects_a_multi_leaf_epoch() {
    let mut server = RefServer::new(M, K, LAM, 0, L);
    let b1 = server.add_epoch(&[("u1", PK1), ("u2", PK2)]);
    let b2 = server.add_epoch(&[("u3", PK3)]);
    let mut client = KTClient::new(M, K, LAM, 0, L);
    assert!(client.update_from_epoch(&b1));

    let mut forged = b2.clone();
    forged.bloom_aware_proof.new_tree_summaries.insert(
        0,
        b1.bloom_aware_proof.new_tree_summaries[0].clone(),
    );
    forged.bloom_aware_proof.new_tree_blooms.insert(0, b1.bloom_aware_proof.new_tree_blooms[0].clone());
    assert!(!client.update_from_epoch(&forged), "two leaves in one epoch accepted");
    assert!(client.update_from_epoch(&b2));
}

/// A retained root that no carry reaches must come through an epoch as
/// the SAME allocation, not a copy. At the design point such a root is a
/// 512 MB list, most epochs touch none of the big ones, and copying every
/// retained list per epoch would be the entire cost of a 2^31 genesis walk.
/// A rejected epoch must not move anything at all.
#[test]
fn untouched_roots_are_moved_not_copied_across_an_epoch() {
    let mut server = RefServer::new(M, K, LAM, 0, L);
    let mut client = KTClient::new(M, K, LAM, 0, L);
    assert!(client.update_from_epoch(&server.add_epoch(&[("u1", PK1)])));
    assert!(client.update_from_epoch(&server.add_epoch(&[("u2", PK2)])));
    // Two leaves carried into one size-2 root.
    assert_eq!(client.tree_summaries.len(), 1);
    assert_eq!(client.tree_summaries[0].size, 2);
    // The size-2 root is at or below bucket height (L = 4), so it has a
    // list — which is what this test is about.
    let list = client.tree_blooms[0].as_ref().expect("the size-2 root has a filter list");
    let before = list.alloc_ptr();
    let before_len = list.n_set();
    assert!(before_len > 0, "an empty list has no allocation to track");

    // A third leaf sits beside the size-2 root; no carry reaches it.
    let b3 = server.add_epoch(&[("u3", PK3)]);

    // Rejected: the client's state is exactly as it was.
    let mut wrong = b3.clone();
    wrong.new_root[0] ^= 1;
    assert!(!client.update_from_epoch(&wrong));
    assert_eq!(client.current_epoch, 2);
    assert_eq!(client.tree_blooms.len(), 1);
    assert_eq!(
        client.tree_blooms[0].as_ref().expect("still has its list").alloc_ptr(),
        before
    );

    // Accepted: the size-2 root survives as the same allocation.
    assert!(client.update_from_epoch(&b3));
    assert_eq!(client.current_root.unwrap(), server.forest.forest_root());
    let (i2, _) = client
        .tree_summaries
        .iter()
        .enumerate()
        .find(|(_, ts)| ts.size == 2)
        .expect("the size-2 root survives the epoch");
    let after = client.tree_blooms[i2].as_ref().expect("the size-2 root keeps its list");
    assert_eq!(after.n_set(), before_len);
    assert_eq!(
        after.alloc_ptr(),
        before,
        "the untouched root's list was copied instead of moved"
    );
}

/// The auditor keeps the open bucket's filter as BITS and merkleizes it
/// once per epoch, instead of re-ORing every in-bucket root's list. That
/// accumulator must equal what the definition
/// (`running_root_from_roots`) says the running filter is, at every epoch —
/// and the root the client carries must equal the server's own.
///
/// Walks 40 one-leaf epochs at L = 4, which crosses nine bucket closes,
/// including head 8 and head 16 where the closing height-2 node is folded
/// away by the same cascade that created it.
#[test]
fn auditor_accumulator_matches_its_definition() {
    use merkle_bloom::key_transparency::running_root_from_roots;

    let mut server = RefServer::new(M, K, LAM, 0, L);
    let mut client = KTClient::new(M, K, LAM, 0, L);
    let mut closes = 0;
    let mut mid_cascade_closes = 0;
    let mut sealed_seen = 0;
    for e in 1..=40u64 {
        let label = format!("id-{e:03}");
        let bundle = server.add_epoch(&[(label.as_str(), PK1)]);
        assert!(client.update_from_epoch(&bundle), "epoch {e}");

        // The accumulator is the definition, held as bits.
        let acc = client.running.as_ref().expect("an auditing client keeps the accumulator");
        let by_definition = running_root_from_roots(
            client
                .tree_summaries
                .iter()
                .zip(client.tree_blooms.iter())
                .map(|(ts, b)| (ts.size, b.as_ref())),
            M,
            K,
            LAM,
            L,
        )
        .expect("every in-bucket root has its list");
        assert_eq!(
            acc.merkleize(),
            by_definition,
            "accumulator disagrees with the definition at epoch {e}"
        );
        // And the root the client carries is the server's.
        assert_eq!(client.running_root, server.forest.running_root(), "epoch {e}");
        assert_eq!(client.current_root.unwrap(), server.forest.forest_root());

        if e % L == 0 {
            closes += 1;
            // A closing epoch commits the EMPTY running root and starts the
            // next bucket from no bits at all.
            assert_eq!(
                client.running_root,
                merkle_bloom::key_transparency::empty_running_root(M, K, LAM),
                "a head on a bucket boundary must commit the empty running root"
            );
            assert!(
                acc.raw_bytes().iter().all(|b| *b == 0),
                "the accumulator was not reset at the close of epoch {e}"
            );
            // Did the closing node survive as a root, or did the same
            // cascade fold it away? The second case is the one a check
            // reading only the final summaries would miss.
            if !client.tree_summaries.iter().any(|ts| ts.size as u64 == L) {
                mid_cascade_closes += 1;
            }
        } else {
            assert!(
                acc.raw_bytes().iter().any(|b| *b != 0),
                "a non-empty open bucket must have bits in the accumulator"
            );
        }
        // A closed bucket's root keeps its filter ROOT and nothing else.
        // Every read above would have panicked if one were reachable —
        // which is the claim, not a side effect.
        for (ts, list) in client.tree_summaries.iter().zip(client.tree_blooms.iter()) {
            if ts.size as u64 == L {
                assert!(
                    matches!(list, Some(PendingFilter::Sealed(_))),
                    "a closed bucket's root still holds its bits at epoch {e}"
                );
                assert_eq!(list.as_ref().unwrap().heap_bytes(), 0);
                sealed_seen += 1;
            }
        }
    }
    assert_eq!(closes, 10, "40 epochs at L = 4 close ten buckets");
    assert!(sealed_seen > 0, "no closed bucket root was ever a root — nothing was sealed");
    assert!(
        mid_cascade_closes >= 2,
        "no bucket closed mid-cascade — this test is not covering the case the \
         cross-check exists for (got {mid_cascade_closes})"
    );
}

/// The auditor keeps its idle lists PACKED, and a carry reads them in that
/// form. This walks the same chain through two clients — one as shipped,
/// one whose lists are expanded back to indices or bits after every epoch —
/// and requires them to agree on everything they derive.
///
/// If the packed reader and the live one disagreed about a single bit, the
/// two would diverge at the first carry that reached the list, which may be
/// hundreds of epochs after the encoding was written.
#[test]
fn packed_carry_equals_unpacked() {
    // m = 14 so a root's filter crosses the sparse/dense crossover
    // (2^14 / 32 = 512 set bits) inside a bucket, and L = 16 so three
    // buckets close with carries at every level below bucket height.
    const PM: u32 = 14;
    const PK: u32 = 2;
    const PLAM: u32 = 256;
    const PL: u64 = 16;
    let mut server = RefServer::new(PM, PK, PLAM, 0, PL);
    let mut packed = KTClient::new(PM, PK, PLAM, 0, PL);
    let mut live = KTClient::new(PM, PK, PLAM, 0, PL);

    let mut kinds: Vec<&'static str> = Vec::new();
    for e in 1..=(3 * PL) {
        // Enough entries per leaf that a root's filter FILLS. Elias-Fano
        // costs `n · (2 + floor(log2(2^m / n)))` bits, so the raw array only
        // wins past about a third density; at k = 2 and 500 entries a leaf,
        // the 8-leaf root inside a bucket reaches ~39% and is packed raw,
        // while the smaller roots are still Elias-Fano. Both then appear as
        // children of the same carries.
        let labels: Vec<String> = (0..500).map(|i| format!("id-{e:03}-{i:03}")).collect();
        let entries: Vec<(&str, &[u8])> =
            labels.iter().map(|l| (l.as_str(), PK1)).collect();
        let bundle = server.add_epoch(&entries);
        assert!(packed.update_from_epoch(&bundle), "packed client, epoch {e}");
        assert!(live.update_from_epoch(&bundle), "live client, epoch {e}");

        // Expand the live client's lists back to the unpacked arms, which
        // is what the next epoch's carries will then read.
        for list in live.tree_blooms.iter_mut() {
            if matches!(list, Some(PendingFilter::Packed(_))) {
                let idx = list.as_ref().unwrap().to_sparse();
                *list = Some(PendingFilter::from_sparse(idx, PM, PK, PLAM));
            }
        }

        assert_eq!(packed.current_root, live.current_root, "root at epoch {e}");
        assert_eq!(packed.running_root, live.running_root, "running root at epoch {e}");
        assert_eq!(packed.tree_summaries, live.tree_summaries, "summaries at epoch {e}");
        assert_eq!(packed.current_root.unwrap(), server.forest.forest_root());
        for list in packed.tree_blooms.iter().flatten() {
            if !kinds.contains(&list.kind()) {
                kinds.push(list.kind());
            }
        }
    }
    // The walk has to have exercised the packed arms it is about, and more
    // than one encoding — otherwise it proves nothing about them.
    assert!(kinds.contains(&"sealed"), "no bucket was ever sealed: {kinds:?}");
    assert!(kinds.contains(&"ef"), "no list was ever Elias-Fano packed: {kinds:?}");
    assert!(
        kinds.contains(&"raw"),
        "the walk never reached the density where the raw array is the packing — it is \
         not covering the crossover it was sized for: {kinds:?}"
    );
}

/// A rejected epoch must leave the accumulator describing the open bucket
/// as it was — the leaf's bits are ORed in before the head can be checked,
/// so the failure path has to undo that by rebuilding from the retained
/// lists. Then the honest bundle for the same epoch still verifies.
#[test]
fn rejected_epoch_leaves_the_accumulator_intact() {
    let mut server = RefServer::new(M, K, LAM, 0, L);
    let mut client = KTClient::new(M, K, LAM, 0, L);
    // Mid-bucket, so there IS an open bucket to disturb.
    assert!(client.update_from_epoch(&server.add_epoch(&[("u1", PK1)])));
    let before_root = client.running_root;
    let before_bits = client.running.as_ref().unwrap().raw_bytes().to_vec();
    assert!(before_bits.iter().any(|b| *b != 0));

    let good = server.add_epoch(&[("u2", PK2)]);
    let mut wrong = good.clone();
    wrong.new_root[0] ^= 1;
    assert!(!client.update_from_epoch(&wrong));
    assert_eq!(client.current_epoch, 1);
    assert_eq!(client.running_root, before_root);
    assert_eq!(
        client.running.as_ref().unwrap().raw_bytes(),
        &before_bits[..],
        "a rejected epoch left its leaf's bits in the accumulator"
    );

    // The honest bundle for the same epoch is still accepted, which it
    // would not be if the accumulator had kept the rejected epoch's bits.
    assert!(client.update_from_epoch(&good));
    assert_eq!(client.current_root.unwrap(), server.forest.forest_root());
    assert_eq!(client.running_root, server.forest.running_root());
}

/// The closing bucket's own filter root is what the accumulated bits are
/// held to — the head commits the EMPTY running root at a close, so
/// without that cross-check nothing would bind the accumulator there.
///
/// Tampering the closing bundle fails at `new_root` first (the height-b
/// node's filter root is inside its digest, which is inside the head), so
/// what this pins is that the failure path leaves the client exactly as it
/// was and the honest bundle still lands.
#[test]
fn bucket_close_cross_check_fails_closed() {
    let mut server = RefServer::new(M, K, LAM, 0, L);
    let mut client = KTClient::new(M, K, LAM, 0, L);
    for e in 1..L {
        let label = format!("u{e}");
        assert!(client.update_from_epoch(&server.add_epoch(&[(label.as_str(), PK1)])));
    }
    // The next epoch closes the first bucket.
    let closing = server.add_epoch(&[("u4", PK4)]);
    assert_eq!(closing.epoch % L, 0);
    let before_bits = client.running.as_ref().unwrap().raw_bytes().to_vec();
    let before_summaries = client.tree_summaries.clone();

    let mut tampered = closing.clone();
    tampered.bloom_aware_proof.new_tree_blooms[0].data[0] ^= 0xFF;
    assert!(!client.update_from_epoch(&tampered));
    assert_eq!(client.current_epoch, L - 1);
    assert_eq!(client.tree_summaries, before_summaries);
    assert_eq!(client.running.as_ref().unwrap().raw_bytes(), &before_bits[..]);

    assert!(client.update_from_epoch(&closing));
    assert_eq!(client.current_root.unwrap(), server.forest.forest_root());
    assert!(client.running.as_ref().unwrap().raw_bytes().iter().all(|b| *b == 0));
}

/// The leaf boundary is fixed by `tree_sizes_from_total`, not by the
/// script: a leaf token above it (which would pass a whole subtree off as
/// one leaf, hiding every entry inside) and a DESCEND at it (which would
/// invent structure below a leaf) are both refused.
#[test]
fn fake_leaf_boundary_rejected() {
    use merkle_bloom::bloom::saturated_bloom_root;
    use merkle_bloom::proofs::{NonMembershipProof, TAG_LEAF, TAG_NODE};

    // Two epochs, one leaf each (cap 0), each holding enough entries to
    // saturate this tiny filter. Saturation is what makes the prover
    // DESCEND rather than bloom-cover, so the script is exactly
    // DESCEND + two leaf tokens — one token per depth, which is what the
    // boundary check is about.
    let mut server = RefServer::new(M, K, LAM, 0, L);
    let mut client = KTClient::new(M, K, LAM, 0, L);
    for epoch in 0..2u32 {
        let entries: Vec<(String, Vec<u8>)> = (0..400u32)
            .map(|i| (format!("u{epoch}-{i}"), vec![(i % 251) as u8; 32]))
            .collect();
        let refs: Vec<(&[u8], &[u8])> =
            entries.iter().map(|(l, v)| (l.as_bytes(), v.as_slice())).collect();
        let bundle = server.add_epoch_bytes(&refs);
        assert_eq!(
            bundle.bloom_aware_proof.new_tree_summaries[0].bloom_root,
            Some(saturated_bloom_root(M, LAM)),
            "the fixture needs a saturated leaf filter to force descent",
        );
        assert!(client.update_from_epoch(&bundle));
    }

    let absent = b"nobody";
    let audit = server.audit("nobody", 0).expect("audit");
    assert!(client.verify_audit(&audit), "the honest script must verify");

    // The root token: tag, a one-label mask that is NOT resolved (the
    // filter is saturated), then the bloom root — 34 bytes — followed by
    // the two leaf tokens.
    let script = &audit.nonmembership_proof.script;
    assert_eq!(script[0], TAG_NODE);
    assert_eq!(script[1], 0, "a saturated root cannot discharge the label");
    const ROOT_TOKEN: usize = 1 + 1 + 32;
    assert_eq!(script[ROOT_TOKEN], TAG_LEAF);

    let verify = |bytes: Vec<u8>| {
        client.verify_audit_bytes(
            absent,
            0,
            &NonMembershipProof { key: absent.to_vec(), script: bytes },
        )
    };

    // The leaf tokens where the tree root belongs: depth 0, not depth 1.
    assert!(!verify(script[ROOT_TOKEN..].to_vec()), "a leaf token above the leaf depth was accepted");

    // A NODE at leaf depth, inventing a level below the leaves.
    let mut deeper = script[..ROOT_TOKEN].to_vec();
    deeper.extend_from_slice(&script[..ROOT_TOKEN]);
    deeper.extend_from_slice(&script[ROOT_TOKEN..]);
    deeper.extend_from_slice(&script[ROOT_TOKEN..]);
    assert!(!verify(deeper), "a NODE at the leaf depth was accepted");
}

/// Monitoring one's own entry inside a MULTI-entry leaf since its epoch:
/// the leaf is before the walked range, so it is a bare positional cover
/// and nothing about the entry is revealed. Monitoring from one epoch
/// earlier walks the leaf and fails: the label is present.
#[test]
fn own_leaf_is_a_bare_cover() {
    use merkle_bloom::proofs::TAG_LEAF;

    // Cap 0: alice and bob share one leaf.
    let mut server = RefServer::new(M, K, LAM, 0, L);
    let bundle = server.add_epoch(&[("alice", PK1), ("bob", PK3)]);
    let mut client = KTClient::new(M, K, LAM, 0, L);
    assert!(client.update_from_epoch(&bundle));
    assert_eq!(bundle.bloom_aware_proof.new_tree_summaries[0].n_entries, 2);

    let since = server.forest.current_epoch;
    let audit = server.audit("alice", since).expect("audit");
    let script = &audit.nonmembership_proof.script;
    assert_eq!(script.len(), BARE_LEAF_COVER_BYTES);
    assert_eq!(script[0], TAG_LEAF);
    assert!(client.verify_audit(&audit));

    assert!(server.audit("alice", since - 1).is_none(), "alice is present at position 0");
}

/// The trie proof is what binds an entry to its label inside a leaf, so
/// tampering with it — or serving a neighbour's value — must not verify.
#[test]
fn trie_proof_tamper_rejected() {
    let mut server = RefServer::new(M, K, LAM, 0, L);
    let bundle = server.add_epoch(&[
        ("alice", PK1), ("bob", PK3), ("carol", PK4), ("dave", PK5),
    ]);
    let mut client = KTClient::new(M, K, LAM, 0, L);
    assert!(client.update_from_epoch(&bundle));

    let good = server.lookup("alice").expect("lookup");
    assert!(client.verify_lookup(&good));
    assert_eq!(good.membership_proof.n_entries, 4);
    assert!(
        !good.membership_proof.trie_proof.siblings.is_empty(),
        "a four-entry trie must carry at least one sibling"
    );

    // A tampered sibling rebuilds a different trie root.
    let mut bad = good.clone();
    bad.membership_proof.trie_proof.siblings[0][0] ^= 1;
    assert!(!client.verify_lookup(&bad));

    // Dropping a sibling (and its bitmap bit) shortens the path.
    let mut short = good.clone();
    short.membership_proof.trie_proof.siblings.pop();
    assert!(!client.verify_lookup(&short));

    // Claiming the anchor sits at the root of the trie.
    let mut shallow = good.clone();
    shallow.membership_proof.trie_proof.anchor_depth = 0;
    shallow.membership_proof.trie_proof.bitmap = [0u8; 32];
    shallow.membership_proof.trie_proof.siblings.clear();
    assert!(!client.verify_lookup(&shallow));

    // Another entry's value under alice's name: the trie proof is for
    // alice's keyhash, so bob's value cannot hash into it.
    let mut swapped = good.clone();
    swapped.value = PK3.to_vec();
    swapped.membership_proof.value = PK3.to_vec();
    assert!(!client.verify_lookup(&swapped));

    // The single Bloom opening is load-bearing too.
    let mut no_bloom = good.clone();
    no_bloom.membership_proof.leaf_bloom_proof.aux_hashes.clear();
    assert!(!client.verify_lookup(&no_bloom));
}

// ---------------------------------------------------------------------------
// 12. Bucket height: no filter above it
// ---------------------------------------------------------------------------

/// The structural claim of the whole scheme: a node's SIZE decides whether
/// it carries a filter, and the two forms hash differently.
///
/// With `L = 4` a forest of 8 leaves has filtered nodes at sizes 1, 2 and 4
/// and a bare root at 8 — including the cascade that switches form
/// mid-carry (the size-4 bucket root is built, then immediately carried
/// into a bare size-8 parent).
#[test]
fn filters_stop_at_bucket_height() {
    let mut server = RefServer::new(M, K, LAM, 0, L);
    for i in 0..8u32 {
        server.add_epoch(&[(&format!("u{i}"), PK1)]);
    }
    let root = &server.forest.roots[0];
    assert_eq!(root.size, 8, "8 commits carry into one tree");
    assert!(root.bloom_root.is_none(), "a size-8 node is above bucket height L=4");

    // Its children are the bucket roots and DO carry filters, as does
    // everything below them.
    fn check(node: &merkle_bloom::fmn::FMNNode, bucket_leaves: u64) {
        assert_eq!(
            node.bloom_root.is_some(),
            node.size as u64 <= bucket_leaves,
            "size {} has the wrong filter shape",
            node.size
        );
        if let (Some(l), Some(r)) = (node.left.as_deref(), node.right.as_deref()) {
            check(l, bucket_leaves);
            check(r, bucket_leaves);
        }
    }
    check(root, L);

    // The digests really are the two different formulas.
    let (l, r) = (root.left.as_ref().unwrap(), root.right.as_ref().unwrap());
    assert_eq!(
        root.hash,
        merkle_bloom::fmn::bare_node_digest(&l.hash, &r.hash),
        "a bare node hashes with BARE_NODE_PREFIX"
    );
    assert_eq!(
        l.hash,
        merkle_bloom::fmn::node_digest(
            &l.left.as_ref().unwrap().hash,
            &l.right.as_ref().unwrap().hash,
            &l.bloom_root.unwrap(),
        ),
        "a bucket root hashes with NODE_PREFIX over its filter"
    );
}

/// A membership path's level shapes come from their heights, and a level
/// in the wrong shape is REJECTED rather than hashed the other way — the
/// check that keeps a filter out of a height no digest binds.
#[test]
fn membership_level_shapes_are_checked_against_their_height() {
    let mut server = RefServer::new(M, K, LAM, 0, L);
    let mut client = KTClient::new(M, K, LAM, 0, L);
    for i in 0..8u32 {
        assert!(client.update_from_epoch(&server.add_epoch(&[(&format!("u{i}"), PK1)])));
    }
    let look = server.lookup("u3").expect("lookup");
    assert!(client.verify_lookup(&look), "the honest proof verifies");

    let path = &look.membership_proof.path;
    assert_eq!(path.len(), 3, "a size-8 tree has a 3-level path");
    // Levels 0 and 1 produce nodes of 2 and 4 leaves (filtered); level 2
    // produces 8 (bare).
    assert!(path[0].bloom_root.is_some());
    assert!(path[1].bloom_root.is_some());
    assert!(path[2].bloom_root.is_none(), "the top level is above bucket height");

    // Giving the bare level a filter is refused, whatever the value —
    // there is no root it could be checked against.
    let mut forged = look.clone();
    forged.membership_proof.path[2].bloom_root = Some([0u8; 32]);
    assert!(!client.verify_lookup(&forged), "a filter above bucket height must be refused");
    let honest_root = look.membership_proof.path[1].bloom_root.unwrap();
    let mut forged = look.clone();
    forged.membership_proof.path[2].bloom_root = Some(honest_root);
    assert!(!client.verify_lookup(&forged), "borrowing a real filter root does not help");

    // And stripping a filtered level's root is refused too.
    let mut stripped = look.clone();
    stripped.membership_proof.path[1].bloom_root = None;
    assert!(!client.verify_lookup(&stripped), "a missing in-bucket filter must be refused");
}

/// The auditor refuses a bundle whose summary shape disagrees with its own
/// size: a filter where the size says there is none (a filter nothing
/// binds), or none where the size says there is one (a filter it could
/// then never check).
#[test]
fn auditor_refuses_a_summary_whose_shape_disagrees_with_its_size() {
    let mut server = RefServer::new(M, K, LAM, 0, L);
    let mut client = KTClient::new(M, K, LAM, 0, L);
    let b1 = server.add_epoch(&[("u0", PK1)]);
    assert!(client.update_from_epoch(&b1), "the honest bundle audits");

    // The new side is one LEAF, which must carry a filter. Dropping it is
    // refused; so is claiming a size the shape does not match.
    let mut no_filter = server.add_epoch(&[("u1", PK2)]);
    no_filter.bloom_aware_proof.new_tree_summaries[0].bloom_root = None;
    assert!(!client.update_from_epoch(&no_filter), "a leaf without a filter is malformed");

    let mut wrong_size = no_filter.clone();
    wrong_size.bloom_aware_proof.new_tree_summaries[0].bloom_root = None;
    wrong_size.bloom_aware_proof.new_tree_summaries[0].size = 8;
    assert!(
        !client.update_from_epoch(&wrong_size),
        "a size-8 'leaf' is not one commit's leaf"
    );

    // The client's state is untouched by either rejection.
    assert_eq!(client.current_epoch, 1);
}

/// A published leaf may not claim more filter positions than its entries
/// could have set. Without the bound a leaf could saturate its bucket's
/// filters and kill absence for every identity in it.
#[test]
fn auditor_refuses_a_leaf_claiming_too_many_positions() {
    use merkle_bloom::key_transparency::compress_bloom_indices;

    let mut server = RefServer::new(M, K, LAM, 0, L);
    let mut client = KTClient::new(M, K, LAM, 0, L);
    // One entry, so the bound is k = 3 positions.
    let bundle = server.add_epoch(&[("u0", PK1)]);
    let summary = &bundle.bloom_aware_proof.new_tree_summaries[0];
    assert_eq!(summary.n_entries, 1);

    // k+1 positions, re-merkleized so the summary is self-consistent: only
    // the count bound can catch this.
    let fat: Vec<u32> = (0..=K).map(|i| i * 7).collect();
    assert!(fat.len() as u32 > K);
    let mut forged = bundle.clone();
    let trie_root = summary.trie_root.unwrap();
    let root = merkle_bloom::bloom::SimpleBloom::merkleize_sparse(&fat, M, K, LAM);
    forged.bloom_aware_proof.new_tree_summaries[0].bloom_root = Some(root);
    forged.bloom_aware_proof.new_tree_summaries[0].tree_hash =
        merkle_bloom::fmn::leaf_digest(&trie_root, &root, 1);
    forged.bloom_aware_proof.new_tree_blooms[0] = compress_bloom_indices(&fat, M);
    // The forged root does not fold to the bundle's `new_root` either, but
    // the position bound is what refuses it first and on its own terms.
    assert!(
        !client.update_from_epoch(&forged),
        "a leaf claiming more than n_entries * k positions must be refused"
    );

    // Control: the honest bundle still audits.
    assert!(client.update_from_epoch(&bundle));
}

/// The old-forest snapshot (the bootstrap payload) stops growing once the forest passes
/// bucket height — the auditor-memory claim the whole design rests on.
/// `persisted_bundle_size_does_not_grow_with_the_forest` measures the same
/// payload under a bucket that holds everything; this one shows what a
/// production-sized bucket does to it.
#[test]
fn snapshot_stops_growing_past_bucket_height() {
    // A bucket of 4 leaves, so from 8 commits on most roots are bare.
    let mut server = RefServer::new(14, K, LAM, 0, 4);
    let mut snapshot_sizes = Vec::new();
    for e in 0..64u32 {
        let bundle = server.add_epoch(&[(&format!("user-{e}"), PK1)]);
        let snap: usize = bundle
            .digest_only_proof
            .as_ref()
            .expect("oracle path keeps the bootstrap proof")
            .old_tree_blooms
            .iter()
            .map(|cb| cb.as_ref().map_or(0, |cb| cb.serialize().len()))
            .sum();
        snapshot_sizes.push(snap);
    }
    // At most `b + 1 = 3` roots can be at or below bucket height at once
    // (sizes 1, 2 and 4 are the only in-bucket powers of two), so the
    // snapshot is bounded no matter how long the log gets.
    let peak = *snapshot_sizes.iter().max().unwrap();
    let last = *snapshot_sizes.last().unwrap();
    assert!(
        last <= peak,
        "snapshot at 64 epochs ({last} B) exceeded the peak ({peak} B)"
    );
    // Non-vacuity: the forest really did grow past bucket height, so most
    // of its roots now carry nothing.
    let bare = server.forest.roots.iter().filter(|r| r.bloom_root.is_none()).count();
    assert!(bare >= 1, "the fixture never crossed bucket height");
    assert_eq!(
        server.forest.roots.iter().filter(|r| r.bloom_root.is_some()).count(),
        server.forest.roots.len() - bare
    );
}

/// The running filter is a Bloom filter, so it has false positives — and a
/// label it falsely reports as present must fall back to walking the open
/// bucket's trees rather than failing.
///
/// `m = 6` here (64 bits) makes false positives common, which is the point:
/// at the design point they are rare, but a proof that could only be built
/// when the filter cooperates would be a liveness bug waiting for scale.
/// Detected by the perturbation from the token tests, read the other way: a
/// proof with NO token does not depend on `running_root`, so a foreign value
/// must make no difference to it.
#[test]
fn a_false_positive_in_the_running_filter_falls_back_to_the_trees() {
    let mut server = make_server();
    let mut client = make_client();
    // Four leaves close bucket 0; a fifth opens bucket 1. That fifth leaf
    // carries many entries, so the running filter over the open bucket holds
    // enough bits (at 64 of them) for false positives to be common — with one
    // label in it they would be a fraction of a percent and this test would
    // be measuring nothing.
    for e in 0..4 {
        let label = format!("filler-{e:04}");
        let bundle = server.add_epoch(&[(label.as_str(), PK1)]);
        assert!(client.update_from_epoch(&bundle));
    }
    let dense: Vec<String> = (0..12).map(|i| format!("open-{i:04}")).collect();
    let dense_refs: Vec<(&str, &[u8])> = dense.iter().map(|s| (s.as_str(), PK1)).collect();
    let bundle = server.add_epoch(&dense_refs);
    assert!(client.update_from_epoch(&bundle));
    let head: u64 = client.tree_summaries.iter().map(|ts| ts.size as u64).sum();
    assert_eq!(head % L, 1, "one leaf into the second bucket");
    let roots: Vec<[u8; 32]> = client.tree_summaries.iter().map(|ts| ts.tree_hash).collect();
    let good = client.running_root;
    let mut bad = good;
    bad[0] ^= 1;

    // Absent labels, split by whether the running filter admits a zero bit
    // for them. At m = 6 both kinds exist.
    let (mut with_token, mut fell_back) = (0usize, 0usize);
    for i in 0..64u32 {
        let label = format!("absent-{i:04}");
        let Some(audit) = server.audit(&label, 0) else { continue };
        let proof = &audit.nonmembership_proof;
        assert!(
            FMNForest::verify_nonmembership_since(
                proof, &roots, head, 0, Some(&good), M, K, LAM, L,
            ),
            "absence of {label} must verify against the audited head"
        );
        // Whether a token is present is exactly whether the running root
        // matters — no need to read the script to find out.
        if FMNForest::verify_nonmembership_since(
            proof, &roots, head, 0, Some(&bad), M, K, LAM, L,
        ) {
            fell_back += 1;
        } else {
            with_token += 1;
        }
    }
    assert!(with_token > 0, "no absence proof used the running filter at all");
    assert!(
        fell_back > 0,
        "no absence proof hit a running-filter false positive — this test is not \
         exercising the fallback any more, so lower m or add labels"
    );
}

/// A 256-entry table of byte patterns whose popcounts follow Binomial(8, p),
/// so one random table lookup per output byte fills a filter to density `p`.
///
/// [`dense_merkleize_cost_by_m`] needs filters of a given density at m up to
/// 32, and drawing the `-ln(1-p)·2^m` individual bit positions a real filter
/// would take means 1.4e9 random writes into a 537 MB array — a minute of
/// TLB misses per filter, measuring the wrong thing. What a merkleize costs
/// depends on which CHUNKS are non-zero and on their contents, not on where
/// in a chunk the bits sit, so a per-byte draw at the same density is the
/// same measurement.
#[cfg(test)]
fn density_table(p: f64) -> [u8; 256] {
    let mut probs = [0f64; 9];
    for c in 0..=8usize {
        let binom = (0..c).fold(1.0, |acc, i| acc * (8 - i) as f64 / (i + 1) as f64);
        probs[c] = binom * p.powi(c as i32) * (1.0 - p).powi((8 - c) as i32);
    }
    let mut table = [0u8; 256];
    let mut idx = 0usize;
    let mut acc = 0.0;
    for c in 0..=8usize {
        acc += probs[c];
        let upto = ((acc * 256.0).round() as usize).min(256);
        while idx < upto {
            // A byte with popcount `c`, rotated so the set bits are not always
            // in the same places within the byte.
            let base: u8 = if c >= 8 { 0xFF } else { ((1u16 << c) - 1) as u8 };
            table[idx] = base.rotate_left((idx % 8) as u32);
            idx += 1;
        }
    }
    while idx < 256 {
        table[idx] = 0xFF;
        idx += 1;
    }
    table
}

/// What the one unavoidable per-epoch `O(2^m)` cost is, at each `m` the
/// grid uses.
///
/// `cargo test --release --test test_kt dense_merkleize_cost_by_m --
/// --ignored --nocapture`
///
/// The head commits `running_root` every epoch, so the auditor merkleizes a
/// dense `2^m`-bit filter every epoch, single-threaded (the auditor stays
/// serial by decision; `merkleize_par` is the server's commit path only).
/// The cost is one hash per non-zero 256-bit chunk (about 270 ms at m = 30
/// on a laptop), so it should double with `m` — this measures that instead
/// of assuming it, and it is what `tradeoff_grid`'s `MERKLEIZE_ANCHORS` holds.
///
/// Also at 1% density, where the zero-mode uniform collapse starts folding
/// all-zero chunks and the cost falls below the ceiling: that is the floor a
/// nearly-empty open bucket pays, and the reason the running token is 47
/// bytes rather than a full opening.
///
/// `G2A_REPS` sets the repetitions per cell and `G2A_M` a comma-separated
/// list of `m` values.
///
/// Ignored: m = 32 alone is a 537 MB allocation and the whole sweep is about
/// a minute.
#[test]
#[ignore]
fn dense_merkleize_cost_by_m() {
    use merkle_bloom::bloom::SimpleBloom;
    use std::time::Instant;

    const K: u32 = 2;
    const LAM: u32 = 256;
    let reps: usize = std::env::var("G2A_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let m_values: Vec<u32> = std::env::var("G2A_M")
        .ok()
        .map(|v| v.split(',').map(|t| t.trim().parse().unwrap()).collect())
        .unwrap_or_else(|| vec![28, 29, 30, 31, 32]);

    // The grid's three filter loads are stated as the fraction of bits DRAWN
    // at bucket close (2·entries/2^m = 32 / 16 / 8 percent); the fraction SET
    // is 1 − e^(−that). The three sparse rows look for the zero-mode
    // uniform-collapse floor: a chunk collapses only when ALL 256 of its bits are zero, which
    // at 1% density happens to just 8% of chunks — so the floor is much
    // further down than "1% load" suggests, and the sparse rows are there to
    // say where.
    let drawn = [0.32f64, 0.16, 0.08, 0.01, 0.001, 0.0001];

    println!("serial merkleize of a dense 2^m filter, k={K} lam={LAM}, {reps} reps each");
    println!(
        "{:>3}  {:>9}  {:>7}  {:>7}  {:>9}  {:>9}  {:>11}",
        "m", "chunks", "drawn%", "set%", "mean ms", "best ms", "ns/chunk",
    );
    let mut rows: Vec<(u32, f64, f64)> = Vec::new();
    for &m in &m_values {
        for &d in &drawn {
            let p = 1.0 - (-d).exp();
            let table = density_table(p);
            let mut bloom = SimpleBloom::new(m, K, LAM);
            let mut x: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((m as u64) << 32) ^ (d * 1e6) as u64;
            for b in bloom.bits.iter_mut() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *b = table[((x >> 33) & 0xFF) as usize];
            }
            let set: u64 = bloom.bits.iter().map(|b| b.count_ones() as u64).sum();
            let n_chunks = (1u64 << m) / LAM as u64;

            let mut best = f64::MAX;
            let mut total = 0.0;
            let mut root = [0u8; 32];
            for _ in 0..reps {
                let t = Instant::now();
                root = bloom.merkleize();
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                total += ms;
                best = best.min(ms);
            }
            assert_ne!(root, [0u8; 32], "a merkleize that returns nothing is not timed");
            let mean = total / reps as f64;
            println!(
                "{:>3}  {:>9}  {:>7.0}  {:>7.1}  {:>9.1}  {:>9.1}  {:>11.1}",
                m,
                n_chunks,
                d * 100.0,
                100.0 * set as f64 / (1u64 << m) as f64,
                mean,
                best,
                best * 1e6 / n_chunks as f64,
            );
            if (d - 0.16).abs() < 1e-9 {
                rows.push((m, mean, best));
            }
        }
    }
    // The line `tradeoff_grid::MERKLEIZE_ANCHORS` wants, at the middle load.
    println!("\nMERKLEIZE_ANCHORS candidates (16% drawn):");
    for (m, mean, best) in &rows {
        println!("    ({m}, {mean:.1}),   // best {best:.1} ms");
    }
    if let Some((_, first, _)) = rows.first() {
        print!("  doubling check:");
        for (m, mean, _) in &rows {
            print!(" m={m}:{:.2}x", mean / first);
        }
        println!("  (expect 1, 2, 4, 8, 16 if the cost is one hash per chunk)");
    }
}

/// What an epoch costs the auditor at the design point.
///
/// `cargo test --release --test test_kt design_point_auditor_cost -- --ignored
/// --nocapture`
///
/// Ignored because it wants minutes and gigabytes, not because it is
/// optional — it is the number that says whether a 2^31 build can be audited
/// from genesis, and that cannot be settled by reading the code. Parameters
/// are the operating point's: m = 30, one 65,536-entry leaf per commit,
/// 2048-leaf buckets. `C4_EPOCHS` (epochs walked), `C4_FILL` (entries per
/// leaf), `C4_M` and `C4_BUCKET_LEAVES` override them; `C4_MERKLE_EVERY`
/// sets how often the accumulator's merkleize is re-timed on its own (the
/// split `tradeoff_grid`'s merge anchors are read from).
///
/// Times the server's commit and the auditor's whole `update_from_epoch`
/// separately, because they are bounded by different things — the server may
/// use every core, the auditor is one thread on someone's desktop — and
/// prints the auditor's retained filter state beside them, since that state
/// is what sets the usable `m`.
#[test]
#[ignore]
fn design_point_auditor_cost() {
    use merkle_bloom::fmn::FMNForest;
    use std::time::Instant;

    const M: u32 = 30;
    const K: u32 = 2;
    const LAM: u32 = 256;
    const CAP: u32 = 65536;
    const BL: u64 = 2048;
    // Enough to cross the sparse/dense threshold for a retained root
    // (2^30/32 = 33.5M set bits, reached at ~256 leaves) and to show the
    // per-epoch trend. A full bucket is 2048 and extrapolates.
    let epochs: usize = std::env::var("C4_EPOCHS").ok().and_then(|v| v.parse().ok()).unwrap_or(288);
    // Entries per leaf — the update RATE, since one commit is one leaf.
    // Default 65,536, the build epochs' fill; the tradeoff grid needs
    // 10,500, the Feb-2026 rate (p50 of the Oct 2025 / Feb 2026 WhatsApp
    // epochs; today's is about 2.2x that, 23,000,
    // docs/whatsapp_update_rate.md §3/§5).
    // When it is set, the cap goes to 0 (unbounded) as deployed: a batch over a hard cap is sliced
    // into several leaves and the one-leaf-per-commit rule then refuses the
    // commit, so a cap of 16,384 would fail ~1% of real epochs.
    let fill: u64 = std::env::var("C4_FILL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(CAP as u64);
    let cap: u32 = if std::env::var("C4_FILL").is_ok() { 0 } else { CAP };
    // The grid needs the same measurement at m = 30, 31 and 32. Memory: the
    // server's own running filter and the auditor's accumulator are both
    // `2^m/8` (537 MB each at m = 32), plus the forest's sparse leaf lists.
    let m: u32 = std::env::var("C4_M").ok().and_then(|v| v.parse().ok()).unwrap_or(M);
    // The bucket size, overridable, because the two things this harness has
    // to show need different ones. The per-epoch TIME and the retained bytes
    // want the operating point's 2048, where a full bucket is 2048 commits
    // and out of reach on a laptop (the SERVER's commit dominates, at
    // 1–2.5 s each). The bucket CLOSE — the seal, the accumulator's
    // cross-check, the reset, and the steady state over complete buckets —
    // wants a bucket small enough to walk several of. Both are the design
    // point in every other parameter, and the carry cost per epoch scales
    // with log2(bucket), which is what lets one be read off the other.
    let bl: u64 = std::env::var("C4_BUCKET_LEAVES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(BL);

    let mut server = RefServer::new(m, K, LAM, cap, bl);
    // Without eviction every leaf keeps a materialized 2^30-bit filter —
    // 134 MB each, so the forest alone would not fit. Eviction keeps them as
    // sparse indices, which is also what a real ingest does.
    server.forest = FMNForest::with_evict(m, K, LAM, cap, bl);
    server.set_scale_ingest(true);
    let mut client = KTClient::new(m, K, LAM, cap, bl);

    println!(
        "m={m} k={K} lam={LAM} cap={cap} entries/leaf={fill} bucket_leaves={bl}, \
         {epochs} epochs"
    );
    println!("{:>6}  {:>9}  {:>9}  {:>9}", "epoch", "commit ms", "audit ms", "state MB");
    let mut audit_total = 0.0f64;
    let mut audit_max = 0.0f64;
    // Step 5's merkleize, re-timed on the same accumulator every
    // `C4_MERKLE_EVERY`-th epoch (default 4) outside the audit timer. A short
    // walk never leaves the sparse start of its bucket (under ~1% drawn),
    // where all-zero chunks collapse and the merkleize costs well under the
    // dense line, so the merge phase is the audit mean less THIS, not less
    // `tradeoff_grid`'s line.
    let merkle_every: usize = std::env::var("C4_MERKLE_EVERY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let (mut merkle_total, mut merkle_n) = (0.0f64, 0usize);
    for e in 0..epochs {
        let labels: Vec<Vec<u8>> = (0..fill)
            .map(|i| format!("id-{:07}-{:08}", e, i).into_bytes())
            .collect();
        let entries: Vec<(&[u8], &[u8])> =
            labels.iter().map(|l| (l.as_slice(), b"v".as_slice())).collect();

        let t = Instant::now();
        let bundle = server.add_epoch_bytes(&entries);
        let commit_ms = t.elapsed().as_secs_f64() * 1000.0;

        let t = Instant::now();
        assert!(client.update_from_epoch(&bundle), "audit failed at epoch {}", e + 1);
        let audit_ms = t.elapsed().as_secs_f64() * 1000.0;
        audit_total += audit_ms;
        audit_max = audit_max.max(audit_ms);
        if e % merkle_every == merkle_every - 1 && ((e + 1) as u64) % bl != 0 {
            let acc = client.running.as_ref().expect("an auditing client holds the accumulator");
            let t = Instant::now();
            std::hint::black_box(acc.merkleize());
            merkle_total += t.elapsed().as_secs_f64() * 1000.0;
            merkle_n += 1;
        }

        // Report sparsely, plus every epoch that closes a bucket, the one
        // after it (the first epoch of a fresh bucket), and every power of
        // two (where the biggest carry happens).
        let head = (e + 1) as u64;
        if head % 32 == 0 || head.is_power_of_two() || head % bl == 0 || head % bl == 1 {
            // Retained filter state, from the representations themselves:
            // `rss_bytes` reports 0 on macOS, and the allocator's high-water
            // mark would not separate the auditor's state from the server's
            // forest anyway — both live in this one process.
            let state: usize = client.tree_blooms.iter().flatten().map(|f| f.heap_bytes()).sum();
            println!(
                "{:>6}  {:>9.1}  {:>9.1}  {:>9.1}",
                head,
                commit_ms,
                audit_ms,
                state as f64 / 1e6,
            );
            // What each retained root is held as, and what it costs: the
            // open bucket's lists are packed and the closed bucket's root
            // is sealed.
            let shapes: Vec<String> = client
                .tree_summaries
                .iter()
                .zip(client.tree_blooms.iter())
                .filter_map(|(ts, f)| {
                    f.as_ref()
                        .map(|f| format!("{}:{}={:.0}MB", ts.size, f.kind(), f.heap_bytes() as f64 / 1e6))
                })
                .collect();
            println!("          roots: {}", shapes.join(" "));
        }
    }
    let n = epochs as f64;
    println!(
        "\nauditor: mean {:.1} ms/epoch, worst {:.1} ms  (target 0.35 s/epoch)",
        audit_total / n,
        audit_max
    );
    if merkle_n > 0 {
        let merkle = merkle_total / merkle_n as f64;
        println!(
            "  of which the accumulator's merkleize (step 5, {merkle_n} epochs re-timed): \
             {merkle:.1} ms ⇒ leaf validation + carries + pack {:.1} ms/epoch",
            audit_total / n - merkle,
        );
    }
    let bytes: usize = client.tree_blooms.iter().flatten().map(|f| f.heap_bytes()).sum();
    // A sealed root has no bits to count — reading one panics, by design.
    let bits: usize = client
        .tree_blooms
        .iter()
        .flatten()
        .filter(|f| f.kind() != "sealed")
        .map(|f| f.n_set())
        .sum();
    let acc_bytes = client.running.as_ref().map(|b| b.raw_bytes().len()).unwrap_or(0);
    println!(
        "retained filter state: {:.1} MB over {} in-bucket roots ({} set bits)  \
         (target ~195 MB)",
        bytes as f64 / 1e6,
        client.tree_blooms.iter().flatten().count(),
        bits,
    );
    println!(
        "  plus the running accumulator, {:.1} MB of bits (dense by design: touched and \
         merkleized every epoch) ⇒ {:.1} MB resident",
        acc_bytes as f64 / 1e6,
        (bytes + acc_bytes) as f64 / 1e6,
    );
    println!(
        "  all-sparse would be {:.1} MB; process RSS is not reported here because the server's \
         forest shares this process",
        bits as f64 * 4.0 / 1e6
    );
}

/// The same end-to-end paths at every leaf regime: cap 1 (one entry per
/// leaf), cap 0 (the whole batch in one leaf), and cap 3 (a batch sliced
/// into bounded leaves). Nothing about lookups, audits, latest proofs, or
/// cascading merges may depend on which one a deployment picks.
#[test]
fn end_to_end_at_every_cap() {
    let (m, k, lam) = (20u32, 3u32, 256u32);
    let first: [(&str, &[u8]); 4] = [
        ("555-0100", b"pk_v1"), ("555-0101", b"pk_bob"),
        ("555-0102", b"pk_c"), ("555-0103", b"pk_d"),
    ];
    let second: [(&str, &[u8]); 4] = [
        ("555-0100", b"pk_v2"), ("555-0104", b"pk_e"),
        ("555-0105", b"pk_f"), ("555-0106", b"pk_g"),
    ];
    for cap in [1u32, 0, 3] {
        let mut server = RefServer::new(m, k, lam, cap, L);
        let mut client = KTClient::new(m, k, lam, cap, L);
        // One commit is one leaf, so a cap bounds the batch: the same
        // eight entries arrive as 8, 2, or 4 commits.
        let per_commit = if cap == 0 { 4 } else { cap as usize };
        let mut n_epochs = 0u64;
        let mut commit_all =
            |server: &mut RefServer, client: &mut KTClient, batch: &[(&str, &[u8])]| {
                for chunk in batch.chunks(per_commit) {
                    let b = server.add_epoch(chunk);
                    n_epochs += 1;
                    assert_eq!(b.epoch, n_epochs, "cap {cap}");
                    assert_ne!(b.old_root, b.new_root, "cap {cap}");
                    let leaves = &b.bloom_aware_proof.new_tree_summaries;
                    assert_eq!(leaves.len(), 1, "cap {cap}: one leaf per commit");
                    assert_eq!(
                        leaves[0].n_entries as usize,
                        chunk.len(),
                        "cap {cap}: batch in one leaf"
                    );
                    assert!(
                        verify_digest_only_proof(
                            &b.old_root,
                            &b.new_root,
                            b.digest_only_proof.as_ref().unwrap(),
                            m,
                            k,
                            lam,
                            L,
                        )
                        .is_some(),
                        "cap {cap}: digest-only merge"
                    );
                    assert!(client.update_from_epoch(&b), "cap {cap}: epoch {n_epochs}");
                }
            };

        commit_all(&mut server, &mut client, &first);
        let look = server.lookup("555-0100").expect("lookup");
        assert_eq!(look.value, b"pk_v1", "cap {cap}");
        assert!(client.verify_lookup(&look), "cap {cap}: lookup proof");

        // Cascading merges: more commits that carry into the first.
        commit_all(&mut server, &mut client, &second);

        // Audit: a label no epoch ever registered.
        let audit = server.audit("555-9999", 0).expect("audit");
        assert!(client.verify_audit(&audit), "cap {cap}: audit");

        // Latest: the rotated key, not the original.
        let latest = server.prove_latest("555-0100").expect("latest");
        assert_eq!(latest.value, b"pk_v2", "cap {cap}");
        assert!(client.verify_latest(&latest), "cap {cap}: latest proof");
    }
}
