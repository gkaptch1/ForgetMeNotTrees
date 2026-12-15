//! Storage tests: differential against the in-RAM `KTServer` oracle,
//! replay/reopen, the crash-recovery matrix, the path index (parent
//! pointers, leaf.anc, run lists, manifest tail trees), and the
//! disk-proof checks (proofs generated purely from the store files,
//! byte-compared to the native prover and passed through the
//! anchored client verifiers — including after crash recovery).
//!
//! Everything differential runs at several leaf caps. The store's two
//! coordinate spaces only come apart above cap 1, so a suite that ran at
//! one entry per leaf would check the arithmetic that maps entries to
//! leaves against the case where it is the identity.

use std::path::PathBuf;

use merkle_bloom::fmn::FMNNode;
use merkle_bloom::key_transparency::{KTClient, KTServer};
use merkle_bloom::server::disk::DiskSource;
use merkle_bloom::server::prover;
use merkle_bloom::store::epoch_log::{deserialize_bundle, serialize_bundle};
use merkle_bloom::store::node_meta::NodeMetaStore;
use merkle_bloom::store::path_index::ParentStore;
use merkle_bloom::store::{
    CommitStage, LabelIndexMode, LeafRun, StoreConfig, StorePipeline, TierPolicy,
    ANCHOR_SAMPLE_EVERY, REC_NONE,
};

const M: u32 = 14;
const K: u32 = 2;
const LAM: u32 = 256;

mod common;
use common::{chunk_for_cap, chunk_history, Audit, Oracle, RefVerify, VrfLedger};

/// Fresh per-test store directory under target/.
fn test_dir(name: &str) -> PathBuf {
    common::scratch_dir("test-store", name)
}

fn config() -> StoreConfig {
    common::store_config(M, K, LAM)
}

/// The same config with `fsync` back on. `common::store_config` turns it
/// off for speed, which is right for the differentials — they compare a
/// store against an oracle and never kill a machine — but a test whose
/// subject is the durability protocol itself (the crash matrix, the torn
/// tails, the manifest fallback) has to exercise the real one.
fn durable(cfg: StoreConfig) -> StoreConfig {
    cfg.with_fsync(true)
}

/// Caps every differential runs at: one leaf per epoch batch (the
/// default), one entry per leaf, and a small cap that
/// slices a batch into several leaves with a short one at the end — the
/// case where entry positions and leaf positions genuinely disagree.
const CAPS: [u32; 3] = [0, 1, 7];

/// An oracle engine matching a store's parameters. Taking the cap from
/// the config rather than pinning it is what keeps the oracle honest:
/// at a different cap it would build a different forest and the
/// differential would compare two unrelated things.
fn oracle_for(cfg: &StoreConfig) -> Oracle {
    Oracle::new(cfg)
}

/// Deterministic epoch workload: epoch `e` gets `n_ops` ops, roughly 60%
/// updates to existing labels once enough exist. Labels are exactly 16
/// bytes, values exactly 32, both UTF-8.
fn epoch_ops(e: usize, n_ops: usize, n_labels_so_far: &mut usize) -> Vec<(String, Vec<u8>)> {
    let mut ops = Vec::with_capacity(n_ops);
    for i in 0..n_ops {
        let r = blake3::hash(format!("op-{e}-{i}").as_bytes()).as_bytes()[0] as usize;
        let label_id = if *n_labels_so_far > 4 && r % 10 < 6 {
            // Update an existing label.
            r % *n_labels_so_far
        } else {
            let id = *n_labels_so_far;
            *n_labels_so_far += 1;
            id
        };
        let label = format!("L{label_id:015}");
        let value = format!("V-e{e:06}-i{i:06}-{label_id:014}");
        assert_eq!(label.len(), 16);
        assert_eq!(value.len(), 32);
        ops.push((label, value.into_bytes()));
    }
    ops
}

fn as_entries(ops: &[(String, Vec<u8>)]) -> Vec<(&[u8], &[u8])> {
    ops.iter().map(|(l, v)| (l.as_bytes(), v.as_slice())).collect()
}

/// Descend the persisted node-meta records alongside the oracle forest,
/// asserting hash/bloom_root/epoch equality and the parent back-pointer at
/// every record. Descent stops at the band floor `min`: child pointers
/// there are REC_NONE and the sub-band content is bound by run lists
/// instead. Returns the number of records visited.
fn compare_subtree(
    metas: &NodeMetaStore,
    parents: &ParentStore,
    trie_top: Option<&merkle_bloom::store::LeafTrieLog>,
    level: u32,
    rec: u64,
    expected_parent: u64,
    node: &FMNNode,
    min: u32,
) -> u64 {
    let meta = metas
        .get(level, rec)
        .unwrap_or_else(|e| panic!("meta (L{level}, rec {rec}) unreadable: {e}"));
    assert_eq!(meta.hash, node.hash, "hash mismatch at (L{level}, rec {rec})");
    if level == 0 {
        // With level 0 stored, record `rec` IS leaf position `rec`, and its
        // persisted trie top must be the top of the oracle leaf's own trie.
        if let Some(log) = trie_top {
            let body = node.leaf_body().expect("oracle leaf retains its entries");
            assert_eq!(
                log.read(rec).unwrap_or_else(|e| panic!("leaf.trie record {rec}: {e}")),
                body.trie().top(log.depth()),
                "trie top at leaf {rec}"
            );
        }
    }
    // A node above bucket height has no filter, and its record's slot is
    // the all-zero placeholder `persist_node` writes there.
    let want_bloom_root = node.bloom_root.unwrap_or([0u8; 32]);
    assert_eq!(
        meta.bloom_root, want_bloom_root,
        "bloom_root mismatch at (L{level}, rec {rec})"
    );
    assert_eq!(
        parents.get(level, rec).expect("parent slot"),
        expected_parent,
        "parent pointer at (L{level}, rec {rec})"
    );
    if min > 0 && level == min {
        assert_eq!(meta.left, REC_NONE, "band-floor child pointer at (L{level}, rec {rec})");
        assert_eq!(meta.right, REC_NONE, "band-floor child pointer at (L{level}, rec {rec})");
        return 1;
    }
    match (node.left.as_deref(), node.right.as_deref()) {
        (Some(l), Some(r)) => {
            assert_ne!(meta.left, REC_NONE, "missing left child at (L{level}, rec {rec})");
            assert_ne!(meta.right, REC_NONE, "missing right child at (L{level}, rec {rec})");
            1 + compare_subtree(metas, parents, trie_top, level - 1, meta.left, rec, l, min)
                + compare_subtree(metas, parents, trie_top, level - 1, meta.right, rec, r, min)
        }
        _ => {
            assert_eq!(meta.left, REC_NONE);
            assert_eq!(meta.right, REC_NONE);
            1
        }
    }
}

/// Expand a run list and assert it is exactly `node`'s leaf set in leaf
/// order — each leaf's record reproducing the oracle leaf's digest, and
/// its entry window reproducing that leaf's entries — that the list is
/// maximal (non-empty, seam-coalesced), and that every covered `leaf.anc`
/// slot equals `anc_expect`.
///
/// Runs are LEAF positions, so this is also where the two spaces are
/// checked against each other: the record at leaf `pos` names an
/// `entry.log` window, and the entries in that window must be exactly the
/// ones the oracle's leaf holds, in order.
fn assert_runs_cover_node(
    pipeline: &StorePipeline,
    runs: &[LeafRun],
    node: &FMNNode,
    anc_expect: u64,
) {
    fn leaves<'a>(node: &'a FMNNode, out: &mut Vec<&'a FMNNode>) {
        match (node.left.as_deref(), node.right.as_deref()) {
            (Some(l), Some(r)) => {
                leaves(l, out);
                leaves(r, out);
            }
            _ => out.push(node),
        }
    }
    let mut ls = Vec::new();
    leaves(node, &mut ls);
    let anc = pipeline.anc_log().expect("anc log");
    let mut i = 0usize;
    let mut prev_end: Option<u64> = None;
    for &(start, len) in runs {
        assert!(len > 0, "empty run");
        if let Some(pe) = prev_end {
            assert_ne!(pe, start, "adjacent runs not coalesced at pos {start}");
        }
        prev_end = Some(start + len as u64);
        for pos in start..start + len as u64 {
            let rec = pipeline.leaf_log().read(pos).expect("leaf read");
            let leaf = ls.get(i).unwrap_or_else(|| panic!("run list longer than leaf set"));
            assert_eq!(rec.hash(), leaf.hash, "leaf record digest at pos {pos}");
            assert_eq!(rec.n_entries as u64, leaf.n_entries, "leaf entry count at pos {pos}");
            let body = leaf.leaf_body().expect("leaf retains its entries");
            let window = pipeline
                .entry_log()
                .read_window(rec.first_entry, rec.n_entries as usize)
                .expect("entry window");
            assert_eq!(window.len(), body.len(), "entry window size at leaf {pos}");
            // The store writes each slice in trie order, so the window is
            // the oracle body's entries in keyhash order.
            for (j, ((l, v), (tl, tv))) in window.iter().zip(body.trie().entries()).enumerate() {
                assert_eq!(&l[..], tl, "entry label at leaf {pos} slot {j}");
                assert_eq!(&v[..], tv, "entry value at leaf {pos} slot {j}");
            }
            assert_eq!(anc.get(pos).expect("anc read"), anc_expect, "anc at pos {pos}");
            i += 1;
        }
    }
    assert_eq!(i, ls.len(), "run list shorter than leaf set");
}

/// With `min_meta_level > 0`: every stored min-level node's run record
/// covers exactly its oracle leaf set (anc slots pointing back at it), and
/// the min-level runs plus the tail-tree runs partition the leaf log.
fn assert_path_index_matches_oracle(pipeline: &StorePipeline, oracle: &mut KTServer, n_leaves: u64) {
    let min = pipeline.config().min_meta_level;
    let rs = pipeline.run_store().expect("run store");
    assert_eq!(rs.count(), pipeline.node_metas().count(min), "run records vs min-level metas");

    fn collect_min<'a>(
        metas: &NodeMetaStore,
        level: u32,
        rec: u64,
        node: &'a FMNNode,
        min: u32,
        out: &mut Vec<(u64, &'a FMNNode)>,
    ) {
        if level == min {
            out.push((rec, node));
            return;
        }
        let meta = metas.get(level, rec).unwrap();
        collect_min(metas, level - 1, meta.left, node.left.as_deref().unwrap(), min, out);
        collect_min(metas, level - 1, meta.right, node.right.as_deref().unwrap(), min, out);
    }
    let _ = oracle.forest.forest_root();
    let oracle_roots = oracle.forest.roots.clone();
    let mut min_nodes = Vec::new();
    for (&(level, rec), root) in pipeline.forest_roots().iter().zip(oracle_roots.iter()) {
        if rec != REC_NONE {
            collect_min(pipeline.node_metas(), level, rec, root, min, &mut min_nodes);
        }
    }

    let mut claimed = vec![false; n_leaves as usize];
    let claim = |claimed: &mut Vec<bool>, runs: &[LeafRun]| {
        for &(start, len) in runs {
            for pos in start..start + len as u64 {
                assert!(!claimed[pos as usize], "leaf {pos} claimed twice");
                claimed[pos as usize] = true;
            }
        }
    };
    for (rec, node) in min_nodes {
        let runs = rs.read(rec).expect("run record");
        assert_runs_cover_node(pipeline, &runs, node, rec);
        claim(&mut claimed, &runs);
    }
    for tail in pipeline.tail_trees() {
        claim(&mut claimed, &tail.runs);
    }
    assert!(claimed.iter().all(|&c| c), "leaf positions claimed by no node");
}

/// Assert every persisted artifact matches the oracle server + op history.
fn assert_store_matches_oracle(
    pipeline: &mut StorePipeline,
    oracle: &mut Oracle,
    history: &[Vec<(String, Vec<u8>)>],
) -> KTClient {
    // Forest digest.
    assert_eq!(
        pipeline.server.forest.forest_root(),
        oracle.forest.forest_root(),
        "pipeline forest diverged from oracle"
    );

    // Every oracle node at or above the band floor is on disk with
    // correct metadata + parent pointer, reachable by descending from the
    // manifest root list; roots below the floor match the inline tail
    // records, whose runs cover their leaf sets.
    let cfg = pipeline.config().clone();
    let min = cfg.min_meta_level;
    let roots = pipeline.forest_roots().to_vec();
    let tails = pipeline.tail_trees().to_vec();
    assert_eq!(roots.len(), oracle.forest.roots.len(), "root count");
    let mut visited = 0u64;
    let mut tail_idx = 0usize;
    for (&(level, rec), oracle_root) in roots.iter().zip(oracle.forest.roots.clone().iter()) {
        assert_eq!(level, (oracle_root.size as u64).trailing_zeros(), "root level");
        if rec == REC_NONE {
            assert!(min > 0 && level < min, "tail root outside the tail band");
            let tail = &tails[tail_idx];
            tail_idx += 1;
            assert_eq!(tail.level, level, "tail level");
            assert_eq!(tail.hash, oracle_root.hash, "tail hash");
            assert_eq!(tail.bloom_root, oracle_root.bloom_root, "tail bloom_root");
            assert_runs_cover_node(pipeline, &tail.runs, oracle_root, REC_NONE);
        } else {
            assert!(level >= min, "stored root below the band floor");
            visited += compare_subtree(
                pipeline.node_metas(),
                pipeline.parent_store(),
                pipeline.leaf_trie_log(),
                level,
                rec,
                REC_NONE,
                oracle_root,
                min,
            );
        }
    }
    assert_eq!(tail_idx, tails.len(), "unmatched tail records");
    // No phantom records: every persisted record was visited exactly once
    // (nodes are never discarded, so all records stay live), and parent
    // files stay record-aligned with the metas.
    let total_records: u64 = pipeline
        .node_metas()
        .levels()
        .collect::<Vec<_>>()
        .iter()
        .map(|&l| pipeline.node_metas().count(l))
        .sum();
    assert_eq!(total_records, visited, "orphan or shared node-meta records");
    for level in pipeline.node_metas().levels().collect::<Vec<_>>() {
        assert_eq!(
            pipeline.parent_store().count(level),
            pipeline.node_metas().count(level),
            "parent records at level {level}"
        );
    }
    let n_leaves: u64 = oracle.forest.roots.iter().map(|r| r.size as u64).sum();
    if min == 0 {
        // L0 record count tracks the leaf log one-to-one.
        assert_eq!(pipeline.node_metas().count(0), n_leaves);
    } else {
        assert_eq!(pipeline.anc_log().expect("anc log").len(), n_leaves);
        assert_path_index_matches_oracle(pipeline, oracle, n_leaves);
    }
    assert_eq!(pipeline.leaf_log().len(), n_leaves, "leaf.log records vs forest leaves");
    if let Some(log) = pipeline.leaf_trie_log() {
        assert_eq!(log.len(), n_leaves, "leaf.trie records vs forest leaves");
        assert_eq!(log.depth(), cfg.trie_top_depth);
    }

    // The entry logs replay the op history exactly — after the
    // production ingest rule (last write per identity wins within a
    // batch, applied via the same dedupe the pipeline uses), under the
    // VRF labels a fresh ledger derives, and in the order the store
    // writes (the leaf in trie order of its labels). All entry space:
    // one record per op, whatever the cap.
    let mut ledger = VrfLedger::new(&cfg);
    let mut pos = 0u64;
    let mut leaf_pos = 0u64;
    for ops in history {
        let entries = as_entries(ops);
        let mut deduped = ledger.commit(&entries);
        deduped.sort_by_cached_key(|c| merkle_bloom::trie::key_hash(&c.label));
        let epoch_first_entry = pos;
        for c in &deduped {
            let (l, v) = pipeline.entry_log().read(pos).expect("entry read");
            assert_eq!(l, c.label, "label at entry {pos}");
            assert_eq!(&v[..], c.value.as_slice(), "value at entry {pos}");
            assert_eq!(
                &pipeline.id_log().read(pos).expect("id read")[..],
                c.id.as_slice(),
                "identity at entry {pos}"
            );
            pos += 1;
        }
        // The epoch's leaf records must tile its entry window in order,
        // in the slices the cap implies — the invariant the serving
        // path's entry → leaf arithmetic rests on.
        let cap = cfg.max_entries_per_leaf;
        let n_leaves_epoch =
            merkle_bloom::store::leaves_for_ops(deduped.len() as u64, cap);
        let mut want_entry = epoch_first_entry;
        for g in 0..n_leaves_epoch {
            let rec = pipeline.leaf_log().read(leaf_pos + g).expect("leaf read");
            assert_eq!(rec.first_entry, want_entry, "leaf {} entry window start", leaf_pos + g);
            let want_n = if cap == 0 {
                deduped.len() as u64
            } else {
                (cap as u64).min(epoch_first_entry + deduped.len() as u64 - want_entry)
            };
            assert_eq!(rec.n_entries as u64, want_n, "leaf {} entry count", leaf_pos + g);
            // Within the leaf, entry order is trie order: strictly
            // ascending key hashes, so offset == trie rank.
            let window = pipeline
                .entry_log()
                .read_window(rec.first_entry, rec.n_entries as usize)
                .expect("leaf window");
            assert!(
                window
                    .windows(2)
                    .all(|w| merkle_bloom::trie::key_hash(&w[0].0)
                        < merkle_bloom::trie::key_hash(&w[1].0)),
                "leaf {} window is not in trie order",
                leaf_pos + g
            );
            want_entry += want_n;
        }
        assert_eq!(want_entry, pos, "epoch's leaves do not tile its entries");
        leaf_pos += n_leaves_epoch;
    }
    assert_eq!(pipeline.entry_log().len(), pos);
    assert_eq!(pipeline.id_log().len(), pos);
    assert_eq!(leaf_pos, n_leaves, "history implies a different leaf count");

    // Stored bundles are byte-identical to the oracle's, and a fresh client
    // verifies the recovered chain end to end.
    assert_eq!(pipeline.epoch_log().len() as usize, history.len());
    assert_eq!(oracle.epoch_bundles.len(), history.len());
    let mut client =
        KTClient::new(cfg.m, cfg.k, cfg.lam, cfg.max_entries_per_leaf, cfg.bucket_leaves);
    for i in 0..history.len() {
        let rec = pipeline.epoch_log().read_record(i as u64).expect("epoch record");
        let stored = pipeline.epoch_log().read_bundle_bytes(&rec).expect("bundle bytes");
        assert_eq!(
            stored,
            serialize_bundle(&oracle.epoch_bundles[i]),
            "bundle bytes for epoch {}",
            rec.epoch
        );
        let bundle = deserialize_bundle(&stored).expect("bundle decodes");
        assert!(
            client.update_from_epoch(&bundle),
            "client rejected recovered bundle for epoch {}",
            rec.epoch
        );
    }
    assert_eq!(client.current_root, Some(oracle.forest.forest_root()));
    client
}

/// Proofs generated purely from the store files (`DiskSource`) must
/// byte-match the native prover on the oracle forest AND pass the
/// anchored client verifiers. The client is the one
/// [`assert_store_matches_oracle`] bootstrapped from the store's OWN epoch
/// log, so after a crash this checks the full chain: recovered files →
/// audited bundle replay → disk proof → anchored verification.
fn assert_disk_proofs_verify(
    pipeline: &StorePipeline,
    oracle: &mut Oracle,
    client: &KTClient,
    history: &[Vec<(String, Vec<u8>)>],
    n_present: usize,
) {
    // Distinct identities in first-appearance order.
    let mut seen = std::collections::HashSet::new();
    let mut ids: Vec<&String> = Vec::new();
    for ops in history {
        for (l, _) in ops {
            if seen.insert(l.as_str()) {
                ids.push(l);
            }
        }
    }
    let step = (ids.len() / n_present).max(1);

    // Native proofs first (the oracle provers need `&mut`).
    let mut present: Vec<(String, [u8; 16], Vec<u8>, u64, Vec<u8>, Vec<u8>)> = Vec::new();
    for id in ids.iter().step_by(step).take(n_present) {
        let (label, value, entry, proof) =
            oracle.latest(id.as_bytes()).expect("present identity proves");
        let since = oracle
            .forest
            .prove_nonmembership_since(&label, entry)
            .expect("native monitoring script");
        present.push(((*id).clone(), label, value, entry, proof.serialize(), since.serialize()));
    }
    let absent = ["A000000000000000", "B000000000000000", "C000000000000000"];
    let mut absent_native: Vec<(&str, u64, Vec<u8>)> = Vec::new();
    for key in absent {
        for since in [0u64, u64::MAX] {
            let p = oracle
                .forest
                .prove_nonmembership_since(key.as_bytes(), since)
                .expect("native absent script");
            absent_native.push((key, since, p.serialize()));
        }
    }

    let src = DiskSource::new(pipeline).expect("disk source");
    for (id, label, value, entry, latest_bytes, since_bytes) in &present {
        // The store locates the entry by identity and agrees with the
        // ledger on the label it committed and where.
        let e = src.latest_entry(id.as_bytes()).expect("lookup").expect("identity present");
        assert_eq!(&e.label, label, "committed label for {id}");
        assert_eq!(&e.value, value, "committed value for {id}");
        assert_eq!(e.epoch(), *entry, "entry epoch for {id}");
        let disk = prover::prove_latest(&src, label, e.at()).expect("disk latest");
        assert_eq!(&disk.serialize(), latest_bytes, "disk latest bytes for {id}");
        assert!(
            client.verify_latest_bytes(label, value, &disk),
            "anchored verify_latest for {id}"
        );
        let mut tampered = value.clone();
        tampered[0] ^= 1;
        assert!(
            !client.verify_latest_bytes(label, &tampered, &disk),
            "tampered value must fail for {id}"
        );

        let disk_since = prover::prove_nonmembership_since(&src, label, *entry)
            .expect("disk monitoring script");
        assert_eq!(&disk_since.serialize(), since_bytes, "disk monitoring bytes for {id}");
        // Monitoring since the entry's own epoch walks the leaves after
        // it; the entry's leaf is a positional cover, so no known entry
        // is needed.
        assert!(
            client.verify_audit_bytes(label, *entry, &disk_since),
            "anchored monitoring for {id}"
        );
    }
    for (key, since, native_bytes) in &absent_native {
        let disk = prover::prove_nonmembership_since(&src, key.as_bytes(), *since)
            .expect("disk absent script");
        assert_eq!(&disk.serialize(), native_bytes, "disk absent bytes for {key}/{since}");
        let audit = Audit {
            label: key.to_string(),
            since_epoch: *since,
            nonmembership_proof: disk,
        };
        assert!(client.verify_audit(&audit), "anchored absence for {key}/{since}");
    }
}

#[test]
fn store_matches_oracle_differentially() {
    for cap in CAPS {
        let dir = test_dir(&format!("differential-c{cap}"));
        let cfg = config().with_max_entries_per_leaf(cap);
        let mut pipeline = StorePipeline::open(&dir, cfg.clone()).expect("open");
        let mut oracle = oracle_for(&cfg);

        let mut n_labels = 0usize;
        let mut history = Vec::new();
        for e in 0..12 {
            for ops in chunk_for_cap(&epoch_ops(e, 40, &mut n_labels), cap) {
                let entries = as_entries(&ops);
                let bundle = pipeline.commit_epoch(&entries, 1000 + e as u64).expect("commit");
                let oracle_bundle = oracle.add_epoch_bytes(&entries);
                assert_eq!(bundle.epoch, oracle_bundle.epoch);
                assert_eq!(bundle.new_root, oracle_bundle.new_root);
                history.push(ops);
            }
        }
        let client = assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
        assert_disk_proofs_verify(&pipeline, &mut oracle, &client, &history, 6);
        // The shapes must actually differ, or all three passes test the
        // same store: 40 deduped-ish ops per logical epoch is one leaf at
        // cap 0 and one commit per op at cap 1.
        let n_leaves = pipeline.leaf_log().len();
        let n_entries = pipeline.entry_log().len();
        match cap {
            0 => assert_eq!(n_leaves, 12, "cap 0 must give one leaf per epoch"),
            1 => assert_eq!(n_leaves, n_entries, "cap 1 must give one leaf per entry"),
            _ => assert!(
                n_leaves > 12 && n_leaves < n_entries,
                "cap {cap}: {n_leaves} leaves over {n_entries} entries is not a real split"
            ),
        }
    }
}

#[test]
fn reopen_replays_to_identical_state() {
    for cap in CAPS {
        let dir = test_dir(&format!("reopen-c{cap}"));
        let cfg = || config().with_max_entries_per_leaf(cap);
        let mut oracle = oracle_for(&cfg());
        let mut n_labels = 0usize;
        let mut history = Vec::new();

        {
            let mut pipeline = StorePipeline::open(&dir, cfg()).expect("open");
            for e in 0..6 {
                for ops in chunk_for_cap(&epoch_ops(e, 30, &mut n_labels), cap) {
                    pipeline.commit_epoch(&as_entries(&ops), e as u64).expect("commit");
                    oracle.add_epoch_bytes(&as_entries(&ops));
                    history.push(ops);
                }
            }
        } // dropped: reopen from disk only

        // Reopen (verify_replay on) and continue committing.
        let mut pipeline = StorePipeline::open(&dir, cfg()).expect("reopen");
        assert_eq!(
            pipeline.server.forest.forest_root(),
            oracle.forest.forest_root(),
            "replayed digest differs (cap {cap})"
        );
        for e in 6..9 {
            for ops in chunk_for_cap(&epoch_ops(e, 30, &mut n_labels), cap) {
                pipeline.commit_epoch(&as_entries(&ops), e as u64).expect("commit");
                oracle.add_epoch_bytes(&as_entries(&ops));
                history.push(ops);
            }
        }
        assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
    }
}

/// A store remembers its cap, and reopening under a different one is
/// refused.
///
/// Nothing else would catch it: the files parse either way, and the cap
/// is what turns an entry position into a leaf position, so a store
/// opened at the wrong cap would resolve lookups to the wrong leaves and
/// build the next epoch's forest with a different shape.
#[test]
fn reopening_under_a_different_cap_is_refused() {
    let dir = test_dir("cap-mismatch");
    {
        let mut pipeline =
            StorePipeline::open(&dir, config().with_max_entries_per_leaf(4)).expect("open");
        let mut n_labels = 0usize;
        for ops in chunk_for_cap(&epoch_ops(0, 20, &mut n_labels), 4) {
            pipeline.commit_epoch(&as_entries(&ops), 0).expect("commit");
        }
    }
    for other in [0u32, 1, 8] {
        assert!(
            StorePipeline::open(&dir, config().with_max_entries_per_leaf(other)).is_err(),
            "a store built at cap 4 must not open at cap {other}"
        );
    }
    assert!(StorePipeline::open(&dir, config().with_max_entries_per_leaf(4)).is_ok());
}

/// A store that keeps leaf trie tops: level 0 stored (tops serve stored
/// level-0 records), a tier policy that covers level 0, the given cap and
/// depth. Small caps against a deeper top are the shapes that put entry
/// and empty terminals above the frontier.
fn trie_top_config(cap: u32, depth: u32) -> StoreConfig {
    common::store_config(M, K, LAM)
        .with_max_entries_per_leaf(cap)
        .with_min_meta_level(0)
        .with_tiers(TierPolicy::full_coverage(0, 4, 3))
        .with_trie_top_depth(depth)
}

/// The differential with persisted trie tops: every top on disk equals the
/// oracle leaf's, disk proofs stay byte-identical, and a replay-verify
/// reopen byte-compares every record.
#[test]
fn store_matches_oracle_with_trie_tops() {
    for (cap, depth) in [(7u32, 3u32), (0, 5), (3, 4)] {
        let dir = test_dir(&format!("differential-top-c{cap}-d{depth}"));
        let cfg = trie_top_config(cap, depth);
        let mut oracle = oracle_for(&cfg);
        let mut n_labels = 0usize;
        let mut history = Vec::new();
        {
            let mut pipeline = StorePipeline::open(&dir, cfg.clone()).expect("open");
            for e in 0..12 {
                for ops in chunk_for_cap(&epoch_ops(e, 40, &mut n_labels), cap) {
                    let entries = as_entries(&ops);
                    let bundle = pipeline.commit_epoch(&entries, 1000 + e as u64).expect("commit");
                    assert_eq!(bundle.new_root, oracle.add_epoch_bytes(&entries).new_root);
                    history.push(ops);
                }
            }
            assert_eq!(
                pipeline.leaf_trie_log().expect("tops").len(),
                pipeline.leaf_log().len(),
                "cap {cap} depth {depth}"
            );
            let client = assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
            assert_disk_proofs_verify(&pipeline, &mut oracle, &client, &history, 6);
        }
        let mut reopened = StorePipeline::open(&dir, cfg).expect("replay-verify with tops");
        let client = assert_store_matches_oracle(&mut reopened, &mut oracle, &history);
        assert_disk_proofs_verify(&reopened, &mut oracle, &client, &history, 6);
    }
}

/// The depth is a committed parameter like the cap: a different one would
/// misread every `leaf.trie` record. The shapes a top cannot serve are
/// refused before any file is touched.
#[test]
fn reopening_under_a_different_trie_top_depth_is_refused() {
    let dir = test_dir("trie-top-mismatch");
    {
        let mut pipeline = StorePipeline::open(&dir, trie_top_config(7, 3)).expect("open");
        let mut n_labels = 0usize;
        for ops in chunk_for_cap(&epoch_ops(0, 20, &mut n_labels), 7) {
            pipeline.commit_epoch(&as_entries(&ops), 0).expect("commit");
        }
    }
    for other in [0u32, 2, 4] {
        assert!(
            StorePipeline::open(&dir, trie_top_config(7, other)).is_err(),
            "a store built at depth 3 must not open at depth {other}"
        );
    }
    assert!(StorePipeline::open(&dir, trie_top_config(7, 3)).is_ok());
    assert!(StorePipeline::open(&test_dir("trie-top-too-deep"), trie_top_config(7, 17)).is_err());
    assert!(StorePipeline::open(&test_dir("trie-top-cap1"), trie_top_config(1, 3)).is_err());
    assert!(StorePipeline::open(
        &test_dir("trie-top-min3"),
        trie_top_config(7, 3)
            .with_min_meta_level(3)
            .with_tiers(TierPolicy::full_coverage(3, 4, 3)),
    )
    .is_err());
}

#[test]
fn torn_trie_top_tail_is_truncated_on_recovery() {
    let dir = test_dir("torn-trie-top");
    let cfg = durable(trie_top_config(7, 3));
    let mut oracle = oracle_for(&cfg);
    let mut n_labels = 0usize;
    let mut history = Vec::new();
    {
        let mut pipeline = StorePipeline::open(&dir, cfg.clone()).expect("open");
        for e in 0..4 {
            for ops in chunk_for_cap(&epoch_ops(e, 25, &mut n_labels), 7) {
                pipeline.commit_epoch(&as_entries(&ops), e as u64).expect("commit");
                oracle.add_epoch_bytes(&as_entries(&ops));
                history.push(ops);
            }
        }
    }
    for name in ["leaf.log", "leaf.trie"] {
        use std::io::Write;
        let mut f = std::fs::File::options()
            .append(true)
            .open(dir.join(name))
            .expect("open for garbage");
        f.write_all(&[0xAB; 37]).expect("garbage tail");
    }
    let mut pipeline = StorePipeline::open(&dir, cfg).expect("recover from torn tails");
    assert_eq!(pipeline.server.forest.forest_root(), oracle.forest.forest_root());
    assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
}

/// The crash matrix, parameterized by store config: three committed
/// epochs, a stop-after "crash" at every commit stage, recovery, and two
/// post-recovery commits, all differentially checked.
///
/// This one keeps `fsync` on, though the crash it simulates is a process
/// death that the page cache would survive anyway: a stage called
/// `EntriesSynced` means nothing if the sync in it is a no-op, so the
/// matrix that walks those stage names is the wrong place to save time.
fn crash_matrix(name: &str, make_config: impl Fn() -> StoreConfig) {
    let make_config = || make_config().with_fsync(true);
    for stage in [
        CommitStage::EntriesAppended,
        CommitStage::EntriesSynced,
        CommitStage::MetaAppended,
        CommitStage::MetaSynced,
        CommitStage::Committed,
    ] {
        let dir = test_dir(&format!("{name}-{stage:?}"));
        let config = &make_config;
        let cap = config().max_entries_per_leaf;
        let mut oracle = oracle_for(&config());
        let mut n_labels = 0usize;
        let mut history = Vec::new();

        // Three committed logical epochs, then a crash mid-commit.
        {
            let mut pipeline = StorePipeline::open(&dir, config()).expect("open");
            for e in 0..3 {
                for ops in chunk_for_cap(&epoch_ops(e, 25, &mut n_labels), cap) {
                    pipeline.commit_epoch(&as_entries(&ops), e as u64).expect("commit");
                    oracle.add_epoch_bytes(&as_entries(&ops));
                    history.push(ops);
                }
            }
            let mut n_labels_crash = n_labels;
            // The crashing commit is the first cap-sized chunk.
            let crash_ops = chunk_for_cap(&epoch_ops(3, 25, &mut n_labels_crash), cap).remove(0);
            pipeline
                .commit_epoch_stop_after(&as_entries(&crash_ops), 3, stage)
                .expect("stop-after");
            // Pipeline dropped here in whatever half-committed state `stage` left.
        }

        // Recovery: Committed keeps the crashing commit; every earlier
        // stage rolls back.
        let mut pipeline = StorePipeline::open(&dir, config()).expect("recover");
        if stage == CommitStage::Committed {
            // Deterministic generator: same (e, counter) reproduces crash_ops.
            let ops = chunk_for_cap(&epoch_ops(3, 25, &mut n_labels), cap).remove(0);
            oracle.add_epoch_bytes(&as_entries(&ops));
            history.push(ops);
        } else {
            // Keep the label counter where the crashing batch left it.
            let _ = epoch_ops(3, 25, &mut n_labels);
        }
        assert_eq!(
            pipeline.server.forest.forest_root(),
            oracle.forest.forest_root(),
            "post-recovery digest (stage {stage:?})"
        );
        assert_eq!(pipeline.epoch_log().len() as usize, history.len());

        // The store must keep working after recovery: commit two more epochs.
        for e in 10..12 {
            for ops in chunk_for_cap(&epoch_ops(e, 25, &mut n_labels), cap) {
                pipeline.commit_epoch(&as_entries(&ops), e as u64).expect("post-recovery commit");
                oracle.add_epoch_bytes(&as_entries(&ops));
                history.push(ops);
            }
        }
        let client = assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
        // Disk proofs from the recovered store, verified against a
        // client audited purely from the recovered epoch log.
        assert_disk_proofs_verify(&pipeline, &mut oracle, &client, &history, 3);
    }
}

#[test]
fn crash_at_every_stage_recovers_and_continues() {
    crash_matrix("crash", config);
}

/// The same matrix with a lifted band floor + tiers: crashes after stage 2
/// leave backfilled parent/anc slots pointing at truncated-away records,
/// which recovery must reset from the manifest's root/tail lists.
#[test]
fn crash_at_every_stage_recovers_min3() {
    crash_matrix("crash-min3", min3_config);
}

/// The same matrix with persisted trie tops: `leaf.trie` is a stage-2
/// file, so every stop before the manifest leaves a tail recovery must
/// cut back to the committed leaf count.
#[test]
fn crash_at_every_stage_recovers_with_trie_tops() {
    crash_matrix("crash-trie-top", || trie_top_config(7, 3));
}

/// The same matrix with the on-disk label index.
///
/// The index flushes only after a manifest is published, so every stage
/// that stops earlier must leave its watermark behind the store and let
/// the reopen's catch-up scan restore exactly the committed state. What
/// that buys is checked here rather than asserted: the disk proofs locate
/// every entry through this index, so a wrong answer fails the
/// differential against the oracle.
#[test]
fn crash_at_every_stage_recovers_disk_index() {
    crash_matrix("crash-disk-index", || {
        config()
            .with_label_index(LabelIndexMode::Disk)
            .with_label_index_flush_entries(8)
    });
}

#[test]
fn torn_tails_are_truncated_on_recovery() {
    let dir = test_dir("torn-tails");
    let mut oracle = oracle_for(&config());
    let mut n_labels = 0usize;
    let mut history = Vec::new();
    {
        let mut pipeline = StorePipeline::open(&dir, durable(config())).expect("open");
        for e in 0..4 {
            let ops = epoch_ops(e, 25, &mut n_labels);
            pipeline.commit_epoch(&as_entries(&ops), e as u64).expect("commit");
            oracle.add_epoch_bytes(&as_entries(&ops));
            history.push(ops);
        }
    }

    // Simulate torn appends: garbage tails (including non-record-multiple
    // lengths) on every append-only file.
    for name in ["entry.log", "entry.id", "leaf.log", "epochs.idx", "bundles.log", "nodes/L0.meta"] {
        use std::io::Write;
        let mut f = std::fs::File::options()
            .append(true)
            .open(dir.join(name))
            .expect("open for garbage");
        f.write_all(&[0xAB; 37]).expect("garbage tail");
    }

    let mut pipeline = StorePipeline::open(&dir, durable(config())).expect("recover from torn tails");
    assert_eq!(
        pipeline.server.forest.forest_root(),
        oracle.forest.forest_root()
    );
    assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
}

#[test]
fn corrupt_newest_manifest_falls_back_one_epoch() {
    let dir = test_dir("manifest-fallback");
    let mut oracle = oracle_for(&config());
    let mut n_labels = 0usize;
    let mut history = Vec::new();
    {
        let mut pipeline = StorePipeline::open(&dir, durable(config())).expect("open");
        for e in 0..4 {
            let ops = epoch_ops(e, 25, &mut n_labels);
            pipeline.commit_epoch(&as_entries(&ops), e as u64).expect("commit");
            if e < 3 {
                oracle.add_epoch_bytes(&as_entries(&ops));
                history.push(ops);
            }
        }
    }

    // Flip a byte in the newest manifest → its crc fails → recovery falls
    // back to the previous manifest (epoch 3 state).
    let newest = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("MANIFEST-"))
        })
        .max()
        .expect("newest manifest");
    let mut bytes = std::fs::read(&newest).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    std::fs::write(&newest, &bytes).unwrap();

    let mut pipeline = StorePipeline::open(&dir, durable(config())).expect("fallback recovery");
    assert_eq!(pipeline.epoch_log().len(), 3, "rolled back to epoch 3");
    assert_eq!(
        pipeline.server.forest.forest_root(),
        oracle.forest.forest_root()
    );
    assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
}

#[test]
fn mismatched_params_rejected_on_open() {
    let dir = test_dir("param-mismatch");
    {
        let mut pipeline = StorePipeline::open(&dir, config()).expect("open");
        let mut n_labels = 0usize;
        let ops = epoch_ops(0, 10, &mut n_labels);
        pipeline.commit_epoch(&as_entries(&ops), 0).expect("commit");
    }
    let mut other = config();
    other.m = M + 1;
    assert!(StorePipeline::open(&dir, other).is_err());
}

#[test]
fn invalid_entries_rejected() {
    let dir = test_dir("invalid-entries");
    let mut pipeline = StorePipeline::open(&dir, config()).expect("open");
    // Wrong label length.
    assert!(pipeline
        .commit_epoch(
            &[(b"short".as_slice(), b"V0000000000000000000000000000000".as_slice())],
            0
        )
        .is_err());
    // Wrong value length.
    assert!(pipeline
        .commit_epoch(&[(b"L000000000000000".as_slice(), b"short".as_slice())], 0)
        .is_err());
    // Empty epoch.
    assert!(pipeline.commit_epoch(&[], 0).is_err());
    // Store unchanged: still empty and usable.
    assert_eq!(pipeline.epoch_log().len(), 0);
}

/// Scale differential: 2^16 leaves (default) through the
/// pipeline vs the oracle, plus a full replay-verify reopen. Run explicitly
/// with `cargo test --release --test test_store -- --ignored`; scale with
/// STORE_DIFF_EPOCHS / STORE_DIFF_OPS (e.g. 1024 × 1024 = 2^20 leaves).
#[test]
#[ignore]
fn store_matches_oracle_at_scale() {
    let env_num = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let n_epochs = env_num("STORE_DIFF_EPOCHS", 64);
    let n_ops = env_num("STORE_DIFF_OPS", 1024);
    // STORE_DIFF_MIN lifts the band floor at scale.
    let min = env_num("STORE_DIFF_MIN", 0) as u32;

    let dir = test_dir("differential-scale");
    let cfg = common::store_config(20, K, LAM).with_min_meta_level(min);
    let mut pipeline = StorePipeline::open(&dir, cfg).expect("open");
    let mut oracle = oracle_for(&common::store_config(20, K, LAM));

    let mut n_labels = 0usize;
    let mut history = Vec::new();
    for e in 0..n_epochs {
        let ops = epoch_ops(e, n_ops, &mut n_labels);
        let entries = as_entries(&ops);
        pipeline.commit_epoch(&entries, e as u64).expect("commit");
        oracle.add_epoch_bytes(&entries);
        history.push(ops);
    }
    drop(pipeline);
    let cfg = common::store_config(20, K, LAM).with_min_meta_level(min);
    let mut pipeline = StorePipeline::open(&dir, cfg).expect("reopen replays at scale");
    let client = assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
    // Disk proofs at scale. Metas-only stores recompute stored-node
    // filters from leaf keys per proof, so the sample stays modest.
    let n_proofs = env_num("STORE_DIFF_PROOFS", 12);
    assert_disk_proofs_verify(&pipeline, &mut oracle, &client, &history, n_proofs);
}

/// Larger differential at paper-small parameters (m=20). Slower; still
/// well within release-mode CI budget.
#[test]
fn store_matches_oracle_m20() {
    let dir = test_dir("differential-m20");
    let cfg = common::store_config(20, K, LAM);
    let mut pipeline = StorePipeline::open(&dir, cfg).expect("open");
    let mut oracle = oracle_for(&common::store_config(20, K, LAM));

    let mut n_labels = 0usize;
    let mut history = Vec::new();
    for e in 0..5 {
        let ops = epoch_ops(e, 300, &mut n_labels);
        let entries = as_entries(&ops);
        pipeline.commit_epoch(&entries, e as u64).expect("commit");
        oracle.add_epoch_bytes(&entries);
        history.push(ops);
    }
    // Reopen forces a full replay-verify pass at m=20 too.
    drop(pipeline);
    let cfg = common::store_config(20, K, LAM);
    let mut pipeline = StorePipeline::open(&dir, cfg).expect("reopen");

    // Spot-check node metas + full leaf/bundle comparison.
    let mut client_side_oracle = oracle;
    assert_store_matches_oracle(&mut pipeline, &mut client_side_oracle, &history);
}

// ---------------------------------------------------------------------------
// Filter tier store
// ---------------------------------------------------------------------------

/// Entries per leaf for the tier fixtures.
///
/// Pinned rather than defaulted: these fixtures need a forest several
/// levels deep, so that nodes exist at every tier the policy covers. At
/// the default cap an epoch is one leaf and ten epochs would build a
/// ten-leaf forest with nothing above level 3 to store a filter for.
const TIER_CAP: u32 = 3;

fn tier_config() -> StoreConfig {
    // Full coverage from level 1 so every internal node carries artifacts;
    // dense band from level 4 exercises all three tiers at test scale.
    // The dense floor is 4 because that is this file's bucket height
    // (`common::BL` = 16) and a tier only exists where nodes carry
    // filters — above bucket height there is nothing to store. Level 4 is
    // also the boundary itself: in a 128-leaf tree every node up to level
    // 4 is filtered and everything above it is bare, so the differential
    // covers both node forms in one forest.
    common::store_config(M, K, LAM)
        .with_max_entries_per_leaf(TIER_CAP)
        .with_tiers(TierPolicy::full_coverage(1, 4, 3))
}

/// A lifted band floor (metas/filters only at levels ≥ 3) with the
/// tail below it represented by manifest tail trees + run lists.
fn min3_config() -> StoreConfig {
    common::store_config(M, K, LAM)
        .with_max_entries_per_leaf(TIER_CAP)
        .with_min_meta_level(3)
        .with_tiers(TierPolicy::full_coverage(3, 4, 3))
}

/// Walk every persisted node and assert its filter artifacts are exactly
/// what the oracle node's filter dictates — including that windowed proofs
/// generated purely from the STORED artifacts are byte-identical to the
/// dense prover's and pass verification.
fn assert_filters_match_oracle(pipeline: &StorePipeline, oracle: &mut KTServer) {
    use merkle_bloom::bloom::{
        saturated_bloom_root, windowed_bit_set_multi_proof, windowed_zero_chunk_proof,
        window_bit_range, ProofWindow,
    };
    use merkle_bloom::ef::{
        ef_build_samples, elias_fano_encode, elias_fano_range_extract_seeded,
    };

    let fs = pipeline.filter_store().expect("tier policy configured");
    let policy = fs.policy().clone();
    let cfg = pipeline.config().clone();
    let canonical = saturated_bloom_root(cfg.m, cfg.lam);

    // Collect (level, rec, node) trios by re-walking the roots; descent
    // stops at the band floor (REC_NONE child pointers) and tail roots
    // have no stored artifacts at all.
    fn walk<'a>(
        metas: &NodeMetaStore,
        level: u32,
        rec: u64,
        node: &'a FMNNode,
        out: &mut Vec<(u32, u64, &'a FMNNode)>,
    ) {
        out.push((level, rec, node));
        let meta = metas.get(level, rec).unwrap();
        if meta.left == REC_NONE {
            return;
        }
        if let (Some(l), Some(r)) = (node.left.as_deref(), node.right.as_deref()) {
            walk(metas, level - 1, meta.left, l, out);
            walk(metas, level - 1, meta.right, r, out);
        }
    }
    let roots = pipeline.forest_roots().to_vec();
    let _ = oracle.forest.forest_root();
    let oracle_roots = oracle.forest.roots.clone();
    let mut nodes = Vec::new();
    for (&(level, rec), root) in roots.iter().zip(oracle_roots.iter()) {
        if rec == REC_NONE {
            continue;
        }
        walk(pipeline.node_metas(), level, rec, root, &mut nodes);
    }

    let mut proofs_checked = 0usize;
    let b = cfg.bucket_leaves.trailing_zeros();
    for (level, rec, node) in nodes {
        // A node's form follows its height and nothing else: at or below
        // bucket height it carries a filter, above it there is none. Every
        // walked node is checked, not just the ones a tier covers.
        assert_eq!(
            node.bloom_root.is_none(),
            level > b,
            "node at level {level} rec {rec} has the wrong form for bucket height {b}"
        );
        if !(policy.has_anchor(level) || policy.cc_skip(level).is_some() || policy.is_dense(level))
        {
            continue;
        }
        if level > b {
            // The dense band has no ceiling, so the policy names levels
            // above bucket height too — but there is no filter there to
            // derive an artifact from, and the writer must have stored
            // none. Checking the absence is the point; asking such a node
            // for its filter is what `get_bloom`'s assertion catches.
            assert!(
                fs.read_anchor_with_samples(level, rec)
                    .map_or(true, |(blob, s)| blob.is_empty() && s.is_empty()),
                "level {level} rec {rec} is above bucket height but has an anchor"
            );
            assert!(
                fs.read_cc(level, rec).map_or(true, |cc| cc.is_empty()),
                "level {level} rec {rec} is above bucket height but has a chunk cache"
            );
            assert!(
                fs.read_dense(level, rec).map_or(true, |(bits, c)| bits.is_empty() && c.is_empty()),
                "level {level} rec {rec} is above bucket height but has a dense entry"
            );
            continue;
        }
        let saturated = node.bloom_root == Some(canonical);
        let bloom = node.get_bloom(cfg.m, cfg.k, cfg.lam);
        let indices = bloom.to_sparse();

        if policy.has_anchor(level) {
            let (blob, samples) = fs.read_anchor_with_samples(level, rec).expect("anchor");
            if saturated {
                assert!(blob.is_empty(), "saturated node must store empty anchor");
            } else {
                assert_eq!(blob, elias_fano_encode(&indices, merkle_bloom::ef::ef_universe(cfg.m)));
                assert_eq!(samples, ef_build_samples(&indices, ANCHOR_SAMPLE_EVERY));
            }
        }
        if let Some(skip) = policy.cc_skip(level) {
            let cc = fs.read_cc(level, rec).expect("cc");
            if !saturated {
                assert_eq!(cc, bloom.compute_chunk_tree_cache(skip));

                // End-to-end disk path: windowed proofs from STORED artifacts.
                if policy.has_anchor(level) && proofs_checked < 40 {
                    let (blob, samples) =
                        fs.read_anchor_with_samples(level, rec).expect("anchor");
                    for p in 0..6usize {
                        let key = format!("fs-probe-{p}");
                        let positions =
                            merkle_bloom::bloom::bloom_hashes(key.as_bytes(), cfg.m, cfg.k);
                        let extract = |bp: usize| {
                            let (lo, hi) = window_bit_range(bp, cfg.m, cfg.lam, skip);
                            let w = elias_fano_range_extract_seeded(
                                &blob,
                                &samples,
                                ANCHOR_SAMPLE_EVERY,
                                lo,
                                hi,
                            )
                            .expect("extract");
                            (lo as usize / cfg.lam as usize, w)
                        };
                        match positions.iter().find(|&&bp| !indices.binary_search(&(bp as u32)).is_ok()) {
                            Some(&zb) => {
                                let dense = bloom
                                    .check_and_prove_zero_deep_cached(key.as_bytes(), &cc, skip)
                                    .expect("zero bit");
                                let (chunk_lo, w) = extract(zb);
                                let win = ProofWindow { chunk_lo, indices: &w };
                                let windowed = windowed_zero_chunk_proof(
                                    zb, &win, &cc, cfg.m, cfg.lam, skip,
                                );
                                assert_eq!(dense.serialize(), windowed.serialize());
                            }
                            None => {
                                let dense = bloom
                                    .prove_bit_set_multi_deep_cached(key.as_bytes(), &cc, skip)
                                    .expect("bits set");
                                let mut wins: Vec<(usize, Vec<u32>)> = Vec::new();
                                for &bp in &positions {
                                    let (chunk_lo, w) = extract(bp);
                                    if !wins.iter().any(|(c, _)| *c == chunk_lo) {
                                        wins.push((chunk_lo, w));
                                    }
                                }
                                let win_refs: Vec<ProofWindow> = wins
                                    .iter()
                                    .map(|(c, w)| ProofWindow { chunk_lo: *c, indices: w })
                                    .collect();
                                let windowed = windowed_bit_set_multi_proof(
                                    key.as_bytes(),
                                    &win_refs,
                                    &cc,
                                    cfg.m,
                                    cfg.k,
                                    cfg.lam,
                                    skip,
                                )
                                .expect("windowed multi");
                                assert_eq!(dense.serialize(), windowed.serialize());
                            }
                        }
                        proofs_checked += 1;
                    }
                }
            }
        }
        if policy.is_dense(level) {
            let (bits, cache) = fs.read_dense(level, rec).expect("dense");
            if !saturated {
                assert_eq!(bits, bloom.bits);
                assert_eq!(
                    cache,
                    bloom.compute_chunk_tree_cache(policy.dense_skip)
                );
            }
        }
    }
    assert!(proofs_checked > 0, "no windowed proofs exercised — coverage gap");
}

#[test]
fn filter_store_matches_oracle() {
    let dir = test_dir("filters-differential");
    let mut pipeline = StorePipeline::open(&dir, tier_config()).expect("open");
    let mut oracle = oracle_for(&tier_config());

    let mut n_labels = 0usize;
    let mut history = Vec::new();
    for e in 0..10 {
        for ops in chunk_for_cap(&epoch_ops(e, 48, &mut n_labels), TIER_CAP) {
            let entries = as_entries(&ops);
            pipeline.commit_epoch(&entries, e as u64).expect("commit");
            oracle.add_epoch_bytes(&entries);
            history.push(ops);
        }
    }
    assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
    assert_filters_match_oracle(&pipeline, &mut oracle);

    // Reopen: replay byte-verifies every filter artifact (verify_replay).
    drop(pipeline);
    let mut pipeline = StorePipeline::open(&dir, tier_config()).expect("reopen verifies filters");
    assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
    assert_filters_match_oracle(&pipeline, &mut oracle);
}

/// A `graded:` policy — sparse anchors with gap levels served by
/// descendant-anchor unions, and a cc band whose skip CHANGES partway up
/// (the design point's shape, which `bands`/`full` cannot express). The
/// reopen replays with verify_replay on, so every artifact the graded
/// writer produced is byte-verified against recomputation.
#[test]
fn graded_tier_store_matches_oracle() {
    // Anchors at 1 and 3 leave level 2 a gap level; the cc band runs 1..4
    // with its skip changing at level 3 (5 → 3); the dense band starts at
    // 4. Every floor is at or below bucket height 4 (`common::BL` = 16),
    // which is the highest a tier can sit — above it no node has a filter
    // to store. The graded shape is what is under test here, and all
    // three of its features survive the squeeze.
    let policy = TierPolicy::parse_spec("graded:1,3/1:5,3:3/4:3")
        .expect("parse")
        .expect("some");
    let config =
        move || common::store_config(M, K, LAM).with_max_entries_per_leaf(TIER_CAP).with_tiers(policy.clone());
    let dir = test_dir("filters-graded");
    let mut pipeline = StorePipeline::open(&dir, config()).expect("open");
    let mut oracle = oracle_for(&config());

    let mut n_labels = 0usize;
    let mut history = Vec::new();
    for e in 0..10 {
        for ops in chunk_for_cap(&epoch_ops(e, 48, &mut n_labels), TIER_CAP) {
            let entries = as_entries(&ops);
            pipeline.commit_epoch(&entries, e as u64).expect("commit");
            oracle.add_epoch_bytes(&entries);
            history.push(ops);
        }
    }
    assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
    assert_filters_match_oracle(&pipeline, &mut oracle);

    drop(pipeline);
    let mut pipeline = StorePipeline::open(&dir, config()).expect("reopen verifies filters");
    assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
    assert_filters_match_oracle(&pipeline, &mut oracle);
}

#[test]
fn filter_store_crash_recovery() {
    let dir = test_dir("filters-crash");
    let mut n_labels = 0usize;
    // The first logical epoch commits whole (in cap-sized chunks, so the
    // store has internal nodes with artifacts); the crash lands on the
    // first chunk of the second.
    let ops1 = chunk_for_cap(&epoch_ops(0, 40, &mut n_labels), TIER_CAP);
    let ops2 = chunk_for_cap(&epoch_ops(1, 40, &mut n_labels), TIER_CAP);

    let mut oracle = oracle_for(&tier_config());
    let mut history: Vec<Vec<(String, Vec<u8>)>> = Vec::new();
    for ops in &ops1 {
        oracle.add_epoch_bytes(&as_entries(ops));
        history.push(ops.clone());
    }

    {
        let mut pipeline = StorePipeline::open(&dir, durable(tier_config())).expect("open");
        for ops in &ops1 {
            pipeline.commit_epoch(&as_entries(ops), 0).expect("commit 1");
        }
        // Crash after stage 2 (filters written + synced, manifest absent):
        // the crashing commit's artifacts must be truncated away on reopen.
        let stopped = pipeline
            .commit_epoch_stop_after(&as_entries(&ops2[0]), 1, CommitStage::MetaSynced)
            .expect("stage 2");
        assert!(stopped.is_some());
    }

    let mut pipeline = StorePipeline::open(&dir, durable(tier_config())).expect("recover");
    assert_filters_match_oracle(&pipeline, &mut oracle);

    // Recommit the second epoch and land where a crash-free run would have.
    for ops in &ops2 {
        pipeline.commit_epoch(&as_entries(ops), 1).expect("recommit");
        oracle.add_epoch_bytes(&as_entries(ops));
        history.push(ops.clone());
    }
    assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
    assert_filters_match_oracle(&pipeline, &mut oracle);
}

#[test]
fn filter_store_torn_tails_truncated() {
    let dir = test_dir("filters-torn");
    let mut n_labels = 0usize;
    let chunks = chunk_for_cap(&epoch_ops(0, 40, &mut n_labels), TIER_CAP);
    let mut oracle = oracle_for(&tier_config());
    {
        let mut pipeline = StorePipeline::open(&dir, durable(tier_config())).expect("open");
        for ops in &chunks {
            pipeline.commit_epoch(&as_entries(ops), 0).expect("commit");
            oracle.add_epoch_bytes(&as_entries(ops));
        }
    }
    // Append garbage to one file of each kind.
    for f in [
        "filters/ef/L1.dat",
        "filters/ef/L1.idx",
        "filters/ef/L1.skp",
        "filters/cc/L2.dat",
    ] {
        let p = dir.join(f);
        if p.exists() {
            use std::io::Write as _;
            let mut fh = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
            fh.write_all(&[0xAB; 37]).unwrap();
        }
    }
    let pipeline = StorePipeline::open(&dir, durable(tier_config())).expect("torn tails truncated");
    assert_filters_match_oracle(&pipeline, &mut oracle);
}

// ---------------------------------------------------------------------------
// Path index + min_meta_level
// ---------------------------------------------------------------------------

#[test]
fn path_index_matches_oracle_min3() {
    let dir = test_dir("path-index-min3");
    let mut pipeline = StorePipeline::open(&dir, min3_config()).expect("open");
    let mut oracle = oracle_for(&min3_config());

    // Epoch sizes straddling 2^3 exercise tail-tree growth, carry merges
    // into the band, and multi-run min-level nodes.
    let sizes = [3usize, 40, 5, 48, 1, 40, 7, 30, 2, 40, 11, 25];
    let cap = min3_config().max_entries_per_leaf;
    let mut n_labels = 0usize;
    let mut history = Vec::new();
    for (e, &n_ops) in sizes.iter().enumerate() {
        for ops in chunk_for_cap(&epoch_ops(e, n_ops, &mut n_labels), cap) {
            let entries = as_entries(&ops);
            pipeline.commit_epoch(&entries, e as u64).expect("commit");
            oracle.add_epoch_bytes(&entries);
            history.push(ops);
        }
    }
    assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
    assert_filters_match_oracle(&pipeline, &mut oracle);

    // Reopen: replay re-derives and verifies every meta, parent backfill,
    // anc backfill, run list, and tail record.
    drop(pipeline);
    let mut pipeline = StorePipeline::open(&dir, min3_config()).expect("reopen verifies");
    let client = assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
    assert_filters_match_oracle(&pipeline, &mut oracle);
    assert_disk_proofs_verify(&pipeline, &mut oracle, &client, &history, 6);
}

#[test]
fn torn_tails_truncated_min3() {
    let dir = test_dir("torn-min3");
    let mut oracle = oracle_for(&min3_config());
    let mut n_labels = 0usize;
    let mut history = Vec::new();
    {
        let mut pipeline = StorePipeline::open(&dir, durable(min3_config())).expect("open");
        let cap = min3_config().max_entries_per_leaf;
        for e in 0..5 {
            for ops in chunk_for_cap(&epoch_ops(e, 27, &mut n_labels), cap) {
                pipeline.commit_epoch(&as_entries(&ops), e as u64).expect("commit");
                oracle.add_epoch_bytes(&as_entries(&ops));
                history.push(ops);
            }
        }
    }
    // Garbage tails on the path-index files (non-record-multiple lengths).
    for f in ["leaf.anc", "parents/L3.dat", "parents/L4.dat", "runs/L3.dat", "runs/L3.idx"] {
        let p = dir.join(f);
        if p.exists() {
            use std::io::Write as _;
            let mut fh = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
            fh.write_all(&[0xAB; 37]).unwrap();
        }
    }
    let mut pipeline =
        StorePipeline::open(&dir, durable(min3_config())).expect("torn tails truncated");
    assert_store_matches_oracle(&mut pipeline, &mut oracle, &history);
}

/// Labels are raw bytes end to end: ingest, persist, and replay a store
/// whose labels are not valid UTF-8 (the design point is hashed phone
/// identifiers — arbitrary 16-byte strings).
#[test]
fn non_utf8_labels_round_trip() {
    let dir = test_dir("non-utf8");
    let mut oracle = oracle_for(&min3_config());
    let make_ops = |e: usize, n: usize| -> Vec<(Vec<u8>, Vec<u8>)> {
        (0..n)
            .map(|i| {
                let mut label = [0xFFu8; 16];
                label[1] = 0xFE;
                label[2..10]
                    .copy_from_slice(&blake3::hash(&[e as u8, i as u8]).as_bytes()[..8]);
                (label.to_vec(), vec![0xA5u8; 32])
            })
            .collect()
    };
    {
        let mut pipeline = StorePipeline::open(&dir, min3_config()).expect("open");
        let cap = min3_config().max_entries_per_leaf;
        for e in 0..4 {
            for ops in chunk_for_cap(&make_ops(e, 9 + e * 7), cap) {
                let entries: Vec<(&[u8], &[u8])> =
                    ops.iter().map(|(l, v)| (l.as_slice(), v.as_slice())).collect();
                pipeline.commit_epoch(&entries, e as u64).expect("commit");
                oracle.add_epoch_bytes(&entries);
            }
        }
        assert_eq!(pipeline.server.forest.forest_root(), oracle.forest.forest_root());
    }
    // Reopen replays the raw byte labels from leaf.log.
    let mut pipeline = StorePipeline::open(&dir, min3_config()).expect("reopen replays bytes");
    assert_eq!(pipeline.server.forest.forest_root(), oracle.forest.forest_root());
}

#[test]
fn tiers_below_min_meta_level_rejected() {
    let dir = test_dir("tiers-below-min");
    let cfg = common::store_config(M, K, LAM)
        .with_min_meta_level(3)
        .with_tiers(TierPolicy::full_coverage(1, 4, 3));
    assert!(StorePipeline::open(&dir, cfg).is_err());
}

/// A crc-valid manifest from a different format version is not a torn
/// write: open must abort, not delete it and silently reset the store.
#[test]
fn unsupported_manifest_version_aborts_open() {
    let dir = test_dir("manifest-version");
    {
        let mut pipeline = StorePipeline::open(&dir, config()).expect("open");
        let mut n_labels = 0usize;
        let ops = epoch_ops(0, 10, &mut n_labels);
        pipeline.commit_epoch(&as_entries(&ops), 0).expect("commit");
    }
    let newest = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("MANIFEST-"))
        })
        .max()
        .expect("manifest");
    let bytes = std::fs::read(&newest).unwrap();
    let (body, _) = bytes.split_at(bytes.len() - 4);
    let mut body = body.to_vec();
    body[4..8].copy_from_slice(&99u32.to_le_bytes());
    let crc = crc32fast::hash(&body);
    body.extend_from_slice(&crc.to_le_bytes());
    std::fs::write(&newest, &body).unwrap();

    assert!(StorePipeline::open(&dir, config()).is_err());
    assert!(newest.exists(), "unsupported manifest must not be deleted");
}

/// A filter with too few chunks serves proofs the verifier rejects
/// (m=10/lam=256 -> 4 chunks). Opening such a
/// store must fail loudly rather than silently produce bad proofs.
#[test]
fn rejects_degenerate_chunk_count() {
    let dir = test_dir("degenerate-chunks");
    let cfg = common::store_config(10, 2, 256); // 4 chunks
    let err = match StorePipeline::open(&dir, cfg) {
        Err(e) => e,
        Ok(_) => panic!("a 4-chunk filter must be refused"),
    };
    assert!(err.to_string().contains("filter chunks"), "unexpected error: {err}");
    // One chunk level up and it opens.
    assert!(StorePipeline::open(&dir, common::store_config(11, 2, 256)).is_ok(), "8 chunks is fine");
}

/// Bucket size for the tail-cover pair below, the one place in this file that
/// does not use `common::BL`.
///
/// Its shape is stated in leaves — a level-10 node with 8-leaf tails under a
/// `min_meta_level` of 10 — and that is the shape that reproduced the bug, so
/// the shape is what stays fixed. The bucket has to reach level 10 for the
/// meta band to hold anything at all; 2^10 is exactly that minimum.
///
/// The policy's tiers run to level 12, above this bucket height, and that is
/// fine rather than refused: a tier above bucket height stores nothing,
/// because no node up there carries a filter to build an artifact from
/// (`TierPolicy::max_filter_level`). So this cell also happens to cover the
/// gate. The 1096-leaf forest sits inside one bucket and carries no bare
/// node, which costs nothing here: the subject is the tail band far below the
/// boundary, and the boundary itself is covered by every other differential
/// in this file.
const TAIL_COVER_BL: u64 = 1024;

/// Detaching must not disturb the cover hashes of tail trees that outlive the
/// commit which created them.
///
/// The sibling test above uses `min_meta_level(3)` and small uniform epochs, so
/// no tail root ever survives from one commit to the next: it never exercised a
/// tail that was already detached when the next manifest recorded it. That gap
/// hid a real bug. `inner_hash` derives a node's cover hash from its children
/// and returned zeros when they were absent — unable to tell a leaf from an
/// interior node whose subtree had been detached — so a carried-over tail was
/// re-recorded with a zero cover hash. The store then failed to reopen
/// ("replayed tail trees do not match manifest tail records"), and had it
/// opened it would have served covers no verifier accepts.
///
/// A high `min_meta_level` plus one large epoch followed by small ones is what
/// reproduces it: the big epoch builds subtrees that persist, the small ones
/// leave sub-`2^min` roots that stay put across commits and get detached.
#[test]
fn detaching_preserves_carried_over_tail_cover_hashes() {
    let epochs: Vec<Vec<(String, Vec<u8>)>> = {
        let mut n_labels = 0;
        // One bulk epoch, then a tail of small ones — committed two
        // entries at a time.
        let mut v = vec![epoch_ops(0, 2048, &mut n_labels)];
        for e in 1..10 {
            v.push(epoch_ops(e, 16, &mut n_labels));
        }
        chunk_history(v, 2)
    };

    let build = |name: &str, detach: bool| -> PathBuf {
        let dir = test_dir(name);
        // Cap 2, so the 2048-entry bulk epoch is exactly 1024 leaves —
        // one whole level-10 node — and the small epochs that follow are
        // 8-leaf tails below the floor. That is the shape that reproduced
        // the carried-over-tail bug, and it is stated in leaves.
        let cfg = common::store_config(M, K, LAM)
            .with_max_entries_per_leaf(2)
            .with_min_meta_level(10)
            .with_tiers(TierPolicy::full_coverage(10, 12, 5))
            .with_bucket_leaves(TAIL_COVER_BL)
            .with_detach_after_commit(detach);
        let mut pipeline = StorePipeline::open(&dir, cfg).expect("open");
        for (e, ops) in epochs.iter().enumerate() {
            pipeline.commit_epoch(&as_entries(ops), e as u64).expect("commit");
        }
        dir
    };

    let plain = build("tailcover-off", false);
    let detached = build("tailcover-on", true);

    // Same bytes, manifests included — the manifest is where the cover hash of
    // an unpersisted tail root lives, so this is the assertion that bites.
    let read_all = |dir: &PathBuf| -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::new();
        let mut stack = vec![dir.clone()];
        while let Some(d) = stack.pop() {
            for entry in std::fs::read_dir(&d).expect("read dir") {
                let p = entry.expect("entry").path();
                if p.is_dir() {
                    stack.push(p);
                } else {
                    let rel = p.strip_prefix(dir).expect("prefix").to_string_lossy().into_owned();
                    out.push((rel, std::fs::read(&p).expect("read")));
                }
            }
        }
        out.sort();
        out
    };
    let (a, b) = (read_all(&plain), read_all(&detached));
    assert_eq!(
        a.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
        b.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
        "different file sets"
    );
    for ((name, x), (_, y)) in a.iter().zip(b.iter()) {
        assert_eq!(x, y, "{name} differs between detached and plain builds");
    }

    // And it must reopen: replay rebuilds every tail from the leaf log and
    // compares against the manifest, which is what caught this originally.
    let cfg = common::store_config(M, K, LAM)
        .with_max_entries_per_leaf(2)
        .with_min_meta_level(10)
        .with_tiers(TierPolicy::full_coverage(10, 12, 5))
        .with_bucket_leaves(TAIL_COVER_BL);
    let reopened = StorePipeline::open(&detached, cfg).expect("reopen detached store");
    let src = DiskSource::new(&reopened).expect("source");
    // Proofs still verify off the reopened store, including for a label from
    // the small epochs that live in the tail region.
    let label = epochs[9][0].0.clone();
    let e = src
        .latest_entry(label.as_bytes())
        .expect("entry lookup")
        .expect("label present");
    prover::prove_latest(&src, &e.label, e.at()).expect("disk proof for tail label");
}

/// `detach_after_commit` drops each root's subtree from the RAM engine
/// once the manifest is published, so ingest memory is O(log n) — the only
/// way a 2^31 build fits. It must not change one persisted byte: the same
/// epochs must yield the same forest digest, the same manifest, the same
/// node records, and the same proofs.
#[test]
fn detaching_after_commit_builds_an_identical_store() {
    let epochs: Vec<Vec<(String, Vec<u8>)>> = {
        let mut n_labels = 0;
        chunk_history((0..12).map(|e| epoch_ops(e, 24, &mut n_labels)).collect(), TIER_CAP)
    };

    let build = |name: &str, detach: bool| -> (PathBuf, [u8; 32]) {
        let dir = test_dir(name);
        let cfg = common::store_config(M, K, LAM)
            .with_max_entries_per_leaf(TIER_CAP)
            .with_min_meta_level(3)
            .with_tiers(TierPolicy::full_coverage(3, 4, 5))
            .with_detach_after_commit(detach);
        let mut pipeline = StorePipeline::open(&dir, cfg).expect("open");
        for (e, ops) in epochs.iter().enumerate() {
            pipeline.commit_epoch(&as_entries(ops), e as u64).expect("commit");
        }
        let digest = pipeline.server.forest.forest_root();
        (dir, digest)
    };

    let (plain_dir, plain_digest) = build("detach-off", false);
    let (detached_dir, detached_digest) = build("detach-on", true);
    assert_eq!(plain_digest, detached_digest, "detaching changed the forest digest");

    // Every persisted file must match byte for byte, manifests included.
    let files = |dir: &PathBuf| -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::new();
        let mut stack = vec![dir.clone()];
        while let Some(d) = stack.pop() {
            for entry in std::fs::read_dir(&d).expect("read dir") {
                let p = entry.expect("entry").path();
                if p.is_dir() {
                    stack.push(p);
                } else {
                    let rel = p.strip_prefix(dir).expect("prefix").to_string_lossy().into_owned();
                    out.push((rel, std::fs::read(&p).expect("read file")));
                }
            }
        }
        out.sort();
        out
    };
    let (a, b) = (files(&plain_dir), files(&detached_dir));
    assert_eq!(
        a.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
        b.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
        "different file sets"
    );
    for ((name, x), (_, y)) in a.iter().zip(b.iter()) {
        assert_eq!(x, y, "{name} differs between detached and plain builds");
    }

    // And the detached store still serves proofs that verify, from disk.
    let cfg = common::store_config(M, K, LAM)
        .with_max_entries_per_leaf(TIER_CAP)
        .with_min_meta_level(3)
        .with_tiers(TierPolicy::full_coverage(3, 4, 5));
    let mut reopened = StorePipeline::open(&detached_dir, cfg).expect("reopen");
    let digest = reopened.server.forest.forest_root();
    assert_eq!(digest, plain_digest, "reopened detached store has a different digest");
    let src = DiskSource::new(&reopened).expect("source");
    let label = epochs[0][0].0.clone();
    let e = src
        .latest_entry(label.as_bytes())
        .expect("entry lookup")
        .expect("label present");
    prover::prove_latest(&src, &e.label, e.at()).expect("disk proof");
}

/// Every persisted file, recursively, as (relative path, bytes) sorted by
/// path — for asserting two store directories are byte-identical.
fn store_files(dir: &PathBuf) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.clone()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).expect("read dir") {
            let p = entry.expect("entry").path();
            if p.is_dir() {
                stack.push(p);
            } else {
                let rel = p.strip_prefix(dir).expect("prefix").to_string_lossy().into_owned();
                out.push((rel, std::fs::read(&p).expect("read file")));
            }
        }
    }
    out.sort();
    out
}

/// Building an epoch's forest on many threads must not change one persisted
/// byte.
///
/// The forest shape comes from N's binary decomposition and segment
/// boundaries are power-of-2 aligned, so thread count cannot reach the node
/// hashes — but that is an argument, and this is the check. Uneven epochs
/// (including a 1-op epoch and non-power-of-2 sizes) exercise the carry
/// cascade across segment roots; `min_meta_level=3` with tiers means every
/// filter artifact is rebuilt and compared too.
///
/// Run at each cap, because thread count now reaches one more thing: the
/// persist walk hands every new leaf its `entry.log` window from a cursor
/// it advances leaf by leaf, and the leaves it walks were built by those
/// workers. A builder that returned slices out of order would still
/// produce the right forest — the MMR shape does not depend on it — but
/// would pair leaves with the wrong entry windows, which only a
/// multi-entry cap can show.
#[test]
fn parallel_ingest_builds_byte_identical_store() {
    let epochs: Vec<Vec<(String, Vec<u8>)>> = {
        let mut n_labels = 0;
        // Sizes chosen to be uneven: a single-op epoch, primes, and sizes
        // that straddle a power of two.
        [24usize, 1, 31, 16, 7, 33, 9]
            .iter()
            .enumerate()
            .map(|(e, &n)| epoch_ops(e, n, &mut n_labels))
            .collect()
    };

    // Trie tops need level 0 stored, so that cell runs at the band floor
    // with a policy that covers level 0; the others keep the lifted band.
    let cfg_for = |cap: u32, depth: u32, detach: bool, threads: usize| -> StoreConfig {
        let (min, tiers) = if depth > 0 {
            (0, TierPolicy::full_coverage(0, 4, 5))
        } else {
            (3, TierPolicy::full_coverage(3, 4, 5))
        };
        common::store_config(M, K, LAM)
            .with_max_entries_per_leaf(cap)
            .with_min_meta_level(min)
            .with_tiers(tiers)
            .with_trie_top_depth(depth)
            .with_detach_after_commit(detach)
            .with_ingest_threads(threads)
    };
    let build =
        |name: &str, threads: usize, detach: bool, cap: u32, depth: u32| -> (PathBuf, [u8; 32]) {
            let dir = test_dir(name);
            let mut pipeline =
                StorePipeline::open(&dir, cfg_for(cap, depth, detach, threads)).expect("open");
            for (e, ops) in chunk_history(epochs.clone(), cap).iter().enumerate() {
                pipeline.commit_epoch(&as_entries(ops), e as u64).expect("commit");
            }
            let digest = pipeline.server.forest.forest_root();
            (dir, digest)
        };

    for (detach, cap, depth) in
        [(false, TIER_CAP, 0), (true, TIER_CAP, 0), (false, 0, 0), (false, 7, 0), (false, 7, 3)]
    {
        let tag = format!("{}-c{cap}-d{depth}", if detach { "detach" } else { "plain" });
        let tag = tag.as_str();
        let fallbacks_before = merkle_bloom::store::dense_filter_fallbacks();
        let (seq_dir, seq_digest) = build(&format!("ingest-seq-{tag}"), 1, detach, cap, depth);
        let (par_dir, par_digest) = build(&format!("ingest-par-{tag}"), 3, detach, cap, depth);
        // The parallel builder must leave every node with a cache the
        // persist walk can read directly. Rebuilding a dense filter per
        // node would still be correct — and would quietly eat the speedup.
        assert_eq!(
            merkle_bloom::store::dense_filter_fallbacks(),
            fallbacks_before,
            "persist walk fell back to dense filter rebuilds ({tag})"
        );
        assert_eq!(
            seq_digest, par_digest,
            "parallel ingest changed the forest digest ({tag})"
        );

        let (a, b) = (store_files(&seq_dir), store_files(&par_dir));
        assert_eq!(
            a.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
            b.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
            "different file sets ({tag})"
        );
        for ((name, x), (_, y)) in a.iter().zip(b.iter()) {
            assert_eq!(x, y, "{name} differs between 1-thread and 3-thread builds ({tag})");
        }

        // The parallel-built store must also reopen through parallel replay
        // and still serve a verifying proof.
        let mut reopened = StorePipeline::open(&par_dir, cfg_for(cap, depth, detach, 4))
            .expect("reopen parallel store");
        assert_eq!(
            reopened.server.forest.forest_root(),
            seq_digest,
            "reopened parallel store has a different digest ({tag})"
        );
        let src = DiskSource::new(&reopened).expect("source");
        let label = epochs[0][0].0.clone();
        let e = src
            .latest_entry(label.as_bytes())
            .expect("entry lookup")
            .expect("label present");
        prover::prove_latest(&src, &e.label, e.at()).expect("disk proof");
    }
}

/// Open-replay under `detach_after_commit` now enters scale-ingest mode
/// before the loop and detaches each epoch as it is verified, rather than
/// materializing the whole forest and detaching once at the end.
///
/// Neither is allowed to weaken what open checks: with `verify_replay` on,
/// every epoch's bundle is still re-serialized and byte-compared against
/// the stored blob, and the filter artifacts are recomputed and compared —
/// all while the engine is dropping subtrees underneath.
#[test]
fn replay_verifies_with_detach_and_scale_ingest() {
    let epochs: Vec<Vec<(String, Vec<u8>)>> = {
        let mut n_labels = 0;
        chunk_history((0..8).map(|e| epoch_ops(e, 20, &mut n_labels)).collect(), TIER_CAP)
    };
    let dir = test_dir("replay-detach-verify");
    let cfg = |verify: bool, detach: bool| {
        let mut c = common::store_config(M, K, LAM)
            .with_max_entries_per_leaf(TIER_CAP)
            .with_min_meta_level(3)
            .with_tiers(TierPolicy::full_coverage(3, 4, 5))
            .with_detach_after_commit(detach);
        c.verify_replay = verify;
        c
    };

    let digest = {
        let mut pipeline = StorePipeline::open(&dir, cfg(true, true)).expect("open");
        for (e, ops) in epochs.iter().enumerate() {
            pipeline.commit_epoch(&as_entries(ops), e as u64).expect("commit");
        }
        pipeline.server.forest.forest_root()
    };

    // Reopen every combination of (verify_replay, detach_after_commit): the
    // digest, root list, and tail records must agree in all four.
    for verify in [true, false] {
        for detach in [true, false] {
            let mut reopened =
                StorePipeline::open(&dir, cfg(verify, detach)).unwrap_or_else(|e| {
                    panic!("reopen with verify={verify} detach={detach} failed: {e}")
                });
            assert_eq!(
                reopened.server.forest.forest_root(),
                digest,
                "digest differs on reopen with verify={verify} detach={detach}"
            );
            let src = DiskSource::new(&reopened).expect("source");
            let label = epochs[7][0].0.clone();
            let e = src
                .latest_entry(label.as_bytes())
                .expect("entry lookup")
                .expect("label present");
            prover::prove_latest(&src, &e.label, e.at())
                .expect("disk proof after replay");
        }
    }
}

/// `drop_page_cache` must reach every file a store is made of, and a
/// store must serve correctly after eviction (the pages come back from
/// disk — this is the "cold cell is actually cold" tool, and it would be
/// worse than useless if it corrupted anything or missed the bulk of
/// the bytes).
#[test]
fn drop_page_cache_covers_the_store_and_leaves_it_servable() {
    let dir = test_dir("drop-page-cache");
    let mut n_labels = 0usize;
    let epochs: Vec<Vec<(String, Vec<u8>)>> =
        (0..6).map(|e| epoch_ops(e, 300, &mut n_labels)).collect();
    {
        let mut pipeline = StorePipeline::open(&dir, config()).expect("open");
        for (e, ops) in epochs.iter().enumerate() {
            pipeline.commit_epoch(&as_entries(ops), e as u64).expect("commit");
        }
    }

    let on_disk: u64 = walkdir_bytes(&dir);
    let (files, bytes) = merkle_bloom::store::drop_page_cache(&dir).expect("drop");
    assert!(files >= 10, "a committed store has many files, saw {files}");
    assert_eq!(bytes, on_disk, "advised bytes must equal every byte on disk");

    // Still serves — nothing about eviction may change what is read back.
    let reopened = StorePipeline::open(&dir, config()).expect("reopen after eviction");
    let src = DiskSource::new(&reopened).expect("source");
    let label = epochs[3][7].0.clone();
    let e = src
        .latest_entry(label.as_bytes())
        .expect("entry lookup")
        .expect("label present");
    prover::prove_latest(&src, &e.label, e.at()).expect("proof after eviction");
}

fn walkdir_bytes(dir: &std::path::Path) -> u64 {
    std::fs::read_dir(dir)
        .expect("read_dir")
        .map(|e| {
            let e = e.expect("entry");
            if e.file_type().expect("ft").is_dir() {
                walkdir_bytes(&e.path())
            } else {
                e.metadata().expect("meta").len()
            }
        })
        .sum()
}

// ---------------------------------------------------------------------------
// Bucketed labels: identity index, buckets, VRF secret handling
// ---------------------------------------------------------------------------

/// A commit is one leaf and needs the VRF secret; a batch that would tile
/// into several leaves, or a store opened without a secret, is refused
/// before anything is appended.
#[test]
fn commit_needs_one_leaf_and_the_vrf_secret() {
    let dir = test_dir("commit-refusals");
    let mut n_labels = 0usize;
    let ops = epoch_ops(0, 20, &mut n_labels);
    {
        let mut pipeline =
            StorePipeline::open(&dir, config().with_max_entries_per_leaf(8)).expect("open");
        let err = pipeline.commit_epoch(&as_entries(&ops), 0).expect_err("20 > cap 8");
        assert!(format!("{err}").contains("one leaf"), "wrong refusal: {err}");
        assert_eq!(pipeline.entry_log().len(), 0, "a refused commit must append nothing");
        assert_eq!(pipeline.id_log().len(), 0);
        for chunk in chunk_for_cap(&ops, 8) {
            pipeline.commit_epoch(&as_entries(&chunk), 0).expect("chunk fits");
        }
    }
    // No secret: the store opens (serving only) but cannot commit.
    // Built from scratch rather than from `config()` because the point is a
    // config with no secret — but the bucket size is a committed parameter, so
    // it still has to be the store's own or the reopen is refused before the
    // secret is ever looked at.
    let mut no_secret =
        StoreConfig::new(M, K, LAM).with_max_entries_per_leaf(8).with_bucket_leaves(common::BL);
    no_secret.vrf_secret = None;
    let mut pipeline = StorePipeline::open(&dir, no_secret).expect("open without a secret");
    assert_eq!(pipeline.entry_log().len(), 20);
    let err = pipeline
        .commit_epoch(&as_entries(&epoch_ops(1, 5, &mut n_labels)), 1)
        .expect_err("no secret, no commit");
    assert!(format!("{err}").contains("VRF secret"), "wrong refusal: {err}");
    // The reopened store still locates and proves its entries.
    let src = DiskSource::new(&pipeline).expect("source");
    let e = src.latest_entry(ops[0].0.as_bytes()).expect("lookup").expect("present");
    prover::prove_latest(&src, &e.label, e.at()).expect("proof without a secret");
}

/// The bucket size and the VRF public key are committed parameters: a
/// different bucket size would derive different labels for every later
/// update, and a different secret would derive different labels for
/// everything — both are refused at open, like a different cap.
#[test]
fn reopening_under_a_different_bucket_size_or_secret_is_refused() {
    let dir = test_dir("bucket-secret-mismatch");
    {
        let mut pipeline = StorePipeline::open(&dir, config().with_bucket_leaves(4)).expect("open");
        let mut n_labels = 0usize;
        pipeline.commit_epoch(&as_entries(&epoch_ops(0, 10, &mut n_labels)), 0).expect("commit");
    }
    assert!(
        StorePipeline::open(&dir, config().with_bucket_leaves(8)).is_err(),
        "a store built with 4-leaf buckets must not open with 8-leaf ones"
    );
    let other = merkle_bloom::vrf::SecretKey::from_seed([7u8; 32]);
    assert!(
        StorePipeline::open(&dir, config().with_bucket_leaves(4).with_vrf_secret(other)).is_err(),
        "a secret whose public key is not the manifest's must be refused"
    );
    assert!(StorePipeline::open(&dir, config().with_bucket_leaves(4)).is_ok());
    assert!(
        StorePipeline::open(&dir, config().with_bucket_leaves(0)).is_err(),
        "bucket_leaves 0 is not a bucket size"
    );
}

/// One label per (identity, bucket): three updates in bucket 0 (leaves 0,
/// 1, 3) share `VRF(id ‖ 0)`, the one in bucket 1 (leaf 5) is
/// `VRF(id ‖ 1)` — on the live store, after a replay-verified reopen (which
/// re-derives every label from `entry.id` and the leaf's bucket), and on a
/// store opened without the secret. "Latest" is positional: of the three
/// bucket-0 entries only leaf 3 has nothing under its label after it.
/// Two epochs with the same batch inside one bucket commit byte-identical
/// leaves: the labels are per (identity, bucket), the values repeat, and
/// no digest carries a position. The persist walk must tell "this subtree
/// was already a root" by POSITION, not by hash — keyed by hash, the
/// second leaf looked like the first and the commit failed with "persist
/// walk visited a wrong number of new leaves" (the box's `test_client`
/// gate, 2026-10-07). Covers an identical leaf next to an old root, inside
/// a merge, and far from its twin; replay and fast open both reopen it.
#[test]
fn identical_epochs_in_one_bucket_commit_and_reopen() {
    {
        let cap = 0u32;
        let dir = test_dir("identical-epochs");
        // A filter tier so the fast-open reopen has artifacts to rebuild from.
        let cfg = config()
            .with_bucket_leaves(8)
            .with_tiers(TierPolicy::full_coverage(0, 3, 3));
        let batch = |tag: char| -> Vec<(String, Vec<u8>)> {
            (0..3)
                .map(|i| (format!("L{tag}{i:014}"), format!("V-same-{tag}{i:024}").into_bytes()))
                .collect()
        };
        // Leaves: 0 A | 1 A | 2 B | 3 B | 4 A | 5 A | 6 C — twins as sibling
        // roots (0,1), merged under one parent with another twin pair
        // (2,3), and a twin of a leaf now deep in a stored subtree (4).
        let commits = vec![
            batch('A'), batch('A'), batch('B'), batch('B'), batch('A'), batch('A'), batch('C'),
        ];
        let mut oracle = Oracle::new(&cfg);
        let mut client = KTClient::new(M, K, LAM, cfg.max_entries_per_leaf, cfg.bucket_leaves);
        {
            let mut pipeline = StorePipeline::open(&dir, cfg.clone()).expect("open");
            for (e, ops) in commits.iter().enumerate() {
                let entries = as_entries(ops);
                let bundle = pipeline
                    .commit_epoch(&entries, e as u64)
                    .unwrap_or_else(|err| panic!("commit {e} (cap {cap}): {err}"));
                oracle.add_epoch_bytes(&entries);
                assert!(client.update_from_epoch(&bundle), "audit epoch {e} (cap {cap})");
                assert_eq!(
                    pipeline.server.forest.forest_root(),
                    oracle.forest.forest_root(),
                    "forest root after epoch {e} (cap {cap})"
                );
            }
            assert_eq!(pipeline.leaf_log().len(), 7);
        }
        for fast in [false, true] {
            let mut pipeline = StorePipeline::open(&dir, cfg.clone().with_fast_open(fast))
                .expect("reopen");
            assert_eq!(
                pipeline.server.forest.forest_root(),
                oracle.forest.forest_root(),
                "fast {fast}"
            );
            let src = DiskSource::new(&pipeline).expect("source");
            // The newest A is in leaf 5 and serves as such.
            let latest = src.latest_entry(b"LA00000000000000").expect("lookup").expect("present");
            assert_eq!(latest.leaf, 5, "fast {fast}");
            assert_eq!(latest.value, batch('A')[0].1);
        }
    }
}

#[test]
fn labels_are_per_identity_bucket_and_replay_verified() {
    let dir = test_dir("labels-per-bucket");
    let cfg = config().with_bucket_leaves(4);
    let id = "L000000000000042".to_string();
    let filler = |e: usize| -> (String, Vec<u8>) {
        (format!("L{e:015}"), format!("V-filler-{e:023}").into_bytes())
    };
    let update = |e: usize| -> (String, Vec<u8>) {
        (id.clone(), format!("V-e{e:06}-i000000-{:014}", 42).into_bytes())
    };
    // Leaf: 0 upd | 1 upd | 2 filler | 3 upd | 4 filler | 5 upd | 6 filler
    let commits: Vec<Vec<(String, Vec<u8>)>> = vec![
        vec![update(0), filler(100)],
        vec![update(1)],
        vec![filler(102)],
        vec![update(3), filler(103)],
        vec![filler(104)],
        vec![update(5)],
        vec![filler(106)],
    ];
    let mut ledger = VrfLedger::new(&cfg);
    let mut expect: Vec<Vec<common::Committed>> = Vec::new();
    {
        let mut pipeline = StorePipeline::open(&dir, cfg.clone()).expect("open");
        for (e, ops) in commits.iter().enumerate() {
            pipeline.commit_epoch(&as_entries(ops), e as u64).expect("commit");
            expect.push(ledger.commit(&as_entries(ops)));
        }
    }
    let chain = ledger.chain(id.as_bytes());
    assert_eq!(chain.iter().map(|c| c.leaf).collect::<Vec<_>>(), vec![0, 1, 3, 5]);
    let sk = cfg.vrf_secret.clone().expect("secret");
    let id16: [u8; 16] = id.as_bytes().try_into().unwrap();
    let lab = |w: u64| sk.label(&merkle_bloom::vrf::bucket_alpha(&id16, w)).0;
    for c in chain {
        assert_eq!(c.label, lab(c.leaf / 4), "leaf {} is not labelled by its bucket", c.leaf);
    }
    assert_ne!(lab(0), lab(1));
    // Entry position → leaf, from the commits' sizes (no duplicates here).
    let leaf_of_entry: Vec<u64> = commits
        .iter()
        .enumerate()
        .flat_map(|(leaf, ops)| std::iter::repeat(leaf as u64).take(ops.len()))
        .collect();

    let check = |pipeline: &StorePipeline| {
        let src = DiskSource::new(pipeline).expect("source");
        let latest = src.latest_entry(id.as_bytes()).expect("lookup").expect("present");
        assert_eq!(latest.leaf, 5);
        assert_eq!(latest.label, lab(1));
        assert_eq!(latest.value, chain[3].value);
        // Every entry of the identity on record: its label is the VRF of
        // its leaf's bucket.
        let mine: Vec<(u64, u64, [u8; 16])> = (0..pipeline.entry_log().len())
            .filter(|&pos| &pipeline.id_log().read(pos).expect("id")[..] == id.as_bytes())
            .map(|pos| {
                let leaf = leaf_of_entry[pos as usize];
                (pos, leaf, pipeline.entry_log().read(pos).expect("entry").0)
            })
            .collect();
        assert_eq!(mine.iter().map(|m| m.1).collect::<Vec<_>>(), vec![0, 1, 3, 5]);
        for &(_, leaf, label) in &mine {
            assert_eq!(label, lab(leaf / 4));
        }
        // Positional latest within bucket 0: leaf 3 is the newest under
        // lab(id, 0); leaves 0 and 1 have it again after them.
        for &(pos, leaf, label) in &mine[..3] {
            let at = merkle_bloom::server::prover::EntryAt { epoch: leaf + 1, pos: Some(pos) };
            let got = prover::prove_latest(&src, &label, at);
            if leaf == 3 {
                got.expect("leaf 3 is the newest under its label");
            } else {
                assert!(
                    matches!(got, Err(merkle_bloom::fmn::FmnError::LabelPresent)),
                    "leaf {leaf} proved latest under a label that recurs after it"
                );
            }
        }
    };
    let pipeline = StorePipeline::open(&dir, cfg.clone()).expect("replay-verified reopen");
    check(&pipeline);
    let mut fast = cfg.clone();
    fast.verify_replay = false;
    fast.vrf_secret = None;
    let pipeline = StorePipeline::open(&dir, fast).expect("reopen without a secret");
    check(&pipeline);
}
