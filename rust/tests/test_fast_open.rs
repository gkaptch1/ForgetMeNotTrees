//! Fast open: reconstructing the forest from the store instead of
//! replaying every committed epoch.
//!
//! The whole feature is one claim — that a store opened this way is
//! indistinguishable from the same store opened by replay — so almost
//! every test here is the same differential: open both ways, compare the
//! digest and the roots, compare proofs byte for byte, then commit the
//! SAME further epochs to both and compare every persisted file. The last
//! step is what actually matters. A reconstructed root that were subtly
//! wrong would still open, still digest correctly (the digest binds
//! hashes, and hashes come from the metas), and only diverge once its
//! filter fed the next epoch's parents — so the check has to reach past
//! the open into the commits that follow it.

use std::path::PathBuf;

use merkle_bloom::server::disk::DiskSource;
use merkle_bloom::server::prover;
use merkle_bloom::store::{
    CommitStage, LabelIndexMode, StoreConfig, StorePipeline, TierPolicy, REC_NONE,
};

mod common;
use common::{chunk_for_cap, chunk_history};

const M: u32 = 14;
const K: u32 = 2;
const LAM: u32 = 256;
/// Entries per leaf for the calibrated fixtures below.
///
/// Pinned to 1, and deliberately: these tests assert an exact set of root
/// LEVELS (2047 leaves is 0b11111111111, a root at every level 0..=10),
/// which is what makes them cover every reconstruction band. That
/// arithmetic is stated in leaves, so the fixtures need one leaf per op.
/// `fast_open_multi_entry_leaves` covers the multi-entry path separately.
const CAP: u32 = 1;
/// Leaves per bucket for these fixtures: 512, so bucket height is
/// 9 — exactly the top of the bands below (`banded_policy`'s dense floor).
///
/// Chosen for coverage, not cost. This file's subject is filter
/// reconstruction across bands (tails, anchors, unions of descendant
/// anchors, the dense band), and a band only exists at or below bucket
/// height, so the bucket has to reach the highest tier level. At exactly
/// 9 it does — and the 1023- to 8191-leaf fixtures then ALSO carry roots
/// above it, which have no filter at all and take `load_stored_root`'s
/// no-filter arm. A larger bucket would cover the bands and nothing else;
/// a smaller one would collapse them.
const BL: u64 = 512;

fn test_dir(name: &str) -> PathBuf {
    common::scratch_dir("test-fast-open", name)
}

/// The core fixture's tier policy, chosen so a store with 2047 leaves has
/// a root at every band the reconstruction knows how to handle: tails
/// below the meta floor (levels 0-2), anchors (3 and 6), levels covered
/// by a union of descendant anchors (4, 5, 7, 8), and the dense band
/// (9, 10).
fn banded_policy() -> TierPolicy {
    TierPolicy {
        anchor_levels: vec![3, 6],
        cc_min_level: 9,
        dense_min_level: 9,
        cc_skips: vec![(9, 5)],
        dense_skip: 5,
        // Bound to the store\'s bucket height at open; a literal policy
        // states no ceiling of its own.
        max_filter_level: u32::MAX,
    }
}

fn replay_config() -> StoreConfig {
    common::store_config(M, K, LAM).with_bucket_leaves(BL).with_max_entries_per_leaf(CAP)
        .with_min_meta_level(3)
        .with_tiers(banded_policy())
}

fn fast_config() -> StoreConfig {
    replay_config().with_fast_open(true)
}

/// Deterministic epoch workload, ~60% updates once enough labels exist.
///
/// Labels are unique WITHIN an epoch (repeats across epochs are the
/// updates). Ingest dedupes an epoch to one leaf per label, so allowing
/// within-epoch repeats would make the final leaf count depend on the
/// hash pattern — and these fixtures need exact leaf counts to put a root
/// at every level.
fn epoch_ops(e: usize, n_ops: usize, n_labels_so_far: &mut usize) -> Vec<(String, Vec<u8>)> {
    let mut ops = Vec::with_capacity(n_ops);
    let mut used = std::collections::HashSet::new();
    for i in 0..n_ops {
        let r = blake3::hash(format!("op-{e}-{i}").as_bytes()).as_bytes()[0] as usize;
        let mut label_id = if *n_labels_so_far > 4 && r % 10 < 6 {
            r % *n_labels_so_far
        } else {
            usize::MAX
        };
        if label_id == usize::MAX || !used.insert(label_id) {
            label_id = *n_labels_so_far;
            *n_labels_so_far += 1;
            used.insert(label_id);
        }
        let label = format!("L{label_id:015}");
        let value = format!("V-e{e:06}-i{i:06}-{label_id:014}");
        ops.push((label, value.into_bytes()));
    }
    ops
}

fn as_entries(ops: &[(String, Vec<u8>)]) -> Vec<(&[u8], &[u8])> {
    ops.iter().map(|(l, v)| (l.as_bytes(), v.as_slice())).collect()
}

/// Epoch sizes summing to `total`, uneven on purpose: a single-op epoch,
/// primes, and sizes that straddle powers of two, so the carry cascade
/// leaves roots at many levels at once.
fn uneven_epochs(total: usize) -> Vec<Vec<(String, Vec<u8>)>> {
    let mut sizes = Vec::new();
    let mut left = total;
    for &s in [257usize, 1, 512, 31, 640, 7, 401, 129, 33, 9].iter().cycle() {
        if left == 0 {
            break;
        }
        let take = s.min(left);
        sizes.push(take);
        left -= take;
    }
    let mut n_labels = 0;
    sizes.iter().enumerate().map(|(e, &n)| epoch_ops(e, n, &mut n_labels)).collect()
}

/// Every persisted file under `dir`, recursively, as (relative path,
/// bytes) sorted by path. `index/` is derived state whose layout depends
/// on flush and background-merge timing, so it is skipped.
fn store_files(dir: &PathBuf) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.clone()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).expect("read dir") {
            let p = entry.expect("entry").path();
            let rel = p.strip_prefix(dir).expect("prefix").to_string_lossy().into_owned();
            if rel == "index" {
                continue;
            }
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push((rel, std::fs::read(&p).expect("read file")));
            }
        }
    }
    out.sort();
    out
}

fn assert_files_identical(a: &PathBuf, b: &PathBuf, tag: &str) {
    let (fa, fb) = (store_files(a), store_files(b));
    assert_eq!(
        fa.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
        fb.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
        "different file sets ({tag})"
    );
    for ((name, x), (_, y)) in fa.iter().zip(fb.iter()) {
        assert_eq!(x, y, "{name} differs ({tag})");
    }
}

/// A lookup proof and an absence proof per sampled label, as bytes.
fn proof_bytes(pipeline: &StorePipeline, labels: &[String]) -> Vec<Vec<u8>> {
    let src = DiskSource::new(pipeline).expect("source");
    let mut out = Vec::new();
    for label in labels {
        let key = label.as_bytes();
        let e = src
            .latest_entry(key)
            .expect("lookup")
            .unwrap_or_else(|| panic!("label {label} absent"));
        let proof = prover::prove_latest(&src, &e.label, e.at()).expect("latest proof");
        out.push(format!("{proof:?}").into_bytes());
        let absent = format!("{label}-absent");
        let nm = prover::prove_nonmembership(&src, absent.as_bytes()).expect("absence proof");
        out.push(format!("{nm:?}").into_bytes());
    }
    out
}

/// Which levels the store's roots actually sit at — used to assert a
/// fixture covers the bands it claims to.
fn root_levels(pipeline: &StorePipeline) -> Vec<(u32, bool)> {
    pipeline
        .forest_roots()
        .iter()
        .map(|&(level, rec)| (level, rec == REC_NONE))
        .collect()
}

/// Build a store, then open it both ways and prove they cannot be told
/// apart — including across `k` further identical commits.
///
/// Returns the fast-opened store's root levels so callers can assert the
/// fixture exercised the bands they meant it to.
fn differential(
    name: &str,
    epochs: &[Vec<(String, Vec<u8>)>],
    extra: &[Vec<(String, Vec<u8>)>],
    config: impl Fn() -> StoreConfig,
    fast: impl Fn() -> StoreConfig,
) -> Vec<(u32, bool)> {
    let replay_dir = test_dir(&format!("{name}-replay"));
    let fast_dir = test_dir(&format!("{name}-fast"));
    let params = config();
    // One commit is one leaf: logical epochs commit in cap-sized chunks.
    let cap = params.max_entries_per_leaf;
    let epochs = &chunk_history(epochs.to_vec(), cap);
    let extra = &chunk_history(extra.to_vec(), cap);
    let mut oracle = common::Oracle::new(&params);
    for dir in [&replay_dir, &fast_dir] {
        let mut p = StorePipeline::open(dir, config()).expect("open");
        for (e, ops) in epochs.iter().enumerate() {
            p.commit_epoch(&as_entries(ops), e as u64).expect("commit");
        }
    }
    for ops in epochs {
        oracle.add_epoch_bytes(&as_entries(ops));
    }
    assert_files_identical(&replay_dir, &fast_dir, "twin builds");

    let mut replayed = StorePipeline::open(&replay_dir, config()).expect("replay open");
    let mut fast_opened = StorePipeline::open(&fast_dir, fast()).expect("fast open");

    assert_eq!(
        fast_opened.server.forest.forest_root(),
        replayed.server.forest.forest_root(),
        "fast-open digest differs from replay ({name})"
    );
    assert_eq!(
        fast_opened.server.forest.forest_root(),
        oracle.forest.forest_root(),
        "fast-open digest differs from the in-RAM oracle ({name})"
    );
    assert_eq!(fast_opened.forest_roots(), replayed.forest_roots(), "root list ({name})");
    assert_eq!(fast_opened.tail_trees(), replayed.tail_trees(), "tail records ({name})");
    assert_eq!(
        fast_opened.server.forest.n_leaves, replayed.server.forest.n_leaves,
        "leaf count ({name})"
    );

    // Proofs served out of each store must be byte-identical: the two
    // agree on the forest, and they must also agree on everything the
    // serving path reaches through it.
    let sample: Vec<String> = epochs
        .iter()
        .flatten()
        .step_by(epochs.iter().map(|e| e.len()).sum::<usize>() / 32 + 1)
        .map(|(l, _)| l.clone())
        .collect();
    assert!(sample.len() >= 8, "sample too small to be worth anything");
    assert_eq!(
        proof_bytes(&fast_opened, &sample),
        proof_bytes(&replayed, &sample),
        "proofs differ ({name})"
    );

    // The check that matters: identical further commits from both states
    // must write identical bytes. A reconstructed filter that were wrong
    // in a way the open-time merkleize somehow missed would show up
    // here, in the first parent built on top of it.
    let levels = root_levels(&fast_opened);
    for (e, ops) in extra.iter().enumerate() {
        let ts = 10_000 + e as u64;
        replayed.commit_epoch(&as_entries(ops), ts).expect("replay-side commit");
        fast_opened.commit_epoch(&as_entries(ops), ts).expect("fast-side commit");
    }
    drop(replayed);
    drop(fast_opened);
    assert_files_identical(&replay_dir, &fast_dir, &format!("{name} after further commits"));
    for ops in extra {
        oracle.add_epoch_bytes(&as_entries(ops));
    }

    // Both must still pass the deep audit afterwards.
    for dir in [&replay_dir, &fast_dir] {
        let mut cfg = config();
        cfg.verify_replay = true;
        let mut p = StorePipeline::open(dir, cfg).expect("replay-verify reopen");
        assert_eq!(
            p.server.forest.forest_root(),
            oracle.forest.forest_root(),
            "replay-verify reopen digest ({name})"
        );
    }
    levels
}

/// The core differential: a store with a root in every band.
#[test]
fn fast_open_matches_replay() {
    let epochs = uneven_epochs(2047);
    let extra = {
        let mut n = 5000;
        (0..5).map(|e| epoch_ops(900 + e, 40, &mut n)).collect::<Vec<_>>()
    };
    let levels = differential("core", &epochs, &extra, replay_config, fast_config);
    // 2047 = 0b11111111111, so every level 0..=10 holds a root: tails at
    // 0-2, anchors at 3 and 6, anchor-union levels at 4, 5, 7, 8, and the
    // dense band at 9 and 10. If the fixture stops covering all of them
    // the differential is still green but no longer means what it says.
    let stored: Vec<u32> = levels.iter().filter(|(_, tail)| !tail).map(|(l, _)| *l).collect();
    let tails: Vec<u32> = levels.iter().filter(|(_, tail)| *tail).map(|(l, _)| *l).collect();
    assert_eq!(stored, vec![10, 9, 8, 7, 6, 5, 4, 3], "stored root levels: {levels:?}");
    assert_eq!(tails, vec![2, 1, 0], "tail levels: {levels:?}");
}

/// The same differential with many entries per leaf — the path the
/// calibrated fixtures above cannot take.
///
/// Reconstruction changes shape here in a way cap 1 hides: a rebuilt leaf
/// is not one record's key and value but a whole `entry.log`
/// window, re-hashed through its trie and its filter and checked against
/// the digest its leaf record commits to. A window read at the wrong
/// offset, or a `first_entry` cursor that drifted during the persist
/// walk, produces a leaf that does not match — and at cap 1 every window
/// is one record long, so neither mistake could show.
#[test]
fn fast_open_multi_entry_leaves() {
    const MULTI_CAP: u32 = 5;
    let config = move || {
        common::store_config(M, K, LAM)
            .with_bucket_leaves(BL)
            .with_max_entries_per_leaf(MULTI_CAP)
            .with_min_meta_level(3)
            .with_tiers(banded_policy())
    };
    let cfg2 = config;
    let fast = move || cfg2().with_fast_open(true);
    // Epoch sizes that do not divide the cap, so most epochs end in a
    // short leaf and no two epochs align the same way. 2800 entries at
    // cap 5 is 567 leaves = 0b1000110111, which puts a root at levels 0,
    // 1, 2 (tails, below the floor of 3), 4, 5 and 9 — every band the
    // reconstruction has a case for.
    let epochs = uneven_epochs(2800);
    let extra = {
        let mut n = 9000;
        (0..4).map(|e| epoch_ops(940 + e, 37, &mut n)).collect::<Vec<_>>()
    };
    let levels = differential("multientry", &epochs, &extra, config, fast);

    // The fixture has to reach several reconstruction bands, or it is
    // just a cap-5 smoke test.
    let stored: Vec<u32> = levels.iter().filter(|(_, tail)| !tail).map(|(l, _)| *l).collect();
    assert!(stored.len() >= 3, "too few stored roots to cover the bands: {levels:?}");
    assert!(
        levels.iter().any(|&(l, tail)| tail && l < 3),
        "no tail root below the band floor: {levels:?}"
    );
}

/// The same shape with persisted trie tops. `leaf.trie` is written only
/// by commits, never by reconstruction, so the fast-opened store's further
/// commits must produce records byte-identical to the replayed store's —
/// the whole-directory diff inside `differential` is what checks it.
#[test]
fn fast_open_multi_entry_leaves_with_trie_tops() {
    const MULTI_CAP: u32 = 5;
    let config = move || {
        common::store_config(M, K, LAM)
            .with_bucket_leaves(BL)
            .with_max_entries_per_leaf(MULTI_CAP)
            .with_min_meta_level(0)
            .with_tiers(TierPolicy::full_coverage(0, 9, 5))
            .with_trie_top_depth(3)
    };
    let cfg2 = config;
    let fast = move || cfg2().with_fast_open(true);
    let epochs = uneven_epochs(2800);
    let extra = {
        let mut n = 9000;
        (0..4).map(|e| epoch_ops(940 + e, 37, &mut n)).collect::<Vec<_>>()
    };
    let levels = differential("multientry-tops", &epochs, &extra, config, fast);
    assert!(levels.iter().all(|(_, tail)| !tail), "no tails at a band floor of 0: {levels:?}");
    assert!(levels.len() >= 3, "too few stored roots: {levels:?}");
}

/// The same differential where a stored root's filter is saturated: the
/// bloom root is the canonical all-ones constant, and every artifact
/// under it is a placeholder (an empty anchor blob, a zero-filled dense
/// record). Reading one instead of short-circuiting on the root would
/// produce an all-zero filter.
#[test]
fn fast_open_saturated_roots() {
    // The smallest legal filter is 8 chunks, so m=9 with lam=64 is the
    // cheapest way to reach saturation: 512 bits, which 2048 leaves at
    // k=2 cover with room to spare, while the levels below stay sparse.
    const SM: u32 = 9;
    const SLAM: u32 = 64;
    let policy = TierPolicy {
        anchor_levels: vec![3, 6],
        cc_min_level: 9,
        dense_min_level: 9,
        cc_skips: vec![(9, 5)],
        dense_skip: 5,
        // Bound to the store\'s bucket height at open; a literal policy
        // states no ceiling of its own.
        max_filter_level: u32::MAX,
    };
    // This fixture needs a bucket of 4096, not the file's 512.
    //
    // A saturated root only EXISTS at or below bucket height: above it a
    // node carries no filter to saturate. Saturating a 512-bit filter
    // (m=9) at k=2 is coupon collection over 512 bins, so it needs
    // ~512·ln(512) ≈ 3200 draws. At one entry per leaf a level-L subtree
    // supplies 2^(L+1) draws, so level 11 (4096) is only about even money
    // and level 12 (8192) is a near-certainty. The reliably saturated root
    // is therefore level 12, and the bucket has to reach it.
    //
    // 8191 leaves top out at level 12, so there is no BARE root in this
    // shape — that arm is `fast_open_bare_roots_above_bucket_height`.
    //
    // Note this is a degenerate corner by construction: the design point
    // sizes in-bucket filters so they do NOT saturate at bucket close
    // (~8 bits per entry). It is kept because the saturation rule still
    // has to hold where an undersized `m` triggers it.
    const SAT_BL: u64 = 4096;
    let config = move || {
        common::store_config(SM, K, SLAM).with_bucket_leaves(SAT_BL).with_max_entries_per_leaf(CAP).with_min_meta_level(3).with_tiers(policy.clone())
    };
    let cfg2 = config.clone();
    let fast = move || cfg2().with_fast_open(true);

    let epochs = uneven_epochs(8191);
    let extra = {
        let mut n = 20000;
        (0..3).map(|e| epoch_ops(950 + e, 40, &mut n)).collect::<Vec<_>>()
    };

    // Precondition, asserted rather than assumed: at least one STORED
    // root must be saturated, or this is just the core test again.
    {
        let probe_dir = test_dir("saturated-probe");
        let mut p = StorePipeline::open(&probe_dir, config()).expect("open");
        for (e, ops) in chunk_history(epochs.clone(), CAP).iter().enumerate() {
            p.commit_epoch(&as_entries(ops), e as u64).expect("commit");
        }
        let saturated = merkle_bloom::bloom::saturated_bloom_root(SM, SLAM);
        let metas = p.node_metas();
        let n = p
            .forest_roots()
            .iter()
            .filter(|&&(level, rec)| {
                rec != REC_NONE
                    && metas.get(level, rec).expect("meta").bloom_root == saturated
            })
            .count();
        let stored = p.forest_roots().iter().filter(|&&(_, r)| r != REC_NONE).count();
        assert!(n > 0, "no stored root is saturated — fixture does not test what it claims");
        assert!(
            n < stored,
            "every stored root is saturated — the non-saturated bands go untested"
        );
        // Every stored root here is at or below bucket height, so each one
        // really does carry the filter its `bloom_root` slot describes —
        // which is what makes the saturation counts above mean anything.
        let b = SAT_BL.trailing_zeros();
        assert!(
            p.forest_roots().iter().all(|&(level, rec)| rec == REC_NONE || level <= b),
            "a stored root sits above bucket height {b}, where it has no filter \
             to be saturated or not"
        );
    }

    differential("saturated", &epochs, &extra, config, fast);
}

/// `min_meta_level = 0`: level-0 roots are leaf records, and the
/// reconstruction has to rebuild them through `FMNNode::leaf` so the
/// stored key and value come back.
#[test]
fn fast_open_level0_root_min0() {
    let policy = TierPolicy::full_coverage(0, 9, 5);
    let config = move || common::store_config(M, K, LAM).with_bucket_leaves(BL).with_max_entries_per_leaf(CAP).with_tiers(policy.clone());
    let cfg2 = config.clone();
    let fast = move || cfg2().with_fast_open(true);
    let epochs = uneven_epochs(1023); // 0b1111111111 — a root at level 0
    let extra = {
        let mut n = 3000;
        (0..3).map(|e| epoch_ops(970 + e, 25, &mut n)).collect::<Vec<_>>()
    };
    let levels = differential("level0", &epochs, &extra, config, fast);
    assert!(levels.contains(&(0, false)), "no level-0 stored root: {levels:?}");
}

/// A tier policy whose lowest anchor sits above the meta floor, so roots
/// at levels 3 and 4 have no artifact covering them at all and must fall
/// back to recomputing their filter from leaf keys.
///
/// No shipped policy leaves such a gap, but a hand-built one can, and
/// failing confusingly there would be worse than paying for the
/// recompute.
#[test]
fn fast_open_gap_level_fallback() {
    let policy = TierPolicy {
        anchor_levels: vec![5, 8],
        cc_min_level: 9,
        dense_min_level: 9,
        cc_skips: vec![(9, 5)],
        dense_skip: 5,
        // Bound to the store\'s bucket height at open; a literal policy
        // states no ceiling of its own.
        max_filter_level: u32::MAX,
    };
    let config = move || {
        common::store_config(M, K, LAM).with_bucket_leaves(BL).with_max_entries_per_leaf(CAP).with_min_meta_level(3).with_tiers(policy.clone())
    };
    let cfg2 = config.clone();
    let fast = move || cfg2().with_fast_open(true);
    let epochs = uneven_epochs(1023);
    let extra = {
        let mut n = 3000;
        (0..3).map(|e| epoch_ops(980 + e, 25, &mut n)).collect::<Vec<_>>()
    };
    let levels = differential("gap", &epochs, &extra, config, fast);
    assert!(
        levels.contains(&(3, false)) && levels.contains(&(4, false)),
        "fixture has no root in the gap band [3, 5): {levels:?}"
    );
}

/// The fast twin of `detaching_preserves_carried_over_tail_cover_hashes`:
/// a tail tree that survives commits must keep the `inner` cover hash the
/// manifest recorded for it, not recompute a wrong one from children it
/// no longer has.
#[test]
fn fast_open_tail_cover_hashes() {
    // The shape that reproduced the original bug: a high band floor, one
    // bulk epoch that builds persisted subtrees, then small epochs whose
    // sub-2^min roots stay put across commits and get detached.
    // Band floor 8 and tiers up to the dense floor at 9: the original
    // shape used 10/12, which is above bucket height and so has no filter
    // to store. What the test is about — a carried-over tail keeping the
    // `inner` the manifest recorded — is unchanged: the tails still sit
    // below the floor and still survive commits.
    let tail_config = || {
        common::store_config(M, K, LAM).with_bucket_leaves(BL).with_max_entries_per_leaf(CAP)
            .with_min_meta_level(8)
            .with_tiers(TierPolicy::full_coverage(8, 9, 5))
            .with_detach_after_commit(true)
    };
    let mut n_labels = 0usize;
    let epochs: Vec<Vec<(String, Vec<u8>)>> = {
        let mut v = vec![epoch_ops(0, 2048, &mut n_labels)];
        for e in 1..10 {
            v.push(epoch_ops(e, 16, &mut n_labels));
        }
        chunk_history(v, CAP)
    };
    let more = chunk_for_cap(&epoch_ops(99, 16, &mut n_labels), CAP);

    let fast_dir = test_dir("tailcover-fast");
    let replay_dir = test_dir("tailcover-replay");
    for dir in [&fast_dir, &replay_dir] {
        let mut p = StorePipeline::open(dir, tail_config()).expect("open");
        for (e, ops) in epochs.iter().enumerate() {
            p.commit_epoch(&as_entries(ops), e as u64).expect("commit");
        }
    }

    let mut fast = StorePipeline::open(&fast_dir, tail_config().with_fast_open(true))
        .expect("fast open");
    let mut replayed = StorePipeline::open(&replay_dir, tail_config()).expect("replay open");
    assert!(!fast.tail_trees().is_empty(), "fixture has no tail trees");
    assert_eq!(fast.tail_trees(), replayed.tail_trees(), "tail records after open");

    // Committing again re-records every surviving tail. A fast path that
    // lost a tail's `inner` would write zeros there, and the store would
    // then refuse its own next open — which is exactly how the zeroed
    // cover-hash bug surfaced.
    for ops in &more {
        fast.commit_epoch(&as_entries(ops), 99).expect("commit after fast open");
        replayed.commit_epoch(&as_entries(ops), 99).expect("commit after replay open");
    }
    drop(fast);
    drop(replayed);
    assert_files_identical(&fast_dir, &replay_dir, "tail covers after a further commit");

    let mut cfg = tail_config();
    cfg.verify_replay = true;
    let reopened = StorePipeline::open(&fast_dir, cfg).expect("store must replay-verify");
    // And a label living in the tail region still proves.
    let src = DiskSource::new(&reopened).expect("source");
    let label = more[0][0].0.clone();
    let e = src
        .latest_entry(label.as_bytes())
        .expect("entry lookup")
        .expect("label present");
    prover::prove_latest(&src, &e.label, e.at()).expect("proof for a tail label");
}

/// Without filter artifacts there is nothing to reconstruct a root's
/// filter from, so fast open refuses rather than silently falling back to
/// a full leaf-key recompute of the entire forest.
#[test]
fn fast_open_refused_without_tiers() {
    let dir = test_dir("no-tiers");
    let Err(err) = StorePipeline::open(&dir, common::store_config(M, K, LAM).with_bucket_leaves(BL).with_max_entries_per_leaf(CAP).with_fast_open(true))
    else {
        panic!("fast open without tiers must be refused");
    };
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    assert!(format!("{err}").contains("tier policy"), "unexpected error: {err}");
}

/// An empty store fast-opens to an empty forest — there is no manifest,
/// so the fork falls through to a replay loop with zero iterations.
#[test]
fn fast_open_empty_store() {
    let dir = test_dir("empty");
    let mut p = StorePipeline::open(&dir, fast_config()).expect("fast open empty");
    assert_eq!(p.server.forest.n_leaves, 0);
    assert!(p.forest_roots().is_empty());
    let mut n = 0;
    for ops in chunk_for_cap(&epoch_ops(0, 20, &mut n), CAP) {
        p.commit_epoch(&as_entries(&ops), 0).expect("commit into a fast-opened empty store");
    }
}

/// Fast open after a crash at every commit stage: recovery is
/// manifest-driven and runs before the fork, so a fast-opened store must
/// land on exactly the state a replay-opened one does, and keep going.
#[test]
fn fast_open_crash_stages() {
    for stage in [
        CommitStage::EntriesAppended,
        CommitStage::EntriesSynced,
        CommitStage::MetaAppended,
        CommitStage::MetaSynced,
        CommitStage::Committed,
    ] {
        let fast_dir = test_dir(&format!("crash-fast-{stage:?}"));
        let replay_dir = test_dir(&format!("crash-replay-{stage:?}"));
        let mut n_labels = 0usize;
        let epochs: Vec<Vec<(String, Vec<u8>)>> =
            chunk_history((0..4).map(|e| epoch_ops(e, 60, &mut n_labels)).collect(), CAP);
        let mut n_crash = n_labels;
        // The crashing commit is the first cap-sized chunk.
        let crash_ops = chunk_for_cap(&epoch_ops(4, 60, &mut n_crash), CAP).remove(0);

        // fsync off, unlike `test_store`'s crash matrix: what this cell is
        // about is the fork AFTER recovery — a fast-opened store landing
        // where a replayed one does — and recovery is driven by the
        // manifest and the record counts, which every stage leaves behind
        // either way. One real-fsync pass over the stage matrix is enough,
        // and `test_store::crash_matrix` is it; a second one here costs 95
        // of this target's 130 seconds and pins nothing the first does not.
        for dir in [&fast_dir, &replay_dir] {
            let mut p = StorePipeline::open(dir, replay_config()).expect("open");
            for (e, ops) in epochs.iter().enumerate() {
                p.commit_epoch(&as_entries(ops), e as u64).expect("commit");
            }
            p.commit_epoch_stop_after(&as_entries(&crash_ops), 4, stage).expect("stop-after");
            // Dropped in whatever half-committed state `stage` left.
        }

        let mut fast = StorePipeline::open(&fast_dir, fast_config()).expect("fast open");
        let mut replayed = StorePipeline::open(&replay_dir, replay_config()).expect("replay open");
        assert_eq!(
            fast.server.forest.forest_root(),
            replayed.server.forest.forest_root(),
            "post-recovery digest (stage {stage:?})"
        );
        assert_eq!(fast.epoch_log().len(), replayed.epoch_log().len());

        let mut n_after = n_labels.max(n_crash);
        for e in 20..23 {
            for ops in chunk_for_cap(&epoch_ops(e, 30, &mut n_after), CAP) {
                let ts = e as u64;
                fast.commit_epoch(&as_entries(&ops), ts).expect("commit after fast open");
                replayed.commit_epoch(&as_entries(&ops), ts).expect("commit after replay open");
            }
        }
        drop(fast);
        drop(replayed);
        assert_files_identical(&fast_dir, &replay_dir, &format!("after crash at {stage:?}"));

        let mut cfg = replay_config();
        cfg.verify_replay = true;
        StorePipeline::open(&fast_dir, cfg).expect("fast-opened store must replay-verify");
    }
}

/// Fast open and the on-disk label index together — the two halves of the
/// same plan, and the configuration the 2^31 build will actually use.
#[test]
fn fast_open_disk_index() {
    let replay_dir = test_dir("combined-replay");
    let fast_dir = test_dir("combined-fast");
    let epochs = chunk_history(uneven_epochs(1023), CAP);
    let extra = {
        let mut n = 3000;
        chunk_history((0..4).map(|e| epoch_ops(960 + e, 30, &mut n)).collect::<Vec<_>>(), CAP)
    };
    let disk = || {
        fast_config()
            .with_label_index(LabelIndexMode::Disk)
            .with_label_index_flush_entries(16)
            .with_label_index_merge_inline(true)
    };

    for (dir, cfg) in [(&replay_dir, replay_config()), (&fast_dir, disk())] {
        let mut p = StorePipeline::open(dir, cfg).expect("open");
        for (e, ops) in epochs.iter().enumerate() {
            p.commit_epoch(&as_entries(ops), e as u64).expect("commit");
        }
    }
    let mut replayed = StorePipeline::open(&replay_dir, replay_config()).expect("replay open");
    let mut fast = StorePipeline::open(&fast_dir, disk()).expect("fast open, disk index");
    assert_eq!(
        fast.server.forest.forest_root(),
        replayed.server.forest.forest_root(),
        "combined open digest"
    );
    assert!(
        fast.label_index().as_disk().expect("disk index").run_count() > 0,
        "flush threshold never produced a run"
    );
    for (e, ops) in extra.iter().enumerate() {
        let ts = 20_000 + e as u64;
        replayed.commit_epoch(&as_entries(ops), ts).expect("replay-side commit");
        fast.commit_epoch(&as_entries(ops), ts).expect("fast-side commit");
    }
    drop(replayed);
    drop(fast);
    assert_files_identical(&replay_dir, &fast_dir, "fast open + disk index");
}

/// Fast open across bucket height: a root ABOVE it carries no filter, so
/// there is nothing to recover for it and its node-meta `bloom_root` slot
/// is the all-zero placeholder `persist_node` wrote. The reconstruction
/// must take that arm rather than reading the slot as a real root.
///
/// The differential is what makes this strong: the in-RAM oracle builds
/// those nodes natively (`bare_node_digest` over `inner` alone), so a
/// reconstruction that came back with `Some(zeros)` would hash differently
/// and fail on the forest digest, and a reconstruction that came back with
/// the wrong filter would fail on the first parent built on top of it.
#[test]
fn fast_open_bare_roots_above_bucket_height() {
    // Every tier level at or below bucket height, so the bands below are
    // intact; the fixture then reaches well past it.
    let policy = TierPolicy::full_coverage(0, 9, 5);
    let config = move || {
        common::store_config(M, K, LAM)
            .with_bucket_leaves(BL)
            .with_max_entries_per_leaf(CAP)
            .with_min_meta_level(0)
            .with_tiers(policy.clone())
    };
    let cfg2 = config.clone();
    let fast = move || cfg2().with_fast_open(true);
    // 2047 leaves: a root at every level 0..=10, so levels 10 (and the
    // level-9 bucket root's parent) sit above bucket height 9.
    let epochs = uneven_epochs(2047);
    let extra = {
        let mut n = 6000;
        (0..3).map(|e| epoch_ops(990 + e, 21, &mut n)).collect::<Vec<_>>()
    };
    let levels = differential("bare-roots", &epochs, &extra, config, fast);
    let b = BL.trailing_zeros();
    assert!(
        levels.iter().any(|&(level, tail)| !tail && level > b),
        "fixture has no STORED root above bucket height {b}, so the \
         no-filter arm is unexercised: {levels:?}"
    );
    // ...and roots at or below it, so both arms run in the same open.
    assert!(
        levels.iter().any(|&(level, tail)| !tail && level <= b),
        "fixture has no stored root at or below bucket height {b}: {levels:?}"
    );
}
