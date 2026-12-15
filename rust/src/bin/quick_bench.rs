//! Fast `prove_latest` + `verify_latest` + epoch merge benchmarks using
//! pre-built fixtures, plus a forest-build benchmark.
//!
//! Run (use --release for meaningful numbers):
//!
//!   cargo run --bin quick_bench --release
//!
//! Prerequisites: the prove/verify/merge/scenario sections need fixtures —
//! generate them first with `cargo run --bin gen_fixtures --release`.  The
//! final "Forest build" section is pure in-memory and needs no fixtures.

use merkle_bloom::fmn::FMNForest;
use merkle_bloom::key_transparency::{
    compress_bloom_from_node, verify_bloom_aware_proof, verify_digest_only_proof,
    BloomAwareExtensionProof, DigestOnlyExtensionProof, OldBloomTrust, TreeSummary,
};
use merkle_bloom::proofs::CompressedBloom;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

const M: u32 = 27;
/// Entries per leaf in the bench fixtures — `gen_fixtures`' default.
const CAP: u32 = 1;
const K: u32 = 2;
const LAM: u32 = 256;
/// Leaves per bucket — the store's default, so the bench measures
/// the shipped shape.
const BUCKET_LEAVES: u64 = merkle_bloom::store::DEFAULT_BUCKET_LEAVES;

const FIXTURE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures");

const FIXTURE_SIZES: &[usize] = &[1_000, 8_000, 30_000, 65_582, 115_011];
const PROBES_PER_FIXTURE: usize = 5;

/// Number of leaves in the forest-build benchmark — a "real sized" update.
const BUILD_N: usize = 10_000;
/// Trials per build cell.  Each trial runs two full serial 10k builds at
/// M=27 (several seconds each), so keep this modest.
const BUILD_TRIALS: usize = 3;

fn fixture_key(i: usize) -> Vec<u8> {
    format!("phone-{i:08}").into_bytes()
}

/// Key guaranteed not to be present in any fixture or scenario forest —
/// used to time monitoring (non-membership) proofs.
fn absent_key(i: usize) -> Vec<u8> {
    format!("never-inserted-{i:08}").into_bytes()
}

fn probe_indices(n: usize) -> Vec<usize> {
    vec![0, n / 4, n / 2, 3 * n / 4, n - 1]
}

struct FixtureResult {
    n: usize,
    load_ms: f64,
    prove_times_ms: Vec<f64>,
    verify_times_ms: Vec<f64>,
    proof_sizes: Vec<usize>,
    /// The membership half of each latest proof, split out from the
    /// absence script. This is the half multi-entry leaves changed: one
    /// Bloom opening at the leaf instead of one per level.
    membership_sizes: Vec<usize>,
}

fn bench_fixture(n: usize) -> Option<FixtureResult> {
    let path_str = format!("{FIXTURE_DIR}/forest_{n}_evicted_m{M}k{K}lam{LAM}c{CAP}.fmnf");
    let path = Path::new(&path_str);
    if !path.exists() {
        eprintln!("  WARN: fixture not found: {} — skipping", path.display());
        return None;
    }

    let t_load = Instant::now();
    let mut forest = FMNForest::load_from_file(path)
        .unwrap_or_else(|e| panic!("load fixture {n}: {e}"));
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let running_root = forest.running_root();
    let tree_roots: Vec<[u8; 32]> = forest.roots.iter().map(|r| r.hash).collect();

    let indices = probe_indices(n);
    let mut prove_times_ms = Vec::with_capacity(PROBES_PER_FIXTURE);
    let mut verify_times_ms = Vec::with_capacity(PROBES_PER_FIXTURE);
    let mut proof_sizes = Vec::with_capacity(PROBES_PER_FIXTURE);
    let mut membership_sizes = Vec::with_capacity(PROBES_PER_FIXTURE);

    for &idx in &indices {
        let key = fixture_key(idx);

        let t_prove = Instant::now();
        let proof = forest
            .prove_latest(&key, idx as u64 + 1)
            .unwrap_or_else(|e| panic!("prove_latest(n={n}, idx={idx}): {e}"));
        prove_times_ms.push(t_prove.elapsed().as_secs_f64() * 1000.0);

        proof_sizes.push(proof.serialize().len());
        membership_sizes.push(proof.membership.serialize().len());

        let total_leaves = forest.n_leaves as u64;
        let t_verify = Instant::now();
        let ok = black_box(FMNForest::verify_latest(&proof, &tree_roots, total_leaves, Some(&running_root), M, K, LAM, BUCKET_LEAVES));
        verify_times_ms.push(t_verify.elapsed().as_secs_f64() * 1000.0);

        assert!(ok, "verify_latest failed for n={n}, idx={idx}");
    }

    Some(FixtureResult {
        n,
        load_ms,
        prove_times_ms,
        verify_times_ms,
        proof_sizes,
        membership_sizes,
    })
}

fn bench_fixture_monitoring(n: usize) -> Option<FixtureResult> {
    let path_str = format!("{FIXTURE_DIR}/forest_{n}_evicted_m{M}k{K}lam{LAM}c{CAP}.fmnf");
    let path = Path::new(&path_str);
    if !path.exists() {
        eprintln!("  WARN: fixture not found: {} — skipping", path.display());
        return None;
    }

    let t_load = Instant::now();
    let mut forest = FMNForest::load_from_file(path)
        .unwrap_or_else(|e| panic!("load fixture {n}: {e}"));
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let mut prove_times_ms = Vec::with_capacity(PROBES_PER_FIXTURE);
    let mut verify_times_ms = Vec::with_capacity(PROBES_PER_FIXTURE);
    let mut proof_sizes = Vec::with_capacity(PROBES_PER_FIXTURE);

    for i in 0..PROBES_PER_FIXTURE {
        let key = absent_key(i);

        let t_prove = Instant::now();
        let proof = forest
            .prove_nonmembership(&key)
            .unwrap_or_else(|e| panic!("prove_nonmembership (n={n}, i={i}): {e}"));
        prove_times_ms.push(t_prove.elapsed().as_secs_f64() * 1000.0);

        proof_sizes.push(proof.serialize().len());

        let t_verify = Instant::now();
        let ok = black_box(forest.verify_nonmembership(&proof, M, K, LAM));
        verify_times_ms.push(t_verify.elapsed().as_secs_f64() * 1000.0);

        assert!(ok, "verify_nonmembership failed for n={n}, i={i}");
    }

    Some(FixtureResult {
        n,
        load_ms,
        prove_times_ms,
        verify_times_ms,
        proof_sizes,
        // A non-membership proof has no membership half.
        membership_sizes: Vec::new(),
    })
}

// ---------------------------------------------------------------------------
// Epoch merge benchmarks
// ---------------------------------------------------------------------------

const EPOCH_CASES: &[(usize, usize)] = &[
    (1_000, 1_000),
    (8_000, 1_000),
    (8_000, 8_000),
    (30_000, 1_000),
    (30_000, 8_000),
    (30_000, 30_000),
    (65_582, 65_582),
    (115_011, 65_582),
];

struct EpochResult {
    old_n: usize,
    new_n: usize,
    construct_ms: f64,
    verify_stateless_ms: f64,
    verify_stateful_ms: f64,
    stateless_size: usize,
    stateful_size: usize,
}

/// Size in bytes of a TreeSummary on the wire: tree_hash(32) +
/// bloom_root tag(1) + bloom_root(32) + size(4) + n_entries(8) +
/// trie_root tag(1). A summary above bucket height is a byte shorter
/// (no bloom root), which this upper bound ignores.
const TREE_SUMMARY_SIZE: usize = 78;

/// Bytes a compressed root bloom occupies, or 0 where there is none.
fn bloom_wire_bytes(cb: &Option<CompressedBloom>) -> usize {
    cb.as_ref().map_or(0, |cb| 5 + cb.data.len())
}

fn stateless_proof_size(proof: &DigestOnlyExtensionProof) -> usize {
    proof.old_tree_summaries.len() * TREE_SUMMARY_SIZE
        + proof.new_tree_summaries.len() * TREE_SUMMARY_SIZE
        + proof.old_tree_blooms.iter().map(bloom_wire_bytes).sum::<usize>()
        + proof.new_tree_blooms.iter().map(|cb| 5 + cb.data.len()).sum::<usize>()
}

fn stateful_proof_size(proof: &BloomAwareExtensionProof) -> usize {
    proof.new_tree_summaries.len() * TREE_SUMMARY_SIZE
        + proof.new_tree_blooms.iter().map(|cb| 5 + cb.data.len()).sum::<usize>()
}

/// The forest's leaves, left to right — the shape an epoch bundle carries.
fn collect_leaves(forest: &FMNForest) -> Vec<std::sync::Arc<merkle_bloom::fmn::FMNNode>> {
    fn walk(
        node: &std::sync::Arc<merkle_bloom::fmn::FMNNode>,
        out: &mut Vec<std::sync::Arc<merkle_bloom::fmn::FMNNode>>,
    ) {
        if node.is_leaf() {
            out.push(std::sync::Arc::clone(node));
        } else {
            walk(node.left.as_ref().expect("interior node"), out);
            walk(node.right.as_ref().expect("interior node"), out);
        }
    }
    let mut out = Vec::new();
    for root in &forest.roots {
        walk(root, &mut out);
    }
    out
}

fn build_epoch_proofs(
    old_forest: &mut FMNForest,
    epoch_forest: &FMNForest,
) -> (
    [u8; 32],
    [u8; 32],
    DigestOnlyExtensionProof,
    BloomAwareExtensionProof,
    Vec<TreeSummary>,
    Vec<Option<Vec<u32>>>,
    u64,
) {
    let old_root = old_forest.forest_root();

    let old_tree_summaries: Vec<TreeSummary> =
        old_forest.roots.iter().map(|r| TreeSummary::of(r)).collect();

    let old_tree_blooms: Vec<Option<CompressedBloom>> = old_forest
        .roots
        .iter()
        .map(|r| compress_bloom_from_node(r, M, K, LAM))
        .collect();
    // `None` for a root above bucket height, which has no filter to list.
    let old_blooms_full: Vec<Option<Vec<u32>>> = old_forest
        .roots
        .iter()
        .map(|r| {
            r.bloom_root.map(|_| {
                r.try_get_sparse(M, K, LAM)
                    .unwrap_or_else(|| r.get_bloom(M, K, LAM).to_sparse())
            })
        })
        .collect();

    // The new side of a bundle is the epoch's LEAVES: the auditor replays
    // the batch's own carries from them rather than trusting a
    // batch-internal node.
    let new_leaves = collect_leaves(&epoch_forest);
    let new_tree_summaries: Vec<TreeSummary> =
        new_leaves.iter().map(|l| TreeSummary::of(l)).collect();

    let new_tree_blooms: Vec<CompressedBloom> = new_leaves
        .iter()
        .map(|l| {
            compress_bloom_from_node(l, M, K, LAM).expect("a leaf always has a filter")
        })
        .collect();

    old_forest.current_epoch += 1;
    let epoch = old_forest.current_epoch;
    old_forest.bulk_merge(epoch_forest);
    let new_root = old_forest.forest_root();

    let digest_only = DigestOnlyExtensionProof {
        old_tree_summaries: old_tree_summaries.clone(),
        new_tree_summaries: new_tree_summaries.clone(),
        old_tree_blooms,
        new_tree_blooms: new_tree_blooms.clone(),
    };
    let bloom_aware = BloomAwareExtensionProof {
        new_tree_summaries,
        new_tree_blooms,
    };
    (
        old_root,
        new_root,
        digest_only,
        bloom_aware,
        old_tree_summaries,
        old_blooms_full,
        epoch,
    )
}

fn bench_epoch(old_n: usize, new_n: usize) -> Option<EpochResult> {
    let old_path = format!("{FIXTURE_DIR}/forest_{old_n}_evicted_m{M}k{K}lam{LAM}c{CAP}.fmnf");
    let new_path = format!("{FIXTURE_DIR}/epoch_{new_n}_evicted_m{M}k{K}lam{LAM}c{CAP}.fmnf");

    if !Path::new(&old_path).exists() {
        eprintln!("  WARN: fixture not found: {old_path} — skipping");
        return None;
    }
    if !Path::new(&new_path).exists() {
        eprintln!("  WARN: fixture not found: {new_path} — skipping");
        return None;
    }

    let mut old_forest = FMNForest::load_from_file(&old_path)
        .unwrap_or_else(|e| panic!("load old fixture {old_n}: {e}"));
    let fixture = FMNForest::load_from_file(&new_path)
        .unwrap_or_else(|e| panic!("load epoch fixture {new_n}: {e}"));

    // One commit is one leaf (the auditor refuses a bundle carrying two).
    // The epoch fixture is only a container of `new_n` entries: rebuild them
    // as ONE leaf, the way `KTServer::add_epoch_bytes` builds a live batch,
    // so `new_n` is the epoch's key changes, not a leaf count. That leaf is
    // over the fixtures' cap of 1, so both sides merge as uncapped forests:
    // the old fixture's one-entry leaves are a valid uncapped forest (a
    // leaf digest commits to its entry count, never to the cap). Outside
    // the construct timer: it stands in for work the server already did
    // when it built the batch.
    old_forest.max_entries_per_leaf = 0;
    let bundle_epoch = old_forest.current_epoch + 1;
    let entries: Vec<(Vec<u8>, Vec<u8>)> = collect_leaves(&fixture)
        .iter()
        .flat_map(|l| {
            let body = l.leaf_body().expect("fixture leaf retains its entries");
            body.labels()
                .iter()
                .cloned()
                .zip(body.values().iter().cloned())
                .collect::<Vec<_>>()
        })
        .collect();
    let new_leaves = merkle_bloom::fmn::build_leaves(entries, M, K, LAM, 0, 1);
    let mut epoch_forest = FMNForest::new(M, K, LAM, 0, BUCKET_LEAVES);
    epoch_forest.current_epoch = bundle_epoch;
    epoch_forest.bulk_add_leaves_sync(new_leaves, 1);

    let t_construct = Instant::now();
    let (old_root, new_root, digest_only, bloom_aware, old_sums, old_blooms, _epoch) =
        build_epoch_proofs(&mut old_forest, &epoch_forest);
    let construct_ms = t_construct.elapsed().as_secs_f64() * 1000.0;

    let stateless_size = stateless_proof_size(&digest_only);
    let stateful_size = stateful_proof_size(&bloom_aware);

    let t_vd = Instant::now();
    let ok_d = black_box(verify_digest_only_proof(
        &old_root, &new_root, &digest_only, M, K, LAM, BUCKET_LEAVES,
    ));
    let verify_stateless_ms = t_vd.elapsed().as_secs_f64() * 1000.0;
    assert!(ok_d.is_some(), "verify_stateless failed for old={old_n}, new={new_n}");

    let t_vb = Instant::now();
    // `Untrusted` = the full old-side check: the cost of verifying a
    // bundle against state the verifier did not audit itself.
    let ok_b = black_box(verify_bloom_aware_proof(
        &old_sums,
        &merkle_bloom::key_transparency::pending_from_sparse_lists(&old_blooms, M, K, LAM),
        &new_root,
        &bloom_aware,
        M,
        K,
        LAM,
        BUCKET_LEAVES,
        OldBloomTrust::Untrusted,
    ));
    let verify_stateful_ms = t_vb.elapsed().as_secs_f64() * 1000.0;
    assert!(ok_b.is_some(), "verify_stateful failed for old={old_n}, new={new_n}");

    Some(EpochResult {
        old_n,
        new_n,
        construct_ms,
        verify_stateless_ms,
        verify_stateful_ms,
        stateless_size,
        stateful_size,
    })
}

// ---------------------------------------------------------------------------
// Forest build benchmark
//
// Measures how long it takes to build an "update" for a real-sized system:
// construct an FMNForest from BUILD_N leaves.  Reports a 2x2 matrix of
// {serial, parallel} x {eviction on, off}, averaged over BUILD_TRIALS trials,
// with fresh leaf data every trial (averaging identical builds would be
// meaningless).  Needs no fixtures.
// ---------------------------------------------------------------------------

/// Deterministic per-trial leaf data.  The trial index is embedded in every
/// key and value so no two trials build the same forest (each key hashes to a
/// different set of bloom positions).  Cannot collide with fixture, scenario,
/// or absent keys.
fn build_items(trial: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
    (0..BUILD_N)
        .map(|i| {
            (
                format!("build-t{trial}-{i:08}").into_bytes(),
                format!("value-t{trial}-{i:08}").into_bytes(),
            )
        })
        .collect()
}

/// Single-threaded build via a plain `append` loop.  Returns the build time in
/// milliseconds and the forest root (computed *after* the timer stops).
fn build_serial(items: &[(Vec<u8>, Vec<u8>)], evict: bool) -> (f64, [u8; 32]) {
    let mut forest = if evict {
        FMNForest::with_evict(M, K, LAM, CAP, BUCKET_LEAVES)
    } else {
        FMNForest::new(M, K, LAM, CAP, BUCKET_LEAVES)
    };
    let t = Instant::now();
    for (key, value) in items {
        forest.append(key, value);
    }
    // `append` drains eagerly, so this is a no-op drain — kept for symmetry
    // with the parallel recipe.
    let n = black_box(forest.len());
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(n, items.len());
    (ms, forest.forest_root())
}

/// Multi-threaded build via `bulk_add`.  `bulk_add` returns immediately (it
/// spawns a background worker); the actual construction only completes when a
/// public method forces a drain.  We call `len()` — the cheapest draining
/// method — inside the timed window, so the join/merge cost *is* the build
/// time.  The caller passes an owned `Vec` (cloned outside the timer).
fn build_parallel(items: Vec<(Vec<u8>, Vec<u8>)>, evict: bool) -> (f64, [u8; 32]) {
    let mut forest = if evict {
        FMNForest::with_evict(M, K, LAM, CAP, BUCKET_LEAVES)
    } else {
        FMNForest::new(M, K, LAM, CAP, BUCKET_LEAVES)
    };
    let expected = items.len();
    let t = Instant::now();
    forest.bulk_add(items); // returns immediately — spawn only
    let n = black_box(forest.len()); // joins + merges: the real build work
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(n, expected);
    (ms, forest.forest_root())
}

struct BuildResult {
    serial_evict_ms: Vec<f64>,
    serial_noevict_ms: Vec<f64>,
    parallel_evict_ms: Vec<f64>,
    parallel_noevict_ms: Vec<f64>,
}

fn bench_forest_build() -> BuildResult {
    let mut r = BuildResult {
        serial_evict_ms: Vec::with_capacity(BUILD_TRIALS),
        serial_noevict_ms: Vec::with_capacity(BUILD_TRIALS),
        parallel_evict_ms: Vec::with_capacity(BUILD_TRIALS),
        parallel_noevict_ms: Vec::with_capacity(BUILD_TRIALS),
    };

    // Warmup: a small untimed parallel build to page in code, warm the
    // allocator, and pay the first thread-spawn cost outside the trials.
    {
        let warm: Vec<(Vec<u8>, Vec<u8>)> = (0..1_000)
            .map(|i| {
                (
                    format!("warmup-{i:08}").into_bytes(),
                    format!("warmval-{i:08}").into_bytes(),
                )
            })
            .collect();
        black_box(build_parallel(warm, true));
    }

    for t in 0..BUILD_TRIALS {
        let items = build_items(t);

        print!("  trial {t} … ");
        let (se_ms, se_root) = build_serial(&items, true);
        let (sn_ms, sn_root) = build_serial(&items, false);
        let (pe_ms, pe_root) = build_parallel(items.clone(), true);
        let (pn_ms, pn_root) = build_parallel(items, false);
        println!(
            "serial evict {se_ms:.0}ms / no-evict {sn_ms:.0}ms, \
             parallel evict {pe_ms:.0}ms / no-evict {pn_ms:.0}ms"
        );

        // Correctness gate: all four builds of the same data must produce an
        // identical root.  `bulk_add` is documented bit-for-bit identical to
        // sequential `append`, and eviction only affects caching, never
        // hashes — so any mismatch is a real bug.
        assert_eq!(se_root, sn_root, "trial {t}: serial evict vs no-evict root mismatch");
        assert_eq!(se_root, pe_root, "trial {t}: serial vs parallel root mismatch");
        assert_eq!(se_root, pn_root, "trial {t}: serial vs parallel(no-evict) root mismatch");

        r.serial_evict_ms.push(se_ms);
        r.serial_noevict_ms.push(sn_ms);
        r.parallel_evict_ms.push(pe_ms);
        r.parallel_noevict_ms.push(pn_ms);
    }
    r
}

fn main() {
    println!("=== quick_bench: prove_latest + verify_latest ===");
    println!("Paper params: M={M}, K={K}, LAM={LAM}");
    println!("Probes per fixture: {PROBES_PER_FIXTURE}");
    println!();

    let overall_start = Instant::now();
    let mut results: Vec<FixtureResult> = Vec::new();

    for &n in FIXTURE_SIZES {
        print!("  n={n:>6} … ");
        match bench_fixture(n) {
            Some(r) => {
                let avg_prove =
                    r.prove_times_ms.iter().sum::<f64>() / r.prove_times_ms.len() as f64;
                println!("loaded {:.0}ms, avg prove {:.1}ms", r.load_ms, avg_prove);
                results.push(r);
            }
            None => {}
        }
    }

    // Per-call detail table
    println!();
    println!("--- Per-call results ---");
    println!(
        "{:>8} {:>8} {:>12} {:>12} {:>12}",
        "leaves", "index", "prove_ms", "verify_ms", "proof_KB"
    );
    println!("{}", "-".repeat(56));

    for r in &results {
        let indices = probe_indices(r.n);
        for (i, &idx) in indices.iter().enumerate() {
            println!(
                "{:>8} {:>8} {:>12.2} {:>12.3} {:>10.1}KB",
                r.n, idx, r.prove_times_ms[i], r.verify_times_ms[i], r.proof_sizes[i] as f64 / 1024.0
            );
        }
    }

    // Summary table. `avg_member` is the membership half; the rest of
    // `avg_proof` is the absence script. Multi-entry leaves changed only
    // the former — it carries ONE Bloom opening now, not one per level.
    println!();
    println!("--- Summary (averages) ---");
    println!(
        "{:>8} {:>10} {:>12} {:>12} {:>12} {:>12}",
        "leaves", "load_ms", "avg_prove", "avg_verify", "avg_proof", "avg_member"
    );
    println!("{}", "-".repeat(71));

    for r in &results {
        let avg_prove = r.prove_times_ms.iter().sum::<f64>() / r.prove_times_ms.len() as f64;
        let avg_verify = r.verify_times_ms.iter().sum::<f64>() / r.verify_times_ms.len() as f64;
        let avg_proof_kb = r.proof_sizes.iter().sum::<usize>() as f64 / r.proof_sizes.len() as f64 / 1024.0;
        let avg_member_kb = if r.membership_sizes.is_empty() {
            0.0
        } else {
            r.membership_sizes.iter().sum::<usize>() as f64
                / r.membership_sizes.len() as f64
                / 1024.0
        };
        println!(
            "{:>8} {:>10.1} {:>10.2} ms {:>10.3} ms {:>8.1} KB {:>8.1} KB",
            r.n, r.load_ms, avg_prove, avg_verify, avg_proof_kb, avg_member_kb
        );
    }

    // ----- Monitoring (non-membership) benchmarks on the same fixtures -----
    println!();
    println!("=== Monitoring: prove_nonmembership + verify_nonmembership on absent keys ===");
    println!();

    let mut monitoring_results: Vec<FixtureResult> = Vec::new();

    for &n in FIXTURE_SIZES {
        print!("  n={n:>6} … ");
        if let Some(r) = bench_fixture_monitoring(n) {
            let avg_prove =
                r.prove_times_ms.iter().sum::<f64>() / r.prove_times_ms.len() as f64;
            println!("loaded {:.0}ms, avg prove {:.1}ms", r.load_ms, avg_prove);
            monitoring_results.push(r);
        }
    }

    println!();
    println!("--- Per-call results ---");
    println!(
        "{:>8} {:>8} {:>12} {:>12} {:>12}",
        "leaves", "probe", "prove_ms", "verify_ms", "proof_KB"
    );
    println!("{}", "-".repeat(56));

    for r in &monitoring_results {
        for i in 0..r.prove_times_ms.len() {
            println!(
                "{:>8} {:>8} {:>12.2} {:>12.3} {:>10.1}KB",
                r.n, i, r.prove_times_ms[i], r.verify_times_ms[i], r.proof_sizes[i] as f64 / 1024.0
            );
        }
    }

    println!();
    println!("--- Summary (averages) ---");
    println!(
        "{:>8} {:>10} {:>12} {:>12} {:>12}",
        "leaves", "load_ms", "avg_prove", "avg_verify", "avg_proof"
    );
    println!("{}", "-".repeat(58));

    for r in &monitoring_results {
        let avg_prove = r.prove_times_ms.iter().sum::<f64>() / r.prove_times_ms.len() as f64;
        let avg_verify = r.verify_times_ms.iter().sum::<f64>() / r.verify_times_ms.len() as f64;
        let avg_proof_kb = r.proof_sizes.iter().sum::<usize>() as f64 / r.proof_sizes.len() as f64 / 1024.0;
        println!(
            "{:>8} {:>10.1} {:>10.2} ms {:>10.3} ms {:>8.1} KB",
            r.n, r.load_ms, avg_prove, avg_verify, avg_proof_kb
        );
    }

    // ----- Epoch merge benchmarks -----
    println!();
    println!("=== Epoch merge: construct + verify ===");
    println!();

    let epoch_start = Instant::now();
    let mut epoch_results: Vec<EpochResult> = Vec::new();

    for &(old_n, new_n) in EPOCH_CASES {
        print!("  old={old_n:>6} new={new_n:>6} … ");
        match bench_epoch(old_n, new_n) {
            Some(r) => {
                println!(
                    "construct {:.1}ms, verify_stateless {:.3}ms, verify_stateful {:.3}ms",
                    r.construct_ms, r.verify_stateless_ms, r.verify_stateful_ms
                );
                epoch_results.push(r);
            }
            None => {}
        }
    }

    let epoch_ms = epoch_start.elapsed().as_secs_f64() * 1000.0;

    println!();
    println!("--- Epoch merge results ---");
    println!(
        "{:>8} {:>8} {:>12} {:>12} {:>12} {:>14} {:>14}",
        "old_n", "new_n", "constr_ms", "vfy_stls_ms", "vfy_stfl_ms", "stateless_KB", "stateful_KB"
    );
    println!("{}", "-".repeat(94));

    for r in &epoch_results {
        println!(
            "{:>8} {:>8} {:>12.2} {:>12.3} {:>12.3} {:>12.1}KB {:>12.1}KB",
            r.old_n, r.new_n, r.construct_ms, r.verify_stateless_ms,
            r.verify_stateful_ms, r.stateless_size as f64 / 1024.0, r.stateful_size as f64 / 1024.0
        );
    }

    println!();
    println!("Epoch wall time: {:.1}ms", epoch_ms);

    // ----- Multi-epoch scenario benchmarks -----
    println!();
    println!("=== Multi-epoch scenario benchmarks ===");
    println!();

    let plan = merkle_bloom::scenario::default_evolution();
    for cp in &plan.checkpoints {
        let fmnf_path = format!("{FIXTURE_DIR}/{}.fmnf", cp.name);
        if !Path::new(&fmnf_path).exists() {
            eprintln!("  WARN: checkpoint not found: {fmnf_path} — skipping");
            continue;
        }

        let t_load = Instant::now();
        let mut forest = FMNForest::load_from_file(&fmnf_path)
            .unwrap_or_else(|e| panic!("load checkpoint {}: {e}", cp.name));
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let probes = merkle_bloom::scenario::load_probes(FIXTURE_DIR, &cp.name);
        let running_root = forest.running_root();
        let tree_roots: Vec<[u8; 32]> = forest.roots.iter().map(|r| r.hash).collect();

        println!(
            "Checkpoint: {} ({} leaves, load {:.0}ms)",
            cp.name, forest.n_leaves, load_ms
        );

        // Group probes by category.
        use merkle_bloom::scenario::ProbeCategory;
        let categories = [
            ProbeCategory::NeverUpdatedEarly,
            ProbeCategory::NeverUpdatedLate,
            ProbeCategory::UpdatedMiddle,
            ProbeCategory::UpdatedRecently,
        ];

        println!(
            "  {:<24} {:>6} {:>12} {:>12} {:>12}",
            "Category", "Epoch", "prove_ms", "verify_ms", "proof_KB"
        );
        println!("  {}", "-".repeat(70));

        for &cat in &categories {
            let cat_probes: Vec<_> = probes.iter().filter(|p| p.category == cat).collect();
            if cat_probes.is_empty() {
                continue;
            }

            let mut prove_sum = 0.0f64;
            let mut verify_sum = 0.0f64;
            let mut size_sum = 0usize;
            let mut count = 0usize;
            let mut repr_epoch = 0;

            for p in &cat_probes {
                let key = merkle_bloom::scenario::scenario_key(p.key_index);
                repr_epoch = p.entry_epoch;

                let t_prove = Instant::now();
                // Epochs are leaf positions plus one; the scenario counts
                // its one-leaf epochs from 0.
                let proof = forest
                    .prove_latest(&key, p.entry_epoch as u64 + 1)
                    .unwrap_or_else(|e| {
                        panic!(
                            "prove_latest(cp={}, key_idx={}, epoch={}): {e}",
                            cp.name, p.key_index, p.entry_epoch
                        )
                    });
                prove_sum += t_prove.elapsed().as_secs_f64() * 1000.0;

                size_sum += proof.serialize().len();

                let total_leaves = forest.n_leaves as u64;
                let t_verify = Instant::now();
                let ok = black_box(FMNForest::verify_latest(&proof, &tree_roots, total_leaves, Some(&running_root), M, K, LAM, BUCKET_LEAVES));
                verify_sum += t_verify.elapsed().as_secs_f64() * 1000.0;

                assert!(
                    ok,
                    "verify_latest failed for cp={}, key_idx={}, epoch={}",
                    cp.name, p.key_index, p.entry_epoch
                );
                count += 1;
            }

            let label = merkle_bloom::scenario::probe_category_label(cat);
            println!(
                "  {:<24} {:>6} {:>10.2}ms {:>10.3}ms {:>9.1}KB",
                label,
                repr_epoch,
                prove_sum / count as f64,
                verify_sum / count as f64,
                size_sum as f64 / count as f64 / 1024.0
            );
        }

        // Monitoring: non-membership proofs for keys that are absent from
        // the forest.
        let mut prove_sum = 0.0f64;
        let mut verify_sum = 0.0f64;
        let mut size_sum = 0usize;
        let mut count = 0usize;
        for i in 0..PROBES_PER_FIXTURE {
            let key = absent_key(i);

            let t_prove = Instant::now();
            let proof = forest
                .prove_nonmembership(&key)
                .unwrap_or_else(|e| {
                    panic!("prove_nonmembership (cp={}, i={}): {e}", cp.name, i)
                });
            prove_sum += t_prove.elapsed().as_secs_f64() * 1000.0;
            size_sum += proof.serialize().len();

            let t_verify = Instant::now();
            let ok = black_box(forest.verify_nonmembership(&proof, M, K, LAM));
            verify_sum += t_verify.elapsed().as_secs_f64() * 1000.0;
            assert!(
                ok,
                "verify_nonmembership failed (cp={}, i={})",
                cp.name, i
            );
            count += 1;
        }
        if count > 0 {
            println!(
                "  {:<24} {:>6} {:>10.2}ms {:>10.3}ms {:>9.1}KB",
                "Monitoring (absent)",
                "-",
                prove_sum / count as f64,
                verify_sum / count as f64,
                size_sum as f64 / count as f64 / 1024.0
            );
        }
        println!();
    }

    // ----- Forest build benchmarks (no fixtures required) -----
    println!();
    println!(
        "=== Forest build: {BUILD_N} leaves, {BUILD_TRIALS} trials (fresh data per trial) ==="
    );
    let n_threads = std::thread::available_parallelism()
        .map(|nz| nz.get())
        .unwrap_or(1);
    println!("Paper params: M={M}, K={K}, LAM={LAM}");
    println!("Parallel path uses thread::available_parallelism() = {n_threads} threads");
    println!();

    let build = bench_forest_build();

    let stats = |v: &[f64]| -> (f64, f64, f64) {
        let avg = v.iter().sum::<f64>() / v.len() as f64;
        let min = v.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        (avg, min, max)
    };
    let (se_avg, se_min, se_max) = stats(&build.serial_evict_ms);
    let (sn_avg, sn_min, sn_max) = stats(&build.serial_noevict_ms);
    let (pe_avg, pe_min, pe_max) = stats(&build.parallel_evict_ms);
    let (pn_avg, pn_min, pn_max) = stats(&build.parallel_noevict_ms);

    println!();
    println!("--- Build times (avg over {BUILD_TRIALS} trials) ---");
    // Speedup is parallel-vs-serial within the same eviction mode.  Caveat:
    // `bulk_add`'s segment workers always build with eviction, even when the
    // target forest is no-evict (fmn.rs), so the parallel/no-evict cell mixes
    // parallelism with an eviction-mode difference — read that row's speedup
    // with care.
    println!(
        "{:>10} {:>7} {:>12} {:>12} {:>12} {:>12} {:>9}",
        "mode", "evict", "avg_ms", "min_ms", "max_ms", "leaves/s", "speedup"
    );
    println!("{}", "-".repeat(80));
    let row = |mode: &str, evict: &str, avg: f64, min: f64, max: f64, serial_avg: f64| {
        println!(
            "{:>10} {:>7} {:>12.1} {:>12.1} {:>12.1} {:>12.0} {:>8.2}x",
            mode,
            evict,
            avg,
            min,
            max,
            BUILD_N as f64 / (avg / 1000.0),
            serial_avg / avg
        );
    };
    row("serial", "on", se_avg, se_min, se_max, se_avg);
    row("serial", "off", sn_avg, sn_min, sn_max, sn_avg);
    row("parallel", "on", pe_avg, pe_min, pe_max, se_avg);
    row("parallel", "off", pn_avg, pn_min, pn_max, sn_avg);

    let overall_ms = overall_start.elapsed().as_secs_f64() * 1000.0;
    println!();
    println!("Total wall time: {:.1}s", overall_ms / 1000.0);
}
