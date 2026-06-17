//! Fast `prove_latest` + `verify_latest` + epoch merge benchmarks using
//! pre-built fixtures.
//!
//! Run (use --release for meaningful numbers):
//!
//!   cargo run --bin quick_bench --release
//!
//! Prerequisites: generate fixtures first with `cargo run --bin gen_fixtures --release`.

use merkle_bloom::fmn::FMNForest;
use merkle_bloom::key_transparency::{
    compress_bloom_from_node, verify_bloom_aware_proof, verify_digest_only_proof,
    BloomAwareExtensionProof, DigestOnlyExtensionProof, TreeSummary,
};
use merkle_bloom::proofs::CompressedBloom;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

const M: u32 = 27;
const K: u32 = 2;
const LAM: u32 = 256;

const FIXTURE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures");

const FIXTURE_SIZES: &[usize] = &[1_000, 8_000, 30_000, 65_582, 115_011];
const PROBES_PER_FIXTURE: usize = 5;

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
}

fn bench_fixture(n: usize) -> Option<FixtureResult> {
    let path_str = format!("{FIXTURE_DIR}/forest_{n}_evicted.fmnf");
    let path = Path::new(&path_str);
    if !path.exists() {
        eprintln!("  WARN: fixture not found: {} — skipping", path.display());
        return None;
    }

    let t_load = Instant::now();
    let mut forest = FMNForest::load_from_file(path)
        .unwrap_or_else(|e| panic!("load fixture {n}: {e}"));
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let tree_roots: Vec<[u8; 32]> = forest.roots.iter().map(|r| r.hash).collect();

    let indices = probe_indices(n);
    let mut prove_times_ms = Vec::with_capacity(PROBES_PER_FIXTURE);
    let mut verify_times_ms = Vec::with_capacity(PROBES_PER_FIXTURE);
    let mut proof_sizes = Vec::with_capacity(PROBES_PER_FIXTURE);

    for &idx in &indices {
        let key = fixture_key(idx);

        let t_prove = Instant::now();
        let proof = forest
            .prove_latest(&key, 0)
            .unwrap_or_else(|e| panic!("prove_latest(n={n}, idx={idx}): {e}"));
        prove_times_ms.push(t_prove.elapsed().as_secs_f64() * 1000.0);

        proof_sizes.push(proof.serialize().len());

        let total_leaves = forest.n_leaves as u64;
        let t_verify = Instant::now();
        let ok = black_box(FMNForest::verify_latest(&proof, &tree_roots, total_leaves, M, K, LAM));
        verify_times_ms.push(t_verify.elapsed().as_secs_f64() * 1000.0);

        assert!(ok, "verify_latest failed for n={n}, idx={idx}");
    }

    Some(FixtureResult {
        n,
        load_ms,
        prove_times_ms,
        verify_times_ms,
        proof_sizes,
    })
}

fn bench_fixture_monitoring(n: usize) -> Option<FixtureResult> {
    let path_str = format!("{FIXTURE_DIR}/forest_{n}_evicted.fmnf");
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

/// Size in bytes of a TreeSummary: tree_hash(32) + bloom_root(32) + epoch(8) + size(4)
const TREE_SUMMARY_SIZE: usize = 76;

fn stateless_proof_size(proof: &DigestOnlyExtensionProof) -> usize {
    proof.old_tree_summaries.len() * TREE_SUMMARY_SIZE
        + proof.new_tree_summaries.len() * TREE_SUMMARY_SIZE
        + proof.old_tree_blooms.iter().map(|cb| 5 + cb.data.len()).sum::<usize>()
        + proof.new_tree_blooms.iter().map(|cb| 5 + cb.data.len()).sum::<usize>()
}

fn stateful_proof_size(proof: &BloomAwareExtensionProof) -> usize {
    proof.new_tree_summaries.len() * TREE_SUMMARY_SIZE
        + proof.new_tree_blooms.iter().map(|cb| 5 + cb.data.len()).sum::<usize>()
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
    Vec<Vec<u32>>,
    u64,
) {
    let old_root = old_forest.forest_root();

    let old_tree_summaries: Vec<TreeSummary> = old_forest
        .roots
        .iter()
        .map(|r| TreeSummary {
            tree_hash: r.hash,
            bloom_root: r.bloom_root,
            epoch: r.epoch,
            size: r.size as u32,
        })
        .collect();

    let old_tree_blooms: Vec<CompressedBloom> = old_forest
        .roots
        .iter()
        .map(|r| compress_bloom_from_node(r, M, K, LAM))
        .collect();
    let old_blooms_full: Vec<Vec<u32>> = old_forest
        .roots
        .iter()
        .map(|r| r.try_get_sparse(M, K, LAM)
            .unwrap_or_else(|| r.get_bloom(M, K, LAM).to_sparse()))
        .collect();

    let new_tree_summaries: Vec<TreeSummary> = epoch_forest
        .roots
        .iter()
        .map(|r| TreeSummary {
            tree_hash: r.hash,
            bloom_root: r.bloom_root,
            epoch: r.epoch,
            size: r.size as u32,
        })
        .collect();

    let new_tree_blooms: Vec<CompressedBloom> = epoch_forest
        .roots
        .iter()
        .map(|r| compress_bloom_from_node(r, M, K, LAM))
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
    let old_path = format!("{FIXTURE_DIR}/forest_{old_n}_evicted.fmnf");
    let new_path = format!("{FIXTURE_DIR}/epoch_{new_n}_evicted.fmnf");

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
    let epoch_forest = FMNForest::load_from_file(&new_path)
        .unwrap_or_else(|e| panic!("load epoch fixture {new_n}: {e}"));

    let t_construct = Instant::now();
    let (old_root, new_root, digest_only, bloom_aware, old_sums, old_blooms, epoch) =
        build_epoch_proofs(&mut old_forest, &epoch_forest);
    let construct_ms = t_construct.elapsed().as_secs_f64() * 1000.0;

    let stateless_size = stateless_proof_size(&digest_only);
    let stateful_size = stateful_proof_size(&bloom_aware);

    let t_vd = Instant::now();
    let ok_d = black_box(verify_digest_only_proof(
        &old_root, &new_root, &digest_only, M, K, LAM, epoch,
    ));
    let verify_stateless_ms = t_vd.elapsed().as_secs_f64() * 1000.0;
    assert!(ok_d.is_some(), "verify_stateless failed for old={old_n}, new={new_n}");

    let t_vb = Instant::now();
    let ok_b = black_box(verify_bloom_aware_proof(
        &old_sums, &old_blooms, &new_root, &bloom_aware, M, K, LAM, epoch,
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

    // Summary table
    println!();
    println!("--- Summary (averages) ---");
    println!(
        "{:>8} {:>10} {:>12} {:>12} {:>12}",
        "leaves", "load_ms", "avg_prove", "avg_verify", "avg_proof"
    );
    println!("{}", "-".repeat(58));

    for r in &results {
        let avg_prove = r.prove_times_ms.iter().sum::<f64>() / r.prove_times_ms.len() as f64;
        let avg_verify = r.verify_times_ms.iter().sum::<f64>() / r.verify_times_ms.len() as f64;
        let avg_proof_kb = r.proof_sizes.iter().sum::<usize>() as f64 / r.proof_sizes.len() as f64 / 1024.0;
        println!(
            "{:>8} {:>10.1} {:>10.2} ms {:>10.3} ms {:>8.1} KB",
            r.n, r.load_ms, avg_prove, avg_verify, avg_proof_kb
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
                let proof = forest
                    .prove_latest(&key, p.entry_epoch as u64)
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
                let ok = black_box(FMNForest::verify_latest(&proof, &tree_roots, total_leaves, M, K, LAM));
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

    let overall_ms = overall_start.elapsed().as_secs_f64() * 1000.0;
    println!("Total wall time: {:.1}s", overall_ms / 1000.0);
}
