//! Criterion benchmarks.
//!
//! Paper parameters: m=20, k=2, lam=256
//!   → 2^20 = 1 048 576 bits = 128 KB per Bloom filter
//!   → 4 096 chunks per filter (Bloom Merkle tree depth = 12)
//!
//! Run with:
//!   cargo bench
//!   cargo bench -- --output-format verbose   # print timing details
//!
//! Forest sizes: 2^10 → 2^16 leaves.

use criterion::{
    black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion,
};
use std::path::PathBuf;
use std::time::Duration;

use merkle_bloom::fmn::FMNForest;
use merkle_bloom::key_transparency::{
    decompress_to_indices, verify_bloom_aware_proof, verify_digest_only_proof,
    BloomAwareExtensionProof, DigestOnlyExtensionProof, TreeSummary,
    KTClient, KTServer,
};
use merkle_bloom::proofs::CompressionAlgo;
use rand::Rng;

// Paper parameters
const M: u32 = 20;
const K: u32 = 2;
const LAM: u32 = 256;

fn key(i: usize) -> Vec<u8> {
    format!("phone-{i:08}").into_bytes()
}

fn pubkey(i: usize) -> Vec<u8> {
    format!("pubkey-{i:08}").into_bytes()
}

fn kt_key(i: usize) -> String {
    format!("+1-555-{i:07}")
}

fn kt_pubkey(i: usize) -> Vec<u8> {
    format!("pubkey-{i:064}").into_bytes()
}

/// Build an n-leaf forest with optional bloom eviction.
fn build_forest(n: usize, evict: bool) -> FMNForest {
    let items: Vec<(Vec<u8>, Vec<u8>)> = (0..n).map(|i| (key(i), pubkey(i))).collect();
    let mut forest = if evict {
        FMNForest::with_evict(M, K, LAM)
    } else {
        FMNForest::new(M, K, LAM)
    };
    forest.bulk_add(items);
    forest
}

// ---------------------------------------------------------------------------
// Section 1: Build benchmarks (mirrors TestBuildPerformance)
// ---------------------------------------------------------------------------

fn bench_build_with_eviction(c: &mut Criterion) {
    let mut group = c.benchmark_group("build_with_eviction");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    for n in [1 << 10, 1 << 12, 1 << 14, 1 << 16] {
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter(|| {
                let mut f = build_forest(n, true);
                black_box(f.forest_root())
            });
        });
    }
    group.finish();
}

fn bench_build_without_eviction(c: &mut Criterion) {
    let mut group = c.benchmark_group("build_without_eviction");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    // Cap at 2^14 to stay within typical laptop RAM
    for n in [1 << 10, 1 << 12, 1 << 14] {
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter(|| {
                let mut f = build_forest(n, false);
                black_box(f.forest_root())
            });
        });
    }
    group.finish();
}

fn bench_bulk_add_with_eviction(c: &mut Criterion) {
    let mut group = c.benchmark_group("bulk_add_with_eviction");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    for n in [1 << 10, 1 << 12, 1 << 14, 1 << 16] {
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter(|| {
                let items: Vec<(Vec<u8>, Vec<u8>)> =
                    (0..n).map(|i| (key(i), pubkey(i))).collect();
                let mut f = FMNForest::with_evict(M, K, LAM);
                f.bulk_add(items);
                black_box(f.forest_root())
            });
        });
    }
    group.finish();
}

fn bench_bulk_add_without_eviction(c: &mut Criterion) {
    let mut group = c.benchmark_group("bulk_add_without_eviction");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    // Cap at 2^14 to stay within typical laptop RAM
    for n in [1 << 10, 1 << 12, 1 << 14] {
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter(|| {
                let items: Vec<(Vec<u8>, Vec<u8>)> =
                    (0..n).map(|i| (key(i), pubkey(i))).collect();
                let mut f = FMNForest::new(M, K, LAM);
                f.bulk_add(items);
                black_box(f.forest_root())
            });
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Section 2: Lookup / membership proof (mirrors TestLookupPerformance)
// ---------------------------------------------------------------------------

fn bench_membership_prove(c: &mut Criterion) {
    let mut group = c.benchmark_group("membership_prove");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(20));

    for n in [1 << 10, 1 << 12, 1 << 14, 1 << 16] {
        let mut forest = build_forest(n, true);
        let leaf_key = key(n / 2);
        let leaf_val = pubkey(n / 2);
        let (tree_idx, local_idx) = forest.locate_by_global_index(n / 2).unwrap();

        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                black_box(
                    forest
                        .prove_membership_by_index(tree_idx, local_idx, &leaf_key, &leaf_val)
                        .unwrap(),
                )
            });
        });
    }
    group.finish();
}

fn bench_membership_verify(c: &mut Criterion) {
    let mut group = c.benchmark_group("membership_verify");
    group.sample_size(50);

    for n in [1 << 10, 1 << 12, 1 << 14, 1 << 16] {
        let mut forest = build_forest(n, true);
        let leaf_key = key(n / 2);
        let leaf_val = pubkey(n / 2);
        let (ti, li) = forest.locate_by_global_index(n / 2).unwrap();
        let proof = forest.prove_membership_by_index(ti, li, &leaf_key, &leaf_val).unwrap();
        let tree_root = forest.roots[proof.tree_index as usize].hash;

        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                black_box(FMNForest::verify_membership(&proof, &tree_root, M, K, LAM))
            });
        });
    }
    group.finish();
}

fn bench_membership_after_full_eviction(c: &mut Criterion) {
    let mut group = c.benchmark_group("membership_after_full_eviction");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(20));

    for n in [1 << 14, 1 << 16, 1 << 18] {
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter_batched(
                || {
                    let mut forest = build_forest(n, false);
                    forest.evict_internal_blooms();
                    forest
                },
                |mut forest| {
                    let lk = key(n / 2);
                    let lv = pubkey(n / 2);
                    let (ti, li) = forest.locate_by_global_index(n / 2).unwrap();
                    black_box(forest.prove_membership_by_index(ti, li, &lk, &lv).unwrap())
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Section 3: Non-membership proof (mirrors TestNonMembershipPerformance)
// ---------------------------------------------------------------------------

fn bench_nonmembership_prove(c: &mut Criterion) {
    let mut group = c.benchmark_group("nonmembership_prove");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(20));

    for n in [1 << 10, 1 << 12, 1 << 14, 1 << 16] {
        let mut forest = build_forest(n, true);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                black_box(
                    forest
                        .prove_nonmembership(b"this-key-is-never-inserted")
                        .unwrap(),
                )
            });
        });
    }
    group.finish();
}

fn bench_nonmembership_verify(c: &mut Criterion) {
    let mut group = c.benchmark_group("nonmembership_verify");
    group.sample_size(50);

    for n in [1 << 10, 1 << 12, 1 << 14, 1 << 16] {
        let mut forest = build_forest(n, true);
        let proof = forest
            .prove_nonmembership(b"this-key-is-never-inserted")
            .unwrap();

        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| black_box(forest.verify_nonmembership(&proof, M, K, LAM)));
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Section 4: Bulk merge / epoch addition (mirrors TestMergePerformance)
// ---------------------------------------------------------------------------

fn bench_bulk_merge(c: &mut Criterion) {
    let mut group = c.benchmark_group("bulk_merge");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(20));

    let cases: &[(usize, usize)] = &[
        (1 << 14, 1 << 10),
        (1 << 14, 1 << 12),
        (1 << 15, 1 << 15),
        (1 << 16, 1 << 10),
    ];

    for &(old_n, new_n) in cases {
        let label = format!("old={old_n}_new={new_n}");
        group.bench_function(&label, |b| {
            b.iter_batched(
                || {
                    let old = build_forest(old_n, true);
                    let new = build_forest(new_n, true);
                    (old, new)
                },
                |(mut old, new)| {
                    old.current_epoch += 1;
                    old.bulk_merge(&new);
                    black_box(old.forest_root())
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn bench_repeated_epoch_additions(c: &mut Criterion) {
    const EPOCH_SIZE: usize = 1 << 10;
    const N_EPOCHS: usize = 64; // 64 × 1024 = 65536 total leaves

    c.bench_function("repeated_epoch_additions_64x1024", |b| {
        b.iter_batched(
            || FMNForest::with_evict(M, K, LAM),
            |mut forest| {
                for epoch in 0..N_EPOCHS {
                    forest.current_epoch = (epoch + 1) as u64;
                    let mut epoch_forest = FMNForest::with_evict(M, K, LAM);
                    epoch_forest.current_epoch = (epoch + 1) as u64;
                    for i in 0..EPOCH_SIZE {
                        let gi = epoch * EPOCH_SIZE + i;
                        epoch_forest.append(&key(gi), &pubkey(gi));
                    }
                    forest.bulk_merge(&epoch_forest);
                }
                black_box(forest.forest_root())
            },
            BatchSize::LargeInput,
        );
    });
}

// ---------------------------------------------------------------------------
// Section 5: Proof sizes (mirrors TestProofSizes from test_bench.py)
//
// Not a real timing benchmark — the loop computes and prints sizes once,
// then benchmarks the serialization itself.
// ---------------------------------------------------------------------------

fn bench_proof_sizes(c: &mut Criterion) {
    let mut group = c.benchmark_group("proof_sizes");
    group.sample_size(50);

    for &n in &[256usize, 1024usize] {
        let mut forest = FMNForest::with_evict(M, K, LAM);
        for i in 0..n {
            forest.append(&key(i), &pubkey(i));
        }

        // Membership proof
        let mid = n / 2;
        let (ti, li) = forest.locate_by_global_index(mid).unwrap();
        let proof = forest.prove_membership_by_index(ti, li, &key(mid), &pubkey(mid)).unwrap();
        let proof_bytes = proof.serialize();
        eprintln!(
            "  [proof_sizes] membership  n={n:<6}  depth={}  {} B",
            proof.path.len(),
            proof_bytes.len()
        );
        group.bench_function(format!("serialize_membership_n={n}"), |b| {
            b.iter(|| black_box(proof.serialize()))
        });

        // Non-membership proof
        let absent = b"this-key-is-never-inserted";
        let nm_proof = forest.prove_nonmembership(absent).unwrap();
        let nm_bytes = nm_proof.serialize();
        eprintln!(
            "  [proof_sizes] nonmembership  n={n:<6}  script={} B  {} B",
            nm_proof.script.len(),
            nm_bytes.len()
        );
        group.bench_function(format!("serialize_nonmembership_n={n}"), |b| {
            b.iter(|| black_box(nm_proof.serialize()))
        });

        // BloomChunkProof: bit-SET vs bit-ZERO
        let root_bf = forest.roots[0].get_bloom(M, K, LAM);
        let present_key = key(0);
        let set_proofs = root_bf.prove_bit_set(&present_key, false).unwrap();
        let multi_proof = root_bf.prove_bit_set_multi(&present_key, false).unwrap();
        let zero_proof = root_bf.prove_bit_zero(b"never-inserted", false).unwrap();
        let legacy_size: usize = set_proofs.iter().map(|p| p.serialize().len()).sum();
        let multi_size = multi_proof.serialize().len();
        eprintln!(
            "  [proof_sizes] bloom_set  n={n:<6}  k={}  legacy={:?} B ({legacy_size} total)  multi={multi_size} B  savings={:.1}%",
            set_proofs.len(),
            set_proofs.iter().map(|p| p.serialize().len()).collect::<Vec<_>>(),
            if legacy_size > 0 { (1.0 - multi_size as f64 / legacy_size as f64) * 100.0 } else { 0.0 }
        );
        eprintln!(
            "  [proof_sizes] bloom_zero n={n:<6}  {} B  start_height={}",
            zero_proof.serialize().len(),
            zero_proof.proof_start_height
        );
    }

    // Epoch bundle sizes
    for &n_leaves in &[256usize, 1024usize] {
        let mut srv = KTServer::new(M, K, LAM);
        let entries: Vec<(String, Vec<u8>)> = (0..n_leaves)
            .map(|i| (kt_key(i), kt_pubkey(i)))
            .collect();
        let entry_refs: Vec<(&str, &[u8])> = entries
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        let bundle = srv.add_epoch(&entry_refs);

        let do_bytes: usize = bundle.digest_only_proof.old_tree_summaries.len() * 76
            + bundle.digest_only_proof.new_tree_summaries.len() * 76
            + bundle.digest_only_proof.old_tree_blooms.iter().map(|cb| 5 + cb.data.len()).sum::<usize>()
            + bundle.digest_only_proof.new_tree_blooms.iter().map(|cb| 5 + cb.data.len()).sum::<usize>();
        let ba_bytes: usize = bundle.bloom_aware_proof.new_tree_summaries.len() * 76
            + bundle.bloom_aware_proof.new_tree_blooms.iter().map(|cb| 5 + cb.data.len()).sum::<usize>();

        eprintln!(
            "  [proof_sizes] epoch_bundle  n={n_leaves:<6}  digest_only={do_bytes} B  bloom_aware={ba_bytes} B",
        );
    }

    group.finish();
}

// ---------------------------------------------------------------------------
// Section 5b: Proof size distributions (probabilistic — sampled over many keys)
//
// Proof sizes vary because Bloom false positives change the covering-node
// count (non-membership, latest) and path depth.  This benchmark generates
// N_SAMPLES proofs per forest size and reports min/max/mean/median/stddev.
// ---------------------------------------------------------------------------

fn size_stats(sizes: &mut Vec<usize>) -> (usize, usize, f64, usize, f64) {
    sizes.sort();
    let n = sizes.len();
    let min = sizes[0];
    let max = sizes[n - 1];
    let mean = sizes.iter().sum::<usize>() as f64 / n as f64;
    let median = sizes[n / 2];
    let variance = sizes.iter().map(|&s| (s as f64 - mean).powi(2)).sum::<f64>() / n as f64;
    (min, max, mean, median, variance.sqrt())
}

fn bench_proof_size_distributions(c: &mut Criterion) {
    let mut group = c.benchmark_group("proof_size_distributions");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(20));

    const N_SAMPLES: usize = 5;

    eprintln!();
    eprintln!("  === Proof Size Distributions ({N_SAMPLES} samples per type/size) ===");
    eprintln!("  {:>10} {:>14} {:>8} {:>8} {:>10} {:>8} {:>8}",
        "n", "proof_type", "min", "max", "mean", "median", "stddev");
    eprintln!("  {}", "-".repeat(76));

    // Fixture-based forests (large)
    for n in [1000usize, 8000, 30000, 65582, 115011] {
        ensure_fixture(n, true);
        let mut forest = load_fixture(n, true);

        let mut mem_sizes: Vec<usize> = (0..N_SAMPLES)
            .map(|s| {
                let idx = s * n / N_SAMPLES;
                let (ti, li) = forest.locate_by_global_index(idx).unwrap();
                forest.prove_membership_by_index(ti, li, &key(idx), &pubkey(idx))
                    .unwrap()
                    .serialize()
                    .len()
            })
            .collect();
        let (min, max, mean, median, stddev) = size_stats(&mut mem_sizes);
        eprintln!("  {:>10} {:>14} {:>8} {:>8} {:>10.1} {:>8} {:>8.1}",
            n, "membership", min, max, mean, median, stddev);

        let mut nm_sizes: Vec<usize> = (0..N_SAMPLES)
            .map(|s| {
                let absent = format!("absent-key-{s:08}");
                forest.prove_nonmembership(absent.as_bytes())
                    .unwrap()
                    .serialize()
                    .len()
            })
            .collect();
        let (min, max, mean, median, stddev) = size_stats(&mut nm_sizes);
        eprintln!("  {:>10} {:>14} {:>8} {:>8} {:>10.1} {:>8} {:>8.1}",
            n, "nonmembership", min, max, mean, median, stddev);

        let mut lat_sizes: Vec<usize> = (0..N_SAMPLES)
            .map(|s| {
                let idx = s * n / N_SAMPLES;
                forest.prove_latest(&key(idx), 0)
                    .unwrap()
                    .serialize()
                    .len()
            })
            .collect();
        let (min, max, mean, median, stddev) = size_stats(&mut lat_sizes);
        eprintln!("  {:>10} {:>14} {:>8} {:>8} {:>10.1} {:>8} {:>8.1}",
            n, "latest", min, max, mean, median, stddev);

    }

    eprintln!("  {}", "=".repeat(76));
    eprintln!();

    group.finish();
}

// ---------------------------------------------------------------------------
// Section 6: Verification efficiency (mirrors TestVerificationEfficiency)
// ---------------------------------------------------------------------------

fn bench_verify_membership(c: &mut Criterion) {
    let mut group = c.benchmark_group("verify_membership");
    group.sample_size(100);

    for &n in &[256usize, 1024usize] {
        let mut forest = FMNForest::with_evict(M, K, LAM);
        for i in 0..n {
            forest.append(&key(i), &pubkey(i));
        }
        let mid = n / 2;
        let (ti, li) = forest.locate_by_global_index(mid).unwrap();
        let proof = forest.prove_membership_by_index(ti, li, &key(mid), &pubkey(mid)).unwrap();
        let tree_root = forest.roots[proof.tree_index as usize].hash;

        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| black_box(FMNForest::verify_membership(&proof, &tree_root, M, K, LAM)));
        });
    }
    group.finish();
}

fn bench_verify_nonmembership(c: &mut Criterion) {
    let mut group = c.benchmark_group("verify_nonmembership");
    group.sample_size(100);

    for &n in &[256usize, 1024usize] {
        let mut forest = FMNForest::with_evict(M, K, LAM);
        for i in 0..n {
            forest.append(&key(i), &pubkey(i));
        }
        let proof = forest.prove_nonmembership(b"never-inserted").unwrap();

        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| black_box(forest.verify_nonmembership(&proof, M, K, LAM)));
        });
    }
    group.finish();
}

fn bench_verify_epoch_consistency(c: &mut Criterion) {
    let mut group = c.benchmark_group("verify_epoch_consistency");
    group.sample_size(100);

    let cases: &[(usize, usize)] = &[
        (0, 256),         // genesis epoch
        (256, 256),       // steady-state equal-size
        (1024, 256),      // large old + small epoch
        (1024, 1024),     // large equal merge
    ];

    for &(n_old, epoch_size) in cases {
        let label = format!("old={n_old}_epoch={epoch_size}");
        let mut srv = KTServer::new(M, K, LAM);

        if n_old > 0 {
            let old_entries: Vec<(String, Vec<u8>)> = (0..n_old)
                .map(|i| (kt_key(i), kt_pubkey(i)))
                .collect();
            let old_refs: Vec<(&str, &[u8])> = old_entries
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_slice()))
                .collect();
            srv.add_epoch(&old_refs);
        }

        let new_entries: Vec<(String, Vec<u8>)> = (n_old..n_old + epoch_size)
            .map(|i| (kt_key(i), kt_pubkey(i)))
            .collect();
        let new_refs: Vec<(&str, &[u8])> = new_entries
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        let bundle = srv.add_epoch(&new_refs);
        let old_sums = bundle.digest_only_proof.old_tree_summaries.clone();
        // Decompress old blooms to sparse indices for bloom-aware verification
        let old_blooms: Vec<Vec<u32>> = bundle
            .digest_only_proof
            .old_tree_blooms
            .iter()
            .map(|cb| decompress_to_indices(cb, M, K, LAM).unwrap())
            .collect();

        group.bench_function(format!("{label}_digest_only"), |b| {
            b.iter(|| {
                black_box(verify_digest_only_proof(
                    &bundle.old_root,
                    &bundle.new_root,
                    &bundle.digest_only_proof,
                    M, K, LAM,
                    bundle.epoch,
                ))
            });
        });

        group.bench_function(format!("{label}_bloom_aware"), |b| {
            b.iter(|| {
                black_box(verify_bloom_aware_proof(
                    &old_sums,
                    &old_blooms,
                    &bundle.new_root,
                    &bundle.bloom_aware_proof,
                    M, K, LAM,
                    bundle.epoch,
                ))
            });
        });
    }
    group.finish();
}

fn bench_verify_latest(c: &mut Criterion) {
    let mut group = c.benchmark_group("verify_latest");
    group.sample_size(50);

    for &n in &[256usize, 1024usize] {
        let mut forest = FMNForest::with_evict(M, K, LAM);
        for i in 0..n {
            forest.append(&key(i), &pubkey(i));
        }
        let target_key = key(0);
        let proof = forest.prove_latest(&target_key, 0).unwrap();
        let tree_roots: Vec<[u8; 32]> = forest.roots.iter().map(|r| r.hash).collect();
        let total_leaves = forest.n_leaves as u64;

        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| black_box(FMNForest::verify_latest(&proof, &tree_roots, total_leaves, M, K, LAM)));
        });
    }
    group.finish();
}

fn bench_sequential_epoch_client(c: &mut Criterion) {
    const EPOCH_SIZE: usize = 64;
    const N_EPOCHS: usize = 16;

    c.bench_function("sequential_epoch_client_16x64", |b| {
        b.iter_batched(
            || {
                // Pre-build all bundles so timing is just verification
                let mut srv = KTServer::new(M, K, LAM);
                let bundles: Vec<_> = (0..N_EPOCHS)
                    .map(|ep| {
                        let entries: Vec<(String, Vec<u8>)> = (0..EPOCH_SIZE)
                            .map(|i| (kt_key(ep * EPOCH_SIZE + i), kt_pubkey(ep * EPOCH_SIZE + i)))
                            .collect();
                        let refs: Vec<(&str, &[u8])> =
                            entries.iter().map(|(k, v)| (k.as_str(), v.as_slice())).collect();
                        srv.add_epoch(&refs)
                    })
                    .collect();
                bundles
            },
            |bundles| {
                let mut client = KTClient::new(M, K, LAM);
                for bundle in &bundles {
                    black_box(client.update_from_epoch(bundle));
                }
                black_box(client.current_root)
            },
            BatchSize::LargeInput,
        );
    });
}

// ---------------------------------------------------------------------------
// Criterion groups
// ---------------------------------------------------------------------------

criterion_group!(
    benches_build,
    bench_build_with_eviction,
    bench_build_without_eviction,
    bench_bulk_add_with_eviction,
    bench_bulk_add_without_eviction,
);

criterion_group!(
    benches_lookup,
    bench_membership_prove,
    bench_membership_verify,
    bench_membership_after_full_eviction,
    bench_nonmembership_prove,
    bench_nonmembership_verify,
);

criterion_group!(
    benches_merge,
    bench_bulk_merge,
    bench_repeated_epoch_additions,
);

criterion_group!(
    benches_verify,
    bench_verify_epoch_consistency,
    bench_verify_membership,
    bench_verify_nonmembership,
    bench_verify_latest,
    bench_sequential_epoch_client,
);

criterion_group!(benches_sizes, bench_proof_sizes, bench_proof_size_distributions);

// ---------------------------------------------------------------------------
// Section 7: Fixture-based proof benchmarks
//
// The setup closure loads a pre-serialized forest from rust/fixtures/.
// If the fixture does not exist it is generated on first call (lazy, once per
// bench run).  Subsequent calls read from the OS page cache and are fast.
//
// Criterion's iter_batched with BatchSize::LargeInput excludes the setup
// closure from timing, so only the prove_* call is measured.
//
// Run `cargo run --bin gen_fixtures --release` to pre-populate fixtures
// before benchmarking.  Leaf counts are non-powers-of-2 to exercise
// multi-tree (MMR) forests.
// ---------------------------------------------------------------------------

fn fixture_dir() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures"))
}

/// Generate and save a fixture if it doesn't already exist.
fn ensure_fixture(n: usize, evicted: bool) {
    let tag = if evicted { "evicted" } else { "full" };
    let path = fixture_dir().join(format!("forest_{}_{}.fmnf", n, tag));
    if path.exists() {
        return;
    }
    eprintln!("[bench fixture] generating n={n} evicted={evicted} …");
    let items: Vec<(Vec<u8>, Vec<u8>)> = (0..n).map(|i| (key(i), pubkey(i))).collect();
    let mut f = if evicted {
        FMNForest::with_evict(M, K, LAM)
    } else {
        FMNForest::new(M, K, LAM)
    };
    f.bulk_add(items);
    if evicted {
        f.evict_internal_blooms();
    }
    std::fs::create_dir_all(fixture_dir()).expect("create fixture dir");
    f.save_to_file(&path).expect("save fixture");
    eprintln!("[bench fixture] done → {}", path.display());
}

fn load_fixture(n: usize, evicted: bool) -> FMNForest {
    let tag = if evicted { "evicted" } else { "full" };
    let path = fixture_dir().join(format!("forest_{}_{}.fmnf", n, tag));
    FMNForest::load_from_file(&path)
        .unwrap_or_else(|e| panic!("load_fixture({n}, {evicted}): {e}"))
}

fn bench_fixture_membership_prove(c: &mut Criterion) {
    let mut group = c.benchmark_group("fixture_membership_prove");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    // 1K, 8K, 30K leaves — all non-powers-of-2, multi-tree MMR forests.
    for n in [1000usize, 8000, 30000, 49151, 65582, 115011] {
        ensure_fixture(n, true);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter_batched(
                || {
                    let f = load_fixture(n, true);
                    let idx = rand::thread_rng().gen_range(0..n);
                    (f, idx)
                },
                |(mut f, idx)| {
                    let (ti, li) = f.locate_by_global_index(idx).unwrap();
                    let lk = key(idx);
                    let lv = pubkey(idx);
                    black_box(f.prove_membership_by_index(ti, li, &lk, &lv).unwrap())
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn bench_fixture_nonmembership_prove(c: &mut Criterion) {
    let mut group = c.benchmark_group("fixture_nonmembership_prove");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    for n in [1000usize, 8000, 30000, 49151, 65582, 115011] {
        ensure_fixture(n, true);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter_batched(
                || load_fixture(n, true),
                |mut f| {
                    black_box(f.prove_nonmembership(b"this-key-is-never-inserted").unwrap())
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn bench_fixture_latest_prove(c: &mut Criterion) {
    let mut group = c.benchmark_group("fixture_latest_prove");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    for n in [1000usize, 8000, 30000, 49151, 65582, 115011] {
        ensure_fixture(n, true);
        let target_key = key(0);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter_batched(
                || load_fixture(n, true),
                |mut f| black_box(f.prove_latest(&target_key, 0).unwrap()),
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Section 8: Fixture-based verification benchmarks
//
// Complements Section 7 (prove) — here we time only verification at scale.
// The setup closure generates the proof; only verify_* is timed.
// ---------------------------------------------------------------------------

fn bench_fixture_membership_verify(c: &mut Criterion) {
    let mut group = c.benchmark_group("fixture_membership_verify");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    for n in [1000usize, 8000, 30000, 49151, 65582, 115011] {
        ensure_fixture(n, true);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter_batched(
                || {
                    let mut f = load_fixture(n, true);
                    let idx = rand::thread_rng().gen_range(0..n);
                    let lk = key(idx);
                    let lv = pubkey(idx);
                    let (ti, li) = f.locate_by_global_index(idx).unwrap();
                    let proof = f.prove_membership_by_index(ti, li, &lk, &lv).unwrap();
                    let tree_root = f.roots[proof.tree_index as usize].hash;
                    (proof, tree_root)
                },
                |(proof, tree_root)| {
                    black_box(FMNForest::verify_membership(&proof, &tree_root, M, K, LAM))
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn bench_fixture_nonmembership_verify(c: &mut Criterion) {
    let mut group = c.benchmark_group("fixture_nonmembership_verify");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    for n in [1000usize, 8000, 30000, 49151, 65582, 115011] {
        ensure_fixture(n, true);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter_batched(
                || {
                    let mut f = load_fixture(n, true);
                    let proof = f.prove_nonmembership(b"this-key-is-never-inserted").unwrap();
                    let tree_roots: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
                    (f, proof, tree_roots)
                },
                |(mut f, proof, _tree_roots)| {
                    black_box(f.verify_nonmembership(&proof, M, K, LAM))
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn bench_fixture_latest_verify(c: &mut Criterion) {
    let mut group = c.benchmark_group("fixture_latest_verify");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    for n in [1000usize, 8000, 30000, 49151, 65582, 115011] {
        ensure_fixture(n, true);
        let target_key = key(0);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter_batched(
                || {
                    let mut f = load_fixture(n, true);
                    let proof = f.prove_latest(&target_key, 0).unwrap();
                    let tree_roots: Vec<[u8; 32]> = f.roots.iter().map(|r| r.hash).collect();
                    let total_leaves = f.n_leaves as u64;
                    (proof, tree_roots, total_leaves)
                },
                |(proof, tree_roots, total_leaves)| {
                    black_box(FMNForest::verify_latest(&proof, &tree_roots, total_leaves, M, K, LAM))
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Section 9: Epoch merge proof benchmarks (size + verification)
//
// Uses fixture pairs to construct epoch extension proofs at scale.
// "epoch" fixtures have non-overlapping keys (offset = 200_000) so the
// merge is realistic.
// ---------------------------------------------------------------------------

/// Key offset for epoch fixtures — must match gen_fixtures.rs.
const EPOCH_KEY_OFFSET: usize = 500_000;

fn ensure_epoch_fixture(n: usize) {
    let path = fixture_dir().join(format!("epoch_{n}_evicted.fmnf"));
    if path.exists() {
        return;
    }
    eprintln!("[bench fixture] generating epoch n={n} …");
    let items: Vec<(Vec<u8>, Vec<u8>)> = (0..n)
        .map(|i| (key(EPOCH_KEY_OFFSET + i), pubkey(EPOCH_KEY_OFFSET + i)))
        .collect();
    let mut f = FMNForest::with_evict(M, K, LAM);
    f.bulk_add(items);
    f.evict_internal_blooms();
    std::fs::create_dir_all(fixture_dir()).expect("create fixture dir");
    f.save_to_file(&path).expect("save epoch fixture");
    eprintln!("[bench fixture] done → {}", path.display());
}

fn load_epoch_fixture(n: usize) -> FMNForest {
    let path = fixture_dir().join(format!("epoch_{n}_evicted.fmnf"));
    FMNForest::load_from_file(&path)
        .unwrap_or_else(|e| panic!("load_epoch_fixture({n}): {e}"))
}

/// Size in bytes of a TreeSummary: tree_hash(32) + bloom_root(32) + epoch(8) + size(4)
const TREE_SUMMARY_SIZE: usize = 76;

fn epoch_proof_size(proof: &DigestOnlyExtensionProof) -> usize {
    proof.old_tree_summaries.len() * TREE_SUMMARY_SIZE
        + proof.new_tree_summaries.len() * TREE_SUMMARY_SIZE
        + proof.old_tree_blooms.iter().map(|cb| 5 + cb.data.len()).sum::<usize>()
        + proof.new_tree_blooms.iter().map(|cb| 5 + cb.data.len()).sum::<usize>()
}

fn bloom_aware_proof_size(proof: &BloomAwareExtensionProof) -> usize {
    proof.new_tree_summaries.len() * TREE_SUMMARY_SIZE
        + proof.new_tree_blooms.iter().map(|cb| 5 + cb.data.len()).sum::<usize>()
}

/// Helper: construct epoch extension proofs from two fixture forests.
///
/// Returns (old_root, new_root, digest_only_proof, bloom_aware_proof, old_tree_summaries, old_tree_blooms, epoch).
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
    use merkle_bloom::proofs::CompressedBloom;

    let algo = CompressionAlgo::Bz2;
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

    // Extract and compress old tree blooms before merge
    let old_tree_blooms: Vec<CompressedBloom> = old_forest
        .roots
        .iter()
        .map(|r| {
            let bloom = r.get_bloom(M, K, LAM);
            CompressedBloom {
                algo,
                data: merkle_bloom::fmn::compress_bloom(bloom.raw_bytes(), algo),
            }
        })
        .collect();
    let old_blooms_full: Vec<Vec<u32>> = old_forest
        .roots
        .iter()
        .map(|r| r.get_bloom(M, K, LAM).to_sparse())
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

    // Extract and compress new tree blooms
    let new_tree_blooms: Vec<CompressedBloom> = epoch_forest
        .roots
        .iter()
        .map(|r| {
            let bloom = r.get_bloom(M, K, LAM);
            CompressedBloom {
                algo,
                data: merkle_bloom::fmn::compress_bloom(bloom.raw_bytes(), algo),
            }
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
    (old_root, new_root, digest_only, bloom_aware, old_tree_summaries, old_blooms_full, epoch)
}

fn bench_epoch_merge_proof_sizes(c: &mut Criterion) {
    let mut group = c.benchmark_group("epoch_merge_proof_sizes");
    group.sample_size(10);

    let cases: &[(usize, usize)] = &[
        (1000, 1000),
        (8000, 1000),
        (8000, 8000),
        (30000, 1000),
        (30000, 8000),
        (30000, 30000),
    ];

    eprintln!();
    eprintln!("  === Epoch Merge Proof Sizes ===");
    eprintln!("  {:>10} {:>10} {:>14} {:>14}",
        "old_n", "new_n", "digest_only", "bloom_aware");
    eprintln!("  {}", "-".repeat(58));

    for &(old_n, new_n) in cases {
        ensure_fixture(old_n, true);
        ensure_epoch_fixture(new_n);

        let mut old_forest = load_fixture(old_n, true);
        let epoch_forest = load_epoch_fixture(new_n);
        let (_, _, digest_only, bloom_aware, _, _, _) =
            build_epoch_proofs(&mut old_forest, &epoch_forest);

        let do_size = epoch_proof_size(&digest_only);
        let ba_size = bloom_aware_proof_size(&bloom_aware);

        eprintln!("  {:>10} {:>10} {:>12} B {:>12} B",
            old_n, new_n, do_size, ba_size);

        let label = format!("old={old_n}_new={new_n}");
        group.bench_function(format!("{label}_construct"), |b| {
            b.iter_batched(
                || {
                    let old = load_fixture(old_n, true);
                    let epoch = load_epoch_fixture(new_n);
                    (old, epoch)
                },
                |(mut old, epoch)| {
                    black_box(build_epoch_proofs(&mut old, &epoch))
                },
                BatchSize::LargeInput,
            );
        });
    }

    eprintln!("  {}", "=".repeat(66));
    eprintln!();
    group.finish();
}

fn bench_fixture_epoch_merge_verify(c: &mut Criterion) {
    let mut group = c.benchmark_group("fixture_epoch_merge_verify");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(20));

    let cases: &[(usize, usize)] = &[
        (1000, 1000),
        (8000, 1000),
        (8000, 8000),
        (30000, 1000),
        (30000, 8000),
        (30000, 30000),
        (65582, 65582),
        (115011, 65582)
    ];

    for &(old_n, new_n) in cases {
        ensure_fixture(old_n, true);
        ensure_epoch_fixture(new_n);

        let label = format!("old={old_n}_new={new_n}");

        // Pre-build proofs for verification benchmarking
        let mut old_forest = load_fixture(old_n, true);
        let epoch_forest = load_epoch_fixture(new_n);
        let (old_root, new_root, digest_only, bloom_aware, old_sums, old_blooms, epoch) =
            build_epoch_proofs(&mut old_forest, &epoch_forest);

        group.bench_function(format!("{label}_digest_only"), |b| {
            b.iter(|| {
                black_box(verify_digest_only_proof(
                    &old_root,
                    &new_root,
                    &digest_only,
                    M, K, LAM, epoch,
                ))
            });
        });

        group.bench_function(format!("{label}_bloom_aware"), |b| {
            b.iter(|| {
                black_box(verify_bloom_aware_proof(
                    &old_sums,
                    &old_blooms,
                    &new_root,
                    &bloom_aware,
                    M, K, LAM, epoch,
                ))
            });
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Criterion groups
// ---------------------------------------------------------------------------

criterion_group!(
    benches_fixture_prove,
    bench_fixture_membership_prove,
    bench_fixture_nonmembership_prove,
    bench_fixture_latest_prove,
);

criterion_group!(
    benches_fixture_verify,
    bench_fixture_membership_verify,
    bench_fixture_nonmembership_verify,
    bench_fixture_latest_verify,
);

criterion_group!(
    benches_epoch_merge,
    bench_epoch_merge_proof_sizes,
    bench_fixture_epoch_merge_verify,
);

criterion_main!(
    benches_build,
    benches_lookup,
    benches_merge,
    benches_verify,
    benches_sizes,
    benches_fixture_prove,
    benches_fixture_verify,
    benches_epoch_merge,
);
