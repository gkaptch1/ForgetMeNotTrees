//! Compare MerkleBloom stateful epoch proof sizes against WhatsApp Key
//! Transparency proof sizes.
//!
//! Reads WhatsApp epoch data from CSV, computes our proof sizes for equivalent
//! leaf counts, and outputs a comparison CSV.
//!
//! Usage:
//!   cargo run --bin kt_compare --release -- --input one_week.csv [OPTIONS]

use std::collections::HashSet;
use std::env;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

use rayon::prelude::*;

use merkle_bloom::bloom::{bloom_hashes_array, SimpleBloom};
use merkle_bloom::key_transparency::{
    compress_bloom_indices, forest_root_from_summaries, verify_digest_only_proof,
    DigestOnlyExtensionProof, TreeSummary,
};
use merkle_bloom::proofs::CompressedBloom;

// ============================================================================
// PRF-based leaf key generation (simplified from virtual_bench.rs)
// ============================================================================

struct LeafGen {
    seed: [u8; 32],
}

impl LeafGen {
    fn new(seed: [u8; 32]) -> Self {
        Self { seed }
    }

    fn leaf_key_only(&self, index: u64) -> [u8; 16] {
        let mut buf = [0u8; 12];
        buf[..4].copy_from_slice(b"key\0");
        buf[4..].copy_from_slice(&index.to_be_bytes());
        let key_hash = blake3::keyed_hash(&self.seed, &buf);
        let mut key = [0u8; 16];
        key.copy_from_slice(&key_hash.as_bytes()[..16]);
        key
    }
}

// ============================================================================
// MMR decomposition
// ============================================================================

fn mmr_tree_sizes(n_leaves: u64) -> Vec<u64> {
    let mut sizes = Vec::new();
    for bit in (0..64).rev() {
        if n_leaves & (1u64 << bit) != 0 {
            sizes.push(1u64 << bit);
        }
    }
    sizes
}

// ============================================================================
// Parallel bloom computation (simplified from virtual_bench.rs)
// ============================================================================

fn compute_bloom_indices_par(
    gen: &LeafGen,
    m: u32,
    k: u32,
    lam: u32,
    base: u64,
    count: u64,
) -> Vec<u32> {
    let chunk_size = 4096u64;
    let n_chunks = (count + chunk_size - 1) / chunk_size;

    let merged: SimpleBloom = (0..n_chunks)
        .into_par_iter()
        .fold(
            || SimpleBloom::new(m, k, lam),
            |mut bloom, c| {
                let start = c * chunk_size;
                let end = (start + chunk_size).min(count);
                for i in start..end {
                    let key = gen.leaf_key_only(base + i);
                    let positions = bloom_hashes_array::<4>(&key, m, k);
                    for &p in &positions[..k as usize] {
                        let idx = p as usize;
                        bloom.bits[idx / 8] |= 1 << (idx % 8);
                    }
                }
                bloom
            },
        )
        .reduce(
            || SimpleBloom::new(m, k, lam),
            |mut a, b| {
                a.combine_or_into(&b);
                a
            },
        );

    let mut indices = Vec::new();
    for (byte_idx, &byte) in merged.bits.iter().enumerate() {
        if byte == 0 {
            continue;
        }
        for bit in 0..8u32 {
            if byte & (1 << bit) != 0 {
                indices.push((byte_idx as u32) * 8 + bit);
            }
        }
    }
    indices
}

// ============================================================================
// Proof size computation
// ============================================================================

const SUMMARY_SIZE: usize = 32 + 32 + 8 + 4; // tree_hash + bloom_root + epoch + size

fn compute_stateful_epoch_proof_size(
    total_keys: u64,
    seed: [u8; 32],
    m: u32,
    k: u32,
    lam: u32,
    verify: bool,
    row_epoch: u64,
) -> (usize, Option<f64>) {
    let gen = LeafGen::new(seed);
    let tree_sizes = mmr_tree_sizes(total_keys);
    let n_trees = tree_sizes.len();

    let mut bloom_bytes = 0usize;
    let mut base = 0u64;
    let mut summaries: Vec<TreeSummary> = if verify { Vec::with_capacity(n_trees) } else { Vec::new() };
    let mut blooms: Vec<CompressedBloom> = if verify { Vec::with_capacity(n_trees) } else { Vec::new() };

    for &sz in &tree_sizes {
        let indices = compute_bloom_indices_par(&gen, m, k, lam, base, sz);
        let compressed = compress_bloom_indices(&indices, m);
        bloom_bytes += 1 + 4 + compressed.data.len();

        if verify {
            let bloom_root = SimpleBloom::merkleize_sparse(&indices, m, k, lam);
            let mut th_input = [0u8; 32 + 8 + 8];
            th_input[..32].copy_from_slice(&seed);
            th_input[32..40].copy_from_slice(&base.to_be_bytes());
            th_input[40..].copy_from_slice(&sz.to_be_bytes());
            let tree_hash = *blake3::hash(&th_input).as_bytes();
            summaries.push(TreeSummary {
                tree_hash,
                bloom_root,
                epoch: row_epoch,
                size: sz as u32,
            });
            blooms.push(compressed);
        }

        base += sz;
    }

    let bytes = n_trees * SUMMARY_SIZE + bloom_bytes;

    let verify_ms = if verify {
        let proof = DigestOnlyExtensionProof {
            old_tree_summaries: summaries,
            old_tree_blooms: blooms,
            new_tree_summaries: Vec::new(),
            new_tree_blooms: Vec::new(),
        };
        let old_root = forest_root_from_summaries(&proof.old_tree_summaries);
        let t0 = Instant::now();
        let result =
            verify_digest_only_proof(&old_root, &old_root, &proof, m, k, lam, row_epoch);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(
            result.is_some(),
            "verify_digest_only_proof rejected proof for epoch {}",
            row_epoch
        );
        Some(elapsed_ms)
    } else {
        None
    };

    (bytes, verify_ms)
}

fn trial_seed(base_seed: u64, trial: usize) -> [u8; 32] {
    let mut input = [0u8; 16];
    input[..8].copy_from_slice(&base_seed.to_be_bytes());
    input[8..16].copy_from_slice(&(trial as u64).to_be_bytes());
    *blake3::hash(&input).as_bytes()
}

// ============================================================================
// CSV parsing
// ============================================================================

struct WhatsAppRow {
    epoch: u64,
    new_keys: u64,
    updated_keys: u64,
    proof_size_kb: f64,
}

fn parse_csv(path: &str) -> Vec<WhatsAppRow> {
    let content = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("Failed to read CSV '{}': {}", path, e));
    let mut rows = Vec::new();
    for line in content.lines().skip(1) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() < 5 {
            continue;
        }
        rows.push(WhatsAppRow {
            epoch: fields[0].parse().unwrap(),
            new_keys: fields[2].parse().unwrap(),
            updated_keys: fields[3].parse().unwrap(),
            proof_size_kb: fields[4].parse().unwrap(),
        });
    }
    rows
}

// ============================================================================
// Main
// ============================================================================

fn main() {
    let args: Vec<String> = env::args().collect();

    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut m: u32 = 27;
    let mut k: u32 = 2;
    let mut lam: u32 = 256;
    let mut trials: usize = 5;
    let mut base_seed: u64 = 42;
    let mut verify: bool = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                i += 1;
                input_path = Some(args[i].clone());
            }
            "--output" => {
                i += 1;
                output_path = Some(args[i].clone());
            }
            "--m" => {
                i += 1;
                m = args[i].parse().unwrap();
            }
            "--k" => {
                i += 1;
                k = args[i].parse().unwrap();
            }
            "--lam" => {
                i += 1;
                lam = args[i].parse().unwrap();
            }
            "--trials" => {
                i += 1;
                trials = args[i].parse().unwrap();
            }
            "--seed" => {
                i += 1;
                base_seed = args[i].parse().unwrap();
            }
            "--verify" => {
                verify = true;
            }
            "--help" | "-h" => {
                eprintln!("Usage: kt_compare --input <csv> [OPTIONS]");
                eprintln!("  --input <path>     Input WhatsApp CSV (required)");
                eprintln!("  --output <path>    Output CSV (default: stdout)");
                eprintln!("  --m 27             Bloom filter m parameter");
                eprintln!("  --k 2              Bloom filter k parameter");
                eprintln!("  --lam 256          Bloom chunk size");
                eprintln!("  --trials 5         Trials per row");
                eprintln!("  --seed 42          Base PRF seed");
                eprintln!("  --verify           Call verify_digest_only_proof on each row");
                return;
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let input_path = input_path.unwrap_or_else(|| {
        eprintln!("Error: --input is required");
        std::process::exit(1);
    });

    let rows = parse_csv(&input_path);
    eprintln!(
        "Loaded {} rows from {} (m={}, k={}, lam={}, trials={}, verify={})",
        rows.len(),
        input_path,
        m,
        k,
        lam,
        trials,
        verify
    );

    const HEADER: &str = "epoch,total_keys,whatsapp_proof_kb,our_proof_kb,verify_ms";

    // Resume support: read completed epochs from existing output file
    let mut completed: HashSet<u64> = HashSet::new();
    let mut out: Box<dyn Write> = if let Some(ref path) = output_path {
        let p = std::path::Path::new(path);
        if p.exists() {
            let contents = std::fs::read_to_string(p).expect("Failed to read existing output CSV");
            let header = contents.lines().next().map(|s| s.trim()).unwrap_or("");
            if header != HEADER {
                panic!(
                    "Output file '{}' has schema '{}'; expected '{}'. Delete it or pick a new --output.",
                    path, header, HEADER
                );
            }
            for line in contents.lines().skip(1) {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if let Some(epoch_str) = line.split(',').next() {
                    if let Ok(epoch) = epoch_str.parse::<u64>() {
                        completed.insert(epoch);
                    }
                }
            }
            if !completed.is_empty() {
                eprintln!("Resuming: {} completed epochs found in {}", completed.len(), path);
            }
            Box::new(
                std::fs::OpenOptions::new()
                    .append(true)
                    .open(p)
                    .expect("Failed to open output CSV for append"),
            )
        } else {
            let mut f = File::create(p).unwrap_or_else(|e| {
                panic!("Failed to create output file '{}': {}", path, e)
            });
            writeln!(f, "{}", HEADER).unwrap();
            f.flush().unwrap();
            Box::new(f)
        }
    } else {
        let mut stdout = std::io::stdout().lock();
        writeln!(stdout, "{}", HEADER).unwrap();
        Box::new(stdout)
    };

    let total_rows = rows.len();
    let mut processed = 0usize;

    for (row_idx, row) in rows.iter().enumerate() {
        if completed.contains(&row.epoch) {
            continue;
        }

        let total_keys = row.new_keys + row.updated_keys;

        let (our_kb, verify_ms_avg) = if total_keys == 0 {
            (0.0, if verify { Some(0.0) } else { None })
        } else {
            let mut total_bytes: usize = 0;
            let mut total_verify_ms: f64 = 0.0;
            for t in 0..trials {
                let seed = trial_seed(base_seed, t);
                let (bytes, vm) = compute_stateful_epoch_proof_size(
                    total_keys, seed, m, k, lam, verify, row.epoch,
                );
                total_bytes += bytes;
                if let Some(v) = vm {
                    total_verify_ms += v;
                }
            }
            let our_kb = total_bytes as f64 / trials as f64 / 1024.0;
            let verify_ms_avg = if verify {
                Some(total_verify_ms / trials as f64)
            } else {
                None
            };
            (our_kb, verify_ms_avg)
        };

        let verify_field = match verify_ms_avg {
            Some(v) => format!("{:.3}", v),
            None => String::new(),
        };

        writeln!(
            out,
            "{},{},{:.1},{:.1},{}",
            row.epoch, total_keys, row.proof_size_kb, our_kb, verify_field
        )
        .unwrap();
        out.flush().unwrap();

        processed += 1;
        if processed % 100 == 0 || row_idx + 1 == total_rows {
            let vm_str = match verify_ms_avg {
                Some(v) => format!(" verify={:.2}ms", v),
                None => String::new(),
            };
            eprintln!(
                "[{}/{}] epoch={} total_keys={} whatsapp={:.1}KB ours={:.1}KB{}",
                row_idx + 1,
                total_rows,
                row.epoch,
                total_keys,
                row.proof_size_kb,
                our_kb,
                vm_str
            );
        }
    }

    if let Some(ref path) = output_path {
        eprintln!("Done. {} new rows written to {}", processed, path);
    }
}
