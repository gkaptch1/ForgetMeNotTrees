//! Compare MerkleBloom stateful epoch proof sizes against WhatsApp Key
//! Transparency proof sizes.
//!
//! Reads WhatsApp epoch data from CSV, computes our proof sizes for equivalent
//! leaf counts, and outputs a comparison CSV.
//!
//! Usage:
//!   cargo run --bin kt_compare --release -- --input data/feb_1_2026.csv [OPTIONS]

use std::collections::HashSet;
use std::env;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

use rayon::prelude::*;

use merkle_bloom::bloom::{bloom_hashes_array, SimpleBloom};
use merkle_bloom::fmn::leaf_digest;
use merkle_bloom::key_transparency::{
    compress_bloom_indices, forest_root_from_summaries, simulate_bulk_merge_with_blooms,
    verify_digest_only_proof, DigestOnlyExtensionProof, OldBloomTrust, TreeSummary,
};
use merkle_bloom::proofs::CompressedBloom;
use merkle_bloom::trie::EntryTrie;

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

    fn entry_key_only(&self, index: u64) -> [u8; 16] {
        let mut buf = [0u8; 12];
        buf[..4].copy_from_slice(b"key\0");
        buf[4..].copy_from_slice(&index.to_be_bytes());
        let key_hash = blake3::keyed_hash(&self.seed, &buf);
        let mut key = [0u8; 16];
        key.copy_from_slice(&key_hash.as_bytes()[..16]);
        key
    }

    fn entry_value(&self, index: u64) -> [u8; 32] {
        let mut buf = [0u8; 12];
        buf[..4].copy_from_slice(b"val\0");
        buf[4..].copy_from_slice(&index.to_be_bytes());
        *blake3::keyed_hash(&self.seed, &buf).as_bytes()
    }
}

// ============================================================================
// Batch slicing
// ============================================================================

/// The epoch's `n_entries` keys sliced into leaves of at most `cap`
/// entries — `cap == 0` means one leaf for the whole batch. Mirrors
/// `fmn::slice_batch`.
fn slice_batch(n_entries: u64, cap: u64) -> Vec<(u64, u64)> {
    let c = if cap == 0 { n_entries } else { cap };
    let c = c.max(1);
    let mut out = Vec::with_capacity(((n_entries + c - 1) / c) as usize);
    let mut lo = 0u64;
    while lo < n_entries {
        let hi = (lo + c).min(n_entries);
        out.push((lo, hi));
        lo = hi;
    }
    out
}

// ============================================================================
// Parallel bloom computation (simplified from virtual_bench.rs)
// ============================================================================

/// Above this many keys, building a dense filter and scanning its bits
/// beats sorting `k · count` positions. Below it the dense path is a trap:
/// it allocates `2^m/8` bytes and walks all `2^m` bits for a slice that
/// may hold a single key, and an epoch at cap 1 has one slice per key.
const DENSE_INDEX_THRESHOLD: u64 = 1 << 16;

fn compute_bloom_indices_par(
    gen: &LeafGen,
    m: u32,
    k: u32,
    lam: u32,
    base: u64,
    count: u64,
) -> Vec<u32> {
    if count < DENSE_INDEX_THRESHOLD {
        let mut idx: Vec<u32> = Vec::with_capacity((count * k as u64) as usize);
        for i in base..base + count {
            let key = gen.entry_key_only(i);
            let positions = bloom_hashes_array::<4>(&key, m, k);
            for &p in &positions[..k as usize] {
                idx.push(p as u32);
            }
        }
        idx.sort_unstable();
        idx.dedup();
        return idx;
    }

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
                    let key = gen.entry_key_only(base + i);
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

/// A leaf summary on the wire: tree_hash + bloom_root + size +
/// n_entries + has_trie_root + trie_root.
const LEAF_SUMMARY_SIZE: usize = 32 + 32 + 4 + 8 + 1 + 32;

/// The epoch's bundle: one summary and one compressed filter per LEAF the
/// epoch adds. At `cap == 0` the whole batch is a single leaf, so the
/// payload is one summary and one filter no matter how many keys the
/// epoch carried.
fn compute_stateful_epoch_proof_size(
    total_keys: u64,
    seed: [u8; 32],
    m: u32,
    k: u32,
    lam: u32,
    cap: u64,
    verify: bool,
    row_epoch: u64,
) -> (usize, Option<f64>) {
    let gen = LeafGen::new(seed);
    let slices = slice_batch(total_keys, cap);
    let n_leaves = slices.len();

    let mut bloom_bytes = 0usize;
    let mut summaries: Vec<TreeSummary> = if verify { Vec::with_capacity(n_leaves) } else { Vec::new() };
    let mut blooms: Vec<CompressedBloom> = if verify { Vec::with_capacity(n_leaves) } else { Vec::new() };
    let mut indices_per_leaf: Vec<Option<Vec<u32>>> =
        if verify { Vec::with_capacity(n_leaves) } else { Vec::new() };
    // Every summary here is a LEAF, which always carries a filter; the
    // grid only matters for the carries the auditor replays above them.
    let bucket_leaves = merkle_bloom::store::DEFAULT_BUCKET_LEAVES;

    for &(lo, hi) in &slices {
        let indices = compute_bloom_indices_par(&gen, m, k, lam, lo, hi - lo);
        let compressed = compress_bloom_indices(&indices, m);
        bloom_bytes += 1 + 4 + compressed.data.len();

        if verify {
            let bloom_root = SimpleBloom::merkleize_sparse(&indices, m, k, lam);
            // A real leaf summary: the trie root over this slice's
            // entries, and a tree_hash the auditor recomputes from it.
            let entries: Vec<(Vec<u8>, Vec<u8>)> = (lo..hi)
                .map(|i| (gen.entry_key_only(i).to_vec(), gen.entry_value(i).to_vec()))
                .collect();
            let trie_root = EntryTrie::build(entries)
                .expect("derived batch labels are distinct")
                .root();
            let n_entries = hi - lo;
            summaries.push(TreeSummary {
                tree_hash: leaf_digest(&trie_root, &bloom_root, n_entries as u32),
                bloom_root: Some(bloom_root),
                size: 1,
                n_entries,
                trie_root: Some(trie_root),
            });
            blooms.push(compressed);
            indices_per_leaf.push(Some(indices));
        }
    }

    let bytes = n_leaves * LEAF_SUMMARY_SIZE + bloom_bytes;

    let verify_ms = if verify {
        // The client holds the previous root and receives this epoch's
        // leaves: the auditor recomputes each leaf digest, replays the
        // batch's own carries, and merges the result.
        let old_summaries: Vec<TreeSummary> = Vec::new();
        // The head folds in the running filter over the open bucket, which
        // for an empty old forest is the empty one.
        let old_running = merkle_bloom::key_transparency::empty_running_root(m, k, lam);
        let old_root = forest_root_from_summaries(&old_summaries, &old_running);
        let new_root = {
            let (final_summaries, merged, _closed) = simulate_bulk_merge_with_blooms(
                &old_summaries,
                &[],
                &summaries,
                &merkle_bloom::key_transparency::pending_from_sparse_lists(
                    &indices_per_leaf, m, k, lam,
                ),
                m, k, lam, bucket_leaves, OldBloomTrust::Untrusted,
            )
            .expect("the bench's own leaf summaries must audit");
            let running = merkle_bloom::key_transparency::running_root_from_roots(
                final_summaries.iter().zip(merged.iter()).map(|(ts, b)| (ts.size, b.as_slice(&[]))),
                m,
                k,
                lam,
                bucket_leaves,
            )
            .expect("every in-bucket root came back with its list");
            forest_root_from_summaries(&final_summaries, &running)
        };
        let proof = DigestOnlyExtensionProof {
            old_tree_summaries: old_summaries,
            old_tree_blooms: Vec::new(),
            new_tree_summaries: summaries,
            new_tree_blooms: blooms,
        };
        let t0 = Instant::now();
        let result = verify_digest_only_proof(
            &old_root, &new_root, &proof, m, k, lam, bucket_leaves,
        );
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
    // m = 30 is the operating point: nothing above bucket height carries a
    // filter, so the auditor's budget goes to the in-bucket ones.
    let mut m: u32 = 30;
    let mut k: u32 = 2;
    let mut lam: u32 = 256;
    let mut trials: usize = 5;
    let mut base_seed: u64 = 42;
    let mut verify: bool = false;
    // One leaf per epoch batch — the scheme's natural mode, and the
    // store's own default. Cap 1 is the worst possible setting for THIS
    // benchmark: an epoch bundle carries one 117-byte summary and one
    // filter per LEAF, so cap 1 pays that per KEY and inflates the
    // payload ~35x.
    let mut max_entries_per_leaf: u64 = 0;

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
            "--max-entries-per-leaf" => {
                i += 1;
                max_entries_per_leaf = args[i].parse().unwrap();
            }
            "--help" | "-h" => {
                eprintln!("Usage: kt_compare --input <csv> [OPTIONS]");
                eprintln!("  --input <path>     Input WhatsApp CSV (required)");
                eprintln!("  --output <path>    Output CSV (default: stdout)");
                eprintln!("  --m 30             Bloom filter m parameter (default: the operating point)");
                eprintln!("  --k 2              Bloom filter k parameter");
                eprintln!("  --lam 256          Bloom chunk size");
                eprintln!("  --trials 5         Trials per row");
                eprintln!("  --seed 42          Base PRF seed");
                eprintln!("  --max-entries-per-leaf 0  Entries per FMN leaf (0 = one leaf per epoch,");
                eprintln!("                            the default; the payload is per LEAF, so a");
                eprintln!("                            cap of 1 pays a summary + filter per KEY)");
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
        "Loaded {} rows from {} (m={}, k={}, lam={}, trials={}, cap={}, verify={})",
        rows.len(),
        input_path,
        m,
        k,
        lam,
        trials,
        max_entries_per_leaf,
        verify
    );

    // The cap decides this benchmark's headline number, so it is a column:
    // a CSV says which cap produced it.
    const HEADER: &str =
        "epoch,total_keys,whatsapp_proof_kb,our_proof_kb,verify_ms,entries_per_leaf";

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
                    total_keys, seed, m, k, lam, max_entries_per_leaf, verify, row.epoch,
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
            "{},{},{:.1},{:.1},{},{}",
            row.epoch, total_keys, row.proof_size_kb, our_kb, verify_field,
            max_entries_per_leaf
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
