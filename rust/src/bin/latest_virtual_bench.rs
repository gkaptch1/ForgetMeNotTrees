//! Driver for the fresh latest-proof virtual benchmark.
//!
//! Stage 1: precompute slot blooms (parallel, one-time).
//! Stage 2 (per epoch): build small_subtree cache for the epoch's probes.
//! Stage 3 (per epoch): generate one LatestProof per probe in parallel,
//!   verify through `verify_latest`, append a CSV row per probe, fsync.
//! On restart, parse the existing CSV and skip epochs whose 20 rows are
//! already present.

// Use jemalloc instead of glibc malloc. Per-thread arena subheap accumulation
// in glibc was driving RSS up by ~50 GiB during sweeps even though the working
// set is bounded; jemalloc returns freed pages to the kernel aggressively.
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

use merkle_bloom::virtual_latest::deep_cache::DeepCache;
use merkle_bloom::virtual_latest::forest::VForest;
use merkle_bloom::virtual_latest::precompute::PrecompTable;
use merkle_bloom::virtual_latest::prover::{generate_latest_proof, OrCache, ProbeResult};
use merkle_bloom::virtual_latest::small_subtree::SmallCache;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashSet;
use std::env;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Read resident-set size in GiB from `/proc/self/status`. Returns 0.0 on
/// non-Linux or any read error — purely diagnostic.
fn rss_gib() -> f64 {
    let status = match std::fs::read_to_string("/proc/self/status") {
        Ok(s) => s,
        Err(_) => return 0.0,
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            // Format: "VmRSS:    12345 kB"
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            return (kb as f64) / (1024.0 * 1024.0);
        }
    }
    0.0
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum SizeSpec {
    Int(u64),
    Str(String),
}

impl SizeSpec {
    fn to_u64(&self) -> u64 {
        match self {
            SizeSpec::Int(n) => *n,
            SizeSpec::Str(s) => parse_size_spec(s),
        }
    }
}

fn parse_size_spec(s: &str) -> u64 {
    let s = s.trim();
    if let Some(stripped) = s.strip_suffix("-1") {
        parse_size_spec(stripped) - 1
    } else if let Some(idx) = s.find('^') {
        let base: u64 = s[..idx].parse().expect("size base");
        let exp: u32 = s[idx + 1..].parse().expect("size exponent");
        base.pow(exp)
    } else {
        s.parse().expect("size literal")
    }
}

#[derive(Debug, Clone, Deserialize)]
struct SuiteConfig {
    name: String,
    n: SizeSpec,
    m: u32,
    k: u32,
    lam: u32,
    leaves_per_epoch: u64,
    sweep_epochs: u64,
    probes: u32,
    seed: u64,
    /// Opt-in DeepCache layers. Empty (default) means no DeepCache — the
    /// per-epoch SmallCache builds blooms from leaves as before, byte-
    /// for-byte identical to historical runs.
    ///
    /// When non-empty, each value is a subtree leaf-count log2 (e.g.
    /// `[14]` for one layer at 2^14 leaves; `[14, 8]` for two stacked
    /// layers). The cache is precomputed once at suite start and used
    /// across all epochs.
    #[serde(default)]
    deep_cache_leaf_log2: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize)]
struct SuiteFile {
    csv: String,
    suites: Vec<SuiteConfig>,
}

const CSV_HEADER: &str =
    "suite,m,k,lam,n,leaves_per_epoch,epoch_idx,probe_idx,gpos_target,entry_epoch,entry_tree_idx,leaves_since,proof_bytes,membership_bytes,absence_script_bytes,tag_descend,tag_epoch,tag_bloom,tag_leaf_reveal,gen_us,verify_us,verify_ok";

fn csv_row(suite_name: &str, vf: &VForest, epoch_idx: u64, probe_idx: u32, r: &ProbeResult) -> String {
    format!(
        "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        suite_name, vf.m, vf.k, vf.lam, vf.n, vf.leaves_per_epoch,
        epoch_idx, probe_idx, r.gpos_target, r.entry_epoch, r.entry_tree_idx,
        r.leaves_since,
        r.proof_bytes, r.membership_bytes, r.absence_script_bytes,
        r.tag_counts.descend, r.tag_counts.epoch, r.tag_counts.bloom, r.tag_counts.leaf_reveal,
        r.gen_us, r.verify_us, if r.verify_ok { 1 } else { 0 },
    )
}

/// Parse the existing CSV (if any) and return the set of completed
/// (suite, m, n, epoch_idx) keys. An epoch is "completed" iff exactly
/// `expected_probes` rows are present. Partial/incomplete epochs are
/// returned in `partial_keys` so the caller can warn and overwrite.
fn read_completed_epochs(
    csv_path: &Path,
    expected_probes: u32,
) -> (HashSet<(String, u32, u64, u64)>, HashSet<(String, u32, u64, u64)>) {
    let mut counts: std::collections::HashMap<(String, u32, u64, u64), u32> =
        std::collections::HashMap::new();
    if !csv_path.exists() {
        return (HashSet::new(), HashSet::new());
    }
    let f = match File::open(csv_path) {
        Ok(f) => f,
        Err(_) => return (HashSet::new(), HashSet::new()),
    };
    let reader = BufReader::new(f);
    for (lineno, line) in reader.lines().enumerate() {
        let line = match line {
            Ok(l) => l,
            Err(_) => continue,
        };
        if lineno == 0 || line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 22 {
            continue; // tolerate truncated/partial lines
        }
        let suite = cols[0].to_string();
        let m: u32 = cols[1].parse().unwrap_or(0);
        let n: u64 = cols[4].parse().unwrap_or(0);
        let epoch_idx: u64 = cols[6].parse().unwrap_or(u64::MAX);
        if epoch_idx == u64::MAX {
            continue;
        }
        *counts.entry((suite, m, n, epoch_idx)).or_insert(0) += 1;
    }
    let mut completed = HashSet::new();
    let mut partial = HashSet::new();
    for (k, v) in counts {
        if v == expected_probes {
            completed.insert(k);
        } else {
            partial.insert(k);
        }
    }
    (completed, partial)
}

fn run_suite(suite: &SuiteConfig, csv_path: &Path) {
    eprintln!(
        "[suite {}] m={} k={} lam={} n={} L={} sweep_epochs={} probes={}",
        suite.name, suite.m, suite.k, suite.lam,
        suite.n.to_u64(), suite.leaves_per_epoch, suite.sweep_epochs, suite.probes,
    );
    let n = suite.n.to_u64();
    let vf = VForest::new(suite.seed, n, suite.m, suite.k, suite.lam, suite.leaves_per_epoch);

    // Resume.
    let (completed, partial) = read_completed_epochs(csv_path, suite.probes);
    if !partial.is_empty() {
        eprintln!(
            "[suite {}] {} partial epoch(s) detected — will be overwritten by re-running",
            suite.name, partial.len()
        );
    }
    let n_epochs = vf.n / vf.leaves_per_epoch;
    let sweep_count = suite.sweep_epochs.min(n_epochs.max(1));

    // Open CSV in append mode; write header if file is empty.
    let need_header = !csv_path.exists() || std::fs::metadata(csv_path).map(|m| m.len() == 0).unwrap_or(true);
    let csv_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(csv_path)
        .unwrap_or_else(|e| panic!("open {} for append: {}", csv_path.display(), e));
    // Resolve and announce the absolute path so it's findable in environments
    // where the working directory differs from where the user expected
    // (SLURM scratch dirs, container mounts, etc).
    let abs_csv = std::fs::canonicalize(csv_path).unwrap_or_else(|_| csv_path.to_path_buf());
    eprintln!("[suite {}] writing CSV to {}", suite.name, abs_csv.display());
    let csv_file = Mutex::new(csv_file);
    if need_header {
        let mut f = csv_file.lock().unwrap();
        writeln!(f, "{}", CSV_HEADER).unwrap();
        f.flush().unwrap();
        f.sync_data().ok();
    }

    // Stage 1.
    let t1 = Instant::now();
    let table = PrecompTable::build(&vf);
    let stage1_secs = t1.elapsed().as_secs_f64();
    eprintln!(
        "[stage 1] d_pre={} slots={} table_ram_gib={:.2} wall={:.1}s",
        table.d_pre, table.slots.len(),
        (table.slots.len() as f64) * (1u64 << vf.m) as f64 / 8.0 / (1024.0 * 1024.0 * 1024.0),
        stage1_secs,
    );

    // Stage 1.5: pre-build the OR-tree. After this returns, every
    // `(gpos_lo, depth)` lookup the prover does at depth >= d_pre is a
    // cache hit — no lazy OR rebuilds during stage 3 (which would have
    // dominated runtime AND blown memory if retained cross-epoch).
    let t1b = Instant::now();
    let or_cache = OrCache::new(table.d_pre, vf.m, vf.k, vf.lam);
    or_cache.prepopulate(&vf, &table);
    let stage1b_secs = t1b.elapsed().as_secs_f64();
    eprintln!(
        "[stage 1.5] or-tree prepopulate wall={:.1}s rss={:.1}GiB",
        stage1b_secs,
        rss_gib(),
    );

    // Stage 1.7 (optional): DeepCache — precomputed EF-compressed blooms
    // at one or more user-configured leaf-counts below d_pre. Replaces
    // most of the per-epoch SmallCache leaf-hash work with cheap OR-
    // merges of cross-epoch EF blobs.
    let deep: Option<Arc<DeepCache>> = if suite.deep_cache_leaf_log2.is_empty() {
        None
    } else {
        let t = Instant::now();
        let dc = DeepCache::build(&vf, &suite.deep_cache_leaf_log2);
        let dc_secs = t.elapsed().as_secs_f64();
        eprintln!(
            "[stage 1.7] DeepCache {:?} slots={} ~bytes_gib={:.2} wall={:.1}s rss={:.1}GiB",
            suite.deep_cache_leaf_log2,
            dc.slot_count(),
            (dc.approx_bytes() as f64) / (1024.0 * 1024.0 * 1024.0),
            dc_secs,
            rss_gib(),
        );
        Some(Arc::new(dc))
    };

    let suite_key = suite.name.clone();
    let mut sweep_count_done = 0u64;
    let mut sweep_count_total = 0u64;

    for sweep_idx in 0..sweep_count {
        // Linear spacing: sweep 0 → epoch 0, sweep (sweep_count-1) → epoch (n_epochs-1).
        let epoch_idx = if sweep_count <= 1 {
            0u64
        } else {
            (sweep_idx * (n_epochs - 1)) / (sweep_count - 1)
        };
        sweep_count_total += 1;
        let key = (suite_key.clone(), suite.m, vf.n, epoch_idx);
        if completed.contains(&key) {
            continue;
        }

        let t_epoch = Instant::now();
        // Sample probes for this epoch.
        let probe_gposes: Vec<u64> = (0..suite.probes)
            .map(|i| vf.probe_target_gpos(epoch_idx, i))
            .collect();

        // Stage 2.
        let t2 = Instant::now();
        let small = SmallCache::build(&vf, deep.clone(), table.d_pre, &probe_gposes);
        let stage2_us = t2.elapsed().as_micros();

        // Stage 3.
        let t3 = Instant::now();
        let results: Vec<ProbeResult> = probe_gposes
            .par_iter()
            .map(|&gp| generate_latest_proof(&vf, &table, &small, &or_cache, gp))
            .collect();
        let stage3_us = t3.elapsed().as_micros();

        // Append all rows for this epoch in one locked write + flush + sync.
        {
            let mut f = csv_file.lock().unwrap();
            for (probe_idx, r) in results.iter().enumerate() {
                writeln!(f, "{}", csv_row(&suite_key, &vf, epoch_idx, probe_idx as u32, r)).unwrap();
            }
            f.flush().unwrap();
            f.sync_data().ok();
        }

        let epoch_secs = t_epoch.elapsed().as_secs_f64();
        let mean_proof_bytes: f64 = results.iter().map(|r| r.proof_bytes as f64).sum::<f64>() / results.len() as f64;
        let mean_descend: f64 = results.iter().map(|r| r.tag_counts.descend as f64).sum::<f64>() / results.len() as f64;
        let mean_bloom: f64 = results.iter().map(|r| r.tag_counts.bloom as f64).sum::<f64>() / results.len() as f64;
        let mean_epoch: f64 = results.iter().map(|r| r.tag_counts.epoch as f64).sum::<f64>() / results.len() as f64;
        eprintln!(
            "[sweep {}/{} epoch={} wall={:.2}s s2={:.0}ms s3={:.0}ms mean_proof={:.0}B mean_tags(D/E/B)={:.1}/{:.1}/{:.1} rss={:.1}GiB]",
            sweep_idx + 1, sweep_count, epoch_idx, epoch_secs,
            stage2_us as f64 / 1000.0, stage3_us as f64 / 1000.0,
            mean_proof_bytes, mean_descend, mean_epoch, mean_bloom,
            rss_gib(),
        );
        sweep_count_done += 1;
    }
    eprintln!(
        "[suite {}] done. {} new epochs, {} total scheduled, {} skipped (resume).",
        suite.name, sweep_count_done, sweep_count_total, sweep_count_total - sweep_count_done,
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: {} <suite.json>", args[0]);
        std::process::exit(2);
    }
    let cfg_path = &args[1];
    let cfg_text = std::fs::read_to_string(cfg_path)
        .unwrap_or_else(|e| panic!("read {}: {}", cfg_path, e));
    let suite_file: SuiteFile = serde_json::from_str(&cfg_text)
        .unwrap_or_else(|e| panic!("parse {}: {}", cfg_path, e));
    let csv_path = Path::new(&suite_file.csv).to_path_buf();
    if let Some(parent) = csv_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).ok();
        }
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    eprintln!("[startup] cwd = {}", cwd.display());
    eprintln!("[startup] csv path (resolved) = {}", cwd.join(&csv_path).display());
    for suite in &suite_file.suites {
        run_suite(suite, &csv_path);
    }
}
