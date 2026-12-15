//! `fmn_loadgen` — the FMN load driver.
//!
//! Drives realistic traffic at a key-transparency deployment and reports
//! latency percentiles and **req/s/core**, either in-process (linking the
//! service layer, no HTTP in the way — the mode the per-core numbers come
//! from) or over HTTP against a running `fmn_server`.
//!
//! ```text
//! # in-process, WhatsApp trace replay time-compressed to 1s epochs
//! fmn_loadgen in-process --dir ./store --m 22 --bucket-leaves 16 \
//!     --min-meta-level 0 --trie-top-depth 4 --tiers full:0:4:5 \
//!     --update-mode trace:data/feb_1_2026.csv --tick-ms 1000 \
//!     --closed-workers 4 --secs 60 --verify-fraction 0.01 --csv run.csv
//!
//! # HTTP loopback, open-loop at an offered rate
//! fmn_loadgen http --server http://127.0.0.1:8080 --tick-ms 0 \
//!     --closed-workers 0 --lookup-rate 200 --monitor-rate 50 --secs 30
//!
//! # adversarial worst case: oldest labels only
//! fmn_loadgen in-process --dir ./store --lookup-mix oldest:0.01 --secs 30
//!
//! # headless benchmark matrix: no HTTP, one store, scaling table
//! fmn_loadgen sweep --dir ./store --m 30 --min-meta-level 0 --tiers design \
//!     --trie-top-depth 10 --bucket-leaves 16384 \
//!     --existing-labels 2147483648 --warmup-labels 0 --secs 60 \
//!     --workers 1,2,4,8,16 --mixes recent:8,uniform,oldest:0.01 --csv sweep.csv
//! ```
//!
//! `sweep` is the mode for machines where binding a port is awkward: it
//! never touches the network, opens the store once, and runs every
//! (worker count x label mix) combination against it, printing the
//! scaling ratio against the first worker count (the target is
//! >=0.8x linear) alongside the per-combination percentiles.
//!
//! Every knob is also settable from a JSON config (`--config run.json`,
//! CLI flags override); `--print-config` dumps the effective settings so
//! a run can be reproduced exactly.

use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use merkle_bloom::loadgen::driver::{self, Backend, Http, InProcess, RunConfig};
use merkle_bloom::loadgen::stats::{rss_bytes, Op};
use merkle_bloom::loadgen::{RunLabel, RunStats};
use merkle_bloom::server::KtService;
use merkle_bloom::store::{ArtifactCacheCounters, LabelIndexMode, StoreConfig, TierPolicy};

#[global_allocator]
static ALLOC: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[derive(Parser, Debug)]
#[command(name = "fmn_loadgen", about = "FMN key-transparency load driver")]
struct Args {
    #[command(subcommand)]
    mode: Mode,

    /// JSON file with a full [`RunConfig`]; CLI flags below override it.
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Print the effective configuration and exit.
    #[arg(long, global = true)]
    print_config: bool,
    /// Append the run's CSV rows to this file (header written once).
    #[arg(long, global = true)]
    csv: Option<PathBuf>,
    /// Name recorded in the CSV's first column.
    #[arg(long, global = true, default_value = "run")]
    name: String,

    // ---- run shape -------------------------------------------------
    #[arg(long, global = true)]
    seed: Option<u64>,
    /// Measured phase, seconds.
    #[arg(long = "secs", global = true)]
    duration_secs: Option<u64>,
    /// Labels registered before measuring.
    #[arg(long, global = true)]
    warmup_labels: Option<u64>,
    /// Labels an earlier run (same seed) already put in this store —
    /// queryable without re-registering, for repeat experiments.
    #[arg(long, global = true)]
    existing_labels: Option<u64>,
    #[arg(long, global = true)]
    warmup_batch: Option<u64>,
    /// Epoch tick in milliseconds (0 = no update stream). 30000 is the
    /// design point; smaller values time-compress the load.
    #[arg(long, global = true)]
    tick_ms: Option<u64>,

    // ---- update stream ---------------------------------------------
    /// `synthetic` or `trace:<csv path>`.
    #[arg(long, global = true)]
    update_mode: Option<String>,
    #[arg(long, global = true)]
    ops_per_epoch: Option<u64>,
    #[arg(long, global = true)]
    update_fraction: Option<f64>,
    /// Which existing labels get updated, e.g. `recent:4=0.7,uniform=0.3`.
    #[arg(long, global = true)]
    update_target: Option<String>,

    // ---- query stream ----------------------------------------------
    /// Closed-loop workers (0 = open loop with the rates below).
    #[arg(long, global = true)]
    closed_workers: Option<usize>,
    #[arg(long, global = true)]
    lookup_rate: Option<f64>,
    #[arg(long, global = true)]
    monitor_rate: Option<f64>,
    #[arg(long, global = true)]
    open_workers: Option<usize>,
    /// Closed-loop share of lookups (rest are monitoring).
    #[arg(long, global = true)]
    lookup_share: Option<f64>,
    /// Label mix, e.g. `recent:4=0.9,uniform=0.09,oldest:0.01=0.01`.
    #[arg(long, global = true)]
    lookup_mix: Option<String>,
    #[arg(long, global = true)]
    monitor_mix: Option<String>,
    /// `last-epoch` | `last-day` | `last-week` | `since-insert` |
    /// `genesis` | `uniform` (a fresh draw from [0, head) per request —
    /// sweeps the whole window-size curve in one cell). `since` is a
    /// 0-based leaf position, inclusive; every bound verifies without a
    /// ledger.
    #[arg(long, global = true)]
    since_policy: Option<String>,
    /// Fraction of responses verified (1.0 = all, as in soak runs).
    #[arg(long, global = true)]
    verify_fraction: Option<f64>,
    /// Directory for the auditor's durable audited state (fmn_client's
    /// state.bin). The chain audit resumes from it instead of genesis —
    /// what keeps back-to-back soak segments from re-auditing the whole
    /// build's epoch chain at every segment start.
    #[arg(long, global = true)]
    auditor_state: Option<PathBuf>,
    /// Adopt the server's claimed head instead of auditing the chain to it
    /// (trust on first use). Answers are verified against the adopted
    /// summaries exactly as under a full audit; what is given up is detecting a head no
    /// legitimate epoch chain could have produced. Startup stops scaling
    /// with epoch count — at 2^31 the genesis walk is HOURS on one core
    /// before the first request can be checked (measured: still running
    /// at 2h, ~3h projected). Mutually exclusive with `--auditor-state`:
    /// a state file must only ever mean audited.
    #[arg(long, global = true, conflicts_with = "auditor_state")]
    auditor_bootstrap: bool,
    /// Disable the per-label ledger (huge runs; `since-insert` then
    /// falls back to genesis and values are not cross-checked).
    #[arg(long, global = true)]
    no_ledger: bool,
    /// Seed the query draws separately from `--seed`. `--seed` keys the
    /// PRF label space and must match the store's build seed (a different
    /// value asks for labels that exist in no store); this varies WHICH
    /// labels get drawn and the randomized since bounds. Give each
    /// repeated run a fresh value when measuring steady state — replaying
    /// one stream against the caches it just populated measures
    /// re-serving, not serving. Omit for the default: draws follow
    /// `--seed`, and identical invocations replay identical streams
    /// (the controlled-comparison mode every run so far has used).
    /// `sweep`'s warm-ups never draw this stream either way: they run on
    /// salted seeds (`warm_query_seed`).
    #[arg(long, global = true)]
    query_seed: Option<u64>,
    /// Evict the store's files from the OS page cache (fadvise DONTNEED)
    /// before opening, so a cold cell is actually cold. Page cache
    /// survives job exits and idle hours — without this, a "cold" run
    /// inherits whatever earlier jobs faulted in. Linux only (no-op with
    /// a warning elsewhere). The next run's device-read count
    /// (/usr/bin/time "File system inputs") is the audit that it worked.
    #[arg(long, global = true)]
    drop_page_cache: bool,
    /// Additionally write ONE ROW PER REQUEST here: latency, proof bytes,
    /// the label index queried, the epochs the proof spans, and how many
    /// leaves are in that span. `--csv` keeps its per-cell summary rows;
    /// this is the file to graph from when five quantiles are not the
    /// shape you need. Warm-up passes are excluded. Expect it to be
    /// large: a 60s monitoring cell at 3k req/s is ~200k rows.
    #[arg(long, global = true)]
    ops_csv: Option<PathBuf>,

    // ---- store parameters ------------------------------------------
    #[arg(long, global = true, default_value_t = 20)]
    m: u32,
    #[arg(long, global = true, default_value_t = 2)]
    k: u32,
    #[arg(long, global = true, default_value_t = 256)]
    lam: u32,
    /// Entries per FMN leaf (0 = one leaf per epoch batch). Applied to
    /// both the store being driven and the verifying client, which is the
    /// point: the auditor checks every epoch's slicing against it, so a
    /// value that disagrees with the store shows up as a failed audit on
    /// the first epoch — exactly like m/k/lam.
    #[arg(long, global = true, default_value_t = 0)]
    max_entries_per_leaf: u32,
    /// Persist the top DEPTH levels of every leaf's trie (0 = none), so a
    /// proof rebuilds only the sub-trie under the key's prefix instead of
    /// the whole leaf. Part of the committed store like the cap; needs
    /// `--min-meta-level 0`. Server-side only — the verifier never sees it.
    #[arg(long, global = true, default_value_t = 0)]
    trie_top_depth: u32,
    /// Leaves per label bucket: every update of an identity whose leaf
    /// falls in bucket `w` is committed under the label `VRF(id, w)`.
    /// Part of the committed store like the cap. The VRF secret is derived
    /// from `--seed`, so a store reopens under the seed that built it.
    #[arg(long, global = true, default_value_t = 2048)]
    bucket_leaves: u64,
    /// Rebuilt sub-band subtrees kept in RAM (0 disables).
    #[arg(long, global = true, default_value_t = 1024)]
    subtree_cache: usize,
    /// Decoded filter artifacts kept in RAM, in MiB (0 disables).
    #[arg(long, global = true, default_value_t = 1024)]
    filter_cache_mb: usize,
    /// RAM budget for cached sub-band subtrees, in MiB. This is the bound
    /// that protects the box: one entry is a whole 2^min_meta_level-leaf
    /// subtree, so --subtree-cache alone is not a RAM budget.
    #[arg(long, global = true, default_value_t = 4096)]
    subtree_cache_mb: usize,
    /// Drop each root's subtree from the in-RAM engine after every commit,
    /// making ingest memory O(log n) instead of O(n). Required at the
    /// 2^31 design point. Proofs still come from disk; only the in-RAM
    /// oracle is given up.
    #[arg(long, global = true)]
    detach: bool,
    /// Worker threads that build each epoch's forest, on both the commit
    /// path and open-replay. 0 = one per core (default), 1 = sequential.
    /// The store is byte-identical at any setting.
    #[arg(long, global = true, default_value_t = 0)]
    ingest_threads: usize,
    /// Where the label -> latest-position index lives: `ram` (a HashMap
    /// rebuilt by scanning entry.log at open) or `disk` (memtable +
    /// sorted runs under <store>/index/). Answers are identical; `disk`
    /// trades a few microseconds per lookup for bounded RAM and an open
    /// that does not scan the whole log.
    #[arg(long, global = true, default_value = "ram")]
    label_index: String,
    /// `--label-index disk`: memtable entries that trigger a flush at
    /// the next commit point. Bigger means fewer, larger runs (cheaper
    /// probes) and more RAM.
    #[arg(long, global = true, default_value_t = 4 << 20)]
    label_index_flush_entries: usize,
    /// Rebuild the forest from the store's metas and filter artifacts
    /// instead of replaying every committed epoch. Seconds instead of
    /// hours at scale; needs a tier policy. Replay stays the default
    /// because it is also the store's deepest integrity check.
    #[arg(long, global = true)]
    fast_open: bool,
}

#[derive(Subcommand, Debug)]
enum Mode {
    /// Link the service layer directly — no HTTP, per-core proving cost.
    InProcess {
        /// Store directory (created if absent).
        #[arg(long)]
        dir: PathBuf,
        #[arg(long, default_value_t = 6)]
        min_meta_level: u32,
        /// `design`, `full:MIN:DENSE:SKIP`, or `none`.
        #[arg(long, default_value = "full:6:10:5")]
        tiers: String,
        /// Prover cores to normalize throughput by. Defaults to the
        /// number of closed-loop workers (each is one proving thread).
        #[arg(long)]
        cores: Option<usize>,
        /// Skip re-verifying replayed epochs when opening a big store.
        #[arg(long)]
        no_verify_replay: bool,
    },
    /// Drive a running `fmn_server` over HTTP.
    Http {
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        server: String,
        /// Prover cores to normalize by; probed from `/metrics` if unset.
        #[arg(long)]
        cores: Option<usize>,
    },
    /// Headless benchmark matrix: one store, opened once, driven at each
    /// (worker count x label mix) combination in turn. No HTTP anywhere —
    /// this is the measurement path for machines where binding a port
    /// is awkward, and it isolates proving cost from transport.
    Sweep {
        /// Store directory (built by a previous `in-process --warmup-labels`
        /// run, or built by this one).
        #[arg(long)]
        dir: PathBuf,
        #[arg(long, default_value_t = 10)]
        min_meta_level: u32,
        #[arg(long, default_value = "design")]
        tiers: String,
        #[arg(long)]
        no_verify_replay: bool,
        /// Prover-thread counts to sweep, e.g. `1,2,4,8,16` — the
        /// linear-scaling check.
        #[arg(long, default_value = "1,2,4,8,16", value_delimiter = ',')]
        workers: Vec<usize>,
        /// Label mixes to sweep. `oldest:0.01` is the adversarial
        /// worst case, `recent:8` the typical one.
        #[arg(long, default_value = "recent:8,uniform,oldest:0.01", value_delimiter = ',')]
        mixes: Vec<String>,
        /// CAP on untimed warm-up per measured cell. Each cell runs its
        /// own mix until the serving caches stop growing (see
        /// `warm_to_steady_state`), or this many seconds elapse. Every
        /// cell is then measured in the same cache state, which the
        /// scaling column depends on. 0 disables warm-up entirely.
        #[arg(long, default_value_t = 90)]
        warm_secs: u64,
        /// Also measure one cold cell per mix (caches dropped first) at
        /// the lowest worker count, for the cold p99.
        #[arg(long)]
        cold_first: bool,
    },
}

fn parse_tiers(spec: &str) -> Result<Option<TierPolicy>, String> {
    TierPolicy::parse_spec(spec)
}

fn effective_config(args: &Args) -> Result<RunConfig, String> {
    let mut cfg = match &args.config {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("read {}: {e}", path.display()))?;
            serde_json::from_str::<RunConfig>(&text)
                .map_err(|e| format!("parse {}: {e}", path.display()))?
        }
        None => RunConfig::default(),
    };
    macro_rules! set {
        ($field:ident) => {
            if let Some(v) = args.$field.clone() {
                cfg.$field = v;
            }
        };
    }
    set!(seed);
    set!(duration_secs);
    set!(warmup_labels);
    set!(existing_labels);
    set!(warmup_batch);
    set!(tick_ms);
    set!(update_mode);
    set!(ops_per_epoch);
    set!(update_fraction);
    set!(update_target);
    set!(closed_workers);
    set!(lookup_rate);
    set!(monitor_rate);
    set!(open_workers);
    set!(lookup_share);
    set!(lookup_mix);
    set!(monitor_mix);
    set!(since_policy);
    set!(verify_fraction);
    if args.no_ledger {
        cfg.ledger = false;
    }
    if args.query_seed.is_some() {
        cfg.query_seed = args.query_seed;
    }
    cfg.record_ops = args.ops_csv.is_some();
    if args.auditor_state.is_some() {
        cfg.auditor_state = args.auditor_state.clone();
    }
    if args.auditor_bootstrap {
        cfg.auditor_bootstrap = true;
    }
    cfg.m = args.m;
    cfg.k = args.k;
    cfg.lam = args.lam;
    cfg.max_entries_per_leaf = args.max_entries_per_leaf;
    // The bucket size has to travel with the rest of the committed
    // parameters. The store gets it from `args` directly, but the auditor
    // and the wire decoders read it from here, and a mismatch is not a
    // tuning difference: it decides which nodes carry a filter, so the
    // auditor derives a different running filter and rejects the server's
    // own heads at the first bucket close.
    cfg.bucket_leaves = args.bucket_leaves;
    Ok(cfg)
}

/// The store configuration every CSV row this process writes is tagged
/// with — without it, two configs swept into one file are
/// indistinguishable (a sweep names runs by worker count and mix alone).
fn run_label(args: &Args) -> RunLabel {
    let (min_meta_level, tiers) = match &args.mode {
        Mode::InProcess { min_meta_level, tiers, .. }
        | Mode::Sweep { min_meta_level, tiers, .. } => (*min_meta_level, tiers.clone()),
        Mode::Http { .. } => (0, "-".to_string()),
    };
    RunLabel {
        run: args.name.clone(),
        m: args.m,
        k: args.k,
        lam: args.lam,
        min_meta_level,
        tiers,
        subtree_cache: args.subtree_cache,
        filter_cache_mb: args.filter_cache_mb,
    }
}

/// Proving threads a run occupies when the caller does not say: in
/// closed loop each worker keeps exactly one prover busy; in open loop
/// the pool size is the bound.
fn driving_cores(cfg: &RunConfig) -> usize {
    if cfg.closed_workers > 0 {
        cfg.closed_workers
    } else {
        cfg.open_workers.max(1)
    }
}

fn main() {
    let args = Args::parse();
    if let Err(e) = run(&args) {
        eprintln!("fmn_loadgen: {e}");
        std::process::exit(1);
    }
}

/// Open (recovering and replaying) a store for the headless modes.
fn open_service(
    args: &Args,
    seed: u64,
    dir: &std::path::Path,
    min_meta_level: u32,
    tiers: &str,
    no_verify_replay: bool,
) -> Result<Arc<KtService>, String> {
    let mut store = StoreConfig::new(args.m, args.k, args.lam)
        .with_max_entries_per_leaf(args.max_entries_per_leaf)
        .with_trie_top_depth(args.trie_top_depth)
        .with_bucket_leaves(args.bucket_leaves)
        .with_vrf_secret(merkle_bloom::loadgen::vrf_secret_from_seed(seed))
        .with_min_meta_level(min_meta_level)
        .with_subtree_cache(args.subtree_cache)
        .with_subtree_cache_bytes(args.subtree_cache_mb << 20)
        .with_filter_cache_bytes(args.filter_cache_mb << 20)
        .with_detach_after_commit(args.detach)
        .with_ingest_threads(args.ingest_threads)
        .with_label_index(LabelIndexMode::parse_spec(&args.label_index)?)
        .with_label_index_flush_entries(args.label_index_flush_entries)
        .with_fast_open(args.fast_open);
    store.verify_replay = !no_verify_replay;
    if let Some(t) = parse_tiers(tiers)? {
        store = store.with_tiers(t);
    }
    if args.drop_page_cache {
        // Before the open: fast-open reads store files, and pages it
        // faults must not predate the eviction.
        let started = std::time::Instant::now();
        let (files, bytes) = merkle_bloom::store::drop_page_cache(dir)
            .map_err(|e| format!("--drop-page-cache: {e}"))?;
        eprintln!(
            "dropped page cache: {files} files, {:.1} GiB advised in {:.1}s{}",
            bytes as f64 / (1u64 << 30) as f64,
            started.elapsed().as_secs_f64(),
            if cfg!(target_os = "linux") { "" } else { " (non-Linux: NO-OP)" },
        );
    }
    let opened = std::time::Instant::now();
    let service = Arc::new(KtService::open(dir, store).map_err(|e| e.to_string())?);
    let head = service.head();
    eprintln!(
        "opened {} in {:.1}s — epoch {}, {} entries in {} leaves",
        dir.display(),
        opened.elapsed().as_secs_f64(),
        head.epoch,
        head.n_entries,
        head.n_leaves
    );
    Ok(service)
}

fn run(args: &Args) -> Result<(), String> {
    let cfg = effective_config(args)?;
    // The committed store parameters exist twice in this binary: `args`
    // builds the StoreConfig, `cfg` carries what the auditor and the wire
    // decoders use. They have to be the same numbers, and a divergence is
    // not a tuning difference — it decides which nodes carry a filter, so
    // the auditor derives a different running filter and rejects the
    // server's own heads at the first bucket close. `--config` makes this
    // reachable: a JSON file can name one and the flags another.
    for (what, from_args, from_cfg) in [
        ("bucket-leaves", args.bucket_leaves, cfg.bucket_leaves),
        ("m", args.m as u64, cfg.m as u64),
        ("k", args.k as u64, cfg.k as u64),
        ("lam", args.lam as u64, cfg.lam as u64),
        (
            "max-entries-per-leaf",
            args.max_entries_per_leaf as u64,
            cfg.max_entries_per_leaf as u64,
        ),
    ] {
        if from_args != from_cfg {
            return Err(format!(
                "--{what} is {from_args} for the store but {from_cfg} for the auditor and \
                 the wire: a committed parameter cannot differ between them"
            ));
        }
    }
    if args.print_config {
        println!(
            "{}",
            serde_json::to_string_pretty(&cfg).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    let label = run_label(args);
    let backend: Arc<dyn Backend> = match &args.mode {
        Mode::InProcess { dir, min_meta_level, tiers, cores, no_verify_replay } => {
            let service = open_service(args, cfg.seed, dir, *min_meta_level, tiers, *no_verify_replay)?;
            Arc::new(InProcess::new(service, cores.unwrap_or_else(|| driving_cores(&cfg))))
        }
        Mode::Http { server, cores } => {
            let cores = cores
                .or_else(|| Http::probe_cores(server, cfg.bucket_leaves))
                .unwrap_or_else(|| driving_cores(&cfg));
            Arc::new(Http::new(server, cores, cfg.bucket_leaves))
        }
        Mode::Sweep {
            dir,
            min_meta_level,
            tiers,
            no_verify_replay,
            workers,
            mixes,
            warm_secs,
            cold_first,
        } => {
            let service = open_service(args, cfg.seed, dir, *min_meta_level, tiers, *no_verify_replay)?;
            return sweep(args, cfg, service, workers, mixes, label, *warm_secs, *cold_first);
        }
    };

    eprintln!("driving {} ...", backend.describe());
    let stats = driver::run(Arc::clone(&backend), cfg.clone())?;

    println!("{}", stats.report());
    if let Some(rss) = rss_bytes() {
        println!("loadgen RSS {:.1} MiB", rss as f64 / (1024.0 * 1024.0));
    }
    let failures = stats.verify_failures();
    if failures > 0 {
        eprintln!("fmn_loadgen: {failures} VERIFICATION FAILURES");
    }

    if let Some(path) = &args.csv {
        append_csv(path, &stats.to_csv(&label))?;
    }
    if let Some(path) = &args.ops_csv {
        append_ops_csv(path, &label, &stats)?;
    }

    if failures > 0 {
        std::process::exit(2);
    }
    Ok(())
}

/// Append CSV rows, writing the header only when the file is new.
fn append_csv(path: &std::path::Path, csv: &str) -> Result<(), String> {
    use std::io::Write;
    let body = if path.exists() {
        csv.split_once('\n')
            .map(|(_, rest)| rest.to_string())
            .unwrap_or_default()
    } else {
        csv.to_string()
    };
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    f.write_all(body.as_bytes()).map_err(|e| e.to_string())
}

/// Append per-request rows, streaming: one measured cell can hold
/// hundreds of thousands of them, so they never become one big String.
fn append_ops_csv(
    path: &std::path::Path,
    label: &RunLabel,
    stats: &RunStats,
) -> Result<(), String> {
    use std::io::{BufWriter, Write};
    let fresh = !path.exists();
    let f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    stats
        .write_ops_csv(&mut w, label, fresh)
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    w.flush().map_err(|e| e.to_string())
}

/// Re-warm before each measured cell, once the caches are already
/// saturated. Equal for every worker count, so it adds no bias.
const REWARM_SECS: u64 = 5;

/// Mixed into every warm-up seed. Its low 32 bits are non-zero, which is
/// what keeps a warm-up seed off the measured one (see `warm_query_seed`).
const WARM_SEED_SALT: u64 = 0x5EED_5EED_5EED_5EED;

/// The query seed for warm-up pass `pass` of `cell`. Each worker's RNG is
/// re-seeded from the cell's query seed on every `driver::run`, so a
/// warm-up that kept that seed would replay the prefix of the very stream
/// the cell then measures: the caches would hold exactly what the cell
/// asks for first, and the tail of the working set would fill during the
/// measurement instead of before it.
///
/// Two invariants, pinned by `warm_seeds_never_replay_the_measured_stream`:
/// - never the cell's own seed: for `pass < 2^32` the rotated pass has
///   zero low 32 bits and the salt does not, and `u64::MAX` rotates to
///   itself, which is not the salt;
/// - distinct across passes: XOR with a constant and a rotation are both
///   bijections.
fn warm_query_seed(cell: &RunConfig, pass: u64) -> u64 {
    cell.query_seed.unwrap_or(cell.seed) ^ WARM_SEED_SALT ^ pass.rotate_left(32)
}

/// Samples the clock of the `busy` fastest allowed CPUs once a second
/// while a measured cell runs, from /proc/cpuinfo; yields `None` where
/// that file has no MHz lines (macOS, some VMs). Only CPUs in this
/// process's affinity mask count — on a shared Slurm node the other
/// job's cores must not leak in — and ranking by MHz picks the loaded
/// ones, since idle cores clock down. What this settles: whether a
/// scaling ratio against a 1-worker baseline is depressed by turbo
/// (the lone baseline core boosting above the all-core clock) rather
/// than by contention.
struct MhzSampler {
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: std::thread::JoinHandle<Option<f64>>,
}

impl MhzSampler {
    fn start(busy: usize) -> Self {
        use std::sync::atomic::{AtomicBool, Ordering};
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            let allowed = allowed_cpus();
            let (mut sum, mut n) = (0.0f64, 0u32);
            'run: loop {
                // 1s between samples, in short steps so finish() is prompt.
                for _ in 0..5 {
                    std::thread::sleep(std::time::Duration::from_millis(200));
                    if flag.load(Ordering::Relaxed) {
                        break 'run;
                    }
                }
                if let Some(mhz) = busy_mhz(busy, allowed.as_deref()) {
                    sum += mhz;
                    n += 1;
                }
            }
            (n > 0).then(|| sum / n as f64)
        });
        MhzSampler { stop, handle }
    }

    fn finish(self) -> Option<f64> {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        self.handle.join().ok().flatten()
    }
}

/// This process's affinity mask, e.g. "0-4,10-14" — `None` (meaning
/// "all") where /proc/self/status has no such line.
fn allowed_cpus() -> Option<Vec<usize>> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let list = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?
        .trim();
    let mut cpus = Vec::new();
    for part in list.split(',') {
        match part.split_once('-') {
            Some((lo, hi)) => {
                let (lo, hi): (usize, usize) = (lo.parse().ok()?, hi.parse().ok()?);
                cpus.extend(lo..=hi);
            }
            None => cpus.push(part.parse::<usize>().ok()?),
        }
    }
    Some(cpus)
}

/// Mean MHz of the `busy` fastest CPUs in `allowed` right now.
fn busy_mhz(busy: usize, allowed: Option<&[usize]>) -> Option<f64> {
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let (mut cpu, mut clocks) = (None, Vec::new());
    for line in info.lines() {
        let Some((key, val)) = line.split_once(':') else { continue };
        match key.trim() {
            "processor" => cpu = val.trim().parse::<usize>().ok(),
            "cpu MHz" => {
                if let (Some(c), Ok(mhz)) = (cpu, val.trim().parse::<f64>()) {
                    if allowed.is_none_or(|a| a.contains(&c)) {
                        clocks.push(mhz);
                    }
                }
            }
            _ => {}
        }
    }
    clocks.sort_by(|a, b| b.total_cmp(a));
    clocks.truncate(busy.max(1));
    (!clocks.is_empty()).then(|| clocks.iter().sum::<f64>() / clocks.len() as f64)
}

/// Drive untimed traffic until the serving caches reach their steady
/// state: either everything the mix touches is resident, or the caches
/// are at their configured budget and evicting. `max_secs` caps the wait.
///
/// Both endings are legitimate steady states, and which one a mix reaches
/// is itself the finding. A narrow mix (`oldest:0.01` over 1% of the
/// universe) goes fully resident and stops growing. A heavy-tailed one
/// (`recent:8`, `uniform`) never plateaus — measured at 2^20, 90s of
/// warming still added 2-28% more subtrees per slice — because the tail
/// keeps reaching labels it has not seen. For those, "warmed" can only
/// mean "at capacity", so that is what this waits for.
///
/// Every slice draws a fresh stream (`warm_query_seed`), never the
/// measured cell's, so "flat" means the caches stopped growing under NEW
/// draws — a plateau or a full budget — not that each slice re-reached a
/// little further into one fixed prefix.
fn warm_to_steady_state(
    service: &Arc<KtService>,
    backend: Arc<dyn Backend>,
    cell: &RunConfig,
    universe: u64,
    max_secs: u64,
) -> Result<(), String> {
    /// One warm-up pass; short enough to detect the plateau promptly,
    /// long enough that per-run setup is not most of it.
    const SLICE_SECS: u64 = 3;
    /// Relative change over a slice below which a measure counts as flat.
    const FLAT: f64 = 0.02;
    /// Consecutive flat slices required. One is not enough: byte totals
    /// dip whenever an eviction sweep lands, which reads as "flat" while
    /// the entry count is still climbing.
    const FLAT_SLICES: u32 = 2;

    /// Fraction of a cache's budget at which it counts as full.
    const FULL: f64 = 0.95;

    let mut warm = cell.clone();
    warm.duration_secs = SLICE_SECS;
    warm.verify_fraction = 0.0;
    warm.warmup_labels = 0;
    warm.existing_labels = universe;
    // Warm-up requests are not measurements: they must not reach the
    // per-op CSV, and their rows must not accumulate in RAM either.
    warm.record_ops = false;

    let caps = service.with_store(|s| {
        let c = s.config();
        [c.subtree_cache, c.subtree_cache_bytes, c.filter_cache_bytes]
    });

    let started = std::time::Instant::now();
    let mut prev: [usize; 3] = {
        let (e, s, f) = service.with_store(|s| s.serving_cache_state());
        [e, s, f]
    };
    let (mut slices, mut settled) = (0u32, 0u32);
    loop {
        warm.query_seed = Some(warm_query_seed(cell, slices as u64));
        driver::run(Arc::clone(&backend), warm.clone())?;
        slices += 1;
        let now: [usize; 3] = {
            let (e, s, f) = service.with_store(|s| s.serving_cache_state());
            [e, s, f]
        };

        // EVERY cache must have settled, not just one. The subtree cache
        // reaches its entry budget long before the filter cache reaches
        // its byte budget, and stopping there leaves the filter cache
        // still filling during the measured cells — which biases a
        // worker ladder systematically, since it runs 1 worker first.
        // That is what made a 2^23 min10 sweep report scaling ABOVE 1.0
        // (p99 32ms at 1-2 workers, 3-7ms at 4+).
        let mut all_done = true;
        let mut deltas = [0.0f64; 3];
        for i in 0..3 {
            // Magnitude, not sign: byte totals dip whenever an eviction
            // sweep lands, which would otherwise read as settled.
            deltas[i] = if prev[i] == 0 {
                if now[i] == 0 {
                    0.0
                } else {
                    f64::INFINITY
                }
            } else {
                (now[i] as f64 - prev[i] as f64).abs() / prev[i] as f64
            };
            let at_budget =
                caps[i] > 0 && now[i] as f64 / caps[i] as f64 >= FULL;
            all_done &= at_budget || deltas[i] < FLAT;
        }
        prev = now;
        settled = if all_done { settled + 1 } else { 0 };

        let capped = started.elapsed().as_secs() >= max_secs;
        if settled >= FLAT_SLICES || capped {
            let pct = |i: usize| {
                if caps[i] == 0 {
                    0.0
                } else {
                    100.0 * now[i] as f64 / caps[i] as f64
                }
            };
            eprintln!(
                "  warm: {slices} x {SLICE_SECS}s -> {}: {} subtrees ({:.0}% of budget), \
                 {:.1} MiB subtrees ({:.0}%), {:.1} MiB filters ({:.0}%); \
                 last slice {:+.1}%/{:+.1}%/{:+.1}%",
                if settled >= FLAT_SLICES { "settled" } else { "CAPPED before settling" },
                now[0],
                pct(0),
                now[1] as f64 / (1024.0 * 1024.0),
                pct(1),
                now[2] as f64 / (1024.0 * 1024.0),
                pct(2),
                deltas[0] * 100.0,
                deltas[1] * 100.0,
                deltas[2] * 100.0,
            );
            return Ok(());
        }
    }
}

/// The lines a sweep prints under each cell's report, for attributing a
/// sub-linear worker ladder: what the decoded-filter cache did during the
/// cell (`replaced` = two workers decoded the same artifact at once;
/// `sweeps` = evictions run on a request thread), and the process's CPU
/// and blocking cost per query (Linux only — no rusage elsewhere).
fn cell_attribution(stats: &RunStats, cache: &ArtifactCacheCounters) -> String {
    let mut out = format!(
        "filter cache hits {}   misses {}   hit rate {}   sweeps {}   replaced {}\n",
        cache.hits,
        cache.misses,
        cache.hit_rate().map_or_else(|| "-".into(), |r| format!("{:.1}%", 100.0 * r)),
        cache.sweeps,
        cache.replaced,
    );
    if let Some(u) = stats.rusage {
        let requests: u64 = [Op::Lookup, Op::Monitor]
            .iter()
            .filter_map(|op| stats.ops.get(op))
            .map(|s| s.ok + s.errors + s.shed)
            .sum();
        let per = |n: u64| if requests == 0 { 0.0 } else { n as f64 / requests as f64 };
        out += &format!(
            "utilization/worker {}   fs inputs/request {:.1}   voluntary switches/request {:.2}\n",
            stats.utilization_per_worker().map_or_else(|| "-".into(), |x| format!("{x:.2}")),
            per(u.fs_inputs),
            per(u.vol_ctx_switches),
        );
    }
    out
}

/// The headless benchmark matrix. One store, opened once; each
/// combination of worker count and label mix is measured in turn against
/// it. Warm-up runs only for the first combination — after that the
/// universe is already registered, so every later combination queries the
/// same forest and the numbers are comparable.
fn sweep(
    args: &Args,
    base: RunConfig,
    service: Arc<KtService>,
    workers: &[usize],
    mixes: &[String],
    label: RunLabel,
    warm_secs: u64,
    cold_first: bool,
) -> Result<(), String> {
    if workers.is_empty() || mixes.is_empty() {
        return Err("sweep needs at least one worker count and one mix".into());
    }
    let mut cfg = base;
    // A sweep measures proving, so it is queries-only by default; pass
    // --tick-ms to also run the epoch pipeline and measure interference.
    cfg.lookup_share = args.lookup_share.unwrap_or(1.0);
    let mut rows: Vec<(String, usize, RunStats)> = Vec::new();
    let mut warmed = false;

    // The cold p99: one single-worker cell per mix with
    // the serving caches empty, reported separately from the steady-state
    // matrix below (which deliberately warms first).
    if cold_first {
        let w = *workers.iter().min().unwrap_or(&1);
        for mix in mixes {
            service.with_store(|s| s.drop_serving_caches());
            let mut c = cfg.clone();
            c.closed_workers = w.max(1);
            c.lookup_mix = mix.clone();
            c.monitor_mix = mix.clone();
            c.existing_labels = cfg.existing_labels;
            let name = format!("{}-cold-w{w}-{mix}", args.name);
            eprintln!("sweep {name}: cold caches, {}s, {w} workers", c.duration_secs);
            let backend: Arc<dyn Backend> = Arc::new(InProcess::new(Arc::clone(&service), w.max(1)));
            let cache_before = service.with_store(|s| s.serving_cache_counters());
            let sampler = MhzSampler::start(w.max(1));
            let mut stats = driver::run(backend, c)?;
            stats.cpu_mhz = sampler.finish();
            let cache = service.with_store(|s| s.serving_cache_counters()).since(&cache_before);
            println!("== {name}\n{}{}", stats.report(), cell_attribution(&stats, &cache));
            let cell = label.with_run(name);
            if let Some(path) = &args.csv {
                append_csv(path, &stats.to_csv(&cell))?;
            }
            if let Some(path) = &args.ops_csv {
                append_ops_csv(path, &cell, &stats)?;
            }
        }
    }

    // Mix outermost, worker count innermost: the caches are driven to
    // their steady state ONCE per mix, at the highest worker count (which
    // gets there fastest), and the whole worker ladder is then measured
    // against that one state. Warming per cell instead cannot be made
    // comparable — a 1-worker cell issues a sixteenth of the requests a
    // 16-worker cell does in the same wall-clock, and for a heavy-tailed
    // mix the caches never plateau anyway: they climb to their budget and
    // then oscillate as eviction sweeps land. Equalizing the STATE rather
    // than the effort is what makes the scaling column mean something.
    for mix in mixes {
        let saturating = *workers.iter().max().unwrap_or(&1);
        if warm_secs > 0 {
            let mut c = cfg.clone();
            c.closed_workers = saturating.max(1);
            c.lookup_mix = mix.clone();
            c.monitor_mix = mix.clone();
            if warmed {
                c.warmup_labels = 0;
                c.existing_labels =
                    rows.last().map(|(_, _, s)| s.universe).unwrap_or(cfg.existing_labels);
            }
            let universe = c.existing_labels + c.warmup_labels;
            let backend: Arc<dyn Backend> =
                Arc::new(InProcess::new(Arc::clone(&service), saturating.max(1)));
            eprintln!("sweep {}: saturating caches on {mix} at {saturating} workers", args.name);
            warm_to_steady_state(&service, backend, &c, universe, warm_secs)?;
            warmed = true;
            cfg.warmup_labels = 0;
            cfg.existing_labels = universe;
        }

        for &w in workers {
            let mut c = cfg.clone();
            c.closed_workers = w.max(1);
            c.lookup_mix = mix.clone();
            c.monitor_mix = mix.clone();
            if warmed {
                // Universe already registered by the first combination.
                c.warmup_labels = 0;
                c.existing_labels = rows
                    .last()
                    .map(|(_, _, s)| s.universe)
                    .unwrap_or(cfg.existing_labels);
            }
            let name = format!("{}-w{w}-{mix}", args.name);
            eprintln!(
                "sweep {name}: {}s, {} workers, mix {mix}, universe {} labels",
                c.duration_secs, c.closed_workers, c.existing_labels + c.warmup_labels
            );
            let backend: Arc<dyn Backend> = Arc::new(InProcess::new(Arc::clone(&service), w.max(1)));
            // Short, EQUAL re-warm so each cell starts on the same
            // already-saturated caches rather than on the previous cell's
            // tail; identical for every worker count, so it adds no bias.
            if warm_secs > 0 {
                let universe = c.existing_labels + c.warmup_labels;
                let mut re = c.clone();
                re.duration_secs = REWARM_SECS;
                re.verify_fraction = 0.0;
                re.warmup_labels = 0;
                re.existing_labels = universe;
                // Not the measured stream, and not any warm-up slice's;
                // the same for every rung.
                re.query_seed = Some(warm_query_seed(&c, u64::MAX));
                // Warm-up requests are not measurements.
                re.record_ops = false;
                driver::run(Arc::clone(&backend), re)?;
                c.warmup_labels = 0;
                c.existing_labels = universe;
            }
            // Counters after the re-warm, so the delta is the measured
            // cell's own traffic.
            let cache_before = service.with_store(|s| s.serving_cache_counters());
            let sampler = MhzSampler::start(w.max(1));
            let mut stats = driver::run(backend, c)?;
            stats.cpu_mhz = sampler.finish();
            let cache = service.with_store(|s| s.serving_cache_counters()).since(&cache_before);
            warmed = true;
            println!("== {name}\n{}{}", stats.report(), cell_attribution(&stats, &cache));
            let cell = label.with_run(name.clone());
            if let Some(path) = &args.csv {
                append_csv(path, &stats.to_csv(&cell))?;
            }
            if let Some(path) = &args.ops_csv {
                append_ops_csv(path, &cell, &stats)?;
            }
            rows.push((mix.clone(), w, stats));
        }
    }

    // Scaling table: the target is >=0.8x linear across 1/2/4/8/16
    // prover cores, so print the ratio against 1 worker.
    // /clock is that ratio normalized by measured busy-core MHz — the
    // baseline's lone core turbos above the all-core clock, which
    // depresses the raw column on every turbo-capable box.
    // Which op to report. A monitor-only sweep (`--lookup-share 0`) has no
    // lookups at all, and hardcoding them printed a table of zeros over
    // perfectly good monitor data — the numbers were in the CSV but
    // RESULTS.txt read like the cells had failed. Report whichever op the
    // sweep actually exercised.
    let report_op = [Op::Lookup, Op::Monitor]
        .into_iter()
        .max_by_key(|op| {
            rows.iter()
                .map(|(_, _, s)| s.ops.get(op).map_or(0, |o| o.ok))
                .sum::<u64>()
        })
        .unwrap_or(Op::Lookup);
    println!(
        "\n{:<14} {:>7} {:>10} {:>10} {:>10} {:>9} {:>8} {:>6} {:>8}   ({} ops)",
        "mix",
        "workers",
        "req/s",
        "/s/core",
        "p50 ms",
        "p99 ms",
        "scaling",
        "MHz",
        "/clock",
        report_op.name()
    );
    for mix in mixes {
        let base = rows.iter().find(|(m, w, _)| m == mix && *w == workers[0]);
        let base_rate = base.map(|(_, _, s)| s.rate(report_op)).unwrap_or(0.0);
        let base_mhz = base.and_then(|(_, _, s)| s.cpu_mhz);
        for &w in workers {
            let Some((_, _, s)) = rows.iter().find(|(m, ww, _)| m == mix && *ww == w) else {
                continue;
            };
            let scaling = if base_rate > 0.0 {
                s.rate(report_op) / base_rate / (w as f64 / workers[0] as f64)
            } else {
                0.0
            };
            let l = s.ops.get(&report_op).cloned().unwrap_or_default();
            let mhz = s.cpu_mhz.map(|m| format!("{m:.0}")).unwrap_or_else(|| "-".into());
            let per_clock = match (base_mhz, s.cpu_mhz) {
                (Some(b), Some(m)) if m > 0.0 => format!("{:.2}x", scaling * b / m),
                _ => "-".into(),
            };
            println!(
                "{mix:<14} {w:>7} {:>10.1} {:>10.1} {:>10.3} {:>9.3} {:>7.2}x {mhz:>6} {per_clock:>8}",
                s.rate(report_op),
                s.rate_per_core(report_op),
                l.quantile_micros(0.5) as f64 / 1000.0,
                l.quantile_micros(0.99) as f64 / 1000.0,
                scaling
            );
        }
    }

    let failures: u64 = rows.iter().map(|(_, _, s)| s.verify_failures()).sum();
    if failures > 0 {
        eprintln!("fmn_loadgen: {failures} VERIFICATION FAILURES across the sweep");
        std::process::exit(2);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    /// Every committed store parameter the CLI names must reach the
    /// RunConfig the auditor and the wire decoders read.
    ///
    /// `bucket_leaves` did not, and nothing noticed: it decides which nodes
    /// carry a filter, and at laptop scale every tree is smaller than the
    /// 2048 default, so the shapes agreed and the mismatch was invisible.
    /// The running filter made it fail at the first bucket close — one
    /// verification failure per request, from a flag that was simply not
    /// copied. Pinned per field rather than as a whole struct so that a
    /// field added later is a compile-time prompt to decide, not a silent
    /// default.
    #[test]
    fn cli_store_parameters_reach_the_run_config() {
        let args = Args::parse_from([
            "fmn_loadgen",
            "--m",
            "21",
            "--k",
            "3",
            "--lam",
            "128",
            "--max-entries-per-leaf",
            "7",
            "--bucket-leaves",
            "16",
            "in-process",
            "--dir",
            "unused",
        ]);
        let cfg = effective_config(&args).expect("config");
        assert_eq!(cfg.m, 21);
        assert_eq!(cfg.k, 3);
        assert_eq!(cfg.lam, 128);
        assert_eq!(cfg.max_entries_per_leaf, 7);
        assert_eq!(cfg.bucket_leaves, 16, "the bucket size must travel with the rest");
    }

    /// A warm-up pass must never draw the measured cell's stream, and no
    /// two passes (slices or the per-cell re-warm) may draw the same one.
    #[test]
    fn warm_seeds_never_replay_the_measured_stream() {
        let passes: Vec<u64> = (0..10_000).chain([u64::MAX]).collect();
        for seed in [0, 1, 42, 1001, 1002, 1003, u64::MAX] {
            let by_query = RunConfig { query_seed: Some(seed), ..RunConfig::default() };
            let by_seed = RunConfig { seed, query_seed: None, ..RunConfig::default() };
            let mut seen = std::collections::HashSet::new();
            for &pass in &passes {
                let w = warm_query_seed(&by_query, pass);
                assert_ne!(w, seed, "seed {seed} pass {pass}: warm-up replays the cell");
                assert_eq!(w, warm_query_seed(&by_seed, pass), "query_seed and seed disagree");
                assert!(seen.insert(w), "seed {seed} pass {pass}: two passes share a stream");
            }
        }
    }
}
