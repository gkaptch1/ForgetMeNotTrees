//! `fmn_server` — the FMN key-transparency HTTP server.
//!
//! Opens (recovering and replaying) a store directory, serves the query API
//! over axum, and commits an epoch every `--epoch-secs`. tokio does I/O
//! only: proving happens on `--workers` dedicated threads, one request per
//! thread, so measured throughput is `workers × req/s/core`.
//!
//! ```text
//! fmn_server --dir ./store --listen 127.0.0.1:8080 \
//!            --m 27 --min-meta-level 10 --tiers design --workers 14
//! ```
//!
//! Tiers: `design` is the 2^31 design point (EF anchors {10,13,16,19,22},
//! chunk caches from L13, dense band from L24), `full:MIN:DENSE:SKIP` is
//! the small-scale everything-covered policy, `none` stores node metas
//! only (proofs then recompute filters from leaf keys — correct but slow).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use clap::Parser;
use merkle_bloom::server::http::{router, App, HttpConfig};
use merkle_bloom::server::KtService;
use merkle_bloom::store::{LabelIndexMode, StoreConfig, TierPolicy};
use merkle_bloom::vrf::SecretKey;

// glibc's malloc arenas leaked ~50GiB RSS on long sweeps in earlier
// benches; jemalloc is the standard allocator for every long-running FMN
// binary.
#[global_allocator]
static ALLOC: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[derive(Parser, Debug)]
#[command(name = "fmn_server", about = "FMN key-transparency server")]
struct Args {
    /// Store directory (created if absent; recovered and replayed if present).
    #[arg(long)]
    dir: PathBuf,
    /// Address to listen on.
    #[arg(long, default_value = "127.0.0.1:8080")]
    listen: String,
    /// Bloom filter size exponent.
    #[arg(long, default_value_t = 27)]
    m: u32,
    /// Bloom hash count.
    #[arg(long, default_value_t = 2)]
    k: u32,
    /// Bloom chunk size in bits.
    #[arg(long, default_value_t = 256)]
    lam: u32,
    /// Entries per FMN leaf (0 = one leaf per epoch batch). Part of the
    /// committed store: reopening with a different value is refused, since
    /// it would resolve entries to the wrong leaves.
    #[arg(long, default_value_t = 0)]
    max_entries_per_leaf: u32,
    /// Persist the top DEPTH levels of every leaf's trie (0 = none), so a
    /// proof rebuilds only the sub-trie under the key's prefix instead of
    /// the whole leaf. Part of the committed store like the cap; needs
    /// `--min-meta-level 0`.
    #[arg(long, default_value_t = 0)]
    trie_top_depth: u32,
    /// Leaves per label bucket: every update of an identity whose leaf
    /// falls in bucket `w` is committed under the label `VRF(id, w)`. Part
    /// of the committed store like the cap. Size it so one bucket is at least
    /// the scale at which the absence walk resolves on filters alone
    /// (≈ 2^25 entries at m = 27); 2048 leaves of 2^16 entries is 2^27.
    #[arg(long, default_value_t = 2048)]
    bucket_leaves: u64,
    /// File holding the ECVRF secret as 64 hex characters (a relative
    /// path is fine). Required to commit; a store can be served without
    /// it. Must be the secret the store was built with — the manifest
    /// commits its public key and a mismatch refuses the open.
    #[arg(long)]
    vrf_secret_file: Option<PathBuf>,
    /// With `--vrf-secret-file`: if the file does not exist, generate a
    /// fresh random secret into it (mode 0600) before opening.
    #[arg(long)]
    generate_vrf_secret: bool,
    /// Derive the VRF secret from a load-generator seed instead of a
    /// file — the secret `fmn_loadgen --seed N` built its store with, so
    /// a server can take over a benchmark store. Benchmarks only.
    #[arg(long, conflicts_with = "vrf_secret_file")]
    vrf_secret_seed: Option<u64>,
    /// Persist node metadata and filters only for levels ≥ this; the tail
    /// below it is recomputed from leaf runs. Levels count LEAVES, so at a
    /// large cap the whole tree is far shorter than the entry count
    /// suggests — re-derive this with `fmn_capacity --project`.
    #[arg(long, default_value_t = 10)]
    min_meta_level: u32,
    /// Filter tier policy: `design`, `full:MIN:DENSE:SKIP`, or `none`.
    #[arg(long, default_value = "design")]
    tiers: String,
    /// Prover threads. Default: available parallelism minus two, leaving
    /// room for the epoch pipeline and the runtime.
    #[arg(long)]
    workers: Option<usize>,
    /// Jobs that may wait for a worker before requests are shed (503).
    #[arg(long, default_value_t = 1024)]
    queue_depth: usize,
    /// Seconds between epoch commits; 0 disables the timer (commit only
    /// via `--admin` ticks).
    #[arg(long, default_value_t = 30)]
    epoch_secs: u64,
    /// Expose `POST /v1/admin/commit`.
    #[arg(long)]
    admin: bool,
    /// Skip re-verifying every replayed epoch's bundle and filter bytes on
    /// open. Big stores only — replay verification is the store's own
    /// correctness check.
    #[arg(long)]
    no_verify_replay: bool,
    /// Worker threads that build each epoch's forest, on both the commit
    /// path and open-replay. 0 = one per core (default), 1 = sequential.
    /// The work runs under the write lock a commit already holds, so this
    /// shortens the commit window rather than competing with provers.
    #[arg(long, default_value_t = 0)]
    ingest_threads: usize,
    /// Label index: `ram` (HashMap rebuilt by scanning entry.log at open)
    /// or `disk` (memtable + sorted runs under <store>/index/). At the
    /// 2^31 design point `ram` does not fit.
    #[arg(long, default_value = "ram")]
    label_index: String,
    /// `--label-index disk`: memtable entries per flush.
    #[arg(long, default_value_t = 4 << 20)]
    label_index_flush_entries: usize,
    /// Rebuild the forest from the store instead of replaying every
    /// committed epoch (needs a tier policy). What makes a restart at
    /// the 2^31 design point take a minute rather than four hours.
    #[arg(long)]
    fast_open: bool,
    /// Rebuilt sub-band subtrees kept in RAM (0 disables).
    #[arg(long, default_value_t = 1024)]
    subtree_cache: usize,
    /// RAM budget for cached sub-band subtrees, in MiB. This is the bound
    /// that protects the box: one entry is a whole 2^min_meta_level-leaf
    /// subtree, so --subtree-cache alone is not a RAM budget.
    #[arg(long, default_value_t = 4096)]
    subtree_cache_mb: usize,
    /// Decoded filter artifacts kept in RAM, in MiB (0 disables).
    #[arg(long, default_value_t = 1024)]
    filter_cache_mb: usize,
    /// Drop each root's subtree from the in-RAM engine after every commit,
    /// making ingest memory O(log n) instead of O(n). Required at the
    /// 2^31 design point. Proofs still come from disk; only the in-RAM
    /// oracle is given up.
    #[arg(long)]
    detach: bool,
}

fn parse_tiers(spec: &str) -> Result<Option<TierPolicy>, String> {
    TierPolicy::parse_spec(spec)
}

/// Read the VRF secret from `path` (64 hex chars), generating one first
/// when asked and the file is absent. `None` when no path was given.
fn load_vrf_secret(path: Option<&std::path::Path>, generate: bool) -> Result<Option<SecretKey>, String> {
    let Some(path) = path else {
        return Ok(None);
    };
    if generate && !path.exists() {
        let seed: [u8; 32] = rand::random();
        let sk = SecretKey::from_seed(seed);
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::File::options()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
            .map_err(|e| format!("create {}: {e}", path.display()))?;
        writeln!(f, "{}", sk.to_hex()).map_err(|e| format!("write {}: {e}", path.display()))?;
        eprintln!("fmn_server: generated VRF secret into {}", path.display());
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    SecretKey::from_hex(&text).map(Some).map_err(|e| format!("{}: {e}", path.display()))
}

fn main() -> std::io::Result<()> {
    let args = Args::parse();
    let tiers = match parse_tiers(&args.tiers) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("fmn_server: {e}");
            std::process::exit(2);
        }
    };
    let label_index = match LabelIndexMode::parse_spec(&args.label_index) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("fmn_server: {e}");
            std::process::exit(2);
        }
    };
    let vrf_secret = match args.vrf_secret_seed {
        Some(seed) => Some(merkle_bloom::loadgen::vrf_secret_from_seed(seed)),
        None => match load_vrf_secret(args.vrf_secret_file.as_deref(), args.generate_vrf_secret) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("fmn_server: {e}");
                std::process::exit(2);
            }
        },
    };
    let mut store_config = StoreConfig::new(args.m, args.k, args.lam)
        .with_max_entries_per_leaf(args.max_entries_per_leaf)
        .with_trie_top_depth(args.trie_top_depth)
        .with_bucket_leaves(args.bucket_leaves)
        .with_min_meta_level(args.min_meta_level)
        .with_subtree_cache(args.subtree_cache)
        .with_subtree_cache_bytes(args.subtree_cache_mb << 20)
        .with_filter_cache_bytes(args.filter_cache_mb << 20)
        .with_detach_after_commit(args.detach)
        .with_ingest_threads(args.ingest_threads)
        .with_label_index(label_index)
        .with_label_index_flush_entries(args.label_index_flush_entries)
        .with_fast_open(args.fast_open);
    store_config.verify_replay = !args.no_verify_replay;
    if let Some(t) = tiers {
        store_config = store_config.with_tiers(t);
    }
    if let Some(sk) = vrf_secret {
        store_config = store_config.with_vrf_secret(sk);
    } else {
        eprintln!("fmn_server: no --vrf-secret-file / --vrf-secret-seed: serving only, commits will be refused");
    }

    let t0 = std::time::Instant::now();
    let service = Arc::new(KtService::open(&args.dir, store_config)?);
    let head = service.head();
    eprintln!(
        "fmn_server: opened {} in {:.1}s — epoch {}, {} entries in {} leaves, {} trees",
        args.dir.display(),
        t0.elapsed().as_secs_f64(),
        head.epoch,
        head.n_entries,
        head.n_leaves,
        head.n_trees
    );

    let workers = args.workers.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map_or(4, |n| n.get().saturating_sub(2).max(1))
    });
    let app = App::new(
        Arc::clone(&service),
        HttpConfig { workers, queue_depth: args.queue_depth, allow_admin: args.admin },
    );

    // The epoch pipeline is CPU- and fsync-heavy and takes the store's
    // write lock: it runs on its own thread, never on the runtime.
    let stop = Arc::new(AtomicBool::new(false));
    let ticker = if args.epoch_secs > 0 {
        let service = Arc::clone(&service);
        let stop = Arc::clone(&stop);
        Some(std::thread::Builder::new().name("fmn-epoch".into()).spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                for _ in 0..args.epoch_secs * 10 {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                let ts = merkle_bloom::server::http::unix_seconds();
                match service.commit_pending(ts) {
                    Ok(Some(info)) => eprintln!(
                        "fmn_server: epoch {} committed — {} ops, {} entries in {} leaves, {:.1}ms",
                        info.epoch,
                        info.n_ops,
                        info.n_entries,
                        info.n_leaves,
                        info.commit_micros as f64 / 1000.0
                    ),
                    Ok(None) => {}
                    Err(e) => eprintln!("fmn_server: epoch commit failed: {e}"),
                }
            }
        })?)
    } else {
        None
    };

    let runtime = tokio::runtime::Builder::new_multi_thread()
        // I/O only — proving is on the prover threads.
        .worker_threads(2)
        .enable_all()
        .build()?;
    let result = runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&args.listen).await?;
        eprintln!(
            "fmn_server: listening on http://{} — {workers} prover workers, epoch tick {}s{}",
            listener.local_addr()?,
            args.epoch_secs,
            if args.admin { ", admin enabled" } else { "" }
        );
        axum::serve(listener, router(app))
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
                eprintln!("fmn_server: shutting down");
            })
            .await
    });

    stop.store(true, Ordering::Relaxed);
    if let Some(t) = ticker {
        let _ = t.join();
    }
    // Commit whatever is still queued so a clean shutdown loses nothing.
    match service.commit_pending(merkle_bloom::server::http::unix_seconds()) {
        Ok(Some(info)) => eprintln!("fmn_server: final epoch {} committed", info.epoch),
        Ok(None) => {}
        Err(e) => eprintln!("fmn_server: final commit failed: {e}"),
    }
    result
}
