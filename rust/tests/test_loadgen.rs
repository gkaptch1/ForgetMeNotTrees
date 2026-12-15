//! The load driver, in both drive modes.
//!
//! These are short runs, not benchmarks: what they pin is that the
//! driver actually exercises the system (epochs commit, queries answer,
//! proofs verify), that in-process and HTTP report the same *shape* of
//! results, and that verification is real — a driver whose verification
//! silently never runs would be worse than useless in a soak.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use merkle_bloom::loadgen::driver::{self, Backend, Http, InProcess, RunConfig};
use merkle_bloom::loadgen::stats::{Op, Outcome, RunLabel};
use merkle_bloom::server::http::{router, App, HttpConfig};
use merkle_bloom::server::KtService;
use merkle_bloom::store::{StoreConfig, TierPolicy};

const M: u32 = 14;
const K: u32 = 2;
const LAM: u32 = 256;

mod common;

fn test_dir(name: &str) -> PathBuf {
    common::scratch_dir("test-loadgen", name)
}

/// Leaves per bucket: 64, which is bucket height 6 — exactly the
/// top of `store_config`'s tier stack (band floor 3, dense band at 6).
///
/// A tier only exists at or below bucket height, so the grid has to reach
/// the dense floor; with a smaller bucket the band floor itself would sit
/// above it and no artifact could be stored at all.
const L: u64 = 64;

fn store_config() -> StoreConfig {
    common::store_config(M, K, LAM)
        .with_bucket_leaves(L)
        .with_min_meta_level(3)
        .with_tiers(TierPolicy::full_coverage(3, 6, 3))
}

/// A short, verification-heavy run: every response checked.
fn config() -> RunConfig {
    RunConfig {
        seed: 7,
        duration_secs: 3,
        warmup_labels: 256,
        warmup_batch: 128,
        tick_ms: 300,
        update_mode: "synthetic".into(),
        ops_per_epoch: 64,
        update_fraction: 0.8,
        closed_workers: 2,
        lookup_share: 0.7,
        verify_fraction: 1.0,
        m: M,
        k: K,
        lam: LAM,
        bucket_leaves: L,
        ..RunConfig::default()
    }
}

fn service(dir: &Path) -> Arc<KtService> {
    Arc::new(KtService::open(dir, store_config()).expect("open service"))
}

#[test]
fn in_process_run_verifies_every_response() {
    let dir = test_dir("in-process");
    let backend: Arc<dyn Backend> = Arc::new(InProcess::new(service(&dir), 2));
    let stats = driver::run(backend, config()).expect("run");

    assert_eq!(stats.verify_failures(), 0, "{}", stats.report());
    assert!(stats.epochs >= 2, "no epochs committed: {}", stats.report());
    assert!(stats.entries >= 256, "warm-up labels missing: {}", stats.report());

    let lookup = stats.ops.get(&Op::Lookup).expect("lookup stats");
    assert!(lookup.ok > 10, "too few lookups: {}", stats.report());
    assert_eq!(lookup.errors, 0, "lookup errors: {}", stats.report());
    assert_eq!(lookup.verified, lookup.ok, "verify_fraction 1.0 must verify all");
    assert!(lookup.mean_bytes() > 100.0, "proof bytes look empty");

    let monitor = stats.ops.get(&Op::Monitor).expect("monitor stats");
    assert!(monitor.ok > 5, "too few monitoring calls: {}", stats.report());
    assert_eq!(monitor.verified, monitor.ok);

    // Throughput normalization and the report/CSV surface.
    assert!(stats.rate(Op::Lookup) > 0.0);
    assert!((stats.rate_per_core(Op::Lookup) - stats.rate(Op::Lookup) / 2.0).abs() < 1e-6);
    let label = RunLabel { run: "t".into(), m: 10, ..Default::default() };
    let csv = stats.to_csv(&label);
    assert!(csv.lines().count() >= 3);
    assert!(stats.report().contains("lookup"));
    #[cfg(target_os = "linux")]
    assert!(stats.rusage.is_some(), "getrusage figures missing on Linux");
}

/// `since=last-epoch` monitors over identities the run did not write itself
/// (no warm-up, no ledger) — including every identity with an entry earlier
/// in since's bucket. Here every leaf sits in one open bucket, so that is
/// most of the universe. A monitor needs only `(identity, since)`: every
/// answer must verify, none may error.
#[test]
fn last_epoch_monitors_over_existing_labels_all_verify() {
    let dir = test_dir("p6-last-epoch");
    let svc = service(&dir);
    let backend: Arc<dyn Backend> = Arc::new(InProcess::new(Arc::clone(&svc), 2));
    let build = driver::run(Arc::clone(&backend), config()).expect("build run");
    let head = svc.head();
    assert!(head.n_leaves >= 3 && head.n_leaves < L, "one open bucket of several leaves");

    let cfg = RunConfig {
        duration_secs: 2,
        existing_labels: build.universe,
        warmup_labels: 0,
        tick_ms: 0,
        closed_workers: 1,
        lookup_share: 0.0,
        since_policy: "last-epoch".into(),
        verify_fraction: 1.0,
        ledger: false,
        ..config()
    };
    let stats = driver::run(backend, cfg).expect("monitor run");
    let monitor = stats.ops.get(&Op::Monitor).expect("monitor stats");
    assert!(monitor.ok > 20, "too few monitors: {}", stats.report());
    assert_eq!(monitor.errors, 0, "{}", stats.report());
    assert_eq!(monitor.verified, monitor.ok, "every monitor verified: {}", stats.report());
    assert_eq!(stats.verify_failures(), 0, "{}", stats.report());
    // Mostly unchanged (the identity's entry is below head − 1), with the
    // last leaf's identities answering as changes.
    assert!(monitor.changed < monitor.ok, "{}", stats.report());
}

/// The per-op CSV: one row per request, and the rows describe the
/// requests that were actually made.
///
/// The load-bearing column is `covered_leaves` — how many leaves the
/// proof's absence region spans, read from the store's own per-epoch leaf
/// counts. It is what makes cost plottable against the size of the region
/// proved rather than against the mix's nominal shape, so it has to be
/// right: a `since=genesis` monitor covers the whole forest, and a lookup
/// covers everything committed after its own entry.
#[test]
fn per_op_records_describe_every_request() {
    let dir = test_dir("op-records");
    let svc = service(&dir);
    let backend: Arc<dyn Backend> = Arc::new(InProcess::new(Arc::clone(&svc), 2));

    // Build a universe with several epochs, so epoch windows differ.
    let stats = driver::run(Arc::clone(&backend), config()).expect("build run");
    assert!(stats.epochs >= 2, "{}", stats.report());
    let head = svc.head();

    // Query-only, so head stays put and the epoch table is exact.
    let cfg = RunConfig {
        duration_secs: 2,
        existing_labels: stats.universe,
        warmup_labels: 0,
        tick_ms: 0,
        closed_workers: 2,
        lookup_share: 0.5,
        since_policy: "genesis".into(),
        verify_fraction: 1.0,
        record_ops: true,
        ..config()
    };
    let stats = driver::run(backend, cfg).expect("measured run");
    assert_eq!(stats.verify_failures(), 0, "{}", stats.report());

    let requests: u64 = [Op::Lookup, Op::Monitor]
        .iter()
        .filter_map(|op| stats.ops.get(op))
        .map(|s| s.ok + s.errors + s.shed)
        .sum();
    assert!(requests > 20, "too few requests to judge: {}", stats.report());
    assert_eq!(
        stats.op_records.len() as u64,
        requests,
        "every request must produce exactly one row"
    );

    let (mut lookups, mut monitors) = (0u64, 0u64);
    for r in &stats.op_records {
        assert!(r.label_index < stats.universe, "index outside the universe: {r:?}");
        assert!(r.worker < 2, "unknown worker id: {r:?}");
        assert_eq!(r.verified, Some(true), "verify_fraction 1.0 leaves no NA: {r:?}");
        let covered = r.covered_leaves.expect("in-process backend has the epoch table");
        match r.op {
            Op::Lookup => {
                lookups += 1;
                assert_eq!(r.outcome, Outcome::Ok, "{r:?}");
                let entry = r.entry_epoch.expect("a lookup proves an entry");
                assert!(entry <= r.head_epoch, "entry from the future: {r:?}");
                // Absence covers (entry, head]: at most the whole forest,
                // and nothing at all for an entry in the newest epoch.
                assert!(covered <= head.n_leaves, "{covered} > forest: {r:?}");
                assert!(r.bytes > 0 && r.micros > 0, "{r:?}");
            }
            Op::Monitor => {
                monitors += 1;
                assert_eq!(r.since_epoch, Some(0), "since-policy genesis: {r:?}");
                if r.outcome == Outcome::Unchanged {
                    // Genesis sits below every entry, so the window is the
                    // entire forest.
                    assert_eq!(
                        covered, head.n_leaves,
                        "a genesis monitor covers every leaf: {r:?}"
                    );
                    assert!(r.script_bytes > 0, "absence script is the answer: {r:?}");
                }
            }
            other => panic!("query workers only issue lookups and monitors, got {other:?}"),
        }
    }
    assert!(lookups > 0 && monitors > 0, "the split produced only one op kind");

    // And the rendered file: one line per record plus a header, and every
    // row lines up with it. The default mixes are weighted
    // (`recent:4=0.9,uniform=0.09,...`), so this only holds if the
    // comma-bearing fields are quoted.
    let mut out = Vec::new();
    let label = RunLabel { run: "cell".into(), m: M, ..Default::default() };
    stats.write_ops_csv(&mut out, &label, true).expect("write");
    let text = String::from_utf8(out).expect("utf8");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), stats.op_records.len() + 1);
    let cols = lines[0].split(',').count();
    for line in &lines[1..] {
        assert_eq!(csv_fields(line).len(), cols, "ragged row: {line}");
    }
    assert!(
        csv_fields(lines[1])[1].contains(','),
        "this run's mixes are weighted; the quoting is what is under test"
    );
}

/// Minimal RFC4180 field split — a plain `split(',')` cannot check a file
/// whose whole point is that some fields legally contain commas.
fn csv_fields(line: &str) -> Vec<String> {
    let (mut out, mut cur, mut quoted) = (Vec::new(), String::new(), false);
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

/// The window-sweep cell for the paper: absent labels + a uniform since
/// bound. An absent label has no entry to reveal, so EVERY answer must be
/// an Unchanged pure-absence proof regardless of the bound — the one mix
/// where a non-genesis bound can run fully verified (no at-bound reveal
/// exists to trip the strict verifier). The per-op rows must show the
/// bound actually sweeping and the covered window following it.
#[test]
fn absent_labels_with_uniform_since_sweep_verified_unchanged_windows() {
    let dir = test_dir("absent-uniform");
    let svc = service(&dir);
    let backend: Arc<dyn Backend> = Arc::new(InProcess::new(Arc::clone(&svc), 2));
    driver::run(Arc::clone(&backend), config()).expect("build run");
    let head = svc.head();
    assert!(head.epoch >= 3, "need several epochs to sweep");

    let stats = driver::run(
        backend,
        RunConfig {
            duration_secs: 2,
            existing_labels: head.n_leaves,
            warmup_labels: 0,
            tick_ms: 0,
            closed_workers: 2,
            lookup_share: 0.0,
            monitor_mix: "absent".into(),
            since_policy: "uniform".into(),
            verify_fraction: 1.0,
            record_ops: true,
            ..config()
        },
    )
    .expect("absent monitor run");

    let monitor = stats.ops.get(&Op::Monitor).expect("monitor stats");
    assert!(monitor.ok > 20, "too few monitors: {}", stats.report());
    assert_eq!(monitor.errors, 0, "absent labels must not error: {}", stats.report());
    assert_eq!(monitor.changed, 0, "an absent label can never have changed");
    assert_eq!(monitor.verified, monitor.ok, "the whole point: verification stays on");
    assert_eq!(stats.verify_failures(), 0, "{}", stats.report());

    let mut bounds = std::collections::HashSet::new();
    for r in &stats.op_records {
        assert_eq!(r.outcome, Outcome::Unchanged, "{r:?}");
        assert!(r.label_index >= (1 << 40), "absent index in the real range: {r:?}");
        let since = r.since_epoch.expect("monitors record their bound");
        assert!(since < r.head_epoch, "empty window drawn: {r:?}");
        bounds.insert(since);
        // The proof's window follows the bound exactly.
        assert!(r.script_bytes > 0, "{r:?}");
    }
    assert!(
        bounds.len() >= (head.epoch as usize / 2).min(4),
        "since bound did not sweep: {bounds:?}"
    );
    // Genesis-bounded draws must cover the whole forest, and near-head
    // draws only its tail — the x-axis the cell exists to produce.
    let covered: Vec<u64> = stats
        .op_records
        .iter()
        .map(|r| (r.since_epoch.unwrap(), r.covered_leaves.expect("in-process table")))
        .map(|(_, c)| c)
        .collect();
    let max = *covered.iter().max().unwrap();
    let min = *covered.iter().min().unwrap();
    assert_eq!(max, head.n_leaves, "a since=0 draw covers every leaf");
    assert!(min < max, "windows all identical; the sweep is not sweeping");
}

/// Regression: epochs committed DURING the run must extend the leaf
/// table, not fall off the end of it.
///
/// The table is read once at startup. When epochs tick, an answer can
/// name a head newer than anything in it — and the first version of this
/// code clamped to the table's end, so a proof spanning three fresh
/// epochs reported a window of ZERO leaves. That is the worst kind of
/// wrong: a plausible number, indistinguishable from a genuine
/// same-epoch answer, in the runs (the soak) where the window is the
/// whole point.
#[test]
fn covered_leaves_tracks_epochs_committed_during_the_run() {
    let dir = test_dir("op-records-ticking");
    let svc = service(&dir);
    let backend: Arc<dyn Backend> = Arc::new(InProcess::new(Arc::clone(&svc), 2));
    driver::run(Arc::clone(&backend), config()).expect("build run");

    let stats = driver::run(
        Arc::clone(&backend),
        RunConfig {
            existing_labels: svc.head().n_leaves,
            warmup_labels: 0,
            // Keep ticking, and keep the queries on labels old enough to
            // predate several of those ticks.
            tick_ms: 250,
            lookup_share: 1.0,
            lookup_mix: "oldest:0.5".into(),
            verify_fraction: 0.0,
            record_ops: true,
            ..config()
        },
    )
    .expect("ticking run");
    assert!(stats.epochs >= 2, "no epochs ticked: {}", stats.report());

    let spanning: Vec<_> = stats
        .op_records
        .iter()
        .filter(|r| r.entry_epoch.is_some_and(|e| e < r.head_epoch))
        .collect();
    assert!(
        spanning.len() > 10,
        "no proofs spanned an epoch boundary, so this proves nothing: {}",
        stats.report()
    );
    for r in spanning {
        let covered = r
            .covered_leaves
            .unwrap_or_else(|| panic!("window went unmeasured: {r:?}"));
        assert!(
            covered > 0,
            "entry in epoch {:?} with head {} must span the leaves committed \
             between them, got 0: {r:?}",
            r.entry_epoch,
            r.head_epoch
        );
    }
}

/// `query_seed` varies the draws without touching the label space.
///
/// The trap it exists to avoid: `seed` keys the PRF labels themselves, so
/// varying it against a built store asks for labels that do not exist and
/// every lookup answers NotFound. A fresh `query_seed` must give fresh
/// draws with ZERO errors — and the same `query_seed` must replay the
/// same stream (that determinism is what every controlled comparison in
/// the result history rests on).
#[test]
fn query_seed_changes_draws_but_not_the_label_space() {
    let dir = test_dir("query-seed");
    let svc = service(&dir);
    let backend: Arc<dyn Backend> = Arc::new(InProcess::new(Arc::clone(&svc), 2));
    let build = driver::run(Arc::clone(&backend), config()).expect("build run");

    let cell = |query_seed: Option<u64>| RunConfig {
        duration_secs: 2,
        existing_labels: build.universe,
        warmup_labels: 0,
        tick_ms: 0,
        closed_workers: 1,
        lookup_share: 1.0,
        verify_fraction: 0.0,
        record_ops: true,
        query_seed,
        ..config()
    };
    let indices = |stats: &merkle_bloom::loadgen::RunStats| -> Vec<u64> {
        stats.op_records.iter().map(|r| r.label_index).collect()
    };

    let base = driver::run(Arc::clone(&backend), cell(None)).expect("base");
    let replay = driver::run(Arc::clone(&backend), cell(None)).expect("replay");
    let fresh = driver::run(Arc::clone(&backend), cell(Some(9009))).expect("fresh");

    for (name, s) in [("base", &base), ("replay", &replay), ("fresh", &fresh)] {
        let lookup = s.ops.get(&Op::Lookup).expect("lookups");
        assert!(lookup.ok > 20, "{name}: too few requests: {}", s.report());
        assert_eq!(
            lookup.errors, 0,
            "{name}: NotFound means the label space moved: {}",
            s.report()
        );
    }

    let (b, r, f) = (indices(&base), indices(&replay), indices(&fresh));
    let n = b.len().min(r.len()).min(f.len()).min(50);
    assert!(n >= 20, "not enough overlap to compare");
    assert_eq!(b[..n], r[..n], "same query_seed must replay the same stream");
    assert_ne!(b[..n], f[..n], "a fresh query_seed must change the draws");
}

/// Warm-up passes must not leak into the analysis file, and a run that
/// did not ask for records must not pay for them.
#[test]
fn op_records_are_off_unless_requested() {
    let dir = test_dir("op-records-off");
    let backend: Arc<dyn Backend> = Arc::new(InProcess::new(service(&dir), 2));
    let stats = driver::run(backend, config()).expect("run");
    assert!(stats.ops.get(&Op::Lookup).expect("lookups").ok > 0);
    assert!(
        stats.op_records.is_empty(),
        "record_ops defaults off; {} rows collected",
        stats.op_records.len()
    );
}

/// Trust on first use, through the whole driver. Epochs tick during this
/// run and every response is verified, so the adopted auditor also has to
/// handle lag — which it does by re-adopting, since it holds no root
/// blooms and must never pretend to audit a merge.
#[test]
fn bootstrap_auditor_verifies_without_walking_the_chain() {
    let dir = test_dir("auditor-bootstrap");
    let backend: Arc<dyn Backend> = Arc::new(InProcess::new(service(&dir), 2));
    let cfg = RunConfig { auditor_bootstrap: true, ..config() };
    let stats = driver::run(backend, cfg).expect("run");

    assert_eq!(stats.verify_failures(), 0, "{}", stats.report());
    assert!(stats.epochs >= 2, "no epochs committed: {}", stats.report());

    let lookup = stats.ops.get(&Op::Lookup).expect("lookup stats");
    assert!(lookup.ok > 10, "too few lookups: {}", stats.report());
    assert_eq!(
        lookup.verified, lookup.ok,
        "an adopted auditor must still verify every answer: {}",
        stats.report()
    );
    let monitor = stats.ops.get(&Op::Monitor).expect("monitor stats");
    assert_eq!(monitor.verified, monitor.ok, "{}", stats.report());
}

/// The two auditor modes are refused together rather than one silently
/// winning: a state file must only ever mean audited, and an adopted head
/// written into one would make the NEXT run believe it inherited a chain
/// it never walked.
#[test]
fn bootstrap_and_auditor_state_are_mutually_exclusive() {
    let dir = test_dir("auditor-both");
    let backend: Arc<dyn Backend> = Arc::new(InProcess::new(service(&dir), 2));
    let cfg = RunConfig {
        auditor_bootstrap: true,
        auditor_state: Some(dir.join("auditor")),
        ..config()
    };
    let err = driver::run(backend, cfg).expect_err("both modes must be refused");
    assert!(err.contains("mutually exclusive"), "unexpected error: {err}");
}

/// The durable auditor: run 2 resumes from run 1's audited chain instead
/// of genesis, the state file advances as epochs commit, and — the
/// non-vacuity check — a tampered state file fails the load rather than
/// silently starting over.
#[test]
fn auditor_state_resumes_across_runs() {
    let dir = test_dir("auditor-state");
    let svc = service(&dir);
    let state_dir = dir.join("auditor");
    let mut cfg = config();
    cfg.auditor_state = Some(state_dir.clone());
    // Kept deliberately light: this file's tests run concurrently, and
    // three verification-heavy runs back-to-back can starve the trace
    // test's tick window on a laptop.
    cfg.duration_secs = 2;
    cfg.closed_workers = 1;
    cfg.ops_per_epoch = 32;

    let backend: Arc<dyn Backend> = Arc::new(InProcess::new(Arc::clone(&svc), 1));
    let stats = driver::run(Arc::clone(&backend), cfg.clone()).expect("run 1");
    assert_eq!(stats.verify_failures(), 0, "{}", stats.report());
    let state_file = state_dir.join("state.bin");
    let after_run1 = std::fs::read(&state_file).expect("state.bin written");

    // Run 2 continues the same store: the universe is already registered,
    // ticks commit further epochs, verification stays anchored, and the
    // saved chain advances past run 1's.
    cfg.existing_labels = stats.universe;
    cfg.warmup_labels = 0;
    let stats2 = driver::run(Arc::clone(&backend), cfg.clone()).expect("run 2");
    assert_eq!(stats2.verify_failures(), 0, "{}", stats2.report());
    assert!(stats2.epochs >= 1, "run 2 committed no epochs: {}", stats2.report());
    let after_run2 = std::fs::read(&state_file).expect("state.bin still there");
    assert_ne!(after_run1, after_run2, "state file did not advance");

    // Tamper: flip one byte mid-file. The crc must reject it — proof the
    // state is actually loaded, not recreated from genesis.
    let mut bytes = after_run2;
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x40;
    std::fs::write(&state_file, &bytes).expect("write tampered state");
    let err = driver::run(backend, cfg).expect_err("tampered state must fail the run");
    assert!(err.contains("auditor state"), "unexpected error: {err}");
}

/// Loopback binding is not available in every sandbox (and a remote VM may
/// not allow it). The HTTP tests skip rather than fail there — the
/// in-process service tests cover the same proving and verification
/// logic, and `FMN_SKIP_HTTP_TESTS=1` forces the skip.
fn loopback_available() -> bool {
    if std::env::var_os("FMN_SKIP_HTTP_TESTS").is_some() {
        eprintln!("skipping HTTP test: FMN_SKIP_HTTP_TESTS is set");
        return false;
    }
    match std::net::TcpListener::bind("127.0.0.1:0") {
        Ok(_) => true,
        Err(e) => {
            eprintln!("skipping HTTP test: cannot bind loopback ({e})");
            false
        }
    }
}

/// The same driver against a real server: HTTP must add transport, not
/// behaviour.
#[test]
fn http_run_matches_in_process_behaviour() {
    if !loopback_available() {
        return;
    }
    let dir = test_dir("http");
    let service = service(&dir);
    let app = App::new(
        Arc::clone(&service),
        HttpConfig { workers: 2, queue_depth: 128, allow_admin: true },
    );
    let (addr_tx, addr_rx) = std::sync::mpsc::channel::<SocketAddr>();
    let (shutdown, shutdown_rx) = tokio::sync::oneshot::channel();
    let serve_app = Arc::clone(&app);
    let joiner = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("runtime");
        rt.block_on(async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
            addr_tx.send(listener.local_addr().unwrap()).expect("addr");
            axum::serve(listener, router(serve_app))
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await
                .expect("serve");
        });
    });
    let addr = addr_rx.recv().expect("server address");
    let base = format!("http://{addr}");

    // The driver reads the server's prover-worker count from /metrics.
    assert_eq!(Http::probe_cores(&base, L), Some(2));

    let backend: Arc<dyn Backend> = Arc::new(Http::new(&base, 2, L));
    let stats = driver::run(backend, config()).expect("run");

    assert_eq!(stats.verify_failures(), 0, "{}", stats.report());
    assert!(stats.epochs >= 2, "{}", stats.report());
    let lookup = stats.ops.get(&Op::Lookup).expect("lookup stats");
    assert!(lookup.ok > 10, "{}", stats.report());
    assert_eq!(lookup.errors, 0, "{}", stats.report());
    assert_eq!(lookup.verified, lookup.ok);
    assert!(lookup.mean_bytes() > 100.0);

    let _ = shutdown.send(());
    let _ = joiner.join();
    drop(app);
}

/// Open-loop mode drives at an offered rate and reports what it achieved.
#[test]
fn open_loop_respects_the_offered_rate() {
    let dir = test_dir("open-loop");
    let backend: Arc<dyn Backend> = Arc::new(InProcess::new(service(&dir), 2));
    let cfg = RunConfig {
        duration_secs: 3,
        closed_workers: 0,
        open_workers: 2,
        lookup_rate: 60.0,
        monitor_rate: 20.0,
        tick_ms: 0, // query-only: no epochs during the measured phase
        verify_fraction: 0.5,
        ..config()
    };
    let stats = driver::run(backend, cfg).expect("run");
    assert_eq!(stats.verify_failures(), 0, "{}", stats.report());
    assert_eq!(stats.epochs, 0, "tick_ms 0 must not commit epochs");

    let lookup = stats.ops.get(&Op::Lookup).expect("lookup stats");
    let monitor = stats.ops.get(&Op::Monitor).expect("monitor stats");
    // A tiny store answers far faster than the offered rate, so achieved
    // ≈ offered (within Poisson noise over a 3s window).
    let rate = stats.rate(Op::Lookup);
    assert!((30.0..90.0).contains(&rate), "lookup rate {rate}: {}", stats.report());
    let mrate = stats.rate(Op::Monitor);
    assert!((5.0..40.0).contains(&mrate), "monitor rate {mrate}: {}", stats.report());
    assert!(lookup.verified > 0 && monitor.verified > 0, "sampling never verified");
    assert!(lookup.verified < lookup.ok, "0.5 sampling verified everything");
}

/// Trace mode replays the shipped WhatsApp captures.
#[test]
fn trace_mode_replays_the_shipped_capture() {
    let dir = test_dir("trace");
    let backend: Arc<dyn Backend> = Arc::new(InProcess::new(service(&dir), 1));
    let trace = concat!(env!("CARGO_MANIFEST_DIR"), "/data/feb_1_2026.csv");
    let cfg = RunConfig {
        duration_secs: 3,
        // The capture's epochs are ~8k ops; scale the run down by
        // driving only a couple of ticks.
        tick_ms: 1200,
        update_mode: format!("trace:{trace}"),
        // Big enough that ONE epoch clears the leaves assertion: a
        // trace epoch's ~7.6k updates dedupe to at most the existing
        // universe, so at 128 labels an epoch was ~630 leaves and the
        // assertion silently depended on a second tick fitting into the
        // 3s window — flaky under concurrent test load.
        warmup_labels: 4096,
        warmup_batch: 4096,
        closed_workers: 1,
        verify_fraction: 0.25,
        ..config()
    };
    let stats = driver::run(backend, cfg).expect("run");
    assert_eq!(stats.verify_failures(), 0, "{}", stats.report());
    assert!(stats.epochs >= 1, "{}", stats.report());
    // The February trace is ~460–510 new + ~7.6–7.8k updates per epoch,
    // so one replayed epoch commits thousands of entries (however few
    // leaves the cap packs them into).
    assert!(
        stats.entries > 1000,
        "trace epoch looks too small: {}",
        stats.report()
    );
    assert!(stats.ops.get(&Op::Commit).expect("commit stats").ok >= 1);
}
