//! The axum HTTP layer over [`KtService`].
//!
//! Concurrency model: **tokio does I/O only.**
//! Proving never runs on a runtime worker; it runs on a fixed pool of
//! plain OS threads, one request at a time each, so a request costs
//! exactly one core and throughput is `cores × req/s/core`. Handlers
//! push a job onto a bounded channel and await a oneshot reply; when the
//! queue is full the request is rejected with 503 rather than silently
//! queued, which is what makes open-loop load measurements honest.
//!
//! Bodies are `application/octet-stream` carrying [`crate::server::wire`]
//! messages — the proof encodings are the frozen ones, so a response can
//! be piped straight into a verifier (and inspected with curl). Labels
//! ride in URL paths as lowercase hex because they are raw bytes.
//!
//! ```text
//! POST /v1/update              UpdateRequest  -> 202 UpdateAck
//! GET  /v1/head                               -> Head
//! GET  /v1/snapshot                            -> SnapshotResponse
//! GET  /v1/lookup/{id_hex}                    -> LookupResponse
//! GET  /v1/monitor/{id_hex}?since=S           -> 200 MonitorResponse
//!                                                 409 LookupResponse (changed)
//! GET  /v1/audit?from=A&to=B                  -> BundlesResponse
//! GET  /v1/epochs/{e}/bundle                  -> raw stored bundle blob
//! POST /v1/admin/commit                       -> CommitAck   (opt-in)
//! GET  /healthz                               -> "ok"
//! GET  /metrics                               -> text/plain
//! ```

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use hdrhistogram::Histogram;
use tokio::sync::oneshot;

use super::service::{KtService, MonitorOutcome, ServiceError};
use super::wire::{
    encode, from_hex, BundlesResponse, CommitAck, LookupResponse, UpdateRequest, Wire,
};

const OCTET_STREAM: &str = "application/octet-stream";

#[derive(Debug, Clone)]
pub struct HttpConfig {
    /// Prover worker threads — the machine's proving parallelism. One
    /// request occupies one worker for its whole proof.
    pub workers: usize,
    /// Jobs that may wait for a worker before requests are shed (503).
    pub queue_depth: usize,
    /// Expose `POST /v1/admin/commit` (forces an epoch tick). Off by
    /// default; the loadgen and the tests turn it on for deterministic
    /// epoch boundaries.
    pub allow_admin: bool,
}

impl Default for HttpConfig {
    fn default() -> Self {
        HttpConfig {
            workers: std::thread::available_parallelism().map_or(4, |n| n.get()),
            queue_depth: 1024,
            allow_admin: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Prover pool
// ---------------------------------------------------------------------------

/// What a prover worker does. Everything here is CPU-bound or reads the
/// store; nothing async happens on a worker.
enum Job {
    Lookup {
        label: Vec<u8>,
        reply: Reply,
    },
    Monitor {
        label: Vec<u8>,
        /// 0-based leaf position, inclusive.
        since: u64,
        reply: Reply,
    },
    Bundles {
        from: u64,
        to: u64,
        reply: Reply,
    },
    /// One epoch bundle, raw store bytes (no wire envelope).
    Bundle {
        epoch: u64,
        reply: Reply,
    },
    Commit {
        reply: Reply,
    },
}

/// A worker's answer: the HTTP status and the encoded body.
type Reply = oneshot::Sender<Result<(StatusCode, Vec<u8>), ServiceError>>;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum OpKind {
    Lookup,
    Monitor,
    Audit,
    Commit,
}

impl OpKind {
    fn name(self) -> &'static str {
        match self {
            OpKind::Lookup => "lookup",
            OpKind::Monitor => "monitor",
            OpKind::Audit => "audit",
            OpKind::Commit => "commit",
        }
    }
}

/// Per-worker latency histograms. Each worker owns its own set, so
/// recording is an uncontended lock; `/metrics` merges them.
struct WorkerHists {
    lookup: Histogram<u64>,
    monitor: Histogram<u64>,
    audit: Histogram<u64>,
    commit: Histogram<u64>,
}

impl WorkerHists {
    fn new() -> WorkerHists {
        // 1 µs .. 5 min, 3 significant figures.
        let h = || Histogram::<u64>::new_with_bounds(1, 300_000_000, 3).expect("histogram bounds");
        WorkerHists { lookup: h(), monitor: h(), audit: h(), commit: h() }
    }

    fn get_mut(&mut self, kind: OpKind) -> &mut Histogram<u64> {
        match kind {
            OpKind::Lookup => &mut self.lookup,
            OpKind::Monitor => &mut self.monitor,
            OpKind::Audit => &mut self.audit,
            OpKind::Commit => &mut self.commit,
        }
    }

    fn get(&self, kind: OpKind) -> &Histogram<u64> {
        match kind {
            OpKind::Lookup => &self.lookup,
            OpKind::Monitor => &self.monitor,
            OpKind::Audit => &self.audit,
            OpKind::Commit => &self.commit,
        }
    }
}

struct PoolStats {
    hists: Vec<Mutex<WorkerHists>>,
    /// Requests shed because every worker was busy and the queue was full.
    shed: AtomicU64,
    /// Requests that reached a worker.
    served: AtomicU64,
    /// Requests currently queued or in a worker.
    inflight: AtomicU64,
}

impl PoolStats {
    fn record(&self, worker: usize, kind: OpKind, started: Instant) {
        let micros = started.elapsed().as_micros().min(300_000_000) as u64;
        let mut h = self.hists[worker].lock().expect("hist lock");
        h.get_mut(kind).saturating_record(micros.max(1));
    }

    /// Merge every worker's histogram for one op kind.
    fn merged(&self, kind: OpKind) -> Histogram<u64> {
        let mut total =
            Histogram::<u64>::new_with_bounds(1, 300_000_000, 3).expect("histogram bounds");
        for slot in &self.hists {
            let h = slot.lock().expect("hist lock");
            total.add(h.get(kind)).expect("compatible histograms");
        }
        total
    }
}

/// The shared handler state: the service, the prover pool, and its stats.
pub struct App {
    service: Arc<KtService>,
    tx: Sender<Job>,
    stats: Arc<PoolStats>,
    config: HttpConfig,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl App {
    /// Build the app and start `config.workers` prover threads.
    pub fn new(service: Arc<KtService>, config: HttpConfig) -> Arc<App> {
        let workers = config.workers.max(1);
        let (tx, rx) = bounded::<Job>(config.queue_depth.max(1));
        let stats = Arc::new(PoolStats {
            hists: (0..workers).map(|_| Mutex::new(WorkerHists::new())).collect(),
            shed: AtomicU64::new(0),
            served: AtomicU64::new(0),
            inflight: AtomicU64::new(0),
        });
        let handles = (0..workers)
            .map(|id| {
                let rx: Receiver<Job> = rx.clone();
                let service = Arc::clone(&service);
                let stats = Arc::clone(&stats);
                std::thread::Builder::new()
                    .name(format!("fmn-prover-{id}"))
                    .spawn(move || worker_loop(id, rx, service, stats))
                    .expect("spawn prover worker")
            })
            .collect();
        Arc::new(App { service, tx, stats, config, workers: handles })
    }

    pub fn service(&self) -> &Arc<KtService> {
        &self.service
    }

    /// Hand a job to the pool and await its reply. Full queue → 503.
    async fn dispatch(&self, make: impl FnOnce(Reply) -> Job) -> Response {
        let (reply_tx, reply_rx) = oneshot::channel();
        match self.tx.try_send(make(reply_tx)) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                self.stats.shed.fetch_add(1, Ordering::Relaxed);
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    [(header::RETRY_AFTER, "1")],
                    "prover queue full\n",
                )
                    .into_response();
            }
            Err(TrySendError::Disconnected(_)) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, "prover pool stopped\n")
                    .into_response()
            }
        }
        self.stats.inflight.fetch_add(1, Ordering::Relaxed);
        let out = reply_rx.await;
        self.stats.inflight.fetch_sub(1, Ordering::Relaxed);
        match out {
            Ok(Ok((status, body))) => octet(status, body),
            Ok(Err(e)) => service_error(e),
            Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "prover worker vanished\n").into_response(),
        }
    }
}

impl Drop for App {
    fn drop(&mut self) {
        // Dropping the sender ends every worker's recv loop.
        let (dead, _) = bounded(1);
        let tx = std::mem::replace(&mut self.tx, dead);
        drop(tx);
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_loop(id: usize, rx: Receiver<Job>, service: Arc<KtService>, stats: Arc<PoolStats>) {
    while let Ok(job) = rx.recv() {
        stats.served.fetch_add(1, Ordering::Relaxed);
        let started = Instant::now();
        let kind = match job {
            Job::Lookup { label, reply } => {
                let out = service.lookup(&label).and_then(ok_body::<LookupResponse>);
                let _ = reply.send(out);
                OpKind::Lookup
            }
            Job::Monitor { label, since, reply } => {
                // Unchanged → 200 + MonitorResponse; Changed → 409 +
                // LookupResponse for the newer entry (both proof-backed;
                // the envelope's kind byte distinguishes them too).
                let out = service.monitor(&label, since).and_then(|outcome| match outcome {
                    MonitorOutcome::Unchanged(r) => {
                        encode_body(r).map(|b| (StatusCode::OK, b))
                    }
                    MonitorOutcome::Changed(r) => {
                        encode_body(r).map(|b| (StatusCode::CONFLICT, b))
                    }
                });
                let _ = reply.send(out);
                OpKind::Monitor
            }
            Job::Bundles { from, to, reply } => {
                let out = service.bundles(from, to).and_then(ok_body::<BundlesResponse>);
                let _ = reply.send(out);
                OpKind::Audit
            }
            Job::Bundle { epoch, reply } => {
                let out = service.bundle_bytes(epoch).map(|b| (StatusCode::OK, b));
                let _ = reply.send(out);
                OpKind::Audit
            }
            Job::Commit { reply } => {
                let out = service.commit_pending(unix_seconds()).and_then(|info| {
                    let ack = match info {
                        Some(i) => CommitAck {
                            epoch: i.epoch,
                            n_ops: i.n_ops,
                            n_leaves: i.n_leaves,
                            n_entries: i.n_entries,
                            root: i.root,
                            commit_micros: i.commit_micros,
                        },
                        None => {
                            let head = service.head();
                            CommitAck {
                                epoch: head.epoch,
                                n_ops: 0,
                                n_leaves: head.n_leaves,
                                n_entries: head.n_entries,
                                root: head.root,
                                commit_micros: 0,
                            }
                        }
                    };
                    ok_body(ack)
                });
                let _ = reply.send(out);
                OpKind::Commit
            }
        };
        stats.record(id, kind, started);
    }
}

fn encode_body<T: Wire>(msg: T) -> Result<Vec<u8>, ServiceError> {
    encode(&msg).map_err(|e| ServiceError::BadRequest(format!("encode: {e}")))
}

/// Encode a message that is always served with 200.
fn ok_body<T: Wire>(msg: T) -> Result<(StatusCode, Vec<u8>), ServiceError> {
    encode_body(msg).map(|b| (StatusCode::OK, b))
}

/// Wall-clock seconds — the epoch record's timestamp field.
pub fn unix_seconds() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

pub fn router(app: Arc<App>) -> Router {
    let mut r = Router::new()
        .route("/healthz", get(healthz))
        .route("/metrics", get(metrics))
        .route("/v1/head", get(head))
        .route("/v1/snapshot", get(snapshot))
        .route("/v1/update", post(update))
        .route("/v1/lookup/{label}", get(lookup))
        .route("/v1/monitor/{label}", get(monitor))
        .route("/v1/audit", get(audit))
        .route("/v1/epochs/{epoch}/bundle", get(bundle));
    if app.config.allow_admin {
        r = r.route("/v1/admin/commit", post(admin_commit));
    }
    r.with_state(app)
}

fn octet(status: StatusCode, body: Vec<u8>) -> Response {
    (status, [(header::CONTENT_TYPE, OCTET_STREAM)], body).into_response()
}

fn service_error(e: ServiceError) -> Response {
    let status = match e {
        ServiceError::NotFound => StatusCode::NOT_FOUND,
        ServiceError::BadRequest(_) => StatusCode::BAD_REQUEST,
        ServiceError::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        ServiceError::Io(_) | ServiceError::Prover(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, format!("{e}\n")).into_response()
}

async fn healthz() -> &'static str {
    "ok\n"
}

async fn head(State(app): State<Arc<App>>) -> Response {
    match encode(&app.service.head()) {
        Ok(body) => octet(StatusCode::OK, body),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("{e}\n")).into_response(),
    }
}

/// The forest summaries a trust-on-first-use client adopts in place of
/// auditing the chain. Like `/v1/head` this is a bare read — no prover
/// worker, no proof construction — and like `/v1/head` it is the server's
/// CLAIM: what makes it usable is that every subsequent answer is verified
/// against it.
async fn snapshot(State(app): State<Arc<App>>) -> Response {
    match encode(&app.service.snapshot()) {
        Ok(body) => octet(StatusCode::OK, body),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("{e}\n")).into_response(),
    }
}

/// Queueing an update is a mutex push — it does not need a prover worker.
async fn update(State(app): State<Arc<App>>, body: Bytes) -> Response {
    // An update request embeds no proof, so the grid it is parsed under is
    // immaterial; the server's own is the honest value to pass.
    let bucket_leaves = app.service.bucket_leaves();
    let req: UpdateRequest = match super::wire::decode(&body, bucket_leaves) {
        Ok(r) => r,
        Err(e) => return (StatusCode::BAD_REQUEST, format!("{e}\n")).into_response(),
    };
    match app.service.submit(&req.label, &req.value) {
        Ok(ack) => match encode(&ack) {
            Ok(body) => (
                StatusCode::ACCEPTED,
                [(header::CONTENT_TYPE, OCTET_STREAM)],
                body,
            )
                .into_response(),
            Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("{e}\n")).into_response(),
        },
        Err(e) => service_error(e),
    }
}

async fn lookup(State(app): State<Arc<App>>, Path(label): Path<String>) -> Response {
    let Some(label) = from_hex(&label) else {
        return (StatusCode::BAD_REQUEST, "label must be hex\n").into_response();
    };
    app.dispatch(|reply| Job::Lookup { label, reply }).await
}

async fn monitor(
    State(app): State<Arc<App>>,
    Path(label): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let Some(label) = from_hex(&label) else {
        return (StatusCode::BAD_REQUEST, "label must be hex\n").into_response();
    };
    let since = match q.get("since").map(|s| s.parse::<u64>()) {
        Some(Ok(v)) => v,
        Some(Err(_)) => return (StatusCode::BAD_REQUEST, "since must be a u64\n").into_response(),
        None => 0,
    };
    app.dispatch(|reply| Job::Monitor { label, since, reply }).await
}

async fn audit(State(app): State<Arc<App>>, Query(q): Query<HashMap<String, String>>) -> Response {
    let parse = |k: &str, default: u64| match q.get(k).map(|s| s.parse::<u64>()) {
        Some(Ok(v)) => Ok(v),
        Some(Err(_)) => Err(k.to_string()),
        None => Ok(default),
    };
    let from = match parse("from", 1) {
        Ok(v) => v,
        Err(k) => return (StatusCode::BAD_REQUEST, format!("{k} must be a u64\n")).into_response(),
    };
    let to = match parse("to", u64::MAX) {
        Ok(v) => v,
        Err(k) => return (StatusCode::BAD_REQUEST, format!("{k} must be a u64\n")).into_response(),
    };
    app.dispatch(|reply| Job::Bundles { from, to, reply }).await
}

async fn bundle(State(app): State<Arc<App>>, Path(epoch): Path<u64>) -> Response {
    app.dispatch(|reply| Job::Bundle { epoch, reply }).await
}

async fn admin_commit(State(app): State<Arc<App>>) -> Response {
    app.dispatch(|reply| Job::Commit { reply }).await
}

async fn metrics(State(app): State<Arc<App>>) -> Response {
    let m = app.service.metrics();
    let head = app.service.head();
    let mut out = String::with_capacity(2048);
    out.push_str("# FMN key-transparency server metrics\n");
    out.push_str(&format!("fmn_head_epoch {}\n", head.epoch));
    out.push_str(&format!("fmn_leaves {}\n", head.n_leaves));
    out.push_str(&format!("fmn_trees {}\n", head.n_trees));
    out.push_str(&format!("fmn_queue_depth {}\n", m.queue_depth));
    out.push_str(&format!("fmn_updates_queued_total {}\n", m.updates_queued));
    out.push_str(&format!("fmn_updates_rejected_total {}\n", m.updates_rejected));
    out.push_str(&format!("fmn_epochs_committed_total {}\n", m.epochs_committed));
    out.push_str(&format!("fmn_ops_committed_total {}\n", m.ops_committed));
    out.push_str(&format!("fmn_commit_micros_total {}\n", m.commit_micros_total));
    out.push_str(&format!("fmn_commit_micros_max {}\n", m.commit_micros_max));
    out.push_str(&format!("fmn_prover_workers {}\n", app.config.workers.max(1)));
    out.push_str(&format!(
        "fmn_requests_shed_total {}\n",
        app.stats.shed.load(Ordering::Relaxed)
    ));
    out.push_str(&format!(
        "fmn_requests_served_total {}\n",
        app.stats.served.load(Ordering::Relaxed)
    ));
    out.push_str(&format!(
        "fmn_requests_inflight {}\n",
        app.stats.inflight.load(Ordering::Relaxed)
    ));
    for (kind, ok, client_err, server_err) in [
        (OpKind::Lookup, m.lookup.ok, m.lookup.client_err, m.lookup.server_err),
        (OpKind::Monitor, m.monitor.ok, m.monitor.client_err, m.monitor.server_err),
        (OpKind::Audit, m.bundles.ok, m.bundles.client_err, m.bundles.server_err),
        (OpKind::Commit, m.epochs_committed, 0, 0),
    ] {
        let name = kind.name();
        out.push_str(&format!("fmn_{name}_total{{result=\"ok\"}} {ok}\n"));
        out.push_str(&format!("fmn_{name}_total{{result=\"client_error\"}} {client_err}\n"));
        out.push_str(&format!("fmn_{name}_total{{result=\"server_error\"}} {server_err}\n"));
        let h = app.stats.merged(kind);
        out.push_str(&format!("fmn_{name}_latency_micros_count {}\n", h.len()));
        out.push_str(&format!("fmn_{name}_latency_micros_max {}\n", h.max()));
        for q in [0.5, 0.9, 0.99, 0.999] {
            out.push_str(&format!(
                "fmn_{name}_latency_micros{{quantile=\"{q}\"}} {}\n",
                h.value_at_quantile(q)
            ));
        }
    }
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], out).into_response()
}

// ---------------------------------------------------------------------------
// Serving
// ---------------------------------------------------------------------------

/// Serve until `shutdown` resolves. The listener is passed in so callers
/// (tests, the loadgen) can bind port 0 and learn the address.
pub async fn serve<F>(
    listener: tokio::net::TcpListener,
    app: Arc<App>,
    shutdown: F,
) -> std::io::Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    axum::serve(listener, router(app))
        .with_graceful_shutdown(shutdown)
        .await
}
