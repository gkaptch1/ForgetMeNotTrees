//! The in-process service layer.
//!
//! [`KtService`] is the whole server minus the network: durable ingest
//! through [`StorePipeline`], and queries answered from the store files
//! alone through [`DiskSource`] + the generic provers. The axum handlers
//! and `fmn_loadgen`'s in-process drive mode are both thin
//! wrappers over this type — the loadgen's per-core numbers are the cost
//! of these calls, with no HTTP in the way.
//!
//! Concurrency model ("one request = one core"):
//!
//! - One `RwLock` over the store. Queries take the read side and run
//!   concurrently; an epoch commit takes the write side. No rayon fan-out
//!   inside a request — a request is proved on the thread that serves it.
//! - Each query builds its own [`DiskSource`] over shared, pre-loaded
//!   [`EpochRanges`], so the per-request cost is a handle, not a scan of
//!   `epochs.idx`. The source's node-meta memo is per-request; rebuilt
//!   sub-band subtrees go to the store's shared cache, so every request
//!   reuses them.
//! - Updates are queued and applied by an epoch tick
//!   ([`commit_pending`](KtService::commit_pending)) rather than
//!   committed per request, matching the 10k-updates-per-30s design.
//!
//! Everything a query returns is verifiable against the client's OWN
//! audited state: the proof bytes are the frozen proof formats, and the
//! only unverifiable field, `head_epoch`, is a lag hint (see
//! [`crate::server::wire`]).

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::Instant;

use crate::fmn::FmnError;
use crate::key_transparency::{forest_root_from_summaries, EpochBundle, TreeSummary};
use crate::store::{StoreConfig, StorePipeline, LABEL_LEN, VALUE_LEN};

use super::disk::{DiskSource, EpochRanges};
use super::prover::{self, BucketCtx, NodeSource};
use super::wire::{
    BundlesResponse, Head, LookupResponse, MonitorResponse, SnapshotResponse, UpdateAck,
};

/// Most bundles one `/v1/audit` call returns; a catching-up client loops.
pub const MAX_BUNDLES_PER_REQUEST: usize = 256;

#[derive(Debug, thiserror::Error)]
pub enum ServiceError {
    /// The label has never been registered.
    #[error("no entry for label")]
    NotFound,
    /// Malformed query (wrong label/value size, inverted epoch range).
    #[error("bad request: {0}")]
    BadRequest(String),
    /// Nothing is committed yet, so no answer can be anchored.
    #[error("service unavailable: {0}")]
    Unavailable(&'static str),
    #[error("store i/o: {0}")]
    Io(#[from] io::Error),
    /// The prover refused — a corrupt store or an inconsistent request.
    #[error("prover: {0:?}")]
    Prover(FmnError),
}

impl From<FmnError> for ServiceError {
    fn from(e: FmnError) -> Self {
        ServiceError::Prover(e)
    }
}

/// The answer to a monitoring question — both branches carry a proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MonitorOutcome {
    /// Nothing for the label is newer than the bound.
    Unchanged(MonitorResponse),
    /// The label has a newer entry; here it is, with its proof.
    Changed(LookupResponse),
}

impl MonitorOutcome {
    pub fn unchanged(self) -> Option<MonitorResponse> {
        match self {
            MonitorOutcome::Unchanged(r) => Some(r),
            MonitorOutcome::Changed(_) => None,
        }
    }

    pub fn changed(self) -> Option<LookupResponse> {
        match self {
            MonitorOutcome::Changed(r) => Some(r),
            MonitorOutcome::Unchanged(_) => None,
        }
    }
}

/// What one committed epoch did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitInfo {
    pub epoch: u64,
    /// Ops written after per-label dedupe (last write wins).
    pub n_ops: u64,
    /// Ops submitted, before dedupe.
    pub n_submitted: u64,
    pub root: [u8; 32],
    pub n_leaves: u64,
    /// Entries across those leaves.
    pub n_entries: u64,
    pub commit_micros: u64,
}

/// Per-op-kind counters. Latency is kept as count/sum/max so a snapshot
/// is lock-free; full percentile histograms live in the loadgen and on
/// `/metrics`.
#[derive(Debug, Default)]
struct OpStats {
    ok: AtomicU64,
    /// The caller asked for something that does not exist or is malformed.
    client_err: AtomicU64,
    /// The server could not answer: unavailable, I/O, or a prover refusal.
    /// A soak run expects this to stay at zero.
    server_err: AtomicU64,
    nanos: AtomicU64,
    max_nanos: AtomicU64,
}

impl OpStats {
    fn record<T>(&self, started: Instant, out: &Result<T, ServiceError>) {
        let ns = started.elapsed().as_nanos() as u64;
        match out {
            Ok(_) => self.ok.fetch_add(1, Ordering::Relaxed),
            Err(ServiceError::NotFound) | Err(ServiceError::BadRequest(_)) => {
                self.client_err.fetch_add(1, Ordering::Relaxed)
            }
            Err(_) => self.server_err.fetch_add(1, Ordering::Relaxed),
        };
        self.nanos.fetch_add(ns, Ordering::Relaxed);
        self.max_nanos.fetch_max(ns, Ordering::Relaxed);
    }

    fn snapshot(&self) -> OpSnapshot {
        OpSnapshot {
            ok: self.ok.load(Ordering::Relaxed),
            client_err: self.client_err.load(Ordering::Relaxed),
            server_err: self.server_err.load(Ordering::Relaxed),
            nanos_total: self.nanos.load(Ordering::Relaxed),
            nanos_max: self.max_nanos.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpSnapshot {
    pub ok: u64,
    pub client_err: u64,
    pub server_err: u64,
    pub nanos_total: u64,
    pub nanos_max: u64,
}

impl OpSnapshot {
    pub fn total(&self) -> u64 {
        self.ok + self.client_err + self.server_err
    }

}

#[derive(Debug, Default)]
struct Metrics {
    lookup: OpStats,
    monitor: OpStats,
    bundles: OpStats,
    updates_queued: AtomicU64,
    updates_rejected: AtomicU64,
    epochs_committed: AtomicU64,
    ops_committed: AtomicU64,
    commit_micros_total: AtomicU64,
    commit_micros_max: AtomicU64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MetricsSnapshot {
    pub lookup: OpSnapshot,
    pub monitor: OpSnapshot,
    pub bundles: OpSnapshot,
    pub updates_queued: u64,
    pub updates_rejected: u64,
    pub epochs_committed: u64,
    pub ops_committed: u64,
    pub commit_micros_total: u64,
    pub commit_micros_max: u64,
    /// Updates waiting for the next epoch tick.
    pub queue_depth: u64,
}

/// The store plus the epoch ranges describing exactly its committed
/// state — kept together so a reader can never pair one with the other's
/// generation.
struct Store {
    pipeline: StorePipeline,
    epochs: EpochRanges,
}

pub struct KtService {
    store: RwLock<Store>,
    /// Updates accepted but not yet in an epoch.
    pending: Mutex<Vec<(Vec<u8>, Vec<u8>)>>,
    /// Last committed head; served without touching the store lock.
    head: RwLock<Head>,
    /// The forest summaries belonging to `head`, published with it under
    /// the same store write lock. Kept here rather than read live off the
    /// pipeline so that serving a snapshot never waits on a commit: a
    /// reader that blocked would return the state AFTER the commit it
    /// waited for, one epoch past the proofs it is about to check.
    ///
    /// Epoch, root, and summaries live behind ONE lock because a client
    /// adopts them as a unit — pairing an epoch from one commit with
    /// summaries from another would hand out a state that never existed.
    snapshot: RwLock<SnapshotResponse>,
    metrics: Metrics,
}

/// The forest roots as a client-adoptable snapshot. Call with the store
/// write lock held and after [`head_of`], whose `forest_root` drains any
/// pending build — this must describe the same forest the head does.
fn snapshot_of(pipeline: &StorePipeline, epoch: u64) -> SnapshotResponse {
    let summaries: Vec<TreeSummary> = pipeline
        .server
        .forest
        .roots
        .iter()
        .map(|r| TreeSummary::of(r))
        .collect();
    let cfg = pipeline.config();
    let running_root = pipeline.server.forest.running_root_uncached();
    SnapshotResponse {
        epoch,
        root: forest_root_from_summaries(&summaries, &running_root),
        summaries,
        vrf_pk: pipeline.vrf_pk().map_or([0u8; 32], |pk| pk.0),
        bucket_leaves: pipeline.bucket_leaves(),
        m: cfg.m,
        k: cfg.k,
        lam: cfg.lam,
        running_root,
    }
}

/// What the bucketed provers need for one identity: the store's bucket
/// grid and its VRF secret. A store opened without the secret can be
/// audited and can serve bundles, but cannot prove lookups or monitors.
fn bucket_ctx<'a>(pipeline: &'a StorePipeline, id: &[u8]) -> Result<BucketCtx<'a>, ServiceError> {
    let sk = pipeline
        .vrf_secret()
        .ok_or(ServiceError::Unavailable("store opened without its VRF secret"))?;
    Ok(BucketCtx {
        id: id.try_into().map_err(|_| ServiceError::BadRequest("identity must be 16 bytes".into()))?,
        bucket_leaves: pipeline.bucket_leaves(),
        sk,
    })
}

impl KtService {
    /// Open (recovering and replaying) the store at `dir`.
    pub fn open(dir: &Path, config: StoreConfig) -> io::Result<Self> {
        let mut pipeline = StorePipeline::open(dir, config)?;
        let epochs = EpochRanges::load(&pipeline)?;
        let head = head_of(&mut pipeline);
        let snapshot = snapshot_of(&pipeline, head.epoch);
        Ok(KtService {
            store: RwLock::new(Store { pipeline, epochs }),
            pending: Mutex::new(Vec::new()),
            head: RwLock::new(head),
            snapshot: RwLock::new(snapshot),
            metrics: Metrics::default(),
        })
    }

    /// Leaves per bucket — what the store committed.
    pub fn bucket_leaves(&self) -> u64 {
        self.head().bucket_leaves
    }

    /// The current committed head. Advisory — clients verify against
    /// their own audited state.
    pub fn head(&self) -> Head {
        self.head.read().expect("head lock").clone()
    }

    pub fn metrics(&self) -> MetricsSnapshot {
        let m = &self.metrics;
        MetricsSnapshot {
            lookup: m.lookup.snapshot(),
            monitor: m.monitor.snapshot(),
            bundles: m.bundles.snapshot(),
            updates_queued: m.updates_queued.load(Ordering::Relaxed),
            updates_rejected: m.updates_rejected.load(Ordering::Relaxed),
            epochs_committed: m.epochs_committed.load(Ordering::Relaxed),
            ops_committed: m.ops_committed.load(Ordering::Relaxed),
            commit_micros_total: m.commit_micros_total.load(Ordering::Relaxed),
            commit_micros_max: m.commit_micros_max.load(Ordering::Relaxed),
            queue_depth: self.queue_depth(),
        }
    }

    /// Read the store directly — for tests, bulk tooling, and the
    /// loadgen's warm-up scans.
    pub fn with_store<R>(&self, f: impl FnOnce(&StorePipeline) -> R) -> R {
        f(&self.store.read().expect("store lock").pipeline)
    }

    /// The current forest as tree summaries — what a trust-on-first-use
    /// client adopts instead of auditing the chain from genesis.
    ///
    /// Served from the published pair, never off the live pipeline, for
    /// the same reason [`head`](Self::head) is: a reader that took the
    /// store lock would BLOCK behind an in-flight commit and then return
    /// the state after it — one epoch past the proofs the caller is about
    /// to verify, which under load turns ordinary lag into verification
    /// failures. This way `snapshot` and `head` describe the same instant,
    /// so adopting lands exactly where auditing to `head` would.
    ///
    /// The root is folded from the very summaries returned, exactly as
    /// [`forest_root_from_summaries`] does on the client, so the triple is
    /// internally consistent by construction.
    pub fn snapshot(&self) -> SnapshotResponse {
        self.snapshot.read().expect("snapshot lock").clone()
    }

    // ------------------------------------------------------------------
    // Ingest
    // ------------------------------------------------------------------

    /// Queue one registration for the next epoch (the 202 path).
    pub fn submit(&self, label: &[u8], value: &[u8]) -> Result<UpdateAck, ServiceError> {
        if let Err(e) = check_entry(label, value) {
            self.metrics.updates_rejected.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
        let queued = {
            let mut q = self.pending.lock().expect("pending lock");
            q.push((label.to_vec(), value.to_vec()));
            q.len() as u64
        };
        self.metrics.updates_queued.fetch_add(1, Ordering::Relaxed);
        Ok(UpdateAck { head_epoch: self.head().epoch, queued })
    }

    /// Updates waiting for the next epoch tick.
    pub fn queue_depth(&self) -> u64 {
        self.pending.lock().expect("pending lock").len() as u64
    }

    /// The epoch tick: commit everything queued so far. `Ok(None)` when
    /// the queue is empty (an epoch with no ops is not committed — the
    /// pipeline rejects empty batches).
    pub fn commit_pending(&self, ts: u64) -> Result<Option<CommitInfo>, ServiceError> {
        let batch = {
            let mut q = self.pending.lock().expect("pending lock");
            if q.is_empty() {
                return Ok(None);
            }
            std::mem::take(&mut *q)
        };
        self.commit_epoch(&batch, ts).map(Some)
    }

    /// Commit `ops` as one epoch, bypassing the queue (bulk ingest, tests,
    /// and the loadgen's update stream).
    pub fn commit_epoch(
        &self,
        ops: &[(Vec<u8>, Vec<u8>)],
        ts: u64,
    ) -> Result<CommitInfo, ServiceError> {
        if ops.is_empty() {
            return Err(ServiceError::BadRequest("empty epoch".into()));
        }
        for (label, value) in ops {
            check_entry(label, value)?;
        }
        let entries: Vec<(&[u8], &[u8])> = ops
            .iter()
            .map(|(l, v)| (l.as_slice(), v.as_slice()))
            .collect();

        let started = Instant::now();
        let info = {
            let mut guard = self.store.write().expect("store lock");
            let epoch = guard.pipeline.commit_epoch(&entries, ts)?.epoch;
            // Ranges and head must be republished before the write lock
            // drops, or a reader could see the new leaves with the old
            // epoch table.
            guard.epochs = EpochRanges::load(&guard.pipeline)?;
            let head = head_of(&mut guard.pipeline);
            let snapshot = snapshot_of(&guard.pipeline, head.epoch);
            let info = CommitInfo {
                epoch,
                n_ops: head.n_entries - self.head().n_entries,
                n_submitted: ops.len() as u64,
                root: head.root,
                n_leaves: head.n_leaves,
                n_entries: head.n_entries,
                commit_micros: started.elapsed().as_micros() as u64,
            };
            *self.snapshot.write().expect("snapshot lock") = snapshot;
            *self.head.write().expect("head lock") = head;
            info
        };

        let m = &self.metrics;
        m.epochs_committed.fetch_add(1, Ordering::Relaxed);
        m.ops_committed.fetch_add(info.n_ops, Ordering::Relaxed);
        m.commit_micros_total
            .fetch_add(info.commit_micros, Ordering::Relaxed);
        m.commit_micros_max
            .fetch_max(info.commit_micros, Ordering::Relaxed);
        Ok(info)
    }

    // ------------------------------------------------------------------
    // Queries
    // ------------------------------------------------------------------

    /// `GET /v1/lookup/{label}` — current value plus a latest-entry proof.
    pub fn lookup(&self, label: &[u8]) -> Result<LookupResponse, ServiceError> {
        let started = Instant::now();
        let out = self.lookup_inner(label);
        self.metrics.lookup.record(started, &out);
        out
    }

    fn lookup_inner(&self, label: &[u8]) -> Result<LookupResponse, ServiceError> {
        check_label(label)?;
        let guard = self.store.read().expect("store lock");
        let head_epoch = self.require_committed(&guard)?;
        let src = DiskSource::with_epochs(&guard.pipeline, guard.epochs.clone());
        let e = src.latest_entry(label)?.ok_or(ServiceError::NotFound)?;
        let ctx = bucket_ctx(&guard.pipeline, label)?;
        let proof = prover::prove_bucketed_lookup(&src, &ctx, &e.locator())?;
        Ok(LookupResponse { id: label.to_vec(), value: e.value, head_epoch, proof })
    }

    /// `GET /v1/monitor/{label}?since=s` — is there any entry for `label`
    /// at a leaf position `≥ s`? (`s` is a 0-based position, inclusive;
    /// a client that last verified head `h` asks from `h`.)
    ///
    /// Two proof-backed outcomes, never an unproven claim:
    ///
    /// - [`MonitorOutcome::Unchanged`] — absence of the identity's labels
    ///   over `[s, head)`. Absent identities answer here too: "never
    ///   registered" is the same proof shape (`s = 0`), and refusing it
    ///   would leak membership.
    /// - [`MonitorOutcome::Changed`] — there IS an entry at or past `s`, so
    ///   no absence proof exists. The honest answer is the newest entry
    ///   itself, with its lookup proof, so the caller learns what changed
    ///   and can verify it.
    ///
    /// `s > head` is a bad request: no proof speaks about positions the
    /// head does not have.
    pub fn monitor(&self, label: &[u8], since: u64) -> Result<MonitorOutcome, ServiceError> {
        let started = Instant::now();
        let out = self.monitor_inner(label, since);
        self.metrics.monitor.record(started, &out);
        out
    }

    fn monitor_inner(&self, label: &[u8], since: u64) -> Result<MonitorOutcome, ServiceError> {
        check_label(label)?;
        let guard = self.store.read().expect("store lock");
        let head_epoch = self.require_committed(&guard)?;
        let src = DiskSource::with_epochs(&guard.pipeline, guard.epochs.clone());
        if since > src.n_leaves() {
            return Err(ServiceError::BadRequest(format!(
                "since {since} is past the head ({} leaves)",
                src.n_leaves()
            )));
        }
        let ctx = bucket_ctx(&guard.pipeline, label)?;
        // Ask the index FIRST which answer this is. The old order ran the
        // non-membership DFS speculatively and treated `LabelPresent` as
        // the routing signal — so every CHANGED answer paid for a doomed
        // forest walk and threw it away, and at since=genesis (where no
        // epoch cover can apply and every label has changed) that walk
        // descends everything: measured 791ms/op against 114ms for the
        // lookup that does the same useful work. One index probe decides
        // instead. It is an exact oracle, not a heuristic: the DFS errors
        // iff some entry for the key sits ABOVE the bound, and the index
        // returns the newest entry, so `latest > bound` is that predicate.
        // The DFS still runs for unchanged/absent answers — it IS the
        // proof — and its own key check stays, so a lying index cannot
        // turn a changed label into an "unchanged" proof.
        // Route on the identity index: a change is a newest entry at a
        // position at or past the bound.
        if let Some(e) = src.latest_entry(label)? {
            if e.leaf >= since {
                let proof = prover::prove_bucketed_lookup(&src, &ctx, &e.locator())?;
                return Ok(MonitorOutcome::Changed(LookupResponse {
                    id: label.to_vec(),
                    value: e.value,
                    head_epoch,
                    proof,
                }));
            }
        }
        // Nothing at or past `since` (including never registered): absence
        // of the identity's label in the since-bucket from `since` on, and
        // of each later bucket's label over that bucket.
        Ok(MonitorOutcome::Unchanged(MonitorResponse {
            id: label.to_vec(),
            since,
            head_epoch,
            proof: prover::prove_bucketed_monitor(&src, &ctx, since)?,
        }))
    }

    /// `GET /v1/audit?from=&to=` — stored epoch-bundle blobs, inclusive,
    /// capped at [`MAX_BUNDLES_PER_REQUEST`] and clamped to what is
    /// committed. These are what let a client advance its audited state.
    pub fn bundles(&self, from: u64, to: u64) -> Result<BundlesResponse, ServiceError> {
        let started = Instant::now();
        let out = self.bundles_inner(from, to);
        self.metrics.bundles.record(started, &out);
        out
    }

    fn bundles_inner(&self, from: u64, to: u64) -> Result<BundlesResponse, ServiceError> {
        if to < from {
            return Err(ServiceError::BadRequest(format!("empty range {from}..{to}")));
        }
        let guard = self.store.read().expect("store lock");
        let head_epoch = self.head().epoch;
        let log = guard.pipeline.epoch_log();
        let mut bundles = Vec::new();
        for epoch in from..=to.min(head_epoch) {
            if bundles.len() >= MAX_BUNDLES_PER_REQUEST {
                break;
            }
            let Some(rec) = find_epoch_record(&guard.pipeline, epoch)? else {
                continue;
            };
            bundles.push((epoch, log.read_bundle_bytes(&rec)?));
        }
        Ok(BundlesResponse { head_epoch, bundles })
    }

    /// One epoch's stored bundle container, verbatim.
    pub fn bundle_bytes(&self, epoch: u64) -> Result<Vec<u8>, ServiceError> {
        let guard = self.store.read().expect("store lock");
        let rec = find_epoch_record(&guard.pipeline, epoch)?.ok_or(ServiceError::NotFound)?;
        Ok(guard.pipeline.epoch_log().read_bundle_bytes(&rec)?)
    }

    /// One decoded epoch bundle — the in-process shortcut past
    /// [`bundles`](Self::bundles) for callers that hold no wire buffer.
    pub fn bundle(&self, epoch: u64) -> Result<EpochBundle, ServiceError> {
        let bytes = self.bundle_bytes(epoch)?;
        Ok(crate::store::epoch_log::deserialize_bundle(&bytes)?)
    }

    fn require_committed(&self, guard: &Store) -> Result<u64, ServiceError> {
        if guard.pipeline.epoch_log().len() == 0 {
            return Err(ServiceError::Unavailable("no committed epochs"));
        }
        Ok(self.head().epoch)
    }
}

/// Read the head straight off the pipeline (needs `&mut` — `forest_root`
/// drains any pending background build first).
fn head_of(pipeline: &mut StorePipeline) -> Head {
    let root = pipeline.server.forest.forest_root();
    let epoch = pipeline.server.forest.current_epoch;
    let (m, k, lam) = {
        let cfg = pipeline.config();
        (cfg.m, cfg.k, cfg.lam)
    };
    Head {
        epoch,
        root,
        n_leaves: pipeline.server.forest.n_leaves as u64,
        n_entries: pipeline.server.forest.n_entries,
        n_trees: pipeline.forest_roots().len() as u32,
        m,
        k,
        lam,
        bucket_leaves: pipeline.bucket_leaves(),
        // `root` above already folded this in, so a head cannot carry a
        // running-filter root its own digest does not commit.
        running_root: pipeline.server.forest.running_root(),
    }
}

/// Locate an epoch's index record. Records are appended in epoch order
/// starting at 1, so the position is known; the scan is a fallback for
/// stores whose first epoch is not 1.
fn find_epoch_record(
    pipeline: &StorePipeline,
    epoch: u64,
) -> io::Result<Option<crate::store::epoch_log::EpochRecord>> {
    let log = pipeline.epoch_log();
    let n = log.len();
    if n == 0 || epoch == 0 {
        return Ok(None);
    }
    if epoch <= n {
        let rec = log.read_record(epoch - 1)?;
        if rec.epoch == epoch {
            return Ok(Some(rec));
        }
    }
    for i in 0..n {
        let rec = log.read_record(i)?;
        if rec.epoch == epoch {
            return Ok(Some(rec));
        }
    }
    Ok(None)
}

/// The HTTP layer shares one service across prover threads.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<KtService>();
};

fn check_label(label: &[u8]) -> Result<(), ServiceError> {
    if label.len() != LABEL_LEN {
        return Err(ServiceError::BadRequest(format!(
            "label must be {LABEL_LEN} bytes, got {}",
            label.len()
        )));
    }
    Ok(())
}

fn check_entry(label: &[u8], value: &[u8]) -> Result<(), ServiceError> {
    check_label(label)?;
    if value.len() != VALUE_LEN {
        return Err(ServiceError::BadRequest(format!(
            "value must be {VALUE_LEN} bytes, got {}",
            value.len()
        )));
    }
    Ok(())
}
