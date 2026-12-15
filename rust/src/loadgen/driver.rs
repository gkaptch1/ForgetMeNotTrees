//! The load driver: update stream, query streams, sampled verification.
//!
//! Two drive modes behind one [`Backend`] trait:
//!
//! - [`InProcess`] links the service layer directly. Responses are still
//!   fully serialized (and deserialized) so the proof bytes are real and
//!   the numbers are comparable with HTTP; what is missing is exactly the
//!   transport. This is the mode that measures **req/s/core**.
//! - [`Http`] goes through a real server over the network.
//!
//! Query load is generated either closed-loop (N workers looping as fast
//! as the server answers — measures maximum throughput) or open-loop
//! (Poisson arrivals at a target rate — measures latency *including*
//! queueing). Open-loop latency is measured from the intended arrival
//! instant, not from the moment a worker picked the request up, so a
//! server that falls behind shows it in the tail instead of hiding it
//! (coordinated omission).
//!
//! Verification is sampled: a fraction of responses are checked against a
//! `KTClient` that has audited the epoch chain. A verification failure is
//! the loudest signal a run can produce, so the auditor rules out its own
//! position first — a client that merely lags the server, or has run ahead
//! of it, must not look like a lying server. Behind the response's head it
//! re-syncs and retries; past it (one auditor serves every worker, and it
//! only moves forward) it checks the response against the head it was
//! answered at, kept in a short window of the auditor's own derived heads.
//! Either way the proof is checked against audited state, and the second
//! case is counted and reported.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use dashmap::DashMap;
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::client::{HttpClient, MonitorAnswer};
use crate::key_transparency::{KTClient, TreeSummary};
use crate::server::service::MonitorOutcome;
use crate::server::wire::{decode, encode, CommitAck, Head, LookupResponse, SnapshotResponse};
use crate::server::KtService;
use crate::store::epoch_log::deserialize_bundle;
use crate::vrf;

use super::stats::{Op, OpRecord, OpStats, Outcome, ResourceUsage, RunStats};
use super::traffic::{thread_rng, LabelSpace, Mix, SincePolicy, UpdateStream};

/// One backend answer, with the size of the bytes that crossed the
/// boundary (the real proof size, in both modes).
pub enum Answer<T> {
    Ok { msg: T, bytes: usize },
    /// The server has no entry for the label.
    NotFound,
    /// The server shed the request (queue full).
    Shed,
}

pub type BackendResult<T> = Result<Answer<T>, String>;

/// What the driver needs from a server, in-process or remote.
pub trait Backend: Send + Sync {
    fn head(&self) -> Result<Head, String>;
    /// The server's claimed forest summaries, for a trust-on-first-use
    /// auditor that adopts a head instead of walking to it.
    fn snapshot(&self) -> Result<SnapshotResponse, String>;
    fn submit(&self, label: &[u8], value: &[u8]) -> Result<(), String>;
    /// Commit whatever is queued. `None` if there was nothing to commit.
    fn commit(&self, ts: u64) -> Result<Option<CommitAck>, String>;
    fn lookup(&self, label: &[u8]) -> BackendResult<LookupResponse>;
    /// Any entry for the identity at a leaf position `≥ since`?
    fn monitor(&self, label: &[u8], since: u64) -> BackendResult<MonitorAnswer>;
    fn bundles(&self, from: u64, to: u64) -> Result<Vec<(u64, Vec<u8>)>, String>;
    /// Prover cores throughput is normalized by.
    fn cores(&self) -> usize;
    fn describe(&self) -> String;
    /// Cumulative committed leaves AND entries at the end of each epoch,
    /// indexed by epoch (slot 0 = genesis = 0), monotone non-decreasing.
    ///
    /// This is what turns an epoch window into the size of the region a
    /// proof's absence part actually spans — the honest x-axis for per-op
    /// cost, as against the mix's nominal shape. Both counts are reported
    /// because they answer different questions once a leaf holds many
    /// entries: leaves are what the absence walk descends through, entries
    /// are how many key updates the window represents. `None` when the
    /// backend cannot produce them cheaply: there is no HTTP endpoint for
    /// the epoch index, so remote runs leave the columns empty.
    fn epoch_totals(&self) -> Option<EpochTotals> {
        None
    }
}

/// Cumulative committed leaves and entries per epoch — see
/// [`Backend::epoch_totals`].
#[derive(Debug, Clone, Default)]
pub struct EpochTotals {
    pub leaves: Vec<u64>,
    pub entries: Vec<u64>,
}

impl EpochTotals {
    /// Leaves and entries committed in `(from, head]`.
    ///
    /// `None` — which the CSV writes as empty cells — when either epoch is
    /// outside the table. Clamping to the table's end instead would report
    /// a window of ZERO for an epoch committed after the table was built,
    /// and a fabricated zero is worse than an admitted gap: it is
    /// indistinguishable from a genuine same-epoch answer.
    fn covered(&self, from: u64, head: u64) -> Option<(u64, u64)> {
        let (from, head) = (from as usize, head as usize);
        let leaves = self.leaves.get(head)?.saturating_sub(*self.leaves.get(from)?);
        let entries = self.entries.get(head)?.saturating_sub(*self.entries.get(from)?);
        Some((leaves, entries))
    }
}

// ---------------------------------------------------------------------------
// In-process backend
// ---------------------------------------------------------------------------

pub struct InProcess {
    service: Arc<KtService>,
    cores: usize,
}

impl InProcess {
    pub fn new(service: Arc<KtService>, cores: usize) -> InProcess {
        InProcess { service, cores }
    }
}

/// Serialize then deserialize, exactly as a real response would be — the
/// proof bytes must be real for the measurement to mean anything.
fn round_trip<T: crate::server::wire::Wire + PartialEq + std::fmt::Debug>(
    msg: &T,
    bucket_leaves: u64,
) -> Result<(T, usize), String> {
    let bytes = encode(msg).map_err(|e| e.to_string())?;
    let back = decode::<T>(&bytes, bucket_leaves).map_err(|e| e.to_string())?;
    Ok((back, bytes.len()))
}

impl Backend for InProcess {
    fn head(&self) -> Result<Head, String> {
        Ok(self.service.head())
    }

    fn snapshot(&self) -> Result<SnapshotResponse, String> {
        Ok(self.service.snapshot())
    }

    fn submit(&self, label: &[u8], value: &[u8]) -> Result<(), String> {
        self.service.submit(label, value).map(|_| ()).map_err(|e| e.to_string())
    }

    fn commit(&self, ts: u64) -> Result<Option<CommitAck>, String> {
        self.service
            .commit_pending(ts)
            .map_err(|e| e.to_string())
            .map(|info| {
                info.map(|i| CommitAck {
                    epoch: i.epoch,
                    n_ops: i.n_ops,
                    n_leaves: i.n_leaves,
                    n_entries: i.n_entries,
                    root: i.root,
                    commit_micros: i.commit_micros,
                })
            })
    }

    fn lookup(&self, label: &[u8]) -> BackendResult<LookupResponse> {
        match self.service.lookup(label) {
            Ok(resp) => {
                let (msg, bytes) = round_trip(&resp, self.service.bucket_leaves())?;
                Ok(Answer::Ok { msg, bytes })
            }
            Err(crate::server::ServiceError::NotFound) => Ok(Answer::NotFound),
            Err(e) => Err(e.to_string()),
        }
    }

    fn monitor(&self, label: &[u8], since: u64) -> BackendResult<MonitorAnswer> {
        match self.service.monitor(label, since) {
            Ok(MonitorOutcome::Unchanged(resp)) => {
                let (msg, bytes) = round_trip(&resp, self.service.bucket_leaves())?;
                Ok(Answer::Ok { msg: MonitorAnswer::Unchanged(msg), bytes })
            }
            Ok(MonitorOutcome::Changed(resp)) => {
                let (msg, bytes) = round_trip(&resp, self.service.bucket_leaves())?;
                Ok(Answer::Ok { msg: MonitorAnswer::Changed(msg), bytes })
            }
            Err(crate::server::ServiceError::NotFound) => Ok(Answer::NotFound),
            Err(e) => Err(e.to_string()),
        }
    }

    fn bundles(&self, from: u64, to: u64) -> Result<Vec<(u64, Vec<u8>)>, String> {
        self.service
            .bundles(from, to)
            .map(|r| r.bundles)
            .map_err(|e| e.to_string())
    }

    fn cores(&self) -> usize {
        self.cores
    }

    fn describe(&self) -> String {
        format!("in-process ({} cores)", self.cores)
    }

    fn epoch_totals(&self) -> Option<EpochTotals> {
        self.service.with_store(|p| {
            let log = p.epoch_log();
            let n = log.len();
            let mut totals = EpochTotals {
                leaves: vec![0u64; n as usize + 1],
                entries: vec![0u64; n as usize + 1],
            };
            for i in 0..n {
                let rec = log.read_record(i).ok()?;
                // Epochs are 1-based and normally land at record epoch-1,
                // but place by the record's own epoch so a gap cannot
                // shift everything after it.
                if let Some(slot) = totals.leaves.get_mut(rec.epoch as usize) {
                    *slot = rec.end_leaf();
                }
                if let Some(slot) = totals.entries.get_mut(rec.epoch as usize) {
                    *slot = rec.end_entry();
                }
            }
            // A gap (or epoch 0) must inherit the previous count, not read
            // as zero — a zero would make every window spanning it look
            // enormous.
            for series in [&mut totals.leaves, &mut totals.entries] {
                for i in 1..series.len() {
                    series[i] = series[i].max(series[i - 1]);
                }
            }
            Some(totals)
        })
    }
}

// ---------------------------------------------------------------------------
// HTTP backend
// ---------------------------------------------------------------------------

pub struct Http {
    client: HttpClient,
    cores: usize,
}

impl Http {
    pub fn new(base: &str, cores: usize, bucket_leaves: u64) -> Http {
        Http { client: HttpClient::new(base, bucket_leaves), cores }
    }

    /// Ask the server how many prover workers it runs, so req/s/core is
    /// normalized by the real number.
    pub fn probe_cores(base: &str, bucket_leaves: u64) -> Option<usize> {
        let client = HttpClient::new(base, bucket_leaves);
        let (_, body) = client.get_text("/metrics").ok()?;
        body.lines()
            .find_map(|l| l.strip_prefix("fmn_prover_workers "))
            .and_then(|v| v.trim().parse::<usize>().ok())
    }
}

impl Backend for Http {
    fn head(&self) -> Result<Head, String> {
        self.client.head().map_err(|e| e.to_string())
    }

    fn snapshot(&self) -> Result<SnapshotResponse, String> {
        self.client.snapshot().map_err(|e| e.to_string())
    }

    fn submit(&self, label: &[u8], value: &[u8]) -> Result<(), String> {
        self.client.submit(label, value).map(|_| ()).map_err(|e| e.to_string())
    }

    fn commit(&self, _ts: u64) -> Result<Option<CommitAck>, String> {
        match self.client.admin_commit() {
            Ok(ack) if ack.n_ops == 0 => Ok(None),
            Ok(ack) => Ok(Some(ack)),
            Err(e) => Err(format!("{e} (server needs --admin for driven epochs)")),
        }
    }

    fn lookup(&self, label: &[u8]) -> BackendResult<LookupResponse> {
        match self.client.lookup_sized(label) {
            Ok(Some((msg, bytes))) => Ok(Answer::Ok { msg, bytes }),
            Ok(None) => Ok(Answer::NotFound),
            Err(crate::client::ClientError::Status { status: 503, .. }) => Ok(Answer::Shed),
            Err(e) => Err(e.to_string()),
        }
    }

    fn monitor(&self, label: &[u8], since: u64) -> BackendResult<MonitorAnswer> {
        match self.client.monitor_sized(label, since) {
            Ok((msg, bytes)) => Ok(Answer::Ok { msg, bytes }),
            Err(crate::client::ClientError::Status { status: 503, .. }) => Ok(Answer::Shed),
            Err(e) => Err(e.to_string()),
        }
    }

    fn bundles(&self, from: u64, to: u64) -> Result<Vec<(u64, Vec<u8>)>, String> {
        self.client
            .bundles(from, to)
            .map(|r| r.bundles)
            .map_err(|e| e.to_string())
    }

    fn cores(&self) -> usize {
        self.cores
    }

    fn describe(&self) -> String {
        format!("http {} ({} server cores)", self.client.base(), self.cores)
    }
}

// ---------------------------------------------------------------------------
// Sampled verification
// ---------------------------------------------------------------------------

/// Heads kept behind the auditor's current one, so a response that a
/// commit overtook can still be checked — see [`Auditor::recent`].
const HEADS_RETAINED: usize = 8;

/// One head as the auditor derived it: everything `adopt_head` needs to
/// stand it back up.
type AuditedHead = (u64, [u8; 32], Vec<TreeSummary>, [u8; 32]);

/// A `KTClient` kept in step with the server by auditing epoch bundles.
struct Auditor {
    kt: KTClient,
    /// Trust-on-first-use: adopt the server's claimed head rather than
    /// auditing the chain to it. Answers are still fully verified against
    /// the adopted state; only the head's provenance is taken on faith.
    bootstrap: bool,
    /// The server's VRF public key and bucket size, from its snapshot on
    /// first use and pinned for the run.
    params: Option<(vrf::PublicKey, u64)>,
    /// The last [`HEADS_RETAINED`] heads this auditor held, newest last.
    ///
    /// One auditor serves every worker, and it only moves forward. A
    /// response is generated at the head that stood when the server
    /// answered, so a commit landing between that moment and the check —
    /// adopted by whichever worker got there first — leaves this one
    /// holding a proof against a head the auditor has already left. That is
    /// a race in the harness, not evidence about the server, and without
    /// somewhere to check it against there is no way to tell the two apart.
    ///
    /// These are the auditor's OWN derived heads, not the server's claims,
    /// which is what makes verifying against one of them as strong as
    /// verifying against the current state.
    recent: VecDeque<AuditedHead>,
    /// Scratch client the retained head is stood up in.
    shadow: KTClient,
    /// Responses checked against a retained head rather than the current
    /// one. Reported, never silent: a server that answered at stale heads
    /// systematically would show up here.
    raced: u64,
}

impl Auditor {
    /// The VRF public key and bucket size every bucketed answer is
    /// verified under.
    fn params(&mut self, backend: &dyn Backend) -> Result<(vrf::PublicKey, u64), String> {
        if let Some(p) = self.params {
            return Ok(p);
        }
        let snap = backend.snapshot()?;
        // The grid is the auditor's own parameter (it came from the run
        // config, like m/k/lam); a server naming a different one is
        // describing a forest this auditor cannot check.
        let want = self.kt.bucket_leaves;
        if snap.bucket_leaves != want {
            return Err(format!(
                "server snapshot names bucket size {} but this auditor uses {want}",
                snap.bucket_leaves
            ));
        }
        let p = (vrf::PublicKey(snap.vrf_pk), want);
        self.params = Some(p);
        Ok(p)
    }

    /// Establish (or re-establish) a state to verify answers against.
    ///
    /// The two modes are not interchangeable in strength — one derives the
    /// head, the other believes it — but they are interchangeable HERE,
    /// because everything downstream verifies against whatever state this
    /// leaves behind.
    fn catch_up(&mut self, backend: &dyn Backend) -> Result<(), String> {
        let r = if self.bootstrap {
            self.adopt(backend)
        } else {
            self.sync(backend)
        };
        self.remember_head();
        r
    }

    /// Keep the state just reached in [`recent`](Self::recent). Called
    /// after every advance, including each epoch of a walk, so the window
    /// covers the last [`HEADS_RETAINED`] heads rather than the last
    /// `catch_up` calls.
    fn remember_head(&mut self) {
        let Some(root) = self.kt.current_root else {
            return; // genesis: no head to verify anything against yet
        };
        if self.recent.back().is_some_and(|(e, ..)| *e == self.kt.current_epoch) {
            return;
        }
        if self.recent.len() == HEADS_RETAINED {
            self.recent.pop_front();
        }
        self.recent.push_back((
            self.kt.current_epoch,
            root,
            self.kt.tree_summaries.clone(),
            self.kt.running_root,
        ));
    }

    /// Run `check` against the retained head for `epoch`, or `None` if
    /// that head is no longer held.
    ///
    /// `adopt_head` is the right door even though its name says trust: what
    /// goes through it here is a head this auditor derived and holds in its
    /// own memory, and the fold from summaries and running root back to the
    /// root is re-checked on the way in. The shadow client can audit
    /// nothing afterwards, which does not matter — it exists to answer one
    /// question about one response and is overwritten by the next.
    fn check_at_head(
        &mut self,
        epoch: u64,
        pk: &vrf::PublicKey,
        l: u64,
        check: &impl Fn(&KTClient, &vrf::PublicKey, u64) -> bool,
    ) -> Option<bool> {
        let (e, root, summaries, running) = self.recent.iter().find(|(e, ..)| *e == epoch)?;
        if !self.shadow.adopt_head(*e, root, summaries.clone(), running) {
            return None;
        }
        self.raced += 1;
        Some(check(&self.shadow, pk, l))
    }

    /// Adopt the server's claimed head. Constant work — a handful of
    /// summaries — against the genesis walk's one merge simulation per
    /// epoch, which at 2^31 over 32,768 epochs runs for hours before the
    /// first request can be checked.
    fn adopt(&mut self, backend: &dyn Backend) -> Result<(), String> {
        let snap = backend.snapshot()?;
        if !self.kt.adopt_head(snap.epoch, &snap.root, snap.summaries, &snap.running_root) {
            return Err(
                "server snapshot is internally inconsistent: summaries and running filter do \
                 not fold to the claimed root"
                    .into(),
            );
        }
        Ok(())
    }

    fn sync(&mut self, backend: &dyn Backend) -> Result<(), String> {
        let head = backend.head()?;
        // A genesis walk at scale runs for HOURS on one core with nothing
        // else to show for itself, and silence is indistinguishable from a
        // wedge — which is exactly how a benchmark run gets killed on
        // suspicion. Report like the warm-up does. Only when there is a
        // real backlog: the steady-state case is one epoch and should stay
        // quiet.
        let start_epoch = self.kt.current_epoch;
        let backlog = head.epoch.saturating_sub(start_epoch);
        let chatty = backlog >= 64;
        let started = Instant::now();
        let mut last_report = Instant::now();
        if chatty {
            eprintln!(
                "audit: walking epochs {}..={} ({backlog} to verify)",
                start_epoch + 1,
                head.epoch
            );
        }
        while self.kt.current_epoch < head.epoch {
            let from = self.kt.current_epoch + 1;
            let bundles = backend.bundles(from, head.epoch)?;
            if bundles.is_empty() {
                return Err(format!("no bundle for epoch {from}"));
            }
            for (epoch, blob) in bundles {
                let bundle = deserialize_bundle(&blob).map_err(|e| e.to_string())?;
                if !self.kt.update_from_epoch(&bundle) {
                    return Err(format!("extension proof for epoch {epoch} did not verify"));
                }
                // Every epoch, not just the one the walk ends on: a worker
                // whose response was overtaken mid-walk needs the head it
                // was answered at.
                self.remember_head();
                if chatty && last_report.elapsed() >= Duration::from_secs(10) {
                    let done = self.kt.current_epoch - start_epoch;
                    let secs = started.elapsed().as_secs_f64();
                    let rate = done as f64 / secs.max(1e-9);
                    let left = (backlog - done) as f64 / rate.max(1e-9);
                    eprintln!(
                        "audit {done}/{backlog} epochs ({rate:.1}/s, {secs:.0}s elapsed, \
                         ~{left:.0}s left)"
                    );
                    last_report = Instant::now();
                }
            }
        }
        if chatty {
            eprintln!(
                "audit: {backlog} epochs verified in {:.0}s",
                started.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }
}

/// Verification outcomes, kept separate so lag never looks like fraud.
enum Verdict {
    Verified,
    Failed(String),
}

fn verify_with_retry(
    auditor: &Mutex<Auditor>,
    backend: &dyn Backend,
    head_epoch: u64,
    check: impl Fn(&KTClient, &vrf::PublicKey, u64) -> bool,
) -> Verdict {
    let audited_before;
    {
        let mut a = auditor.lock().expect("auditor lock");
        let (pk, l) = match a.params(backend) {
            Ok(p) => p,
            Err(e) => return Verdict::Failed(format!("server parameters: {e}")),
        };
        if check(&a.kt, &pk, l) {
            return Verdict::Verified;
        }
        audited_before = a.kt.current_epoch;
        // Already past this response's head: another worker's newer proof
        // moved the shared auditor on while this one was in flight. Check
        // it against the head it was actually answered at.
        if audited_before > head_epoch {
            match a.check_at_head(head_epoch, &pk, l, &check) {
                Some(true) => return Verdict::Verified,
                Some(false) => {
                    return Verdict::Failed(format!(
                        "proof did not verify against the audited state at its own head \
                         {head_epoch} (auditor is at {audited_before})"
                    ))
                }
                None => {}
            }
        }
    }
    // The client may simply be behind the server: catch up, then retry.
    let mut a = auditor.lock().expect("auditor lock");
    if let Err(e) = a.catch_up(backend) {
        return Verdict::Failed(format!("re-audit failed: {e}"));
    }
    let (pk, l) = a.params.expect("parameters were fetched above");
    if check(&a.kt, &pk, l) {
        Verdict::Verified
    } else if let Some(ok) = a.check_at_head(head_epoch, &pk, l, &check) {
        // The walk can overshoot too — it targets the server's live head,
        // which moves — but it passed through this response's head and kept
        // it.
        if ok {
            Verdict::Verified
        } else {
            Verdict::Failed(format!(
                "proof did not verify against the audited state at its own head {head_epoch} \
                 (auditor walked {audited_before} → {})",
                a.kt.current_epoch
            ))
        }
    } else {
        // Which epochs were involved is the whole diagnosis: a proof made
        // at a head the auditor has already moved past is a race, and one
        // made at the head the auditor is sitting on is not.
        Verdict::Failed(format!(
            "proof did not verify against audited state (proof head {head_epoch}, audited \
             {audited_before} → {})",
            a.kt.current_epoch
        ))
    }
}

// ---------------------------------------------------------------------------
// Run configuration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunConfig {
    pub seed: u64,
    /// Length of the measured phase.
    pub duration_secs: u64,
    /// Labels a previous run already registered in this store with the
    /// same seed. They are queryable immediately — no re-registration —
    /// which is what makes repeated experiments against one built store
    /// possible. Their committed values are unknown, so the value
    /// cross-check and `since-insert` only apply to labels this run
    /// writes (monitors verify either way: they need only `since`).
    pub existing_labels: u64,
    /// Labels registered before measurement starts (queries need a
    /// universe). Committed in batches of `warmup_batch`.
    pub warmup_labels: u64,
    pub warmup_batch: u64,
    /// Epoch tick. 0 disables the update stream entirely (query-only run).
    pub tick_ms: u64,
    /// `trace:<path>` or `synthetic`.
    pub update_mode: String,
    pub ops_per_epoch: u64,
    pub update_fraction: f64,
    /// Which existing labels get updated.
    pub update_target: String,
    /// Closed-loop workers; 0 selects open-loop.
    pub closed_workers: usize,
    /// Open-loop offered rates (requests/second, 0 = that op is off).
    pub lookup_rate: f64,
    pub monitor_rate: f64,
    /// Open-loop worker threads sharing the arrival process.
    pub open_workers: usize,
    /// Closed-loop op split.
    pub lookup_share: f64,
    pub lookup_mix: String,
    pub monitor_mix: String,
    pub since_policy: String,
    /// Fraction of responses whose proof is verified (1.0 = every one).
    pub verify_fraction: f64,
    /// Track each label's committed (version, epoch) so the driver can
    /// cross-check values and use `since-insert`. Off for huge runs.
    pub ledger: bool,
    /// Bloom parameters of the deployment under test — the verifier is
    /// built with these, and a mismatch shows up as a failed audit on
    /// the first epoch.
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    /// The deployment's leaf cap (0 = one leaf per epoch batch). The
    /// verifier checks every epoch's slicing against it, so a mismatch
    /// shows up as a failed audit on the first epoch — exactly like m/k/lam.
    #[serde(default = "default_max_entries_per_leaf")]
    pub max_entries_per_leaf: u32,
    /// The deployment's bucket size — a power of two. Like m/k/lam it is
    /// what the verifier is BUILT with, not learned from the server: it
    /// decides which heights a proof may carry a filter for, so a mismatch
    /// shows up as a failed audit rather than a silently reshaped parse.
    #[serde(default = "default_bucket_leaves")]
    pub bucket_leaves: u64,
    /// Directory holding the auditor's durable audited state (the
    /// `state.bin` fmn_client keeps). The chain audit resumes from it
    /// instead of genesis, and it is rewritten after the initial sync
    /// and at run end. Back-to-back soak segments need this at scale:
    /// re-auditing a 2^31 build's ~33k epochs from genesis costs ~20
    /// minutes per segment start.
    #[serde(default)]
    pub auditor_state: Option<std::path::PathBuf>,
    /// Adopt the server's claimed head instead of auditing the chain to
    /// it (trust on first use). Answers are verified exactly as under a full audit —
    /// against the adopted summaries — so this trades detection of a
    /// forged HISTORY for a startup that does not scale with epoch count.
    /// At 2^31 the genesis walk runs for HOURS on one core before the
    /// first request can be checked, which is not a price a benchmark
    /// should pay.
    ///
    /// The adopted client cannot audit merges (it holds no root blooms),
    /// so it re-adopts on lag rather than walking forward, and it never
    /// writes `auditor_state` — a state file must mean "audited".
    #[serde(default)]
    pub auditor_bootstrap: bool,
    /// Seed for the QUERY streams only — which indices get drawn, and the
    /// randomized since bounds. `None` uses `seed`.
    ///
    /// `seed` cannot vary against a pre-built store: it keys the PRF label
    /// space itself (`label(i) = blake3(seed ‖ i)`), so a different value
    /// asks for labels no store holds and every lookup answers NotFound.
    /// This knob varies the DRAWS while the labels stay the store's own.
    /// Same value → the identical request stream (the controlled-comparison
    /// tool); a fresh value per run → fresh uniform draws, which is what
    /// steady-state measurement needs — replaying one stream against the
    /// caches it just populated measures re-serving, not serving.
    #[serde(default)]
    pub query_seed: Option<u64>,
    /// Keep every request as an [`OpRecord`](super::stats::OpRecord) in
    /// [`RunStats::op_records`](super::stats::RunStats::op_records), for
    /// the per-op CSV. Off by default: the rows are cheap to produce but
    /// they accumulate in RAM until the run ends, and warm-up passes have
    /// no business in the analysis file.
    #[serde(default)]
    pub record_ops: bool,
}

/// One leaf per epoch batch — the store's own default, so a run and the
/// store it drives agree unless both are told otherwise.
fn default_max_entries_per_leaf() -> u32 {
    0
}

/// The store's own default bucket size, for the same reason.
fn default_bucket_leaves() -> u64 {
    crate::store::DEFAULT_BUCKET_LEAVES
}

impl Default for RunConfig {
    fn default() -> Self {
        RunConfig {
            seed: 42,
            duration_secs: 10,
            max_entries_per_leaf: default_max_entries_per_leaf(),
            bucket_leaves: default_bucket_leaves(),
            existing_labels: 0,
            warmup_labels: 4096,
            warmup_batch: 1024,
            tick_ms: 30_000,
            update_mode: "synthetic".into(),
            ops_per_epoch: 8192,
            update_fraction: 0.9,
            update_target: "recent:4=0.7,uniform=0.3".into(),
            closed_workers: 1,
            lookup_rate: 0.0,
            monitor_rate: 0.0,
            open_workers: 4,
            lookup_share: 0.8,
            lookup_mix: "recent:4=0.9,uniform=0.09,oldest:0.01=0.01".into(),
            monitor_mix: "recent:4=0.9,uniform=0.1".into(),
            since_policy: "since-insert".into(),
            verify_fraction: 0.01,
            ledger: true,
            m: 27,
            k: 2,
            lam: 256,
            auditor_state: None,
            auditor_bootstrap: false,
            query_seed: None,
            record_ops: false,
        }
    }
}

/// Shared run state: the label universe and what is committed for each.
struct Universe {
    space: LabelSpace,
    /// Labels registered so far (indices `0..n`).
    n: AtomicU64,
    /// index → (value version, committed epoch); only with `ledger`.
    ledger: Option<DashMap<u64, (u64, u64)>>,
}

impl Universe {
    /// Record a commit of label `idx` at `epoch` with value `version`.
    fn commit_to_ledger(&self, idx: u64, version: u64, epoch: u64) {
        if let Some(ledger) = self.ledger.as_ref() {
            ledger.insert(idx, (version, epoch));
        }
    }
}

impl Universe {
    fn len(&self) -> u64 {
        self.n.load(Ordering::Relaxed)
    }
}

// ---------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------

pub fn run(backend: Arc<dyn Backend>, cfg: RunConfig) -> Result<RunStats, String> {
    let update_target = Mix::parse(&cfg.update_target)?;
    let lookup_mix = Mix::parse(&cfg.lookup_mix)?;
    let monitor_mix = Mix::parse(&cfg.monitor_mix)?;
    let since_policy = SincePolicy::parse(&cfg.since_policy)?;
    let stream = if let Some(path) = cfg.update_mode.strip_prefix("trace:") {
        UpdateStream::Trace(
            super::trace::Trace::load(std::path::Path::new(path))
                .map_err(|e| format!("trace {path}: {e}"))?,
        )
    } else if cfg.update_mode == "synthetic" {
        UpdateStream::Synthetic {
            ops_per_epoch: cfg.ops_per_epoch,
            update_fraction: cfg.update_fraction,
        }
    } else {
        return Err(format!("update mode must be `synthetic` or `trace:<path>`, got `{}`", cfg.update_mode));
    };

    let universe = Arc::new(Universe {
        space: LabelSpace::new(cfg.seed),
        n: AtomicU64::new(0),
        ledger: cfg.ledger.then(DashMap::new),
    });

    // ---- warm-up: register a universe to query -----------------------
    universe.n.store(cfg.existing_labels, Ordering::Relaxed);
    let mut warm = RunStats::default();
    let mut registered = cfg.existing_labels;
    let warmup_target = cfg.existing_labels + cfg.warmup_labels;
    let warm_started = Instant::now();
    let mut last_report = Instant::now();
    while registered < warmup_target {
        let batch = cfg.warmup_batch.max(1).min(warmup_target - registered);
        for i in 0..batch {
            let idx = registered + i;
            backend.submit(&universe.space.label(idx), &universe.space.value(idx, 0))?;
        }
        let started = Instant::now();
        let ack = backend.commit(0)?;
        warm.entry(Op::Commit).record(started.elapsed(), 0);
        if let Some(ack) = ack {
            for i in 0..batch {
                universe.commit_to_ledger(registered + i, 0, ack.epoch);
            }
        }
        registered += batch;
        universe.n.store(registered, Ordering::Relaxed);
        // A 2^20-leaf warm-up takes minutes; say so rather than looking hung.
        if last_report.elapsed() >= Duration::from_secs(10) || registered == warmup_target {
            let secs = warm_started.elapsed().as_secs_f64();
            eprintln!(
                "warm-up {registered}/{warmup_target} labels ({:.0}/s, {:.0}s elapsed)",
                registered as f64 / secs.max(1e-9),
                secs
            );
            last_report = Instant::now();
        }
    }

    // The auditor starts from genesis so every verification is anchored
    // in the chain, not in the server's word — or, with `auditor_state`,
    // from its own previously audited chain: the same anchor, carried
    // across runs, so a segmented soak audits each epoch exactly once.
    //
    // `auditor_bootstrap` opts out of that anchoring: it adopts the
    // server's claimed head instead. Every answer is still verified, and
    // startup stops scaling with the length of the chain.
    let mut auditor = Auditor {
        kt: KTClient::new(
            cfg.m,
            cfg.k,
            cfg.lam,
            cfg.max_entries_per_leaf,
            cfg.bucket_leaves,
        ),
        bootstrap: cfg.auditor_bootstrap,
        params: None,
        recent: VecDeque::with_capacity(HEADS_RETAINED),
        // Query-only: it adopts a retained head and verifies one answer
        // against it, so it needs no filter lists and no accumulator.
        shadow: KTClient::new_query_only(
            cfg.m,
            cfg.k,
            cfg.lam,
            cfg.max_entries_per_leaf,
            cfg.bucket_leaves,
        ),
        raced: 0,
    };
    if let Some(dir) = &cfg.auditor_state {
        if cfg.auditor_bootstrap {
            // Loading audited state and then overwriting it with an adopted
            // head would quietly downgrade it, and saving an adopted head
            // into that file would make a later run believe it inherited an
            // audited chain. Neither is worth a silent default.
            return Err(format!(
                "auditor_state ({}) and auditor_bootstrap are mutually exclusive: \
                 one audits the chain, the other adopts the server's head, and a \
                 state file must only ever mean audited",
                dir.display()
            ));
        }
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("auditor state dir {}: {e}", dir.display()))?;
        let state = crate::client::ClientState::load_or_new(
            dir,
            cfg.m,
            cfg.k,
            cfg.lam,
            cfg.max_entries_per_leaf,
            cfg.bucket_leaves,
        )
            .map_err(|e| format!("auditor state: {e}"))?;
        auditor.kt = state.to_auditor().map_err(|e| format!("auditor state: {e}"))?;
    }
    if cfg.verify_fraction > 0.0 {
        auditor.catch_up(backend.as_ref())?;
        // Persist the catch-up immediately: it is the expensive part, and
        // a run that dies mid-measurement must not have to redo it.
        // (A bootstrapped auditor has no `auditor_state` to write to, and
        // nothing expensive to preserve.)
        save_auditor_state(&cfg, &auditor)?;
    }
    let auditor = Arc::new(Mutex::new(auditor));

    // ---- measured phase ---------------------------------------------
    // Process usage from here to the joins: warm-up and the auditor's
    // catch-up are behind us. Over HTTP this is the client's usage only.
    let usage_start = ResourceUsage::now();
    let stop = Arc::new(AtomicBool::new(false));
    let epochs = Arc::new(AtomicU64::new(0));
    let leaves = Arc::new(AtomicU64::new(0));
    let entries = Arc::new(AtomicU64::new(0));
    let worst_commit = Arc::new(AtomicU64::new(0));
    let late_ticks = Arc::new(AtomicU64::new(0));
    let max_lag = Arc::new(AtomicU64::new(0));
    let commit_stats = Arc::new(Mutex::new(OpStats::default()));
    let update_stats = Arc::new(Mutex::new(OpStats::default()));

    let mut threads: Vec<std::thread::JoinHandle<Vec<(Op, OpStats)>>> = Vec::new();

    // Cumulative leaves and entries per epoch, for the per-op CSV's
    // `covered_leaves` / `covered_entries`.
    // Read once before the load starts — a 32k-epoch table is ~1.5 MB of
    // record reads, not something to pay per request — and extended by
    // the update thread as epochs commit, so a ticking run does not lose
    // the windows that span them.
    let epoch_leaves = Arc::new(RwLock::new(if cfg.record_ops {
        backend.epoch_totals().unwrap_or_default()
    } else {
        EpochTotals::default()
    }));

    // Update stream + epoch ticks.
    if cfg.tick_ms > 0 {
        let backend = Arc::clone(&backend);
        let universe = Arc::clone(&universe);
        let stop = Arc::clone(&stop);
        let (epochs, leaves, entries) =
            (Arc::clone(&epochs), Arc::clone(&leaves), Arc::clone(&entries));
        let (worst_commit, late_ticks, max_lag) = (
            Arc::clone(&worst_commit),
            Arc::clone(&late_ticks),
            Arc::clone(&max_lag),
        );
        let (commit_stats, update_stats) = (Arc::clone(&commit_stats), Arc::clone(&update_stats));
        let auditor = Arc::clone(&auditor);
        let epoch_leaves = Arc::clone(&epoch_leaves);
        let target = update_target.clone();
        let seed = cfg.seed;
        let verify = cfg.verify_fraction > 0.0;
        let record_ops = cfg.record_ops;
        let tick = Duration::from_millis(cfg.tick_ms);
        threads.push(std::thread::spawn(move || {
            let mut rng = thread_rng(seed, 0xE0);
            let mut epoch_index = 0u64;
            let mut next = Instant::now() + tick;
            while !stop.load(Ordering::Relaxed) {
                let now = Instant::now();
                if now < next {
                    std::thread::sleep((next - now).min(Duration::from_millis(50)));
                    continue;
                }
                let lag = now.saturating_duration_since(next);
                if lag > tick / 10 {
                    late_ticks.fetch_add(1, Ordering::Relaxed);
                }
                max_lag.fetch_max(lag.as_micros() as u64, Ordering::Relaxed);
                next = now + tick;

                let known = universe.len();
                let plan = stream.plan(epoch_index, known);
                epoch_index += 1;

                let submit_started = Instant::now();
                let mut submitted = 0u64;
                let mut fresh = Vec::new();
                for i in 0..plan.new_keys {
                    let idx = known + i;
                    if backend
                        .submit(&universe.space.label(idx), &universe.space.value(idx, 0))
                        .is_ok()
                    {
                        submitted += 1;
                        fresh.push((idx, 0u64));
                    }
                }
                for _ in 0..plan.updates {
                    if known == 0 {
                        break;
                    }
                    let idx = target.sample(&mut rng, known);
                    let version = universe
                        .ledger
                        .as_ref()
                        .and_then(|l| l.get(&idx).map(|e| e.0 + 1))
                        .unwrap_or(1);
                    if backend
                        .submit(&universe.space.label(idx), &universe.space.value(idx, version))
                        .is_ok()
                    {
                        submitted += 1;
                        fresh.push((idx, version));
                    }
                }
                if submitted > 0 {
                    let mut s = update_stats.lock().expect("update stats");
                    let per = submit_started.elapsed() / submitted.max(1) as u32;
                    for _ in 0..submitted {
                        s.record(per, 0);
                    }
                }
                let started = Instant::now();
                match backend.commit(epoch_index) {
                    Ok(Some(ack)) => {
                        // Labels become part of the queryable universe
                        // only once they are committed — otherwise a
                        // query thread would ask for a leaf that does
                        // not exist yet and count a phantom 404.
                        if plan.new_keys > 0 {
                            universe.n.store(known + plan.new_keys, Ordering::Relaxed);
                        }
                        commit_stats
                            .lock()
                            .expect("commit stats")
                            .record(started.elapsed(), 0);
                        epochs.fetch_add(1, Ordering::Relaxed);
                        leaves.store(ack.n_leaves, Ordering::Relaxed);
                        entries.store(ack.n_entries, Ordering::Relaxed);
                        worst_commit.fetch_max(ack.commit_micros, Ordering::Relaxed);
                        if record_ops {
                            // The ack's `n_leaves`/`n_entries` are the
                            // forest totals after this commit — exactly the
                            // cumulative entries the per-op window
                            // arithmetic wants.
                            let mut table = epoch_leaves.write().expect("epoch leaves");
                            let slot = ack.epoch as usize;
                            let extend = |series: &mut Vec<u64>, total: u64| {
                                if slot >= series.len() {
                                    let last = series.last().copied().unwrap_or(0);
                                    series.resize(slot + 1, last);
                                }
                                series[slot] = total;
                            };
                            extend(&mut table.leaves, ack.n_leaves);
                            extend(&mut table.entries, ack.n_entries);
                        }
                        for (idx, version) in fresh {
                            universe.commit_to_ledger(idx, version, ack.epoch);
                        }
                        if verify {
                            let mut a = auditor.lock().expect("auditor lock");
                            if let Err(e) = a.sync(backend.as_ref()) {
                                eprintln!("fmn_loadgen: auditor sync failed: {e}");
                            }
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        commit_stats.lock().expect("commit stats").errors += 1;
                        eprintln!("fmn_loadgen: epoch commit failed: {e}");
                    }
                }
            }
            Vec::new()
        }));
    }

    // Query load.
    let query_threads = if cfg.closed_workers > 0 {
        cfg.closed_workers
    } else {
        cfg.open_workers.max(1)
    };
    let op_records: Arc<Mutex<Vec<OpRecord>>> = Arc::new(Mutex::new(Vec::new()));
    for t in 0..query_threads {
        let backend = Arc::clone(&backend);
        let universe = Arc::clone(&universe);
        let stop = Arc::clone(&stop);
        let auditor = Arc::clone(&auditor);
        let (lookup_mix, monitor_mix) = (lookup_mix.clone(), monitor_mix.clone());
        let epoch_leaves = Arc::clone(&epoch_leaves);
        let op_records = Arc::clone(&op_records);
        let cfg = cfg.clone();
        threads.push(std::thread::spawn(move || {
            query_worker(
                t as u64,
                backend,
                universe,
                stop,
                auditor,
                lookup_mix,
                monitor_mix,
                since_policy,
                cfg,
                epoch_leaves,
                op_records,
            )
        }));
    }

    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(cfg.duration_secs) {
        std::thread::sleep(Duration::from_millis(20));
    }
    stop.store(true, Ordering::Relaxed);
    let elapsed = started.elapsed();

    let mut stats = RunStats {
        elapsed,
        cores: backend.cores(),
        lookup_mix: cfg.lookup_mix.clone(),
        monitor_mix: cfg.monitor_mix.clone(),
        workers: query_threads,
        ..Default::default()
    };
    for t in threads {
        for (op, s) in t.join().map_err(|_| "query thread panicked".to_string())? {
            stats.merge_thread(op, &s);
        }
    }
    stats.rusage = match (usage_start, ResourceUsage::now()) {
        (Some(start), Some(end)) => Some(end.since(&start)),
        _ => None,
    };
    // Counters are read AFTER the joins: the update thread finishes its
    // in-flight commit during the join, and that commit's epoch/leaves
    // must count — reading before the join dropped it, so a run whose
    // only commit outlived the stop flag reported `epochs 0` while its
    // commit stats said otherwise.
    stats.universe = universe.len();
    stats.epochs = epochs.load(Ordering::Relaxed);
    stats.leaves = leaves.load(Ordering::Relaxed);
    stats.entries = entries.load(Ordering::Relaxed);
    stats.worst_commit_micros = worst_commit.load(Ordering::Relaxed);
    stats.late_ticks = late_ticks.load(Ordering::Relaxed);
    stats.max_lag_micros = max_lag.load(Ordering::Relaxed);
    stats.merge_thread(Op::Commit, &commit_stats.lock().expect("commit stats"));
    stats.merge_thread(Op::Update, &update_stats.lock().expect("update stats"));
    stats.op_records = std::mem::take(&mut *op_records.lock().expect("op records"));
    // Best-effort: losing this save costs the next run one segment of
    // re-auditing, which is not worth discarding a finished run's stats.
    if cfg.verify_fraction > 0.0 {
        let a = auditor.lock().expect("auditor lock");
        stats.raced = a.raced;
        if let Err(e) = save_auditor_state(&cfg, &a) {
            eprintln!("fmn_loadgen: {e}");
        }
    }
    Ok(stats)
}

fn save_auditor_state(cfg: &RunConfig, auditor: &Auditor) -> Result<(), String> {
    // An adopted head is not audited state. Config rejects the combination
    // up front; this keeps the invariant true locally too, since `absorb`
    // on a bootstrapped client would persist summaries with no blooms —
    // a state file that fails its own count check on load.
    if auditor.bootstrap {
        return Ok(());
    }
    let Some(dir) = &cfg.auditor_state else {
        return Ok(());
    };
    let mut state = crate::client::ClientState::new(
        cfg.m,
        cfg.k,
        cfg.lam,
        cfg.max_entries_per_leaf,
        cfg.bucket_leaves,
    );
    state.absorb(&auditor.kt);
    state.save(dir).map_err(|e| format!("auditor state save: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn query_worker(
    id: u64,
    backend: Arc<dyn Backend>,
    universe: Arc<Universe>,
    stop: Arc<AtomicBool>,
    auditor: Arc<Mutex<Auditor>>,
    lookup_mix: Mix,
    monitor_mix: Mix,
    since_policy: SincePolicy,
    cfg: RunConfig,
    epoch_leaves: Arc<RwLock<EpochTotals>>,
    op_records: Arc<Mutex<Vec<OpRecord>>>,
) -> Vec<(Op, OpStats)> {
    let mut rng = thread_rng(cfg.query_seed.unwrap_or(cfg.seed), 0x100 + id);
    let mut lookup = OpStats::default();
    let mut monitor = OpStats::default();
    // Accumulated locally and handed over once at the end: a lock per
    // request would serialize the workers this run exists to measure.
    let mut records: Vec<OpRecord> = Vec::new();
    let open = cfg.closed_workers == 0;
    let workers = if open { cfg.open_workers.max(1) } else { cfg.closed_workers };
    // Per-thread share of the offered rate.
    let lookup_rate = cfg.lookup_rate / workers as f64;
    let monitor_rate = cfg.monitor_rate / workers as f64;
    if open && lookup_rate <= 0.0 && monitor_rate <= 0.0 {
        return vec![(Op::Lookup, lookup), (Op::Monitor, monitor)];
    }
    // Taken only on the recording path, where the extra work is already
    // being paid for; the update thread is the sole writer, one tick
    // apart, so readers never contend for long.
    let covered = |from: u64, head: u64| {
        epoch_leaves.read().expect("epoch leaves").covered(from, head)
    };
    // A row template: everything a request has in common before it is
    // answered, so each arm only fills in what it actually learned.
    let blank = |op: Op, outcome: Outcome, label_index: u64, micros: u64| OpRecord {
        op,
        outcome,
        worker: id,
        label_index,
        micros,
        bytes: 0,
        head_epoch: 0,
        since_epoch: None,
        entry_epoch: None,
        covered_leaves: None,
        covered_entries: None,
        script_bytes: 0,
        path_len: 0,
        absence_labels: 0,
        verified: None,
    };
    let mut next_lookup = Instant::now();
    let mut next_monitor = Instant::now();

    while !stop.load(Ordering::Relaxed) {
        let n = universe.len();
        if n == 0 {
            std::thread::sleep(Duration::from_millis(5));
            continue;
        }

        // Choose the next op and, in open loop, when it is due.
        let (op, due) = if open {
            match (lookup_rate > 0.0, monitor_rate > 0.0) {
                (true, true) => {
                    if next_lookup <= next_monitor {
                        (Op::Lookup, next_lookup)
                    } else {
                        (Op::Monitor, next_monitor)
                    }
                }
                (true, false) => (Op::Lookup, next_lookup),
                (false, true) => (Op::Monitor, next_monitor),
                (false, false) => break,
            }
        } else if rng.gen_bool(cfg.lookup_share.clamp(0.0, 1.0)) {
            (Op::Lookup, Instant::now())
        } else {
            (Op::Monitor, Instant::now())
        };

        if open {
            let now = Instant::now();
            if due > now {
                std::thread::sleep((due - now).min(Duration::from_millis(50)));
                continue;
            }
        }

        let stats = match op {
            Op::Lookup => &mut lookup,
            _ => &mut monitor,
        };
        let mix = match op {
            Op::Lookup => &lookup_mix,
            _ => &monitor_mix,
        };
        let idx = mix.sample(&mut rng, n);
        let label = universe.space.label(idx);
        let committed = universe.ledger.as_ref().and_then(|l| l.get(&idx).map(|e| *e));
        let verify = cfg.verify_fraction >= 1.0
            || (cfg.verify_fraction > 0.0 && rng.gen_bool(cfg.verify_fraction));

        // Open loop measures from the intended arrival, so queueing and
        // backlog land in the tail instead of vanishing.
        let started = if open { due } else { Instant::now() };

        match op {
            Op::Lookup => {
                let answer = backend.lookup(&label);
                let elapsed = started.elapsed();
                let micros = elapsed.as_micros() as u64;
                match answer {
                    Ok(Answer::Ok { msg, bytes }) => {
                        stats.record(elapsed, bytes);
                        // Cross-check against what the driver knows was
                        // committed: a proof-carrying answer can still be a
                        // STALE one, and only the writer knows that. The
                        // claimed epoch is read off the proof unverified —
                        // bookkeeping, not evidence.
                        let claimed_epoch =
                            msg.proof.claimed_position(msg.head_epoch).map_or(0, |p| p + 1);
                        if let Some((version, epoch)) = committed {
                            let stale = claimed_epoch < epoch;
                            let wrong_value =
                                claimed_epoch == epoch && msg.value != universe.space.value(idx, version);
                            if stale || wrong_value {
                                stats.verify_failed += 1;
                            }
                        }
                        let mut verdict = None;
                        if verify {
                            match verify_with_retry(
                                &auditor,
                                backend.as_ref(),
                                msg.head_epoch,
                                |kt, pk, l| {
                                    kt.verify_bucketed_lookup_bytes(&label, &msg.proof, pk, l)
                                        .is_some_and(|(v, _)| v == msg.value)
                                },
                            ) {
                                Verdict::Verified => {
                                    stats.verified += 1;
                                    verdict = Some(true);
                                }
                                Verdict::Failed(e) => {
                                    stats.verify_failed += 1;
                                    verdict = Some(false);
                                    eprintln!("fmn_loadgen: lookup verification failed: {e}");
                                }
                            }
                        }
                        if cfg.record_ops {
                            let entry = claimed_epoch;
                            records.push(OpRecord {
                                bytes: bytes as u64,
                                head_epoch: msg.head_epoch,
                                entry_epoch: Some(entry),
                                covered_leaves: covered(entry, msg.head_epoch).map(|(l, _)| l),
                                covered_entries: covered(entry, msg.head_epoch).map(|(_, e)| e),
                                script_bytes: msg.proof.absence_script.len() as u64,
                                path_len: msg.proof.membership.path.len() as u32,
                                absence_labels: msg.proof.absence_vrf.len() as u32,
                                verified: verdict,
                                ..blank(Op::Lookup, Outcome::Ok, idx, micros)
                            });
                        }
                    }
                    Ok(Answer::NotFound) => {
                        stats.errors += 1;
                        if cfg.record_ops {
                            records.push(blank(Op::Lookup, Outcome::NotFound, idx, micros));
                        }
                    }
                    Ok(Answer::Shed) => {
                        stats.shed += 1;
                        if cfg.record_ops {
                            records.push(blank(Op::Lookup, Outcome::Shed, idx, micros));
                        }
                    }
                    Err(e) => {
                        stats.errors += 1;
                        if stats.errors <= 3 {
                            eprintln!("fmn_loadgen: lookup error: {e}");
                        }
                        if cfg.record_ops {
                            records.push(blank(Op::Lookup, Outcome::Error, idx, micros));
                        }
                    }
                }
            }
            _ => {
                let head_epoch = committed.map(|(_, e)| e);
                let since = since_policy.bound(
                    &mut rng,
                    backend.head().map(|h| h.epoch).unwrap_or(0),
                    head_epoch,
                    1,
                );
                let answer = backend.monitor(&label, since);
                let elapsed = started.elapsed();
                let micros = elapsed.as_micros() as u64;
                match answer {
                    Ok(Answer::Ok { msg, bytes }) => {
                        stats.record(elapsed, bytes);
                        match msg {
                            MonitorAnswer::Unchanged(resp) => {
                                let mut verdict = None;
                                if verify {
                                    match verify_with_retry(
                                        &auditor,
                                        backend.as_ref(),
                                        resp.head_epoch,
                                        |kt, pk, l| {
                                            resp.since == since
                                                && kt.verify_bucketed_monitor_bytes(
                                                    &label, since, &resp.proof, pk, l,
                                                )
                                        },
                                    ) {
                                        Verdict::Verified => {
                                            stats.verified += 1;
                                            verdict = Some(true);
                                        }
                                        Verdict::Failed(e) => {
                                            stats.verify_failed += 1;
                                            verdict = Some(false);
                                            eprintln!(
                                                "fmn_loadgen: monitor verification failed: {e}"
                                            );
                                        }
                                    }
                                }
                                if cfg.record_ops {
                                    records.push(OpRecord {
                                        bytes: bytes as u64,
                                        head_epoch: resp.head_epoch,
                                        since_epoch: Some(resp.since),
                                        covered_leaves: covered(resp.since, resp.head_epoch)
                                            .map(|(l, _)| l),
                                        covered_entries: covered(resp.since, resp.head_epoch)
                                            .map(|(_, e)| e),
                                        script_bytes: resp.proof.absence_script.len() as u64,
                                        absence_labels: resp.proof.absence_vrf.len() as u32,
                                        verified: verdict,
                                        ..blank(Op::Monitor, Outcome::Unchanged, idx, micros)
                                    });
                                }
                            }
                            MonitorAnswer::Changed(resp) => {
                                stats.changed += 1;
                                let mut verdict = None;
                                if verify {
                                    match verify_with_retry(
                                        &auditor,
                                        backend.as_ref(),
                                        resp.head_epoch,
                                        |kt, pk, l| {
                                            kt.verify_bucketed_lookup_bytes(
                                                &label, &resp.proof, pk, l,
                                            )
                                            .is_some_and(|(v, p)| v == resp.value && p >= since)
                                        },
                                    ) {
                                        Verdict::Verified => {
                                            stats.verified += 1;
                                            verdict = Some(true);
                                        }
                                        Verdict::Failed(e) => {
                                            stats.verify_failed += 1;
                                            verdict = Some(false);
                                            eprintln!(
                                                "fmn_loadgen: change-notice verification failed: {e}"
                                            );
                                        }
                                    }
                                }
                                if cfg.record_ops {
                                    // A change notice proves the newest
                                    // entry, so its absence region starts at
                                    // that entry — not at `since`, which is
                                    // kept alongside as the question asked.
                                    let entry = resp
                                        .proof
                                        .claimed_position(resp.head_epoch)
                                        .map_or(0, |p| p + 1);
                                    records.push(OpRecord {
                                        bytes: bytes as u64,
                                        head_epoch: resp.head_epoch,
                                        since_epoch: Some(since),
                                        entry_epoch: Some(entry),
                                        covered_leaves: covered(entry, resp.head_epoch)
                                            .map(|(l, _)| l),
                                        covered_entries: covered(entry, resp.head_epoch)
                                            .map(|(_, e)| e),
                                        script_bytes: resp.proof.absence_script.len() as u64,
                                        path_len: resp.proof.membership.path.len() as u32,
                                        absence_labels: resp.proof.absence_vrf.len() as u32,
                                        verified: verdict,
                                        ..blank(Op::Monitor, Outcome::Changed, idx, micros)
                                    });
                                }
                            }
                        }
                    }
                    Ok(Answer::NotFound) => {
                        stats.errors += 1;
                        if cfg.record_ops {
                            records.push(OpRecord {
                                since_epoch: Some(since),
                                ..blank(Op::Monitor, Outcome::NotFound, idx, micros)
                            });
                        }
                    }
                    Ok(Answer::Shed) => {
                        stats.shed += 1;
                        if cfg.record_ops {
                            records.push(OpRecord {
                                since_epoch: Some(since),
                                ..blank(Op::Monitor, Outcome::Shed, idx, micros)
                            });
                        }
                    }
                    Err(e) => {
                        stats.errors += 1;
                        if stats.errors <= 3 {
                            eprintln!("fmn_loadgen: monitor error: {e}");
                        }
                        if cfg.record_ops {
                            records.push(OpRecord {
                                since_epoch: Some(since),
                                ..blank(Op::Monitor, Outcome::Error, idx, micros)
                            });
                        }
                    }
                }
            }
        }

        if open {
            let gap = |rate: f64, rng: &mut rand::rngs::StdRng| {
                let u: f64 = rng.gen_range(0.0..1.0);
                Duration::from_secs_f64((-(1.0 - u).ln() / rate).min(3600.0))
            };
            match op {
                Op::Lookup => next_lookup = due + gap(lookup_rate, &mut rng),
                _ => next_monitor = due + gap(monitor_rate, &mut rng),
            }
        }
    }
    if !records.is_empty() {
        op_records.lock().expect("op records").append(&mut records);
    }
    vec![(Op::Lookup, lookup), (Op::Monitor, monitor)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{StoreConfig, TierPolicy};

    const M: u32 = 14;
    const K: u32 = 2;
    const LAM: u32 = 256;
    const L: u64 = 64;
    /// Identities are 16 bytes and values 32 — the service refuses
    /// anything else, so the fixtures say the sizes out loud.
    const ONE: &[u8; 16] = b"id-one-aaaaaaaaa";
    const TWO: &[u8; 16] = b"id-two-aaaaaaaaa";
    const VAL: &[u8; 32] = b"value-one-padded-to-32-bytes!!!!";

    fn service_at(name: &str) -> (Arc<KtService>, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("fmn-driver-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = StoreConfig::new(M, K, LAM)
            .with_vrf_secret(vrf::SecretKey::from_seed(*blake3::hash(b"driver test").as_bytes()))
            .with_bucket_leaves(L)
            .with_min_meta_level(3)
            .with_tiers(TierPolicy::full_coverage(3, 6, 3));
        (Arc::new(KtService::open(&dir, cfg).expect("open service")), dir)
    }

    fn auditor_for(backend: &dyn Backend) -> Auditor {
        let mut a = Auditor {
            kt: KTClient::new(M, K, LAM, 0, L),
            bootstrap: false,
            params: None,
            recent: VecDeque::with_capacity(HEADS_RETAINED),
            shadow: KTClient::new(M, K, LAM, 0, L),
            raced: 0,
        };
        a.catch_up(backend).expect("catch up");
        a
    }

    /// The race this harness has to survive: one auditor serves every
    /// worker and only moves forward, so a commit landing between an answer
    /// and its check leaves a proof against a head the auditor has left.
    /// It is still verified — against that head — and counted.
    #[test]
    fn a_response_overtaken_by_a_commit_is_checked_at_the_head_it_names() {
        let (service, dir) = service_at("raced");
        let backend = InProcess::new(Arc::clone(&service), 1);
        service.submit(ONE, VAL).expect("submit");
        backend.commit(1).expect("commit").expect("an epoch");

        let auditor = Mutex::new(auditor_for(&backend));
        let Ok(Answer::Ok { msg, .. }) = backend.lookup(ONE) else {
            panic!("lookup must answer");
        };
        assert_eq!(msg.head_epoch, 1);

        // A commit the response knows nothing about, adopted by the
        // auditor — as another worker's verification would have done.
        service.submit(TWO, b"value-two-padded-to-32-bytes!!!!").expect("submit");
        backend.commit(2).expect("commit").expect("an epoch");
        auditor.lock().unwrap().catch_up(&backend).expect("advance");
        assert_eq!(auditor.lock().unwrap().kt.current_epoch, 2);

        let verdict = verify_with_retry(&auditor, &backend, msg.head_epoch, |kt, pk, l| {
            kt.verify_bucketed_lookup_bytes(ONE, &msg.proof, pk, l)
                .is_some_and(|(v, _)| v == msg.value)
        });
        assert!(matches!(verdict, Verdict::Verified), "a raced response still verifies");
        assert_eq!(auditor.lock().unwrap().raced, 1, "and says so");

        // The retained head is a real check, not a waiver: the same proof
        // against a value the server did not answer with still fails.
        let verdict = verify_with_retry(&auditor, &backend, msg.head_epoch, |kt, pk, l| {
            kt.verify_bucketed_lookup_bytes(ONE, &msg.proof, pk, l)
                .is_some_and(|(v, _)| v == b"not-what-the-server-said!!!!!!!!".to_vec())
        });
        match verdict {
            Verdict::Failed(e) => assert!(e.contains("at its own head 1"), "{e}"),
            Verdict::Verified => panic!("a wrong answer must not pass at a retained head"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The window is bounded, and past it the failure is the plain one —
    /// no silent pass for a proof nobody can check.
    #[test]
    fn a_head_older_than_the_window_is_not_retained() {
        let (service, dir) = service_at("window");
        let backend = InProcess::new(Arc::clone(&service), 1);
        service.submit(ONE, VAL).expect("submit");
        backend.commit(1).expect("commit").expect("an epoch");
        let auditor = Mutex::new(auditor_for(&backend));
        let Ok(Answer::Ok { msg, .. }) = backend.lookup(ONE) else {
            panic!("lookup must answer");
        };
        for e in 2..=(HEADS_RETAINED as u64 + 2) {
            service.submit(format!("id-{e:013}").as_bytes(), VAL).expect("submit");
            backend.commit(e).expect("commit").expect("an epoch");
            auditor.lock().unwrap().catch_up(&backend).expect("advance");
        }
        assert!(auditor.lock().unwrap().recent.iter().all(|(e, ..)| *e != msg.head_epoch));
        let verdict = verify_with_retry(&auditor, &backend, msg.head_epoch, |kt, pk, l| {
            kt.verify_bucketed_lookup_bytes(ONE, &msg.proof, pk, l)
                .is_some_and(|(v, _)| v == msg.value)
        });
        match verdict {
            Verdict::Failed(e) => assert!(e.contains("audited"), "{e}"),
            Verdict::Verified => panic!("nothing retains that head"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
