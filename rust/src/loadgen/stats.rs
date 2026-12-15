//! Latency/throughput accounting for a load run.
//!
//! Each query thread owns an [`OpStats`] set (no sharing, no locks on
//! the hot path) and they are merged once at the end. Latency is an
//! hdrhistogram in microseconds — the percentiles reported
//! (p50/p90/p99/p999/max) need the tail, not a mean.
//!
//! Optionally each request is ALSO kept as an [`OpRecord`] — same
//! measurement, unsummarized. Five quantiles answer "is it fast enough";
//! they cannot answer "how does cost vary with the age of the target" or
//! "what does the size/time relationship look like", which is what the
//! paper's figures are made of. Recording is off unless
//! `RunConfig::record_ops` is set, since a 60s monitor cell at 3k req/s
//! is ~200k rows.

use std::fmt::Write as _;
use std::io;
use std::time::Duration;

use hdrhistogram::Histogram;

/// Op kinds a run reports separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Op {
    Lookup,
    Monitor,
    Update,
    Commit,
}

impl Op {
    pub const ALL: [Op; 4] = [Op::Lookup, Op::Monitor, Op::Update, Op::Commit];

    pub fn name(self) -> &'static str {
        match self {
            Op::Lookup => "lookup",
            Op::Monitor => "monitor",
            Op::Update => "update",
            Op::Commit => "commit",
        }
    }
}

/// What became of one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// A lookup answered with a latest-entry proof.
    Ok,
    /// A monitoring answer proving nothing newer than the bound exists.
    Unchanged,
    /// A monitoring answer revealing a newer entry (a change notice).
    Changed,
    /// The server holds no entry for the label.
    NotFound,
    /// Shed by the server (queue full).
    Shed,
    Error,
}

impl Outcome {
    pub fn name(self) -> &'static str {
        match self {
            Outcome::Ok => "ok",
            Outcome::Unchanged => "unchanged",
            Outcome::Changed => "changed",
            Outcome::NotFound => "notfound",
            Outcome::Shed => "shed",
            Outcome::Error => "error",
        }
    }
}

/// One request, unsummarized — the row behind the aggregate percentiles.
///
/// The epoch fields are what make a row plottable against something
/// other than time: `label_index` is the position in the PRF label
/// universe (0 = oldest, n-1 = newest, so it IS the age axis), and
/// `covered_leaves` / `covered_entries` are how much the proof's absence
/// region actually spans, computed from the store's own per-epoch counts
/// rather than from the mix's nominal shape. The two differ by the leaf
/// cap: leaves are what the absence walk descends through, entries are
/// how many key updates the window represents.
#[derive(Debug, Clone)]
pub struct OpRecord {
    pub op: Op,
    pub outcome: Outcome,
    /// Query thread that issued it.
    pub worker: u64,
    /// Index in the PRF label universe.
    pub label_index: u64,
    /// Latency in microseconds — the same measurement the histogram gets
    /// (proof build plus serialization; verification is excluded, as it
    /// happens after the timer stops).
    pub micros: u64,
    /// Response bytes that crossed the boundary.
    pub bytes: u64,
    /// Server head epoch as reported in the answer.
    pub head_epoch: u64,
    /// The monitoring bound that was asked about (monitors only).
    pub since_epoch: Option<u64>,
    /// Epoch of the proven entry (lookups and change notices).
    pub entry_epoch: Option<u64>,
    /// Leaves committed in the epoch window the absence part of the proof
    /// covers: `(entry_epoch, head]` for a lookup or change notice,
    /// `(since_epoch, head]` for an unchanged monitoring answer. `None`
    /// when the backend cannot supply per-epoch counts (HTTP).
    pub covered_leaves: Option<u64>,
    /// Entries committed in that same window. Equals `covered_leaves` only
    /// at cap 1; above it the leaf count is what the proof walks and this
    /// is what the window means in updates.
    pub covered_entries: Option<u64>,
    /// Bytes of the absence/non-membership script alone — the part that
    /// grows with the covered window.
    pub script_bytes: u64,
    /// Membership path length of the newest entry; 0 when the answer
    /// carries no membership proof.
    pub path_len: u32,
    /// VRF proofs carried for the absence walk: one per later bucket (a
    /// lookup — the entry's own bucket reuses the membership's), or one
    /// per bucket the monitor's range meets.
    pub absence_labels: u32,
    /// `Some(true)` verified, `Some(false)` failed, `None` not sampled.
    pub verified: Option<bool>,
}

/// Header of the per-op CSV. `run` joins to the aggregate CSV, which is
/// where the store configuration for that cell lives.
pub const OPS_CSV_HEADER: &str = "run,mix,workers,op,outcome,worker,label_index,micros,bytes,\
     head_epoch,since_epoch,entry_epoch,covered_leaves,covered_entries,script_bytes,path_len,\
     absence_labels,verified\n";

/// Quote a field that may contain the delimiter.
///
/// The free-text columns routinely do, and silently: a graded tier spec
/// (`graded:6,10,13,16,19/6:16,...`) carries eight commas, and a label
/// mix (`recent:4=0.9,uniform=0.09`) two — enough to shift every column
/// after them and make a header-plus-rows file that no CSV reader parses
/// the way it looks.
fn csv_field(s: &str) -> std::borrow::Cow<'_, str> {
    if s.contains([',', '"', '\n']) {
        std::borrow::Cow::Owned(format!("\"{}\"", s.replace('"', "\"\"")))
    } else {
        std::borrow::Cow::Borrowed(s)
    }
}

/// Counters plus a latency histogram for one op kind.
#[derive(Debug, Clone)]
pub struct OpStats {
    pub hist: Histogram<u64>,
    pub ok: u64,
    /// Requests the server shed (503) — offered load above capacity.
    pub shed: u64,
    pub errors: u64,
    /// Responses whose proof was verified (sampling).
    pub verified: u64,
    /// Verification failures — the number that must stay zero.
    pub verify_failed: u64,
    /// Monitoring answers that proved a change rather than absence.
    pub changed: u64,
    pub bytes: u64,
}

impl Default for OpStats {
    fn default() -> Self {
        OpStats {
            // 1 µs .. 5 min, 3 significant figures.
            hist: Histogram::new_with_bounds(1, 300_000_000, 3).expect("histogram bounds"),
            ok: 0,
            shed: 0,
            errors: 0,
            verified: 0,
            verify_failed: 0,
            changed: 0,
            bytes: 0,
        }
    }
}

impl OpStats {
    pub fn record(&mut self, elapsed: Duration, bytes: usize) {
        self.ok += 1;
        self.bytes += bytes as u64;
        self.hist
            .saturating_record((elapsed.as_micros() as u64).max(1));
    }

    pub fn merge(&mut self, other: &OpStats) {
        self.hist.add(&other.hist).expect("compatible histograms");
        self.ok += other.ok;
        self.shed += other.shed;
        self.errors += other.errors;
        self.verified += other.verified;
        self.verify_failed += other.verify_failed;
        self.changed += other.changed;
        self.bytes += other.bytes;
    }

    pub fn quantile_micros(&self, q: f64) -> u64 {
        self.hist.value_at_quantile(q)
    }

    pub fn mean_bytes(&self) -> f64 {
        if self.ok == 0 {
            0.0
        } else {
            self.bytes as f64 / self.ok as f64
        }
    }
}

/// Everything a run reports.
#[derive(Debug, Clone, Default)]
pub struct RunStats {
    pub ops: std::collections::BTreeMap<Op, OpStats>,
    /// Wall-clock of the measured phase.
    pub elapsed: Duration,
    /// Epochs committed during the run.
    pub epochs: u64,
    /// Forest leaves after the last commit of the run.
    pub leaves: u64,
    /// Entries (ops) committed as of the last commit of the run. This is
    /// the volume figure: at a cap above 1 a single leaf carries many of
    /// them, so `leaves` alone says little about how much was ingested.
    pub entries: u64,
    /// Worst epoch commit, microseconds.
    pub worst_commit_micros: u64,
    /// Epoch ticks that started late because the previous commit was
    /// still running — pipeline lag, the soak's alarm.
    pub late_ticks: u64,
    pub max_lag_micros: u64,
    /// Prover cores the throughput is normalized by.
    pub cores: usize,
    /// Labels registered in the universe when the run ended — what a
    /// following run passes as `existing_labels`.
    pub universe: u64,
    /// Mean MHz of the busiest allowed CPUs while the run was measured,
    /// where the platform exposes clocks (/proc/cpuinfo); `None` elsewhere.
    /// Scaling ratios against a 1-worker baseline are only comparable
    /// per-clock: a lone busy core turbos above the all-core clock.
    pub cpu_mhz: Option<f64>,
    /// Every request, in issue order per worker — empty unless
    /// `RunConfig::record_ops` was set.
    pub op_records: Vec<OpRecord>,
    /// The label mixes the queries were drawn from, so a per-op row can
    /// name its own mix without the reader parsing the run label.
    pub lookup_mix: String,
    pub monitor_mix: String,
    /// Query threads that generated the load.
    pub workers: usize,
    /// Responses verified against a head the auditor had already left,
    /// because a commit landed between the answer and the check. Verified
    /// answers, not failures — but reported, since a server answering at
    /// stale heads on purpose would show up here and nowhere else.
    pub raced: u64,
    /// What the process spent over the measured phase (Linux only). This
    /// is what tells a sub-linear worker ladder's causes apart: CPU time
    /// per worker, page faults and block reads per request, voluntary
    /// context switches (blocking on locks or I/O).
    pub rusage: Option<ResourceUsage>,
}

impl RunStats {
    pub fn entry(&mut self, op: Op) -> &mut OpStats {
        self.ops.entry(op).or_default()
    }

    pub fn merge_thread(&mut self, op: Op, stats: &OpStats) {
        self.entry(op).merge(stats);
    }

    pub fn rate(&self, op: Op) -> f64 {
        let secs = self.elapsed.as_secs_f64();
        match self.ops.get(&op) {
            Some(s) if secs > 0.0 => s.ok as f64 / secs,
            _ => 0.0,
        }
    }

    /// Throughput normalized by prover cores (req/s/core).
    pub fn rate_per_core(&self, op: Op) -> f64 {
        if self.cores == 0 {
            0.0
        } else {
            self.rate(op) / self.cores as f64
        }
    }

    pub fn verify_failures(&self) -> u64 {
        self.ops.values().map(|s| s.verify_failed).sum()
    }

    /// Process CPU time over `workers × elapsed`: ~1 when every query
    /// thread is computing, well below it when they wait on I/O or locks.
    /// `None` without usage figures or a measured phase.
    pub fn utilization_per_worker(&self) -> Option<f64> {
        let u = self.rusage?;
        let budget = self.workers as f64 * self.elapsed.as_secs_f64();
        (budget > 0.0).then(|| (u.user_s + u.sys_s) / budget)
    }

    /// Human-readable summary.
    pub fn report(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "elapsed {:.2}s   epochs {}   entries {}   leaves {}   prover cores {}",
            self.elapsed.as_secs_f64(),
            self.epochs,
            self.entries,
            self.leaves,
            self.cores
        );
        let _ = writeln!(
            out,
            "worst epoch commit {:.1}ms   late ticks {}   max tick lag {:.1}ms",
            self.worst_commit_micros as f64 / 1000.0,
            self.late_ticks,
            self.max_lag_micros as f64 / 1000.0
        );
        if let Some(mhz) = self.cpu_mhz {
            let _ = writeln!(out, "busy-core MHz {mhz:.0}");
        }
        if let Some(u) = self.rusage {
            let util = self
                .utilization_per_worker()
                .map(|x| format!("{x:.2}"))
                .unwrap_or_else(|| "-".into());
            let _ = writeln!(
                out,
                "cpu user {:.1}s sys {:.1}s   utilization/worker {util}   minor faults {}   \
                 major faults {}   fs inputs {}   voluntary switches {}",
                u.user_s, u.sys_s, u.minor_faults, u.major_faults, u.fs_inputs, u.vol_ctx_switches
            );
        }
        if self.raced > 0 {
            let _ = writeln!(
                out,
                "{} response(s) checked against the head they were answered at, not the \
                 auditor's newer one",
                self.raced
            );
        }
        let _ = writeln!(
            out,
            "{:<8} {:>9} {:>8} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>10} {:>8}",
            "op", "count", "req/s", "/s/core", "p50 ms", "p90 ms", "p99 ms", "p999 ms",
            "max ms", "mean B", "verified"
        );
        for op in Op::ALL {
            let Some(s) = self.ops.get(&op) else { continue };
            if s.ok == 0 && s.errors == 0 && s.shed == 0 {
                continue;
            }
            let ms = |q: f64| s.quantile_micros(q) as f64 / 1000.0;
            let _ = writeln!(
                out,
                "{:<8} {:>9} {:>8.1} {:>8.1} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>10.0} {:>8}",
                op.name(),
                s.ok,
                self.rate(op),
                self.rate_per_core(op),
                ms(0.5),
                ms(0.9),
                ms(0.99),
                ms(0.999),
                s.hist.max() as f64 / 1000.0,
                s.mean_bytes(),
                s.verified,
            );
            if s.shed > 0 || s.errors > 0 || s.changed > 0 || s.verify_failed > 0 {
                let _ = writeln!(
                    out,
                    "{:<8} shed {} errors {} changed {} VERIFY FAILURES {}",
                    "", s.shed, s.errors, s.changed, s.verify_failed
                );
            }
        }
        out
    }

    /// One CSV row per op kind (header included).
    ///
    /// Every row carries the store configuration it was measured against
    /// (`m`/`min_meta_level`/`tiers`/cache budgets): a sweep names its
    /// runs by worker count and mix alone, so two configs appended to one
    /// file would otherwise be indistinguishable after the fact.
    ///
    /// `run` and `tiers` are quoted when they need to be. Result files
    /// written before that fix are ragged wherever the tier spec is a
    /// graded one — `graded:6,10,13,16,19/...` puts eight bare commas
    /// mid-row — so they parse with the columns after `tiers` shifted.
    ///
    /// `workers` and the usage columns come last, after `busy_mhz`, so a
    /// reader keyed on the older header still finds every column where it
    /// was. The usage columns are empty where the platform has no rusage.
    pub fn to_csv(&self, label: &RunLabel) -> String {
        let mut out = String::from(
            "run,op,count,shed,errors,verified,verify_failed,changed,elapsed_s,rate,rate_per_core,\
             p50_us,p90_us,p99_us,p999_us,max_us,mean_bytes,epochs,entries,leaves,worst_commit_us,\
             late_ticks,max_lag_us,cores,universe,m,k,lam,min_meta_level,tiers,subtree_cache,\
             filter_cache_mb,busy_mhz,workers,cpu_user_s,cpu_sys_s,minor_faults,fs_inputs,\
             vol_ctx_switches\n",
        );
        let run = csv_field(&label.run);
        let tiers = csv_field(&label.tiers);
        let usage = match self.rusage {
            Some(u) => format!(
                "{:.3},{:.3},{},{},{}",
                u.user_s, u.sys_s, u.minor_faults, u.fs_inputs, u.vol_ctx_switches
            ),
            None => ",,,,".into(),
        };
        for op in Op::ALL {
            let Some(s) = self.ops.get(&op) else { continue };
            let _ = writeln!(
                out,
                "{run},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{},{},{},{},{},{:.1},{},{},{},{},{},{},\
                 {},{},{},{},{},{},{},{},{},{},{},{usage}",
                op.name(),
                s.ok,
                s.shed,
                s.errors,
                s.verified,
                s.verify_failed,
                s.changed,
                self.elapsed.as_secs_f64(),
                self.rate(op),
                self.rate_per_core(op),
                s.quantile_micros(0.5),
                s.quantile_micros(0.9),
                s.quantile_micros(0.99),
                s.quantile_micros(0.999),
                s.hist.max(),
                s.mean_bytes(),
                self.epochs,
                self.entries,
                self.leaves,
                self.worst_commit_micros,
                self.late_ticks,
                self.max_lag_micros,
                self.cores,
                self.universe,
                label.m,
                label.k,
                label.lam,
                label.min_meta_level,
                tiers,
                label.subtree_cache,
                label.filter_cache_mb,
                self.cpu_mhz.map(|m| format!("{m:.0}")).unwrap_or_default(),
                self.workers,
            );
        }
        out
    }

    /// Stream [`op_records`](Self::op_records) as CSV, one line per
    /// request. Streamed rather than returned as a `String` because a
    /// single cell can hold hundreds of thousands of rows.
    ///
    /// Optional columns are written empty when they do not apply, which
    /// is what pandas/R read as NA.
    pub fn write_ops_csv<W: io::Write>(
        &self,
        w: &mut W,
        label: &RunLabel,
        header: bool,
    ) -> io::Result<()> {
        if header {
            w.write_all(OPS_CSV_HEADER.as_bytes())?;
        }
        let run = csv_field(&label.run);
        let (lookup_mix, monitor_mix) =
            (csv_field(&self.lookup_mix), csv_field(&self.monitor_mix));
        let num = |v: Option<u64>| v.map(|n| n.to_string()).unwrap_or_default();
        for r in &self.op_records {
            let mix = match r.op {
                Op::Monitor => &monitor_mix,
                _ => &lookup_mix,
            };
            writeln!(
                w,
                "{run},{mix},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                self.workers,
                r.op.name(),
                r.outcome.name(),
                r.worker,
                r.label_index,
                r.micros,
                r.bytes,
                r.head_epoch,
                num(r.since_epoch),
                num(r.entry_epoch),
                num(r.covered_leaves),
                num(r.covered_entries),
                r.script_bytes,
                r.path_len,
                r.absence_labels,
                r.verified.map(|v| if v { "1" } else { "0" }).unwrap_or(""),
            )?;
        }
        Ok(())
    }
}

/// What a CSV row was measured against: the run's name plus the store
/// configuration behind it.
#[derive(Debug, Clone, Default)]
pub struct RunLabel {
    pub run: String,
    pub m: u32,
    pub k: u32,
    pub lam: u32,
    pub min_meta_level: u32,
    /// Tier spec as given on the command line (`design`, `full:...`,
    /// `bands:...`, `none`), or `-` when the mode has no local store.
    pub tiers: String,
    pub subtree_cache: usize,
    pub filter_cache_mb: usize,
}

impl RunLabel {
    pub fn with_run(&self, run: String) -> RunLabel {
        RunLabel { run, ..self.clone() }
    }
}

/// Resident set size, when the platform makes it cheap to read.
pub fn rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/self/statm").ok()?;
        let pages: u64 = s.split_whitespace().nth(1)?.parse().ok()?;
        Some(pages * 4096)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// The whole process's CPU time, page faults, block reads and voluntary
/// context switches, from `getrusage(RUSAGE_SELF)`.
///
/// Per process, not per thread: a run measures the delta over its own
/// measured phase, which in a sweep holds that cell's query threads and
/// nothing else of note. Over HTTP it is the CLIENT's usage — the server's
/// proving happens in another process and is not counted.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ResourceUsage {
    pub user_s: f64,
    pub sys_s: f64,
    pub minor_faults: u64,
    pub major_faults: u64,
    /// Blocks read from the filesystem (`ru_inblock`, 512-byte units);
    /// page-cache hits do not count.
    pub fs_inputs: u64,
    /// The thread gave up the CPU before its slice ran out — waiting on a
    /// lock, a read, a condition.
    pub vol_ctx_switches: u64,
}

impl ResourceUsage {
    /// Counters so far; `None` where the platform has no cheap source.
    pub fn now() -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `rusage` is plain data (all-zero is valid), and
            // getrusage only writes into the struct it is handed.
            let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
            if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) } != 0 {
                return None;
            }
            let secs = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
            Some(ResourceUsage {
                user_s: secs(ru.ru_utime),
                sys_s: secs(ru.ru_stime),
                minor_faults: ru.ru_minflt as u64,
                major_faults: ru.ru_majflt as u64,
                fs_inputs: ru.ru_inblock as u64,
                vol_ctx_switches: ru.ru_nvcsw as u64,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    /// What was spent between `start` and `self`.
    pub fn since(&self, start: &Self) -> Self {
        ResourceUsage {
            user_s: (self.user_s - start.user_s).max(0.0),
            sys_s: (self.sys_s - start.sys_s).max(0.0),
            minor_faults: self.minor_faults.saturating_sub(start.minor_faults),
            major_faults: self.major_faults.saturating_sub(start.major_faults),
            fs_inputs: self.fs_inputs.saturating_sub(start.fs_inputs),
            vol_ctx_switches: self.vol_ctx_switches.saturating_sub(start.vol_ctx_switches),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_and_reports() {
        let mut a = OpStats::default();
        a.record(Duration::from_micros(1000), 100);
        a.record(Duration::from_micros(3000), 300);
        let mut b = OpStats::default();
        b.record(Duration::from_micros(2000), 200);
        b.shed = 5;
        a.merge(&b);
        assert_eq!(a.ok, 3);
        assert_eq!(a.shed, 5);
        assert_eq!(a.mean_bytes(), 200.0);
        assert!((a.quantile_micros(0.5) as f64 - 2000.0).abs() < 50.0);

        let mut run = RunStats { elapsed: Duration::from_secs(2), cores: 4, ..Default::default() };
        run.merge_thread(Op::Lookup, &a);
        assert!((run.rate(Op::Lookup) - 1.5).abs() < 1e-9);
        assert!((run.rate_per_core(Op::Lookup) - 0.375).abs() < 1e-9);
        assert!(run.report().contains("lookup"));
        let label = RunLabel {
            run: "t".into(),
            m: 20,
            min_meta_level: 6,
            tiers: "bands:6:10:14:5".into(),
            ..Default::default()
        };
        let csv = run.to_csv(&label);
        assert_eq!(csv.lines().count(), 2, "header + one op row");
        let row = csv.lines().nth(1).unwrap();
        assert!(row.starts_with("t,lookup,3,5,"));
        assert!(
            row.ends_with(",20,0,0,6,bands:6:10:14:5,0,0,,0,,,,,"),
            "config columns + empty busy_mhz, workers, empty usage: {row}"
        );
        assert_eq!(
            csv.lines().next().unwrap().split(',').count(),
            row.split(',').count(),
            "header and row column counts must match"
        );
    }

    /// The load columns land at the end of the row, in header order, and
    /// keep the row as wide as the header.
    #[test]
    fn load_columns_round_trip() {
        let mut run = RunStats {
            elapsed: Duration::from_secs(10),
            cores: 16,
            workers: 16,
            rusage: Some(ResourceUsage {
                user_s: 120.5,
                sys_s: 30.25,
                minor_faults: 7000,
                major_faults: 12,
                fs_inputs: 4096,
                vol_ctx_switches: 900,
            }),
            ..Default::default()
        };
        run.merge_thread(Op::Lookup, &OpStats::default());
        let csv = run.to_csv(&RunLabel { run: "load-w16".into(), ..Default::default() });
        let (head, row) = (csv.lines().next().unwrap(), csv.lines().nth(1).unwrap());
        assert!(
            head.ends_with(",busy_mhz,workers,cpu_user_s,cpu_sys_s,minor_faults,fs_inputs,vol_ctx_switches"),
            "{head}"
        );
        assert!(row.ends_with(",,16,120.500,30.250,7000,4096,900"), "{row}");
        assert_eq!(head.split(',').count(), row.split(',').count(), "{row}");
        // (120.5 + 30.25) CPU-seconds over 16 workers × 10 s.
        let util = run.utilization_per_worker().expect("usage present");
        assert!((util - 150.75 / 160.0).abs() < 1e-9, "{util}");
        assert!(run.report().contains("utilization/worker 0.94"), "{}", run.report());
    }

    #[test]
    fn usage_delta_never_goes_negative() {
        let a = ResourceUsage { user_s: 2.0, minor_faults: 10, ..Default::default() };
        let b = ResourceUsage { user_s: 3.5, minor_faults: 25, fs_inputs: 8, ..Default::default() };
        let d = b.since(&a);
        assert_eq!((d.user_s, d.minor_faults, d.fs_inputs), (1.5, 15, 8));
        assert_eq!(a.since(&b), ResourceUsage::default());
    }

    /// Regression: a graded tier spec and a weighted label mix both carry
    /// commas, and unquoted they shifted every column to their right —
    /// a file that looks fine and parses wrong.
    #[test]
    fn csv_quotes_fields_that_contain_commas() {
        let tiers = "graded:6,10,13,16,19/6:16,10:14,13:8/22:5";
        let mix = "recent:4=0.9,uniform=0.1";
        let label = RunLabel { run: format!("cell-{mix}"), tiers: tiers.into(), ..Default::default() };

        let mut run = RunStats { lookup_mix: mix.into(), ..Default::default() };
        run.merge_thread(Op::Lookup, &OpStats::default());
        let agg = run.to_csv(&label);
        let (head, row) = (agg.lines().next().unwrap(), agg.lines().nth(1).unwrap());
        assert_eq!(
            head.split(',').count(),
            fields(row).len(),
            "aggregate row does not line up with its header: {row}"
        );
        assert!(fields(row).contains(&tiers.to_string()), "tiers not recoverable: {row}");

        run.op_records = vec![sample_record(Op::Lookup, Outcome::Ok)];
        let mut out = Vec::new();
        run.write_ops_csv(&mut out, &label, true).expect("write");
        let text = String::from_utf8(out).unwrap();
        let (head, row) = (text.lines().next().unwrap(), text.lines().nth(1).unwrap());
        assert_eq!(head.split(',').count(), fields(row).len(), "per-op row: {row}");
        let cols = fields(row);
        assert_eq!(cols[0], format!("cell-{mix}"), "run name not recoverable");
        assert_eq!(cols[1], mix, "mix not recoverable");
    }

    /// Minimal RFC4180 split, enough to prove a row round-trips.
    fn fields(line: &str) -> Vec<String> {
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

    fn sample_record(op: Op, outcome: Outcome) -> OpRecord {
        OpRecord {
            op,
            outcome,
            worker: 1,
            label_index: 4242,
            micros: 12_345,
            bytes: 900,
            head_epoch: 20,
            since_epoch: None,
            entry_epoch: None,
            covered_leaves: None,
            covered_entries: None,
            script_bytes: 700,
            path_len: 31,
            absence_labels: 0,
            verified: None,
        }
    }

    #[test]
    fn ops_csv_writes_one_row_per_request() {
        let mut run = RunStats {
            lookup_mix: "uniform".into(),
            monitor_mix: "recent:8".into(),
            workers: 4,
            ..Default::default()
        };
        run.op_records = vec![
            OpRecord {
                entry_epoch: Some(7),
                covered_leaves: Some(1300),
                covered_entries: Some(5200),
                absence_labels: 3,
                verified: Some(true),
                ..sample_record(Op::Lookup, Outcome::Ok)
            },
            OpRecord {
                since_epoch: Some(19),
                covered_leaves: Some(64),
                covered_entries: Some(64),
                path_len: 0,
                verified: Some(false),
                ..sample_record(Op::Monitor, Outcome::Unchanged)
            },
            // Not sampled for verification, and no proof to describe.
            sample_record(Op::Lookup, Outcome::Shed),
        ];

        let mut out = Vec::new();
        let label = RunLabel { run: "cell-a".into(), ..Default::default() };
        run.write_ops_csv(&mut out, &label, true).expect("write");
        let text = String::from_utf8(out).expect("utf8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 4, "header + three rows");

        let cols = lines[0].split(',').count();
        for line in &lines[1..] {
            assert_eq!(line.split(',').count(), cols, "ragged row: {line}");
        }
        // Each row names its own mix, so a reader never has to parse the
        // run label to know what was queried.
        assert!(lines[1]
            .starts_with("cell-a,uniform,4,lookup,ok,1,4242,12345,900,20,,7,1300,5200,700,31,3,1"));
        assert!(lines[2]
            .starts_with("cell-a,recent:8,4,monitor,unchanged,1,4242,12345,900,20,19,,64,64,700,0,0,0"));
        // Unknowns are empty, which is what analysis tools read as NA —
        // never 0, which would be a real measurement.
        assert!(
            lines[3].ends_with(",,,,,700,31,0,"),
            "unsampled row must leave NAs empty: {}",
            lines[3]
        );

        let mut appended = Vec::new();
        run.write_ops_csv(&mut appended, &label, false).expect("write");
        assert!(
            !String::from_utf8(appended).unwrap().starts_with("run,"),
            "header must be written only for a fresh file"
        );
    }
}
