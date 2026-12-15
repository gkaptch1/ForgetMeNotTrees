//! Store surgery CLI: extend a built store's cc-tier coverage in place.
//! All logic lives in [`merkle_bloom::store::backfill`]; this is argument
//! parsing and reporting.
//!
//! ```text
//! fmn_backfill --dir <store> \
//!   --expect-tiers graded:0,4,8/4:6/9:5 \
//!   --tiers graded:0,4,8/2:6,4:6/9:5 \
//!   --dry-run
//! ```
//!
//! The store must not be opened by anything else while this runs: an open
//! enforces the current manifest's committed counts and deletes in-progress
//! records (that is recovery working; re-run to redo the work). After the
//! manifest publishes, every open of this store must pass the NEW tier
//! spec — the store does not record it, so update your run scripts in the
//! same breath. That includes re-running THIS tool: once published, the
//! new spec is what `--expect-tiers` must say (a re-run with old=new is a
//! validated no-op; the stale expectation is refused).

use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use merkle_bloom::store::backfill::{self, Options};
use merkle_bloom::store::TierPolicy;

#[derive(Parser, Debug)]
#[command(about = "Backfill cc-tier records into a built store (additive surgery)")]
struct Args {
    /// Store directory (a committed store — has a manifest).
    #[arg(long)]
    dir: PathBuf,
    /// The tier spec the store was BUILT with. Refused if it contradicts
    /// what is on disk — this is the only tier-spec check a store gets.
    #[arg(long)]
    expect_tiers: String,
    /// The target spec: the old one plus new cc bands BELOW the old cc
    /// floor. Anchors, dense band, and existing cc skips must be
    /// unchanged.
    #[arg(long)]
    tiers: String,
    /// Records per compute batch (parallel derive, sequential append).
    #[arg(long, default_value_t = 4096)]
    batch: usize,
    /// Verify every Nth record per level by re-deriving and byte-comparing
    /// (0 disables).
    #[arg(long, default_value_t = 997)]
    verify_every: u64,
    /// Rayon threads (0 = rayon's default).
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Validate and print the plan without writing anything.
    #[arg(long)]
    dry_run: bool,
}

fn parse_policy(what: &str, spec: &str) -> Result<TierPolicy, String> {
    TierPolicy::parse_spec(spec)?
        .ok_or_else(|| format!("{what}: `none` has no cc tier to backfill"))
}

fn main() {
    let args = Args::parse();
    if let Err(e) = run(&args) {
        eprintln!("fmn_backfill: {e}");
        std::process::exit(1);
    }
}

fn run(args: &Args) -> Result<(), String> {
    let old = parse_policy("--expect-tiers", &args.expect_tiers)?;
    let new = parse_policy("--tiers", &args.tiers)?;
    if args.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.threads)
            .build_global()
            .map_err(|e| format!("rayon: {e}"))?;
    }
    let opts = Options {
        batch: args.batch,
        verify_every: args.verify_every,
        dry_run: args.dry_run,
        progress: true,
    };
    let started = Instant::now();
    let report = backfill::run(&args.dir, &old, &new, &opts).map_err(|e| e.to_string())?;

    if report.levels.is_empty() {
        println!("nothing to do: every target cc level is already committed");
        return Ok(());
    }
    println!("{:<7} {:>6} {:>14} {:>14} {:>12}", "level", "skip", "records", "resumed-at", "bytes");
    let mut total_bytes = 0u64;
    for l in &report.levels {
        println!(
            "L{:<6} {:>6} {:>14} {:>14} {:>12}",
            l.level, l.skip, l.records, l.done, l.bytes
        );
        total_bytes += l.bytes;
    }
    println!(
        "total: {:.2} GiB across {} levels",
        total_bytes as f64 / (1u64 << 30) as f64,
        report.levels.len()
    );
    if args.dry_run {
        println!("dry run: nothing written");
        return Ok(());
    }
    println!(
        "appended {} records, verified {} by re-derivation, in {:.0}s",
        report.appended,
        report.verified,
        started.elapsed().as_secs_f64()
    );
    println!(
        "manifest published: {} — from now on every open of this store must use:\n  {}",
        report.manifest_published, args.tiers
    );
    Ok(())
}
