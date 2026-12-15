//! Store surgery: extend a built store's cc-tier coverage in place.
//!
//! Levels below `cc_min_level` are served from EF anchors alone, which
//! saves disk but builds chunk caches at serve time — a large share of
//! warm lookup cycles when the band is wide. This module moves that dial
//! on a built store without a re-ingest: cc records are pure functions of node index lists that the
//! store already holds (the EF anchors), so they can be derived and
//! appended after the fact, byte-identical to what native ingest would
//! have written — the record builder is literally shared
//! ([`FilterStore::build_cc_record`]).
//!
//! What "surgery" means concretely, in order:
//!
//! 1. Validate that the new policy is a PURE ADDITION: same anchors, same
//!    dense band, existing cc bands unchanged, new cc levels only below
//!    the old `cc_min_level`. Anything else is refused — a changed skip
//!    would silently reinterpret existing record boundaries.
//! 2. For each new cc level, creation order: derive the node's sorted
//!    index list (its own EF anchor at anchor levels; the union of its
//!    descendants' anchors at the covering anchor level otherwise, walked
//!    through the node-meta child pointers), build the record, append.
//! 3. `fsync` the cc files, then republish the manifest with the new
//!    levels in `filter_counts.cc`. The manifest is the commit point:
//!    crash anywhere before it and the next open (whose `truncate_to`
//!    enforces committed counts) removes the partial work; re-running the
//!    tool resumes from whatever the cc files already hold.
//!
//! The store must NOT be opened by anything else between step 2 and 3 —
//! an open enforces the OLD committed counts and deletes the new records
//! (correct recovery behavior; the records are derived data). Re-running
//! after that just does the work again.

use std::io;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;

use crate::bloom::saturated_bloom_root;
use crate::ef::elias_fano_decode;
use crate::store::filter_store::{cc_record_bytes, FilterStore, TierPolicy};
use crate::store::node_meta::NodeMetaStore;
use crate::store::{recovery, REC_NONE};

/// One level's share of the plan.
#[derive(Debug, Clone)]
pub struct LevelPlan {
    pub level: u32,
    pub skip: u32,
    /// Node-meta records at this level == cc records when complete.
    pub records: u64,
    /// Records already present in the cc file (resume point).
    pub done: u64,
    /// Bytes this level adds when complete.
    pub bytes: u64,
}

#[derive(Debug, Clone)]
pub struct Report {
    pub levels: Vec<LevelPlan>,
    /// Records appended by THIS run (excludes resumed work).
    pub appended: u64,
    /// Records re-derived and byte-compared in the verify pass.
    pub verified: u64,
    pub manifest_published: bool,
}

pub struct Options {
    /// Records per compute batch (parallel derive, sequential append).
    pub batch: usize,
    /// Verify every Nth record per level after appending (0 = skip).
    pub verify_every: u64,
    /// Plan only: validate, report, write nothing.
    pub dry_run: bool,
    /// Progress lines on stderr (a genesis-audit lesson: hours of silence
    /// reads as a hang and gets good runs killed).
    pub progress: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { batch: 4096, verify_every: 997, dry_run: false, progress: false }
    }
}

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Validate + plan + (unless dry-run) derive, append, verify, and publish.
pub fn run(dir: &Path, old: &TierPolicy, new: &TierPolicy, opts: &Options) -> io::Result<Report> {
    let manifest = recovery::recover(dir)?
        .ok_or_else(|| bad(format!("{}: no manifest — not a committed store", dir.display())))?;
    let (m, k, lam) = (manifest.m, manifest.k, manifest.lam);

    // Bind both policies to the store's own bucket height before comparing
    // anything. The committed artifacts were written under a clamped policy,
    // so an unclamped one here would expect cc records at levels that have
    // node metas but cannot hold a filter — and report a correct store as a
    // wrong `--expect-tiers`.
    let old = &old.clone().clamped_to_bucket(manifest.bucket_leaves);
    let new = &new.clone().clamped_to_bucket(manifest.bucket_leaves);

    // ---- policy compatibility: additions only --------------------------
    if new.anchor_levels != old.anchor_levels {
        return Err(bad("backfill cannot change anchor levels".into()));
    }
    if (new.dense_min_level, new.dense_skip) != (old.dense_min_level, old.dense_skip) {
        return Err(bad("backfill cannot change the dense band".into()));
    }
    for level in old.cc_min_level..old.dense_min_level {
        if new.cc_skip(level) != old.cc_skip(level) {
            return Err(bad(format!(
                "backfill cannot change the skip of existing cc level {level} \
                 ({:?} -> {:?}): record sizes are fixed at append time",
                old.cc_skip(level),
                new.cc_skip(level)
            )));
        }
    }
    if new.cc_min_level > old.cc_min_level {
        return Err(bad("new policy REMOVES cc levels; backfill only adds".into()));
    }
    // The old policy must describe the store we found: every old cc level
    // with nodes is in the manifest, and no manifest cc level is outside
    // the old policy. This is the only tier-spec check the store gets
    // anywhere (the manifest does not record the spec), so be loud.
    for (&level, _) in &manifest.filter_counts.cc {
        if old.cc_skip(level).is_none() {
            return Err(bad(format!(
                "store has committed cc records at level {level} but the given OLD \
                 policy has no cc there — wrong --expect-tiers?"
            )));
        }
    }
    for level in old.cc_min_level..old.dense_min_level {
        if manifest.level_counts.contains_key(&level)
            && !manifest.filter_counts.cc.contains_key(&level)
        {
            return Err(bad(format!(
                "OLD policy expects cc at level {level} but the store has none \
                 committed — wrong --expect-tiers?"
            )));
        }
    }

    // ---- the plan ------------------------------------------------------
    let metas = NodeMetaStore::open(&dir.join("nodes"))?;
    let mut fs = FilterStore::open(dir, m, k, lam, new.clone(), 0)?;

    let mut levels: Vec<LevelPlan> = Vec::new();
    for level in new.cc_min_level..old.cc_min_level {
        let Some(&records) = manifest.level_counts.get(&level) else {
            continue; // no nodes at this level (small store) — nothing to add
        };
        if manifest.filter_counts.cc.contains_key(&level) {
            continue; // already committed (idempotent re-run)
        }
        let skip = new
            .cc_skip(level)
            .ok_or_else(|| bad(format!("new policy has no cc skip for level {level}")))?;
        let al = new
            .covering_anchor_level(level)
            .ok_or_else(|| bad(format!("no covering anchor at or below level {level}")))?;
        if !manifest.level_counts.contains_key(&al) && records > 0 {
            return Err(bad(format!(
                "level {level} needs anchors at level {al}, which has no node records"
            )));
        }
        let done = if opts.dry_run { 0 } else { fs.cc_len(level)? };
        if done > records {
            return Err(bad(format!(
                "cc L{level} holds {done} records but the store has {records} nodes"
            )));
        }
        levels.push(LevelPlan {
            level,
            skip,
            records,
            done,
            bytes: records * cc_record_bytes(m, lam, skip) as u64,
        });
    }

    let mut report =
        Report { levels: levels.clone(), appended: 0, verified: 0, manifest_published: false };
    if opts.dry_run || levels.is_empty() {
        return Ok(report);
    }

    // ---- derive + append ----------------------------------------------
    let saturated_root = saturated_bloom_root(m, lam);
    let started = Instant::now();
    let total: u64 = levels.iter().map(|l| l.records - l.done).sum();
    let mut appended = 0u64;
    let mut last_report = Instant::now();
    for plan in &levels {
        let level = plan.level;
        let mut rec = plan.done;
        while rec < plan.records {
            let hi = (rec + opts.batch as u64).min(plan.records);
            let records: Vec<Vec<u8>> = (rec..hi)
                .into_par_iter()
                .map(|r| derive_record(&fs, &metas, new, &saturated_root, level, r))
                .collect::<io::Result<_>>()?;
            for (i, record) in records.iter().enumerate() {
                fs.append_cc_record(level, rec + i as u64, record)?;
            }
            appended += hi - rec;
            rec = hi;
            if opts.progress && last_report.elapsed().as_secs() >= 10 {
                let secs = started.elapsed().as_secs_f64();
                let rate = appended as f64 / secs.max(1e-9);
                eprintln!(
                    "backfill L{level}: {appended}/{total} records ({rate:.0}/s, \
                     ~{:.0}s left)",
                    (total - appended) as f64 / rate.max(1e-9)
                );
                last_report = Instant::now();
            }
        }
    }
    report.appended = appended;

    // ---- verify (sampled re-derive + byte-compare) ---------------------
    if opts.verify_every > 0 {
        for plan in &levels {
            let mut r = 0;
            while r < plan.records {
                let want =
                    derive_record(&fs, &metas, new, &saturated_root, plan.level, r)?;
                let got = fs.read_cc(plan.level, r)?;
                let mut got_bytes = Vec::with_capacity(got.len() * 32);
                for h in &got {
                    got_bytes.extend_from_slice(h);
                }
                if got_bytes != want {
                    return Err(bad(format!(
                        "verify failed: cc (L{}, {r}) differs from re-derivation",
                        plan.level
                    )));
                }
                report.verified += 1;
                r += opts.verify_every;
            }
        }
    }

    // ---- publish -------------------------------------------------------
    fs.sync_all()?;
    let mut manifest = manifest;
    for plan in &levels {
        manifest.filter_counts.cc.insert(plan.level, plan.records);
    }
    manifest.write(dir)?;
    report.manifest_published = true;
    Ok(report)
}

/// A node's cc record, derived from what the store already holds.
fn derive_record(
    fs: &FilterStore,
    metas: &NodeMetaStore,
    policy: &TierPolicy,
    saturated_root: &[u8; 32],
    level: u32,
    rec: u64,
) -> io::Result<Vec<u8>> {
    let build = |indices: &[u32], saturated: bool| {
        fs.build_cc_record(level, indices, saturated)
            .ok_or_else(|| bad(format!("policy lost cc at level {level} mid-run")))
    };
    let meta = metas.get(level, rec)?;
    if &meta.bloom_root == saturated_root {
        return build(&[], true);
    }
    let al = policy
        .covering_anchor_level(level)
        .ok_or_else(|| bad(format!("no covering anchor for level {level}")))?;
    let mut anchor_recs = Vec::with_capacity(1 << (level - al).min(6));
    collect_descendants(metas, level, rec, al, &mut anchor_recs)?;
    let mut indices: Vec<u32> = Vec::new();
    for r in anchor_recs {
        let blob = fs.read_anchor(al, r)?;
        if blob.is_empty() {
            // Empty blob = saturated placeholder; a saturated child under a
            // node whose bloom_root says unsaturated is corruption.
            return Err(bad(format!(
                "saturated anchor (L{al}, {r}) under unsaturated node (L{level}, {rec})"
            )));
        }
        indices.extend(
            elias_fano_decode(&blob)
                .ok_or_else(|| bad(format!("anchor decode failed (L{al}, {r})")))?,
        );
    }
    indices.sort_unstable();
    indices.dedup();
    build(&indices, false)
}

/// Meta records under `(level, rec)` at `target` level, left to right —
/// the same walk the serving layer's `descendants_at` does.
fn collect_descendants(
    metas: &NodeMetaStore,
    level: u32,
    rec: u64,
    target: u32,
    out: &mut Vec<u64>,
) -> io::Result<()> {
    if level == target {
        out.push(rec);
        return Ok(());
    }
    let meta = metas.get(level, rec)?;
    if meta.left == REC_NONE || meta.right == REC_NONE {
        return Err(bad(format!(
            "no child records below (L{level}, {rec}) — cannot reach anchor level {target}"
        )));
    }
    collect_descendants(metas, level - 1, meta.left, target, out)?;
    collect_descendants(metas, level - 1, meta.right, target, out)
}
