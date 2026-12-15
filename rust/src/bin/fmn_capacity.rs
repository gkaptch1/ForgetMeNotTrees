//! `fmn_capacity` — audit a store directory against the capacity table.
//!
//! The capacity table (the "reference table" below, pinned in this file's tests
//! as `reference_table`) is stated at one reference point (n=2^31, m=27, k=2,
//! one entry per leaf, anchors {10,13,16,19,22}, dense band from 2^24,
//! 90-day bundle retention). A benchmark store has a different shape, so
//! comparing its bytes against that column is meaningless. This tool
//! re-evaluates the table's *formulas* at whatever
//! `(n, m, k, lam, min_meta_level, tiers)` the store actually has, and
//! compares those to the bytes on disk.
//!
//! Two model columns, because two different things can be wrong:
//!
//!   * `model@shape` uses the manifest's real per-level record counts.
//!     Rows marked `exact` must land at Δ 0.0% — a nonzero delta there is
//!     a record-size formula that has drifted from the writer, or an
//!     uncommitted tail past the manifest's lengths. This isolates
//!     per-record cost from forest shape.
//!   * `model@cap` uses `count(L) <= n>>L` — level-L nodes have disjoint
//!     leaf sets and are never discarded, so at most `n/2^L` of them ever
//!     exist. This column is what projects to 2^31, and it is a bound,
//!     not a prediction: a forest whose merges leave levels partly filled
//!     sits under it.
//!
//! Rows the table states with `<=` (the label index) are checked against
//! the bound, not for equality. Rows with no formula yet (leaf-run lists,
//! epoch bundles) are measured and reported per entry so the projection
//! can carry them forward — run-list sizing has no formula, and this is
//! its measurement.
//!
//! Two denominators, because a store has two coordinate spaces. `entry.log`,
//! `entry.id` and the identity index are per ENTRY; `leaf.log`, `leaf.anc`
//! and everything node-shaped is per LEAF, and there are
//! `ceil(entries / cap)` of those. The report gives B/entry throughout —
//! it is the number that scales with the deployment's key count — and
//! names the leaf count separately. A node at level L covers `2^L` leaves,
//! hence `2^L × entries-per-leaf` keys, which is what its filter fill is
//! modeled from: raising the cap does not change how many keys a level
//! covers, it changes how few levels there are.
//!
//! Reads nothing but the newest MANIFEST and file lengths: no store open,
//! no replay, no locks. Safe to run against a store a benchmark is using.
//!
//! Auditing a store and projecting the design point are separate runs, by
//! design: with `--dir` the manifest is authoritative, so the two cannot
//! be conflated into one command that models a config the store isn't.
//!
//!   fmn_capacity --dir target/my-store --tiers bands:6:10:14:5
//!   fmn_capacity --dir <store> --tiers <spec> --project 31   # this config @2^31
//!   fmn_capacity --project 31 --m 27 --k 2 --lam 256 \
//!                --min-meta-level 10 --tiers design          # the design point

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use clap::Parser;

use merkle_bloom::store::filter_store::{cc_record_bytes, dense_record_bytes};
use merkle_bloom::store::label_index_disk::RUN_RECORD_LEN;
use merkle_bloom::store::manifest::Manifest;
use merkle_bloom::store::{
    leaves_for_ops, TierPolicy, ANCHOR_SAMPLE_EVERY, ENTRY_RECORD_LEN, EPOCH_RECORD_LEN,
    ID_RECORD_LEN, LEAF_RECORD_LEN, NODE_META_RECORD_LEN,
};
use merkle_bloom::trie::TrieTop;

/// One u40 record — `parents/L*.dat` and `leaf.anc`.
const U40_LEN: u64 = 5;
/// One `.idx` entry in a `BlobLevel` (u64 LE end offset).
const BLOB_IDX_LEN: u64 = 8;

#[derive(Parser)]
#[command(name = "fmn_capacity", about = "Audit store bytes against the capacity table")]
struct Cli {
    /// Store directory to audit. Omit only with `--project`.
    #[arg(long)]
    dir: Option<PathBuf>,
    /// Tier spec, e.g. `bands:6:10:14:5`, `full:6:14:5`, `design`.
    /// Without it the chunk-cache skips are inferred from record sizes,
    /// which still checks the counts but not the record-size formula.
    #[arg(long)]
    tiers: Option<String>,
    /// Also print the same formulas at 2^LOG2 ENTRIES (the projection that
    /// answers "does 2^31 fit"). The leaf count follows from the cap.
    /// Store-derived rows carry over per entry.
    #[arg(long)]
    project: Option<u32>,
    /// Leaf cap for the model (0 = one leaf per epoch batch). With `--dir`
    /// it comes from the manifest and passing a different one is an error.
    #[arg(long)]
    max_entries_per_leaf: Option<u32>,
    /// Depth of the persisted leaf trie tops (0 = none). With `--dir` it
    /// comes from the manifest and passing a different one is an error.
    #[arg(long)]
    trie_top_depth: Option<u32>,
    /// Entries per leaf the projection should assume, when the cap is 0
    /// (a leaf then holds a whole epoch batch, whose size is a deployment
    /// choice rather than a store parameter). With `--dir` it defaults to
    /// the audited store's own average.
    #[arg(long)]
    entries_per_leaf: Option<f64>,
    /// Pass/fail band on the modeled subtotal, in percent.
    #[arg(long, default_value_t = 10.0)]
    tolerance: f64,
    /// Model config. Required without `--dir`; with `--dir` these come
    /// from the manifest and passing one that contradicts it is an error
    /// (auditing a store against the wrong `m` produces nonsense).
    #[arg(long)]
    m: Option<u32>,
    #[arg(long)]
    k: Option<u32>,
    #[arg(long)]
    lam: Option<u32>,
    #[arg(long)]
    min_meta_level: Option<u32>,
    /// Leaves per bucket — a power of two. It decides which levels
    /// can hold a filter artifact at all (nothing above bucket height can,
    /// since no node up there carries a filter), so the tier rows depend on
    /// it as much as on `--tiers`.
    #[arg(long)]
    bucket_leaves: Option<u64>,
    /// Append the component table to a CSV.
    #[arg(long)]
    csv: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// On-disk accounting
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Comp {
    EntryLog,
    EntryId,
    LeafLog,
    TrieTop,
    LeafAnc,
    NodeMeta,
    Parents,
    EfDat,
    EfIdx,
    EfSkp,
    EfSkpIdx,
    Cc,
    Dense,
    RunsDat,
    RunsIdx,
    Index,
    EpochsIdx,
    Bundles,
    Manifests,
    Other,
}

impl Comp {
    fn label(self) -> &'static str {
        match self {
            Comp::EntryLog => "entry log",
            Comp::EntryId => "entry identities",
            Comp::LeafLog => "leaf records",
            Comp::TrieTop => "leaf trie tops",
            Comp::LeafAnc => "leaf min-level anc",
            Comp::NodeMeta => "node metas",
            Comp::Parents => "parent pointers",
            Comp::EfDat => "EF anchors",
            Comp::EfIdx => "EF anchor index",
            Comp::EfSkp => "EF seek samples",
            Comp::EfSkpIdx => "EF sample index",
            Comp::Cc => "chunk-tree caches",
            Comp::Dense => "dense band",
            Comp::RunsDat => "leaf-run lists",
            Comp::RunsIdx => "leaf-run index",
            Comp::Index => "label index",
            Comp::EpochsIdx => "epoch index",
            Comp::Bundles => "epoch bundles",
            Comp::Manifests => "manifests",
            Comp::Other => "UNCLASSIFIED",
        }
    }

    fn files(self) -> &'static str {
        match self {
            Comp::EntryLog => "entry.log",
            Comp::EntryId => "entry.id",
            Comp::LeafLog => "leaf.log",
            Comp::TrieTop => "leaf.trie",
            Comp::LeafAnc => "leaf.anc",
            Comp::NodeMeta => "nodes/L*.meta",
            Comp::Parents => "parents/L*.dat",
            Comp::EfDat => "filters/ef/L*.dat",
            Comp::EfIdx => "filters/ef/L*.idx",
            Comp::EfSkp => "filters/ef/L*.skp",
            Comp::EfSkpIdx => "filters/ef/L*.skpidx",
            Comp::Cc => "filters/cc/L*.dat",
            Comp::Dense => "filters/dense/L*.dat",
            Comp::RunsDat => "runs/L*.dat",
            Comp::RunsIdx => "runs/L*.idx",
            Comp::Index => "index/*",
            Comp::EpochsIdx => "epochs.idx",
            Comp::Bundles => "bundles.log",
            Comp::Manifests => "MANIFEST-*",
            Comp::Other => "(see below)",
        }
    }
}

/// Classify a store-relative path. Anything unrecognised lands in
/// [`Comp::Other`], which the report calls out — a new file the model
/// does not know about is exactly the blind spot this tool exists to
/// catch, so it must never be silently folded into a known row.
fn classify(rel: &Path) -> Comp {
    let parts: Vec<String> =
        rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    let name = parts.last().map(String::as_str).unwrap_or("");
    match parts.len() {
        1 => match name {
            "entry.log" => Comp::EntryLog,
            "entry.id" => Comp::EntryId,
            "leaf.log" => Comp::LeafLog,
            "leaf.trie" => Comp::TrieTop,
            "leaf.anc" => Comp::LeafAnc,
            "epochs.idx" => Comp::EpochsIdx,
            "bundles.log" => Comp::Bundles,
            _ if name.starts_with("MANIFEST-") => Comp::Manifests,
            _ => Comp::Other,
        },
        _ => match parts[0].as_str() {
            "index" => Comp::Index,
            "nodes" if name.ends_with(".meta") => Comp::NodeMeta,
            "parents" if name.ends_with(".dat") => Comp::Parents,
            "runs" if name.ends_with(".idx") => Comp::RunsIdx,
            "runs" if name.ends_with(".dat") => Comp::RunsDat,
            "filters" if parts.len() == 3 => match (parts[1].as_str(), name) {
                ("ef", n) if n.ends_with(".skpidx") => Comp::EfSkpIdx,
                ("ef", n) if n.ends_with(".skp") => Comp::EfSkp,
                ("ef", n) if n.ends_with(".idx") => Comp::EfIdx,
                ("ef", n) if n.ends_with(".dat") => Comp::EfDat,
                ("cc", n) if n.ends_with(".dat") => Comp::Cc,
                ("dense", n) if n.ends_with(".dat") => Comp::Dense,
                _ => Comp::Other,
            },
            _ => Comp::Other,
        },
    }
}

#[derive(Default)]
struct OnDisk {
    by_comp: BTreeMap<Comp, u64>,
    /// Every file under `index/`, for the run-count detail.
    index_files: Vec<(String, u64)>,
    /// Unclassified paths, so the report can name them.
    unknown: Vec<(String, u64)>,
    /// (component, level) → bytes, for the per-level record-size checks.
    by_level: BTreeMap<(Comp, u32), u64>,
}

fn level_of(name: &str) -> Option<u32> {
    let stem = name.strip_prefix('L')?;
    let end = stem.find(|c: char| !c.is_ascii_digit())?;
    stem[..end].parse().ok()
}

fn walk(root: &Path, rel: &Path, out: &mut OnDisk) -> std::io::Result<()> {
    for entry in std::fs::read_dir(root.join(rel))? {
        let entry = entry?;
        let path = rel.join(entry.file_name());
        let ft = entry.file_type()?;
        if ft.is_dir() {
            walk(root, &path, out)?;
            continue;
        }
        let len = entry.metadata()?.len();
        let comp = classify(&path);
        *out.by_comp.entry(comp).or_default() += len;
        let name = entry.file_name().to_string_lossy().into_owned();
        match comp {
            Comp::Index => out.index_files.push((name, len)),
            Comp::Other => out.unknown.push((path.to_string_lossy().into_owned(), len)),
            _ => {
                if let Some(l) = level_of(&name) {
                    *out.by_level.entry((comp, l)).or_default() += len;
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------

/// Expected distinct set bits in a node covering `keys` labels, `k`
/// hashes each, into `2^m` bits.
///
/// The argument is KEYS, not leaves: a node at level L covers `2^L`
/// leaves, and each leaf holds as many entries as the cap allows. That
/// distinction is the whole reason a bigger cap does not make filters
/// denser — it makes the tree shorter.
fn expected_set_bits(keys: f64, m: u32, k: u32) -> f64 {
    let bits = 2f64.powi(m as i32);
    let inserts = keys * k as f64;
    bits * (-(-inserts / bits).exp_m1())
}

/// A node is saturated once every bit is set, and a saturated node stores
/// an EMPTY anchor blob (provers branch on the canonical saturated root
/// before consulting artifacts). Expected-missing below half a bit is the
/// threshold: past it, all-ones is the overwhelmingly likely filter.
fn saturated(keys: f64, m: u32, k: u32) -> bool {
    let bits = 2f64.powi(m as i32);
    bits * (-(keys * k as f64) / bits).exp() < 0.5
}

/// Bytes of one EF anchor blob holding `t` sorted indices from `2^m`:
/// `n u32 BE | l u8 | low bits | high bits`, each stream byte-padded.
fn ef_blob_bytes(t: f64, m: u32) -> u64 {
    if t < 0.5 {
        return 4; // the encoder's empty-set case stores just the count
    }
    let universe = 2f64.powi(m as i32);
    let l = if universe <= t { 0.0 } else { (universe / t).log2().floor() };
    let low_bytes = (t * l / 8.0).ceil();
    // The last index sits near the top of the universe for any filter
    // with a meaningful fill, so max_high ~= universe >> l.
    let high_bytes = ((t + universe / 2f64.powf(l)) / 8.0).ceil();
    4 + 1 + low_bytes as u64 + high_bytes as u64
}

/// `(anchor blob bytes, seek-sample bytes)` for a node covering `keys`.
fn ef_bytes(keys: f64, m: u32, k: u32) -> (u64, u64) {
    if saturated(keys, m, k) {
        return (0, 0);
    }
    let t = expected_set_bits(keys, m, k);
    let samples = (t / ANCHOR_SAMPLE_EVERY as f64).ceil() as u64 * 4;
    (ef_blob_bytes(t, m), samples)
}

/// The running filter's resident cost: `(bits, deep cache at `skip`)`.
///
/// It is the one filter that is always in memory and never on disk — only
/// its root is persisted, in the manifest, and the bits are rebuilt at open
/// from the trees below bucket size. So it appears in no disk row, and at the
/// design point it is the largest single thing the serving process holds
/// beyond its caches: 128 MiB of bits at m = 30.
///
/// Plus its deep chunk-tree cache, which the commit path builds in place of
/// the merkleize at `fmn::RUNNING_DEEP_SKIP` so a zero-bit proof against it
/// costs a handful of hashes instead of the whole tree.
fn running_filter_ram(m: u32, lam: u32, skip: u32) -> (u64, u64) {
    ((1u64 << m) / 8, cc_record_bytes(m, lam, skip) as u64)
}

/// Recover a chunk-cache skip from a record size, inverting
/// `cc_record_bytes`: `rec = (2^(l-eff+1) - 1) * 32`.
fn infer_skip(rec_bytes: u64, m: u32, lam: u32) -> Option<u32> {
    let l = ((1u64 << m) / lam as u64).trailing_zeros();
    let nodes = rec_bytes / 32 + 1;
    if rec_bytes % 32 != 0 || !nodes.is_power_of_two() {
        return None;
    }
    let eff = l as i64 + 1 - nodes.trailing_zeros() as i64;
    (eff >= 0).then_some(eff as u32)
}

struct Config {
    n_leaves: u64,
    /// Committed entries — the deployment's key-update count, and the
    /// denominator every B/x figure uses.
    n_entries: u64,
    /// The store's leaf cap (0 = one leaf per epoch batch).
    cap: u32,
    /// Depth of the persisted leaf trie tops (0 = none).
    trie_top_depth: u32,
    m: u32,
    k: u32,
    lam: u32,
    min_meta_level: u32,
    /// Leaves per bucket. The tier policy is clamped to its height
    /// before it reaches this struct, so the per-level loop needs no ceiling
    /// of its own — but the running-filter row is sized from it.
    bucket_leaves: u64,
    policy: Option<TierPolicy>,
    /// level → node-meta records. Absent in projection mode, where the
    /// cap `n>>L` stands in.
    counts: Option<BTreeMap<u32, u64>>,
    n_epochs: u64,
    /// Which levels actually hold each artifact, per the manifest's
    /// filter counts. The tier spec is not stored in the manifest, so
    /// without `--tiers` this is what the model goes on — and it is the
    /// store's own record of the truth, not a guess.
    ef_levels: Option<Vec<u32>>,
    cc_levels: Option<Vec<u32>>,
    dense_levels: Option<Vec<u32>>,
    /// Dense record size recovered from disk, for the same reason.
    dense_rec_bytes: Option<u64>,
}

impl Config {
    fn top_level(&self) -> u32 {
        (64 - self.n_leaves.leading_zeros()).saturating_sub(1)
    }

    /// Mean entries per leaf — what turns a level's leaf count into the
    /// key count its filters cover. Measured from the store when there is
    /// one (the last leaf of each epoch is short, so this is not simply
    /// the cap).
    fn entries_per_leaf(&self) -> f64 {
        if self.n_leaves == 0 {
            return 1.0;
        }
        self.n_entries as f64 / self.n_leaves as f64
    }

    /// Keys covered by one node at `level`.
    fn keys_at_level(&self, level: u32) -> f64 {
        (1u64 << level) as f64 * self.entries_per_leaf()
    }

    /// Levels that carry node metas, and the record count at each.
    fn levels(&self, cap: bool) -> Vec<(u32, u64)> {
        match (&self.counts, cap) {
            (Some(c), false) => c.iter().map(|(&l, &n)| (l, n)).collect(),
            _ => (self.min_meta_level..=self.top_level())
                .map(|l| (l, (self.n_leaves >> l).max(1)))
                .collect(),
        }
    }

    /// Chunk-cache skip for a level: the tier spec when given, else what
    /// the on-disk record size implies.
    fn cc_skip(&self, level: u32, inferred: &BTreeMap<u32, u32>) -> Option<u32> {
        match &self.policy {
            Some(p) => p.cc_skip(level),
            None => self
                .cc_levels
                .as_ref()
                .filter(|ls| ls.contains(&level))
                .and_then(|_| inferred.get(&level).copied()),
        }
    }

    fn has_anchor(&self, level: u32) -> bool {
        match &self.policy {
            Some(p) => p.has_anchor(level),
            None => self.ef_levels.as_ref().is_some_and(|ls| ls.contains(&level)),
        }
    }

    /// Dense-band record size at a level, or `None` if the level has no
    /// dense record.
    fn dense_rec(&self, level: u32) -> Option<u64> {
        match &self.policy {
            Some(p) if p.is_dense(level) => {
                Some(dense_record_bytes(self.m, self.lam, p.dense_skip) as u64)
            }
            Some(_) => None,
            None => self
                .dense_levels
                .as_ref()
                .filter(|ls| ls.contains(&level))
                .and_then(|_| self.dense_rec_bytes),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Formula is exact given the record counts; Δ must be 0.
    Exact,
    /// Statistical (bloom fill, EF coding); Δ is real model error.
    Model,
    /// The table states a bound; check `actual <= model`.
    Cap,
    /// No formula yet — measured and carried per entry.
    Measured,
}

struct Row {
    comp: Comp,
    kind: Kind,
    on_disk: u64,
    model_shape: Option<u64>,
    model_cap: Option<u64>,
}

/// Model every component at `cfg`. `on_disk` supplies the measured bytes
/// (zero in projection mode) and `inferred` the skips recovered from
/// record sizes.
fn model(cfg: &Config, disk: &BTreeMap<Comp, u64>, inferred: &BTreeMap<u32, u32>) -> Vec<Row> {
    let n_leaves = cfg.n_leaves;
    let n_entries = cfg.n_entries;
    let (m, k, lam) = (cfg.m, cfg.k, cfg.lam);

    // Per-level sums, once for the real shape and once for the cap.
    let mut sums: [BTreeMap<Comp, u64>; 2] = [BTreeMap::new(), BTreeMap::new()];
    for (slot, cap) in [(0usize, false), (1usize, true)] {
        let s = &mut sums[slot];
        for (level, count) in cfg.levels(cap) {
            *s.entry(Comp::NodeMeta).or_default() += count * NODE_META_RECORD_LEN as u64;
            *s.entry(Comp::Parents).or_default() += count * U40_LEN;
            let keys = cfg.keys_at_level(level);
            if cfg.has_anchor(level) {
                let (blob, skp) = ef_bytes(keys, m, k);
                *s.entry(Comp::EfDat).or_default() += count * blob;
                *s.entry(Comp::EfSkp).or_default() += count * skp;
                *s.entry(Comp::EfIdx).or_default() += count * BLOB_IDX_LEN;
                *s.entry(Comp::EfSkpIdx).or_default() += count * BLOB_IDX_LEN;
            }
            if let Some(skip) = cfg.cc_skip(level, inferred) {
                *s.entry(Comp::Cc).or_default() += count * cc_record_bytes(m, lam, skip) as u64;
            }
            if let Some(rec) = cfg.dense_rec(level) {
                *s.entry(Comp::Dense).or_default() += count * rec;
            }
            if level == cfg.min_meta_level && cfg.min_meta_level > 0 {
                *s.entry(Comp::RunsIdx).or_default() += count * BLOB_IDX_LEN;
            }
        }
    }

    let per_leaf =
        |b: u64| -> (Option<u64>, Option<u64>) { (Some(b * n_leaves), Some(b * n_leaves)) };
    let per_entry =
        |b: u64| -> (Option<u64>, Option<u64>) { (Some(b * n_entries), Some(b * n_entries)) };
    let mut rows = Vec::new();
    let mut push = |comp: Comp, kind: Kind, (shape, cap): (Option<u64>, Option<u64>)| {
        rows.push(Row {
            comp,
            kind,
            on_disk: disk.get(&comp).copied().unwrap_or(0),
            model_shape: shape,
            model_cap: cap,
        });
    };

    push(Comp::EntryLog, Kind::Exact, per_entry(ENTRY_RECORD_LEN as u64));
    push(Comp::EntryId, Kind::Exact, per_entry(ID_RECORD_LEN as u64));
    push(Comp::LeafLog, Kind::Exact, per_leaf(LEAF_RECORD_LEN as u64));
    if cfg.trie_top_depth > 0 {
        push(
            Comp::TrieTop,
            Kind::Exact,
            per_leaf(TrieTop::record_len(cfg.trie_top_depth) as u64),
        );
    }
    if cfg.min_meta_level > 0 {
        push(Comp::LeafAnc, Kind::Exact, per_leaf(U40_LEN));
    }
    let sum = |c: Comp| (sums[0].get(&c).copied(), sums[1].get(&c).copied());
    push(Comp::NodeMeta, Kind::Exact, sum(Comp::NodeMeta));
    push(Comp::Parents, Kind::Exact, sum(Comp::Parents));
    push(Comp::EfDat, Kind::Model, sum(Comp::EfDat));
    push(Comp::EfIdx, Kind::Exact, sum(Comp::EfIdx));
    push(Comp::EfSkp, Kind::Model, sum(Comp::EfSkp));
    push(Comp::EfSkpIdx, Kind::Exact, sum(Comp::EfSkpIdx));
    push(Comp::Cc, Kind::Exact, sum(Comp::Cc));
    push(Comp::Dense, Kind::Exact, sum(Comp::Dense));
    push(Comp::RunsIdx, Kind::Exact, sum(Comp::RunsIdx));
    push(Comp::EpochsIdx, Kind::Exact, {
        let b = cfg.n_epochs * EPOCH_RECORD_LEN as u64;
        (Some(b), Some(b))
    });
    // One run record per distinct label is the bound, and a label is an
    // entry.
    push(Comp::Index, Kind::Cap, per_entry(RUN_RECORD_LEN as u64));
    push(Comp::RunsDat, Kind::Measured, (None, None));
    push(Comp::Bundles, Kind::Measured, (None, None));
    push(Comp::Manifests, Kind::Measured, (None, None));
    if disk.contains_key(&Comp::Other) {
        push(Comp::Other, Kind::Measured, (None, None));
    }
    rows.retain(|r| r.on_disk > 0 || r.model_shape.is_some_and(|b| b > 0));
    rows
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

fn human(b: u64) -> String {
    let x = b as f64;
    for (unit, scale) in [("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)] {
        if x >= scale {
            return format!("{:.1} {}", x / scale, unit);
        }
    }
    format!("{b} B")
}

fn pct(actual: u64, model: u64) -> f64 {
    if model == 0 {
        return if actual == 0 { 0.0 } else { f64::INFINITY };
    }
    (actual as f64 - model as f64) / model as f64 * 100.0
}

fn main() -> std::io::Result<()> {
    let cli = Cli::parse();

    let mut disk = BTreeMap::new();
    let mut on = OnDisk::default();
    let mut cfg_from_store = None;
    let mut manifest_name = String::new();

    if let Some(dir) = &cli.dir {
        if !dir.is_dir() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("{} is not a directory", dir.display()),
            ));
        }
        walk(dir, Path::new(""), &mut on)?;
        disk = std::mem::take(&mut on.by_comp);
        let man = Manifest::load_latest(dir)?.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("no valid MANIFEST in {}", dir.display()),
            )
        })?;
        manifest_name = format!("epoch {}", man.epoch);
        cfg_from_store = Some(man);
    }

    let man = cfg_from_store.as_ref();
    let policy = match &cli.tiers {
        Some(spec) => TierPolicy::parse_spec(spec)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?,
        None => None,
    };

    // With a store, the manifest is authoritative: a flag that disagrees
    // with it would silently model something the store is not. Project a
    // different configuration (e.g. the 2^31 design point) by running
    // without `--dir`, which is also the honest split — the audit
    // validates the formulas, the projection applies them elsewhere.
    let need = |name: &str, v: Option<u32>, from_man: Option<u32>| -> std::io::Result<u32> {
        match (v, from_man) {
            (Some(a), Some(b)) if a != b => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "--{name} {a} contradicts the store's manifest ({b}). Drop the flag to \
                     audit this store, or drop --dir to model a different configuration."
                ),
            )),
            (_, Some(b)) => Ok(b),
            (Some(a), None) => Ok(a),
            (None, None) => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("--{name} is required without --dir"),
            )),
        }
    };

    // Resolved like the `need` fields above, but u64: the flag and the
    // manifest must agree, and without a store the flag is required.
    let bucket_leaves_resolved = match (cli.bucket_leaves, man.map(|x| x.bucket_leaves)) {
        (Some(a), Some(b)) if a != b => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "--bucket-leaves {a} contradicts the store's manifest ({b}). Drop the flag \
                     to audit this store, or drop --dir to model a different configuration."
                ),
            ))
        }
        (_, Some(b)) => b,
        (Some(a), None) => a,
        (None, None) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "--bucket-leaves is required without --dir: it decides which levels can hold \
                 a filter artifact at all",
            ))
        }
    };
    if !bucket_leaves_resolved.is_power_of_two() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("--bucket-leaves {bucket_leaves_resolved} is not a power of two"),
        ));
    }
    let cfg = Config {
        n_leaves: man.map(|m| m.n_leaves).unwrap_or(0),
        n_entries: man.map(|m| m.n_entries).unwrap_or(0),
        cap: need(
            "max-entries-per-leaf",
            cli.max_entries_per_leaf,
            man.map(|x| x.max_entries_per_leaf),
        )?,
        trie_top_depth: match (cli.trie_top_depth, man.map(|x| x.trie_top_depth)) {
            (None, None) => 0,
            (v, from_man) => need("trie-top-depth", v, from_man)?,
        },
        m: need("m", cli.m, man.map(|x| x.m))?,
        k: need("k", cli.k, man.map(|x| x.k))?,
        lam: need("lam", cli.lam, man.map(|x| x.lam))?,
        min_meta_level: need("min-meta-level", cli.min_meta_level, man.map(|x| x.min_meta_level))?,
        bucket_leaves: bucket_leaves_resolved,
        // Bound to this store's bucket height, so no level above it is
        // modeled as holding an artifact — the same clamp the store applies
        // at open.
        policy: policy.clone().map(|p| p.clamped_to_bucket(bucket_leaves_resolved)),
        counts: man.map(|x| x.level_counts.clone()),
        n_epochs: man.map(|x| x.epochs_idx_bytes / EPOCH_RECORD_LEN as u64).unwrap_or(0),
        ef_levels: man.map(|x| x.filter_counts.ef.keys().copied().collect()),
        cc_levels: man.map(|x| x.filter_counts.cc.keys().copied().collect()),
        dense_levels: man.map(|x| x.filter_counts.dense.keys().copied().collect()),
        dense_rec_bytes: man.and_then(|x| {
            x.filter_counts
                .dense
                .iter()
                .find(|(_, &n)| n > 0)
                .and_then(|(&l, &n)| on.by_level.get(&(Comp::Dense, l)).map(|&b| b / n))
        }),
    };

    // Recover chunk-cache skips from record sizes. Used as the model
    // input when no --tiers was given, and as a cross-check when it was.
    let mut inferred = BTreeMap::new();
    if let Some(counts) = &cfg.counts {
        for (&(comp, level), &bytes) in &on.by_level {
            if comp != Comp::Cc {
                continue;
            }
            let Some(&n) = counts.get(&level) else { continue };
            if n > 0 {
                if let Some(skip) = infer_skip(bytes / n, cfg.m, cfg.lam) {
                    inferred.insert(level, skip);
                }
            }
        }
    }

    if cli.dir.is_some() {
        report_audit(&cli, &cfg, &disk, &inferred, &on, &manifest_name, cfg_from_store.as_ref())?;
    }

    if let Some(log2n) = cli.project {
        // A projection has no store to read the artifact levels off, so
        // without a spec it would silently model a store with no filters
        // at all — a total that looks fine and means nothing.
        if cfg.policy.is_none() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "--project needs --tiers: there is no store to read the filter levels from",
            ));
        }
        let measured: Vec<(Comp, f64)> = if cfg.n_entries > 0 {
            [Comp::RunsDat, Comp::Bundles, Comp::Manifests]
                .iter()
                .map(|&c| (c, disk.get(&c).copied().unwrap_or(0) as f64 / cfg.n_entries as f64))
                .collect()
        } else {
            Vec::new()
        };
        report_projection(&cfg, log2n, cli.entries_per_leaf, &measured, &inferred);
    }

    Ok(())
}

fn report_audit(
    cli: &Cli,
    cfg: &Config,
    disk: &BTreeMap<Comp, u64>,
    inferred: &BTreeMap<u32, u32>,
    on: &OnDisk,
    manifest_name: &str,
    manifest: Option<&Manifest>,
) -> std::io::Result<()> {
    let dir = cli.dir.as_ref().unwrap();
    let n = cfg.n_entries;
    println!("=== CAPACITY AUDIT — {} ===============================", dir.display());
    println!(
        "manifest {}  n = {} entries in {} leaves ({:.1} entries/leaf, cap {})\n\
         m={} k={} lam={} min_meta_level={} trie_top_depth={}  epochs={}",
        manifest_name,
        cfg.n_entries,
        cfg.n_leaves,
        cfg.entries_per_leaf(),
        cfg.cap,
        cfg.m,
        cfg.k,
        cfg.lam,
        cfg.min_meta_level,
        cfg.trie_top_depth,
        cfg.n_epochs
    );
    match &cli.tiers {
        Some(t) => println!("tiers {t} (from --tiers)"),
        None => println!(
            "tiers NOT GIVEN — chunk-cache skips inferred from record sizes: {inferred:?}\n\
             (counts are still checked; the record-size formula is not)"
        ),
    }
    if let Some(p) = &cfg.policy {
        let mism: Vec<String> = inferred
            .iter()
            .filter(|(l, s)| p.cc_skip(**l) != Some(**s))
            .map(|(l, s)| format!("L{l}: on disk {s}, spec {:?}", p.cc_skip(*l)))
            .collect();
        if !mism.is_empty() {
            println!("!! cc skip mismatch between --tiers and the store: {}", mism.join("; "));
        }
    }
    println!();

    let rows = model(cfg, disk, inferred);
    println!(
        "{:<22} {:<9} {:>11} {:>9} {:>13} {:>8}  {}",
        "component", "kind", "on disk", "B/entry", "model@shape", "delta", "verdict"
    );
    let mut sub_disk = 0u64;
    let mut sub_model = 0u64;
    let mut unmodeled = 0u64;
    let mut cap_fail = Vec::new();
    let mut exact_fail = Vec::new();

    for r in &rows {
        let per_entry = if n > 0 { r.on_disk as f64 / n as f64 } else { 0.0 };
        let (kind, model_s, delta, verdict) = match r.kind {
            Kind::Measured => {
                unmodeled += r.on_disk;
                ("measured", "—".to_string(), "—".to_string(), "—".to_string())
            }
            Kind::Cap => {
                let cap = r.model_shape.unwrap_or(0);
                let ok = r.on_disk <= cap;
                if !ok {
                    cap_fail.push(r.comp);
                }
                let (delta, verdict) = if r.on_disk == 0 {
                    // A ram-index store has no `index/` at all; reporting
                    // that as "-100%, under cap" invites reading a missing
                    // component as a passing one.
                    ("—".to_string(), "absent".to_string())
                } else if ok {
                    (format!("{:+.1}%", pct(r.on_disk, cap)), "under cap".to_string())
                } else {
                    (format!("{:+.1}%", pct(r.on_disk, cap)), "OVER CAP".to_string())
                };
                ("cap", format!("<= {}", human(cap)), delta, verdict)
            }
            Kind::Exact | Kind::Model => {
                let ms = r.model_shape.unwrap_or(0);
                sub_disk += r.on_disk;
                sub_model += ms;
                let d = pct(r.on_disk, ms);
                // An exact row must be byte-exact, not merely close: a
                // short tail past the manifest is a handful of bytes
                // against megabytes and would round to +0.0%, which is
                // the one condition this row exists to catch.
                let ok = if r.kind == Kind::Exact {
                    r.on_disk == ms
                } else {
                    d.abs() <= cli.tolerance
                };
                if !ok && r.kind == Kind::Exact {
                    exact_fail.push(r.comp);
                }
                // Report an exact row's miss in bytes; a 12-byte tail on a
                // 4 MB file is "+0.0%", which reads as agreement.
                let delta = if r.kind == Kind::Exact && !ok {
                    format!("{:+} B", r.on_disk as i128 - ms as i128)
                } else {
                    format!("{d:+.1}%")
                };
                (
                    if r.kind == Kind::Exact { "exact" } else { "model" },
                    human(ms),
                    delta,
                    if ok { "ok".into() } else { "OFF".to_string() },
                )
            }
        };
        println!(
            "{:<22} {:<9} {:>11} {:>9.2} {:>13} {:>8}  {}",
            r.comp.label(),
            kind,
            human(r.on_disk),
            per_entry,
            model_s,
            delta,
            verdict
        );
    }

    let total: u64 = rows.iter().map(|r| r.on_disk).sum();
    let d = pct(sub_disk, sub_model);
    println!();
    println!(
        "modeled subtotal       {:>31} vs model {:>11}  {:+.1}%   {}",
        human(sub_disk),
        human(sub_model),
        d,
        if d.abs() <= cli.tolerance { "PASS" } else { "FAIL" }
    );
    println!(
        "unmodeled (measured)   {:>31}  {:.1}% of total — carried to the projection per entry",
        human(unmodeled),
        if total > 0 { unmodeled as f64 / total as f64 * 100.0 } else { 0.0 }
    );
    println!(
        "TOTAL on disk          {:>31}  {:.1} B/entry ({:.1} B/leaf)",
        human(total),
        if n > 0 { total as f64 / n as f64 } else { 0.0 },
        if cfg.n_leaves > 0 { total as f64 / cfg.n_leaves as f64 } else { 0.0 }
    );
    println!(
        "    acceptance: modeled subtotal within +/-{:.0}% of the formulas at this\n\
         \x20   config, every `exact` row at delta 0.0%, and no cap exceeded.",
        cli.tolerance
    );
    if !exact_fail.is_empty() {
        println!(
            "!! exact rows off — a record-size formula has drifted from the writer,\n\
             \x20  or files hold an uncommitted tail past the manifest: {:?}",
            exact_fail.iter().map(|c| c.label()).collect::<Vec<_>>()
        );
    }
    if !cap_fail.is_empty() {
        println!("!! CAP EXCEEDED: {:?}", cap_fail.iter().map(|c| c.label()).collect::<Vec<_>>());
    }
    if !on.unknown.is_empty() {
        println!(
            "!! {} unclassified file(s) — the model has a blind spot here:",
            on.unknown.len()
        );
        for (p, b) in on.unknown.iter().take(10) {
            println!("     {p}  {}", human(*b));
        }
    }

    // --- committed vs on disk -------------------------------------------
    // For these components the manifest records a byte length that does
    // not go through any record-size formula, so the comparison separates
    // the two ways an `exact` row can miss: bytes past the commit point
    // (recovery would truncate them) versus a formula that has drifted
    // from the writer. Everything else is checked against its formula
    // alone, because the manifest stores only a record count there and
    // count x record_size would be the same arithmetic under test.
    if let Some(man) = manifest {
        let ef_committed: u64 = man.filter_counts.ef.values().map(|&(_, b)| b).sum();
        let pairs = [
            (Comp::EntryLog, man.entry_log_bytes),
            (Comp::EntryId, man.entry_id_bytes),
            (Comp::LeafLog, man.leaf_log_bytes),
            (Comp::TrieTop, man.trie_top_bytes),
            (Comp::EpochsIdx, man.epochs_idx_bytes),
            (Comp::Bundles, man.bundles_bytes),
            (Comp::EfDat, ef_committed),
        ];
        let drift: Vec<(Comp, u64, u64)> = pairs
            .iter()
            .map(|&(c, committed)| (c, disk.get(&c).copied().unwrap_or(0), committed))
            .filter(|&(_, actual, committed)| actual != committed)
            .collect();
        println!();
        println!("=== COMMITTED vs ON DISK ============================================");
        if drift.is_empty() {
            println!(
                "every independently-recorded length matches the file on disk ({} checked)\
                 \n— no uncommitted tail, so any `exact` row above that missed is a formula.",
                pairs.len()
            );
        } else {
            for (c, actual, committed) in &drift {
                println!(
                    "{:<22} on disk {:>12}  manifest {:>12}  {:+} B  <- tail past the commit point",
                    c.label(),
                    human(*actual),
                    human(*committed),
                    *actual as i128 - *committed as i128
                );
            }
            println!(
                "these bytes are uncommitted: recovery truncates them on the next open,\n\
                 so they are NOT evidence of a wrong capacity formula."
            );
        }
    }

    // --- node counts: shape vs cap -------------------------------------
    if let Some(counts) = &cfg.counts {
        println!();
        println!("=== NODE COUNTS (what model@cap assumes vs what the forest built) ===");
        println!(
            "levels count LEAVES, so the tree is {} deep at {} leaves — not {} at {} entries",
            cfg.top_level(),
            cfg.n_leaves,
            (64 - cfg.n_entries.leading_zeros()).saturating_sub(1),
            cfg.n_entries
        );
        println!("{:>6} {:>14} {:>14} {:>8}", "level", "records", "cap n>>L", "fill");
        let (mut tot, mut cap_tot) = (0u64, 0u64);
        for (&level, &c) in counts.iter() {
            let cap = (cfg.n_leaves >> level).max(1);
            tot += c;
            cap_tot += cap;
            println!("{level:>6} {c:>14} {cap:>14} {:>7.1}%", c as f64 / cap as f64 * 100.0);
        }
        println!(
            "{:>6} {tot:>14} {cap_tot:>14} {:>7.1}%   <- every node-derived row scales with this",
            "all",
            tot as f64 / cap_tot as f64 * 100.0
        );
    }

    // --- label index detail --------------------------------------------
    let idx_bytes = disk.get(&Comp::Index).copied().unwrap_or(0);
    if idx_bytes > 0 {
        let dats: Vec<&(String, u64)> =
            on.index_files.iter().filter(|(n, _)| n.ends_with(".dat")).collect();
        let entries: u64 = dats.iter().map(|(_, b)| b / RUN_RECORD_LEN as u64).sum();
        println!();
        println!("=== LABEL INDEX =====================================================");
        println!(
            "run files on disk: {}   records across them: {}   ({} live labels max)",
            dats.len(),
            entries,
            n
        );
        println!(
            "bytes {}  =  {:.2} B/entry   (cap {} B/entry = one {}-byte run record per label)",
            human(idx_bytes),
            if n > 0 { idx_bytes as f64 / n as f64 } else { 0.0 },
            RUN_RECORD_LEN,
            RUN_RECORD_LEN,
        );
        println!(
            "write amplification vs one record per label: {:.2}x   (4-ary tiered compaction\n\
             \x20 keeps superseded copies until a merge drops them; stale runs may also\n\
             \x20 linger on disk after a merge until cleanup)",
            if n > 0 { entries as f64 / n as f64 } else { 0.0 }
        );
    }

    if let Some(path) = &cli.csv {
        let mut out =
            String::from("component,files,kind,on_disk_bytes,model_shape_bytes,model_cap_bytes\n");
        for r in &rows {
            out.push_str(&format!(
                "{},{},{},{},{},{}\n",
                r.comp.label(),
                r.comp.files(),
                match r.kind {
                    Kind::Exact => "exact",
                    Kind::Model => "model",
                    Kind::Cap => "cap",
                    Kind::Measured => "measured",
                },
                r.on_disk,
                r.model_shape.map(|v| v.to_string()).unwrap_or_default(),
                r.model_cap.map(|v| v.to_string()).unwrap_or_default(),
            ));
        }
        std::fs::write(path, out)?;
    }
    Ok(())
}

fn report_projection(
    cfg: &Config,
    log2n: u32,
    entries_per_leaf: Option<f64>,
    measured: &[(Comp, f64)],
    inferred: &BTreeMap<u32, u32>,
) {
    let n = 1u64 << log2n;
    // The projection names ENTRIES; the leaf count follows from the cap,
    // which is what makes the tree shorter rather than the filters denser.
    // At cap 0 a leaf is a whole epoch batch, whose size is a deployment
    // choice, so the caller supplies the rate (or the audited store's).
    let per_leaf = entries_per_leaf.unwrap_or_else(|| {
        if cfg.cap > 0 {
            cfg.cap as f64
        } else {
            cfg.entries_per_leaf()
        }
    });
    let n_leaves = if cfg.cap > 0 {
        leaves_for_ops(n, cfg.cap)
    } else {
        (n as f64 / per_leaf.max(1.0)).ceil() as u64
    };
    let proj = Config {
        n_leaves,
        n_entries: n,
        cap: cfg.cap,
        trie_top_depth: cfg.trie_top_depth,
        m: cfg.m,
        k: cfg.k,
        lam: cfg.lam,
        min_meta_level: cfg.min_meta_level,
        bucket_leaves: cfg.bucket_leaves,
        policy: cfg.policy.clone(),
        counts: None,
        // Epoch count scales with the entry count at a fixed epoch size.
        n_epochs: if cfg.n_entries > 0 { cfg.n_epochs * n / cfg.n_entries } else { 0 },
        // A projection has no store to read levels off, so it needs the
        // tier spec; `report_projection`'s caller checks for it.
        ef_levels: None,
        cc_levels: None,
        dense_levels: None,
        dense_rec_bytes: None,
    };
    let rows = model(&proj, &BTreeMap::new(), inferred);
    println!();
    println!("=== PROJECTION to 2^{log2n} ENTRIES ====================================");
    println!(
        "same formulas, m={} k={} lam={} min_meta_level={} cap={}: {} entries at\n\
         {:.1} per leaf is {} leaves, a {}-level tree. Node counts at the cap\n\
         n_leaves>>L (a bound: a forest with partly-filled levels lands under it).",
        proj.m,
        proj.k,
        proj.lam,
        proj.min_meta_level,
        proj.cap,
        n,
        proj.entries_per_leaf(),
        n_leaves,
        proj.top_level(),
    );
    println!("{:<22} {:>13} {:>10}", "component", "model@cap", "B/entry");
    let mut total = 0u64;
    for r in &rows {
        let Some(b) = r.model_cap else { continue };
        total += b;
        println!("{:<22} {:>13} {:>10.2}", r.comp.label(), human(b), b as f64 / n as f64);
    }
    let mut carried = 0u64;
    for &(comp, per_entry) in measured {
        let b = (per_entry * n as f64) as u64;
        carried += b;
        println!("{:<22} {:>13} {:>10.2}  (measured rate)", comp.label(), human(b), per_entry);
    }
    println!("{:<22} {:>13} {:>10.2}", "modeled", human(total), total as f64 / n as f64);
    {
        // Not a disk row: the running filter lives in RAM and only its root
        // is persisted. Reported here because at this m it is the largest
        // single resident object the serving process holds.
        let skip = merkle_bloom::fmn::RUNNING_DEEP_SKIP;
        let (bits, cache) = running_filter_ram(proj.m, proj.lam, skip);
        println!(
            "\n    Server RAM, not disk: the running filter over the open bucket is\n\
             \x20   {} of bits (2^{}/8), resident whenever the store is open, plus 32 B\n\
             \x20   of root in every manifest, and its deep cache at skip {} adds\n\
             \x20   {}.",
            human(bits),
            proj.m,
            skip,
            human(cache),
        );
    }
    if carried > 0 {
        total += carried;
        println!("{:<22} {:>13} {:>10.2}", "TOTAL incl. carried", human(total), total as f64 / n as f64);
        println!(
            "\n    The carried rows are extrapolated from the audited store and do NOT\n\
             \x20   transfer cleanly:\n\
             \x20   * epoch bundles grow without bound at benchmark scale (nothing prunes\n\
             \x20     them). The reference table instead budgets a fixed 8 GB from 90-day\n\
             \x20     retention, so this row is an over-estimate, not a projection.\n\
             \x20   * leaf-run lists depend on the epoch/merge pattern, which the table\n\
             \x20     leaves to a trace-workload measurement. This is one data point at\n\
             \x20     one workload, not the distribution."
        );
    } else {
        println!(
            "\n    Not modeled here: leaf-run lists and epoch bundles (run with --dir to\n\
             \x20   carry a measured rate, and read the caveats it prints), and the epoch\n\
             \x20   index, which is 48 B per epoch — under 15 MB at any plausible epoch\n\
             \x20   count, so its absence does not move the total."
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_covers_every_store_file() {
        let cases = [
            ("entry.log", Comp::EntryLog),
            ("entry.id", Comp::EntryId),
            // A file the store does not write is flagged rather than
            // folded into a row.
            ("stray.dat", Comp::Other),
            ("leaf.log", Comp::LeafLog),
            ("leaf.trie", Comp::TrieTop),
            ("leaf.anc", Comp::LeafAnc),
            ("epochs.idx", Comp::EpochsIdx),
            ("bundles.log", Comp::Bundles),
            ("MANIFEST-00000000000000000131", Comp::Manifests),
            ("nodes/L6.meta", Comp::NodeMeta),
            ("parents/L6.dat", Comp::Parents),
            ("filters/ef/L6.dat", Comp::EfDat),
            ("filters/ef/L6.idx", Comp::EfIdx),
            ("filters/ef/L6.skp", Comp::EfSkp),
            ("filters/ef/L6.skpidx", Comp::EfSkpIdx),
            ("filters/cc/L10.dat", Comp::Cc),
            ("filters/dense/L14.dat", Comp::Dense),
            ("runs/L6.dat", Comp::RunsDat),
            ("runs/L6.idx", Comp::RunsIdx),
            ("index/CURRENT", Comp::Index),
            ("index/r000001.dat", Comp::Index),
            ("something-new", Comp::Other),
        ];
        for (path, want) in cases {
            assert_eq!(classify(Path::new(path)), want, "{path}");
        }
    }

    /// `.skpidx` must not be swallowed by the `.idx` arm — the suffix
    /// tests are order-sensitive and a swap would silently merge two rows.
    #[test]
    fn skpidx_beats_idx() {
        assert_eq!(classify(Path::new("filters/ef/L9.skpidx")), Comp::EfSkpIdx);
        assert_ne!(classify(Path::new("filters/ef/L9.skpidx")), Comp::EfIdx);
    }

    #[test]
    fn infer_skip_inverts_cc_record_bytes() {
        for m in [19u32, 21, 27] {
            for skip in [5u32, 8, 10] {
                let rec = cc_record_bytes(m, 256, skip) as u64;
                assert_eq!(infer_skip(rec, m, 256), Some(skip), "m={m} skip={skip}");
            }
        }
    }

    /// The skip saturates at `l` (`eff = skip.min(l)`), so a skip past the
    /// chunk-tree depth inverts to `l`, not to itself.
    #[test]
    fn infer_skip_clamps_at_tree_depth() {
        let (m, lam) = (19u32, 256u32);
        let l = ((1u64 << m) / lam as u64).trailing_zeros();
        let rec = cc_record_bytes(m, lam, 99) as u64;
        assert_eq!(infer_skip(rec, m, lam), Some(l));
    }

    #[test]
    fn ef_blob_model_tracks_the_encoder() {
        // A real encode of a uniform sample, against the model at the same
        // cardinality: the model may not be exact, but it must not be off
        // by more than a few percent or the anchors row is meaningless.
        for (m, t) in [(19u32, 5_000usize), (19, 60_000), (21, 200_000)] {
            let universe = merkle_bloom::ef::ef_universe(m);
            let step = universe as usize / t;
            let indices: Vec<u32> = (0..t).map(|i| (i * step) as u32).collect();
            let real = merkle_bloom::ef::elias_fano_encode(&indices, universe).len() as f64;
            let modeled = ef_blob_bytes(t as f64, m) as f64;
            let err = (modeled - real).abs() / real;
            assert!(err < 0.05, "m={m} t={t}: model {modeled} vs real {real} ({err:.3})");
        }
    }

    #[test]
    fn saturation_makes_anchors_free() {
        // A node covering far more keys than the filter has bits stores an
        // empty anchor blob, so it must model as zero bytes.
        assert_eq!(ef_bytes((1u64 << 26) as f64, 19, 2), (0, 0));
        assert!(ef_bytes((1u64 << 6) as f64, 19, 2).0 > 0);
    }

    /// The configuration the REFERENCE CAPACITY TABLE was computed at, held
    /// fixed here rather than read from [`TierPolicy::design_point`].
    ///
    /// The table is what validates the formulas, so it has to be pinned to
    /// its own parameters: m = 27, `min_meta_level` 10, and the flat-filter
    /// tier spec that reached level 24. The operating point has since moved
    /// (see `current_design_point_fits_under_its_bucket`), and following it
    /// here would silently re-pin the cross-check to whatever the tiers are
    /// today — which is the opposite of what a pinned table is for.
    fn reference_table_cap(n_entries: u64, cap: u32) -> Config {
        // The reference table's spec. No node above bucket height carries a
        // filter, so this spec reaches levels that cannot hold one; a bucket
        // large enough to admit the whole spec is what reproduces the
        // table's numbers.
        let historical = TierPolicy::parse_spec("graded:10,13,16,19,22/13:10,17:8,20:5/24:5")
            .expect("parse")
            .expect("some");
        Config {
            n_leaves: leaves_for_ops(n_entries, cap),
            n_entries,
            cap,
            trie_top_depth: 0,
            m: 27,
            k: 2,
            lam: 256,
            min_meta_level: 10,
            bucket_leaves: 1 << 31,
            policy: Some(historical.clamped_to_bucket(1 << 31)),
            counts: None,
            n_epochs: 0,
            ef_levels: None,
            cc_levels: None,
            dense_levels: None,
            dense_rec_bytes: None,
        }
    }

    /// The reference table is stated at one entry per leaf.
    fn reference_table(n_entries: u64) -> Config {
        reference_table_cap(n_entries, 1)
    }

    /// The CURRENT operating point: m = 30, 2048-leaf buckets, 65536-entry
    /// leaves, metas from level 0, persisted trie tops, and the tiers of
    /// [`TierPolicy::design_point`].
    fn current_design_point(n_entries: u64) -> Config {
        let bucket_leaves = 2048;
        Config {
            n_leaves: leaves_for_ops(n_entries, 65536),
            n_entries,
            cap: 65536,
            trie_top_depth: 10,
            m: 30,
            k: 2,
            lam: 256,
            min_meta_level: 0,
            bucket_leaves,
            policy: Some(TierPolicy::design_point().clamped_to_bucket(bucket_leaves)),
            counts: None,
            n_epochs: 0,
            ef_levels: None,
            cc_levels: None,
            dense_levels: None,
            dense_rec_bytes: None,
        }
    }

    /// At the current operating point nothing is modeled above bucket
    /// height, and the filter artifacts land where the design says.
    ///
    /// This is the row the previous shape got wrong: its tiers ran to level
    /// 24 while no node above bucket height carries a filter at all, so
    /// everything it modeled from level 12 up described storage that cannot
    /// exist. Pinned as a subtotal rather than per row, because the split
    /// between anchors and the dense band is a tuning choice — what must not
    /// drift is the total and the ceiling.
    #[test]
    fn current_design_point_fits_under_its_bucket() {
        let n = 1u64 << 31;
        let cfg = current_design_point(n);
        assert_eq!(cfg.bucket_leaves.trailing_zeros(), 11, "bucket height");
        // 2^31 entries at 65536 per leaf is 32768 leaves — a 15-level tree,
        // so levels 12..=15 exist and must hold no filter artifact.
        assert_eq!(cfg.top_level(), 15);
        let p = cfg.policy.as_ref().expect("tiers");
        for level in 12..=cfg.top_level() {
            assert!(
                !p.has_anchor(level) && !p.has_cc(level) && !p.is_dense(level),
                "level {level} is above bucket height 11 and must store nothing"
            );
        }
        // And the levels at or below it do hold what the spec says.
        assert!(p.has_anchor(0) && p.has_anchor(8) && p.has_anchor(10));
        assert!(p.is_dense(10) && p.is_dense(11));

        let rows = model(&cfg, &BTreeMap::new(), &BTreeMap::new());
        let of = |c: Comp| -> u64 {
            rows.iter().find(|r| r.comp == c).and_then(|r| r.model_cap).unwrap_or(0)
        };
        let filters = of(Comp::EfDat)
            + of(Comp::EfIdx)
            + of(Comp::EfSkp)
            + of(Comp::EfSkpIdx)
            + of(Comp::Cc)
            + of(Comp::Dense);
        let gb = filters as f64 / 1e9;
        // The estimate is ~30 GB of filter artifacts. Banded widely: the
        // point of the pin is that the number is tens of GB and not
        // hundreds, which is what a policy reaching above bucket height
        // would describe.
        assert!(
            (10.0..60.0).contains(&gb),
            "filter artifacts model to {gb:.1} GB, outside the design's tens-of-GB band"
        );
        // The running filter is RAM, not disk: 2^30/8 bytes.
        let (bits, _) = running_filter_ram(cfg.m, cfg.lam, 5);
        assert_eq!(bits, 128 << 20, "the running filter is 128 MiB of bits at m = 30");
    }

    /// The projection is only worth anything if it reproduces the reference
    /// table's own @2^31 column, so pin it there. A row that drifts means either
    /// a record format moved or the table is stale — and either way the
    /// "226 GB fits in 255 GB" conclusion needs redoing, which is exactly
    /// the decision this tool exists to protect.
    #[test]
    fn design_point_reproduces_the_reference_table() {
        let n = 1u64 << 31;
        let cfg = reference_table(n);
        let rows = model(&cfg, &BTreeMap::new(), &BTreeMap::new());
        let by = |c: Comp| -> f64 {
            rows.iter().find(|r| r.comp == c).and_then(|r| r.model_cap).unwrap_or(0) as f64
                / n as f64
        };
        // Table: 48 B/leaf, 103 GB — the entry records, which at cap 1 is
        // one per leaf.
        assert_eq!(by(Comp::EntryLog), 48.0);
        // Bucketed labels: the identity each entry was written under,
        // 16 B/entry (34 GB at 2^31) — a row the reference table lacks.
        assert_eq!(by(Comp::EntryId), 16.0);
        // Table: "~15 B/leaf, 32 GB" — modeled here from the bloom fill
        // and the EF wire format, so agreement is a real cross-check.
        assert!((by(Comp::EfDat) - 15.0).abs() < 1.5, "EF anchors {} B/leaf", by(Comp::EfDat));
        // Table: "~10.8 B/leaf, 23.2 GB".
        assert!((by(Comp::Cc) - 10.8).abs() < 1.0, "chunk caches {} B/leaf", by(Comp::Cc));
        // Table: 17 MiB x 2n/2^24 = 4.3 GB. Levels 24..=31 give 255 nodes.
        let dense = by(Comp::Dense) * n as f64;
        assert!((dense - 255.0 * 17.0 * (1 << 20) as f64).abs() < 1e7, "dense {dense}");
        // The index is one 21 B run record per entry.
        assert_eq!(by(Comp::Index), 21.0);
        // A node meta is 106 B: hash, filter root, children and the `inner`
        // hash an absence-script cover emits.
        assert_eq!(NODE_META_RECORD_LEN, 106);
        // The leaf record, one per leaf (one per entry at cap 1): 73 B.
        assert_eq!(by(Comp::LeafLog), 73.0);
    }

    /// Raising the cap moves cost off the per-leaf rows and leaves the
    /// per-entry rows alone, because it shortens the tree rather than
    /// changing how many keys a level covers.
    ///
    /// This is the arithmetic the 2^31 operating point has to be
    /// re-derived from, so it is pinned rather than argued: at cap 65536
    /// the forest is 15 levels, not 31, and every node-shaped row shrinks
    /// with the leaf count while `entry.log` does not move at all.
    #[test]
    fn a_bigger_cap_shrinks_the_leaf_rows_and_not_the_entry_rows() {
        let n = 1u64 << 31;
        let per_entry = |cfg: &Config, c: Comp| -> f64 {
            let rows = model(cfg, &BTreeMap::new(), &BTreeMap::new());
            rows.iter().find(|r| r.comp == c).and_then(|r| r.model_cap).unwrap_or(0) as f64
                / n as f64
        };
        let one = reference_table_cap(n, 1);
        let big = reference_table_cap(n, 65536);
        assert_eq!(big.n_leaves, n / 65536);
        assert_eq!(big.top_level(), 15, "2^31 entries at cap 65536 is a 15-level tree");
        assert_eq!(one.top_level(), 31);

        // Per-entry rows are untouched by the cap.
        assert_eq!(per_entry(&one, Comp::EntryLog), per_entry(&big, Comp::EntryLog));
        assert_eq!(per_entry(&one, Comp::EntryId), per_entry(&big, Comp::EntryId));
        // Per-leaf and node-shaped rows fall with the leaf count.
        assert!(
            per_entry(&big, Comp::LeafLog) < per_entry(&one, Comp::LeafLog) / 1000.0,
            "leaf records: {} vs {}",
            per_entry(&big, Comp::LeafLog),
            per_entry(&one, Comp::LeafLog)
        );
        assert!(
            per_entry(&big, Comp::NodeMeta) < per_entry(&one, Comp::NodeMeta),
            "node metas: {} vs {}",
            per_entry(&big, Comp::NodeMeta),
            per_entry(&one, Comp::NodeMeta)
        );
    }

    /// A level's filter fill follows the KEYS under it, so a node at the
    /// same level covers `cap` times more keys when the cap rises. The
    /// saturation frontier therefore moves DOWN the tree by `log2(cap)`
    /// levels — it sits at the same key count either way, which is the
    /// point: the cap does not change how dense a filter over a given set
    /// of keys is, only which level holds that set.
    #[test]
    fn filter_fill_follows_keys_not_leaves() {
        let one = reference_table_cap(1 << 31, 1);
        let big = reference_table_cap(1 << 31, 65536);
        // Level 10 covers 1024 leaves either way, but 1024 keys at cap 1
        // and 64M at cap 65536.
        assert_eq!(one.keys_at_level(10), 1024.0);
        assert_eq!(big.keys_at_level(10), 1024.0 * 65536.0);

        // The lowest saturated level, in each regime.
        let frontier = |cfg: &Config| -> u32 {
            (0..=cfg.top_level())
                .find(|&l| saturated(cfg.keys_at_level(l), 27, 2))
                .expect("the root of a 2^31-key forest saturates m=27")
        };
        let (f_one, f_big) = (frontier(&one), frontier(&big));
        assert_eq!(
            f_one - f_big,
            16,
            "cap 65536 should move the frontier down 16 levels: {f_one} vs {f_big}"
        );
        // Same key count on both sides of the move.
        assert_eq!(one.keys_at_level(f_one), big.keys_at_level(f_big));
        // And the frontier is where it should be: k=2 into 2^27 bits
        // needs about ln(2 * 2^27) / 2 * 2^27 ~= 1.25e9 keys.
        assert!(
            one.keys_at_level(f_one) >= 1.2e9 && one.keys_at_level(f_one - 1) < 1.3e9,
            "frontier at {} keys",
            one.keys_at_level(f_one)
        );
    }

    /// `leaf.anc` is 5 B/leaf and has no row in the reference table at all:
    /// at 2^31 leaves that is 10.7 GB the table's total does not count.
    #[test]
    fn leaf_anc_is_the_row_the_table_is_missing() {
        let n = 1u64 << 31;
        let rows = model(&reference_table(n), &BTreeMap::new(), &BTreeMap::new());
        let anc = rows.iter().find(|r| r.comp == Comp::LeafAnc).expect("leaf.anc row");
        assert_eq!(anc.model_cap.unwrap(), n * 5);
        assert!((anc.model_cap.unwrap() as f64 / 1e9 - 10.7).abs() < 0.1);
    }

    /// The trie top is a per-LEAF row like `leaf.anc`: at the big-leaf
    /// design point (2^31 entries, one 65536-entry leaf per epoch, depth
    /// 10) it is 69,572 B per leaf — 2.28 GB in all, about 1.06 B/entry —
    /// and it is absent at depth 0.
    #[test]
    fn trie_top_row_at_the_big_leaf_design_point() {
        let n = 1u64 << 31;
        let mut cfg = reference_table_cap(n, 65536);
        cfg.min_meta_level = 0;
        cfg.trie_top_depth = 10;
        let rows = model(&cfg, &BTreeMap::new(), &BTreeMap::new());
        let top = rows.iter().find(|r| r.comp == Comp::TrieTop).expect("leaf.trie row");
        assert_eq!(top.model_cap.unwrap(), 32_768 * 69_572);
        assert!((top.model_cap.unwrap() as f64 / n as f64 - 1.06).abs() < 0.01);
        let rows = model(&reference_table_cap(n, 65536), &BTreeMap::new(), &BTreeMap::new());
        assert!(rows.iter().all(|r| r.comp != Comp::TrieTop));
    }

    #[test]
    fn expected_set_bits_is_sane_at_the_ends() {
        // One leaf, k=2: about k bits set.
        let t = expected_set_bits(1.0, 19, 2);
        assert!((t - 2.0).abs() < 0.01, "{t}");
        // Half the filter's bits worth of inserts: well under saturation.
        let t = expected_set_bits((1u64 << 17) as f64, 19, 2);
        assert!(t < (1u64 << 19) as f64 && t > (1u64 << 17) as f64, "{t}");
    }
}
