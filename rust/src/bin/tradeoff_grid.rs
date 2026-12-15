//! `tradeoff_grid` — the paper's table of configurations, predicted.
//!
//! The scheme has two knobs a deployment actually chooses: the privacy
//! WINDOW (how long two updates of one identity stay linkable = the bucket
//! length, `bucket_leaves`) and the in-bucket filter size `m`. Everything a
//! reader pays follows from those two plus the update rate, so the paper
//! presents a table of options rather than one design point. This bin is
//! that table: it evaluates the cost model at each cell, with every formula
//! anchored to a measurement and every column's provenance stated.
//!
//! It is a PREDICTOR, not a measurement. Three kinds of number appear:
//!
//! - **measured** — a laptop or server run, named in the constant's comment;
//! - **model, calibrated** — an analytic shape whose scale comes from a
//!   measurement (the auditor's per-epoch merge is the one of these);
//! - **model** — arithmetic over the crate's own serialized layouts, which
//!   is why the byte counts here call into `merkle_bloom` for structure
//!   sizes rather than hard-coding them.
//!
//! What it deliberately does NOT model: proof-GENERATION time, which depends
//! on the server's serving knobs (tiers, chunk caches, trie-top depth) and
//! is a separate experiment with its own 2^31 store build.
//!
//! Usage:
//!   cargo run --release --bin tradeoff_grid -- [--cells 8192:30,...] [--csv path]
//!   cargo run --release --bin tradeoff_grid -- --preset feb2026|rate23000|rate44700 [--csv path]

use std::fs::File;
use std::io::Write;

use clap::Parser;

use merkle_bloom::key_transparency::packed_bloom_bytes;
use merkle_bloom::proofs::{BARE_MEMBERSHIP_LEVEL_BYTES, MEMBERSHIP_LEVEL_BYTES};
use merkle_bloom::vrf::PROOF_LEN as VRF_PROOF_BYTES;

// ===========================================================================
// Anchors — every measured number this predictor stands on, in one place.
// ===========================================================================

/// Serial `SimpleBloom::merkleize` of a dense `2^m` filter, in milliseconds:
/// the one `O(2^m)` cost the auditor pays EVERY epoch, because the head
/// commits `running_root`.
///
/// MEASURED (`dense_merkleize_cost_by_m` in `tests/test_kt.rs`, laptop,
/// single-threaded): **65.8 ns per 256-bit chunk, flat across m = 28..32 and
/// across every density from 32% of bits drawn down to 1%** — so the cost
/// really is one hash per non-zero chunk and really does double with m. Each
/// measured mean is within 3% of `65.8 ns x 2^(m-8)`, and the 270.7 ms
/// `design_point_auditor_cost` measures at m = 30 (in a live process, 288
/// epochs) is within 2% of the 276 below.
///
/// The zero-mode uniform collapse only shows up much further down than "1%
/// load" suggests: a chunk collapses only when ALL 256 of its bits are zero,
/// which at 1% density is 8% of chunks and costs nothing measurable. At 0.1%
/// set the cost is 41 ns/chunk, at 0.01% it is 0.5 — that is the floor a
/// nearly-empty open bucket pays, and why the running token is 47 bytes.
const MERKLEIZE_ANCHORS: &[(u32, f64)] = &[
    (28, 69.0),
    (29, 138.0),
    (30, 276.0),
    (31, 552.0),
    (32, 1104.0),
];

/// Leaf validation plus amortized carries, milliseconds per epoch, at the
/// GRID's own fill.
///
/// MEASURED (`design_point_auditor_cost` with `C4_FILL=10500
/// C4_EPOCHS=300`, one leaf per commit, cap 0, single-threaded): 50.7 ms at
/// m = 30 and 61.1 ms at m = 31. The rise with m is the bigger buffer a carry
/// allocates and clears, not more chunks touched — at 21,000 bit draws per
/// leaf the filter is far into the sparse regime, where the number of touched
/// chunks does not depend on m.
///
/// m = 32 was not run on the laptop (a 512 MB accumulator per epoch); the
/// value there is the linear extrapolation one step past m = 31, which a
/// measurement at m = 32 would replace.
///
/// A 300-epoch mean cannot see the carries at levels 9 and above; by the
/// analytic shape, and by the 65,536-entry-fill measurement below, those add
/// under 3 ms/epoch amortized.
///
/// At the measured 2026 rate (`C4_FILL=23000 C4_EPOCHS=300 C4_M=30|31|32`,
/// laptop, 2026-10-26): **85.1 / 107.6 / 130.9 ms at m = 30 / 31 / 32** —
/// linear, +23 ms per unit of m, and 16-42% above what the 65,536-calibrated
/// shape below gave at this fill (73 / 83 / 92). Each is the audit mean less
/// the accumulator's own merkleize, re-timed in the same process
/// (`C4_MERKLE_EVERY`), less the 1.1 ms [`PACK_ANCHOR_MS`] model at this
/// fill: a 300-epoch walk stays under ~1% drawn, where the merkleize is well
/// below [`MERKLEIZE_ANCHORS`]' dense line, so subtracting the line instead
/// would under-read the merge (by 100 ms at m = 31). The same split
/// reproduces the 10,500 row at m = 30 within 2% (50.0 ms, 2026-10-26).
///
/// Rows are `(fill, m, ms)`; [`merge_ms`] uses the rows whose fill is within
/// 5% of the rate.
const MERGE_ANCHORS_BY_FILL: &[(f64, u32, f64)] = &[
    (10_500.0, 30, 50.7),
    (10_500.0, 31, 61.1),
    (23_000.0, 30, 85.1),
    (23_000.0, 31, 107.6),
    (23_000.0, 32, 130.9),
];

/// The same phase at a 65,536-entry fill: 171.3 ms at m = 30
/// (`design_point_auditor_cost` at its default fill, 288 epochs). Away from the grid's fill the predictor falls back to the analytic
/// shape calibrated against this point — the shape says how the cost moves
/// with fill and m, this fixes its scale. The calibration factor is ~3x and
/// what the shape misses is explicit: a carry also EF-decodes the child list,
/// ORs it into a `2^m` buffer and re-packs the result, none of which the
/// touched-chunk count sees.
const MERGE_ANCHOR: MergeAnchor = MergeAnchor {
    ms: 171.3,
    m: 30,
    entries_per_leaf: 65_536.0,
    bucket_leaves: 2048,
};

/// Packing the epoch's freshly built lists. MEASURED 3.1 ms/epoch at the
/// 65,536-entry fill and 0.5 ms at the grid's 10,500 — linear in
/// the bytes packed, so in the fill, and small at either end.
const PACK_ANCHOR_MS: f64 = 3.1;
const PACK_ANCHOR_FILL: f64 = 65_536.0;

/// The largest `m` this codebase can DEPLOY, as opposed to model: the width
/// of a bit position.
///
/// Positions are u32 everywhere a filter is stored or opened, so `2^32` bits
/// is the last filter those types hold; the Elias-Fano universe is a u64 and
/// is never written, so m = 32 compresses, persists and is retained in the
/// same blob format as every smaller m (`merkle_bloom::ef::MAX_COMPRESSIBLE_M`
/// is the crate's own statement). m = 33 would need u64 positions — a second
/// blob layout and twice the index memory — and `ef_universe` refuses it
/// loudly. A cell above the ceiling is refused at parse time rather than
/// modelled: its auditor columns would describe a configuration that cannot
/// exist. Two of the nine cells sit at m = 32.
const DEPLOYABLE_M_CEILING: u32 = merkle_bloom::ef::MAX_COMPRESSIBLE_M;

/// Milliseconds to verify one ECVRF proof — one per bucket covered, a
/// lookup's own bucket included (its proof rides with the membership).
///
/// MEASURED (`grid_laptop_m{20,22,24}.json`, laptop): **0.0705 ms, and
/// `vrf_verify_ms` is 97-100% of `verify_ms` at every one of the fifteen
/// points measured.** Verification is ECVRF-bound, not Merkle-bound.
///
/// It is also FLAT IN m: from m = 20 to m = 24 a 7-bucket monitor grows 5% in
/// bytes and does not move in time at all. So verification is modelled per
/// LABEL rather than per byte: the byte-proportional part is the 3% left
/// over, which is [`VERIFY_MS_PER_KB`]. The consequence: a larger `m` costs a
/// reader bytes but not verification time.
const VRF_VERIFY_MS_PER_LABEL: f64 = 0.0705;

/// The Merkle/script share of verification, per KB. MEASURED (laptop grid
/// runs): at m = 24
/// and 7 buckets, 0.008 ms of the 0.496 ms total over a 4.8 KB proof.
const VERIFY_MS_PER_KB: f64 = 0.002;

/// What a membership proof costs a verifier beyond its own ECVRF: the trie
/// path, the leaf's Bloom opening and the path levels. MEASURED (laptop
/// grid runs): the difference between a one-bucket lookup and a one-bucket
/// monitor, net of their ECVRF proofs, puts the membership work under
/// 0.01 ms — inside the noise, and reported as zero rather than fitted to
/// it.
const VERIFY_MS_PER_MEMBERSHIP: f64 = 0.0;

/// Store size at 2^31 entries, gigabytes, per `(rate, window_epochs, m)`,
/// from `fmn_capacity`'s own model — run per cell, not forked, all 29 rows
/// from one run of the model as of 2026-10-26 (`docs/whatsapp_update_rate.md`
/// §5 prints the same table):
///
/// ```text
/// fmn_capacity --project 31 --m <m> --k 2 --lam 256 --min-meta-level 0 \
///   --max-entries-per-leaf 0 --entries-per-leaf <rate> --trie-top-depth <d> \
///   --bucket-leaves <window> --tiers design
/// ```
///
/// with `d` = 10 / 11 / 12 at 10,500 / 23,000 / 44,700 (about 11 entries per
/// persisted sub-trie: 23,000 / 2^11 = 11.2, so 11 stays). The 23,000 rows
/// replace the 22,400 placeholder's, 1-2% smaller. The trap: `--project`
/// WITHOUT `--entries-per-leaf`
/// models one-entry leaves, a different store entirely.
///
/// CONTEXT ONLY, and the one column here that is not a client-facing cost.
/// Two thirds of it — 108 GB of chunk-tree caches and 53 GB of dense band at
/// m = 30 and 10,500 — is the SERVING policy (`--tiers design`), which the
/// grid does not vary and which the separate proof-generation experiment
/// owns. That part grows with the leaf COUNT, so **the store shrinks with the
/// rate at a fixed (window, m): filter artifacts ∝ leaves = 2^31/rate** (at
/// the Feb-2026 rate a 2^31-entry forest is 204,523 leaves of 10,500).
/// [`store_gb`] matches a row within 1% of the rate and prints "—" for any
/// other rate, rather than a value modelled at another one.
const STORE_GB_AT_2P31: &[(f64, u64, u32, f64)] = &[
    (10_500.0, 8192, 29, 294.2),
    (10_500.0, 8192, 30, 376.4),
    (10_500.0, 8192, 31, 539.0),
    (10_500.0, 16384, 30, 378.1),
    (10_500.0, 16384, 31, 542.4),
    (10_500.0, 16384, 32, 869.4),
    (10_500.0, 32768, 30, 378.9),
    (10_500.0, 32768, 31, 544.1),
    (10_500.0, 32768, 32, 872.8),
    (23_000.0, 4096, 29, 246.5),
    (23_000.0, 4096, 30, 284.1),
    (23_000.0, 4096, 31, 357.6),
    (23_000.0, 8192, 30, 285.7),
    (23_000.0, 8192, 31, 360.8),
    (23_000.0, 8192, 32, 509.3),
    (23_000.0, 16384, 30, 286.4),
    (23_000.0, 16384, 31, 362.2),
    (23_000.0, 16384, 32, 512.1),
    (23_000.0, 32768, 32, 513.3),
    (44_700.0, 2048, 29, 226.9),
    (44_700.0, 2048, 30, 246.2),
    (44_700.0, 2048, 31, 283.1),
    (44_700.0, 4096, 30, 247.8),
    (44_700.0, 4096, 31, 286.2),
    (44_700.0, 4096, 32, 361.4),
    (44_700.0, 8192, 30, 248.5),
    (44_700.0, 8192, 31, 287.6),
    (44_700.0, 8192, 32, 364.3),
    (44_700.0, 16384, 32, 365.4),
];

/// Per-bucket opening bytes MEASURED at laptop scale, `(m, bytes)` — and
/// deliberately EMPTY, because the model beats an m-keyed table here.
///
/// The laptop grid runs measured the slope of monitor bytes against buckets
/// covered (one whole-bucket opening per bucket) at m = 20, 22, 24 (same forest, same 16-leaf window, so the filter
/// load falls from 27% to 2%): **648, 614, 683 bytes per bucket**. It is not
/// monotone in `m`, and that is the point — a unit of `m` adds one 33-byte
/// sibling to the opening but removes false-positive descents, and between
/// m = 20 and 22 those two cancel. An m-only line through these points would
/// therefore mispredict every cell whose load differs from its laptop twin,
/// which is all of them.
///
/// The MODEL, which carries both terms, gives 625 / 626 / 687 at those three
/// points — within 4%, 2% and 1% of measurement, and
/// `the_bucket_model_reproduces_the_laptop_measurements` keeps it that way. So
/// the model stays the source and the measurement is its validation. The
/// measured grid cells (`results/grid_bucketed/`, read in the bucketed-bench
/// spec §10) check it at each cell's own `m` and load.
const MEASURED_BUCKET_BYTES: &[(u32, f64)] = &[];

struct MergeAnchor {
    ms: f64,
    m: u32,
    entries_per_leaf: f64,
    bucket_leaves: u64,
}

// ===========================================================================
// CLI
// ===========================================================================

#[derive(Parser, Debug)]
#[command(
    about = "Predict the reader-facing cost of each (privacy window x m) cell",
    long_about = None
)]
struct Cli {
    /// A named (rate, cells) pair: the Feb-2026 grid, or the same pattern at
    /// the measured rate (23,000) or its upper bound (44,700). Sets `--rate` and
    /// `--cells`, so it cannot be combined with either.
    #[arg(long, value_enum, conflicts_with_all = ["rate", "cells"])]
    preset: Option<Preset>,

    /// Entries (new + updated keys) per epoch — the update rate, not the cap.
    /// 10,500 is the Feb-2026 rate (p50 of `data/{oct_1_2025,
    /// feb_1_2026}.csv`); 23,000 is the rate measured 2026-10-26, and 44,700
    /// is the upper bound the paper cites — `docs/whatsapp_update_rate.md`
    /// §3/§5 — use `--preset`.
    #[arg(long, default_value_t = 10_500.0)]
    rate: f64,

    /// Seconds per epoch. One leaf per epoch at `max_entries_per_leaf = 0`.
    #[arg(long, default_value_t = 30.0)]
    epoch_secs: f64,

    /// Bloom hash functions.
    #[arg(long, default_value_t = 2)]
    k: u32,

    /// Bloom chunk size in bits.
    #[arg(long, default_value_t = 256)]
    lam: u32,

    /// Cells as `window_epochs:m`, comma-separated. The default nine are the
    /// Feb-2026 grid: three windows (2.8 / 5.7 / 11.4 days) at three filter
    /// loads each (~32% / 16% / 8% of bits drawn at close); the presets are
    /// the same pattern at the measured rate and its upper bound. `m <= 32` is a
    /// hard limit: bit positions are `u32` throughout.
    #[arg(long, default_value = FEB2026_CELLS)]
    cells: String,

    /// Ages (lookup) and windows (monitor) to report, in days.
    #[arg(long, default_value = "1,7,30,90,365")]
    ages: String,

    /// Bytes a stored value occupies in a membership proof.
    #[arg(long, default_value_t = 32)]
    value_bytes: usize,

    /// Label bytes (a VRF output truncated to the label width).
    #[arg(long, default_value_t = 16)]
    label_bytes: usize,

    /// Forest size in entries, for the tree-shape terms (a membership path's
    /// length and the MMR's tree count). 2^31 is the store-scale anchor.
    #[arg(long, default_value_t = 31)]
    log2_entries: u32,

    /// Probability that a monitored identity has an EARLIER entry inside the
    /// bucket the monitor's `since` falls in. Then the label is present below
    /// `since` there, the bucket root cannot discharge it, and the walk
    /// descends like a lookup's tail instead of paying one opening. Measured
    /// on a 2^31 store at the Feb-2026 rate, in an earlier `serving_bench.sh`
    /// `LADDER=1` run whose data is not in the repository: 26.5% of
    /// `recent:8` monitors, 3.9% of `uniform`, 0% of `oldest:0.01`. Any run's
    /// per-request CSV can re-measure it.
    #[arg(long, default_value_t = 0.265)]
    monitor_earlier_entry_prob: f64,

    /// Where to write the CSV.
    #[arg(long, default_value = "target/grid/tradeoff_grid.csv")]
    csv: String,
}

impl Cli {
    /// Set `rate` and `cells` from `--preset`, if one was given. First thing
    /// in `main`; clap already refused a preset combined with either flag.
    fn apply_preset(&mut self) {
        if let Some(p) = self.preset {
            self.rate = p.rate();
            self.cells = p.cells().to_string();
        }
    }
}

/// The Feb-2026 grid: the default `--cells`, and `Preset::Feb2026`'s.
const FEB2026_CELLS: &str =
    "8192:29,8192:30,8192:31,16384:30,16384:31,16384:32,32768:30,32768:31,32768:32";

/// A rate and its cell set. The two 2026 presets are the Feb pattern shifted
/// down one / two windows (three windows × three m) plus the longest
/// Feb-comparable window at its single deployable m — the "cheap end"
/// asymmetry the Feb grid has at 11.4 d / m = 30, here 11.4 d / 32 at 23,000
/// and 5.7 d / 32 at 44,700 (the 2^31 store's window).
#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
enum Preset {
    #[value(name = "feb2026")]
    Feb2026,
    #[value(name = "rate23000")]
    Rate23000,
    #[value(name = "rate44700")]
    Rate44700,
}

impl Preset {
    fn rate(self) -> f64 {
        match self {
            Preset::Feb2026 => 10_500.0,
            Preset::Rate23000 => 23_000.0,
            Preset::Rate44700 => 44_700.0,
        }
    }

    fn cells(self) -> &'static str {
        match self {
            Preset::Feb2026 => FEB2026_CELLS,
            Preset::Rate23000 => {
                "4096:29,4096:30,4096:31,8192:30,8192:31,8192:32,16384:30,16384:31,16384:32,32768:32"
            }
            Preset::Rate44700 => {
                "2048:29,2048:30,2048:31,4096:30,4096:31,4096:32,8192:30,8192:31,8192:32,16384:32"
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Cell {
    /// `bucket_leaves` — the window, in epochs (= leaves, one per commit).
    window_epochs: u64,
    m: u32,
}

fn parse_cells(s: &str) -> Vec<Cell> {
    s.split(',')
        .filter(|t| !t.trim().is_empty())
        .map(|t| {
            let (w, m) = t.trim().split_once(':').unwrap_or_else(|| {
                panic!("cell {t:?} is not `window_epochs:m`")
            });
            let window_epochs: u64 = w.parse().expect("window_epochs");
            let m: u32 = m.parse().expect("m");
            assert!(
                window_epochs.is_power_of_two(),
                "the window IS `bucket_leaves` and must be a power of two, got {window_epochs}",
            );
            assert!(
                m <= DEPLOYABLE_M_CEILING,
                "m must be <= {DEPLOYABLE_M_CEILING}: bit positions are u32 in the EF \
                 codec, `set_positions`, every proof and the state file, so a larger \
                 filter is a format change and cannot be deployed or modelled here",
            );
            Cell { window_epochs, m }
        })
        .collect()
}

// ===========================================================================
// Filter arithmetic
// ===========================================================================

/// Expected set bits after `entries` labels are drawn into a `2^m` filter
/// with `k` hashes: the standard occupancy `2^m (1 - e^{-k·entries/2^m})`.
/// This is the same expression `fmn_capacity::expected_set_bits` uses, and
/// it matches six measured root sizes to within 2%.
fn set_bits(entries: f64, m: u32, k: u32) -> f64 {
    let universe = (1u64 << m) as f64;
    universe * (1.0 - (-(k as f64) * entries / universe).exp())
}

/// Fraction of the filter's bits that are set.
fn load(entries: f64, m: u32, k: u32) -> f64 {
    set_bits(entries, m, k) / (1u64 << m) as f64
}

/// False-positive rate of a filter at that load: a label is claimed present
/// when all `k` of its bits happen to be set.
fn fp_rate(entries: f64, m: u32, k: u32) -> f64 {
    load(entries, m, k).powi(k as i32)
}

/// Chunks of `lam` bits a filter of this fill touches — what a SPARSE
/// merkleize pays for, since it costs about one hash per non-zero chunk
/// however few bits that chunk holds (measured).
fn chunks_touched(entries: f64, m: u32, k: u32, lam: u32) -> f64 {
    let n_chunks = ((1u64 << m) / lam as u64) as f64;
    n_chunks * (1.0 - (-(k as f64) * entries / n_chunks).exp())
}

// ===========================================================================
// The auditor
// ===========================================================================

/// Nanoseconds per 256-bit chunk in a merkleize, from the m = 30 anchor:
/// 270.7 ms over `2^30/256` chunks = 64.6 ns, in line with the ~65 ns per
/// chunk the serial benchmark gives.
fn ns_per_chunk(lam: u32) -> f64 {
    let (m, ms) = MERKLEIZE_ANCHORS[0];
    let n_chunks = ((1u64 << m) / lam as u64) as f64;
    ms * 1e6 / n_chunks
}

/// The dense `2^m` merkleize the head's `running_root` costs every epoch.
/// Interpolated geometrically between anchors (the cost is linear in `2^m`),
/// extrapolated the same way beyond them.
fn merkleize_ms(m: u32) -> f64 {
    let anchors = MERKLEIZE_ANCHORS;
    if let Some(&(_, ms)) = anchors.iter().find(|&&(am, _)| am == m) {
        return ms;
    }
    // Nearest anchor, scaled by 2^(m - anchor_m).
    let &(am, ams) = anchors
        .iter()
        .min_by_key(|&&(x, _)| (x as i64 - m as i64).abs())
        .expect("at least one anchor");
    ams * 2f64.powi(m as i32 - am as i32)
}

/// The analytic shape of one epoch's leaf validation plus amortized carries:
/// one sparse merkleize of the epoch's own leaf, plus, for each in-bucket
/// level `j`, the merkleize of the node it produces divided by how often that
/// merge happens (`2^(j+1)` epochs). `carry_pair` must merkleize each carried
/// node to bind its OR to the published digest, so this is irreducible work.
fn merge_shape(rate: f64, m: u32, k: u32, lam: u32, bucket_leaves: u64) -> f64 {
    let per_chunk_ms = ns_per_chunk(lam) / 1e6;
    let mut ms = chunks_touched(rate, m, k, lam) * per_chunk_ms; // the leaf
    let b = bucket_leaves.trailing_zeros();
    for j in 0..b {
        let node_entries = (1u64 << (j + 1)) as f64 * rate;
        let per_merge = chunks_touched(node_entries, m, k, lam) * per_chunk_ms;
        ms += per_merge / (1u64 << (j + 1)) as f64;
    }
    ms
}

/// The `(m, ms)` merge measurements taken at this fill (within 5%), by m.
fn merge_anchors_at(rate: f64) -> Vec<(u32, f64)> {
    let mut at: Vec<(u32, f64)> = MERGE_ANCHORS_BY_FILL
        .iter()
        .filter(|&&(fill, _, _)| (rate / fill - 1.0).abs() < 0.05)
        .map(|&(_, m, ms)| (m, ms))
        .collect();
    at.sort_by_key(|&(m, _)| m);
    at
}

/// Leaf validation + amortized carries.
///
/// At a fill that was measured (the Feb-2026 grid's, at m = 30 and 31) this
/// is linear in `m` through the two measurements nearest `m` — the rise is
/// the buffer a carry allocates and clears, which is proportional to
/// `2^m`... but only weakly over one step, so a line through the
/// measurements beats a model here. With one measurement at this fill, that
/// point scaled by the analytic shape's own ratio in m. Away from any
/// measured fill it is the analytic shape calibrated to [`MERGE_ANCHOR`].
fn merge_ms(rate: f64, m: u32, k: u32, lam: u32, bucket_leaves: u64) -> f64 {
    let anchors = merge_anchors_at(rate);
    if anchors.len() >= 2 {
        let mut nearest = anchors.clone();
        nearest.sort_by_key(|&(am, _)| ((am as i64 - m as i64).abs(), am));
        let (mut a, mut b) = (nearest[0], nearest[1]);
        if a.0 > b.0 {
            std::mem::swap(&mut a, &mut b);
        }
        let (m0, ms0) = a;
        let (m1, ms1) = b;
        let slope = (ms1 - ms0) / (m1 as f64 - m0 as f64);
        return ms0 + slope * (m as f64 - m0 as f64);
    }
    if let [(am, ams)] = anchors[..] {
        return ams * merge_shape(rate, m, k, lam, bucket_leaves)
            / merge_shape(rate, am, k, lam, bucket_leaves);
    }
    let at_anchor = merge_shape(
        MERGE_ANCHOR.entries_per_leaf,
        MERGE_ANCHOR.m,
        k,
        lam,
        MERGE_ANCHOR.bucket_leaves,
    );
    let here = merge_shape(rate, m, k, lam, bucket_leaves);
    MERGE_ANCHOR.ms * here / at_anchor
}

/// What auditing a cell costs. The STATE fields are what the protocol makes
/// an auditor hold: the open bucket's ladder of packed roots, needed to
/// verify the next carry, and nothing above bucket height (a closed bucket
/// is its 32-byte root). Everything else here is how the crate's auditor
/// happens to spend time and transient memory, and is labelled so.
struct AuditorCost {
    /// NECESSARY, worst case: the packed in-bucket roots the moment before a
    /// bucket closes — one root of `2^j` leaves for every `j < log2(L)`.
    state_max_bytes: f64,
    /// NECESSARY, on average over the bucket's life: the open bucket's MMR
    /// after `t` leaves has a root of `2^j` leaves exactly when bit `j` of
    /// `t` is set, which over `t = 0..L` is half the time for every `j`, so
    /// the mean is half the worst case.
    state_avg_bytes: f64,
    /// IMPLEMENTATION: the crate's auditor also holds the open bucket's
    /// running filter as `2^m/8` dense bits, because the head commits
    /// its root every epoch and merkleizing an accumulator (271 ms at
    /// m = 30) beats re-deriving it from the lists (~1.2 s). It carries no
    /// information the lists lack; an auditor may recompute it per epoch
    /// instead and hold nothing. Time for memory, not protocol state.
    held_running_filter_bytes: f64,
    /// IMPLEMENTATION: what the crate's auditor must be able to ALLOCATE at
    /// the bucket-closing carry — the larger child packed, its decoded index
    /// list (4 B per set bit) and the dense union it merkleizes (measured
    /// 217 MB at the 256-leaf carry; the same three terms). A streaming
    /// merge-and-merkleize would need none of it.
    carry_transient_bytes: f64,
    /// Time, as built (the running filter held and merkleized per epoch).
    merkleize_ms: f64,
    merge_ms: f64,
    pack_ms: f64,
}

impl AuditorCost {
    fn total_ms(&self) -> f64 {
        self.merkleize_ms + self.merge_ms + self.pack_ms
    }

    /// Fraction of one core a 30-second epoch spends auditing.
    fn duty_cycle(&self, epoch_secs: f64) -> f64 {
        self.total_ms() / (epoch_secs * 1000.0)
    }
}

fn auditor_cost(cell: Cell, cli: &Cli) -> AuditorCost {
    let (m, k, lam) = (cell.m, cli.k, cli.lam);
    let dense_filter_bytes = ((1u64 << m) / 8) as f64;

    // The worst-case open bucket: one root of each size below `bucket_leaves`.
    // Each is kept as `PendingFilter::Packed`, in the state file's own
    // encoding, so its size is exactly what the encoder would write.
    let b = cell.window_epochs.trailing_zeros();
    let mut state_max_bytes = 0.0;
    for j in 0..b {
        let leaves = (1u64 << j) as f64;
        let n = set_bits(leaves * cli.rate, m, k);
        state_max_bytes += packed_bloom_bytes(n.round() as usize, m) as f64;
    }

    // The closing carry: the larger child packed, its decoded index list
    // (4 B per set bit), and the dense union it produces.
    let half = (cell.window_epochs / 2) as f64;
    let n_half = set_bits(half * cli.rate, m, k);
    let carry_transient_bytes = packed_bloom_bytes(n_half.round() as usize, m) as f64
        + 4.0 * n_half
        + dense_filter_bytes;

    AuditorCost {
        state_max_bytes,
        state_avg_bytes: state_max_bytes / 2.0,
        held_running_filter_bytes: dense_filter_bytes,
        carry_transient_bytes,
        merkleize_ms: merkleize_ms(m),
        merge_ms: merge_ms(cli.rate, m, k, lam, cell.window_epochs),
        pack_ms: PACK_ANCHOR_MS * cli.rate / PACK_ANCHOR_FILL,
    }
}

// ===========================================================================
// The auditor WITHOUT bucket closing — the baseline the cut is measured against
// ===========================================================================

/// What the auditor holds when every node carries a filter and nothing is
/// ever sealed: the packed filter of every MMR peak, because the next merge
/// ORs two of them and the auditor has to recompute that OR.
///
/// Peak `j` (a tree of `2^j` leaves) holds `rate · 2^j` entries, so its
/// filter's load is `f_j = 1 − exp(−k · rate · 2^j / 2^m)` and its packed
/// size is `packed_bloom_bytes(f_j · 2^m)` — Elias-Fano over the set bits
/// while sparse, the raw array between ~25% and ~75% load, Elias-Fano over
/// the ZERO bits when nearly full. That last arm is what bounds the sum: a
/// saturated peak costs almost nothing, so only the ~6 doublings of `j`
/// where `k · N_j / 2^m` runs from ~0.05 to ~3 cost real memory, about 4 of
/// them at the raw cap. Hence the total is independent of the forest size
/// once its top peaks are saturated, and scales as `2^m`:
/// **max ≈ 5.2 × 2^m/8, mean ≈ 2.6 × 2^m/8.** (At the default 2^31 forest
/// the m = 31 and 32 rows are below the bound because their band is not yet
/// complete — `--log2-entries 34` shows the settled multiples.)
///
/// Against that, the bucket design's necessary state is the open bucket's
/// ladder of packed roots alone: 1.73 × 2^m/8 at a 32% draw at close
/// (the 27.4%-load cells), 2.73 at a 64% draw, 1.04 at 16% — the same at
/// every m, because the ladder is fixed by the load at the cut. So the cut
/// keeps a third to a half of the flat design's memory at the same m, and
/// spending the difference on m is where its smaller proofs come from (~2x
/// at equal memory); what it changes in kind is privacy — the window is the
/// linkability bound — and the fact that the window, not m, sets proof size.
///
/// Two things this is NOT: (1) an auditor that keeps a u32 index list per
/// peak at 4 B per set bit — a 92%-full peak at m = 30 would be 4 GB and
/// the state would grow by that much per forest doubling, an implementation
/// choice rather than the design; (2) a model that charges every dense peak
/// a full `2^m` bits with no inverted arm (945 MB at m = 30).
struct FlatAuditorState {
    /// At exactly this forest size: the peaks are the set bits of `n_leaves`.
    now_bytes: f64,
    /// Every peak below the top one present (`n_leaves = 2^J − 1`).
    max_bytes: f64,
    /// `n_leaves` uniform over a doubling `[2^(J−1), 2^J)`: the top peak is
    /// always there, each lower one half the time.
    avg_bytes: f64,
    /// Peaks whose packed filter costs at least half the raw array.
    band_peaks: usize,
}

fn flat_auditor_state(n_leaves: u64, rate: f64, m: u32, k: u32) -> FlatAuditorState {
    let peak_bytes = |j: u32| -> f64 {
        let universe = 1usize << m;
        let n = (set_bits(rate * (1u64 << j) as f64, m, k).round() as usize).min(universe);
        // The best of the three encodings. `packed_bloom_bytes` already picks
        // it, except at m = 32, where the crate's inverted arm is not on
        // offer (its universe prefix is a frozen u32) — a codec detail that
        // would make every saturated peak cost a full 2^32/8 here and turn
        // a bounded baseline into one that grows 537 MB per forest doubling.
        // The baseline is the DESIGN, so take the inverted size anyway: it is
        // the EF size of the zero set plus the 4-byte prefix.
        let direct = packed_bloom_bytes(n, m);
        let inverted = 4 + packed_bloom_bytes(universe - n, m);
        direct.min(inverted) as f64
    };
    let top = 64 - n_leaves.max(1).leading_zeros(); // J: bit length
    let now_bytes: f64 = (0..top).filter(|&j| (n_leaves >> j) & 1 == 1).map(peak_bytes).sum();
    let max_bytes: f64 = (0..top).map(peak_bytes).sum();
    let avg_bytes = peak_bytes(top - 1) + 0.5 * (0..top - 1).map(peak_bytes).sum::<f64>();
    let raw = ((1u64 << m) / 8) as f64;
    let band_peaks = (0..top).filter(|&j| peak_bytes(j) >= raw / 2.0).count();
    FlatAuditorState { now_bytes, max_bytes, avg_bytes, band_peaks }
}

// ===========================================================================
// Proof sizes
//
// Byte counts come from the crate's own serialized layouts:
//   BloomChunkProof: 4 + 2 + 2 + 2 header, `chunk_bytes`, 2, then 33 per
//     path step (`src/bloom.rs`).
//   MembershipLevel: 65 bytes at or below bucket height, 33 above
//     (`MEMBERSHIP_LEVEL_BYTES` / `BARE_MEMBERSHIP_LEVEL_BYTES`).
//   TrieProof: 2 + 32 + 2 + 32 per sibling (`src/trie.rs`).
//   BucketedLookupProof: 80 (own VRF proof) + membership, then 2 + 80 per
//     later bucket, 4 + script; BucketedAbsenceProof: 2 + 80 per label, 4 +
//     script (`src/bucketed.rs`, `vrf::PROOF_LEN`).
// ===========================================================================

const CHUNK_PROOF_HEADER: usize = 10;
const CHUNK_PROOF_PATH_STEP: usize = 33;
const TRIE_PROOF_HEADER: usize = 2 + 32 + 2;
const HASH: usize = 32;
const TAG: usize = 1;

/// One Bloom zero-opening against a filter of `2^m` bits.
///
/// At the grid's densities (8-32% of bits set) nothing collapses: the target
/// chunk holds set bits, so it is shown in full, and no sibling subtree is
/// all-zero, so the path runs the whole height `m - log2(lam)`. That is the
/// `~(m - log2 lam) x 32 B of siblings` — and the reason the "0.68 KB per
/// bucket" measured at m = 20 must not be quoted at m = 30. (Where a filter IS nearly empty — the open bucket a few leaves in
/// — the proof anchors high instead and costs tens of bytes; that is what
/// `running_token_bytes_are_frozen` pins at 47 B.)
fn zero_proof_bytes(m: u32, lam: u32) -> usize {
    let height = (m - lam.trailing_zeros()) as usize;
    CHUNK_PROOF_HEADER + (lam as usize / 8) + 2 + height * CHUNK_PROOF_PATH_STEP
}

/// What one covered bucket costs on the wire: the root's token (tag, the
/// one-label mask, the zero proof that discharges it) plus the cover's inner
/// hash, plus the ECVRF proof of the label itself.
///
/// The FP term: with probability `fp` the root's filter
/// has all `k` bits set, the walk cannot discharge there and descends one
/// level, paying two more openings. VALIDATED AT k = 2 ONLY (laptop grid
/// runs, 1–4%).
///
/// It is wrong at k = 1, and the reason is structural, not a constant: a
/// false positive is INHERITED downward. A parent's bit is set because some
/// entry in one of its children set it, so after a root FP that child is a
/// false positive too, and so on to the leaf whose entry it was — the walk
/// pays a full in-bucket path (one node and one sibling opening per level,
/// then the leaf's trie absence), ~5–7 KB at m = 25 over 9 levels, not two
/// openings. With k = 2 the chain needs both setters in the same child,
/// which halves the continuation odds at every level, so it dies in ~2
/// levels. Measured on the laptop at equal load (2^26 entries, m = 25,
/// 14.8% load at close): k = 2 costs 0.71 KB per covered bucket with a
/// 1.5 KB spread over 20 probes; k = 1 costs 1.74 KB with a 27 KB spread,
/// so at equal auditor memory its half as many buckets come out the same
/// or larger on the wire, and twice as large in the worst case. Only its
/// verification time halves (it is ECVRF-bound per bucket). k = 2 stands.
fn bucket_bytes(cell: Cell, cli: &Cli) -> f64 {
    let entries = cell.window_epochs as f64 * cli.rate;
    let opening = (TAG + 1 + zero_proof_bytes(cell.m, cli.lam) + HASH) as f64;
    let fp = fp_rate(entries, cell.m, cli.k);
    let descent = fp * 2.0 * opening;
    opening + descent + VRF_PROOF_BYTES as f64
}

/// The measured per-bucket bytes at this `m`, when measurements are supplied:
/// exact at a measured `m`, otherwise the straight line through the
/// measurements (they are linear in `m`, one 32-byte sibling per unit).
fn measured_bucket_bytes(m: u32) -> Option<f64> {
    if MEASURED_BUCKET_BYTES.is_empty() {
        return None;
    }
    if let Some(&(_, b)) = MEASURED_BUCKET_BYTES.iter().find(|&&(am, _)| am == m) {
        return Some(b);
    }
    if MEASURED_BUCKET_BYTES.len() < 2 {
        return None;
    }
    // Least-squares line in m.
    let n = MEASURED_BUCKET_BYTES.len() as f64;
    let sx: f64 = MEASURED_BUCKET_BYTES.iter().map(|&(x, _)| x as f64).sum();
    let sy: f64 = MEASURED_BUCKET_BYTES.iter().map(|&(_, y)| y).sum();
    let sxx: f64 = MEASURED_BUCKET_BYTES.iter().map(|&(x, _)| (x as f64).powi(2)).sum();
    let sxy: f64 = MEASURED_BUCKET_BYTES.iter().map(|&(x, y)| x as f64 * y).sum();
    let slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    let intercept = (sy - slope * sx) / n;
    Some(intercept + slope * m as f64)
}

/// The tree-shape terms: how many leaves the forest has, how many MMR trees
/// that is, and how tall the tree a membership path climbs.
struct Shape {
    n_leaves: f64,
    n_trees: usize,
    path_levels: u32,
}

fn shape(cli: &Cli) -> Shape {
    let n_entries = (1u64 << cli.log2_entries) as f64;
    let n_leaves = (n_entries / cli.rate).ceil();
    let leaves = n_leaves as u64;
    Shape {
        n_leaves,
        n_trees: leaves.count_ones() as usize,
        // The largest tree's height — the path a membership proof climbs.
        path_levels: 63 - leaves.max(1).leading_zeros().min(63),
    }
}

/// One opened subtree of `2^h` leaves inside a lookup's tail: its token (tag,
/// the one-label mask, the zero proof that discharges it, the inner hash)
/// plus the k = 2 false-positive descent at that subtree's OWN load — a low
/// subtree holds few entries and almost never descends, the bucket's top
/// children are where the term lives.
///
/// The zero proof is costed at full height, `zero_proof_bytes(m, lam)`; a
/// subtree only a few leaves wide is sparse enough for its proof to anchor
/// higher and cost less, so the low levels are an upper bound here.
fn opened_subtree_bytes(cell: Cell, cli: &Cli, h: u32) -> f64 {
    let opening = (TAG + 1 + zero_proof_bytes(cell.m, cli.lam) + HASH) as f64;
    let entries = (1u64 << h) as f64 * cli.rate;
    opening + fp_rate(entries, cell.m, cli.k) * 2.0 * opening
}

/// A lookup's own-bucket TAIL when its bucket is closed: `lab(id, w)` absent
/// from `[p + 1, end of w)`. The label is present at `p`, so the bucket root
/// cannot discharge it and the walk descends along `p`'s path, `b = log2 L`
/// levels: at every level the node straddling `p` emits its tag, mask and
/// `bloom_root` and descends; its other child is either entirely below
/// `p + 1` — a positional cover, 65 B — or entirely inside the tail — one
/// opening. With `p` uniform in the bucket each happens at half the levels,
/// and an opened sibling at height `h` holds `2^h` leaves.
///
/// At m = 30, L = 16384 this is ~6.6 KB: the first-order formula
/// `b·33 + (b/2)·65 + (b/2)·chunk_proof_bytes` (≈ 6.3 KB) plus the
/// per-token tag and inner hash it leaves out and the FP terms.
fn tail_bytes_closed(cell: Cell, cli: &Cli) -> f64 {
    let b = cell.window_epochs.trailing_zeros();
    let straddle = b as f64 * (TAG + 1 + HASH) as f64;
    let covers = (b as f64 / 2.0) * (TAG + 2 * HASH) as f64;
    let opened: f64 = (0..b).map(|h| 0.5 * opened_subtree_bytes(cell, cli, h)).sum();
    straddle + covers + opened
}

/// The tail when `p` is still in the OPEN bucket, `age` leaves before the
/// head. The label's bits are set in the running filter, so no `TAG_RUN`
/// token exists and the open bucket's trees are walked: `p`'s own tree
/// descends like a closed bucket over its `log2(size)` levels (half its
/// siblings opened), and every tree AFTER it lies wholly in the tail and
/// costs one opening — "popcount(trees after p's) + log2(size of p's
/// tree)/2" openings. Neither count is known without the
/// head, so both are modelled from the age: the trees after `p` hold `age`
/// leaves, which a binary decomposition splits into ~`log2(age+1)/2` trees,
/// and `p`'s tree is at least as large as the rest, ~`log2(age+1)` levels.
fn tail_bytes_open(cell: Cell, cli: &Cli, age: f64) -> f64 {
    let p_tree_levels = (age + 1.0).log2();
    let trees_after = (age + 1.0).log2() / 2.0;
    let opening = opened_subtree_bytes(cell, cli, 0);
    let straddle = p_tree_levels * (TAG + 1 + HASH) as f64;
    let covers = (p_tree_levels / 2.0) * (TAG + 2 * HASH) as f64;
    straddle + covers + (p_tree_levels / 2.0 + trees_after) * opening
}

/// A lookup's own-bucket tail at this age: for ages inside one window the
/// entry may still be in the open bucket — with probability `1 − age/L`,
/// the open bucket's fill being uniform over a window — and otherwise sits
/// in a closed one.
fn tail_bytes(cell: Cell, cli: &Cli, age_epochs: f64) -> f64 {
    let window = cell.window_epochs as f64;
    let closed = tail_bytes_closed(cell, cli);
    if age_epochs >= window {
        return closed;
    }
    let p_open = 1.0 - age_epochs / window;
    p_open * tail_bytes_open(cell, cli, age_epochs) + (1.0 - p_open) * closed
}

/// One membership proof: the leaf-local half (its trie answer and
/// the single Bloom opening of `k` bits in the leaf's own filter) plus one
/// level per step up its tree — 65 bytes inside the bucket, 33 above it,
/// which is where the cut pays for itself.
fn membership_bytes(cell: Cell, cli: &Cli, s: &Shape) -> f64 {
    // A sparse Merkle prefix tree (the CONIKS / IETF KEYTRANS prefix tree)
    // over `rate` entries: a path branches
    // about log2(n) times, plus one. The laptop grid runs' measured lookup
    // bytes at 10,500-entry leaves are what pin this.
    let trie_siblings = (cli.rate.log2().ceil() + 1.0).max(1.0);
    let trie = TRIE_PROOF_HEADER as f64 + HASH as f64 * trie_siblings;

    // The leaf's own filter is very sparse (k·rate bits of 2^m), so every
    // target chunk is shown raw and each target carries its own path to the
    // root, sharing only the top step.
    let height = (cell.m - cli.lam.trailing_zeros()) as f64;
    let k = cli.k as f64;
    let slot = 4.0 + 1.0 + 2.0 + (cli.lam as f64 / 8.0); // start_chunk, tag, len, bytes
    let leaf_opening = 1.0 + k * 6.0 + 1.0 + k * slot + HASH as f64 * (k * height - (k - 1.0));

    let b = cell.window_epochs.trailing_zeros();
    let in_bucket = s.path_levels.min(b) as f64;
    let bare = s.path_levels.saturating_sub(b) as f64;
    let path = in_bucket * MEMBERSHIP_LEVEL_BYTES as f64
        + bare * BARE_MEMBERSHIP_LEVEL_BYTES as f64;

    // key, value, tree_index, n_entries, leaf_bloom_root, path count
    let frame = (2 + cli.label_bytes + 2 + cli.value_bytes + 2 + 4 + HASH + 2) as f64;
    frame + trie + leaf_opening + path
}

/// The bytes the absence walk spends getting DOWN to the covered buckets:
/// a cover for each MMR tree holding none of them, and one tag byte per bare
/// internal node on the way to those it does. Hundreds of bytes, and it is
/// the only part of a bucketed proof that grows with the forest rather than
/// with the window.
fn bare_frame_bytes(buckets_covered: f64, cell: Cell, s: &Shape) -> f64 {
    let total_buckets = (s.n_leaves / cell.window_epochs as f64).ceil().max(1.0);
    let covered = buckets_covered.min(total_buckets);
    let uncovered_trees = (s.n_trees as f64 - 1.0).max(0.0);
    let cover = (TAG + HASH) as f64 * uncovered_trees;
    let descent = (2.0 * covered + total_buckets.log2().max(0.0)) * TAG as f64;
    cover + descent
}

/// Buckets a lookup covers at this age: the identity's own, plus one per
/// bucket that has closed since.
fn buckets_for_age(cell: Cell, age_epochs: f64) -> f64 {
    1.0 + (age_epochs / cell.window_epochs as f64).floor()
}

struct ProofSizes {
    lookup_bytes: f64,
    monitor_bytes: f64,
    buckets_covered: f64,
    /// ECVRF proofs each side carries — one per covered bucket; a lookup's
    /// own bucket's proof is the membership's. This is what verification
    /// actually costs.
    lookup_vrfs: f64,
    monitor_vrfs: f64,
}

fn proof_sizes(cell: Cell, cli: &Cli, s: &Shape, days: f64) -> ProofSizes {
    let age_epochs = days * 86_400.0 / cli.epoch_secs;
    let buckets = buckets_for_age(cell, age_epochs);
    let per_bucket = measured_bucket_bytes(cell.m).unwrap_or_else(|| bucket_bytes(cell, cli));
    let bare = bare_frame_bytes(buckets, cell, s);
    // `per_bucket` carries the bucket's VRF proof; the tail walks do not.
    let opening = per_bucket - VRF_PROOF_BYTES as f64;

    // A lookup: the newest entry's membership with its bucket's VRF proof,
    // the TAIL of that bucket after the entry (`tail_bytes`, a descent along
    // the entry's path — not one opening, because the label is present
    // there), and one whole-bucket opening per later bucket. The open bucket,
    // when it is a later bucket, answers in ONE `TAG_RUN` opening whatever
    // its size.
    let lookup_frame = (2 + 4) as f64; // n_absent, script length
    let lookup_bytes = lookup_frame
        + VRF_PROOF_BYTES as f64
        + membership_bytes(cell, cli, s)
        + tail_bytes(cell, cli, age_epochs)
        + (buckets - 1.0) * per_bucket
        + bare;

    // A monitor over the same span: absence only, one label per bucket the
    // window touches, every bucket after the since-bucket whole. The
    // since-bucket's range starts at `since`: one opening at its root unless
    // the identity has an earlier entry in that bucket (probability
    // `monitor_earlier_entry_prob`), when the walk descends like a tail.
    let q = cli.monitor_earlier_entry_prob;
    let monitor_frame = (2 + 4) as f64;
    let monitor_bytes = monitor_frame
        + buckets * per_bucket
        + q * (tail_bytes_closed(cell, cli) - opening)
        + bare;

    ProofSizes {
        lookup_bytes,
        monitor_bytes,
        buckets_covered: buckets,
        lookup_vrfs: buckets,
        monitor_vrfs: buckets,
    }
}

/// Verification time: one ECVRF verify per proof the reader checks, which
/// is measured at 97-100% of it, plus the small byte-proportional Merkle
/// and script work.
fn verify_ms(bytes: f64, vrfs: f64, memberships: f64) -> f64 {
    vrfs * VRF_VERIFY_MS_PER_LABEL
        + bytes / 1024.0 * VERIFY_MS_PER_KB
        + memberships * VERIFY_MS_PER_MEMBERSHIP
}

fn store_gb(cell: Cell, rate: f64) -> Option<f64> {
    STORE_GB_AT_2P31
        .iter()
        .find(|&&(r, w, m, _)| {
            (rate / r - 1.0).abs() < 0.01 && w == cell.window_epochs && m == cell.m
        })
        .map(|&(_, _, _, gb)| gb)
}

// ===========================================================================
// Output
// ===========================================================================

/// Megabytes, decimal — 10^6 bytes, which is the unit every anchor this
/// predictor is checked against uses (the retained-state tables in §9 of
/// `docs/virtual_bench_bucketed_spec.md`). At m = 30 the accumulator
/// is `2^30/8` = 134 MB in those units, 128 MiB in the other.
fn mb(bytes: f64) -> f64 {
    bytes / 1e6
}

fn opt(v: Option<f64>, digits: usize) -> String {
    match v {
        Some(x) => format!("{x:.digits$}"),
        None => "—".to_string(),
    }
}

fn main() -> std::io::Result<()> {
    let mut cli = Cli::parse();
    cli.apply_preset();
    let cells = parse_cells(&cli.cells);
    let ages: Vec<f64> = cli
        .ages
        .split(',')
        .filter(|t| !t.trim().is_empty())
        .map(|t| t.trim().parse().expect("age in days"))
        .collect();
    let s = shape(&cli);

    println!(
        "Rate {:.0} entries/epoch, {:.0}-second epochs, k = {}, lam = {}; \
         forest 2^{} entries = {:.0} leaves in {} MMR trees.",
        cli.rate, cli.epoch_secs, cli.k, cli.lam, cli.log2_entries, s.n_leaves, s.n_trees,
    );
    println!(
        "One leaf per commit (max_entries_per_leaf = 0), so the window IS \
         bucket_leaves and a bucket holds window x rate entries.\n"
    );

    // ---- Per-cell table: the configuration and what the auditor must hold ----
    println!("--- The cells: configuration, and what the auditor must hold (MB are decimal, 10^6 bytes) ---");
    println!(
        "{:>8} {:>4} {:>8} {:>12} {:>7} {:>7} {:>12} {:>12} {:>9} | {:>13} {:>9} {:>9} {:>9} {:>8} {:>7}",
        "window", "m", "days", "entries/bkt", "load%", "FP%", "state max MB", "state avg MB",
        "x 2^m/8", "as built: +MB", "carry MB", "merkle ms", "merge ms", "total ms", "duty%",
    );
    println!("{}", "-".repeat(160));
    for &cell in &cells {
        let a = auditor_cost(cell, &cli);
        let entries = cell.window_epochs as f64 * cli.rate;
        println!(
            "{:>8} {:>4} {:>8.1} {:>12.3e} {:>7.1} {:>7.2} {:>12.0} {:>12.0} {:>9.2} | {:>13.0} \
             {:>9.0} {:>9.0} {:>9.1} {:>8.0} {:>7.2}",
            cell.window_epochs,
            cell.m,
            cell.window_epochs as f64 * cli.epoch_secs / 86_400.0,
            entries,
            100.0 * load(entries, cell.m, cli.k),
            100.0 * fp_rate(entries, cell.m, cli.k),
            mb(a.state_max_bytes),
            mb(a.state_avg_bytes),
            a.state_max_bytes / ((1u64 << cell.m) / 8) as f64,
            mb(a.held_running_filter_bytes),
            mb(a.carry_transient_bytes),
            a.merkleize_ms,
            a.merge_ms,
            a.total_ms(),
            100.0 * a.duty_cycle(cli.epoch_secs),
        );
    }
    println!(
        "  state = the open bucket's packed roots, the only filters the protocol makes an auditor hold (a closed bucket is its 32-byte root).\n\
         \x20 max = the moment before a bucket closes (one root of every size below the window); avg = over the bucket's life (each root\n\
         \x20 present half the time); x 2^m/8 = the same in units of one dense filter, which is fixed by the load at close, not by m.\n\
         \x20 Right of the bar is the crate's auditor, not the protocol: it HOLDS the running filter as 2^m/8 dense bits and merkleizes\n\
         \x20 it per epoch (the merkle ms) rather than re-deriving it from the state, and its closing carry allocates 'carry MB'. Both\n\
         \x20 are time-for-memory choices an implementation can make the other way."
    );

    // ---- The same auditor without bucket closing ----
    let n_leaves = s.n_leaves as u64;
    println!(
        "\n--- Without bucket closing: every MMR peak's filter retained, packed (forest 2^{} entries, {} peaks now) ---",
        cli.log2_entries, n_leaves.count_ones(),
    );
    println!(
        "{:>4} {:>10} {:>11} {:>11} {:>11} {:>13} {:>13} {:>10} {:>16}",
        "m", "band peaks", "flat now MB", "flat max MB", "flat avg MB", "max / (2^m/8)",
        "avg / (2^m/8)", "27% window", "vs its state max",
    );
    println!("{}", "-".repeat(108));
    let mut ms: Vec<u32> = cells.iter().map(|c| c.m).collect();
    ms.sort_unstable();
    ms.dedup();
    for &m in &ms {
        let f = flat_auditor_state(n_leaves, cli.rate, m, cli.k);
        let raw = ((1u64 << m) / 8) as f64;
        // The window that puts a bucket root at a 32% draw (27.4% load) at
        // this m — the grid's middle column — rounded to a power of two.
        let want = 0.32 * (1u64 << m) as f64 / (cli.k as f64 * cli.rate);
        let window = 1u64 << (want.log2().round() as u32).max(0);
        let bucket = auditor_cost(Cell { window_epochs: window, m }, &cli);
        println!(
            "{:>4} {:>10} {:>11.0} {:>11.0} {:>11.0} {:>13.2} {:>13.2} {:>10} {:>15.2}x",
            m,
            f.band_peaks,
            mb(f.now_bytes),
            mb(f.max_bytes),
            mb(f.avg_bytes),
            f.max_bytes / raw,
            f.avg_bytes / raw,
            window,
            f.max_bytes / bucket.state_max_bytes,
        );
    }
    println!(
        "  now = at exactly this forest size; max = every peak present (2^J - 1 leaves); avg = over a doubling of the forest.\n\
         \x20 The sum is bounded because a saturated peak packs to its few zero bits (inverted EF): only the ~6 peaks between\n\
         \x20 ~5% and ~95% load cost memory, ~4 of them a full 2^m/8. It does not grow with the forest once the top peaks saturate.\n\
         \x20 The last two columns: the window whose bucket root closes at 27.4% load at this m, and the flat design's worst case\n\
         \x20 over that cell's necessary state — the same ~3x at every m, because both are fixed numbers of filters."
    );

    // ---- Reader-facing proof sizes ----
    println!(
        "\n--- What a reader pays: lookup by age, monitor by window (KiB = 1024 bytes; the CSV has bytes) ---"
    );
    println!(
        "{:>8} {:>4} {:>8} {:>7} {:>8} {:>11} {:>11} {:>11} {:>11} {:>9}",
        "window", "m", "days", "buckets", "bkt KiB", "lookup KiB", "lkp vfy ms",
        "monitor KiB", "mon vfy ms", "store GB",
    );
    println!("{}", "-".repeat(106));
    for &cell in &cells {
        let per_bucket =
            measured_bucket_bytes(cell.m).unwrap_or_else(|| bucket_bytes(cell, &cli));
        for &d in &ages {
            let p = proof_sizes(cell, &cli, &s, d);
            println!(
                "{:>8} {:>4} {:>8.0} {:>7.0} {:>8.2} {:>11.1} {:>11.2} {:>11.1} {:>11.2} {:>9}",
                cell.window_epochs,
                cell.m,
                d,
                p.buckets_covered,
                per_bucket / 1024.0,
                p.lookup_bytes / 1024.0,
                verify_ms(p.lookup_bytes, p.lookup_vrfs, 1.0),
                p.monitor_bytes / 1024.0,
                verify_ms(p.monitor_bytes, p.monitor_vrfs, 0.0),
                opt(store_gb(cell, cli.rate), 0),
            );
        }
    }

    if cli.k != 2 {
        println!(
            "\n  !!! k = {}: the per-bucket FP-descent term is validated at k = 2 only. At k = 1 a false \
             positive is inherited down to a leaf\n  !!! (measured 1.74 KB per bucket against the \
             model's 1.10 at 14.8% load), so `bkt KiB`, `lookup KiB` and `monitor KiB` are UNDERESTIMATES here.",
            cli.k,
        );
    }

    // ---- Provenance, because half of these are models ----
    println!("\n--- Provenance ---");
    println!(
        "  load, FP, set bits, state MB           MODEL; the occupancy formula, \
         validated to 2% at six measured root sizes, and `packed_bloom_bytes`,\n\
         \x20                                        which is the state file's own \
         encoder rather than a second formula. The eleven roots\n\
         \x20                                        of a 2047-leaf open bucket at \
         194 MB measured (m = 30, 65,536-entry leaves); the model gives it within 3%."
    );
    println!(
        "  merkle ms                              MEASURED at m = 28..32: \
         65.8 ns per 256-bit chunk, flat in m and in density down to 1%,\n\
         \x20                                       every mean within 3% of the line. \
         The live-process 270.7 ms at m = 30 agrees with it to 2%."
    );
    let anchors = merge_anchors_at(cli.rate);
    if anchors.is_empty() {
        println!(
            "  merge ms                               MODEL, calibrated to the 65,536-entry \
             fill ({:.1} ms at m = {}) — no measurement at this fill;\n\
             \x20                                       remeasure with `C4_FILL={:.0} \
             C4_EPOCHS=300 C4_M=30|31|32 cargo test --release --test test_kt\n\
             \x20                                       design_point_auditor_cost -- \
             --ignored --nocapture`.",
            MERGE_ANCHOR.ms, MERGE_ANCHOR.m, cli.rate,
        );
    } else {
        let measured = anchors
            .iter()
            .enumerate()
            .map(|(i, &(m, ms))| {
                if i == 0 { format!("{ms:.1} ms at m = {m}") } else { format!("{ms:.1} at m = {m}") }
            })
            .collect::<Vec<_>>()
            .join(", ");
        let top = anchors.last().unwrap().0;
        let beyond = if anchors.len() == 1 {
            ";\n\x20                                       other m: that point scaled by the \
             analytic shape's ratio in m"
                .to_string()
        } else if top < DEPLOYABLE_M_CEILING {
            format!(
                ", linear in m\n\
                 \x20                                       between them; m = {} is that line \
                 extrapolated one step (a 512 MB accumulator was not run on\n\
                 \x20                                       the laptop)",
                top + 1,
            )
        } else {
            ", linear in m\n\x20                                       between them".to_string()
        };
        println!(
            "  merge ms                               MEASURED at THIS rate: {measured}, \
             300 epochs{beyond}. Away from this rate: the \
             analytic shape calibrated to the measured {:.1} ms at the 65,536-entry fill.",
            MERGE_ANCHOR.ms,
        );
    }
    println!(
        "  m <= {DEPLOYABLE_M_CEILING}                                  every cell is \
         deployable: bit positions are u32, the Elias-Fano universe is a u64 that is\n\
         \x20                                       never written, so m = 32 compresses \
         and persists in the same blob format as every\n\
         \x20                                       smaller m. m = 33 would be the format \
         change (u64 positions) and is refused."
    );
    println!(
        "  bkt, lookup, monitor KiB               MODEL over the crate's serialized \
         layouts, VALIDATED against measured per-bucket bytes at\n\
         \x20                                       m = 20 / 22 / 24 — 648 / 614 / 683 B, \
         reproduced to 4% / 2% / 1%. The model is kept rather than the\n\
         \x20                                       measurements because a bucket's cost \
         moves with the filter LOAD as well as with m, and those three\n\
         \x20                                       points are at one window. The measured \
         grid cells check it at each cell's own m and load (spec §10).{}",
        if MEASURED_BUCKET_BYTES.is_empty() {
            ""
        } else {
            " Per-bucket bytes now come from the measured table."
        }
    );
    println!(
        "  lookup KiB: own-bucket tail            MODEL (measured 3-10 KB at the 23,000 \
         grid cells, spec §10): a lookup's\n\
         \x20                                       \
         label is present at its own entry, so its bucket costs a descent\n\
         \x20                                       along the entry's path (log2 L straddling \
         nodes, half their siblings covers, half openings with\n\
         \x20                                       the FP term at each one's load), blended \
         with the open-bucket walk for ages inside one window.\n\
         \x20                                       Monitors pay it with probability {:.1}% \
         (an earlier entry of the identity in since's bucket).",
        100.0 * cli.monitor_earlier_entry_prob,
    );
    println!(
        "  lkp/mon vfy ms                         MEASURED: {VRF_VERIFY_MS_PER_LABEL} ms \
         per ECVRF proof — one per bucket covered, a lookup's own included —\n\
         \x20                                       which is 97-100% of the whole \
         verification and is FLAT in m. Bytes cost a reader {VERIFY_MS_PER_KB} ms/KB on top."
    );
    println!(
        "  store GB                               from `fmn_capacity`'s own model at \
         2^31 entries and this rate. CONTEXT ONLY: two thirds of it is the\n\
         \x20                                       SERVING tier policy, which this grid \
         does not vary and the proof-generation experiment owns."
    );
    println!(
        "  flat now/max/avg MB                    MODEL, same occupancy formula and the same \
         `packed_bloom_bytes` per peak, summed over the MMR's peaks. It is the\n\
         \x20                                       fair baseline (best packing); the archived \
         flat auditor kept u32 index lists at 4 B per set bit, which is\n\
         \x20                                       ~4 GB per near-saturated peak at m = 30 \
         and grows with the forest — an implementation, not the design."
    );
    println!(
        "  Proof-GENERATION time is NOT here: it depends on the server's serving \
         knobs and is a separate experiment."
    );

    // ---- CSV ----
    if let Some(parent) = std::path::Path::new(&cli.csv).parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = File::create(&cli.csv)?;
    writeln!(
        f,
        "window_epochs,m,window_days,rate,k,lam,entries_per_bucket,load,fp,\
         state_max_bytes,state_avg_bytes,held_running_filter_bytes,carry_transient_bytes,\
         merkleize_ms,merge_ms,pack_ms,auditor_ms,duty_cycle,\
         days,buckets_covered,bucket_bytes,lookup_bytes,lookup_verify_ms,\
         monitor_bytes,monitor_verify_ms,store_gb_2p31,\
         flat_now_bytes,flat_max_bytes,flat_avg_bytes"
    )?;
    for &cell in &cells {
        let a = auditor_cost(cell, &cli);
        let flat = flat_auditor_state(n_leaves, cli.rate, cell.m, cli.k);
        let entries = cell.window_epochs as f64 * cli.rate;
        let per_bucket =
            measured_bucket_bytes(cell.m).unwrap_or_else(|| bucket_bytes(cell, &cli));
        for &d in &ages {
            let p = proof_sizes(cell, &cli, &s, d);
            writeln!(
                f,
                "{},{},{:.3},{},{},{},{:.0},{:.6},{:.6},{:.0},{:.0},{:.0},{:.0},\
                 {:.3},{:.3},{:.3},{:.3},{:.6},{},{:.0},{:.1},{:.1},{:.3},{:.1},{:.3},{},\
                 {:.0},{:.0},{:.0}",
                cell.window_epochs,
                cell.m,
                cell.window_epochs as f64 * cli.epoch_secs / 86_400.0,
                cli.rate,
                cli.k,
                cli.lam,
                entries,
                load(entries, cell.m, cli.k),
                fp_rate(entries, cell.m, cli.k),
                a.state_max_bytes,
                a.state_avg_bytes,
                a.held_running_filter_bytes,
                a.carry_transient_bytes,
                a.merkleize_ms,
                a.merge_ms,
                a.pack_ms,
                a.total_ms(),
                a.duty_cycle(cli.epoch_secs),
                d,
                p.buckets_covered,
                per_bucket,
                p.lookup_bytes,
                verify_ms(p.lookup_bytes, p.lookup_vrfs, 1.0),
                p.monitor_bytes,
                verify_ms(p.monitor_bytes, p.monitor_vrfs, 0.0),
                opt(store_gb(cell, cli.rate), 1),
                flat.now_bytes,
                flat.max_bytes,
                flat.avg_bytes,
            )?;
        }
    }
    eprintln!("\nCSV written to {}", cli.csv);
    Ok(())
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use merkle_bloom::bloom::SimpleBloom;

    fn cli_default() -> Cli {
        Cli::parse_from(["tradeoff_grid"])
    }

    /// A CLI as `main` would see it after `--preset <name>`.
    fn cli_preset(name: &str) -> Cli {
        let mut cli = Cli::parse_from(["tradeoff_grid", "--preset", name]);
        cli.apply_preset();
        cli
    }

    /// Each preset sets exactly its rate and cell string, and the Feb-2026
    /// one IS the default — one copy of the nine cells.
    #[test]
    fn presets_set_rate_and_cells() {
        for (name, p, rate, cells) in [
            ("feb2026", Preset::Feb2026, 10_500.0, FEB2026_CELLS),
            (
                "rate23000",
                Preset::Rate23000,
                23_000.0,
                "4096:29,4096:30,4096:31,8192:30,8192:31,8192:32,16384:30,16384:31,16384:32,32768:32",
            ),
            (
                "rate44700",
                Preset::Rate44700,
                44_700.0,
                "2048:29,2048:30,2048:31,4096:30,4096:31,4096:32,8192:30,8192:31,8192:32,16384:32",
            ),
        ] {
            let cli = cli_preset(name);
            assert_eq!(cli.preset, Some(p));
            assert_eq!(cli.rate, rate, "{name}");
            assert_eq!(cli.cells, cells, "{name}");
        }
        let default = cli_default();
        let feb = cli_preset("feb2026");
        assert_eq!(feb.rate, default.rate);
        assert_eq!(feb.cells, default.cells);
        // A preset fixes both knobs, so naming either alongside it is refused.
        assert!(Cli::try_parse_from(["tradeoff_grid", "--preset", "rate23000", "--rate", "1"]).is_err());
        assert!(Cli::try_parse_from(["tradeoff_grid", "--preset", "rate23000", "--cells", "8192:30"]).is_err());
    }

    /// Every preset parses under the position-width ceiling and reaches it.
    #[test]
    fn candidate_cells_fit_the_position_width() {
        for (name, n, at_32) in [("feb2026", 9usize, 2usize), ("rate23000", 10, 3), ("rate44700", 10, 3)] {
            let cells = parse_cells(&cli_preset(name).cells);
            assert_eq!(cells.len(), n, "{name}");
            assert_eq!(cells.iter().map(|c| c.m).max(), Some(32), "{name}");
            assert_eq!(cells.iter().filter(|c| c.m == 32).count(), at_32, "{name}");
        }
    }

    /// The 2026 presets are the Feb pattern shifted down one / two windows:
    /// rows of three at `d` / `d/2` / `d/4` of bits drawn, the last row one
    /// step heavier (`2d` / `d` / `d/2`), and a tenth cell at `d`. The Feb
    /// grid's `d` is 32%; 23,000's is 35.1% and 44,700's 34.1%, because
    /// 23,000 is 9.5% over a clean doubling of 10,500 (21,000) and 44,700 is
    /// 6.4% over a quadrupling (42,000) — the same cells, slightly fuller.
    #[test]
    fn the_shifted_grids_keep_the_draw_pattern() {
        // (preset, d, FP at the first row's three cells and at the heavy
        // row's first cell — the 24.5-25.4% one).
        for (name, d, fps) in [
            ("rate23000", 0.351, [0.088, 0.026, 0.0071, 0.254]),
            ("rate44700", 0.342, [0.084, 0.025, 0.0067, 0.245]),
        ] {
            let cli = cli_preset(name);
            let cells = parse_cells(&cli.cells);
            let draw = |c: &Cell| 2.0 * (c.window_epochs as f64 * cli.rate) / (1u64 << c.m) as f64;
            for (row, want) in cells[..9].chunks(3).zip([
                [d, d / 2.0, d / 4.0],
                [d, d / 2.0, d / 4.0],
                [2.0 * d, d, d / 2.0],
            ]) {
                for (c, w) in row.iter().zip(want) {
                    let got = draw(c);
                    assert!(
                        (got / w - 1.0).abs() < 0.02,
                        "{name}: window {} m={}: draw {got:.4}, expected {w}",
                        c.window_epochs, c.m,
                    );
                }
            }
            let tenth = draw(&cells[9]);
            assert!((tenth / d - 1.0).abs() < 0.02, "{name}: tenth cell draw {tenth:.4}");
            let fp = |c: Cell| fp_rate(c.window_epochs as f64 * cli.rate, c.m, cli.k);
            for (cell, want, tol) in [
                (cells[0], fps[0], 0.002),
                (cells[1], fps[1], 0.002),
                (cells[2], fps[2], 0.002),
                (cells[6], fps[3], 0.003),
            ] {
                let got = fp(cell);
                assert!(
                    (got - want).abs() < tol,
                    "{name}: window {} m={}: FP {got:.4}, expected {want}",
                    cell.window_epochs, cell.m,
                );
            }
        }
    }

    /// The store column is keyed by rate: a cell's size at one rate is never
    /// printed for another (the bug this replaced), and the m = 32 cells that
    /// used to print "—" now have rows.
    #[test]
    fn store_gb_is_keyed_by_rate() {
        let c = Cell { window_epochs: 8192, m: 30 };
        assert_eq!(store_gb(c, 10_500.0), Some(376.4));
        assert_eq!(store_gb(c, 23_000.0), Some(285.7));
        assert_eq!(store_gb(c, 65_536.0), None);
        assert_eq!(store_gb(Cell { window_epochs: 16384, m: 32 }, 10_500.0), Some(869.4));
        // Every preset cell has a row at its own rate.
        for name in ["feb2026", "rate23000", "rate44700"] {
            let cli = cli_preset(name);
            for c in parse_cells(&cli.cells) {
                assert!(store_gb(c, cli.rate).is_some(), "{name}: {c:?} has no store row");
            }
        }
    }

    /// The nine default cells are the ones the paper's table has: three
    /// windows at three filter loads each, and every one inside `m <= 32`.
    #[test]
    fn the_default_cells_are_the_grid() {
        let cli = cli_default();
        let cells = parse_cells(&cli.cells);
        assert_eq!(cells.len(), 9);
        for (i, want_days) in [(0usize, 2.84), (3, 5.69), (6, 11.38)] {
            let d = cells[i].window_epochs as f64 * cli.epoch_secs / 86_400.0;
            assert!(
                (d - want_days).abs() < 0.01,
                "cell {i} window is {d:.2} days, expected {want_days}",
            );
        }
        // The first two windows run the same three filter loads — 32 / 16 / 8
        // percent of bits DRAWN at close — which is what makes their rows
        // comparable. The 11.4-day row cannot: at 3.4e8 entries per bucket its
        // cheap end would need m = 33, and 32 is a hard ceiling (bit positions
        // are u32), so its three loads are 64 / 32 / 16 and its cheapest
        // option is a 22% FP rate at m = 30. That asymmetry IS a finding of
        // the grid, so it is pinned.
        let draw_fraction = |c: &Cell| {
            2.0 * (c.window_epochs as f64 * cli.rate) / (1u64 << c.m) as f64
        };
        for (row, want) in cells.chunks(3).zip([
            [0.32, 0.16, 0.08],
            [0.32, 0.16, 0.08],
            [0.64, 0.32, 0.16],
        ]) {
            for (c, w) in row.iter().zip(want) {
                let got = draw_fraction(c);
                assert!(
                    (got / w - 1.0).abs() < 0.02,
                    "window {} at m={}: draw fraction {got:.3}, expected {w}",
                    c.window_epochs, c.m,
                );
            }
        }
        // The table's FP figures, which the occupancy model must give back:
        // 7.5 / 2.2 / 0.6 percent at 2.8 days, and 22% at the 11.4-day row's
        // cheap end.
        for (cell, want_fp) in [
            (cells[0], 0.075),
            (cells[1], 0.022),
            (cells[2], 0.006),
            (cells[6], 0.224),
        ] {
            let got = fp_rate(cell.window_epochs as f64 * cli.rate, cell.m, cli.k);
            assert!(
                (got - want_fp).abs() < 0.002,
                "window {} at m={}: FP {:.3} vs the table's {want_fp}",
                cell.window_epochs, cell.m, got,
            );
        }
        // m = 32 is the position-width ceiling, and the grid reaches it.
        assert!(cells.iter().all(|c| c.m <= 32));
        assert!(cells.iter().any(|c| c.m == 32));
    }

    /// Every cell of the grid is deployable: the ceiling is the u32 bit
    /// position, m = 32 sits exactly on it, and the two cells there compress
    /// and persist like any other. (Until the Elias-Fano universe was widened
    /// to u64 this was 31 and those two cells were flagged as a format change
    /// away.)
    #[test]
    fn every_grid_cell_is_within_the_position_width() {
        assert_eq!(DEPLOYABLE_M_CEILING, 32);
        let cells = parse_cells(&cli_default().cells);
        assert!(cells.iter().all(|c| c.m <= DEPLOYABLE_M_CEILING));
        assert_eq!(cells.iter().filter(|c| c.m == 32).count(), 2);
    }

    /// A cell above the ceiling is refused where the cells are parsed, with
    /// the reason, rather than modelled as if it could exist.
    #[test]
    #[should_panic(expected = "bit positions are u32")]
    fn a_cell_above_the_position_width_is_refused() {
        let _ = parse_cells("32768:33");
    }

    /// The auditor-state column has to reproduce what was MEASURED, root by
    /// root: 5.2 / 9.4 / 17 / 29 MB for the roots of 32 / 64 / 128 / 256
    /// leaves at m = 30 and a 65,536-entry fill. Within 3%, in the
    /// measurement's own decimal MB (its 5.2 MB is 4.99 MiB — the units have to match or the
    /// model looks 4% low at every row).
    #[test]
    fn packed_lists_reproduce_the_measured_auditor_state() {
        for (leaves, want_mb) in [(32.0, 5.2), (64.0, 9.4), (128.0, 17.0), (256.0, 29.0)] {
            let n = set_bits(leaves * 65_536.0, 30, 2);
            let got = mb(packed_bloom_bytes(n.round() as usize, 30) as f64);
            assert!(
                (got / want_mb - 1.0).abs() < 0.03,
                "{leaves}-leaf root: model {got:.2} MB vs measured {want_mb} MB",
            );
        }
    }

    /// The two ends of the auditor's memory, as measured at the operating
    /// point: ~194 MB of packed lists for the eleven roots covering 2047
    /// leaves — the necessary state — plus the 134 MB running filter the
    /// crate's auditor chooses to hold.
    #[test]
    fn necessary_state_reproduces_the_measured_operating_point() {
        let cli = Cli::parse_from(["tradeoff_grid", "--rate", "65536"]);
        let a = auditor_cost(Cell { window_epochs: 2048, m: 30 }, &cli);
        assert!(
            (mb(a.state_max_bytes) / 194.0 - 1.0).abs() < 0.03,
            "state {:.0} MB vs measured 194 MB",
            mb(a.state_max_bytes),
        );
        assert!(
            (mb(a.held_running_filter_bytes) - 134.0).abs() < 1.0,
            "the held running filter is 2^30/8 = 134 MB, got {:.1}",
            mb(a.held_running_filter_bytes),
        );
    }

    /// The average state is half the worst case: each in-bucket root of
    /// `2^j` leaves exists exactly when bit `j` of the open bucket's length
    /// is set, which is half the time. And the state in units of one dense
    /// filter is fixed by the load at close, not by m: 1.73 at every
    /// 27.4%-load cell, 2.73 at 47.3%, 1.04 at 14.8%. And not by the rate
    /// either: within each 2026 preset the same multiple holds at every m for
    /// the same draw fraction — 1.84 at 35.1% drawn, 1.10 at 17.6%, 0.64 at
    /// 8.8%, 2.84 at 70.2% at 23,000; 1.80 / 1.08 / 0.63 / 2.80 at 44,700's
    /// slightly lighter 34.1 / 17.1 / 8.5 / 68.3%.
    #[test]
    fn necessary_state_is_half_on_average_and_fixed_by_load() {
        let cli = cli_default();
        let a = auditor_cost(Cell { window_epochs: 8192, m: 30 }, &cli);
        assert!((a.state_avg_bytes - a.state_max_bytes / 2.0).abs() < 1.0);
        for (cells, want) in [
            (vec![(8192u64, 29u32), (16384, 30), (32768, 31)], 1.73),
            (vec![(32768, 30)], 2.73),
            (vec![(8192, 30), (16384, 31), (32768, 32)], 1.04),
        ] {
            for (w, m) in cells {
                let a = auditor_cost(Cell { window_epochs: w, m }, &cli);
                let x = a.state_max_bytes / ((1u64 << m) / 8) as f64;
                assert!((x / want - 1.0).abs() < 0.02, "window {w} m={m}: {x:.2} x 2^m/8");
            }
        }
        for (name, table) in [
            ("rate23000", [(0.351, 1.84), (0.1755, 1.10), (0.0878, 0.64), (0.702, 2.84)]),
            ("rate44700", [(0.342, 1.80), (0.171, 1.08), (0.0855, 0.63), (0.684, 2.80)]),
        ] {
            let cli = cli_preset(name);
            for c in parse_cells(&cli.cells) {
                let draw = 2.0 * c.window_epochs as f64 * cli.rate / (1u64 << c.m) as f64;
                let want = table
                    .into_iter()
                    .find(|&(d, _)| (draw / d - 1.0).abs() < 0.02)
                    .unwrap_or_else(|| panic!("{name}: {c:?} draws {draw:.4}, not on the pattern"))
                    .1;
                let x = auditor_cost(c, &cli).state_max_bytes / ((1u64 << c.m) / 8) as f64;
                assert!(
                    (x / want - 1.0).abs() < 0.02,
                    "{name}: window {} m={}: {x:.2} x 2^m/8, expected {want}",
                    c.window_epochs, c.m,
                );
            }
        }
    }

    /// Without bucket closing the retained state is bounded by the band of
    /// half-full peaks — about 5.2 raw filters at the worst moment and 2.8 on
    /// average — and does not grow with the forest once its top peaks are
    /// saturated. Pinned at the grid's m values and at two forest sizes,
    /// against the closed-form multiples the paper quotes — the bound at all
    /// three preset rates, since it does not depend on the rate.
    #[test]
    fn flat_auditor_state_is_a_bounded_multiple_of_the_filter() {
        for name in ["feb2026", "rate23000", "rate44700"] {
            let cli = cli_preset(name);
            let leaves = |log2_entries: u32| ((1u64 << log2_entries) as f64 / cli.rate).ceil() as u64;
            for m in 28u32..=32 {
                let raw = ((1u64 << m) / 8) as f64;
                // 2^36 entries: every peak in the band is saturated above it.
                let big = flat_auditor_state(leaves(36), cli.rate, m, cli.k);
                let max_x = big.max_bytes / raw;
                let avg_x = big.avg_bytes / raw;
                assert!((4.8..=5.6).contains(&max_x), "{name} m={m}: max is {max_x:.2} x 2^m/8");
                assert!((2.5..=3.1).contains(&avg_x), "{name} m={m}: avg is {avg_x:.2} x 2^m/8");
                assert!(big.now_bytes <= big.max_bytes + 1.0);
                assert!(big.avg_bytes <= big.max_bytes);
                // Bounded: doubling the forest twice more changes nothing.
                let bigger = flat_auditor_state(leaves(38), cli.rate, m, cli.k);
                assert!((bigger.max_bytes / big.max_bytes - 1.0).abs() < 0.01, "{name} m={m}");
            }
        }
        // At each 2026 preset's first window — its ~8.5% / 2.5% / 0.7% FP row
        // — the necessary state is 1.84 / 1.10 / 0.64 filters at 23,000 and
        // 1.80 / 1.08 / 0.63 at 44,700, and the flat design's worst case is
        // still ~3x the diagonal cell's (2.84x / 2.91x).
        for (name, wants) in [("rate23000", [1.84, 1.10, 0.64]), ("rate44700", [1.80, 1.08, 0.63])] {
            let cli = cli_preset(name);
            let leaves = |log2_entries: u32| ((1u64 << log2_entries) as f64 / cli.rate).ceil() as u64;
            let cells = parse_cells(&cli.cells);
            for (c, want) in cells[..3].iter().zip(wants) {
                let raw = ((1u64 << c.m) / 8) as f64;
                let b = auditor_cost(*c, &cli);
                let bucket_x = b.state_max_bytes / raw;
                assert!(
                    (bucket_x / want - 1.0).abs() < 0.03,
                    "{name} m={}: state is {bucket_x:.2} x 2^m/8",
                    c.m,
                );
                let f = flat_auditor_state(leaves(36), cli.rate, c.m, cli.k);
                let ratio = f.max_bytes / b.state_max_bytes;
                assert!(ratio >= 2.8, "{name} m={}: flat max is {ratio:.2}x the state", c.m);
            }
        }
        let cli = cli_default();
        let leaves = |log2_entries: u32| ((1u64 << log2_entries) as f64 / cli.rate).ceil() as u64;
        // The bucket design's necessary state at the 2.8-day window shrinks
        // with m at a fixed window — 1.73 / 1.04 / 0.60 filters at the grid's
        // m = 29 / 30 / 31 — against the flat design's 5.2: a third to a
        // ninth of the memory at the same m.
        for (m, want) in [(29u32, 1.73), (30, 1.04), (31, 0.60)] {
            let raw = ((1u64 << m) / 8) as f64;
            let b = auditor_cost(Cell { window_epochs: 8192, m }, &cli);
            let bucket_x = b.state_max_bytes / raw;
            assert!((bucket_x / want - 1.0).abs() < 0.03, "m={m}: state is {bucket_x:.2} x 2^m/8");
            let f = flat_auditor_state(leaves(36), cli.rate, m, cli.k);
            assert!(f.max_bytes / b.state_max_bytes > 2.9, "m={m}: the cut keeps at most a third");
        }
        // The paper's m = 30 numbers, decimal MB: max ~700, avg ~350.
        let f = flat_auditor_state(leaves(34), cli.rate, 30, cli.k);
        assert!((mb(f.max_bytes) / 700.0 - 1.0).abs() < 0.03, "max {:.0} MB", mb(f.max_bytes));
        assert!((mb(f.avg_bytes) / 350.0 - 1.0).abs() < 0.03, "avg {:.0} MB", mb(f.avg_bytes));
        // A saturated peak is nearly free: that is what bounds the sum.
        let saturated = packed_bloom_bytes(set_bits(cli.rate * 2f64.powi(20), 30, 2).round() as usize, 30);
        assert!(saturated < 1 << 20, "a 100%-load peak packed to {saturated} bytes");
    }

    /// The time column has to reproduce what was measured, at both fills that
    /// were measured — that is what "anchored" and "calibrated" have to mean.
    #[test]
    fn auditor_time_reproduces_the_measured_phases() {
        // The 65,536-entry fill, where the merge is the calibrated shape and
        // the merkleize is the measured line (276 ms, 2% off the 270.7
        // measured in a live process).
        let old = Cli::parse_from(["tradeoff_grid", "--rate", "65536"]);
        let a = auditor_cost(Cell { window_epochs: 2048, m: 30 }, &old);
        assert!((a.merkleize_ms - 276.0).abs() < 0.1);
        assert!((a.merge_ms - 171.3).abs() < 0.1, "merge {:.1}", a.merge_ms);

        // The grid's own fill, measured at m = 30 and 31.
        let grid = cli_default();
        for (m, want_merge, want_merkle) in [(30u32, 50.7, 276.0), (31, 61.1, 552.0)] {
            let a = auditor_cost(Cell { window_epochs: 16_384, m }, &grid);
            assert!(
                (a.merge_ms - want_merge).abs() < 0.1,
                "m={m}: merge {:.1}, measured {want_merge}",
                a.merge_ms,
            );
            assert!((a.merkleize_ms - want_merkle).abs() < 0.1);
        }
        // And the total at the grid's operating cells, which is the number the
        // duty-cycle column turns into a percentage: 327 ms at m = 30 against
        // 30-second epochs is ~1%.
        let a = auditor_cost(Cell { window_epochs: 16_384, m: 30 }, &grid);
        assert!((a.total_ms() - 327.2).abs() < 1.0, "total {:.1}", a.total_ms());
        assert!(a.duty_cycle(grid.epoch_secs) < 0.02);

        // Today's rate, measured at m = 30, 31 and 32 — the merge is what was
        // measured at every window, and m = 29 is the line one step below.
        let today = cli_preset("rate23000");
        for (m, want_merge) in [(29u32, 62.6), (30, 85.1), (31, 107.6), (32, 130.9)] {
            for window_epochs in [4096u64, 16_384] {
                let a = auditor_cost(Cell { window_epochs, m }, &today);
                assert!(
                    (a.merge_ms - want_merge).abs() < 0.1,
                    "23,000 m={m}: merge {:.2}, measured {want_merge}",
                    a.merge_ms,
                );
            }
        }
        // The rebuild's cell (5.7 d, m = 31): 552 + 107.6 + 1.1 ms of pack.
        let a = auditor_cost(Cell { window_epochs: 16_384, m: 31 }, &today);
        assert!((a.total_ms() - 660.7).abs() < 1.0, "total {:.1}", a.total_ms());
    }

    /// The merkleize line is what was measured: one hash per 256-bit chunk,
    /// 65.8 ns each, so it doubles with every unit of m.
    #[test]
    fn the_merkleize_line_doubles_with_m() {
        for m in 28u32..32 {
            let ratio = merkleize_ms(m + 1) / merkleize_ms(m);
            assert!(
                (ratio - 2.0).abs() < 0.01,
                "m {m} -> {}: ratio {ratio:.3}, expected 2",
                m + 1,
            );
        }
        // 65.8 ns per chunk, from the measurement.
        for &(m, ms) in MERKLEIZE_ANCHORS {
            let ns = ms * 1e6 / ((1u64 << m) / 256) as f64;
            assert!((ns - 65.8).abs() < 1.0, "m={m}: {ns:.1} ns/chunk");
        }
    }

    /// The per-bucket opening is modelled as a full-height Bloom zero proof.
    /// Checked against a REAL one, built at the grid's own filter loads — if
    /// this drifts, either the wire format moved or the density assumption
    /// (no uniform collapse at 8-32% load) stopped holding.
    #[test]
    fn the_bucket_opening_model_matches_a_real_zero_proof() {
        let lam = 256u32;
        for m in [20u32, 22, 24] {
            for draw_fraction in [0.08, 0.16, 0.32] {
                let universe = 1u64 << m;
                let mut bloom = SimpleBloom::new(m, 2, lam);
                // Draw bits until the filter is at this load, deterministically.
                let draws = (draw_fraction * universe as f64) as u64;
                for i in 0..draws {
                    let h = blake3::hash(&i.to_be_bytes());
                    let idx = (u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap())
                        % universe) as usize;
                    bloom.bits[idx / 8] |= 1 << (idx % 8);
                }
                // A label with at least one zero bit — which at these loads is
                // almost every label.
                let mut found = None;
                for t in 0u64..64 {
                    let key = blake3::hash(&(t | 0xdead_0000_0000_0000).to_be_bytes());
                    if let Some(zp) = bloom.check_and_prove_zero(&key.as_bytes()[..16]) {
                        found = Some(zp.serialize().len());
                        break;
                    }
                }
                let real = found.expect("a label with a zero bit at this load");
                let model = zero_proof_bytes(m, lam);
                assert_eq!(
                    model, real,
                    "zero-proof model {model} B vs real {real} B at m={m}, \
                     {:.0}% of bits drawn",
                    draw_fraction * 100.0,
                );
            }
        }
    }

    /// The per-bucket model against the MEASUREMENTS, at the three points
    /// the laptop suites cover.
    ///
    /// `grid_laptop_m{20,22,24}.json`: 2^20 entries in 10,500-entry leaves
    /// (100 leaves) over 16-leaf buckets, so a bucket holds 168,000 entries
    /// and the filter load falls from 27% at m = 20 to 2% at m = 24. The slope
    /// of monitor bytes against buckets covered is 648 / 614 /
    /// 683 B — NOT monotone in m, because a unit of m adds a 33-byte sibling
    /// and removes false-positive descents, and between 20 and 22 those
    /// cancel. A model that carries only one of the two terms cannot
    /// reproduce that, which is why this test exists.
    #[test]
    fn the_bucket_model_reproduces_the_laptop_measurements() {
        // The laptop suites' own shape: 16-leaf buckets at 10,500 entries per
        // leaf — the fill the measurement was taken at, named rather than
        // inherited from the default.
        let cli = Cli::parse_from(["tradeoff_grid", "--rate", "10500"]);
        for (m, measured) in [(20u32, 648.0), (22, 614.0), (24, 683.0)] {
            let got = bucket_bytes(Cell { window_epochs: 16, m }, &cli);
            assert!(
                (got / measured - 1.0).abs() < 0.05,
                "m={m}: model {got:.0} B per bucket vs measured {measured} B",
            );
        }
        // And the non-monotonicity itself, which is the interesting part.
        let at20 = bucket_bytes(Cell { window_epochs: 16, m: 20 }, &cli);
        let at22 = bucket_bytes(Cell { window_epochs: 16, m: 22 }, &cli);
        let at24 = bucket_bytes(Cell { window_epochs: 16, m: 24 }, &cli);
        assert!(at22 <= at20 * 1.02, "the FP saving should offset two siblings");
        assert!(at24 > at22, "with FP gone, only the path length is left");
    }

    /// Verification is ECVRF-bound, as measured at fifteen points:
    /// 0.0705 ms per proof, 97-100% of the total, flat in m. The model must
    /// reproduce the measured totals — and must NOT turn into a
    /// bytes-proportional model, which would make a larger `m` look slower
    /// when measurement says it is not.
    #[test]
    fn verification_is_ecvrf_bound_as_measured() {
        // The monitor at m = 20, the measured (labels, bytes, ms) rows — one label per bucket, as a bucketed monitor has.
        for (labels, bytes, measured) in [
            (1.0, 594.0, 0.072),
            (2.0, 1181.0, 0.140),
            (3.0, 1670.0, 0.206),
            (5.0, 3224.0, 0.353),
            (7.0, 4554.0, 0.495),
        ] {
            let got = verify_ms(bytes, labels, 0.0);
            assert!(
                (got - measured).abs() < 0.01,
                "{labels} buckets: model {got:.3} ms vs measured {measured} ms",
            );
        }
        // Flat in m: the same seven buckets at m = 24 cost 5% more bytes and
        // the same time, to within the byte term's 3%.
        let at20 = verify_ms(4554.0, 7.0, 0.0);
        let at24 = verify_ms(4780.0, 7.0, 0.0);
        assert!((at24 / at20 - 1.0).abs() < 0.01, "verification must not track m");
    }

    /// Absence grows with the number of buckets covered and with nothing
    /// else: that is the claim the whole scheme exists to make, so the
    /// predictor had better say it.
    #[test]
    fn absence_grows_per_bucket_and_not_per_epoch() {
        let cli = cli_default();
        let s = shape(&cli);
        let cell = Cell { window_epochs: 16_384, m: 31 };
        let per_bucket = bucket_bytes(cell, &cli);
        let epochs_per_day = 86_400.0 / cli.epoch_secs;
        let window_days = cell.window_epochs as f64 / epochs_per_day;

        // Two ages inside the SAME bucket cost the same.
        let a = proof_sizes(cell, &cli, &s, 0.1);
        let b = proof_sizes(cell, &cli, &s, window_days * 0.9);
        assert_eq!(a.buckets_covered, b.buckets_covered);
        assert!((a.monitor_bytes - b.monitor_bytes).abs() < 1.0);

        // One window later costs one bucket more, to within the descent term.
        let c = proof_sizes(cell, &cli, &s, window_days * 1.1);
        assert_eq!(c.buckets_covered, a.buckets_covered + 1.0);
        let step = c.monitor_bytes - a.monitor_bytes;
        assert!(
            (step / per_bucket - 1.0).abs() < 0.05,
            "one more bucket cost {step:.0} B, per-bucket model is {per_bucket:.0} B",
        );
    }

    /// The m-dependence of a bucket opening, which is why the "0.68 KB per
    /// bucket" measured at m = 20 must not be quoted at m = 30: one
    /// opening carries `m - log2(lam)` siblings, so each unit of `m` adds
    /// exactly one 33-byte step.
    ///
    /// The TOTAL per covered bucket does not follow it monotonically, and
    /// that is a result worth stating: a larger `m` buys a much smaller FP
    /// rate, and the descents it saves outweigh the extra sibling. At the
    /// 5.7-day window the total FALLS from m = 30 to m = 31 even though the
    /// opening grows.
    #[test]
    fn per_bucket_opening_rises_with_m_but_the_total_need_not() {
        let cli = cli_default();
        for m in 20u32..32 {
            assert_eq!(
                zero_proof_bytes(m + 1, cli.lam) - zero_proof_bytes(m, cli.lam),
                CHUNK_PROOF_PATH_STEP,
                "one unit of m must add exactly one sibling step",
            );
        }
        let cell30 = Cell { window_epochs: 16_384, m: 30 };
        let cell31 = Cell { window_epochs: 16_384, m: 31 };
        let at30 = bucket_bytes(cell30, &cli);
        let at31 = bucket_bytes(cell31, &cli);
        assert!(
            at30 > 700.0,
            "a bucket opening at m = 30 is about 1 KB, got {at30:.0} B",
        );
        assert!(
            at31 < at30,
            "m = 31 saves more in FP descents ({:.1}% vs {:.1}%) than the extra \
             sibling costs: {at31:.0} B vs {at30:.0} B",
            100.0 * fp_rate(cell31.window_epochs as f64 * cli.rate, 31, cli.k),
            100.0 * fp_rate(cell30.window_epochs as f64 * cli.rate, 30, cli.k),
        );
        // And with the FP term removed, it is the pure sibling slope again.
        let opening = |m: u32| (TAG + 1 + zero_proof_bytes(m, cli.lam) + HASH) as f64;
        assert_eq!(opening(31) - opening(30), CHUNK_PROOF_PATH_STEP as f64);
    }

    /// A lookup's own bucket is a descent, not an opening: the label is
    /// present at the entry, so `[p + 1, end of w)` is covered along `p`'s
    /// path. The first-order formula at m = 30, L = 16384 is ≈ 6.3 KB
    /// (`b·33 + (b/2)·65 + (b/2)·770`); the model adds the per-token tag and
    /// inner hash and the FP terms, and must land within 10% of it. An entry still in
    /// the open bucket a few leaves back walks only a small tree.
    #[test]
    fn the_lookup_tail_is_a_descent_of_about_the_plans_size() {
        let cli = cli_default();
        let cell = Cell { window_epochs: 16_384, m: 30 };
        let b = 14.0;
        let plan = b * 33.0 + (b / 2.0) * 65.0 + (b / 2.0) * zero_proof_bytes(30, cli.lam) as f64;
        let closed = tail_bytes_closed(cell, &cli);
        assert!(
            (closed / plan - 1.0).abs() < 0.10,
            "closed tail {closed:.0} B vs the formula's {plan:.0} B",
        );
        // It costs several openings, not the single opening a later
        // (whole) bucket costs.
        assert!(closed > 6.0 * bucket_bytes(cell, &cli));
        // Inside the open bucket, young entries walk a small tree.
        assert!(tail_bytes_open(cell, &cli, 4.0) < closed / 3.0);
        assert!(tail_bytes(cell, &cli, 4.0) < tail_bytes(cell, &cli, 16_000.0));
        assert_eq!(tail_bytes(cell, &cli, 16_384.0), closed);
    }

    /// One ECVRF proof per bucket covered, the lookup's own riding with its
    /// membership; a monitor that has to descend past the owner's earlier
    /// entry costs bytes, never verification time.
    #[test]
    fn bucketed_proofs_carry_one_vrf_per_bucket() {
        let cli = cli_default();
        let s = shape(&cli);
        for &(window, m) in &[(8192u64, 29u32), (16_384, 30), (32_768, 31)] {
            let cell = Cell { window_epochs: window, m };
            for days in [1.0, 30.0, 365.0] {
                let p = proof_sizes(cell, &cli, &s, days);
                assert_eq!(p.lookup_vrfs, p.buckets_covered);
                assert_eq!(p.monitor_vrfs, p.buckets_covered);
            }
            let mut never = cli_default();
            never.monitor_earlier_entry_prob = 0.0;
            let mut always = cli_default();
            always.monitor_earlier_entry_prob = 1.0;
            let lo = proof_sizes(cell, &never, &s, 30.0);
            let hi = proof_sizes(cell, &always, &s, 30.0);
            assert!(hi.monitor_bytes > lo.monitor_bytes);
            assert_eq!(hi.monitor_vrfs, lo.monitor_vrfs);
        }
    }
}
