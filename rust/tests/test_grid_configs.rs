//! The tradeoff grid's full-size cells, checked without running them.
//!
//! The suites under `src/bin/grid/` — the nine Feb-2026 cells at the top
//! level, ten at today's measured rate in `rate23000/` and ten at its upper
//! bound in `rate44700/` — are hours of large-machine time each, and the failure modes that
//! matter are all visible in the JSON: a window that is not a power of two,
//! an `m` past what the codebase can store, a head that lands on a bucket
//! boundary (which silently stops exercising the running filter — §8.3 of
//! `docs/virtual_bench_bucketed_spec.md`), a cap that would slice a batch
//! into several leaves and get the commit refused, a rate that is not the
//! directory's, or an output path pointing somewhere it should not.
//!
//! So this test reads them as data and checks what the grid fixes: the rate,
//! the cap, the windows, the m values, the sizes, the ladder, the proof types
//! and the output paths, per rate directory. It is the other half of the
//! laptop smokes.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Every field this test looks at. Deliberately its own, minimal shape rather
/// than `virtual_bench`'s `SuiteConfig`: a bin's types are not importable from
/// a test, and a second reading of the same file is worth something anyway.
#[derive(Debug, serde::Deserialize)]
struct Cfg {
    csv: String,
    suites: Vec<Suite>,
}

#[derive(Debug, serde::Deserialize)]
struct Suite {
    name: String,
    sizes: Vec<String>,
    m: Vec<u32>,
    k: Vec<u32>,
    lam: u32,
    entries_per_epoch: u64,
    max_entries_per_leaf: u64,
    bucket_leaves: u64,
    sweep_epochs: u64,
    probes: usize,
    parallel: bool,
    save_memory: bool,
    proof_types: Vec<String>,
    since_leaves: Vec<u64>,
}

fn grid_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bin/grid")
}

fn read(path: &Path) -> Cfg {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// One rate directory: where it is, its rate, its cells by file name with
/// the window and `m` the name promises, and its smoke's (log2 size, window).
struct RateDir {
    subdir: &'static str,
    rate: u64,
    cells: &'static [(&'static str, u64, u32)],
    smoke: (u32, u64),
}

const RATE_DIRS: &[RateDir] = &[
    // The Feb-2026 grid (historical; results in results/grid_bucketed/*.csv).
    RateDir {
        subdir: "",
        rate: 10_500,
        cells: &[
            ("grid_2p8d_m29.json", 8192, 29),
            ("grid_2p8d_m30.json", 8192, 30),
            ("grid_2p8d_m31.json", 8192, 31),
            ("grid_5p7d_m30.json", 16384, 30),
            ("grid_5p7d_m31.json", 16384, 31),
            ("grid_5p7d_m32.json", 16384, 32),
            ("grid_11p4d_m30.json", 32768, 30),
            ("grid_11p4d_m31.json", 32768, 31),
            ("grid_11p4d_m32.json", 32768, 32),
        ],
        smoke: (20, 16),
    },
    RateDir {
        subdir: "rate23000",
        rate: 23_000,
        cells: &[
            ("grid_1p4d_m29.json", 4096, 29),
            ("grid_1p4d_m30.json", 4096, 30),
            ("grid_1p4d_m31.json", 4096, 31),
            ("grid_2p8d_m30.json", 8192, 30),
            ("grid_2p8d_m31.json", 8192, 31),
            ("grid_2p8d_m32.json", 8192, 32),
            ("grid_5p7d_m30.json", 16384, 30),
            ("grid_5p7d_m31.json", 16384, 31),
            ("grid_5p7d_m32.json", 16384, 32),
            ("grid_11p4d_m32.json", 32768, 32),
        ],
        smoke: (21, 8),
    },
    RateDir {
        subdir: "rate44700",
        rate: 44_700,
        cells: &[
            ("grid_0p7d_m29.json", 2048, 29),
            ("grid_0p7d_m30.json", 2048, 30),
            ("grid_0p7d_m31.json", 2048, 31),
            ("grid_1p4d_m30.json", 4096, 30),
            ("grid_1p4d_m31.json", 4096, 31),
            ("grid_1p4d_m32.json", 4096, 32),
            ("grid_2p8d_m30.json", 8192, 30),
            ("grid_2p8d_m31.json", 8192, 31),
            ("grid_2p8d_m32.json", 8192, 32),
            ("grid_5p7d_m32.json", 16384, 32),
        ],
        smoke: (21, 4),
    },
];

/// The wall-clock ages every cell's monitor ladder carries, in leaves = epochs:
/// 1 h, 1 d, 1 w, 1 mo, 3 mo, 1 y.
const AGES: [u64; 6] = [120, 2_880, 20_160, 86_400, 259_200, 1_051_200];
const YEAR: u64 = 1_051_200;
const EPOCHS_PER_DAY: u64 = 2_880;

fn dir_of(d: &RateDir) -> PathBuf {
    grid_dir().join(d.subdir)
}

fn parse_size(spec: &str) -> u32 {
    spec.strip_prefix("2^")
        .and_then(|e| e.parse().ok())
        .unwrap_or_else(|| panic!("size {spec:?} is not 2^<k>"))
}

#[test]
fn grid_cell_configs_are_well_formed() {
    for d in RATE_DIRS {
        let rate = d.rate;
        // Every JSON in the directory is accounted for: a cell, or the smoke.
        let mut found: BTreeSet<String> = BTreeSet::new();
        for entry in std::fs::read_dir(dir_of(d)).expect("the grid directory exists") {
            let p = entry.unwrap().path();
            if p.is_file() && p.extension().is_some_and(|e| e == "json") {
                found.insert(p.file_name().unwrap().to_string_lossy().into_owned());
            }
        }
        let mut expected: BTreeSet<String> =
            d.cells.iter().map(|(f, _, _)| (*f).to_string()).collect();
        expected.insert("grid_smoke.json".to_string());
        assert_eq!(found, expected, "grid/{} holds its cells and the smoke", d.subdir);

        for &(file, window, m) in d.cells {
            let path = dir_of(d).join(file);
            let cfg = read(&path);
            let ctx = if d.subdir.is_empty() { file.to_string() } else { format!("{}/{file}", d.subdir) };
            assert_eq!(cfg.suites.len(), 1, "{ctx}: one suite per cell");
            let s = &cfg.suites[0];

            // Where the output goes: `results/grid_bucketed/`, under
            // the rate's own subdirectory, named after the cell, so no two
            // cells can collide or overwrite anything else.
            let csv_dir = if d.subdir.is_empty() {
                "results/grid_bucketed".to_string()
            } else {
                format!("results/grid_bucketed/{}", d.subdir)
            };
            assert_eq!(
                cfg.csv,
                format!("{csv_dir}/{}", file.replace(".json", ".csv")),
                "{ctx}: csv path",
            );

            // The cell is what its name says.
            assert_eq!(s.bucket_leaves, window, "{ctx}: window");
            assert_eq!(s.m, vec![m], "{ctx}: m");
            assert!(
                window.is_power_of_two(),
                "{ctx}: the window IS bucket_leaves and must be a power of two",
            );
            // 32 is the ceiling for a filter's bit POSITIONS (they are u32), and
            // it is also the crate's compressible ceiling: the Elias-Fano
            // universe is a u64 that no blob stores, so the cells at 32
            // compress, persist and are retained like every other.
            assert!(m <= 32, "{ctx}: m must be <= 32");
            assert!(
                m <= merkle_bloom::ef::MAX_COMPRESSIBLE_M,
                "{ctx}: an m above the position width could not be deployed or measured",
            );

            // The directory's rate, one leaf per commit. A hard cap would slice
            // a batch over it into several leaves, and the one-leaf-per-commit
            // rule would then refuse the commit.
            assert_eq!(s.entries_per_epoch, rate, "{ctx}: the directory's rate");
            assert_eq!(s.max_entries_per_leaf, 0, "{ctx}: cap 0, as deployed");
            assert_eq!(s.k, vec![2], "{ctx}: k");
            assert_eq!(s.lam, 256, "{ctx}: lam");
            assert!(s.parallel && s.save_memory, "{ctx}: full-size cells run parallel, save_memory");
            assert_eq!(s.probes, 20, "{ctx}: probes");
            assert_eq!(s.sweep_epochs, 16, "{ctx}: the lookup ladder's points");
            assert_eq!(
                s.proof_types,
                vec!["latest", "latest_bucketed", "monitor_bucketed"],
                "{ctx}: all three curves over one x-axis, which is why they share a run",
            );
            assert!(s.name.starts_with("grid-"), "{ctx}: suite name");

            // Two sizes: the 2^31 store-scale anchor, and the largest power of
            // two whose hierarchy fits the 500 GB machine (2^34 or 2^35 — the exponent is
            // read, not assumed). At each the head must NOT sit on a bucket
            // boundary: it silently empties the open bucket and stops
            // exercising the running filter, which has caught this project
            // twice.
            assert_eq!(s.sizes.len(), 2, "{ctx}: two sizes");
            assert_eq!(s.sizes[0], "2^31", "{ctx}: the store-scale anchor first");
            let big = parse_size(&s.sizes[1]);
            assert!(big == 34 || big == 35, "{ctx}: second size 2^{big}");
            for log2 in [31u32, big] {
                let n_leaves = (1u64 << log2).div_ceil(rate);
                assert_ne!(
                    n_leaves % window,
                    0,
                    "{ctx}: head {n_leaves} sits on a bucket boundary at 2^{log2} — the \
                     open bucket would be empty and no TAG_RUN token would be emitted",
                );
                let buckets = n_leaves.div_ceil(window);
                if log2 == 31 {
                    // At today's rates 2^31 is 17-33 days, so the long windows
                    // fit only a few buckets there; their age curves live at
                    // the larger size.
                    assert!(buckets >= 2, "{ctx}: 2^31 gives only {buckets} buckets");
                } else {
                    assert!(
                        buckets >= 6,
                        "{ctx}: 2^{log2} gives only {buckets} buckets, too few for an age curve",
                    );
                    assert!(
                        n_leaves >= 90 * EPOCHS_PER_DAY,
                        "{ctx}: 2^{log2} spans {} days, under the 3-month point",
                        n_leaves / EPOCHS_PER_DAY,
                    );
                }
            }

            // The ladder: wall-clock ages AND this window's own bucket
            // multiples, so both regimes show — one opening inside a bucket
            // whatever the age, one per bucket beyond it — sorted and unique.
            let want: BTreeSet<u64> = AGES
                .iter()
                .copied()
                .chain([1u64, 2, 4, 8].map(|k| k * window))
                .filter(|&p| p <= YEAR)
                .collect();
            assert_eq!(
                s.since_leaves,
                want.into_iter().collect::<Vec<_>>(),
                "{ctx}: ladder = the six ages and 1/2/4/8 buckets, sorted and unique",
            );
        }
    }
}

/// The smokes are the laptop's, and must stay small enough to be ones: a big
/// `sizes` entry here would turn a check into an overnight run.
#[test]
fn the_grid_smoke_stays_a_smoke() {
    for d in RATE_DIRS {
        let (log2, window) = d.smoke;
        let ctx = format!("grid/{}/grid_smoke.json", d.subdir);
        let cfg = read(&dir_of(d).join("grid_smoke.json"));
        assert!(
            cfg.csv.starts_with("target/grid_bucketed/"),
            "{ctx}: smoke output stays out of results/",
        );
        assert_eq!(cfg.suites.len(), 3, "{ctx}: one suite per laptop-sized m");
        for s in &cfg.suites {
            assert_eq!(s.sizes, vec![format!("2^{log2}")], "{ctx} {}: laptop scale only", s.name);
            assert!(s.m.iter().all(|&m| m <= 24), "{ctx} {}: m <= 24 on a laptop", s.name);
            assert_eq!(s.entries_per_epoch, d.rate, "{ctx} {}: the directory's rate", s.name);
            assert_eq!(s.max_entries_per_leaf, 0, "{ctx} {}: cap 0", s.name);
            assert_eq!(s.bucket_leaves, window, "{ctx} {}: window", s.name);
            assert_eq!(
                s.proof_types,
                vec!["latest", "latest_bucketed", "monitor_bucketed"],
                "{ctx} {}: the smoke's job is to prove all three types run",
                s.name,
            );
            // A non-empty open bucket keeps the running filter in the test,
            // and several closed ones give the monitor ladder something to
            // walk.
            let n_leaves = (1u64 << log2).div_ceil(d.rate);
            assert_ne!(n_leaves % s.bucket_leaves, 0, "{ctx} {}: open bucket must be non-empty", s.name);
            assert!(n_leaves / s.bucket_leaves >= 6, "{ctx} {}: several buckets", s.name);
        }
    }
}
