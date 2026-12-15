//! Pre-generate all fixture forests and write them to `rust/fixtures/`.
//!
//! Run (use --release for speed — bloom-filter construction is CPU-intensive):
//!
//!   cargo run --bin gen_fixtures --release
//!
//! Override defaults:
//!
//!   cargo run --bin gen_fixtures --release -- --m 27 --k 2 --lam 256
//!
//! This is a one-time setup step.  Tests and benchmarks will also generate
//! fixtures lazily on first use, but running this binary upfront means the
//! full fixture set is ready before any bench timing begins.
//!
//! Fixture naming convention:
//!   - `forest_<N>_<tag>_m<M>k<K>lam<LAM>c<CAP>.fmnf` — base forests (keys 0..)
//!   - `epoch_<N>_evicted_m<M>k<K>lam<LAM>c<CAP>.fmnf` — epoch forests
//!
//! N is the LEAF count (non-power-of-2 to exercise multi-tree MMR forests);
//! a leaf holds CAP entries, so the forest holds N*CAP of them. Every
//! parameter that changes the committed bytes is in the name.
//! Tag is "evicted" or "full".
//!
//! Rule: full (non-evicted) variants are only generated for N ≤ 8000.
//! Above 8K the bloom caches are too large to be worth storing.

use merkle_bloom::fmn::FMNForest;
use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

// Paper-baseline defaults — may be overridden via CLI flags.
const DEFAULT_M: u32 = 27;
const DEFAULT_K: u32 = 2;
const DEFAULT_LAM: u32 = 256;

// Resolved at compile time relative to the crate root (rust/).
const FIXTURE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures");

fn fixture_key(i: usize) -> Vec<u8> {
    format!("phone-{i:08}").into_bytes()
}

fn fixture_val(i: usize) -> Vec<u8> {
    format!("pubkey-{i:08}").into_bytes()
}

/// Key offset for epoch fixtures — well above any base fixture key range.
const EPOCH_KEY_OFFSET: usize = 500_000;

#[derive(Copy, Clone)]
struct Params {
    m: u32,
    k: u32,
    lam: u32,
    /// Entries per leaf. 0 would make one leaf of the whole batch, so
    /// fixtures always name a real cap.
    cap: u32,
    /// Leaves per bucket — part of what a fixture forest commits,
    /// so it is recorded in the serialized header and a fixture built
    /// under one value is not a forest under another.
    bucket_leaves: u64,
}

fn gen(p: Params, n: usize, evicted: bool) {
    gen_with_offset(p, n, 0, evicted, "forest");
}

fn gen_epoch(p: Params, n: usize) {
    gen_with_offset(p, n, EPOCH_KEY_OFFSET, true, "epoch");
}

fn gen_with_offset(p: Params, n: usize, key_offset: usize, evicted: bool, prefix: &str) {
    let tag = if evicted { "evicted" } else { "full" };
    let (m, k, lam, cap) = (p.m, p.k, p.lam, p.cap);
    let name = format!("{prefix}_{n}_{tag}_m{m}k{k}lam{lam}c{cap}");
    let path = Path::new(FIXTURE_DIR).join(format!("{name}.fmnf"));

    let n_entries = n * cap as usize;
    print!("  {name} ({n} leaves × {cap} entries, key_offset={key_offset}) … ");
    std::io::stdout().flush().ok();

    let t = Instant::now();

    let items: Vec<(Vec<u8>, Vec<u8>)> = (0..n_entries)
        .map(|i| (fixture_key(key_offset + i), fixture_val(key_offset + i)))
        .collect();

    let mut forest = if evicted {
        FMNForest::with_evict(p.m, p.k, p.lam, p.cap, p.bucket_leaves)
    } else {
        FMNForest::new(p.m, p.k, p.lam, p.cap, p.bucket_leaves)
    };
    forest.bulk_add(items);
    if evicted {
        forest.evict_internal_blooms();
    }

    std::fs::create_dir_all(FIXTURE_DIR).expect("cannot create fixture dir");
    forest.save_to_file(&path).expect("save fixture");

    let elapsed = t.elapsed();
    let kb = std::fs::metadata(&path).map(|m| m.len() / 1024).unwrap_or(0);
    println!("{kb} KB in {:.1}s → {}", elapsed.as_secs_f64(), path.display());
}

/// Parse `--m N`, `--k N`, `--lam N` overrides; `--help` prints usage and exits.
/// Unknown flags abort.
fn parse_args() -> Params {
    let mut p = Params {
        m: DEFAULT_M,
        k: DEFAULT_K,
        lam: DEFAULT_LAM,
        cap: 1,
        bucket_leaves: merkle_bloom::store::DEFAULT_BUCKET_LEAVES,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--m"   => p.m   = args.next().and_then(|v| v.parse().ok())
                .unwrap_or_else(|| { eprintln!("--m requires u32 argument"); std::process::exit(2) }),
            "--k"   => p.k   = args.next().and_then(|v| v.parse().ok())
                .unwrap_or_else(|| { eprintln!("--k requires u32 argument"); std::process::exit(2) }),
            "--lam" => p.lam = args.next().and_then(|v| v.parse().ok())
                .unwrap_or_else(|| { eprintln!("--lam requires u32 argument"); std::process::exit(2) }),
            "--max-entries-per-leaf" => p.cap = args.next().and_then(|v| v.parse().ok())
                .filter(|&c: &u32| c >= 1)
                .unwrap_or_else(|| { eprintln!("--max-entries-per-leaf requires an integer >= 1"); std::process::exit(2) }),
            "--help" | "-h" => {
                println!("Usage: gen_fixtures [--m N] [--k N] [--lam N] [--max-entries-per-leaf N]");
                println!("Defaults: m={DEFAULT_M}, k={DEFAULT_K}, lam={DEFAULT_LAM}, cap=1");
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other}\nrun with --help for usage");
                std::process::exit(2);
            }
        }
    }
    p
}

fn main() {
    let p = parse_args();
    println!(
        "Generating fixtures  (M={}, K={}, LAM={}, entries/leaf={})",
        p.m, p.k, p.lam, p.cap
    );
    println!("Output dir: {FIXTURE_DIR}");
    println!();

    // 1000 leaves: binary 1111101000 → 6-tree MMR.  Both variants.
    gen(p, 1000, true);

    // 8000 leaves: binary 1111101000000 → 6-tree MMR.  Evicted only.
    gen(p, 8000, true);

    // 30000 leaves: binary 111010100110000 → 7-tree MMR.  Evicted only.
    gen(p, 30000, true);

    // 49151 leaves: ≈ 48K, binary 1011111111111111 → 15-tree MMR (max trees for this range).  Evicted only.
    gen(p, 49151, true);

    // 65582 leaves: ≈ 64K, binary 10000000000101110 → 4-tree MMR.  Evicted only.
    gen(p, 65582, true);

    // 115011 leaves: ≈ 112K, binary 11100000100000011 → 6-tree MMR.  Evicted only.
    gen(p, 115011, true);

    // -----------------------------------------------------------------
    // Epoch fixtures: non-overlapping key ranges for merge benchmarks
    // -----------------------------------------------------------------
    println!();
    println!("Epoch fixtures (key_offset={EPOCH_KEY_OFFSET}):");
    gen_epoch(p, 1000);
    gen_epoch(p, 8000);
    gen_epoch(p, 30000);
    gen_epoch(p, 65582);
    gen_epoch(p, 115011);

    // -----------------------------------------------------------------
    // Multi-epoch evolution fixtures
    // -----------------------------------------------------------------
    println!();
    println!("Multi-epoch evolution fixtures:");
    let mut plan = merkle_bloom::scenario::default_evolution();
    plan.m = p.m;
    plan.k = p.k;
    plan.lam = p.lam;
    // The plan's cap stays 0 whatever --max-entries-per-leaf says: one
    // commit is one leaf, so each evolution epoch is a single leaf.
    merkle_bloom::scenario::build_evolution(&plan, FIXTURE_DIR);

    // -----------------------------------------------------------------
    // A multi-entry forest, so the leaf trie is exercised at a real cap
    // rather than only in the degenerate one-entry shape.
    // -----------------------------------------------------------------
    println!();
    println!("Multi-entry fixture (8 entries per leaf):");
    gen(Params { cap: 8, ..p }, 1000, true);

    println!();
    println!("Done.");
}
