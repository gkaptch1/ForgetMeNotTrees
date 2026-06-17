//! Shared fixture helpers for integration tests.
//!
//! Call `load_or_generate(n, evicted)` to get a ready-to-use FMNForest with
//! `n` leaves at paper params (M=20, K=2, LAM=256).  The forest is serialized
//! to `rust/fixtures/` on first use and loaded from disk thereafter.
//!
//! Fixtures use non-power-of-2 leaf counts to exercise multi-tree (MMR) forests.
//! Full (non-evicted) variants are only generated for ≤ 8K leaves.

use merkle_bloom::fmn::FMNForest;
use std::path::PathBuf;

pub const M: u32 = 20;
pub const K: u32 = 2;
pub const LAM: u32 = 256;

pub fn fixture_key(i: usize) -> Vec<u8> {
    format!("phone-{i:08}").into_bytes()
}

pub fn fixture_val(i: usize) -> Vec<u8> {
    format!("pubkey-{i:08}").into_bytes()
}

pub fn fixture_path(n: usize, evicted: bool) -> PathBuf {
    let dir = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures"));
    let tag = if evicted { "evicted" } else { "full" };
    dir.join(format!("forest_{}_{}.fmnf", n, tag))
}

/// Returns a loaded FMNForest, generating and saving the fixture if it doesn't exist.
///
/// Thread-safety: fixtures are deterministic, so concurrent generation of the
/// same fixture is harmless — the last writer wins with identical bytes.
pub fn load_or_generate(n: usize, evicted: bool) -> FMNForest {
    let path = fixture_path(n, evicted);
    if !path.exists() {
        eprintln!("[fixture] generating n={n} evicted={evicted} …");
        let items: Vec<(Vec<u8>, Vec<u8>)> =
            (0..n).map(|i| (fixture_key(i), fixture_val(i))).collect();
        let mut forest = if evicted {
            FMNForest::with_evict(M, K, LAM)
        } else {
            FMNForest::new(M, K, LAM)
        };
        forest.bulk_add(items);
        if evicted {
            forest.evict_internal_blooms();
        }
        std::fs::create_dir_all(path.parent().unwrap()).expect("create fixtures dir");
        forest.save_to_file(&path).expect("save fixture");
        let kb = std::fs::metadata(&path).map(|m| m.len() / 1024).unwrap_or(0);
        eprintln!("[fixture] saved ({kb} KB) → {}", path.display());
    }
    FMNForest::load_from_file(&path)
        .unwrap_or_else(|e| panic!("load fixture {}: {e}", path.display()))
}
