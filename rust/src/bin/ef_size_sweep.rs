//! Benchmark Elias-Fano encoding sizes for bloom filters across m and n.
//!
//! Run:
//!   cargo run --release --bin ef_size_sweep

use merkle_bloom::bloom::SimpleBloom;
use merkle_bloom::ef::elias_fano_encode;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::fs::File;
use std::io::{BufWriter, Write};

const K: u32 = 2;
const LAM: u32 = 256;
const NUM_TRIALS: u64 = 100;

fn main() {
    let m_values: Vec<u32> = vec![26, 27, 28, 29];
    let n_values: Vec<usize> = (5..=16).map(|exp| 1usize << exp).collect();

    let out = File::create("results/ef_size_sweep.csv").expect("failed to create CSV");
    let mut w = BufWriter::new(out);
    writeln!(w, "m,n,trial,ef_size_bytes,bits_per_n").unwrap();

    for &m in &m_values {
        let universe = merkle_bloom::ef::ef_universe(m);
        for &n in &n_values {
            eprint!("m={m} n={n} ...");
            for trial in 0..NUM_TRIALS {
                let seed = (m as u64) << 48 | (n as u64) << 32 | trial;
                let mut rng = StdRng::seed_from_u64(seed);

                let mut bloom = SimpleBloom::new(m, K, LAM);
                for _ in 0..n {
                    let key: [u8; 16] = rng.gen();
                    bloom.add(&key);
                }

                let indices = bloom.to_sparse();
                let encoded = elias_fano_encode(&indices, universe);
                let bits_per_n = (encoded.len() as f64 * 8.0) / n as f64;
                writeln!(w, "{m},{n},{trial},{},{bits_per_n}", encoded.len()).unwrap();
            }
            eprintln!(" done");
        }
    }

    w.flush().unwrap();
    eprintln!("Wrote ef_size_sweep.csv");
}
