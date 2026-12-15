# Forget-me-not Trees

Rust implementation of **Forget-Me-Not (FMN) trees** with sparse
Bloom-Merkle filters and a key-transparency (KT) wrapper: the code and data
behind *Forget-me-not Trees: Mass-scale Auditable Key Transparency from Hash
Functions* (USENIX Security 2027; [full version](https://eprint.iacr.org/2026/1276)). The library
lives in `rust/`, the driver binaries in `rust/src/bin/`, and the data behind
the figures in `rust/results/`.

Results are measured at two update rates, in key changes per 30-second
epoch: **10,500** (WhatsApp's v1 directory, traces in `rust/data/`) and
**23,000** (its v2 directory, measured 2026-10-26). How the rates were
measured is in [rust/docs/whatsapp_update_rate.md](rust/docs/whatsapp_update_rate.md).

## Parameters

| Parameter | Paper's values | Config key / flag |
|---|---|---|
| Update rate: key changes per 30-second epoch | 10,500; 23,000 | `entries_per_epoch`; `--warmup-batch` (store build); `kt_compare` reads it from the trace |
| m: bits in each Bloom filter (auditor state grows with m, proofs shrink) | 2^29–2^32 (Fig. 2: 2^23–2^29) | `m` / `--m` (log2) |
| L: bucket length in epochs (only nodes up to a bucket carry a filter) | 2^12–2^15, i.e. 1.4–11.4 days (Fig. 2: the whole tree) | `bucket_leaves` / `--bucket-leaves` |
| k: hash functions per key | 2 (Fig. 2 also 3, 4) | `k` / `--k` |
| λ: bits per chunk of a committed filter | 256 | `lam` / `--lam` |
| Keys per leaf (0: one leaf per epoch) | 0 (Fig. 2: 1) | `max_entries_per_leaf` / `--max-entries-per-leaf` |
| Label rotation (the code re-labels every bucket) | 11.4 days in the figures | `--privacy-window` of `generate_grid_results.py` |
| Trie-top depth (store layout only; proofs unchanged) | 10 at 10,500; 11 at 23,000 | `--trie-top-depth` / `TRIE_TOP` |

## Where each result in the paper comes from

| Paper | Data in `rust/results/` | Figure, from [Generating the figures](#generating-the-figures) |
|---|---|---|
| §5.3: Fig. 2 (the base construction) | `figure2.csv` | `singletree_proof_size.pdf` |
| §7.1: Fig. 4, audit proof size in Table 1 | `kt_compare_{oct,feb}_m<M>_verify.csv` | `kt_comparison_{oct,feb}_by_m.pdf` (Fig. 4 a, b; m = 30) |
| §7.1: audit verification time (0.18–0.61 s) | none: the `auditor_ms` column of `tradeoff_grid --preset feb2026` | — |
| §7.1: Figs. 5 (monitoring), 6 (key queries) | `grid_bucketed/*.csv` | `rate10500/grid_{monitor,lookup}_privacy11.4d.pdf` |
| §7.2, App. A: Fig. 7 (a, b), throughput | `serving/rate10500/` | `rate10500/{monitoring,lookup}_per_op_time.pdf`; throughput: `rate10500/serving_throughput_vs_workers.pdf` |
| App. B: Figs. 8, 9 | `grid_bucketed/rate23000/` | `rate23000/grid_{monitor,lookup}_privacy11.4d.pdf` |
| App. B: Fig. 10, throughput | `serving/rate23000/` | the same files in `rate23000/` |
| Full version: compressed filter sizes | `ef_size_sweep.csv` | `ef_size_sweep.pdf` |

## Repository layout

- [rust/](rust/) — the crate. All real code lives here.
  - [rust/src/](rust/src/) — library modules: [bloom.rs](rust/src/bloom.rs),
    [fmn.rs](rust/src/fmn.rs), [proofs.rs](rust/src/proofs.rs),
    [key_transparency.rs](rust/src/key_transparency.rs),
    [bucketed.rs](rust/src/bucketed.rs), [vrf.rs](rust/src/vrf.rs),
    [store/](rust/src/store/), [server/](rust/src/server/),
    [client.rs](rust/src/client.rs), [loadgen/](rust/src/loadgen/).
  - [rust/src/bin/](rust/src/bin/) — driver binaries and the JSON suite
    configs they consume; [rust/src/bin/grid/](rust/src/bin/grid/) holds
    the tradeoff-grid cells.
  - [rust/tests/](rust/tests/) — integration tests.
  - `rust/fixtures/` — pre-generated forests (gitignored; written by
    `gen_fixtures`).
  - [rust/data/](rust/data/) — WhatsApp activity traces
    (`feb_1_2026.csv`, `oct_1_2025.csv`) and scans of WhatsApp's audit data
    (`whatsapp_kt_20261014/`, `whatsapp_kt_20261026/`).
  - [rust/results/](rust/results/) — the data behind the figures.
  - [rust/scripts/](rust/scripts/) — the serving benchmark, the soak, and
    the WhatsApp scraper.
  - [rust/docs/](rust/docs/) — notes on the benchmarks and the update rate.
- [python/](python/) — plotting scripts that turn the CSVs in
  `rust/results/` into figures, plus
  [python/requirements.txt](python/requirements.txt).

## Prerequisites

- A recent Rust toolchain (`cargo`, edition 2021).
- All commands below assume the working directory is `rust/` unless stated
  otherwise.
- Always pass `--release`. Debug builds of the Bloom-filter code are
  unusably slow.

## Quick start: fixtures + `quick_bench`

These run on a laptop (developed on an M4 MacBook Air with 16 GB of RAM).

```sh
cd rust
cargo run --bin gen_fixtures --release
cargo run --bin quick_bench --release
```

`gen_fixtures` writes about 300 MB of forests to `rust/fixtures/` at
`m=27 k=2 lam=256`, the parameters `quick_bench` reads. Each takes a few
seconds.

## Reproducing the data in `rust/results/`

All commands assume `cwd = rust/`.

### `figure2.csv`

The base construction of §5: one tree of 2^26–2^33 leaves with a filter in
every node, on a virtual tree. Its membership proof (`membership_base` in
the CSV) opens the key's bits at every level, as in Algorithm 1; the KT
membership proof opens only the leaf's filter.

```sh
cargo run --bin virtual_bench --release -- \
  --config src/bin/figure2_singletree_suite.json --csv results/figure2.csv
```

Needs a large machine (the committed run took 178.7 CPU-hours), and resumes
from its CSV. `--config src/bin/figure2_smoke.json` runs the same panels at
2^12–2^18 leaves in about a second, into `target/figure2_smoke.csv`.

### `ef_size_sweep.csv`

```sh
cargo run --bin ef_size_sweep --release
```

No prerequisites. Sweeps Elias-Fano-encoded sparse Bloom sizes across
`m ∈ {26..29}` and `n ∈ {2^5 .. 2^16}`, 100 trials each.

### `kt_compare_{feb,oct}_m<M>_verify.csv` (10,500)

```sh
for trace in feb:feb_1_2026 oct:oct_1_2025; do
  for m in 27 29 30 31 32; do
    cargo run --bin kt_compare --release -- \
      --input data/${trace#*:}.csv \
      --output results/kt_compare_${trace%%:*}_m${m}_verify.csv \
      --m $m --verify
  done
done
```

`--verify` populates the `verify_ms` column and is most of the cost: on a
laptop a run takes 11 minutes at m = 27 and 18 at m = 31 (a trace is
3,001 or 3,201 epochs), so the loop takes two to three hours. A run resumes from its
output file, so with the committed CSVs in place the loop does nothing:
point `--output` into another existing directory (or move the CSVs aside)
to recompute, and plot it with
`generate_kt_comparison.py --results-dir <dir> --fig-dir <other dir>`
(it draws m = 30; `--m` names others).

### `grid_bucketed/` (10,500) and `grid_bucketed/rate23000/` (23,000)

Monitoring and key-query proof sizes for the paper's configurations, on a
virtual forest (no store is built). The code calls a configuration a *grid
cell*: a bucket length and a filter size m, named `grid_<days>d_m<log2 m>`
(`grid_5p7d_m30` is 5.7-day buckets with m = 2^30). The paper's
configurations are the cells whose full-bucket root filter has the same
false-positive rate: the three committed 10,500 cells (7.5%), and at 23,000
`grid_1p4d_m29`, `grid_2p8d_m30`, `grid_5p7d_m31` and `grid_11p4d_m32`
(8.8%). The other six 23,000 cells vary m at a fixed bucket length. A cell re-randomizes labels every
bucket, and the figure script re-labels its proofs for the paper's fixed
11.4-day rotation. One config per cell; each writes its own CSV and resumes
from it.

```sh
# 10,500: the three committed cells
for cell in grid_2p8d_m29 grid_5p7d_m30 grid_11p4d_m31; do
  cargo run --bin virtual_bench --release -- --config src/bin/grid/$cell.json
done

# 23,000: all ten cells
for cfg in src/bin/grid/rate23000/grid_*d_m*.json; do
  cargo run --bin virtual_bench --release -- --config $cfg
done
```

Run cells one at a time: a cell needs up to ~320 GB of RAM and uses every
core (we used a 500 GB, 24-core machine; each cell took under an hour).
A cell resumes from the CSV its config names, so the committed results make
it stop at once; move that CSV aside to recompute. On a laptop, run the same
shape in seconds at 2^20 entries (it writes `target/grid_bucketed/`;
`rate23000/grid_smoke.json` is the 23,000 one, at 2^21):
`cargo run --bin virtual_bench --release -- --config src/bin/grid/grid_smoke.json`.
`src/bin/grid/` has six more 10,500 configurations with no committed
results, and `rate44700/` an upper-bound rate that is not measured.
[rust/src/bin/grid/README.md](rust/src/bin/grid/README.md) has per-cell
memory. `cargo run --release --bin tradeoff_grid -- --preset feb2026` (or
`rate23000`) prints the model the cells are checked against.

### `serving/rate10500/` and `serving/rate23000/`: a 2^31-entry store, built and served

One run per rate. Needs 16 cores, a local NVMe with ~400 GB free, and
128 GB of RAM. The build takes about a day, each benchmark run about two
hours.

Build the store (set the variables for the rate):

```sh
cargo build --release --bin fmn_loadgen --bin fmn_capacity
STORE=target/store-r10500 M=30 TT=10 RATE=10500     # 10,500
# STORE=target/store-r23000 M=31 TT=11 RATE=23000   # 23,000
target/release/fmn_loadgen in-process --dir $STORE \
    --m $M --max-entries-per-leaf 0 --trie-top-depth $TT --bucket-leaves 16384 \
    --min-meta-level 0 --tiers design --seed 42 --no-verify-replay --verify-fraction 0 \
    --existing-labels 0 --warmup-labels 2147483648 --warmup-batch $RATE \
    --secs 10 --tick-ms 0 --closed-workers 8 --ingest-threads 16 \
    --label-index disk --label-index-flush-entries 4194304 --detach
target/release/fmn_capacity --dir $STORE --tiers design   # must PASS
touch $STORE/.build-complete
```

To resume an interrupted build, take the committed entry count `C` (the
`n = … entries` on the first line of `fmn_capacity --dir $STORE --tiers design`)
and rerun with
`--existing-labels C --warmup-labels $((2147483648 - C)) --fast-open`.

Then run the benchmark against it:

```sh
# 10,500
STORE_DIR=target/store-r10500 EXISTING=2147483648 N_LOG2=31 \
LOAD=1 LOAD_MIXES=uniform,recent:8,absent LOAD_FILTER_CACHE_MB=81920 SKIP_TEST=1 \
    bash scripts/serving_bench.sh

# 23,000
STORE_DIR=target/store-r23000 EXISTING=2147483648 N_LOG2=31 M=31 TRIE_TOP=11 BUCKET_LEAVES=16384 \
LOAD=1 LOAD_MIXES=uniform,recent:8,recent:64,absent LOAD_FILTER_CACHE_MB=81920 SKIP_TEST=1 \
    bash scripts/serving_bench.sh
```

The shape variables (`M`, `TRIE_TOP`, `BUCKET_LEAVES`, `TIERS`) must match
the build; the 10,500 line relies on the script's defaults. It writes
`results/serving/<UTC YYYYMMDD-HHMM>-<host>-n<N_LOG2>m<M>/`: `serving.csv`
(one row per cell and operation), `serving_ops.csv` (one row per request
outside the `*-load-*` cells;
the committed runs keep it as `serving_ops.csv.gz`), `RESULTS.txt`,
`run.log`, a log per step, and `env.txt` with the machine and commit. The
committed runs are renamed by rate. The script builds its own binaries into
`target/<hostname>/` unless `CARGO_TARGET_DIR` is set. It assumes Linux: on
macOS the cold cell's page-cache drop is a no-op (so it is not cold) and
there are no `vmstat`/`iostat` logs.
[scripts/overnight_serving.sh](rust/scripts/overnight_serving.sh) runs the
whole thing unattended, with an `fio` drive check before and after; set
`STORE_DIR` and the shape variables as for `serving_bench.sh`.

### `rust/data/whatsapp_kt_<date>/`: the update rate

Scans WhatsApp's public audit proofs with AKD's `whatsapp_kt_auditor`,
patched by `scripts/akd_whatsapp_kt_auditor.patch`. From the repository root:

```sh
AKD=$HOME/akd     # any path outside this repository
git clone https://github.com/facebook/akd "$AKD"
git -C "$AKD" checkout 993d006
git -C "$AKD" apply "$PWD/rust/scripts/akd_whatsapp_kt_auditor.patch"
(cd "$AKD" && cargo build --release -p examples)
BUCKETS=v2 AKD_DIR="$AKD" OUT=rust/data/whatsapp_kt_$(date -u +%Y%m%d) \
  bash rust/scripts/scrape_whatsapp_kt.sh
```

About 15 minutes for v2 alone. The rate is the mean of
`new_keys + updated_keys` over `v2_samples.csv`: 22,945 in
`whatsapp_kt_20261026/`. The 2026-10-14 scan predates the patch's
stale-marker count, so its 44,716 counts every leaf insertion (the upper
bound).

## Generating the figures

All commands below assume `cwd = <repo root>`.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r python/requirements.txt
```

Each script writes PDFs to `figures/`:

```sh
python python/generate_singletree_results.py     # figure2.csv → singletree_proof_size.pdf (smoke run: --csv rust/target/figure2_smoke.csv --fig-dir figures/smoke)
python python/generate_ef_size_sweep.py          # ef_size_sweep.csv → ef_size_sweep.pdf
python python/generate_kt_comparison.py          # kt_compare_*_m30_verify.csv → kt_comparison_{oct,feb}_by_m.pdf = Fig. 4 (every m: --m 27,29,30,31,32 --fig-dir figures/by_m)
```

The grid figures, one directory per rate. The `--privacy-window 11.4`
figures are the paper's; the others break the cells out by m:

```sh
# 10,500
(cd rust && cargo run --release --bin tradeoff_grid -- --preset feb2026 --csv target/grid/feb2026.csv)
python python/generate_grid_results.py --results rust/results/grid_bucketed \
    --predictor rust/target/grid/feb2026.csv --fig-dir figures/rate10500
python python/generate_grid_results.py --results rust/results/grid_bucketed \
    --predictor rust/target/grid/feb2026.csv --fig-dir figures/rate10500 \
    --privacy-window 11.4 --types lookup,monitor

# 23,000
(cd rust && cargo run --release --bin tradeoff_grid -- --preset rate23000 --csv target/grid/rate23000.csv)
python python/generate_grid_results.py --results rust/results/grid_bucketed/rate23000 \
    --predictor rust/target/grid/rate23000.csv --fig-dir figures/rate23000
python python/generate_grid_results.py --results rust/results/grid_bucketed/rate23000 \
    --predictor rust/target/grid/rate23000.csv --fig-dir figures/rate23000 \
    --privacy-window 11.4 --types lookup,monitor
```

The serving figures, for both rates:

```sh
for rate in 10500 23000; do
  RUN=rust/results/serving/rate$rate
  python python/generate_load_results.py $RUN/serving.csv \
      --out figures/rate$rate/serving_throughput_vs_workers.pdf
  python python/generate_per_op_results.py $RUN/serving_ops.csv.gz --fig-dir figures/rate$rate
done
```

For a run of your own, the per-request file is `serving_ops.csv`.

## Other entry points

- `cargo test --release` — unit and integration tests in
  [rust/tests/](rust/tests/).
- `fmn_server`, `fmn_client`, `fmn_loadgen` — a working KT deployment (a
  persistent store, an HTTP server, a verifying client, a load driver);
  see `cargo run --release --bin <name> -- --help`.
- `fmn_capacity --project` — a store's size before building it. For the
  23,000 store (10,500: `--m 30 --entries-per-leaf 10500 --trie-top-depth 10`):

  ```sh
  cargo build --release --bin fmn_capacity
  target/release/fmn_capacity --project 31 --m 31 --k 2 --lam 256 --min-meta-level 0 \
      --bucket-leaves 16384 --max-entries-per-leaf 0 --entries-per-leaf 23000 \
      --trie-top-depth 11 --tiers design
  ```
- Optional Cargo feature `verify-timing` (see [rust/Cargo.toml](rust/Cargo.toml)):
  per-primitive timers inside Bloom verification.

## License

MIT; see [LICENSE](LICENSE). The AKD patch is a diff against
[facebook/akd](https://github.com/facebook/akd) (MIT / Apache-2.0).
