# The tradeoff grid's cells

Nine `virtual_bench` suites, one per (privacy window × `m`) cell of the
paper's table, plus a laptop smoke. They measure what a READER pays — lookup
and monitor proof sizes as a function of age, and the verification time that
goes with them — at the Feb-2026 update rate of 10,500 entries per epoch, on
a virtual forest, so no store is built and nothing here touches the 2^31
store. The rate measured on 2026-10-26 is 23,000, about 2.2x that
(`docs/whatsapp_update_rate.md` §3/§5); the same pattern at it lives in
`rate23000/` (ten cells, all measured — `docs/virtual_bench_bucketed_spec.md`
§10 "The grid at the measured rate" reads them), and at the 44,700 upper bound in
`rate44700/`, ten cells and a smoke each (see Rates below). The full-size
cells ran one at a time on a 500 GB, 24-core machine.

Each cell runs the plain `latest` reference and the bucketed
`latest_bucketed` / `monitor_bucketed` types (one label per identity and
bucket) and writes `results/grid_bucketed/<cell>.csv`. Of the nine Feb-2026
cells, the 7.5%-FP diagonal the privacy figure needs — `grid_2p8d_m29`,
`grid_5p7d_m30`, `grid_11p4d_m31` — is measured and committed; the other six
are configurations that fill out the table, with no committed measurement.

## Running one

```sh
cd rust
cargo run --release --bin virtual_bench -- --config src/bin/grid/grid_2p8d_m30.json
```

Each cell writes `results/grid_bucketed/<name>.csv` (the suite's own `csv` field wins
over `--csv`), **resumes from that file** — the first eight fields are the
resume key, so an interrupted cell picks up where it stopped — and prints a
summary grouped by `leaves_since` with an `absence_labels` column, which is
the number of buckets the walk covered.

Run them one at a time. Each holds tens of GB (below) and the bench uses every
core inside one process.

## The nine Feb-2026 cells

Rate 10,500 entries per epoch (the Feb-2026 rate: the p50 of
`data/{oct_1_2025,feb_1_2026}.csv`; the cells at the measured 23,000 are in
`rate23000/`, at its upper bound in `rate44700/`),
30-second epochs, one leaf per commit (`max_entries_per_leaf: 0`), `k = 2`,
`lam = 256`. The window IS `bucket_leaves`, so a bucket holds
`window × 10,500` entries. Both sizes run in every cell: 2^31 entries is
204,523 leaves (71 days), 2^34 is 1,636,179 leaves (568 days) — the second is
what makes a one-year-old identity a real point rather than an extrapolation.

| file | window | `bucket_leaves` | m | bits set at close | FP at a bucket root | hierarchy at 2^34 (levels below the roots) |
|---|---|---|---|---|---|---|
| `grid_2p8d_m29.json` | 2.8 d | 8192 | 29 | 27.4% | 7.5% | 1400 nodes (2), ~93 GB |
| `grid_2p8d_m30.json` | 2.8 d | 8192 | 30 | 14.8% | 2.2% | 600 nodes (1), ~80 GB |
| `grid_2p8d_m31.json` | 2.8 d | 8192 | 31 | 7.7% | 0.6% | 600 nodes (1), ~159 GB |
| `grid_5p7d_m30.json` | 5.7 d | 16384 | 30 | 27.4% | 7.5% | 700 nodes (2), ~93 GB |
| `grid_5p7d_m31.json` | 5.7 d | 16384 | 31 | 14.8% | 2.2% | 300 nodes (1), ~80 GB |
| `grid_5p7d_m32.json` | 5.7 d | 16384 | 32 | 7.7% | 0.6% | 300 nodes (1), ~159 GB |
| `grid_11p4d_m30.json` | 11.4 d | 32768 | 30 | 47.3% | 22.4% | 350 nodes (2), ~46 GB |
| `grid_11p4d_m31.json` | 11.4 d | 32768 | 31 | 27.4% | 7.5% | 150 nodes (1), ~40 GB |
| `grid_11p4d_m32.json` | 11.4 d | 32768 | 32 | 14.8% | 2.2% | 150 nodes (1), ~80 GB |

The bench prints this line for real when it builds the cache — `hierarchy: N
nodes, D levels below the bucket roots, X GB` — so what a cell holds is on the
record before its sweeps start.

One thing the table says out loud: **the 11.4-day row cannot reach the other
rows' loads.** Its bucket holds 344M entries, so a 32%-drawn filter would need
`m = 33`, and 32 is a hard ceiling — bit positions are `u32` in every index
list, decoder and proof, and `ef::MAX_COMPRESSIBLE_M` refuses anything above
it. Its cheap end is therefore a 22.4% false-positive rate at `m = 30`, and
this row's proof sizes carry an FP-descent term the other rows barely show.

Every cell is deployable, `m = 32` included. (It was briefly flagged as not:
the Elias-Fano codec took its universe as a `u32`. The universe is now a `u64`,
which changes no blob — a plain EF blob never stores it — so the two `m = 32`
cells measure a configuration a server can run and an auditor can retain.)

## Rates

Three sets of cells, one per update rate, each in its own directory with its
own smoke and its own output directory:

| directory | rate | cells | results | status |
|---|---|---|---|---|
| `grid/` | 10,500 (Feb 2026) | the nine above | `results/grid_bucketed/*.csv` | three measured and committed (the 7.5% diagonal) |
| `grid/rate23000/` | 23,000 (WhatsApp's v2 log, measured 2026-10-26) | ten | `results/grid_bucketed/rate23000/` | **all ten measured and committed**; read in the spec, §10 "The grid at the measured rate" |
| `grid/rate44700/` | 44,700 (v2 if it wrote no stale markers: the upper bound) | ten | `results/grid_bucketed/rate44700/` | prepared; not run |

`docs/whatsapp_update_rate.md` §3 measures the rate at 23,000 (v2 writes
stale markers), and §5 says what it does to the parameters. **`rate23000/` is
the grid at the measured rate** (bytes model within −2% to +5% at nine cells,
+9% at the 25%-FP cell; 3–11% more per bucket than the Feb cells at the same
`m` and twice the window); `rate44700/` stays as the upper bound's cells. Each 2026 set is the Feb pattern shifted down one window (23,000) or
two (44,700): three windows × three `m` at about 35 / 17.5 / 9% of bits drawn
at close (35.1 / 17.6 / 8.8% = 8.8 / 2.6 / 0.71% FP at 23,000; 34.1 / 17.1 /
8.5% = 8.4 / 2.5 / 0.67% at 44,700 — fuller than the Feb grid's 32 / 16 / 8%,
because neither rate is a clean doubling of 10,500), the last window one
step heavier (70% / 68% drawn, 25.4% / 24.5% FP, at its `m = 30`), plus the
longest Feb-comparable window at its one deployable `m` (11.4 d / 32 at
23,000; 5.7 d / 32 at 44,700 — the 2^31 store's window). They are
`tradeoff_grid --preset rate23000` / `rate44700`'s cells.

**Sizes.** Every cell runs 2^31 and one larger size: the largest power of two
whose hierarchy fits under **180 GiB**, capped at the size that reaches a
year (1,051,200 leaves). The hierarchy is the bench's own rule,
`fp_descent_depth` (descend while a probe would make ≥ 0.5 uncached
false-positive fetches), costed as

```
leaves = ceil(2^k / rate),  roots = ceil(leaves / L)
nodes  = roots × (2^(d+1) − 1)
bytes  = nodes × (2^m/8 + 2^(m−7))
```

(three of each rate's ~8.5%-FP cells sit at 170–175 GiB at 2^35; the machine
has 500 GB, and 175 GiB plus the 144 GiB of bench caches is ~320 GB, against
~300 GB for the Feb worst case).
`virtual_bench`'s `hierarchy_depth_follows_expected_fp_fetches` pins every
row below.

At 23,000 (2^31 = 93,369 leaves = 32.4 d; 2^35 = 1,493,902 leaves = 519 d;
2^34 = 746,951 leaves = 259 d):

| file | `L : m` | FP | sizes | levels / nodes / GiB at the larger |
|---|---|---|---|---|
| `grid_1p4d_m29` | 4096 : 29 | 8.8% | 2^31, 2^35 | 2 / 2555 / 170 |
| `grid_1p4d_m30` | 4096 : 30 | 2.6% | 2^31, 2^35 | 1 / 1095 / 145 |
| `grid_1p4d_m31` | 4096 : 31 | 0.71% | 2^31, **2^34** | 1 / 549 / 146 |
| `grid_2p8d_m30` | 8192 : 30 | 8.8% | 2^31, 2^35 | 2 / 1281 / 170 |
| `grid_2p8d_m31` | 8192 : 31 | 2.6% | 2^31, 2^35 | 1 / 549 / 146 |
| `grid_2p8d_m32` | 8192 : 32 | 0.71% | 2^31, **2^34** | 1 / 276 / 147 |
| `grid_5p7d_m30` | 16384 : 30 | 25.4% | 2^31, 2^35 | 2 / 644 / 86 |
| `grid_5p7d_m31` | 16384 : 31 | 8.8% | 2^31, 2^35 | 2 / 644 / 171 |
| `grid_5p7d_m32` | 16384 : 32 | 2.6% | 2^31, 2^35 | 1 / 276 / 147 |
| `grid_11p4d_m32` | 32768 : 32 | 8.8% | 2^31, 2^35 | 1 / 138 / 73 |

At 44,700 (2^31 = 48,043 leaves = 16.7 d; 2^35 = 768,675 leaves = 267 d;
2^34 = 384,338 leaves = 133.5 d). The year size, 2^36, fits NO cell (299–599
GiB of hierarchy):

| file | `L : m` | FP | sizes | levels / nodes / GiB at the larger |
|---|---|---|---|---|
| `grid_0p7d_m29` | 2048 : 29 | 8.4% | 2^31, 2^35 | 2 / 2632 / 175 |
| `grid_0p7d_m30` | 2048 : 30 | 2.5% | 2^31, 2^35 | 1 / 1128 / 150 |
| `grid_0p7d_m31` | 2048 : 31 | 0.67% | 2^31, **2^34** | 1 / 564 / 150 |
| `grid_1p4d_m30` | 4096 : 30 | 8.4% | 2^31, 2^35 | 2 / 1316 / 175 |
| `grid_1p4d_m31` | 4096 : 31 | 2.5% | 2^31, 2^35 | 1 / 564 / 150 |
| `grid_1p4d_m32` | 4096 : 32 | 0.67% | 2^31, **2^34** | 1 / 282 / 150 |
| `grid_2p8d_m30` | 8192 : 30 | 24.5% | 2^31, 2^35 | 2 / 658 / 87 |
| `grid_2p8d_m31` | 8192 : 31 | 8.4% | 2^31, 2^35 | 2 / 658 / 175 |
| `grid_2p8d_m32` | 8192 : 32 | 2.5% | 2^31, 2^35 | 1 / 282 / 150 |
| `grid_5p7d_m32` | 16384 : 32 | 8.4% | 2^31, 2^35 | 1 / 141 / 75 |

The 0.67%-FP cells carry one level of 2^31- or 2^32-bit nodes and would
double to ~300 GiB one size up, which is why they stop at 2^34. Every head
above sits off a bucket boundary at both sizes (each cell's `_comment` gives
`head % L` and the bucket counts); the smaller size has at least 3 buckets,
the larger at least 46.

**The year point.** Where the larger size reaches a year (the 23,000 cells at
2^35) the 1-year age is measured, as in the Feb grid. Where it does not —
every 44,700 cell, and the two 23,000 cells at 2^34 — the year point is the
measured per-bucket cost times the predictor's bucket count for a year at that
window (`tradeoff_grid --preset rate<R>`); absence costs one opening per
bucket covered, so the measured slope carries.

**Smokes.** `rate23000/grid_smoke.json` (2^21 entries = 92 leaves, 8-leaf
buckets, 92 % 8 = 4) and `rate44700/grid_smoke.json` (47 leaves, 4-leaf
buckets, 47 % 4 = 3) are the Feb smoke's shape at each rate, m = 20 / 22 / 24,
seconds each, writing `target/grid_bucketed/rate<R>/`.

**Figures.** `python python/generate_grid_results.py --results
rust/results/grid_bucketed/rate<R> --predictor <csv>` draws one rate
directory; it reads the rate from the CSVs and refuses a mix, and its
predictor must be the matching `tradeoff_grid --preset rate<R> --csv <csv>`
run (it refuses one at another rate).

## The age ladder

`since_leaves` is the window a monitor covers, in leaves = epochs. Every cell
carries the wall-clock ages — 120 (1 h), 2,880 (1 d), 20,160 (1 w), 86,400
(1 mo), 259,200 (3 mo), 1,051,200 (1 y) — plus that window's own bucket
multiples (1, 2, 4, 8 buckets), so both regimes are visible: inside one bucket
absence costs one opening whatever the age, and beyond it one opening per
bucket. A point past the forest's own head is clipped to it, which is how the
1-year and 3-month points behave at 2^31 (71 days).

`latest_bucketed` and `latest` do not use that ladder: they walk the epoch
grid, `sweep_epochs: 16` points spread uniformly in age from the whole forest
down to the head. So the young end of the LOOKUP curve is sampled coarsely by
design; the monitor's ladder is what resolves it.

Each probe plants ONE entry for its identity. A lookup's bytes do not depend
on how many earlier updates the identity has in its bucket: those leaves lie
below the served position, outside every absence range, and are fixed-width
covers (`earlier_updates_in_the_bucket_do_not_change_the_lookup_bytes`). So
there is no `versions` ladder; the CSV's `vrf_count` column is the ECVRF
proofs the verifier checks (a lookup's own plus one per later bucket; a
monitor's one per bucket) and `absence_labels` the distinct labels walked.

## Memory, and the caps

Two things dominate:

1. **The hierarchy**, built eagerly when the cache is constructed: one dense
   `2^m/8` filter plus a `2^(m-7)` deep chunk-tree cache for every bucket root,
   and for as many levels below the roots as it takes for a probe's expected
   UNCACHED false-positive fetches to drop under one half (`fp_descent_depth`).
   That is the "hierarchy at 2^34" column above, 40–159 GB. The rule counts
   fetches forest-wide, not a root's own FP rate: at 2^34 a probe opens 200
   roots of the 2.8-day window, and even at 2.2% FP that is ~4 roots answering
   yes and ~9 children of 43M entries to hash and merkleize — which is what an
   early run under a root-FP rule did, ~530 nodes and 500 s per sweep, and then again in the
   probe pass because 530 × 136 MB overflowed the cross-sweep cache.
2. **The bench caches.** The per-sweep batch cache holds everything the
   sweep precomputes for its target bucket (below): ~30 GB at the 11.4-day
   window and m = 31, ~45 GB at m = 32, so its cap is 64 GB
   (`batch_cache_max_bytes`; at 16 GB it bypassed there, and a bypassed node
   is recomputed by every probe that opens it). The cross-sweep cache stays at 32 GB. The leaf-list store
   (`leaf_lists_max_bytes`, 48 GB) keeps the unswapped per-leaf index lists
   of the buckets a run has hashed — 2.75 GB per 11.4-day bucket — so a
   bucket hashed for one proof type is a lookup for the next two. Over
   budget every one of them bypasses or evicts rather than grows, so these
   are real bounds.

Worst case is therefore ~300 GB, at `2p8d_m31` and `5p7d_m32`. The 2^31 size
inside the same run is an order of magnitude smaller and its caches are
dropped before 2^34 starts.

**Why the deep chunk cache matters here:** a chunk proof against an uncached
dense filter recomputes every sibling subtree hash, `O(2^m / lam)` hashes.
Measured on the laptop at 0.40 / 1.17 / 4.67 ms per opening at m = 20 / 22 /
24 — dead linear in the chunk count, which extrapolates to ~600 ms at m = 31,
and a year-old probe at the 2.8-day window opens 129 buckets. With the cache
in the hierarchy, per-probe prove time is FLAT in m (measured 0.54 / 0.56 /
0.58 ms at m = 24 / 26 / 28 against 5.2 / 19.6 / 53.2 without it).

## Expected wall time

A cell is ~84 sweeps (two sizes × three proof types × 16 epoch points or ~10
ladder points), and what a sweep costs is the in-bucket nodes its probes'
paths open: the ancestors of every pinned leaf in the target bucket, which no
cache can hold because the sweep's planted entries live under them. Hashing
each of those nodes from its own entries would cost several bucket-widths of
keyed BLAKE3 per sweep — billions of entries at the 11.4-day window, hours
per cell.

So each sweep **hashes its target bucket once** into per-leaf index lists
(`LeafLists`, ~5 s for an 11.4-day bucket on 24 cores, and only once per
bucket per run — the store above hands it to the next proof type) and builds
the nodes it needs from them before the warmup (`precompute_sweep`): linear
merges up the sparse levels, dense ORs above, deep caches in parallel across
nodes. The warmup then finds them. Expect ~10–20 s per sweep at 11.4 days,
less at the shorter windows: **a cell should be well under an hour**, the
hierarchy build (~40 s at 2^34) and the ECVRF per probe aside. Per sweep the
bench prints two lines of this shape (the numbers here are illustrative):

```
[sweep 7 precompute wall: 12.3s | lists built 0 hit 1 (0.0s, store 31.2 GB) | sparse 4.1s dense 6.8s | nodes 391 (15 dense, 28.90 GB, 0 refused) | running views 0 (0.0s)]
[sweep 7 warmup wall: 1.4s | ... | nodes computed 3 (49152 leaves) cached 712 | ...]
```

What to check if a cell runs long: `refused` must be 0 (a refused node means
the batch cache is over its cap and the probe pass will recompute it, once
per probe); `lists built` should be 1 for the first proof type's sweeps and
0 (`hit 1`) for the two after it; the warmup line's `nodes computed` should
be a handful — those are false-positive descents outside the target bucket,
which the hierarchy's depth rule keeps under ~0.5 per probe; and the
`[hashing ... ratio=...]` line per (size, m, proof type) should be a small
number again (the hierarchy's 1–3 levels plus each distinct bucket once),
not tens. `"sweep_precompute": false` in a suite switches to per-node
hashing for an A/B; the bytes are identical either way (`cargo test
--release --bin virtual_bench`, `precompute_matches_the_walk_node_for_node`).

The precompute and the cache fills are parallel across cores — including
the dense deep-cache builder, whose parallel twin
(`compute_chunk_tree_cache_par`) is byte-identical to the serial one. The
prove and verify paths are single-threaded: each probe's proof is generated
on one thread against caches that were already built, so `prove_ms` /
`verify_ms` measure proving and verifying alone.

## What consumes the CSVs

`python/generate_grid_results.py` draws the lookup and monitor figures,
including the privacy figures, from `results/grid_bucketed/` (or a rate
subdirectory, `--results`), with `rust/target/grid/tradeoff_grid.csv` (from
`cargo run --release --bin tradeoff_grid`, the Feb-2026 cells) as the
auditor-state predictor — at another rate, the matching `--preset` run via
`--predictor`. The CSVs hold three proof types per cell; the script
separates them by `proof_type`.

## The smoke

`grid_smoke.json` runs the same shape at 2^20 entries (100 leaves, 16-leaf
buckets, three m values) in seconds, writes `target/grid_bucketed/`, and is
what says the ladder produces all
three proof types and that every generated proof verifies; each rate
directory has its own (above). Every cell's own file, in all three
directories, is checked for parsing and for its invariants — power-of-two
windows, `m <= 32`, cap 0, the directory's rate, a non-empty open bucket at
both sizes, the second size and its bucket count, the ladder's shape, output
outside `results/` for nothing but these — by `tests/test_grid_configs.rs`,
which runs in the ordinary suite.
