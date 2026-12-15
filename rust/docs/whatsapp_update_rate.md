# WhatsApp key-transparency update rate: what Aegon claims, what the audit buckets show

Where the "WhatsApp scale" figures come from, why they disagree with the Aegon
paper, what WhatsApp's public audit data showed when it was pulled
(2026-10-14 and 2026-10-26), and what the measured rate does to every
parameter the project is sized with (§5, the canonical statement; everything
else in the repository points here).

**Bottom line.** WhatsApp moved to a new key-transparency directory in March
2026. Its update rate, measured on 2026-10-25/26, is about 2.2 times the
10,500 key changes per 30-second epoch in the February and October traces:
**23,000**, from a measured day mean of 22,945 (§3). Aegon's audit-bandwidth
figure matches the measured traffic. Its 1,250 updates per second is an
inference, and it is closer to the measured rate of tree insertions than to
the rate of key changes. Our audit-proof advantage does not depend on the
rate: it is about 410 to 470 times at m = 30. The new directory writes stale
markers, with the same constant as the old one (§3).

## 1. What Aegon says

Aegon: Self-Auditable Key Transparency (Hafezi, Shirzad, Bünz, Lewi, George,
Bonneau; IACR ePrint 2026/1681, https://eprint.iacr.org/2026/1681, version
dated 2026-08-15). Every WhatsApp figure in it is said to come from public
sources: WhatsApp's whitepaper, Meta's announcements and Cloudflare's auditor
dashboard.

| Claim | Where |
| :---- | :---- |
| Epochs last roughly 30 to 60 seconds | §1.2, p. 6 |
| Each epoch typically holds 50,000 to 100,000 updates | §1.2 |
| Average throughput is about 1,250 updates per second, "inferred from the audit proof size" | §1.2; also §7.2 |
| The tree has over 100 billion nodes, average depth about 36.5 | §1.2 |
| About 1.74 million epochs since deployment | §1.2 |
| Auditing costs \|Δ\| × depth × 32 bytes per epoch, "nearly 80 MB every minute", over 100 GB per day | §1.2 |
| The tree grows by roughly 75,000 entries per minute | §1.2 |
| Peak lookup load reaches about 2,000 lookups per second | §9.3 |

The 1,250 per second is not a count. It divides the audit bandwidth by an
assumed 36.5 × 32 = 1,168 bytes per update.

## 2. What we measured

### Source and method

The traces come from WhatsApp's public audit buckets, through AKD's
`whatsapp_kt_auditor` example patched by
`rust/scripts/akd_whatsapp_kt_auditor.patch` (§6). The patch adds a `-s` scan
subcommand that decodes each epoch's audit proof and counts its inserted
leaves, and a `--v2` flag for the second bucket.

| Bucket | Domain | State |
| :---- | :---- | :---- |
| v1, the original protocol | `d1tfr3x7n136ak.cloudfront.net` | Stopped at epoch 2,026,881 on 2026-03-13 |
| v2, the new protocol | `d4ttn6vhp3mg0.cloudfront.net` | Live, epoch 1,336,515 on 2026-10-14 |

The scraper classifies each inserted leaf using the protocol's stale-marker
value. In AKD, an update inserts two leaves: the new version, plus a marker
recording that the old version is stale. A new key inserts one leaf. Every
marker in a configuration carries the same constant value, so for v1:

- updated keys = stale markers
- new keys = fresh leaves − stale markers

### Data

- `rust/data/oct_1_2025.csv` and `rust/data/feb_1_2026.csv` are the original
  traces, about 3,000 consecutive v1 epochs each.
- `rust/data/whatsapp_kt_20261014/` holds the 2026-10-14 pull. For each
  bucket there is a `*_recent.csv` with the last 120 consecutive epochs, and a
  `*_samples.csv` with 24 pairs of consecutive epochs spread over the preceding
  24 hours. Its v2 files predate the stale-marker fix (§3), so their
  `updated_keys` is 0 and `new_keys` counts every insertion.
- `rust/data/whatsapp_kt_20261026/` holds the 2026-10-26 rescan of v2 with
  the fix, in the same layout; it is the measurement behind the 23,000 rate.
- `rust/scripts/scrape_whatsapp_kt.sh` produced both pulls.

### Results

Every period below is a full day, so the means include the daily cycle.

| Period | Key changes per 30-s epoch | Leaf insertions per epoch | Audit proof per epoch | Bytes per key change |
| :---- | ----: | ----: | ----: | ----: |
| v1, 2025-10-01 | 10,716 | 20,614 | 20.9 MB | 2,045 |
| v1, 2026-02-01 | 10,263 | 19,840 | 20.3 MB | 2,078 |
| v1, 2026-03-12 to 13, last day | 20,978 (5,532 new, 15,445 updated) | 36,423 | 36.1 MB | ~1,800 |
| v2, 2026-10-13 to 14 (Tue–Wed) | ~24,000 inferred from the insertions at §3's 46% marker share | 44,716 | 42.3 MB | ~1,760 |
| v2, 2026-10-25 to 26 (Sun–Mon) | **22,945** (3,141 new, 19,805 updated), measured | 42,750 | 40.7 MB | 1,860 |

- **Epoch interval.** Both buckets publish every 30.0 seconds in steady state.
  v1 averaged 30.0 seconds over 119 consecutive gaps, and v2 30.0 seconds,
  ranging from 29 to 31.
- **Daily cycle.** On its last day, v1 ranged from 27,000 to 55,000 leaf
  insertions per epoch. v2 ranges from 28,000 to 67,000. A bulk migration
  would not follow the time of day, so v2 is carrying ordinary traffic.
- **Onboarding.** In March 2026, v2 was onboarding. Epochs ran 5 seconds apart,
  carried around 40,000 keys each, and the scraper counted every key as new. By
  October that had ended.
- **Cost per leaf.** AKD's cost is about 1 KB per inserted leaf: 1.04 to 1.05 KB
  in the traces, 1.0 in March, 0.97 in v2.

## 3. Does v2 write stale markers? Yes, with v1's constant

AKD's open-source code includes WhatsApp's v1 configuration, whose stale
marker is H(EMPTY_VALUE). It does not include v2's. Checked against the
experimental configuration's marker (all zeros), v2's insertions contain
none, so a scan reports zero updates and counts all 44,716 leaves as new
keys — seven months of 150 million new keys a day, which is not plausible.
Until the marker is known the rate has three readings: 22,400 key changes
per epoch (markers, every change an update), 25,800 (markers, v1's mix of
new and updated keys) and 44,700 (no markers).

**The check** (the patch's `-v` subcommand): rank one epoch's inserted values by how
often they repeat. A real key's value is unique, so a value shared by
thousands of leaves is the marker. On three consecutive v2 epochs at the
daily peak:

| Epoch (2026-10-14 13:40 UTC) | Insertions | Most repeated value | Share | Key changes | New | Updated |
| :---- | ----: | :---- | ----: | ----: | ----: | ----: |
| 1,336,513 | 62,548 | `2d3adedf…f592e213`, 28,638 times | 45.8% | 33,910 | 5,272 | 28,638 |
| 1,336,514 | 62,239 | the same, 28,463 times | 45.7% | 33,776 | 5,313 | 28,463 |
| 1,336,515 | 60,749 | the same, 27,735 times | 45.7% | 33,014 | 5,279 | 27,735 |

Every other value appeared exactly once. The repeated value IS v1's marker,
H(EMPTY_VALUE): v2 kept the constant. So v2 writes markers, about 84% of its
key changes at the peak are updates, and the patched scraper classifies v2
like v1 (`stale_value` returns H(EMPTY_VALUE) for both buckets, so a `-s`
scan's `updated_keys` column is right for v2).

**What the rate is.** Key changes = insertions − markers. The three epochs
admit two readings of the day mean, which is why a whole day was rescanned
(its result follows the command). Taking the markers as a constant 45.7% share of the
44,716 day-mean insertions gives 24,300 key changes per epoch. Taking new
keys as a constant ~5,300 per epoch — they were 5,272 to 5,313 here and 5,532
on v1's last day, so the registration rate has not moved and the growth since
March is all in updates — gives (44,716 + 5,300) / 2 = 25,000. (The rescan
settled it at 22,945: the peak epochs' new-key count does not hold over the
day.)

**The rescan** (the v2 bucket only; with the patched AKD built as in §6,
from the repository root):

```bash
BUCKETS=v2 AKD_DIR=<patched AKD checkout> OUT=rust/data/whatsapp_kt_<date> \
  bash rust/scripts/scrape_whatsapp_kt.sh
```

`v2_recent.csv` (120 consecutive epochs) and `v2_samples.csv` (24 pairs
spread over the preceding day) then carry real `new_keys` and
`updated_keys`. The rate is the mean of `new_keys + updated_keys` over
`v2_samples.csv` — the day, not the peak.

**Result (the 2026-10-26 rescan, `rust/data/whatsapp_kt_20261026/`; about 15
minutes to pull).** Over the 48 sampled epochs, 2026-10-25 16:31 to
2026-10-26 15:31 UTC:

| | per 30-s epoch |
| :---- | ----: |
| Key changes, day mean | **22,945** (p50 22,686; 14,633 at night, 32,756 at the afternoon peak) |
| of which new keys | 3,141 (13.7%; 1,592 to 4,979 — not constant over the day) |
| of which updated keys | 19,805 (12,955 to 27,905) |
| Leaf insertions | 42,750 (markers 46.3% of them; v1 had 46.0% in October 2025) |
| Audit proof | 40.7 MB; 1,860 bytes per key change, 998 per insertion |
| Per second | 765 key changes, 1,425 insertions |

The 120 consecutive afternoon epochs average 31,412 key changes (4,764 new).
Epochs are 30.0 seconds apart (28 to 32). So the "constant new keys" reading
above was wrong — new keys follow the daily cycle too — and the day mean sits
at the lower reading.

The sampled day spans a Sunday afternoon. The 2026-10-13/14 pull was Tuesday
to Wednesday and carried 4.6% more insertions (44,716); at the marker share,
which is stable at 45.7 to 46.3% across every epoch classified, that is about
24,000 key changes — a weekday runs about 5% above this day, and the Feb-2026
convention (a Wednesday and a Sunday averaged into 10,500) would put a week at
about 23,500. **The design rate is 23,000: the measured day, rounded — 2.2x
the Feb-2026 rate.** Quote "about 23,000 key changes per 30-second epoch
(22,900 measured over a Sunday–Monday, about 24,000 on a weekday)". The
predictor preset (`tradeoff_grid --preset rate23000`), the grid cells
(`src/bin/grid/rate23000/`) and the 2^31 store of §5 are all at 23,000. A
weekday rescan (any Tuesday to Friday afternoon, 15 minutes) would sharpen
the quoted range.

## 4. Reconciling with Aegon

- **The bandwidth matches.** v2's audit proofs (2026-10-13/14) are 42.3 MB per 30-second
  epoch, or 85 MB per minute and about 122 GB per day. That matches Aegon's
  "nearly 80 MB every minute" and "over 100 GB per day".
- **The 1,250 per second counts tree insertions, not key changes.** 85 MB per
  minute at the measured 0.97 KB per leaf is about 1,490 leaf insertions per
  second. Aegon's estimate assumes 1,168 bytes per update, and lands near that
  insertion rate. v2 does write stale markers like v1 (§3), so the key-change
  rate is about 765 per second over a Sunday–Monday, about 800 on a weekday.
- **Onboarding doesn't explain Aegon's figure.** v2's onboarding had ended long
  before the paper's date, and its steady traffic matches Aegon's bandwidth.
- **Aegon's snapshot may be older than the paper.** This is an inference.
  Aegon's "1.74 million epochs since deployment" matches v1's counter in early
  December 2025, about 64 days after epoch 1,556,952 on 2025-10-01. v2's counter
  was far lower then. If the deployment figures come from that time, v1 was
  carrying about 10,500 key changes per epoch, and its audit proofs were about
  42 MB per minute, not 80.

## 5. What this means for our numbers

**The audit-proof ratio doesn't depend on the rate.** Both systems pay a fixed
cost per update. Ours is a fit across all 6,202 trace epochs at m = 30: 3.9 KB
per epoch plus 4.0 bytes per key. Per key it falls slightly as epochs grow,
from 4.40 bytes at 10,500 keys to 4.11 at 44,700. What moves the ratio is
WhatsApp's mix of new keys and updates, since an update costs AKD two leaves
and us one entry.

Ratio against the traces, by filter size:

| Filter size | Our bytes per key | Ratio to WhatsApp |
| :---- | ----: | ----: |
| m = 27 | 3.65 | 565x |
| m = 29 | 4.15 | 497x |
| m = 30 | 4.40 | 469x |
| m = 31 | 4.65 | 444x |
| m = 32 | 4.90 | 421x |

At m = 30, the store's configuration:

| Period | Ratio |
| :---- | ----: |
| Traces, October 2025 and February 2026 | 470x |
| v1, last day | ~420x |
| v2, if it writes stale markers | ~410x |
| v2, if it writes none | ~240x |

**Quoting.**

- **The rate.** Quote it with its date. "About 10,500 key changes per 30
  seconds" is accurate for October 2025 to February 2026. The rate measured
  2026-10-25/26 is 23,000 — 2.2x (§3; 22,945 over a Sunday–Monday, about
  24,000 on a weekday).
- **The audit-proof ratio.** "500 times" is the m = 29 figure. Quote "about
  470 times" at m = 30 against the traces, and "over 400 times" at the
  measured v2 rate (v2 does write stale markers, §3).
- **Everything else.** Each result is at one rate; say which when quoting
  one. At 10,500: the bundle comparison (`results/kt_compare_*`), the three
  committed Feb grid cells and the serving run on the 10,500 store. At
  23,000: the ten grid cells (`tradeoff_grid --preset rate23000`,
  `src/bin/grid/rate23000/`, results in `results/grid_bucketed/rate23000/`,
  read in `docs/virtual_bench_bucketed_spec.md` §10 "The grid at the measured
  rate": the bytes model holds to −2% to +5% at nine cells, +9% at the
  25%-FP one, and a bucket costs 3–11% more than the Feb cell at the same m
  and twice the window) and the serving run on the 23,000 store (below). The
  44,700 column (`--preset rate44700`, `rate44700/`) stays as the upper
  bound, model only.

### What the measured rate does to the parameters

Arithmetic over the crate's own models (`tradeoff_grid`, `fmn_capacity`), not
a rerun. `k = 2` throughout. A bucket root's filter has `draw = 2 · entries /
2^m` of its bits drawn at close, `load = 1 − e^(−draw)` of them set, and a
false-positive rate of `load²`. Two 2026 columns are carried below: **23,000**,
the rate §3 measured (v2 writes markers), and 44,700, the no-marker reading,
kept as the upper bound.

**The forest.** One leaf per 30-second epoch, so the rate sets how many
leaves a store holds, how far back a bucket of a given size reaches, and how
much of a year's traffic the server-driven refresh of 3 billion keys would be
(+2,854 key changes per epoch):

| Rate, key changes per epoch | 2^31 entries span | Leaves at 2^31 | One year of entries | Annual refresh |
| :---- | ----: | ----: | ----: | ----: |
| 10,500 (Oct 2025 to Feb 2026) | 71.0 d | 204,523 | 1.10·10^10 = 2^33.4 | +27% |
| 23,000 (v2, measured, §3) | 32.4 d | 93,369 | 2.42·10^10 = 2^34.5 | +12% |
| 44,700 (v2 if it wrote no markers: the upper bound) | 16.7 d | 48,043 | 4.70·10^10 = 2^35.5 | +6% |

**The grid shifts one unit of m per doubling of the rate.** `m ≤ 32` is the
ceiling (the bit-position width, `ef::MAX_COMPRESSIBLE_M`). Each cell below
names the `m` at which a window's bucket root closes at about 35%, 17.5% and
9% of its bits drawn (at 23,000: 35.1 / 17.6 / 8.8% drawn = 8.8 / 2.6 /
0.71% FP; at 44,700: 34.1 / 17.1 / 8.5% = 8.4 / 2.5 / 0.67%; at 10,500 the
same pattern sits at 32 / 16 / 8% drawn = 7.5 / 2.2 / 0.6% FP, because
23,000 is 9.5% over a clean doubling of 10,500 and 44,700 is 6.4% over a
quadrupling). A parenthesised `m` is above the ceiling and cannot be
deployed:

| Window (`bucket_leaves`) | 10,500 | 23,000 | 44,700 |
| :---- | :---- | :---- | :---- |
| 0.7 d (2048) | | | 29 / 30 / 31 |
| 1.4 d (4096) | | 29 / 30 / 31 | 30 / 31 / 32 |
| 2.8 d (8192) | 29 / 30 / 31 | 30 / 31 / 32 | 31 / 32 / (33) |
| 5.7 d (16384) | 30 / 31 / 32 | 31 / 32 / (33) | 32 / (33) / (34) |
| 11.4 d (32768) | 31 / 32 / (33) | 32 / (33) / (34) | (33) / (34) / (35) |

One step of `m` below a row's first entry is a ~70%-drawn, ~25%-FP filter
(70.2% / 25.4% at 23,000, 68.3% / 24.5% at 44,700): the 11.4 d row's cheap
end at 10,500 (m = 30, the Feb grid's own asymmetry, 64% / 22%), the 5.7 d
row's at 23,000 and the 2.8 d row's at 44,700. **The 10,500 store's shape
(5.7 d, m = 30) is 70% drawn / 25% FP at 23,000 and 136% / 55% at
44,700.** The 5.7 d window itself stays reachable at ~8.5% FP at both rates
(m = 31, m = 32); the 11.4 d window does at 23,000 only (m = 32).

**What a reader pays does not move with the rate; what an auditor can afford
does.** From `tradeoff_grid --preset rate23000` and `--preset rate44700`
(the model, validated at k = 2 against the measured cells: −6% to +3% at the
three Feb cells, −2% to +5% at nine of the ten 23,000 cells and +9% at the
25%-FP one; the measured table is in the bench spec §10; the output is
below, its sizes in KiB):

- A covered bucket costs 0.90 to 1.08 KiB at every cell on or below the ~8.5%
  diagonal, at all three rates (one 33-byte sibling per unit of m; 1.25 to
  1.26 KB at the ~25%-FP cells, the false-positive descents). So a year-old lookup is
  set by the window alone: about 124 to 142 KB over 129 buckets at 2.8 d, 70
  to 79 KB over 65 buckets at 5.7 d, 42 to 45 KB over 33 buckets at 11.4 d,
  the same figures as the Feb-2026 grid, and the windows the new rates add
  cost 240 to 264 KB over 257 buckets at 1.4 d and 470 to 500 KB over 514
  buckets at 0.7 d. Verification is one ECVRF per bucket covered (0.0705 ms on
  the laptop, about 2.7x that on the server machines): 18.6 ms for a year at
  1.4 d, 37 ms at 0.7 d.
- The auditor's necessary state is fixed by the load at close, not by the
  rate: 1.84 × 2^m/8 on 23,000's 8.8% diagonal (123 / 247 / 493 / 987 MB at
  m = 29 / 30 / 31 / 32), 1.10× at 2.6% FP, 0.64× at 0.71%, 2.84× at 25.4%
  (1.80 / 1.08 / 0.63 / 2.80× at 44,700's slightly lighter loads). Its
  per-epoch merkleize is 138 / 276 / 552 / 1104 ms at those m. **At the
  measured rate the same auditor memory and time buy half the privacy window (a
  quarter at the 44,700 upper bound); equivalently, keeping a window costs
  one more bit of m (two at 44,700), which doubles (quadruples) the
  auditor's state and its per-epoch merkleize.** The leaf-merge term is
  MEASURED at 23,000 (`C4_FILL=23000 C4_EPOCHS=300 C4_M=30|31|32 cargo test
  --release --test test_kt design_point_auditor_cost -- --ignored
  --nocapture`, laptop): 85.1 / 107.6 / 130.9 ms at m = 30 /
  31 / 32, linear (62.6 at m = 29 by the line) and 16 to 42% above the
  65,536-fill calibrated model that stood in for it. Totals 202 / 362 / 661 /
  1236 ms per epoch at m = 29 to 32, a 0.7 to 4.1% duty cycle; the rebuild's
  cell (5.7 d, m = 31) is 661 ms, 2.2%. At 44,700 the merge is still that
  model (109 to 165 ms; totals 249 / 405 / 700 / 1271 ms).

**Store size at 2^31 entries**, in GB, from `fmn_capacity --project 31 --m <m>
--k 2 --lam 256 --min-meta-level 0 --max-entries-per-leaf 0 --entries-per-leaf
<rate> --trie-top-depth <d> --bucket-leaves <L> --tiers design`, with the
persisted trie-top depth keeping about 11 entries per sub-trie (d = 10 / 11 /
12 at the three rates):

| Rate (d) | Window | m = 29 | m = 30 | m = 31 | m = 32 |
| :---- | :---- | ----: | ----: | ----: | ----: |
| 10,500 (10) | 2.8 d | 294 | 376 | 539 | |
| | 5.7 d | | 378 | 542 | 869 |
| | 11.4 d | | 379 | 544 | 873 |
| 23,000 (11) | 1.4 d | 246 | 284 | 358 | |
| | 2.8 d | | 286 | 361 | 509 |
| | 5.7 d | | 286 | 362 | 512 |
| | 11.4 d | | | | 513 |
| 44,700 (12) | 0.7 d | 227 | 246 | 283 | |
| | 1.4 d | | 248 | 286 | 361 |
| | 2.8 d | | 249 | 288 | 364 |
| | 5.7 d | | | | 365 |

The store shrinks with the rate at a fixed (window, m): the filter artifacts
(chunk-tree caches and dense band, two thirds of the total) scale with the
leaf count, 2^31 / rate, while the entry log, identities and label index
(183 GB) are per entry and do not move. Along the 8.4% diagonal at a fixed
window it is roughly rate-invariant: 5.7 d costs 378 GB at 10,500 / m = 30,
362 at 23,000 / m = 31 and 365 at 44,700 / m = 32.

#### Predictor output (`tradeoff_grid --preset …`)

The two presets' cells and reader tables as the bin prints them. The
explanatory lines, the flat-design table between the two tables and the
provenance block after them are omitted: `merge ms` is MEASURED at 23,000 and
the 65,536-fill calibrated model at 44,700, and `store GB` is the table above.
The reader table's sizes are KiB (1024 bytes); the bin's CSV has bytes.

```text
$ tradeoff_grid --preset rate23000
Rate 23000 entries/epoch, 30-second epochs, k = 2, lam = 256; forest 2^31 entries = 93369 leaves in 10 MMR trees.
--- The cells: configuration, and what the auditor must hold (MB are decimal, 10^6 bytes) ---
  window    m     days  entries/bkt   load%     FP% state max MB state avg MB   x 2^m/8 | as built: +MB  carry MB merkle ms  merge ms total ms   duty%
----------------------------------------------------------------------------------------------------------------------------------------------------------------
    4096   29      1.4      9.421e7    29.6    8.76          123           62      1.84 |            67       462       138      62.6      202    0.67
    4096   30      1.4      9.421e7    16.1    2.59          148           74      1.10 |           134       557       276      85.1      362    1.21
    4096   31      1.4      9.421e7     8.4    0.71          173           86      0.64 |           268       712       552     107.6      661    2.20
    8192   30      2.8      1.884e8    29.6    8.76          247          123      1.84 |           134       924       276      85.1      362    1.21
    8192   31      2.8      1.884e8    16.1    2.59          297          148      1.11 |           268      1114       552     107.6      661    2.20
    8192   32      2.8      1.884e8     8.4    0.71          346          173      0.64 |           537      1423      1104     130.9     1236    4.12
   16384   30      5.7      3.768e8    50.4   25.44          381          190      2.84 |           134      1540       276      85.1      362    1.21
   16384   31      5.7      3.768e8    29.6    8.76          493          247      1.84 |           268      1848       552     107.6      661    2.20
   16384   32      5.7      3.768e8    16.1    2.59          593          297      1.11 |           537      2227      1104     130.9     1236    4.12
   32768   32     11.4      7.537e8    29.6    8.76          987          493      1.84 |           537      3695      1104     130.9     1236    4.12

--- What a reader pays: lookup by age, monitor by window (KiB = 1024 bytes; the CSV has bytes) ---
  window    m     days buckets  bkt KiB  lookup KiB  lkp vfy ms monitor KiB  mon vfy ms  store GB
----------------------------------------------------------------------------------------------------------
    4096   29        1       1     0.96         9.8        0.09         2.4        0.08       246
    4096   29        7       5     0.96        12.5        0.38         6.3        0.37       246
    4096   29       30      22     0.96        28.9        1.61        22.7        1.60       246
    4096   29       90      64     0.96        69.3        4.65        63.2        4.64       246
    4096   29      365     257     0.96       255.2       18.63       249.0       18.62       246
    4096   30        1       1     0.90        10.1        0.09         2.4        0.08       284
    4096   30        7       5     0.90        12.5        0.38         6.1        0.36       284
    4096   30       30      22     0.90        27.9        1.61        21.5        1.59       284
    4096   30       90      64     0.90        65.8        4.64        59.4        4.63       284
    4096   30      365     257     0.90       240.3       18.60       233.9       18.59       284
    4096   31        1       1     0.91        10.4        0.09         2.5        0.08       358
    4096   31        7       5     0.91        12.7        0.38         6.1        0.36       358
    4096   31       30      22     0.91        28.2        1.61        21.6        1.59       358
    4096   31       90      64     0.91        66.3        4.64        59.7        4.63       358
    4096   31      365     257     0.91       241.3       18.60       234.7       18.59       358
    8192   30        1       1     1.00        11.8        0.09         2.6        0.08       286
    8192   30        7       3     1.00        11.3        0.23         4.6        0.22       286
    8192   30       30      11     1.00        19.4        0.81        12.7        0.80       286
    8192   30       90      32     1.00        40.4        2.34        33.7        2.32       286
    8192   30      365     129     1.00       137.5        9.37       130.8        9.36       286
    8192   31        1       1     0.94        12.2        0.09         2.6        0.08       361
    8192   31        7       3     0.94        11.5        0.23         4.5        0.22       361
    8192   31       30      11     0.94        19.0        0.81        12.0        0.80       361
    8192   31       90      32     0.94        38.7        2.33        31.7        2.32       361
    8192   31      365     129     0.94       129.7        9.35       122.7        9.34       361
    8192   32        1       1     0.94        12.5        0.10         2.7        0.08       509
    8192   32        7       3     0.94        11.7        0.23         4.6        0.22       509
    8192   32       30      11     0.94        19.3        0.81        12.1        0.80       509
    8192   32       90      32     0.94        39.0        2.33        31.9        2.32       509
    8192   32      365     129     0.94       130.2        9.35       123.0        9.34       509
   16384   30        1       1     1.26        12.6        0.10         3.0        0.08       286
   16384   30        7       2     1.26        11.2        0.16         4.2        0.15       286
   16384   30       30       6     1.26        16.2        0.46         9.3        0.44       286
   16384   30       90      16     1.26        28.8        1.19        21.9        1.17       286
   16384   30      365      65     1.26        90.7        4.76        83.8        4.75       286
   16384   31        1       1     1.04        13.0        0.10         2.8        0.08       362
   16384   31        7       2     1.04        11.2        0.16         3.9        0.15       362
   16384   31       30       6     1.04        15.3        0.45         8.1        0.44       362
   16384   31       90      16     1.04        25.7        1.18        18.4        1.16       362
   16384   31      365      65     1.04        76.6        4.74        69.3        4.72       362
   16384   32        1       1     0.97        13.4        0.10         2.9        0.08       512
   16384   32        7       2     0.97        11.4        0.16         3.8        0.15       512
   16384   32       30       6     0.97        15.2        0.45         7.7        0.44       512
   16384   32       90      16     0.97        25.0        1.18        17.4        1.16       512
   16384   32      365      65     0.97        72.6        4.73        65.1        4.71       512
   32768   32        1       1     1.08        13.8        0.10         3.1        0.08       513
   32768   32        7       1     1.08        13.1        0.10         3.1        0.08       513
   32768   32       30       3     1.08        13.1        0.24         5.2        0.22       513
   32768   32       90       8     1.08        18.5        0.60        10.6        0.59       513
   32768   32      365      33     1.08        45.4        2.42        37.5        2.40       513
```

```text
$ tradeoff_grid --preset rate44700
Rate 44700 entries/epoch, 30-second epochs, k = 2, lam = 256; forest 2^31 entries = 48043 leaves in 11 MMR trees.
--- The cells: configuration, and what the auditor must hold (MB are decimal, 10^6 bytes) ---
  window    m     days  entries/bkt   load%     FP% state max MB state avg MB   x 2^m/8 | as built: +MB  carry MB merkle ms  merge ms total ms   duty%
----------------------------------------------------------------------------------------------------------------------------------------------------------------
    2048   29      0.7      9.155e7    28.9    8.35          121           60      1.80 |            67       452       138     108.5      249    0.83
    2048   30      0.7      9.155e7    15.7    2.46          145           73      1.08 |           134       546       276     127.2      405    1.35
    2048   31      0.7      9.155e7     8.2    0.67          169           84      0.63 |           268       700       552     145.7      700    2.33
    4096   30      1.4      1.831e8    28.9    8.35          242          121      1.80 |           134       904       276     127.4      405    1.35
    4096   31      1.4      1.831e8    15.7    2.46          290          145      1.08 |           268      1092       552     146.2      700    2.33
    4096   32      1.4      1.831e8     8.2    0.67          338          169      0.63 |           537      1399      1104     164.8     1271    4.24
    8192   30      2.8      3.662e8    49.4   24.45          376          188      2.80 |           134      1510       276     127.5      406    1.35
    8192   31      2.8      3.662e8    28.9    8.35          484          242      1.80 |           268      1808       552     146.4      701    2.34
    8192   32      2.8      3.662e8    15.7    2.46          581          290      1.08 |           537      2184      1104     165.3     1271    4.24
   16384   32      5.7      7.324e8    28.9    8.35          967          484      1.80 |           537      3617      1104     165.5     1272    4.24

--- What a reader pays: lookup by age, monitor by window (KiB = 1024 bytes; the CSV has bytes) ---
  window    m     days buckets  bkt KiB  lookup KiB  lkp vfy ms monitor KiB  mon vfy ms  store GB
----------------------------------------------------------------------------------------------------------
    2048   29        1       2     0.96         9.1        0.16         3.3        0.15       227
    2048   29        7      10     0.96        16.8        0.74        11.0        0.73       227
    2048   29       30      43     0.96        48.4        3.13        42.6        3.12       227
    2048   29       90     127     0.96       128.7        9.21       123.0        9.20       227
    2048   29      365     514     0.96       499.0       37.24       493.2       37.22       227
    2048   30        1       2     0.90         9.3        0.16         3.3        0.15       246
    2048   30        7      10     0.90        16.5        0.74        10.5        0.73       246
    2048   30       30      43     0.90        46.3        3.12        40.3        3.11       246
    2048   30       90     127     0.90       122.1        9.20       116.0        9.19       246
    2048   30      365     514     0.90       471.1       37.18       465.1       37.17       246
    2048   31        1       2     0.91         9.5        0.16         3.3        0.15       283
    2048   31        7      10     0.91        16.8        0.74        10.6        0.73       283
    2048   31       30      43     0.91        46.7        3.12        40.5        3.11       283
    2048   31       90     127     0.91       122.9        9.20       116.7        9.19       283
    2048   31      365     514     0.91       473.6       37.18       467.4       37.17       283
    4096   30        1       1     0.99        10.1        0.09         2.5        0.08       248
    4096   30        7       5     0.99        12.9        0.38         6.5        0.37       248
    4096   30       30      22     0.99        29.8        1.61        23.5        1.60       248
    4096   30       90      64     0.99        71.5        4.66        65.2        4.64       248
    4096   30      365     257     0.99       263.5       18.65       257.1       18.63       248
    4096   31        1       1     0.94        10.4        0.09         2.6        0.08       286
    4096   31        7       5     0.94        12.9        0.38         6.3        0.37       286
    4096   31       30      22     0.94        28.8        1.61        22.2        1.60       286
    4096   31       90      64     0.94        68.1        4.65        61.5        4.64       286
    4096   31      365     257     0.94       248.7       18.62       242.1       18.60       286
    4096   32        1       1     0.94        10.7        0.09         2.6        0.08       361
    4096   32        7       5     0.94        13.1        0.38         6.4        0.37       361
    4096   32       30      22     0.94        29.1        1.61        22.3        1.60       361
    4096   32       90      64     0.94        68.5        4.65        61.8        4.64       361
    4096   32      365     257     0.94       249.8       18.62       243.0       18.60       361
    8192   30        1       1     1.25        11.8        0.09         2.9        0.08       248
    8192   30        7       3     1.25        11.9        0.24         5.4        0.22       248
    8192   30       30      11     1.25        21.9        0.82        15.4        0.81       248
    8192   30       90      32     1.25        48.1        2.35        41.5        2.34       248
    8192   30      365     129     1.25       169.1        9.43       162.5        9.42       248
    8192   31        1       1     1.03        12.2        0.09         2.8        0.08       288
    8192   31        7       3     1.03        11.7        0.23         4.8        0.22       288
    8192   31       30      11     1.03        20.0        0.82        13.1        0.80       288
    8192   31       90      32     1.03        41.6        2.34        34.8        2.33       288
    8192   31      365     129     1.03       141.7        9.38       134.9        9.36       288
    8192   32        1       1     0.97        12.6        0.10         2.8        0.08       364
    8192   32        7       3     0.97        11.8        0.24         4.7        0.22       364
    8192   32       30      11     0.97        19.6        0.81        12.5        0.80       364
    8192   32       90      32     0.97        40.0        2.34        32.8        2.32       364
    8192   32      365     129     0.97       134.0        9.36       126.9        9.35       364
   16384   32        1       1     1.07        13.4        0.10         3.0        0.08       365
   16384   32        7       2     1.07        11.5        0.16         4.0        0.15       365
   16384   32       30       6     1.07        15.8        0.45         8.3        0.44       365
   16384   32       90      16     1.07        26.5        1.18        19.0        1.17       365
   16384   32      365      65     1.07        78.9        4.74        71.4        4.73       365
```

#### The 2^31 store at the measured rate

The 10,500 store (5.7 d, m = 30) is 70% / 136% drawn at 23,000 / 44,700. A
store at a new rate is rebuilt, not migrated (the cap, the trie-top depth and
the bucket size are committed). **The row built at the measured rate is the
5.7-day one at 23,000: m = 31, trie-top 11 (23,000 / 2^11 = 11.2 entries per
sub-trie; 35.1% drawn, 29.6% load, 8.8% FP), 93,369 commits to 2^31 — the
commands below are at 23,000.** The candidates at the measured rate and the
upper bound, with
`fmn_capacity --project 31`'s components (the filter artifacts — chunk-tree
caches, dense band, EF anchors — are the serving working set; the rest is
per-entry and does not move):

| rate | window (`bucket_leaves`) | m | `--trie-top-depth` | store | filter artifacts | running filter | commits to 2^31 |
| :---- | :---- | ---: | ---: | ---: | ---: | ---: | ---: |
| **23,000 (measured)** | **5.7 d (16384)** | **31** | **11** | **362 GB** | 167 GB (99 + 50 + 18) | 268 MB | 93,369 |
| 23,000 | 2.8 d (8192) | 30 | 11 | 286 GB | 90 GB (49 + 24 + 17) | 134 MB | 93,369 |
| 44,700 | **5.7 d (16384)** | **32** | **12** | 365 GB | 169 GB (102 + 50 + 18) | 537 MB | 48,043 |
| 44,700 | 2.8 d (8192) | 31 | 12 | 288 GB | 92 GB (51 + 24 + 17) | 268 MB | 48,043 |
| 44,700 | 1.4 d (4096) | 30 | 12 | 248 GB | 52 GB (25 + 11 + 15) | 134 MB | 48,043 |
| 10,500 (the 10,500 store) | 5.7 d (16384) | 30 | 10 | 378 GB | 181 GB (108 + 55 + 19) | 134 MB | 204,523 |

The trie-top depth keeps about 11 entries per persisted sub-trie
(rate / 2^d). **The 5.7-day window at 23,000, m = 31** (bold row) is the one
built: the 10,500 store is at that window too, so what the rate costs is
visible as one more bit of m. **The build (93,369 commits) passes
`fmn_capacity --dir` at 2^31 entries in 93,369 leaves, 372 GB on disk — the
362 GB the projection models plus 9.4 GB of epoch bundles the projection does
not include. The one flag it prints, label index "OVER CAP +0.3%", is the
`.idx` bucket-offset tables (8 B per 128–256 records) that the cap formula
omits, not a store fault.** The 2.8-day rows keep m one lower and the store
80 GB smaller at half the privacy window; their 92 GB of filter artifacts
would also nearly fit the serving machine's 128 GB job, where the 5.7-day
rows' 170 GB, like the 10,500 store's 181, leave uniform lookups bound by the
drive at saturation (the 10,500 store's load ladder: 1.66 GB/s, 25k IOPS,
7.4 ms mean read latency, 10 of 16 workers blocked). Confirm the chosen row
before building — the modeled line must match the table:

```sh
cd rust
# 23,000 (the measured rate; prints `modeled 362.2 GB`):
target/release/fmn_capacity --project 31 --m 31 --k 2 --lam 256 --min-meta-level 0 \
  --max-entries-per-leaf 0 --entries-per-leaf 23000 --trie-top-depth 11 --bucket-leaves 16384 --tiers design
# 44,700 (the upper bound, not built):
target/release/fmn_capacity --project 31 --m 32 --k 2 --lam 256 --min-meta-level 0 \
  --max-entries-per-leaf 0 --entries-per-leaf 44700 --trie-top-depth 12 --bucket-leaves 16384 --tiers design
```

Then the build, as in the README's "Build the store" with the row's values
(`--warmup-batch` IS the leaf: one leaf per commit, cap 0 — v2's diurnal
peak is ~67k, so the cap stays 0). Under `nohup`/`tmux`; expect a day or
more, as the 10,500 build was (~26 h for the same 2^31 entries):

```sh
# 23,000 → target/store-r23000 (93,369 commits of one 23,000-entry leaf)
target/release/fmn_loadgen in-process --dir target/store-r23000 \
    --m 31 --max-entries-per-leaf 0 --trie-top-depth 11 --bucket-leaves 16384 \
    --min-meta-level 0 --tiers design --seed 42 --no-verify-replay --verify-fraction 0 \
    --existing-labels 0 --warmup-labels 2147483648 --warmup-batch 23000 \
    --secs 10 --tick-ms 0 --closed-workers 8 --ingest-threads 16 \
    --label-index disk --label-index-flush-entries 4194304 --detach
# (44,700, if the upper bound were ever built: --dir target/store-r44700
#    --m 32 --trie-top-depth 12 --warmup-batch 44700)
# Resume after an interruption: the committed entry count C from
#   target/release/fmn_capacity --dir <store> --tiers design
# then the same command with --existing-labels C --warmup-labels $((2147483648 - C)) --fast-open
target/release/fmn_capacity --dir <store> --tiers design      # PASS before the marker
touch <store>/.build-complete
```

**The serving run** on the 23,000 store: `serving_bench.sh` with every
committed value named (`M`, `TRIE_TOP`, `BUCKET_LEAVES` — the script's
defaults are the 10,500 store's), `LOAD=1`, and one more mix than the 10,500
store's run. There `recent:8` filled the 80 GiB budget too (its warm-up
settled at 100%), so neither lookup ladder had a resident working set;
`recent:64` (mean 1/64 of the forest from the head, under two buckets at
either rate) is the control — a warm-up line that settles below 100% of
budget is the one that measures proving alone:

```sh
STORE_DIR=target/store-r23000 EXISTING=2147483648 N_LOG2=31 M=31 TRIE_TOP=11 BUCKET_LEAVES=16384 \
LOAD=1 LOAD_MIXES=uniform,recent:8,recent:64,absent LOAD_FILTER_CACHE_MB=81920 SKIP_TEST=1 \
bash scripts/serving_bench.sh
```

The rate directory's ten grid cells run one at a time on a 500 GB machine
(a cell's hierarchy plus caches runs to ~320 GB — not the 128 GB serving job):
`cargo run --release --bin virtual_bench -- --config src/bin/grid/rate23000/<cell>.json`.

**Measured** (`results/serving/rate23000/`, 2026-10-28; 16 cores, 128 GiB
cgroup, one NVMe gated at 100k IOPS / 1.6 ms p99.99), against the 10,500
store's run (`results/serving/rate10500/`, 2026-10-26, same machine and job
shape). Read with the ladder's three-way rule (CPU-, drive-
or lock-bound):

| what | the 23,000 store (m = 31, 93,369 leaves) | the 10,500 store (m = 30, 204,523 leaves) |
| :---- | :---- | :---- |
| lookups, working set resident (`recent:64`: 26 GiB of filters, 32% of the 80 GiB budget, hit rate 100%, drive idle) | **CPU-bound: 7,697/s at 16 workers = 481/s/core**, p50 2.1 / p99 3.0 ms, scaling 0.89x; 542/s on one core at 1.4 ms user + 0.2 ms sys per lookup | no resident point (`recent:8` filled the budget) |
| lookups, uniform over 2^31 (working set beyond any budget) | **drive-bound: 157/s at 8 and 16 workers**, NVMe at 1.34 GB/s = 5.6k reads/s of ~240 KB, r_await 9.3 ms, 9 of 16 workers blocked, 9.0 MB read per request | 271/s at 16, 1.66 GB/s at 25k reads/s of ~66 KB, 6.5 MB per request |
| monitors of absent labels | **16,143/s at 16 workers = 1,009/s/core**, p50 0.9 / p99 2.8 ms; cores 69% busy, the balance the label-index probe (~2 reads of ~7 KB per request at 0.18 ms); 825/s on one core at 0.63 ms CPU | 11,764/s = 735/s/core, cores 92% busy, 1.21 ms CPU |
| single-worker `lookup-steady` (131 GiB cache) | 115 req/s, p50 7.1 / p99 30 ms, 13.0 KB, 2.3 MB read per request, 1.7 ms user + 1.9 ms sys | 149 req/s, 6.0 / 18.8 ms, 15.8 KB, 1.6 MB, 2.1 + 1.3 ms |
| single-worker `mon-steady` | 588/s, p50 1.5 / p99 4.6 ms, 4.1 KB | 466/s, 2.0 / 4.7 ms, 7.5 KB |

Not lock-bound anywhere (replaced/misses 0.5–0.6% on the drive-bound mixes,
under the 1% trigger; utilization per worker flat across the monitor rungs).
The lookup repeat-seed spread is 9% (126 vs 115 req/s), wider than the
10,500 run's; the monitor steady-vs-repeat gap (588 vs 854) is page-cache
state, as there.

**What the extra bit of m costs the server, at the same 5.7-day window:**
every filter artifact a cache miss fetches is twice the size, so a uniform
lookup reads 1.6 → 2.3 MB at one worker and 6.5 → 9.0 MB at sixteen, which is
the whole of the drive-bound ceiling's fall (271 → 157/s) and of the
single-worker cell's (149 → 115/s). CPU per lookup FELL, 2.1 → 1.7 ms: the
forest is 93,369 leaves instead of 204,523, so proofs cover fewer levels and
buckets (13.0 vs 15.8 KB), and monitors are 26–37% faster at half the bytes
(7.5 → 4.1 KB). The rate costs the server drive bandwidth, not CPU. In one
sentence: *a 372 GB store of 2^31 entries at the measured rate, served by 16 cores in
a 128 GiB job from one NVMe, does 7,700 lookups/s (481/s/core) with the
working set resident, 157/s uniform over the whole history (the drive's 1.3
GB/s), and 16,100 monitors/s (1,009/s/core); one worker answers a lookup in
7.1 ms and a monitor in 1.5 ms at the median.*

## 6. Reproducing the pull

The scraper drives AKD's `whatsapp_kt_auditor` example
(https://github.com/facebook/akd), patched by
`rust/scripts/akd_whatsapp_kt_auditor.patch`. The patch touches
`examples/src/whatsapp_kt_auditor/{auditor,mod}.rs`; without it there is no
scan subcommand, no v2 bucket and no stale-marker check. From the repository
root:

```bash
git clone https://github.com/facebook/akd <akd>
git -C <akd> checkout 993d006
git -C <akd> apply "$PWD/rust/scripts/akd_whatsapp_kt_auditor.patch"
(cd <akd> && cargo build --release -p examples)
AKD_DIR=<akd> OUT=rust/data/whatsapp_kt_$(date -u +%Y%m%d) \
  bash rust/scripts/scrape_whatsapp_kt.sh
# BUCKETS=v2 scans the v2 bucket only. WINDOW, SAMPLES and SPACING control
# the sample; about 10 GB is downloaded at the defaults.
```

Run it in an ordinary terminal: behind some sandboxes and proxies the HTTP
client's system-proxy lookup panics with "Attempted to create a NULL object".
