# `virtual_bench`: bucketed lookups and monitors on a virtual forest

Written for the engineer working on `rust/src/bin/virtual_bench.rs`. Labels
are one per (identity, bucket), `lab(id, w) = VRF(id ‖ w)`, and "latest" is
positional.

Read first: the README section "Bucketed labels, buckets, and structural
epochs", `src/bucketed.rs` (canonical absence sets, proof types,
verifiers), and `src/server/prover.rs` from `// Bucketed lookups and
monitors` down (`BucketCtx`, `EntryLocator`, `prove_bucketed_lookup`,
`prove_bucketed_monitor`, and `dfs_emit_ranged`, which the bench's walk must
mirror token for token).

## 1. What the bench is

`virtual_bench` builds a forest of `n_entries` PRF-derived entries
(`LeafGen::entry`, label = `blake3(seed, "key\0"‖index)[..16]`) in leaves of
`entries_per_leaf` entries, positions are creation order, and proves things
about it by materializing only the nodes on a proof's path
(`fetch_subtree_bloom`, `BatchCache`, `BloomCache`). Its proof types:

| `proof_types` value | generator | verifier | note |
|---|---|---|---|
| `membership` | `jit_membership_proof` | `verify_membership` | single-tree |
| `nonmembership` | `jit_nonmembership_proof` | `verify_nonmembership` | single-label absence |
| `latest` | `jit_latest_proof` | `FMNForest::verify_latest` | single-label `LatestProof`; the plain reference curve |
| `latest_bucketed` | `jit_bucketed_lookup` | `bucketed::verify_bucketed_lookup` | `BucketedLookupProof` |
| `monitor_bucketed` | `jit_bucketed_monitor` | `bucketed::verify_bucketed_monitor` | `BucketedAbsenceProof`, swept over the window covered |

All three sweep types (`latest`, `latest_bucketed`, `monitor_bucketed`) share
one walk, `ranged_recurse` (§3.3), and one set of caches.

## 2. The virtual model of identities

The bench has labels, not identities. An identity's entries are synthesized
per probe:

- Parameters (suite JSON, §5): `bucket_leaves` = `L` (in LEAVES, like the
  store's `--bucket-leaves`, and also the height above which nodes carry no
  filter — one number), `vrf_seed` (default `seed`); the ECVRF secret is
  `vrf::SecretKey::derive(b"virtual-bench-vrf", vrf_seed)`.
- Buckets and absence sets come from `merkle_bloom::buckets` and
  `bucketed::{lookup_absence_set, monitor_absence_set}`; the bench never
  reimplements them.
- The probed identity is a deterministic 16 bytes from `(seed, probe_idx)`
  under the domain tag `b"vid\0"` (`derive_identity`).
- A lookup probe plants **one** entry: at the probe's target leaf `p`
  (chosen exactly as the `latest` type chooses it from the sweep's target
  epoch), labelled `lab(id, bucket_of(p))` (`plan_lookup`). Planting uses
  the `SwapMap` override — `swaps[global_entry_idx] = label` — so a leaf's PRF
  entries keep their values and only one key changes, and every subtree
  holding a plant is flagged by `subtree_has_swap`, which keeps the caches
  from reusing its filter across sweeps.
- A monitor probe plants the OWNER's confirmed entry just before the window:
  one entry at a leaf `< since` inside the bucket holding `since − 1`
  (`plan_monitor`), so a window starting mid-bucket has the identity's label
  present below it in the since-bucket — the owner monitoring its own
  identity. `since = 0` plants nothing: the proven form of "never
  registered".
- `plan_lookup_with_earlier` can also plant earlier entries under the SAME
  label at distinct leaves before `p` in its bucket. Only the tests use it:
  a lookup's cost does not depend on them (§6, test 3).
- With `entries_per_leaf > 1` the planted entry's rank inside its leaf is
  whatever the trie says (`leaf_trie(...).index_of_label`).

Everything else about the forest is untouched: the labels proven absent are
VRF outputs of the same secret and are absent with overwhelming
probability, so the walk's false-positive descents are real.

## 3. Proof generation

### 3.1 `jit_bucketed_lookup`

1. `newest = plan.newest()`, at leaf `p`; `w = bucket_of(p, L)`;
   `(label, π) = sk.label(&bucket_alpha(&id, w))`, asserted equal to the
   planted label.
2. Absence set `lookup_absence_set(p, n_leaves, L)`: `lab(id, w)` over
   `[p + 1, end of w)` when that is non-empty, then `lab(id, w')` over each
   later bucket, clipped to the head. The tail reuses `π`; every later
   bucket gets its own VRF proof (`absent_labels(..., Some((w, label)))`, the
   twin of `prover::absent_labels`).
3. One ranged walk over every root (`bucketed_absence_walk`), pinning only
   the newest entry's leaf so its membership path is hashed for real
   (§7).
4. `MembershipProof` for the newest entry from the pin's collected levels,
   its trie proof and its leaf's one Bloom opening
   (`leaf_membership_parts`).
5. `BucketedLookupProof { vrf: π, membership, absence_vrf, absence_script }`;
   verified with `verify_bucketed_lookup(...)`, which must return
   `Some((value, p))`. `VerifyContext::BucketedLookup` carries it for the
   deferred path.
6. Timing: `prove_ms` is the walk plus ECVRF proving, `jit_ms` the bench's
   materialization overhead; `vrf_prove_ms` / `vrf_verify_ms` report the
   ECVRF share on their own. VRF proving happens on the probe's thread,
   sequentially (proving is single-threaded by design). `vrf_count` =
   `1 + absence_vrf.len()`; `absence_labels` = the set's length (the tail
   counts when non-empty).

### 3.2 `jit_bucketed_monitor`

The quantity of interest is proof size (and time) as a function of how many
leaves the monitor covers — `leaves_since = n_leaves − since` — from a
handful of leaves up to the whole forest. So the sweep variable is the bound
`since`, from the suite's `since_leaves` ladder (§4).

Absence set `monitor_absence_set(since, n_leaves, L)`: `lab(id, s)` over
`[since, end of s)` with `s = bucket_of(since)`, then every later bucket's
label over that bucket; one VRF proof per label. Script from
`bucketed_absence_walk` with no pins. `BucketedAbsenceProof { absence_vrf,
absence_script }`, verified with `verify_bucketed_monitor`. `vrf_count` =
`absence_labels` = the set's length. A window inside one bucket costs one
label over a short range (plus a descent past the owner's own entry when it
sits in that bucket); a window of many buckets costs one label per bucket.
Both regimes must appear in a suite's ladder.

### 3.3 `ranged_recurse` — the multi-label walk

Mirror `prover::dfs_emit_ranged` exactly — it is the normative token order,
and `proofs::verify_ranged_subtree` is what reads the bytes:

1. `active = live ∩ { i : ranges[i].meets(base, size) }`.
2. Above bucket height (§8.1): bare form — no mask, no zero proofs, no
   `bloom_root`; every active label descends.
3. Otherwise emit `TAG_NODE` or `TAG_LEAF` (leaf iff `size == 1`; a leaf
   emits `n_entries`). For each active label on a non-saturated node try a
   zero bit; emit the mask (LSB-first over `active`) and the zero proofs in
   `active` order; labels without a zero bit stay in `remaining`. If no zero
   proof was emitted, emit `bloom_root`.
4. Leaf: each remaining label answers from the trie (`Empty` or `Neighbour`
   anchor; a present label is a bench bug and panics); with nothing
   remaining emit `trie_root`.
5. Internal node with nothing remaining: the positional cover (its inner
   hash). Otherwise recurse left then right with `live = remaining`.

A lookup's tail starting at `p + 1` is handled by positional pruning alone:
nodes entirely below `p + 1` are covers, the node straddling `p` at each
level descends (its filter has the label's bits — the entry at `p` set
them), nodes inside the tail take one opening or descend on a false
positive. `latest` is the single-range special case of the same walk.

Warmup (`jit_bucketed_warmup`, `jit_latest_proof_warmup`): a skip-everything
pass that fills `BatchCache` / `cross_cache` before the parallel probe pass;
it runs on the main thread (nested rayon under the cache deadlocks).

## 4. Sweeps and probe selection

`latest_bucketed` follows the `latest` sweep: `sweep_epochs` target points,
`probes` per point, the target position chosen inside the target epoch,
`leaves_since` epoch-granular as `latest` records it (§7). For
`monitor_bucketed` the suite's `since_leaves` ladder supplies the window
(`since = n_leaves − x`), falling back to the `sweep_epochs` grid when
absent. A suite listing `["latest", "latest_bucketed", "monitor_bucketed"]`
draws all three curves over one x-axis from one run.

Ladder density matters for the monitor curve: include points inside the
newest bucket as well as bucket multiples, so the "within one bucket" and
"one label per bucket" regimes are both visible.

The sweep precompute (§11) names, for a `latest_bucketed` sweep, each
probe's planted leaf and its right siblings (`SiblingRule::Right`): like
`latest`, the lookup's tail label is PRESENT in its own bucket, so the walk
descends with it live. A monitor pins nothing.

## 5. Configuration and output

Suite JSON keys for the bucketed types:

```json
"proof_types": ["latest", "latest_bucketed", "monitor_bucketed"],
"bucket_leaves": 2048,
"vrf_seed": 1,
"since_leaves": [1, 8, 64, 512, 2048, 4096, 8192, 16384, 32768]
```

CSV (`--csv`; a suite JSON's own `csv` field wins over the flag), the resume
key being the first eight fields:

```
n_leaves,proof_type,m,k,lam,update_rate,entries_per_epoch,probe_idx,
jit_ms,prove_ms,verify_ms,proof_bytes,leaves_since,entries_per_leaf,
n_entries,entries_since,
bucket_leaves,vrf_count,absence_labels,vrf_prove_ms,vrf_verify_ms
```

Unbucketed types write zeros in the last five columns (`bucket_leaves` 0 =
unbucketed). `python/generate_grid_results.py` reads them.

## 6. Tests (in `virtual_bench.rs` `#[cfg(test)]`)

1. **Byte identity with the real prover** —
   `bucketed_proofs_are_byte_identical_to_the_real_prover`. The bench's
   forest at `n_entries ∈ {4096, 4097}`, `entries_per_leaf ∈ {1, 16}`,
   `m = 14`, `L = 4`, built as a real `FMNForest` (one leaf per commit,
   planted swaps applied), with lookups (two of them with earlier same-label
   entries in their bucket) and monitors (one at `since = 0`), compared byte
   for byte against `prover::prove_bucketed_lookup` / `prove_bucketed_monitor`
   in exact-hash mode (§7). It also asserts a `TAG_RUN` token is present iff
   the open bucket is non-empty (§8.3), and that every earlier same-label
   entry is unprovable as latest (`LabelPresent`). This is the gate.
2. **Frozen bytes of the plain types** — `unbucketed_proof_bytes_are_frozen`
   and `running_token_bytes_are_frozen` pin `latest` / `nonmembership`
   bytes.
3. **Earlier updates do not move a lookup** —
   `earlier_updates_in_the_bucket_do_not_change_the_lookup_bytes`: the same
   probe with 0 and with 3 earlier same-label entries below `p` gives the
   same script length, proof length, absence set and `vrf_count`. (Not the
   same bytes: the planted entries change those leaves, so the cover hashes
   differ.)
4. **Absence set sanity** — `absence_set_and_plant_positions_are_canonical`:
   `absence_labels == [tail non-empty] + (bucket_of(n_leaves − 1) − w)`,
   `vrf_count == 1 + later buckets`, plants inside bucket `w` at strictly
   increasing positions, all under the bucket's one label; includes a probe
   at a bucket's last leaf and at the head (empty tail).
5. **Precompute equivalence** — `precompute_matches_the_walk_node_for_node`
   covers the bucketed lookups (one planting into the open bucket) and
   monitors over a precomputed cache against an empty one.
6. **Verifier acceptance at scale** — every generated proof is verified with
   the real verifiers in the bench itself; a failure is a panic, not a CSV
   row.

Pitfalls: proving stays single-threaded per probe (parallelism is only in
bloom materialization, precompute and across probes); `cargo test` runs
must not overlap on one machine (test binaries share scratch directories
under `target/` and race); the 2^31 / 2^34 suites need a large machine, and the
laptop check is `src/bin/grid/grid_smoke.json` (2^20 entries).

## 7. How the virtual forest stays faithful

1. **Pinned leaves.** The roots here are fabricated and that is the point of
   the bench; what it needs is that a proof **verifies against the roots it
   generated** — `verify_ranged_absence` parses the script to its last byte,
   so it is the only check that the token stream is well formed. Plain
   memberships plus an independent walk cannot verify: the bench fills
   off-path slots with PRF dummies, so when the walk discharges an ancestor
   of the entry's leaf it emits `inner = h3(INNER, dummy, dummy)` and the
   script's root is not the membership's. So `ranged_recurse` takes **pinned
   leaves**: at a cover it hashes the pinned child for real (dummy on the
   other side) and collects one `MembershipLevel` per ancestor on the
   unwind. Pinning is measurement-neutral — a pin never enters the descent
   decision and every slot it touches is a fixed-width hash, so the script
   has the same length with and without it.
2. **An exact-hash mode for the byte-identity test.** `WalkCtx::exact`
   hashes off-path subtrees for real, which makes the virtual forest equal a
   real forest built from the same entries; test-only.
3. **`leaves_since` for the lookup is epoch-granular**, the same
   `n_leaves − (target_epoch + 1)·leaves_per_epoch` the plain `latest` type
   records, so the three types' curves land on one x-axis. For a lookup it is
   `head − p` at epoch granularity, so a figure's span count includes `p`'s
   own bucket (whose VRF proof is the membership's).

`BloomCache::build_node` assembles a hierarchy node out of whole fine
buckets only when the node is at least one fine bucket wide; test 1 depends
on that.

## 8. Bucket-scoped filters and the running filter

The walk mirrors both features of the forest rather than working around
them, because the byte-identity test against the real prover is the only
thing that says the mirror is right.

### 8.1 No filter above bucket height

A node of more than `bucket_leaves` leaves carries no Bloom filter and
hashes `H(BARE_NODE_PREFIX ‖ inner)`. In `ranged_recurse` that is a
separate arm: no mask, no zero proofs, no `bloom_root` slot, ever, and
every active label descends — `active`, not `remaining`, goes down both
sides. `exact_subtree_hash` and `push_pin_levels` take the same branch, and
a membership path's level shape follows from its HEIGHT rather than any
wire tag.

Which form a node takes is not a choice the script encodes. It follows
from the node's size, which the verifier derives from where it sits, so a
filter offered above bucket height has nowhere to go in the parse.

### 8.2 The running filter and `TAG_RUN`

The head commits `H(HEAD_PREFIX ‖ rolling_roots ‖ running_root)`, where
`running_root` is the merkleization of the OR of the filters of every tree
of fewer than `bucket_leaves` leaves — the open bucket. An absence script
carries one `TAG_RUN` token, in the per-tree loop rather than the subtree
walk, immediately before the first tree below bucket size; once it has
discharged every label reaching the open bucket, the sub-scripts of ALL
such trees are omitted, their roots coming from the head's own tree list.
A token may discharge a range that only MEETS the open bucket (a lookup's
tail or a monitor's `since` can start inside it): a zero bit in the OR
proves absence from every open-bucket leaf, hence from any subset, and the
token is read only after every closed tree was walked with the label live.

`RunningView` is the bench's mirror. The server maintains its copy
incrementally across commits; the bench has no commits, so it builds the
filter from the definition — `compute_bloom_dense_par_no_indices` over the
leaf range `[head & !(L−1), head)` — which is the same bit set, and that is
what keeps the token byte-identical. `emit_token` makes the same decisions
`prover::emit_running_token` makes: only for labels whose range meets the
open bucket, only when at least one resolves, never against a saturated
filter, and only ever emitted when it discharges something.

All three per-tree loops mirror it: the bucketed walk, non-membership, and
latest. A pinned tree inside a discharged open bucket is still walked with
`emit` off — `ranged_recurse` collects the pin's membership levels whether
or not it writes tokens, which matches the real prover's split, where the
membership proof is its own structure and not part of the absence script.

### 8.3 A head on a bucket boundary emits no token

Every power-of-two bucket divides a power-of-two leaf count, so a bench
configured with `4096` entries at any cap has an EMPTY open bucket and never
exercises §8.2. So `bucketed_proofs_are_byte_identical_to_the_real_prover`
runs `4097` entries as well as `4096`, and asserts — by perturbing the
running root rather than by reading the script — that a token is present
iff the open bucket is non-empty. (Its lookups all sit in closed buckets; a
lookup whose entry is IN the open bucket has its label's bits set in the
running filter and emits no token, which `tests/test_bucketed.rs` checks.)
`running_token_bytes_are_frozen` pins the token's own bytes at `4097`
leaves over `2048`-leaf buckets: `nonmem` is 622 B against 575 B with no
open bucket, so the token is ~47 B, and that is what it costs to answer the
whole open bucket whatever its size — where the alternative grows with the
number of small trees in it.

## 9. What auditing costs

The auditor sees no labels, so its cost depends only on the forest. Two
choices keep it small:

- **The running filter is an accumulator** (`KTClient.running:
  Option<SimpleBloom>`, `Some` exactly when the client can audit). A leaf
  ORs into it in `O(k · entries)`; the bits it adds are the only ones that
  change, and one merkleize per epoch gives the value the head commits.
- **Idle lists are kept packed.** A retained root's filter is read only
  when a carry reaches it, which for level `j` is once every `2^(j+1)`
  epochs — the state that dominates the auditor's memory is the coldest
  thing in it. It is kept in the state file's own encoding
  (`PendingFilter::Packed(CompressedBloom)`), so saving and loading are
  moves. The root of a CLOSED bucket is reduced to its filter root
  (`PendingFilter::Sealed`): nothing reads those bits again, because no
  node above bucket height carries a filter, so the only readers are an
  in-bucket carry (this root's parent is bare) and the running-filter OR
  (only over roots BELOW bucket size).

### What an epoch costs

Measured single-threaded at `m = 30`, `k = 2`, `lam = 256`, one
65,536-entry leaf per commit, 2048-leaf buckets, 288 epochs (`cargo test
--release --test test_kt design_point_auditor_cost -- --ignored
--nocapture`; `C4_EPOCHS`, `C4_FILL`, `C4_M`, `C4_BUCKET_LEAVES` override
the shape):

| phase | mean ms/epoch |
|---|---|
| head's running-filter merkleize | 271 |
| leaf validation + amortized carries | 171 |
| pack the epoch's built lists | 3 |
| leaf decode, running OR, everything else | 1 |
| **total** | **446** (worst 2836, at the 256-leaf carry) |

At the Feb-2026 rate of 10,500 entries per leaf the leaf and its carries cost
50.7 ms instead of 171. Two costs remain, and each is irreducible short of
a protocol change:

- **One `2^m`-bit merkleize per epoch**, because the head COMMITS
  `running_root` every epoch. It settles at ~271 ms once the open bucket's
  filter is dense and does not grow after that. Dividing it would mean
  committing the running filter only every `E` epochs, which changes what
  the head commits.
- **The carries.** `carry_pair` must merkleize each carried node's filter to
  bind its OR to the published digest, and a Bloom-Merkle root is not a
  function of its children's roots. The amortized sum
  `Σ_j cost(level j) / 2^j` is dominated by the LOW levels (60 ms from
  level 1, 30 from level 2, 22 from level 3), because merkleizing a sparse
  filter costs about one hash per non-zero chunk however few bits it has —
  so deepening the bucket barely adds to it: levels 9, 10 and 11 together
  contribute under 3 ms/epoch.

The per-epoch mean over a FULL 2048-leaf bucket projects to **~0.47 s**. On
30-second epochs that is a **1.6% duty cycle on one core**, and catch-up is
linear in how far behind the client is: an overnight gap of 960 epochs is
about 7.5 minutes of CPU. (A laptop cannot walk a full bucket at this `m` —
the SERVER's commit dominates at 1–2.5 s each — so the closes, the seal, the
accumulator's cross-check and the reset are measured over three COMPLETE
buckets at `C4_BUCKET_LEAVES=64`, everything else at the operating point:
404 ms mean, and the bucket-close cross-check 274 ms once per bucket, which
REPLACES that epoch's running merkleize because a head on a bucket boundary
commits the empty running root.)

### What the auditor retains

Measured bytes per in-bucket root, from the representations themselves
(`rss_bytes` returns 0 on macOS, and the allocator's high-water mark would
not separate the auditor's state from the server's forest — both live in one
process):

| root, leaves | set bits | packed | 4 B/bit would be |
|---|---|---|---|
| 32 | 4.19 M | 5.2 MB | 16.7 MB |
| 64 | 8.36 M | 9.4 MB | 33.4 MB |
| 128 | 16.7 M | 17 MB | 66.6 MB |
| 256 | 33.0 M | 29 MB | 132 MB |
| 512 | 65.1 M | (49 MB) | 260 MB |
| 1024 | 126 M | (79 MB) | 505 MB |

The parenthesized rows are the model `n · (2 + floor(log2(2^m / n)))` bits
with `n = 2^m (1 − e^(−s · 131072 / 2^m))`, which reproduces every measured
row above to within 2%. Summed over the worst case — the eleven roots
covering 2047 leaves, just before a bucket closes — the retained lists are
**~194 MB**. Plus the accumulator, 134 MB of bits, dense by design because it
is touched and merkleized every epoch: **~328 MB resident**.

The transient during a carry is larger than the retained state and is what
the auditor must be able to ALLOCATE: children plus their union. Measured
217 MB at the 256-leaf carry (a 17 MB packed root, a 67 MB sparse
intermediate, a 134 MB dense result); the bucket-closing carry projects to
~350 MB.

Two further tiers are possible, both client-side only and neither needing a
protocol change: leave the lists in the state FILE and stream them from disk
at carry time (they are read once every `2^(j+1)` epochs, so this is a
page-cache question, not a latency one), and mmap the accumulator so its
134 MB is buffers rather than anonymous memory.

## 10. The tradeoff grid

The scheme has two knobs a deployment actually chooses — the privacy WINDOW
(how long two updates of one identity stay linkable, which IS `bucket_leaves`)
and the in-bucket filter size `m` — and every cost a reader or an auditor pays
follows from those two plus the update rate. So the paper presents a TABLE of
configurations rather than one design point. `src/bin/tradeoff_grid.rs`
evaluates the cost model at each cell and prints where every number comes
from; `src/bin/grid/` holds the nine suites that measure the reader's half on
a 500 GB machine, writing `results/grid_bucketed/`.

Everything below is at the Feb-2026 update rate: **10,500 entries per epoch**,
the p50 of `data/{oct_1_2025,feb_1_2026}.csv` (WhatsApp KT epochs, 30 seconds
each, ~10.3–10.7k new-or-updated keys per epoch, p99 16k, max 19.1k). The
rate measured on 2026-10-26 is about 2.2x that, 23,000, which shifts the
feasible windows down one doubling under the `m = 32` ceiling; the shifted
grid, the predictor's numbers at it and the store sizes are in
`docs/whatsapp_update_rate.md` §5, its ten cells are measured in "The grid at
the measured rate" at the end of this section, and the
nine cells below stay as the Feb-2026 grid. One leaf
per commit, `max_entries_per_leaf = 0`: a hard cap would slice a busy epoch's
batch into several leaves and the one-leaf-per-commit rule would then refuse
the commit, so a cap of 16,384 would fail about 1% of real epochs.

### The nine cells (Feb-2026 rate)

| window | `bucket_leaves` | m | bits set at close | FP at a bucket root |
|---|---|---|---|---|
| 2.8 d | 8192 | 29 / 30 / 31 | 27.4 / 14.8 / 7.7% | 7.5 / 2.2 / 0.6% |
| 5.7 d | 16384 | 30 / 31 / 32 | 27.4 / 14.8 / 7.7% | 7.5 / 2.2 / 0.6% |
| 11.4 d | 32768 | 30 / 31 / 32 | 47.3 / 27.4 / 14.8% | 22.4 / 7.5 / 2.2% |

Three of the nine are measured and committed, the 7.5%-FP diagonal the
privacy figure draws: 2.8 d / 29, 5.7 d / 30 and 11.4 d / 31, in
`results/grid_bucketed/`. The other six are configurations a reader can run;
no measurement of them under the current label scheme is in the repository.

**The 11.4-day row cannot reach the other rows' loads.** Its bucket holds 344M
entries, so a 32%-drawn filter would need `m = 33`. Bit positions are `u32`
throughout — every index list, every decoder, every chunk index in a proof —
so `m = 32` is the ceiling and the row's cheap end is a 22.4% false-positive
rate at `m = 30`, the one cell whose proofs carry a visible FP-descent term.

`m = 32` itself is deployable. The Elias-Fano codec takes its universe as a
`u64`: a plain EF blob stores `n` and the low-bit width and never the
universe, its size is `n · (2 + l)` bits whatever the integer type, and a
position at `m = 32` still fits a `u32`. The one place a universe is written,
the 4-byte prefix of an inverted-EF blob, is never chosen for a universe it
cannot hold (that arm only wins past half density, where a k = 2 filter is
useless anyway). `ef::MAX_COMPRESSIBLE_M = 32` is the position width, and
`m = 33` — u64 positions, a second blob layout, twice the index memory — would
be a format change. Every exclusive bit BOUND must be a `usize`/`u64`: a `u32`
holds every position but not the bound `2^32`.

### What each column is made of

| column | provenance |
|---|---|
| bits set, FP, packed list bytes | MODEL — the occupancy formula (validated to 2% at six measured root sizes, §9) and `key_transparency::packed_bloom_bytes`, which is the state file's OWN encoder rather than a second formula |
| auditor merkleize per epoch | MEASURED: **65.8 ns per 256-bit chunk, flat across m = 28..32 and across densities from 32% of bits drawn down to 1%** ⇒ 69 / 138 / 276 / 552 / 1104 ms |
| auditor leaf + carries per epoch | MEASURED at this rate: **50.7 ms at m = 30, 61.1 at m = 31** (300 epochs) |
| per-bucket opening bytes | MODEL over the crate's serialized layouts, VALIDATED against measurement at three (m, load) points |
| verification time | MEASURED: **0.0705 ms per ECVRF proof**, one per bucket covered (a lookup's own bucket included), which is 97–100% of the whole cost |
| lookup / monitor bytes vs age | MODEL, from the above plus the lookup's own-bucket tail term; the measured cells check it |
| store size at 2^31 | `fmn_capacity`'s own model, CONTEXT ONLY |

The zero-mode uniform collapse sits far below "1% load": a chunk collapses only
when ALL 256 of its bits are zero, which at 1% density is 8% of chunks and costs
nothing measurable. At 0.1% set a merkleize is 41 ns/chunk and at 0.01% it is
0.5 — that is the floor a nearly-empty open bucket pays, and why the running
token in §8.3 is 47 bytes rather than a full opening.

### The per-bucket opening depends on `m`

A closed bucket's opening is one Bloom zero proof, whose path is
`m − log2(lam)` deep, so **each unit of `m` adds exactly one 33-byte
sibling**: ~0.44 KB of siblings at m = 20 against ~0.77 KB at m = 30. Measured
per-bucket totals (same forest, same 16-leaf window, so `m` moves the load
too): **648 B at m = 20, 614 B at m = 22, 683 B at m = 24**
(`src/bin/grid_laptop_m20.json`, `_m22`, `_m24`).

That is not monotone: a larger `m` adds a sibling and removes false-positive
descents, and between m = 20 and 22 the two cancel. A model keyed on `m` alone
therefore cannot predict a cell whose load differs from its laptop twin, which
is why `tradeoff_grid` keeps the two-term model (625 / 626 / 687 at those
points, within 4% / 2% / 1%) instead of interpolating the measurements.

And **verification does not follow the bytes at all**: it is one ECVRF verify
per bucket covered, flat in `m`. From m = 20 to m = 24 a seven-bucket monitor
grows 5% in bytes and does not move in time. A larger `m` costs a reader bytes,
not time.

### The year-scale point, without a build

The costs in the table are all functions of (rate, window, m) and the number of
buckets covered — no serving knob enters them — so they can be measured on a
VIRTUAL forest. Each cell runs two sizes: 2^31 entries (204,523 leaves = 71
days, the store-scale anchor) and 2^34 (1,636,179 leaves = 568 days), the
second so that "an identity last seen a year ago" is a measurement rather than
an extrapolation. At the Feb-2026 rate that forest would take 40 hours to build and
400+ GB to store; virtually it is a `BloomCache` and some hashing, because the
labels are keyed BLAKE3 and a bucket root's filter can be synthesized directly.

Four things make that affordable: the open bucket's filter is built once per
forest instead of once per probe; the dense/sparse routing counts ENTRIES
rather than leaves, because at 10,500-entry leaves a 16,384-leaf sibling is
1.7·10^8 entries and a serial sparse path would sort 1.4 GB of indices; the
hierarchy stops at bucket height, above which a node carries no filter and a
cached one could never be opened; and the hierarchy's Dense nodes carry the
deep chunk-tree cache, without which each of the ~130 bucket-root openings a
year-old probe needs costs `O(2^m/lam)` hashes — ~600 ms at m = 31. With all
four, per-probe prove time is flat in `m` (0.54 / 0.56 / 0.58 ms at
m = 24 / 26 / 28).

### Reading the result

At a year of age and the Feb-2026 rate, `tradeoff_grid`'s model puts the later
buckets of a lookup — one opening plus one ECVRF per bucket covered — at about
**125 KB and 9.4 ms to verify at the 2.8-day window, 67 KB and 4.8 ms at 5.7
days, 37–44 KB and 2.5 ms at 11.4 days** (verification at the laptop's ECVRF
speed); the window is what sets how many buckets a year is. The three measured
cells give a year-old monitor 131 / 68 / 36 KB at 2.8 / 5.7 / 11.4 d. A lookup adds its
own bucket's tail walk to that: `b·33 + (b/2)·65 + (b/2)·chunk_proof_bytes`
for `b = log2 L`, ≈ 6.3 KB at m = 30, L = 16384 (≈ 6.6 KB in `tradeoff_grid`'s
model, which also counts the per-opening tag and FP descents). Against it: the
auditor's resident state and per-epoch time roughly double with each unit of
`m` (183 / 273 / 429 MB and 179 / 327 / 614 ms at the 2.8-day window), and a
shorter window is what keeps them small. That is the whole tradeoff, and it is
why the paper prints the table.

### The grid at the measured rate (23,000)

`src/bin/grid/rate23000/` is the Feb pattern shifted down one window
(`docs/whatsapp_update_rate.md` §5): three windows × three `m` at 8.8 / 2.6 /
0.71% FP, the 5.7-day window one step heavier (25.4% FP at m = 30), and 11.4 d
at its one deployable `m`. Every cell ran both sizes on the 500 GB machine
(24 cores): 2^31 entries = 93,369 leaves (32 d) and 2^35 = 1,493,902 leaves
(519 d), except the two 0.71% cells, whose 2^31- and 2^32-bit hierarchy
stops them at 2^34 (259 d). Results `results/grid_bucketed/rate23000/`;
predictor `tradeoff_grid --preset rate23000`. Per bucket = the slope of
proof bytes over buckets covered at the larger size; the year point is the
`1,051,200`-leaf ladder rung where the size reaches it and, at the two 2^34
cells (marked \*), the slope times the predictor's bucket count.

| window | `L : m` | FP | per bucket, B (model) | monitor 1 y, KB (model) | lookup 1 y, KB (model) | verify 1 y, ms |
|---|---|---|---|---|---|---|
| 1.4 d | 4096 : 29 | 8.8% | 1035 (986) | 267 (255) | 269 (261) | 44.5 |
| 1.4 d | 4096 : 30 | 2.6% | 937 (926) | 242 (240) | 248 (246) | 44.1 |
| 1.4 d | 4096 : 31 | 0.71% | 924 (929) | 239\* (240) | 250\* (247) | 46\* |
| 2.8 d | 8192 : 30 | 8.8% | 1050 (1025) | 138 (134) | 145 (141) | 24.0 |
| 2.8 d | 8192 : 31 | 2.6% | 973 (960) | 126 (126) | 134 (133) | 25.0 |
| 2.8 d | 8192 : 32 | 0.71% | 941 (962) | 123\* (126) | 137\* (133) | 25\* |
| 5.7 d | 16384 : 30 | 25.4% | 1408 (1293) | 95 (86) | 102 (93) | 11.3 |
| 5.7 d | 16384 : 31 | 8.8% | 1092 (1064) | 73 (71) | 81 (78) | 11.3 |
| 5.7 d | 16384 : 32 | 2.6% | 1016 (995) | 68 (67) | 75 (74) | 11.2 |
| 11.4 d | 32768 : 32 | 8.8% | 1081 (1102) | 38 (38) | 48 (47) | 5.7 |

All sizes are decimal (1 KB = 1000 B). Measured per bucket is the
least-squares slope of every monitor probe's bytes over the buckets it covers,
at the larger size; the measured year monitor is the median probe at the
year rung. `tradeoff_grid` prints its own bucket column in KiB (`bkt KiB`); the
model values here are its CSV's bytes.

Over 257 / 129 / 65 / 33 buckets for a year at 1.4 / 2.8 / 5.7 / 11.4 d — the
predictor's counts, which every ladder rung reproduced. Lookup bytes are the
lookup's own fit at those counts (its sweep walks the epoch grid, so no rung
lands on a year). Verification is on that machine's cores, 0.172–0.194 ms per
ECVRF proof (the 2^31 serving machine's 174–205 µs, not the laptop's 0.0705 that
`tradeoff_grid` prints): 44 ms for a year at 1.4 d is 257 ECVRF verifies,
flat in `m` (44.5 / 44.1 at m = 29 / 30; 11.3 / 11.3 / 11.2 at the 5.7-day
cells).

What the ten cells say:

- **The bytes model holds to −2% to +5% at nine cells and under-reads the
  25%-FP cell by 9–10%** (per bucket and at a year): the un-modeled term is
  the heavy cell's false-positive descents. At the three measured Feb cells
  (the 7.5% diagonal) the same model is within −6% to +3%: 967 / 1005 /
  1043 B modelled against 1000 / 1020 / 981 measured at 2.8 d / 29, 5.7 d /
  30 and 11.4 d / 31.
- **A bucket's cost follows `m` and fill, not the rate.** At the same `m`
  and a similar load (8.8% against 7.5% FP), the 23,000 cells cost 3–11% more
  per bucket than the Feb cells at TWICE the window: 1035 vs 1000 B at
  m = 29 (1.4 vs 2.8 d), 1050 vs 1020 at m = 30 (2.8 vs 5.7 d), 1092 vs 981
  at m = 31 (5.7 vs 11.4 d) — the direction the slightly fuller filters
  predict. (Per bucket here is the least-squares slope of every monitor
  probe's bytes over the buckets it covers, at the larger size, for both
  rates.)
- **So, stated once: at the measured rate the same `m` — the same auditor state,
  which the load at close fixes — buys half the privacy window, and a
  year-old reader pays about twice.** On the ~8%-FP diagonal a year-old
  monitor cost 131 / 68 / 36 KB at 2.8 / 5.7 / 11.4 d at the Feb rate and
  costs 267 / 138 / 73 / 38 KB at 1.4 / 2.8 / 5.7 / 11.4 d at 23,000; at a
  FIXED window the year cost moves only with the extra load or the extra bit
  of `m` (2.8 d: 131 → 138 KB; 5.7 d: 68 → 73; 11.4 d: 36 → 38, at m = 31 →
  32).
- **The lookup's own-bucket tail measures 3–10 KB**: lookup
  bytes less the monitor fit at the same bucket count, median 2.8 / 4.5 / 6.0
  KB at 1.4 d, 5–7 KB at 2.8 and 5.7 d, 9.5 KB at 11.4 d, against the model's
  6–8 KB; it grows with the window (the descent is `log2 L` deep), and the
  youngest lookup (`since = 1`) is 3.1–3.5 KB at every cell.

Provenance after these cells, for the 23,000 column: per-bucket bytes,
monitor and lookup bytes by age, the own-bucket tail and the per-ECVRF
verification are MEASURED (the table above); the auditor's leaf-merge phase is
measured at this rate (85.1 / 107.6 / 130.9 ms at m = 30 / 31 / 32, §5 of the
rate doc); the merkleize is the measured 65.8 ns/chunk line; the auditor's
retained state, the pack time and the store sizes stay MODEL, and the
predictor's absolute verify ms stay laptop numbers. The 44,700 column has no
cells and is the model throughout.

## 11. Hashing a bucket once: the sweep precompute

A sweep's cost is in proportion to the bucket. The latest-only cache stores no
per-leaf filters (`save_memory`), and the target bucket holds the sweep's
planted entries, so even its hierarchy root is bypassed; every in-bucket node a
probe's path opens has to be built for that sweep. Hashing each such node from
its entries would hash the bucket several times over — the pinned leaves'
ancestors span every level of the bucket.

The entries never change between the levels. A node's filter is the OR of its
leaves' filters, so a sweep hashes each leaf of its target bucket ONCE into a
sorted index list (`LeafLists`; the unswapped lists are kept across sweeps and
proof types in `LeafListStore`, and a sweep re-hashes only the leaves it
plants) and builds the nodes it will open from the lists before the warmup
runs (`precompute_sweep`):

- the needed set is named up front — every ancestor of every pinned leaf,
  the siblings to the right of them for `latest` and `latest_bucketed`
  (whose label is PRESENT in the bucket, so the walk descends live and opens
  them), every node at the dense levels and at the levels the hierarchy
  would hold under a closed root (where a false positive at the recomputed
  root lands);
- the sparse levels are chained bottom-up, a linear merge per node across
  the whole level in parallel, when the needed nodes cover more than a
  quarter of those levels' leaves, else each needed node is one sort of its
  leaves' lists (one pinned path);
- the dense levels start from the chained lists (or the leaves') by bit-set
  and go up by OR of the two children's arrays;
- roots and deep caches are built in parallel across the level's nodes,
  with `SimpleBloom::compute_chunk_tree_cache_par` (byte-identical to the
  serial builder) for this and for the running view, which is also built from
  the lists when the sweep plants into the open bucket;
- a pinned path's ANCESTOR is published without its deep cache (it is
  fetched for its root alone; the cache is ~60 hashes per set bit against
  ~2 per non-empty chunk for the root), and `ranged_recurse` builds and
  publishes one the first time a zero proof is wanted against it, outside
  the prove timer.

Everything lands in the per-sweep batch cache, which `fetch_subtree_bloom`
consults before the cross-sweep cache for unswapped nodes too; a node inside
the lists that the precompute did not name — a false-positive descent below
the dense levels — is built from the lists on demand instead of hashed.

The bytes do not depend on any of this. `precompute_matches_the_walk_node_for_node`
compares every node both caches hold (data, root, deep cache) and the
serialized proofs — `latest` in a closed and in the open bucket, bucketed
lookups including one planting into the open bucket, monitors — over a
precomputed cache against an empty one; `"sweep_precompute": false` in a suite
turns the precompute off for an A/B. The prove and verify paths are untouched:
a probe's proof is generated on one thread against caches that were already
built. The cells' batch cap is 64 GB (a sweep's precomputed nodes are ~30 GB at
11.4 d / m = 31, and a cap under that recomputes a node once per probe) and the
list store has 48 GB; worst-case cell memory is ~300 GB.
