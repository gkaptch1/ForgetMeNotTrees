#!/usr/bin/env bash
#
# Serving benchmark — per-request serving cost against a real store.
#
#   STORE_DIR=target/store-r10500 EXISTING=2147483648 N_LOG2=31 \
#     bash rust/scripts/serving_bench.sh
#
# (the 10,500-rate store of the README; the 23,000-rate one also needs
# M=31 TRIE_TOP=11). Output lands in results/serving/<tag>/, the directory
# python/generate_per_op_results.py and generate_load_results.py read.
#
# By default it runs the five UNIFORM cells the paper is drawn from — the
# protocol of the 2^31 memory series. Every cell is single-worker
# (per-request cost on one core, the paper's unit), SECS long, with no
# epochs ticking (--tick-ms 0; interference-under-ingest is the soak's
# number):
#
#   lookup-cold    uniform lookups with the serving caches empty and the
#                  store's pages evicted first (--drop-page-cache); no
#                  warm-up.
#   lookup-steady  uniform lookups after warming to steady state, on query
#                  seed LOOKUP_SEED. The quotable lookup number.
#   lookup-repeat  the same on a second seed (LOOKUP_SEED2). Its spread
#                  against lookup-steady is the run-to-run noise; quote
#                  it with the steady number.
#   mon-steady     monitors of ABSENT labels — every answer Unchanged, a
#                  pure non-membership proof over the window — with
#                  `since` drawn uniformly over [0, head), so one cell
#                  covers every window size from one leaf to all of
#                  them, on seed MON_SEED. The quotable monitor number.
#   mon-repeat     the same on a second seed (MON_SEED2): the noise.
#
# Every measured cell draws a fresh stream: the warm-up slices and the
# per-cell re-warm draw from salted seeds (fmn_loadgen's
# `warm_query_seed`), never the measured cell's, so the caches never hold
# exactly what the cell asks for first. python/generate_per_op_results.py
# plots only runs whose name contains `steady`.
#
# LADDER=1 additionally runs the older mix ladders (Sections A and B
# below). Their cells are fresh draws too, but single-worker diagnostics
# over mixes, not paper numbers.
#
# LOAD=1 additionally runs the saturation measurement: a closed-loop
# worker ladder (LOAD_WORKERS, default 1,2,4,8,16) in ONE sweep process per
# kind — `load-lookup` for the lookup mixes in LOAD_MIXES (default
# uniform), `load-mon` when LOAD_MIXES names `absent` (monitors of absent
# labels, since=uniform). Each request stays single-threaded; the ladder
# measures many independent requests in flight. One process per kind,
# not per rung: sweep warms once at the top worker count and re-warms
# every rung equally, so all rungs see the same cache state. Rungs share
# one query seed (LOAD_SEED), so worker k draws the same stream on every
# rung; the warm-up and re-warms never draw it. Cells are named
# `lookup-load-w<w>-<mix>` / `mon-load-w<w>-absent` and never match the
# paper plot's `steady` filter. Each load step also
# records `vmstat -t 10` (and `iostat -dxt 10` where sysstat exists) to
# <step>.vmstat / <step>.iostat. Variables: LOAD_WORKERS, LOAD_MIXES,
# LOAD_SECS (default SECS), LOAD_SEED (1003), LOAD_VERIFY (verify
# fraction, default 0), LOAD_FILTER_CACHE_MB, LOAD_OPS_CSV (per-request
# rows, off by default: 16 workers x 300 s x 5 rungs is millions of rows).
#
# Every shape value here must be the one the store was BUILT with — the
# cap, the trie-top depth and the bucket size are committed parameters and
# an open that names a different one is refused. The defaults are the
# README's 2^31 build (m = 30, one leaf per epoch, trie tops of depth 10,
# 16,384-leaf buckets, band floor 0, the `design` tier policy). TIERS must
# have every floor at or below bucket height (log2 BUCKET_LEAVES): above it
# no node carries a filter, so a tier named there stores nothing.
#
# Run it once per store; the per-request rows give cost as a function of
# how many leaves the proof covers, and per-scale runs concatenate into
# a cost-vs-n figure.
#
# Section A (LADDER=1) — lookup age ladder, warm and cold. The label mixes form a
# ladder in "leaves after the target": recent:32 / recent:8 / recent:2
# put the target progressively deeper into the tail, uniform's median
# target has n/2 leaves after it, oldest:0.1 / oldest:0.01 approach the
# maximum. Each cell reports full percentiles AND mean proof bytes, so
# the latency-vs-age and size-vs-age curves come from the same rows.
#
# Section B (LADDER=1) — monitor ladder: the same mixes at the two `since` extremes
# (last-epoch = tightest bound, genesis = full history walk). since-insert
# is deliberately NOT here: with --warmup-labels 0 the driver has no
# per-label insert epochs, so it silently degrades to genesis.
#
# AUDITOR_BOOTSTRAP=1 (the default for this suite) makes each cell's
# verifier ADOPT the server's head instead of auditing the chain to it.
# Answers are verified exactly as before — every sampled proof is checked
# against the adopted summaries — but startup stops scaling with epoch
# count. At 2^31 the genesis walk runs for hours on one core before the
# first request can be checked, which is not a cost a serving benchmark
# should carry.
# What it gives up is detecting a head no legitimate chain could have
# produced; that is the dedicated auditor's job, not this suite's.
#
# AUDITOR_STATE (same variable soak.sh uses) is the other way: a
# shared audited-state dir so the genesis walk is paid once per run
# rather than once per cell. Set it — and AUDITOR_BOOTSTRAP=0 — when the
# cold-start audit is itself the thing being measured. The two are
# mutually exclusive: a state file must only ever mean audited.
#
# Two data files come out of this, not one:
#
#   serving.csv       one row per op per cell — the summary table, with
#                     the store configuration each cell was measured
#                     against.
#   serving_ops.csv   ONE ROW PER REQUEST: latency, proof bytes, the
#                     label index queried, the epochs the proof spans,
#                     and how many leaves are in that span. This is what
#                     the paper's figures are drawn from — a latency
#                     histogram, a size-vs-age scatter, or a cost-vs-
#                     covered-leaves curve are all just group-bys over
#                     it, and none of them can be recovered from five
#                     quantiles. Join to serving.csv on `run` for the
#                     store config. Warm-up traffic is excluded. Expect
#                     tens of MB (the monitoring cells alone run to
#                     hundreds of thousands of rows); set OPS_CSV= to
#                     turn it off.
#
# Overridable: RUN_TAG, HOST_TAG, CARGO_TARGET_DIR, STORE_DIR, EXISTING,
# N_LOG2, M, CAP, TRIE_TOP, BUCKET_LEAVES, MIN_META, TIERS, SECS, WARM_SECS,
# LOOKUP_SEED, LOOKUP_SEED2, MON_SEED, MON_SEED2, LADDER, AGE_MIXES,
# MON_MIXES, SINCE_POLICIES, WORKERS, LABEL_INDEX, LABEL_INDEX_FLUSH,
# SUBTREE_CACHE, SUBTREE_CACHE_MB, FILTER_CACHE_MB, AUDITOR_BOOTSTRAP,
# AUDITOR_STATE, OPS_CSV, SKIP_TEST, SKIP_MONITORS, LOAD, LOAD_WORKERS, LOAD_MIXES, LOAD_SECS, LOAD_SEED,
# LOAD_VERIFY, LOAD_FILTER_CACHE_MB, LOAD_OPS_CSV, RESULTS_ROOT (where the
# run directory goes; default results/serving).

set -euo pipefail

cd "$(dirname "$0")/.."                 # the rust/ crate root

STORE_DIR=${STORE_DIR:?set STORE_DIR to an existing store}
EXISTING=${EXISTING:?set EXISTING to the store label count}
N_LOG2=${N_LOG2:?set N_LOG2 for the run tag and env record}
M=${M:-30}
# Band floor: node metas are kept from this leaf level up. 0 with a large
# leaf, since every leaf is a whole epoch.
MIN_META=${MIN_META:-0}

# Entries per FMN leaf; 0 = unbounded, one leaf per epoch batch. N_LOG2
# names ENTRIES; the forest holds one leaf per epoch, and tier levels are
# LEAF levels — `fmn_capacity --project <log2 entries> --tiers <spec>
# --max-entries-per-leaf <cap> --entries-per-leaf <rate>` prints that shape.
CAP=${CAP:-0}
# Depth of the persisted leaf trie tops (0 = none). Above 0 the store
# keeps the top TRIE_TOP levels of every leaf's trie in `leaf.trie`, so a
# proof rebuilds only the sub-trie under the key's prefix instead of the
# whole leaf — for a Feb-2026-rate leaf of 10,500 entries, the difference
# between tens of ms and well under 1 ms per lookup. Committed like the cap
# (every open must pass the same value) and needs MIN_META=0.
TRIE_TOP=${TRIE_TOP:-10}
# Leaves per label bucket (every update of an identity whose leaf falls in
# bucket w is committed under the label VRF(id, w)); part of the committed
# store like the cap, so every open must pass the value the store was
# built with. 16,384 one-epoch leaves is a 5.7-day bucket at 30 s epochs.
BUCKET_LEAVES=${BUCKET_LEAVES:-16384}

TIERS=${TIERS:-design}

SECS=${SECS:-300}
# Query seeds for the measured cells: the steady cells and, as a second
# draw, the repeat cells. They change which labels are drawn, never the
# label space the store was built from (that is --seed).
LOOKUP_SEED=${LOOKUP_SEED:-1001}
MON_SEED=${MON_SEED:-1002}
LOOKUP_SEED2=${LOOKUP_SEED2:-1011}
MON_SEED2=${MON_SEED2:-1012}
LADDER=${LADDER:-0}
# Warm-up is a CAP, not a duration — a cell stops as soon as its caches
# stop growing, so mixes that settle fast pay nothing for a high cap. At
# 2^31 the slowest mixes need ~700 s to fill the filter cache; a cell
# measured before its cache settles is pessimistic and not comparable
# with the mixes that did settle, so cap at 900 and let the settled ones
# exit early.
if [ "$N_LOG2" -ge 31 ]; then
  WARM_SECS=${WARM_SECS:-900}
else
  WARM_SECS=${WARM_SECS:-360}
fi
# Deepest-first within each ladder is irrelevant — sweep warms per mix.
AGE_MIXES=${AGE_MIXES:-recent:32,recent:8,recent:2,uniform,oldest:0.1,oldest:0.01}
MON_MIXES=${MON_MIXES:-recent:8,uniform,oldest:0.01}
SINCE_POLICIES=${SINCE_POLICIES:-last-epoch,genesis}
# Single-threaded is the paper's unit; add e.g. WORKERS=1,8 for context.
WORKERS=${WORKERS:-1}
# The saturation ladder (see the header). Lookups by default; add `absent`
# to LOAD_MIXES for the monitor ladder.
LOAD=${LOAD:-0}
LOAD_WORKERS=${LOAD_WORKERS:-1,2,4,8,16}
LOAD_MIXES=${LOAD_MIXES:-uniform}
LOAD_SECS=${LOAD_SECS:-$SECS}
LOAD_SEED=${LOAD_SEED:-1003}
# Off by default: verification runs inside one global auditor lock, which
# at 16 workers would serialize ~1% of requests and steal worker time from
# the rate being measured. Correctness is established by the paper cells
# on the same binary and store.
LOAD_VERIFY=${LOAD_VERIFY:-0}

LABEL_INDEX=${LABEL_INDEX:-disk}
if [ "$N_LOG2" -ge 31 ]; then
  LABEL_INDEX_FLUSH=${LABEL_INDEX_FLUSH:-4194304}
else
  LABEL_INDEX_FLUSH=${LABEL_INDEX_FLUSH:-262144}
fi
SUBTREE_CACHE=${SUBTREE_CACHE:-8192}
# The filter cache is the one that matters. A budget under the working
# set makes every request re-decode filter artifacts it has just evicted
# (visible as minor page faults and system time exceeding user time), and
# at 2^31 that working set runs to tens of GiB. 128 GiB is comfortable on
# a 377 GB box and leaves room for the mixes whose working set is larger
# than uniform's.
if [ "$N_LOG2" -ge 31 ]; then
  SUBTREE_CACHE_MB=${SUBTREE_CACHE_MB:-32768}
  FILTER_CACHE_MB=${FILTER_CACHE_MB:-131072}
else
  SUBTREE_CACHE_MB=${SUBTREE_CACHE_MB:-16384}
  FILTER_CACHE_MB=${FILTER_CACHE_MB:-8192}
fi
# The load ladder's filter budget. At 2^31 the w = 1 cells' filter cache
# settled at ~60 GiB of the 128 GiB budget, but 16 workers keep filling
# into the long tail of the uniform working set, and 128 GiB plus the
# ~20 GiB everything else holds does not fit a 128 GB cgroup — an
# OOM kill, not a measurement. 80 GiB holds the settled working set with
# headroom. The filter_cache_mb column records it per row; the ladder's
# own w = 1 rung is its baseline, so compare within the ladder, not with
# the 128 GiB paper cells.
if [ "$N_LOG2" -ge 31 ]; then
  LOAD_FILTER_CACHE_MB=${LOAD_FILTER_CACHE_MB:-81920}
else
  LOAD_FILTER_CACHE_MB=${LOAD_FILTER_CACHE_MB:-$FILTER_CACHE_MB}
fi

HOST_TAG=${HOST_TAG:-$(hostname -s 2>/dev/null || hostname)}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-target/$HOST_TAG}

RUN_TAG=${RUN_TAG:-$(date -u +%Y%m%d-%H%M)-$HOST_TAG-n${N_LOG2}m${M}}
RESULTS_ROOT=${RESULTS_ROOT:-results/serving}
OUT=$RESULTS_ROOT/$RUN_TAG
CSV=$OUT/serving.csv
# Per-request rows. Set OPS_CSV= (empty) to skip them.
OPS_CSV=${OPS_CSV-$OUT/serving_ops.csv}
if [ -e "$OUT" ]; then
  echo "$OUT already exists — set RUN_TAG to something new" >&2
  exit 1
fi
mkdir -p "$OUT"
MAIN=$OUT/run.log
: > "$MAIN"
RESULTS=$OUT/RESULTS.txt
: > "$RESULTS"

say()  { printf '\n=== %s  [%s]\n' "$1" "$(date -u +%H:%M:%S)" | tee -a "$MAIN"; }
note() { printf '%s\n' "$1" | tee -a "$MAIN"; }
result() { printf '%s\n' "$1" | tee -a "$RESULTS" >> "$MAIN"; }

step() {
  local name=$1; shift
  local log=$OUT/$name.log
  say "$name"
  local started=$SECONDS
  if command -v /usr/bin/time >/dev/null 2>&1 && /usr/bin/time -v true >/dev/null 2>&1; then
    /usr/bin/time -v "$@" > "$log" 2>&1 || { note "FAILED: $name (see $log)"; return 1; }
    grep -E "Maximum resident set size|Elapsed \(wall" "$log" | tee -a "$MAIN" || true
  else
    "$@" > "$log" 2>&1 || { note "FAILED: $name (see $log)"; return 1; }
  fi
  note "ok in $((SECONDS - started))s -> $log"
}

# `step` plus system-wide sidecars for the load ladder: vmstat's us/sy/wa/id
# and bi tell CPU-, I/O- and lock-bound apart, which the process's own
# rusage cannot. Each tool is probed first (macOS has no vmstat, and its
# iostat takes other flags) and killed when the step ends.
step_load() {
  local name=$1; shift
  local pids=()
  if vmstat -t 1 1 >/dev/null 2>&1; then
    vmstat -t 10 > "$OUT/$name.vmstat" 2>&1 &
    pids+=($!)
  fi
  if iostat -dxt 1 1 >/dev/null 2>&1; then
    iostat -dxt 10 > "$OUT/$name.iostat" 2>&1 &
    pids+=($!)
  fi
  local rc=0
  step "$name" "$@" || rc=$?
  if [ ${#pids[@]} -gt 0 ]; then
    kill "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
  return $rc
}

# This process's cgroup-v2 memory cap: the tightest memory.max on the path
# from its cgroup to the root (slurm sets it on the job, so the task's own
# cgroup usually reads "max"). What the load ladder's filter budget must
# fit under.
cgroup_memory_max() {
  local p f v
  p=$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null | head -1 || true)
  [ -n "$p" ] || { echo "unknown (no cgroup v2)"; return 0; }
  while :; do
    f=/sys/fs/cgroup${p%/}/memory.max
    if [ -r "$f" ]; then
      v=$(cat "$f")
      if [ "$v" != max ]; then
        echo "$((v / 1073741824)) GiB ($v bytes, $f)"
        return 0
      fi
    fi
    { [ -z "$p" ] || [ "$p" = / ]; } && break
    p=${p%/*}
  done
  echo "max (no limit on the cgroup path)"
}

# ---------------------------------------------------------------------------
# 0. Environment. Per-request numbers are only meaningful against the
#    topology they came from — same fields as every other round script.
# ---------------------------------------------------------------------------
LSCPU_OUT=$(lscpu 2>/dev/null || true)
lscpu_field() { printf '%s\n' "$LSCPU_OUT" | sed -n "s/^ *$1: *//p" | head -1 || true; }
{
  echo "run          $RUN_TAG"
  echo "date         $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host         $(hostname 2>/dev/null || echo unknown)"
  echo "kernel       $(uname -srm)"
  echo "commit       $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "branch       $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
  echo "rustc        $(rustc --version)"
  [ -n "$(lscpu_field 'Model name')" ] && echo "cpu          $(lscpu_field 'Model name')"
  if [ -n "$(lscpu_field 'Socket(s)')" ]; then
    echo "topology     $(lscpu_field 'Socket(s)') socket(s) x $(lscpu_field 'Core(s) per socket') core(s) x $(lscpu_field 'Thread(s) per core') thread(s)/core"
  fi
  [ -n "$(lscpu_field 'NUMA node(s)')" ] && echo "numa         $(lscpu_field 'NUMA node(s)') node(s)"
  echo "cores        $(nproc 2>/dev/null || echo '?') usable by this process"
  if [ -r /proc/self/status ]; then
    echo "cpus allowed $(sed -n 's/^Cpus_allowed_list:[[:space:]]*//p' /proc/self/status)"
  fi
  [ -n "${SLURM_JOB_ID:-}" ] && echo "slurm        job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST:-?}"
  echo "store        $STORE_DIR ($EXISTING labels, n=2^${N_LOG2}, m=${M}, cap=${CAP}, trie_top=${TRIE_TOP}, bucket_leaves=${BUCKET_LEAVES}, min_meta=${MIN_META}, tiers=${TIERS})"
  echo "cells        secs=${SECS} warm=${WARM_SECS}s workers=${WORKERS}"
  echo "uniform      lookup cold/steady(seed ${LOOKUP_SEED})/repeat(seed ${LOOKUP_SEED2}), monitor absent since=uniform steady(seed ${MON_SEED})/repeat(seed ${MON_SEED2}); warm-ups on salted seeds"
  if [ "$LADDER" = 1 ]; then
    echo "age ladder   ${AGE_MIXES}"
    echo "monitors     mixes=${MON_MIXES} since=${SINCE_POLICIES}"
  fi
  if [ "$LOAD" = 1 ]; then
    echo "load         workers=${LOAD_WORKERS} mixes=${LOAD_MIXES} secs=${LOAD_SECS} seed=${LOAD_SEED} filters=${LOAD_FILTER_CACHE_MB} MiB verify=${LOAD_VERIFY}"
  else
    echo "load         off (LOAD=0)"
  fi
  echo "caches       subtree=${SUBTREE_CACHE} entries / ${SUBTREE_CACHE_MB} MiB, filters=${FILTER_CACHE_MB} MiB"
  echo "cgroup mem   $(cgroup_memory_max)"
  if [ "${AUDITOR_BOOTSTRAP:-1}" = 1 ]; then
    echo "auditor      adopts served head (TOFU); answers verified, chain not audited"
  else
    echo "auditor      audits chain from genesis, state=${AUDITOR_STATE:-per-cell (unshared)}"
  fi
  echo
  free -g 2>/dev/null || true
  df -h . 2>/dev/null || true
} > "$OUT/env.txt"
cat "$OUT/env.txt" | tee -a "$MAIN"

[ -d "$STORE_DIR" ] || { note "ABORT: $STORE_DIR does not exist"; exit 1; }

# ---------------------------------------------------------------------------
# 1. Build + suite.
# ---------------------------------------------------------------------------
step build cargo build --release --bins

if [ "${SKIP_TEST:-0}" = 1 ]; then
  note "skipping suite (SKIP_TEST=1)"
else
  step test cargo test --release
  grep -hE "^test result" "$OUT/test.log" | awk -F'[ ;]' '{p+=$4; f+=$7} END {
    printf "suite: %d passed, %d failed\n", p, f }' | tee -a "$MAIN"
fi

LOADGEN=$CARGO_TARGET_DIR/release/fmn_loadgen

# What every sweep here shares: the store's committed shape, the subtree
# cache, the label index and (below) the auditor mode. The per-section
# arrays add the scalar flags they set differently (--secs,
# --filter-cache-mb) — clap refuses a scalar flag given twice — and
# `--workers`, which is a list that APPENDS on repetition (a second
# `--workers 1` after a default would read 1,1,2,4,8,16), so each cell
# names its own.
store_common=(--dir "$STORE_DIR" --m "$M" --max-entries-per-leaf "$CAP" --trie-top-depth "$TRIE_TOP" --bucket-leaves "$BUCKET_LEAVES" --min-meta-level "$MIN_META" --tiers "$TIERS"
  --no-verify-replay --fast-open --existing-labels "$EXISTING" --warmup-labels 0
  --tick-ms 0
  --subtree-cache "$SUBTREE_CACHE" --subtree-cache-mb "$SUBTREE_CACHE_MB"
  --label-index "$LABEL_INDEX" --label-index-flush-entries "$LABEL_INDEX_FLUSH")

# How each cell's verifier establishes the state it checks answers
# against. `sweep` builds a fresh auditor per cell — including each
# cell's warm run — so whatever this costs is paid per cell unless the
# cost is constant.
#
# Default: adopt the head (constant, ~instant). Alternative: audit the
# chain once into a shared state dir. Rejected by the driver if both are
# set, so make the precedence explicit here rather than passing both.
if [ -n "${AUDITOR_STATE:-}" ] && [ "${AUDITOR_BOOTSTRAP:-1}" != 1 ]; then
  mkdir -p "$AUDITOR_STATE"
  store_common+=(--auditor-state "$AUDITOR_STATE")
  note "auditor AUDITS the chain; state shared at $AUDITOR_STATE (one cold sync for the run)"
elif [ "${AUDITOR_BOOTSTRAP:-1}" = 1 ]; then
  store_common+=(--auditor-bootstrap)
  [ -n "${AUDITOR_STATE:-}" ] && \
    note "ignoring AUDITOR_STATE: AUDITOR_BOOTSTRAP=1 adopts the head instead of auditing"
  note "auditor ADOPTS the served head (answers still verified; no genesis walk)"
else
  note "auditor AUDITS the chain from genesis per cell (no AUDITOR_STATE set)"
fi

# The paper cells and the mix ladders.
sweep_common=("${store_common[@]}" --secs "$SECS" --filter-cache-mb "$FILTER_CACHE_MB")
if [ -n "$OPS_CSV" ]; then
  sweep_common+=(--ops-csv "$OPS_CSV")
  note "per-request rows -> $OPS_CSV"
fi

# The load ladder: no per-request rows unless asked for.
LOAD_OPS_CSV=${LOAD_OPS_CSV:-}
load_common=("${store_common[@]}" --secs "$LOAD_SECS" --filter-cache-mb "$LOAD_FILTER_CACHE_MB"
  --workers "$LOAD_WORKERS" --query-seed "$LOAD_SEED" --verify-fraction "$LOAD_VERIFY"
  --warm-secs "$WARM_SECS")
if [ -n "$LOAD_OPS_CSV" ]; then
  load_common+=(--ops-csv "$LOAD_OPS_CSV")
fi

# ---------------------------------------------------------------------------
# 2. The uniform cells — the paper's numbers. Cold first: each cell is its
#    own process, and --drop-page-cache evicts every store file before the
#    open, so "cold" means cold even after a previous run.
# ---------------------------------------------------------------------------
lookups=(--mixes uniform --workers "$WORKERS")
monitors=(--mixes absent --lookup-share 0.0 --since-policy uniform --workers "$WORKERS")

step lookup-cold "$LOADGEN" sweep "${sweep_common[@]}" "${lookups[@]}" \
  --warm-secs 0 --drop-page-cache --name lookup-cold --csv "$CSV"
step lookup-steady "$LOADGEN" sweep "${sweep_common[@]}" "${lookups[@]}" \
  --warm-secs "$WARM_SECS" --query-seed "$LOOKUP_SEED" --name lookup-steady --csv "$CSV"
step lookup-repeat "$LOADGEN" sweep "${sweep_common[@]}" "${lookups[@]}" \
  --warm-secs "$WARM_SECS" --query-seed "$LOOKUP_SEED2" --name lookup-repeat --csv "$CSV"
step mon-steady "$LOADGEN" sweep "${sweep_common[@]}" "${monitors[@]}" \
  --warm-secs "$WARM_SECS" --query-seed "$MON_SEED" --name mon-steady --csv "$CSV"
step mon-repeat "$LOADGEN" sweep "${sweep_common[@]}" "${monitors[@]}" \
  --warm-secs "$WARM_SECS" --query-seed "$MON_SEED2" --name mon-repeat --csv "$CSV"

result "=== UNIFORM CELLS (workers=$WORKERS, ${SECS}s each) ==================="
result "store: $STORE_DIR  n=$EXISTING labels  m=$M  tiers=$TIERS"
result "Quote lookup-steady and mon-steady. cold is the empty-cache number;"
result "repeat is the same cell on a second seed: its spread is the noise."
result ""
for cell in lookup-cold lookup-steady lookup-repeat mon-steady mon-repeat; do
  result "--- $cell ---"
  sed -n '/^== /,$p' "$OUT/$cell.log" >> "$RESULTS"
  result ""
done

# ---------------------------------------------------------------------------
# 2b. LOAD=1 — the saturation ladder: closed-loop workers LOAD_WORKERS, one
#     sweep process per kind (see the header).
# ---------------------------------------------------------------------------
if [ "$LOAD" != 1 ]; then
  note "skipping the load ladder (set LOAD=1 to run it)"
else
  load_lookup_mixes=()
  load_mon=0
  IFS=',' read -r -a LOAD_MIX_LIST <<< "$LOAD_MIXES"
  for mix in "${LOAD_MIX_LIST[@]}"; do
    if [ "$mix" = absent ]; then
      load_mon=1
    else
      load_lookup_mixes+=("$mix")
    fi
  done
  load_steps=()
  if [ ${#load_lookup_mixes[@]} -gt 0 ]; then
    lookup_mix_arg=$(IFS=','; echo "${load_lookup_mixes[*]}")
    step_load load-lookup "$LOADGEN" sweep "${load_common[@]}" --mixes "$lookup_mix_arg" \
      --name lookup-load --csv "$CSV"
    load_steps+=(load-lookup)
  fi
  if [ "$load_mon" = 1 ]; then
    step_load load-mon "$LOADGEN" sweep "${load_common[@]}" --mixes absent \
      --lookup-share 0.0 --since-policy uniform --name mon-load --csv "$CSV"
    load_steps+=(load-mon)
  fi

  result "=== LOAD (closed-loop worker ladder) ==================================="
  result "workers=$LOAD_WORKERS  mixes=$LOAD_MIXES  ${LOAD_SECS}s per rung  seed=$LOAD_SEED"
  result "filter cache ${LOAD_FILTER_CACHE_MB} MiB (paper cells: ${FILTER_CACHE_MB}); verify fraction $LOAD_VERIFY"
  result "Scaling is relative to the ladder's own w=1 rung. vmstat/iostat: <step>.vmstat/.iostat."
  result ""
  result "Reading each rung: req/s, scaling vs w=1, utilization/worker, fs inputs/request,"
  result "voluntary switches/request, filter-cache hit rate / sweeps / replaced, vmstat us/sy/wa/id."
  result "- CPU-bound: utilization/worker ~ 1 and vmstat us+sy tracks workers/16. The 16-rung"
  result "  req/s is the saturated rate; quote it with /s/core."
  result "- I/O-bound: utilization/worker << 1, wa high, bi plateaus, fs inputs/request flat."
  result "  The saturated rate is the drive's; quote it with the fio gate and FILTER_CACHE_MB."
  result "- Lock-bound: utilization/worker falls as workers rise, wa low, id high, voluntary"
  result "  switches/request rising, fs inputs/request flat. Then schedule the deferred fixes"
  result "  (single-flight on ArtifactCache, eviction off the request thread) and re-run only"
  result "  the load step. Triggers: replaced > ~1% of misses, sweeps > 0 with p999 spikes,"
  result "  or the lock signature."
  result ""
  [ ${#load_steps[@]} -gt 0 ] || note "LOAD=1 but LOAD_MIXES ('$LOAD_MIXES') names no mix"
  for cell in ${load_steps[@]+"${load_steps[@]}"}; do
    result "--- $cell ---"
    sed -n '/^== /,$p' "$OUT/$cell.log" >> "$RESULTS"
    result ""
  done
fi

if [ "$LADDER" != 1 ]; then
  note "skipping the mix ladders (set LADDER=1 to run them)"
else
# ---------------------------------------------------------------------------
# 3. Section A — lookup age ladder, warm + cold.
# ---------------------------------------------------------------------------
step age-ladder "$LOADGEN" sweep "${sweep_common[@]}" --workers "$WORKERS" \
  --mixes "$AGE_MIXES" --cold-first --warm-secs "$WARM_SECS" \
  --name "$RUN_TAG-age" --csv "$CSV"

result "=== A. LOOKUP COMPUTE TIME vs TARGET AGE (workers=$WORKERS) ======="
result "store: $STORE_DIR  n=$EXISTING labels  m=$M  tiers=$TIERS"
result ""
result "Approximate median leaves-after-target per mix (universe n):"
result "  recent:L        ~ n/(2L) and younger as L grows"
result "  uniform         ~ n/2"
result "  oldest:f        ~ n(1 - f/2), i.e. nearly all of n"
result "Latency AND mean proof bytes per cell are in the rows below and in"
result "serving.csv (p50/p90/p99/p999 us + mean_bytes columns)."
result ""
sed -n '/^== /,$p' "$OUT/age-ladder.log" >> "$RESULTS"
result ""

# ---------------------------------------------------------------------------
# 4. Section B — monitor compute time at the two `since` extremes.
# ---------------------------------------------------------------------------
if [ "${SKIP_MONITORS:-0}" = 1 ]; then
  note "skipping monitors (SKIP_MONITORS=1)"
else
  result "=== B. MONITOR COMPUTE TIME (lookup share 0, workers=$WORKERS) ===="
  IFS=',' read -r -a POLICIES <<< "$SINCE_POLICIES"
  for pol in "${POLICIES[@]}"; do
    # Every monitor is verified, at every bound. A monitor needs nothing but
    # (identity, since): labels are one per (identity, bucket) and "latest"
    # is positional, so a client with no ledger can check an unchanged
    # answer over [since, head) and a change notice as a lookup at a
    # position >= since.
    step "monitors-$pol" "$LOADGEN" sweep "${sweep_common[@]}" --workers "$WORKERS" \
      --mixes "$MON_MIXES" --lookup-share 0.0 --since-policy "$pol" \
      --verify-fraction 1 --warm-secs "$WARM_SECS" \
      --name "$RUN_TAG-mon-$pol" --csv "$CSV"
    result "--- since=$pol (every answer verified) ---"
    sed -n '/^== /,$p' "$OUT/monitors-$pol.log" >> "$RESULTS"
    result ""
  done
  result "since is a 0-based leaf position, inclusive: last-epoch = head - 1"
  result "asks about the newest leaf only; genesis = 0 asks about every"
  result "position, so nearly every answer there is a change notice (a"
  result "lookup proof). since-insert is absent: without warm-up labels it"
  result "degrades to genesis."
fi
fi  # LADDER

result "canonical data: $CSV (one row per op per cell, incl. mean_bytes)"
if [ -n "$OPS_CSV" ] && [ -s "$OPS_CSV" ]; then
  result "per-request rows: $OPS_CSV ($(wc -l < "$OPS_CSV") lines, $(du -h "$OPS_CSV" | cut -f1))"
  result "  columns: run,mix,workers,op,outcome,worker,label_index,micros,bytes,"
  result "           head_epoch,since_epoch,entry_epoch,covered_leaves,covered_entries,"
  result "           script_bytes,path_len,absence_labels,verified"
  result "  label_index is the age axis (0 = oldest label, n-1 = newest);"
  result "  covered_leaves is how many leaves the proof's absence region"
  result "  spans — (entry_epoch,head] for lookups, (since_epoch,head] for"
  result "  unchanged monitors; covered_entries is the same window in"
  result "  entries. Join to the summary CSV on the run column."
fi
say "done"
note "send back the whole directory: $OUT"
