#!/usr/bin/env bash
#
# Serving soak — build (or reopen) a store, serve it over HTTP for days
# under load, and record whether it stays correct and flat.
#
#   TICK_MS=5000 bash rust/scripts/soak.sh                      # laptop mini-soak, ~1h, 6x time-compressed
#   N_LOG2=31 M=30 SOAK_SECS=259200 SEGMENT_SECS=3600 KILL_EVERY_SECS=14400 \
#     TIERS=design TRIE_TOP=10 BUCKET_LEAVES=16384 \
#     LOOKUP_RATE=200 MONITOR_RATE=20 bash rust/scripts/soak.sh      # the 2^31 store
#
# Defaults are a laptop-sized store of the same shape as the 2^31 one:
# one leaf per epoch of 10,500 entries (the Feb-2026 trace rate), band
# floor 0, persisted trie tops, and 16-leaf buckets so that 2^21 entries
# (200 leaves) close a dozen buckets and keep one open.
#
# EVERY TIER FLOOR MUST SIT AT OR BELOW BUCKET HEIGHT (log2 BUCKET_LEAVES).
# No node above bucket height carries a Bloom filter, so a tier named up
# there stores NOTHING: the store opens and serves, it just holds less
# than the spec reads like, and the absence walk falls back to rebuilding
# filters from leaf runs. `fmn_capacity --project <log2 entries>
# --bucket-leaves <L> --tiers <spec>` prints what a spec actually stores.
#
# What the soak makes observable:
#   zero verification failures   -> every response verified (verify-fraction 1.0),
#                                   auditor anchored at genesis, exit code 2 halts
#                                   the whole soak the moment one fails
#   flat RAM                     -> rss.csv, one server-RSS sample a minute
#   disk growth as modelled      -> disk.csv + periodic fmn_capacity reports
#                                   (bytes per new leaf, i.e. per epoch)
#   epoch pipeline lag bounded   -> late_ticks / max_lag_us / worst_commit_us
#                                   per segment row in segments.csv
#   stable latency percentiles   -> one CSV row per op per segment = the time
#                                   series a single 72h aggregate cannot give
#
# Architecture: one long-lived fmn_server (fast-open, disk label index,
# detach) is the specimen; RSS continuity is why it must not restart between
# segments. fmn_loadgen drives it over HTTP loopback in back-to-back
# SEGMENT_SECS runs — trace-mode epochs (server runs --epoch-secs 0 --admin,
# so the driver commits and knows exactly what each epoch holds), open-loop
# lookup/monitor traffic, 100% verification. A kill scheduler SIGKILLs the
# server at KILL_EVERY_SECS(+-jitter) and restarts it, timing the recovery —
# the driver rides through the outage counting errors, which is by design:
# it exercises crash recovery with a real SIGKILL.
# The final step reopens the store WITHOUT --fast-open and WITHOUT
# --no-verify-replay: the full replay deep audit, after a week of fast opens.
#
# Failure policy: loadgen exit 2 (verification failure) halts everything —
# there is nothing worth measuring past a broken invariant. Exit 1 while the
# server is down is an expected kill-window casualty: wait for the restart,
# retry, and only three consecutive failures without a live server halt the
# run. Everything else is recorded and the soak keeps going.
#
# The store is built here if absent (all-unique labels — the WhatsApp
# registered-user base; updates arrive via the soak's trace epochs). A
# build that died halfway leaves no .build-complete marker and aborts with
# resume instructions rather than silently double-registering.
#
# Overridable: RUN_TAG, HOST_TAG, CARGO_TARGET_DIR, STORE_DIR, N_LOG2, M,
# CAP, TRIE_TOP, BUCKET_LEAVES, MIN_META, TIERS, SEED, SOAK_SECS, SEGMENT_SECS, TICK_MS, TRACE,
# LOOKUP_RATE, MONITOR_RATE, OPEN_WORKERS, SERVER_WORKERS, PORT,
# KILL_EVERY_SECS, KILL_JITTER_SECS, RSS_SAMPLE_SECS, DISK_SAMPLE_SECS,
# CAPACITY_EVERY_SECS, SERVER_WAIT_SECS, WARMUP_BATCH, BUILD_WORKERS,
# BUILD_EXISTING, LABEL_INDEX_FLUSH, INGEST_THREADS, SUBTREE_CACHE,
# SUBTREE_CACHE_MB, FILTER_CACHE_MB, SKIP_TEST, SKIP_KILLS, SKIP_REPLAY_AUDIT,
# CAPACITY_STRICT.

set -euo pipefail

cd "$(dirname "$0")/.."                 # the rust/ crate root

# ---------------------------------------------------------------------------
# Knobs. Defaults are the LAPTOP MINI-SOAK (2^21 entries, ~25 min soak,
# kills every ~7 min) — the harness shakedown. The header shows the 2^31
# line.
# ---------------------------------------------------------------------------
N_LOG2=${N_LOG2:-21}
# Filter exponent: sized to a BUCKET's entries, since nothing above bucket
# height carries a filter. 22 holds a 16-leaf bucket of 10,500-entry
# (Feb-2026 trace rate) leaves at a few percent false positives.
M=${M:-22}
N=$((1 << N_LOG2))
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
# whole leaf. Committed like the cap (every open must pass the same value)
# and needs MIN_META=0. 10 at the 2^31 scale; 4 suits a laptop store.
TRIE_TOP=${TRIE_TOP:-4}
# Leaves per label bucket (every update of an identity whose leaf falls in
# bucket w is committed under the label VRF(id, w)); part of the committed
# store like the cap, so every open must pass the value the store was
# built with. 16,384 one-epoch leaves is a 5.7-day bucket at 30 s epochs.
BUCKET_LEAVES=${BUCKET_LEAVES:-16}

# Every floor at or below bucket height (4 at 16 leaves).
TIERS=${TIERS:-full:0:4:5}
SEED=${SEED:-42}

SOAK_SECS=${SOAK_SECS:-1500}
SEGMENT_SECS=${SEGMENT_SECS:-300}
# 30000 is the DESIGN CADENCE and the default on purpose: at a compressed
# tick the commit windows eat most of every tick and inflate segment p99s
# several-fold. Compress time deliberately (mini-soak), never accidentally.
TICK_MS=${TICK_MS:-30000}
TRACE=${TRACE:-data/feb_1_2026.csv}
LOOKUP_RATE=${LOOKUP_RATE:-100}
MONITOR_RATE=${MONITOR_RATE:-10}
OPEN_WORKERS=${OPEN_WORKERS:-4}
SERVER_WORKERS=${SERVER_WORKERS:-}      # empty = fmn_server's default (cores-2)
PORT=${PORT:-8471}

# Where the load driver's auditor keeps its audited chain. Defaults to
# this run's own directory; point SEVERAL runs at ONE path (a rate
# ladder, then the real soak) and the build's epoch chain is audited
# once instead of once per invocation — at 2^31 that is ~33k epochs of
# catch-up, which would otherwise swamp a short run before it measures
# anything. It is a cache of verified state, not evidence: deleting it
# only costs the next run its catch-up.
AUDITOR_STATE=${AUDITOR_STATE:-}
KILL_EVERY_SECS=${KILL_EVERY_SECS:-420}
KILL_JITTER_SECS=${KILL_JITTER_SECS:-60}
RSS_SAMPLE_SECS=${RSS_SAMPLE_SECS:-60}
DISK_SAMPLE_SECS=${DISK_SAMPLE_SECS:-600}
CAPACITY_EVERY_SECS=${CAPACITY_EVERY_SECS:-21600}
SERVER_WAIT_SECS=${SERVER_WAIT_SECS:-600}

# Entries per warm-up commit — one leaf each. 10,500 is the Feb-2026 trace
# rate; today's is about 2.2x that, 23,000 (docs/whatsapp_update_rate.md §5).
WARMUP_BATCH=${WARMUP_BATCH:-10500}
BUILD_WORKERS=${BUILD_WORKERS:-8}
INGEST_THREADS=${INGEST_THREADS:-0}
SUBTREE_CACHE=${SUBTREE_CACHE:-8192}
SUBTREE_CACHE_MB=${SUBTREE_CACHE_MB:-16384}
FILTER_CACHE_MB=${FILTER_CACHE_MB:-8192}
# 4M memtable entries is the production flush size; benchmark scales use
# 256Ki so the index actually flushes and merges (at small n the 4M
# memtable would never flush at all).
if [ "$N_LOG2" -ge 31 ]; then
  LABEL_INDEX_FLUSH=${LABEL_INDEX_FLUSH:-4194304}
else
  LABEL_INDEX_FLUSH=${LABEL_INDEX_FLUSH:-262144}
fi

export FMN_STAGE_TIMING=${FMN_STAGE_TIMING:-8}

HOST_TAG=${HOST_TAG:-$(hostname -s 2>/dev/null || hostname)}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-target/$HOST_TAG}
STORE_DIR=${STORE_DIR:-$CARGO_TARGET_DIR/soak-n${N_LOG2}m${M}}

RUN_TAG=${RUN_TAG:-$(date -u +%Y%m%d-%H%M)-$HOST_TAG-n${N_LOG2}m${M}}
OUT=results/soak/$RUN_TAG
if [ -e "$OUT" ]; then
  echo "$OUT already exists — set RUN_TAG to something new" >&2
  exit 1
fi
mkdir -p "$OUT"
MAIN=$OUT/run.log
: > "$MAIN"
RESULTS=$OUT/RESULTS.txt
: > "$RESULTS"
SEG_CSV=$OUT/segments.csv
PID_FILE=$OUT/server.pid
STOP_FILE=$OUT/stop
AUDITOR_DIR=${AUDITOR_STATE:-$OUT/auditor}
mkdir -p "$AUDITOR_DIR"

say()  { printf '\n=== %s  [%s]\n' "$1" "$(date -u +%H:%M:%S)" | tee -a "$MAIN"; }
note() { printf '%s\n' "$1" | tee -a "$MAIN"; }
result() { printf '%s\n' "$1" | tee -a "$RESULTS" >> "$MAIN"; }

now_s()  { date +%s; }
# Milliseconds where python3 exists (recovery times are sub-second at small
# scales); whole seconds otherwise.
now_ms() { python3 -c 'import time; print(int(time.time()*1000))' 2>/dev/null || echo "$(( $(now_s) * 1000 ))"; }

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

# ---------------------------------------------------------------------------
# 0. Environment + preflight. Same env fields as the p4 scripts (the pool
#    is not uniform); plus the loopback probe — the whole architecture
#    rests on binding 127.0.0.1, which no run on this pool has needed yet.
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
  echo "scale        n=2^${N_LOG2} (${N} entries), m=${M}, cap=${CAP}, trie_top=${TRIE_TOP}, bucket_leaves=${BUCKET_LEAVES}, min_meta_level=${MIN_META}, tiers=${TIERS}"
  echo "soak         ${SOAK_SECS}s in ${SEGMENT_SECS}s segments, tick ${TICK_MS}ms, trace ${TRACE}"
  echo "query load   open-loop lookup ${LOOKUP_RATE}/s + monitor ${MONITOR_RATE}/s on ${OPEN_WORKERS} workers, verify 100%"
  echo "kills        every ${KILL_EVERY_SECS}s +- ${KILL_JITTER_SECS}s$([ "${SKIP_KILLS:-0}" = 1 ] && echo ' (DISABLED)')"
  echo "caches       subtree=${SUBTREE_CACHE} entries / ${SUBTREE_CACHE_MB} MiB, filters=${FILTER_CACHE_MB} MiB"
  echo "index flush  ${LABEL_INDEX_FLUSH} memtable entries"
  echo "store        ${STORE_DIR}"
  echo "auditor      ${AUDITOR_DIR}$([ -n "${AUDITOR_STATE:-}" ] && echo ' (shared)')"
  echo
  free -g 2>/dev/null || true
  df -h . 2>/dev/null || true
} > "$OUT/env.txt"
cat "$OUT/env.txt" | tee -a "$MAIN"

say "preflight"
command -v curl >/dev/null 2>&1 || { note "ABORT: curl not found (liveness checks need it)"; exit 1; }
[ -f "$TRACE" ] || { note "ABORT: trace file $TRACE not found"; exit 1; }
if command -v python3 >/dev/null 2>&1; then
  if python3 - "$PORT" > "$OUT/loopback.txt" 2>&1 <<'PYEOF'
import socket, sys, time
port = int(sys.argv[1])
# Retry: a rate ladder runs several soaks back to back, and the previous
# run's server may still be releasing the port. A busy port is a wait,
# not a verdict; only a port still busy after 30s means this box cannot
# host the soak.
deadline = time.time() + 30
while True:
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        break
    except OSError as e:
        s.close()
        if time.time() >= deadline:
            raise
        print("port %d busy (%s), waiting..." % (port, e.strerror))
        time.sleep(2)
s.listen(1)
c = socket.socket()
c.connect(("127.0.0.1", port))
conn, _ = s.accept()
c.send(b"x")
assert conn.recv(1) == b"x", "loopback roundtrip lost the byte"
print("loopback OK: bind+connect+roundtrip on 127.0.0.1:%d" % port)
PYEOF
  then
    tee -a "$MAIN" < "$OUT/loopback.txt"
  else
    tee -a "$MAIN" < "$OUT/loopback.txt"
    note "LOOPBACK PROBE FAILED — this box cannot run the HTTP soak on port $PORT."
    note "Try another PORT, or fall back to designing an in-process soak."
    exit 1
  fi
else
  note "python3 not found — skipping probe; the server-start check below decides"
fi

# ---------------------------------------------------------------------------
# 1. Build binaries + suite.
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
SERVER=$CARGO_TARGET_DIR/release/fmn_server
CAPACITY=$CARGO_TARGET_DIR/release/fmn_capacity

# ---------------------------------------------------------------------------
# 2. The store: build if absent. All-unique labels, disk index, detach —
#    the production shape. `--tick-ms 0` so the only commits are the
#    deterministic warm-up batches. The marker file is what tells a
#    finished store from one whose build died halfway.
# ---------------------------------------------------------------------------
BUILD_MARKER=$STORE_DIR/.build-complete
if [ -f "$BUILD_MARKER" ]; then
  note "store $STORE_DIR already built ($(cat "$BUILD_MARKER"))"
elif [ -d "$STORE_DIR" ] && [ -z "${BUILD_EXISTING:-}" ]; then
  note "ABORT: $STORE_DIR exists but has no $BUILD_MARKER — a build died partway."
  note "Either delete it, or resume: read the committed leaf count from"
  note "  $CAPACITY --dir $STORE_DIR --tiers $TIERS"
  note "and rerun with BUILD_EXISTING=<that count>."
  exit 1
else
  BUILD_EXISTING=${BUILD_EXISTING:-0}
  build_cmd=("$LOADGEN" in-process \
    --dir "$STORE_DIR" --m "$M" --max-entries-per-leaf "$CAP" --trie-top-depth "$TRIE_TOP" --bucket-leaves "$BUCKET_LEAVES" --min-meta-level "$MIN_META" --tiers "$TIERS" \
    --seed "$SEED" --no-verify-replay \
    --existing-labels "$BUILD_EXISTING" --warmup-labels "$((N - BUILD_EXISTING))" \
    --warmup-batch "$WARMUP_BATCH" \
    --secs 10 --tick-ms 0 --closed-workers "$BUILD_WORKERS" \
    --verify-fraction 0 --name "$RUN_TAG-build" --csv "$OUT/build.csv" \
    --subtree-cache "$SUBTREE_CACHE" --subtree-cache-mb "$SUBTREE_CACHE_MB" \
    --filter-cache-mb "$FILTER_CACHE_MB" --ingest-threads "$INGEST_THREADS" \
    --label-index disk --label-index-flush-entries "$LABEL_INDEX_FLUSH" --detach)
  # The exact build, recorded where the results go: a store whose build
  # command was never written down cannot be rebuilt or compared against.
  # A resume appends its own line, so the file is the build's history.
  printf '%q ' "${build_cmd[@]}" >> "$OUT/build_command.txt"
  printf '\n' >> "$OUT/build_command.txt"
  {
    echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "git_rev=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "git_branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
    echo "host=$(hostname 2>/dev/null || echo unknown)"
    echo "uname=$(uname -a)"
    echo "nproc=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo unknown)"
    # The script's own knobs only — never the whole environment, which can
    # carry credentials into a directory that gets copied around.
    for v in RUN_TAG HOST_TAG CARGO_TARGET_DIR STORE_DIR N_LOG2 M CAP TRIE_TOP \
             BUCKET_LEAVES MIN_META TIERS SEED WARMUP_BATCH BUILD_WORKERS \
             BUILD_EXISTING LABEL_INDEX_FLUSH INGEST_THREADS SUBTREE_CACHE \
             SUBTREE_CACHE_MB FILTER_CACHE_MB; do
      echo "$v=${!v:-}"
    done
  } > "$OUT/env.txt"
  step build-store "${build_cmd[@]}"
  echo "$RUN_TAG n=2^$N_LOG2 m=$M $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$BUILD_MARKER"
fi
du -sk "$STORE_DIR" | tee -a "$MAIN"

# ---------------------------------------------------------------------------
# 3. Capacity gate: no point soaking a store whose bytes are already wrong.
#    CAPACITY_STRICT=0 downgrades a FAIL to a warning.
# ---------------------------------------------------------------------------
say "capacity check (pre-soak)"
if "$CAPACITY" --dir "$STORE_DIR" --tiers "$TIERS" --csv "$OUT/capacity.csv" \
    > "$OUT/capacity-pre.txt" 2>&1; then
  note "capacity: PASS -> $OUT/capacity-pre.txt"
else
  note "capacity: FAIL -> $OUT/capacity-pre.txt"
  if [ "${CAPACITY_STRICT:-1}" = 1 ]; then
    note "ABORT (set CAPACITY_STRICT=0 to soak anyway)"
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# 4. Server management. One long-lived process, restarted only by the kill
#    scheduler; the pid file is how the samplers and the kill loop find it.
#    --epoch-secs 0 --admin: the load driver commits epochs, so it knows
#    exactly what each contains and the auditor can pin every one.
# ---------------------------------------------------------------------------
SERVER_ARGS=(--dir "$STORE_DIR" --listen "127.0.0.1:$PORT"
  --m "$M" --k 2 --lam 256 --max-entries-per-leaf "$CAP" --trie-top-depth "$TRIE_TOP" --bucket-leaves "$BUCKET_LEAVES" --min-meta-level "$MIN_META" --tiers "$TIERS"
  --vrf-secret-seed "$SEED"
  --epoch-secs 0 --admin --no-verify-replay --fast-open
  --label-index disk --label-index-flush-entries "$LABEL_INDEX_FLUSH"
  --ingest-threads "$INGEST_THREADS" --detach
  --subtree-cache "$SUBTREE_CACHE" --subtree-cache-mb "$SUBTREE_CACHE_MB"
  --filter-cache-mb "$FILTER_CACHE_MB")
if [ -n "$SERVER_WORKERS" ]; then SERVER_ARGS+=(--workers "$SERVER_WORKERS"); fi

server_up() { curl -sf --max-time 5 "http://127.0.0.1:$PORT/metrics" >/dev/null 2>&1; }

wait_server() {                                   # -> 0 once /metrics answers
  local waited=0
  while ! server_up; do
    sleep 1
    waited=$((waited + 1))
    [ "$waited" -ge "$SERVER_WAIT_SECS" ] && return 1
  done
  return 0
}

SERVER_LOG_N=0
start_server() {
  SERVER_LOG_N=$((SERVER_LOG_N + 1))
  local log
  log=$OUT/server-$(printf '%03d' "$SERVER_LOG_N").log
  "$SERVER" "${SERVER_ARGS[@]}" > "$log" 2>&1 &
  echo $! > "$PID_FILE"
  disown 2>/dev/null || true           # keep bash's "Killed: 9" job noise out of the log
  note "server pid $(cat "$PID_FILE") -> $log"
  wait_server || { note "SERVER FAILED TO COME UP in ${SERVER_WAIT_SECS}s (see $log)"; return 1; }
}

stop_everything() {
  touch "$STOP_FILE"
  if [ -f "$PID_FILE" ]; then
    local pid
    pid=$(cat "$PID_FILE")
    if kill -0 "$pid" 2>/dev/null; then
      kill -INT "$pid" 2>/dev/null || true      # graceful: commits pending
      for _ in $(seq 1 30); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
      done
      kill -9 "$pid" 2>/dev/null || true
    fi
  fi
  # shellcheck disable=SC2046
  kill $(jobs -p) 2>/dev/null || true
  wait 2>/dev/null || true
}
trap stop_everything EXIT

# ---------------------------------------------------------------------------
# 5. Samplers. One loop, three cadences, timestamped CSVs. The RSS series
#    is the flat-RAM criterion; disk.csv (+ index run count) is the
#    growth criterion; metrics.log keeps the server's own quantiles.
# ---------------------------------------------------------------------------
echo "ts,pid,rss_kb" > "$OUT/rss.csv"
echo "ts,store_kb,index_kb,index_files" > "$OUT/disk.csv"
CAP_N=0
sampler_loop() {
  # A supervision loop must outlive any transient failure of its probes.
  set +e
  local last_disk=0 last_cap t pid rss skb ikb ifiles
  last_cap=$(now_s)                    # capacity-pre just ran; don't repeat it
  while [ ! -f "$STOP_FILE" ]; do
    t=$(now_s)
    if [ -f "$PID_FILE" ]; then
      pid=$(cat "$PID_FILE" 2>/dev/null || echo "")
      if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        rss=$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ' || echo "")
        [ -n "$rss" ] && echo "$t,$pid,$rss" >> "$OUT/rss.csv"
        { echo "### $t"; curl -sf --max-time 5 "http://127.0.0.1:$PORT/metrics" 2>/dev/null; } \
          >> "$OUT/metrics.log" || true
      fi
    fi
    if [ $((t - last_disk)) -ge "$DISK_SAMPLE_SECS" ]; then
      last_disk=$t
      skb=$(du -sk "$STORE_DIR" 2>/dev/null | cut -f1 || echo "")
      ikb=$(du -sk "$STORE_DIR/index" 2>/dev/null | cut -f1 || echo 0)
      ifiles=$(find "$STORE_DIR/index" -type f 2>/dev/null | wc -l | tr -d ' ' || echo 0)
      [ -n "$skb" ] && echo "$t,$skb,$ikb,$ifiles" >> "$OUT/disk.csv"
    fi
    if [ "$CAPACITY_EVERY_SECS" -gt 0 ] && [ $((t - last_cap)) -ge "$CAPACITY_EVERY_SECS" ]; then
      last_cap=$t
      CAP_N=$((CAP_N + 1))
      # Read-only, no locks: safe against the live store. Mid-soak reports
      # are informational (uncommitted tails are expected), never fatal.
      "$CAPACITY" --dir "$STORE_DIR" --tiers "$TIERS" \
        > "$OUT/capacity-$(printf '%03d' "$CAP_N").txt" 2>&1 || true
    fi
    sleep "$RSS_SAMPLE_SECS"
  done
}

# ---------------------------------------------------------------------------
# 6. The kill scheduler. SIGKILL — not TERM — mid-whatever the server
#    happens to be doing, then restart and time the recovery. kills.csv is
#    the recovery-trend series (fast-open must stay flat as index runs
#    accumulate all week).
# ---------------------------------------------------------------------------
echo "ts,killed_pid,down_ms,recovered" > "$OUT/kills.csv"
kill_loop() {
  set +e
  local pause pid t0 t1 ok
  while [ ! -f "$STOP_FILE" ]; do
    pause=$((KILL_EVERY_SECS + (RANDOM % (2 * KILL_JITTER_SECS + 1)) - KILL_JITTER_SECS))
    local waited=0
    while [ "$waited" -lt "$pause" ] && [ ! -f "$STOP_FILE" ]; do
      sleep 5
      waited=$((waited + 5))
    done
    [ -f "$STOP_FILE" ] && break
    pid=$(cat "$PID_FILE" 2>/dev/null || echo "")
    [ -z "$pid" ] && continue
    kill -0 "$pid" 2>/dev/null || continue
    note "kill -9 server pid $pid [$(date -u +%H:%M:%S)]"
    t0=$(now_ms)
    kill -9 "$pid" 2>/dev/null || true
    while kill -0 "$pid" 2>/dev/null; do sleep 0.2; done
    ok=1
    start_server || ok=0
    t1=$(now_ms)
    echo "$(now_s),$pid,$((t1 - t0)),$ok" >> "$OUT/kills.csv"
    if [ "$ok" = 0 ]; then
      note "RESTART AFTER KILL FAILED — halting the soak"
      touch "$STOP_FILE"
      break
    fi
  done
}

# ---------------------------------------------------------------------------
# 7. The soak itself: segments back-to-back until the clock runs out.
# ---------------------------------------------------------------------------
say "soak: ${SOAK_SECS}s at n=2^${N_LOG2}, segments of ${SEGMENT_SECS}s"
start_server || exit 1
# Leaf count at soak start, for the B/leaf growth arithmetic — the store may
# carry growth from an earlier soak, so "n" is not the right baseline.
LEAVES0=$(sed -n 's/.*epoch [0-9]*, \([0-9]*\) leaves.*/\1/p' "$OUT"/server-001.log | head -1)
case $LEAVES0 in (*[!0-9]*|"") LEAVES0=$N ;; esac
note "soak baseline: $LEAVES0 committed leaves"
sampler_loop &
if [ "${SKIP_KILLS:-0}" = 1 ]; then
  note "kill scheduler disabled (SKIP_KILLS=1)"
else
  kill_loop &
fi

SOAK_END=$(( $(now_s) + SOAK_SECS ))
SEG=0
EXISTING=$N
CONSEC_FAIL=0
HALT_REASON=""
while [ "$(now_s)" -lt "$SOAK_END" ] && [ ! -f "$STOP_FILE" ]; do
  REMAIN=$(( SOAK_END - $(now_s) ))
  DUR=$SEGMENT_SECS
  [ "$REMAIN" -lt "$DUR" ] && DUR=$REMAIN
  [ "$DUR" -lt 30 ] && break
  SEG=$((SEG + 1))
  SEG_NAME=$(printf 'seg%04d' "$SEG")
  SEG_LOG=$OUT/$SEG_NAME.log
  note "$SEG_NAME: ${DUR}s, universe $EXISTING [$(date -u +%H:%M:%S)]"
  rc=0
  "$LOADGEN" http --server "http://127.0.0.1:$PORT" \
    --name "$SEG_NAME" --csv "$SEG_CSV" --seed "$SEED" \
    --secs "$DUR" --tick-ms "$TICK_MS" --update-mode "trace:$TRACE" \
    --existing-labels "$EXISTING" --warmup-labels 0 \
    --closed-workers 0 --open-workers "$OPEN_WORKERS" \
    --lookup-rate "$LOOKUP_RATE" --monitor-rate "$MONITOR_RATE" \
    --verify-fraction 1.0 --m "$M" --k 2 --lam 256 \
    --max-entries-per-leaf "$CAP" --bucket-leaves "$BUCKET_LEAVES" \
    --auditor-state "$AUDITOR_DIR" \
    > "$SEG_LOG" 2>&1 || rc=$?
  case $rc in
    0)
      CONSEC_FAIL=0
      # universe is CSV column 24; every op row of a run carries the same
      # value, so the file's last row is the freshest.
      U=$(awk -F, 'END { print $24 }' "$SEG_CSV" 2>/dev/null || echo "")
      case $U in (*[!0-9]*|"") ;; (*) EXISTING=$U ;; esac
      grep -E "^(elapsed|worst)" "$SEG_LOG" | sed "s/^/$SEG_NAME:   /" | tee -a "$MAIN" || true
      ;;
    2)
      HALT_REASON="$SEG_NAME reported VERIFICATION FAILURES (see $SEG_LOG)"
      break
      ;;
    *)
      CONSEC_FAIL=$((CONSEC_FAIL + 1))
      note "$SEG_NAME: exit $rc (attempt $CONSEC_FAIL of 3, likely a kill window; see $SEG_LOG)"
      if [ "$CONSEC_FAIL" -ge 3 ]; then
        HALT_REASON="three consecutive segment failures — the server is not coming back"
        break
      fi
      wait_server || { HALT_REASON="server did not answer within ${SERVER_WAIT_SECS}s"; break; }
      ;;
  esac
done

touch "$STOP_FILE"
# Zero segments must never read as success. The loop skips any tail
# shorter than 30s, so SEGMENT_SECS below that silently measures nothing.
if [ "$SEG" -eq 0 ] && [ -z "$HALT_REASON" ]; then
  HALT_REASON="no segments ran — SEGMENT_SECS=$SEGMENT_SECS is below the 30s floor, or SOAK_SECS is too short"
fi
if [ -n "$HALT_REASON" ]; then
  result "SOAK HALTED: $HALT_REASON"
fi

say "shutting down"
stop_everything
trap - EXIT

# ---------------------------------------------------------------------------
# 8. Post-mortem: capacity, the replay deep audit, and RESULTS.txt.
# ---------------------------------------------------------------------------
say "capacity check (post-soak)"
"$CAPACITY" --dir "$STORE_DIR" --tiers "$TIERS" --csv "$OUT/capacity.csv" \
  > "$OUT/capacity-post.txt" 2>&1 \
  && note "capacity: PASS -> $OUT/capacity-post.txt" \
  || note "capacity: FAIL -> $OUT/capacity-post.txt"

if [ "${SKIP_REPLAY_AUDIT:-0}" = 1 ]; then
  note "skipping replay deep audit (SKIP_REPLAY_AUDIT=1)"
else
  # No --fast-open, no --no-verify-replay: every committed epoch's bundle
  # and filter bytes re-verified from disk. Hours at 2^31 — the week's one
  # deep audit of the soak.
  step replay-audit "$LOADGEN" in-process \
    --dir "$STORE_DIR" --m "$M" --max-entries-per-leaf "$CAP" --trie-top-depth "$TRIE_TOP" --bucket-leaves "$BUCKET_LEAVES" --min-meta-level "$MIN_META" --tiers "$TIERS" \
    --seed "$SEED" --existing-labels "$EXISTING" --warmup-labels 0 \
    --secs 1 --tick-ms 0 --closed-workers 1 --verify-fraction 0 \
    --name "$RUN_TAG-replay-audit" --detach --ingest-threads "$INGEST_THREADS" \
    --label-index disk --label-index-flush-entries "$LABEL_INDEX_FLUSH" \
    --subtree-cache "$SUBTREE_CACHE" --subtree-cache-mb "$SUBTREE_CACHE_MB" \
    --filter-cache-mb "$FILTER_CACHE_MB" \
    || result "REPLAY DEEP AUDIT FAILED — see $OUT/replay-audit.log"
  grep -E "^opened" "$OUT/replay-audit.log" | tee -a "$MAIN" || true
fi

say "results"
{
  echo "=== soak $RUN_TAG ======================================================"
  echo "scale n=2^$N_LOG2 m=$M cap=$CAP trie_top=$TRIE_TOP bucket_leaves=$BUCKET_LEAVES min_meta=$MIN_META tiers=$TIERS"
  echo "soak ${SOAK_SECS}s planned, $SEG segments run, tick ${TICK_MS}ms"
  if [ -f "$SEG_CSV" ]; then
    awk -F, 'NR > 1 {
        ok[$2] += $3; err[$2] += $5; ver[$2] += $6; vf[$2] += $7
        if ($14 > p99[$2]) p99[$2] = $14
        if ($20 > wc) wc = $20
        late += $21; total_vf += $7
        leaves = $19; universe = $24
      }
      END {
        for (op in ok)
          printf "%-8s ok %-12d errors %-8d verified %-12d verify_failed %d  worst p99 %.1fms\n",
                 op, ok[op], err[op], ver[op], vf[op], p99[op] / 1000.0
        printf "worst epoch commit %.1fms   late ticks (all segments) %d\n", wc / 1000.0, late
        printf "final universe %d labels, last committed leaf count %d\n", universe, leaves
        printf "TOTAL VERIFY FAILURES %d%s\n", total_vf, (total_vf == 0 ? "  (criterion: 0)" : "  <-- CRITERION FAILED")
      }' "$SEG_CSV"
  fi
  if [ -f "$OUT/kills.csv" ]; then
    awk -F, 'NR > 1 { n++; if ($3 > worst) worst = $3; sum += $3; bad += (1 - $4) }
      END { if (n > 0)
        printf "kills %d   recovery mean %.1fs worst %.1fs   failed restarts %d\n",
               n, sum / n / 1000.0, worst / 1000.0, bad }' "$OUT/kills.csv"
  fi
  if [ -f "$OUT/rss.csv" ]; then
    awk -F, 'NR > 1 { n++; if (min == 0 || $3 < min) min = $3; if ($3 > max) max = $3; last = $3 }
      END { if (n > 0)
        printf "server RSS min %.1f GiB  max %.1f GiB  final %.1f GiB  (%d samples)\n",
               min / 1048576.0, max / 1048576.0, last / 1048576.0, n }' "$OUT/rss.csv"
  fi
  if [ -f "$OUT/disk.csv" ] && [ -f "$SEG_CSV" ]; then
    awk -F, -v n0="$LEAVES0" '
      FNR == 1 { f++ }
      f == 1 && FNR > 1 { if (first == 0) first = $2; last_kb = $2 }
      f == 2 && FNR > 1 { leaves = $19 }
      END {
        grown = leaves - n0
        if (grown > 0 && first > 0)
          printf "disk %d -> %d MiB over %d new leaves = %.1f B/leaf  (compare fmn_capacity per-leaf rows)\n",
                 first / 1024, last_kb / 1024, grown, (last_kb - first) * 1024.0 / grown
      }' "$OUT/disk.csv" "$SEG_CSV"
  fi
  [ -n "$HALT_REASON" ] && echo "HALTED EARLY: $HALT_REASON"
  echo "capacity pre/post + periodic, rss.csv, disk.csv, kills.csv, segments.csv,"
  echo "metrics.log, per-segment logs, server logs: all under $OUT/"
} | tee -a "$RESULTS" | tee -a "$MAIN"

say "done"
note "send back the whole directory: $OUT"
# A halted or empty run exits non-zero: a wrapper looping over a rate
# ladder must not read "finished" as "measured something".
[ -z "$HALT_REASON" ] || exit 1
