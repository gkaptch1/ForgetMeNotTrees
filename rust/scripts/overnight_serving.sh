#!/usr/bin/env bash
#
# Unattended overnight serving run against the built 2^31 store: build,
# let the drive settle, gate it with fio, then run serving_bench.sh.
#
#   tmux new -s overnight
#   bash rust/scripts/overnight_serving.sh
#
# 1. Build the release binaries into the target dir serving_bench.sh uses
#    (so its own build step is a no-op), run the test suite unless
#    SKIP_TEST=1, and lay out the fio scratch file. All three write to the
#    drive, so all three happen BEFORE the settle sleep — a gate run right
#    after a write measures the drive digesting that write.
# 2. Sleep SETTLE_SECS (default 3600).
# 3. fio gate, up to MAX_GATES times, RETRY_SECS apart. A gate passes when
#    the 99.99th-percentile read completes within GATE_P9999_US and no
#    IOPS sample falls below GATE_MIN_IOPS (a sample that low means the
#    drive paused). The bench runs even if no gate passes; SUMMARY.txt
#    says whether one did.
# 4. serving_bench.sh (the five uniform cells, then the closed-loop worker
#    ladder: LOAD defaults to 1 here, LOAD=0 skips it), then one more fio
#    run so the bench's tail can be attributed to the drive or not.
# 5. Every fio output, this run's log and SUMMARY.txt are copied into the
#    bench's results directory.
#
# A test-suite failure is recorded and does not stop the run. Paths are
# relative to rust/.
#
# Overridable: STORE_DIR, EXISTING, N_LOG2, SETTLE_SECS, RETRY_SECS,
# MAX_GATES, GATE_P9999_US, GATE_MIN_IOPS, SKIP_TEST, LOAD, plus anything
# serving_bench.sh reads (TIERS, FILTER_CACHE_MB, LOAD_MIXES,
# LOAD_FILTER_CACHE_MB, RESULTS_ROOT, ...).

set -euo pipefail

cd "$(dirname "$0")/.."                 # the rust/ crate root

STORE_DIR=${STORE_DIR:-target/p7-5p7d-n31m30-vl}
EXISTING=${EXISTING:-2147483648}
N_LOG2=${N_LOG2:-31}
SETTLE_SECS=${SETTLE_SECS:-3600}
RETRY_SECS=${RETRY_SECS:-1800}
MAX_GATES=${MAX_GATES:-4}
GATE_P9999_US=${GATE_P9999_US:-10000}
GATE_MIN_IOPS=${GATE_MIN_IOPS:-10000}
SKIP_TEST=${SKIP_TEST:-0}

HOST_TAG=${HOST_TAG:-$(hostname -s 2>/dev/null || hostname)}
export HOST_TAG
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-target/$HOST_TAG}
M=${M:-30}
RUN_TAG=${RUN_TAG:-$(date -u +%Y%m%d-%H%M)-$HOST_TAG-n${N_LOG2}m${M}}
export RUN_TAG

STAGE=results/overnight/$RUN_TAG
# Must agree with serving_bench.sh, which reads the same variable.
RESULTS_ROOT=${RESULTS_ROOT:-results/serving}
export RESULTS_ROOT
OUT=$RESULTS_ROOT/$RUN_TAG
SCRATCH=overnight-scratch.io

[ -d "$STORE_DIR" ] || { echo "ABORT: $STORE_DIR does not exist" >&2; exit 1; }
[ -f "$STORE_DIR/.build-complete" ] || echo "WARNING: $STORE_DIR has no .build-complete marker"
[ -e "$OUT" ] && { echo "ABORT: $OUT already exists; set RUN_TAG" >&2; exit 1; }
command -v fio >/dev/null || { echo "ABORT: fio not found" >&2; exit 1; }

mkdir -p "$STAGE"
# Log everything to the terminal and to overnight.log: re-run this script
# with its output piped through tee (RUN_TAG is exported, so the child
# writes to the same STAGE).
if [ -z "${OVERNIGHT_TEED:-}" ]; then
  export OVERNIGHT_TEED=1
  set +e
  bash scripts/overnight_serving.sh 2>&1 | tee -a "$STAGE/overnight.log"
  exit "${PIPESTATUS[0]}"
fi
SUMMARY=$STAGE/SUMMARY.txt
: > "$SUMMARY"

say() { printf '\n=== %s  [%s]\n' "$1" "$(date -u +%H:%M:%S)"; }
record() { printf '%s\n' "$1" | tee -a "$SUMMARY"; }

record "overnight run $RUN_TAG on $HOST_TAG, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
record "store $STORE_DIR ($EXISTING labels); results will land in $OUT"

# ---------------------------------------------------------------------------
# 1. Everything that writes, before the settle sleep.
# ---------------------------------------------------------------------------
say "build"
cargo build --release --bins

if [ "$SKIP_TEST" = 1 ]; then
  record "test suite: skipped (SKIP_TEST=1)"
else
  say "test suite"
  if cargo test --release > "$STAGE/test.log" 2>&1; then
    record "test suite: PASS ($(grep -hE '^test result' "$STAGE/test.log" | awk -F'[ ;]' '{p+=$4} END {print p}') passed)"
  else
    record "test suite: FAILED, see test.log (the bench ran anyway)"
  fi
fi

say "lay out fio scratch file"
fio --name=layout --filename="$SCRATCH" --size=8G --rw=read --create_only=1 > /dev/null

# ---------------------------------------------------------------------------
# 2-3. Settle, then gate.
# ---------------------------------------------------------------------------
gate_run() {  # $1 = output file
  fio --name=r --filename="$SCRATCH" --size=8G --rw=randread --bs=4k \
      --iodepth=16 --ioengine=libaio --direct=1 --runtime=30 --time_based > "$1"
}

# Prints "<p99.99 completion in us> <min IOPS sample>", or "unparsed".
gate_eval() {
  awk '
    /clat percentiles \(/ { u = $0; sub(/.*\(/, "", u); sub(/\).*/, "", u); inpct = 1 }
    inpct && /99\.99th=\[/ {
      s = $0; sub(/.*99\.99th=\[ */, "", s); sub(/\].*/, "", s)
      mult = (u == "nsec") ? 0.001 : ((u == "msec") ? 1000 : 1)
      p = s * mult; have_p = 1; inpct = 0
    }
    /^ *iops *:/ { s = $0; sub(/.*min= */, "", s); sub(/,.*/, "", s); m = s + 0; have_m = 1 }
    END { if (have_p && have_m) printf "%d %d\n", p, m; else print "unparsed" }
  ' "$1"
}

say "settle: sleeping ${SETTLE_SECS}s"
sleep "$SETTLE_SECS"

passed=0
for i in $(seq 1 "$MAX_GATES"); do
  say "fio gate $i/$MAX_GATES"
  f=$STAGE/fio-gate-$i.txt
  if ! gate_run "$f"; then
    record "gate $i: fio failed, see $(basename "$f")"
  else
    read -r p9999 miniops <<< "$(gate_eval "$f")"
    if [ "$p9999" = unparsed ]; then
      record "gate $i: could not parse $(basename "$f")"
    elif [ "$p9999" -le "$GATE_P9999_US" ] && [ "$miniops" -ge "$GATE_MIN_IOPS" ]; then
      record "gate $i: PASS (p99.99 ${p9999} us, min IOPS sample ${miniops})"
      passed=1
      break
    else
      record "gate $i: FAIL (p99.99 ${p9999} us vs <= ${GATE_P9999_US}, min IOPS sample ${miniops} vs >= ${GATE_MIN_IOPS})"
    fi
  fi
  if [ "$i" -lt "$MAX_GATES" ]; then
    say "retry: sleeping ${RETRY_SECS}s"
    sleep "$RETRY_SECS"
  fi
done
[ "$passed" = 1 ] || record "NO GATE PASSED: running the bench anyway; treat its tail percentiles with suspicion"

# ---------------------------------------------------------------------------
# 4. The bench, then a post-bench gate for attribution.
# ---------------------------------------------------------------------------
say "serving_bench.sh"
if STORE_DIR=$STORE_DIR EXISTING=$EXISTING N_LOG2=$N_LOG2 SKIP_TEST=1 LOAD="${LOAD:-1}" \
     bash scripts/serving_bench.sh; then
  record "serving_bench: done"
else
  record "serving_bench: FAILED (exit $?), see $OUT/run.log"
fi

say "post-bench fio"
if gate_run "$STAGE/fio-post.txt"; then
  record "post-bench fio: $(gate_eval "$STAGE/fio-post.txt" | awk '{ if (NF == 2) printf "p99.99 %s us, min IOPS sample %s", $1, $2; else print $0 }')"
fi
rm -f "$SCRATCH"

# ---------------------------------------------------------------------------
# 5. Collect.
# ---------------------------------------------------------------------------
say "done"
if [ -d "$OUT" ]; then
  cp "$STAGE"/fio-*.txt "$STAGE/SUMMARY.txt" "$OUT"/
  [ -f "$STAGE/test.log" ] && cp "$STAGE/test.log" "$OUT/overnight-test.log"
  record "copied fio outputs and SUMMARY.txt into $OUT"
fi
cat "$SUMMARY"
# The log is still being written by tee; copy it last.
[ -d "$OUT" ] && cp "$STAGE/overnight.log" "$OUT/" || true
