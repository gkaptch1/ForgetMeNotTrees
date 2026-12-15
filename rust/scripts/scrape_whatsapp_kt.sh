#!/usr/bin/env bash
#
# Pull recent per-epoch key counts from WhatsApp's public KT audit buckets
# with AKD's own auditor example (the tool that produced rust/data/*.csv),
# patched by akd_whatsapp_kt_auditor.patch beside this script. The patch adds
# a decode-only scan subcommand (`-s`, per-epoch counts to CSV), the v2 bucket
# (`--v2`), a value histogram (`-v`, which is how v2's stale marker was
# identified), and counts stale markers with v1's constant H(EMPTY_VALUE),
# which v2 also writes. Against a
# checkout of https://github.com/facebook/akd at the patch's base commit:
#
#   git -C "$AKD_DIR" checkout 993d006
#   git -C "$AKD_DIR" apply "$PWD/rust/scripts/akd_whatsapp_kt_auditor.patch"
#   (cd "$AKD_DIR" && cargo build --release -p examples)
#   AKD_DIR="$AKD_DIR" OUT=rust/data/whatsapp_kt_$(date -u +%Y%m%d) \
#     bash rust/scripts/scrape_whatsapp_kt.sh
#
# The HTTP client panics ("Attempted to create a NULL object") where the
# macOS system-proxy lookup is unavailable, e.g. inside a sandboxed shell;
# run it from an ordinary terminal.
#
# For each bucket (v1, the original protocol; v2, the new one) it:
#   1. finds the latest published epoch by binary search over single-epoch
#      scans (a missing epoch costs one listing request; an existing one
#      downloads that epoch's proof, 15-40 MB);
#   2. scans the last WINDOW consecutive epochs  -> <bucket>_recent.csv;
#   3. scans SAMPLES pairs of consecutive epochs spaced SPACING apart going
#      back from the latest (one day at 30 s epochs by default), so a rate
#      can be computed from each pair's timestamps -> <bucket>_samples.csv.
#
# Every CSV has AKD's columns: epoch,timestamp,new_keys,updated_keys,
# proof_size_kb. Downloads are held in memory, not written to disk; the
# default run downloads roughly (WINDOW + 2*SAMPLES) proofs per bucket.
#
# Overridable: AKD_DIR or AKD_BIN, OUT, WINDOW, SAMPLES, SPACING, BUCKETS.

set -euo pipefail

if [ -z "${AKD_BIN:-}" ]; then
  [ -n "${AKD_DIR:-}" ] || { echo "set AKD_DIR to a patched AKD checkout (or AKD_BIN to its akd-examples binary)" >&2; exit 1; }
  AKD_BIN=$AKD_DIR/target/release/akd-examples
fi
OUT=${OUT:-wa_kt_$(date -u +%Y%m%d-%H%M)}
WINDOW=${WINDOW:-120}
SAMPLES=${SAMPLES:-24}
SPACING=${SPACING:-120}
BUCKETS=${BUCKETS:-v1 v2}

[ -x "$AKD_BIN" ] || { echo "no AKD binary at $AKD_BIN; build it with: (cd \"\$AKD_DIR\" && cargo build --release -p examples)" >&2; exit 1; }
mkdir -p "$OUT"
HEADER="epoch,timestamp,new_keys,updated_keys,proof_size_kb"

scan() {  # bucket-flag start end csv
  local flag=$1
  # shellcheck disable=SC2086
  "$AKD_BIN" whatsapp-kt-auditor $flag -s --start "$2" --end "$3" --output "$4" > "$4.log" 2>&1
}

exists() {  # bucket-flag epoch -> 0 if published
  scan "$1" "$2" "$2" "$OUT/probe.csv" || { echo "scan of epoch $2 failed:" >&2; tail -3 "$OUT/probe.csv.log" >&2; exit 1; }
  grep -q "Epoch $2: new=" "$OUT/probe.csv.log"
}

for bucket in $BUCKETS; do
  case $bucket in
    v1) flag=""; anchor=2026880 ;;   # last epoch seen in v1, 2026-03-13
    v2) flag="--v2"; anchor=722606 ;; # an epoch seen in v2, 2026-03-14
    *) echo "unknown bucket $bucket" >&2; exit 1 ;;
  esac

  echo "=== $bucket: finding the latest epoch"
  exists "$flag" "$anchor" || { echo "$bucket: anchor epoch $anchor is not published; set a new anchor" >&2; exit 1; }
  lo=$anchor; hi=$((anchor * 4))
  while [ $((hi - lo)) -gt 1 ]; do
    mid=$(((lo + hi) / 2))
    if exists "$flag" "$mid"; then lo=$mid; else hi=$mid; fi
  done
  latest=$lo
  exists "$flag" "$latest"   # re-probe: the log must describe $latest itself
  echo "$bucket latest epoch: $latest ($(grep "Epoch $latest:" "$OUT/probe.csv.log" | sed 's/.*\[//; s/\]//'))"

  echo "=== $bucket: last $WINDOW epochs"
  scan "$flag" $((latest - WINDOW + 1)) "$latest" "$OUT/${bucket}_recent.csv"

  echo "=== $bucket: $SAMPLES epoch pairs, $SPACING epochs apart"
  echo "$HEADER" > "$OUT/${bucket}_samples.csv"
  for i in $(seq 1 "$SAMPLES"); do
    e=$((latest - i * SPACING))
    scan "$flag" $((e - 1)) "$e" "$OUT/pair.csv"
    tail -n +2 "$OUT/pair.csv" >> "$OUT/${bucket}_samples.csv"
  done
  rm -f "$OUT/pair.csv" "$OUT/pair.csv.log"
  echo "$bucket: $(($(wc -l < "$OUT/${bucket}_recent.csv") - 1)) recent rows, $(($(wc -l < "$OUT/${bucket}_samples.csv") - 1)) sample rows"
done
rm -f "$OUT/probe.csv" "$OUT/probe.csv.log"
echo "done: $OUT"
