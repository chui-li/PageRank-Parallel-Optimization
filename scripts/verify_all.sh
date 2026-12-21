#!/usr/bin/env bash
# Correctness only (proposal P4): every version vs the serial FP64 reference with the SAME iterations.
# Writes results/correctness.csv (same format as bench/run_all.py) without touching any timing CSV.
# usage: scripts/verify_all.sh [graph names...]   (default: all data/*.bin)
#   ITERS=20 THRESHOLDS="8 32 128" THREADS=8
set -euo pipefail
cd "$(dirname "$0")/.."
ITERS=${ITERS:-20}
THREADS=${THREADS:-8}
THRESHOLDS=${THRESHOLDS:-8 32 128}
OUT=results/correctness.csv
TMP=results/ref/tmp_verify.f64
mkdir -p results/ref
if [ $# -gt 0 ]; then names=("$@"); else names=($(ls data/*.bin | xargs -n1 basename | sed 's/\.bin$//')); fi
echo "graph,version,l1,max_abs,top100_overlap" > "$OUT"

record() {  # record <graph> <version>: compare $TMP with the reference and append one CSV row
  local out
  out=$(build/rankcmp "$TMP" "$ref")
  l1=$(sed -n 's/.*l1=\([^ ]*\).*/\1/p' <<< "$out")
  ma=$(sed -n 's/.*max_abs=\([^ ]*\).*/\1/p' <<< "$out")
  ov=$(sed -n 's/.*top100_overlap=\([^ ]*\).*/\1/p' <<< "$out")
  echo "$1,$2,$l1,$ma,$ov" >> "$OUT"
  printf "%-18s %-16s %s\n" "$1" "$2" "$out"
}

for name in "${names[@]}"; do
  bin="data/$name.bin"
  ref="results/ref/${name}_fp64_${ITERS}.f64"
  [ -f "$ref" ] || build/pr_serial "$bin" --precision fp64 --iters "$ITERS" --repeat 1 --warmup 0 --dump "$ref" > /dev/null

  build/pr_serial "$bin" --precision fp32 --iters "$ITERS" --repeat 1 --warmup 0 --dump "$TMP" > /dev/null
  record "$name" serial_fp32
  for sched in static dynamic; do
    chunk=0; [ "$sched" = dynamic ] && chunk=256
    build/pr_omp "$bin" --threads "$THREADS" --schedule $sched --chunk $chunk --precision fp32 \
        --iters "$ITERS" --repeat 1 --warmup 0 --dump "$TMP" > /dev/null
    record "$name" "omp_${sched}_${THREADS}t"
  done

  if [ -x build/pr_gpu ]; then
    for v in thread warp; do
      build/pr_gpu "$bin" --version $v --iters "$ITERS" --repeat 1 --warmup 0 --dump "$TMP" > /dev/null
      record "$name" "gpu_$v"
    done
    for T in $THRESHOLDS; do
      build/pr_gpu "$bin" --version hybrid --thresholds "$T" --iters "$ITERS" --repeat 1 --warmup 0 --dump "$TMP" > /dev/null
      record "$name" "gpu_hybrid_T$T"
    done
  fi
done
rm -f "$TMP"
echo "written: $OUT"
