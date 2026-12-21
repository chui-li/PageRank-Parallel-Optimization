#!/usr/bin/env bash
# Correctness check on real graphs (proposal P4 / 3.6): FP32 OpenMP vs the serial FP64 reference
# with the SAME 20 iterations. Reports L1 error and top-100 overlap.
# usage: scripts/verify_omp.sh [graph names...]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/ref
if [ $# -gt 0 ]; then names=("$@"); else names=($(ls data/*.bin | xargs -n1 basename | sed 's/\.bin$//')); fi
printf "%-18s %-9s %-14s %-12s %s\n" graph schedule l1 maxabs top100
for name in "${names[@]}"; do
  ref="results/ref/${name}_fp64_20.f64"
  [ -f "$ref" ] || build/pr_serial "data/$name.bin" --precision fp64 --iters 20 --repeat 1 --warmup 0 --dump "$ref" > /dev/null
  for sched in static dynamic; do
    build/pr_omp "data/$name.bin" --threads 8 --schedule $sched --chunk 256 --precision fp32 --iters 20 --repeat 1 --warmup 0 --dump results/ref/tmp.f64 > /dev/null
    out=$(build/rankcmp results/ref/tmp.f64 "$ref")
    printf "%-18s %-9s %s\n" "$name" "$sched" "$out"
  done
done
