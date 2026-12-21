#!/usr/bin/env bash
# CPU scalability sweep (proposal C3): 1/2/4/8 threads x static/dynamic on every data/*.bin.
# usage: scripts/run_scalability.sh [graph names...]   (default: all data/*.bin)
# Output: results/omp_scalability.csv (append) and results/logs/*.log
# Run on an otherwise idle machine. Threads are pinned so numbers are stable.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_PLACES=${OMP_PLACES:-cores}
THREADS=${THREADS:-1,2,4,8}
REPEAT=${REPEAT:-5}
ITERS=${ITERS:-20}
if command -v lscpu >/dev/null; then lscpu | grep -E 'Model name|^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket' | tee results/logs/machine.txt; fi

if [ $# -gt 0 ]; then names=("$@"); else names=($(ls data/*.bin | xargs -n1 basename | sed 's/\.bin$//')); fi
for name in "${names[@]}"; do
  for cfg in "static 0" "dynamic 256"; do
    set -- $cfg
    echo "== $name  schedule=$1 chunk=$2 =="
    build/pr_omp "data/$name.bin" --name "$name" --threads "$THREADS" --schedule "$1" --chunk "$2" \
        --precision fp32 --iters "$ITERS" --repeat "$REPEAT" --warmup 1 --csv results/omp_scalability.csv \
        | tee "results/logs/${name}_omp_$1.log"
  done
done
echo "written: results/omp_scalability.csv"
