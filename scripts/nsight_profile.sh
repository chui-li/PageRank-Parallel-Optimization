#!/usr/bin/env bash
# Nsight Compute counters for the two representative graphs (proposal 3.7 / G4).
# usage: scripts/nsight_profile.sh <low-skew-graph> <high-skew-graph> [T]
# Collects, for the pull kernels only, the three quantities the proposal wants to explain:
#   memory throughput  : dram__throughput.avg.pct_of_peak_sustained_elapsed
#   achieved occupancy : sm__warps_active.avg.pct_of_peak_sustained_active
#   warp exec. efficiency: smsp__thread_inst_executed_per_inst_executed.ratio  (active lanes per instruction, max 32)
# Metric names are for recent Nsight Compute versions; check `ncu --query-metrics` if one is rejected.
# If profiling is not permitted (ERR_NVGPUCTRLPERM) fall back to CUDA-Events results only (proposal risk 2).
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 2 ] || { echo "usage: $0 low-skew-graph high-skew-graph [T=32]"; exit 1; }
T=${3:-32}
mkdir -p results/ncu
METRICS=dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__thread_inst_executed_per_inst_executed.ratio,gpu__time_duration.sum
for g in "$1" "$2"; do
  for v in thread warp hybrid; do
    echo "== $g $v =="
    ncu --metrics "$METRICS" -k regex:k_pull --launch-skip 4 --launch-count 6 --csv \
        build/pr_gpu "data/$g.bin" --version $v --thresholds $T --iters 10 --repeat 1 --warmup 0 --name "$g" \
        > "results/ncu/${g}_${v}.csv" 2> "results/ncu/${g}_${v}.err" || echo "  ncu failed, see results/ncu/${g}_${v}.err"
  done
done
echo "raw CSVs in results/ncu/. Summarise per kernel with: python3 bench/ncu_summary.py"
