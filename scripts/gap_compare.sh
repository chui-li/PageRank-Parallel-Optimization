#!/usr/bin/env bash
# C4: compare against the GAP Benchmark Suite (external reference only; not part of our design).
# usage: scripts/gap_compare.sh <graph-name> [threads=8] [tol=1e-6]
#
# What is compared, and why it is done this way (see docs/GAP.md):
#   * GAP's pr.cc updates in place (Gauss-Seidel) and DROPS the rank of vertices without out-edges.
#     Our code is Jacobi-style and redistributes that mass. Scores after a fixed number of iterations
#     therefore differ by design. We compare
#       (1) SCORES at convergence, with our --dangling ignore switch, where both reach the same fixed point
#       (2) TIME per iteration at 20 fixed iterations (different update structure -> context, not a ranking)
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?graph name (data/<name>.bin)}; TH=${2:-8}; TOL=${3:-1e-6}
GAP=third_party/gapbs
mkdir -p third_party results/gap
if [ ! -d $GAP ]; then git clone --depth 1 https://github.com/sbeamer/gapbs.git $GAP; fi
if [ ! -x $GAP/pr_dump ]; then
  python3 - <<'PY'
import re
s = open("third_party/gapbs/src/pr.cc").read()
s = s.replace("#include <iostream>", "#include <cstdio>\n#include <cstdlib>\n#include <iostream>", 1)
hook = '''  Graph g = b.MakeGraph();
  if (const char* dump = getenv("GAP_PR_DUMP")) {   // added by gap_compare.sh: write scores, then exit
    auto sc = PageRankPullGS(g, cli.max_iters(), cli.tolerance(), false);
    FILE* f = fopen(dump, "wb");
    for (NodeID n = 0; n < g.num_nodes(); n++) { double x = sc[n]; fwrite(&x, sizeof x, 1, f); }
    fclose(f);
    return 0;
  }'''
assert "  Graph g = b.MakeGraph();" in s
s = s.replace("  Graph g = b.MakeGraph();", hook, 1)
open("third_party/gapbs/src/pr_dump.cc", "w").write(s)
PY
  (cd $GAP && g++ -std=c++11 -O3 -Wall -fopenmp src/pr_dump.cc -o pr_dump)
fi

el=results/gap/$name.el
build/graphexport data/$name.bin $el
export OMP_NUM_THREADS=$TH OMP_PROC_BIND=close OMP_PLACES=cores

# ---- (1) scores at convergence
GAP_PR_DUMP=results/gap/$name.gap.f64 $GAP/pr_dump -f $el -i 2000 -t $TOL > results/gap/$name.gap_scores.log 2>&1
gn=$($GAP/pr_dump -f $el -n 1 -i 1 2>&1 | sed -n 's/.*Graph has \([0-9]*\) nodes.*/\1/p' | head -1)
on=$(build/graphstat data/$name.bin | sed -n 's/^n, m *: \([0-9]*\),.*/\1/p')
if [ "$gn" != "$on" ]; then
  echo "ERROR: GAP sees $gn vertices but our graph has $on (a vertex whose only edge was a self-loop?)."
  echo "       Scores cannot be compared; time comparison below is still valid."; cmp_ok=0
else cmp_ok=1; fi
if [ $cmp_ok = 1 ]; then
  build/pr_serial data/$name.bin --precision fp64 --dangling ignore --tol 1e-12 --max-iters 5000 --dump results/gap/$name.ours.f64 > /dev/null
  echo "scores at convergence (ours: fp64, dangling ignored; GAP: fp32, tol=$TOL):"
  build/rankcmp results/gap/$name.gap.f64 results/gap/$name.ours.f64
fi

# ---- (2) time per iteration, 20 fixed iterations
gap_t=$($GAP/pr_dump -f $el -n 5 -i 20 -t 0 2>&1 | sed -n 's/.*Average Time: *\([0-9.eE+-]*\).*/\1/p' | tail -1)
gap_ms=$(python3 -c "print('%.3f' % (1000*float('$gap_t')/20))")
build/pr_omp data/$name.bin --name $name --threads $TH --schedule static --precision fp32 --iters 20 --repeat 5 --csv results/gap/omp_vs_gap.csv > results/gap/$name.omp_static.log
build/pr_omp data/$name.bin --name $name --threads $TH --schedule dynamic --chunk 256 --precision fp32 --iters 20 --repeat 5 --csv results/gap/omp_vs_gap.csv > results/gap/$name.omp_dynamic.log
st=$(awk -F'[ ]+' '/^[0-9]+ /{print $2}' results/gap/$name.omp_static.log | tail -1)
dy=$(awk -F'[ ]+' '/^[0-9]+ /{print $2}' results/gap/$name.omp_dynamic.log | tail -1)
echo "time per iteration at $TH threads (ms): GAP=$gap_ms  ours-static=$st  ours-dynamic=$dy"
printf "%s,%s,%s,%s,%s\n" "$name" "$TH" "$gap_ms" "$st" "$dy" >> results/gap/time_vs_gap.csv
