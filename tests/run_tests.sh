#!/usr/bin/env bash
# End-to-end check of loader, graphstat and pr_serial against the independent Python reference.
set -euo pipefail
cd "$(dirname "$0")/.."
B=build
T=tests/tmp
rm -rf "$T"; mkdir -p "$T"
fail=0

python3 tests/make_test_graph.py "$T/g.txt" 1
gzip -c "$T/g.txt" > "$T/g.txt.gz"

check_l1() {  # name, threshold, "l1=... " line
  local l1; l1=$(echo "$3" | sed -E 's/.*l1=([^ ]+).*/\1/')
  if python3 -c "import sys; sys.exit(0 if float('$l1') < float('$2') else 1)"; then
    echo "  PASS $1 (l1=$l1 < $2)"
  else
    echo "  FAIL $1 (l1=$l1 >= $2)"; fail=1
  fi
}

for mode in directed undirected; do
  flag=""; [ "$mode" = undirected ] && flag="--undirected"
  echo "== $mode =="
  $B/graphconv "$T/g.txt" "$T/g_$mode.bin" $flag | sed 's/^/  /'
  # .gz input must yield the identical binary
  $B/graphconv "$T/g.txt.gz" "$T/gz_$mode.bin" $flag > /dev/null
  if cmp -s "$T/g_$mode.bin" "$T/gz_$mode.bin"; then echo "  PASS .gz input identical"; else echo "  FAIL .gz input differs"; fail=1; fi

  python3 tests/ref.py "$T/g.txt" $flag --iters 20 --ranks "$T/ref_$mode.f64" --stats "$T/ref_$mode.json"

  $B/graphstat "$T/g_$mode.bin" --name t --csv "$T/stats_$mode.csv" > /dev/null
  python3 tests/compare_stats.py "$T/stats_$mode.csv" "$T/ref_$mode.json" && echo "  PASS stats" || { echo "  FAIL stats"; fail=1; }

  $B/pr_serial "$T/g_$mode.bin" --precision fp64 --iters 20 --repeat 1 --warmup 0 --dump "$T/c64_$mode.f64" > /dev/null
  check_l1 "fp64 vs reference" 1e-12 "$($B/rankcmp "$T/c64_$mode.f64" "$T/ref_$mode.f64")"

  $B/pr_serial "$T/g_$mode.bin" --precision fp32 --iters 20 --repeat 1 --warmup 0 --dump "$T/c32_$mode.f64" > /dev/null
  check_l1 "fp32 vs reference" 1e-5 "$($B/rankcmp "$T/c32_$mode.f64" "$T/ref_$mode.f64")"
done

echo "== convergence mode =="
$B/pr_serial "$T/g_directed.bin" --precision fp64 --tol 1e-10 --max-iters 500 | grep converged

echo "== OpenMP vs reference (all thread counts and schedules, oversubscribed if needed) =="
for mode in directed undirected; do
  for prec in fp64 fp32; do
    thr=1e-12; [ "$prec" = fp32 ] && thr=1e-5
    for cfg in "static 0" "static 64" "dynamic 1" "dynamic 256" "guided 1"; do
      set -- $cfg
      for th in 1 2 4 8; do
        $B/pr_omp "$T/g_$mode.bin" --threads $th --schedule $1 --chunk $2 --precision $prec --iters 20 --repeat 1 --warmup 0 --dump "$T/o.f64" > "$T/o.log"
        grep -q "sum of ranks" "$T/o.log" || { echo "  FAIL pr_omp crashed ($mode $prec $1 $2 t=$th)"; fail=1; continue; }
        out=$($B/rankcmp "$T/o.f64" "$T/ref_$mode.f64")
        l1=$(echo "$out" | sed -E 's/.*l1=([^ ]+).*/\1/')
        if python3 -c "import sys; sys.exit(0 if float('$l1') < float('$thr') else 1)"; then :; else
          echo "  FAIL $mode $prec $1 chunk=$2 threads=$th (l1=$l1 >= $thr)"; fail=1
        fi
      done
    done
    echo "  checked $mode $prec: 5 schedules x 4 thread counts"
  done
done

echo "== OpenMP: thread-count invariance and convergence mode =="
$B/pr_omp "$T/g_directed.bin" --threads 1 --precision fp64 --iters 20 --repeat 1 --warmup 0 --dump "$T/t1.f64" > /dev/null
$B/pr_omp "$T/g_directed.bin" --threads 8 --schedule dynamic --chunk 4 --precision fp64 --iters 20 --repeat 1 --warmup 0 --dump "$T/t8.f64" > /dev/null
check_l1 "fp64 1 thread vs 8 threads" 1e-14 "$($B/rankcmp "$T/t1.f64" "$T/t8.f64")"
$B/pr_omp "$T/g_directed.bin" --threads 4 --precision fp64 --tol 1e-10 --max-iters 500 | grep converged
$B/pr_omp "$T/g_directed.bin" --threads 2 --iters 20 --repeat 2 --warmup 1 --name t --csv "$T/omp.csv" | tail -n 4
[ "$(wc -l < "$T/omp.csv")" -eq 3 ] && echo "  PASS csv rows (header + serial + 1 omp)" || { echo "  FAIL csv rows"; fail=1; }

echo "== graphreorder: renumbered graph gives the same ranks after mapping back =="
for by in indeg random; do
  $B/graphreorder "$T/g_directed.bin" "$T/r_$by.bin" --by $by --perm "$T/r_$by.u32" > /dev/null
  $B/pr_serial "$T/r_$by.bin" --precision fp64 --iters 20 --repeat 1 --warmup 0 --dump "$T/r_$by.f64" > /dev/null
  check_l1 "$by-reordered fp64 vs reference" 1e-12 "$($B/rankcmp "$T/r_$by.f64" "$T/ref_directed.f64" --perm "$T/r_$by.u32")"
done
# by-indeg numbering must realise the u_thread_sorted that graphstat predicts; n, m and degree stats are unchanged
$B/graphstat "$T/r_indeg.bin" --name t --csv "$T/stats_r_indeg.csv" > /dev/null
python3 - "$T/stats_directed.csv" "$T/stats_r_indeg.csv" <<'EOF' && echo "  PASS indeg order: u_thread == original u_thread_sorted, other stats equal" || { echo "  FAIL indeg order stats"; fail=1; }
import csv, sys
a, b = (next(csv.DictReader(open(p))) for p in sys.argv[1:3])
ok = abs(float(b["u_thread"]) - float(a["u_thread_sorted"])) < 1e-9
ok &= all(a[k] == b[k] for k in ("n", "m", "avg_in", "max_in", "p50", "p99", "u_warp", "max_out"))
sys.exit(0 if ok else 1)
EOF

echo "== GPU work mappings: host emulation (same index arithmetic as the CUDA kernels) =="
$B/kernel_emul "$T/g_directed.bin" | tail -n 9 || fail=1
$B/kernel_emul "$T/g_undirected.bin" | tail -n 1 || fail=1
echo "== GPU source: syntax/type check =="
bash tests/check_cu_syntax.sh || fail=1
if [ -x "$B/pr_gpu" ]; then
  echo "== GPU (real device) vs reference =="
  for v in thread warp hybrid; do
    $B/pr_gpu "$T/g_directed.bin" --version $v --thresholds 8 --iters 20 --repeat 1 --warmup 0 --dump "$T/gpu.f64" > "$T/gpu.log" || { echo "  FAIL pr_gpu $v crashed"; fail=1; continue; }
    check_l1 "gpu $v vs reference" 1e-5 "$($B/rankcmp "$T/gpu.f64" "$T/ref_directed.f64")"
    $B/pr_gpu "$T/r_indeg.bin" --version $v --thresholds 8 --iters 20 --repeat 1 --warmup 0 --dump "$T/gpu.f64" > "$T/gpu.log" || { echo "  FAIL pr_gpu $v crashed on reordered graph"; fail=1; continue; }
    check_l1 "gpu $v on indeg-reordered graph" 1e-5 "$($B/rankcmp "$T/gpu.f64" "$T/ref_directed.f64" --perm "$T/r_indeg.u32")"
  done
else
  echo "== GPU (real device): skipped, build/pr_gpu not built (no nvcc) =="
fi

[ $fail -eq 0 ] && echo "ALL TESTS PASSED" || { echo "SOME TESTS FAILED"; exit 1; }
