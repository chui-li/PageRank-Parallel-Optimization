#!/usr/bin/env bash
# Vertex-ordering experiment: the same graph in three numberings, measured with the same tools.
#   orig   : original SNAP order (order-preserving compaction)
#   indeg  : descending in-degree (warps get vertices of similar degree -> U_thread ~ 1)
#   random : random permutation (control: destroys whatever locality the original order had)
# Graph names in the CSVs are "<graph>:<order>". Reordered graphs go to data/reordered/ so that the
# other scripts' default data/*.bin does not pick them up.
# usage: scripts/run_reorder.sh [graph names...]   (default: the six graphs in data/)
#   Outputs: results/graph_stats_reorder.csv, omp_reorder.csv, gpu_reorder.csv, correctness_reorder.csv
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_PLACES=${OMP_PLACES:-cores}
THREADS=${THREADS:-8}
THRESHOLDS=${THRESHOLDS:-16,32,64,128}
if [ $# -gt 0 ]; then names=("$@"); else names=(roadNet-CA web-Google soc-LiveJournal1 com-Orkut cit-Patents wiki-Talk); fi
mkdir -p data/reordered results/ref
COR=results/correctness_reorder.csv
[ -f "$COR" ] || echo "graph,version,l1,max_abs,top100_overlap" > "$COR"
TMP=results/ref/tmp_reorder.f64

sentinel() {  # the laptop GPU can silently drop into a slow state; roadNet-CA thread should be ~0.86 ms/iter
  [ -x build/pr_gpu ] || return 0
  echo "sentinel roadNet-CA thread: $(build/pr_gpu data/roadNet-CA.bin --version thread --warmup 10 --repeat 10 | grep -o '= [0-9.]* ms/iter')"
}

sentinel
for g in "${names[@]}"; do
  ref="results/ref/${g}_fp64_20.f64"
  [ -f "$ref" ] || build/pr_serial "data/$g.bin" --precision fp64 --iters 20 --repeat 1 --warmup 0 --dump "$ref" > /dev/null
  for order in orig indeg random; do
    name="$g:$order"
    if [ $order = orig ]; then bin="data/$g.bin"; perm=()
    else
      bin="data/reordered/$g.$order.bin"; p="data/reordered/$g.$order.u32"; perm=(--perm "$p")
      [ -f "$bin" ] && [ -f "$p" ] || build/graphreorder "data/$g.bin" "$bin" --by $order --perm "$p"
    fi
    echo "== $name =="
    build/graphstat "$bin" --name "$name" --csv results/graph_stats_reorder.csv | grep -E 'U_thread|U_warp'

    for cfg in "static 0" "dynamic 256"; do
      set -- $cfg
      build/pr_omp "$bin" --name "$name" --threads "$THREADS" --schedule $1 --chunk $2 --precision fp32 \
          --iters 20 --repeat 5 --warmup 1 --csv results/omp_reorder.csv | grep -E "^[0-9]+ " | sed "s/^/  $1: /"
    done

    if [ -x build/pr_gpu ]; then
      build/pr_gpu "$bin" --name "$name" --version thread --warmup 10 --repeat 10 --csv results/gpu_reorder.csv | grep "kernel (all"
      build/pr_gpu "$bin" --name "$name" --version warp   --warmup 10 --repeat 10 --csv results/gpu_reorder.csv | grep "kernel (all"
      build/pr_gpu "$bin" --name "$name" --version hybrid --thresholds "$THRESHOLDS" --warmup 10 --repeat 10 \
          --csv results/gpu_reorder.csv | grep -E "kernel \(all"
      for v in thread hybrid; do  # correctness on the renumbered graph, mapped back to the original ids
        build/pr_gpu "$bin" --version $v --thresholds 64 --repeat 1 --warmup 0 --dump "$TMP" > /dev/null
        out=$(build/rankcmp "$TMP" "$ref" "${perm[@]}")
        echo "$name,gpu_$v,$(sed -E 's/l1=([^ ]+) max_abs=([^ ]+) top100_overlap=([^ ]+)/\1,\2,\3/' <<< "$out")" >> "$COR"
        echo "  $v: $out"
      done
    fi
  done
done
sentinel
rm -f "$TMP"
echo "written: results/graph_stats_reorder.csv omp_reorder.csv gpu_reorder.csv $COR"
