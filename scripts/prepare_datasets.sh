#!/usr/bin/env bash
# Download the candidate SNAP graphs, convert them to binary CSC, and compute graph statistics.
# Run from the project root after `make`. Output: data/*.bin and results/graph_stats.csv
# NOTE: URLs are the standard SNAP locations; verify them on https://snap.stanford.edu/data if a download fails.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data results

# name | url | flag ("" = directed, "--undirected" = each listed edge is two directed edges)
GRAPHS=(
  "roadNet-CA|https://snap.stanford.edu/data/roadNet-CA.txt.gz|--undirected"
  "cit-Patents|https://snap.stanford.edu/data/cit-Patents.txt.gz|"
  "wiki-Talk|https://snap.stanford.edu/data/wiki-Talk.txt.gz|"
  "soc-LiveJournal1|https://snap.stanford.edu/data/soc-LiveJournal1.txt.gz|"
  "web-Google|https://snap.stanford.edu/data/web-Google.txt.gz|"
  "com-Orkut|https://snap.stanford.edu/data/bigdata/communities/com-orkut.ungraph.txt.gz|--undirected"
)
# Only process the names given on the command line, or all of them.
WANT=("$@")

for entry in "${GRAPHS[@]}"; do
  IFS='|' read -r name url flag <<< "$entry"
  if [ ${#WANT[@]} -gt 0 ] && [[ ! " ${WANT[*]} " =~ " $name " ]]; then continue; fi
  raw="data/$name.txt.gz"
  bin="data/$name.bin"
  [ -f "$raw" ] || { echo "downloading $name"; curl -L --fail -o "$raw" "$url"; }
  [ -f "$bin" ] || { echo "converting $name"; build/graphconv "$raw" "$bin" $flag; }
  build/graphstat "$bin" --name "$name" --csv results/graph_stats.csv
  echo
done
echo "statistics written to results/graph_stats.csv"
