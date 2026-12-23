#!/usr/bin/env python3
"""Extract small samples of each SNAP graph so they can be drawn.

For every graph this writes three small CSV files into the output folder:
  <name>_indeg_hist.csv  in-degree -> number of vertices (whole graph)
  <name>_nodes.csv       sampled vertices with their in-degree in the whole graph
  <name>_edges.csv       edges among the sampled vertices (src -> dst)

The sample is a breadth-first "snowball" from a fixed random seed vertex,
following edges in both directions, until MAX_NODES vertices are reached.

Usage (on the lab server, from the project folder):
  python3 graph_samples.py OUT_DIR  name=path [name=path ...]
Add ":u" after a path for an undirected file that lists each edge once
(com-Orkut); RoadNet-CA already lists both directions.

Example:
  python3 graph_samples.py samples \
    RoadNet=data/roadNet-CA.txt Google=data/web-Google.txt \
    LiveJournal=data/soc-LiveJournal1.txt Orkut=data/com-orkut.ungraph.txt:u \
    Patents=data/cit-Patents.txt Wiki-Talk=data/wiki-Talk.txt
Gzipped files (.txt.gz) also work.
"""
import os
import sys
from collections import deque

import numpy as np
import pandas as pd

MAX_NODES = 150
SEED = 7


def load_edges(path, undirected):
    df = pd.read_csv(path, sep=r"\s+", comment="#", header=None,
                     usecols=[0, 1], dtype=np.int64, engine="c")
    src, dst = df[0].to_numpy(), df[1].to_numpy()
    if undirected:
        src, dst = np.concatenate([src, dst]), np.concatenate([dst, src])
    # drop self-loops and duplicate edges (1-D keys are much faster than unique(axis=0))
    keep = src != dst
    src, dst = src[keep], dst[keep]
    base = int(max(src.max(), dst.max())) + 1
    key = np.unique(src * base + dst)
    return key // base, key % base


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for arg in sys.argv[2:]:
        name, path = arg.split("=", 1)
        undirected = path.endswith(":u")
        path = path[:-2] if undirected else path
        print(f"[{name}] reading {path} ...", flush=True)
        src, dst = load_edges(path, undirected)
        ids, inv = np.unique(np.concatenate([src, dst]), return_inverse=True)
        n = len(ids)
        s, d = inv[:len(src)], inv[len(src):]
        indeg = np.bincount(d, minlength=n)
        print(f"[{name}] vertices {n:,}  edges {len(s):,}  max in-degree {indeg.max():,}", flush=True)

        h = pd.Series(indeg).value_counts().sort_index()
        h.rename_axis("indeg").reset_index(name="count").to_csv(
            os.path.join(out, f"{name}_indeg_hist.csv"), index=False)

        # undirected adjacency (CSR) for the snowball sample
        a = np.concatenate([s, d]); b = np.concatenate([d, s])
        order = np.argsort(a, kind="stable")
        a, b = a[order], b[order]
        ptr = np.searchsorted(a, np.arange(n + 1))

        start = int(rng.integers(n))
        while ptr[start + 1] == ptr[start]:
            start = int(rng.integers(n))
        seen = {start}
        q = deque([start])
        while q and len(seen) < MAX_NODES:
            v = q.popleft()
            nb = b[ptr[v]:ptr[v + 1]]
            nb = rng.permutation(nb)[:40]          # cap fan-out so one hub does not fill the sample
            for u in nb:
                u = int(u)
                if u not in seen:
                    seen.add(u); q.append(u)
                    if len(seen) >= MAX_NODES:
                        break
        nodes = np.array(sorted(seen))
        mask = np.isin(s, nodes) & np.isin(d, nodes)
        pd.DataFrame({"id": ids[nodes], "indeg": indeg[nodes]}).to_csv(
            os.path.join(out, f"{name}_nodes.csv"), index=False)
        pd.DataFrame({"src": ids[s[mask]], "dst": ids[d[mask]]}).to_csv(
            os.path.join(out, f"{name}_edges.csv"), index=False)
        print(f"[{name}] sample: {len(nodes)} vertices, {int(mask.sum())} edges", flush=True)


if __name__ == "__main__":
    main()
