#!/usr/bin/env python3
"""Independent pure-Python reference (no numpy): canonicalise graph, PageRank, degree stats.

usage: ref.py graph.txt [--undirected] --iters 20 --ranks out.f64 --stats out.json
"""
import argparse
import array
import json
import math

ap = argparse.ArgumentParser()
ap.add_argument("graph")
ap.add_argument("--undirected", action="store_true")
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--ranks")
ap.add_argument("--stats")
a = ap.parse_args()

edges = []
for line in open(a.graph):
    s = line.strip()
    if not s or s[0] in "#%":
        continue
    u, v = s.split()[:2]
    edges.append((int(u), int(v)))

ids = sorted({x for e in edges for x in e})
idx = {x: i for i, x in enumerate(ids)}
n = len(ids)
es = set()
for u, v in edges:
    if u == v:
        continue
    es.add((idx[u], idx[v]))
    if a.undirected:
        es.add((idx[v], idx[u]))
m = len(es)
indeg = [0] * n
outdeg = [0] * n
inl = [[] for _ in range(n)]
for u, v in es:
    indeg[v] += 1
    outdeg[u] += 1
    inl[v].append(u)

d = 0.85
r = [1.0 / n] * n
for _ in range(a.iters):
    contrib = [r[u] / outdeg[u] if outdeg[u] else 0.0 for u in range(n)]
    dang = math.fsum(r[u] for u in range(n) if outdeg[u] == 0)
    base = (1 - d) / n + d * dang / n
    r = [base + d * math.fsum(contrib[u] for u in inl[v]) for v in range(n)]
if a.ranks:
    array.array("d", r).tofile(open(a.ranks, "wb"))


def pct(sorted_deg, p):
    rank = max(1, min(len(sorted_deg), math.ceil(p / 100 * len(sorted_deg))))
    return sorted_deg[rank - 1]


def u_thread(deg, ws=32):
    num = sum(deg)
    den = 0
    for b in range(0, len(deg), ws):
        den += ws * max(deg[b:b + ws])
    return num / den if den else 0.0


def u_warp(deg, ws=32):
    num = sum(deg)
    den = sum(ws * -(-x // ws) for x in deg)
    return num / den if den else 0.0


sd = sorted(indeg)
st = {
    "n": n, "m": m, "avg_in": m / n, "max_in": sd[-1],
    "p50": pct(sd, 50), "p95": pct(sd, 95), "p99": pct(sd, 99),
    "u_thread": u_thread(indeg), "u_warp": u_warp(indeg),
    "u_thread_sorted": u_thread(sorted(indeg, reverse=True)),
    "max_out": max(outdeg),
    "zero_in_frac": sum(1 for x in indeg if x == 0) / n,
    "dangling_frac": sum(1 for x in outdeg if x == 0) / n,
}
st["dskew"] = st["p99"] / max(st["p50"], 1)
for T in (8, 16, 32, 64, 128):
    hv = sum(1 for x in indeg if x >= T)
    he = sum(x for x in indeg if x >= T)
    st[f"T{T}_high_vertex_frac"] = hv / n
    st[f"T{T}_high_edge_frac"] = he / m if m else 0
if a.stats:
    json.dump(st, open(a.stats, "w"))
