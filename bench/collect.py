#!/usr/bin/env python3
"""Merge the CSVs of run_all.py into results/summary.csv (one row per graph/version/config).

Adds: per-iteration time on a common column (`iter_ms`), speedup over the serial FP32 baseline,
and the graph statistics (D_skew, P99, max in-degree, U_thread, U_warp, ...).
If a configuration was run several times, the LAST row wins.
"""
import os
import sys

import pandas as pd

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def read(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def main():
    stats = read("graph_stats.csv")
    serial, omp, gpu = read("cpu_serial.csv"), read("cpu_omp.csv"), read("gpu.csv")
    if stats is None:
        raise SystemExit("results/graph_stats.csv missing: run bench/run_all.py first")
    stats = stats.rename(columns={"name": "graph"}).drop_duplicates("graph", keep="last")

    rows = []
    if serial is not None:
        s = serial.drop_duplicates(["graph"], keep="last")
        rows.append(pd.DataFrame({"graph": s.graph, "version": "serial", "param": "", "threads": 1,
                                  "iter_ms": s.iter_ms, "pull_iter_ms": s.pull_iter_ms, "teps": s.teps,
                                  "imbalance": 1.0}))
    if omp is not None:
        o = omp[omp.version == "omp"].drop_duplicates(["graph", "schedule", "threads"], keep="last")
        rows.append(pd.DataFrame({"graph": o.graph, "version": "omp_" + o.schedule, "param": o.chunk.astype(str),
                                  "threads": o.threads, "iter_ms": o.iter_ms, "pull_iter_ms": o.pull_iter_ms,
                                  "teps": o.teps, "imbalance": o.imbalance}))
    if gpu is not None:
        g = gpu.drop_duplicates(["graph", "version", "threshold", "block"], keep="last")
        rows.append(pd.DataFrame({"graph": g.graph, "version": "gpu_" + g.version,
                                  "param": g.threshold.astype(str), "threads": 0, "iter_ms": g.kernel_iter_ms,
                                  "pull_iter_ms": g.pull_iter_ms, "teps": g.teps,
                                  "prep_ms": g.prep_ms, "h2d_ms": g.h2d_ms, "d2h_ms": g.d2h_ms,
                                  "kernel_ms": g.kernel_ms, "e2e_with_prep_ms": g.e2e_with_prep_ms,
                                  "e2e_no_prep_ms": g.e2e_no_prep_ms}))
    if not rows:
        raise SystemExit("no result CSVs found in results/")
    df = pd.concat(rows, ignore_index=True)
    if serial is not None:
        base = serial.drop_duplicates("graph", keep="last").set_index("graph").iter_ms
        df["speedup_vs_serial"] = df.graph.map(base) / df.iter_ms
    keep = ["graph", "n", "m", "avg_in", "max_in", "p50", "p95", "p99", "dskew", "u_thread", "u_warp", "u_thread_sorted"]
    df = df.merge(stats[keep], on="graph", how="left")
    cor = read("correctness.csv")
    out = os.path.join(RES, "summary.csv")
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} rows, {df.graph.nunique()} graphs")
    if cor is not None:
        bad = cor[(cor.l1 > 1e-4) | (cor.top100_overlap < 0.99)]
        print("correctness: %d checks, %d outside L1<1e-4 / overlap>=0.99" % (len(cor), len(bad)))
        if len(bad):
            print(bad.to_string(index=False), file=sys.stderr)


if __name__ == "__main__":
    main()
