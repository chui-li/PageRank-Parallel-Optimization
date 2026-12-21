#!/usr/bin/env python3
"""Figures and the selection table from results/summary.csv  (-> results/figures/, selection_table.md).

 fig_cpu_scalability.png : speedup vs threads, static vs dynamic, with ideal line      (Q1, H1)
 fig_cpu_imbalance.png   : pull-loop load imbalance vs threads                         (Q1)
 fig_gpu_time_vs_skew.png: GPU kernel time per iteration of thread / warp / hybrid,
                           graphs ordered by D_skew                                    (Q2, Q4, H2)
 fig_threshold.png       : hybrid time relative to the best fixed mapping vs T          (Q3, H3)
 fig_gpu_e2e.png         : prep / H2D / kernel / D2H breakdown (hybrid at default T)    (3.6)
 selection_table.md      : which mapping wins on which graph, and the hybrid-vs-best ratio
Missing data (e.g. no GPU runs yet) simply skips the corresponding figure.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=200)
    plt.close(fig)
    print("wrote", os.path.join("results/figures", name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--default-T", type=int, default=32, help="threshold shown in the non-sweep figures")
    ap.add_argument("--summary", default=os.path.join(RES, "summary.csv"))
    a = ap.parse_args()
    df = pd.read_csv(a.summary, dtype={"param": str}).fillna({"param": ""})
    graphs = df.drop_duplicates("graph").sort_values("dskew")[["graph", "dskew"]]
    order = list(graphs.graph)

    # ---- CPU scalability / imbalance
    omp = df[df.version.str.startswith("omp_")]
    if len(omp):
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        for gname in order:
            for sched, ls in (("omp_static", "-"), ("omp_dynamic", "--")):
                d = omp[(omp.graph == gname) & (omp.version == sched)].sort_values("threads")
                if len(d):
                    ax.plot(d.threads, d.speedup_vs_serial, ls, marker="o", label=f"{gname} {sched[4:]}")
        t = sorted(omp.threads.unique())
        ax.plot(t, t, ":", color="gray", label="ideal")
        ax.set_xlabel("threads"); ax.set_ylabel("speedup over serial (FP32, whole iteration)")
        ax.set_xticks(t); ax.legend(fontsize=6); ax.grid(alpha=.3)
        save(fig, "fig_cpu_scalability.png")

        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        for gname in order:
            for sched, ls in (("omp_static", "-"), ("omp_dynamic", "--")):
                d = omp[(omp.graph == gname) & (omp.version == sched)].sort_values("threads")
                if len(d):
                    ax.plot(d.threads, d.imbalance, ls, marker="o", label=f"{gname} {sched[4:]}")
        ax.axhline(1.0, color="gray", ls=":")
        ax.set_xlabel("threads"); ax.set_ylabel("pull-loop imbalance (max / mean thread time)")
        ax.legend(fontsize=6); ax.grid(alpha=.3)
        save(fig, "fig_cpu_imbalance.png")

    # ---- GPU figures
    gpu = df[df.version.str.startswith("gpu_")]
    table = []
    if len(gpu):
        def t_of(gname, ver, T=None):
            d = gpu[(gpu.graph == gname) & (gpu.version == ver)]
            if T is not None:
                d = d[d.param.astype(str) == str(T)]
            return d.iter_ms.min() if len(d) else float("nan")

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        w = 0.27
        for i, (ver, lab) in enumerate((("gpu_thread", "thread"), ("gpu_warp", "warp"), ("gpu_hybrid", f"hybrid T={a.default_T}"))):
            ys = [t_of(g, ver, a.default_T if ver == "gpu_hybrid" else None) for g in order]
            ax.bar([x + (i - 1) * w for x in range(len(order))], ys, w, label=lab)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f"{g}\nD_skew={s:.1f}" for g, s in zip(graphs.graph, graphs.dskew)], fontsize=7)
        ax.set_ylabel("GPU time per iteration (ms)"); ax.set_yscale("log"); ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")
        save(fig, "fig_gpu_time_vs_skew.png")

        hyb = gpu[gpu.version == "gpu_hybrid"]
        if len(hyb):
            fig, ax = plt.subplots(figsize=(5.2, 3.6))
            for gname in order:
                best_fixed = min(t_of(gname, "gpu_thread"), t_of(gname, "gpu_warp"))
                d = hyb[hyb.graph == gname].copy()
                d["T"] = d.param.astype(int)
                d = d.sort_values("T")
                if len(d):
                    ax.plot(d["T"], d.iter_ms / best_fixed, marker="o", label=gname)
            ax.axhline(1.0, color="gray", ls=":")
            ax.set_xscale("log", base=2); ax.set_xlabel("threshold T (in-degree >= T uses a warp)")
            ax.set_ylabel("hybrid time / best fixed mapping"); ax.legend(fontsize=7); ax.grid(alpha=.3)
            save(fig, "fig_threshold.png")

            fig, ax = plt.subplots(figsize=(6.0, 3.6))
            parts = [("prep_ms", "CPU grouping"), ("h2d_ms", "H2D"), ("kernel_ms", "kernel (20 it)"), ("d2h_ms", "D2H")]
            bottom = [0.0] * len(order)
            for col, lab in parts:
                ys = []
                for g in order:
                    d = hyb[(hyb.graph == g) & (hyb.param.astype(str) == str(a.default_T))]
                    ys.append(float(d[col].iloc[-1]) if len(d) else 0.0)
                ax.bar(range(len(order)), ys, bottom=bottom, label=lab)
                bottom = [b + y for b, y in zip(bottom, ys)]
            ax.set_xticks(range(len(order))); ax.set_xticklabels(order, fontsize=7)
            ax.set_ylabel(f"end-to-end time, hybrid T={a.default_T} (ms)"); ax.legend(fontsize=7)
            save(fig, "fig_gpu_e2e.png")

        for g, s in zip(graphs.graph, graphs.dskew):
            tt, tw = t_of(g, "gpu_thread"), t_of(g, "gpu_warp")
            hh = hyb[hyb.graph == g] if len(hyb) else hyb
            th = hh.iter_ms.min() if len(hh) else float("nan")
            bestT = hh.loc[hh.iter_ms.idxmin(), "param"] if len(hh) else ""
            best_fixed = min(tt, tw)
            table.append((g, s, tt, tw, th, bestT, "thread" if tt <= tw else "warp", th / best_fixed))
        lines = ["| graph | D_skew | thread ms/it | warp ms/it | hybrid best ms/it | best T | better fixed | hybrid / best fixed |",
                 "|---|---|---|---|---|---|---|---|"]
        for r in table:
            lines.append("| %s | %.1f | %.3f | %.3f | %.3f | %s | %s | %.2f |" % r)
        with open(os.path.join(RES, "selection_table.md"), "w") as f:
            f.write("\n".join(lines) + "\n")
        print("wrote results/selection_table.md")


if __name__ == "__main__":
    main()
