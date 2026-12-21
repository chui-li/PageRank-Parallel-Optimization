#!/usr/bin/env python3
"""Average the ncu CSVs written by scripts/nsight_profile.sh -> results/ncu_summary.csv"""
import glob
import io
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for path in sorted(glob.glob(os.path.join(ROOT, "results", "ncu", "*.csv"))):
    txt = open(path).read()
    i = txt.find('"ID"')
    if i < 0:
        continue
    d = pd.read_csv(io.StringIO(txt[i:]))
    d["Metric Value"] = pd.to_numeric(d["Metric Value"].astype(str).str.replace(",", ""), errors="coerce")
    graph, version = os.path.basename(path)[:-4].rsplit("_", 1)
    for (kern, met), grp in d.groupby(["Kernel Name", "Metric Name"]):
        rows.append((graph, version, kern.split("(")[0], met, grp["Metric Value"].mean(), grp["Metric Unit"].iloc[0]))
out = pd.DataFrame(rows, columns=["graph", "version", "kernel", "metric", "mean", "unit"])
out.to_csv(os.path.join(ROOT, "results", "ncu_summary.csv"), index=False)
print(out.to_string(index=False) if len(out) else "no ncu CSVs found")
