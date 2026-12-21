#!/usr/bin/env python3
"""compare_stats.py graphstat.csv ref.json -- every shared field must agree to 1e-6."""
import csv
import json
import sys

row = list(csv.DictReader(open(sys.argv[1])))[-1]
ref = json.load(open(sys.argv[2]))
bad = 0
for k, v in ref.items():
    if k not in row:
        print(f"MISSING column {k}")
        bad += 1
        continue
    x, y = float(row[k]), float(v)
    if abs(x - y) > 1e-6 * max(1.0, abs(y)):
        print(f"MISMATCH {k}: C++={x} ref={y}")
        bad += 1
print("stats: %d fields compared, %d mismatches" % (len(ref), bad))
sys.exit(1 if bad else 0)
