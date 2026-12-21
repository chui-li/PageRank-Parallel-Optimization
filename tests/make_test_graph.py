#!/usr/bin/env python3
"""Generate a small messy edge list: sparse ids, duplicates, self loops, comments, hubs, sinks."""
import random
import sys

out = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
random.seed(seed)
N = 3000
ids = [7 * i + 100 for i in range(N)]   # sparse, ascending original ids
hubs = random.sample(range(N), 12)

lines = ["# synthetic test graph", "# FromNodeId\tToNodeId", "% another comment style"]
for _ in range(14000):
    u = random.randrange(N)
    # 40% of edges point at a hub -> skewed in-degree
    v = random.choice(hubs) if random.random() < 0.4 else random.randrange(N)
    lines.append(f"{ids[u]}\t{ids[v]}")
for _ in range(300):                      # duplicates
    lines.append(lines[random.randrange(3, len(lines))])
for _ in range(100):                      # self loops
    u = random.randrange(N)
    lines.append(f"{ids[u]}\t{ids[u]}")
# a vertex that only receives edges (dangling) and a vertex only sending
lines.append(f"{ids[0]}\t{99999}")
lines.append(f"{88888}\t{ids[1]}")
random.shuffle(lines[3:])
with open(out, "w") as f:
    f.write("\n".join(lines) + "\n")
