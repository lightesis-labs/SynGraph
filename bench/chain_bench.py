"""Bang canh tinh san so voi quet song. Chay: python bench/chain_bench.py"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from syngraph import ChainConfig, build_table, live_search, table_neighbors, traverse
from synthetic import make

N, DIM, SEEDS, QUERIES = 20_000, 1024, 3, 200
# Tham so cua ung dung dau tien tai thoi diem do; doi o day, khong doi trong loi.
CONFIG = ChainConfig(
    relations=(("consequences", "reasons"), ("consequences", "action"),
               ("reasons", "consequences"), ("action", "consequences")),
    threshold=0.7, hop_decay=0.8, max_hops=2, beam=3, per_node_limit=4, max_results=5)


def main():
    rng = np.random.default_rng(7)
    fields = make(("reasons", "action", "consequences"), N, DIM, rng)
    queries = [{int(s): 1.0 for s in rng.choice(N, SEEDS, replace=False)} for _ in range(QUERIES)]
    rows = []
    for k in (8, 16, 32):
        t0 = time.perf_counter()
        table = build_table(fields, CONFIG, k)
        build_s = time.perf_counter() - t0
        for share in (1.0, 0.5, 0.1):
            allowed = rng.random(N) < share

            def live(n, r):
                return live_search(fields, CONFIG.relations[r], n, allowed, CONFIG)

            stats = {}
            t0 = time.perf_counter()
            want = [traverse(q, live, CONFIG) for q in queries]
            live_ms = (time.perf_counter() - t0) * 1000 / QUERIES
            fast = table_neighbors(table, fields, allowed, CONFIG, stats)
            t0 = time.perf_counter()
            got = [traverse(q, fast, CONFIG) for q in queries]
            table_ms = (time.perf_counter() - t0) * 1000 / QUERIES
            same = sum(sorted(i for i, _ in a) == sorted(i for i, _ in b) for a, b in zip(want, got))
            rows.append({"k": k, "visible_share": share, "queries": QUERIES, "same_set": same,
                         "fallback_rate": stats["fallback"] / stats["total"],
                         "live_ms": live_ms, "table_ms": table_ms, "build_s": build_s})
            print(json.dumps(rows[-1]), flush=True)
    with open(os.path.join(ROOT, "results", "chain_edges.json"), "w", encoding="utf-8") as f:
        json.dump({"n": N, "dim": DIM, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
