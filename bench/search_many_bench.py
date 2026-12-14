"""Tim nhieu cau hoi: goi search() tung cau so voi search_many() mot lan cho ca lo.
Chay: python bench/search_many_bench.py   (ghi results/search_many.json)"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chain_bench import CONFIG, DIM, N
from synthetic import make

from syngraph import EdgeStore

K, QUERIES, REPEAT = 16, 512, 3


def median_seconds(action):
    times = []
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        action()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main():
    rng = np.random.default_rng(7)
    names = sorted({name for relation in CONFIG.relations for name in relation})
    pool = make(names, N, DIM, rng)
    store = EdgeStore.build(CONFIG, DIM, K,
                            ((str(i), {name: pool[name][i] for name in names}) for i in range(N)))
    field = names[0]
    picked = rng.choice(N, QUERIES, replace=False)
    queries = [pool[field][i] for i in picked]

    loop = [store.search(q, field, 5) for q in queries]
    batch = store.search_many(queries, field, 5, fast=True)
    same_keys = all([k for k, _ in a] == [k for k, _ in b] for a, b in zip(loop, batch))
    row = {"n": N, "dim": DIM, "queries": QUERIES, "field": field, "repeat": REPEAT,
           "loop_s": median_seconds(lambda: [store.search(q, field, 5) for q in queries]),
           "default_s": median_seconds(lambda: store.search_many(queries, field, 5)),
           "fast_s": median_seconds(lambda: store.search_many(queries, field, 5, fast=True)),
           "same_keys_fast": bool(same_keys)}
    row["fast_speedup_vs_loop"] = row["loop_s"] / row["fast_s"]
    print(json.dumps(row, indent=1))
    with open(os.path.join(ROOT, "results", "search_many.json"), "w", encoding="utf-8") as f:
        json.dump(row, f, indent=1)


if __name__ == "__main__":
    main()
