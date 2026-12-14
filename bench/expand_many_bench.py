"""Duyet nhieu tap hat giong: goi expand() tung tap so voi expand_many() mot lan cho ca lo.
Hat giong lay tu ket qua search() nen cac tap chong len nhau nhu cau hoi that.
Chay: python bench/expand_many_bench.py   (ghi results/expand_many.json)"""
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

K, SETS, SEEDS, REPEAT = 16, 512, 5, 3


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
    field = CONFIG.relations[0][1]
    picked = rng.choice(N, SETS, replace=False)
    hits = store.search_many([pool[field][i] for i in picked], field, SEEDS, fast=True)
    seed_sets = [dict(found) for found in hits if found]

    loop = [store.expand(seeds) for seeds in seed_sets]
    batch = store.expand_many(seed_sets)
    distinct = len({key for seeds in seed_sets for key in seeds})
    row = {"n": N, "dim": DIM, "k": K, "seed_sets": len(seed_sets), "seeds_per_set": SEEDS,
           "distinct_seeds": distinct, "repeat": REPEAT,
           "loop_s": median_seconds(lambda: [store.expand(seeds) for seeds in seed_sets]),
           "batch_s": median_seconds(lambda: store.expand_many(seed_sets)),
           "identical": loop == batch}
    row["speedup"] = row["loop_s"] / row["batch_s"]
    print(json.dumps(row, indent=1))
    with open(os.path.join(ROOT, "results", "expand_many.json"), "w", encoding="utf-8") as f:
        json.dump(row, f, indent=1)


if __name__ == "__main__":
    main()
