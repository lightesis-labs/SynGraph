"""Chi phi them/sua/xoa/luu so voi dung lai ca bang. Chay: python bench/update_bench.py"""
import json
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from syngraph import EdgeStore, build_table
from chain_bench import CONFIG, DIM, N
from synthetic import make

K, OPERATIONS = 16, 100


def median_ms(action, items):
    times = []
    for item in items:
        t0 = time.perf_counter()
        action(item)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def main():
    rng = np.random.default_rng(7)
    names = sorted({name for relation in CONFIG.relations for name in relation})
    pool = make(names, N + 2 * OPERATIONS, DIM, rng)

    def vectors(i):
        return {name: pool[name][i] for name in names}

    t0 = time.perf_counter()
    store = EdgeStore.build(CONFIG, DIM, K, ((str(i), vectors(i)) for i in range(N)))
    build_s = time.perf_counter() - t0

    existing = rng.choice(N, 2 * OPERATIONS, replace=False)
    row = {"n": N, "dim": DIM, "k": K, "operations": OPERATIONS,
           "build_s": build_s,
           "insert_ms": median_ms(lambda i: store.upsert(str(i), vectors(i)),
                                  range(N, N + OPERATIONS)),
           "update_ms": median_ms(lambda j: store.upsert(str(existing[j]),
                                                         vectors(N + OPERATIONS + j)),
                                  range(OPERATIONS)),
           "delete_ms": median_ms(lambda i: store.delete(str(i)), existing[OPERATIONS:])}
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "edges.npz")
        row["save_ms"] = median_ms(lambda _: store.save(path), range(3))
        row["load_ms"] = median_ms(lambda _: EdgeStore.load(path, CONFIG), range(3))
        row["file_mb"] = os.path.getsize(path) / 2**20

    used = store._used()
    want = build_table({name: matrix[:len(used)][used] for name, matrix in store.fields.items()},
                       CONFIG, K)
    live = np.flatnonzero(used)
    expected = np.where(want.ids >= 0, live[want.ids], -1)
    same = (np.sort(store.table.ids[:, live]) == np.sort(expected)).all(axis=2)
    row["lists_equal_to_rebuild"], row["lists"] = int(same.sum()), int(same.size)
    print(json.dumps(row, indent=1))
    with open(os.path.join(ROOT, "results", "updates.json"), "w", encoding="utf-8") as f:
        json.dump(row, f, indent=1)


if __name__ == "__main__":
    main()
