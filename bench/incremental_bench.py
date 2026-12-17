"""Them/sua mot ban ghi: quet het kho (chinh xac) so voi chi cham vai cum (Ivf.update_probes).

Chay: python bench/incremental_bench.py [--counts 20000 50000 100000] [--dim 128] [--cuda]
Du lieu gia lap (seed co dinh). Hai kho cung dung tu mot bang nap; 50 ban ghi them moi + 50 ban
ghi sua duoc ap vao ca hai, roi so danh sach canh cua kho gan dung voi kho chinh xac. Ghi
results/incremental.json. Moi thoi gian la trung vi tren moi thao tac.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

import numpy as np  # noqa: E402
from synthetic import make  # noqa: E402

from syngraph import ChainConfig, EdgeStore, GpuCompute, Ivf  # noqa: E402

FIELDS = "abc"
CONFIG = ChainConfig(relations=(("c", "a"), ("c", "b"), ("a", "c"), ("b", "c")),
                     threshold=0.7, hop_decay=0.8, max_hops=3, beam=3, per_node_limit=4,
                     max_results=5)
EDITS, K = 50, 16


def build(pool, count, dim, update_probes, cuda):
    store = EdgeStore(CONFIG, dim, K, compute=GpuCompute() if cuda else None)
    store.bulk_load([(f"k{i}", {name: pool[name][i] for name in FIELDS}) for i in range(count)],
                    approximate=Ivf())
    for name in FIELDS:
        store.build_index(name, Ivf(update_probes=update_probes))
    return store


def apply(store, pool, count):
    """(ms moi lan them, ms moi lan sua) -- trung vi."""
    added, edited = [], []
    for i in range(count, count + EDITS):
        start = time.perf_counter()
        store.upsert(f"k{i}", {name: pool[name][i] for name in FIELDS})
        added.append((time.perf_counter() - start) * 1000)
    for i in range(EDITS):
        start = time.perf_counter()
        store.upsert(f"k{i * 7}", {name: pool[name][count + EDITS + i] for name in FIELDS})
        edited.append((time.perf_counter() - start) * 1000)
    return round(float(np.median(added)), 2), round(float(np.median(edited)), 2)


def touched_keys(count):
    return [f"k{i}" for i in range(count, count + EDITS)] + [f"k{i * 7}" for i in range(EDITS)]


def recall(near, exact, keys):
    """Chi tinh phan ma viec them/sua cham toi (phan con lai giong het nhau tu luc nap):
    own = muc dung trong danh sach cua chinh cac ban ghi vua them/sua; takers = cac muc 'ban ghi
    vua them/sua' dung trong danh sach cua nguoi khac ma kho gan dung tim duoc."""
    touched = np.array(sorted({exact.rows[key] for key in keys}), np.int64)
    found = {"own": 0, "takers": 0}
    total = {"own": 0, "takers": 0}
    for r in range(len(CONFIG.relations)):
        for node in touched:
            want = exact.table.ids[r, node][exact.table.ids[r, node] >= 0]
            got = near.table.ids[r, node][near.table.ids[r, node] >= 0]
            found["own"] += len(np.intersect1d(want, got))
            total["own"] += len(want)
        holders = np.isin(exact.table.ids[r, :len(exact.keys)], touched)
        for node, slot in zip(*np.nonzero(holders)):
            want = exact.table.ids[r, node, slot]
            total["takers"] += 1
            found["takers"] += int(want in near.table.ids[r, node])
    return {name: round(found[name] / total[name], 4) for name in found}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", type=int, nargs="+", default=[20_000, 50_000, 100_000])
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--probes", type=int, nargs="+", default=[1, 2, 4, 8])
    args = parser.parse_args()
    results = []
    for count in args.counts:
        pool = make(FIELDS, count + 2 * EDITS, args.dim, np.random.default_rng(3))
        exact = build(pool, count, args.dim, None, args.cuda)
        add_ms, edit_ms = apply(exact, pool, count)
        row = {"records": count, "exact": {"add_ms": add_ms, "edit_ms": edit_ms}, "near": {}}
        print(count, "exact", row["exact"], flush=True)
        for probes in args.probes:
            near = build(pool, count, args.dim, probes, args.cuda)
            add_ms, edit_ms = apply(near, pool, count)
            row["near"][probes] = {"add_ms": add_ms, "edit_ms": edit_ms,
                                   **recall(near, exact, touched_keys(count))}
            print(count, "update_probes", probes, row["near"][probes], flush=True)
            near.compute.close()
        exact.compute.close()
        results.append(row)
    out = os.path.join(ROOT, "results", "incremental.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump({"dim": args.dim, "k": K, "cuda": args.cuda, "edits": EDITS,
                   "results": results}, handle, indent=1)


if __name__ == "__main__":
    main()
