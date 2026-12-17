"""Thu tu dong co anh huong toc do thuat toan do thi khong? So ba cach danh so nut cua CUNG MOT
do thi: (1) theo cum (nut cung khu o canh nhau), (2) xao tron ngau nhien, (3) xao tron roi danh
lai theo thu tu BFS vo huong tu nut 0 (nut cung tang o canh nhau). Do PageRank 20 vong (tol=0) tren
CPU (NumPy) va tren card (kernel). Ket qua dung khong phu thuoc cach danh so (kiem bang diem cua nut 0 -> doi nhan).

Chay: SYNBIT_PATH=... python bench/graph_order_bench.py [so_nut] [--k 16] [--out results/graph_order.json]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chain_bench import CONFIG
from graph_bench import timed

from syngraph import CpuCompute, EdgeStore, GpuCompute


def blocked_table(n, k, seed):
    rng = np.random.default_rng(seed)
    ids = np.arange(n)[:, None] // 64 * 64 + rng.integers(0, 64, (n, k))
    far = rng.random((n, k)) < 0.25
    ids = np.where(far, rng.integers(0, n, (n, k)), np.minimum(ids, n - 1))
    clash = ids == np.arange(n)[:, None]
    ids[clash] = (ids[clash] + 1) % n
    return ids, rng.uniform(0.7, 1.0, (n, k)).astype(np.float32)


def relabel(ids, sims, new_of_old):
    """Nut cu i thanh nut moi new_of_old[i]; canh doi theo."""
    n = len(ids)
    out_ids = np.empty_like(ids)
    out_sims = np.empty_like(sims)
    out_ids[new_of_old] = new_of_old[ids]
    out_sims[new_of_old] = sims
    return out_ids, out_sims


def bfs_order(ids):
    """new_of_old: nut duoc danh so theo thu tu tham BFS vo huong (nut chua toi xep sau cung)."""
    n = len(ids)
    src = np.repeat(np.arange(n), ids.shape[1])
    dst = ids.ravel()
    a, b = np.concatenate([src, dst]), np.concatenate([dst, src])
    order = np.argsort(a, kind="stable")
    idx, ptr = b[order], np.concatenate([[0], np.cumsum(np.bincount(a, minlength=n))])
    seen = np.zeros(n, bool)
    seen[0] = True
    frontier, visit = np.array([0]), [np.array([0])]
    while len(frontier):
        starts, stops = ptr[frontier], ptr[frontier + 1]
        counts = stops - starts
        offsets = np.repeat(starts - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts)
        nxt = np.unique(idx[offsets + np.arange(counts.sum())])
        nxt = nxt[~seen[nxt]]
        seen[nxt] = True
        visit.append(nxt)
        frontier = nxt
    visit.append(np.flatnonzero(~seen))
    new_of_old = np.empty(n, np.int64)
    new_of_old[np.concatenate(visit)] = np.arange(n)
    return new_of_old


def store_for(compute, ids, sims):
    n, k = ids.shape
    store = EdgeStore(CONFIG, 4, k, capacity=n, compute=compute)
    store.keys = [str(i) for i in range(n)]
    store.rows = {key: i for i, key in enumerate(store.keys)}
    store.alive[:] = True
    store.table.ids[0, :n] = ids
    store.table.sims[0, :n] = sims
    store.table.ids[1:] = -1
    store.table.touch(slice(None))
    return store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", nargs="?", type=int, default=1_000_000)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--out", default=str(ROOT / "results" / "graph_order.json"))
    args = parser.parse_args()
    n, synbit = args.rows, os.environ.get("SYNBIT_PATH")
    ids, sims = blocked_table(n, args.k, 7)
    shuffled = np.random.default_rng(11).permutation(n)
    s_ids, s_sims = relabel(ids, sims, shuffled)
    t = time.perf_counter()
    again = bfs_order(s_ids)
    reorder_ms = (time.perf_counter() - t) * 1000
    b_ids, b_sims = relabel(s_ids, s_sims, again)
    layouts = {"theo cum": (ids, sims), "xao tron": (s_ids, s_sims), "xao tron roi BFS": (b_ids, b_sims)}
    scope = {"relations": [CONFIG.relations[0]], "links": []}
    card, cpu = GpuCompute(synbit), CpuCompute(synbit_path=synbit)
    rows = []
    for layout, (a, b) in layouts.items():
        for name, compute, engine in (("cpu", cpu, "numpy"), ("card", card, "kernel")):
            store = store_for(compute, a, b)
            store.graph_index(**scope)
            ms, rank = timed(lambda: store.pagerank(limit=3, iterations=20, tolerance=0,
                                                    engine=engine, **scope), repeats=3)
            row = {"rows": n, "layout": layout, "compute": name, "pagerank_ms": round(ms, 1),
                   "reorder_ms": round(reorder_ms, 1) if "BFS" in layout else 0,
                   "sum_top3": round(sum(x[1] for x in rank["ranks"]), 9)}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    card.close()


if __name__ == "__main__":
    main()
