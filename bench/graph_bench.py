"""Thuat toan do thi tren bang canh co san: PageRank, duong ngan nhat, thanh phan lien thong,
ban NumPy (CPU) so voi kernel tren card.

Chay: SYNBIT_PATH=... python bench/graph_bench.py [so_ban_ghi ...] [--k 16] [--out results/graph.json]
Bang canh duoc dat thang (khong dung bang tu vector, vi dung bang 1 trieu ban ghi mat hang phut):
moi nut co K lang gieng, 3/4 trong cung "khu" 64 dong lien nhau (giong cum), 1/4 ngau nhien xa;
trong so lay ngau nhien trong [0,7; 1). Hat giong 7. Thoi gian: trung vi cua 5 lan, sau 1 lan chay nong,
khong tinh dung chi muc do thi (do rieng, lan dau).
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chain_bench import CONFIG

from syngraph import CpuCompute, EdgeStore, GpuCompute


def timed(function, repeats=5):
    function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples), result


def make_store(compute, n, k, seed):
    rng = np.random.default_rng(seed)
    store = EdgeStore(CONFIG, 4, k, capacity=n, compute=compute)
    store.keys = [str(i) for i in range(n)]
    store.rows = {key: i for i, key in enumerate(store.keys)}
    store.alive[:] = True
    ids = np.arange(n)[:, None] // 64 * 64 + rng.integers(0, 64, (n, k))
    far = rng.random((n, k)) < 0.25
    ids = np.where(far, rng.integers(0, n, (n, k)), np.minimum(ids, n - 1))
    ids[ids == np.arange(n)[:, None]] = (ids[ids == np.arange(n)[:, None]] + 1) % n
    store.table.ids[0, :n] = ids
    store.table.sims[0, :n] = rng.uniform(0.7, 1.0, (n, k)).astype(np.float32)
    store.table.ids[1:] = -1
    store.table.touch(slice(None))
    return store


def measure(store, label, n):
    row = {"rows": n, "engine": label}
    start = time.perf_counter()
    store.graph_index(relations=[CONFIG.relations[0]], links=[])
    row["index_ms"] = round((time.perf_counter() - start) * 1000, 1)
    scope = {"relations": [CONFIG.relations[0]], "links": []}
    row["pagerank_ms"], rank = timed(lambda: store.pagerank(
        limit=5, iterations=20, tolerance=0, engine=label, **scope))
    row["components_ms"], comps = timed(lambda: store.components(limit=3, engine=label, **scope))
    far = str(n - 1)
    row["path_ms"], path = timed(lambda: store.shortest_path("0", far, engine=label, **scope))
    row["path_hops"] = None if path is None else path["hops"]
    row["components"] = comps["count"]
    row["top_rank"] = rank["ranks"][0]
    return row, (rank, comps, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", nargs="*", type=int, default=[100_000, 1_000_000])
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--out", default=str(ROOT / "results" / "graph.json"))
    args = parser.parse_args()
    synbit = os.environ.get("SYNBIT_PATH")
    card = GpuCompute(synbit)
    cpu = CpuCompute(synbit_path=synbit)
    results = []
    for n in args.rows:
        for name, compute, label in (("cpu", cpu, "numpy"), ("card", card, "kernel")):
            store = make_store(compute, n, args.k, 7)
            row, answers = measure(store, label, n)
            row["compute"] = name
            results.append((row, answers))
            print(json.dumps(row, ensure_ascii=False), flush=True)
        a, b = results[-2][1], results[-1][1]
        same_comps = a[1]["sizes"] == b[1]["sizes"] and a[1]["count"] == b[1]["count"]
        same_path = (a[2] or {}).get("path") == (b[2] or {}).get("path")
        diff = max(abs(x[1] - y[1]) for x, y in zip(a[0]["ranks"], b[0]["ranks"]))
        print(f"  n={n}: thanh phan giong={same_comps} duong di giong={same_path} "
              f"PageRank lech lon nhat (top 5)={diff:.2e}", flush=True)
        results[-1][0].update(same_components=same_comps, same_path=same_path,
                              rank_diff_top5=diff)
    Path(args.out).write_text(json.dumps([r for r, _ in results], ensure_ascii=False, indent=1),
                              encoding="utf-8")
    card.close()


if __name__ == "__main__":
    main()
