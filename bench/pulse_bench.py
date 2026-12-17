"""PageRank giu vong tren card, nhieu bo 'nhay ve' cung luc, chia canh nut cut, lop nang luong.

Chay: SYNBIT_PATH=... python bench/pulse_bench.py [so_nut ...] [--k 16] [--out results/pulse_energy.json]
Du lieu: cung bang canh gia lap voi graph_bench.make_store (K lang gieng, hat giong 7), them mot nut
cut (nut 0 nhan canh tu 1/50 so nut) de do chia canh. Thoi gian = trung vi 5 lan sau 1 lan chay nong.
Truoc khi do: kiem tra card dang ranh (nvidia-smi), neu khong so se lech nhieu lan.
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
from graph_bench import make_store, timed

from syngraph import GpuCompute
from syngraph.energy import Energy


def with_hub(store, n):
    ids = store.table.ids[0, :n]
    rows = np.flatnonzero((np.arange(n) % 50 == 7) & (np.arange(n) != 0))
    ids[rows, 0] = 0
    store.table.touch(slice(None))
    return store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", nargs="*", type=int, default=[100_000, 1_000_000])
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--out", default=str(ROOT / "results" / "pulse_energy.json"))
    args = parser.parse_args()
    card = GpuCompute(os.environ.get("SYNBIT_PATH"))
    out = []

    def record(**row):
        out.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    for n in args.rows:
        store = with_hub(make_store(card, n, args.k, 7), n)
        scope = {"relations": [CONFIG.relations[0]], "links": []}
        store.graph_index(**scope)
        info = store.graph_info(**scope)
        record(kind="graph", rows=n, **info)
        # PageRank mot bo, 20 vong, tol=0
        ms, _ = timed(lambda: store.pagerank(limit=5, iterations=20, tolerance=0,
                                             engine="kernel", **scope))
        record(kind="pagerank_one", rows=n, ms=round(ms, 1), per_iteration_ms=round(ms / 20, 2))
        ms, _ = timed(lambda: store.pagerank_many(limit=5, iterations=20, tolerance=0,
                                                  personalizations=[None], engine="kernel",
                                                  split_hubs=256, **scope))
        record(kind="pagerank_one_split256", rows=n, ms=round(ms, 1))
        sizes = [1, 8, 16] if n >= 1_000_000 else [1, 16, 64]
        for cols in sizes:
            seeds = [[str(7 + 977 * i)] for i in range(cols)]
            ms, _ = timed(lambda: store.pagerank_many(limit=5, iterations=20, tolerance=0,
                                                      personalizations=seeds, engine="kernel",
                                                      **scope), repeats=3)
            record(kind="pagerank_many", rows=n, columns=cols, ms=round(ms, 1),
                   ms_per_column=round(ms / cols, 2))
        # nang luong
        for mode in ("pull", "push", "auto"):
            with Energy(store, engine="kernel", **scope) as energy:
                def one_step(setup):
                    samples = []
                    for _ in range(6):
                        setup()
                        start = time.perf_counter()
                        energy.step(1, mode=mode)
                        samples.append((time.perf_counter() - start) * 1000)
                    return statistics.median(samples[1:])

                def sparse_setup():
                    energy.reset()
                    energy.inject({"7": 1.0})
                ms = one_step(sparse_setup)
                record(kind="energy_step_sparse", rows=n, mode=mode, used=energy.last_mode,
                       active=1, ms=round(ms, 3))

                def dense_setup():
                    energy.reset()
                    energy.inject({"7": 1.0})
                    energy.step(12, mode="pull")
                ms = one_step(dense_setup)
                record(kind="energy_step_dense", rows=n, mode=mode, used=energy.last_mode,
                       active=energy.active(), ms=round(ms, 3))
        with Energy(store, engine="numpy", **scope) as energy:
            energy.inject({"7": 1.0})
            ms, _ = timed(lambda: energy.step(1), repeats=3)
            record(kind="energy_step_numpy", rows=n, ms=round(ms, 2))
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    card.close()


if __name__ == "__main__":
    main()
