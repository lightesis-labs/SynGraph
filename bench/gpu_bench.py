"""Card so voi CPU: tinh diem theo do rong lo, dung bang va them ban ghi.

Chay: python bench/gpu_bench.py   (can SYNBIT_PATH; card dung chung se lam so do dao dong)
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from syngraph import CpuCompute, EdgeStore, GpuCompute
from chain_bench import CONFIG, DIM
from synthetic import make

K, OPERATIONS, QUERIES = 16, 30, 512
SIZES = (20_000, 100_000)
WIDTHS = (1, 4, 8, 16)


def median_ms(action, items):
    times = []
    for item in items:
        t0 = time.perf_counter()
        action(item)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def timed_s(action):
    t0 = time.perf_counter()
    result = action()
    return result, time.perf_counter() - t0


def main():
    rng = np.random.default_rng(7)
    names = sorted({name for relation in CONFIG.relations for name in relation})
    card = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,utilization.gpu",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    report = {"card_before": card, "dim": DIM, "k": K, "widths": [], "sizes": []}
    for n in SIZES:
        pool = make(names, n + OPERATIONS, DIM, rng)
        queries = pool[names[0]][:QUERIES]
        for width in WIDTHS:
            gpu = GpuCompute(width=width)
            gpu.scores(pool, names[1], queries[:width], n, CONFIG.threshold)   # chep, lam nong
            ms = median_ms(lambda _: gpu.scores(pool, names[1], queries, n, CONFIG.threshold),
                           range(5))
            gpu.close()
            report["widths"].append({"n": n, "width": width, "queries": QUERIES, "ms": ms})
            print(json.dumps(report["widths"][-1]), flush=True)
        cpu_ms = median_ms(
            lambda _: CpuCompute().scores(pool, names[1], queries, n, CONFIG.threshold), range(5))
        row = {"n": n, "cpu_scores_ms": cpu_ms}

        def records():
            return ((str(i), {name: pool[name][i] for name in names}) for i in range(n))

        gpu = GpuCompute()
        for label, compute in (("cpu", CpuCompute()), ("gpu", gpu)):
            store, row[f"{label}_build_s"] = timed_s(
                lambda: EdgeStore.build(CONFIG, DIM, K, records(), compute=compute))
            row[f"{label}_insert_ms"] = median_ms(
                lambda i: store.upsert(f"new-{i}", {name: pool[name][n + i] for name in names}),
                range(OPERATIONS))
            row[f"{label}_table"] = store.table.sims[:, :n].copy()
            del store
        gpu.close()
        row["max_sim_difference"] = float(np.abs(row.pop("cpu_table") - row.pop("gpu_table")).max())
        report["sizes"].append(row)
        print(json.dumps(row), flush=True)
        with open(os.path.join(ROOT, "results", "gpu.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
