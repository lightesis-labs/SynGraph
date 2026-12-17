"""Duong ghi: loc tren card (card_write.py) so voi loc tren CPU tren cung mot kho, do thoi gian
dung bang chinh xac tren card (khong gan dung).

    SYNBIT_PATH=... python bench/card_write_bench.py 300000 [--dim 128] [--output tep.json]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from card_walk_bench import CONFIG, data  # noqa: E402
from syngraph import EdgeStore, GpuCompute  # noqa: E402

# 'card': moi phan loc chay tren card; 'host': chi tinh diem tren card, loc tren CPU.
MODES = {"default": {}, "card": {"write_rows": 0, "write_batch": 0, "sparse_rows": 0},
         "sparse": {"write_rows": 10 ** 9, "sparse_rows": 0},
         "host": {"write_rows": 10 ** 9, "sparse_rows": 10 ** 9}}


def median_ms(work, items):
    spent = []
    for item in items:
        start = time.perf_counter()
        work(item)
        spent.append((time.perf_counter() - start) * 1000)
    return round(float(np.median(spent)), 2)


def run(mode, count, dim, k, x):
    compute = GpuCompute(os.environ.get("SYNBIT_PATH"), walk_batch=1, **MODES[mode])
    store = EdgeStore(CONFIG, dim, k, capacity=count + 2000, compute=compute)
    start = time.perf_counter()
    store.bulk_load([(str(i), {"text": x[i]}) for i in range(count)])
    report = {"build_s": round(time.perf_counter() - start, 1)}
    store.warm()
    for i in range(3):
        store.upsert(str(i), {"text": x[count + 500 + i]})
    report["replace_ms"] = median_ms(lambda i: store.upsert(str(i * 7 + 10), {"text": x[count + i]}),
                                     range(60))
    report["new_ms"] = median_ms(lambda i: store.upsert(f"n{i}", {"text": x[count + i]}), range(60))
    report["delete_ms"] = median_ms(lambda i: store.delete(str(i * 11 + 5000)), range(30))
    for size in (2, 4, 7):       # lo nho: ms moi lan goi upsert_many
        report[f"batch_{size}_ms"] = median_ms(
            lambda i: store.upsert_many([(f"s{size}_{i}_{j}", {"text": x[count + 300 + i * 8 + j]})
                                         for j in range(size)]), range(20))
    start = time.perf_counter()
    store.upsert_many([(f"b{i}", {"text": x[count + 100 + i]}) for i in range(256)])
    report["upsert_many_256_s"] = round(time.perf_counter() - start, 3)
    report["launches"] = compute._writer.launches
    compute.close()
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("count", type=int)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--output")
    args = parser.parse_args()
    x, _ = data(args.count + 1000, args.dim)
    report = {"records": args.count, "dim": args.dim, "k": 16, "threshold": CONFIG.threshold}
    for mode in MODES:
        report[mode] = run(mode, args.count, args.dim, 16, x)
        print(mode, report[mode], flush=True)
    if args.output:
        with open(args.output, "w") as out:
            json.dump(report, out, indent=1)


if __name__ == "__main__":
    main()
