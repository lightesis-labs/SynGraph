"""Chi phi khi vector lon hon bo nho card: chuyen tung khoi (stream) so voi nam san tren card
va so voi CPU (BLAS). Ngan sach vector bi ep nho de gia lap kho lon hon card.

Chay: SYNBIT_PATH=... python bench/stream_bench.py [so_dong] [--dim 384] [--out results/stream.json]
Thoi gian: trung vi 5 lan sau 1 lan nong; truy van tim 10 muc giong nhat tren toan bo dong."""
import argparse
import json
import os
import statistics
import time

import numpy as np

from syngraph import CpuCompute, GpuCompute


def timed(function, repeats=5):
    function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        samples.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(samples), 2), result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", nargs="?", type=int, default=500_000)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--out", default="results/stream.json")
    args = parser.parse_args()
    synbit = os.environ.get("SYNBIT_PATH")
    rng = np.random.default_rng(5)
    matrix = rng.standard_normal((args.rows, args.dim)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    fields = {"a": matrix}
    used = np.ones(args.rows, bool)
    size = matrix.nbytes
    computes = {
        "cpu": CpuCompute(synbit_path=synbit),
        "card (nam san)": GpuCompute(synbit, vector_bytes=2 * size),
        "card (chuyen khoi)": GpuCompute(synbit, vector_bytes=size // 4),
    }
    rows, answers = [], {}
    for batch in (1, 16):
        queries = matrix[rng.integers(0, args.rows, batch)] + 0.01
        for name, compute in computes.items():
            ms, found = timed(lambda: compute.search(fields, "a", queries, used, 0.0, 10))
            rows.append({"rows": args.rows, "dim": args.dim, "mb": round(size / 2**20),
                         "queries": batch, "path": name, "ms": ms,
                         "streamed": getattr(compute, "streamed", 0) > 0})
            answers[(batch, name)] = found
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
        a, b = answers[(batch, "card (nam san)")], answers[(batch, "card (chuyen khoi)")]
        same = all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(a, b))
        print(f"  {batch} cau: chuyen khoi == nam san (tung bit): {same}", flush=True)
        rows[-1]["same_as_resident"] = same
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    for compute in computes.values():
        compute.close()


if __name__ == "__main__":
    main()
