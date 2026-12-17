"""10 trieu vector x 768 chieu: tim CHINH XAC tren card bang ban nen int8 (card_codes.py), vector goc
float32 (30,7 GB) nam tren dia (np.memmap), khong can vua RAM hay vua card.

Du lieu: vector don vi quanh 2.000 tam (do tan 0,35), hat giong 7, cau hoi hat giong 8 (giong
bench/card_codes_bench.py), sinh theo tung khoi roi ghi vao tep. KHONG phai du lieu that: chi do toc do
quet va tinh dung; do chinh xac cua tim gan dung can du lieu that (xem results/compare_1m.md).

Doi chieu: tu quet het bang NumPy theo khoi tren 8 cau (doc lai ca tep) va so khoa + thu tu top-k.

Chay: SYNBIT_PATH=H:/SynBit python bench/scale_10m_bench.py --rows 10000000 --dir H:/synGraph-compare/data/ten_million
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.ai_ops_bench import keep_full_speed            # noqa: E402
from bench.card_codes_bench import clustered              # noqa: E402
from syngraph import GpuCompute                            # noqa: E402


def make_file(path, rows, dim, centers=2000, spread=0.35, step=200_000):
    """Ghi 'rows' vector vao tep (tiep tuc khong duoc: tao lai neu thieu)."""
    size = rows * dim * 4
    if os.path.exists(path) and os.path.getsize(path) == size and os.path.exists(path + ".done"):
        return np.memmap(path, np.float32, "r+", shape=(rows, dim))
    rng = np.random.default_rng(7)
    middle = rng.standard_normal((centers, dim)).astype(np.float32)
    data = np.memmap(path, np.float32, "w+", shape=(rows, dim))
    for first in range(0, rows, step):
        last = min(first + step, rows)
        part = middle[rng.integers(0, centers, last - first)]
        part = part / np.linalg.norm(part, axis=1, keepdims=True)
        noise = rng.standard_normal(part.shape).astype(np.float32)
        part = part + spread * noise / np.sqrt(dim)
        data[first:last] = part / np.linalg.norm(part, axis=1, keepdims=True)
    data.flush()
    open(path + ".done", "w").close()
    return data


def truth(data, queries, limit, step=200_000):
    """Top-'limit' (khoa) cua moi cau bang NumPy, doc tep theo khoi."""
    best_s = np.full((len(queries), limit), -np.inf, np.float32)
    best_i = np.zeros((len(queries), limit), np.int64)
    for first in range(0, len(data), step):
        block = np.asarray(data[first:first + step])
        scores = queries @ block.T
        for q in range(len(queries)):
            top = np.argpartition(scores[q], -limit)[-limit:]
            s = np.concatenate((best_s[q], scores[q][top]))
            i = np.concatenate((best_i[q], top + first))
            order = np.argsort(-s, kind="stable")[:limit]
            best_s[q], best_i[q] = s[order], i[order]
    return best_i


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=10_000_000)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--dir", default=r"H:\synGraph-compare\data\ten_million")
    parser.add_argument("--card-gb", type=float, default=8.2, help="ngan sach vector tren card")
    parser.add_argument("--out", default="results/scale_10m.json")
    args = parser.parse_args()
    keep_full_speed()
    os.makedirs(args.dir, exist_ok=True)
    path = os.path.join(args.dir, f"field_{args.rows}x{args.dim}.f32")
    started = time.perf_counter()
    data = make_file(path, args.rows, args.dim)
    report = {"rows": args.rows, "dim": args.dim, "limit": args.limit,
              "float32_gb": round(data.nbytes / 2**30, 2),
              "codes_gb": round(args.rows * (args.dim + 8) / 2**30, 2),
              "make_file_s": round(time.perf_counter() - started, 1), "runs": []}
    print(json.dumps(report), flush=True)
    queries = clustered(np.random.default_rng(8), 64 * args.repeat + 64, args.dim)
    used = np.ones(args.rows, bool)
    fields = {"a": data}
    compute = GpuCompute(os.environ.get("SYNBIT_PATH"), vector_bytes=int(args.card_gb * 2**30))
    try:
        started = time.perf_counter()
        first = compute.search(fields, "a", queries[:1], used, -np.inf, args.limit)    # nap ban nen
        report["first_search_s"] = round(time.perf_counter() - started, 1)
        print("first search (build codes)", report["first_search_s"], "s", flush=True)
        for batch in (1, 8, 64):
            times, found = [], []
            for at in range(0, batch * args.repeat, batch):
                part = queries[at:at + batch]
                start = time.perf_counter()
                found += compute.search(fields, "a", part, used, -np.inf, args.limit)
                times.append(time.perf_counter() - start)
            c = compute._codes
            row = {"batch": batch, "ms": round(float(np.median(times)) * 1000, 1),
                   "qps": round(batch / float(np.median(times)), 1),
                   "rescored_per_query": round(c.rescored / max(1, batch * args.repeat), 1),
                   "fallbacks": c.fallbacks}
            print(json.dumps(row), flush=True)
            report["runs"].append(row)
        check = queries[:8]
        started = time.perf_counter()
        expected = truth(data, check, args.limit)
        report["truth_s"] = round(time.perf_counter() - started, 1)
        got = compute.search(fields, "a", check, used, -np.inf, args.limit)
        report["same_keys_as_numpy"] = all(
            np.array_equal(np.sort(g[0]), np.sort(e)) for g, e in zip(got, expected))
        report["same_order_as_numpy"] = all(np.array_equal(g[0], e) for g, e in zip(got, expected))
        print(json.dumps({k: report[k] for k in ("truth_s", "same_keys_as_numpy",
                                                 "same_order_as_numpy")}), flush=True)
    finally:
        compute.close()
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
