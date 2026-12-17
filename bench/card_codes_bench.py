"""Truong vector lon hon ngan sach card: so ba cach tim 'limit' muc giong nhat.
  stream   : chuyen tung khoi float32 len card moi lan tim (cach cu khi truong qua lon)
  codes    : ban nen int8 nam san tren card + tinh lai chinh xac nhom dau (card_codes.py)
  resident : ca truong float32 nam san tren card (moc tren, can du bo nho)
Ca ba cho ket qua giong het tung bit (kiem lai o day). Du lieu: vector don vi quanh 2000 tam
(giong embedding that: co cum), seed 7.

Chay: SYNBIT_PATH=H:/SynBit python bench/card_codes_bench.py --rows 1000000 --dim 384
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.ai_ops_bench import keep_full_speed            # noqa: E402
from syngraph import GpuCompute                            # noqa: E402


def clustered(rng, rows, dim, centers=2000, spread=0.35):
    middle = rng.standard_normal((centers, dim)).astype(np.float32)
    data = np.empty((rows, dim), np.float32)
    step = 200_000
    for first in range(0, rows, step):
        last = min(first + step, rows)
        part = middle[rng.integers(0, centers, last - first)]
        part = part / np.linalg.norm(part, axis=1, keepdims=True)
        noise = rng.standard_normal(part.shape).astype(np.float32)
        part = part + spread * noise / np.sqrt(dim)
        data[first:last] = part / np.linalg.norm(part, axis=1, keepdims=True)
    return data


def timed(compute, fields, queries, used, limit, batch, repeat):
    compute.search(fields, "a", queries[:batch], used, -np.inf, limit)    # nap / bien dich
    times, found = [], []
    for at in range(0, min(len(queries), batch * repeat), batch):
        part = queries[at:at + batch]
        start = time.perf_counter()
        found += compute.search(fields, "a", part, used, -np.inf, limit)
        times.append(time.perf_counter() - start)
    return float(np.median(times)), found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--out", default="results/card_codes.json")
    args = parser.parse_args()
    keep_full_speed()
    rng = np.random.default_rng(7)
    data = clustered(rng, args.rows, args.dim)
    fields = {"a": data}
    queries = clustered(np.random.default_rng(8), 64 * args.repeat + 64, args.dim)
    used = np.ones(args.rows, bool)
    codes_bytes = args.rows * (args.dim + 8)
    small_budget = (codes_bytes + data.nbytes) // 2      # vua ban nen, khong vua float32
    synbit = os.environ.get("SYNBIT_PATH")
    report = {"rows": args.rows, "dim": args.dim, "limit": args.limit, "float32_mb": data.nbytes >> 20,
              "codes_mb": codes_bytes >> 20, "runs": []}
    for batch in (1, 8, 64):
        row = {"batch": batch}
        answers = {}
        for name, options in (("stream", {"vector_bytes": small_budget}),
                              ("codes", {"vector_bytes": small_budget}),
                              ("resident", {"vector_bytes": 1 << 40})):
            compute = GpuCompute(synbit, **options)
            compute.compressed_search = name != "stream"
            try:
                seconds, found = timed(compute, fields, queries, used, args.limit, batch,
                                       args.repeat)
                row[name + "_ms"] = round(seconds * 1000, 2)
                row[name + "_qps"] = round(batch / seconds, 1)
                if name == "codes":
                    c = compute._codes
                    row["rescored_per_query"] = round(c.rescored / max(1, batch * (args.repeat + 1)), 1)
                    row["fallbacks"] = c.fallbacks
                answers[name] = found
            finally:
                compute.close()
        row["identical"] = all(
            np.array_equal(a[0], b[0]) and np.array_equal(a[1].view(np.uint32), b[1].view(np.uint32))
            for other in ("stream", "codes")
            for a, b in zip(answers["resident"], answers[other]))
        print(json.dumps(row), flush=True)
        report["runs"].append(row)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
