"""Loc chon loc (selective=True) so voi quet toan bo, o nhieu muc 'bo loc giu bao nhieu dong'.

Chay: python bench/selective_bench.py [--count 200000] [--dim 128] [--cuda]
Du lieu gia lap (chuan hoa, seed co dinh); thuoc tinh 'bucket' chia dong theo ti le co dinh nen
bo loc giu dung ti le do. Ghi results/selective.json. Moi so la trung vi cua nhieu lan do.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from syngraph import ChainConfig, EdgeStore, GpuCompute, Ivf  # noqa: E402

CONFIG = ChainConfig(relations=(("v", "v"),), threshold=0.95, hop_decay=0.8, max_hops=2,
                     beam=4, per_node_limit=4, max_results=10)
SHARES = (0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1)      # ti le dong ma bo loc giu
QUERIES, REPEATS, LIMIT = 40, 7, 10


def median_ms(action, queries):
    runs = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        for query in queries:
            action(query)
        runs.append((time.perf_counter() - start) * 1000 / len(queries))
    return round(float(np.median(runs)), 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=200_000)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "selective.json"))
    arguments = parser.parse_args()
    rng = np.random.default_rng(7)
    base = rng.standard_normal((arguments.count, arguments.dim), dtype=np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    queries = base[rng.choice(arguments.count, QUERIES, replace=False)]
    position = rng.permutation(arguments.count)     # dong nao thuoc 'bucket' nao

    report = {"count": arguments.count, "dim": arguments.dim, "seed": 7, "limit": LIMIT,
              "queries": QUERIES, "repeats": REPEATS, "started": time.strftime("%Y-%m-%d %H:%M"),
              "runs": {}}
    for name, compute in (("cpu", None), ("cuda", GpuCompute() if arguments.cuda else None)):
        if name == "cuda" and not arguments.cuda:
            continue
        store = EdgeStore.build(CONFIG, arguments.dim, 4,
                                ((str(i), {"v": base[i]}) for i in range(arguments.count)),
                                compute=compute, approximate=Ivf(probes=4))
        for i in range(arguments.count):
            store.set_attributes(str(i), {"bucket": str(min(int(position[i] * 1000
                                                                / arguments.count), 999))})
        if compute is not None:
            store.warm()
        rows = {}
        for share in SHARES:
            buckets = [str(b) for b in range(max(1, round(share * 1000)))]
            where = {"bucket": buckets}
            kept = int(sum(1 for i in range(arguments.count)
                           if str(min(int(position[i] * 1000 / arguments.count), 999)) in set(buckets)))
            full = [store.search(q, "v", LIMIT, 0.01, where=where) for q in queries[:10]]
            part = [store.search(q, "v", LIMIT, 0.01, where=where, selective=True)
                    for q in queries[:10]]
            same = all([k for k, _ in a] == [k for k, _ in b] for a, b in zip(full, part))
            worst = max((abs(x[1] - y[1]) for a, b in zip(full, part) for x, y in zip(a, b)),
                        default=0.0)
            rows[str(share)] = {
                "kept_rows": kept,
                "full_scan_ms": median_ms(lambda q: store.search(q, "v", LIMIT, 0.01, where=where),
                                          queries),
                "selective_ms": median_ms(lambda q: store.search(
                    q, "v", LIMIT, 0.01, where=where, selective=True), queries),
                "same_keys": same, "max_score_difference": float(worst)}
            print(name, share, json.dumps(rows[str(share)]), flush=True)
        report["runs"][name] = rows
        store.compute.close()
    with open(arguments.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
