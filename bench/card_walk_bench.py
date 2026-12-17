"""Do tim kiem va duyet nhieu buoc theo lo: card (card_walk.py, card_top.py) so voi CPU tren cung
mot kho, va kiem ket qua hai ben giong het nhau.

    SYNBIT_PATH=... python bench/card_walk_bench.py 200000 [--dim 768] [--output tep.json]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from syngraph import ChainConfig, CpuCompute, EdgeStore, GpuCompute, Ivf  # noqa: E402

CONFIG = ChainConfig(relations=(("text", "text"),), threshold=0.8, hop_decay=0.8, max_hops=2,
                     beam=8, per_node_limit=8, max_results=20)


def data(count, dim, seed=1):
    """Vector chia cum (moi cum ~20 ban ghi) de bang canh co lang gieng that."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((count // 20, dim), np.float32)
    x = centres[rng.integers(0, len(centres), count)] \
        + 0.4 * rng.standard_normal((count, dim), np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True), rng


def timed(work, repeat=5):
    """Thoi gian giua (ms) va ket qua cua lan cuoi; lan dau (nap kernel, chep bang) tinh rieng."""
    spent = []
    for _ in range(repeat + 1):
        start = time.perf_counter()
        result = work()
        spent.append((time.perf_counter() - start) * 1000)
    return {"first_ms": round(spent[0], 2), "ms": round(float(np.median(spent[1:])), 2)}, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("count", type=int)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--output")
    args = parser.parse_args()
    count, dim = args.count, args.dim

    x, rng = data(count, dim)
    records = [(str(i), {"text": x[i]}, {"part": i % 4}) for i in range(count)]
    start = time.perf_counter()
    store = EdgeStore.build(CONFIG, dim, 16, records, approximate=Ivf())
    report = {"records": count, "dim": dim, "build_s": round(time.perf_counter() - start, 1)}
    keys = [str(i) for i in rng.integers(0, count, 10_000)]
    queries = x[rng.integers(0, count, 64)]
    cpu, card = CpuCompute(), GpuCompute(os.environ.get("SYNBIT_PATH"), walk_batch=1)

    cases = {}
    for batch in (1, 8, 100, 1000, 10_000):
        sets = [{key: 1.0} for key in keys[:batch]]
        cases[f"expand_many {batch}"] = lambda sets=sets: store.expand_many(sets)
    sets = [{key: 1.0} for key in keys[:1000]]
    cases["expand_many 1000, 4 hops"] = lambda: store.expand_many(sets, max_hops=4)
    cases["expand_many 1000, paths"] = lambda: store.expand_many(sets, paths=True)
    cases["expand_many 20, filter 1/4"] = lambda: store.expand_many(sets[:20], where={"part": 1})
    cases["search floor 0.01"] = lambda: [store.search(q, "text", 10, 0.01) for q in queries[:8]]
    cases["search floor 0.8"] = lambda: [store.search(q, "text", 10) for q in queries[:8]]
    cases["search_many 64 fast"] = lambda: store.search_many(queries, "text", 10, 0.01, fast=True)

    for name, work in cases.items():
        row, results = {}, {}
        for label, compute in (("cpu", cpu), ("card", card)):
            store.compute = compute
            # Loc hep tren CPU quet toan bo cho tung danh sach bi cat: rat cham, do mot lan.
            repeat = 1 if label == "cpu" and "filter" in name else 5
            row[label], results[label] = timed(work, repeat)
        # Diem cua card va CPU lech nhau o muc lam tron khi tinh tich vo huong; duyet thi doc cung
        # mot bang nen phai giong het.
        if name.startswith("expand"):
            row["same_as_cpu"] = results["cpu"] == results["card"] if "filter" not in name else \
                [[key for key, _ in found] for found in results["cpu"]] == \
                [[key for key, _ in found] for found in results["card"]]
        report[name] = row
        print(name, json.dumps(row), flush=True)
    report["card_launches"] = card._walker.launches
    report["lists_computed_for_filter"] = card._walker.patched
    print(json.dumps(report))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    card.close()


if __name__ == "__main__":
    main()
