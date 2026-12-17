"""Do retrieve_many() (tim -> duyet -> xep hang lai): noi thang tren card so voi ghep tu cac buoc roi
tren cung card, cung kho; kiem hai ben giong het nhau.

    SYNBIT_PATH=... python bench/card_retrieve_bench.py 200000 [--dim 768] [--output tep.json]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from card_walk_bench import CONFIG, data, timed  # noqa: E402
from syngraph import EdgeStore, GpuCompute, Ivf  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("count", type=int)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--output")
    args = parser.parse_args()
    count, dim = args.count, args.dim

    x, rng = data(count, dim)
    records = [(str(i), {"text": x[i]}, {"part": i % 4}) for i in range(count)]
    card = GpuCompute(os.environ.get("SYNBIT_PATH"))
    start = time.perf_counter()
    store = EdgeStore.build(CONFIG, dim, 16, records, approximate=Ivf(), compute=card)
    report = {"records": count, "dim": dim, "build_s": round(time.perf_counter() - start, 1)}
    queries = x[rng.integers(0, count, 1000)]

    cases = {f"batch {batch}": (batch, {}) for batch in (1, 2, 4, 8, 64, 1000)}
    cases |= {"batch 64, 4 hops": (64, {"max_hops": 4}),
              "batch 64, seeds 50": (64, {"seeds": 50}),
              "batch 64, paths + diversity": (64, {"paths": True, "diversity": 0.3}),
              "batch 64, filter 1/4": (64, {"where": {"part": 1}})}
    for name, (batch, options) in cases.items():
        row, results = {}, {}
        for label, at_least in (("composed", 10 ** 9), ("on_card", 1)):
            card.retrieve_batch = at_least

            def work():
                return store.retrieve_many(queries[:batch], "text", 10, min_score=0.01, **options)
            row[label], results[label] = timed(work, 9 if batch < 1000 else 5)
        row["identical"] = results["composed"] == results["on_card"]
        report[name] = row
        print(name, json.dumps(row), flush=True)
    print(json.dumps(report))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    card.close()


if __name__ == "__main__":
    main()
