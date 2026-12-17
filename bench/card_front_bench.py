"""Do MOT cau duyet o nhieu co: CPU (traverse), card moi cau mot luong (card_walk.py) va card
nhieu luong (card_front.py), tren cung mot kho; kiem ket qua ba ben giong het nhau.

    SYNBIT_PATH=... python bench/card_front_bench.py 200000 [--dim 128] [--output tep.json]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from card_walk_bench import data, timed  # noqa: E402

from syngraph import ChainConfig, CpuCompute, EdgeStore, GpuCompute, Ivf  # noqa: E402
from syngraph.card_front import walk_estimate  # noqa: E402

K = 16


def config(threshold, **changes):
    base = dict(relations=(("text", "text"),), threshold=threshold, hop_decay=0.9, max_hops=3, beam=64,
                per_node_limit=K, max_results=100)
    return ChainConfig(**{**base, **changes})


# (ten, so hat giong, cau hinh): tu nho den rat lon.
CASES = [
    ("1 seed, beam 8, 2 hops", 1, dict(max_hops=2, beam=8, per_node_limit=8)),
    ("1 seed, beam 64, 3 hops", 1, {}),
    ("10 seeds, beam 256, 3 hops", 10, dict(beam=256)),
    ("1 seed, beam 1000, 4 hops", 1, dict(max_hops=4, beam=1000)),
    ("100 seeds, beam 1000, 4 hops", 100, dict(max_hops=4, beam=1000)),
    ("1000 seeds, beam 10000, 4 hops", 1000, dict(max_hops=4, beam=10_000)),
    ("100 seeds, beam 100000, 6 hops", 100, dict(max_hops=6, beam=100_000)),
    # diem giam nhanh theo buoc: cho dung som
    ("1 seed, beam 1000, 8 hops, decay 0.5", 1, dict(max_hops=8, beam=1000, hop_decay=0.5)),
    ("100 seeds, beam 10000, 8 hops, decay 0.5", 100,
     dict(max_hops=8, beam=10_000, hop_decay=0.5)),
]


# Lo cau co vua: (so hat giong, cau hinh); do hai cach tren card o nhieu co lo.
BATCHES = [(4, dict(beam=64)), (1, dict(beam=256)), (10, dict(beam=256)),
           (1, dict(max_hops=4, beam=1000))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("count", type=int)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--shape", choices=("cluster", "spread"), default="spread")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--output")
    args = parser.parse_args()

    if args.shape == "cluster":     # moi cum ~20 ban ghi: duyet nhanh het duong
        x, rng = data(args.count, args.dim, args.seed)
    else:                           # vector rai deu: moi buoc no ra theo cap so nhan
        rng = np.random.default_rng(args.seed)
        x = rng.standard_normal((args.count, args.dim), np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    records = [(str(i), {"text": x[i]}, {}) for i in range(args.count)]
    start = time.perf_counter()
    store = EdgeStore.build(config(args.threshold), args.dim, K, records, approximate=Ivf())
    report = {"records": args.count, "dim": args.dim, "k": K, "seed": args.seed,
              "shape": args.shape, "threshold": args.threshold,
              "build_s": round(time.perf_counter() - start, 1), "cases": {}}
    path = os.environ.get("SYNBIT_PATH")
    # Ba cach: CPU; card moi cau mot luong; card nhieu luong (co va khong dung som).
    cpu = CpuCompute()
    single = GpuCompute(path, walk_batch=1, front_size=1 << 62)
    front = GpuCompute(path, walk_batch=1 << 30, front_size=0)
    default = GpuCompute(path)      # nhu nguoi dung goi: tu chon cach theo co cau

    for name, seeds, options in CASES:
        store.config = config(args.threshold, **options)
        wanted = {str(int(i)): 1.0 for i in rng.choice(args.count, seeds, replace=False)}
        row = {}

        store.compute = cpu
        start = time.perf_counter()
        want = store.expand(wanted, stats={})
        row["cpu_ms"] = round((time.perf_counter() - start) * 1000, 2)

        store.compute = single
        before = single._walker.launches
        spent, got = timed(lambda: store.expand_many([wanted]))
        if single._walker.launches > before:
            row["card_one_thread_ms"] = spent["ms"]
            assert got == [want], name
        else:
            row["card_one_thread_ms"] = None        # qua gioi han buoc lap: khong chay duoc

        store.compute = front
        walker = front._front
        for label, early in (("card_front_ms", True), ("card_front_no_early_ms", False)):
            walker.early_stop = early
            walks, hops, reached = walker.walks, walker.hops, walker.reached
            spent, got = timed(lambda: store.expand_many([wanted]))
            assert walker.walks > walks, name
            assert got == [want], name
            row[label] = spent["ms"]
            row[label.replace("_ms", "_hops")] = (walker.hops - hops) // (walker.walks - walks)
            row[label.replace("_ms", "_reached")] = (walker.reached - reached) // (walker.walks - walks)
        plan_size = None
        spy = front._front.run

        def keep(table, plan, chosen, spy=spy):
            nonlocal plan_size
            plan_size = walk_estimate(plan, len(chosen))
            return spy(table, plan, chosen)

        front._front.run = keep
        store.expand_many([wanted])
        front._front.run = spy
        row["estimate"] = plan_size
        store.compute = default
        spent, got = timed(lambda: store.expand_many([wanted]))
        assert got == [want], name
        row["default_ms"] = spent["ms"]
        report["cases"][name] = row
        print(name, json.dumps(row), flush=True)

    report["batches"] = []
    for seeds, options in BATCHES:
        store.config = config(args.threshold, **options)
        for batch in (1, 8, 64):
            sets = [{str(int(i)): 1.0 for i in rng.choice(args.count, seeds, replace=False)}
                    for _ in range(batch)]
            row = {"seeds": seeds, **options, "batch": batch}
            store.compute = single
            before = single._walker.launches
            spent, got = timed(lambda: store.expand_many(sets), 3)
            row["card_one_thread_ms"] = spent["ms"] if single._walker.launches > before else None
            store.compute = front
            spent, want = timed(lambda: store.expand_many(sets), 3)
            row["card_front_ms"] = spent["ms"]
            assert got == want
            report["batches"].append(row)
            print(json.dumps(row), flush=True)

    for compute in (single, front, default):
        compute.close()
    if args.output:
        with open(args.output, "w", encoding="utf-8") as out:
            json.dump(report, out, indent=2)


if __name__ == "__main__":
    main()
