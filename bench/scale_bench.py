"""Du lieu lon: ban nen int8, dung bang gan dung (IVF) va do tre ghi cua kho ben.

Chay: python bench/scale_bench.py            (ghi results/scale.json)
Them SYNBIT_PATH de dung bang chinh xac bang card cho nhanh (ket qua so sanh khong doi).
"""
import json
import os
import platform
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chain_bench import CONFIG, DIM
from synthetic import make

from syngraph import (CompressedCompute, CpuCompute, DurableStore, EdgeStore, GpuCompute, Ivf,
                        traverse)
from syngraph.system import prefer_performance

K, SIZES, QUERIES, SEEDS, WRITES = 16, (20_000, 100_000), 256, 200, 100
PROBES = (4, 8, 16, 32)
NOISES = (0.5, 0.65)      # 0.65: nhom mo hon, kho phan cum hon


def seconds(action):
    start = time.perf_counter()
    result = action()
    return result, time.perf_counter() - start


def median_ms(action, items):
    return float(np.median([seconds(lambda: action(item))[1] for item in items]) * 1000)


def compressed_scores(pool, names, n):
    """Thoi gian mot lo cau hoi va bo nho: float32 trong RAM so voi ban nen."""
    fields = {name: matrix[:n] for name, matrix in pool.items()}
    queries, target = fields[names[0]][:QUERIES], names[1]
    plain, compact = CpuCompute(), CompressedCompute()
    exact = plain.scores(fields, target, queries, n, CONFIG.threshold)
    got = compact.scores(fields, target, queries, n, CONFIG.threshold)
    above = exact >= CONFIG.threshold
    copy = compact._mirrors[target][1]
    return {"queries": QUERIES,
            "float32_ms": median_ms(
                lambda _: plain.scores(fields, target, queries, n, CONFIG.threshold), range(5)),
            "int8_ms": median_ms(
                lambda _: compact.scores(fields, target, queries, n, CONFIG.threshold), range(5)),
            "float32_bytes_per_vector": 4 * DIM,
            "int8_bytes_per_vector": sum(part.nbytes for part in copy) / n,
            "share_above_threshold": float(above.mean()),
            "max_difference_above_threshold": float(np.abs(got[above] - exact[above]).max()),
            "lost_matches": int((got[above] < CONFIG.threshold - 1e-5).sum())}


def agreement(store, exact, names, rng):
    """Ti le canh that duoc tim lai va ti le ket qua duyet trung voi bang chinh xac."""
    found = wanted = 0
    for r in range(len(CONFIG.relations)):
        for node in range(len(exact.keys)):
            want = exact.table.ids[r, node]
            want = set(want[want >= 0].tolist())
            wanted += len(want)
            found += len(want & set(store.table.ids[r, node].tolist()))
    shares = []
    for seed in rng.choice(len(exact.keys), SEEDS, replace=False).tolist():
        want = {i for i, _ in traverse({seed: 1.0}, exact.neighbors(), CONFIG)}
        if want:
            got = {i for i, _ in traverse({seed: 1.0}, store.neighbors(), CONFIG)}
            shares.append(len(want & got) / len(want))
    return found / wanted, float(np.mean(shares))


def approximate(pool, names, n, noise, exact_compute, rng):
    def records():
        return ((str(i), {name: pool[name][i] for name in names}) for i in range(n))

    exact, exact_s = seconds(
        lambda: EdgeStore.build(CONFIG, DIM, K, records(), compute=exact_compute))
    exact_compute.close()
    rows = [{"n": n, "noise": noise, "method": type(exact_compute).__name__,
             "build_s": exact_s, "edge_recall": 1.0, "traverse_agreement": 1.0}]
    print(json.dumps(rows[-1]), flush=True)
    for probes in PROBES:
        store, built_s = seconds(
            lambda: EdgeStore.build(CONFIG, DIM, K, records(), approximate=Ivf(probes=probes)))
        recall, same = agreement(store, exact, names, rng)
        rows.append({"n": n, "noise": noise, "method": f"ivf probes={probes}", "build_s": built_s,
                     "edge_recall": recall, "traverse_agreement": same})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def durable(pool, names, n):
    """Do tre mot lan ghi co ep xuong dia, va thoi gian mo lai."""
    def vectors(i):
        return {name: pool[name][i] for name in names}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store = DurableStore(folder, CONFIG, DIM, K)
        _, load_s = seconds(lambda: store.load(((str(i), vectors(i)) for i in range(n)),
                                              approximate=Ivf(probes=8)))
        write_ms = median_ms(lambda i: store.upsert(f"new-{i}", vectors(n + i)), range(WRITES))
        read_ms = median_ms(lambda i: store.expand({str(i): 1.0}), range(WRITES))
        _, checkpoint_s = seconds(store.checkpoint)
        for i in range(WRITES):
            store.upsert(f"tail-{i}", vectors(n + i))
        store._release()      # nhu tien trinh chet: lan mo sau phai chay lai WRITES thao tac
        store, reopen_s = seconds(lambda: DurableStore(folder, CONFIG, DIM, K))
        row = {"n": n, "load_s": load_s, "upsert_ms": write_ms, "expand_ms": read_ms,
               "checkpoint_s": checkpoint_s, "reopen_replaying_writes_s": reopen_s,
               "replayed": WRITES, "records": len(store),
               "disk_bytes": sum(os.path.getsize(os.path.join(base, name))
                                 for base, _, files in os.walk(folder) for name in files
                                 if name != "lock")}
        store.close()
    print(json.dumps(row), flush=True)
    return row


def main():
    kept_full_speed = prefer_performance()
    names =sorted({name for relation in CONFIG.relations for name in relation})
    try:
        exact_compute = GpuCompute()
    except (ImportError, OSError, RuntimeError):
        exact_compute = CpuCompute()
    report = {"machine": {"processor": platform.processor(), "python": platform.python_version(),
                          "numpy": np.__version__, "system": platform.platform(),
                          "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS", "default"),
                          "full_speed_requested": kept_full_speed},
              "dim": DIM, "k": K, "seed": 7, "compressed": [], "approximate": [], "durable": []}
    path = os.path.join(ROOT, "results", "scale.json")

    def save():
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)

    for noise in NOISES:
        for n in SIZES:
            rng = np.random.default_rng(7)
            pool = make(names, n + WRITES, DIM, rng, noise=noise)
            if noise == NOISES[0]:
                report["compressed"].append({"n": n, **compressed_scores(pool, names, n)})
                print(json.dumps(report["compressed"][-1]), flush=True)
                report["durable"].append(durable(pool, names, n))
                save()
            report["approximate"] += approximate(pool, names, n, noise, exact_compute, rng)
            save()


if __name__ == "__main__":
    main()
