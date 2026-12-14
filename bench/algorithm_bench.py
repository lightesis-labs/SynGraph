"""Thuat toan rieng: suy giam theo thoi gian + diem tich trong tren vector cua kho, CPU so voi card.

Chay: OPENBLAS_NUM_THREADS=6 SYNBIT_PATH=... python bench/algorithm_bench.py [so_ban_ghi] [chieu]
Moi buoc: mot lan chay kernel dot + mot lan chay kernel suy giam tren State nam san tren noi tinh.
Thoi gian: trung vi/nho nhat/lon nhat cua 15 lan chay (khong tinh khoi dong, nap vector len card).
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chain_bench import CONFIG
from synthetic import make

from syngraph import (
    Algorithm,
    CpuCompute,
    Dim,
    EdgeStore,
    Field,
    GpuCompute,
    Live,
    Rows,
    Stride,
)
from syngraph.system import prefer_performance

DOTS = """def dots(t: index, v: f32s, q: f32s, out: f32s, dim: i32, stride: i32, rows: i32):
    if t < rows:
        s = 0.0
        i = 0
        while i < dim:
            s += v[i * stride + t] * q[i]
            i += 1
        out[t] = s
"""
BOOST = """def boost(t: index, act: f32s, score: f32s, live: i32s, factor: f32, rows: i32):
    if t < rows:
        if live[t] == 1:
            act[t] = act[t] * factor + score[t]
"""


def timed(function, repeats=15):
    function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append((time.perf_counter() - start) * 1000)
    return {"median": statistics.median(samples), "min": min(samples), "max": max(samples)}


def measure(compute, pool, names, query, dim, rows, algorithms):
    """Chay hai kernel tren mot kho; tra ve (thoi gian, trang thai kich hoat cuoi)."""
    dots, boost = algorithms
    # Do thuat toan rieng khong dung bang canh, nap thang vector de khoi dung bang canh O(n^2).
    store = EdgeStore(CONFIG, dim, 4, capacity=rows, compute=compute)
    for field in names:
        store.fields[field][:] = pool[field]
    store.keys, store.alive[:] = [str(i) for i in range(rows)], True
    act = store.hot_state("f32", store.alive.size)
    score = store.hot_state("f32", store.alive.size)

    def step():
        store.run(dots, rows, [Dim(), Stride(names[0]), Rows()], [Field(names[0]), query, score])
        store.run(boost, rows, [0.9, Rows()], [act, score, Live()])

    return timed(step), act.read()[:rows]


def main():
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    dim = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    prefer_performance()
    names = sorted({name for pair in CONFIG.relations for name in pair})
    pool = make(names, rows, dim, np.random.default_rng(7))
    query = np.random.default_rng(8).standard_normal(dim).astype(np.float32)
    algorithms = (Algorithm(DOTS), Algorithm(BOOST))
    report = {"rows": rows, "dim": dim, "ms": {}}
    reference = None
    for compute in (CpuCompute(), GpuCompute()):
        try:
            report["ms"][type(compute).__name__], got = measure(
                compute, pool, names, query, dim, rows, algorithms)
        finally:
            compute.close()
        if reference is None:
            reference = got
        else:
            report["same_as_cpu"] = bool(np.array_equal(got, reference))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
