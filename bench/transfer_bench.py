"""Do phan chep qua lai cua duong tinh diem tren card: tach mot lan scores() thanh cac buoc.

Cac buoc (lap lai dung nhung gi GpuCompute.scores lam): dua cau hoi len, chay nhan tinh,
keo ma tran diem ve, roi CPU loc nguong + chon top-K.
Chay: OPENBLAS_NUM_THREADS=6 SYNBIT_PATH=... python bench/transfer_bench.py [so_ban_ghi ...]
Ket qua: results/transfer.json
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from syngraph import CpuCompute, GpuCompute  # noqa: E402
from syngraph.system import prefer_performance  # noqa: E402

DIM, TOP, FLOOR, REPEAT = 1024, 16, 0.5, 7


def unit(rng, rows):
    m = rng.standard_normal((rows, DIM)).astype(np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def median_ms(fn):
    times = []
    for _ in range(REPEAT):
        started = time.perf_counter()
        fn()
        times.append((time.perf_counter() - started) * 1000)
    return sorted(times)[len(times) // 2]


def select(scores):
    """Viec CPU phai lam sau khi co ma tran diem: loc nguong + top-K moi dong."""
    k = min(TOP, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    return part, np.take_along_axis(scores, part, axis=1) >= FLOOR


def measure(gpu, cpu, count, batch_size, rng):
    # Cum 20 ban ghi gan nhau: moi cau hoi co khoang 20 muc dat nguong, giong du lieu that.
    centres = unit(rng, -(-count // 20))
    matrix = centres[np.arange(count) // 20] + 0.5 * unit(rng, count)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    fields = {"f": matrix}
    queries = matrix[rng.choice(count, batch_size, replace=False)].copy()
    gpu.scores(fields, "f", queries, count, FLOOR)   # lam am + dong bo guong
    gpu.scores(fields, "f", queries, count, FLOOR)
    gpu._bind()
    vectors = gpu._sync("f", matrix)
    capacity = matrix.shape[0]
    padded = -(-batch_size // gpu.width) * gpu.width
    batch = np.zeros((padded, DIM), np.float32)
    batch[:batch_size] = queries
    q = gpu._temporary("q", batch.nbytes)
    out = gpu._temporary("out", 4 * padded * count)
    unused = gpu._temporary("unused", 4 * count)

    def upload():
        q.upload(batch)

    def compute():
        gpu._score.reset_status()
        for base in range(0, padded, gpu.width):
            gpu._score.launch(count, unused, [DIM, capacity, count, base],
                              [(vectors, matrix.size), (q, batch.size), (out, padded * count)])
        gpu._score.check()

    def download():
        return out.download(batch_size * count, np.float32).reshape(batch_size, count)

    upload()
    compute()
    scores = download()
    row = {
        "records": count, "queries": batch_size,
        "upload_ms": median_ms(upload),
        "compute_ms": median_ms(compute),
        "download_ms": median_ms(download),
        "select_ms": median_ms(lambda: select(scores)),
        "whole_gpu_ms": median_ms(lambda: gpu.scores(fields, "f", queries, count, FLOOR)),
        "whole_cpu_ms": median_ms(lambda: cpu.scores(fields, "f", queries, count, FLOOR)),
        "download_mb": batch_size * count * 4 / 1e6,
    }
    # Duong moi: loc nguong tren card, chi keo ve cac muc dat nguong (thay cho keo ma tran + CPU loc).
    gpu_hits = gpu.hits(fields, "f", queries, count, FLOOR)
    cpu_hits = cpu.hits(fields, "f", queries, count, FLOOR)
    row["hits_per_query"] = float(np.mean([len(i) for i, _ in cpu_hits]))
    row["hits_on_card_ms"] = median_ms(lambda: gpu.hits(fields, "f", queries, count, FLOOR))
    row["old_path_ms"] = row["whole_gpu_ms"] + row["select_ms"]
    row["hits_match"] = all(
        np.array_equal(np.sort(a[0]), np.sort(b[0])) for a, b in zip(gpu_hits, cpu_hits))
    # Kiem tra dung: diem >= nguong phai khop ban CPU.
    a, b = gpu.scores(fields, "f", queries, count, FLOOR), cpu.scores(fields, "f", queries, count, FLOOR)
    row["max_diff_above_floor"] = float(np.abs(np.where(b >= FLOOR, a - b, 0)).max())
    gpu.close()
    return row


def main():
    prefer_performance()
    sizes = [int(x) for x in sys.argv[1:]] or [20000, 100000]
    rows = []
    for count in sizes:
        for batch_size in (1, 32, 256):
            gpu, cpu = GpuCompute(), CpuCompute()
            row = measure(gpu, cpu, count, batch_size, np.random.default_rng(7))
            rows.append(row)
            print(json.dumps({k: round(v, 3) for k, v in row.items()}), flush=True)
    path = os.path.join(ROOT, "results", "transfer.json")
    with open(path, "w") as handle:
        json.dump({"dim": DIM, "top": TOP, "repeat": REPEAT, "rows": rows}, handle, indent=1)


if __name__ == "__main__":
    main()
