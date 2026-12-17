"""Do nhanh: gop N cau MaxSim (32 vector/cau) vao mot luot cham tren card co loi khong.
Chi do chi phi cham (ban gop cho ra mot diem chung), khong phai duong gop da cai dat.
Chay: SYNBIT_PATH=... PYTHONPATH=. python bench/maxsim_group_probe.py"""
import time, numpy as np
from syngraph.compute import GpuCompute
from syngraph.parts import PartStore, NAME
rng = np.random.default_rng(0)
def unit(n, d):
    v = rng.standard_normal((n, d), dtype=np.float32); return v / np.linalg.norm(v, axis=1, keepdims=True)
card = GpuCompute(None)
for docs in (2_000, 20_000):
    parts = PartStore()
    for row in range(docs):
        parts.set(row, unit(32, 128), card)
    used = np.ones(docs, bool); queries = unit(32 * 16, 128)
    parts.search(card, queries[:32], 10, used)
    starts, counts, fields = parts.start[:docs], parts.count[:docs], {NAME: parts.matrix}
    print("block", card.block_for(parts.used))
    for n in (1, 4, 16):
        alone, joined = [], []
        for _ in range(9):
            t = time.perf_counter()
            for i in range(n): card.max_sim(fields, NAME, [queries[32*i:32*i+32]], parts.used, starts, counts)
            alone.append(time.perf_counter() - t)
            t = time.perf_counter()
            card.max_sim(fields, NAME, [queries[:32*n]], parts.used, starts, counts)
            joined.append(time.perf_counter() - t)
        print(docs, n, f"alone {np.median(alone)*1000:.2f} ms  joined {np.median(joined)*1000:.2f} ms")
    card.forget(NAME) if hasattr(card, "forget") else None
