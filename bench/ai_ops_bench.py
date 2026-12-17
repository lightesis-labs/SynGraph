"""Ba thao tac cho ung dung AI, CPU so voi card:
  parts      cham diem nhieu vector moi ban ghi (MaxSim)
  community  chia nhom do thi (Louvain)
  hybrid     tim lai: nghia + tu khoa + bot trung y
  batch      nhieu nguoi hoi cung luc: goi gop mot lan so voi goi tung cau

Chay: SYNBIT_PATH=... python bench/ai_ops_bench.py [parts community hybrid] [--out results/ai_ops.json]
Du lieu sinh ngau nhien, hat giong 7. Moi so la trung vi cua cac lan lap sau 1 lan chay nong.
parts: moi ban ghi 32 vector 128 chieu, cau hoi 32 vector, lay 10. community: do thi cai san nhom
50 nut, moi nut 8 canh trong nhom, 10% canh them noi ngau nhien. hybrid: vector 128 chieu, van ban
30 tu rut tu 50 000 tu theo phan bo Zipf, cau hoi 4 tu.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from syngraph import ChainConfig, CpuCompute, EdgeStore, GpuCompute
from syngraph.community import louvain, modularity, Level
from syngraph.parts import PartStore

SEED = 7


def timed(function, repeats=5):
    function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        samples.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(samples), 2), result


def unit(rng, n, dim):
    v = rng.standard_normal((n, dim), np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def bench_parts(synbit, sizes=(10_000, 100_000), per_record=32, dim=128, limit=10):
    rows = []
    for n in sizes:
        rng = np.random.default_rng(SEED)
        parts, card = PartStore(), GpuCompute(synbit)
        host = CpuCompute()
        for row in range(n):
            parts.set(row, unit(rng, per_record, dim), host)
        used, query = np.ones(n, bool), unit(rng, 32, dim)
        cpu_ms, want = timed(lambda: parts.search(host, query, limit, used))
        start = time.perf_counter()
        parts.search(card, query, limit, used)
        first_ms = round((time.perf_counter() - start) * 1000, 1)
        card_ms, got = timed(lambda: parts.search(card, query, limit, used))
        rows.append({"records": n, "vectors": n * per_record,
                     "gigabytes": round(n * per_record * dim * 4 / 1e9, 2),
                     "cpu_ms": cpu_ms, "card_ms": card_ms, "card_first_ms": first_ms,
                     "same_top": bool(np.array_equal(want[0], got[0])),
                     "max_score_gap": float(np.abs(want[1] - got[1]).max())})
        print(rows[-1], flush=True)
        card.close()
    return rows


def planted(n, rng, size=50, degree=8, noise=0.1):
    group = rng.permutation(n) // size
    order = np.argsort(group, kind="stable")
    src = np.repeat(order, degree)
    start = np.repeat(np.arange(n) // size * size, degree)
    dst = order[np.minimum(start + rng.integers(0, size, n * degree), n - 1)]
    far = int(noise * n * degree)
    src = np.concatenate((src, rng.integers(0, n, far)))
    dst = np.concatenate((dst, rng.integers(0, n, far)))
    keep = src != dst
    return src[keep], dst[keep], np.ones(int(keep.sum()), np.float32), group


def bench_community(synbit, sizes=(10_000, 100_000, 1_000_000)):
    rows = []
    config = ChainConfig(relations=(("a", "a"),), threshold=0.7, hop_decay=0.8, max_hops=3,
                         beam=3, per_node_limit=4, max_results=5)
    for n in sizes:
        src, dst, weight, group = planted(n, np.random.default_rng(SEED))
        card = GpuCompute(synbit)
        store = EdgeStore(config, 4, 4, compute=card)
        louvain(n, src, dst, weight, engine="kernel", store=store, kernel_edges=0)     # chay nong
        repeats = 3 if n < 1_000_000 else 1
        row = {"nodes": n, "edges": len(src)}
        for name, options in (("cpu", {}), ("card", {"engine": "kernel", "store": store,
                                                      "kernel_edges": 0})):
            samples = []
            for _ in range(repeats):
                start = time.perf_counter()
                found = louvain(n, src, dst, weight, **options)
                samples.append((time.perf_counter() - start) * 1000)
            row[f"{name}_ms"] = round(statistics.median(samples), 1)
            row[f"{name}_groups"] = int(found[0].max()) + 1
            row[f"{name}_modularity"] = round(found[1], 5)
            row[f"{name}_labels"] = found[0]
        row["same_labels"] = bool(np.array_equal(row.pop("cpu_labels"), row.pop("card_labels")))
        quantized = np.full(len(src), 1024.0)
        level = Level(n, np.concatenate((src, dst)), np.concatenate((dst, src)),
                      np.concatenate((quantized, quantized)))
        row["planted_modularity"] = round(modularity(level, group.astype(np.int64),
                                                     int(level.degree.sum()), 1.0), 5)
        rows.append(row)
        print(row, flush=True)
        card.close()
    return rows


def bench_hybrid(synbit, sizes=(10_000, 100_000), dim=128, batch=2000):
    rows = []
    config = ChainConfig(relations=(("a", "a"),), threshold=0.7, hop_decay=0.8, max_hops=3,
                         beam=3, per_node_limit=4, max_results=5)
    words = np.array([f"w{i}" for i in range(50_000)])
    for n in sizes:
        rng = np.random.default_rng(SEED)
        card = GpuCompute(synbit)
        store = EdgeStore(config, dim, 8, capacity=n, compute=card)
        for first in range(0, n, batch):
            vectors = unit(rng, min(batch, n - first), dim)
            store.upsert_many([(f"r{first + i}", {"a": v}) for i, v in enumerate(vectors)])

        def sentence(length):
            return " ".join(words[(rng.zipf(1.3, length) - 1) % len(words)])

        start = time.perf_counter()
        store.set_texts([(f"r{i}", sentence(30)) for i in range(n)])
        index_s = round(time.perf_counter() - start, 1)
        query, text = unit(rng, 1, dim)[0], sentence(4)
        row = {"records": n, "text_index_s": index_s}
        for name, options in (("vector", {"vectors": {"a": query}}), ("text", {"text": text}),
                              ("both", {"vectors": {"a": query}, "text": text}),
                              ("both_diverse", {"vectors": {"a": query}, "text": text,
                                                "diversity": 0.3})):
            row[f"{name}_ms"] = timed(lambda: store.hybrid_search(10, **options), 9)[0]
        row["filtered_text_ms"] = timed(lambda: store.hybrid_search(
            10, text=text, allowed_keys=[f"r{i}" for i in range(0, n, 2)]), 3)[0]
        rows.append(row)
        print(row, flush=True)
        card.close()
    return rows


def bench_batch(synbit, sizes=(10_000, 100_000), dim=128, users=64, batch=2000):
    """Nhieu nguoi hoi cung luc: hybrid_search_many / search_parts_many mot lan so voi goi tung cau.
    Moi cau: 1 vector + 4 tu (+ 8 vector phu cho MaxSim, moi ban ghi 8 vector phu). Kiem ket qua
    giong het tung bit."""
    rows = []
    config = ChainConfig(relations=(("a", "a"),), threshold=0.7, hop_decay=0.8, max_hops=3,
                         beam=3, per_node_limit=4, max_results=5)
    words = np.array([f"w{i}" for i in range(50_000)])
    for n in sizes:
        for device in ("cpu", "card"):
            rng = np.random.default_rng(SEED)
            compute = CpuCompute() if device == "cpu" else GpuCompute(synbit)
            store = EdgeStore(config, dim, 8, capacity=n, compute=compute)
            for first in range(0, n, batch):
                vectors = unit(rng, min(batch, n - first), dim)
                store.upsert_many([(f"r{first + i}", {"a": v}) for i, v in enumerate(vectors)])

            def sentence(length):
                return " ".join(words[(rng.zipf(1.3, length) - 1) % len(words)])

            store.set_texts([(f"r{i}", sentence(30)) for i in range(n)])
            store.set_parts_many((f"r{i}", unit(rng, 8, dim)) for i in range(n))
            asks = [{"vectors": {"a": unit(rng, 1, dim)[0]}, "text": sentence(4),
                     "parts": unit(rng, 8, dim)} for _ in range(users)]
            row = {"records": n, "device": device, "users": users}
            for name, keys in (("hybrid", ("vectors", "text")), ("hybrid_parts",
                                                               ("vectors", "text", "parts"))):
                requests = [{key: ask[key] for key in keys} for ask in asks]
                one_ms, want = timed(lambda: [store.hybrid_search(10, **r) for r in requests], 3)
                many_ms, got = timed(lambda: store.hybrid_search_many(requests, 10), 3)
                row[f"{name}_each_ms"], row[f"{name}_batch_ms"] = one_ms, many_ms
                row[f"{name}_speedup"] = round(one_ms / many_ms, 2)
                row[f"{name}_identical"] = want == got
            sets = [ask["parts"] for ask in asks]
            one_ms, want = timed(lambda: [store.search_parts(q, 10) for q in sets], 3)
            many_ms, got = timed(lambda: store.search_parts_many(sets, 10), 3)
            row.update(parts_each_ms=one_ms, parts_batch_ms=many_ms,
                       parts_speedup=round(one_ms / many_ms, 2), parts_identical=want == got)
            rows.append(row)
            print(row, flush=True)
            if device == "card":
                compute.close()
    return rows


def keep_full_speed():
    """Windows tu ha xung tien trinh chay nen sau vai giay (EcoQoS), so do se cham gia: tat di."""
    if os.name != "nt":
        return
    import ctypes as C
    from ctypes import wintypes as W
    kernel32 = C.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = W.HANDLE
    kernel32.SetProcessInformation.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD]
    state = (W.ULONG * 3)(1, 1, 0)          # phien ban 1, dieu khien toc do chay, khong bop
    kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4, C.byref(state), C.sizeof(state))


def main():
    keep_full_speed()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("which", nargs="*")
    parser.add_argument("--out")
    args = parser.parse_args()
    benches = {"parts": bench_parts, "community": bench_community, "hybrid": bench_hybrid,
               "batch": bench_batch}
    synbit = os.environ.get("SYNBIT_PATH")
    found = {name: benches[name](synbit) for name in (args.which or benches)}
    if args.out:
        path = Path(args.out)
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**old, **found}, indent=1))


if __name__ == "__main__":
    main()
