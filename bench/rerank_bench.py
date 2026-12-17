"""Do phan xep hang lai: fuse (RRF) va diversify (MMR) rieng le, roi trong hybrid_search_many.

Chay: SYNBIT_PATH=... python bench/rerank_bench.py [--out results/rerank.json]
Du lieu sinh ngau nhien, hat giong 7; moi so la trung vi cac lan lap sau 1 lan chay nong.
micro: 3 bang xep hang (vector, tu khoa, nhieu vector) moi bang n dong, chon 10, vector 128/384 chieu.
end-to-end: 100 000 ban ghi 128 chieu co van ban, 64 cau cung luc (1 vector + 4 tu), lay 10, tren card;
'candidates' la so ung vien moi nguon dua vao xep hang lai.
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

from syngraph import ChainConfig, EdgeStore, GpuCompute
from syngraph.hybrid import diversify, fuse

SEED = 7
LIMIT = 10


def timed(function, repeats=7):
    function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(samples), 3)


def unit(rng, count, dim):
    vectors = rng.standard_normal((count, dim)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def bench_micro(candidates=(50, 100, 1000, 5000), dims=(128, 384)):
    rows = []
    for n in candidates:
        rng = np.random.default_rng(SEED)
        rankings = [rng.permutation(4 * n)[:n].tolist() for _ in range(3)]
        merged = fuse(rankings, [1.0, 1.0, 1.0], 60)
        scores = np.array([score for _, score in merged[:n]])
        row = {"candidates": n, "merged": len(merged),
               "fuse_ms": timed(lambda: fuse(rankings, [1.0, 1.0, 1.0], 60))}
        for dim in dims:
            vectors = unit(rng, min(n, len(merged)), dim)
            row[f"diversify_{dim}d_ms"] = timed(lambda: diversify(vectors, scores[:len(vectors)],
                                                                  LIMIT, 0.3))
        rows.append(row)
        print(row, flush=True)
    return rows


def bench_end_to_end(synbit, n=100_000, dim=128, users=64, candidates=(50, 100, 1000)):
    config = ChainConfig(relations=(("a", "a"),), threshold=0.7, hop_decay=0.8, max_hops=3,
                         beam=3, per_node_limit=4, max_results=5)
    words = np.array([f"w{i}" for i in range(50_000)])
    rng = np.random.default_rng(SEED)
    card = GpuCompute(synbit)
    store = EdgeStore(config, dim, 8, capacity=n, compute=card)
    for first in range(0, n, 2000):
        vectors = unit(rng, min(2000, n - first), dim)
        store.upsert_many([(f"r{first + i}", {"a": v}) for i, v in enumerate(vectors)])

    def sentence(length):
        return " ".join(words[(rng.zipf(1.3, length) - 1) % len(words)])

    store.set_texts([(f"r{i}", sentence(30)) for i in range(n)])
    requests = [{"vectors": {"a": unit(rng, 1, dim)[0]}, "text": sentence(4)} for _ in range(users)]
    rows = []
    for pool in candidates:
        row = {"records": n, "users": users, "candidates": pool}
        for name, diversity in (("plain", 0.0), ("diverse", 0.3)):
            row[f"{name}_batch_ms"] = timed(lambda: store.hybrid_search_many(
                requests, LIMIT, candidates=pool, diversity=diversity), 5)
        rows.append(row)
        print(row, flush=True)
    card.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out")
    args = parser.parse_args()
    found = {"micro": bench_micro(), "end_to_end": bench_end_to_end(os.environ.get("SYNBIT_PATH"))}
    if args.out:
        Path(args.out).write_text(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
