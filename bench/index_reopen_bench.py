"""Mo lai kho: tong thoi gian mo them chi muc da luu so voi dung chi muc tu dau (ensure_index).

Chay: python bench/index_reopen_bench.py [--counts 100000 200000] [--dim 128]
Du lieu gia lap (seed co dinh), mot truong vector. Ghi results/index_reopen.json. Thoi gian tinh bang
giay, trung vi cua 3 lan mo.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from syngraph import ChainConfig, DurableStore, Ivf  # noqa: E402

CONFIG = ChainConfig(relations=(("c", "c"),), threshold=0.99, hop_decay=0.8, max_hops=1, beam=1,
                     per_node_limit=1, max_results=1)
SETTINGS = Ivf()
REPEAT = 3


def vectors(count, dim):
    rng = np.random.default_rng(7)
    data = rng.standard_normal((count, dim)).astype(np.float32)
    return data / np.linalg.norm(data, axis=1, keepdims=True)


def timed(function):
    start = time.perf_counter()
    result = function()
    return time.perf_counter() - start, result


def measure(count, dim):
    data = vectors(count, dim)
    folder = tempfile.mkdtemp()
    try:
        path = os.path.join(folder, "store")
        with DurableStore(path, CONFIG, dim, 4) as store:
            store.load([(f"k{i}", {"c": data[i]}) for i in range(count)], approximate=Ivf())
            build_s, _ = timed(lambda: store.ensure_index("c", SETTINGS))
        plain, opened, restored = [], [], []
        for _ in range(REPEAT):
            plain.append(timed(lambda: _reopen(path, dim, ensure=False))[0])
            seconds, info = timed(lambda: _reopen(path, dim, ensure=True))
            opened.append(seconds)
            restored.append(info)
        return {"records": count, "build_s": round(build_s, 2),
                "reopen_no_index_s": round(float(np.median(plain)), 2),
                "reopen_with_saved_index_s": round(float(np.median(opened)), 2),
                "restored": all(restored)}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _reopen(path, dim, ensure):
    """Mo kho (co the kem chi muc); tra ve True neu chi muc doc lai tu ban luu."""
    with DurableStore(path, CONFIG, dim, 4) as store:
        return store.ensure_index("c", SETTINGS)["restored"] if ensure else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--counts", type=int, nargs="+", default=[100000, 200000])
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "index_reopen.json"))
    args = parser.parse_args()
    rows = []
    for count in args.counts:
        rows.append(measure(count, args.dim))
        print(rows[-1], flush=True)
    with open(args.out, "w", encoding="utf-8") as file:
        json.dump({"dim": args.dim, "rows": rows}, file, indent=1)


if __name__ == "__main__":
    main()
