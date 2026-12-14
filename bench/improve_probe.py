"""Do thu hai huong cai tien truoc khi lam that: (1) dung bang gan dung roi va canh sot bang cach xet
lang gieng cua lang gieng; (2) thoi gian sua mot ban ghi chia ra phan go ban cu va phan chen ban moi.

Chay: python bench/improve_probe.py --data <thu muc co base.npy> [--count 100000]
base.npy: float32 da chuan hoa do dai 1. Chi do trong RAM, khong ghi tep.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from scale_1m_bench import CONFIG, K, table_recall  # noqa: E402

from syngraph import EdgeStore, Ivf  # noqa: E402

SAMPLE, UPDATES = 200, 30


def refine(data, ids):
    """Moi ban ghi xet them: lang gieng, lang gieng cua lang gieng va nhung ai dang tro toi no."""
    count = len(ids)
    source, target = np.repeat(np.arange(count), K), ids.ravel()
    source, target = source[target >= 0], target[target >= 0]
    order = np.argsort(target, kind="stable")
    bounds = np.searchsorted(target[order], np.arange(count + 1))
    out = np.full_like(ids, -1)
    for node in range(count):
        back = source[order[bounds[node]:bounds[node + 1]]][:4 * K]
        near = np.concatenate((ids[node][ids[node] >= 0], back))
        candidates = np.unique(np.concatenate((near, ids[near].ravel())))
        candidates = candidates[(candidates >= 0) & (candidates != node)]
        scores = data[candidates] @ data[node]
        good = scores >= CONFIG.threshold
        candidates, scores = candidates[good], scores[good]
        best = candidates[np.argsort(-scores, kind="stable")][:K]
        out[node, :len(best)] = best
    return out


def build(data, probes):
    store = EdgeStore(CONFIG, data.shape[1], K, capacity=len(data) + 64)
    records = [(str(i), {"text": vector}) for i, vector in enumerate(data)]
    started = time.perf_counter()
    store.bulk_load(records, Ivf(probes=probes))
    return store, time.perf_counter() - started


def update_cost(store, data, sample):
    """Sua UPDATES ban ghi; do rieng phan go ban cu (gom tinh lai cac danh sach bi cat)."""
    unlink, spent, rescanned = store._unlink, [], []

    def timed_unlink(row):
        holders = np.flatnonzero((store.table.ids[0, :len(store.keys)] == row).any(axis=1))
        rescanned.append(int(store.table.cut[0, holders].sum()))
        started = time.perf_counter()
        unlink(row)
        spent.append(time.perf_counter() - started)

    store._unlink = timed_unlink
    totals = []
    for node in sample[:UPDATES]:
        started = time.perf_counter()
        store.upsert(str(node), {"text": data[(node + 1) % len(data)]})
        totals.append(time.perf_counter() - started)
    total, old = np.array(totals) * 1000, np.array(spent) * 1000
    print(f"update: total mean {total.mean():.0f} ms | remove old mean {old.mean():.0f} ms | "
          f"insert new mean {(total - old).mean():.0f} ms | lists rescanned mean "
          f"{np.mean(rescanned):.1f}, max {max(rescanned)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--count", type=int, default=100_000)
    arguments = parser.parse_args()
    base = np.load(os.path.join(arguments.data, "base.npy"), mmap_mode="r")
    data = np.array(base[:arguments.count], np.float32)
    sample = np.random.default_rng(5).choice(len(data), SAMPLE, replace=False)

    store, seconds = build(data, 8)
    ids = store.table.ids[0, :len(data)].copy()
    print(f"probes=8: build {seconds:.0f} s, "
          f"recall {table_recall(store, sample)['recall']:.3f}", flush=True)
    for turn in (1, 2):
        started = time.perf_counter()
        ids = refine(data, ids)
        print(f"  refine {turn}: +{time.perf_counter() - started:.0f} s, "
              f"recall {table_recall(store, sample, ids)['recall']:.3f}", flush=True)
    update_cost(store, data, sample)

    store, seconds = build(data, 16)
    print(f"probes=16: build {seconds:.0f} s, "
          f"recall {table_recall(store, sample)['recall']:.3f}", flush=True)


if __name__ == "__main__":
    main()
