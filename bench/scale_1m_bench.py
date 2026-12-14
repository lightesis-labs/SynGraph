"""synGraph o quy mo lon tren vector that: nap, bang canh gan dung, tim chinh xac va gan dung,
duyet, ghi them, mo lai.

Chay: python bench/scale_1m_bench.py --data <thu muc co base.npy, queries.npy, published_neighbors.npy>
      --store <thu muc tam chua kho, se bi xoa> [--count 1000000] [--cuda]
Ghi results/scale_1m.json (ghi dan sau moi chang). base.npy: float32 da chuan hoa do dai 1.
"""
import argparse
import dataclasses
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from syngraph import ChainConfig, DurableStore, GpuCompute, Ivf  # noqa: E402

# Embedding Cohere: hon 60% cap ngau nhien co cosine >= 0,7, nen nguong phai cao.
CONFIG = ChainConfig(relations=(("text", "text"),), threshold=0.8, hop_decay=0.8, max_hops=2,
                     beam=8, per_node_limit=8, max_results=20)
K = 16
BUILD = Ivf(probes=8)
PROBES = (1, 4, 8, 16, 32, 64)


def timed(action):
    started = time.perf_counter()
    result = action()
    return time.perf_counter() - started, result


def milliseconds(action, items):
    """(trung vi, phan vi 95) thoi gian mot lan goi, don vi ms."""
    times = [timed(lambda: action(item))[0] * 1000 for item in items]
    return {"median_ms": round(float(np.median(times)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3), "calls": len(times)}


def recall(store, queries, truth, **options):
    found = sum(len({key for key, _ in store.search(q, "text", 10, 0.01, **options)}
                    & {str(i) for i in row}) for q, row in zip(queries, truth))
    return round(found / truth.size, 4)


def table_recall(store, sample, ids=None):
    """Phan canh that (top K dat nguong, quet toan bo) co mat trong bang dung gan dung cua EdgeStore
    (hoac trong bang 'ids' dua vao)."""
    matrix, threshold = store.fields["text"], store.config.threshold
    used = store._used()
    ids = store.table.ids[0] if ids is None else ids
    found = total = 0
    for node in sample.tolist():
        scores = matrix[:len(used)] @ matrix[node]
        hit = np.flatnonzero((scores >= threshold) & used)
        hit = hit[hit != node]
        top = hit[np.argsort(-scores[hit], kind="stable")][:K]
        total += len(top)
        found += len(np.intersect1d(top, ids[node]))
    return {"recall": round(found / max(total, 1), 4), "edges_checked": total,
            "sampled_records": len(sample)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--store", required=True, help="empty or missing folder; removed afterwards")
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--cuda", action="store_true", help="also measure with GpuCompute")
    parser.add_argument("--threshold", type=float, default=CONFIG.threshold,
                        help="edge threshold; choose it for the embedding model")
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "scale_1m.json"))
    arguments = parser.parse_args()
    config = dataclasses.replace(CONFIG, threshold=arguments.threshold)
    if os.path.exists(arguments.store) and os.listdir(arguments.store):
        parser.error("--store must be empty: it is deleted at the end")

    base = np.load(os.path.join(arguments.data, "base.npy"), mmap_mode="r")[:arguments.count]
    queries = np.load(os.path.join(arguments.data, "queries.npy"))
    count, dim = base.shape
    report = {"count": count, "dim": dim, "k": K, "threshold": config.threshold,
              "build": {"probes": BUILD.probes, "lists": "sqrt(n)", "seed": BUILD.seed},
              "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
              "started": time.strftime("%Y-%m-%d %H:%M")}

    def save(name, value):
        report[name] = value
        print(name, json.dumps(value), flush=True)
        with open(arguments.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)

    rng = np.random.default_rng(5)
    picked = rng.choice(count, 100, replace=False)
    try:
        store = DurableStore(arguments.store, config, dim, K)
        seconds, _ = timed(lambda: store.load(
            [(str(i), {"text": base[i]}) for i in range(count)], approximate=BUILD))
        save("load_and_build_s", round(seconds, 1))
        table = store._store.table
        save("table", {"bytes": table.ids.nbytes + table.sims.nbytes + table.cut.nbytes,
                       "vector_bytes": 4 * count * dim,
                       "mean_edges": round(float((table.ids[0, :count] >= 0).sum()) / count, 2),
                       "cut_lists": round(float(table.cut[0, :count].mean()), 3)})
        save("table_vs_full_scan", table_recall(store._store, picked))

        if count == 1_000_000:      # dap an cong bo chi dung cho tron bo 1 trieu
            truth = np.load(os.path.join(arguments.data, "published_neighbors.npy"))[:, :10]
        else:
            truth = np.stack([np.argsort(-(base @ q), kind="stable")[:10] for q in queries[:200]])
        asked = queries[:len(truth)]
        save("exact_search_cpu", milliseconds(
            lambda q: store.search(q, "text", 10, 0.01), asked[:50]))
        seconds, info = timed(lambda: store.build_index("text", Ivf()))
        save("index_build_s", round(seconds, 1))
        save("index", info)
        save("approximate_search", {str(probes): {
            "recall_at_10": recall(store, asked, truth, probes=probes),
            **milliseconds(lambda q: store.search(q, "text", 10, 0.01, probes=probes),
                           asked[:200])} for probes in PROBES})

        seeds = [str(i) for i in picked]
        save("expand", milliseconds(lambda key: store.expand({key: 1.0}), seeds))
        save("expand_with_paths", milliseconds(
            lambda key: store.expand({key: 1.0}, paths=True), seeds))
        save("expand_results_mean",
             round(float(np.mean([len(store.expand({key: 1.0})) for key in seeds])), 1))
        updates = picked[:10].tolist()
        save("update_record_cpu", milliseconds(
            lambda i: store.upsert(str(i), {"text": base[(i + 1) % count]}), updates))
        save("add_link", milliseconds(
            lambda i: store.link(str(i), str((i + 7) % count), "next"), updates))
        save("first_page_of_keys", milliseconds(lambda _: store.list_keys(limit=1000), range(3)))
        save("close_s", round(timed(store.close)[0], 1))
        seconds, store = timed(lambda: DurableStore(arguments.store, config, dim, K))
        save("reopen_s", round(seconds, 1))
        store.close()

        if arguments.cuda:
            try:
                store = DurableStore(arguments.store, config, dim, K, compute=GpuCompute())
                save("cuda_warm_s", round(timed(store.warm)[0], 1))
                save("exact_search_cuda", milliseconds(
                    lambda q: store.search(q, "text", 10, 0.01), asked[:100]))
                save("exact_search_cuda_recall", recall(store, asked[:200], truth[:200]))
                save("update_record_cuda", milliseconds(
                    lambda i: store.upsert(str(i), {"text": base[i]}), updates))
                store.close()
            except (ImportError, OSError, RuntimeError) as error:
                save("cuda_error", str(error))
    finally:
        shutil.rmtree(arguments.store, ignore_errors=True)


if __name__ == "__main__":
    main()
