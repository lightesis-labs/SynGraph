"""So voi Redis (Query Engine, tim vector) tren cung du lieu va cung cau hoi di nhieu buoc.

Redis chay trong Docker (anh chinh thuc redis:8). Redis khong co phep "di nhieu buoc" nen buoc di
duoc viet o phia khach: moi lan mo rong mot dinh la mot lan goi KNN (dung cung ham traverse()).
Chay: OPENBLAS_NUM_THREADS=6 python bench/redis_bench.py [so_ban_ghi]
Can: docker, pip install redis. Ket qua: results/redis.json
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import redis

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

from chain_bench import CONFIG, DIM  # noqa: E402
from synthetic import make  # noqa: E402

from syngraph import build_table, live_search, table_neighbors, traverse  # noqa: E402
from syngraph.system import prefer_performance  # noqa: E402

NAMES = ("reasons", "action", "consequences")
PORT, CONTAINER, QUERIES, SEEDS = 16379, "fg-redis-bench", 100, 3
LIMIT = CONFIG.per_node_limit


def start_redis():
    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", CONTAINER, "-p", f"{PORT}:6379", "redis:8",
                    "redis-server", "--save", "", "--appendonly", "no"], check=True, capture_output=True)
    client = redis.Redis(port=PORT)
    for _ in range(50):
        try:
            client.ping()
            return client
        except redis.ConnectionError:
            time.sleep(0.2)
    raise RuntimeError("Redis khong len")


def load(client, fields, n, kind):
    """Mot hash moi ban ghi, 3 truong vector; mot chi muc cho ca ba. Tra ve (giay nap, giay dung chi muc)."""
    client.flushall()
    started = time.perf_counter()
    pipe = client.pipeline(transaction=False)
    for i in range(n):
        pipe.hset(f"r:{i}", mapping={name: fields[name][i].tobytes() for name in NAMES})
        if i % 500 == 499:
            pipe.execute()
    pipe.execute()
    load_s = time.perf_counter() - started
    extra = ["TYPE", "FLOAT32", "DIM", DIM, "DISTANCE_METRIC", "COSINE"]
    if kind == "hnsw":
        extra += ["M", 16, "EF_CONSTRUCTION", 200, "EF_RUNTIME", 100]
    spec = []
    for name in NAMES:
        spec += [name, "VECTOR", kind.upper(), len(extra), *extra]
    started = time.perf_counter()
    client.execute_command("FT.CREATE", "idx", "ON", "HASH", "PREFIX", 1, "r:", "SCHEMA", *spec)
    while True:
        info = client.execute_command("FT.INFO", "idx")
        if not isinstance(info, dict):
            info = dict(zip(info[::2], info[1::2]))
        d = {(k.decode() if isinstance(k, bytes) else k): v for k, v in info.items()}
        if float(d.get("percent_indexed", 1)) >= 1 and int(d.get("indexing", 0)) == 0:
            if int(d["num_docs"]) != n or int(d.get("hash_indexing_failures", 0)):
                raise RuntimeError(f"chi muc khong du: {d['num_docs']}/{n}, loi {d.get('hash_indexing_failures')}")
            break
        time.sleep(0.5)
    return load_s, time.perf_counter() - started


def knn(client, field, vector, k):
    """[(id, cosine)] gan nhat truoc."""
    reply = client.execute_command(
        "FT.SEARCH", "idx", f"*=>[KNN {k} @{field} $v AS d]", "PARAMS", 2, "v", vector.tobytes(),
        "SORTBY", "d", "RETURN", 1, "d", "DIALECT", 2, "LIMIT", 0, k)
    return [(int(row[b"id"].split(b":")[1]), 1.0 - float(row[b"extra_attributes"][b"d"]))
            for row in reply[b"results"]]


def redis_neighbors(client, fields, calls):
    def neighbors(node, r):
        calls[0] += 1
        query, target = CONFIG.relations[r]
        got = [(i, s) for i, s in knn(client, target, fields[query][node], LIMIT + 1)
               if i != node and s >= CONFIG.threshold]
        return got[:LIMIT]
    return neighbors


def memory_mb(client):
    return client.info("memory")["used_memory"] / 1e6


def main():
    prefer_performance()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    rng = np.random.default_rng(7)
    fields = make(NAMES, n, DIM, rng)
    queries = [{int(s): 1.0 for s in rng.choice(n, SEEDS, replace=False)} for _ in range(QUERIES)]
    # Chuan: quet song bang NumPy (CPU) va bang tinh san cua synGraph.
    allowed = np.ones(n, bool)
    want = [traverse(q, lambda node, r: live_search(fields, CONFIG.relations[r], node, allowed, CONFIG),
                     CONFIG) for q in queries]
    started = time.perf_counter()
    table = build_table(fields, CONFIG, 16)
    build_s = time.perf_counter() - started
    fast = table_neighbors(table, fields, allowed, CONFIG)
    traverse(queries[0], fast, CONFIG)
    started = time.perf_counter()
    got = [traverse(q, fast, CONFIG) for q in queries]
    table_ms = (time.perf_counter() - started) * 1000 / QUERIES
    report = {"records": n, "dim": DIM, "queries": QUERIES, "syngraph": {
        "build_table_s": build_s, "traverse_ms": table_ms,
        "same_set_as_scan": sum(sorted(i for i, _ in a) == sorted(i for i, _ in b)
                                for a, b in zip(want, got))}, "redis": {}}
    print(json.dumps(report["syngraph"]), flush=True)

    client = start_redis()
    try:
        report["redis_version"] = client.info("server")["redis_version"]
        for kind in ("flat", "hnsw"):
            load_s, index_s = load(client, fields, n, kind)
            calls = [0]
            neighbors = redis_neighbors(client, fields, calls)
            started = time.perf_counter()
            for _ in range(300):
                client.ping()
            ping_ms = (time.perf_counter() - started) * 1000 / 300   # san cua moi lan goi qua Docker
            # Mot cau KNN don le (top 10) tren truong "reasons".
            probe = [fields["reasons"][int(i)] for i in rng.choice(n, 100, replace=False)]
            knn(client, "reasons", probe[0], 10)
            started = time.perf_counter()
            for v in probe:
                knn(client, "reasons", v, 10)
            knn_ms = (time.perf_counter() - started) * 1000 / len(probe)
            traverse(queries[0], neighbors, CONFIG)
            calls[0] = 0
            client.config_resetstat()
            started = time.perf_counter()
            result = [traverse(q, neighbors, CONFIG) for q in queries]
            walk_ms = (time.perf_counter() - started) * 1000 / QUERIES
            # Thoi gian rieng cua may chu Redis moi lan goi (khong tinh duong truyen Docker).
            server_us = client.info("commandstats")["cmdstat_FT.SEARCH"]["usec_per_call"]
            report["redis"][kind] = {
                "server_ms_per_call": server_us / 1000,
                "server_traverse_ms": server_us / 1000 * calls[0] / QUERIES,
                "ping_ms": ping_ms, "knn_calls_per_traverse": calls[0] / QUERIES,
                "load_s": load_s, "index_s": index_s, "memory_mb": memory_mb(client),
                "knn10_ms": knn_ms, "traverse_ms": walk_ms,
                "same_set_as_scan": sum(sorted(i for i, _ in a) == sorted(i for i, _ in b)
                                        for a, b in zip(want, result))}
            print(kind, json.dumps(report["redis"][kind]), flush=True)
    finally:
        subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    with open(os.path.join(ROOT, "results", "redis.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
