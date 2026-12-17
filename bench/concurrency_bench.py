"""Thong luong va do tre cua may chu khi N nguoi goi cung luc.

May chu chay o tien trinh rieng tren may nay; nguoi goi chia ra nhieu tien trinh (de phia goi khong
bi mot khoa GIL chan), moi nguoi mot luong voi mot ket noi giu nguyen.
Chay: python bench/concurrency_bench.py [--records 20000] [--seconds 5] [--clients 1 4 16 64]
In bang va ghi results/concurrency.json.

Nguyen nhan cau cham: may chu gui dau Server-Timing (cho luong kho, tinh, ca thoi gian trong may
chu, co nhom). Voi 1% cau cham nhat, bang tach thoi gian ra: xep hang / tinh / phan con lai trong
may chu (doc JSON, ma hoa) / ngoai may chu (mang, lich chay luong ben goi).
--rate R: kieu "vong mo" (open loop): yeu cau den theo phan bo Poisson, tong R cau/giay, do tre tinh
tu luc LE RA phai gui. Kieu vong kin mac dinh (gui cau sau khi cau truoc xong) giau mat thoi gian
xep hang vi nguoi goi tu cham lai khi may chu cham (coordinated omission).
"""
import argparse
import http.client
import json
import multiprocessing
import os
import platform
import socket
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

from synthetic import make  # noqa: E402

from syngraph import ChainConfig, DurableStore  # noqa: E402
from syngraph.system import prefer_performance  # noqa: E402

DIM, K, BATCH, SEED = 384, 16, 100, 0
CONFIG = {"dim": DIM, "k": K, "relations": [["cause", "effect"]], "threshold": 0.7,
          "hop_decay": 0.8, "max_hops": 2, "beam": 8, "per_node_limit": 8, "max_results": 20}
HOST = "127.0.0.1"
# ten -> (phan yeu cau la ghi, kieu doc, kieu ghi)
WORKLOADS = {"expand": (0.0, "expand", None), "search": (0.0, "search", None),
             "write": (1.0, None, "put"), "batch": (1.0, None, "batch"),
             "mixed": (0.1, "expand", "put"),
             # tim lai: 1 vector + 4 tu (BM25); ban "mixed" xen 10% ghi
             "hybrid": (0.0, "hybrid", None), "hybrid_mixed": (0.1, "hybrid", "put")}
# Tu theo luat Zipf (vai tu rat hay gap, phan lon hiem) nhu van ban that; moi ban ghi 30 tu.
WORDS, TEXT_LENGTH, QUERY_WORDS = 50_000, 30, 4


def sentence(rng, length):
    return " ".join(f"w{(int(i) - 1) % WORDS}" for i in rng.zipf(1.3, length))


def build(folder, records):
    """Kho nen: nap mot luot roi chup, may chu chi viec mo."""
    fields = make(("cause", "effect"), records, DIM, np.random.default_rng(SEED))
    config = ChainConfig(**{**{name: CONFIG[name] for name in (
        "threshold", "hop_decay", "max_hops", "beam", "per_node_limit", "max_results")},
        "relations": tuple(tuple(pair) for pair in CONFIG["relations"])})
    with DurableStore(os.path.join(folder, "data"), config, DIM, K) as store:
        store.load((f"r{i}", {name: fields[name][i] for name in fields}) for i in range(records))
        rng = np.random.default_rng(SEED + 1)
        store.set_texts([(f"r{i}", sentence(rng, TEXT_LENGTH)) for i in range(records)])


def start_server(folder, compute="cpu"):
    """compute "cuda" can bien moi truong SYNBIT_PATH."""
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
    path = os.path.join(folder, "config.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({**CONFIG, "data": "data", "port": port, "compute": compute}, f)
    with open(os.path.join(folder, "server.log"), "ab") as log:
        server = subprocess.Popen([sys.executable, "-m", "server.app", path], cwd=ROOT,
                                  stdout=log, stderr=log)
    while True:
        try:
            socket.create_connection((HOST, port), timeout=1).close()
            return server, port
        except OSError:
            if server.poll() is not None:
                raise RuntimeError(f"the server stopped, see {folder}/server.log")
            time.sleep(0.1)


def requests_for(workload, records, rng):
    """Mot yeu cau (method, path, than da ma hoa, so ban ghi ghi)."""
    writes, read, write = WORKLOADS[workload]

    def vector():
        value = rng.standard_normal(DIM).astype(np.float32)
        return (value / np.linalg.norm(value)).tolist()

    def record():
        return {"key": f"r{rng.integers(records)}",
                "vectors": {"cause": vector(), "effect": vector()}}

    if rng.random() < writes:
        if write == "batch":
            body = {"records": list({item["key"]: item for item in
                                     (record() for _ in range(BATCH))}.values())}
            return "POST", "/records/batch", json.dumps(body), len(body["records"])
        item = record()
        return "PUT", f"/records/{item['key']}", json.dumps({"vectors": item["vectors"]}), 1
    if read == "search":
        body = {"field": "effect", "vector": vector(), "limit": 10}
        return "POST", "/search", json.dumps(body), 0
    if read == "hybrid":
        body = {"vectors": {"effect": vector()}, "text": sentence(rng, QUERY_WORDS), "limit": 10}
        return "POST", "/search/hybrid", json.dumps(body), 0
    seeds = {f"r{rng.integers(records)}": 1.0 for _ in range(3)}
    return "POST", "/expand", json.dumps({"seeds": seeds}), 0


def server_timing(header):
    """'queue;dur=1.2, work;dur=3.4, server;dur=5, group;desc=3' -> (queue, work, server, group);
    ms. Khong co dau (may chu cu) -> NaN."""
    found = {}
    for part in (header or "").split(","):
        name, _, value = part.strip().partition(";")
        if "=" in value:
            found[name] = float(value.split("=", 1)[1])
    return tuple(found.get(name, float("nan")) for name in ("queue", "work", "server", "group"))


def client(port, workload, records, seed, ready, seconds, rate, out):
    """rate: None = vong kin; so = so cau/giay cua nguoi nay, den theo Poisson (vong mo)."""
    rng = np.random.default_rng(seed)
    # Chuan bi truoc de phia goi khong ton thoi gian ma hoa trong luc do.
    prepared = [requests_for(workload, records, rng) for _ in range(64)]
    connection = http.client.HTTPConnection(HOST, port, timeout=120)
    ready.wait()
    times, written, errors, index = [], 0, 0, 0
    causes = {}     # nguyen nhan loi -> so lan (trang thai HTTP hoac ten ngoai le)
    kinds, parts, lates = [], [], []   # co ghi khong; Server-Timing; gui tre so voi lich (giay)
    now = time.perf_counter()
    end, due = now + seconds, now
    while time.perf_counter() < end:
        method, path, body, count = prepared[index % len(prepared)]
        index += 1
        if rate:
            due += rng.exponential(1 / rate)
            if due >= end:
                break
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        sent = time.perf_counter()
        started = due if rate else sent
        timing = (float("nan"),) * 4
        try:
            connection.request(method, path, body)
            response = connection.getresponse()
            response.read()
            timing = server_timing(response.getheader("Server-Timing"))
            if response.status == 200:
                written += count
            else:
                errors += 1
                causes[f"http {response.status}"] = causes.get(f"http {response.status}", 0) + 1
        except (OSError, http.client.HTTPException) as error:
            errors += 1
            causes[type(error).__name__] = causes.get(type(error).__name__, 0) + 1
            connection.close()
        times.append(time.perf_counter() - started)
        kinds.append(count > 0)
        parts.append(timing)
        lates.append(sent - started)
    connection.close()
    out.append((times, written, errors, kinds, parts, lates, causes))


def client_group(port, workload, records, seeds, barrier, seconds, rate, results):
    prefer_performance()    # Windows khong duoc ha toc do phia goi giua luc do
    out = []
    ready = threading.Barrier(len(seeds), action=barrier.wait)
    threads = [threading.Thread(target=client,
                                args=(port, workload, records, seed, ready, seconds, rate, out))
               for seed in seeds]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    results.put(out)


def tail_causes(times, parts, lates, share=0.01):
    """1% cau cham nhat (ms): trung binh moi phan, va co nhom. Gui tre = luong goi con ban cau
    truoc nen gui sau lich (chi co o vong mo); ngoai may chu = do tre - gui tre - server."""
    if not len(times):
        return {}
    order = np.argsort(times)
    tail = order[len(order) - max(1, int(len(order) * share)):]
    queue, work, server, group = (parts[tail, i] for i in range(4))
    if np.isnan(server).all():
        return {}
    pick = lambda values: round(float(np.nanmean(values)), 2)  # noqa: E731
    return {"tail_ms": pick(times[tail]), "tail_queue_ms": pick(queue),
            "tail_work_ms": pick(work), "tail_server_other_ms": pick(server - queue - work),
            "tail_late_ms": pick(lates[tail]),
            "tail_outside_ms": pick(times[tail] - lates[tail] - server),
            "tail_group_median": float(np.nanmedian(group)),
            "group_median": float(np.nanmedian(parts[:, 3])),
            "work_p50_ms": round(float(np.nanpercentile(parts[:, 1], 50)), 2)}


def measure(port, workload, records, clients, seconds, rate=None):
    """rate: tong so cau/giay (vong mo) hoac None (vong kin)."""
    processes = min(clients, os.cpu_count() or 1)
    barrier, results = multiprocessing.Barrier(processes), multiprocessing.Queue()
    each = rate / clients if rate else None
    groups = [multiprocessing.Process(target=client_group, args=(
        port, workload, records, [SEED + 1 + i for i in range(p, clients, processes)], barrier,
        seconds, each, results)) for p in range(processes)]
    for group in groups:
        group.start()
    collected = [item for _ in groups for item in results.get()]
    for group in groups:
        group.join()
    if len(collected) != clients:
        raise RuntimeError(f"only {len(collected)} of {clients} clients finished")
    times = np.concatenate([item[0] for item in collected]) * 1000
    wrote = np.concatenate([np.array(item[3], bool) for item in collected])
    parts = np.concatenate([np.array(item[4], float).reshape(-1, 4) for item in collected])
    lates = np.concatenate([item[5] for item in collected]) * 1000
    split = {f"{name}_{label}_ms": round(float(np.percentile(times[part], q)), 2)
             for name, part in (("read", ~wrote), ("write", wrote)) if part.any()
             for label, q in (("p50", 50), ("p99", 99))}
    return {**split, "workload": workload, "clients": clients, "offered_rate": rate,
            "requests": len(times), **tail_causes(times[~wrote], parts[~wrote], lates[~wrote]),
            **{f"write_{name}": value for name, value in
               tail_causes(times[wrote], parts[wrote], lates[wrote]).items()},
            "requests_per_second": round(len(times) / seconds, 1),
            "records_written_per_second": round(sum(item[1] for item in collected) / seconds, 1),
            "p50_ms": round(float(np.percentile(times, 50)), 2),
            "p99_ms": round(float(np.percentile(times, 99)), 2),
            "errors": sum(item[2] for item in collected),
            "error_causes": {name: sum(item[6].get(name, 0) for item in collected)
                             for name in sorted({name for item in collected for name in item[6]})}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=int, default=20000)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    parser.add_argument("--compute", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rate", type=float, nargs="+", default=None,
                        help="vong mo: tong so cau/giay (moi gia tri mot lan do)")
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "concurrency.json"))
    arguments = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        print(f"building {arguments.records} records x {DIM}", flush=True)
        build(folder, arguments.records)
        server, port = start_server(folder, arguments.compute)
        try:
            for workload in arguments.workloads:
                for clients in arguments.clients:
                    for rate in arguments.rate or [None]:
                        row = measure(port, workload, arguments.records, clients,
                                      arguments.seconds, rate)
                        rows.append(row)
                        print(row, flush=True)
        finally:
            server.kill()
            server.wait(30)
    with open(arguments.out, "w", encoding="utf-8") as f:
        json.dump({"compute": arguments.compute, "records": arguments.records, "dim": DIM, "k": K, "batch": BATCH,
                   "seconds": arguments.seconds, "seed": SEED, "platform": platform.platform(),
                   "python": platform.python_version(), "cpus": os.cpu_count(),
                   "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                   "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
