"""Do cau hoi dau tien sau khi mo kho: nguoi dung cho bao lau khi chua lam am so voi da lam am.

Moi cau hinh chay trong tien trinh MOI (tranh bo nho dem cua lan truoc trong cung tien trinh).
Chay: OPENBLAS_NUM_THREADS=6 SYNBIT_PATH=... python bench/warm_bench.py [so_ban_ghi]
Ket qua: results/warm.json
"""
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

CHILD = "--child"


def child(mode, directory, compute_name, warm):
    import numpy as np
    from chain_bench import CONFIG, DIM
    from synthetic import make

    from syngraph import CompressedCompute, CpuCompute, DurableStore, GpuCompute
    from syngraph.system import prefer_performance
    prefer_performance()
    names = sorted({n for r in CONFIG.relations for n in r})
    compute = {"cpu": CpuCompute, "compressed": CompressedCompute, "cuda": GpuCompute}[compute_name]()
    count = int(os.environ["WARM_BENCH_N"])
    pool = make(names, count + 10, DIM, np.random.default_rng(7))
    if mode == "build":
        with DurableStore(directory, CONFIG, DIM, 16, compute=compute) as store:
            store.load(((str(i), {n: pool[n][i] for n in names}) for i in range(count)))
        return {}
    started = time.perf_counter()
    store = DurableStore(directory, CONFIG, DIM, 16, compute=compute)
    opened = time.perf_counter() - started
    warmed = 0.0
    if warm:
        started = time.perf_counter()
        store.warm()
        warmed = time.perf_counter() - started
    queries = []
    for i in range(6):
        started = time.perf_counter()
        store.search(pool[names[0]][count + i], names[0], 10)
        queries.append((time.perf_counter() - started) * 1000)
    started = time.perf_counter()
    store.upsert("extra", {n: pool[n][count + 6] for n in names})
    first_write = (time.perf_counter() - started) * 1000
    store.close()
    return {"open_s": opened, "warm_s": warmed, "first_query_ms": queries[0],
            "later_query_ms": sorted(queries[1:])[2], "first_write_ms": first_write}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == CHILD:
        print(json.dumps(child(*sys.argv[2:5], sys.argv[5] == "1")))
        return
    count = sys.argv[1] if len(sys.argv) > 1 else "20000"
    env = {**os.environ, "WARM_BENCH_N": count}
    report = []
    for compute_name in ("cpu", "compressed", "cuda"):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            run = lambda mode, warm: subprocess.run(   # noqa: E731
                [sys.executable, "-I", os.path.abspath(__file__), CHILD, mode, directory,
                 compute_name, warm], env={**env, "PYTHONPATH": os.pathsep.join(
                     [ROOT, os.path.join(ROOT, "bench")])},
                capture_output=True, text=True)
            built = run("build", "0")
            if built.returncode:
                print(compute_name, "unavailable:", built.stderr.strip().splitlines()[-1:])
                continue
            for warm in ("0", "1"):
                result = run("open", warm)
                if result.returncode:
                    print(compute_name, "failed:", result.stderr.strip().splitlines()[-1:])
                    continue
                row = {"n": int(count), "compute": compute_name, "warm": warm == "1",
                       **json.loads(result.stdout.strip().splitlines()[-1])}
                report.append(row)
                print(json.dumps(row), flush=True)
    with open(os.path.join(ROOT, "results", "warm.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
