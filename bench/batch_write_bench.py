"""Do ghi le/lo cung dau vao, bao gom tinh canh va ep nhat ky neu chon kho ben."""
import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chain_bench import CONFIG
from synthetic import make

from syngraph import CpuCompute, DurableStore, EdgeStore, GpuCompute
from syngraph.system import prefer_performance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--compute", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--durable", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    performance_requested = prefer_performance()
    if min(args.rows, args.dim, args.batch, args.repeats, args.k) < 1:
        parser.error("sizes must be positive")
    names = sorted({name for pair in CONFIG.relations for name in pair})
    pool = make(names, args.rows + 2 * args.batch, args.dim, np.random.default_rng(args.seed))
    records = [(str(i), {name: pool[name][i] for name in names}) for i in range(args.rows)]
    inserts = [(str(i), {name: pool[name][i] for name in names})
               for i in range(args.rows, args.rows + args.batch)]
    updates = [(str(i), {name: pool[name][args.rows + args.batch + i] for name in names})
               for i in range(min(args.batch, args.rows))]
    report = {"utc": datetime.now(UTC).isoformat(), "python": sys.version,
              "numpy": np.__version__, "platform": platform.platform(),
              "processor": platform.processor(), "blas_threads": os.getenv("OPENBLAS_NUM_THREADS"),
              "performance_requested": performance_requested,
              "arguments": {**vars(args), "output": str(args.output)}, "samples": []}
    try:
        card = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,utilization.gpu",
                               "--format=csv,noheader"], capture_output=True, text=True, check=False)
        report["card"] = {"returncode": card.returncode, "stdout": card.stdout, "stderr": card.stderr}
    except FileNotFoundError as error:
        report["card"] = {"unavailable": str(error)}
    reference = None
    for repeat in range(args.repeats):
        for mode in (("single", "batch") if repeat % 2 == 0 else ("batch", "single")):
            compute = CpuCompute() if args.compute == "cpu" else GpuCompute()
            with tempfile.TemporaryDirectory() as directory:
                if args.durable:
                    store = DurableStore(directory, CONFIG, args.dim, args.k, compute=compute,
                                         checkpoint_operations=10**9, checkpoint_bytes=1 << 40)
                    store.load(records)
                    inner = store._store
                else:
                    store = EdgeStore(CONFIG, args.dim, args.k,
                                      capacity=args.rows + 2 * args.batch, compute=compute)
                    store.bulk_load(records)
                    inner = store
                try:
                    store.warm()
                    sample = {"repeat": repeat, "mode": mode}
                    for label, values in (("insert", inserts), ("update", updates)):
                        start = time.perf_counter()
                        if mode == "single":
                            for key, vectors in values:
                                store.upsert(key, vectors)
                        else:
                            store.upsert_many(values)
                        elapsed = time.perf_counter() - start
                        sample[label + "_ms"] = elapsed * 1000
                        sample[label + "_records_s"] = len(values) / elapsed
                    # So tap diem moi hang voi ghi le; khong tinh kiem tra vao so do.
                    sims = inner.table.sims[:, :len(inner.keys)].copy()
                    if reference is None:
                        reference = sims
                    np.testing.assert_allclose(sims, reference, atol=1e-5)
                    sample["max_score_difference"] = float(np.max(np.abs(sims - reference)))
                    report["samples"].append(sample)
                    print(json.dumps(sample), flush=True)
                finally:
                    if args.durable:
                        store.close()
                    else:
                        compute.close()
                    del inner  # Nha tep mmap truoc khi TemporaryDirectory xoa tren Windows.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
