"""Do tre mot lan ghi (PUT) khi may chinh cho may du phong xac nhan (replication.wait_for).

Chay: python bench/sync_write_bench.py [--writes 300]
Ba cau hinh, mot nguoi ghi lan luot, hai may cung mot tien trinh (loopback; khong do mang that):
  1. may chinh mot minh; 2. co may du phong, ghi khong doi; 3. co may du phong, doi 1 xac nhan.
Ghi results/sync_replication.json. Xem results/sync_replication.md.
"""
import argparse
import json
import os
import sys
import tempfile
import time
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import numpy as np  # noqa: E402
from nodes import ADMIN, X, Node  # noqa: E402


def timed_writes(node, count, prefix):
    times = []
    for i in range(count):
        start = time.perf_counter()
        status, _ = node.call("PUT", f"/records/{prefix}{i}", {"vectors": {"effect": X}})
        if status != 200:
            raise RuntimeError(f"write returned {status}")
        times.append((time.perf_counter() - start) * 1000)
    return {"median_ms": round(float(np.median(times)), 2),
            "p99_ms": round(float(np.percentile(times, 99)), 2)}


def scenario(folder, name, writes, standby, wait_for):
    settings = {"replication": {"wait_for": wait_for, "timeout_seconds": 5}} if wait_for else {}
    primary = Node(os.path.join(folder, name + "_primary"), **settings)
    follower = None
    try:
        if standby:
            follower = Node(os.path.join(folder, name + "_standby"),
                            primary={"url": primary.url, "token_env": "PRIMARY_TOKEN",
                                     "poll_seconds": 0.02, "wait_seconds": 2})
        return timed_writes(primary, writes, name)
    finally:
        if follower:
            follower.stop()
        primary.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--writes", type=int, default=300)
    args = parser.parse_args()
    results = {}
    with mock.patch.dict(os.environ, {"PRIMARY_TOKEN": ADMIN}), \
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for name, standby, wait_for in (("alone", False, 0), ("standby_no_wait", True, 0),
                                        ("standby_wait_1", True, 1)):
            results[name] = scenario(folder, name, args.writes, standby, wait_for)
            print(name, results[name], flush=True)
    with open(os.path.join(ROOT, "results", "sync_replication.json"), "w", encoding="utf-8") as f:
        json.dump({"writes": args.writes, "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
