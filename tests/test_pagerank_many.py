"""PageRank nhieu bo 'nhay ve' cung luc, vong lap giu tren card: moi bo phai cho dung ket qua nhu
goi rieng, card giong het bo chay CPU cua SynBit tung bit, khop ban NumPy trong sai so, va chia
canh nut cut chi doi o bit cuoi."""
import os
import unittest

import numpy as np
from support import CONFIG, DIM, POOL, make

from syngraph import CpuCompute, EdgeStore

SYNBIT = os.environ.get("SYNBIT_PATH")
try:
    from syngraph import GpuCompute
    GpuCompute(SYNBIT).close()
    CARD = True
except Exception:
    CARD = False
try:
    CpuCompute(synbit_path=SYNBIT)
    from syngraph.algorithm import synbit_module
    synbit_module("rust_core", SYNBIT)
    SYNBIT_OK = True
except Exception:
    SYNBIT_OK = False

N = 300
SEEDS = [None, ["k0"], ["k1", "k2"], {"k3": 2.0, "k4": 1.0}, ["k7"], ["k250"]]


def build(compute):
    store = EdgeStore(CONFIG, DIM, 5, capacity=512, compute=compute)
    pool = make("abc", POOL, DIM, np.random.default_rng(5))
    for i in range(N):
        store.upsert(f"k{i}", {n: m[i] for n, m in pool.items()})
    rng = np.random.default_rng(9)
    keys = sorted(store.rows)
    for _ in range(150):
        a, b = rng.choice(len(keys), 2, replace=False)
        store.link(keys[a], keys[b], "cites", float(rng.integers(1, 11)) / 10)
    # nut cut: nhieu canh vao de thu chia canh
    for i in range(6, 200):
        store.link(f"k{i}", "k5", "cites", 0.5)
    return store


class Base:
    compute_factory = None

    def setUp(self):
        self.compute = self.compute_factory()
        self.addCleanup(self.compute.close)
        self.store = build(self.compute)

    def test_many_equals_single_calls_exactly(self):
        many = self.store.pagerank_many(limit=N, personalizations=SEEDS, engine="kernel",
                                        tolerance=1e-9)
        for seed, got in zip(SEEDS, many):
            one = self.store.pagerank(limit=N, personalize=seed, engine="kernel", tolerance=1e-9)
            self.assertEqual(got, one)

    def test_many_matches_numpy_reference(self):
        many = self.store.pagerank_many(limit=N, personalizations=SEEDS, engine="kernel",
                                        tolerance=1e-10, iterations=200)
        want = self.store.pagerank_many(limit=N, personalizations=SEEDS, engine="numpy",
                                        tolerance=1e-10, iterations=200)
        for got, ref in zip(many, want):
            a, b = dict(got["ranks"]), dict(ref["ranks"])
            for key in b:
                self.assertAlmostEqual(a[key], b[key], delta=2e-5)

    def test_top_limit_equals_prefix_of_full_order(self):
        """Chon nhom dung dau (kem nhom diem bang nhau) cho cung thu tu nhu sap xep het."""
        for engine in ("numpy", "kernel"):
            full = self.store.pagerank_many(limit=N, personalizations=SEEDS, engine=engine,
                                            iterations=3, tolerance=0)
            for limit in (1, 7, 100, N + 50):
                part = self.store.pagerank_many(limit=limit, personalizations=SEEDS,
                                                engine=engine, iterations=3, tolerance=0)
                for a, b in zip(full, part):
                    self.assertEqual(a["ranks"][:limit], b["ranks"])

    def test_columns_stop_independently(self):
        """Mot cot dung som khong lam doi so vong cua cot kia."""
        many = self.store.pagerank_many(limit=5, personalizations=SEEDS, engine="kernel",
                                        tolerance=1e-4)
        counts = {r["iterations"] for r in many}
        self.assertGreater(len(counts), 1)
        for seed, got in zip(SEEDS, many):
            one = self.store.pagerank(limit=5, personalize=seed, engine="kernel", tolerance=1e-4)
            self.assertEqual(got["iterations"], one["iterations"])

    def test_chunked_columns_give_same_result(self):
        whole = self.store.pagerank_many(limit=N, personalizations=SEEDS, engine="kernel")
        parts = self.store.pagerank_many(limit=N, personalizations=SEEDS, engine="kernel",
                                         max_columns=2)
        self.assertEqual(whole, parts)

    def test_hub_split_close_to_plain(self):
        plain = self.store.pagerank_many(limit=N, personalizations=SEEDS, engine="kernel")
        split = self.store.pagerank_many(limit=N, personalizations=SEEDS, engine="kernel",
                                         split_hubs=16)
        for a, b in zip(plain, split):
            x, y = dict(a["ranks"]), dict(b["ranks"])
            for key in x:
                self.assertAlmostEqual(x[key], y[key], delta=1e-5)

    def test_empty_and_bad_arguments(self):
        out = self.store.pagerank_many(personalizations=[["k0"], {}], engine="kernel")
        self.assertEqual(out[1], {"ranks": [], "iterations": 0, "delta": 0.0, "engine": "kernel"})
        with self.assertRaises(KeyError):
            self.store.pagerank_many(personalizations=[["nope"]])
        with self.assertRaises(ValueError):
            self.store.pagerank_many(split_hubs=1)
        self.assertEqual(self.store.pagerank_many(personalizations=[]), [])


class NumpyTest(unittest.TestCase):
    def test_many_equals_single_calls_exactly(self):
        compute = CpuCompute(synbit_path=SYNBIT)
        self.addCleanup(compute.close)
        store = build(compute)
        got = store.pagerank_many(limit=N, personalizations=SEEDS, engine="numpy")
        for seed, one in zip(SEEDS, got):
            self.assertEqual(one, store.pagerank(limit=N, personalize=seed, engine="numpy"))


@unittest.skipUnless(SYNBIT_OK, "can SYNBIT_PATH")
class KernelCpuTest(Base, unittest.TestCase):
    compute_factory = staticmethod(lambda: CpuCompute(synbit_path=SYNBIT))


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class KernelCardTest(Base, unittest.TestCase):
    compute_factory = staticmethod(lambda: GpuCompute(SYNBIT))

    def test_card_equals_synbit_cpu_bit_for_bit(self):
        cpu = CpuCompute(synbit_path=SYNBIT)
        self.addCleanup(cpu.close)
        other = build(cpu)
        other.table.ids[:] = self.store.table.ids
        other.table.sims[:] = self.store.table.sims
        other.table.touch(slice(None))
        for split in (None, 16):
            a = self.store.pagerank_many(limit=N, personalizations=SEEDS, engine="kernel",
                                         split_hubs=split)
            b = other.pagerank_many(limit=N, personalizations=SEEDS, engine="kernel",
                                    split_hubs=split)
            self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
