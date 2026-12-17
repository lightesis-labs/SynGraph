"""Truong vector qua lon cho card nhung ban nen int8 vua: tim tren ban nen roi tinh lai chinh xac
phai cho ket qua giong het tung bit khi vector nam san tren card (va khi chuyen tung khoi)."""
import os
import unittest

import numpy as np

from syngraph import ChainConfig, EdgeStore

try:
    from syngraph import GpuCompute
    GpuCompute(os.environ.get("SYNBIT_PATH")).close()
    CARD = True
except Exception:       # khong co card NVIDIA hoac khong co Synbit: bo qua ca tep
    CARD = False

DIM = 40


def unit(rng, count, dim=DIM):
    matrix = rng.standard_normal((count, dim)).astype(np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def tricky(rng, count):
    """Du lieu kho: cum sat nhau, dong trung nhau (hoa diem), dong 0, do dai khac 1."""
    centers = unit(rng, 6)
    data = centers[rng.integers(0, 6, count)] + 0.02 * unit(rng, count)
    data *= rng.uniform(0.2, 3.0, (count, 1)).astype(np.float32)
    data[10:40] = data[5]          # 30 dong giong het: diem bang nhau, dong nho dung truoc
    data[50:60] = 0.0
    return data.astype(np.float32)


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class CardCodesTest(unittest.TestCase):
    def make(self, **options):
        compute = GpuCompute(os.environ.get("SYNBIT_PATH"), **options)
        self.addCleanup(compute.close)
        return compute

    def budget(self, count, dim=DIM):
        # Vua ban nen (~dim + 8 byte moi dong), khong vua ban float32 (4 dim byte moi dong).
        return count * (dim + 8) + 4 * dim * 8 + (count * dim * 4 - count * (dim + 8)) // 2

    def same(self, want, got, note):
        self.assertEqual(len(want), len(got), note)
        for (wi, ws), (gi, gs) in zip(want, got):
            self.assertTrue(np.array_equal(np.asarray(wi, np.int64), np.asarray(gi, np.int64)), note)
            self.assertTrue(np.array_equal(ws.view(np.uint32), gs.view(np.uint32)), note)

    def check(self, fields, count, queries, used, compute, resident):
        for floor in (-np.inf, 0.0, 0.5):
            for limit in (1, 7, 40, 256):
                for take in (1, len(queries)):
                    part = queries[:take]
                    note = (floor, limit, take)
                    want = resident.search(fields, "a", part, used, floor, limit)
                    got = compute.search(fields, "a", part, used, floor, limit)
                    self.same(want, got, note)

    def test_equal_resident(self):
        rng = np.random.default_rng(11)
        count = 6000
        for data in (unit(rng, count), tricky(rng, count)):
            fields = {"a": data}
            queries = np.concatenate([unit(rng, 18), data[[5, 700]], np.zeros((1, DIM), np.float32)])
            used = np.ones(count, bool)
            used[::9] = False
            used[5] = True
            resident = self.make(vector_bytes=1 << 30)
            compute = self.make(vector_bytes=self.budget(count))
            self.check(fields, count, queries, used, compute, resident)
            self.assertGreater(compute._codes.searches, 0)
            self.assertEqual(resident._codes.searches, 0)
            # Chi mot phan nho cua cac dong duoc tinh lai.
            self.assertLess(compute._codes.rescored, compute._codes.searches * 30 * 1024)

    def test_bound_never_below_card_score(self):
        rng = np.random.default_rng(14)
        compute = self.make(vector_bytes=1 << 30)
        for dim in (1, 3, 40, 300):
            data = (rng.standard_normal((1500, dim)) * rng.uniform(1e-3, 50, (1500, 1)))
            data = data.astype(np.float32)
            data[:4] = 0.0
            queries = (rng.standard_normal((9, dim)) * rng.uniform(1e-3, 50, (9, 1)))
            queries = queries.astype(np.float32)
            fields = {"a": data}
            exact = compute.scores(fields, "a", queries, 1500, 0.0)
            upper = compute._codes.bounds(fields, "a", queries, 1500)
            self.assertTrue((upper >= exact).all(), dim)
            compute._codes.forget("a")

    def test_rows_changed_and_grown(self):
        rng = np.random.default_rng(12)
        count = 3001
        data = unit(rng, count)
        fields = {"a": data}
        used = np.ones(count, bool)
        resident = self.make(vector_bytes=1 << 30)
        compute = self.make(vector_bytes=self.budget(count), stream_bytes=4 * DIM * 404)
        queries = unit(rng, 9)
        self.check(fields, count, queries, used, compute, resident)
        for row in (0, 3, 4, 1500, 3000):
            data[row] = queries[row % 9] * 2
            compute.changed("a", row, data)
            resident.changed("a", row, data)
        self.check(fields, count, queries, used, compute, resident)
        bigger = np.concatenate([data, unit(rng, 500)])
        fields = {"a": bigger}
        used = np.ones(len(bigger), bool)
        compute.vector_bytes = self.budget(len(bigger))
        self.check(fields, len(bigger), queries, used, compute, resident)

    def test_store_matches_resident(self):
        rng = np.random.default_rng(13)
        config = ChainConfig(relations=(("a", "a"),), threshold=0.2, hop_decay=0.8, max_hops=2,
                             beam=3, per_node_limit=4, max_results=5)
        count = 2000
        stores = []
        for budget in (1 << 30, self.budget(count)):
            stores.append(EdgeStore(config, DIM, 6, capacity=count,
                                    compute=self.make(vector_bytes=budget)))
        data = unit(rng, count)
        for store in stores:
            store.upsert_many((f"k{i}", {"a": data[i]}) for i in range(count))
        for q in unit(rng, 5):
            self.assertEqual(stores[0].search(q, "a", limit=8), stores[1].search(q, "a", limit=8))
        for store in stores:
            store.upsert_many((f"k{i}", {"a": -data[i]}) for i in range(0, count, 3))
        for q in unit(rng, 5):
            self.assertEqual(stores[0].search(q, "a", limit=8), stores[1].search(q, "a", limit=8))
        self.assertGreater(stores[1].compute._codes.searches, 0)


if __name__ == "__main__":
    unittest.main()
