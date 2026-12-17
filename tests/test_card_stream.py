"""Vector lon hon bo nho card: tinh diem bang cach chuyen tung khoi len card phai cho ket qua
giong het tung bit khi vector nam san tren card. Cach thu: ep ngan sach vector rat nho."""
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

DIM = 24


def unit(rng, count):
    matrix = rng.standard_normal((count, DIM)).astype(np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class CardStreamTest(unittest.TestCase):
    def make(self, **options):
        compute = GpuCompute(os.environ.get("SYNBIT_PATH"), **options)
        self.addCleanup(compute.close)
        return compute

    def test_scores_equal_resident(self):
        rng = np.random.default_rng(1)
        fields = {"a": unit(rng, 5000)}
        for rows in (1, 3, 9):
            queries = unit(rng, rows)
            resident = self.make(vector_bytes=1 << 30)
            small = self.make(vector_bytes=1000, stream_bytes=4 * DIM * 700)   # khoi ~700 dong
            want = resident.scores(fields, "a", queries, 5000, 0.0)
            got = small.scores(fields, "a", queries, 5000, 0.0)
            self.assertTrue(np.array_equal(want, got), rows)
            self.assertGreater(small.streamed, 0)
            self.assertEqual(resident.streamed, 0)

    def test_search_and_hits_equal_resident(self):
        rng = np.random.default_rng(2)
        fields = {"a": unit(rng, 4000)}
        queries = unit(rng, 5)
        used = np.ones(4000, bool)
        used[::7] = False
        resident = self.make(vector_bytes=1 << 30)
        small = self.make(vector_bytes=1000, stream_bytes=4 * DIM * 500)
        want = resident.search(fields, "a", queries, used, 0.0, 10)
        got = small.search(fields, "a", queries, used, 0.0, 10)
        for (wi, ws), (gi, gs) in zip(want, got):
            self.assertTrue(np.array_equal(wi, gi))
            self.assertTrue(np.array_equal(ws, gs))
        want = resident.hits(fields, "a", queries, 4000, 0.3)
        got = small.hits(fields, "a", queries, 4000, 0.3)
        for (wi, ws), (gi, gs) in zip(want, got):
            self.assertTrue(np.array_equal(np.sort(wi), np.sort(gi)))
        self.assertGreater(small.streamed, 0)

    def test_store_on_small_budget_matches_resident(self):
        rng = np.random.default_rng(3)
        config = ChainConfig(relations=(("a", "a"),), threshold=0.2, hop_decay=0.8, max_hops=2,
                             beam=3, per_node_limit=4, max_results=5)
        stores = []
        for options in ({"vector_bytes": 1 << 30},
                        {"vector_bytes": 1000, "stream_bytes": 4 * DIM * 100}):
            store = EdgeStore(config, DIM, 6, capacity=300, compute=self.make(**options))
            stores.append(store)
        data = unit(rng, 300)
        for store in stores:
            store.upsert_many((f"k{i}", {"a": data[i]}) for i in range(300))
        probe = unit(rng, 4)
        for q in probe:
            want = stores[0].search(q, "a", limit=8)
            got = stores[1].search(q, "a", limit=8)
            self.assertEqual(want, got)
        self.assertGreater(stores[1].compute.streamed, 0)


if __name__ == "__main__":
    unittest.main()
