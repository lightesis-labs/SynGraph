"""Tim co loc tren card chi tinh diem cho cac dong duoc loc (GpuCompute._search_rows) phai cho
ket qua giong het tung bit voi quet toan bo: cung dong, cung diem, cung thu tu (ke ca khi bang
diem), cung nguong, voi moi so cau hoi va moi ti le dong con lai."""
import os
import unittest

import numpy as np
from support import CONFIG, DIM, POOL, make

from syngraph import EdgeStore
from syngraph.ivf import Ivf

try:
    from syngraph import GpuCompute
    GpuCompute(os.environ.get("SYNBIT_PATH")).close()
    CARD = True
except Exception:       # khong co card NVIDIA hoac khong co Synbit: bo qua ca tep
    CARD = False


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class CardGatherTest(unittest.TestCase):
    def setUp(self):
        self.compute = GpuCompute(os.environ.get("SYNBIT_PATH"), score_bytes=1 << 16)
        self.addCleanup(self.compute.close)
        rng = np.random.default_rng(3)
        matrix = rng.standard_normal((3000, DIM)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix[1000:1200] = matrix[0]       # 200 vector giong het nhau: diem bang nhau, id nho truoc
        self.fields = {"a": matrix}
        self.queries = np.concatenate([matrix[:1], matrix[500:520]])    # 21 cau, ca cau trung vector
        self.rng = rng
        self.taken = 0
        real = self.compute._search_rows

        def counted(*args):
            self.taken += 1
            return real(*args)
        self.compute._search_rows = counted

    def search(self, used, queries, floor, limit, share):
        self.compute.gather_share = share
        return self.compute.search(self.fields, "a", queries, used, floor, limit)

    def test_equals_full_scan(self):
        for ratio in (0.001, 0.01, 0.1, 0.5):
            used = self.rng.random(3000) < ratio
            used[1000:1200] |= self.rng.random(200) < 0.5       # co ca nhom bang diem
            if not used.any():
                used[7] = True
            for count in (1, 2, 9, 21):
                for floor, limit in ((1e-6, 10), (0.3, 5), (1e-6, 256), (0.99, 50)):
                    with self.subTest(ratio=ratio, queries=count, floor=floor, limit=limit):
                        queries = self.queries[:count]
                        want = self.search(used, queries, floor, limit, 0)
                        before = self.taken
                        got = self.search(used, queries, floor, limit, 1)
                        self.assertEqual(self.taken, before + 1)     # that su di duong gather
                        for (wi, ws), (gi, gs) in zip(want, got):
                            np.testing.assert_array_equal(gi, wi)
                            np.testing.assert_array_equal(gs, ws)    # giong het tung bit

    def test_wide_masks_keep_the_full_scan(self):
        used = np.ones(3000, bool)
        self.search(used, self.queries, 1e-6, 10, 8)
        self.assertEqual(self.taken, 0)
        used[::9] = False
        self.search(used, self.queries, 1e-6, 10, 8)
        self.assertEqual(self.taken, 0)
        self.search(np.arange(3000) < 300, self.queries, 1e-6, 10, 8)
        self.assertEqual(self.taken, 1)                       # 10% <= 1/8: di duong gather
        self.search(np.arange(3000) < 300, self.queries, 1e-6, 10, 0)
        self.assertEqual(self.taken, 1)                       # 0: tat

    def test_store_search_with_filter_is_unchanged(self):
        pool = make("abc", POOL, DIM, np.random.default_rng(5))
        store = EdgeStore(CONFIG, DIM, 8, compute=self.compute)
        for i in range(400):
            store.upsert(f"k{i}", {n: m[i] for n, m in pool.items()},
                         {"group": i % 40})              # moi nhom 2,5% so dong
        query = pool["c"][3]
        wanted = {"group": [3, 4]}
        self.compute.gather_share = 0
        want = store.search(query, "c", 10, 0.01, where=wanted)
        many_want = store.search_many([query, pool["c"][9]], "c", 10, 0.01, where=wanted)
        self.compute.gather_share = 8
        before = self.taken
        self.assertEqual(store.search(query, "c", 10, 0.01, where=wanted), want)
        self.assertEqual(store.search_many([query, pool["c"][9]], "c", 10, 0.01, where=wanted),
                         many_want)
        self.assertEqual(self.taken, before + 2)
        self.assertTrue(want)

    def test_scores_do_not_depend_on_batch_size(self):
        """Tung cau cho cung ket qua du lo 1, 15, 16, 17 hay 21 cau (do rong o 16 cau)."""
        used = np.ones(3000, bool)
        alone = [self.compute.search(self.fields, "a", self.queries[i:i + 1], used, 1e-6, 50)[0]
                 for i in range(len(self.queries))]
        for count in (2, 15, 16, 17, 21):
            got = self.compute.search(self.fields, "a", self.queries[:count], used, 1e-6, 50)
            for (gi, gs), (wi, ws) in zip(got, alone):
                np.testing.assert_array_equal(gi, wi)
                np.testing.assert_array_equal(gs, ws)

    def approximate_store(self):
        pool = make("abc", POOL, DIM, np.random.default_rng(6))
        store = EdgeStore(CONFIG, DIM, 8, compute=self.compute)
        for i in range(500):
            store.upsert(f"k{i}", {n: m[i] for n, m in pool.items()}, {"group": i % 7})
        store.build_index("c", Ivf(lists=12, probes=4))
        return store, pool

    def test_approximate_search_scores_on_card(self):
        """Tim gan dung: card chi cham cac dong ung vien, diem giong het tung bit voi quet toan
        bo, cung tap khoa va cung thu tu nhu tinh tren may chu."""
        store, pool = self.approximate_store()
        self.compute.ordered_share = 0           # cach cu: cac dong rai rac cua ban chinh
        query = pool["c"][11]
        exact = dict(store.search(query, "c", 500, 0.0001))
        taken = self.taken
        for where in (None, {"group": [1, 2, 3]}):
            card = store.search(query, "c", 10, 0.0001, probes=4, where=where)
            self.assertGreater(self.taken, taken)
            taken = self.taken
            self.assertTrue(card)
            for key, score in card:
                self.assertEqual(score, exact[key])          # giong het tung bit
            real = self.compute.score_rows
            self.compute.score_rows = lambda *args: None      # ep tinh tren may chu
            try:
                host = store.search(query, "c", 10, 0.0001, probes=4, where=where)
            finally:
                self.compute.score_rows = real
            self.assertEqual([k for k, _ in card], [k for k, _ in host])
            np.testing.assert_allclose([s for _, s in card], [s for _, s in host], atol=1e-6)

    def test_ordered_copy_equals_scattered_rows_bit_for_bit(self):
        """Ban sao xep theo cum cho dung ket qua cua cach cu (cung khoa, diem giong het tung bit,
        cung thu tu), ke ca khi co ban ghi them / sua / xoa sau luc dung chi muc va khi co bo loc."""
        store, pool = self.approximate_store()
        rng = np.random.default_rng(8)
        queries = [pool["c"][i] for i in (3, 11, 200)]

        def both(where=None, probes=4, limit=10):
            self.compute.ordered_share = 0
            rows = [store.search(q, "c", limit, 0.0001, probes=probes, where=where)
                    for q in queries]
            self.compute.ordered_share = 0.6
            for top_rows in (0, 1 << 30):       # chon top tren card / loc het o may chu
                self.compute.cluster_top_rows = top_rows
                ordered = [store.search(q, "c", limit, 0.0001, probes=probes, where=where)
                           for q in queries]
                self.assertIn("c", self.compute._ordered)      # that su dung ban sao
                self.assertEqual(ordered, rows)                # keys, scores: dung bang ==
            return ordered

        self.assertTrue(all(both()))
        both(where={"group": [1, 2, 3]})
        both(probes=12, limit=40)                              # moi cum
        # them, sua, xoa sau luc dung chi muc
        for i in range(500, 530):
            vector = rng.standard_normal(DIM).astype(np.float32)
            store.upsert(f"k{i}", {n: (vector / np.linalg.norm(vector)) for n in "abc"},
                         {"group": i % 7})
        for i in range(0, 60, 3):
            vector = pool["c"][(i + 7) % 500]
            store.upsert(f"k{i}", {n: vector for n in "abc"}, {"group": i % 7})
        for i in range(1, 60, 5):
            store.delete(f"k{i}")
        self.assertTrue(store._indexes["c"].info()["changed"])
        both()
        both(where={"group": [1, 2, 3]})
        both(probes=12, limit=40)
        # chi muc dung lai: ban sao cu bi bo, ban sao moi duoc dung
        old = self.compute._ordered["c"][1]
        store.build_index("c", Ivf(lists=12, probes=4))
        both()
        self.assertIsNot(self.compute._ordered["c"][1], old)

    def test_ordered_copy_with_ties_and_deleted_rows_equals_scattered_rows(self):
        """Nhieu dong bang diem o ranh gioi va nhieu dong da xoa trong top: card chon theo vi tri,
        ket qua cuoi van phai theo (diem, khoa) giong cach cu, khong thieu dong nao."""
        pool = make("abc", POOL, DIM, np.random.default_rng(6))
        same = pool["c"][5]
        store = EdgeStore(CONFIG, DIM, 8, compute=self.compute)
        for i in range(300):
            vector = same if i % 3 == 0 else pool["c"][i]       # 100 dong giong het nhau
            store.upsert(f"k{i}", {"a": pool["a"][i], "b": pool["b"][i], "c": vector},
                         {"group": i % 7})
        store.build_index("c", Ivf(lists=8, probes=3))
        for i in range(0, 150, 6):
            store.delete(f"k{i}")                   # xoa nhieu dong nam trong top
        for i in range(3, 60, 6):
            store.upsert(f"k{i}", {n: pool[n][i + 1] for n in "abc"}, {"group": i % 7})
        self.compute.cluster_top_rows = 0                           # luon chon top tren card
        for limit in (1, 5, 17, 60):
            for probes in (2, 8):
                self.compute.ordered_share = 0.6
                ordered = store.search(same, "c", limit, 0.0001, probes=probes)
                self.assertIn("c", self.compute._ordered)
                self.compute.ordered_share = 0
                self.assertEqual(ordered, store.search(same, "c", limit, 0.0001, probes=probes))
        self.assertGreater(self.compute.cluster_fallbacks, 0)      # co di nhanh tinh lai o may chu

    def test_ordered_copy_declined_when_it_does_not_fit(self):
        """Khong du bo nho card thi tim gan dung tinh bang cach cu va ket qua van dung."""
        store, pool = self.approximate_store()
        query = pool["c"][11]
        self.compute.ordered_share = 0
        wanted = store.search(query, "c", 10, 0.0001, probes=4)
        self.compute.ordered_share = 1e-9            # khong the du cho
        self.assertEqual(store.search(query, "c", 10, 0.0001, probes=4), wanted)
        self.assertNotIn("c", self.compute._ordered)

    def test_ordered_copy_is_freed_with_the_field_and_the_mirrors(self):
        """Bo nho xep theo cum phai tra lai khi bo truong hoac bo cac ban sao tren card."""
        store, pool = self.approximate_store()
        query = pool["c"][11]
        store.search(query, "c", 10, 0.0001, probes=4)
        self.assertIn("c", self.compute._ordered)
        self.compute.forget("c")
        self.assertNotIn("c", self.compute._ordered)
        store.search(query, "c", 10, 0.0001, probes=4)
        self.assertIn("c", self.compute._ordered)
        self.compute.drop_mirrors()
        self.assertEqual(self.compute._ordered, {})


if __name__ == "__main__":
    unittest.main()
