"""Duong ghi loc tren card phai cho bang giong het tung bit so voi loc tren may chu. Hai ben dung
chung diem tinh tren card (diem NumPy lam tron khac o bit cuoi), nen khac nhau chi co the la do
phan loc."""
import os
import unittest

import numpy as np
from support import assert_matches_rebuild

from syngraph import ChainConfig, EdgeStore

try:
    from syngraph import GpuCompute
    GpuCompute(os.environ.get("SYNBIT_PATH")).close()
    CARD = True
except Exception:       # khong co card NVIDIA hoac khong co Synbit: bo qua ca tep
    CARD = False

DIM = 24
RELATIONS = (("a", "a"), ("a", "b"), ("b", "a"))      # co cap dung chung va cap rieng


def config_for(threshold):
    return ChainConfig(relations=RELATIONS, threshold=threshold, hop_decay=0.8, max_hops=3, beam=3,
                       per_node_limit=4, max_results=5)


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class CardWriteTest(unittest.TestCase):
    def make(self, **options):
        compute = GpuCompute(os.environ.get("SYNBIT_PATH"), **options)
        self.addCleanup(compute.close)
        return compute

    def pool(self, count, seed=3):
        """Vector gom cum (nhieu muc dat nguong) va co ban trung nhau (bang diem)."""
        rng = np.random.default_rng(seed)
        fields = {}
        for name in "ab":
            centres = rng.standard_normal((6, DIM))
            matrix = centres[rng.integers(0, 6, count)] + 0.6 * rng.standard_normal((count, DIM))
            matrix[rng.integers(0, count, count // 6)] = matrix[rng.integers(0, count, count // 6)]
            matrix = matrix.astype(np.float32)
            fields[name] = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        return fields

    def work(self, store, pool, seed=5):
        """Them, thay, them theo lo, xoa; kho phai noi rong giua chung."""
        rng = np.random.default_rng(seed)
        count = len(pool["a"])

        def vectors(i):
            return {name: matrix[i % count] for name, matrix in pool.items()}

        for i in range(150):
            store.upsert(f"k{i}", vectors(i))
        store.upsert_many((f"k{i}", vectors(i)) for i in range(150, 900))
        for step in range(150):
            keys = sorted(store.rows)
            choice = rng.integers(4)
            if choice == 0:
                store.delete(keys[rng.integers(len(keys))])
            elif choice == 1:      # thay vector cua ban ghi da co
                store.upsert(keys[rng.integers(len(keys))], vectors(int(rng.integers(count))))
            else:
                store.upsert(f"n{step}", vectors(int(rng.integers(count))))
        keys = sorted(store.rows)
        changed = rng.choice(len(keys), 120, replace=False)
        store.upsert_many([(keys[i], vectors(int(rng.integers(count)))) for i in changed]
                          + [(f"m{i}", vectors(i)) for i in range(60)])

    def compare(self, threshold, k):
        config = config_for(threshold)
        pool = self.pool(1100)
        card = self.make(write_rows=0, write_batch=0)
        host = self.make(write_rows=10 ** 9, top_limit=0)
        stores = [EdgeStore(config, DIM, k, capacity=256, compute=compute)
                  for compute in (card, host)]
        for store in stores:
            self.work(store, pool)
        got, want = (store.table for store in stores)
        self.assertEqual(stores[0].rows, stores[1].rows)
        for name in ("cut", "ids", "sims"):
            a, b = getattr(got, name), getattr(want, name)
            if name == "sims":
                a, b = a.view(np.uint32), b.view(np.uint32)
            np.testing.assert_array_equal(a, b, err_msg=name)
        self.assertGreater(card._writer.launches, 0, "khong chay tren card")
        self.assertEqual(host._writer.launches, 0)
        assert_matches_rebuild(self, stores[0])
        return stores[0]

    def test_same_table_as_host_filtering(self):
        store = self.compare(threshold=0.5, k=4)
        self.assertTrue(store.table.cut.any())

    def test_same_table_with_wide_lists_and_low_threshold(self):
        self.compare(threshold=0.01, k=40)

    def test_same_table_when_few_pass(self):
        self.compare(threshold=0.97, k=8)

    def test_every_batch_size_scores_same_bits(self):
        """Loi 8 x 8 (nhieu cau) va loi mot cau cho cung bit, ke ca khi so dong khong chia het."""
        compute = self.make()
        for count in (1, 7, 8, 9, 257, 1003):
            matrix = self.pool(count)["a"]
            fields = {"a": matrix}
            queries = self.pool(19, seed=9)["a"]
            one = np.concatenate([compute.scores(fields, "a", q[None], count, 0) for q in queries])
            for size in (2, 8, 9, 19):
                many = compute.scores(fields, "a", queries[:size], count, 0)
                np.testing.assert_array_equal(many.view(np.uint32), one[:size].view(np.uint32),
                                              err_msg=f"{count} dong, lo {size}")
            np.testing.assert_allclose(one, queries @ matrix.T, atol=1e-5)

    def test_mask_copies_only_what_changed(self):
        compute = self.make()
        rng = np.random.default_rng(2)
        used = rng.random(5000) < 0.5
        for changes in (0, 1, 2, 7, 8, 9, 400, 0):
            used = used.copy()
            used[rng.choice(len(used), changes, replace=False)] ^= True
            buffer = compute.mask("test", used)
            np.testing.assert_array_equal(buffer.download(len(used), np.uint32), used)
        used[[0, 1, 2, 4998, 4999]] ^= True      # hai doan o hai dau
        np.testing.assert_array_equal(compute.mask("test", used).download(len(used), np.uint32),
                                      used)

    def test_many_changed_rows_reach_the_copy(self):
        compute = self.make(score_bytes=1 << 16)     # lo nho: phai chia nhieu lan
        matrix = self.pool(3000)["a"].copy()
        fields = {"a": matrix}
        compute.scores(fields, "a", matrix[:1], 3000, 0)
        for rows in ([17], [2999, 0, 5], list(range(1, 2000, 2))):
            for row in rows:
                matrix[row] = -matrix[row]
                compute.changed("a", row, matrix)
            copy = compute._sync("a", matrix).download(matrix.size, np.float32)
            np.testing.assert_array_equal(copy.reshape(DIM, 3000).T, matrix)

    def test_collecting_only_hits_matches_dense_host_scores(self):
        """Chi keo cac muc dat nguong ve (kể cả khi luong tran 'cap' va phai keo ca hang)."""
        pool = self.pool(1100)
        for threshold, k, cap in ((0.5, 4, 4), (0.01, 40, 4), (0.01, 8, 1), (0.97, 8, 4)):
            config = config_for(threshold)
            sparse = self.make(write_rows=10 ** 9, sparse_rows=1, top_limit=0)
            sparse._writer.collect_cap = cap
            dense = self.make(write_rows=10 ** 9, sparse_rows=10 ** 9, top_limit=0)
            stores = [EdgeStore(config, DIM, k, capacity=256, compute=compute)
                      for compute in (sparse, dense)]
            for store in stores:
                self.work(store, pool)
            for name in ("cut", "ids", "sims"):
                a, b = (getattr(store.table, name) for store in stores)
                if name == "sims":
                    a, b = a.view(np.uint32), b.view(np.uint32)
                np.testing.assert_array_equal(a, b, err_msg=f"{name} {threshold} {k} {cap}")
            self.assertGreater(sparse._writer.launches, 0)
            self.assertEqual(dense._writer.launches, 0)

    def test_search_many_scores_whole_batch_on_card_with_identical_bits(self):
        """Tren card moi cau hoi co diem giong het du lo co bao nhieu cau, nen search_many() khong can
        goi tung cau (do: 100k dong, 100 cau: 124 ms khi goi tung cau, 6 ms khi ca lo)."""
        pool = self.pool(400)
        compute = self.make()
        store = EdgeStore(config_for(0.5), DIM, 4, capacity=512, compute=compute)
        store.upsert_many((f"k{i}", {name: matrix[i] for name, matrix in pool.items()})
                          for i in range(400))
        rng = np.random.default_rng(11)
        queries = []
        for i in range(37):
            query = pool["a"][i] + 0.05 * rng.standard_normal(DIM).astype(np.float32)
            queries.append((query / np.linalg.norm(query)).astype(np.float32))
        calls = []
        original = compute.search
        compute.search = lambda fields, name, qs, *rest: calls.append(len(qs)) or original(
            fields, name, qs, *rest)
        try:
            for limit in (1, 5, 40, 300):       # 300 > top_limit: duong keo diem ve
                alone = [store.search(q, "a", limit, 0.01) for q in queries]
                calls.clear()
                for fast in (False, True):
                    self.assertEqual(store.search_many(queries, "a", limit, 0.01, fast=fast), alone)
                self.assertEqual(calls, [37, 37], f"limit {limit}: card duoc goi {calls}")
            self.assertEqual(store.search_many(queries[:3], "a", 5, 0.01, probes=None),
                             [store.search(q, "a", 5, 0.01) for q in queries[:3]])
        finally:
            compute.search = original

    def test_batch_of_only_new_records_has_no_holders_to_repair(self):
        """Lo toan ban ghi moi: khong ai giu dong bi bo, khong phai quet bang (28 ms o 300k dong)."""
        pool = self.pool(300)
        store = EdgeStore(config_for(0.5), DIM, 4, compute=self.make())
        store.upsert_many((f"k{i}", {name: matrix[i] for name, matrix in pool.items()})
                          for i in range(200))
        for rows in (np.zeros(0, np.int32), np.array([], np.int64)):
            found = store.compute.holders(store.table, len(store.keys), rows)
            self.assertEqual(len(found), len(store.table.ids))
            for affected in found:
                self.assertEqual(len(affected), 0)
                self.assertTrue(np.issubdtype(affected.dtype, np.integer))
        store.upsert_many((f"n{i}", {name: matrix[i] for name, matrix in pool.items()})
                          for i in range(200, 230))
        assert_matches_rebuild(self, store)

    def test_small_stores_and_single_writes_stay_on_host(self):
        pool = self.pool(60)
        rows = lambda i: {name: matrix[i] for name, matrix in pool.items()}
        small = self.make()                    # kho nho hon ngung mac dinh
        store = EdgeStore(config_for(0.5), DIM, 4, compute=small)
        store.upsert_many((f"k{i}", rows(i)) for i in range(40))
        store.delete("k3")
        self.assertEqual(small._writer.launches, 0)
        single = self.make(write_rows=0, sparse_rows=0)   # du lon, nhung moi lan chi them mot ban ghi
        store = EdgeStore(config_for(0.5), DIM, 4, compute=single)
        for i in range(40):
            store.upsert(f"k{i}", rows(i))
        self.assertEqual(len(single._writer._runners), 1)  # chi kernel gom, khong loc tren card
        store.upsert_many((f"m{i}", rows(i)) for i in range(40, 60))
        self.assertGreater(single._writer.launches, 0)
        store.delete("k3")                     # xoa: tim ai giu dong bi bo luon chay tren card
        launches = single._writer.launches
        store.delete("k4")
        self.assertGreater(single._writer.launches, launches)

    def test_table_too_large_for_kernels_falls_back_to_host(self):
        from syngraph.card_walk import CardWalker
        config, pool = config_for(0.5), self.pool(300)
        card = self.make(write_rows=0, write_batch=0)
        host = self.make(write_rows=10 ** 9, top_limit=0)
        stores = [EdgeStore(config, DIM, 4, capacity=256, compute=compute) for compute in (card, host)]
        original = CardWalker.__dict__["fits"]
        CardWalker.fits = staticmethod(lambda table: False)
        try:
            for store in stores:
                self.work(store, pool)
        finally:
            CardWalker.fits = original
        self.assertEqual(card._writer.launches, 0)
        for name in ("cut", "ids", "sims"):
            np.testing.assert_array_equal(getattr(stores[0].table, name), getattr(stores[1].table, name))

    def test_warm_loads_write_kernels(self):
        compute = self.make(write_rows=0)
        store = EdgeStore(config_for(0.5), DIM, 4, compute=compute)
        pool = self.pool(20)
        for i in range(20):
            store.upsert(f"k{i}", {name: matrix[i] for name, matrix in pool.items()})
        store.warm()
        self.assertEqual(len(compute._writer._runners), 5)


if __name__ == "__main__":
    unittest.main()
