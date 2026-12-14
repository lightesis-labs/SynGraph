"""Sau moi chuoi them/sua/xoa, bang cua kho phai giong bang dung lai tu dau.

Cac lop con chay lai dung cac bai do voi duong tinh khac (card, ban nen, MLX) hoac vector tren dia.
"""
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np

from support import CONFIG, DIM, POOL, ROOT, assert_matches_rebuild, make

from syngraph import (CompressedCompute, EdgeStore, GpuCompute, MlxCompute, live_search,
                        traverse)
from syngraph.vectors import DiskVectors


class StoreTest(unittest.TestCase):
    compute = None      # CPU

    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.pool = make("abc", POOL, DIM, self.rng)

    def new_store(self, k, **options):
        return EdgeStore(CONFIG, DIM, k, compute=self.compute, **options)

    def vectors(self, i):
        picked = {name: matrix[i] for name, matrix in self.pool.items()}
        if i % 17 == 0:
            del picked["b"]     # truong vector co the thieu
        return picked

    def churn(self, store, operations):
        for _ in range(operations):
            keys = sorted(store.rows)
            choice = self.rng.random()
            if keys and choice < 0.2:
                store.delete(keys[self.rng.integers(len(keys))])
            elif keys and choice < 0.45:
                store.upsert(keys[self.rng.integers(len(keys))],
                             self.vectors(int(self.rng.integers(POOL))))
            else:
                store.upsert(f"record-{self.rng.integers(2**62)}",
                             self.vectors(int(self.rng.integers(POOL))))

    def test_incremental_matches_rebuild(self):
        for k in (2, 8):
            store = self.new_store(k, capacity=4)
            for _ in range(5):
                self.churn(store, 120)
                assert_matches_rebuild(self, store)
            if k == 2:
                self.assertTrue(store.table.cut.any(), "test phai di qua danh sach bi cat")

    def test_save_load_and_keep_editing(self):
        store = self.new_store(4)
        self.churn(store, 300)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "edges.npz")
            store.save(path)
            loaded = EdgeStore.load(path, CONFIG, compute=self.compute)
            with self.assertRaises(ValueError):
                EdgeStore.load(path, replace(CONFIG, threshold=0.6))
        self.assertEqual(loaded.rows, store.rows)
        self.churn(loaded, 100)
        assert_matches_rebuild(self, loaded)
        allowed = self.rng.random(len(loaded.keys)) < 0.5
        visible = allowed & loaded._used()
        for seed in sorted(loaded.rows.values())[:20]:
            want = traverse({seed: 1.0}, lambda n, r: live_search(
                loaded.fields, CONFIG.relations[r], n, visible, CONFIG), CONFIG)
            got = traverse({seed: 1.0}, loaded.neighbors(allowed), CONFIG)
            self.assertEqual(sorted(i for i, _ in got), sorted(i for i, _ in want))

    def test_bulk_build_then_edit(self):
        records = [(f"bulk-{i}", self.vectors(i)) for i in range(200)]
        store = EdgeStore.build(CONFIG, DIM, 4, records, compute=self.compute)
        self.assertEqual(len(store), 200)
        assert_matches_rebuild(self, store)
        self.churn(store, 100)
        assert_matches_rebuild(self, store)
        with self.assertRaises(ValueError):
            EdgeStore.build(CONFIG, DIM, 4, records[:1] * 2)

    def test_rejected_write_changes_nothing(self):
        store = self.new_store(4)
        store.upsert("first", self.vectors(1))
        for bad in ({"a": np.ones(DIM)}, {"a": np.ones(3)}, {"other": self.pool["a"][0]},
                    {"a": np.full(DIM, np.nan)}):
            with self.assertRaises(ValueError):
                store.upsert("second", bad)
        for bad_key, error in ((3, TypeError), ("nul\x00", ValueError), ("\ud800", ValueError)):
            with self.assertRaises(error):
                store.upsert(bad_key, self.vectors(2))
        with self.assertRaises(KeyError):
            store.delete("second")
        self.assertEqual(list(store.rows), ["first"])

    def test_batches_match_rebuild_through_churn(self):
        store = self.new_store(2, capacity=4)
        for step in range(8):
            existing = sorted(store.rows)[:6]
            records = [(key, self.vectors(int(self.rng.integers(POOL)))) for key in existing]
            records += [(f"batch-{step}-{i}", self.vectors(int(self.rng.integers(POOL))))
                        for i in range(15)]
            rows = store.upsert_many(iter(records))
            self.assertEqual(rows, [store.rows[key] for key, _ in records])
            assert_matches_rebuild(self, store)
            for key in sorted(store.rows)[::7]:
                store.delete(key)
            assert_matches_rebuild(self, store)
        self.assertTrue(store.table.cut.any())

    def test_batch_rejection_is_before_mutation(self):
        store = self.new_store(4)
        store.upsert("first", self.vectors(1))
        before = store.table.ids.copy()
        good = ("first", self.vectors(2))
        for records in ([good, good], [good, ("bad", {"a": [1]})],
                        [good, ("bad", {"a": np.full(DIM, np.nan)})],
                        [good, (3, {})], [good, ("bad", [])]):
            with self.assertRaises((ValueError, TypeError)):
                store.upsert_many(records)
            np.testing.assert_array_equal(store.table.ids, before)
        def broken():
            yield good
            raise RuntimeError("input failed")
        with self.assertRaises(RuntimeError):
            store.upsert_many(broken())
        self.assertEqual(store.upsert_many([]), [])
        np.testing.assert_array_equal(store.table.ids, before)
        np.testing.assert_array_equal(store.fields["a"][store.rows["first"]], self.vectors(1)["a"])


class SharedComputeTest(StoreTest):
    """Mot doi tuong tinh dung chung cho ca lop; lop con chon loai."""

    make_compute = None

    @classmethod
    def setUpClass(cls):
        try:
            cls.compute = cls.make_compute()
        except (ImportError, OSError, RuntimeError) as error:
            raise unittest.SkipTest(f"{cls.__name__} khong chay duoc tren may nay: {error}")

    @classmethod
    def tearDownClass(cls):
        cls.compute.close()


class HitsTest(unittest.TestCase):
    """hits() phai cho dung tap muc >= nguong nhu ban CPU, ke ca khi nguong rat thap (nhieu muc),
    rat cao (khong muc nao), va khi so ban ghi khong chia het cho cac manh."""

    def check(self, compute, count, floors):
        rng = np.random.default_rng(5)
        matrix = rng.standard_normal((count + 3, 48)).astype(np.float32)   # chua dung het
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        queries = matrix[[0, count // 2, count - 1]]
        fields = {"f": matrix}
        from syngraph import CpuCompute
        for floor in floors:
            got = compute.hits(fields, "f", queries, count, floor)
            want = CpuCompute().hits(fields, "f", queries, count, floor)
            self.assertEqual(len(got), len(want))
            for (ids, sims), (want_ids, want_sims) in zip(got, want):
                order, want_order = np.argsort(ids), np.argsort(want_ids)
                np.testing.assert_array_equal(ids[order], want_ids[want_order])
                np.testing.assert_allclose(sims[order], want_sims[want_order], atol=1e-5)
                self.assertTrue((ids < count).all())

    def test_every_compute_matches_cpu(self):
        for make_compute in (GpuCompute, CompressedCompute, MlxCompute):
            try:
                compute = make_compute()
            except (ImportError, OSError, RuntimeError):
                continue
            with self.subTest(make_compute.__name__):
                try:
                    # 0.25: vai muc moi hang; 0.0 va -2.0: vuot 'cap' o nhieu manh -> duong day du;
                    # 0.99999: chi con chinh cau hoi; 2.0: khong muc nao.
                    self.check(compute, 4099, (0.25, 0.0, -2.0, 0.99999, 2.0))
                    self.check(compute, 7, (-2.0, 0.0))     # it hon mot manh
                finally:
                    compute.close()

    def test_empty_inputs(self):
        from syngraph import CpuCompute
        fields = {"f": np.zeros((4, 8), np.float32)}
        self.assertEqual(CpuCompute().hits(fields, "f", np.zeros((0, 8), np.float32), 4, 0.5), [])
        ids, sims = CpuCompute().hits(fields, "f", np.zeros((1, 8), np.float32), 0, 0.5)[0]
        self.assertEqual((len(ids), len(sims)), (0, 0))


class GpuStoreTest(SharedComputeTest):
    """Tinh diem tren card NVIDIA; ban doi chieu van la CPU."""
    make_compute = GpuCompute


class CompressedStoreTest(SharedComputeTest):
    make_compute = CompressedCompute


class MlxStoreTest(SharedComputeTest):
    make_compute = MlxCompute


# Lop goc chi la khuon; khong cho unittest chay rieng no.
del SharedComputeTest


class DiskStoreTest(StoreTest):
    """Vector nam trong tep anh xa; dong bo di chi dung lai sau release_retired()."""

    def setUp(self):
        super().setUp()
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.stores = 0

    def new_store(self, k, **options):
        self.stores += 1
        vectors = DiskVectors(os.path.join(self.folder.name, str(self.stores)))
        return super().new_store(k, vectors=vectors, **options)

    def churn(self, store, operations):
        for start in range(0, operations, 40):
            super().churn(store, min(40, operations - start))
            store.release_retired()


class OldFormatTest(unittest.TestCase):
    def test_file_written_before_this_version_still_loads(self):
        """tests/data/edges_v1.npz do ma ban dau (truoc khi co kho ben) ghi ra."""
        config = replace(CONFIG, relations=(("c", "a"), ("a", "c")), max_hops=2)
        store = EdgeStore.load(os.path.join(ROOT, "tests", "data", "edges_v1.npz"), config)
        self.assertEqual(sorted(store.rows), sorted(f"old-{i}" for i in range(9) if i != 4))
        self.assertEqual(int((store.table.ids >= 0).sum()), 28)
        assert_matches_rebuild(self, store)
        store.upsert("new", {"a": store.fields["a"][0].copy(), "c": store.fields["c"][0].copy()})
        assert_matches_rebuild(self, store)
        store.upsert_many([("batch", {"a": store.fields["a"][0].copy(),
                                       "c": store.fields["c"][0].copy()})])
        assert_matches_rebuild(self, store)


if __name__ == "__main__":
    unittest.main()
