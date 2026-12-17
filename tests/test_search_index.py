"""Chi muc tim gan dung: quet het cum thi nhu quet toan bo; thay doi sau luc dung van tim thay."""
import os
import shutil
import tempfile
import unittest

import numpy as np
from support import CONFIG, DIM, make

from syngraph import CorruptStore, DurableStore, EdgeStore, Ivf

N = 1500
SETTINGS = Ivf(probes=4, lists=30)


class SearchIndexTest(unittest.TestCase):
    def setUp(self):
        self.pool = make("abc", N + 50, DIM, np.random.default_rng(11))
        self.store = EdgeStore(CONFIG, DIM, 4)
        self.store.bulk_load([(f"k{i}", {name: self.pool[name][i] for name in "abc"},
                               {"odd": i % 2, "rare": int(i % 100 == 0)}) for i in range(N)],
                             approximate=Ivf())
        self.store.build_index("c", SETTINGS)
        self.queries = self.pool["c"][N:N + 30]

    def search(self, query, **options):
        return self.store.search(query, "c", 10, 0.01, **options)

    def assert_same(self, got, want):
        self.assertEqual([key for key, _ in got], [key for key, _ in want])
        np.testing.assert_allclose([s for _, s in got], [s for _, s in want], atol=1e-6)

    def test_probing_every_list_equals_the_full_scan(self):
        for query in self.queries:
            self.assert_same(self.search(query, probes=30), self.search(query))
            self.assert_same(self.search(query, probes=10_000), self.search(query))

    def test_few_lists_find_most_of_the_true_results(self):
        found = total = 0
        for query in self.queries:
            want = {key for key, _ in self.search(query)}
            got = self.search(query, probes=8)
            self.assertEqual(got, sorted(got, key=lambda hit: -hit[1]))
            found += len(want & {key for key, _ in got})
            total += len(want)
        self.assertGreater(found / total, 0.6)

    def test_added_changed_and_deleted_records(self):
        target = self.pool["c"][N + 40]
        self.store.upsert("new", {"c": target})
        self.store.upsert("k5", {"c": self.pool["c"][N + 41]})
        self.assertEqual(self.search(target, probes=1)[0][0], "new")
        self.assertEqual(self.search(self.pool["c"][N + 41], probes=1)[0][0], "k5")
        self.store.delete("new")
        self.assertNotIn("new", [key for key, _ in self.search(target, probes=30)])
        self.store.upsert("again", {"c": target})       # dung lai dong vua xoa
        hits = [key for key, _ in self.search(target, probes=30)]
        self.assertEqual(hits.count("again"), 1)
        self.assertEqual(len(hits), len(set(hits)))
        self.assert_same(self.search(target, probes=30), self.search(target))
        self.assertEqual(self.store.index_info()["c"]["changed"], 2)      # "new" va "again" chung dong
        self.store.build_index("c", SETTINGS)
        self.assertEqual(self.store.index_info()["c"]["changed"], 0)

    def test_narrow_filter_is_exact(self):
        for query in self.queries[:10]:
            self.assert_same(self.search(query, probes=1, where={"rare": 1}),
                             self.search(query, where={"rare": 1}))
        hits = self.search(self.queries[0], probes=2, where={"odd": 1})
        self.assertTrue(all(int(key[1:]) % 2 for key, _ in hits))

    def test_empty_store_missing_fields_and_bad_requests(self):
        empty = EdgeStore(CONFIG, DIM, 4)
        self.assertEqual(empty.build_index("c")["lists"], 0)
        self.assertEqual(empty.search(self.queries[0], "c", 5, probes=3), [])
        empty.upsert("only_a", {"a": self.pool["a"][0]})
        self.assertEqual(empty.search(self.queries[0], "c", 5, 0.01, probes=3), [])
        empty.upsert("later", {"c": self.queries[0]})
        self.assertEqual(empty.search(self.queries[0], "c", 5, probes=3)[0][0], "later")
        self.assertEqual(self.store.build_index("b")["indexed"], N)
        with self.assertRaises(ValueError):
            self.store.search(self.queries[0], "a", 5, probes=3)      # chua dung chi muc
        with self.assertRaises(ValueError):
            self.store.build_index("nope")
        for probes in (0, -1, True, 2.5):
            with self.subTest(probes=probes), self.assertRaises(ValueError):
                self.search(self.queries[0], probes=probes)
        with self.assertRaises(ValueError):
            self.store.search_many(self.queries, "c", 5, fast=True, probes=3)
        self.assertEqual(self.store.search_many(self.queries[:3], "c", 5, probes=3),
                         [self.store.search(q, "c", 5, probes=3) for q in self.queries[:3]])

    def open(self, path):
        store = DurableStore(path, CONFIG, DIM, 4)
        self.addCleanup(store.close)
        return store

    def test_durable_store_keeps_the_index_after_reopening(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = os.path.join(folder, "store")
            with DurableStore(path, CONFIG, DIM, 4) as store:
                store.upsert_many([(f"k{i}", {"c": self.pool["c"][i]}) for i in range(100)])
                store.build_index("c", Ivf(lists=5))
                store.upsert("k0", {"c": self.queries[0]})      # sang dong khac
                before = store.search(self.queries[0], "c", 100, 0.01, probes=2)
                self.assertEqual(store.search(self.queries[0], "c", 3, probes=1)[0][0], "k0")
                info = store.index_info()
            with DurableStore(path, CONFIG, DIM, 4) as store:
                self.assertEqual(store.index_info(), info)
                self.assertEqual(store.search(self.queries[0], "c", 100, 0.01, probes=2), before)

    def test_a_write_after_the_build_is_found_after_a_crash(self):
        """Khong dong kho: ban chup chi co chi muc luc dung; thao tac sau do chay lai tu nhat ky."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = os.path.join(folder, "store")
            store = self.open(path)
            store.upsert_many([(f"k{i}", {"c": self.pool["c"][i]}) for i in range(100)])
            store.build_index("c", Ivf(lists=5))
            store.upsert("late", {"c": self.queries[1]})
            store.delete("k3")
            crashed = os.path.join(folder, "crashed")
            shutil.copytree(path, crashed, ignore=shutil.ignore_patterns("lock"))
            store.close()  # Linux xoa thu muc tam truoc addCleanup; dong sau khi chup ban sao
            with DurableStore(crashed, CONFIG, DIM, 4) as copy:
                self.assertEqual(copy.index_info()["c"]["indexed"], 100)
                self.assertEqual(copy.index_info()["c"]["changed"], 1)
                self.assertEqual(copy.search(self.queries[1], "c", 3, probes=1)[0][0], "late")
                found = {key for key, _ in copy.search(self.pool["c"][3], "c", 100, 0.01, probes=5)}
                self.assertNotIn("k3", found)

    def test_ensure_index_reuses_the_saved_one_only_for_the_same_settings(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = os.path.join(folder, "store")
            with DurableStore(path, CONFIG, DIM, 4) as store:
                store.upsert_many([(f"k{i}", {"c": self.pool["c"][i]}) for i in range(100)])
                self.assertFalse(store.ensure_index("c", Ivf(lists=5))["restored"])
            with DurableStore(path, CONFIG, DIM, 4) as store:
                self.assertTrue(store.ensure_index("c", Ivf(lists=5))["restored"])
                rebuilt = store.ensure_index("c", Ivf(lists=7))
                self.assertFalse(rebuilt["restored"])
                self.assertEqual(rebuilt["lists"], 7)
            with DurableStore(path, CONFIG, DIM, 4) as store:
                self.assertEqual(store.index_info()["c"]["lists"], 7)

    def test_a_store_saved_without_an_index_and_an_empty_index_open(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = os.path.join(folder, "store")
            with DurableStore(path, CONFIG, DIM, 4) as store:
                store.upsert("a", {"c": self.pool["c"][0]})
            with DurableStore(path, CONFIG, DIM, 4) as store:
                self.assertEqual(store.index_info(), {})
                store.delete("a")
                store.build_index("c", Ivf(lists=3))            # kho rong
            with DurableStore(path, CONFIG, DIM, 4) as store:
                self.assertEqual(store.index_info()["c"]["lists"], 0)
                store.upsert("b", {"c": self.pool["c"][1]})
                self.assertEqual(store.search(self.pool["c"][1], "c", 1, probes=1)[0][0], "b")

    def test_a_damaged_saved_index_is_refused_not_ignored(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = os.path.join(folder, "store")
            with DurableStore(path, CONFIG, DIM, 4) as store:
                store.upsert_many([(f"k{i}", {"c": self.pool["c"][i]}) for i in range(50)])
                store.build_index("c", Ivf(lists=4))
            file = os.path.join(path, "snapshot.npz")
            with np.load(file) as data:
                kept = {name: data[name] for name in data.files}
            for name, value in (("index_0_members", np.int64(10 ** 9)),
                                ("index_0_sizes", np.int64(-1))):
                damaged = dict(kept)
                damaged[name] = np.full(1, value) if name.endswith("members") else \
                    np.array([-1, 51, 0, 0], np.int64)
                np.savez(file, **damaged)
                with self.assertRaises(CorruptStore, msg=name):
                    DurableStore(path, CONFIG, DIM, 4)


if __name__ == "__main__":
    unittest.main()
