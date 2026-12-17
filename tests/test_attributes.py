"""Thuoc tinh cua ban ghi va loc 'where': dung ket qua, kiem dau vao, ben qua mo lai, nhat ky cu."""
import json
import os
import tempfile
import threading
import unittest

import numpy as np
from support import CONFIG, DIM, POOL, make

from syngraph import CorruptStore, DurableStore, EdgeStore

LANGS = ("vi", "en", "fr")


def vectors_of(pool, i):
    return {name: matrix[i] for name, matrix in pool.items()}


def attributes_of(i):
    return {"lang": LANGS[i % 3], "year": 2020 + i % 4}


class StoreAttributesTest(unittest.TestCase):
    def setUp(self):
        self.pool = make("abc", POOL, DIM, np.random.default_rng(5))
        # capacity nho de ep kho phai lon them (mang ma thuoc tinh cung phai lon theo)
        self.store = EdgeStore(CONFIG, DIM, 8, capacity=4)
        for i in range(90):
            self.store.upsert(f"k{i}", vectors_of(self.pool, i), attributes_of(i))
        self.query = self.pool["c"][0]

    def keys_where(self, **where):
        return {key for i in range(90) if all(
            attributes_of(i)[name] in (value if isinstance(value, list) else [value])
            for name, value in where.items()) for key in [f"k{i}"]}

    def test_where_equals_filtering_by_allowed_keys(self):
        for where in ({"lang": "vi"}, {"lang": ["vi", "fr"]}, {"lang": "en", "year": 2021},
                      {"year": [2020, 2023]}):
            with self.subTest(where=where):
                allowed = self.keys_where(**where)
                got = self.store.search(self.query, "c", 200, 0.01, where=where)
                want = self.store.search(self.query, "c", 200, 0.01, allowed_keys=allowed)
                self.assertEqual(got, want)
                self.assertTrue(got and {key for key, _ in got} <= allowed)

    def test_where_and_allowed_keys_must_both_hold(self):
        allowed = {f"k{i}" for i in range(0, 90, 2)}
        got = self.store.search(self.query, "c", 200, 0.01, allowed_keys=allowed,
                                where={"lang": "vi"})
        both = allowed & self.keys_where(lang="vi")
        self.assertEqual(got, self.store.search(self.query, "c", 200, 0.01, allowed_keys=both))
        self.assertTrue(got and {key for key, _ in got} <= both)

    def test_unknown_name_or_value_or_empty_list_match_nothing(self):
        for where in ({"nope": "x"}, {"lang": "de"}, {"lang": []}, {"lang": "vi", "nope": 1},
                      {"year": 1999}):
            with self.subTest(where=where):
                self.assertEqual(self.store.search(self.query, "c", 10, 0.01, where=where), [])
                self.assertEqual(self.store.search_many([self.query], "c", 10, 0.01, where=where,
                                                        fast=True), [[]])
                self.assertEqual(self.store.expand({"k0": 1.0}, where=where), [])

    def test_empty_where_filters_nothing(self):
        self.assertEqual(self.store.search(self.query, "c", 20, 0.01, where={}),
                         self.store.search(self.query, "c", 20, 0.01))

    def test_search_many_and_expand_with_where(self):
        queries = [self.pool["c"][i] for i in (0, 7, 33)]
        where = {"lang": "vi"}
        for fast in (False, True):
            many = self.store.search_many(queries, "c", 15, 0.01, where=where, fast=fast)
            for query, got in zip(queries, many):
                one = self.store.search(query, "c", 15, 0.01, where=where)
                self.assertEqual([key for key, _ in got], [key for key, _ in one])
        got = self.store.expand({"k0": 1.0}, where={"lang": ["vi", "en"]})
        self.assertTrue({key for key, _ in got} <= self.keys_where(lang=["vi", "en"]))

    def test_replace_keep_clear_and_set(self):
        store = self.store
        store.upsert("k1", vectors_of(self.pool, 100))              # None: giu nguyen
        self.assertEqual(store.get_attributes("k1"), attributes_of(1))
        store.upsert("k1", vectors_of(self.pool, 101), {"lang": "de"})   # thay het
        self.assertEqual(store.get_attributes("k1"), {"lang": "de"})
        store.upsert("k1", vectors_of(self.pool, 102), {})          # {}: xoa het
        self.assertEqual(store.get_attributes("k1"), {})
        store.set_attributes("k1", {"year": 5})
        self.assertEqual(store.get_attributes("k1"), {"year": 5})
        self.assertIn("k1", {key for key, _ in store.search(
            self.pool["c"][102], "c", 5, 0.01, where={"year": 5})})
        self.assertEqual(store.search(self.pool["c"][102], "c", 5, 0.01, where={"lang": "de"}), [])
        with self.assertRaises(KeyError):
            store.set_attributes("missing", {"a": 1})
        with self.assertRaises(KeyError):
            store.get_attributes("missing")

    def test_where_mask_is_reused_until_attributes_change(self):
        store = self.store
        where = store.check_where({"lang": "vi"})
        first = store._where_mask(where)
        self.assertIs(store._where_mask(where), first)              # khong tinh lai
        self.assertFalse(first.flags.writeable)                     # nguoi goi khong sua duoc
        store.upsert("plain", vectors_of(self.pool, 300))           # khong thuoc tinh: cung dong dung lai
        self.assertEqual(len(store._where_mask(where)), len(store.keys))

        def check(why):
            got = store.search(self.query, "c", 200, 0.01, where={"lang": "vi"})
            want = store.search(self.query, "c", 200, 0.01, allowed_keys={
                key for key, attrs in store.attributes.items() if attrs.get("lang") == "vi"})
            self.assertEqual(got, want, why)
            self.assertTrue(got, why)

        check("start")
        store.upsert("k1", vectors_of(self.pool, 101), {"lang": "vi"})      # doi thuoc tinh
        check("upsert")
        store.set_attributes("k2", {"lang": "vi"})
        check("set_attributes")
        store.set_attributes("k0", {"lang": "de"})                          # dang la 'vi' thanh khac
        check("move away")
        store.delete("k3")
        check("delete")
        store.upsert("fresh", vectors_of(self.pool, 301), {"lang": "vi"})   # dong moi, co the dung lai dong cu
        self.assertIn("fresh", {key for key, _ in store.search(
            self.pool["c"][301], "c", 5, 0.01, where={"lang": "vi"})})
        for i in range(400, 460):                                           # kho phai lon them
            store.upsert(f"grow{i}", vectors_of(self.pool, i), {"lang": "vi", "new": i})
        check("grow")
        self.assertEqual(store.search(self.query, "c", 5, 0.01, where={"colour": "red"}), [])
        store.set_attributes("k5", {"colour": "red"})                       # ten thuoc tinh moi
        self.assertEqual([key for key, _ in store.search(
            self.pool["c"][5], "c", 5, 0.01, where={"colour": "red"})], ["k5"])

    def test_deleted_and_reused_rows_carry_no_attributes(self):
        store = self.store
        store.delete("k3")
        self.assertNotIn("k3", store.attributes)
        store.upsert("fresh", vectors_of(self.pool, 200))           # co the dung lai dong cua k3
        self.assertEqual(store.get_attributes("fresh"), {})
        for key, _ in store.search(self.pool["c"][3], "c", 300, 0.01, where={"lang": "vi"}):
            self.assertNotEqual(key, "fresh")

    def test_batch_with_and_without_attributes(self):
        store = self.store
        rows = store.upsert_many([("k2", vectors_of(self.pool, 300)),
                                  ("new1", vectors_of(self.pool, 301), {"lang": "vi"}),
                                  ("new2", vectors_of(self.pool, 302), {})])
        self.assertEqual(len(rows), 3)
        self.assertEqual(store.get_attributes("k2"), attributes_of(2))      # giu nguyen
        self.assertEqual(store.get_attributes("new1"), {"lang": "vi"})
        self.assertEqual(store.get_attributes("new2"), {})

    def test_bad_attributes_change_nothing(self):
        store = self.store
        before = (dict(store.attributes), len(store), store.rows.copy())
        bad = [{"lang": True}, {"lang": 1.5}, {"lang": None}, {"lang": ["vi"]}, {1: "x"},
               {"": "x"}, {"n" * 65: "x"}, {"lang": "x" * 257}, {"year": 2**53 + 1},
               {f"a{i}": 1 for i in range(33)}, "vi", ["lang"]]
        for attributes in bad:
            with self.subTest(attributes=str(attributes)[:40]):
                with self.assertRaises((TypeError, ValueError)):
                    store.upsert("k1", vectors_of(self.pool, 9), attributes)
                with self.assertRaises((TypeError, ValueError)):
                    store.upsert_many([("z", vectors_of(self.pool, 8), {"ok": 1}),
                                       ("y", vectors_of(self.pool, 7), attributes)])
                with self.assertRaises((TypeError, ValueError)):
                    store.set_attributes("k1", attributes)
        with self.assertRaises(ValueError):
            store.upsert_many([("z", vectors_of(self.pool, 8), {}, "extra")])
        for where in ({"lang": True}, {"lang": 1.5}, {"lang": [None]}, {"": "x"}, "vi", ["lang"]):
            with self.subTest(where=str(where)):
                with self.assertRaises((TypeError, ValueError)):
                    store.search(self.query, "c", 5, 0.01, where=where)
        self.assertEqual((dict(store.attributes), len(store), store.rows), before)

    def test_limits_are_accepted_at_the_edge(self):
        attributes = {f"a{i}": i for i in range(32)}
        attributes["a0"] = "x" * 256
        attributes["a1"] = -(2**53)
        self.store.set_attributes("k1", attributes)
        self.assertEqual(self.store.get_attributes("k1"), attributes)

    def test_python_equal_values_stay_distinct(self):
        """1 va '1' la hai gia tri khac nhau (khong ep kieu ngam)."""
        self.store.set_attributes("k1", {"x": 1})
        self.store.set_attributes("k2", {"x": "1"})
        def keys(value):
            """Cau hoi la vector cua chinh k1 va k2 de ca hai deu qua nguong."""
            found = set()
            for i in (1, 2):
                found |= {key for key, _ in self.store.search(
                    self.pool["c"][i], "c", 300, 0.5, where={"x": value})}
            return found
        self.assertEqual(keys(1), {"k1"})
        self.assertEqual(keys("1"), {"k2"})

    def test_save_and_load_keep_attributes(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = os.path.join(folder, "edges.npz")
            self.store.delete("k5")
            self.store.save(path)
            loaded = EdgeStore.load(path, CONFIG)
        self.assertEqual(loaded.attributes, self.store.attributes)
        self.assertEqual(loaded.search(self.query, "c", 200, 0.01, where={"lang": "en"}),
                         self.store.search(self.query, "c", 200, 0.01, where={"lang": "en"}))

    def test_build_and_bulk_load_take_attributes(self):
        records = [(f"k{i}", vectors_of(self.pool, i), attributes_of(i)) for i in range(30)]
        records.append(("plain", vectors_of(self.pool, 30)))
        built = EdgeStore.build(CONFIG, DIM, 8, records)
        self.assertEqual(built.get_attributes("k4"), attributes_of(4))
        self.assertEqual(built.get_attributes("plain"), {})
        with self.assertRaises(TypeError):
            EdgeStore.build(CONFIG, DIM, 8, [("a", vectors_of(self.pool, 1), {"x": 1.5})])

    def test_restore_rejects_attributes_of_unknown_keys(self):
        state = self.store.state()
        fresh = EdgeStore(CONFIG, DIM, 8, capacity=len(state["alive"]))
        with self.assertRaises(ValueError):
            fresh.restore(state["keys"], state["alive"], state["ids"], state["sims"], state["cut"],
                          {"ghost": {"lang": "vi"}})


class DurableAttributesTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = os.path.join(self.folder.name, "store")
        self.pool = make("abc", POOL, DIM, np.random.default_rng(6))

    def open(self, **options):
        store = DurableStore(self.path, CONFIG, DIM, 4, **options)
        self.addCleanup(store.close)
        return store

    def abandon(self, store):
        store._release()

    def fill(self, store):
        store.upsert("a", vectors_of(self.pool, 1), {"lang": "vi", "year": 2020})
        store.upsert("b", vectors_of(self.pool, 2))
        store.upsert_many([("c", vectors_of(self.pool, 3), {"lang": "en"}),
                           ("d", vectors_of(self.pool, 4))])
        store.set_attributes("b", {"lang": "fr"})
        store.upsert("a", vectors_of(self.pool, 5))                     # giu thuoc tinh cua a
        store.upsert("d", vectors_of(self.pool, 6), {"lang": "vi"})     # them thuoc tinh cho d
        store.upsert("c", vectors_of(self.pool, 7), {})                 # xoa thuoc tinh cua c
        store.delete("b")
        store.upsert("b", vectors_of(self.pool, 8))                     # b moi: khong thuoc tinh
        return {"a": {"lang": "vi", "year": 2020}, "b": {}, "c": {}, "d": {"lang": "vi"}}

    def check(self, store, expected):
        self.assertEqual({key: store.get_attributes(key) for key in expected}, expected)
        vi = {key for key, found in expected.items() if found.get("lang") == "vi"}
        for i in (5, 6):        # vector hien tai cua a va cua d
            got = store.search(self.pool["c"][i], "c", 10, 0.5, where={"lang": "vi"})
            self.assertEqual(got, store.search(self.pool["c"][i], "c", 10, 0.5, allowed_keys=vi))
            self.assertEqual(len(got), 1)

    def test_replay_after_crash_and_after_clean_close(self):
        for clean in (False, True):
            with self.subTest(clean=clean):
                self.path = os.path.join(self.folder.name, f"s-{clean}")
                store = self.open()
                expected = self.fill(store)
                self.check(store, expected)
                store.close() if clean else self.abandon(store)
                store = self.open()
                self.check(store, expected)
                store.checkpoint()
                self.abandon(store)
                self.check(self.open(), expected)

    def test_journal_record_kinds(self):
        """PUT khi thuoc tinh khong doi, ban khac ghi ro thuoc tinh: nhat ky khong phinh vo ich."""
        store = self.open()
        store.upsert("a", vectors_of(self.pool, 1), {"lang": "vi"})
        size = store._journal.size
        store.upsert("a", vectors_of(self.pool, 2))
        plain = store._journal.size - size
        size = store._journal.size
        store.upsert("a", vectors_of(self.pool, 3), {"lang": "vi"})      # giong het: van la PUT
        self.assertEqual(store._journal.size - size, plain)
        size = store._journal.size
        store.upsert("a", vectors_of(self.pool, 4), {"lang": "en"})
        self.assertGreater(store._journal.size - size, plain)

    def test_old_snapshot_without_attributes_or_checksums_opens(self):
        store = self.open()
        for i in range(20):
            store.upsert(f"k{i}", vectors_of(self.pool, i))
        store.close()
        snapshot = os.path.join(self.path, "snapshot.npz")
        with np.load(snapshot, allow_pickle=False) as data:
            kept = {name: data[name] for name in data.files
                    if name not in ("attributes", "row_crc")}
        with open(snapshot, "wb") as f:
            np.savez(f, **kept)
        with self.assertLogs("syngraph.vectors", "WARNING"):
            store = self.open()
        self.assertEqual(len(store), 20)
        self.assertEqual(store.get_attributes("k3"), {})
        store.upsert("k3", vectors_of(self.pool, 99), {"lang": "vi"})
        store.close()
        store = self.open()          # ban chup moi da co ma kiem va thuoc tinh
        self.assertEqual(store.get_attributes("k3"), {"lang": "vi"})

    def test_inconsistent_attributes_in_snapshot_are_reported(self):
        store = self.open()
        store.upsert("a", vectors_of(self.pool, 1), {"lang": "vi"})
        store.close()
        snapshot = os.path.join(self.path, "snapshot.npz")
        with np.load(snapshot, allow_pickle=False) as data:
            kept = {name: data[name] for name in data.files}
        kept["attributes"] = np.frombuffer(json.dumps({"ghost": {"x": 1}}).encode(), np.uint8)
        with open(snapshot, "wb") as f:
            np.savez(f, **kept)
        with self.assertRaises(CorruptStore):
            DurableStore(self.path, CONFIG, DIM, 4)

    def test_unreadable_attributes_in_journal_are_reported(self):
        store = self.open()
        store.upsert("a", vectors_of(self.pool, 1), {"lang": "vi"})
        self.abandon(store)
        with self.assertRaises(CorruptStore):
            DurableStore._read_json(b"\x05\x00\x00\x00{no", 0)
        with self.assertRaises(CorruptStore):
            DurableStore._read_json(b"\x01", 0)

    def test_failed_write_with_bad_attributes_leaves_store_usable(self):
        store = self.open()
        store.upsert("a", vectors_of(self.pool, 1), {"lang": "vi"})
        with self.assertRaises(TypeError):
            store.upsert("a", vectors_of(self.pool, 2), {"lang": 1.5})
        with self.assertRaises(TypeError):
            store.upsert_many([("b", vectors_of(self.pool, 3), {"lang": True})])
        with self.assertRaises(KeyError):
            store.set_attributes("ghost", {"x": 1})
        self.assertEqual(store.get_attributes("a"), {"lang": "vi"})
        self.assertEqual(len(store), 1)
        store.upsert("b", vectors_of(self.pool, 3))       # kho van dung duoc

    def test_concurrent_writers_and_readers(self):
        store = self.open()
        errors = []

        def write(offset):
            try:
                for i in range(40):
                    n = offset + i
                    store.upsert(f"w{n}", vectors_of(self.pool, n), attributes_of(n))
            except BaseException as error:        # noqa: BLE001 - de bao lai cho luong chinh
                errors.append(error)

        def read():
            try:
                for _ in range(40):
                    store.search(self.pool["c"][0], "c", 5, 0.01, where={"lang": "vi"})
            except BaseException as error:        # noqa: BLE001
                errors.append(error)

        threads = [threading.Thread(target=write, args=(100 * t,)) for t in range(3)]
        threads += [threading.Thread(target=read) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.abandon(store)
        store = self.open()
        self.assertEqual(len(store), 120)
        for t in range(3):
            for i in range(40):
                self.assertEqual(store.get_attributes(f"w{100 * t + i}"), attributes_of(100 * t + i))


if __name__ == "__main__":
    unittest.main()
