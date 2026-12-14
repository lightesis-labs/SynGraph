"""Lien ket nguoi dung khai bao, duong di, gioi han khi duyet, liet ke va lay lai ban ghi."""
import os
import tempfile
import threading
import unittest

import numpy as np
from support import CONFIG, DIM, POOL, make

from syngraph import DurableStore, EdgeStore

ALONE = ("p", "q", "r", "s")       # ban ghi khong co canh giong nhau voi ai (vector truc giao)


def vectors_of(pool, i):
    return {name: matrix[i] for name, matrix in pool.items()}


def lonely(store):
    """Cac ban ghi ALONE chi noi duoc voi nhau bang lien ket khai bao."""
    for i, key in enumerate(ALONE):
        vector = np.zeros(DIM, np.float32)
        vector[i] = 1
        store.upsert(key, {"a": vector})


def check_path(test, store, seeds, key, score, path):
    """Duong di phai noi tu mot hat giong toi key, moi buoc la canh that, tich ra dung diem."""
    test.assertTrue(path)
    test.assertIn(path[0]["from"], seeds)
    test.assertEqual(path[-1]["to"], key)
    value, at = seeds[path[0]["from"]], path[0]["from"]
    for step in path:
        test.assertEqual(step["from"], at)
        at = step["to"]
        value = value * step["strength"] * store.config.hop_decay
        if "link" in step:
            source, target = step["from"], step["to"]
            if step["direction"] == "in":
                source, target = target, source
            test.assertIn((source, target, step["link"], step["strength"]), store.links(source))
        else:
            query, target = step["relation"]
            got = float(store.get(step["to"])["vectors"][target]
                        @ store.get(step["from"])["vectors"][query])
            test.assertAlmostEqual(got, step["strength"], places=5)
            test.assertGreaterEqual(step["strength"], store.config.threshold - 1e-6)
    test.assertEqual(value, score)


class LinkTest(unittest.TestCase):
    def setUp(self):
        self.store = EdgeStore(CONFIG, DIM, 8, capacity=4)
        lonely(self.store)

    def test_links_drive_traversal_and_explain_it(self):
        self.store.link("p", "q", "has", 0.9)
        self.store.link("q", "r", "needs", 0.5)
        got = self.store.expand({"p": 1.0}, paths=True)
        self.assertEqual([(key, score) for key, score, _ in got], self.store.expand({"p": 1.0}))
        self.assertEqual([key for key, _, _ in got], ["q", "r"])
        self.assertAlmostEqual(got[0][1], 0.9 * 0.8)
        self.assertAlmostEqual(got[1][1], 0.9 * 0.8 * 0.5 * 0.8)
        for key, score, path in got:
            check_path(self, self.store, {"p": 1.0}, key, score, path)
        self.assertEqual(got[1][2], [
            {"from": "p", "to": "q", "strength": 0.9, "direction": "out", "link": "has"},
            {"from": "q", "to": "r", "strength": 0.5, "direction": "out", "link": "needs"}])

    def test_direction_depth_strength_and_selection(self):
        self.store.link_many([("p", "q", "has", 0.9), ("q", "r", "needs", 0.5), ("s", "p", "has")])
        keys = lambda **options: [key for key, _ in self.store.expand({"p": 1.0}, **options)]
        self.assertEqual(keys(), ["q", "r"])
        self.assertEqual(keys(direction="in"), ["s"])
        self.assertEqual(sorted(keys(direction="both")), ["q", "r", "s"])
        self.assertEqual(keys(max_hops=1), ["q"])
        self.assertEqual(keys(min_strength=0.6), ["q"])
        self.assertEqual(keys(min_strength=0.95), [])
        self.assertEqual(keys(links=["has"]), ["q"])
        self.assertEqual(keys(links=[]), [])
        self.assertEqual(keys(links=["nothing has this"]), [])
        back = self.store.expand({"p": 1.0}, direction="in", paths=True)
        check_path(self, self.store, {"p": 1.0}, *back[0])

    def test_filters_also_block_paths_through_hidden_records(self):
        self.store.link_many([("p", "q", "has"), ("q", "r", "has")])
        self.assertEqual(self.store.expand({"p": 1.0}, allowed_keys=["p", "r"]), [])
        self.store.set_attributes("r", {"tenant": "x"})
        self.assertEqual(self.store.expand({"p": 1.0}, where={"tenant": "x"}), [])

    def test_relink_unlink_and_delete(self):
        self.store.link("p", "q", "has", 0.4)
        self.store.link("p", "q", "has", 0.7)
        self.assertEqual(self.store.links("p"), [("p", "q", "has", 0.7)])
        self.assertEqual(self.store.links("q", "in"), [("p", "q", "has", 0.7)])
        self.assertEqual(self.store.links("q", "out"), [])
        self.store.unlink("p", "q", "has")
        self.assertEqual(self.store.links("p"), [])
        self.assertEqual(self.store.expand({"p": 1.0}), [])
        with self.assertRaises(KeyError):
            self.store.unlink("p", "q", "has")
        self.store.link_many([("p", "q", "has"), ("q", "r", "has"), ("r", "q", "has")])
        self.store.delete("q")
        self.assertEqual(self.store.links("p"), [])
        self.assertEqual(self.store.links("r"), [])
        self.assertEqual(self.store._links.kinds(), [])
        lonely(self.store)      # q quay lai thi khong duoc mang lien ket cu
        self.assertEqual(self.store.links("q"), [])

    def test_updating_a_record_keeps_its_links(self):
        self.store.link("p", "q", "has")
        self.store.upsert("q", {"a": np.eye(DIM, dtype=np.float32)[10]})
        self.store.upsert_many([("p", {"a": np.eye(DIM, dtype=np.float32)[11]})])
        self.assertEqual(self.store.links("p"), [("p", "q", "has", 1.0)])

    def test_bad_links_change_nothing(self):
        bad = [(("p", "p", "has"), ValueError), (("p", "nope", "has"), KeyError),
               (("nope", "p", "has"), KeyError), ((1, "p", "has"), TypeError),
               (("p", "q", ""), ValueError), (("p", "q", "x" * 65), ValueError),
               (("p", "q", 3), TypeError), (("p", "q", "has", 0), ValueError),
               (("p", "q", "has", -1.0), ValueError), (("p", "q", "has", 1.01), ValueError),
               (("p", "q", "has", float("nan")), ValueError),
               (("p", "q", "has", True), TypeError), (("p", "q", "has", "1"), TypeError),
               (("p", "q"), ValueError)]
        for link, error in bad:
            with self.subTest(link=link), self.assertRaises(error):
                self.store.link_many([("p", "r", "ok"), link])
        with self.assertRaises(ValueError):
            self.store.link_many([("p", "q", "has", 0.5), ("p", "q", "has", 0.6)])
        self.assertEqual(self.store.links("p"), [])

    def test_bad_walk_options(self):
        for options in ({"max_hops": 0}, {"max_hops": -1}, {"max_hops": True}, {"max_hops": 1.5},
                        {"min_strength": 0}, {"min_strength": float("nan")},
                        {"min_strength": float("inf")}, {"direction": "up"},
                        {"relations": [("a", "a")]}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.store.expand({"p": 1.0}, **options)
        with self.assertRaises(TypeError):
            self.store.expand({"p": 1.0}, links="has")
        with self.assertRaises(TypeError):
            self.store.expand({"p": 1.0}, unknown_option=1)
        self.assertEqual(self.store.expand({}, paths=True), [])

    def test_hub_is_limited_per_type_by_strength(self):
        pool = make("abc", 20, DIM, np.random.default_rng(1))
        for i in range(12):
            self.store.upsert(f"k{i}", vectors_of(pool, i))
        self.store.link_many([("p", f"k{i}", "has", (i + 1) / 20) for i in range(12)])
        got = self.store.expand({"p": 1.0}, max_hops=1, relations=[])
        self.assertEqual([key for key, _ in got], ["k11", "k10", "k9", "k8"])


class SimilarityOptionsTest(unittest.TestCase):
    """Tren kho co canh giong nhau: khong tuy chon thi nhu cu, co thi dung voi quet tung buoc."""

    @classmethod
    def setUpClass(cls):
        cls.pool = make("abc", POOL, DIM, np.random.default_rng(3))
        cls.store = EdgeStore.build(CONFIG, DIM, 4, [(f"k{i}", vectors_of(cls.pool, i))
                                                     for i in range(POOL)])

    def brute(self, seeds, floor, allowed=None, relations=CONFIG.relations):
        """Duyet bang quet toan bo, khong dung bang canh."""
        fields, n = self.store.fields, POOL
        mask = np.ones(n, bool) if allowed is None else allowed
        visited, parents, found = set(seeds), dict(seeds), {}
        for _ in range(CONFIG.max_hops):
            step = {}
            for node, score in parents.items():
                for query, target in relations:
                    sims = fields[target][:n] @ fields[query][node]
                    hit = [i for i in np.flatnonzero((sims >= floor) & mask) if i != node]
                    hit.sort(key=lambda i: (-sims[i], i))
                    for i in hit[:CONFIG.per_node_limit]:
                        value = score * float(sims[i]) * CONFIG.hop_decay
                        if int(i) not in visited and value > step.get(int(i), 0):
                            step[int(i)] = value
            visited |= set(step)
            found.update(step)
            parents = dict(sorted(step.items(), key=lambda x: (-x[1], x[0]))[:CONFIG.beam])
        return sorted(found.items(), key=lambda x: (-x[1], x[0]))[:CONFIG.max_results]

    def test_minimum_strength_matches_a_full_scan_with_that_threshold(self):
        allowed = np.arange(POOL) % 3 != 0
        keys = [f"k{i}" for i in np.flatnonzero(allowed)]
        for floor in (None, 0.75, 0.85, 0.95):
            for seed in range(1, 40, 3):
                with self.subTest(floor=floor, seed=seed):
                    stats = {}
                    got = self.store.expand({f"k{seed}": 1.0}, allowed_keys=keys, stats=stats,
                                            min_strength=floor)
                    want = self.brute({seed: 1.0}, floor or CONFIG.threshold, allowed)
                    self.assertEqual([key for key, _ in got], [f"k{i}" for i, _ in want])
                    np.testing.assert_allclose([s for _, s in got], [s for _, s in want],
                                               rtol=1e-6)

    def test_chosen_relations_and_paths(self):
        chosen = [("c", "a"), ("a", "c")]
        for seed in range(1, 60, 7):
            with self.subTest(seed=seed):
                seeds = {f"k{seed}": 1.0}
                got = self.store.expand(seeds, relations=chosen, paths=True)
                want = self.brute({seed: 1.0}, CONFIG.threshold, relations=chosen)
                self.assertEqual([key for key, _, _ in got], [f"k{i}" for i, _ in want])
                for key, score, path in got:
                    check_path(self, self.store, seeds, key, score, path)
                    self.assertTrue(all(tuple(step["relation"]) in chosen for step in path))

    def test_batch_matches_one_by_one_with_links(self):
        store = self.store
        store.link_many([("k1", "k200", "has", 0.99), ("k200", "k300", "has", 0.98)])
        self.addCleanup(lambda: [store.unlink("k1", "k200", "has"),
                                 store.unlink("k200", "k300", "has")])
        seed_sets = [{f"k{i}": 1.0, f"k{i + 1}": 0.5} for i in range(8)]
        for paths in (False, True):
            self.assertEqual(store.expand_many(seed_sets, paths=paths),
                             [store.expand(seeds, paths=paths) for seeds in seed_sets])


class RecordsTest(unittest.TestCase):
    def test_get_returns_what_was_stored(self):
        store = EdgeStore(CONFIG, DIM, 4)
        pool = make("abc", 2, DIM, np.random.default_rng(2))
        store.upsert("x", {"a": pool["a"][0]}, {"lang": "vi"})
        record = store.get("x")
        self.assertEqual(list(record["vectors"]), ["a"])
        np.testing.assert_array_equal(record["vectors"]["a"], pool["a"][0])
        self.assertEqual(record["attributes"], {"lang": "vi"})
        record["vectors"]["a"][:] = 0       # ban sao: sua khong dung toi kho
        record["attributes"]["lang"] = "en"
        np.testing.assert_array_equal(store.get("x")["vectors"]["a"], pool["a"][0])
        self.assertEqual(store.get("x")["attributes"], {"lang": "vi"})
        with self.assertRaises(KeyError):
            store.get("y")

    def test_pages_of_keys(self):
        store = EdgeStore(CONFIG, DIM, 4)
        self.assertEqual(store.list_keys(), [])
        for i in range(25):
            store.upsert(f"k{i:02}", {}, {"odd": i % 2})
        seen, after = [], None
        while page := store.list_keys(after, 7):
            seen += page
            after = page[-1]
            store.upsert("k00", {}, {"odd": 0})     # ghi xen giua cac trang
            if "k99" not in store.rows:
                store.upsert("k99", {})
        self.assertEqual(seen, [f"k{i:02}" for i in range(25)] + ["k99"])
        self.assertEqual(store.list_keys(where={"odd": 1}, limit=3), ["k01", "k03", "k05"])
        self.assertEqual(store.list_keys(allowed_keys=["k07", "zz"]), ["k07"])
        for after, limit in ((None, 0), (None, True), (None, 2.0)):
            with self.assertRaises(ValueError):
                store.list_keys(after, limit)
        with self.assertRaises(TypeError):
            store.list_keys(5)


class DurableLinkTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = os.path.join(folder.name, "store")
        self.folder = folder.name

    def open(self, directory=None):
        store = DurableStore(directory or self.directory, CONFIG, DIM, 4)
        self.addCleanup(store.close)
        return store

    def fill(self):
        store = self.open()
        lonely(store)
        store.link("p", "q", "has", 0.9)
        store.link_many([("q", "r", "needs", 0.5), ("r", "s", "has"), ("s", "p", "has")])
        store.unlink("s", "p", "has")
        store.delete("s")
        return store

    WANT = [("p", "q", "has", 0.9)], [("p", "q", "has", 0.9), ("q", "r", "needs", 0.5)]

    def check(self, store):
        self.assertEqual((store.links("p"), store.links("q")), self.WANT)
        self.assertEqual([key for key, _ in store.expand({"p": 1.0})], ["q", "r"])

    def crash(self, store):
        """Bo kho ma khong chup: lan mo sau phai chay lai nhat ky."""
        store._release()

    def test_links_survive_a_crash_a_checkpoint_and_a_backup(self):
        self.crash(self.fill())
        replayed = self.open()
        self.check(replayed)
        replayed.close()
        reopened = self.open()
        self.check(reopened)
        copy = os.path.join(self.folder, "copy")
        reopened.backup(copy)
        self.check(self.open(copy))

    def test_crash_between_snapshot_and_journal_reset(self):
        store = self.fill()
        store._journal.reset = lambda: None     # ban chup da ghi, nhat ky chua cat
        store.checkpoint()
        self.crash(store)
        self.check(self.open())

    def test_rejected_link_leaves_journal_and_store_usable(self):
        store = self.fill()
        size = store._journal.size
        for call in (lambda: store.link("p", "p", "has"), lambda: store.link("p", "zz", "has"),
                     lambda: store.link_many([("p", "r", "x"), ("p", "r", "x")]),
                     lambda: store.unlink("p", "r", "has"), lambda: store.link_many([("p",)])):
            with self.assertRaises((KeyError, ValueError)):
                call()
        store.link_many([])
        self.assertEqual(store._journal.size, size)
        self.check(store)

    def test_save_and_load_and_files_without_links(self):
        store = EdgeStore(CONFIG, DIM, 4)
        lonely(store)
        store.link("p", "q", "has")
        path = os.path.join(self.folder, "store.npz")
        store.save(path)
        self.assertEqual(EdgeStore.load(path, CONFIG).links("p"), [("p", "q", "has", 1.0)])
        with np.load(path) as data:     # tep luu tu truoc khi co lien ket
            old = {name: data[name] for name in data.files if name != "links"}
        np.savez(path, **old)
        self.assertEqual(EdgeStore.load(path, CONFIG).links("p"), [])

    def test_links_from_many_threads(self):
        store = self.open()
        pool = make("abc", 40, DIM, np.random.default_rng(4))
        for i in range(40):
            store.upsert(f"k{i}", vectors_of(pool, i))
        errors = []

        def work(start):
            try:
                for i in range(start, 40, 4):
                    store.link(f"k{i}", f"k{(i + 1) % 40}", "next")
                    store.expand({f"k{i}": 1.0}, paths=True, direction="both")
                    store.list_keys(limit=5)
                    store.get(f"k{i}")
            except Exception as error:      # dua loi ve luong chinh de bai kiem bao that bai
                errors.append(error)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.crash(store)
        reopened = self.open()
        self.assertEqual(sum(len(reopened.links(f"k{i}", "out")) for i in range(40)), 40)


if __name__ == "__main__":
    unittest.main()
