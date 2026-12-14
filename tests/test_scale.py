"""Du lieu lon: ban nen giu dung ket qua, dung gan dung chi duoc THIEU chu khong duoc sai."""
import sys
import unittest

import numpy as np

from support import CONFIG, DIM, assert_matches_rebuild, make

from syngraph import ChainConfig, CompressedCompute, CpuCompute, EdgeStore, Ivf


def records(fields, count):
    return [(f"r{i}", {name: matrix[i] for name, matrix in fields.items()}) for i in range(count)]


class CompressedTest(unittest.TestCase):
    def test_at_or_above_floor_is_exact_and_below_stays_below(self):
        rng = np.random.default_rng(11)
        matrix = rng.standard_normal((9000, 48)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix[::97] = 0                       # truong vector thieu / dong trong
        queries = np.concatenate([matrix[1:40], matrix[500:520] * 3])    # ca vector khong do dai 1
        exact = queries @ matrix.T
        compute = CompressedCompute()
        for floor in (0.05, 0.3, 0.9999, 5.0):
            got = compute.scores({"a": matrix}, "a", queries, len(matrix), floor)
            above = exact >= floor + 1e-5
            np.testing.assert_allclose(got[above], exact[above], atol=1e-5)
            self.assertTrue((got[exact < floor - 1e-5] < floor).all())

    def test_empty_inputs_and_dirty_rows(self):
        compute = CompressedCompute()
        matrix = np.eye(4, dtype=np.float32)
        self.assertEqual(compute.scores({"a": matrix}, "a", matrix[:0], 4, 0.5).shape, (0, 4))
        self.assertEqual(compute.scores({"a": matrix}, "a", matrix[:2], 0, 0.5).shape, (2, 0))
        compute.scores({"a": matrix}, "a", matrix[:1], 4, 0.5)
        matrix[1] = matrix[0]
        compute.changed("a", 1)
        got = compute.scores({"a": matrix}, "a", matrix[:1], 4, 0.5)
        np.testing.assert_allclose(got[0], [1, 1, 0, 0])


class ApproximateTest(unittest.TestCase):
    COUNT = 3000

    def setUp(self):
        self.fields = make("abc", self.COUNT, DIM, np.random.default_rng(5))
        self.exact = EdgeStore.build(CONFIG, DIM, 8, records(self.fields, self.COUNT))

    def build(self, settings):
        return EdgeStore.build(CONFIG, DIM, 8, records(self.fields, self.COUNT), approximate=settings)

    def test_probing_every_list_equals_exact_build(self):
        store = self.build(Ivf(lists=20, probes=20))
        np.testing.assert_array_equal(store.table.ids, self.exact.table.ids)
        np.testing.assert_array_equal(store.table.cut, self.exact.table.cut)
        np.testing.assert_allclose(store.table.sims, self.exact.table.sims, atol=1e-5)

    def test_few_probes_only_miss_and_stay_editable(self):
        store = self.build(Ivf(probes=4))
        config, found, wanted = CONFIG, 0, 0
        for r, (query, target) in enumerate(config.relations):
            for node in range(self.COUNT):
                listed = store.table.ids[r, node]
                listed = listed[listed >= 0]
                true = store.fields[target][listed] @ store.fields[query][node]
                np.testing.assert_allclose(store.table.sims[r, node, :len(listed)], true, atol=1e-5)
                self.assertTrue((true >= config.threshold - 1e-5).all() and node not in listed)
                want = self.exact.table.ids[r, node]
                wanted += int((want >= 0).sum())
                found += len(set(want[want >= 0].tolist()) & set(listed.tolist()))
        self.assertGreater(found / wanted, 0.8, "do thu hoi qua thap: cum dang sai")
        store.delete("r5")
        store.upsert("r7", {name: matrix[9] for name, matrix in self.fields.items()})
        store.upsert("new", {name: matrix[5] for name, matrix in self.fields.items()})
        self.assertEqual(len(store), self.COUNT)

    def test_missing_field_everywhere_and_empty_input(self):
        only_c = [(key, {"c": vectors["c"]}) for key, vectors in records(self.fields, 50)]
        store = EdgeStore.build(CONFIG, DIM, 4, only_c, approximate=Ivf())
        self.assertFalse((store.table.ids >= 0).any())
        for approximate in (None, Ivf()):
            empty = EdgeStore.build(CONFIG, DIM, 4, [], approximate=approximate)
            self.assertEqual(len(empty), 0)
            self.assertEqual(empty.search(self.fields["a"][0], "a", 5), [])
            empty.upsert("one", {"a": self.fields["a"][0]})
            assert_matches_rebuild(self, empty)

    def test_build_accepts_a_generator(self):
        store = EdgeStore.build(CONFIG, DIM, 4, (item for item in records(self.fields, 1500)))
        self.assertEqual(len(store), 1500)
        assert_matches_rebuild(self, store)

    def test_invalid_settings(self):
        for bad in ({"probes": 0}, {"lists": 0}, {"train_per_list": 0}, {"iterations": -1}):
            with self.assertRaises(ValueError):
                Ivf(**bad)


class KeyApiTest(unittest.TestCase):
    CONFIG = ChainConfig(relations=(("effect", "cause"),), threshold=0.7, hop_decay=0.5,
                         max_hops=3, beam=4, per_node_limit=4, max_results=10)

    def setUp(self):
        x, y, z = np.eye(3, dtype=np.float32)
        self.x, self.y = x, y
        self.store = EdgeStore(self.CONFIG, 3, 4, compute=CpuCompute())
        self.store.upsert("rain", {"effect": x})
        self.store.upsert("wet", {"cause": x, "effect": y})
        self.store.upsert("slip", {"cause": y, "effect": z})

    def test_expand_by_key(self):
        self.assertEqual(self.store.expand({"rain": 1.0}), [("wet", 0.5), ("slip", 0.25)])
        self.assertEqual(self.store.expand({"rain": 1.0}, allowed_keys=["slip"]), [])
        self.assertEqual(self.store.expand({}), [])
        with self.assertRaises(KeyError):
            self.store.expand({"nothing": 1.0})
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.store.expand({"rain": bad})

    def test_search_by_vector(self):
        self.assertEqual(self.store.search(self.x, "cause", 5), [("wet", 1.0)])
        self.assertEqual(self.store.search(self.x, "cause", 5, allowed_keys=["rain", "gone"]), [])
        near = (self.x + self.y) / np.sqrt(2)
        self.assertEqual([key for key, _ in self.store.search(near, "cause", 1, min_score=0.5)],
                         ["wet"])
        for arguments in ((self.x, "other", 5), (self.x, "cause", 0), (self.x, "cause", 5, 0),
                          (self.x[:2], "cause", 5)):
            with self.assertRaises(ValueError):
                self.store.search(*arguments)


class SystemTest(unittest.TestCase):
    def test_full_speed_request_is_safe_to_repeat(self):
        from syngraph.system import prefer_performance
        first, second = prefer_performance(), prefer_performance()
        self.assertIsInstance(first, bool)
        self.assertEqual(first, second)
        if sys.platform != "win32":
            self.assertFalse(first)


if __name__ == "__main__":
    unittest.main()
