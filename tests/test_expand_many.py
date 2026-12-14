"""expand_many() phai cho dung ket qua nhu expand() tung tap hat giong, chi doc bang it hon."""
import os
import tempfile
import unittest

import numpy as np
from support import CONFIG, DIM, POOL, make

from syngraph import DurableStore, EdgeStore


def vectors_of(pool, i):
    return {name: matrix[i] for name, matrix in pool.items()}


class ExpandManyTest(unittest.TestCase):
    def setUp(self):
        pool = make("abc", POOL, DIM, np.random.default_rng(3))
        self.pool = pool
        self.store = EdgeStore(CONFIG, DIM, 8)
        for i in range(150):
            self.store.upsert(f"k{i}", vectors_of(pool, i), {"lang": ("vi", "en")[i % 2]})
        self.seed_sets = [{"k0": 1.0}, {"k0": 1.0, "k1": 0.5}, {"k1": 1.0}, {"k77": 0.9},
                          {"k0": 1.0}]       # trung nhau de dung bo nho

    def test_same_as_one_by_one(self):
        one = [self.store.expand(seeds) for seeds in self.seed_sets]
        self.assertEqual(self.store.expand_many(self.seed_sets), one)
        self.assertTrue(any(one))

    def test_same_with_filters(self):
        for kwargs in ({"where": {"lang": "vi"}}, {"allowed_keys": {f"k{i}" for i in range(60)}},
                       {"where": {"lang": "en"}, "allowed_keys": {f"k{i}" for i in range(80)}}):
            with self.subTest(kwargs=str(kwargs)[:50]):
                one = [self.store.expand(seeds, **kwargs) for seeds in self.seed_sets]
                self.assertEqual(self.store.expand_many(self.seed_sets, **kwargs), one)

    def test_reads_each_node_once_per_batch(self):
        single, batch = {}, {}
        for seeds in self.seed_sets:
            self.store.expand(seeds, stats=single)
        self.store.expand_many(self.seed_sets, stats=batch)
        self.assertLess(batch["total"], single["total"])

    def test_empty_batch_and_empty_seed_set(self):
        self.assertEqual(self.store.expand_many([]), [])
        self.assertEqual(self.store.expand_many([{}]), [[]])

    def test_bad_seed_rejects_the_whole_batch(self):
        with self.assertRaises(KeyError):
            self.store.expand_many([{"k0": 1.0}, {"ghost": 1.0}])
        with self.assertRaises(ValueError):
            self.store.expand_many([{"k0": 1.0}, {"k1": float("nan")}])
        with self.assertRaises(ValueError):
            self.store.expand_many([{"k0": 0.0}])

    def test_durable_store_passes_it_through(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            with DurableStore(os.path.join(folder, "s"), CONFIG, DIM, 8) as store:
                for i in range(60):
                    store.upsert(f"k{i}", vectors_of(self.pool, i), {"lang": ("vi", "en")[i % 2]})
                sets = [{"k0": 1.0}, {"k3": 1.0}]
                where = {"lang": "vi"}
                self.assertEqual(store.expand_many(sets, where=where),
                                 [store.expand(seeds, where=where) for seeds in sets])


if __name__ == "__main__":
    unittest.main()
