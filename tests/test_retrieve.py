"""retrieve(): tim theo vector -> duyet -> xep hang lai. Ban ghep (CPU) lam dung mo ta; ban noi
thang tren card giong het tung bit so voi ban ghep tren cung card."""
import os
import unittest

import numpy as np
from support import CONFIG, DIM, POOL, make

from syngraph import CpuCompute, EdgeStore
from syngraph.hybrid import fuse

try:
    from syngraph import GpuCompute
    GpuCompute(os.environ.get("SYNBIT_PATH")).close()
    CARD = True
except Exception:       # khong co card NVIDIA hoac khong co Synbit: bo qua phan card
    CARD = False


def build(compute, records=500):
    pool = make("abc", POOL, DIM, np.random.default_rng(3))
    store = EdgeStore(CONFIG, DIM, 6, capacity=1024, compute=compute)
    for i in range(records):
        store.upsert(f"k{i}", {name: matrix[i] for name, matrix in pool.items()},
                     {"lang": ("vi", "en")[i % 2], "group": i % 25})
    rng = np.random.default_rng(11)
    keys = sorted(store.rows)
    for _ in range(600):
        source, target = rng.choice(len(keys), 2, replace=False)
        store.link(keys[source], keys[target], ("cites", "owns")[int(rng.integers(2))],
                   float(rng.integers(1, 11)) / 10)
    return store, pool


class RetrieveTest(unittest.TestCase):
    def setUp(self):
        self.store, self.pool = build(CpuCompute())

    def test_matches_description(self):
        store, query = self.store, self.pool["a"][1]
        hits = store.search(query, "a", 3, 1e-6)
        reached = store.expand(dict(hits))
        rows = store.rows
        alike = {key: float(score) for key, score in hits}
        for key, _ in reached:
            alike[key] = float(store.fields["a"][rows[key]] @ query)
        path = dict(hits) | dict(reached)
        by_alike = sorted(alike, key=lambda key: (-alike[key], rows[key]))
        by_path = sorted(path, key=lambda key: (-path[key], rows[key]))
        want = fuse([[rows[k] for k in by_alike], [rows[k] for k in by_path]], [1.0, 2.0], 60)
        got = store.retrieve(query, "a", 5, seeds=3, graph_weight=2.0)
        self.assertEqual([key for key, _ in got], [store.keys[row] for row, _ in want[:5]])
        np.testing.assert_allclose([score for _, score in got], [s for _, s in want[:5]])

    def test_paths_and_filters(self):
        got = self.store.retrieve(self.pool["a"][1], "a", 8, seeds=2, paths=True,
                                  where={"lang": "vi"})
        self.assertTrue(got)
        for key, _, path in got:
            self.assertEqual(int(key[1:]) % 2, 0)
            if path:
                self.assertEqual(path[-1]["to"], key)

    def test_bad_options(self):
        query = self.pool["a"][0]
        for options in ({"seeds": 0}, {"vector_weight": -1}, {"diversity": 2},
                        {"min_score": 0}, {"max_hops": 0}, {"rank_constant": float("inf")}):
            with self.assertRaises(ValueError, msg=options):
                self.store.retrieve(query, "a", 3, **options)
        with self.assertRaises(ValueError):
            self.store.retrieve(query, "nope", 3)
        with self.assertRaises(ValueError):
            self.store.retrieve(query, "a", 0)
        self.assertEqual(self.store.retrieve_many([], "a", 3), [])


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class CardRetrieveTest(unittest.TestCase):
    def setUp(self):
        # Mot cau mac dinh ghep tu cac buoc roi; o day ep ca mot cau len card de kiem.
        self.compute = GpuCompute(os.environ.get("SYNBIT_PATH"), retrieve_batch=1)
        self.addCleanup(self.compute.close)
        self.store, self.pool = build(self.compute)

    def check(self, batch=40, on_card=True, **options):
        """Noi thang tren card == ghep cac buoc roi tren card."""
        options = {"seeds": 4, "paths": True} | options
        queries = [self.pool["a"][i] for i in range(batch)]
        before = self.compute._retriever.launches
        got = self.store.retrieve_many(queries, "a", 8, **options)
        ran = self.compute._retriever.launches > before
        self.assertEqual(ran, on_card, f"chay tren card: {ran} {options}")
        held, self.compute.retrieve_batch = self.compute.retrieve_batch, 10 ** 9
        try:
            want = self.store.retrieve_many(queries, "a", 8, **options)
        finally:
            self.compute.retrieve_batch = held
        for place, (a, b) in enumerate(zip(got, want)):
            self.assertEqual(a, b, f"cau {place} {options}")
        self.assertTrue(any(want), "phep thu khong tra ve gi")
        return got

    def test_options(self):
        for options in ({}, {"max_hops": 1}, {"min_strength": 0.6}, {"links": []},
                        {"relations": []}, {"direction": "both"}, {"diversity": 0.4},
                        {"min_score": 0.5}, {"graph_weight": 0.0}, {"paths": False},
                        {"seeds": 1}, {"seeds": 40, "max_hops": 1}):
            with self.subTest(options=options):
                self.check(**options)

    def test_single_query(self):
        self.check(batch=1)

    def test_default_keeps_a_single_query_composed(self):
        self.compute.retrieve_batch = GpuCompute(os.environ.get("SYNBIT_PATH")).retrieve_batch
        self.check(batch=1, on_card=False)
        self.check(batch=2)

    def test_filtered_lists_are_completed(self):
        before = self.compute._walker.patched
        self.check(where={"lang": "vi"})
        self.assertGreater(self.compute._walker.patched, before, "phep thu khong cat danh sach nao")

    def test_narrow_filter_is_composed(self):
        self.check(on_card=False, where={"group": 3})

    def test_after_writes(self):
        self.check()
        for i in range(30):
            self.store.delete(f"k{i * 7}")
            self.store.upsert(f"k{i * 11 + 1}",
                              {name: matrix[500 + i] for name, matrix in self.pool.items()})
            self.store.link(f"k{i * 13 + 2}", f"k{i * 13 + 3}", "owns", 0.9)
        self.check()
        self.check(batch=1)

    def test_small_batches_on_card(self):
        self.compute._walker.work_bytes = 1 << 16       # moi lo chi vai cau
        launches = self.compute._retriever.launches
        self.check()
        self.assertGreater(self.compute._retriever.launches, launches + 1)


if __name__ == "__main__":
    unittest.main()
