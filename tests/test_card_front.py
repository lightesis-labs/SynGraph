"""Mot cau duyet bang nhieu luong tren card (card_front.py) phai giong het traverse() tung bit:
diem, thu tu khi bang diem, duong di, loc, danh sach bi cat, lien ket va dung som."""
import os
import unittest

import numpy as np
from support import CONFIG, DIM, POOL, make

from syngraph import ChainConfig, EdgeStore

try:
    from syngraph import GpuCompute
    GpuCompute(os.environ.get("SYNBIT_PATH")).close()
    CARD = True
except Exception:       # khong co card NVIDIA hoac khong co Synbit: bo qua ca tep
    CARD = False

N = 500


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class FrontTest(unittest.TestCase):
    def setUp(self):
        # front_size=0 va khong bao gio di theo lo: cau nao cung di duong nhieu luong
        self.compute = GpuCompute(os.environ.get("SYNBIT_PATH"), front_size=0, walk_batch=1 << 30)
        self.addCleanup(self.compute.close)
        self.pool = make("abc", POOL, DIM, np.random.default_rng(3))
        self.rng = np.random.default_rng(11)

    def store(self, config=CONFIG, k=6, records=N, pool=None):
        store = EdgeStore(config, DIM, k, capacity=1024, compute=self.compute)
        for i in range(records):
            store.upsert(f"k{i}", {name: matrix[i if pool is None else i % pool]
                                   for name, matrix in self.pool.items()},
                         {"lang": ("vi", "en")[i % 2], "group": i % 7})
        return store

    def link_some(self, store, count=600, weights=None):
        keys = sorted(store.rows)
        for _ in range(count):
            source, target = self.rng.choice(len(keys), 2, replace=False)
            weight = (float(self.rng.integers(1, 11)) / 10 if weights is None
                      else float(self.rng.choice(weights)))
            store.link(keys[source], keys[target], ("cites", "owns")[int(self.rng.integers(2))],
                       weight)

    def seed_sets(self, store, count=12, most=5):
        keys = sorted(store.rows)
        sets = []
        for _ in range(count):
            chosen = self.rng.choice(len(keys), int(self.rng.integers(1, most + 1)), replace=False)
            sets.append({keys[i]: float(self.rng.uniform(0.1, 3.0)) for i in chosen})
        sets.append({})
        return sets

    def check(self, store, sets, **options):
        """expand_many tren card == traverse() tren CPU ('stats' buoc expand() chay tren CPU)."""
        before = self.compute._front.walks
        want = [store.expand(seeds, stats={}, **options) for seeds in sets]
        got = store.expand_many(sets, **options)
        self.assertGreater(self.compute._front.walks, before, "khong chay tren card")
        for place, (a, b) in enumerate(zip(got, want)):
            self.assertEqual(a, b, f"tap {place} {options}")
        self.assertTrue(any(want), "phep thu khong di duoc dau")

    def test_same_as_cpu(self):
        store = self.store()
        self.link_some(store)
        sets = self.seed_sets(store)
        for options in ({}, {"paths": True}, {"min_strength": 0.75}, {"max_hops": 6},
                        {"links": []}, {"relations": []}, {"direction": "both", "paths": True},
                        {"direction": "in", "links": ["owns"]}):
            with self.subTest(options=str(options)):
                self.check(store, sets, **options)

    def test_filters_and_cut_lists(self):
        store = self.store(k=4)
        self.link_some(store, 200)
        sets = self.seed_sets(store)
        before = self.compute._walker.patched
        for options in ({"where": {"lang": "vi"}}, {"where": {"group": [1, 2]}, "paths": True},
                        {"allowed_keys": [f"k{i}" for i in range(0, N, 3)]},
                        {"where": {"lang": "en"}, "min_strength": 0.8}):
            with self.subTest(options=str(options)[:60]):
                self.check(store, sets, **options)
        self.assertGreater(self.compute._walker.patched, before, "chua di qua phan tinh bu")

    def test_ties(self):
        """Nhieu ban ghi giong het nhau va lien ket cung do manh: thu tu phai theo dong nho truoc,
        duong di theo cha dung truoc."""
        config = ChainConfig(relations=CONFIG.relations, threshold=0.5, hop_decay=1.0,
                             max_hops=3, beam=7, per_node_limit=5, max_results=25)
        store = self.store(config, records=200, pool=12)
        self.link_some(store, 500, weights=[0.5, 1.0])
        keys = sorted(store.rows)
        sets = [{keys[i]: 1.0 for i in self.rng.choice(len(keys), 6, replace=False)}
                for _ in range(10)]
        self.check(store, sets, paths=True, direction="both")

    def test_large_question_uses_threshold_search(self):
        """Du ung vien de phai tim nguong theo tung 16 bit thay vi gui het ve may chu."""
        config = ChainConfig(relations=CONFIG.relations, threshold=0.5, hop_decay=0.93,
                             max_hops=4, beam=3000, per_node_limit=8, max_results=50)
        store = self.store(config, k=8, records=6000, pool=POOL)
        self.link_some(store, 3000)
        keys = sorted(store.rows)
        sets = [{keys[i]: float(self.rng.uniform(0.5, 1.0))
                 for i in self.rng.choice(len(keys), 700, replace=False)}]
        self.check(store, sets, paths=True)
        self.check(store, sets, max_hops=2)

    def test_learned_weights(self):
        """He so hoc duoc doi trong so dung: card phai thay trong so moi."""
        store = self.store(records=250)
        self.link_some(store, 500)
        sets = self.seed_sets(store)
        self.check(store, sets, paths=True)
        keys = sorted(store.rows)
        declared = {link[:3] for key in keys for link in store.links(key)}
        store.reinforce([(*link, float(self.rng.choice([-1.0, 1.0]))) for link in declared],
                        "phep thu", rate=0.7)
        self.check(store, sets, max_hops=5, paths=True)

    def test_early_stop_changes_nothing(self):
        config = ChainConfig(relations=CONFIG.relations, threshold=0.5, hop_decay=0.5,
                             max_hops=6, beam=64, per_node_limit=8, max_results=10)
        store = self.store(config, k=8)
        sets = self.seed_sets(store)
        front = self.compute._front
        self.check(store, sets, paths=True)
        self.assertGreater(front.stopped, 0, "chua dung som lan nao")
        front.early_stop = False
        hops = front.hops
        self.check(store, sets, paths=True)
        full = front.hops - hops
        front.early_stop = True
        hops = front.hops
        self.check(store, sets, paths=True)
        self.assertLess(front.hops - hops, full)

    def test_single_expand_and_big_and_small_batch(self):
        compute = GpuCompute(os.environ.get("SYNBIT_PATH"), front_size=2000, walk_batch=4)
        self.addCleanup(compute.close)
        self.compute = compute
        config = ChainConfig(relations=CONFIG.relations, threshold=0.5, hop_decay=0.9,
                             max_hops=2, beam=40, per_node_limit=6, max_results=30)
        store = self.store(config)
        keys = sorted(store.rows)
        big = {keys[i]: 1.0 for i in range(0, 300, 3)}
        small = [{keys[i]: 0.7} for i in range(8)]

        # mot cau lon: nhieu luong
        walks = compute._front.walks
        self.assertEqual(store.expand(big, paths=True), store.expand(big, stats={}, paths=True))
        self.assertGreater(compute._front.walks, walks, "expand() cau lon phai chay tren card")
        # ca lo di theo cach moi cau mot luong khi cach do nhan het
        walks, launches = compute._front.walks, compute._walker.launches
        sets = [*small, big]
        self.assertEqual(store.expand_many(sets),
                         [store.expand(seeds, stats={}) for seeds in sets])
        self.assertGreater(compute._walker.launches, launches)
        self.assertEqual(compute._front.walks, walks)
        # cach theo lo tu choi vi cau lon: cau lon tach ra, cau nho van di theo lo
        compute._walker.work_bytes = 60_000
        walks, launches = compute._front.walks, compute._walker.launches
        self.assertEqual(store.expand_many(sets, paths=True),
                         [store.expand(seeds, stats={}, paths=True) for seeds in sets])
        self.assertGreater(compute._front.walks, walks)
        self.assertGreater(compute._walker.launches, launches)

if __name__ == "__main__":
    unittest.main()
