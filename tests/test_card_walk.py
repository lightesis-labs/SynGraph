"""Tim kiem va duyet nhieu buoc chay tren card phai cho ket qua giong het tung bit so voi duong
CPU cua cung kho (diem lay tu cung mot bang), ke ca sau khi them, sua, xoa va khi loc."""
import os
import unittest

import numpy as np
from support import CONFIG, DIM, POOL, make

from syngraph import ChainConfig, EdgeStore
from syngraph.compute import best

try:
    from syngraph import GpuCompute
    GpuCompute(os.environ.get("SYNBIT_PATH")).close()
    CARD = True
except Exception:       # khong co card NVIDIA hoac khong co Synbit: bo qua ca tep
    CARD = False

N = 500


def vectors_of(pool, i):
    return {name: matrix[i] for name, matrix in pool.items()}


class BestTest(unittest.TestCase):
    """best() chi sap phan co the lot vao: phai giong sap ca mang."""

    def test_same_as_full_sort_with_ties(self):
        rng = np.random.default_rng(1)
        for size in (0, 1, 5, 200):
            ids = rng.permutation(size)
            sims = (rng.integers(0, 7, size) / 7).astype(np.float32)     # nhieu muc bang diem
            for limit in (0, 1, 3, size, size + 1):
                got = best(ids, sims, limit)
                order = np.lexsort((ids, -sims))[:limit]
                np.testing.assert_array_equal(got[0], ids[order])
                np.testing.assert_array_equal(got[1], sims[order])


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class CardTest(unittest.TestCase):
    def setUp(self):
        self.compute = GpuCompute(os.environ.get("SYNBIT_PATH"), walk_batch=1)
        self.addCleanup(self.compute.close)
        self.pool = make("abc", POOL, DIM, np.random.default_rng(3))
        self.rng = np.random.default_rng(11)

    def store(self, config=CONFIG, k=6, records=N, capacity=1024):
        store = EdgeStore(config, DIM, k, capacity=capacity, compute=self.compute)
        for i in range(records):
            store.upsert(f"k{i}", vectors_of(self.pool, i),
                         {"lang": ("vi", "en")[i % 2], "group": i % 7})
        return store

    def link_some(self, store, count=600):
        keys = sorted(store.rows)
        for _ in range(count):
            source, target = self.rng.choice(len(keys), 2, replace=False)
            store.link(keys[source], keys[target], ("cites", "owns")[int(self.rng.integers(2))],
                       float(self.rng.integers(1, 11)) / 10)

    def seed_sets(self, store, count=40):
        keys = sorted(store.rows)
        sets = []
        for _ in range(count):
            chosen = self.rng.choice(len(keys), int(self.rng.integers(1, 6)), replace=False)
            sets.append({keys[i]: float(self.rng.uniform(0.1, 3.0)) for i in chosen})
        sets.append({})
        return sets

    def check(self, store, sets, **options):
        """expand_many tren card == expand() tung tap ('stats' buoc expand() chay tren CPU)."""
        want = [store.expand(seeds, stats={}, **options) for seeds in sets]
        before = self.compute._walker.launches
        got = store.expand_many(sets, **options)
        self.assertGreater(self.compute._walker.launches, before, "khong chay tren card")
        for place, (a, b) in enumerate(zip(got, want)):
            self.assertEqual(a, b, f"tap {place} {options}")
        self.assertTrue(any(want), "phep thu khong di duoc dau")

    def test_walk_same_as_cpu(self):
        store = self.store()
        self.link_some(store)
        sets = self.seed_sets(store)
        for options in ({}, {"paths": True}, {"min_strength": 0.75}, {"max_hops": 6},
                        {"links": []}, {"relations": []}, {"direction": "both"},
                        {"direction": "in", "links": ["owns"], "paths": True}):
            with self.subTest(options=str(options)):
                self.check(store, sets, **options)

    def test_walk_same_with_filters(self):
        """Loc hep lam nhieu danh sach bi cat bi thieu: card phai tu tinh bu."""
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

    def test_computed_lists_are_reused(self):
        store = self.store(k=4)
        sets = self.seed_sets(store)
        store.expand_many(sets, where={"lang": "vi"})
        computed, launches = self.compute._walker.patched, self.compute._walker.launches
        store.expand_many(sets, where={"lang": "vi"})
        self.assertEqual(self.compute._walker.patched, computed)
        self.assertEqual(self.compute._walker.launches, launches + 1)

    def test_wide_per_node_and_large_beam(self):
        config = ChainConfig(relations=CONFIG.relations, threshold=0.5, hop_decay=0.93,
                             max_hops=4, beam=20, per_node_limit=12, max_results=60)
        store = self.store(config, k=8, records=300)
        self.check(store, self.seed_sets(store, 20), paths=True)

    def test_copy_follows_every_kind_of_write(self):
        store = self.store(records=250, capacity=256)       # se phai noi rong
        self.link_some(store, 150)
        spare = N - 250
        for turn in range(25):
            action = turn % 5
            keys = sorted(store.rows)
            if action == 0:
                store.upsert(f"k{250 + turn}", vectors_of(self.pool, 250 + turn % spare))
            elif action == 1:
                store.upsert(keys[turn * 7 % len(keys)], vectors_of(self.pool, turn % POOL))
            elif action == 2:
                store.delete(keys[turn * 11 % len(keys)])
            elif action == 3:
                store.upsert_many([(f"k{300 + turn * 3 + j}", vectors_of(self.pool, turn * 3 + j))
                                   for j in range(20)])
            else:
                self.link_some(store, 10)
            with self.subTest(turn=turn):
                self.check(store, self.seed_sets(store, 6), paths=True)
        self.assertGreater(len(store.alive), 256)

    def test_search_same_bits_as_full_scores(self):
        store = self.store(records=N)
        used = store._used().copy()
        used[::9] = False
        queries = self.pool["a"][N:N + 11]
        for floor in (0.01, 0.6, 0.999):
            for limit in (1, 7, 40):
                for batch in (queries[:1], queries):
                    got = self.compute.search(store.fields, "a", batch, used, floor, limit)
                    scores = self.compute.scores(store.fields, "a", batch, len(used), floor)
                    for (rows, sims), row in zip(got, scores):
                        hit = np.flatnonzero((row >= floor) & used)
                        want_rows, want_sims = best(hit, row[hit], limit)
                        np.testing.assert_array_equal(rows, want_rows)
                        np.testing.assert_array_equal(sims.view(np.uint32),
                                                      want_sims.view(np.uint32))

    def test_search_ties_prefer_small_rows(self):
        store = EdgeStore(CONFIG, DIM, 4, compute=self.compute)
        vector = self.pool["a"][0]
        # qua nhieu phan cua cac luong: phai gop dung thu tu
        store.upsert_many([(f"k{i}", {"a": vector}) for i in range(1500)])
        found = store.search(vector, "a", 5)
        self.assertEqual([key for key, _ in found], [f"k{i}" for i in range(5)])

    def test_single_query_kernel_matches_batch_lane(self):
        store = self.store(records=200)
        queries = self.pool["b"][200:209]
        batch = self.compute.scores(store.fields, "b", queries, 200, 0.0).copy()
        for i, query in enumerate(queries):
            one = self.compute.scores(store.fields, "b", query[None], 200, 0.0)
            np.testing.assert_array_equal(one[0].view(np.uint32), batch[i].view(np.uint32))


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class MultiplyTest(unittest.TestCase):
    """Phep nhan 64 bit viet bang so nguyen phai giong phep nhan cua CPU tung bit."""

    def test_random_and_hard_cases(self):
        from syngraph.card_walk import _multiply
        source = _multiply("product_hi", "(u32(exponent) << u32(20)) | (hi & u32(1048575))") + \
            _multiply("product_lo", "lo") + """def mul(t: index, a: u32s, b: u32s, hi: u32s, lo: u32s):
    hi[t] = product_hi(a[2 * t + 1], a[2 * t], b[2 * t + 1], b[2 * t])
    lo[t] = product_lo(a[2 * t + 1], a[2 * t], b[2 * t + 1], b[2 * t])
"""
        compute = GpuCompute(os.environ.get("SYNBIT_PATH"))
        self.addCleanup(compute.close)
        rng = np.random.default_rng(5)
        n = 200_000

        def numbers():
            mantissa = rng.integers(0, 1 << 52, n, dtype=np.uint64)
            # phan dau: phan le toan 1 / it bit, de ep lam tron va tran len
            mantissa[:n // 8] = (1 << 52) - 1 - rng.integers(0, 4, n // 8, dtype=np.uint64)
            mantissa[n // 8:n // 4] = rng.integers(0, 4, n // 8, dtype=np.uint64) << np.uint64(26)
            exponent = rng.integers(1023 - 300, 1023 + 300, n, dtype=np.uint64)
            return ((exponent << np.uint64(52)) | mantissa).view(np.float64)

        a, b = numbers(), numbers()
        out = [compute.gpu.alloc(4 * n) for _ in range(2)]
        inputs = [compute.gpu.alloc(8 * n).upload(x) for x in (a, b)]
        unused = compute.gpu.alloc(4 * n)
        runner = compute.compile(source)
        runner.reset_status()
        runner.launch(n, unused, [], [(inputs[0], 2 * n), (inputs[1], 2 * n), (out[0], n),
                                      (out[1], n)])
        runner.check()
        hi, lo = (buffer.download(n, np.uint32).astype(np.uint64) for buffer in out)
        np.testing.assert_array_equal((hi << np.uint64(32)) | lo, (a * b).view(np.uint64))
        runner.close()
        for buffer in (*out, *inputs, unused):
            buffer.free()


if __name__ == "__main__":
    unittest.main()
