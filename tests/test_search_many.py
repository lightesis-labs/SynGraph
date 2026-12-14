"""search_many() phai cho dung ket qua nhu goi search() tung cau, ke ca khi co loc khoa, khi lo
rong, khi khong ban ghi nao hop le va khi cau hoi sai."""
import unittest

import numpy as np
from support import CONFIG, DIM, POOL, make

from syngraph import EdgeStore


def same_answer(testcase, many, one):
    """Cung khoa theo cung thu tu; do giong lech toi da ~1e-6 vi phep nhan ma tran theo lo lam
    tron khac phep nhan tung cau (xem docs/PAPER_NOTES.md)."""
    testcase.assertEqual(len(many), len(one))
    for got, want in zip(many, one):
        testcase.assertEqual([key for key, _ in got], [key for key, _ in want])
        for (_, a), (_, b) in zip(got, want):
            testcase.assertAlmostEqual(a, b, delta=1e-6)


class SearchManyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.pool = make("abc", POOL, DIM, rng)
        self.store = EdgeStore(CONFIG, DIM, 8)
        for i in range(120):
            self.store.upsert(f"k{i}", {name: matrix[i] for name, matrix in self.pool.items()})
        self.field = next(iter(self.pool))
        self.queries = [self.pool[self.field][i] for i in (0, 5, 77, 119)]

    def test_default_is_bit_identical_to_one_by_one(self):
        for limit in (1, 3, 50):
            many = self.store.search_many(self.queries, self.field, limit, min_score=0.01)
            one = [self.store.search(q, self.field, limit, min_score=0.01) for q in self.queries]
            self.assertEqual(many, one)

    def test_fast_has_same_keys_and_sims_within_rounding(self):
        for limit in (1, 3, 50):
            many = self.store.search_many(self.queries, self.field, limit, 0.01, fast=True)
            one = [self.store.search(q, self.field, limit, min_score=0.01) for q in self.queries]
            same_answer(self, many, one)

    def test_allowed_keys_are_applied_per_query(self):
        allowed = [f"k{i}" for i in range(0, 120, 3)]
        one = [self.store.search(q, self.field, 5, 0.01, allowed) for q in self.queries]
        self.assertEqual(self.store.search_many(self.queries, self.field, 5, 0.01, allowed), one)
        fast = self.store.search_many(self.queries, self.field, 5, 0.01, allowed, fast=True)
        same_answer(self, fast, one)
        for result in fast:
            self.assertTrue(all(key in allowed for key, _ in result))

    def test_empty_batch_and_empty_allowed_list(self):
        self.assertEqual(self.store.search_many([], self.field, 3), [])
        self.assertEqual(self.store.search_many(self.queries, self.field, 3, 0.01, []),
                         [[], [], [], []])

    def test_bad_query_is_rejected_before_any_result(self):
        with self.assertRaises(ValueError):
            self.store.search_many([self.queries[0], np.zeros(DIM)], self.field, 3)
        with self.assertRaises(ValueError):
            self.store.search_many(self.queries, "no-such-field", 3)


if __name__ == "__main__":
    unittest.main()
