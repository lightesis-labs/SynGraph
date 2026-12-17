"""Loc chon loc (selective=True): chi tinh diem cac dong duoc loc. Cung tap khoa voi quet toan bo,
diem lech nhieu nhat ~1e-6; bo loc rong thi van quet toan bo (giong het tung bit)."""
import unittest
from unittest import mock

import numpy as np
from support import CONFIG, DIM, make

from syngraph import EdgeStore

ROWS = 1600


def vectors_of(pool, i):
    return {name: matrix[i] for name, matrix in pool.items()}


def tag_of(i):
    return {"tag": "rare" if i % 100 == 0 else "common", "even": "yes" if i % 2 == 0 else "no"}


class SelectiveTest(unittest.TestCase):
    def setUp(self):
        self.pool = make("abc", ROWS, DIM, np.random.default_rng(11))
        self.store = EdgeStore(CONFIG, DIM, 8)
        for i in range(ROWS):
            self.store.upsert(f"k{i}", vectors_of(self.pool, i), tag_of(i))
        self.query = self.pool["c"][3]

    def search(self, where, **options):
        return self.store.search(self.query, "c", 50, 0.01, where=where, **options)

    def test_narrow_filter_scores_only_the_kept_rows_and_finds_the_same_keys(self):
        where = {"tag": "rare"}
        with mock.patch.object(self.store.compute, "search",
                               side_effect=AssertionError("full scan")):
            got = self.search(where, selective=True)
        want = self.search(where)
        self.assertEqual([key for key, _ in got], [key for key, _ in want])
        np.testing.assert_allclose([sim for _, sim in got], [sim for _, sim in want], atol=1e-6)
        self.assertGreater(len(want), 1)

    def test_wide_filter_still_scans_everything_and_is_bit_identical(self):
        for where in ({"tag": "common"}, {"even": "yes"}):
            with self.subTest(where=where):
                self.assertEqual(self.search(where, selective=True), self.search(where))

    def test_without_a_filter_selective_changes_nothing(self):
        self.assertEqual(self.store.search(self.query, "c", 50, 0.01, selective=True),
                         self.store.search(self.query, "c", 50, 0.01))

    def test_allowed_keys_count_as_a_filter_too(self):
        allowed = {f"k{i}" for i in range(0, ROWS, 100)}
        got = self.store.search(self.query, "c", 50, 0.01, allowed_keys=allowed, selective=True)
        want = self.store.search(self.query, "c", 50, 0.01, allowed_keys=allowed)
        self.assertEqual([key for key, _ in got], [key for key, _ in want])

    def test_no_row_passes_and_deleted_rows_are_not_found(self):
        self.assertEqual(self.search({"tag": "nobody"}, selective=True), [])
        self.store.delete("k0")
        self.assertNotIn("k0", [key for key, _ in self.search({"tag": "rare"}, selective=True)])

    def test_search_many_gives_the_same_as_one_by_one(self):
        queries = [self.pool["c"][i] for i in (3, 4, 5)]
        got = self.store.search_many(queries, "c", 50, 0.01, where={"tag": "rare"}, selective=True)
        for query, hits in zip(queries, got):
            self.assertEqual(hits, self.store.search(query, "c", 50, 0.01, where={"tag": "rare"},
                                                     selective=True))

    def test_cannot_be_combined_with_probes_or_fast(self):
        with self.assertRaises(ValueError):
            self.search({"tag": "rare"}, selective=True, probes=2)
        with self.assertRaises(ValueError):
            self.store.search_many([self.query], "c", 5, where={"tag": "rare"}, selective=True,
                                   fast=True)


if __name__ == "__main__":
    unittest.main()
