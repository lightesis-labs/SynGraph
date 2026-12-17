"""Gop lo khong doi ket qua: tim tu khoa, cham nhieu vector va tim lai cho nhieu cau phai giong
het tung bit so voi hoi tung cau (CPU va card)."""
import math
import os
import unittest
from unittest import mock

import numpy as np
from support import CONFIG, DIM

from syngraph import EdgeStore
from syngraph.textindex import B, K1, TextIndex

SYNBIT = os.environ.get("SYNBIT_PATH")
try:
    from syngraph import GpuCompute
    GpuCompute(SYNBIT).close()
    CARD = True
except Exception:
    CARD = False

WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
PART = 16


def unit(rng, n, dim):
    v = rng.standard_normal((n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def sentence(rng, low=1, high=10):
    return " ".join(rng.choice(WORDS, int(rng.integers(low, high))))


def old_search(index, query, limit, used):
    """Ban tim tu khoa truoc khi gop lo (giu nguyen thu tu phep tinh) de so tung bit."""
    if used is None:
        count, total = len(index.texts), index._total
    else:
        docs = np.flatnonzero(index._held[:len(index._terms)])
        docs = docs[used[index.rows[docs]]]
        count, total = len(docs), int(index.lengths[docs].sum())
    if not count or not total:
        return np.zeros(0, np.int64), np.zeros(0, np.float64)
    average = total / count
    wanted = {}
    for token in index.tokenize(query):
        wanted[token] = wanted.get(token, 0) + 1
    total_of = np.zeros(len(index._terms))
    for term, repeats in wanted.items():
        got = index._term(term)
        if got is None:
            continue
        docs, tf = got
        if used is not None:
            keep = used[index.rows[docs]]
            docs, tf = docs[keep], tf[keep]
        if not len(docs):
            continue
        rarity = math.log(1 + (count - len(docs) + 0.5) / (len(docs) + 0.5))
        norm = K1 * (1 - B + B * index.lengths[docs] / average)
        total_of[docs] += repeats * rarity * tf * (K1 + 1) / (tf + norm)
    docs = np.flatnonzero(total_of)
    score, rows = total_of[docs], index.rows[docs]
    order = np.lexsort((rows, -score))[:limit]
    return rows[order], score[order]


def same(test, got, want):
    test.assertEqual(len(got), len(want))
    for (rows, scores), (rows2, scores2) in zip(got, want):
        np.testing.assert_array_equal(rows, rows2)
        test.assertEqual(np.asarray(scores).tobytes(), np.asarray(scores2).tobytes())


class Words(unittest.TestCase):
    def test_batch_equals_old_single_search_bits(self):
        rng = np.random.default_rng(4)
        index = TextIndex()
        for i in range(300):
            index.set(f"k{i}", i, sentence(rng))
        for i in range(0, 300, 7):
            index.drop(f"k{i}")
        queries = [sentence(rng, 1, 6) for _ in range(30)] + ["alpha alpha beta", "nothing", ""]
        for used in (None, rng.random(300) < 0.5, np.zeros(300, bool)):
            want = [old_search(index, q, 12, used) for q in queries]
            same(self, index.search_many(queries, 12, used), want)
            same(self, [index.search(q, 12, used) for q in queries], want)


class Many(unittest.TestCase):
    def store(self, compute=None, n=120):
        rng = np.random.default_rng(5)
        store = EdgeStore(CONFIG, DIM, 8, compute=compute)
        for i in range(n):
            store.upsert(f"r{i}", {"c": unit(rng, 1, DIM)[0], "a": unit(rng, 1, DIM)[0]},
                         {"team": "x" if i % 3 else "y"})
            store.set_text(f"r{i}", sentence(rng))
            if i % 4:
                store.set_parts(f"r{i}", unit(rng, int(rng.integers(1, 9)), PART))
        return store, rng

    def requests(self, rng):
        return [{"vectors": {"c": unit(rng, 1, DIM)[0]}, "text": sentence(rng, 1, 4)},
                {"text": "alpha beta beta"},
                {"parts": unit(rng, 3, PART)},
                {"vectors": {"c": unit(rng, 1, DIM)[0], "a": unit(rng, 1, DIM)[0]},
                 "parts": unit(rng, 5, PART), "text": "gamma"},
                {"vectors": {"a": unit(rng, 1, DIM)[0]}}] * 2

    def check(self, store, rng):
        asks = self.requests(rng)
        options = [{}, {"where": {"team": "x"}}, {"diversity": 0.4, "diversity_field": "c"},
                   {"weights": {"c": 2.0}, "text_weight": 0.5, "candidates": 70,
                    "allowed_keys": [f"r{i}" for i in range(0, 120, 2)]}]
        for option in options:
            asks_now = asks if "weights" not in option else [
                a for a in asks if "c" in (a.get("vectors") or {})]
            alone = [store.hybrid_search(6, **a, **option) for a in asks_now]
            self.assertEqual(store.hybrid_search_many(asks_now, 6, **option), alone)
            with mock.patch("syngraph.store.PARALLEL_TEXT", 1):
                self.assertEqual(store.hybrid_search_many(asks_now, 6, **option), alone)
        sets = [unit(rng, k, PART) for k in (1, 2, 7, 3, 12)]
        for where in (None, {"team": "y"}):
            alone = [store.search_parts(q, 9, where=where) for q in sets]
            self.assertEqual(store.search_parts_many(sets, 9, where=where), alone)

    def test_cpu(self):
        store, rng = self.store()
        self.check(store, rng)
        self.assertEqual(store.hybrid_search_many([], 3), [])
        with self.assertRaises(ValueError):
            store.hybrid_search_many([{"text": "a"}, {"vectors": {"nope": [1.0]}}], 3)
        with self.assertRaises(ValueError):
            store.hybrid_search_many([{"text": "a", "other": 1}], 3)
        self.assertEqual(store.hybrid_search_many([{"text": "a"}] * 2, 3, allowed_keys=[]),
                         [[], []])

    @unittest.skipUnless(CARD, "needs an NVIDIA card and SYNBIT_PATH")
    def test_card_including_groups_split_across_score_blocks(self):
        for budget in (None, 4 * 9 * 600):     # nho: cau cua mot nhom nam tren hai khoi diem
            compute = GpuCompute(SYNBIT) if budget is None else GpuCompute(SYNBIT,
                                                                             score_bytes=budget)
            self.addCleanup(compute.close)
            store, rng = self.store(compute)
            with mock.patch("syngraph.parts.GATHER_SHARE", 0):      # luon cham tren card
                self.check(store, rng)


if __name__ == "__main__":
    unittest.main()
