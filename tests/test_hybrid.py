"""Tim theo tu khoa (BM25), gop hang (RRF), bot trung y (MMR): doi chieu voi ban tinh Python thuan;
van ban con nguyen sau khi mo lai, qua ban sao va qua .npz."""
import math
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from support import CONFIG, DIM

from syngraph import DurableStore, EdgeStore
from syngraph.hybrid import diversify, fuse
from syngraph.textindex import TextIndex, tokenize

WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"]


def sentence(rng):
    return " ".join(rng.choice(WORDS, int(rng.integers(1, 12))))


def unit(rng, n, dim=DIM):
    v = rng.standard_normal((n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def reference_bm25(texts, query, k1=1.2, b=0.75):
    """{khoa: diem} cua moi van ban co it nhat mot tu cua cau hoi."""
    words = {key: text.split() for key, text in texts.items()}
    average = sum(map(len, words.values())) / len(words)
    scores = {}
    for term in query.split():
        holding = [key for key, found in words.items() if term in found]
        rarity = math.log(1 + (len(words) - len(holding) + 0.5) / (len(holding) + 0.5))
        for key in holding:
            tf = words[key].count(term)
            norm = k1 * (1 - b + b * len(words[key]) / average)
            scores[key] = scores.get(key, 0) + rarity * tf * (k1 + 1) / (tf + norm)
    return scores


class Tokenizer(unittest.TestCase):
    def test_splits_on_punctuation_and_folds_case(self):
        self.assertEqual(tokenize("Hello, WORLD! x_1"), ["hello", "world", "x", "1"])

    def test_keeps_combining_marks_in_both_normal_forms(self):
        self.assertEqual(tokenize("Việt Nam"), tokenize("Việt nam"))
        self.assertEqual(len(tokenize("Việt")), 1)

    def test_unspaced_scripts_become_character_pairs(self):
        self.assertEqual(tokenize("東京都"), ["東京", "京都"])
        self.assertEqual(tokenize("GPU速度"), ["gpu", "速度"])


class Bm25(unittest.TestCase):
    def test_matches_reference_through_edits_and_filters(self):
        rng = np.random.default_rng(1)
        index, texts, rows = TextIndex(), {}, {}
        for step in range(600):
            key = f"k{rng.integers(0, 80)}"
            rows.setdefault(key, len(rows))
            if key in texts and rng.random() < 0.2:
                index.drop(key)
                del texts[key]
            else:
                texts[key] = sentence(rng)
                index.set(key, rows[key], texts[key])
            if step % 20 or not texts:
                continue
            query = sentence(rng)
            used = rng.random(len(rows)) < 0.7 if step % 40 else None
            allowed = {k: t for k, t in texts.items() if used is None or used[rows[k]]}
            found, scores = index.search(query, 10, used)
            want = reference_bm25(allowed, query) if allowed else {}
            order = sorted(want, key=lambda k: (-round(want[k], 9), rows[k]))[:10]
            self.assertEqual(len(found), len(order))
            np.testing.assert_allclose(scores, [want[k] for k in order], rtol=1e-9)
            for row, score in zip(found.tolist(), scores):
                key = next(k for k, r in rows.items() if r == row)
                self.assertAlmostEqual(want[key], score, places=9)


class FuseAndDiversify(unittest.TestCase):
    def test_reciprocal_rank_fusion(self):
        merged = fuse([[3, 1, 2], [1, 4]], [1.0, 2.0], 60)
        want = {3: 1 / 61, 1: 1 / 62 + 2 / 61, 2: 1 / 63, 4: 2 / 62}
        self.assertEqual([row for row, _ in merged], sorted(want, key=lambda r: -want[r]))
        for row, score in merged:
            self.assertAlmostEqual(score, want[row])

    def test_fusion_is_bit_identical_to_adding_row_by_row(self):
        def reference(rankings, weights, constant):
            scores = {}
            for ranking, weight in zip(rankings, weights):
                for place, row in enumerate(ranking, 1):
                    scores[row] = scores.get(row, 0.0) + weight / (constant + place)
            return sorted(scores.items(), key=lambda item: (-item[1], item[0]))

        rng = np.random.default_rng(3)
        for _ in range(200):
            rankings = [rng.integers(0, 40, rng.integers(0, 30)).tolist()
                        for _ in range(rng.integers(0, 5))]
            weights = rng.uniform(0.1, 3, len(rankings)).tolist()
            constant = [0, 60, 7.5][rng.integers(0, 3)]
            self.assertEqual(fuse(rankings, weights, constant),
                             reference(rankings, weights, constant))     # co ca dong lap trong day
        self.assertEqual(fuse([], [], 60), [])
        self.assertEqual(fuse([[], []], [1.0, 1.0], 60), [])

    def test_diversity_skips_near_copies(self):
        a, b = np.eye(2, dtype=np.float32)
        vectors = np.stack([a, a, b])
        scores = np.array([1.0, 0.99, 0.5])
        self.assertEqual(diversify(vectors, scores, 2, 0.0), [0, 1])
        self.assertEqual(diversify(vectors, scores, 2, 0.6), [0, 2])


class Store(unittest.TestCase):
    def fill(self, store, n=60):
        rng = np.random.default_rng(2)
        vectors, texts = unit(rng, n), {}
        for i in range(n):
            store.upsert(f"r{i}", {"c": vectors[i]}, {"team": "x" if i % 2 else "y"})
            texts[f"r{i}"] = sentence(rng)
            store.set_text(f"r{i}", texts[f"r{i}"])
        return vectors, texts, rng

    def test_hybrid_is_fusion_of_its_sources(self):
        store = EdgeStore(CONFIG, DIM, 8)
        vectors, texts, rng = self.fill(store)
        query, words = unit(rng, 1)[0], "alpha beta"
        by_meaning = [store.rows[k] for k, _ in store.search(query, "c", 50, 1e-6)]
        by_words = store._texts.search(words, 50, store._used())[0].tolist()
        merged = fuse([by_meaning, by_words], [1.0, 1.0], 60)
        got = store.hybrid_search(10, {"c": query}, words)
        self.assertEqual({k for k, _ in got}, {store.keys[row] for row, _ in merged[:10]})
        only = store.hybrid_search(10, text=words, where={"team": "x"})
        self.assertTrue(only and all(store.get(k)["attributes"]["team"] == "x" for k, _ in only))

    def test_text_on_a_side_thread_gives_the_same_result(self):
        store = EdgeStore(CONFIG, DIM, 8)
        _, _, rng = self.fill(store)
        query = unit(rng, 1)[0]
        asks = [dict(vectors={"c": query}, text="alpha beta"),
                dict(vectors={"c": query}, text="gamma", where={"team": "x"}),
                dict(vectors={"c": query}, text="missing")]
        for ask in asks:
            with mock.patch("syngraph.store.PARALLEL_TEXT", 10 ** 9):
                one = store.hybrid_search(10, **ask)
            with mock.patch("syngraph.store.PARALLEL_TEXT", 1):
                self.assertEqual(store.hybrid_search(10, **ask), one)

    def test_bad_inputs_are_refused(self):
        store = EdgeStore(CONFIG, DIM, 8)
        self.fill(store, 5)
        query = unit(np.random.default_rng(0), 1)[0]
        for options in ({}, {"vectors": {"nope": query}}, {"text": "a", "weights": {"c": 1}},
                        {"text": "a", "diversity": 0.5}, {"text": "a", "candidates": 1},
                        {"text": "a", "diversity": 2}, {"text": "a", "text_weight": 0}):
            with self.assertRaises(ValueError, msg=options):
                store.hybrid_search(3, **options)
        with self.assertRaises(KeyError):
            store.set_text("missing", "x")
        with self.assertRaises(TypeError):
            store.set_text("r1", 5)

    def test_text_follows_updates_and_leaves_with_the_record(self):
        store = EdgeStore(CONFIG, DIM, 8)
        vectors, texts, _ = self.fill(store, 20)
        store.upsert("r3", {"c": vectors[4]})
        self.assertEqual(store.get("r3")["text"], texts["r3"])
        store.delete("r3")
        store.upsert("new", {"c": vectors[3]})
        self.assertNotIn("text", store.get("new"))
        store.set_text("r4", "")
        self.assertNotIn("text", store.get("r4"))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "s.npz")
            store.save(path)
            again = EdgeStore.load(path, CONFIG)
        self.assertEqual(again._texts.texts, store._texts.texts)

    def test_durable_replay_checkpoint_and_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            data, copy = os.path.join(folder, "data"), os.path.join(folder, "copy")
            with DurableStore(data, CONFIG, DIM, 8, checkpoint_operations=10**6) as store:
                vectors, texts, rng = self.fill(store, 20)
                store.checkpoint()
                store.upsert("r1", {"c": vectors[0]})       # doi dong
                store.set_text("r2", "kappa kappa")
                store.set_text("r5", None)
                store.delete("r7")
                query = unit(rng, 1)[0]
                want = store.hybrid_search(8, {"c": query}, "kappa alpha", diversity=0.3)
                # Sap: khong chup, mo lai phai chay nhat ky.
                store._release()
            with DurableStore(data, CONFIG, DIM, 8) as store:
                self.assertEqual(store.hybrid_search(8, {"c": query}, "kappa alpha",
                                                     diversity=0.3), want)
                self.assertEqual(store.get("r1")["text"], texts["r1"])
                self.assertEqual(store.get("r2")["text"], "kappa kappa")
                self.assertNotIn("text", store.get("r5"))
                store.backup(copy)
            with DurableStore(copy, CONFIG, DIM, 8) as store:
                self.assertEqual(store.hybrid_search(8, {"c": query}, "kappa alpha",
                                                     diversity=0.3), want)


if __name__ == "__main__":
    unittest.main()
