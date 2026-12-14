"""Duyet bang bang phai cho cung ket qua voi quet song, ke ca khi K nho va loc pham vi chat."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))

from syngraph import ChainConfig, CpuCompute, build_table, live_search, table_neighbors, traverse
from synthetic import make

CONFIG = ChainConfig(relations=(("c", "a"), ("c", "b"), ("a", "c"), ("b", "c")),
                     threshold=0.7, hop_decay=0.8, max_hops=3, beam=3,
                     per_node_limit=4, max_results=5)


class ExactTest(unittest.TestCase):
    def test_table_matches_live(self):
        rng = np.random.default_rng(1)
        fields = make("abc", 1500, 64, rng)
        fallbacks = 0
        for k in (2, 8, 32):
            table = build_table(fields, CONFIG, k, CpuCompute(block=400))
            for share in (1.0, 0.3):
                allowed = rng.random(1500) < share
                stats = {}
                fast = table_neighbors(table, fields, allowed, CONFIG, stats)
                for _ in range(30):
                    seeds = {int(s): 1.0 for s in rng.choice(1500, 3, replace=False)}
                    want = traverse(seeds, lambda n, r: live_search(
                        fields, CONFIG.relations[r], n, allowed, CONFIG), CONFIG)
                    got = traverse(seeds, fast, CONFIG)
                    # Hai muc diem gan bang nhau co the doi cho do lam tron: so theo tap va diem.
                    self.assertEqual(sorted(i for i, _ in got), sorted(i for i, _ in want))
                    np.testing.assert_allclose([s for _, s in got], [s for _, s in want], atol=1e-5)
                fallbacks += stats["fallback"]
        self.assertGreater(fallbacks, 0, "test phai di qua duong quet du phong")


if __name__ == "__main__":
    unittest.main()
