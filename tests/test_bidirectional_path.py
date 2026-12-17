"""Tim duong ngan nhat hai dau (graph.shortest_rows) cho ket qua giong het tim mot dau + walk_back."""
import unittest

import numpy as np

from syngraph import graph


def index(n, src, dst):
    src, dst = np.asarray(src, np.int32), np.asarray(dst, np.int32)
    return graph.GraphIndex(n, np.ones(n, bool), src, dst, np.ones(len(src), np.float32))


def one_sided(g, a, b, depth):
    dist = graph.bfs_levels(g, a, b, depth)[0]
    return graph.walk_back(g, dist, b) if dist[b] >= 0 else None


class BidirectionalPathTest(unittest.TestCase):
    def test_equals_one_sided_search_on_random_graphs(self):
        rng = np.random.default_rng(7)
        for n, edges in ((40, 60), (200, 500), (300, 330), (150, 900), (60, 60)):
            g = index(n, rng.integers(0, n, edges), rng.integers(0, n, edges))    # co canh lap, vong
            for _ in range(120):
                a, b = (int(x) for x in rng.choice(n, 2, replace=False))
                for depth in (1, 2, 3, 5, n):
                    want = one_sided(g, a, b, depth)
                    got, done = graph.shortest_rows(g, a, b, depth)
                    self.assertTrue(done)
                    self.assertEqual(got, want, (n, edges, a, b, depth))

    def test_many_equal_paths_pick_smallest_rows_from_the_target(self):
        # 0 -> {1,2,3} -> {4,5} -> 6, moi nut o lop giua deu toi duoc moi nut o lop sau
        src = [0, 0, 0] + [m for m in (1, 2, 3) for _ in (4, 5)] + [4, 5]
        dst = [1, 2, 3] + [t for _ in (1, 2, 3) for t in (4, 5)] + [6, 6]
        g = index(7, src, dst)
        self.assertEqual(graph.shortest_rows(g, 0, 6, 9)[0], [0, 1, 4, 6])
        self.assertEqual(graph.shortest_rows(g, 0, 6, 3)[0], [0, 1, 4, 6])
        self.assertIsNone(graph.shortest_rows(g, 0, 6, 2)[0])

    def test_direction_matters_and_unreachable(self):
        g = index(4, [0, 1], [1, 2])
        self.assertEqual(graph.shortest_rows(g, 0, 2, 5)[0], [0, 1, 2])
        self.assertIsNone(graph.shortest_rows(g, 2, 0, 5)[0])
        self.assertIsNone(graph.shortest_rows(g, 0, 3, 5)[0])

    def test_tie_breaks_from_target_even_when_the_other_meeting_row_is_smaller(self):
        # Hai phia gap o {1, 2}, nhung nut ke dich nho hon la 7 va no noi tu 2.
        g = index(14, [0, 0, 0, 1, 2, 7, 8, 10, 11, 12, 13],
                  [1, 2, 3, 8, 7, 9, 9, 1, 1, 2, 2])
        for _ in range(2):     # kiem ca lan dung lai mang danh dau
            self.assertEqual(graph.shortest_rows(g, 0, 9, 3), ([0, 2, 7, 9], True))
            self.assertEqual(graph.shortest_rows(g, 0, 9, 2), (None, True))

    def test_budget_stops_before_opening_too_many_edges(self):
        g = index(6, [0, 0, 0, 1, 2, 3], [1, 2, 3, 5, 5, 5])
        self.assertEqual(graph.shortest_rows(g, 0, 5, 5, 10**6), ([0, 1, 5], True))
        self.assertEqual(graph.shortest_rows(g, 0, 5, 5, 0), (None, False))


if __name__ == "__main__":
    unittest.main()
