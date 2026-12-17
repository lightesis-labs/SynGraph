"""Nhat ky sua cua EdgeTable va so sanh mat na: phai cho dung ket qua nhu cach quet ca bang."""
import unittest

import numpy as np

from syngraph.compute import differences
from syngraph.edges import EdgeTable


class EdgeLogTests(unittest.TestCase):
    def test_changed_since_matches_full_scan(self):
        rng = np.random.default_rng(0)
        rows = 20000
        table = EdgeTable.empty(1, rows, 4)
        for i in range(4000):
            kind = rng.integers(0, 8)
            if kind == 0:
                table.touch(int(rng.integers(rows)))
            elif kind == 1:
                table.touch(rng.integers(0, rows, rng.integers(0, 30)))
            elif kind == 2:
                table.touch(rng.random(rows) < 0.001)
            elif kind == 3 and i % 200 == 0:
                table.touch(slice(0, int(rng.integers(rows))))
            elif kind == 4 and i % 100 == 0:
                table.touch(rng.integers(0, rows, 6000))      # qua lon: nhat ky bi xoa
            else:
                table.touch(rng.integers(0, rows, 3).tolist())
            since = max(0, table.version - int(rng.integers(0, 3000 if i % 7 == 0 else 20)))
            np.testing.assert_array_equal(table.changed_since(since),
                                          np.flatnonzero(table.stamps > since), err_msg=str((i, since)))

    def test_log_ignores_later_edits_of_callers_array(self):
        table = EdgeTable.empty(1, 100, 4)
        rows = np.array([3, 5])
        table.touch(rows)
        rows[:] = 90
        np.testing.assert_array_equal(table.changed_since(0), [3, 5])

    def test_negative_row_means_last_row(self):
        table = EdgeTable.empty(1, 100, 4)
        table.touch(-1)
        table.touch(np.array([-2, 5]))
        np.testing.assert_array_equal(table.changed_since(0), np.flatnonzero(table.stamps > 0))
        np.testing.assert_array_equal(table.changed_since(0), [5, 98, 99])

    def test_differences_with_strided_arrays(self):
        old = np.zeros(40, bool)
        new = np.zeros(80, bool)
        new[::2][[3, 17, 39]] = True
        np.testing.assert_array_equal(differences(old, new[::2]), [3, 17, 39])

    def test_differences(self):
        rng = np.random.default_rng(1)
        for length in (0, 1, 7, 8, 9, 63, 64, 65, 1000):
            for rate in (0, 0.01, 0.5, 1):
                old = rng.random(length) < 0.5
                new = old.copy()
                flip = rng.random(length) < rate
                new[flip] = ~new[flip]
                np.testing.assert_array_equal(differences(old, new), np.flatnonzero(old != new))


if __name__ == "__main__":
    unittest.main()
