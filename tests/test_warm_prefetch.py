"""Lam am co doc truoc tu dia: khong doi du lieu, bao dung so byte, dung san chi muc do thi."""
import os
import tempfile
import unittest

import numpy as np

import crash_writer
from support import CONFIG, DIM, assert_matches_rebuild

from syngraph import DurableStore


class WarmPrefetchTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = os.path.join(self.folder.name, "store")
        pool = crash_writer.pool()
        store = DurableStore(self.path, CONFIG, DIM, crash_writer.K)
        for i in range(120):
            store.upsert(f"k{i}", crash_writer.vectors(pool, i))
        store.close()
        self.store = DurableStore(self.path, CONFIG, DIM, crash_writer.K)
        self.addCleanup(self.store.close)

    def test_prefetch_touches_every_live_row_and_changes_nothing(self):
        inner = self.store._store
        before = {name: np.array(matrix[:len(inner.keys)]) for name, matrix in inner.fields.items()}
        touched = inner.prefetch(threads=3, block_bytes=4 * DIM * 16)
        self.assertEqual(touched, 4 * DIM * len(inner.keys) * len(inner.fields))
        for name, matrix in inner.fields.items():
            self.assertTrue(np.array_equal(before[name], matrix[:len(inner.keys)]))
        assert_matches_rebuild(self, inner)

    def test_warm_options(self):
        inner = self.store._store
        self.store.warm(prefetch=False)
        self.assertEqual(inner._graphs, {})
        self.store.warm(graph=True)
        self.assertEqual(len(inner._graphs), 1)
        assert_matches_rebuild(self, inner)


if __name__ == "__main__":
    unittest.main()
