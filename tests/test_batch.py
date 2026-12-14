"""Ghi lo: quan he khong doi xung, cung truong, chia khoi, nhat ky va loi giua chung."""
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest import mock

import numpy as np
from support import CONFIG, DIM, ROOT, assert_matches_rebuild, make

from syngraph import CpuCompute, DurableStore, EdgeStore, StoreFailed
from syngraph.journal import Journal


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.pool = make("abc", 120, DIM, np.random.default_rng(41))
        self.records = [(str(i), {name: matrix[i].copy() for name, matrix in self.pool.items()})
                        for i in range(120)]

    def test_boolean_vector_is_rejected_and_durable_returns_rows(self):
        store = EdgeStore(CONFIG, DIM, 3, capacity=4, compute=CpuCompute())
        with self.assertRaises(TypeError):
            store.upsert_many([("x", {"a": [True] + [False] * (DIM - 1)})])
        self.assertEqual(len(store), 0)
        with tempfile.TemporaryDirectory() as directory:
            durable = DurableStore(directory, CONFIG, DIM, 3, compute=CpuCompute())
            try:
                self.assertEqual(durable.upsert_many(self.records[:3]), [0, 1, 2])
                self.assertEqual(durable.upsert_many([]), [])
            finally:
                durable.close()

    def test_small_blocks_ties_and_missing_fields(self):
        config = replace(CONFIG, relations=(("a", "a"), ("a", "b")), threshold=0.01)
        records = [(key, {name: values[name] for name in ("a", "b")})
                   for key, values in self.records]
        store = EdgeStore(config, DIM, 3, capacity=1, compute=CpuCompute(block=3))
        store.upsert_many(records[:40])
        for key in ("0", "3", "8"):
            store.delete(key)
        store.upsert_many(records[38:80] + [("missing", {}), ("tie", records[40][1])])
        assert_matches_rebuild(self, store)
        # Doi moi ca lo trong kho da day danh sach, can bu nhung muc ngoai K.
        store.upsert_many([(str(i), records[100 + i][1]) for i in range(20)])
        assert_matches_rebuild(self, store)

    def open(self, path, **options):
        store = DurableStore(path, CONFIG, DIM, 3, **options)
        self.addCleanup(store.close)
        return store

    def test_group_sync_replay_and_snapshot_rows(self):
        with tempfile.TemporaryDirectory() as path:
            store = self.open(path)
            store.upsert_many(self.records[:30])
            store.checkpoint()
            for key in ("1", "7"):
                store.delete(key)
            store.checkpoint()
            with mock.patch("syngraph.journal.sync_file", wraps=os.fsync) as sync:
                store.upsert_many(self.records[20:60])
                self.assertEqual(sync.call_count, 1)
            expected = store._store.table.sims[:, :len(store._store.keys)].copy()
            rows = store._store.rows.copy()
            assert_matches_rebuild(self, store._store)
            store._release()  # Mo lai tu nhat ky, khong chup.
            store = self.open(path)
            self.assertEqual(store._store.rows, rows)
            np.testing.assert_allclose(store._store.table.sims[:, :expected.shape[1]], expected,
                                       atol=1e-5)
            assert_matches_rebuild(self, store._store)
            store.upsert_many(self.records[60:80])
            store.close()

    def test_rejected_batch_empty_and_auto_checkpoint(self):
        with tempfile.TemporaryDirectory() as path:
            store = self.open(path, checkpoint_operations=3)
            size = store._journal.size
            with mock.patch.object(store._journal, "append_many") as append:
                store.upsert_many([])
                append.assert_not_called()
            for batch in ([self.records[0]] * 2,
                          [self.records[0], ("bad", {"a": [0]})]):
                with self.assertRaises(ValueError):
                    store.upsert_many(batch)
            self.assertEqual(store._journal.size, size)
            store.upsert_many(self.records[:6])
            self.assertEqual(store._pending, 0)
            store.close()

    def test_compute_failure_and_sync_failure_require_reopen(self):
        with tempfile.TemporaryDirectory() as path:
            store = self.open(path)
            with (mock.patch.object(store._store, "_upsert_many", side_effect=MemoryError),
                  self.assertRaises(MemoryError)):
                store.upsert_many(self.records[:8])
            with self.assertRaises(StoreFailed):
                len(store)
            store.close()
            store = self.open(path)
            self.assertEqual(len(store), 8)
            assert_matches_rebuild(self, store._store)
            with (mock.patch("syngraph.journal.sync_file", side_effect=OSError("disk full")),
                  self.assertRaises(OSError)):
                store.upsert_many(self.records[8:16])
            store.close()
            store = self.open(path)
            self.assertEqual(len(store), 8)
            store.close()

    def test_torn_batch_is_dropped_whole_and_earlier_frames_stay(self):
        with tempfile.TemporaryDirectory() as path:
            store = self.open(path)
            store.upsert(*self.records[0])
            store.upsert_many(self.records[1:6])    # Ca lo la mot khung: dut thi mat ca lo.
            store._release()
            journal = os.path.join(path, "journal.log")
            with open(journal, "r+b") as f:
                f.truncate(os.fstat(f.fileno()).st_size - 7)
            with self.assertLogs("syngraph.journal", "WARNING"):
                store = self.open(path)
            self.assertEqual(set(store._store.rows), {"0"})
            assert_matches_rebuild(self, store._store)
            store.close()

    def test_concurrent_batches_and_readers(self):
        with tempfile.TemporaryDirectory() as path:
            store = self.open(path)
            def work(number):
                for start in range(number * 30, (number + 1) * 30, 10):
                    store.upsert_many(self.records[start:start + 10])
                    store.search(self.pool["a"][start], "a", 3)
                    store.expand({str(start): 1.0})
            with ThreadPoolExecutor(max_workers=4) as workers:
                list(workers.map(work, range(4)))  # Loi trong luong phai lam test that bai.
            self.assertEqual(len(store), 120)
            assert_matches_rebuild(self, store._store)
            store.close()

    def test_empty_journal_batch_does_not_sync(self):
        with tempfile.TemporaryDirectory() as path:
            journal = Journal(os.path.join(path, "journal"))
            try:
                with mock.patch("syngraph.journal.sync_file") as sync:
                    journal.append_many([])
                    sync.assert_not_called()
            finally:
                journal.close()

    def test_killed_process_keeps_acknowledged_batches(self):
        from crash_batch_writer import BATCH
        from crash_writer import POOL, K, pool

        fields = pool()
        with tempfile.TemporaryDirectory() as directory:
            for stop_after in (3, 10):
                path = os.path.join(directory, str(stop_after))
                child = subprocess.Popen(
                    [sys.executable, os.path.join(ROOT, "tests", "crash_batch_writer.py"), path],
                    stdout=subprocess.PIPE, text=True, cwd=ROOT,
                    env={**os.environ, "PYTHONPATH": ROOT})
                try:
                    last = 0
                    for _ in range(stop_after):
                        line = child.stdout.readline()
                        self.assertTrue(line, "child exited before acknowledging a batch")
                        last = int(line)
                finally:
                    child.kill()
                    remaining = child.communicate()[0].splitlines()
                if remaining:
                    last = int(remaining[-1])
                with DurableStore(path, CONFIG, DIM, K) as store:
                    self.assertGreaterEqual(len(store), last)
                    self.assertLessEqual(len(store), last + BATCH)
                    inner = store._store
                    self.assertEqual(set(inner.rows), {str(i) for i in range(len(store))})
                    for key, row in inner.rows.items():
                        for name in fields:
                            np.testing.assert_array_equal(inner.fields[name][row],
                                                          fields[name][int(key) % POOL])
                    assert_matches_rebuild(self, inner)
                del inner  # Dong anh xa truoc khi xoa thu muc tren Windows.
