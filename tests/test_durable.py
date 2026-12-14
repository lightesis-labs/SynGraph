"""Kho ben: thao tac da bao thanh cong phai con sau khi tien trinh chet; du lieu hong phai bao loi."""
import itertools
import os
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

import crash_writer
from support import CONFIG, DIM, ROOT, assert_matches_rebuild

from syngraph import CompressedCompute, CorruptStore, DurableStore, Ivf, StoreFailed


class DurableTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = os.path.join(self.folder.name, "store")
        self.fields = crash_writer.pool()

    def open(self, **options):
        store = DurableStore(self.path, CONFIG, DIM, crash_writer.K, **options)
        self.addCleanup(store.close)
        return store

    def put(self, store, key, i):
        store.upsert(key, crash_writer.vectors(self.fields, i))

    def abandon(self, store):
        """Gia lap tien trinh chet: nha tep va khoa ma khong chup."""
        store._release()

    def state(self, store):
        """{khoa: cac vector noi lai} cua mot DurableStore."""
        inner = store._store
        return {key: np.concatenate([inner.fields[name][row] for name in inner.names])
                for key, row in inner.rows.items()}

    def expected(self, count):
        model = {}
        for key, i in itertools.islice(crash_writer.operations(), count):
            if i is None:
                del model[key]
            else:
                model[key] = i
        return model

    def matches(self, state, model):
        if state.keys() != model.keys():
            return False
        return all(np.array_equal(state[key], np.concatenate(
            [self.fields[name][i] for name in sorted(self.fields)])) for key, i in model.items())

    def apply(self, store, count, start=0):
        for key, i in itertools.islice(crash_writer.operations(), start, start + count):
            if i is None:
                store.delete(key)
            else:
                self.put(store, key, i)

    def journal(self):
        return os.path.join(self.path, "journal.log")

    def test_reopen_with_and_without_checkpoint(self):
        for clean in (True, False):
            with self.subTest(clean=clean):
                self.path = os.path.join(self.folder.name, f"clean-{clean}")
                store = self.open(checkpoint_bytes=30_000)     # tu chup nhieu lan giua chung
                self.apply(store, 500)
                store.close() if clean else self.abandon(store)
                store = self.open()
                self.assertTrue(self.matches(self.state(store), self.expected(500)))
                assert_matches_rebuild(self, store._store)
                self.apply(store, 100, start=500)
                self.assertTrue(self.matches(self.state(store), self.expected(600)))
                assert_matches_rebuild(self, store._store)
                store.close()

    def test_later_writes_never_touch_what_the_snapshot_uses(self):
        """Vut nhat ky di thi ban chup cung tep vector van la dung trang thai luc chup. Nho tinh
        chat nay ma chay lai nhat ky thay dung nhung vector nhu lan dau."""
        store = self.open()
        self.apply(store, 300)
        store.checkpoint()
        self.apply(store, 300, start=300)
        self.abandon(store)
        with open(self.journal(), "r+b") as f:
            f.truncate(5)
        store = self.open()
        self.assertTrue(self.matches(self.state(store), self.expected(300)))
        assert_matches_rebuild(self, store._store)

    def test_operation_limit_bounds_what_must_be_replayed(self):
        store = self.open(checkpoint_operations=5)
        self.apply(store, 12)
        self.abandon(store)
        store = self.open(checkpoint_operations=5)
        self.assertEqual(store._pending, 2)
        self.assertTrue(self.matches(self.state(store), self.expected(12)))

    def test_rows_are_reused_after_checkpoint(self):
        store = self.open()
        self.put(store, "only", 1)
        for i in range(50):
            self.put(store, "only", i)
            store.checkpoint()
        self.assertLessEqual(len(store._store.keys), 2)

    def test_killed_process_loses_nothing_acknowledged(self):
        for stop_after in (1, 137, 400):
            with self.subTest(stop_after=stop_after):
                path = os.path.join(self.folder.name, f"killed-{stop_after}")
                child = subprocess.Popen(
                    [sys.executable, os.path.join(ROOT, "tests", "crash_writer.py"), path],
                    stdout=subprocess.PIPE, text=True, cwd=ROOT,
                    env={**os.environ, "PYTHONPATH": ROOT})
                try:
                    for _ in range(stop_after):
                        last = int(child.stdout.readline())
                finally:
                    child.kill()
                    rest = child.communicate()[0].split("\n")[:-1]    # bo dong chua in xong
                last = int(rest[-1]) if rest else last
                self.path = path
                store = self.open()
                state = self.state(store)
                # Thao tac dang do (chua bao xong) co the da vao hoac chua.
                self.assertTrue(any(self.matches(state, self.expected(count))
                                    for count in (last + 1, last + 2)),
                                f"mat du lieu sau thao tac {last}")
                assert_matches_rebuild(self, store._store)
                store.close()

    def test_torn_journal_tail_is_dropped(self):
        store = self.open()
        self.apply(store, 20)
        whole = os.path.getsize(self.journal())
        self.apply(store, 1, start=20)
        self.abandon(store)
        with open(self.journal(), "rb") as f:
            data = f.read()
        tails = (data[:whole + 3], data[:whole + 12], data[:-1], data[:whole] + bytes(500),
                 data[:-1] + bytes([data[-1] ^ 1]))
        for number, tail in enumerate(tails):
            with self.subTest(tail=number):
                with open(self.journal(), "wb") as f:
                    f.write(tail)
                with self.assertLogs("syngraph.journal", "WARNING"):
                    store = self.open()
                self.assertTrue(self.matches(self.state(store), self.expected(20)))
                self.assertEqual(os.path.getsize(self.journal()), whole)
                self.abandon(store)

    def test_damage_in_the_middle_is_an_error_not_a_silent_drop(self):
        store = self.open()
        self.apply(store, 20)
        self.abandon(store)
        with open(self.journal(), "rb") as f:
            data = f.read()
        first = 5     # ngay sau dong nhan dang
        for offset in (first, first + 30, 1):     # do dai, noi dung, dong nhan dang
            with self.subTest(offset=offset):
                damaged = bytearray(data)
                damaged[offset] ^= 0xFF
                with open(self.journal(), "wb") as f:
                    f.write(damaged)
                with self.assertRaises(CorruptStore):
                    self.open()
                self.assertEqual(os.path.getsize(self.journal()), len(data))

    def test_crash_between_snapshot_and_journal_reset(self):
        store = self.open()
        self.apply(store, 60)
        with mock.patch.object(store._journal, "reset", side_effect=OSError("power cut")):
            with self.assertRaises(OSError):
                store.checkpoint()
        self.abandon(store)
        store = self.open()
        self.assertTrue(self.matches(self.state(store), self.expected(60)))
        assert_matches_rebuild(self, store._store)

    def test_failed_operation_marks_store_and_reopen_recovers(self):
        store = self.open()
        self.apply(store, 10)
        with mock.patch("syngraph.journal.sync_file", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.put(store, "lost", 1)
        with self.assertRaises(StoreFailed):
            self.put(store, "after", 2)
        store.close()
        store = self.open()
        self.assertTrue(self.matches(self.state(store), self.expected(10)))
        with mock.patch.object(store._store, "upsert", side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                self.put(store, "journaled", 3)
        with self.assertRaises(StoreFailed):
            len(store)
        store.close()
        self.assertIn("journaled", self.open())    # da vao nhat ky thi duoc lam tiep

    def test_failed_auto_checkpoint_keeps_the_operation(self):
        store = self.open(checkpoint_bytes=0)
        with mock.patch.object(store, "_write_snapshot", side_effect=OSError("disk full")):
            with self.assertLogs("syngraph.durable", "ERROR"):
                self.put(store, "kept", 1)
        self.abandon(store)
        self.assertIn("kept", self.open())

    def test_rejected_input_is_not_journaled(self):
        store = self.open()
        size = os.path.getsize(self.journal())
        for key, vectors in (("k", {"a": np.ones(DIM)}), ("k", {"nope": self.fields["a"][0]}),
                             ("nul\x00", {})):
            with self.assertRaises(ValueError):
                store.upsert(key, vectors)
        with self.assertRaises(KeyError):
            store.delete("unknown")
        self.assertEqual(os.path.getsize(self.journal()), size)
        self.assertEqual(len(store), 0)

    def test_refuses_wrong_or_damaged_directory(self):
        os.makedirs(self.path)
        with open(os.path.join(self.path, "photos.txt"), "w") as f:
            f.write("not a store")
        with self.assertRaises(CorruptStore):
            self.open()
        self.assertEqual(sorted(os.listdir(self.path)), ["lock", "photos.txt"])

        self.path = os.path.join(self.folder.name, "real")
        store = self.open()
        self.apply(store, 30)
        store.close()
        for config, dim in ((replace(CONFIG, threshold=0.6), DIM), (CONFIG, DIM * 2)):
            with self.assertRaises(ValueError):
                DurableStore(self.path, config, dim, crash_writer.K)
        vectors = os.path.join(self.path, "vectors", "field_1.f32")
        with open(vectors, "r+b") as f:
            f.truncate(8)
        with self.assertRaises(CorruptStore):
            self.open()
        self.assertEqual(os.path.getsize(vectors), 8)
        with open(os.path.join(self.path, "snapshot.npz"), "wb") as f:
            f.write(struct.pack("<I", 0))
        with self.assertRaises(CorruptStore):
            self.open()

    def damaged_store(self, name, change):
        store = self.open()
        self.apply(store, 30)
        store.close()
        path = os.path.join(self.path, *name)
        with open(path, "r+b") as f:
            change(f)
        with self.assertRaises(CorruptStore):
            self.open()

    def test_damaged_files_are_reported_not_raw_errors(self):
        def flip_middle(f):
            f.seek(os.fstat(f.fileno()).st_size // 2)
            byte = f.read(1)
            f.seek(-1, os.SEEK_CUR)
            f.write(bytes([byte[0] ^ 0xFF]))

        def cut_last_byte(f):
            f.truncate(os.fstat(f.fileno()).st_size - 1)

        def cut_to_ten(f):
            f.truncate(10)

        def bad_float(f):
            f.seek(5 * DIM * 4 + 11)     # mot byte giua vector cua dong 5
            f.write(b"\x7f")

        for number, (name, change) in enumerate((
                (("snapshot.npz",), flip_middle), (("snapshot.npz",), cut_last_byte),
                (("meta.json",), cut_to_ten), (("vectors", "field_0.f32"), bad_float))):
            with self.subTest(file=name[-1], change=change.__name__):
                self.path = os.path.join(self.folder.name, f"damaged{number}")
                self.damaged_store(name, change)

    def test_writes_after_reopen_do_not_reallocate_the_tables(self):
        store = self.open()
        for j in range(1100):        # vuot dung luong toi thieu (1024) de phai chua them cho
            self.put(store, f"many-{j}", j % crash_writer.POOL)
        store.close()
        store = self.open()
        before = store._store.fields
        for j in range(20):
            self.put(store, f"more-{j}", j)
        self.assertIs(store._store.fields, before)
        store.warm()
        assert_matches_rebuild(self, store._store)

    def test_second_opener_is_refused(self):
        store = self.open()
        with self.assertRaisesRegex(RuntimeError, "already open"):
            self.open()
        other = subprocess.run(
            [sys.executable, os.path.join(ROOT, "tests", "crash_writer.py"), self.path],
            capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT},
            timeout=60)
        self.assertNotEqual(other.returncode, 0)
        self.assertIn("already open", other.stderr)
        store.close()
        self.open()

    def test_closed_store(self):
        store = self.open()
        store.close()
        store.close()
        with self.assertRaises(StoreFailed):
            store.search(self.fields["a"][0], "a", 1)

    def test_bulk_load(self):
        records = [(f"r{i}", crash_writer.vectors(self.fields, i)) for i in range(200)]
        store = self.open()
        with self.assertRaises(ValueError):
            store.load(records[:5] + records[:1])      # trung khoa: kho van rong
        self.assertEqual(len(store), 0)
        store.load(records, approximate=Ivf(probes=4))
        with self.assertRaises(ValueError):
            store.load(records)
        self.abandon(store)
        store = self.open()
        self.assertEqual(len(store), 200)
        self.put(store, "one-more", 3)
        self.assertEqual(len(store), 201)

    def test_compressed_compute(self):
        store = self.open(compute=CompressedCompute(), checkpoint_bytes=30_000)
        self.apply(store, 1500)       # du de tep vector phai noi rong khong chi mot lan
        assert_matches_rebuild(self, store._store)
        store.close()
        self.assertTrue(self.matches(self.state(self.open()), self.expected(1500)))

    def test_vector_files_grow(self):
        store = self.open()
        for i in range(1100):     # qua INITIAL_CAPACITY
            self.put(store, f"g{i}", i % crash_writer.POOL)
        self.abandon(store)
        self.assertEqual(len(self.open()), 1100)

    def test_many_threads(self):
        store = self.open(checkpoint_bytes=30_000)
        errors = []

        def work(number):
            try:
                for i in range(60):
                    self.put(store, f"t{number}-{i % 20}", (number * 60 + i) % crash_writer.POOL)
                    store.expand({f"t{number}-{i % 20}": 1.0})
                    store.search(self.fields["a"][i], "a", 3)
                    if i % 7 == 0:
                        store.delete(f"t{number}-{i % 20}")
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        assert_matches_rebuild(self, store._store)


if __name__ == "__main__":
    unittest.main()
