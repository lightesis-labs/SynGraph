"""May du phong va viec chay lai nhat ky sau su co phai cho ket qua giong tung bit voi noi ghi.

Phep nhan ma tran lam tron khac nhau theo so ban ghi tinh cung luc va theo vi tri dong, nen nhat
ky phai ghi lai ca hai; dung so chieu lon de sai khac neu co hien ra."""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
from support import CONFIG, make

from syngraph import DurableStore

DIM, K = 384, 4


class BitsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def open(self, name, **options):
        store = DurableStore(os.path.join(self.folder, name), CONFIG, DIM, K, **options)
        self.addCleanup(store.close)
        return store

    def write(self, store, seed):
        """Tron ghi lo, ghi le va xoa; co vector trung nhau (hoa diem) va dong bo trong duoc dung
        lai."""
        pool = make("abc", 40, DIM, np.random.default_rng(seed))
        rng = np.random.default_rng(seed + 1)

        def record(key):
            return key, {name: matrix[int(rng.integers(40))] for name, matrix in pool.items()}

        for _ in range(12):
            store.upsert_many([record(f"k{n}") for n in rng.choice(90, 9, replace=False)])
            store.upsert(*record(f"k{int(rng.integers(90))}"))
            present = store.list_keys()
            for key in rng.choice(present, 2, replace=False):
                store.delete(str(key))
            yield

    def assert_same_bits(self, source, target):
        a, b = source._store, target._store
        self.assertEqual(a.rows, b.rows)
        used = len(a.keys)
        self.assertEqual(used, len(b.keys))
        live = np.flatnonzero(a._used())
        for name in ("sims", "ids", "cut"):
            np.testing.assert_array_equal(getattr(a.table, name)[:, live],
                                          getattr(b.table, name)[:, live], err_msg=name)
        for name in a.fields:
            np.testing.assert_array_equal(a.fields[name][live], b.fields[name][live])
        for key in source.list_keys():
            self.assertEqual(source.expand({key: 1.0}), target.expand({key: 1.0}))

    def test_standby_matches_bit_for_bit(self):
        source = self.open("a", keep_changes_bytes=1 << 26)
        source.upsert_many([(f"k{i}", {"a": v}) for i, v in
                            enumerate(make("a", 30, DIM, np.random.default_rng(3))["a"])])
        source.backup(os.path.join(self.folder, "b"))
        target = self.open("b")
        for step, _ in enumerate(self.write(source, 5)):
            if step % 3 == 2:
                source.checkpoint()     # tra cac dong da xoa ve cho tai dung
            while target.position() != source.position():
                status, changes = source.changes(*target.position(), limit_bytes=20000)
                self.assertEqual(status, "ok")
                target.apply_changes(changes)
        self.assert_same_bits(source, target)

    def test_replay_after_a_crash_matches_bit_for_bit(self):
        source = self.open("a")
        for step, _ in enumerate(self.write(source, 7)):
            if step == 5:
                source.checkpoint()
        # Chep thu muc khi kho dang mo: giong dia sau khi may tat, chua kip chup lan cuoi.
        shutil.copytree(os.path.join(self.folder, "a"), os.path.join(self.folder, "b"),
                        ignore=shutil.ignore_patterns("lock"))
        self.assert_same_bits(source, self.open("b"))

    def test_journal_without_row_numbers_still_replays(self):
        """Nhat ky do ban truoc ghi: PUT khong kem so dong."""
        encode = DurableStore._encode_put.__func__

        def old_encode(cls, *arguments):
            operation, body = encode(cls, *arguments)
            return operation & ~0x80, body[4:]

        source = self.open("a")
        pool = make("abc", 20, DIM, np.random.default_rng(11))
        with mock.patch.object(DurableStore, "_encode_put", classmethod(old_encode)):
            for i in range(20):
                source.upsert(f"k{i}", {name: matrix[i] for name, matrix in pool.items()})
        shutil.copytree(os.path.join(self.folder, "a"), os.path.join(self.folder, "b"),
                        ignore=shutil.ignore_patterns("lock"))
        self.assert_same_bits(source, self.open("b"))


if __name__ == "__main__":
    unittest.main()
