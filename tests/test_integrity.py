"""Toan ven du lieu tren dia: ma kiem vector, mo phong mat dien, sao luu nong.

Mo phong mat dien KHONG phai cat dien that: ta dung lai hau qua co the xay ra (nhat ky bi cat o
bat ky byte nao, trang chua ghi cua tep vector mat hoac thanh rac, tep tam do dang) roi kiem tra
kho mo lai dung. Khong thay the viec thu rut dien that tren o dia that."""
import itertools
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
from support import CONFIG, DIM, POOL, assert_matches_rebuild, make

import crash_writer
from syngraph import CorruptStore, DurableStore, StoreFailed
from syngraph.vectors import DiskVectors, VectorFileDamaged


def snapshot_alive(directory):
    with np.load(os.path.join(directory, "snapshot.npz"), allow_pickle=False) as data:
        return data["alive"]


class IntegrityBase(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = os.path.join(self.folder.name, "store")
        self.fields = crash_writer.pool()

    def open(self, path=None, **options):
        store = DurableStore(path or self.path, CONFIG, DIM, crash_writer.K, **options)
        self.addCleanup(store.close)
        return store

    def apply(self, store, count, start=0):
        for key, i in itertools.islice(crash_writer.operations(), start, start + count):
            if i is None:
                store.delete(key)
            else:
                store.upsert(key, crash_writer.vectors(self.fields, i))

    def state(self, store):
        inner = store._store
        return {key: np.concatenate([inner.fields[name][row] for name in inner.names])
                for key, row in inner.rows.items()}

    def model(self, count):
        model = {}
        for key, i in itertools.islice(crash_writer.operations(), count):
            if i is None:
                del model[key]
            else:
                model[key] = i
        return model

    def matches(self, store, count):
        state, model = self.state(store), self.model(count)
        return state.keys() == model.keys() and all(
            np.array_equal(state[key], np.concatenate(
                [self.fields[name][i] for name in sorted(self.fields)])) for key, i in model.items())


class ChecksumTest(IntegrityBase):
    def flip_lowest_bit(self, field_index, row):
        """Doi 1 bit thap nhat cua phan thap phan: do dai vector gan nhu khong doi, kiem do dai
        khong bat duoc, chi ma kiem bat duoc."""
        with open(os.path.join(self.path, "vectors", f"field_{field_index}.f32"), "r+b") as f:
            f.seek(row * DIM * 4)
            byte = f.read(1)
            f.seek(row * DIM * 4)
            f.write(bytes([byte[0] ^ 1]))

    def test_one_flipped_bit_in_a_live_row_is_reported(self):
        store = self.open()
        self.apply(store, 60)
        rows = dict(store._store.rows)
        store.close()
        key = next(iter(rows))
        for field_index in range(3):
            with self.subTest(field=field_index):
                self.flip_lowest_bit(field_index, rows[key])
                with self.assertRaises(CorruptStore) as caught:
                    DurableStore(self.path, CONFIG, DIM, crash_writer.K)
                self.assertIn(f"row {rows[key]}", str(caught.exception))
                self.flip_lowest_bit(field_index, rows[key])        # tra lai
                self.open().close()                                 # mo duoc lai nhu cu

    def test_damage_in_a_free_row_is_not_a_false_alarm(self):
        store = self.open()
        self.apply(store, 150)
        store.checkpoint()
        used = len(store._store.keys)
        alive = store._store._used().copy()
        store.close()
        free = np.flatnonzero(~alive)
        self.assertGreater(len(free), 0)
        for row in free[:5].tolist():
            self.flip_lowest_bit(0, row)
        store = self.open()
        self.assertEqual(len(store._store.keys), used)
        self.assertTrue(self.matches(store, 150))

    def test_checksums_follow_updates_and_growth(self):
        store = self.open()
        self.apply(store, 400)        # lon hon dung luong ban dau cua bang: bang phai lon them
        store.close()
        store = self.open()
        self.assertTrue(self.matches(store, 400))
        self.apply(store, 100, start=400)
        store.close()
        store = self.open()
        self.assertTrue(self.matches(store, 500))
        assert_matches_rebuild(self, store._store)

    def test_saved_checksums_of_the_wrong_shape_are_refused(self):
        disk = DiskVectors(os.path.join(self.folder.name, "v"))
        fields = disk.resize(["a", "b"], None, 8, DIM)
        with self.assertRaises(ValueError):
            disk.adopt(fields, np.ones(4, bool), np.zeros((2, 5), np.uint32))
        with self.assertRaises(VectorFileDamaged):
            disk.adopt(fields, np.ones(4, bool), np.ones((2, 4), np.uint32))

    def test_unwritten_rows_beyond_the_snapshot_do_not_matter(self):
        store = self.open()
        self.apply(store, 40)
        store.close()
        with open(os.path.join(self.path, "vectors", "field_0.f32"), "ab") as f:
            f.write(os.urandom(4096))
        store = self.open()
        self.assertTrue(self.matches(store, 40))


class PowerLossTest(IntegrityBase):
    OPERATIONS = 130
    CHECKPOINT_OPERATIONS = 100

    def crashed_copy(self, name):
        """Chay, roi 'mat dien' ngay sau thao tac cuoi (khong chup, khong dong). Tra ve thu muc
        goc va kich thuoc nhat ky truoc thao tac cuoi."""
        store = self.open(checkpoint_operations=self.CHECKPOINT_OPERATIONS)
        self.apply(store, self.OPERATIONS - 1)
        before = store._journal.size
        self.apply(store, 1, start=self.OPERATIONS - 1)
        after = store._journal.size
        store._release()
        base = os.path.join(self.folder.name, name)
        shutil.copytree(self.path, base)
        return base, before, after

    def test_journal_cut_at_any_byte_of_the_last_record(self):
        base, before, after = self.crashed_copy("base")
        self.assertGreater(after - before, 100)
        cuts = sorted(set(range(before, before + 16)) | set(range(after - 8, after))
                      | set(range(before, after, 13)))
        for cut in cuts:
            with self.subTest(cut=cut - before):
                path = os.path.join(self.folder.name, "cut")
                shutil.rmtree(path, ignore_errors=True)
                shutil.copytree(base, path)
                with open(os.path.join(path, "journal.log"), "r+b") as f:
                    f.truncate(cut)
                store = self.open(path)
                self.assertTrue(self.matches(store, self.OPERATIONS - 1), "phai thanh truoc")
                if cut % 5 == 0:
                    assert_matches_rebuild(self, store._store)
                store.close()
        store = self.open(base)
        self.assertTrue(self.matches(store, self.OPERATIONS))
        assert_matches_rebuild(self, store._store)

    def test_journal_extended_with_zeros(self):
        """Mot so he tep cap truoc cho roi mat dien: duoi nhat ky toan so 0."""
        base, _, after = self.crashed_copy("base")
        for extra in (1, 7, 4096):
            with self.subTest(extra=extra):
                path = os.path.join(self.folder.name, f"zeros-{extra}")
                shutil.copytree(base, path)
                with open(os.path.join(path, "journal.log"), "ab") as f:
                    f.write(bytes(extra))
                store = self.open(path)
                self.assertTrue(self.matches(store, self.OPERATIONS))
                store.close()

    def test_unflushed_vector_pages_are_lost_or_garbage(self):
        """Trang cua tep vector chua xuong dia luc mat dien: dong ngoai ban chup mat het hoac la
        rac. Nhat ky giu day du vector nen chay lai phai dung."""
        base, _, _ = self.crashed_copy("base")
        alive = snapshot_alive(base)
        rng = np.random.default_rng(1)
        for mode in ("zeros", "garbage"):
            with self.subTest(mode=mode):
                path = os.path.join(self.folder.name, mode)
                shutil.copytree(base, path)
                for index in range(3):
                    with open(os.path.join(path, "vectors", f"field_{index}.f32"), "r+b") as f:
                        for row in range(len(alive) + 40):
                            if row < len(alive) and alive[row]:
                                continue        # dong ban chup dang dung: khong bi ghi sau ban chup
                            f.seek(row * DIM * 4)
                            f.write(bytes(DIM * 4) if mode == "zeros"
                                    else rng.bytes(DIM * 4))
                store = self.open(path)
                self.assertTrue(self.matches(store, self.OPERATIONS))
                assert_matches_rebuild(self, store._store)
                store.close()

    def test_interrupted_snapshot_leaves_a_ignorable_temporary_file(self):
        base, _, _ = self.crashed_copy("base")
        with open(os.path.join(base, "snapshot.npz.tmp"), "wb") as f:
            f.write(os.urandom(500))            # ban chup do dang, chua kip doi ten
        store = self.open(base)
        self.assertTrue(self.matches(store, self.OPERATIONS))
        store.checkpoint()
        self.assertFalse(os.path.exists(os.path.join(base, "snapshot.npz.tmp")))
        store.close()
        self.assertTrue(self.matches(self.open(base), self.OPERATIONS))

    def test_repeated_crashes_while_recovering(self):
        """Mo, ghi them, mat dien, lap lai nhieu lan: khong lech dan."""
        done = 0
        for round_ in range(6):
            store = self.open(checkpoint_operations=17)
            self.assertTrue(self.matches(store, done), f"vong {round_}")
            self.apply(store, 23, start=done)
            done += 23
            store._release()
        store = self.open()
        self.assertTrue(self.matches(store, done))
        assert_matches_rebuild(self, store._store)


class ReplaceOverTest(unittest.TestCase):
    def test_windows_retries_a_busy_target_then_gives_up_with_the_real_error(self):
        from syngraph import files
        busy = PermissionError("busy")
        with mock.patch.object(files.sys, "platform", "win32"), \
                mock.patch.object(files.time, "sleep"):
            with mock.patch.object(files.os, "replace", side_effect=[busy, busy, None]) as replace:
                files.replace_over("a", "b")
                self.assertEqual(replace.call_count, 3)
            with mock.patch.object(files.os, "replace", side_effect=busy) as replace:
                with self.assertRaises(PermissionError):
                    files.replace_over("a", "b", attempts=4)
                self.assertEqual(replace.call_count, 4)

    def test_other_systems_do_not_retry(self):
        from syngraph import files
        with mock.patch.object(files.sys, "platform", "linux"), \
                mock.patch.object(files.os, "replace", side_effect=PermissionError("no")) as replace:
            with self.assertRaises(PermissionError):
                files.replace_over("a", "b")
            self.assertEqual(replace.call_count, 1)


class BackupTest(IntegrityBase):
    def fill(self, store, count=120):
        pool = make("abc", POOL, DIM, np.random.default_rng(2))
        for i in range(count):
            store.upsert(f"k{i}", {name: matrix[i] for name, matrix in pool.items()},
                         {"lang": ("vi", "en")[i % 2]})
        return pool

    def test_backup_opens_as_the_same_store_and_is_independent(self):
        store = self.open()
        pool = self.fill(store)
        target = os.path.join(self.folder.name, "copy")
        store.backup(target)
        self.assertEqual(sorted(os.listdir(target)), ["meta.json", "snapshot.npz", "vectors"])
        before = store.search(pool["c"][3], "c", 10, 0.1, where={"lang": "en"})
        store.delete("k3")                                       # sau sao luu: khong anh huong
        store.upsert("later", {name: matrix[200] for name, matrix in pool.items()})
        copy = self.open(target)
        self.assertEqual(len(copy), 120)
        self.assertNotIn("later", copy)
        self.assertEqual(copy.search(pool["c"][3], "c", 10, 0.1, where={"lang": "en"}), before)
        self.assertEqual(copy.get_attributes("k4"), {"lang": "vi"})
        assert_matches_rebuild(self, copy._store)
        copy.upsert("more", {name: matrix[300] for name, matrix in pool.items()})   # ghi duoc tiep
        copy.close()
        self.assertEqual(len(self.open(target)), 121)
        self.assertEqual(len(store), 120)               # k3 xoa, 'later' them

    def test_backup_of_an_empty_store(self):
        store = self.open()
        target = os.path.join(self.folder.name, "copy")
        store.backup(target)
        self.assertEqual(len(self.open(target)), 0)

    def test_refuses_bad_targets(self):
        store = self.open()
        self.fill(store, 5)
        full = os.path.join(self.folder.name, "full")
        os.makedirs(full)
        with open(os.path.join(full, "x"), "w") as f:
            f.write("x")
        with self.assertRaises(ValueError):
            store.backup(full)
        with self.assertRaises(ValueError):
            store.backup(os.path.join(self.path, "inside"))
        with self.assertRaises(ValueError):
            store.backup(self.path)
        self.assertEqual(os.listdir(full), ["x"])
        self.assertFalse(os.path.exists(os.path.join(self.path, "inside")))
        store.upsert("still", {"a": make("abc", 1, DIM, np.random.default_rng(1))["a"][0]})
        self.assertEqual(len(store), 6)

    def test_closed_store_cannot_back_up(self):
        store = self.open()
        store.close()
        target = os.path.join(self.folder.name, "copy")
        with self.assertRaises(StoreFailed):
            store.backup(target)
        self.assertFalse(os.path.exists(target))

    def test_unfinished_backup_is_refused_not_opened(self):
        store = self.open()
        self.fill(store, 10)
        target = os.path.join(self.folder.name, "copy")
        store.backup(target)
        os.remove(os.path.join(target, "meta.json"))      # nhu bi ngat truoc buoc cuoi
        with self.assertRaises(CorruptStore):
            DurableStore(target, CONFIG, DIM, crash_writer.K)

    def test_backup_while_others_write(self):
        store = self.open()
        pool = make("abc", POOL, DIM, np.random.default_rng(4))
        stop, errors = threading.Event(), []

        def write(offset):
            try:
                n = 0
                while not stop.is_set() and n < 300:
                    store.upsert(f"w{offset + n}", {name: matrix[offset + n]
                                                    for name, matrix in pool.items()})
                    n += 1
            except BaseException as error:        # noqa: BLE001 - de bao lai cho luong chinh
                errors.append(error)

        threads = [threading.Thread(target=write, args=(offset,)) for offset in (0, 300)]
        for thread in threads:
            thread.start()
        try:
            for i in range(3):
                store.backup(os.path.join(self.folder.name, f"copy-{i}"))
        finally:
            stop.set()
            for thread in threads:
                thread.join()
        self.assertEqual(errors, [])
        for i in range(3):
            copy = self.open(os.path.join(self.folder.name, f"copy-{i}"))
            inner = copy._store
            for key, row in inner.rows.items():
                n = int(key[1:])
                for name in inner.names:
                    self.assertTrue(np.array_equal(inner.fields[name][row], pool[name][n]))
            assert_matches_rebuild(self, inner)
            copy.close()


if __name__ == "__main__":
    unittest.main()
