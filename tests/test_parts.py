"""Nhieu vector moi ban ghi: cham diem doi chieu voi vong lap thang, tren CPU, ban nen va card;
song qua sua/xoa, mo lai, don rac, ban sao, tep hong."""
import glob
import os
import tempfile
import unittest

import numpy as np
from support import CONFIG, DIM

from syngraph import CompressedCompute, CorruptStore, CpuCompute, DurableStore, EdgeStore

SYNBIT = os.environ.get("SYNBIT_PATH")
try:
    from syngraph import GpuCompute
    GpuCompute(SYNBIT).close()
    CARD = True
except Exception:
    CARD = False

PART = 16


def unit(rng, n, dim):
    v = rng.standard_normal((n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def fill(store, n=50, seed=3, parts=(1, 20)):
    rng = np.random.default_rng(seed)
    held = {}
    for i in range(n):
        store.upsert(f"r{i}", {"c": unit(rng, 1, DIM)[0]}, {"team": "x" if i % 2 else "y"})
        held[f"r{i}"] = unit(rng, int(rng.integers(*parts)), PART)
        store.set_parts(f"r{i}", held[f"r{i}"])
    return held, rng


def reference(held, queries, limit, keys=None):
    scores = {key: float(sum((found @ q).max() for q in queries))
              for key, found in held.items() if keys is None or key in keys}
    return sorted(scores.items(), key=lambda item: -item[1])[:limit]


class Checks(unittest.TestCase):
    def check(self, got, want):
        self.assertEqual([k for k, _ in got], [k for k, _ in want])
        np.testing.assert_allclose([s for _, s in got], [s for _, s in want], rtol=1e-5)

    def exercise(self, store, seed):
        held, rng = fill(store, seed=seed)
        for nq in (1, 3, 11):
            queries = unit(rng, nq, PART)
            self.check(store.search_parts(queries, 7), reference(held, queries, 7))
            odd = {k for k in held if int(k[1:]) % 2}
            self.check(store.search_parts(queries, 7, where={"team": "x"}),
                       reference(held, queries, 7, odd))
            few = ["r1", "r2", "r3"]        # tap nho: di duong gom rieng
            self.check(store.search_parts(queries, 7, allowed_keys=few),
                       reference(held, queries, 7, set(few)))
        for i in range(0, 50, 3):           # thay, xoa, sua ban ghi
            held[f"r{i}"] = unit(rng, int(rng.integers(1, 30)), PART)
            store.set_parts(f"r{i}", held[f"r{i}"])
        store.delete("r5")
        del held["r5"]
        store.set_parts("r6", None)
        del held["r6"]
        store.upsert("r7", {"c": unit(rng, 1, DIM)[0]})
        queries = unit(rng, 4, PART)
        self.check(store.search_parts(queries, 50), reference(held, queries, 50))
        np.testing.assert_array_equal(store.get_parts("r7"), held["r7"])
        return held, queries


class InMemory(Checks):
    def test_cpu(self):
        store = EdgeStore(CONFIG, DIM, 8)
        held, queries = self.exercise(store, 4)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "s.npz")
            store.save(path)
            again = EdgeStore.load(path, CONFIG)
        self.check(again.search_parts(queries, 10), reference(held, queries, 10))

    def test_compressed_store(self):
        self.exercise(EdgeStore(CONFIG, DIM, 8, compute=CompressedCompute()), 5)

    def test_rubbish_is_reclaimed_in_memory(self):
        store = EdgeStore(CONFIG, DIM, 8)
        rng = np.random.default_rng(0)
        store.upsert("a", {"c": unit(rng, 1, DIM)[0]})
        store.upsert("b", {"c": unit(rng, 1, DIM)[0]})
        kept = unit(rng, 5, PART)
        store.set_parts("b", kept)
        for _ in range(100):
            store.set_parts("a", unit(rng, 100, PART))
        self.assertLess(store.parts.used, 4000)
        np.testing.assert_array_equal(store.get_parts("b"), kept)

    def test_bad_inputs_are_refused_before_any_change(self):
        store = EdgeStore(CONFIG, DIM, 8)
        held, rng = fill(store, 4)
        good = unit(rng, 2, PART)
        for bad in (unit(rng, 2, PART + 1), 2 * good, np.full((1, PART), np.nan), good[0]):
            with self.assertRaises(ValueError):
                store.set_parts_many([("r0", good), ("r1", bad)])
            np.testing.assert_array_equal(store.get_parts("r0"), held["r0"])
        with self.assertRaises(KeyError):
            store.set_parts("missing", good)
        with self.assertRaises(ValueError):
            store.search_parts([], 3)
        with self.assertRaises(ValueError):
            store.search_parts(unit(rng, 1, PART + 1), 3)

    def test_empty_store_and_a_new_width_after_everything_left(self):
        store = EdgeStore(CONFIG, DIM, 8)
        rng = np.random.default_rng(0)
        store.upsert("a", {"c": unit(rng, 1, DIM)[0]})
        self.assertEqual(store.search_parts(unit(rng, 1, PART), 3), [])
        store.set_parts("a", unit(rng, 3, PART))
        store.set_parts("a", [])
        store.set_parts("a", unit(rng, 3, 8))
        self.assertEqual(len(store.search_parts(unit(rng, 1, 8), 3)), 1)


@unittest.skipUnless(CARD, "no NVIDIA card / SynBit")
class OnCard(Checks):
    def test_card_scores_equal_cpu_bits(self):
        compute = GpuCompute(SYNBIT)
        self.addCleanup(compute.close)
        card, host = EdgeStore(CONFIG, DIM, 8, compute=compute), EdgeStore(CONFIG, DIM, 8)
        held, queries = self.exercise(card, 6)
        self.exercise(host, 6)
        rng = np.random.default_rng(9)
        for nq in (1, 2, 9, 40):
            q = unit(rng, nq, PART)
            got, want = card.search_parts(q, 20), host.search_parts(q, 20)
            self.assertEqual([k for k, _ in got], [k for k, _ in want])
            np.testing.assert_allclose([s for _, s in got], [s for _, s in want], rtol=1e-5)
        self.check(card.search_parts(queries, 10), reference(held, queries, 10))

    def test_card_that_cannot_hold_the_vectors(self):
        compute = GpuCompute(SYNBIT, vector_bytes=1000, stream_bytes=4096)
        self.addCleanup(compute.close)
        store = EdgeStore(CONFIG, DIM, 8, compute=compute)
        self.exercise(store, 7)
        self.assertGreater(compute.streamed, 0)


class Durable(Checks):
    def test_replay_compaction_and_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            data, copy = os.path.join(folder, "data"), os.path.join(folder, "copy")
            with DurableStore(data, CONFIG, DIM, 8, checkpoint_operations=10**6) as store:
                held, rng = fill(store, 20)
                store.checkpoint()
                for _ in range(8):          # nhieu rac: lan chup sau phai don
                    for i in range(20):
                        held[f"r{i}"] = unit(rng, 20, PART)
                        store.set_parts(f"r{i}", held[f"r{i}"])
                store.upsert("r1", {"c": unit(rng, 1, DIM)[0]})
                store.delete("r2")
                del held["r2"]
                queries = unit(rng, 3, PART)
                store._release()            # sap: chua chup
            with DurableStore(data, CONFIG, DIM, 8) as store:
                self.check(store.search_parts(queries, 20), reference(held, queries, 20))
                store.checkpoint()
                self.assertEqual(store._store.parts.used, store._store.parts.live)
                files = glob.glob(os.path.join(data, "vectors", "parts_*.f32"))
                self.assertEqual(files, [store._store.parts.path()])
                self.check(store.search_parts(queries, 20), reference(held, queries, 20))
                store.backup(copy)
            for directory in (data, copy):
                with DurableStore(directory, CONFIG, DIM, 8) as store:
                    self.check(store.search_parts(queries, 20), reference(held, queries, 20))

    def test_crash_after_compaction_before_new_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            data = os.path.join(folder, "data")
            with DurableStore(data, CONFIG, DIM, 8, checkpoint_operations=10**6) as store:
                held, rng = fill(store, 8, parts=(200, 201))
                store.checkpoint()
                for i in range(8):
                    held[f"r{i}"] = unit(rng, 200, PART)
                    store.set_parts(f"r{i}", held[f"r{i}"])
                store._store.parts.flush()      # don sang tep moi, nhung khong kip ghi ban chup
                store._release()
            queries = unit(rng, 3, PART)
            with DurableStore(data, CONFIG, DIM, 8) as store:
                self.check(store.search_parts(queries, 8), reference(held, queries, 8))

    def test_damaged_parts_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            data = os.path.join(folder, "data")
            with DurableStore(data, CONFIG, DIM, 8) as store:
                fill(store, 5)
                path = store._store.parts.path()
            with open(path, "r+b") as f:
                f.seek(9)
                byte = f.read(1)
                f.seek(9)
                f.write(bytes([byte[0] ^ 1]))
            with self.assertRaises(CorruptStore):
                DurableStore(data, CONFIG, DIM, 8)

    def test_replica_applies_the_same_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = os.path.join(folder, "a"), os.path.join(folder, "b")
            with DurableStore(first, CONFIG, DIM, 8, keep_changes_bytes=1 << 20) as store:
                held, rng = fill(store, 5)
                store.backup(second)
                position = store.position()
                held["r1"] = unit(rng, 7, PART)
                store.set_parts("r1", held["r1"])
                store.set_text("r2", "hello")
                status, changes = store.changes(*position)
                self.assertEqual(status, "ok")
                queries = unit(rng, 2, PART)
                with DurableStore(second, CONFIG, DIM, 8) as standby:
                    standby.apply_changes(changes)
                    self.assertEqual(standby.position(), store.position())
                    self.check(standby.search_parts(queries, 5), reference(held, queries, 5))
                    self.assertEqual(standby.get("r2")["text"], "hello")


if __name__ == "__main__":
    unittest.main()
