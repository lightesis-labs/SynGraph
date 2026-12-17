"""Nhom ghi le tren card dung chung mot lan quet kho (EdgeStore._upsert_many) nhung phai cho bang
canh (id, diem) giong het ghi tung ban ghi, giong het nhat ky, va mo lai tu nhat ky van dung.
Co 'cut' chi la co goi y: ban theo lo co the it co thua hon, nen khong so tung bit o do."""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from syngraph import ChainConfig, DurableStore, durable

try:
    from syngraph import GpuCompute
    GpuCompute(os.environ.get("SYNBIT_PATH")).close()
    CARD = True
except Exception:       # khong co card NVIDIA hoac khong co SynBit: bo qua ca tep
    CARD = False

DIM, K = 24, 6
RELATIONS = (("a", "a"), ("a", "b"), ("b", "a"))


def config_for(threshold):
    return ChainConfig(relations=RELATIONS, threshold=threshold, hop_decay=0.8, max_hops=3, beam=3,
                       per_node_limit=4, max_results=5)


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class GroupOnCardTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.compute = GpuCompute(os.environ.get("SYNBIT_PATH"))
        self.addCleanup(self.compute.close)

    def pool(self, seed, count=300):
        rng = np.random.default_rng(seed)
        fields = {}
        for name in "ab":
            centres = rng.standard_normal((5, DIM))
            matrix = centres[rng.integers(0, 5, count)] + 0.5 * rng.standard_normal((count, DIM))
            matrix[rng.integers(0, count, count // 4)] = matrix[rng.integers(0, count, count // 4)]
            matrix = matrix.astype(np.float32)       # co ban trung nhau: bang diem
            fields[name] = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        return fields

    def open(self, name, threshold):
        store = DurableStore(os.path.join(self.folder.name, name), config_for(threshold), DIM, K,
                             compute=self.compute)
        self.addCleanup(store.close)
        return store

    def table(self, store):
        inner = store._store
        used = len(inner.keys)
        return (list(inner.keys), inner.table.ids[:, :used].tobytes(),
                inner.table.sims[:, :used].tobytes(), inner.alive[:used].tobytes())

    def test_group_on_card_equals_single_writes_for_every_chunk_size(self):
        for seed, threshold in ((1, 0.2), (4, 0.9), (7, 0.6)):
            pool = self.pool(seed)

            def vectors(i):
                return {name: matrix[i] for name, matrix in pool.items()}

            base = [(f"k{i}", vectors(i), None) for i in range(120)]
            # Them moi lan sua khoa cu (cap dong moi), chia nhom le va chan.
            groups = [[(f"n{i}", vectors(130 + i), None) for i in range(23)],
                      [(f"k{i * 4}", vectors(160 + i), None) for i in range(20)]
                      + [(f"m{i}", vectors(190 + i), {"team": "a"}) for i in range(9)],
                      [(f"n{i}", vectors(220 + i), None) for i in range(0, 20, 3)]]
            one = self.open(f"one{seed}", threshold)
            for record in base:
                one.upsert(*record)
            for group in groups:
                for record in group:
                    one.upsert(*record)
            want = self.table(one)
            for chunk in (2, 5, 16):
                many = self.open(f"many{seed}_{chunk}", threshold)
                many._chain = one._chain        # hai kho moi co ma chuoi ngau nhien khac nhau
                many.upsert_many(base)
                with mock.patch.object(durable, "APPLY_CHUNK", chunk):
                    for group in groups:
                        self.assertEqual(many.upsert_group(group), [None] * len(group))
                self.assertEqual(self.table(many), want, (seed, threshold, chunk))
                with open(os.path.join(many.directory, "journal.log"), "rb") as f:
                    live = f.read()
                many._release()          # tien trinh chet: nhat ky phai chay lai dung
                again = DurableStore(many.directory, config_for(threshold), DIM, K,
                                     compute=self.compute)
                self.addCleanup(again.close)
                self.assertEqual(self.table(again), want, (seed, threshold, chunk, "replay"))
                self.assertTrue(live)

    def test_group_shares_scans_on_the_card_only(self):
        pool = self.pool(2, 80)
        group = [(f"g{i}", {name: matrix[i] for name, matrix in pool.items()}, None)
                 for i in range(10)]
        store = self.open("s", 0.5)
        with mock.patch.object(store._store, "_upsert_many",
                               wraps=store._store._upsert_many) as many:
            store.upsert_group(group)
        self.assertEqual([len(call.args[0]) for call in many.call_args_list], [10])
        with mock.patch.object(type(store._store.compute), "batch_bit_exact", False):
            other = self.open("t", 0.5)
            with mock.patch.object(other._store, "_upsert_many") as many:
                other.upsert_group(group)
            self.assertEqual(many.call_count, 0)


if __name__ == "__main__":
    unittest.main()
