"""Them/sua gan dung (Ivf.update_probes): mac dinh van chinh xac; quet het cum thi dung; chay lai
nhat ky cho ra dung bang canh cua luc truoc khi dong."""
import shutil
import tempfile
import unittest

import numpy as np
from support import CONFIG, DIM, make

from syngraph import DurableStore, EdgeStore, Ivf

N = 800
FIELDS = "abc"


def records(pool, start, stop):
    return [(f"k{i}", {name: pool[name][i] for name in FIELDS}) for i in range(start, stop)]


class IncrementalTest(unittest.TestCase):
    def setUp(self):
        self.pool = make(FIELDS, N + 80, DIM, np.random.default_rng(5))
        self.directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.directory, True)

    def store(self, update_probes):
        store = EdgeStore(CONFIG, DIM, 4)
        store.bulk_load(records(self.pool, 0, N), approximate=Ivf())
        for name in FIELDS:
            store.build_index(name, Ivf(probes=4, lists=20, update_probes=update_probes))
        return store

    def edits(self, store):
        for i in range(N, N + 40):
            store.upsert(f"k{i}", {name: self.pool[name][i] for name in FIELDS})
        for i in range(0, 40, 4):                        # sua ban ghi cu
            store.upsert(f"k{i}", {name: self.pool[name][N + 40 + i] for name in FIELDS})
        store.delete("k7")

    def test_without_the_setting_updates_stay_exact(self):
        exact, plain = self.store(None), EdgeStore(CONFIG, DIM, 4)
        plain.bulk_load(records(self.pool, 0, N), approximate=Ivf())
        self.edits(exact)
        self.edits(plain)
        np.testing.assert_array_equal(exact.table.ids, plain.table.ids)
        np.testing.assert_array_equal(exact.table.sims, plain.table.sims)

    def test_probing_every_list_gives_the_exact_lists(self):
        near, exact = self.store(10_000), self.store(None)
        self.edits(near)
        self.edits(exact)
        n = len(near.keys)
        np.testing.assert_array_equal(near.table.ids[:, :n] >= 0, exact.table.ids[:, :n] >= 0)
        np.testing.assert_allclose(near.table.sims[:, :n], exact.table.sims[:, :n], atol=1e-5)

    def test_few_lists_keep_most_edges_and_never_invent_wrong_scores(self):
        near, exact = self.store(3), self.store(None)
        self.edits(near)
        self.edits(exact)
        n = len(near.keys)
        found = total = 0
        for r, (query, target) in enumerate(CONFIG.relations):
            for node in np.flatnonzero(near._used()):
                want = exact.table.ids[r, node][exact.table.ids[r, node] >= 0]
                got = near.table.ids[r, node][near.table.ids[r, node] >= 0]
                found += len(np.intersect1d(want, got))
                total += len(want)
                np.testing.assert_allclose(
                    near.table.sims[r, node, :len(got)],
                    near.fields[target][got] @ near.fields[query][node], atol=1e-5)
        self.assertGreater(found / total, 0.8)
        self.assertEqual(len(near.keys), n)

    def test_a_field_without_an_approximate_index_falls_back_to_the_full_scan(self):
        mixed, exact = self.store(3), self.store(None)
        mixed.build_index("a", Ivf(probes=4, lists=20))       # khong dat update_probes
        self.edits(mixed)
        self.edits(exact)
        np.testing.assert_array_equal(mixed.table.ids, exact.table.ids)

    def test_replaying_the_journal_rebuilds_the_same_table(self):
        store = DurableStore(self.directory, CONFIG, DIM, 4)
        store.upsert_many(records(self.pool, 0, N))
        for name in FIELDS:
            store.build_index(name, Ivf(probes=4, lists=20, update_probes=3))
        for i in range(N, N + 30):
            store.upsert(f"k{i}", {name: self.pool[name][i] for name in FIELDS})
        store.upsert("k3", {name: self.pool[name][N + 50] for name in FIELDS})
        store.delete("k9")
        n = len(store._usable().keys)
        ids, sims = store._usable().table.ids[:, :n].copy(), store._usable().table.sims[:, :n].copy()
        store.close()
        again = DurableStore(self.directory, CONFIG, DIM, 4)
        self.addCleanup(again.close)
        self.assertEqual(again.index_info()["a"]["probes"], 4)
        np.testing.assert_array_equal(again._usable().table.ids[:, :n], ids)
        np.testing.assert_array_equal(again._usable().table.sims[:, :n], sims)

    def test_bad_setting(self):
        for bad in (0, -1, True, 1.5):
            with self.assertRaises((ValueError, TypeError)):
                Ivf(update_probes=bad)


if __name__ == "__main__":
    unittest.main()
