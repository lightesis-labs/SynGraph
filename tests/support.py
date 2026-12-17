"""Do dung chung cho cac bai kiem."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))

from syngraph import ChainConfig  # noqa: E402
from syngraph.edges import EdgeTable, set_list  # noqa: E402
from synthetic import make  # noqa: E402, F401

CONFIG = ChainConfig(relations=(("c", "a"), ("c", "b"), ("a", "c"), ("b", "c")),
                     threshold=0.7, hop_decay=0.8, max_hops=3, beam=3,
                     per_node_limit=4, max_results=5)
DIM, POOL = 32, 600


def assert_matches_rebuild(test, store):
    """Bang cua kho phai giong bang dung lai tu dau tren cac ban ghi con song (CPU)."""
    config = store.config
    used = store._used()
    want = EdgeTable.empty(len(config.relations), len(used), store.k)
    for r, (query, target) in enumerate(config.relations):    # quet thang bang NumPy
        for node in np.flatnonzero(used):
            scores = store.fields[target][:len(used)] @ store.fields[query][node]
            set_list(want, r, node, scores, used, config.threshold)
    got = store.table
    cut = got.cut[:, :len(used)]
    test.assertFalse((want.cut & ~cut).any(), "thieu co 'cut' se lam sai ket qua")
    test.assertTrue((got.ids[:, :len(used)][cut] >= 0).all(), "danh sach co 'cut' phai day")
    # Hai ban ghi bang diem o mep top K: giu ban nao cung dung (lam tron quyet dinh). Nen kiem:
    # cung bo diem theo thu tu, moi id dung dung diem that cua no, khong trung, chi ban con song.
    ids, sims = got.ids[:, :len(used)], got.sims[:, :len(used)]
    np.testing.assert_allclose(sims, want.sims, atol=1e-5)
    np.testing.assert_array_equal(ids >= 0, want.ids >= 0)
    for r, (query, target) in enumerate(config.relations):
        for node in range(len(used)):
            listed = ids[r, node][ids[r, node] >= 0]
            test.assertEqual(len(set(listed.tolist())), len(listed))
            test.assertTrue(used[listed].all() and node not in listed)
            np.testing.assert_allclose(
                sims[r, node, :len(listed)],
                store.fields[target][listed] @ store.fields[query][node], atol=1e-5)
