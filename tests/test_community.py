"""Chia nhom (Louvain song song): tim lai nhom da cai san, modularity doi chieu voi ban Python
thuan, chat luong so voi Louvain tuan tu, kernel (CPU va card) cho nhan giong het NumPy."""
import os
import unittest
from collections import defaultdict
from unittest import mock

import numpy as np
from support import CONFIG, DIM

from syngraph import CpuCompute, EdgeStore
from syngraph import community
from syngraph.community import HUB, Level, louvain
from syngraph.compute import synbit_module

SYNBIT = os.environ.get("SYNBIT_PATH")
try:
    synbit_module("rust_core", SYNBIT)
    SYNBIT_OK = True
except Exception:
    SYNBIT_OK = False
try:
    from syngraph import GpuCompute
    GpuCompute(SYNBIT).close()
    CARD = True
except Exception:
    CARD = False


def planted(groups, size, inside, between, seed=0):
    """(n, src, dst, weight, nhom that): moi nhom day canh ben trong, vai canh yeu noi ra ngoai."""
    rng = np.random.default_rng(seed)
    truth = rng.permutation(np.repeat(np.arange(groups), size))
    pairs = set()
    for group in range(groups):
        members = np.flatnonzero(truth == group)
        for a in members:
            for b in rng.choice(members, inside, replace=False):
                if a != b:
                    pairs.add((int(a), int(b)))
    n = groups * size
    for _ in range(between):
        a, b = rng.integers(0, n, 2)
        if a != b:
            pairs.add((int(a), int(b)))
    src, dst = np.array(sorted(pairs)).T
    weight = np.where(truth[src] == truth[dst], 0.9, 0.3).astype(np.float32)
    return n, src, dst, weight, truth


def random_graph(n, m, seed):
    rng = np.random.default_rng(seed)
    src, dst = rng.integers(0, n, (2, m))
    keep = src != dst
    return n, src[keep], dst[keep], rng.uniform(0.1, 1, keep.sum()).astype(np.float32)


def reference_modularity(n, src, dst, weight, label, resolution=1.0):
    q = np.maximum(np.rint(weight.astype(np.float64) * 1024), 1)
    total, inside, degree = 2 * q.sum(), 0.0, defaultdict(float)
    for a, b, w in zip(src.tolist(), dst.tolist(), q.tolist()):
        degree[label[a]] += w
        degree[label[b]] += w
        if label[a] == label[b]:
            inside += 2 * w
    return inside / total - resolution * sum((d / total) ** 2 for d in degree.values())


def sequential_louvain(n, src, dst, weight):
    """Louvain tuan tu mot tang lap den het, roi gom; dung lam moc chat luong."""
    links = [defaultdict(float) for _ in range(n)]
    for a, b, w in zip(src.tolist(), dst.tolist(), weight.tolist()):
        links[a][b] += w
        links[b][a] += w
    mapping = list(range(n))
    total = sum(sum(row.values()) for row in links)
    while True:
        size = len(links)
        comm = list(range(size))
        degree = [sum(row.values()) for row in links]
        tot = degree[:]
        changed, moved = True, False
        while changed:
            changed = False
            for t in range(size):
                own = comm[t]
                toward = defaultdict(float)
                for u, w in links[t].items():
                    if u != t:
                        toward[comm[u]] += w
                tot[own] -= degree[t]
                best, pick = toward[own] - degree[t] * tot[own] / total, own
                for c, w in toward.items():
                    gain = w - degree[t] * tot[c] / total
                    if gain > best + 1e-9:
                        best, pick = gain, c
                tot[pick] += degree[t]
                if pick != own:
                    comm[t], changed, moved = pick, True, True
        if not moved:
            return np.array(mapping)
        names = {c: i for i, c in enumerate(sorted(set(comm)))}
        mapping = [names[comm[x]] for x in mapping]
        merged = [defaultdict(float) for _ in names]
        for t in range(size):
            for u, w in links[t].items():
                merged[names[comm[t]]][names[comm[u]]] += w
        links = merged


def connected(src, dst, label):
    parent = list(range(len(label)))

    def root(x):
        while parent[x] != x:
            parent[x] = x = parent[parent[x]]
        return x

    for a, b in zip(src.tolist(), dst.tolist()):
        if label[a] == label[b]:
            parent[root(a)] = root(b)
    return len({root(x) for x in range(len(label))}) == len(set(label.tolist()))


class Algorithm(unittest.TestCase):
    def test_recovers_planted_groups(self):
        for seed in range(3):
            n, src, dst, weight, truth = planted(20, 30, 8, 200, seed)
            label, q, levels, on_card = louvain(n, src, dst, weight)
            self.assertFalse(on_card)
            self.assertEqual(len(set(zip(label.tolist(), truth.tolist()))), 20)
            self.assertEqual(label.max(), 19)
            self.assertAlmostEqual(q, reference_modularity(n, src, dst, weight, label.tolist()), 9)

    def test_quality_close_to_sequential_louvain(self):
        for n, m, seed in ((300, 900, 1), (1000, 4000, 2), (2000, 3000, 3)):
            graph = random_graph(n, m, seed)
            label, q, _, _ = louvain(*graph)
            other = reference_modularity(*graph, sequential_louvain(*graph).tolist())
            self.assertGreater(q, 0.93 * other, (n, m, q, other))
            self.assertTrue(connected(graph[1], graph[2], label))
            np.testing.assert_array_equal(label, louvain(*graph)[0])

    def test_labels_follow_smallest_member(self):
        label = louvain(*random_graph(200, 300, 4))[0]
        first = [int(np.flatnonzero(label == c)[0]) for c in range(label.max() + 1)]
        self.assertEqual(first, sorted(first))

    def test_no_edges(self):
        empty = np.zeros(0, np.int64)
        label, q, levels, _ = louvain(3, empty, empty, np.zeros(0, np.float32))
        self.assertEqual((label.tolist(), q, levels), ([0, 1, 2], 0.0, 0))


class LevelEdges(unittest.TestCase):
    def test_merged_edges_match_reference_on_both_sort_paths(self):
        rng = np.random.default_rng(8)
        for largest in (5, 2 ** 52):        # vua 63 bit: sap gia tri; khong vua: sap chi so
            n = 50
            owner, other = rng.integers(0, n, (2, 400))
            weight = rng.integers(0, 5, 400)
            weight[0] = largest
            level = Level(n, owner, other, weight)
            want, loop = {}, [0] * n
            for u, v, w in zip(owner.tolist(), other.tolist(), weight.tolist()):
                if u == v:
                    loop[u] += w
                else:
                    want[u, v] = want.get((u, v), 0) + w
            keys = sorted(want)
            self.assertEqual(list(zip(level.owner.tolist(), level.nbr.tolist())), keys)
            self.assertEqual(level.w.tolist(), [want[k] for k in keys])
            self.assertEqual(level.loop.tolist(), loop)


class Kernel(unittest.TestCase):
    def compare(self, compute):
        store = EdgeStore(CONFIG, DIM, 4, compute=compute)
        n, src, dst, weight = random_graph(1500, 6000, 5)
        hub = np.arange(1, HUB + 100)           # mot nut qua lon cho kernel
        src = np.concatenate((src, np.zeros(len(hub), np.int64)))
        dst = np.concatenate((dst, hub))
        weight = np.concatenate((weight, np.full(len(hub), 0.5, np.float32)))
        # Ba cach tinh tren card: song song theo canh (mac dinh khi co nut nhieu canh), theo nut
        # (WIDE lon), theo canh nhung nut qua lon ve may chu (WIDE_HUB nho).
        for wide, wide_hub in ((community.WIDE, community.WIDE_HUB), (10 ** 9, community.WIDE_HUB),
                               (8, 100)):
            with mock.patch.object(community, "WIDE", wide), \
                    mock.patch.object(community, "WIDE_HUB", wide_hub):
                for graph, resolution in (((n, src, dst, weight), 1.0),
                                          (planted(8, 40, 6, 60)[:4], 2.5)):
                    want = louvain(*graph, resolution=resolution)
                    got = louvain(*graph, resolution=resolution, engine="kernel", store=store,
                                  kernel_edges=0)
                    self.assertTrue(got[3])
                    np.testing.assert_array_equal(got[0], want[0])
                    self.assertEqual(got[1:3], want[1:3])
        # Trong so qua lon cho so 32 bit cua kernel: phai tu tinh bang NumPy, cung ket qua.
        heavy = np.full(len(src), 1e9, np.float32) * (1 + weight)
        want = louvain(n, src, dst, heavy)
        got = louvain(n, src, dst, heavy, engine="kernel", store=store, kernel_edges=0)
        np.testing.assert_array_equal(got[0], want[0])
        self.assertEqual(got[1:3], want[1:3])

    @unittest.skipUnless(SYNBIT_OK, "no SynBit")
    def test_synbit_cpu_equals_numpy(self):
        compute = CpuCompute(synbit_path=SYNBIT)
        self.addCleanup(compute.close)
        self.compare(compute)

    @unittest.skipUnless(CARD, "no NVIDIA card / SynBit")
    def test_card_equals_numpy(self):
        compute = GpuCompute(SYNBIT)
        self.addCleanup(compute.close)
        self.compare(compute)


class Store(unittest.TestCase):
    def build(self):
        rng = np.random.default_rng(6)
        centres = rng.standard_normal((4, DIM)).astype(np.float32)
        store = EdgeStore(CONFIG, DIM, 16)
        for i in range(120):
            group = i % 4
            fields = {}
            for name in store.names:
                v = centres[group] + 0.25 * rng.standard_normal(DIM).astype(np.float32)
                fields[name] = v / np.linalg.norm(v)
            store.upsert(f"r{i}", fields, {"half": "a" if group < 2 else "b"})
        return store

    def test_groups_of_records(self):
        store = self.build()
        found = store.communities(limit=10, sample=None)
        self.assertEqual(found["count"], 4)
        self.assertEqual(found["sizes"], [30] * 4)
        for item in found["largest"]:
            self.assertEqual(len({int(key[1:]) % 4 for key in item["keys"]}), 1)
        self.assertEqual(found["engine"], "numpy")
        few = store.communities(limit=2, sample=3)
        self.assertEqual([len(item["keys"]) for item in few["largest"]], [3, 3])
        half = store.communities(where={"half": "a"}, sample=None)
        self.assertEqual((half["count"], sum(half["sizes"])), (2, 60))

    def test_deleted_records_are_left_out_and_bad_input_refused(self):
        store = self.build()
        for i in range(0, 120, 4):
            store.delete(f"r{i}")
        found = store.communities(sample=None)
        self.assertEqual((found["count"], sum(found["sizes"])), (3, 90))
        for options in ({"limit": 0}, {"sample": -1}, {"resolution": 0}, {"limit": True},
                        {"resolution": float("nan")}):
            with self.assertRaises(ValueError, msg=options):
                store.communities(**options)
        empty = EdgeStore(CONFIG, DIM, 4).communities()
        self.assertEqual((empty["count"], empty["largest"]), (0, []))


if __name__ == "__main__":
    unittest.main()
