"""PageRank, duong ngan nhat, thanh phan lien thong: doi chieu voi ban tinh Python thuan doc lap
(doc bang canh va lien ket tung nut), tren CPU (NumPy), bo chay CPU cua Synbit va card.
Chi muc do thi phai dung lai khi khong doi va phai tinh lai khi them, sua, xoa."""
import os
import unittest
from collections import deque
from unittest import mock

import numpy as np
from support import CONFIG, DIM, POOL, make

from syngraph import CpuCompute, EdgeStore, graph
from syngraph import store as store_module

SYNBIT = os.environ.get("SYNBIT_PATH")
try:
    from syngraph import GpuCompute
    GpuCompute(SYNBIT).close()
    CARD = True
except Exception:
    CARD = False
try:
    CpuCompute(synbit_path=SYNBIT)
    from syngraph.algorithm import synbit_module
    synbit_module("rust_core", SYNBIT)
    SYNBIT_OK = True
except Exception:
    SYNBIT_OK = False

N = 300


def reference_edges(store, links=True, relations=True):
    """{dong: {dong kia: trong so}} doc truc tiep tu bang va lien ket (khong qua graph.py)."""
    alive = store._used()
    edges = {row: {} for row in np.flatnonzero(alive).tolist()}
    if relations:
        for r in range(len(store.config.relations)):
            for row in edges:
                for other, sim in zip(store.table.ids[r, row], store.table.sims[r, row]):
                    if other >= 0 and alive[other]:
                        edges[row][int(other)] = edges[row].get(int(other), 0) + float(sim)
    if links:
        for source, target, _, weight in store._links.all():
            a, b = store.rows[source], store.rows[target]
            if alive[a] and alive[b]:
                edges[a][b] = edges[a].get(b, 0) + float(weight)
    return edges


def reference_rank(edges, damping=0.85, iterations=200):
    nodes = sorted(edges)
    rank = {n: 1 / len(nodes) for n in nodes}
    for _ in range(iterations):
        lost = sum(rank[n] for n in nodes if not edges[n])
        new = {n: (1 - damping + damping * lost) / len(nodes) for n in nodes}
        for n in nodes:
            total = sum(edges[n].values())
            for m, w in edges[n].items():
                new[m] += damping * rank[n] * w / total
        rank = new
    return rank


def reference_distance(edges, source, target):
    seen = {source: 0}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for m in edges[node]:
            if m not in seen:
                seen[m] = seen[node] + 1
                queue.append(m)
    return seen.get(target)


def reference_components(edges):
    parent = {n: n for n in edges}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for n, others in edges.items():
        for m in others:
            parent[max(find(n), find(m))] = min(find(n), find(m))
    groups = {}
    for n in edges:
        groups.setdefault(find(n), []).append(n)
    return sorted((len(g) for g in groups.values()), reverse=True)


class Base:
    compute_factory = None
    engines = ("numpy",)

    def setUp(self):
        self.compute = self.compute_factory()
        self.addCleanup(self.compute.close)
        self.pool = make("abc", POOL, DIM, np.random.default_rng(5))
        self.rng = np.random.default_rng(9)
        self.store = EdgeStore(CONFIG, DIM, 5, capacity=512, compute=self.compute)
        for i in range(N):
            self.store.upsert(f"k{i}", {n: m[i] for n, m in self.pool.items()})
        keys = sorted(self.store.rows)
        for _ in range(150):
            a, b = self.rng.choice(len(keys), 2, replace=False)
            self.store.link(keys[a], keys[b], "cites", float(self.rng.integers(1, 11)) / 10)

    def test_pagerank_matches_reference(self):
        want = reference_rank(reference_edges(self.store))
        for engine in self.engines:
            got = self.store.pagerank(limit=N, engine=engine, iterations=200, tolerance=1e-10)
            self.assertEqual(len(got["ranks"]), N)
            self.assertAlmostEqual(sum(s for _, s in got["ranks"]), 1.0, places=4)
            for key, score in got["ranks"]:
                self.assertAlmostEqual(score, want[self.store.rows[key]], delta=2e-5,
                                       msg=f"{engine} {key}")
            scores = [s for _, s in got["ranks"]]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_pagerank_personalized_prefers_seed_neighbourhood(self):
        for engine in self.engines:
            plain = dict(self.store.pagerank(limit=N, engine=engine)["ranks"])
            own = dict(self.store.pagerank(limit=N, engine=engine, personalize=["k0"])["ranks"])
            self.assertGreater(own["k0"], plain["k0"])
            self.assertAlmostEqual(sum(own.values()), 1.0, places=4)

    def test_shortest_path_matches_bfs(self):
        edges = reference_edges(self.store)
        for engine in self.engines:
            found = 0
            for _ in range(25):
                a, b = (int(x) for x in self.rng.choice(N, 2, replace=False))
                want = reference_distance(edges, self.store.rows[f"k{a}"], self.store.rows[f"k{b}"])
                got = self.store.shortest_path(f"k{a}", f"k{b}", engine=engine)
                if want is None:
                    self.assertIsNone(got)
                    continue
                found += 1
                self.assertEqual(got["hops"], want)
                self.assertEqual(got["path"][0], f"k{a}")
                self.assertEqual(got["path"][-1], f"k{b}")
                rows = [self.store.rows[k] for k in got["path"]]
                for here, there in zip(rows, rows[1:]):
                    self.assertIn(there, edges[here])      # moi buoc la mot canh that
            self.assertGreater(found, 5)

    def test_hand_off_from_numpy_to_kernel_keeps_distances(self):
        """NumPy chay vai buoc dau roi noi tiep bang kernel (budget nho nho nhieu cho dung): khoang
        cach tung nut giong het chay mot mach, ke ca khi khong toi duoc va khi bi chan do sau."""
        if "kernel" not in self.engines:
            self.skipTest("can kernel")
        g = self.store.graph_index()
        handed = 0
        for budget in (0, 3, 12, 10**9):
            for _ in range(15):
                a, b = (int(x) for x in self.rng.choice(N, 2, replace=False))
                for depth in (2, N):
                    whole = graph.bfs_levels(g, a, b, depth)[0]
                    dist, level, done = graph.bfs_levels(g, a, b, depth, budget)
                    if not done:
                        handed += 1
                        dist = graph.bfs_kernel(self.store, g, a, b, depth, dist, level)
                    self.assertEqual(dist[b], whole[b])
                    if dist[b] >= 0:
                        self.assertEqual(graph.walk_back(g, dist, b), graph.walk_back(g, whole, b))
        self.assertGreater(handed, 10)

    def test_default_shortest_path_equals_numpy(self):
        """Khong chon engine: tren card NumPy roi noi tiep kernel; ket qua phai bang ban chuan."""
        for share in (store_module.HAND_OFF_SHARE, N, 10**6):
            with mock.patch.object(store_module, "HAND_OFF_SHARE", share):
                for _ in range(20):
                    a, b = (int(x) for x in self.rng.choice(N, 2, replace=False))
                    got = self.store.shortest_path(f"k{a}", f"k{b}")
                    want = self.store.shortest_path(f"k{a}", f"k{b}", engine="numpy")
                    self.assertEqual(got and {k: v for k, v in got.items() if k != "engine"},
                                     want and {k: v for k, v in want.items() if k != "engine"})

    def test_components_match_union_find(self):
        want = reference_components(reference_edges(self.store))
        for engine in self.engines:
            got = self.store.components(limit=1000, engine=engine)
            self.assertEqual(got["sizes"], want)
            self.assertEqual(got["count"], len(want))

    def test_scope_hides_other_records(self):
        """Pham vi: khong nut hay canh ngoai pham vi nao vao ket qua."""
        keys = [f"k{i}" for i in range(0, N, 2)]
        for engine in self.engines:
            got = self.store.pagerank(limit=N, engine=engine, allowed_keys=keys)
            self.assertEqual({k for k, _ in got["ranks"]}, set(keys))
            self.assertAlmostEqual(sum(s for _, s in got["ranks"]), 1.0, places=4)
            for a in keys[:10]:
                path = self.store.shortest_path(a, keys[-1], engine=engine, allowed_keys=keys)
                if path:
                    self.assertTrue(set(path["path"]) <= set(keys))

    def test_selection_of_edge_kinds(self):
        only_links = self.store.components(limit=1000, links=["cites"], relations=[])
        edges = reference_edges(self.store, relations=False)
        self.assertEqual(only_links["sizes"], reference_components(edges))
        self.assertIsNone(self.store.shortest_path("k0", "k1", links=[], relations=[]))

    def test_index_reused_and_refreshed_after_changes(self):
        first = self.store.graph_index()
        self.assertIs(first, self.store.graph_index())
        self.store.upsert("new", {n: m[N + 1] for n, m in self.pool.items()})
        second = self.store.graph_index()
        self.assertIsNot(first, second)
        self.store.link("new", "k1", "cites", 0.5)
        third = self.store.graph_index()
        self.assertIsNot(second, third)
        self.store.delete("k1")
        edges = reference_edges(self.store)
        self.assertEqual(self.store.components(limit=1000)["sizes"], reference_components(edges))
        self.assertNotIn("k1", {k for k, _ in self.store.pagerank(limit=N + 5)["ranks"]})
        want = reference_rank(edges)
        got = self.store.pagerank(limit=N + 5, iterations=200, tolerance=1e-10)
        for key, score in got["ranks"]:
            self.assertAlmostEqual(score, want[self.store.rows[key]], delta=2e-5)

    def test_bad_arguments(self):
        with self.assertRaises(KeyError):
            self.store.shortest_path("nope", "k1")
        with self.assertRaises(ValueError):
            self.store.pagerank(damping=1.0)
        with self.assertRaises(ValueError):
            self.store.pagerank(limit=0)
        with self.assertRaises(ValueError):
            self.store.components(engine="gpu-magic")
        self.assertEqual(self.store.shortest_path("k0", "k0")["hops"], 0)

    def test_empty_store(self):
        empty = EdgeStore(CONFIG, DIM, 5, compute=self.compute)
        self.assertEqual(empty.pagerank()["ranks"], [])
        self.assertEqual(empty.components()["count"], 0)


class NumpyTest(Base, unittest.TestCase):
    compute_factory = staticmethod(lambda: CpuCompute(synbit_path=SYNBIT))


@unittest.skipUnless(SYNBIT_OK, "can SYNBIT_PATH")
class KernelCpuTest(Base, unittest.TestCase):
    """Kernel SynBit chay bang bo chay CPU cua SynBit: so nguyen giong het, PageRank trong sai so."""
    compute_factory = staticmethod(lambda: CpuCompute(synbit_path=SYNBIT))
    engines = ("numpy", "kernel")


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class KernelCardTest(Base, unittest.TestCase):
    compute_factory = staticmethod(lambda: GpuCompute(SYNBIT))
    engines = ("numpy", "kernel")

    def test_card_equals_synbit_cpu_bit_for_bit(self):
        """Cung kernel, cung do thi: card va bo chay CPU cua Synbit cho cung bit."""
        cpu = CpuCompute(synbit_path=SYNBIT)
        self.addCleanup(cpu.close)
        other = EdgeStore(CONFIG, DIM, 5, capacity=512, compute=cpu)
        for key in sorted(self.store.rows, key=lambda k: self.store.rows[k]):
            row = self.store.rows[key]
            other.upsert(key, {n: m[row] for n, m in self.store.fields.items()})
        for source, target, kind, weight in self.store._links.all():
            other.link(source, target, kind, weight)
        # Bang canh tinh tren card va tren CPU co the lech ~1e-7: dung cung mot bang de chi so phan kernel.
        other.table.ids[:] = self.store.table.ids
        other.table.sims[:] = self.store.table.sims
        other.table.touch(slice(None))
        a = self.store.pagerank(limit=N, engine="kernel", iterations=30, tolerance=0)
        b = other.pagerank(limit=N, engine="kernel", iterations=30, tolerance=0)
        self.assertEqual(a["ranks"], b["ranks"])
        self.assertEqual(self.store.components(limit=50, engine="kernel"),
                         other.components(limit=50, engine="kernel"))


if __name__ == "__main__":
    unittest.main()
