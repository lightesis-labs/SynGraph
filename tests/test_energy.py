"""Lop nang luong: so nguyen co dinh nen keo == day == NumPy == vong lap Python thuan, tung bit;
card giong bo chay CPU cua SynBit; tran, doi do thi, bien thien va so lan cham."""
import os
import unittest
from unittest import mock

import numpy as np
from support import CONFIG, DIM, POOL, make

from syngraph import CpuCompute, EdgeStore
from syngraph import energy as energy_module
from syngraph.energy import CAP, ONE, Energy, edge_weights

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


def build(compute):
    store = EdgeStore(CONFIG, DIM, 5, capacity=512, compute=compute)
    pool = make("abc", POOL, DIM, np.random.default_rng(5))
    for i in range(N):
        store.upsert(f"k{i}", {n: m[i] for n, m in pool.items()})
    rng = np.random.default_rng(9)
    keys = sorted(store.rows)
    for _ in range(150):
        a, b = rng.choice(len(keys), 2, replace=False)
        store.link(keys[a], keys[b], "cites", float(rng.integers(1, 11)) / 10)
    for i in range(6, 200):
        store.link(f"k{i}", "k5", "cites", 0.5)
    return store


def python_steps(g, wq, start, decay_q, steps):
    """Vong lap Python thuan tren so nguyen Python (khong NumPy), doc lap voi kernel."""
    cur = [int(x) for x in start]
    for _ in range(steps):
        new = [(x * decay_q) >> 12 for x in cur]
        for s, d, w in zip(g.src.tolist(), g.dst.tolist(), wq.tolist()):
            new[d] += (cur[s] * w) >> 12
        cur = [min(x, CAP) for x in new]
    return cur


SEED = {"k0": 1.0, "k5": 0.5, "k77": 2.0}


class Base:
    compute_factory = None
    engines = ("numpy",)
    modes = ("pull", "push", "auto")

    def setUp(self):
        self.compute = self.compute_factory()
        self.addCleanup(self.compute.close)
        self.store = build(self.compute)

    def run_energy(self, engine, mode, steps=6, **options):
        with Energy(self.store, engine=engine, **options) as e:
            e.inject(SEED)
            e.step(steps, mode=mode)
            full = np.array(list(e._read()), np.uint32)
            return full, e.gradient(), e.touches()

    def test_weights_follow_the_formula(self):
        e = Energy(self.store, engine="numpy")
        g = self.store.graph_index()
        out_sum = {}
        for s, w in zip(g.src.tolist(), g.w.tolist()):
            out_sum[s] = out_sum.get(s, 0.0) + w
        for s, w, q in zip(g.src.tolist(), g.w.tolist(), e._wq.tolist()):
            self.assertEqual(q, min(max(int(round(w / out_sum[s] * ONE)), 0), ONE))
        self.assertTrue((edge_weights(g, 1.0, False) <= ONE).all())

    def test_all_engines_and_modes_equal_python_reference(self):
        g = self.store.graph_index()
        e = Energy(self.store, engine="numpy")
        start = np.zeros(g.n, np.uint32)
        for key, amount in SEED.items():
            start[self.store.rows[key]] = int(round(amount * ONE))
        want = python_steps(g, e._wq, start, e.decay_q, 6)
        for engine in self.engines:
            for mode in self.modes:
                got, _, _ = self.run_energy(engine, mode)
                self.assertEqual(got.tolist(), want, f"{engine} {mode}")

    def test_gradient_and_touches(self):
        with Energy(self.store, engine=self.engines[-1]) as e:
            e.inject({"k0": 1.0})
            before = e.values()
            e.step(1)
            after = e.values()
            gradient = e.gradient()
            for key in after:
                self.assertAlmostEqual(gradient[key], after[key] - before[key], places=9)
            changed = {k for k in after if after[k] != before[k]}
            self.assertEqual({k for k, v in e.touches().items() if v}, changed)
            e.step(1)
            self.assertTrue(any(v == 2 for v in e.touches().values()))

    def test_cap_saturation_and_zero_decay(self):
        with Energy(self.store, engine=self.engines[-1], decay=0.0) as e:
            e.inject({"k0": 100.0})
            self.assertEqual(e.values(["k0"])["k0"], CAP / ONE)
            e.step(1)
            self.assertEqual(e.values(["k0"])["k0"], 0.0)       # khong tu giu, khong ai lan ve k0
            self.assertLessEqual(max(e.values().values()), CAP / ONE)

    def test_top_and_fade(self):
        with Energy(self.store, engine=self.engines[-1]) as e:
            e.inject({"k0": 1.0, "k1": 2.0})
            self.assertEqual([k for k, _ in e.top(2)], ["k1", "k0"])
            half = e.values(["k1"], idle=10, half_life=10)["k1"]
            self.assertAlmostEqual(half, 1.0, places=6)

    def test_guards(self):
        with Energy(self.store, engine=self.engines[-1]) as e:
            with self.assertRaises(KeyError):
                e.inject({"nope": 1.0})
            with self.assertRaises(ValueError):
                e.inject({"k0": -1.0})
            with self.assertRaises(ValueError):
                e.step(0)
            with self.assertRaises(ValueError):
                e.step(1, mode="x")
            self.store.upsert("new", {n: m[0] for n, m in make("abc", POOL, DIM,
                                                              np.random.default_rng(5)).items()})
            with self.assertRaises(RuntimeError):
                e.step(1)
        with mock.patch.object(energy_module, "MAX_IN_DEGREE", 3):
            with self.assertRaises(ValueError):
                Energy(self.store, engine=self.engines[-1])
        with self.assertRaises(ValueError):
            Energy(self.store, decay=1.5)


class NumpyTest(Base, unittest.TestCase):
    compute_factory = staticmethod(lambda: CpuCompute(synbit_path=SYNBIT))


@unittest.skipUnless(SYNBIT_OK, "can SYNBIT_PATH")
class KernelCpuTest(Base, unittest.TestCase):
    compute_factory = staticmethod(lambda: CpuCompute(synbit_path=SYNBIT))
    engines = ("numpy", "kernel")

    def test_gradient_and_touches_agree_across_engines(self):
        a = self.run_energy("numpy", "pull")
        for mode in ("pull", "push"):
            b = self.run_energy("kernel", mode)
            self.assertEqual(a[1], b[1])
            self.assertEqual(a[2], b[2])


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class KernelCardTest(Base, unittest.TestCase):
    compute_factory = staticmethod(lambda: GpuCompute(SYNBIT))
    engines = ("numpy", "kernel")

    def test_card_equals_synbit_cpu_for_gradient_and_touches(self):
        cpu = CpuCompute(synbit_path=SYNBIT)
        self.addCleanup(cpu.close)
        other = build(cpu)
        other.table.ids[:] = self.store.table.ids
        other.table.sims[:] = self.store.table.sims
        other.table.touch(slice(None))
        mine = self.run_energy("kernel", "auto")
        self.store = other
        theirs = self.run_energy("kernel", "auto")
        self.assertEqual(mine[0].tolist(), theirs[0].tolist())
        self.assertEqual(mine[1:], theirs[1:])

    def test_auto_is_push(self):
        with Energy(self.store, engine="kernel") as e:
            e.inject({"k0": 1.0})
            e.step(1)
            self.assertEqual(e.last_mode, "push")
            self.assertEqual(e.active(), int((e._read() != 0).sum()))
            for _ in range(8):
                e.step(1)
            self.assertEqual(e.last_mode, "push")


if __name__ == "__main__":
    unittest.main()
