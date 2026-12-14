"""Thuat toan rieng: cung mot kernel tren CPU va tren card phai ra cung ket qua tung bit."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from support import CONFIG, DIM, make

from syngraph import (
    Algorithm,
    AlgorithmFault,
    CompressedCompute,
    CpuCompute,
    Dim,
    DurableStore,
    EdgeStore,
    Field,
    GpuCompute,
    Live,
    Rows,
    Stride,
)
from syngraph.algorithm import synbit_module

DOTS = """def dots(t: index, v: f32s, q: f32s, dim: i32, stride: i32) -> f32:
    s = 0.0
    i = 0
    while i < dim:
        s += v[i * stride + t] * q[i]
        i += 1
    return s
"""
# Moi dong song: kich hoat = kich hoat * he so suy giam + 1 (trang thai nong giua cac lan goi).
DECAY = """def decay(t: index, act: f32s, live: i32s, factor: f32):
    if live[t] == 1:
        act[t] = act[t] * factor + 1.0
"""
DOUBLE = """def double(t: index, x: f32s):
    x[t] = x[t] * 2.0
"""
OUT_OF_RANGE = """def bad(t: index, x: f32s):
    x[t + 1000000] = 1.0
"""
MARK = """def mark(t: index, live: i32s, out: i32s, rows: i32):
    if t < rows:
        out[t] = live[t]
"""
WRITES_FIELD = """def spoil(t: index, v: f32s):
    v[t] = 0.0
"""


def computes():
    """CPU luon co; card chi co khi may co NVIDIA va Synbit (SYNBIT_PATH)."""
    made = [CpuCompute()]
    try:
        made.append(GpuCompute())
    except (ImportError, OSError, RuntimeError):
        pass
    return made


class AlgorithmTest(unittest.TestCase):
    def setUp(self):
        try:
            self.dots = Algorithm(DOTS)
        except ImportError as error:
            self.skipTest(f"khong co Synbit: {error}")
        pool = make("abc", 60, DIM, np.random.default_rng(5))
        self.records = [(str(i), {name: matrix[i].copy() for name, matrix in pool.items()})
                        for i in range(60)]
        self.computes = computes()
        self.addCleanup(lambda: [compute.close() for compute in self.computes])
        self.stores = [EdgeStore.build(CONFIG, DIM, 4, self.records, compute=compute)
                       for compute in self.computes]
        self.query = np.random.default_rng(6).standard_normal(DIM).astype(np.float32)

    def each(self):
        for store in self.stores:
            with self.subTest(type(store.compute).__name__):
                yield store

    def dots_of(self, store, name="a"):
        return store.run(self.dots, len(store.keys), [Dim(), Stride(name)],
                         [Field(name), self.query])

    def test_dot_products_match_numpy_and_between_computes(self):
        results = []
        for store in self.each():
            got = self.dots_of(store)
            want = np.array([store.fields["a"][row] @ self.query for row in range(len(store.keys))])
            np.testing.assert_allclose(got, want, atol=1e-5)
            results.append(got)
        for other in results[1:]:
            np.testing.assert_array_equal(results[0], other)    # tung bit

    def test_edits_and_deletes_are_seen_by_the_next_run(self):
        replacement = {"a": self.records[1][1]["a"]}
        for store in self.each():
            before = self.dots_of(store).copy()
            store.upsert("0", replacement)
            store.delete("5")
            after = self.dots_of(store)
            self.assertNotEqual(after[0], before[0])
            np.testing.assert_allclose(after[0], replacement["a"] @ self.query, atol=1e-5)
            out = np.zeros(store.alive.size, np.int32)
            self.assertIsNone(store.run(Algorithm(MARK), store.alive.size, [Rows()], [Live(), out]))
            np.testing.assert_array_equal(out.astype(bool)[:len(store.keys)],
                                          store.alive[:len(store.keys)])
            self.assertEqual(out[5], 0)
            self.assertEqual(int(out.sum()), len(store))

    def test_state_stays_between_runs_and_is_shared_per_compute(self):
        decay = Algorithm(DECAY)
        for store in self.each():
            size = store.alive.size + 1      # phan tu cuoi khong bao gio bi kernel cham
            state = store.hot_state("f32", size)
            for _ in range(3):
                store.run(decay, len(store.keys), [0.5], [state, Live()])
            got = state.read()
            self.assertEqual(float(got[0]), 1.75)       # ((0*.5+1)*.5+1)*.5+1
            self.assertEqual(float(got[-1]), 0.0)
            state.write(np.ones(size, np.float32))
            np.testing.assert_array_equal(state.read(), np.ones(size, np.float32))
            with self.assertRaises(ValueError):
                state.write(np.ones(3, np.float32))
            state.free()
            with self.assertRaises(ValueError):
                state.read()
            with self.assertRaises(ValueError):
                store.run(decay, 1, [0.5], [state, Live()])

    def test_numpy_array_is_copied_back_only_when_written_and_successful(self):
        double, bad = Algorithm(DOUBLE), Algorithm(OUT_OF_RANGE)
        for store in self.each():
            x = np.arange(8, dtype=np.float32)
            store.run(double, 8, [], [x])
            np.testing.assert_array_equal(x, np.arange(8, dtype=np.float32) * 2)
            keep = x.copy()
            with self.assertRaises(AlgorithmFault):
                store.run(bad, 8, [], [x])
            np.testing.assert_array_equal(x, keep)
            self.assertEqual(len(self.dots_of(store)), len(store.keys))   # kho van dung duoc

    def test_empty_inputs(self):
        double = Algorithm(DOUBLE)
        for store in self.each():
            self.assertIsNone(store.run(double, 0, [], [np.zeros(0, np.float32)]))
            self.assertEqual(len(store.run(self.dots, 0, [Dim(), Stride("a")],
                                           [Field("a"), self.query])), 0)
            self.assertIsNone(store.run(double, 4, [], [np.zeros(4, np.float32)]))
            empty = EdgeStore(CONFIG, DIM, 4, compute=type(store.compute)())
            try:
                self.assertEqual(len(empty.run(self.dots, 0, [Dim(), Stride("a")],
                                               [Field("a"), self.query])), 0)
                self.assertEqual(
                    len(empty.run(self.dots, 1, [Dim(), Stride("a")], [Field("a"), self.query])), 1)
            finally:
                empty.compute.close()

    def test_invalid_inputs_are_rejected_before_running(self):
        double, spoil = Algorithm(DOUBLE), Algorithm(WRITES_FIELD)
        x = np.arange(4, dtype=np.float32)
        frozen = x.copy()
        frozen.flags.writeable = False
        cases = [
            (double, -1, [], [x], ValueError), (double, True, [], [x], TypeError),
            (double, 2 ** 31, [], [x], ValueError), (double, 1.5, [], [x], TypeError),
            (double, 4, [1], [x], ValueError), (double, 4, [], [], ValueError),
            (double, 4, [], [x, x], ValueError), (double, 4, [], [np.zeros(4, np.int32)], TypeError),
            (double, 4, [], [np.zeros((2, 2), np.float32)], TypeError),
            (double, 4, [], [[1.0, 2.0]], TypeError), (double, 4, [], [frozen], ValueError),
            (double, 4, [], [Field("zzz")], ValueError),
            (spoil, 4, [], [Field("a")], ValueError), (spoil, 4, [], [Live()], TypeError),
            (double, 4, [], [Live()], TypeError),
            (double, 4, [], [self.stores[0].hot_state("i32", 4)], TypeError),
        ]
        for store in self.each():
            for algorithm, threads, scalars, arrays, error in cases:
                with self.subTest(arrays=arrays, threads=threads), self.assertRaises(error):
                    store.run(algorithm, threads, scalars, arrays)
            with self.assertRaises(ValueError):
                store.run(self.dots, 1, [Dim(), Stride("zzz")], [Field("a"), self.query])
            with self.assertRaises(ValueError):
                store.hot_state("f64", 4)
            with self.assertRaises(ValueError):
                store.hot_state("f32", -1)
            state = store.hot_state("f32", 4)
            with self.assertRaises(ValueError):
                store.run(Algorithm("def two(t: index, a: f32s, b: f32s):\n    a[t] = b[t]\n"),
                          4, [], [state, state])
            state.free()
        if len(self.stores) > 1:
            foreign = self.stores[1].hot_state("f32", 4)
            with self.assertRaises(ValueError):
                self.stores[0].run(double, 4, [], [foreign])

    def test_source_errors_are_reported_at_compile_time(self):
        with self.assertRaises(ValueError):
            Algorithm("def broken(t: index, x: f32s):\n    x[t] = undefined_name\n")

    def test_unsupported_compute_says_so(self):
        store = EdgeStore(CONFIG, DIM, 4, compute=CompressedCompute())
        with self.assertRaises(NotImplementedError):
            store.run(self.dots, 0, [Dim(), Stride("a")], [Field("a"), self.query])
        with self.assertRaises(NotImplementedError):
            store.hot_state("f32", 4)

    def test_durable_store_runs_under_its_lock_and_after_reopen(self):
        for make_compute in (CpuCompute, *([GpuCompute] if len(self.computes) > 1 else [])):
            with self.subTest(make_compute.__name__), tempfile.TemporaryDirectory() as directory:
                compute = make_compute()
                store = DurableStore(directory, CONFIG, DIM, 4, compute=compute)
                try:
                    store.upsert_many(self.records)
                    want = store.run(self.dots, 60, [Dim(), Stride("a")],
                                     [Field("a"), self.query]).copy()

                    def job(_, store=store):
                        found = []
                        for _ in range(5):
                            found.append(store.run(self.dots, 60, [Dim(), Stride("a")],
                                                   [Field("a"), self.query]))
                            store.upsert("extra", self.records[0][1])
                        return found

                    with ThreadPoolExecutor(3) as pool:
                        for found in pool.map(job, range(3)):
                            for got in found:
                                np.testing.assert_array_equal(got, want)
                finally:
                    store.close()
                    compute.close()
                compute = make_compute()
                store = DurableStore(directory, CONFIG, DIM, 4, compute=compute)
                try:
                    again = store.run(self.dots, 60, [Dim(), Stride("a")], [Field("a"), self.query])
                    np.testing.assert_array_equal(again, want)
                finally:
                    store.close()
                    compute.close()

    def test_readonly_numpy_array_can_be_read(self):
        read = Algorithm("def k(t: index, a: f32s) -> f32:\n    return a[t]\n")
        frozen = np.arange(4, dtype=np.float32)
        frozen.flags.writeable = False
        for store in self.each():
            np.testing.assert_array_equal(store.run(read, 4, [], [frozen]), frozen)
            with self.assertRaises(ValueError):       # kernel ghi vao mang chi doc: tu choi truoc khi chay
                store.run(Algorithm(DOUBLE), 4, [], [frozen])

    def test_failed_card_allocation_leaves_the_compute_usable(self):
        gpus = [store for store in self.stores if isinstance(store.compute, GpuCompute)]
        if not gpus:
            self.skipTest("khong co card")
        store, one = gpus[0], Algorithm("def one(t: index) -> i32:\n    return 1\n")
        cuda_error = synbit_module("cuda").CudaError
        compute, real = store.compute, store.compute.gpu.alloc

        def limited(nbytes):       # thay cho loi het bo nho cua driver, khong that su xin nhieu
            if nbytes > 1 << 20:
                raise cuda_error("simulated out of memory")
            return real(nbytes)

        store.run(one, 8)
        compute.gpu.alloc = limited
        try:
            with self.assertRaises(cuda_error):
                store.run(one, 1 << 20)       # 4 MiB cho gia tri tra ve
        finally:
            compute.gpu.alloc = real
        np.testing.assert_array_equal(store.run(one, 8), np.ones(8, np.int32))
        self.assertEqual(len(store.search(self.records[0][1]["a"], "a", 3)), 3)

    def test_compiled_programs_kept_on_the_card_are_bounded(self):
        gpus = [store for store in self.stores if isinstance(store.compute, GpuCompute)]
        if not gpus:
            self.skipTest("khong co card")
        store = gpus[0]
        for _ in range(100):
            store.run(Algorithm("def one(t: index) -> i32:\n    return 1\n"), 4)
        self.assertLessEqual(len(store.compute._runners), 32)

    def test_edits_in_another_store_of_the_same_compute_are_not_applied_here(self):
        for compute in self.computes:
            with self.subTest(type(compute).__name__):
                small = EdgeStore.build(CONFIG, DIM, 4, self.records[:4], compute=compute)
                large = EdgeStore.build(CONFIG, DIM, 4, self.records[:50], compute=compute)
                self.dots_of(large)
                want = self.dots_of(small).copy()     # ban sao hien tai la cua 'small'
                large.delete("40")
                np.testing.assert_array_equal(self.dots_of(small), want)
                np.testing.assert_array_equal(self.dots_of(large)[40], 0)

    def test_row_marked_changed_for_a_matrix_that_is_not_mirrored_is_ignored(self):
        # Kho khac dung chung compute sua dong 40 trong khi ban sao dang giu mang nho cua kho nay.
        # (Tai hien truc tiep: tren kho that, viec dong bo sau khi xoa phu thuoc vao du lieu.)
        for compute in self.computes:
            with self.subTest(type(compute).__name__):
                small = EdgeStore.build(CONFIG, DIM, 4, self.records[:4], compute=compute)
                large = EdgeStore.build(CONFIG, DIM, 4, self.records[:50], compute=compute)
                self.dots_of(large)
                want = self.dots_of(small).copy()
                compute.changed("a", 40, large.fields["a"])
                np.testing.assert_array_equal(self.dots_of(small), want)

    def test_sharing_a_compute_does_not_free_the_states_of_another_store(self):
        for make_compute in (CpuCompute, *([GpuCompute] if len(self.computes) > 1 else [])):
            with self.subTest(make_compute.__name__), tempfile.TemporaryDirectory() as one, \
                    tempfile.TemporaryDirectory() as two:
                compute = make_compute()
                first = DurableStore(one, CONFIG, DIM, 4, compute=compute)
                state = first.hot_state("f32", 4, np.ones(4, np.float32))
                second = DurableStore(two, CONFIG, DIM, 4, compute=compute)
                try:
                    np.testing.assert_array_equal(state.read(), np.ones(4, np.float32))
                    second.close()
                    np.testing.assert_array_equal(state.read(), np.ones(4, np.float32))
                    first.upsert_many(self.records[:5])      # nap lai ban sao cung khong dong state
                    np.testing.assert_array_equal(state.read(), np.ones(4, np.float32))
                finally:
                    first.close()
                    compute.close()

    def test_state_reads_wait_for_a_running_kernel_of_a_durable_store(self):
        count = Algorithm("def inc(t: index, a: i32s):\n    k = 0\n    while k < 20000:\n"
                          "        a[t] = a[t] + 1\n        k += 1\n")
        for make_compute in (CpuCompute, *([GpuCompute] if len(self.computes) > 1 else [])):
            with self.subTest(make_compute.__name__), tempfile.TemporaryDirectory() as directory:
                compute = make_compute()
                store = DurableStore(directory, CONFIG, DIM, 4, compute=compute)
                try:
                    state = store.hot_state("i32", 64)
                    torn = False

                    def work(store=store, state=state):
                        for _ in range(30):
                            store.run(count, 64, [], [state])

                    with ThreadPoolExecutor(1) as pool:
                        job = pool.submit(work)
                        while not job.done():
                            torn = torn or bool(np.any(state.read() % 20000))
                        job.result()
                    self.assertFalse(torn, "doc thay gia tri giua luc kernel dang chay")
                    np.testing.assert_array_equal(state.read(), np.full(64, 30 * 20000, np.int32))
                finally:
                    store.close()
                    compute.close()

    def test_numpy_integers_are_accepted_as_thread_counts(self):
        one = Algorithm("def one(t: index) -> i32:\n    return 1\n")
        for store in self.each():
            for count in (np.int64(3), np.int32(3), np.uint32(3), np.count_nonzero(np.ones(3))):
                self.assertEqual(store.run(one, count).tolist(), [1, 1, 1])

    def test_scalars_must_fit_their_declared_type(self):
        kernel = Algorithm("def k(t: index, a: i32, b: u32, c: f32) -> f32:\n    return c\n")
        good = [-1, 2 ** 32 - 1, 0.5]
        bad = [([1.5, 1, 0.5], TypeError), ([2 ** 31, 1, 0.5], ValueError),
               ([1, -1, 0.5], ValueError), ([1, 2 ** 32, 0.5], ValueError),
               ([True, 1, 0.5], TypeError), (["3", 1, 0.5], TypeError),
               ([None, 1, 0.5], TypeError), ([1, 1, None], TypeError), ([1, 1, "2"], TypeError),
               ([1, 1, True], TypeError), ([1, 1, [1]], TypeError)]
        for store in self.each():
            self.assertEqual(store.run(kernel, 1, good).tolist(), [0.5])
            self.assertEqual(store.run(kernel, 1, [np.int64(-1), np.uint32(1), np.float32(2)]).tolist(),
                             [2.0])
            for scalars, error in bad:
                with self.assertRaises(error, msg=repr(scalars)):
                    store.run(kernel, 1, scalars)
            for threads in (2 ** 31, -1, 1.5, True):
                with self.assertRaises((ValueError, TypeError)):
                    store.run(kernel, threads, good)

    def test_durable_stores_sharing_a_compute_can_run_from_different_threads(self):
        for make_compute in (CpuCompute, *([GpuCompute] if len(self.computes) > 1 else [])):
            with self.subTest(make_compute.__name__), tempfile.TemporaryDirectory() as one, \
                    tempfile.TemporaryDirectory() as two:
                compute = make_compute()
                stores = [DurableStore(path, CONFIG, DIM, 4, compute=compute) for path in (one, two)]
                try:
                    for store, shift in zip(stores, (0, 7)):
                        store.upsert_many(self.records[shift:shift + 50])
                    want = [store.run(self.dots, 50, [Dim(), Stride("a")], [Field("a"), self.query])
                            .copy() for store in stores]
                    hits = [store.search(self.records[8][1]["a"], "a", 3, 0.01) for store in stores]

                    def job(index, stores=stores, want=want, hits=hits):
                        store = stores[index]
                        for _ in range(60):
                            got = store.run(self.dots, 50, [Dim(), Stride("a")],
                                            [Field("a"), self.query])
                            np.testing.assert_array_equal(got, want[index])
                            self.assertEqual(store.search(self.records[8][1]["a"], "a", 3, 0.01),
                                             hits[index])

                    with ThreadPoolExecutor(2) as pool:
                        for result in [pool.submit(job, 0), pool.submit(job, 1)]:
                            result.result()
                finally:
                    for store in stores:
                        store.close()
                    compute.close()

    def test_state_of_one_store_is_not_torn_by_a_kernel_of_another_store(self):
        count = Algorithm("def inc(t: index, a: i32s):\n    k = 0\n    while k < 20000:\n"
                          "        a[t] = a[t] + 1\n        k += 1\n")
        for make_compute in (CpuCompute, *([GpuCompute] if len(self.computes) > 1 else [])):
            with self.subTest(make_compute.__name__), tempfile.TemporaryDirectory() as one, \
                    tempfile.TemporaryDirectory() as two:
                compute = make_compute()
                first = DurableStore(one, CONFIG, DIM, 4, compute=compute)
                second = DurableStore(two, CONFIG, DIM, 4, compute=compute)
                try:
                    state = first.hot_state("i32", 64)
                    torn = False

                    def work(second=second, state=state):
                        for _ in range(30):
                            second.run(count, 64, [], [state])

                    with ThreadPoolExecutor(1) as pool:
                        job = pool.submit(work)
                        while not job.done():
                            torn = torn or bool(np.any(state.read() % 20000))
                        job.result()
                    self.assertFalse(torn, "doc thay gia tri giua luc kernel cua kho khac chay")
                finally:
                    second.close()
                    first.close()
                    compute.close()


if __name__ == "__main__":
    unittest.main()
