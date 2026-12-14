"""Phan nang nhat: diem giong cua mot lo cau hoi voi moi vector cua mot truong.

Chon va cap nhat danh sach lang gieng nam o noi khac va dung chung cho moi duong tinh.
Ai sua vector tai cho phai bao qua changed(), neu khong ban sao (tren card, ban nen) se cu.

Hop dong cua scores(): moi muc >= floor phai chinh xac; muc duoi floor chi can nho hon floor.
"""
import ctypes
import threading
from collections import OrderedDict

import numpy as np

from .algorithm import AlgorithmFault, Field, Live, State, synbit_module


class Hits:
    """hits(): moi cau hoi tra ve (id, diem) cua cac muc >= floor. Ban nay di qua scores(); noi
    nao loc duoc ngay tren card thi ghi de de khoi keo ca ma tran diem ve."""

    def hits(self, fields, name, queries, count, floor):
        found = []
        for row in self.scores(fields, name, queries, count, floor):
            ids = np.flatnonzero(row >= floor).astype(np.int32)
            found.append((ids, row[ids]))
        return found

    def drop_mirrors(self):
        """Bo cac ban sao giu o noi khac (noi dung/ban nen); khong dong bo nho nong cua nguoi dung."""

    def run_algorithm(self, algorithm, threads, scalars, arrays, fields, live):
        """Chay thuat toan rieng (xem algorithm.py). Khoa cua compute (self.lock) dung chung cho
        moi kho dung no, nen hai kho o hai luong khong chay chen nhau tren cung mot card/bo dem."""
        with self.lock:
            return self._run_algorithm(algorithm, threads, scalars, arrays, fields, live)

    def _run_algorithm(self, algorithm, threads, scalars, arrays, fields, live):
        """Mac dinh: duong tinh nay khong ho tro thuat toan rieng."""
        raise NotImplementedError(f"{type(self).__name__} cannot run custom algorithms")

    def state(self, kind, size, initial=None):
        """Bo nho nong ('f32'/'i32'/'u32', size phan tu) nam lai giua cac lan chay thuat toan."""
        state = self._make_state(kind, size)
        self._states.append(state)
        if initial is not None:
            try:
                state.write(initial)
            except BaseException:
                state.free()
                raise
        return state

    def _make_state(self, kind, size):
        raise NotImplementedError(f"{type(self).__name__} cannot hold algorithm state")

    def _free_states(self):
        for state in list(self._states):
            state.free()


class CpuState(State):
    def __init__(self, owner, kind, size):
        super().__init__(owner, kind, size)
        self.words = np.zeros(self.size, np.uint32)

    def _read(self):
        return self.words

    def _write(self, words):
        self.words[:] = words

    def _release(self):
        self.words = np.zeros(0, np.uint32)


class CpuCompute(Hits):
    """Ban chuan de doi chieu. Thuat toan rieng chay bang bo chay CPU cua Synbit (synbit_path
    hoac SYNBIT_PATH; chi can khi chay thuat toan rieng)."""

    def __init__(self, block=2000, synbit_path=None):
        self.block = block
        self.synbit_path = synbit_path
        self._states = []
        self.lock = threading.RLock()    # dung chung cho cac kho dung compute nay

    def block_for(self, count):
        return self.block

    def scores(self, fields, name, queries, count, floor):
        """queries [B, dim] -> [B, count] float32."""
        return queries @ fields[name][:count].T

    def changed(self, name, row, matrix=None):
        pass

    def _run_algorithm(self, algorithm, threads, scalars, arrays, fields, live):
        threads, scalars = algorithm.check(self, threads, scalars, arrays, fields)
        if not threads:
            return algorithm.returned(np.zeros(0, np.uint32))
        words, copied = [], []
        for slot, item in enumerate(arrays):
            if isinstance(item, Field):    # cung bo cuc cot voi ban sao tren card
                words.append(np.ascontiguousarray(fields[item.name].T).view(np.uint32).reshape(-1))
            elif isinstance(item, Live):
                words.append(live.astype(np.uint32))
            elif isinstance(item, State):
                words.append(item.words)
            else:
                words.append(np.ascontiguousarray(item).view(np.uint32).copy())
                if slot in algorithm.written:    # mang chi doc khong duoc ghi de (co the la chi doc)
                    copied.append((item, words[-1]))
        rust_core = synbit_module("rust_core", self.synbit_path)
        try:
            out = rust_core.run(algorithm.program, threads, scalars, words, backend="cpu")
        except rust_core.RustError as error:     # dau vao da duoc kiem, nen day la loi luc chay
            raise AlgorithmFault(str(error)) from error
        for item, result in copied:      # chi chep ve khi chay thanh cong
            item[:] = result.view(item.dtype)
        return algorithm.returned(out)

    def _make_state(self, kind, size):
        return CpuState(self, kind, size)

    def close(self):
        with self.lock:
            self._free_states()


class MirroredCompute(Hits):
    """Giu mot ban sao cua moi truong o noi tinh. Ban sao dung lai khi kho doi mang goc (noi
    rong), con binh thuong chi chep lai cac dong da sua. Lop con viet _copy, _update, _release."""

    def __init__(self):
        self._states = []
        self.lock = threading.RLock()    # dung chung cho cac kho dung compute nay
        self._mirrors = {}   # truong -> (mang goc, ban sao)
        self._dirty = {}     # truong -> cac dong da sua sau lan chep gan nhat

    def changed(self, name, row, matrix=None):
        """matrix: mang vua sua. Neu ban sao dang giu la cua mang khac (kho khac dung chung
        compute nay) thi khong ghi nho dong: lan dong bo toi cua kho do se chep lai ca mang."""
        if matrix is None or self._mirrors.get(name, (None,))[0] is matrix:
            self._dirty.setdefault(name, set()).add(row)

    def drop_mirrors(self):
        """Bo cac ban sao; doi tuong van dung tiep duoc."""
        with self.lock:
            self._bind()
            for _, mirror in self._mirrors.values():
                self._release(mirror)
            self._mirrors, self._dirty = {}, {}

    def close(self):
        self.drop_mirrors()

    def _bind(self):
        """Lop con co ngu canh rieng cho moi luong (card) ghi de."""

    def _sync(self, name, matrix):
        source, mirror = self._mirrors.get(name, (None, None))
        if source is not matrix:
            if source is not None:
                del self._mirrors[name]
                self._release(mirror)
            mirror = self._copy(matrix)
            self._mirrors[name] = (matrix, mirror)
        elif self._dirty.get(name):
            self._update(mirror, matrix, sorted(self._dirty[name]))
        self._dirty.pop(name, None)      # chi quen sau khi da chep xong
        return mirror

    def _release(self, mirror):
        pass


def _score_source(width):
    """Moi luong lo mot vector ung vien, doc no mot lan va cong don cho 'width' cau hoi."""
    lanes = range(width)
    return "\n".join(
        ["def score(t: index, v: f32s, q: f32s, out: f32s, dim: i32, stride: i32, n: i32, base: i32):"]
        + [f"    s{k} = 0.0" for k in lanes]
        + ["    i = 0", "    while i < dim:", "        c = v[i * stride + t]"]
        + [f"        s{k} += c * q[(base + {k}) * dim + i]" for k in lanes]
        + ["        i += 1"]
        + [f"    out[(base + {k}) * n + t] = s{k}" for k in lanes]) + "\n"


_PUT_SOURCE = """def put(t: index, v: f32s, x: f32s, stride: i32, row: i32):
    v[t * stride + row] = x[t]
"""


_PICK_SOURCE = """def pick(t: index, s: f32s, hv: f32s, hi: i32s, hc: i32s, qid: i32s, n: i32, chunks: i32, size: i32, cap: i32, floor: f32):
    q = qid[t]
    c = t - q * chunks
    found = 0
    i = 0
    while i < size:
        j = c + i * chunks
        if j < n:
            v = s[q * n + j]
            if v >= floor:
                if found < cap:
                    hv[t * cap + found] = v
                    hi[t * cap + found] = j
                found += 1
        i += 1
    hc[t] = found
"""


class GpuState(State):
    def __init__(self, owner, kind, size):
        super().__init__(owner, kind, size)
        self.buffer = owner.gpu.alloc(max(4, 4 * self.size)).zero()

    def _read(self):
        self.owner._bind()
        return (self.buffer.download(self.size, np.uint32) if self.size
                else np.zeros(0, np.uint32))

    def _write(self, words):
        self.owner._bind()
        if self.size:
            self.buffer.upload(words)

    def _release(self):
        self.owner._bind()
        self.buffer.free()


class GpuCompute(MirroredCompute):
    """Tinh diem tren card NVIDIA qua Synbit. Moi truong duoc giu san tren card theo cot
    [dim, capacity].

    synbit_path: thu muc chua goi synbit; mac dinh lay bien moi truong SYNBIT_PATH.
    """

    def __init__(self, synbit_path=None, width=8, score_bytes=256 << 20, pick_size=512, pick_cap=4,
                 max_runners=32):
        super().__init__()
        self.max_runners = max_runners   # so thuat toan rieng giu san tren card
        self.synbit_path = synbit_path
        self.pick_size, self.pick_cap = pick_size, pick_cap
        self._owner_key = None   # (so cau hoi, so manh) cua noi dung hien co trong bo dem "qid"
        rust_core = synbit_module("rust_core", synbit_path)
        backends = synbit_module("backends", synbit_path)
        self._backends = backends
        self.gpu = synbit_module("cuda", synbit_path).Gpu()
        self._context = ctypes.c_void_p()
        self.gpu._ck(self.gpu.cu.cuCtxGetCurrent(ctypes.byref(self._context)))
        self.width, self.score_bytes = width, score_bytes
        self._score = backends.Runner(self.gpu, rust_core.compile_source(_score_source(width)))
        self._put = backends.Runner(self.gpu, rust_core.compile_source(_PUT_SOURCE))
        self._pick = backends.Runner(self.gpu, rust_core.compile_source(_PICK_SOURCE))
        self._buffers = {}   # bo dem tam dung lai giua cac lan goi
        self._runners = OrderedDict()   # thuat toan rieng -> bo chay da nap (it dung nhat bi bo truoc)

    def block_for(self, count):
        fit = self.score_bytes // (4 * max(count, 1))
        return max(fit - fit % self.width, self.width)

    def scores(self, fields, name, queries, count, floor):
        if not len(queries) or not count:
            return np.zeros((len(queries), count), np.float32)
        out = self._score_on_card(fields, name, queries, count)
        return out.download(len(queries) * count, np.float32).reshape(len(queries), count)

    def hits(self, fields, name, queries, count, floor):
        """Loc nguong ngay tren card: moi luong duyet mot phan cua mot hang diem va chi giu toi
        da 'cap' muc dat nguong; chi phan nay duoc keo ve. Hang nao co luong vuot 'cap' (nguong
        qua thap) thi tinh lai bang duong day du, nen ket qua van la tat ca muc >= floor."""
        if not len(queries) or not count:
            return [(np.zeros(0, np.int32), np.zeros(0, np.float32)) for _ in queries]
        out = self._score_on_card(fields, name, queries, count)
        chunks = -(-count // self.pick_size)
        threads = len(queries) * chunks
        cap = self.pick_cap
        values = self._temporary("hv", 4 * threads * cap)
        ids = self._temporary("hi", 4 * threads * cap)
        found = self._temporary("hc", 4 * threads)
        unused = self._temporary("unused", 4 * threads)
        self._pick.reset_status()
        owner = self._temporary("qid", 4 * threads)
        if self._owner_key != (len(queries), chunks):   # chia cho 'chunks' khong co trong ngon ngu kernel
            owner.upload(np.repeat(np.arange(len(queries), dtype=np.int32), chunks))
            self._owner_key = (len(queries), chunks)
        self._pick.launch(threads, unused, [count, chunks, self.pick_size, cap, floor],
                          [(out, len(queries) * count), (values, threads * cap), (ids, threads * cap),
                           (found, threads), (owner, threads)])
        self._pick.check()
        found = found.download(threads, np.int32).reshape(len(queries), chunks)
        values = values.download(threads * cap, np.float32).reshape(len(queries), chunks, cap)
        ids = ids.download(threads * cap, np.int32).reshape(len(queries), chunks, cap)
        slot = np.arange(cap) < found[:, :, None]
        result = []
        for q in range(len(queries)):
            if (found[q] > cap).any():
                row = self.scores(fields, name, queries[q:q + 1], count, floor)[0]
                hit = np.flatnonzero(row >= floor).astype(np.int32)
                result.append((hit, row[hit]))
            else:
                result.append((ids[q][slot[q]], values[q][slot[q]]))
        return result

    def _run_algorithm(self, algorithm, threads, scalars, arrays, fields, live):
        """Chay kernel tren card: Field dung ban sao da co (da dong bo voi cac dong vua sua),
        State nam san tren card, mang NumPy duoc chep len va (neu kernel ghi) chep ve khi xong."""
        threads, scalars = algorithm.check(self, threads, scalars, arrays, fields)
        if not threads:
            return algorithm.returned(np.zeros(0, np.uint32))
        self._bind()
        runner = self._runners.pop(algorithm, None)
        if runner is None:
            runner = self._backends.Runner(self.gpu, algorithm.program)
            while len(self._runners) >= self.max_runners:
                self._runners.popitem(last=False)[1].close()
        self._runners[algorithm] = runner
        bound, copied = [], []
        for slot, item in enumerate(arrays):
            if isinstance(item, Field):
                matrix = fields[item.name]
                bound.append((self._sync(item.name, matrix), matrix.size))
            elif isinstance(item, State):
                bound.append((item.buffer, item.size))
            else:
                words = (live.astype(np.uint32) if isinstance(item, Live)
                         else np.ascontiguousarray(item).view(np.uint32))
                buffer = self._temporary(f"algorithm{slot}", max(4, words.nbytes))
                if words.size:
                    buffer.upload(words)
                bound.append((buffer, words.size))
                if slot in algorithm.written and not isinstance(item, Live):
                    copied.append((item, buffer, words.size))
        out = self._temporary("algorithm_out", 4 * threads)
        runner.reset_status()
        runner.launch(threads, out, scalars, bound)
        try:
            runner.check()
        except synbit_module("cpu_ref", self.synbit_path).Fault as error:
            raise AlgorithmFault(str(error)) from error
        for item, buffer, size in copied:
            if size:
                item[:] = buffer.download(size, np.uint32).view(item.dtype)
        return algorithm.returned(out.download(threads, np.uint32))

    def _make_state(self, kind, size):
        self._bind()
        return GpuState(self, kind, size)

    def _score_on_card(self, fields, name, queries, count):
        """Tinh ma tran diem va de nguyen tren card; tra ve bo dem chua no."""
        matrix = fields[name]
        capacity, dim = matrix.shape
        self._bind()
        vectors = self._sync(name, matrix)
        padded = -(-len(queries) // self.width) * self.width
        batch = np.zeros((padded, dim), np.float32)
        batch[:len(queries)] = queries
        q = self._temporary("q", batch.nbytes).upload(batch)
        out = self._temporary("out", 4 * padded * count)
        # Runner ghi gia tri tra ve cua moi luong vao bo dem dau tien: phai tach khoi 'out'.
        unused = self._temporary("unused", 4 * count)
        self._score.reset_status()
        for base in range(0, padded, self.width):
            self._score.launch(count, unused, [dim, capacity, count, base],
                               [(vectors, matrix.size), (q, batch.size), (out, padded * count)])
        self._score.check()
        return out

    def close(self):
        with self.lock:
            self._bind()
            self._free_states()
            for runner in self._runners.values():
                runner.close()
            self._runners = OrderedDict()
            super().close()
            for buffer in self._buffers.values():
                buffer.free()
            self._buffers, self._owner_key = {}, None

    def _bind(self):
        """Ngu canh CUDA gan voi luong: luong khac luong tao ra phai gan lai truoc khi goi."""
        self.gpu._ck(self.gpu.cu.cuCtxSetCurrent(self._context))

    def _copy(self, matrix):
        return self.gpu.alloc(matrix.nbytes).upload(matrix.T)

    def _update(self, buffer, matrix, rows):
        capacity, dim = matrix.shape
        x = self._temporary("x", 4 * dim)
        unused = self._temporary("unused", 4 * dim)
        self._put.reset_status()
        for row in rows:
            x.upload_in_order(matrix[row])     # xep sau lan chay truoc dang dung x
            self._put.launch(dim, unused, [capacity, row], [(buffer, matrix.size), (x, dim)])
        self._put.check()

    def _release(self, buffer):
        buffer.free()

    def _temporary(self, key, nbytes):
        buffer = self._buffers.get(key)
        if buffer is None or buffer.nbytes < nbytes:
            if buffer is not None:
                # Bo muc cu khoi bang TRUOC khi giai phong va cap phat: neu cap phat that bai,
                # bang khong con giu con tro da giai phong (lan chay sau se ghi vao bo nho da tra).
                del self._buffers[key]
                buffer.free()
            if key == "qid":
                self._owner_key = None   # contents are gone with the old buffer
            buffer = self._buffers[key] = self.gpu.alloc(nbytes)
        return buffer
