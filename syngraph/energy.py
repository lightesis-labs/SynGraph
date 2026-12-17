"""Lop 'nang luong' lan theo canh tren do thi, giu nguyen tren card: xung tin hieu giam dan, do bien
thien (gradient) giua hai buoc va so lan moi nut bi cham toi.

Moi nut giu mot so nguyen khong dau (diem co dinh, ONE = 4096 la 1,0; tran CAP = 65535 ~ 16,0).
Mot buoc: moi nut moi = (cu * decay >> 12) + tong cac (nang luong nut nguon * trong so canh >> 12)
roi cat tran. Vi chi dung so nguyen nen tong khong phu thuoc thu tu cong: cach "keo" (moi luong doc
cac canh vao theo CSR) va cach "day" (moi luong cua nut dang co nang luong ghi vao canh ra bang
atomic_add) cho CUNG ket qua tung bit, va card, bo chay CPU cua SynBit, ban NumPy deu giong nhau.
Nen co the tu doi giua hai cach theo so nut dang hoat dong ma khong doi ket qua.
"""
import math

import numpy as np

from . import graph
from .compute import GpuCompute

ONE = 4096
CAP = 65535
MAX_IN_DEGREE = 65535          # tong toi da (bac vao + 1) * 65535 phai vua u32

PULL_SOURCE = """def energy_pull(t: index, ptr: i32s, src: i32s, wq: u32s, cur: u32s, nxt: u32s, grad: i32s, touch: u32s, n: i32, decay: u32, cap: u32):
    if t < n:
        own = cur[t]
        total = (own * decay) >> 12
        e = ptr[t]
        end = ptr[t + 1]
        while e < end:
            total += (cur[src[e]] * wq[e]) >> 12
            e += 1
        if total > cap:
            total = cap
        nxt[t] = total
        grad[t] = i32(total) - i32(own)
        if total != own:
            touch[t] += 1
"""
PUSH_INIT_SOURCE = """def energy_init(t: index, cur: u32s, nxt: u32s, n: i32, decay: u32):
    if t < n:
        nxt[t] = (cur[t] * decay) >> 12
"""
PUSH_SOURCE = """def energy_push(t: index, ptr: i32s, dst: i32s, wq: u32s, cur: u32s, nxt: u32s, n: i32):
    if t < n:
        x = cur[t]
        if x != 0:
            e = ptr[t]
            end = ptr[t + 1]
            while e < end:
                atomic_add(nxt, dst[e], (x * wq[e]) >> 12)
                e += 1
"""
PUSH_FINAL_SOURCE = """def energy_final(t: index, cur: u32s, nxt: u32s, grad: i32s, touch: u32s, n: i32, cap: u32):
    if t < n:
        own = cur[t]
        total = nxt[t]
        if total > cap:
            total = cap
        nxt[t] = total
        grad[t] = i32(total) - i32(own)
        if total != own:
            touch[t] += 1
"""
COUNT_SOURCE = """def energy_count(t: index, cur: u32s, part: i32s, n: i32, size: i32):
    i = t * size
    end = i + size
    if end > n:
        end = n
    c = 0
    while i < end:
        if cur[i] != 0:
            c += 1
        i += 1
    part[t] = c
"""


def edge_weights(g, gain, normalize):
    """Trong so so nguyen (0..ONE) moi canh, theo thu tu g.src/g.dst. Tinh bang float64 tu trong
    so float32 cua canh nen CSR theo nguon va theo dich thay cung mot gia tri cho cung mot canh."""
    w = g.w.astype(np.float64) * gain
    if normalize:
        out_sum = np.bincount(g.src, g.w.astype(np.float64), minlength=g.n)
        w = w / np.where(out_sum[g.src] > 0, out_sum[g.src], 1)
    return np.clip(np.rint(w * ONE), 0, ONE).astype(np.uint32)


def csr_weights(csr, g, per_edge, owner_is_dst):
    """Trong so cua tung canh theo thu tu CSR (cung khoa sap xep on dinh voi Csr)."""
    owner, other = (g.dst, g.src) if owner_is_dst else (g.src, g.dst)
    order = np.argsort(owner.astype(np.int64) * g.n + other, kind="stable")
    return np.ascontiguousarray(per_edge[order], np.uint32)


def numpy_step(g, wq, cur, decay):
    """Mot buoc bang so nguyen NumPy, doc lap voi kernel (doc canh theo thu tu goc)."""
    cur64 = cur.astype(np.uint64)
    contrib = (cur64[g.src] * wq.astype(np.uint64)) >> np.uint64(12)
    pulled = np.bincount(g.dst, contrib.astype(np.float64), minlength=g.n)
    total = ((cur64 * np.uint64(decay)) >> np.uint64(12)) + pulled.astype(np.uint64)
    return np.minimum(total, np.uint64(CAP)).astype(np.uint32)


class Energy:
    """Nang luong tren cac canh da chon cua mot kho. Tao roi inject() de bom nang luong vao cac
    ban ghi, step() de lan, values()/top()/gradient()/touches() de doc. close() giai phong card."""

    def __init__(self, store, decay=0.9, gain=1.0, normalize=True, engine=None, **scope):
        if isinstance(decay, bool) or not 0 <= decay <= 1:
            raise ValueError("decay must be between 0 and 1")
        if isinstance(gain, bool) or not 0 < gain < math.inf:
            raise ValueError("gain must be finite and > 0")
        self.store = store
        self.engine = store._graph_engine(engine)
        self.scope = scope
        self.decay_q = int(round(decay * ONE))
        self.g = store.graph_index(**scope)
        if self.g.n and int(self.g.inn.degree().max()) > MAX_IN_DEGREE:
            raise ValueError(f"a node has more than {MAX_IN_DEGREE} incoming edges")
        self.steps = 0
        self._wq = edge_weights(self.g, gain, normalize)
        n = self.g.n
        self._cur = np.zeros(n, np.uint32)
        self._grad = np.zeros(n, np.int32)
        self._touch = np.zeros(n, np.uint32)
        self._states = None
        self.last_mode = None
        if self.engine == "kernel":
            self._open_card(gain, normalize)

    # ---- card
    def _open_card(self, gain, normalize):
        g, compute = self.g, self.store.compute
        tag = f"{gain!r}_{normalize}"
        self._ptr_in = g.state(compute, "inn_ptr", "i32", g.inn.ptr)
        self._src = g.state(compute, "inn_idx", "i32", g.inn.idx)
        self._ptr_out = g.state(compute, "out_ptr", "i32", g.out.ptr)
        self._dst = g.state(compute, "out_idx", "i32", g.out.idx)
        self._wq_in = g.state(compute, f"energy_in_{tag}", "u32",
                              csr_weights(g.inn, g, self._wq, True))
        self._wq_out = g.state(compute, f"energy_out_{tag}", "u32",
                               csr_weights(g.out, g, self._wq, False))
        n = max(g.n, 1)
        self._a = compute.state("u32", n)
        self._b = compute.state("u32", n)
        self._gradient = compute.state("i32", n)
        self._touched = compute.state("u32", n)
        self._size = max(32, int(math.ceil(math.sqrt(n))))
        self._blocks = -(-n // self._size)
        self._part = compute.state("i32", self._blocks)
        self._states = [self._a, self._b, self._gradient, self._touched, self._part]
        path = getattr(compute, "synbit_path", None)
        self._k = {name: graph.kernel(name, source, path) for name, source in (
            ("energy_pull", PULL_SOURCE), ("energy_init", PUSH_INIT_SOURCE),
            ("energy_push", PUSH_SOURCE), ("energy_final", PUSH_FINAL_SOURCE),
            ("energy_count", COUNT_SOURCE))}

    def close(self):
        for state in self._states or []:
            try:
                state.free()
            except Exception:
                pass
        self._states = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _same_graph(self):
        """Chi muc do thi cua kho khong duoc doi ke tu luc tao (voi pham vi rieng khong kiem duoc)."""
        scoped = self.scope.get("allowed_keys") is not None or self.scope.get("where") is not None
        if not scoped and self.store.graph_index(**self.scope) is not self.g:
            raise RuntimeError("the graph changed; create a new Energy")

    def _run(self, name, threads, scalars, arrays):
        store = self.store
        store.compute.run_algorithm(self._k[name], threads, scalars, arrays, store.fields,
                                    store.alive)

    # ---- bom va doc
    def _read(self):
        if self.engine == "kernel":
            return np.asarray(self._a.read()[:self.g.n], np.uint32)
        return self._cur

    def inject(self, amounts):
        """Cong them nang luong: {khoa: so luong (1.0 = ONE)}; cat o tran 16,0."""
        self._same_graph()
        total = {}
        for key, amount in dict(amounts).items():
            if key not in self.store.rows:
                raise KeyError(key)
            row = self.store.rows[key]
            if not self.g.live[row]:
                raise ValueError(f"{key!r} is not part of the graph")
            if isinstance(amount, bool) or not 0 <= amount < math.inf:
                raise ValueError("amounts must be finite and >= 0")
            total[row] = total.get(row, 0) + amount
        if not total:
            return
        rows = np.fromiter(total, np.int64, len(total))
        add = np.rint(np.fromiter(total.values(), np.float64, len(total)) * ONE)
        current = self._read().copy()
        current[rows] = np.minimum(current[rows].astype(np.float64) + add, CAP).astype(np.uint32)
        if self.engine == "kernel":
            self._a.write(self._padded(current))
        else:
            self._cur = current

    def reset(self):
        """Xoa het nang luong, bien thien va so lan cham; dem buoc ve 0."""
        n = max(self.g.n, 1)
        self.steps = 0
        self.last_mode = None
        if self.engine == "kernel":
            zeros = np.zeros(n, np.uint32)
            for state in (self._a, self._b, self._touched):
                state.write(zeros)
            self._gradient.write(np.zeros(n, np.int32))
        else:
            self._cur[:] = 0
            self._grad[:] = 0
            self._touch[:] = 0

    def _padded(self, values):
        out = np.zeros(max(self.g.n, 1), np.uint32)
        out[:len(values)] = values
        return out

    # ---- chay
    def step(self, steps=1, mode="auto"):
        """Lan 'steps' buoc. mode: 'pull', 'push' hoac 'auto' (= push, nhanh nhat o moi do day). Ket qua
        giong het nhau o moi mode; tra ve so buoc da chay (khong chep gi ve CPU)."""
        if mode not in ("auto", "pull", "push"):
            raise ValueError("mode must be 'auto', 'pull' or 'push'")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be an integer >= 1")
        self._same_graph()
        n = self.g.n
        for _ in range(steps):
            if self.engine == "kernel":
                # 'auto' = push: do dem o 100k-1M nut, push luon nhanh hon hoac bang pull
                # (ke ca khi 100% nut hoat dong), nen khong can buoc dem nut hoat dong.
                use = "push" if mode == "auto" else mode
                self.last_mode = use
                if n:
                    self._card_step(use)
                self._a, self._b = self._b, self._a
                self._states[0], self._states[1] = self._a, self._b
            else:
                new = numpy_step(self.g, self._wq, self._cur, self.decay_q)
                self._grad = new.astype(np.int64).astype(np.int32) - self._cur.astype(np.int32)
                self._touch += (new != self._cur).astype(np.uint32)
                self._cur = new
                self.last_mode = "numpy"
            self.steps += 1
        return self.steps

    def _card_step(self, mode):
        n = self.g.n
        if mode == "pull":
            self._run("energy_pull", n, [n, self.decay_q, CAP],
                      [self._ptr_in, self._src, self._wq_in, self._a, self._b, self._gradient,
                       self._touched])
        else:
            self._run("energy_init", n, [n, self.decay_q], [self._a, self._b])
            self._run("energy_push", n, [n], [self._ptr_out, self._dst, self._wq_out, self._a,
                                              self._b])
            self._run("energy_final", n, [n, CAP], [self._a, self._b, self._gradient,
                                                    self._touched])

    def active(self):
        """So nut dang co nang luong (> 0)."""
        if self.engine == "kernel" and self.g.n:
            self._run("energy_count", self._blocks, [self.g.n, self._size], [self._a, self._part])
            return int(self._part.read()[:self._blocks].sum())
        return int((self._read() != 0).sum())

    # ---- doc ket qua
    def _pick(self, array, keys, scale):
        rows = range(self.g.n) if keys is None else [self.store.rows[k] for k in keys]
        if keys is None:
            return {self.store.keys[r]: float(array[r]) * scale for r in rows if self.g.live[r]}
        return {k: float(array[self.store.rows[k]]) * scale for k in keys}

    def values(self, keys=None, idle=0.0, half_life=None):
        """Nang luong (1.0 = ONE). idle va half_life: neu co, nhan 0,5 ** (idle / half_life)
        luc doc (giam dan theo thoi gian ma khong ton gi them, mot he so chung cho moi nut)."""
        fade = 1.0
        if half_life is not None:
            if not 0 < half_life < math.inf or not 0 <= idle < math.inf:
                raise ValueError("half_life must be > 0 and idle >= 0")
            fade = 0.5 ** (idle / half_life)
        return self._pick(self._read(), keys, fade / ONE)

    def top(self, limit=10):
        values = self._read()
        order = np.lexsort((np.arange(self.g.n), -values.astype(np.int64)))
        order = [r for r in order[:limit].tolist() if values[r] > 0 and self.g.live[r]]
        return [(self.store.keys[r], float(values[r]) / ONE) for r in order]

    def gradient(self, keys=None):
        """Bien thien nang luong o buoc vua roi (moi - cu)."""
        array = self._gradient.read()[:self.g.n] if self.engine == "kernel" else self._grad
        return self._pick(np.asarray(array), keys, 1 / ONE)

    def touches(self, keys=None):
        """So buoc ma nang luong cua nut da doi."""
        array = self._touched.read()[:self.g.n] if self.engine == "kernel" else self._touch
        return {k: int(v) for k, v in self._pick(np.asarray(array), keys, 1).items()}
