"""Thuat toan do thi lam san tren bang canh + lien ket: PageRank, duong ngan nhat, thanh phan lien thong.

Chi muc do thi (GraphIndex): danh sach canh cua cac quan he / kieu lien ket da chon, xep thanh hai
bang CSR (theo nut nguon va theo nut dich), dung lai cho den khi bang canh, lien ket hay cach xep
khoa vao dong doi. Co hai duong tinh:
  - "numpy": ban chuan dung, chay tren CPU (float64 cho PageRank).
  - "kernel": kernel SynBit (card neu kho dung GpuCompute, bo chay CPU cua SynBit neu CpuCompute).
    Cach tinh "keo" (moi nut doc cac nut tro toi no theo thu tu CSR co dinh) nen khong can phep
    cong nguyen tu: so nguyen (duong di, thanh phan) giong het ban chuan; PageRank float32 giong
    tung bit giua card va bo chay CPU cua SynBit, va khop ban float64 trong sai so nho.
Khong doi bang canh, khong ghi gi xuong dia.
"""
from collections import deque

import numpy as np

from .algorithm import Algorithm


class Csr:
    """ptr [n+1] int32, idx [E] int32, w [E] float32; hang i la cac canh cua nut i, xep theo idx."""

    def __init__(self, n, owner, other, weight):
        # Mot khoa int64 (chu * n + khac) sap nhanh gap ~2,2 lan lexsort hai khoa (1 trieu nut,
        # 16 trieu canh: 3,4 s so voi 7,6 s) va cho cung thu tu: xep on dinh theo (chu, khac).
        order = np.argsort(owner.astype(np.int64) * n + other, kind="stable")
        self.idx = np.ascontiguousarray(other[order], np.int32)
        self.w = np.ascontiguousarray(weight[order], np.float32)
        counts = np.bincount(owner, minlength=n) if len(owner) else np.zeros(n, np.int64)
        self.ptr = np.zeros(n + 1, np.int32)
        np.cumsum(counts, out=self.ptr[1:])

    def degree(self):
        return np.diff(self.ptr)


class GraphIndex:
    """Do thi co huong tren cac dong dang song: canh src -> dst voi trong so w (> 0)."""

    def __init__(self, n, live, src, dst, w):
        self.n, self.live = n, live
        self.src, self.dst, self.w = src, dst, w
        self.out = Csr(n, src, dst, w)
        self.inn = Csr(n, dst, src, w)
        self._sym = None
        self._scratch = deque(maxlen=1)  # giu lai mot cap mang, khong gan theo luong HTTP
        self._device = {}       # (ten, compute) -> State tren noi tinh
        self._host = {}
        self._compute = None

    @property
    def edges(self):
        return len(self.src)

    def marks(self):
        """Muon mot cap mang [n] toan -1, moi cau dang chay giu mot cap rieng."""
        try:
            return self._scratch.pop()
        except IndexError:
            return (np.full(self.n, -1, np.int32), np.full(self.n, -1, np.int32))

    def return_marks(self, marks):
        self._scratch.append(marks)

    def sym(self):
        """Do thi vo huong (moi canh theo hai chieu) cho thanh phan lien thong."""
        if self._sym is None:
            self._sym = Csr(self.n, np.concatenate([self.src, self.dst]),
                            np.concatenate([self.dst, self.src]),
                            np.concatenate([self.w, self.w]))
        return self._sym

    def info(self):
        degree = self.out.degree()
        return {"nodes": int(self.live.sum()), "edges": self.edges,
                "max_out_degree": int(degree.max()) if self.n else 0,
                "max_in_degree": int(self.inn.degree().max()) if self.n else 0}

    def state(self, compute, name, kind, values):
        """Mang len noi tinh, nap mot lan cho moi chi muc (giai phong o release())."""
        got = self._device.get(name)
        if got is None:
            values = np.asarray(values)
            got = compute.state(kind, max(len(values), 1), values if len(values) else None)
            self._device[name] = got
            self._compute = compute
        return got

    def host(self, name, make):
        """Mang tinh san tren CPU cho chi muc nay (dung lai giua cac lan chay)."""
        got = self._host.get(name)
        if got is None:
            got = self._host[name] = make()
        return got

    def lazy_state(self, compute, name, kind, make):
        """Nhu state() nhung chi tinh gia tri (make()) khi chua co tren noi tinh."""
        if name in self._device:
            return self._device[name]
        return self.state(compute, name, kind, make())

    def release(self):
        self._host = {}
        for state in self._device.values():
            try:
                state.free()
            except Exception:        # noi tinh da dong
                pass
        self._device = {}


def build_edges(store, kinds, min_strength, live):
    """Danh sach canh (src, dst, w) cua cac 'kinds' (so quan he, hoac (chieu, kieu lien ket))."""
    n = len(live)
    table = store.table
    src, dst, weight = [], [], []
    for kind in kinds:
        if isinstance(kind, int):
            ids = table.ids[kind, :n]
            sims = table.sims[kind, :n]
            rows = np.repeat(np.arange(n, dtype=np.int32), ids.shape[1])
            ids, sims = ids.reshape(-1), sims.reshape(-1)
            keep = ids >= 0
            keep &= live[rows] & live[np.maximum(ids, 0)]
            if min_strength is not None:
                keep &= sims >= min_strength
            src.append(rows[keep])
            dst.append(ids[keep])
            weight.append(sims[keep])
        else:
            side, link_kind = kind
            a, b, c = [], [], []
            for source, others in store._links.adjacency("out", link_kind):
                row = store.rows[source]
                for other, strength in others.items():
                    target = store.rows[other]
                    if min_strength is not None and strength < min_strength:
                        continue
                    a.append(row)
                    b.append(target)
                    c.append(strength)
            a, b = np.asarray(a, np.int32), np.asarray(b, np.int32)
            c = np.asarray(c, np.float32)
            if side == "in":
                a, b = b, a
            keep = live[a] & live[b] if len(a) else np.zeros(0, bool)
            src.append(a[keep])
            dst.append(b[keep])
            weight.append(c[keep])
    if not src:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    return (np.concatenate(src).astype(np.int32), np.concatenate(dst).astype(np.int32),
            np.concatenate(weight).astype(np.float32))


def build_index(store, kinds, min_strength, live):
    src, dst, weight = build_edges(store, kinds, min_strength, live)
    return GraphIndex(len(live), live, src, dst, weight)


# ---------------------------------------------------------------- ban chuan (NumPy)

def bfs_levels(g, source, target, depth, budget=None):
    """(dist, level, xong): khoang cach (so buoc) tu 'source' theo canh co huong (-1: chua toi),
    so buoc da di, va da chay het chua. Dung khi gap 'target'.
    budget: neu buoc ke tiep phai mo nhieu hon ngan nay canh thi dung truoc buoc do (xong=False)
    de noi tiep bang bfs_kernel tu dung 'dist', 'level' nay: khoang cach cua moi nut la duy nhat
    nen ket qua giong het chay mot mach."""
    dist = np.full(g.n, -1, np.int32)
    dist[source] = 0
    frontier = np.array([source], np.int32)
    level = 0
    while len(frontier) and level < depth and dist[target] < 0:
        starts, stops = g.out.ptr[frontier], g.out.ptr[frontier + 1]
        counts = stops - starts
        opened = int(counts.sum())
        if not opened:
            break
        if budget is not None and opened > budget:
            return dist, level, False
        offsets = np.repeat(starts - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts)
        nxt = np.unique(g.out.idx[offsets + np.arange(opened)])
        nxt = nxt[dist[nxt] < 0]
        level += 1
        dist[nxt] = level
        frontier = nxt
    return dist, level, True


def _neighbors(csr, frontier):
    """Cac nut ke cua 'frontier'; co the lap khi nhieu canh den cung nut."""
    if len(frontier) == 1:
        return _row_neighbors(csr, int(frontier[0]))
    starts = csr.ptr[frontier]
    counts = csr.ptr[frontier + 1] - starts
    opened = int(counts.sum())
    if not opened:
        return frontier[:0]
    offsets = np.repeat(starts + counts - np.cumsum(counts), counts)
    return csr.idx[offsets + np.arange(opened)]


def _row_neighbors(csr, row):
    return csr.idx[csr.ptr[row]:csr.ptr[row + 1]]


def _opening(csr, frontier):
    """So canh phai mo de di them mot buoc tu 'frontier' (chua mo gi)."""
    if len(frontier) == 1:
        row = int(frontier[0])
        return int(csr.ptr[row + 1] - csr.ptr[row])
    return int((csr.ptr[frontier + 1] - csr.ptr[frontier]).sum())


def shortest_rows(g, source, target, depth, budget=None):
    """(duong, xong): duong ngan nhat source -> target theo canh co huong, bang tim hai dau: moi
    luot mo them mot buoc o phia co it canh phai mo hon, nen chi cham toi vai chuc nghin nut thay vi
    ca do thi. Nhieu duong bang nhau thi lay nut co dong nho nhat o moi buoc tinh tu 'target' (giong
    het walk_back tren bfs_levels). duong la danh sach dong, hoac None neu khong toi duoc trong
    'depth' buoc. Neu ca hai phia deu phai mo hon 'budget' canh thi dung (xong=False, duong=None)."""
    seen = g.marks()        # tu source, tu target: -1 = chua toi; tra lai -1 o cuoi
    layers = ([np.array([source], np.int32)], [np.array([target], np.int32)])
    try:
        return _meet(g, seen, layers, source, target, depth, budget)
    finally:
        for side in (0, 1):
            for layer in layers[side]:
                seen[side][layer] = -1
        g.return_marks(seen)


def _meet(g, seen, layers, source, target, depth, budget):
    seen[0][source] = 0
    seen[1][target] = 0
    sides = (g.out, g.inn)
    cost = [_opening(csr, layers[side][-1]) for side, csr in enumerate(sides)]
    while len(layers[0]) + len(layers[1]) - 2 < depth:
        side = int(cost[1] < cost[0])
        if not cost[side]:
            return None, True       # mot phia da het duong di: hai qua cau khong gap nhau
        if budget is not None and cost[side] > budget:
            return None, False
        csr = sides[side]
        adjacent = _neighbors(csr, layers[side][-1])
        # Hai phia chua giao nhau, nen nut da gap o phia kia chac chan la nut moi o phia nay.
        # O buoc cuoi chi can bo trung va danh dau cac nut giao nhau.
        meet = adjacent[seen[1 - side][adjacent] >= 0]
        fresh = np.unique(meet if len(meet) else adjacent[seen[side][adjacent] < 0])
        if not len(fresh):
            return None, True
        level = len(layers[side])
        layers[side].append(fresh)
        seen[side][fresh] = level
        if len(meet):
            return _canonical(g, seen, fresh, target, len(layers[1]) - 1), True
        cost[side] = _opening(csr, fresh)
    return None, True


def _canonical(g, seen, meet, target, backward):
    """Tu dich chon dong nho nhat moi buoc trong cac duong di qua lop gap nhau."""
    reverse = seen[1]
    layer = meet
    for level in range(backward, 0, -1):
        # Danh dau cac nut di duoc tu lop gap nhau va con dung so buoc den dich.
        # Ma am phan biet tung lop; shortest_rows tra lai -1 cho toan bo cac lop khi xong.
        reverse[layer] = -level - 2
        if level == 1:
            break
        after = _neighbors(g.out, layer)
        layer = np.unique(after[reverse[after] == level - 1])
    suffix = [target]
    for level in range(1, backward + 1):
        before = _row_neighbors(g.inn, suffix[-1])
        suffix.append(int(before[reverse[before] == -level - 2][0]))
    # Den lop gap nhau, moi tien nhiem co khoang cach dung tu nguon deu nam tren duong ngan nhat.
    prefix = walk_back(g, seen[0], suffix.pop())
    return prefix + suffix[::-1]


def walk_back(g, dist, target):
    """Duong tu hat den 'target' theo khoang cach 'dist': luon chon tien nhiem co dong nho nhat."""
    path = [target]
    row = target
    while dist[row] > 0:
        before = _row_neighbors(g.inn, row)
        row = int(before[dist[before] == dist[row] - 1][0])   # CSR xep theo dong
        path.append(row)
    return path[::-1]


def components_numpy(g):
    sym = g.sym()
    label = np.arange(g.n, dtype=np.int32)
    has = np.flatnonzero(np.diff(sym.ptr) > 0)
    while True:
        low = np.minimum.reduceat(label[sym.idx], sym.ptr[has]) if len(has) else label[:0]
        better = low < label[has]
        if not better.any():
            return label
        label[has[better]] = low[better]


def pagerank_numpy(g, damping, iterations, tol, tele):
    n = g.n
    out_sum = np.bincount(g.src, g.w.astype(np.float64), minlength=n)
    share = np.where(out_sum[g.src] > 0, g.w / np.where(out_sum[g.src] > 0, out_sum[g.src], 1), 0)
    dangling = g.live & (out_sum == 0)
    rank = tele.copy()
    delta = 0.0
    for done in range(1, iterations + 1):
        pull = np.bincount(g.dst, rank[g.src] * share, minlength=n)
        new = (1 - damping + damping * rank[dangling].sum()) * tele + damping * pull
        delta = float(np.abs(new - rank).sum())
        rank = new
        if delta < tol:
            break
    return rank, done, delta


# ---------------------------------------------------------------- kernel SynBit

BFS_SOURCE = """def bfs(t: index, ptr: i32s, src: i32s, dist: i32s, flag: i32s, level: i32, n: i32, target: i32):
    if t < n:
        if dist[t] == -1:
            e = ptr[t]
            end = ptr[t + 1]
            while e < end:
                if dist[src[e]] == level:
                    dist[t] = level + 1
                    flag[0] = 1
                    if t == target:
                        flag[1] = 1
                    e = end
                else:
                    e += 1
"""
COMPONENT_SOURCE = """def comp(t: index, ptr: i32s, nbr: i32s, cur: i32s, nxt: i32s, flag: i32s, n: i32):
    if t < n:
        best = cur[t]
        e = ptr[t]
        end = ptr[t + 1]
        while e < end:
            v = cur[nbr[e]]
            if v < best:
                best = v
            e += 1
        nxt[t] = best
        if best < cur[t]:
            flag[0] = 1
"""
# PageRank nhieu cot (moi cot mot bo "nhay ve" rieng) giu ca vong lap tren card: rank_step tinh mot
# vong cho moi (nut, cot); rank_fold cong tung khoi nut theo thu tu co dinh (do doi va khoi luong
# nut cut); rank_finish gop cac khoi, cap nhat he so, dem vong va dat co dung. Cot da dung thi cac
# vong sau chi chep lai, nen ket qua giong het luc dung som va khong can chep gi ve CPU moi vong.
# Bo cuc: gia tri cua (nut, cot b) nam o nut * cols + b.
RANK_STEP_SOURCE = """def rank_step(t: index, ptr: i32s, src: i32s, pw: f32s, tele: f32s, cur: f32s, nxt: f32s, coef: f32s, stop: i32s, cols: i32, d: f32):
    node = t // cols
    b = t - node * cols
    if stop[b] != 0:
        nxt[t] = cur[t]
    else:
        s = 0.0
        e = ptr[node]
        end = ptr[node + 1]
        while e < end:
            s += cur[src[e] * cols + b] * pw[e]
            e += 1
        nxt[t] = coef[b] * tele[t] + d * s
"""
# Chia canh cua nut co nhieu canh vao: rank_part tinh tong rieng moi doan canh, rank_join cong cac
# doan theo thu tu (doi cach nhom phep cong, nen chi bat khi nguoi dung yeu cau).
RANK_PART_SOURCE = """def rank_part(t: index, cstart: i32s, src: i32s, pw: f32s, cur: f32s, part: f32s, stop: i32s, cols: i32):
    c = t // cols
    b = t - c * cols
    s = 0.0
    if stop[b] == 0:
        e = cstart[c]
        end = cstart[c + 1]
        while e < end:
            s += cur[src[e] * cols + b] * pw[e]
            e += 1
    part[t] = s
"""
RANK_JOIN_SOURCE = """def rank_join(t: index, cptr: i32s, part: f32s, tele: f32s, cur: f32s, nxt: f32s, coef: f32s, stop: i32s, cols: i32, d: f32):
    node = t // cols
    b = t - node * cols
    if stop[b] != 0:
        nxt[t] = cur[t]
    else:
        s = 0.0
        c = cptr[node]
        end = cptr[node + 1]
        while c < end:
            s += part[c * cols + b]
            c += 1
        nxt[t] = coef[b] * tele[t] + d * s
"""
RANK_FOLD_SOURCE = """def rank_fold(t: index, cur: f32s, nxt: f32s, dang: i32s, part: f32s, lost: f32s, stop: i32s, n: i32, cols: i32, size: i32):
    blk = t // cols
    b = t - blk * cols
    total = 0.0
    mass = 0.0
    if stop[b] == 0:
        i = blk * size
        end = i + size
        if end > n:
            end = n
        while i < end:
            x = nxt[i * cols + b]
            total += abs(x - cur[i * cols + b])
            if dang[i] != 0:
                mass += x
            i += 1
    part[t] = total
    lost[t] = mass
"""
RANK_FINISH_SOURCE = """def rank_finish(t: index, part: f32s, lost: f32s, coef: f32s, stop: i32s, iters: i32s, delta: f32s, blocks: i32, cols: i32, tol: f32, base: f32, d: f32):
    if stop[t] == 0:
        total = 0.0
        mass = 0.0
        k = 0
        while k < blocks:
            total += part[k * cols + t]
            mass += lost[k * cols + t]
            k += 1
        delta[t] = total
        iters[t] += 1
        coef[t] = base + d * mass
        if total < tol:
            stop[t] = 1
"""
_kernels = {}


def kernel(name, source, synbit_path=None):
    if name not in _kernels:
        _kernels[name] = Algorithm(source, synbit_path)
    return _kernels[name]


def bfs_kernel(store, g, source, target, depth, dist=None, level=0):
    """Khoang cach nhu bfs_levels, tinh tren card. dist, level: noi tiep tu ket qua bfs_levels
    da dung giua chung (mac dinh chay tu dau)."""
    compute = store.compute
    ptr = g.state(compute, "inn_ptr", "i32", g.inn.ptr)
    src = g.state(compute, "inn_idx", "i32", g.inn.idx)
    if dist is None:
        dist = np.full(g.n, -1, np.int32)
        dist[source] = 0
    dist = compute.state("i32", max(g.n, 1), dist)
    flag = compute.state("i32", 2)
    program = kernel("bfs", BFS_SOURCE, getattr(compute, "synbit_path", None))
    try:
        for level in range(level, depth):
            flag.write(np.zeros(2, np.int32))
            compute.run_algorithm(program, g.n, [level, g.n, target], [ptr, src, dist, flag],
                                  store.fields, store.alive)
            seen = flag.read()
            if not seen[0] or seen[1]:
                break
        return np.asarray(dist.read()[:g.n]).astype(np.int32)
    finally:
        dist.free()
        flag.free()


def components_kernel(store, g):
    compute = store.compute
    sym = g.sym()
    ptr = g.state(compute, "sym_ptr", "i32", sym.ptr)
    nbr = g.state(compute, "sym_idx", "i32", sym.idx)
    a = compute.state("i32", max(g.n, 1), np.arange(g.n, dtype=np.int32))
    b = compute.state("i32", max(g.n, 1), np.arange(g.n, dtype=np.int32))
    flag = compute.state("i32", 1)
    program = kernel("comp", COMPONENT_SOURCE, getattr(compute, "synbit_path", None))
    try:
        for _ in range(g.n + 1):
            flag.write(np.zeros(1, np.int32))
            compute.run_algorithm(program, g.n, [g.n], [ptr, nbr, a, b, flag], store.fields,
                                  store.alive)
            a, b = b, a
            if not flag.read()[0]:
                break
        return np.asarray(a.read()[:g.n]).astype(np.int32)
    finally:
        a.free()
        b.free()
        flag.free()


def hub_chunks(ptr, limit):
    """Chia danh sach canh vao cua moi nut thanh doan <= limit canh: (cptr [n+1], cstart [C+1])."""
    degree = np.diff(ptr).astype(np.int64)
    count = -(-degree // limit)
    cptr = np.zeros(len(degree) + 1, np.int64)
    np.cumsum(count, out=cptr[1:])
    node = np.repeat(np.arange(len(degree)), count)
    first = np.arange(int(cptr[-1])) - cptr[node]
    cstart = np.zeros(int(cptr[-1]) + 1, np.int64)
    cstart[:-1] = ptr[node].astype(np.int64) + first * limit
    cstart[-1] = ptr[-1]
    return cptr.astype(np.int32), cstart.astype(np.int32)


def pagerank_numpy_many(g, damping, iterations, tol, tele):
    """tele [n, cols] -> (rank [n, cols], iters [cols], delta [cols]) bang ban chuan tung cot."""
    ranks, iters, deltas = [], [], []
    for column in range(tele.shape[1]):
        rank, done, delta = pagerank_numpy(g, damping, iterations, tol, tele[:, column])
        ranks.append(rank)
        iters.append(done)
        deltas.append(delta)
    return np.stack(ranks, axis=1), np.asarray(iters), np.asarray(deltas)


def pagerank_kernel_many(store, g, damping, iterations, tol, tele, split=None, check_every=4):
    """PageRank cho nhieu bo 'nhay ve' cung luc tren card (hoac bo chay CPU cua SynBit). tele
    [n, cols] float; moi cot tong 1. Mot lan doc canh phuc vu moi cot. split: None, hoac so canh
    toi da moi doan de chia canh cua nut co nhieu canh vao cho nhieu luong (doi thu tu cong, ket
    qua lech o bit cuoi so voi khong chia, nhung card va bo chay CPU van giong het nhau).
    Tra ve (rank [n, cols] float32, iters [cols], delta [cols])."""
    compute = store.compute
    n, cols = tele.shape
    if n * cols > 2 ** 31 - 1:
        raise ValueError("n * cols must fit 31 bits")
    inn = g.inn

    def out_sum():
        return g.host("rank_out_sum", lambda: np.bincount(
            g.src, g.w.astype(np.float64), minlength=n).astype(np.float32))

    def weights_of():
        total = out_sum()[inn.idx]
        return np.where(total > 0, inn.w / np.where(total > 0, total, 1), 0).astype(np.float32)
    path = getattr(compute, "synbit_path", None)
    ptr = g.state(compute, "inn_ptr", "i32", inn.ptr)
    src = g.state(compute, "inn_idx", "i32", inn.idx)
    weights = g.lazy_state(compute, "rank_pw", "f32", weights_of)
    dangling = g.host("rank_dangling", lambda: g.live & (out_sum() == 0))
    dang = g.lazy_state(compute, "rank_dang", "i32", lambda: dangling.astype(np.int32))
    teleport = np.ascontiguousarray(tele, np.float32)
    size = max(32, int(np.ceil(np.sqrt(n))))
    blocks = -(-n // size)
    base = float(np.float32(1 - damping))
    d32 = np.float32(damping)
    coef0 = (np.float32(base) + d32 * (teleport * dangling[:, None]).sum(axis=0, dtype=np.float32)
             ).astype(np.float32)
    own = []

    def new(kind, count, initial=None):
        state = compute.state(kind, max(count, 1), initial)
        own.append(state)
        return state
    tele_state = new("f32", n * cols, teleport.reshape(-1))
    cur = new("f32", n * cols, teleport.reshape(-1))
    nxt = new("f32", n * cols)
    coef = new("f32", cols, coef0)
    stop = new("i32", cols)
    iters = new("i32", cols)
    delta = new("f32", cols)
    part = new("f32", blocks * cols)
    lost = new("f32", blocks * cols)
    if split:
        cptr_h, cstart_h = hub_chunks(inn.ptr, int(split))
        cptr = new("i32", len(cptr_h), cptr_h)
        cstart = new("i32", len(cstart_h), cstart_h)
        chunks = len(cstart_h) - 1
        chunk_part = new("f32", max(chunks * cols, 1))
    program = {name: kernel(name, source, path) for name, source in (
        ("rank_step", RANK_STEP_SOURCE), ("rank_part", RANK_PART_SOURCE),
        ("rank_join", RANK_JOIN_SOURCE), ("rank_fold", RANK_FOLD_SOURCE),
        ("rank_finish", RANK_FINISH_SOURCE))}
    run = compute.run_algorithm
    try:
        for step in range(1, iterations + 1):
            if split:
                if chunks:
                    run(program["rank_part"], chunks * cols, [cols],
                        [cstart, src, weights, cur, chunk_part, stop], store.fields, store.alive)
                run(program["rank_join"], n * cols, [cols, float(damping)],
                    [cptr, chunk_part, tele_state, cur, nxt, coef, stop], store.fields, store.alive)
            else:
                run(program["rank_step"], n * cols, [cols, float(damping)],
                    [ptr, src, weights, tele_state, cur, nxt, coef, stop], store.fields, store.alive)
            run(program["rank_fold"], blocks * cols, [n, cols, size],
                [cur, nxt, dang, part, lost, stop], store.fields, store.alive)
            run(program["rank_finish"], cols, [blocks, cols, float(tol), base, float(damping)],
                [part, lost, coef, stop, iters, delta], store.fields, store.alive)
            cur, nxt = nxt, cur
            if step % check_every == 0 and stop.read().all():
                break
        rank = np.asarray(cur.read()[:n * cols], np.float32).reshape(n, cols)
        return rank, iters.read().astype(np.int64), delta.read().astype(np.float64)
    finally:
        for state in own:
            state.free()


def pagerank_kernel(store, g, damping, iterations, tol, tele):
    rank, done, delta = pagerank_kernel_many(store, g, damping, iterations, tol,
                                             np.asarray(tele, np.float64)[:, None])
    return rank[:, 0], int(done[0]), float(delta[0])
