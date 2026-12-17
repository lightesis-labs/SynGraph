"""Chia do thi thanh nhom (cong dong) theo modularity, kieu Louvain song song.

Moi luot, mot nua so nut (chon gia ngau nhien, co dinh) cung tinh nen chuyen sang nhom lang gieng
nao, roi chuyen cung luc; chi mot nua de hai nut khoi doi cho qua lai mai. Luot nao lam modularity
khong tang du vai lan thi dung, giu cach chia tot nhat. Sau do gom moi nhom thanh mot nut va lam
tiep (nhieu tang). Cuoi cung tach nhom khong lien thong (dieu Louvain thuong khong dam bao).

Trong so lam tron thanh so nguyen (x 1024) nen tong trong so chinh xac, va ca ban NumPy lan kernel
tinh do loi bang cung cac phep float32 theo cung thu tu: hai duong cho ket qua giong het.
"""
import numpy as np

from .algorithm import Algorithm

SCALE = 1024            # trong so canh -> so nguyen
MAX_SWEEPS = 40         # moi tang
PATIENCE = 4            # so luot lien tiep modularity khong tang thi dung
MIN_GAIN = 1e-6
HUB = 512               # nut nhieu canh hon tinh tren may chu (kernel ton binh phuong so canh)
WIDE = 64               # tang co nut (khong qua WIDE_HUB) nhieu canh hon thi tinh song song theo canh
WIDE_HUB = 4096         # gioi han cua cach song song theo canh (moi luong mot canh, tong binh phuong)
KERNEL_EDGES = 20_000   # tinh ca hai chieu; it hon thi NumPy nhanh hon phi goi card (results/ai_ops.md)

# stats: bac tung nut, tong bac tung nhom, roi 1/0 nut co duoc chuyen luot nay khong (3n so;
# ngon ngu kernel nhan toi da 8 mang).
# Moi luong mot nut: thu tung nhom lang gieng (moi nhom mot lan), giu nhom cho do loi lon nhat.
MOVE_SOURCE = """def move(t: index, ptr: i32s, nbr: i32s, w: i32s, comm: i32s, stats: f32s, size: i32s, out: i32s, m2: f32, limit: i32, n: i32):
    own = comm[t]
    out[t] = own
    if stats[2 * n + t] == 0.0:
        return
    first = ptr[t]
    end = ptr[t + 1]
    if end - first > limit:
        out[t] = -1
        return
    kt = stats[t]
    inside = 0
    e = first
    while e < end:
        if comm[nbr[e]] == own:
            inside += w[e]
        e += 1
    stay = f32(inside) - kt * (stats[n + own] - kt) / m2
    best = stay
    pick = own
    e = first
    while e < end:
        c = comm[nbr[e]]
        if c != own:
            a = first
            while a < e:
                if comm[nbr[a]] == c:
                    break
                a += 1
            if a == e:
                total = w[e]
                a += 1
                while a < end:
                    if comm[nbr[a]] == c:
                        total += w[a]
                    a += 1
                gain = f32(total) - kt * stats[n + c] / m2
                if gain > best or (gain == best and pick != own and c < pick):
                    best = gain
                    pick = c
        e += 1
    if pick != own:
        if size[own] == 1 and size[pick] == 1 and pick > own:
            pick = own
    out[t] = pick
"""

# Tong trong so canh cua moi nut toi lang gieng cung nhom (tu so cua modularity).
INSIDE_SOURCE = """def inside(t: index, ptr: i32s, nbr: i32s, w: i32s, comm: i32s, out: i32s):
    own = comm[t]
    total = 0
    e = ptr[t]
    end = ptr[t + 1]
    while e < end:
        if comm[nbr[e]] == own:
            total += w[e]
        e += 1
    out[t] = total
"""
# Mot luot lan nhan thanh phan lien thong: nho nhat trong nhan cua minh va lang gieng cung nhom.
SPREAD_SOURCE = """def spread(t: index, ptr: i32s, nbr: i32s, comm: i32s, label: i32s, out: i32s):
    own = comm[t]
    low = label[t]
    e = ptr[t]
    end = ptr[t + 1]
    while e < end:
        v = nbr[e]
        if comm[v] == own:
            if label[v] < low:
                low = label[v]
        e += 1
    out[t] = low
"""
# Tang co nut nhieu lang gieng: MOVE tinh tuan tu binh phuong so canh trong mot luong nen card
# ranh. Thay bang hai buoc song song theo canh. RATE: moi luong mot canh, neu la canh dau tien toi
# nhom c cua nut thi tinh tong trong so toi c va do loi (cung bieu thuc float32 voi MOVE);
# cand = c, hoac -2 neu c la nhom cua chinh nut (khi do gain la "o lai"), -1 neu bo qua.
# stats: bac tung nut, tong bac tung nhom, roi 1/0 nut co duoc chuyen luot nay khong.
RATE_SOURCE = """def rate(t: index, owner: i32s, ptr: i32s, nbr: i32s, w: i32s, comm: i32s, stats: f32s, gain: f32s, cand: i32s, m2: f32, limit: i32, n: i32):
    cand[t] = -1
    gain[t] = 0.0
    u = owner[t]
    if stats[2 * n + u] == 0.0:
        return
    first = ptr[u]
    end = ptr[u + 1]
    if end - first > limit:
        return
    own = comm[u]
    c = comm[nbr[t]]
    a = first
    while a < t:
        if comm[nbr[a]] == c:
            break
        a += 1
    if a < t:
        return
    total = w[t]
    a = t + 1
    while a < end:
        if comm[nbr[a]] == c:
            total += w[a]
        a += 1
    kt = stats[u]
    if c == own:
        gain[t] = f32(total) - kt * (stats[n + own] - kt) / m2
        cand[t] = -2
    else:
        gain[t] = f32(total) - kt * stats[n + c] / m2
        cand[t] = c
"""
# CHOOSE: moi luong mot nut, chon nhom tot nhat trong cac canh RATE da danh dau (cung luat voi MOVE).
CHOOSE_SOURCE = """def choose(t: index, ptr: i32s, comm: i32s, stats: f32s, size: i32s, gain: f32s, cand: i32s, out: i32s, m2: f32, limit: i32, n: i32):
    own = comm[t]
    out[t] = own
    if stats[2 * n + t] == 0.0:
        return
    first = ptr[t]
    end = ptr[t + 1]
    if end - first > limit:
        out[t] = -1
        return
    kt = stats[t]
    stay = 0.0 - kt * (stats[n + own] - kt) / m2
    e = first
    while e < end:
        if cand[e] == -2:
            stay = gain[e]
        e += 1
    best = stay
    pick = own
    e = first
    while e < end:
        c = cand[e]
        if c >= 0:
            g = gain[e]
            if g > best or (g == best and pick != own and c < pick):
                best = g
                pick = c
        e += 1
    if pick != own:
        if size[own] == 1 and size[pick] == 1 and pick > own:
            pick = own
    out[t] = pick
"""
# Kernel dung so nguyen 32 bit va co ngan sach vong lap moi luong: tang nao co nut vuot hai gioi
# han nay thi tinh bang NumPy.
MAX_WEIGHT = 2 ** 31            # tong trong so cua mot nut
MAX_NEIGHBOURS = 1 << 22        # so lang gieng cua mot nut
_kernels = {}


def _kernel(compute, name, source):
    if name not in _kernels:
        _kernels[name] = Algorithm(source, getattr(compute, "synbit_path", None))
    return _kernels[name]


def _ranks(labels, n):
    """np.unique(labels, return_inverse=True)[1] cho nhan trong [0, n), khong phai sap xep."""
    present = np.zeros(n, bool)
    present[labels] = True
    return (np.cumsum(present) - 1)[labels]


class Level:
    """Do thi vo huong co trong so nguyen cua mot tang: ptr/nbr/w (khong co canh tu noi), loop[t] =
    trong so tu noi (tinh ca hai chieu), degree[t] = tong trong so ke ca tu noi."""

    def __init__(self, n, owner, other, weight):
        """owner/other/weight: moi canh theo ca hai chieu, trong so nguyen >= 0; canh trung duoc
        cong lai."""
        key, total = _merge(n, owner.astype(np.int64) * n + other, weight.astype(np.int64))
        owner, other = np.divmod(key, n)
        loops = owner == other
        self.n = n
        self.loop = np.bincount(owner[loops], total[loops], minlength=n).astype(np.int64)
        self.owner, self.nbr, self.w = owner[~loops], other[~loops], total[~loops]
        self.ptr = np.zeros(n + 1, np.int64)
        np.cumsum(np.bincount(self.owner, minlength=n), out=self.ptr[1:])
        self.degree = np.bincount(self.owner, self.w, minlength=n).astype(np.int64) + self.loop

    def fits_kernel(self):
        return (not self.n or (self.degree.max() < MAX_WEIGHT
                               and np.diff(self.ptr).max() < MAX_NEIGHBOURS))

    def of_owner(self, values):
        """values[self.owner]; canh da xep theo nut nen lap lai nhanh hon nhieu so voi gom."""
        return np.repeat(values, np.diff(self.ptr))


def _merge(n, key, weight):
    """(cac khoa khac nhau tang dan, tong trong so tung khoa). Khi khoa va trong so vua mot so 63
    bit thi sap thang gia tri (nhanh hon nhieu so voi sap chi so)."""
    if not len(key):
        return key, weight
    shift = int(weight.max()).bit_length()
    if (int(n) * int(n)) << shift < 2 ** 63:
        packed = key << shift
        packed |= weight
        packed.sort()
        key, weight = packed >> shift, packed & ((1 << shift) - 1)
    else:
        order = np.argsort(key, kind="stable")
        key, weight = key[order], weight[order]
    starts = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
    return key[starts], np.add.reduceat(weight, starts)


def modularity(level, comm, total, resolution, inside=None, sums=None):
    """total = tong bac moi tang (2m). Tinh tren so nguyen roi moi chia. inside: tong trong so
    canh trong nhom (khong ke tu noi), sums: tong bac tung nhom, neu noi goi da tinh."""
    if inside is None:
        inside = int(level.w[level.of_owner(comm) == comm[level.nbr]].sum())
    inside += int(level.loop.sum())
    if sums is None:
        sums = _sums(level, comm)
    degrees = sums / total
    return inside / total - resolution * float(np.dot(degrees, degrees))


def _sums(level, comm):
    """Tong bac tung nhom (float64, dung cho ca modularity lan tot cua luot sau)."""
    return np.bincount(comm, level.degree, minlength=level.n)


def _moves(level, comm, rows, degree, tot, size, m2):
    """Nhom moi cua cac nut 'rows' (NumPy, cung phep tinh voi MOVE_SOURCE)."""
    n = level.n
    counts = level.ptr[rows + 1] - level.ptr[rows]
    offsets = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    edges = np.repeat(level.ptr[rows] - offsets, counts) + np.arange(counts.sum())
    slot = np.repeat(np.arange(len(rows), dtype=np.int64), counts)
    keys, place = np.unique(slot * n + comm[level.nbr[edges]], return_inverse=True)
    toward = np.bincount(place, level.w[edges], minlength=len(keys)).astype(np.int64)
    slot, target = np.divmod(keys, n)
    own = comm[rows]
    kt = degree[rows]
    stays = target == own[slot]
    inside = np.zeros(len(rows), np.int64)
    inside[slot[stays]] = toward[stays]
    stay = inside.astype(np.float32) - kt * (tot[own] - kt) / m2
    slot, target, toward = slot[~stays], target[~stays], toward[~stays]
    gain = toward.astype(np.float32) - kt[slot] * tot[target] / m2
    pick = own.copy()
    if len(slot):
        order = np.lexsort((target, -gain, slot))       # moi nut: loi nhat, bang thi nhom nho
        first = order[np.concatenate(([True], slot[order][1:] != slot[order][:-1]))]
        first = first[gain[first] > stay[slot[first]]]
        pick[slot[first]] = target[first]
    swap = (pick != own) & (size[own] == 1) & (size[pick] == 1) & (pick > own)
    pick[swap] = own[swap]
    return pick


class _OnCard:
    """Mot tang nam tren card: cau truc do thi nap mot lan; nhom hien tai cua tung nut chi nap lai
    khi may chu da sua (nut qua lon). wide: dung RATE + CHOOSE (song song theo canh) thay MOVE."""

    def __init__(self, store, level, wide):
        self.store, self.compute, self.level, self.wide = store, store.compute, level, wide
        self.states, self.loaded = [], None
        n, edges = level.n, max(len(level.nbr), 1)
        try:
            self.ptr = self._held("i32", n + 1, level.ptr)
            self.nbr = self._held("i32", edges, level.nbr)
            self.w = self._held("i32", edges, level.w)
            if wide:
                self.owner = self._held("i32", edges, level.owner)
                self.gain = self._held("f32", edges)
                self.cand = self._held("i32", edges)
            self.stats = self._held("f32", 3 * n)
            self.comm, self.size, self.out = (self._held("i32", n) for _ in range(3))
        except BaseException:
            self.free()
            raise

    def _held(self, kind, size, values=None):
        state = self.compute.state(kind, size, values.astype(np.int32)
                                   if values is not None and len(values) else None)
        self.states.append(state)
        return state

    def free(self):
        for state in self.states:
            state.free()
        self.states = []

    def _run(self, name, source, threads, scalars, arrays):
        self.compute.run_algorithm(_kernel(self.compute, name, source), threads, scalars, arrays,
                                   self.store.fields, self.store.alive)

    def _load(self, comm):
        if self.loaded is not comm:
            self.comm.write(comm.astype(np.int32))
            self.loaded = comm

    def move(self, comm, active, degree, tot, size, m2):
        """Nhom moi cua tung nut; -1 o nut qua lon (may chu tinh)."""
        n = self.level.n
        self._load(comm)
        self.stats.write(np.concatenate((degree, tot, active.astype(np.float32))))
        self.size.write(size.astype(np.int32))
        if self.wide:
            self._run("rate", RATE_SOURCE, max(len(self.level.nbr), 1), [float(m2), WIDE_HUB, n],
                      [self.owner, self.ptr, self.nbr, self.w, self.comm, self.stats, self.gain,
                       self.cand])
            self._run("choose", CHOOSE_SOURCE, n, [float(m2), WIDE_HUB, n],
                      [self.ptr, self.comm, self.stats, self.size, self.gain, self.cand, self.out])
        else:
            self._run("move", MOVE_SOURCE, n, [float(m2), HUB, n],
                      [self.ptr, self.nbr, self.w, self.comm, self.stats, self.size, self.out])
        pick = self.out.read()[:n].astype(np.int64)
        return pick

    def settled(self, pick, fixed):
        """pick la nhom moi; fixed: may chu da sua vai nut nen ban tren card (out) da cu."""
        if not fixed:
            self.comm, self.out = self.out, self.comm
            self.loaded = pick

    def inside(self, comm):
        self._load(comm)
        self._run("inside", INSIDE_SOURCE, self.level.n, [],
                  [self.ptr, self.nbr, self.w, self.comm, self.out])
        return int(self.out.read()[:self.level.n].sum(dtype=np.int64))


def one_level(level, total, resolution, engine="numpy", store=None):
    """Cach chia tot nhat tim duoc o mot tang: (nhom cua tung nut, modularity)."""
    n = level.n
    comm = np.arange(n, dtype=np.int64)
    degree = level.degree.astype(np.float32)
    m2 = np.float32(total / resolution)
    sums = _sums(level, comm)
    # Moi nut mot nhom va khong co canh tu noi trong w: tong trong so canh trong nhom la 0.
    best, best_q = comm.copy(), modularity(level, comm, total, resolution, 0, sums)
    card = None
    if engine == "kernel":
        counts = np.diff(level.ptr)
        small = counts[counts <= WIDE_HUB]
        card = _OnCard(store, level, bool(len(small)) and int(small.max()) > WIDE)
    try:
        stale = 0
        nodes = np.arange(n, dtype=np.uint32)
        for sweep in range(MAX_SWEEPS):
            # Nua so nut moi luot: bam (so nut, luot) thanh mot bit; hai luot lien tiep dung chung.
            if sweep % 2 == 0:
                mixed = (nodes + np.uint32(sweep // 2 * 0x9E3779B9 & 0xFFFFFFFF)) * np.uint32(0x85EBCA6B)
                bit = (mixed >> np.uint32(16)) & np.uint32(1)
            active = bit == np.uint32(sweep % 2)
            tot = sums.astype(np.float32)
            size = np.bincount(comm, minlength=n)
            if card is not None:
                pick = card.move(comm, active, degree, tot, size, m2)
                hubs = np.flatnonzero(pick < 0)
                if len(hubs):
                    pick[hubs] = _moves(level, comm, hubs, degree, tot, size, m2)
                card.settled(pick, bool(len(hubs)))
            else:
                pick = comm.copy()
                rows = np.flatnonzero(active)
                pick[rows] = _moves(level, comm, rows, degree, tot, size, m2)
            comm = pick
            sums = _sums(level, comm)
            inside = card.inside(comm) if card is not None else None
            q = modularity(level, comm, total, resolution, inside, sums)
            if q > best_q + MIN_GAIN:
                best, best_q, stale = comm.copy(), q, 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
    finally:
        if card is not None:
            card.free()
    return best, best_q


def louvain(n, src, dst, weight, resolution=1.0, engine="numpy", store=None,
            kernel_edges=KERNEL_EDGES):
    """src/dst/weight: canh co huong (moi canh mot lan). Tra ve (nhom [n] danh so 0.. theo nut nho
    nhat, modularity, so tang, co tang nao chay kernel khong). engine="kernel": cac tang co tu kernel_edges canh (tinh ca hai
    chieu) chay bang kernel tren noi tinh cua 'store'."""
    quantized = np.maximum(np.rint(weight.astype(np.float64) * SCALE), 1)
    level = Level(n, np.concatenate((src, dst)), np.concatenate((dst, src)),
                  np.concatenate((quantized, quantized)))
    total = int(level.degree.sum())
    mapping = np.arange(n, dtype=np.int64)      # nut goc -> nut cua tang hien tai
    if not total:
        return mapping.astype(np.int32), 0.0, 0, False
    base, levels, score = level, 0, modularity(level, mapping, total, resolution, 0)
    on_card = False
    while True:
        use = "numpy"
        if engine == "kernel" and len(level.nbr) >= kernel_edges and level.fits_kernel():
            use = "kernel"
        on_card |= use == "kernel"
        comm, q = one_level(level, total, resolution, use, store)
        if q <= score + MIN_GAIN:
            break
        score, levels = q, levels + 1
        comm = _ranks(comm, level.n)
        mapping = comm[mapping]
        count = int(comm.max()) + 1
        if count == level.n:
            break
        owner = np.concatenate((level.of_owner(comm), comm))
        other = np.concatenate((comm[level.nbr], comm))
        level = Level(count, owner, other, np.concatenate((level.w, level.loop)))
    spread_on = None
    if engine == "kernel" and len(base.nbr) >= kernel_edges and base.fits_kernel():
        spread_on = store
    labels = _connected(base, mapping, spread_on)
    return (labels.astype(np.int32), float(modularity(base, labels, total, resolution)), levels,
            on_card)


def _connected(level, comm, store=None):
    """Tach moi nhom thanh cac phan lien thong; nhan = so thu tu theo nut nho nhat cua phan.
    store: lan nhan bang kernel tren noi tinh cua no (cung ket qua voi NumPy)."""
    n, states = level.n, []
    if store is None:
        inside = level.of_owner(comm) == comm[level.nbr]
        owner, other = level.owner[inside], level.nbr[inside]
    else:
        compute = store.compute
        edges = max(len(level.nbr), 1)
        for size, values in ((n + 1, level.ptr), (edges, level.nbr), (n, comm)):
            states.append(compute.state("i32", size, values.astype(np.int32) if len(values)
                                        else None))
        states += [compute.state("i32", n) for _ in range(2)]
    label = np.arange(n, dtype=np.int64)
    try:
        while True:
            if store is None:
                low = label.copy()
                np.minimum.at(low, owner, label[other])
            else:
                ptr, nbr, held_comm, held_label, out = states
                held_label.write(label.astype(np.int32))
                store.compute.run_algorithm(
                    _kernel(store.compute, "spread", SPREAD_SOURCE), n, [],
                    [ptr, nbr, held_comm, held_label, out], store.fields, store.alive)
                low = np.asarray(out.read()[:n]).view(np.int32).astype(np.int64)
            while True:             # nhay con tro: hoi tu sau so luot logarit
                jumped = low[low]
                if np.array_equal(jumped, low):
                    break
                low = jumped
            if np.array_equal(low, label):
                break
            label = low
    finally:
        for state in states:
            state.free()
    return _ranks(label, n)
