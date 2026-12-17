"""Duyet nhieu buoc cho ca lo cau hoi ngay tren card: moi cau mot luong chay het cac buoc roi moi
tra ket qua ve. Bang canh, lien ket va mat na loc nam san tren card.

Ket qua giong het traverse() tung bit. Diem tren CPU la so thuc 64 bit con Synbit chi co 32 bit,
nen phep nhan 64 bit (lam tron ve so chan) duoc viet lai bang so nguyen.

Danh sach bi cat ma loc xong con thieu: cau hoi dung lai o buoc do va bao cac (quan he, ban ghi)
con thieu; may chu tinh ca lo danh sach do mot lan ngay tren card (diem + chon k muc), dat vao
bang va, roi chay tiep cac cau dang do. Bang va giu lai cho cac lan sau voi cung bo loc.

Cau nao card khong lam duoc y het (diem ra ngoai mien so chuan) thi tra ve None de chay tren CPU.
"""
import numpy as np

NONE = 0xFFFFFFFF
BUDGET = 8_000_000      # so vong lap uoc tinh toi da moi cau; Synbit chan o 16 trieu


def _multiply(name, result):
    """Ham phu: nhan hai so float64 duong chuan, cho dua theo (nua cao, nua thap); tra ve mot nua
    cua tich, 'hi' = 0xFFFFFFFF neu tich ra ngoai mien so chuan."""
    limbs = ["    a0 = al & u32(65535)\n    a1 = al >> u32(16)\n",
             "    mh = (ah & u32(1048575)) | u32(1048576)\n",
             "    a2 = mh & u32(65535)\n    a3 = mh >> u32(16)\n",
             "    b0 = bl & u32(65535)\n    b1 = bl >> u32(16)\n",
             "    nh = (bh & u32(1048575)) | u32(1048576)\n",
             "    b2 = nh & u32(65535)\n    b3 = nh >> u32(16)\n"]
    columns = [f"    c{k} = u32(0)\n" for k in range(8)]
    for i in range(4):
        for j in range(4):
            columns.append(f"    p = a{i} * b{j}\n    c{i + j} += p & u32(65535)\n"
                           f"    c{i + j + 1} += p >> u32(16)\n")
    carries = [f"    c{k + 1} += c{k} >> u32(16)\n    c{k} = c{k} & u32(65535)\n" for k in range(7)]
    return (f"def {name}(ah: u32, al: u32, bh: u32, bl: u32) -> u32:\n"
            + "".join(limbs + columns + carries)
            + """    top = (c6 >> u32(9)) & u32(1)
    drop = u32(4) + top
    lo = (c3 >> drop) | (c4 << (u32(16) - drop)) | (c5 << (u32(32) - drop))
    hi = (c5 >> drop) | (c6 << (u32(16) - drop)) | (c7 << (u32(32) - drop))
    guard = (c3 >> (drop - u32(1))) & u32(1)
    below = c3 & ((u32(1) << (drop - u32(1))) - u32(1))
    if guard != u32(0) and ((c0 | c1 | c2 | below) != u32(0) or (lo & u32(1)) != u32(0)):
        lo += u32(1)
        if lo == u32(0):
            hi += u32(1)
    exponent = i32(ah >> u32(20)) + i32(bh >> u32(20)) - 1023 + i32(top)
    if (hi >> u32(21)) != u32(0):
        hi = u32(1048576)
        lo = u32(0)
        exponent += 1
    if exponent < 1 or exponent > 2046:
        return u32(4294967295)
"""
            + f"    return {result}\n")


# meta: [K, cap, relations, so quan he di, H, log2 H, hops, beam, moi nut, so ket qua, P, S,
#        co duong di, decay_hi, decay_lo, floor_hi, floor_lo, so cot lien ket, so o moi cau tra loi,
#        so dong, cac ma quan he...]
# edges: [offset lien ket (cot x (dong + 1))..., dich..., do manh thap..., do manh cao...]
# patch: [so o bang bam (0 = chua co), dich, (khoa + 1, cho chua)..., moi danh sach: ids, sims]
_HEADER = 20

_WALK = """def walk(t: index, graph: u32s, meta: u32s, edges: u32s, allowed: u32s, seeds: u32s, work: u32s, out: u32s, patch: u32s) -> u32:
    k = i32(meta[0])
    cap = i32(meta[1])
    relations = i32(meta[2])
    nkinds = i32(meta[3])
    size = i32(meta[4])
    shift = u32(32) - meta[5]
    hops = i32(meta[6])
    beam = i32(meta[7])
    per_node = i32(meta[8])
    wanted = i32(meta[9])
    most = i32(meta[10])
    start = i32(meta[11])
    with_paths = i32(meta[12])
    dh = meta[13]
    dl = meta[14]
    fh = meta[15]
    fl = meta[16]
    linked = i32(meta[17])
    stride = i32(meta[18])
    rows = i32(meta[19])
    b = i32(len(seeds)) // (1 + 3 * start)
    codes = 20
    targets = linked * (rows + 1)
    links = (i32(len(edges)) - targets) // 3
    low = targets + links
    high = low + links
    psize = i32(patch[0])
    pshift = patch[1]
    width = per_node
    sims_at = relations * cap * k
    cut_at = sims_at * 2
    # vung lam viec cua cau nay, xen ke giua cac cau: o w nam tai w * b + t
    table_at = 0
    parent_at = size * 8
    new_at = parent_at + most * 3
    best_at = new_at + most * nkinds * per_node
    seed_at = t * (1 + 3 * start)
    count = i32(seeds[seed_at])
    status = u32(0)
    n = 0
    while n < count:
        node = seeds[seed_at + 1 + 3 * n]
        work[(parent_at + 3 * n) * b + t] = node
        work[(parent_at + 3 * n + 1) * b + t] = seeds[seed_at + 2 + 3 * n]
        work[(parent_at + 3 * n + 2) * b + t] = seeds[seed_at + 3 + 3 * n]
        slot = i32((node * u32(2654435761)) >> shift)
        while work[(table_at + slot * 8) * b + t] != u32(0):
            slot = (slot + 1) % size
        work[(table_at + slot * 8) * b + t] = node + u32(1)
        n += 1
    found = 0
    needed = 0
    answer = t * stride
    hop = 1
    while hop <= hops and count > 0 and status == u32(0) and needed == 0:
        fresh = 0
        p = 0
        while p < count and status == u32(0):
            node = work[(parent_at + 3 * p) * b + t]
            sh = work[(parent_at + 3 * p + 1) * b + t]
            sl = work[(parent_at + 3 * p + 2) * b + t]
            kind = 0
            while kind < nkinds and status == u32(0):
                code = i32(meta[codes + kind])
                j = 0
                stop = k
                patched = 0
                if code < 0:
                    column = (-code - 1) * (rows + 1) + i32(node)
                    j = i32(edges[column])
                    stop = i32(edges[column + 1])
                elif psize > 0:
                    wanted_key = u32(code * cap) + node + u32(1)
                    slot = i32((wanted_key * u32(2654435761)) >> pshift)
                    while patch[2 + 2 * slot] != u32(0):
                        if patch[2 + 2 * slot] == wanted_key:
                            patched = i32(patch[3 + 2 * slot])
                            stop = width
                            break
                        slot = (slot + 1) % psize
                got = 0
                while j < stop and got < per_node and status == u32(0):
                    other = u32(4294967295)
                    wh = u32(0)
                    wl = u32(0)
                    if code >= 0:
                        bits = u32(0)
                        if patched == 0:
                            at = (code * cap + i32(node)) * k + j
                            other = graph[at]
                            bits = graph[sims_at + at]
                        else:
                            other = patch[patched + j]
                            bits = patch[patched + width + j]
                        e = bits >> u32(23)
                        if other != u32(4294967295):
                            if e == u32(0) or e >= u32(255):
                                status = u32(1)
                            wh = ((e + u32(896)) << u32(20)) | ((bits & u32(8388607)) >> u32(3))
                            wl = bits << u32(29)
                    else:
                        other = edges[targets + j]
                        wl = edges[low + j]
                        wh = edges[high + j]
                    j += 1
                    if other == u32(4294967295):
                        continue
                    if allowed[i32(other)] == u32(0):
                        continue
                    if wh < fh or (wh == fh and wl < fl):
                        continue
                    got += 1
                    ph = product_hi(sh, sl, wh, wl)
                    pl = product_lo(sh, sl, wh, wl)
                    vh = product_hi(ph, pl, dh, dl)
                    vl = product_lo(ph, pl, dh, dl)
                    if ph == u32(4294967295) or vh == u32(4294967295):
                        status = u32(1)
                        continue
                    slot = i32((other * u32(2654435761)) >> shift)
                    key = work[(table_at + slot * 8) * b + t]
                    while key != u32(0) and key != other + u32(1):
                        slot = (slot + 1) % size
                        key = work[(table_at + slot * 8) * b + t]
                    entry = table_at + slot * 8
                    better = False
                    if key == u32(0):
                        work[entry * b + t] = other + u32(1)
                        work[(entry + 1) * b + t] = u32(hop)
                        work[(new_at + fresh) * b + t] = u32(slot)
                        fresh += 1
                        better = True
                    elif work[(entry + 1) * b + t] == u32(hop):
                        oh = work[(entry + 2) * b + t]
                        better = vh > oh or (vh == oh and vl > work[(entry + 3) * b + t])
                    if better:
                        work[(entry + 2) * b + t] = vh
                        work[(entry + 3) * b + t] = vl
                        work[(entry + 4) * b + t] = node
                        work[(entry + 5) * b + t] = u32(kind)
                        work[(entry + 6) * b + t] = wh
                        work[(entry + 7) * b + t] = wl
                if code >= 0 and patched == 0 and got < per_node and status == u32(0):
                    if graph[cut_at + code * cap + i32(node)] != u32(0):
                        bits = graph[sims_at + (code * cap + i32(node)) * k + k - 1]
                        wh = (((bits >> u32(23)) + u32(896)) << u32(20)) | ((bits & u32(8388607)) >> u32(3))
                        wl = bits << u32(29)
                        if wh > fh or (wh == fh and wl >= fl):
                            out[answer + 1 + needed] = u32(code * cap) + node
                            needed += 1
                kind += 1
            p += 1
        # chon 'beam' nut moi tot nhat lam cha, va gop vao danh sach ket qua
        count = 0
        m = 0
        while m < fresh:
            entry = table_at + i32(work[(new_at + m) * b + t]) * 8
            node = work[entry * b + t] - u32(1)
            vh = work[(entry + 2) * b + t]
            vl = work[(entry + 3) * b + t]
            at = count
            while at > 0:
                oh = work[(parent_at + 3 * (at - 1) + 1) * b + t]
                ol = work[(parent_at + 3 * (at - 1) + 2) * b + t]
                on = work[(parent_at + 3 * (at - 1)) * b + t]
                if not (vh > oh or (vh == oh and (vl > ol or (vl == ol and node < on)))):
                    break
                if at < beam:
                    work[(parent_at + 3 * at) * b + t] = on
                    work[(parent_at + 3 * at + 1) * b + t] = oh
                    work[(parent_at + 3 * at + 2) * b + t] = ol
                at -= 1
            if at < beam:
                work[(parent_at + 3 * at) * b + t] = node
                work[(parent_at + 3 * at + 1) * b + t] = vh
                work[(parent_at + 3 * at + 2) * b + t] = vl
                count = min(count + 1, beam)
            at = found
            while at > 0:
                oh = work[(best_at + 3 * (at - 1) + 1) * b + t]
                ol = work[(best_at + 3 * (at - 1) + 2) * b + t]
                on = work[(best_at + 3 * (at - 1)) * b + t]
                if not (vh > oh or (vh == oh and (vl > ol or (vl == ol and node < on)))):
                    break
                if at < wanted:
                    work[(best_at + 3 * at) * b + t] = on
                    work[(best_at + 3 * at + 1) * b + t] = oh
                    work[(best_at + 3 * at + 2) * b + t] = ol
                at -= 1
            if at < wanted:
                work[(best_at + 3 * at) * b + t] = node
                work[(best_at + 3 * at + 1) * b + t] = vh
                work[(best_at + 3 * at + 2) * b + t] = vl
                found = min(found + 1, wanted)
            m += 1
        hop += 1
    if status == u32(0) and needed > 0:
        out[answer] = u32(needed)
        return u32(2)
    row_size = 3 + 4 * hops * with_paths
    out[answer] = u32(found)
    m = 0
    while m < found and status == u32(0):
        at = answer + 1 + m * row_size
        node = work[(best_at + 3 * m) * b + t]
        out[at] = node
        out[at + 1] = work[(best_at + 3 * m + 1) * b + t]
        out[at + 2] = work[(best_at + 3 * m + 2) * b + t]
        level = 0
        while level < hops * with_paths:
            slot = i32((node * u32(2654435761)) >> shift)
            while work[(table_at + slot * 8) * b + t] != node + u32(1):
                slot = (slot + 1) % size
            entry = table_at + slot * 8
            place = at + 3 + 4 * level
            if work[(entry + 1) * b + t] == u32(0):
                out[place] = u32(4294967295)
                break
            node = work[(entry + 4) * b + t]
            out[place] = node
            out[place + 1] = work[(entry + 5) * b + t]
            out[place + 2] = work[(entry + 6) * b + t]
            out[place + 3] = work[(entry + 7) * b + t]
            level += 1
        m += 1
    return status
"""

KERNEL = _multiply("product_hi", "(u32(exponent) << u32(20)) | (hi & u32(1048575))") + \
    _multiply("product_lo", "lo") + _WALK


def _words(value):
    """(nua cao, nua thap) cua mot so float64."""
    bits = int(np.float64(value).view(np.uint64))
    return bits >> 32, bits & 0xFFFFFFFF


def _normal(value):
    return np.finfo(np.float64).tiny <= value <= np.finfo(np.float64).max


def link_columns(links, rows):
    """links: moi quan he mot day (dong -> [(dong kia, do manh)] da xep theo manh truoc, dong nho
    truoc). Tra ve (offset [quan he x (rows + 1)], dich, thap, cao) kieu uint32."""
    offsets = np.zeros(len(links) * (rows + 1), np.uint32)
    targets, weights = [], []
    for column, lists in enumerate(links):
        base = column * (rows + 1)
        counts = np.zeros(rows + 1, np.int64)
        counts[0] = len(targets)
        for row in sorted(lists):
            counts[row + 1] = len(lists[row])
            for other, weight in lists[row]:
                targets.append(other)
                weights.append(weight)
        offsets[base:base + rows + 1] = np.cumsum(counts)
    bits = np.asarray(weights, np.float64).view(np.uint64)
    return (offsets, np.asarray(targets, np.uint32), (bits & 0xFFFFFFFF).astype(np.uint32),
            (bits >> np.uint64(32)).astype(np.uint32))


class WalkPlan:
    """Mot lo duyet. starts: [{dong: diem}]; kinds: chi so quan he cua bang (int) hoac khoa lien
    ket; used: mat na dong duoc di toi. links(khoa) -> {dong: [(dong kia, do manh)] da xep manh
    truoc, dong nho truoc}; stamp doi khi noi dung links() doi. fields, config: de tinh bu danh
    sach bi cat."""

    def __init__(self, starts, used, kinds, hops, config, floor, paths, links, stamp, fields):
        self.starts, self.used, self.kinds, self.hops = starts, used, list(kinds), hops
        self.config, self.fields = config, fields
        self.beam, self.per_node = config.beam, config.per_node_limit
        self.wanted, self.decay = config.max_results, float(config.hop_decay)
        self.floor, self.paths = 0.0 if floor is None else float(floor), bool(paths)
        self.linked = [kind for kind in self.kinds if not isinstance(kind, int)]
        self.links, self.stamp = links, stamp

    def possible(self):
        """Card lam duoc lo nay y het CPU khong (con lai chay tren CPU)."""
        return bool(self.starts) and self.supported()

    def supported(self):
        """Nhu possible() nhung khong xet hat giong (hat giong co the duoc tao ngay tren card)."""
        return bool(self.kinds and _normal(self.decay) and self.beam >= 1 and self.per_node >= 1
                    and self.wanted >= 1)


class _Job:
    """Kich thuoc va bo dem cua mot lo duyet (xem CardWalker.job)."""


class _Patches:
    """Cac danh sach bi cat da tinh bu cho mot bo loc, giu tren card giua cac lan goi."""

    def __init__(self, key, used, width):
        self.key, self.used, self.width = key, used.copy(), width
        self.lists = {}             # quan he * cap + dong -> (ids, sims) da dem cho du 'width'

    def words(self):
        if not self.lists:
            return np.zeros(2, np.uint32)
        power = (2 * len(self.lists) - 1).bit_length()
        size, width = 1 << power, self.width
        index = np.zeros(2 * size, np.uint32)
        lists = np.empty((len(self.lists), 2 * width), np.uint32)
        head = 2 + 2 * size
        for place, (key, (ids, sims)) in enumerate(self.lists.items()):
            slot = (((key + 1) * 2654435761) & 0xFFFFFFFF) >> (32 - power)
            while index[2 * slot]:
                slot = (slot + 1) % size
            index[2 * slot] = key + 1
            index[2 * slot + 1] = head + place * 2 * width
            lists[place, :width] = ids
            lists[place, width:] = sims
        return np.concatenate((np.array([size, 32 - power], np.uint32), index, lists.ravel()))


class CardWalker:
    """Giu ban sao bang canh tren card va chay kernel duyet. compute: GpuCompute so huu."""

    def __init__(self, compute, work_bytes=256 << 20):
        self.compute, self.work_bytes = compute, work_bytes
        self._runner = self._scatter = None
        self._table, self._buffer, self._version = None, None, -1
        self._links_stamp, self._links = None, None
        self._patches = None
        self.launches = self.patched = 0      # de kiem va do

    def close(self):
        for runner in (self._runner, self._scatter):
            if runner is not None:
                runner.close()
        if self._buffer is not None:
            self._buffer.free()
        self._runner = self._scatter = self._table = self._buffer = None
        self._links_stamp = self._links = self._patches = None

    def prepare(self, table):
        """Nap san kernel va bang len card."""
        if self._runner is None:
            self._runner = self.compute.compile(KERNEL)
        return self.graph(table)

    @staticmethod
    def fits(table):
        """Kernel danh vi tri bang so nguyen 32 bit co dau: bang lon hon thi khong dung card."""
        relations, cap, k = table.ids.shape
        return relations * cap * (2 * k + 1) < 2 ** 31

    def run(self, table, plan):
        """Tra ve cho tung cau: (found [(dong, diem)], via {dong: (cha, quan he, do manh)}), hoac
        None neu cau do phai chay tren CPU. Tra ve None cho ca lo neu card khong nhan."""
        if not plan.possible() or not self.fits(table):
            return None
        compute = self.compute
        compute._bind()
        start = max(len(seeds) for seeds in plan.starts)
        job = self.job(table, plan, start)
        if job is None:
            return None

        seeds = np.zeros((len(plan.starts), 1 + 3 * start), np.uint32)
        refused = np.zeros(len(plan.starts), bool)
        for q, chosen in enumerate(plan.starts):
            seeds[q, 0] = len(chosen)
            for n, (row, score) in enumerate(chosen.items()):
                refused[q] |= not _normal(score)
                seeds[q, 1 + 3 * n:4 + 3 * n] = (row, *_words(score))

        results = [None] * len(plan.starts)
        pending = np.flatnonzero(~refused)
        while len(pending):
            again, needed = [], set()
            for base in range(0, len(pending), job.batch):
                part = pending[base:base + job.batch]
                seed_buffer = compute._temporary("walk_seeds", seeds[part].nbytes)
                seed_buffer.upload(seeds[part].ravel())
                state, words = self.step(job, seed_buffer, len(part))
                decoded = self._decode(words, state.tolist(), plan, job.row_size)
                for q, code, line, answer in zip(part.tolist(), state.tolist(), words, decoded):
                    if code == 0:
                        results[q] = answer
                    elif code == 2:
                        again.append(q)
                        needed.update(line[1:1 + int(line[0])].tolist())
            if not again:
                break
            self.patch(job, needed)
            pending = np.array(again)
        return results

    def job(self, table, plan, start):
        """Chuan bi duyet mot lo co toi da 'start' hat giong moi cau: kich thuoc vung nho va cac bo
        dem dung chung. None neu card khong nhan."""
        compute = self.compute
        rows = len(plan.used)
        relations, cap, k = table.ids.shape
        columns, longest = self._link_columns(plan, rows)
        if columns is None:
            return None
        most = max(start, plan.beam)
        fresh = most * len(plan.kinds) * plan.per_node
        nodes = start + min(plan.hops * fresh, rows)
        power = max((2 * nodes - 1).bit_length(), 1)
        job = _Job()
        job.plan, job.start, job.rows, job.cap = plan, start, rows, cap
        job.work = (1 << power) * 8 + most * 3 + fresh + 3 * plan.wanted
        job.row_size = 3 + 4 * plan.hops * plan.paths
        job.stride = 1 + max(plan.wanted * job.row_size, most * len(plan.kinds))
        loops = plan.hops * (most * len(plan.kinds) * max(k, plan.per_node, longest)
                             + fresh * (plan.beam + plan.wanted + 8))
        if loops > BUDGET or 4 * max(job.work, job.stride) > self.work_bytes:
            return None
        job.batch = max(self.work_bytes // (4 * max(job.work, job.stride)), 1)
        job.graph, job.links = self.prepare(table), len(columns)
        codes = np.array([kind if isinstance(kind, int) else -1 - plan.linked.index(kind)
                          for kind in plan.kinds], np.int32).view(np.uint32)
        header = np.array([k, cap, relations, len(plan.kinds), 1 << power, power, plan.hops,
                           plan.beam, plan.per_node, plan.wanted, most, start, plan.paths,
                           *_words(plan.decay), *_words(plan.floor), len(plan.linked), job.stride,
                           rows], np.uint32)
        assert len(header) == _HEADER
        meta = np.concatenate((header, codes))
        job.meta = compute._temporary("walk_meta", meta.nbytes).upload(meta), len(meta)
        job.allowed = compute.mask("walk_allowed", plan.used)
        job.patches = self._patches_for(table, plan)
        self._upload_patches(job)
        return job

    def step(self, job, seed_buffer, count):
        """Chay kernel duyet cho 'count' cau co hat giong nam san tren card. Tra ve (ma trang thai,
        [cau, stride] tu tra loi); bo dem 'walk_out' tren card giu nguyen noi dung do."""
        compute = self.compute
        memory = compute._temporary("walk_work", 4 * job.work * count)
        memory.zero()
        out = compute._temporary("walk_out", 4 * job.stride * count)
        status = compute._temporary("walk_status", 4 * count)
        patch, patch_words = job.patch
        self._runner.reset_status()
        self._runner.launch(count, status, [], [
            (job.graph, job.graph.nbytes // 4), job.meta, (self._links, job.links),
            (job.allowed, job.rows), (seed_buffer, count * (1 + 3 * job.start)),
            (memory, job.work * count), (out, job.stride * count), (patch, patch_words)])
        self._runner.check()
        self.launches += 1
        return (status.download(count, np.uint32),
                out.download(job.stride * count, np.uint32).reshape(count, job.stride))

    def patch(self, job, needed):
        """Tinh bu cac danh sach ma cac cau dang do con thieu."""
        patches = job.patches
        # Moi vong giai quyet it nhat them mot buoc cua moi cau dang do.
        if needed <= patches.lists.keys():
            raise RuntimeError("card walk asked again for lists that were already computed")
        self._fill_patches(patches, sorted(needed - patches.lists.keys()), job.cap, job.plan)
        self._upload_patches(job)

    def _upload_patches(self, job):
        words = job.patches.words()
        job.patch = self.compute._temporary("walk_patch", words.nbytes).upload(words), len(words)

    def _patches_for(self, table, plan):
        key = (table, table.version, plan.per_node, plan.config.threshold,
               tuple(plan.fields.values()))
        held = self._patches
        if held is None or not (held.key[0] is table and held.key[1:4] == key[1:4]
                                and all(a is b for a, b in zip(held.key[4], key[4]))
                                and np.array_equal(held.used, plan.used)):
            held = self._patches = _Patches(key, plan.used, plan.per_node)
        return held

    def _fill_patches(self, patches, keys, cap, plan):
        """Tinh ca lo danh sach bi cat: cung phep do voi live_search (diem >= nguong, trong pham
        vi, khong tinh chinh no)."""
        keys = np.asarray(keys, np.int64)
        width = patches.width
        for r in np.unique(keys // cap).tolist():
            query, target = plan.config.relations[r]
            chosen = keys[keys // cap == r]
            nodes = chosen % cap
            found = self.compute.search(plan.fields, target, plan.fields[query][nodes], plan.used,
                                        plan.config.threshold, width + 1)
            for key, node, (ids, sims) in zip(chosen.tolist(), nodes.tolist(), found):
                other = ids != node
                ids, sims = ids[other][:width], sims[other][:width]
                full_ids = np.full(width, NONE, np.uint32)
                full_sims = np.zeros(width, np.uint32)
                full_ids[:len(ids)] = ids.astype(np.uint32)
                full_sims[:len(sims)] = sims.astype(np.float32).view(np.uint32)
                patches.lists[key] = full_ids, full_sims
        self.patched += len(keys)

    def _link_columns(self, plan, rows):
        """Lien ket khai bao dang cot tren card; chi dung lai khi lien ket hoac cach xep dong doi.
        Tra ve (mang chu, do dai cot dai nhat), hoac (None, 0) neu co trong so card khong nhan."""
        stamp = (plan.stamp, rows, tuple(plan.linked))
        if self._links_stamp is None or self._links_stamp[0] != stamp:
            if plan.linked:
                offsets, targets, low, high = link_columns(
                    [plan.links(kind) for kind in plan.linked], rows)
                if ((high >> np.uint32(20)) == 0).any():
                    return None, 0
                spans = np.diff(offsets.reshape(len(plan.linked), rows + 1).astype(np.int64), axis=1)
                longest = int(spans.max(initial=0))
                words = np.concatenate((offsets, targets, low, high))
            else:
                longest, words = 0, np.zeros(1, np.uint32)
            self._links = self.compute._temporary("walk_links", words.nbytes).upload(words)
            self._links_stamp = stamp, words, longest
        elif self.compute._buffers.get("walk_links") is None:
            self._links = self.compute._temporary("walk_links", self._links_stamp[1].nbytes)
            self._links.upload(self._links_stamp[1])
        return self._links_stamp[1], self._links_stamp[2]

    @staticmethod
    def _decode(words, codes, plan, row_size):
        """words: [cau hoi, stride] u32 cua ca lo, codes: ma trang thai tung cau. Doi so float64
        mot lan cho ca lo roi cat theo tung cau hoi. Tra ve [(answer, via)] (None neu code != 0)."""
        wanted = plan.wanted
        rows = words[:, 1:1 + wanted * row_size].reshape(len(words), wanted, row_size)

        def numbers(high, low):
            return ((high.astype(np.uint64) << np.uint64(32)) | low).view(np.float64).tolist()

        nodes, scores = rows[:, :, 0].tolist(), numbers(rows[:, :, 1], rows[:, :, 2])
        strengths = numbers(rows[:, :, 5::4], rows[:, :, 6::4]) if plan.paths else None
        parents, kinds = (rows[:, :, 3::4].tolist(), rows[:, :, 4::4].tolist()) if plan.paths \
            else (None, None)
        decoded = []
        for q, (line, code) in enumerate(zip(words[:, 0].tolist(), codes)):
            if code != 0:       # cau hoi xin tinh them: dong nay chua phai ket qua
                decoded.append(None)
                continue
            answer = list(zip(nodes[q][:line], scores[q][:line]))
            via = {}
            for m in range(line if plan.paths else 0):
                node = nodes[q][m]
                for hop, parent in enumerate(parents[q][m]):
                    if parent == NONE:
                        break
                    via[node] = (parent, plan.kinds[kinds[q][m][hop]], strengths[q][m][hop])
                    node = parent
            decoded.append((answer, via))
        return decoded

    def graph(self, table):
        """Ban sao bang canh tren card: [ids][sims][cut], chi chep lai cac dong da sua."""
        relations, cap, k = table.ids.shape
        compute = self.compute
        if self._table is not table:
            if self._buffer is not None:
                self._buffer.free()
                self._buffer = self._table = None
            self._buffer = compute.gpu.alloc(4 * relations * cap * (2 * k + 1))
            self._upload_all(table)
            self._table = table
        elif self._version != table.version:
            changed = table.changed_since(self._version)
            if len(changed) > cap // 8:      # nhieu dong: chep nguyen khoi nhanh hon rai tung dong
                self._upload_all(table)
            elif len(changed):
                self._upload_rows(table, changed)
        self._version = table.version
        return self._buffer

    def _upload_all(self, table):
        self._buffer.upload(np.concatenate((table.ids.ravel().view(np.uint32),
                                            table.sims.ravel().view(np.uint32),
                                            table.cut.ravel().astype(np.uint32))))

    def _upload_rows(self, table, changed):
        compute = self.compute
        relations, cap, k = table.ids.shape
        packed = np.concatenate((
            table.ids[:, changed].view(np.uint32), table.sims[:, changed].view(np.uint32),
            table.cut[:, changed, None].astype(np.uint32)), axis=2)
        if self._scatter is None:
            self._scatter = compute.compile(SCATTER)
        width = 2 * k + 1
        values = compute._temporary("walk_values", packed.nbytes).upload(packed.ravel())
        where = compute._temporary("walk_rows", 4 * len(changed))
        where.upload(changed.astype(np.uint32))
        threads = relations * len(changed)
        unused = compute._temporary("walk_unused", 4 * threads)
        self._scatter.reset_status()
        self._scatter.launch(threads, unused, [len(changed), cap, k, relations], [
            (self._buffer, relations * cap * width), (values, packed.size), (where, len(changed))])
        self._scatter.check()


SCATTER = """def scatter(t: index, graph: u32s, values: u32s, rows: u32s, n: i32, cap: i32, k: i32, relations: i32):
    r = t // n
    i = t % n
    row = i32(rows[i])
    source = t * (2 * k + 1)
    target = (r * cap + row) * k
    j = 0
    while j < k:
        graph[target + j] = values[source + j]
        graph[relations * cap * k + target + j] = values[source + k + j]
        j += 1
    graph[2 * relations * cap * k + r * cap + row] = values[source + 2 * k]
"""
