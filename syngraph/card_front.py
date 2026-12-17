"""Duyet MOT cau hoi lon tren card bang nhieu luong song song.

card_walk.py chia viec theo cau hoi (moi cau mot luong) nen mot cau lon chay cham. O day moi buoc
chia theo nut cha va ung vien:

1. expand: moi (nut cha, quan he) mot luong, ghi cac ung vien vao o rieng cua no.
2. mark: moi ung vien mot luong; ba luot atomic_max chon cho moi nut diem cao nhat, bang diem thi
   ung vien dung truoc (dung thu tu ma traverse() gap no).
3. settle / hist / gather: dem, tim nguong va chi gui ve may chu vai nghin ung vien dung dau.

May chu chi sap xep so it muc do va giu danh sach ket qua. Ket qua giong het traverse() tung bit.

Dung som (khong doi ket qua): da du ket qua ma moi duong con lai, ke ca gap toan canh manh nhat,
van thap diem hon muc cuoi trong danh sach thi khong duyet nua.
"""
import numpy as np

from .card_walk import NONE, _multiply, _normal, _words

# Can tren moi do manh: tich vo huong hai vector don vi (sai so cho phep 1e-3); trong so lien ket
# luon <= 1, ke ca sau khi hoc (links.py kep min(1, ...)).
STRONGEST = 1.003
BLOCK = 64              # so o moi luong duyet khi dem va gom
BINS = 1 << 16

# meta: [so quan he di, moi nut, cap, K, relations, so dong, -, -, decay_hi, decay_lo, floor_hi,
#        floor_lo, so cot lien ket, so o ung vien, buoc, so cha, san_hi, san_lo,
#        mat na tien to x3, tien to x3, nguong x3, ma quan he..., (dong, diem_hi, diem_lo) moi cha]
_CODES = 27
# per:  [buoc da toi (0 = chua), diem cao, diem thap, o thang] x so dong
# cand: [dong, diem cao, diem thap, do manh cao, do manh thap] x so o
# report: [diem ra ngoai mien, co danh sach thieu, moi (cha, quan he): khoa thieu]

_EXPAND = """def expand(t: index, graph: u32s, meta: u32s, edges: u32s, allowed: u32s, per: u32s, cand: u32s, patch: u32s, report: u32s):
    nkinds = i32(meta[0])
    per_node = i32(meta[1])
    cap = i32(meta[2])
    k = i32(meta[3])
    relations = i32(meta[4])
    rows = i32(meta[5])
    dh = meta[8]
    dl = meta[9]
    fh = meta[10]
    fl = meta[11]
    linked = i32(meta[12])
    slots = i32(meta[13])
    lh = meta[16]
    ll = meta[17]
    p = t // nkinds
    kind = t % nkinds
    parent = 27 + nkinds + 3 * p
    node = meta[parent]
    sh = meta[parent + 1]
    sl = meta[parent + 2]
    code = i32(meta[27 + kind])
    targets = linked * (rows + 1)
    links = (i32(len(edges)) - targets) // 3
    low = targets + links
    high = low + links
    first = t * per_node
    j = 0
    stop = k
    patched = 0
    if code < 0:
        column = (-code - 1) * (rows + 1) + i32(node)
        j = i32(edges[column])
        stop = i32(edges[column + 1])
    elif i32(patch[0]) > 0:
        psize = i32(patch[0])
        wanted_key = u32(code * cap) + node + u32(1)
        slot = i32((wanted_key * u32(2654435761)) >> patch[1])
        while patch[2 + 2 * slot] != u32(0):
            if patch[2 + 2 * slot] == wanted_key:
                patched = i32(patch[3 + 2 * slot])
                stop = per_node
                break
            slot = (slot + 1) % psize
    got = 0
    while j < stop and got < per_node:
        other = u32(4294967295)
        wh = u32(0)
        wl = u32(0)
        if code >= 0:
            bits = u32(0)
            if patched == 0:
                at = (code * cap + i32(node)) * k + j
                other = graph[at]
                bits = graph[relations * cap * k + at]
            else:
                other = patch[patched + j]
                bits = patch[patched + per_node + j]
            e = bits >> u32(23)
            if other != u32(4294967295):
                if e == u32(0) or e >= u32(255):
                    atomic_max(report, 0, 1)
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
        out = first + got
        got += 1
        cand[out] = u32(4294967295)
        if per[i32(other)] != u32(0):
            continue
        ph = product_hi(sh, sl, wh, wl)
        pl = product_lo(sh, sl, wh, wl)
        vh = product_hi(ph, pl, dh, dl)
        vl = product_lo(ph, pl, dh, dl)
        if ph == u32(4294967295) or vh == u32(4294967295):
            atomic_max(report, 0, 1)
            continue
        if vh < lh or (vh == lh and vl < ll):
            continue
        cand[out] = other
        cand[slots + out] = vh
        cand[2 * slots + out] = vl
        cand[3 * slots + out] = wh
        cand[4 * slots + out] = wl
    empty = got
    while empty < per_node:
        cand[first + empty] = u32(4294967295)
        empty += 1
    need = u32(4294967295)
    if code >= 0 and patched == 0 and got < per_node:
        if graph[2 * relations * cap * k + code * cap + i32(node)] != u32(0):
            bits = graph[relations * cap * k + (code * cap + i32(node)) * k + k - 1]
            wh = (((bits >> u32(23)) + u32(896)) << u32(20)) | ((bits & u32(8388607)) >> u32(3))
            wl = bits << u32(29)
            if wh > fh or (wh == fh and wl >= fl):
                need = u32(code * cap) + node
                atomic_max(report, 1, 1)
    report[2 + t] = need
"""

_PRODUCTS = _multiply("product_hi", "(u32(exponent) << u32(20)) | (hi & u32(1048575))") + \
    _multiply("product_lo", "lo")

# stage 0: danh dau hat giong da toi; 1, 2, 3: diem cao, diem thap, o dung truoc cua moi nut.
_MARK = """def mark(t: index, meta: u32s, per: u32s, cand: u32s, stage: i32):
    rows = i32(meta[5])
    if stage == 0:
        per[i32(meta[27 + i32(meta[0]) + 3 * t])] = u32(1)
        return
    slots = i32(meta[13])
    node = cand[t]
    if node == u32(4294967295):
        return
    n = i32(node)
    vh = cand[slots + t]
    if stage == 1:
        atomic_max(per, rows + n, vh)
        return
    if vh != per[rows + n]:
        return
    vl = cand[2 * slots + t]
    if stage == 2:
        atomic_max(per, 2 * rows + n, vl)
    elif vl == per[2 * rows + n]:
        atomic_max(per, 3 * rows + n, u32(4294967295) - u32(t))
"""

# stage 0: bo ung vien thua, danh dau nut moi. Ca hai stage: dem o >= nguong trong khoi cua luong.
_SETTLE = """def settle(t: index, meta: u32s, per: u32s, cand: u32s, stage: i32) -> u32:
    rows = i32(meta[5])
    slots = i32(meta[13])
    hop = meta[14]
    th = meta[24]
    tl = meta[25]
    ti = meta[26]
    s = t * 64
    stop = min(s + 64, slots)
    n = 0
    while s < stop:
        node = cand[s]
        if node != u32(4294967295):
            if stage == 0 and per[3 * rows + i32(node)] != u32(4294967295) - u32(s):
                cand[s] = u32(4294967295)
            else:
                if stage == 0:
                    per[i32(node)] = hop
                vh = cand[slots + s]
                vl = cand[2 * slots + s]
                if vh > th or (vh == th and (vl > tl or (vl == tl and u32(4294967295) - node >= ti))):
                    n += 1
        s += 1
    return u32(n)
"""

# Dem so ung vien thang theo 16 bit tiep theo cua khoa (diem cao, diem thap, ~dong).
_HIST = """def hist(t: index, meta: u32s, cand: u32s, bins: u32s, level: i32):
    slots = i32(meta[13])
    node = cand[t]
    if node == u32(4294967295):
        return
    vh = cand[slots + t]
    vl = cand[2 * slots + t]
    inv = u32(4294967295) - node
    if (vh & meta[18]) != meta[21] or (vl & meta[19]) != meta[22] or (inv & meta[20]) != meta[23]:
        return
    word = vh
    if level >= 4:
        word = inv
    elif level >= 2:
        word = vl
    if level % 2 == 0:
        word = word >> u32(16)
    atomic_add(bins, i32(word & u32(65535)), 1)
"""

_GATHER = """def gather(t: index, meta: u32s, cand: u32s, offsets: u32s, picked: u32s):
    slots = i32(meta[13])
    th = meta[24]
    tl = meta[25]
    ti = meta[26]
    s = t * 64
    stop = min(s + 64, slots)
    at = i32(offsets[t])
    while s < stop:
        node = cand[s]
        if node != u32(4294967295):
            vh = cand[slots + s]
            vl = cand[2 * slots + s]
            if vh > th or (vh == th and (vl > tl or (vl == tl and u32(4294967295) - node >= ti))):
                picked[6 * at] = u32(s)
                picked[6 * at + 1] = node
                picked[6 * at + 2] = vh
                picked[6 * at + 3] = vl
                picked[6 * at + 4] = cand[3 * slots + s]
                picked[6 * at + 5] = cand[4 * slots + s]
                at += 1
        s += 1
"""


def walk_estimate(plan, seeds):
    """So ung vien toi da mot cau se xet qua cac buoc: de chon cach duyet."""
    rows, parents, total = len(plan.used), seeds, 0
    for _ in range(plan.hops):
        step = parents * len(plan.kinds) * plan.per_node
        total += step
        parents = min(plan.beam, rows, step)
    return total


def _numbers(high, low):
    return ((high.astype(np.uint64) << np.uint64(32)) | low).view(np.float64)


class FrontWalker:
    """walker: CardWalker giu bang canh, lien ket va cac danh sach tinh bu tren card.
    max_bytes: vung ung vien lon nhat cua mot buoc; lon hon thi de CPU lam."""

    def __init__(self, walker, max_bytes=1 << 30):
        self.walker, self.compute, self.max_bytes = walker, walker.compute, max_bytes
        self._runners = {}
        self.early_stop = True
        self.walks = self.hops = self.stopped = self.reached = 0    # de kiem va do

    def close(self):
        for runner in self._runners.values():
            runner.close()
        self._runners = {}

    def _launch(self, source, threads, scalars, buffers):
        runner = self._runners.get(source)
        if runner is None:
            runner = self._runners[source] = self.compute.compile(source)
        out = self.compute._temporary("front_out", 4 * threads)
        runner.reset_status()
        runner.launch(threads, out, scalars, buffers)
        runner.check()
        return out

    def run(self, table, plan, seeds):
        """seeds: {dong: diem}. Tra ve (found [(dong, diem)], via {dong: (cha, quan he, do manh)})
        nhu CardWalker.run cho mot cau, hoac None neu cau nay phai chay tren CPU."""
        walker, compute = self.walker, self.compute
        if not seeds or not plan.supported() or not walker.fits(table) \
                or not all(_normal(score) for score in seeds.values()):
            return None
        compute._bind()
        rows = len(plan.used)
        relations, cap, k = table.ids.shape
        words, longest = walker._link_columns(plan, rows)
        if words is None or longest > 8_000_000:
            return None
        links = walker._links, len(words)
        graph = walker.graph(table)
        graph = graph, graph.nbytes // 4
        allowed = compute.mask("walk_allowed", plan.used), rows
        patches = walker._patches_for(table, plan)
        patch = self._upload(patches.words(), "front_patch")
        codes = np.array([kind if isinstance(kind, int) else -1 - plan.linked.index(kind)
                          for kind in plan.kinds], np.int32).view(np.uint32)
        nkinds, per_node, wanted, decay = len(codes), plan.per_node, plan.wanted, plan.decay

        header = np.zeros(_CODES, np.uint32)
        header[:6] = nkinds, per_node, cap, k, relations, rows
        header[8:13] = (*_words(decay), *_words(plan.floor), len(plan.linked))

        # Cha cua buoc dang chay: (dong, diem) theo dung thu tu traverse() duyet chung.
        nodes = np.fromiter(seeds.keys(), np.uint32, len(seeds))
        scores = np.fromiter(seeds.values(), np.float64, len(seeds))
        per = compute._temporary("front_per", 16 * rows)
        per.zero()
        per = per, 4 * rows

        found_nodes = np.empty(0, np.uint32)
        found_scores = np.empty(0, np.float64)
        via = {}
        marked = False
        for hop in range(1, plan.hops + 1):
            worst = found_scores[-1] if len(found_scores) == wanted else 0.0
            last = hop == plan.hops
            if self.early_stop and worst > 0.0:
                bound = float(scores.max())
                ahead = []          # diem cao nhat co the dat o buoc nay va cac buoc sau
                for _ in range(hop, plan.hops + 1):
                    bound = bound * STRONGEST * decay
                    ahead.append(bound)
                if max(ahead) < worst:
                    self.stopped += 1
                    break
                if not last and max(ahead[1:]) < worst:
                    last = True
                    self.stopped += 1

            count = len(nodes)
            items = count * nkinds
            slots = items * per_node
            if 20 * slots > self.max_bytes or slots >= 2 ** 31:
                return None
            bits = scores.view(np.uint64)
            parents = np.empty((count, 3), np.uint32)
            parents[:, 0] = nodes
            parents[:, 1] = bits >> np.uint64(32)
            parents[:, 2] = bits & np.uint64(0xFFFFFFFF)
            header[13:16] = slots, hop, count
            header[16:18] = _words(worst if last else 0.0)
            header[18:] = 0
            meta = np.concatenate((header, codes, parents.ravel()))
            meta_buffer = self._upload(meta, "front_meta")
            cand = compute._temporary("front_cand", 20 * slots), 5 * slots
            if not marked:          # hat giong coi nhu da toi
                self._launch(_MARK, count, [0], [meta_buffer, per, cand])
                marked = True

            report = compute._temporary("front_report", 4 * (2 + items))
            while True:
                report.upload(np.zeros(2, np.uint32))
                self._launch(_PRODUCTS + _EXPAND, items, [], [
                    graph, meta_buffer, links, allowed, per, cand, patch, (report, 2 + items)])
                status, short = report.download(2, np.uint32).tolist()
                if status:
                    return None
                if not short:
                    break
                needed = report.download(2 + items, np.uint32)[2:]
                needed = set(needed[needed != NONE].tolist()) - patches.lists.keys()
                if not needed:
                    raise RuntimeError("card walk asked again for lists that were already computed")
                walker._fill_patches(patches, sorted(needed), cap, plan)
                patch = self._upload(patches.words(), "front_patch")
            self.hops += 1

            for stage in (1, 2, 3):
                self._launch(_MARK, slots, [stage], [meta_buffer, per, cand])
            blocks = -(-slots // BLOCK)
            counts = self._launch(_SETTLE, blocks, [0], [meta_buffer, per, cand]).download(
                blocks, np.uint32)
            total = int(counts.sum(dtype=np.int64))
            self.reached += total
            if not total:
                break
            keep = wanted if last else max(wanted, plan.beam)
            room = max(2 * keep, 4096)
            if total > room:
                header[24:27] = self._threshold(header, meta, meta_buffer, cand, slots, keep, room)
                meta[:_CODES] = header
                meta_buffer[0].upload(meta)
                counts = self._launch(_SETTLE, blocks, [1], [meta_buffer, per, cand]).download(
                    blocks, np.uint32)
                total = int(counts.sum(dtype=np.int64))
            offsets = np.zeros(blocks, np.uint32)
            np.cumsum(counts[:-1], out=offsets[1:])
            picked = compute._temporary("front_picked", 24 * total)
            self._launch(_GATHER, blocks, [], [
                meta_buffer, cand, self._upload(offsets, "front_offsets"), (picked, 6 * total)])
            picked = picked.download(6 * total, np.uint32).reshape(total, 6)

            values = _numbers(picked[:, 2], picked[:, 3])
            order = np.lexsort((picked[:, 1], -values))[:keep]
            picked, values = picked[order], values[order]
            if plan.paths:
                strengths = _numbers(picked[:, 4], picked[:, 5]).tolist()
                width = nkinds * per_node
                for (slot, node), strength in zip(picked[:, :2].tolist(), strengths):
                    p, kind = slot // width, slot % width // per_node
                    via[node] = int(nodes[p]), plan.kinds[kind], strength
            merged_nodes = np.concatenate((found_nodes, picked[:wanted, 1]))
            merged_scores = np.concatenate((found_scores, values[:wanted]))
            order = np.lexsort((merged_nodes, -merged_scores))[:wanted]
            found_nodes, found_scores = merged_nodes[order], merged_scores[order]
            if last:
                break
            nodes, scores = picked[:plan.beam, 1].copy(), values[:plan.beam].copy()

        self.walks += 1
        return list(zip(found_nodes.tolist(), found_scores.tolist())), via

    def _upload(self, words, key):
        return self.compute._temporary(key, words.nbytes).upload(words), len(words)

    def _threshold(self, header, meta, meta_buffer, cand, slots, keep, room):
        """Nguong (diem cao, diem thap, ~dong) sao cho so ung vien thang >= nguong nam trong
        [keep, room]. Khoa la duy nhat nen toi 6 luot 16 bit la con dung 'keep'."""
        mask, prefix = [0, 0, 0], [0, 0, 0]
        above = 0
        bins = self.compute._temporary("front_bins", 4 * BINS)
        for level in range(6):
            header[18:24] = (*mask, *prefix)
            meta[:_CODES] = header
            meta_buffer[0].upload(meta)
            bins.zero()
            self._launch(_HIST, slots, [level], [meta_buffer, cand, (bins, BINS)])
            counts = bins.download(BINS, np.uint32).astype(np.int64)
            tail = np.cumsum(counts[::-1])          # tail[i]: so muc o i + 1 ngan cao nhat
            i = int(np.searchsorted(tail, keep - above))
            chosen = BINS - 1 - i
            word, shift = level // 2, 0 if level % 2 else 16
            threshold = list(prefix)
            threshold[word] |= chosen << shift
            if above + tail[i] <= room or level == 5:
                return threshold
            above += int(tail[i] - counts[chosen])
            mask[word] |= 0xFFFF << shift
            prefix[word] |= chosen << shift
