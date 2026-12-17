"""Phan loc cua duong ghi chay ngay tren card, doc ban sao bang canh ma card_walk giu. Chi nhung
dong that su phai doi moi duoc keo ve, thay vi ca hang diem hay ca bang.

Kernel khong co cong don tra gia tri cu nen nen ket qua bang hai lan chay: lan dau moi luong dem so
muc cua phan minh, may chu cong don ra vi tri, lan sau ghi dung vao vi tri do (khong co o thua).
"""
import numpy as np

NONE = 4294967295


def rows_per_thread(rows, groups, largest=512, smallest=8):
    """So dong moi luong duyet, de mot lan chay co it nhat chung 16 nghin luong: it luong thi moi
    luong doi bo nho tuan tu hang tram lan (do duoc: 100 nghin dong, 196 luong mat 4,6 ms)."""
    return max(smallest, min(largest, rows * groups // 16384))


def _pair(name, arrays, scalars, body, outputs):
    """Hai kernel cung than: ban dem (tra ve so muc) va ban ghi (xep cac muc tu offsets[t]).
    Than dung bien 'found' va dong '@EMIT' tai cho gap mot muc; outputs: [(mang, kieu, gia tri)]."""
    def source(suffix, extra, emit, returns, tail):
        params = ", ".join(["t: index"] + arrays + extra + scalars)
        lines = []
        for line in body.split("\n"):
            if line.strip() == "@EMIT":
                indent = line[:len(line) - len(line.lstrip())]
                lines += [indent + text for text in emit]
            else:
                lines.append(line)
        return f"def {name}_{suffix}({params}){returns}:\n    found = 0\n" + "\n".join(lines) + tail

    count = source("count", [], [], " -> u32", "\n    return u32(found)\n")
    write = source("write", ["offsets: u32s"] + [f"{array}: {kind}" for array, kind, _ in outputs],
                   ["at = i32(offsets[t]) + found"]
                   + [f"{array}[at] = {value}" for array, _, value in outputs], "", "\n")
    return count, write


# Ban ghi moi new[q] lam doi nhung danh sach nao cua mot quan he (cung dieu kien voi
# HostScores.takers): dat nguong, trong pham vi, va danh sach chua co co 'cut' hoac ban moi chen
# duoc (con cho, hay dung truoc muc cuoi: diem lon hon, bang diem thi dong nho hon).
_TAKERS = _pair(
    "takers",
    ["scores: f32s", "used: u32s", "graph: u32s", "sims: f32s", "new: u32s"],
    ["n: i32", "chunks: i32", "k: i32", "floor: f32", "ids_at: i32", "sims_at: i32",
     "cut_at: i32"],
    f"""    q = t // chunks
    row = t % chunks
    added = new[q]
    while row < n:
        v = scores[q * n + row]
        if v >= floor and used[row] != u32(0) and u32(row) != added:
            keep = True
            if graph[cut_at + row] != u32(0):
                last = graph[ids_at + row * k + k - 1]
                if last != u32({NONE}):
                    lv = sims[sims_at + row * k + k - 1]
                    keep = not (lv > v or (lv == v and last < added))
            if keep:
                @EMIT
                found += 1
        row += chunks""",
    [("out_rows", "u32s", "u32(row)"), ("out_sims", "f32s", "v")])

# Danh sach nao (moi quan he) dang chua mot dong trong 'doomed'.
_HOLDERS = _pair(
    "holders",
    ["graph: u32s", "doomed: u32s"],
    ["n: i32", "chunks: i32", "k: i32", "cap: i32"],
    f"""    r = t // chunks
    row = t % chunks
    while row < n:
        at = (r * cap + row) * k
        hit = False
        j = 0
        while j < k:
            other = graph[at + j]
            if other != u32({NONE}):
                if doomed[i32(other)] != u32(0):
                    hit = True
            j += 1
        if hit:
            @EMIT
            found += 1
        row += chunks""",
    [("out_rows", "u32s", "u32(row)")])


# Gom cac muc >= floor cua mot lo diem: moi luong duyet cach quang (cac luong canh nhau doc o nho
# canh nhau) va giu toi da 'cap' muc; ket qua nam trong MOT bo dem [so luong][id][diem] de chi
# phai keo ve mot lan (bo dem duoc truyen hai lan: nhu u32 va nhu f32).
_COLLECT = """def collect(t: index, scores: f32s, packed: u32s, vals: f32s, n: i32, chunks: i32, size: i32, cap: i32, floor: f32, threads: i32):
    q = t // chunks
    c = t % chunks
    found = 0
    i = 0
    while i < size:
        j = c + i * chunks
        if j < n:
            v = scores[q * n + j]
            if v >= floor:
                if found < cap:
                    packed[threads + t * cap + found] = u32(j)
                    vals[threads * (1 + cap) + t * cap + found] = v
                found += 1
        i += 1
    packed[t] = u32(found)
"""


class CardWriter:
    """compute: GpuCompute so huu."""

    def __init__(self, compute, collect_cap=4):
        self.compute = compute
        self.collect_cap = collect_cap      # muc toi da moi luong giu o lan gom
        self._runners = {}
        self.launches = 0       # de kiem

    def prepare(self):
        for source in _TAKERS + _HOLDERS + (_COLLECT,):
            self._runner(source)

    def collect(self, scores, batch, count, floor):
        """Moi cau hoi: (dong tang dan, diem) cua cac muc >= floor, chi keo cac muc do ve (mot lan
        chep). Luong nao thay nhieu hon collect_cap muc thi tinh lai cau do bang cach keo ca hang."""
        cap = self.collect_cap
        chunks = -(-count // rows_per_thread(count, batch, largest=256, smallest=32))
        threads, size = batch * chunks, -(-count // chunks)
        words = threads * (1 + 2 * cap)
        packed = self._room("collect", 4 * words)
        unused = self._room("write_unused", 4 * threads)
        runner = self._runner(_COLLECT)
        runner.reset_status()
        runner.launch(threads, unused, [count, chunks, size, cap, floor, threads],
                      [(scores, batch * count), (packed, words), (packed, words)])
        runner.check()
        self.launches += 1
        raw = packed.download(words, np.uint32)
        counts = raw[:threads].astype(np.int64).reshape(batch, chunks)
        ids = raw[threads:threads * (1 + cap)].reshape(batch, chunks, cap)
        vals = raw[threads * (1 + cap):].view(np.float32).reshape(batch, chunks, cap)
        slot = np.arange(cap) < counts[:, :, None]
        everything, found = None, []
        for q in range(batch):
            if (counts[q] > cap).any():
                if everything is None:
                    everything = scores.download(batch * count, np.float32).reshape(batch, count)
                rows = np.flatnonzero(everything[q] >= floor)
                found.append((rows, everything[q][rows]))
            else:
                rows = ids[q][slot[q]].astype(np.int64)
                order = np.argsort(rows)
                found.append((rows[order], vals[q][slot[q]][order]))
        return found

    def close(self):
        for runner in self._runners.values():
            runner.close()
        self._runners = {}

    def _runner(self, source):
        if source not in self._runners:
            self._runners[source] = self.compute.compile(source)
        return self._runners[source]

    def _room(self, key, nbytes):
        """Bo dem tam co du cho; lam tron len luy thua 2 de khoi cap phat lai lien tuc."""
        return self.compute._temporary(key, max(4096, 1 << (int(nbytes) - 1).bit_length()))

    def _compact(self, pair, threads, scalars, arrays, dtypes):
        """Tra ve (so muc cua tung luong, [mang ket qua da nen theo thu tu luong])."""
        counter, writer = (self._runner(source) for source in pair)
        counts = self._room("write_count", 4 * threads)
        counter.reset_status()
        counter.launch(threads, counts, scalars, arrays)
        counter.check()
        self.launches += 1
        found = counts.download(threads, np.uint32).astype(np.int64)
        total = int(found.sum())
        if not total:
            return found, [np.zeros(0, dtype) for dtype in dtypes]
        offsets = self._room("write_offsets", 4 * threads)
        offsets.upload((np.cumsum(found) - found).astype(np.uint32))
        outputs = [self._room(f"write_out{i}", 4 * total) for i in range(len(dtypes))]
        unused = self._room("write_unused", 4 * threads)
        writer.reset_status()
        writer.launch(threads, unused, scalars,
                      arrays + [(offsets, threads)] + [(out, total) for out in outputs])
        writer.check()
        return found, [out.download(total, dtype) for out, dtype in zip(outputs, dtypes)]

    @staticmethod
    def _split(found, groups, values):
        """Cat mang da nen thanh tung nhom (moi nhom la mot so luong lien tiep bang nhau)."""
        ends = np.cumsum(found.reshape(groups, -1).sum(axis=1))[:-1]
        return np.split(values, ends)

    def takers(self, scores, batch, count, table, r, new_rows, used, floor):
        """scores: bo dem [batch, count] tren card. Nhu HostScores.takers()."""
        compute = self.compute
        relations, cap, k = table.ids.shape
        graph = compute._walker.graph(table)
        words = graph.nbytes // 4
        allowed = compute.mask("write_allowed", used)
        new = np.asarray(new_rows, np.uint32)
        added = compute._temporary("write_new", new.nbytes).upload(new)
        chunks = -(-count // rows_per_thread(count, batch))
        sims_at = relations * cap * k
        found, (rows, sims) = self._compact(
            _TAKERS, batch * chunks,
            [count, chunks, k, floor, r * cap * k, sims_at + r * cap * k, 2 * sims_at + r * cap],
            [(scores, batch * count), (allowed, count), (graph, words), (graph, words),
             (added, batch)], (np.uint32, np.float32))
        return list(zip(self._split(found, batch, rows.astype(np.int64)),
                        self._split(found, batch, sims)))

    def holders(self, table, count, rows):
        """Nhu Hits.holders()."""
        compute = self.compute
        relations, cap, k = table.ids.shape
        graph = compute._walker.graph(table)
        flags = np.zeros(cap, bool)
        flags[rows] = True
        doomed = compute.mask("write_doomed", flags)
        chunks = -(-count // rows_per_thread(count, relations))
        found, (nodes,) = self._compact(
            _HOLDERS, relations * chunks, [count, chunks, k, cap],
            [(graph, graph.nbytes // 4), (doomed, cap)], (np.uint32,))
        return [np.sort(part) for part in
                self._split(found, relations, nodes.astype(np.int64))]


class CardScores:
    """Diem cua mot lo cau hoi dang nam tren card; chi dung duoc toi lan tinh diem tiep theo."""

    def __init__(self, compute, scores, batch, count, floor):
        self.compute, self.scores = compute, scores
        self.batch, self.count, self.floor = batch, count, floor

    def top(self, used, limit):
        compute = self.compute
        if limit > compute.top_limit:      # xin nhieu qua: keo ca hang diem ve
            from .compute import HostScores
            rows = self.scores.download(self.batch * self.count, np.float32)
            return HostScores(rows.reshape(self.batch, self.count), self.floor).top(used, limit)
        allowed = compute.mask("search_allowed", used)
        return compute._top.select(self.scores, self.batch, self.count, allowed, self.floor, limit)

    def takers(self, table, r, new_rows, used):
        if not self.compute._walker.fits(table):      # bang qua lon cho kernel: loc tren CPU
            from .compute import HostScores
            rows = self.scores.download(self.batch * self.count, np.float32)
            return HostScores(rows.reshape(self.batch, self.count), self.floor).takers(
                table, r, new_rows, used)
        return self.compute._writer.takers(self.scores, self.batch, self.count, table, r,
                                           new_rows, used, self.floor)
