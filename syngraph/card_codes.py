"""Tim kiem tren ban nen int8 nam tren card, cho truong float32 khong vua ngan sach vector cua card.

Truoc day truong qua lon phai chuyen ca ma tran float32 len card moi lan tim (cham). O day card chi
giu ban nen (1 byte moi so, cong scale va 'slack' moi dong: ~1/4 bo nho) va tinh diem tran
'upper' >= diem that cua moi dong. Chon M dong co upper cao nhat ngay tren card (CardTop), tinh
lai chinh xac M dong nay tren may chu bang dung phep cong cua kernel diem (float32, i = 0..dim-1,
nhan roi cong rieng tung buoc, khong FMA), nen diem giong het tung bit so voi khi vector nam san
tren card. Neu dong thu M van co upper >= diem thu 'limit' tim duoc thi tang M; toi top_limit van
chua chac thi tinh cau do bang duong chuyen khoi cu. Vi vay ket qua luon giong het duong chuan.

Can sai so (xem docs/PAPER_NOTES.md): voi v^ la ban giai nen, |s(v) - q.v| <= g |q||v| va
|a - q.v^| <= g |q||v^| (+ lam tron phep nhan scale va phep cong cuoi), g = dim u / (1 - dim u),
u = 2^-24; |q.v^ - q.v| <= |q||v - v^|. slack = (|v - v^| + 6 g (|v| + |v^|)) * 1.001, lam tron
len, nen upper = a + |q| slack + tiny luon >= s(v) (diem card) cua moi dong.
"""
import numpy as np

from .compressed import encode

_ROWS = 8           # moi luong 8 dong (2 tu 32 bit) x 'width' cau hoi
TINY = 1e-30        # bu sai so so qua nho (duoi chuan) cua phep nhan

# Ghi cac cot tu da nen vao bo dem [dim, words] (chi chep bit, kieu i32): moi luong mot tu.
_CPUT_SOURCE = """def cput(t: index, c: i32s, x: i32s, cols: u32s, dim: i32, words: i32):
    i = t // dim
    d = t % dim
    c[d * words + i32(cols[i])] = x[t]
"""


def _code_score_source(width):
    queries, rows = range(width), range(_ROWS)
    lines = ["def cscore(t: index, c: i32s, scale: f32s, slack: f32s, q: f32s, qn: f32s, out: f32s, "
             "dim: i32, words: i32, n: i32, tiles: i32, tiny: f32):",
             f"    q0 = (t // tiles) * {width}",
             "    w0 = (t % tiles) * 2",
             "    w1 = min(w0 + 1, words - 1)",
             "    r0 = w0 * 4"]
    lines += [f"    s{a}_{b} = 0.0" for a in queries for b in rows]
    lines += ["    i = 0", "    at = 0", "    while i < dim:"]
    lines += [f"        a{a} = q[(q0 + {a}) * dim + i]" for a in queries]
    lines += ["        x0 = c[at + w0]", "        x1 = c[at + w1]"]
    for b in rows:
        word, byte = f"x{b // 4}", b % 4
        value = f"{word} >> 24" if byte == 3 else f"({word} << {24 - 8 * byte}) >> 24"
        lines.append(f"        b{b} = f32({value})")
    lines += [f"        s{a}_{b} += b{b} * a{a}" for a in queries for b in rows]
    lines += ["        i += 1", "        at += words"]
    for a in queries:
        for b in rows:
            lines += [f"    if r0 + {b} < n:",
                      f"        out[(q0 + {a}) * n + r0 + {b}] = s{a}_{b} * scale[r0 + {b}] + "
                      f"qn[q0 + {a}] * slack[r0 + {b}] + tiny"]
    return "\n".join(lines) + "\n"


def slack_of(vectors, codes):
    """Can sai so tung dong (float32, da lam tron len); vectors, codes: cac dong goc va ban nen."""
    dim = vectors.shape[1]
    unit = 2.0 ** -24
    gamma = dim * unit / (1 - dim * unit)
    exact = vectors.astype(np.float64)
    rebuilt = codes.codes.astype(np.float64) * codes.scale.astype(np.float64)[:, None]
    error = np.linalg.norm(exact - rebuilt, axis=1)
    bound = (error + 6 * gamma * (np.linalg.norm(exact, axis=1) + np.linalg.norm(rebuilt, axis=1)))
    bound = (bound * 1.001).astype(np.float32)
    return np.nextafter(bound, np.float32(np.inf))


def exact_scores(vectors, queries):
    """Diem tung cap (vectors[i], queries[i]) dung nhu kernel diem cua card: float32, cong tuan tu
    i = 0..dim-1, moi buoc lam tron phep nhan roi phep cong (NumPy khong gop thanh FMA)."""
    total = np.zeros(len(vectors), np.float32)
    for i in range(vectors.shape[1]):
        total += vectors[:, i] * queries[:, i]
    return total


class _Held:
    def __init__(self, source, buffers, words, nbytes):
        self.source, self.buffers, self.words, self.nbytes = source, buffers, words, nbytes
        self.dirty = set()


class CardCodes:
    """Ban nen cua cac truong qua lon, giu tren card cua 'compute' (GpuCompute)."""

    def __init__(self, compute):
        self.compute = compute
        self._held = {}         # truong -> _Held
        self._score = None
        self._cput = None
        self.searches = 0       # so lan tim bang ban nen (do va kiem thu)
        self.rescored = 0       # tong so dong tinh lai chinh xac
        self.fallbacks = 0      # so cau phai tinh lai bang duong chuyen khoi
        self._need = {}         # (truong, limit) -> so ung vien can o lan tim truoc

    @staticmethod
    def nbytes_for(matrix):
        capacity, dim = matrix.shape
        return 4 * dim * (-(-capacity // 4)) + 8 * capacity

    def held_bytes(self, skip=None):
        return sum(held.nbytes for name, held in self._held.items() if name != skip)

    def changed(self, name, row, matrix=None):
        held = self._held.get(name)
        if held is not None and (matrix is None or held.source is matrix):
            held.dirty.add(row)

    def forget(self, name):
        self._need = {key: value for key, value in self._need.items() if key[0] != name}
        held = self._held.pop(name, None)
        if held is not None:
            for buffer in held.buffers:
                buffer.free()

    def close(self):
        for name in list(self._held):
            self.forget(name)
        for runner in (self._score, self._cput):
            if runner is not None:
                runner.close()
        self._score = self._cput = None

    def _pack(self, matrix, first, last):
        """Ban nen cua cac dong [first, last) (first chia het cho 4): (tu [dim, so tu], scale, slack)."""
        rows = np.ascontiguousarray(matrix[first:last], np.float32)
        codes = encode(rows)
        dim = matrix.shape[1]
        padded = -(-len(rows) // 4) * 4
        turned = np.zeros((dim, padded), np.int8)
        turned[:, :len(rows)] = codes.codes.T
        return (np.ascontiguousarray(turned).view(np.int32), codes.scale.astype(np.float32),
                slack_of(rows, codes))

    def _load(self, name, matrix):
        """Ban nen tren card cua truong; None neu khong vua ngan sach."""
        compute = self.compute
        held = self._held.get(name)
        if held is not None and held.source is not matrix:
            self.forget(name)
            held = None
        if held is None:
            need = self.nbytes_for(matrix)
            others = sum(copy.nbytes for key, (_, copy) in compute._mirrors.items() if key != name)
            if others + self.held_bytes(skip=name) + need > compute._vector_budget():
                return None
            capacity, dim = matrix.shape
            words = -(-capacity // 4)
            codes = compute.gpu.alloc(4 * dim * words)
            scale = compute.gpu.alloc(4 * max(capacity, 1))
            slack = compute.gpu.alloc(4 * max(capacity, 1))
            held = _Held(matrix, (codes, scale, slack), words, need)
            self._held[name] = held
            step = max(compute.stream_bytes // (4 * dim), 4) // 4 * 4
            for first in range(0, capacity, step):
                last = min(first + step, capacity)
                packed, part_scale, part_slack = self._pack(matrix, first, last)
                if first == 0 and last == capacity:
                    codes.upload(packed)
                else:
                    self._put(codes, packed, np.arange(first // 4, first // 4 + packed.shape[1]),
                              words)
                compute._write_part(scale, first, part_scale)
                compute._write_part(slack, first, part_slack)
        elif held.dirty:
            groups = np.unique(np.asarray(sorted(held.dirty), np.int64) // 4)
            codes, scale, slack = held.buffers
            capacity = matrix.shape[0]
            for group in groups.tolist():
                first, last = 4 * group, min(4 * group + 4, capacity)
                packed, part_scale, part_slack = self._pack(matrix, first, last)
                self._put(codes, packed, np.array([group]), held.words)
                compute._write_part(scale, first, part_scale)
                compute._write_part(slack, first, part_slack)
        held.dirty = set()
        return held

    def _put(self, codes, packed, columns, words):
        """Ghi packed [dim, len(columns)] vao cot 'columns' cua bo dem [dim, words] (chi chep bit)."""
        compute = self.compute
        if self._cput is None:
            self._cput = compute.compile(_CPUT_SOURCE)
        dim = packed.shape[0]
        x = np.ascontiguousarray(packed.T)          # [cot, dim], moi luong mot tu
        buffer = compute._temporary("x", x.nbytes).upload(x)
        where = compute._temporary("put_rows", 4 * len(columns)).upload(columns.astype(np.uint32))
        unused = compute._temporary("unused", x.nbytes)
        self._cput.reset_status()
        self._cput.launch(x.size, unused, [dim, words],
                          [(codes, dim * words), (buffer, x.size), (where, len(columns))])
        self._cput.check()

    def _bounds(self, held, part, count, dim):
        """Bo dem [len(part) lam tron len 'width', count] diem tran tren card."""
        compute = self.compute
        if self._score is None:
            self._score = compute.compile(_code_score_source(compute.width))
        width = compute.width
        codes, scale, slack = held.buffers
        capacity = held.source.shape[0]
        padded = -(-len(part) // width) * width
        batch = np.zeros((padded, dim), np.float32)
        batch[:len(part)] = part
        norms = np.zeros(padded, np.float32)
        norms[:len(part)] = np.nextafter(
            (np.linalg.norm(part.astype(np.float64), axis=1) * (1 + 1e-6)).astype(np.float32),
            np.float32(np.inf))
        q = compute._temporary("q", batch.nbytes).upload(batch)
        qn = compute._temporary("code_qn", norms.nbytes).upload(norms)
        out = compute._temporary("out", 4 * padded * count)
        tiles = -(-count // 8)
        threads = padded // width * tiles
        unused = compute._temporary("unused", 4 * threads)
        self._score.reset_status()
        self._score.launch(threads, unused, [dim, held.words, count, tiles, TINY],
                           [(codes, dim * held.words), (scale, capacity), (slack, capacity),
                            (q, batch.size), (qn, padded), (out, padded * count)])
        self._score.check()
        return out

    def bounds(self, fields, name, queries, count):
        """Diem tran [cau hoi, count] (de kiem thu); None neu ban nen khong vua."""
        compute = self.compute
        with compute.lock:
            compute._bind()
            held = self._load(name, fields[name])
            if held is None:
                return None
            part = np.asarray(queries, np.float32)
            out = self._bounds(held, part, count, part.shape[1])
            padded = -(-len(part) // compute.width) * compute.width
            return out.download(padded * count, np.float32).reshape(padded, count)[:len(part)]

    def search(self, fields, name, queries, used, floor, limit):
        """Nhu GpuCompute.search (giong het tung bit); None neu ban nen khong vua tren card."""
        from .card_write import CardScores
        from .compute import Hits, best
        compute = self.compute
        matrix = fields[name]
        held = self._load(name, matrix)
        if held is None:
            return None
        self.searches += 1
        count, dim = len(used), matrix.shape[1]
        # So ung vien dau tien: theo lan tim truoc (chon k muc tren card ton thoi gian tang nhanh
        # theo k nen khong xin du). Chi anh huong toc do: thieu thi xin them, ket qua khong doi.
        need = self._need.get((name, limit), 2 * limit)
        start_size = min(compute.top_limit, max(limit + 4, need + need // 4))
        most = 0
        found = []
        block = compute.block_for(count)
        for at in range(0, len(queries), block):
            part = np.asarray(queries[at:at + block], np.float32)
            out = self._bounds(held, part, count, dim)
            bounds = CardScores(compute, out, len(part), count, floor)
            answer = [None] * len(part)
            open_ = list(range(len(part)))
            size = start_size
            while open_:
                tops = bounds.top(used, size)
                pairs = [(i, tops[i]) for i in open_]
                rows = np.concatenate([top[0] for _, top in pairs]).astype(np.int64)
                owner = np.repeat([i for i, _ in pairs], [len(top[0]) for _, top in pairs])
                exact = exact_scores(np.ascontiguousarray(matrix[rows], np.float32), part[owner])
                self.rescored += len(rows)
                left, at_row = [], 0
                for i, (top_rows, uppers) in pairs:
                    mine = exact[at_row:at_row + len(top_rows)]
                    at_row += len(top_rows)
                    keep = mine >= floor
                    done = len(top_rows) < size
                    kth = -np.inf
                    if keep.sum() >= limit:
                        kth = np.partition(mine[keep], keep.sum() - limit)[keep.sum() - limit]
                        done = done or uppers[-1] < kth
                    if done:
                        most = max(most, int(np.count_nonzero(uppers >= max(kth, floor))))
                        ids, sims = best(top_rows[keep], mine[keep], limit)
                        answer[i] = (ids.astype(np.int64), sims)
                    else:
                        left.append(i)
                if left and size >= compute.top_limit:
                    for i in left:
                        self.fallbacks += 1
                        answer[i] = Hits.search(compute, fields, name, part[i:i + 1], used, floor,
                                                limit)[0]
                    left = []
                open_, size = left, min(compute.top_limit, size * 2)
            found += answer
        self._need[(name, limit)] = max(most, limit)
        return found
