"""Nhieu vector moi ban ghi (cham diem muon kieu ColBERT): diem cua ban ghi = tong, theo tung vector
cau hoi, cua do giong LON NHAT voi mot vector cua ban ghi.

Vector cua moi ban ghi nam lien nhau trong mot ma tran [suc chua, dim] chi ghi noi duoi: sua / xoa
de lai doan rac, don khi rac nhieu hon phan song. Nho chi ghi noi duoi, doan ma ban chup tren dia
dang tro toi khong bao gio bi ghi de. Ma tran nay dua vao compute nhu mot truong vector binh thuong,
nen dung lai ban sao tren card, chuyen khoi khi khong vua card va kernel tinh diem san co.
"""
import glob
import logging
import os
import zlib

import numpy as np

from .files import sync_directory, sync_file

NAME = "\x00parts"          # ten truong rieng, khong trung voi ten nao cua cau hinh
MAX_PARTS = 8192            # so vector moi ban ghi
INITIAL = 1024
# Co card: chi cham it hon 1/64 so vector thi gom rieng tren CPU thay vi quet het (do tren RTX 4070:
# card cham mot vector re hon CPU khoang 35-60 lan, xem results/ai_ops.md).
GATHER_SHARE = 64
log = logging.getLogger(__name__)

# Moi luong mot ban ghi: cong, theo thu tu cau hoi, do giong lon nhat trong doan vector cua no.
_LATE = """def late(t: index, s: f32s, start: i32s, count: i32s, out: f32s, nq: i32, stride: i32, first: i32, skip: i32, base: i32):
    total = 0.0
    if first == 0:
        total = out[base + t]
    q = 0
    while q < nq:
        e = (skip + q) * stride + start[t]
        end = e + count[t]
        best = s[e]
        e += 1
        while e < end:
            best = max(best, s[e])
            e += 1
        total += best
        q += 1
    out[base + t] = total
"""
QUERY_BLOCK = 8
GATHER_BLOCK = 1 << 18      # so vector gom moi lan tren CPU (chan RAM khi du lieu lon)


class PartStore:
    def __init__(self, directory=None):
        self.directory = directory      # None: chi trong RAM
        self.dim, self.matrix = None, None
        self.used = self.live = 0       # dong da ghi (ke ca rac) / dong con dung
        self.records = 0                # so ban ghi co vector
        self.generation = 0             # doi ten tep sau moi lan don
        self.start = np.zeros(0, np.int32)     # theo dong cua ban ghi
        self.count = np.zeros(0, np.int32)
        self.crc = np.zeros(0, np.uint32)
        self._obsolete = []

    def path(self, generation=None):
        generation = self.generation if generation is None else generation
        return os.path.join(self.directory, f"parts_{generation}.f32")

    def check(self, vectors):
        """[m, dim] float32 moi vector do dai 1; None hoac rong la xoa. Khong doi trang thai."""
        if vectors is None or len(vectors) == 0:
            return np.zeros((0, self.dim or 0), np.float32)
        given = np.asarray(vectors)
        if given.dtype == np.bool_:
            raise TypeError("boolean values are not vectors")
        found = np.array(given, np.float32)     # ban sao rieng: nguoi goi sua mang cung khong sao
        if found.ndim != 2 or not found.shape[1] or (self.dim and found.shape[1] != self.dim):
            raise ValueError(f"parts must be a list of vectors of {self.dim or 'one same'} values")
        if len(found) > MAX_PARTS:
            raise ValueError(f"at most {MAX_PARTS} vectors per record")
        with np.errstate(invalid="ignore", over="ignore"):
            length = np.linalg.norm(found, axis=1)
        if not (np.abs(length - 1) <= 1e-3).all():
            raise ValueError("every part vector must have length 1")
        return found

    def has(self, row):
        return row < len(self.count) and self.count[row] > 0

    def get(self, row):
        if not self.has(row):
            return np.zeros((0, self.dim or 0), np.float32)
        return np.array(self.matrix[self.start[row]:self.start[row] + self.count[row]])

    def set(self, row, vectors, compute):
        """vectors: ket qua cua check()."""
        self.remove(row)
        if not len(vectors):
            return
        if self.dim is None:
            self.dim = vectors.shape[1]
        elif vectors.shape[1] != self.dim:
            raise ValueError(f"parts must be vectors of {self.dim} values")
        if self.directory is None and self.used > 2 * max(self.live, INITIAL):
            self.compact()
        end = self.used + len(vectors)
        if self.matrix is None or end > len(self.matrix):
            self._resize(max(end, INITIAL, 2 * (0 if self.matrix is None else len(self.matrix))))
        self.matrix[self.used:end] = vectors
        for position in range(self.used, end):
            compute.changed(NAME, position, self.matrix)
        self._room(row)
        self.start[row], self.count[row] = self.used, len(vectors)
        self.crc[row] = zlib.crc32(vectors)
        self.used = end
        self.live += len(vectors)
        self.records += 1

    def remove(self, row):
        if self.has(row):
            self.live -= int(self.count[row])
            self.records -= 1
            self.start[row] = self.count[row] = self.crc[row] = 0
            if not self.records:        # het sach: bat dau lai, cho phep so chieu khac
                self._retire()
                self.dim, self.matrix, self.used = None, None, 0

    def move(self, old, new):
        if old != new and self.has(old):
            self._room(new)
            for array in (self.start, self.count, self.crc):
                array[new], array[old] = array[old], 0

    def _room(self, row):
        if row >= len(self.count):
            extra = max(row + 1, 2 * len(self.count), INITIAL) - len(self.count)
            self.start = np.concatenate((self.start, np.zeros(extra, np.int32)))
            self.count = np.concatenate((self.count, np.zeros(extra, np.int32)))
            self.crc = np.concatenate((self.crc, np.zeros(extra, np.uint32)))

    def _open(self, capacity):
        if self.directory is None:
            return np.zeros((capacity, self.dim), np.float32)
        mode = "r+" if os.path.exists(self.path()) else "w+"
        return np.memmap(self.path(), np.float32, mode, shape=(capacity, self.dim))

    def _resize(self, capacity):
        old = self.matrix
        if old is not None and self.directory is not None:
            old.flush()
        grown = self._open(capacity)
        if old is not None and self.directory is None:
            grown[:self.used] = old[:self.used]
        self.matrix = grown

    def _retire(self):
        if self.directory is not None and self.matrix is not None:
            self._obsolete.append(self.path())
            self.generation += 1

    def compact(self):
        """Don doan rac: xep lai cac doan con song lien nhau (tep tren dia: sang tep moi)."""
        if self.used == self.live or self.matrix is None:
            return
        rows = np.flatnonzero(self.count > 0)
        rows = rows[np.argsort(self.start[rows])]
        old = self.matrix
        self._retire()
        self.matrix = None
        if self.directory is not None and os.path.exists(self.path()):
            os.remove(self.path())      # tep sot lai cua lan don do dang
        grown = self._open(max(self.live, INITIAL))
        at = 0
        for row in rows.tolist():
            first, n = int(self.start[row]), int(self.count[row])
            grown[at:at + n] = old[first:first + n]
            self.start[row] = at
            at += n
        self.matrix, self.used = grown, at

    # ---- ban chup

    def flush(self):
        """Truoc khi ghi ban chup: don neu rac nhieu, roi ep tep xuong dia."""
        if self.used > 2 * self.live and self.used > INITIAL:
            self.compact()
        if self.directory is not None and self.matrix is not None:
            self.matrix.flush()
            with open(self.path(), "r+b") as f:
                sync_file(f.fileno())
            sync_directory(self.directory)

    def state(self, rows):
        """Cac mang de luu vao ban chup ({} neu chua co vector nao)."""
        if not self.records:
            return {"parts_meta": np.array([0, 0, self.generation], np.int64)} \
                if self.generation else {}
        self._room(max(rows - 1, 0))
        return {"parts_meta": np.array([self.dim, self.used, self.generation], np.int64),
                "parts_start": self.start[:rows], "parts_count": self.count[:rows],
                "parts_crc": self.crc[:rows]}

    def restore(self, saved, data=None):
        """Nguoc voi state(). data: noi dung cac dong (tep .npz cua EdgeStore.save); None thi doc
        tu tep tren dia. Nem ValueError neu thieu hoac sai ma kiem."""
        if "parts_meta" not in saved:
            return
        dim, used, self.generation = (int(value) for value in saved["parts_meta"])
        if not dim:
            return
        self.dim = dim
        if data is None and (not os.path.isfile(self.path())
                             or os.path.getsize(self.path()) < 4 * used * dim):
            raise ValueError("the multi-vector file is missing or cut short")
        self.matrix = self._open(max(used, INITIAL))
        if data is not None:
            self.matrix[:used] = data
        rows = len(saved["parts_count"])
        self._room(max(rows - 1, 0))
        self.start[:rows], self.count[:rows] = saved["parts_start"], saved["parts_count"]
        self.crc[:rows] = saved["parts_crc"]
        self.used, self.live = used, int(self.count.sum())
        self.records = int(np.count_nonzero(self.count))
        for row in np.flatnonzero(self.count).tolist():
            if zlib.crc32(self.matrix[self.start[row]:self.start[row] + self.count[row]]) \
                    != self.crc[row]:
                raise ValueError(f"the multi-vector file is damaged at record row {row}")

    def discard_obsolete(self):
        """Sau khi ban chup da xuong dia: xoa cac tep cu (khong xoa duoc thi lan mo sau xoa)."""
        for path in self._obsolete:
            _remove(path)
        self._obsolete = []

    def remove_strays(self):
        """Luc mo: xoa tep cua cac lan don cu hoac do dang."""
        if self.directory is not None:
            current = os.path.abspath(self.path())
            for path in glob.glob(os.path.join(glob.escape(self.directory), "parts_*.f32")):
                if os.path.abspath(path) != current:
                    _remove(path)

    # ---- tim kiem

    def search(self, compute, queries, limit, used):
        """(dong, diem) cua toi da 'limit' ban ghi trong mat na 'used'. queries: [nq, dim]."""
        return self.search_many(compute, [queries], limit, used)[0]

    def search_many(self, compute, query_sets, limit, used):
        """Nhu search() cho nhieu nhom cau hoi cung mat na: vector cua ban ghi chi gom (CPU) hoac
        cham (card) mot lan cho ca lo. Tong cua moi nhom van cong theo dung thu tu cau hoi cua no
        nen giong het tung bit so voi hoi rieng."""
        rows = np.flatnonzero(used[:len(self.count)] & (self.count[:len(used)] > 0))
        if not len(rows):
            return [(rows, np.zeros(0, np.float32)) for _ in query_sets]
        starts, counts = self.start[rows], self.count[rows]
        # Khong co card thi luon nhan tren vector goc: ban nen chi dung tung diem tren nguong,
        # khong hop voi phep lay lon nhat.
        if not hasattr(compute, "max_sim") or GATHER_SHARE * int(counts.sum()) < self.used:
            totals = self._gathered(query_sets, starts, counts)
        else:
            totals = self._scan(compute, query_sets, starts, counts)
        found = []
        for score in totals:
            picked = rows
            if limit < len(picked):
                place = len(score) - limit
                keep = score >= np.partition(score, place)[place]
                picked, score = picked[keep], score[keep]
            order = np.lexsort((picked, -score))[:limit]
            found.append((picked[order], score[order]))
        return found

    @staticmethod
    def _positions(starts, counts):
        """(vi tri cac vector cua tung doan noi nhau, cho bat dau cua tung doan trong day do)."""
        offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)[:-1]))
        return np.repeat(starts - offsets, counts) + np.arange(counts.sum(dtype=np.int64)), offsets

    def _gathered(self, query_sets, starts, counts):
        """Duong CPU (ban chuan): chi doc vector cua cac ban ghi can cham, tung khoi ban ghi."""
        totals = [np.zeros(len(starts), np.float32) for _ in query_sets]
        ends = np.cumsum(counts, dtype=np.int64)
        low = 0
        while low < len(starts):
            before = int(ends[low - 1]) if low else 0
            high = max(low + 1, int(np.searchsorted(ends, before + GATHER_BLOCK, "right")))
            positions, offsets = self._positions(starts[low:high], counts[low:high])
            first = int(starts[low])
            if np.array_equal(starts[low:high], first + offsets):      # nam lien nhau: khoi chep
                vectors = np.asarray(self.matrix[first:first + len(positions)])
            else:
                vectors = np.ascontiguousarray(self.matrix[positions])
            for queries, total in zip(query_sets, totals):
                for first in range(0, len(queries), QUERY_BLOCK):
                    scores = queries[first:first + QUERY_BLOCK] @ vectors.T
                    for best in np.maximum.reduceat(scores, offsets, axis=1):
                        total[low:high] += best         # cong tung cau theo thu tu, nhu kernel
            low = high
        return totals

    def _scan(self, compute, query_sets, starts, counts):
        fields = {NAME: self.matrix}
        found = compute.max_sim(fields, NAME, query_sets, self.used, starts, counts)
        if found is not None:
            return found
        positions, offsets = self._positions(starts, counts)
        totals = []
        for queries in query_sets:
            total = np.zeros(len(starts), np.float32)
            for first in range(0, len(queries), QUERY_BLOCK):
                scores = compute.scores(fields, NAME, queries[first:first + QUERY_BLOCK],
                                        self.used, 0.0)
                for best in np.maximum.reduceat(scores[:, positions], offsets, axis=1):
                    total += best
            totals.append(total)
        return totals


def _remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        log.warning("could not remove the old file %s", path, exc_info=True)
