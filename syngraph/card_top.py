"""Chon k muc giong nhat ngay tren card: moi luong giu k muc tot nhat cua mot phan hang diem, roi
gop dan cac nhom cho toi khi con it moi keo ve. Thu tu giong edges.best(): diem lon truoc, bang
diem thi dong nho truoc."""
import numpy as np

from .card_write import rows_per_thread

_KEEP = """        at = held
        while at > 0:
            ov = values[(at - 1) * threads + t]
            oi = ids[(at - 1) * threads + t]
            if not (v > ov or (v == ov and row < oi)):
                break
            if at < k:
                values[at * threads + t] = ov
                ids[at * threads + t] = oi
            at -= 1
        if at < k:
            values[at * threads + t] = v
            ids[at * threads + t] = row
            held = min(held + 1, k)
"""

# Muc thu i cua luong t o o i * threads + t, de cac luong canh nhau ghi o nho canh nhau.
_FIRST = """def first(t: index, scores: f32s, allowed: u32s, values: f32s, ids: i32s, held_by: i32s, n: i32, chunks: i32, k: i32, floor: f32, b: i32):
    q = t // chunks
    threads = b * chunks
    held = 0
    row = t % chunks
    while row < n:
        v = scores[q * n + row]
        if v >= floor and allowed[row] != u32(0):
""" + _KEEP.replace("\n        ", "\n            ").replace("        at = held", "            at = held", 1) + """        row += chunks
    held_by[t] = held
"""

_MERGE = """def merge(t: index, old_values: f32s, old_ids: i32s, old_held: i32s, values: f32s, ids: i32s, held_by: i32s, chunks: i32, fan: i32, k: i32, b: i32):
    wide = (chunks + fan - 1) // fan
    threads = b * wide
    q = t // wide
    old = b * chunks
    held = 0
    part = q * chunks + (t % wide) * fan
    stop = min(part + fan, (q + 1) * chunks)
    while part < stop:
        i = 0
        while i < old_held[part]:
            v = old_values[i * old + part]
            row = old_ids[i * old + part]
""" + _KEEP.replace("\n        ", "\n            ").replace("        at = held", "            at = held", 1) + """            i += 1
        part += 1
    held_by[t] = held
"""


class CardTop:
    """chunk: so dong moi luong duyet o luot dau; fan: so nhom gop mot lan; host: khi con khong qua
    chung nay ung vien cho moi cau thi keo ve."""

    def __init__(self, compute, chunk=512, fan=16, host=512):
        self.compute, self.chunk, self.fan, self.host = compute, chunk, fan, host
        self._first = self._merge = None

    def close(self):
        for runner in (self._first, self._merge):
            if runner is not None:
                runner.close()
        self._first = self._merge = None

    def prepare(self):
        if self._first is None:
            self._first = self.compute.compile(_FIRST)
            self._merge = self.compute.compile(_MERGE)

    def select(self, scores, batch, count, allowed, floor, k):
        """scores: bo dem [batch, count] tren card. Tra ve [(dong, diem)] tung cau."""
        store, chunks = self.reduce(scores, batch, count, allowed, floor, k, self.host)
        threads = batch * chunks
        values = store[0].download(threads * k, np.float32).reshape(k, batch, chunks)
        ids = store[1].download(threads * k, np.int32).reshape(k, batch, chunks)
        held = store[2].download(threads, np.int32).reshape(batch, chunks)
        found = []
        for q in range(batch):
            valid = np.arange(k)[:, None] < held[q]
            rows, sims = ids[:, q][valid], values[:, q][valid]
            order = np.lexsort((rows, -sims))[:k]
            found.append((rows[order].astype(np.int64), sims[order]))
        return found

    def reduce(self, scores, batch, count, allowed, floor, k, host):
        """Chon va gop ngay tren card cho toi khi moi cau con <= 'host' ung vien (host = 0: gop toi
        con mot nhom). Tra ve ((diem, dong, so muc), so nhom); voi mot nhom, muc thu i cua cau q o
        o i * batch + q, xep giam dan."""
        compute = self.compute
        self.prepare()
        chunks = -(-count // rows_per_thread(count, batch, largest=self.chunk, smallest=64))
        level, store = 0, self._level(0, batch * chunks, k)
        unused = compute._temporary("top_unused", 4 * batch * chunks)
        self._first.reset_status()
        self._first.launch(batch * chunks, unused, [count, chunks, k, floor, batch], [
            (scores, batch * count), (allowed, count), (store[0], batch * chunks * k),
            (store[1], batch * chunks * k), (store[2], batch * chunks)])
        self._first.check()
        while chunks * k > host and chunks > 1:
            wide = -(-chunks // self.fan)
            level ^= 1
            target = self._level(level, batch * wide, k)
            self._merge.reset_status()
            self._merge.launch(batch * wide, unused, [chunks, self.fan, k, batch], [
                (store[0], batch * chunks * k), (store[1], batch * chunks * k),
                (store[2], batch * chunks), (target[0], batch * wide * k),
                (target[1], batch * wide * k), (target[2], batch * wide)])
            self._merge.check()
            chunks, store = wide, target
        return store, chunks

    def _level(self, level, threads, k):
        temporary = self.compute._temporary
        return (temporary(f"top_values{level}", 4 * threads * k),
                temporary(f"top_ids{level}", 4 * threads * k),
                temporary(f"top_held{level}", 4 * threads))
