"""Phan nang nhat: diem giong cua mot lo cau hoi voi moi vector cua mot truong.

Chon va cap nhat danh sach lang gieng nam o noi khac va dung chung cho moi duong tinh.
Ai sua vector tai cho phai bao qua changed(), neu khong ban sao (tren card, ban nen) se cu.

Hop dong cua scores(): moi muc >= floor phai chinh xac; muc duoi floor chi can nho hon floor.
"""
import copy
import ctypes
import threading
from collections import OrderedDict

import numpy as np

from . import parts
from .algorithm import AlgorithmFault, Field, Live, State, synbit_module
from .card_front import FrontWalker, walk_estimate
from .card_retrieve import CardRetriever
from .card_top import CardTop
from .card_walk import CardWalker
from .card_write import CardScores, CardWriter


def best(ids, sims, limit):
    """limit muc giong nhat; bang diem thi id nho truoc."""
    if 0 < limit < len(ids):
        # Chi sap phan co the lot vao (khong yeu hon muc thu 'limit', giu du cac muc bang diem):
        # sap ca tram nghin muc dat nguong ton hon ca viec tinh diem.
        place = len(sims) - limit
        keep = sims >= np.partition(sims, place)[place]
        ids, sims = ids[keep], sims[keep]
    order = np.lexsort((ids, -sims))[:limit]
    return ids[order], sims[order]


def beaten(table, r, nodes, scores, row):
    """Danh sach nao trong 'nodes' (quan he r) da day K muc ma muc nao cung dung truoc (diem
    'scores', dong 'row'): ban ghi 'row' khong lot vao duoc."""
    last_ids, last_sims = table.ids[r, nodes, -1], table.sims[r, nodes, -1]
    return (last_ids >= 0) & ((last_sims > scores) | ((last_sims == scores) & (last_ids < row)))


def differences(old, new):
    """Cac vi tri khac nhau cua hai mat na bool cung do dai, tang dan. So tung 8 o mot: mat na
    hang trieu o ma chi vai o doi."""
    old, new = np.ascontiguousarray(old, bool), np.ascontiguousarray(new, bool)   # .view() can
    whole = len(old) // 8 * 8
    words = np.flatnonzero(old[:whole].view(np.uint64) != new[:whole].view(np.uint64))
    inside = (words[:, None] * 8 + np.arange(8)).ravel()
    return np.concatenate((inside[old[inside] != new[inside]],
                           whole + np.flatnonzero(old[whole:] != new[whole:])))


class HostScores:
    """Diem cua mot lo cau hoi, nam trong bo nho may chu."""

    def __init__(self, scores, floor):
        self.scores, self.floor = scores, floor

    def top(self, used, limit):
        """Moi cau hoi: (dong, diem) cua 'limit' muc giong nhat trong mat na 'used' va >= floor."""
        found = []
        for row in self.scores:
            ids = np.flatnonzero((row[:len(used)] >= self.floor) & used)
            found.append(best(ids, row[ids], limit))
        return found

    def takers(self, table, r, new_rows, used):
        """Ban ghi moi new_rows[q] (cau hoi q) lam doi nhung danh sach nao cua quan he r. Moi cau:
        (dong, diem) cua cac ban ghi trong 'used' dat nguong, tru nhung danh sach chac chan giu
        nguyen (da day muc dung truoc va da co co 'cut')."""
        found = []
        for new, row in zip(new_rows, self.scores):
            mask = (row[:len(used)] >= self.floor) & used
            mask[new] = False
            nodes = np.flatnonzero(mask)
            sims = row[nodes]
            keep = ~beaten(table, r, nodes, sims, new) | ~table.cut[r, nodes]
            found.append((nodes[keep], sims[keep]))
        return found


class SparseScores:
    """Nhu HostScores nhung chi giu cac muc da dat nguong: found[q] = (dong tang dan, diem) cua cac
    muc >= floor cua cau hoi q (mat na 'used' chua ap)."""

    def __init__(self, found):
        self.found = found

    def top(self, used, limit):
        result = []
        for ids, sims in self.found:
            alive = used[ids]
            result.append(best(ids[alive], sims[alive], limit))
        return result

    def takers(self, table, r, new_rows, used):
        result = []
        for new, (ids, sims) in zip(new_rows, self.found):
            alive = used[ids] & (ids != new)
            nodes, sims = ids[alive], sims[alive]
            keep = ~beaten(table, r, nodes, sims, new) | ~table.cut[r, nodes]
            result.append((nodes[keep], sims[keep]))
        return result


class Hits:
    """Cac phep loc tren diem. Ban nay chay tren may chu; noi nao giu duoc diem va bang tren card
    thi ghi de _scan() va holders() de khoi keo ca ma tran diem, ca bang ve."""

    # Diem cua mot cau hoi co giong het tung bit du lo co bao nhieu cau khong? Phep nhan ma tran
    # tren CPU (BLAS) doi cach cong theo kich co lo (lech ~1e-7) nen o day la False; nhan cua
    # card cong dung thu tu cho moi cau nen la True (GpuCompute).
    batch_bit_exact = False

    def hits(self, fields, name, queries, count, floor):
        """Moi cau hoi: (id, diem) cua moi muc >= floor."""
        found = []
        for row in self.scores(fields, name, queries, count, floor):
            ids = np.flatnonzero(row >= floor).astype(np.int32)
            found.append((ids, row[ids]))
        return found

    def _scan(self, fields, name, queries, count, floor):
        """Diem cua lo cau hoi, giu o noi tinh. Chi dung duoc toi lan tinh diem tiep theo."""
        return HostScores(self.scores(fields, name, queries, count, floor), floor)

    def search(self, fields, name, queries, used, floor, limit):
        """Moi cau hoi: (dong, diem) cua 'limit' muc giong nhat trong mat na 'used' va >= floor."""
        return self._scan(fields, name, queries, len(used), floor).top(used, limit)

    def retrieve(self, table, plan, name, queries, used, floor, seeds):
        """Tim 'seeds' muc giong nhat, duyet tu chung va tinh do giong cac muc duyet toi, noi nhau
        ngay noi tinh. Tra ve moi cau (dong, do giong, [(dong, diem)], via, do giong) hoac None cho
        cau can ghep tu cac buoc roi; None cho ca lo neu may tinh nay khong lam duoc."""
        return None

    def score_rows(self, fields, name, query, rows, floor, limit):
        """(dong, diem) cua 'limit' dong tot nhat >= floor trong 'rows' (tang dan), chi tinh diem
        cho cac dong do; None neu may tinh nay khong lam duoc (nguoi goi tu tinh tren may chu)."""
        return None

    def score_clusters(self, fields, name, query, index, probes, used, floor, limit):
        """Nhu score_rows cho cac cum gan 'query' nhat cua chi muc 'index' (SearchIndex) va cac dong
        da them / sua sau luc dung chi muc; None neu may tinh nay khong co cach nhanh hon."""
        return None

    def score_hits(self, fields, name, query, rows, floor):
        """(dong, diem) cua MOI dong trong 'rows' (tang dan) co diem >= floor, khong cat bot; None
        neu may tinh nay khong co cach nhanh hon tinh o may chu (nguoi goi tu tinh)."""
        return None

    def takers(self, fields, name, queries, table, r, new_rows, used, floor):
        """Xem HostScores.takers(); diem cua queries[q] voi truong 'name'."""
        with self.lock:
            return self._scan(fields, name, queries, len(used), floor).takers(table, r, new_rows,
                                                                              used)

    def relate(self, fields, table, relations, row, used, floor, limit):
        """Moi thu can de noi ban ghi 'row' vua ghi vao bang: own[r] = (dong, diem) cua danh sach
        cua chinh no (toi da 'limit', co the gom chinh no), takers[r] = cac danh sach khac phai
        doi vi no. Moi cap (truong dich, truong nguon) chi quet mot lan."""
        wanted = {}     # cap -> (quan he can danh sach rieng, quan he can danh sach bi anh huong)
        for r, (query, target) in enumerate(relations):
            wanted.setdefault((target, query), ([], []))[0].append(r)
            wanted.setdefault((query, target), ([], []))[1].append(r)
        own, takers = [None] * len(relations), [None] * len(relations)
        with self.lock:
            for (name, source), (tops, offers) in wanted.items():
                scan = self._scan(fields, name, fields[source][row:row + 1], len(used), floor)
                if tops:
                    found = scan.top(used, limit)[0]
                    for r in tops:
                        own[r] = found
                for r in offers:
                    takers[r] = scan.takers(table, r, [row], used)[0]
        return own, takers

    def holders(self, table, count, rows):
        """Moi quan he: cac ban ghi (trong 'count' dong dau) co danh sach chua mot trong 'rows'."""
        found, k = [], table.ids.shape[2]
        if not len(rows):           # lo toan ban ghi moi: khong ai giu dong nao bi bo
            return [np.zeros(0, np.int64) for _ in table.ids]
        if len(rows) != 1:
            flags = np.zeros(table.cut.shape[1] + 1, bool)     # o cuoi: cho o trong (-1)
            flags[rows] = True
        for ids in table.ids:
            if len(rows) == 1:      # moi dong chi nam mot lan trong mot danh sach
                found.append(np.flatnonzero(ids[:count].ravel() == rows[0]) // k)
            else:
                found.append(np.flatnonzero(flags[ids[:count]].any(axis=1)))
        return found

    def prepare_write(self, table):
        """Nap san nhung gi duong ghi can."""

    def walk(self, table, plan):
        """Duyet ca lo ngay tren noi giu bang (xem card_walk.py); None: noi goi tu duyet."""
        return None

    def prepare_walk(self, table):
        """Nap san nhung gi walk() can."""

    def drop_mirrors(self):
        """Bo cac ban sao giu o noi khac (noi dung/ban nen); khong dong bo nho nong cua nguoi dung."""

    def forget(self, name):
        """Bo ban sao cua mot truong khong dung nua (de tep goc cua no xoa duoc)."""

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

    def forget(self, name):
        with self.lock:
            if name in self._mirrors:
                self._bind()
                self._release(self._mirrors.pop(name)[1])
            self._dirty.pop(name, None)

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


CLUSTER_TOP_ROWS = 32_768   # tu ngan ung vien nay tro len moi chon top tren card (do o results/big_1000000/ann_topk_ab.json)
ORDERED_SHARE = 0.6     # ban sao vector xep theo cum chi dung khi <= 60% bo nho card con trong
GATHER_SHARE = 8    # tim co loc: chi tinh diem cho dong duoc loc khi chung <= 1/8 so dong (do 1 trieu x 768: results/big_1000000/gather.json)
_LANES = 4      # so dong moi luong khi doc cac cum xep lien khoi (1 cau x 4 dong: results/big_1000000/ann_order.json)
_TILE = 4       # so vector moi luong khi co nhieu cau hoi (16 cau x 4 vector: results/big_1000000/tiles.json)


def _score_source(width, height):
    """Moi luong tinh mot o 'width' cau hoi x 'height' vector: moi so doc len duoc dung cho ca o
    (do duoc: 8 x 8 nhanh gap 3 lan moi luong mot vector). Tung diem van cong theo dung thu tu
    i = 0..dim-1 nen giong nhau tung bit voi moi co o."""
    queries, rows = range(width), range(height)
    lines = ["def score(t: index, v: f32s, q: f32s, out: f32s, dim: i32, stride: i32, n: i32, "
             "tiles: i32):",
             f"    q0 = (t // tiles) * {width}",
             f"    r0 = (t % tiles) * {height}"]
    lines += [f"    r{b} = min(r0 + {b}, n - 1)" for b in rows[1:]]
    lines += [f"    s{a}_{b} = 0.0" for a in queries for b in rows]
    lines += ["    i = 0", "    at = 0", "    while i < dim:"]
    lines += [f"        a{a} = q[(q0 + {a}) * dim + i]" for a in queries]
    lines += ["        b0 = v[at + r0]"] + [f"        b{b} = v[at + r{b}]" for b in rows[1:]]
    lines += [f"        s{a}_{b} += b{b} * a{a}" for a in queries for b in rows]
    lines += ["        i += 1", "        at += stride"]
    for a in queries:
        lines.append(f"    out[(q0 + {a}) * n + r0] = s{a}_0")
        for b in rows[1:]:
            lines += [f"    if r0 + {b} < n:", f"        out[(q0 + {a}) * n + r0 + {b}] = s{a}_{b}"]
    return "\n".join(lines) + "\n"


# Rai lo vector da sua vao ban sao [dim, capacity]: moi luong mot so.
_PUT_SOURCE = """def put(t: index, v: f32s, x: f32s, rows: u32s, dim: i32, stride: i32):
    i = t // dim
    d = t % dim
    v[d * stride + i32(rows[i])] = x[t]
"""


# Lat khoi [n, dim] thanh [dim, n] ngay tren card (lat tren may chu cham ~0,5 GB/s): moi luong mot so.
_TURN_SOURCE = """def turn(t: index, v: f32s, x: f32s, n: i32, dim: i32):
    d = t // n
    r = t % n
    v[t] = x[r * dim + d]
"""


def _gather_source(width, height=1):
    """Chi tinh diem cho cac dong 'rows': moi luong 'height' dong x 'width' cau hoi (moi so doc len
    duoc dung cho ca 'width' cau; nhieu dong mot luong cho nhieu lan doc doc lap cung luc). Cong theo
    dung thu tu i = 0..dim-1 nhu _score_source nen diem giong het tung bit voi quet toan bo. Cau hoi
    cuoi cua lo thieu thi doc lai cau cuoi (bo qua); dong cuoi thieu thi doc lai dong cuoi."""
    queries, lanes = range(width), range(height)
    lines = ["def gather(t: index, v: f32s, q: f32s, rows: u32s, out: f32s, dim: i32, stride: i32, "
             "n: i32, asked: i32, tiles: i32):",
             "    q0 = (t // tiles) * " + str(width),
             "    h0 = (t % tiles) * " + str(height)]
    lines += [f"    j{b} = min(h0 + {b}, n - 1)" for b in lanes]
    lines += [f"    r{b} = i32(rows[j{b}])" for b in lanes]
    lines += [f"    p{a} = min(q0 + {a}, asked - 1) * dim" for a in queries]
    lines += [f"    s{a}_{b} = 0.0" for a in queries for b in lanes]
    lines += ["    i = 0", "    at = 0", "    while i < dim:"]
    lines += [f"        b{b} = v[at + r{b}]" for b in lanes]
    lines += [f"        a{a} = q[p{a} + i]" for a in queries]
    lines += [f"        s{a}_{b} += b{b} * a{a}" for a in queries for b in lanes]
    lines += ["        i += 1", "        at += stride"]
    for a in queries:
        for b in lanes:
            lines += [f"    if q0 + {a} < asked and h0 + {b} < n:",
                      f"        out[(q0 + {a}) * n + h0 + {b}] = s{a}_{b}"]
    return "\n".join(lines) + "\n"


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

    batch_bit_exact = True

    def __init__(self, synbit_path=None, width=16, score_bytes=256 << 20, pick_size=512, pick_cap=4,
                 max_runners=32, top_limit=256, walk_batch=8, write_rows=200_000, write_batch=8,
                 sparse_rows=200_000, vector_bytes=None, vector_share=0.6, stream_bytes=128 << 20,
                 retrieve_batch=2, front_size=4_000, gather_share=GATHER_SHARE,
                 ordered_share=ORDERED_SHARE, cluster_top_rows=CLUSTER_TOP_ROWS):
        """vector_bytes: tong so byte vector duoc giu san tren card; None thi lay vector_share
        (mac dinh 60%) cua bo nho card con trong luc dung lan dau. Truong vector lon hon phan con
        lai khong duoc nap len card ma duoc chuyen tung khoi stream_bytes len card de tinh diem
        (cham hon nhung chay duoc khi kho lon hon bo nho card; ket qua giong het tung bit so voi
        khi nam san tren card). top_limit: tim kiem xin nhieu muc hon thi keo ca hang diem ve may chu. walk_batch: lo
        duyet it cau hon thi chay tren CPU. write_rows, write_batch: phan loc khi ghi chi chay tren
        card khi kho co tu ngan nay dong tro len (loc "ai giu dong bi doi" ) hoac lo co tu ngan nay
        cau tro len (loc "ai nhan ban ghi moi"); duoi do phi goi card lon hon phan duoc loi
        (do: results/card_write.md). sparse_rows: kho tu ngan nay dong tro len thi diem cua phep
        ghi chi keo ve cac muc dat nguong, khong keo ca hang diem. gather_share: tim kiem co loc
        chi con <= 1/gather_share so dong thi chi tinh diem cho cac dong do (giong het tung bit
        voi quet toan bo); 0 la luon quet toan bo. ordered_share: tim gan dung (probes) giu them
        mot ban sao vector xep theo cum tren card de moi cum doc lien khoi; ban sao chi duoc dung
        khi no <= ordered_share so bo nho card con trong luc dung, 0 la khong dung.
        retrieve_batch: retrieve_many() co it cau hon thi ghep tu cac buoc roi thay vi noi thang
        tren card (results/retrieve.md).
        front_size: cau duyet co uoc tinh tu ngan nay ung vien tro len thi nhieu luong cung nom mot
        cau (card_front.py; nguong do: results/card_front.md).
        cluster_top_rows: tim gan dung co tu ngan dong ung vien nay tro len thi chon top ngay tren card."""
        super().__init__()
        self.cluster_fallbacks = 0   # so lan top card khong du de ket luan, phai loc o may chu
        self._allowed_ones = 0   # so muc dau cua bo dem 'ordered_allowed' da dat 1
        self._ordered = {}       # truong -> (chi muc, bo dem vector xep theo cum [dim, so dong])
        self.ordered_share, self.gather_share = ordered_share, gather_share
        self.cluster_top_rows = cluster_top_rows
        self.top_limit, self.walk_batch, self.write_rows = top_limit, walk_batch, write_rows
        self.write_batch, self.sparse_rows = write_batch, sparse_rows
        self.retrieve_batch, self.front_size = retrieve_batch, front_size
        self.vector_bytes, self.vector_share, self.stream_bytes = vector_bytes, vector_share, stream_bytes
        self.streamed = 0        # so lan tinh diem bang cach chuyen khoi (do va kiem thu)
        self._masks = {}         # khoa bo dem -> noi dung mat na dang nam tren card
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
        self._score = backends.Runner(self.gpu, rust_core.compile_source(_score_source(width, _TILE)))
        # Mot cau hoi don: khong phai tinh kem 'width - 1' hang 0.
        self._score_one = backends.Runner(self.gpu, rust_core.compile_source(_score_source(1, 1)))
        self._put = backends.Runner(self.gpu, rust_core.compile_source(_PUT_SOURCE))
        self._turn = backends.Runner(self.gpu, rust_core.compile_source(_TURN_SOURCE))
        self._gather = backends.Runner(self.gpu, rust_core.compile_source(_gather_source(width)))
        self._gather_one = backends.Runner(self.gpu, rust_core.compile_source(_gather_source(1)))
        self._gather_lanes = backends.Runner(
            self.gpu, rust_core.compile_source(_gather_source(1, _LANES)))
        self._pick = backends.Runner(self.gpu, rust_core.compile_source(_PICK_SOURCE))
        self._buffers = {}   # bo dem tam dung lai giua cac lan goi
        self._runners = OrderedDict()   # thuat toan rieng -> bo chay da nap (it dung nhat bi bo truoc)
        self._top = CardTop(self)
        self._walker = CardWalker(self)
        self._front = FrontWalker(self._walker)
        self._retriever = CardRetriever(self)
        self._writer = CardWriter(self)
        self._late = None
        from .card_codes import CardCodes
        self._codes = CardCodes(self)   # ban nen int8 cua truong qua lon (xem card_codes.py)
        self.compressed_search = True   # False: truong qua lon luon tinh bang cach chuyen khoi

    def compile(self, source):
        """Kernel noi bo cua synGraph -> bo chay tren card nay."""
        rust_core = synbit_module("rust_core", self.synbit_path)
        return self._backends.Runner(self.gpu, rust_core.compile_source(source))

    def mask(self, key, used):
        """Mat na bool nam san tren card (u32); chi chep lai phan doi."""
        buffer, seen = self._buffers.get(key), self._masks.get(key)
        if buffer is not None and seen is not None and len(seen) == len(used):
            changed = differences(seen, used)
            if not len(changed):
                return buffer
            breaks = np.flatnonzero(np.diff(changed) > 1)
            if len(breaks) < 8:     # it doan: chep tung doan; nhieu doan thi chep ca mat na
                for first, last in zip(changed[np.r_[0, breaks + 1]].tolist(),
                                       changed[np.r_[breaks, len(changed) - 1]].tolist()):
                    self._write_part(buffer, first, used[first:last + 1].astype(np.uint32))
                seen[changed] = used[changed]
                return buffer
        buffer = self._temporary(key, 4 * len(used))
        buffer.upload(used.astype(np.uint32))
        self._masks[key] = used.copy()
        return buffer

    def _write_part(self, buffer, at, words):
        """Chep mot doan vao giua bo dem (tu o 'at')."""
        self.gpu._ck(self.gpu.cu.cuMemcpyHtoD_v2(
            ctypes.c_uint64(buffer.ptr.value + 4 * at), words.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_size_t(words.nbytes)))

    def _vector_budget(self):
        """Tong byte vector duoc nam san tren card; do mot lan khi dung lan dau."""
        if self.vector_bytes is None:
            self._bind()
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            self.gpu._ck(self.gpu.cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)))
            self.vector_bytes = int(self.vector_share * free.value)
        return self.vector_bytes

    def oversize(self, name, matrix):
        """True neu nap truong nay len card se vuot ngan sach vector (cac truong khac da nam
        san tinh vao). Truong da nam san tren card thi khong bi doi sang stream."""
        mirror = self._mirrors.get(name)
        if mirror is not None and mirror[0] is matrix:
            return False
        held = sum(copy.nbytes for key, (_, copy) in self._mirrors.items() if key != name)
        held += self._codes.held_bytes(skip=name)
        return held + matrix.nbytes > self._vector_budget()

    def _stream_scores(self, fields, name, queries, count):
        """Diem [cau hoi, count] khi vector khong vua tren card: chuyen tung khoi dong len card,
        tinh bang chinh kernel nay (giong het tung bit) roi keo diem cua khoi ve may chu."""
        matrix = fields[name]
        dim = matrix.shape[1]
        self._bind()
        width, height, score = ((1, 1, self._score_one) if len(queries) == 1
                                else (self.width, _TILE, self._score))
        padded = -(-len(queries) // width) * width
        batch = np.zeros((padded, dim), np.float32)
        batch[:len(queries)] = queries
        q = self._temporary("q", batch.nbytes).upload(batch)
        result = np.empty((len(queries), count), np.float32)
        step = max(self.stream_bytes // (4 * dim), height)
        for first in range(0, count, step):
            last = min(first + step, count)
            n = last - first
            rows = np.ascontiguousarray(matrix[first:last])
            raw = self._temporary("stream_x", rows.nbytes).upload(rows)
            vectors = self._temporary("stream_v", rows.nbytes)
            spare = self._temporary("unused_turn", 4 * rows.size)
            self._turn.reset_status()
            self._turn.launch(rows.size, spare, [n, dim], [(vectors, rows.size), (raw, rows.size)])
            self._turn.check()
            out = self._temporary("stream_out", 4 * padded * n)
            tiles = -(-n // height)
            threads = padded // width * tiles
            unused = self._temporary("unused", 4 * threads)
            score.reset_status()
            score.launch(threads, unused, [dim, n, n, tiles],
                         [(vectors, rows.size), (q, batch.size), (out, padded * n)])
            score.check()
            result[:, first:last] = out.download(padded * n, np.float32).reshape(padded, n)[
                :len(queries)]
        self.streamed += 1
        return result

    def search(self, fields, name, queries, used, floor, limit):
        """Tinh diem va chon 'limit' muc ngay tren card: chi vai muc duoc keo ve."""
        if not len(queries) or not len(used) or limit > self.top_limit:
            return Hits.search(self, fields, name, queries, used, floor, limit)
        with self.lock:
            self._bind()
            if self.oversize(name, fields[name]):
                found = (self._codes.search(fields, name, queries, used, floor, limit)
                         if self.compressed_search else None)
                if found is None:
                    found = Hits.search(self, fields, name, queries, used, floor, limit)
                return found
            self._codes.forget(name)     # da nam san tren card: bo ban nen cu
            count = len(used)
            rows = self._few_rows(used)
            if rows is not None:
                return self._search_rows(fields, name, queries, rows, floor, limit)
            block = self.block_for(count)
            found = []
            for start in range(0, len(queries), block):
                part = queries[start:start + block]
                out = self._score_on_card(fields, name, part, count)
                found += CardScores(self, out, len(part), count, floor).top(used, limit)
            return found

    def score_rows(self, fields, name, query, rows, floor, limit):
        """Nhu Hits.score_rows, tinh tren card: diem giong het tung bit voi quet toan bo. None khi
        khong co dong nao, vector khong nam tron tren card, hoac limit vuot muc chon tren card."""
        if not len(rows) or limit > self.top_limit:
            return None
        with self.lock:
            self._bind()
            if self.oversize(name, fields[name]):
                return None
            self._codes.forget(name)
            return self._search_rows(fields, name, query[None], rows, floor, limit)[0]

    def score_hits(self, fields, name, query, rows, floor):
        """Tinh tren card diem cua cac dong 'rows' roi chi giu dong >= floor (giong het tung bit
        voi quet toan bo). Dung cho ghi gan dung (update_probes): doc vai nghin cot tren card
        thay vi keo tung hang vector tu RAM may chu. None khi vector khong nam tron tren card."""
        if not len(rows):
            return None
        with self.lock:
            self._bind()
            if self.oversize(name, fields[name]):
                return None
            self._codes.forget(name)
            ids, sims = self._search_rows(fields, name, query[None], rows, floor, len(rows))[0]
            order = np.argsort(ids)
            return ids[order], sims[order]

    def _few_rows(self, used):
        """Cac dong cua mat na 'used' neu chi con <= 1/gather_share so dong, khong thi None."""
        if not self.gather_share or np.count_nonzero(used) * self.gather_share > len(used):
            return None
        return np.flatnonzero(used)

    def _search_rows(self, fields, name, queries, rows, floor, limit):
        """Nhu quet toan bo roi chon, nhung chi tinh diem cho 'rows' (tang dan): doc it hon nhieu
        khi bo loc hep. Diem giong het tung bit voi quet toan bo (cung thu tu cong)."""
        matrix = fields[name]
        capacity, dim = matrix.shape
        vectors = self._sync(name, matrix)
        found = []
        for scores in self._gathered(vectors, matrix.size, capacity, dim, queries, rows):
            for row in scores:
                hit = row >= floor
                found.append(best(rows[hit], row[hit], limit))
        return found

    def _gathered(self, vectors, size, stride, dim, queries, rows, contiguous=False, keep=False):
        """Diem [cau hoi, len(rows)] (theo tung lo cau hoi) cua cac cot 'rows' trong bo dem
        'vectors' co bo cuc [dim, stride] va 'size' so. contiguous: cac cot gan nhau (cum xep san)
        nen moi luong lay nhieu dong cho 1 cau hoi (diem van giong het tung bit). keep: tra ve bo
        dem diem tren card (dung duoc toi lan tinh sau) thay vi keo ve may chu."""
        n = len(rows)
        listed = self._temporary("gather_rows", 4 * n).upload(rows.astype(np.uint32))
        block = max(self.score_bytes // (4 * n), 1)
        for start in range(0, len(queries), block):
            part = np.ascontiguousarray(queries[start:start + block], np.float32)
            if len(part) == 1 and contiguous:
                width, height, gather = 1, _LANES, self._gather_lanes
            else:
                width, height, gather = ((1, 1, self._gather_one) if len(part) == 1
                                         else (self.width, 1, self._gather))
            q = self._temporary("q", part.nbytes).upload(part)
            out = self._temporary("out", 4 * len(part) * n)
            tiles = -(-n // height)
            threads = -(-len(part) // width) * tiles
            unused = self._temporary("unused", 4 * threads)
            gather.reset_status()
            gather.launch(threads, unused, [dim, stride, n, len(part), tiles],
                          [(vectors, size), (q, part.size), (listed, n), (out, len(part) * n)])
            gather.check()
            yield out if keep else out.download(len(part) * n, np.float32).reshape(len(part), n)

    def score_clusters(self, fields, name, query, index, probes, used, floor, limit):
        """Tinh diem cac cum gan 'query' nhat tren ban sao xep theo cum (moi cum nam lien khoi nen
        doc nhanh hon nhieu so voi cac dong rai rac). Diem giong het tung bit voi score_rows; cac
        dong them / sua sau luc dung chi muc (ban sao khong co vector moi cua chung) van tinh o
        ban chinh. None khi khong dung duoc ban sao (xem ordered_share)."""
        if limit > self.top_limit or not self.ordered_share or not len(index.members):
            return None
        with self.lock:
            self._bind()
            matrix = fields[name]
            if self.oversize(name, matrix):
                return None
            self._sync(name, matrix)        # co ban chinh truoc roi moi xet ban sao
            held = self._ordered_copy(matrix, name, index)
            if held is None:
                return None
            self._codes.forget(name)
            order = index.layout()[0]
            positions = index.span(index.nearest(query, probes))
            ids, sims = np.empty(0, np.int64), np.empty(0, np.float32)
            if len(positions):
                ids, sims = self._best_clusters(held, matrix.shape[1], order, positions, query,
                                                used, index.changed_rows(), floor, limit)
            extra = index.changed_rows()
            extra = extra[used[extra]]
            if len(extra):
                more = self._search_rows(fields, name, query[None], extra, floor, limit)[0]
                ids, sims = best(np.concatenate((ids, more[0])), np.concatenate((sims, more[1])),
                                 limit)
            return ids, sims

    def _best_clusters(self, held, dim, order, positions, query, used, changed, floor, limit):
        """'limit' dong tot nhat trong 'positions' cua ban sao xep theo cum. Chon ngay tren card
        (chi vai muc duoc keo ve) roi bo dong da xoa / da sua (ban sao khong co vector moi cua
        chung). Card chon theo (diem, vi tri), con ket qua cuoi theo (diem, khoa), nen chi nhan
        khi moi dong bi cat deu cho diem thap hon han muc cuoi; khong thi tinh lai o may chu."""
        n = len(positions)
        big = n >= self.cluster_top_rows     # it ung vien: keo ve loc o may chu re hon mot lan chon
        scores = next(self._gathered(held, dim * len(order), len(order), dim, query[None],
                                     positions, contiguous=True, keep=big))
        if not big:
            return self._filtered(scores, order, positions, used, changed, floor, limit)
        k = min(self.top_limit, limit + max(limit, 16))
        allowed = self._temporary("ordered_allowed", 4 * n)
        if self._allowed_ones < n:
            allowed.upload(np.ones(n, np.uint32))
            self._allowed_ones = n
        rows_found, sims_found = self._top.select(scores, 1, n, allowed, floor, k)[0]
        rows = order[positions[rows_found]]
        keep = used[rows] & ~np.isin(rows, changed)
        ids, sims = best(rows[keep], sims_found[keep], limit)
        if len(sims_found) < k or (len(sims) >= limit and sims[limit - 1] > sims_found.min()):
            return ids, sims
        self.cluster_fallbacks += 1
        return self._filtered(scores.download(n, np.float32), order, positions, used, changed,
                              floor, limit)

    @staticmethod
    def _filtered(values, order, positions, used, changed, floor, limit):
        """Loc het o may chu: dong du nguong, con song, chua sua sau luc dung chi muc."""
        if values.ndim == 2:
            values = values[0]
        hit = np.flatnonzero(values >= floor)
        rows = order[positions[hit]]
        keep = used[rows] & ~np.isin(rows, changed)
        return best(rows[keep], values[hit][keep], limit)

    def _ordered_copy(self, matrix, name, index):
        """Bo dem vector cua 'index' xep theo cum [dim, so dong]; dung lan dau thi chep len card.
        None neu khong du cho (<= ordered_share bo nho con trong)."""
        held = self._ordered.get(name)
        if held is not None and held[0] is index:
            return held[1]
        self._drop_ordered(name)
        order, _ = index.layout()
        dim = matrix.shape[1]
        nbytes = 4 * dim * len(order)
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.gpu._ck(self.gpu.cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)))
        if nbytes > self.ordered_share * free.value:
            return None
        buffer = self.gpu.alloc(nbytes)
        try:
            block = max(self.score_bytes // (32 * dim), 1)
            for start in range(0, len(order), block):
                where = np.arange(start, min(start + block, len(order)), dtype=np.uint32)
                packed = np.ascontiguousarray(matrix[order[where]], np.float32)
                x = self._temporary("x", packed.nbytes).upload(packed)
                target = self._temporary("put_rows", where.nbytes).upload(where)
                unused = self._temporary("unused", packed.nbytes)
                self._put.reset_status()
                self._put.launch(packed.size, unused, [dim, len(order)],
                                 [(buffer, dim * len(order)), (x, packed.size),
                                  (target, len(where))])
                self._put.check()
        except BaseException:
            buffer.free()
            raise
        self._ordered[name] = (index, buffer)
        return buffer

    def _drop_ordered(self, name=None):
        """Giai phong ban sao xep theo cum cua 'name' (None: cua moi truong)."""
        for key in ([name] if name is not None else list(self._ordered)):
            held = self._ordered.pop(key, None)
            if held is not None:
                self._bind()
                held[1].free()

    def _scan(self, fields, name, queries, count, floor):
        if not len(queries) or count < self.sparse_rows:
            return super()._scan(fields, name, queries, count, floor)
        self._bind()
        if self.oversize(name, fields[name]):
            return super()._scan(fields, name, queries, count, floor)
        out = self._score_on_card(fields, name, queries, count)
        if count < self.write_rows or len(queries) < max(self.write_batch, 1):
            # Chi keo ve cac muc dat nguong (mot lan chep), loc nua o may chu.
            return SparseScores(self._writer.collect(out, len(queries), count, floor))
        return CardScores(self, out, len(queries), count, floor)

    def holders(self, table, count, rows):
        if count < self.write_rows or not len(rows) or not self._walker.fits(table):
            return super().holders(table, count, rows)
        with self.lock:
            self._bind()
            return self._writer.holders(table, count, rows)

    def prepare_write(self, table):
        with self.lock:
            self._bind()
            if table.cut.shape[1] >= self.write_rows and self._walker.fits(table):
                self._walker.graph(table)
                self._writer.prepare()
                self._top.prepare()

    def walk(self, table, plan):
        """Nhieu cau cung luc: moi cau mot luong (card_walk). Cau lon ma cach do khong nhan (it cau,
        hoac vuot gioi han moi luong): nhieu luong cung lam mot cau (card_front), lan luot tung cau.
        It cau nho: None, noi goi tu duyet tren CPU."""
        count = len(plan.starts)
        big = [walk_estimate(plan, len(seeds)) >= self.front_size for seeds in plan.starts]
        if count < self.walk_batch and not any(big):
            return None
        results = [None] * count

        def per_query(chosen):
            if len(chosen) < self.walk_batch:
                return
            part = copy.copy(plan)
            part.starts = [plan.starts[i] for i in chosen]
            for i, found in zip(chosen, self._walker.run(table, part) or ()):
                results[i] = found

        with self.lock:
            per_query(range(count))
            for i in range(count):
                if big[i] and results[i] is None:
                    results[i] = self._front.run(table, plan, plan.starts[i])
            # Mot cau rat nhieu hat giong lam ca lo bi tu choi: chay lai phan con lai khi da tach no.
            if any(big):
                per_query([i for i in range(count) if not big[i] and results[i] is None])
        return results

    def prepare_walk(self, table):
        with self.lock:
            self._bind()
            self._walker.prepare(table)

    def retrieve(self, table, plan, name, queries, used, floor, seeds):
        if len(queries) < self.retrieve_batch:
            return None
        with self.lock:
            return self._retriever.run(table, plan, name, queries, used, floor, seeds)

    def drop_mirrors(self):
        with self.lock:
            self._bind()
            self._front.close()
            self._walker.close()
            self._drop_ordered()
            for name in list(self._codes._held):
                self._codes.forget(name)
            super().drop_mirrors()

    def changed(self, name, row, matrix=None):
        super().changed(name, row, matrix)
        self._codes.changed(name, row, matrix)

    def forget(self, name):
        with self.lock:
            self._bind()
            self._drop_ordered(name)
            self._codes.forget(name)
            super().forget(name)

    def block_for(self, count):
        fit = self.score_bytes // (4 * max(count, 1))
        return max(fit - fit % self.width, self.width)

    def scores(self, fields, name, queries, count, floor):
        if not len(queries) or not count:
            return np.zeros((len(queries), count), np.float32)
        if self.oversize(name, fields[name]):
            return self._stream_scores(fields, name, queries, count)
        out = self._score_on_card(fields, name, queries, count)
        return out.download(len(queries) * count, np.float32).reshape(len(queries), count)

    def max_sim(self, fields, name, query_sets, count, starts, counts):
        """Diem cham muon tren card (xem parts.py): moi nhom cau hoi trong 'query_sets', moi doan
        [starts[i], +counts[i]) cua truong 'name' mot diem. Cau hoi cua moi nhom duoc noi lai va
        cham chung mot lan; tong cua tung nhom van cong theo thu tu cau cua nhom nen giong het
        tung bit so voi cham rieng. None neu truong khong vua tren card (noi goi tinh bang duong
        chuyen khoi)."""
        with self.lock:
            self._bind()
            if self.oversize(name, fields[name]):
                return None
            if self._late is None:
                self._late = self.compile(parts._LATE)
            docs = len(starts)
            first = self._temporary("late_start", 4 * docs).upload(starts.astype(np.int32))
            length = self._temporary("late_count", 4 * docs).upload(counts.astype(np.int32))
            total = self._temporary("late_total", 4 * docs * len(query_sets))
            queries = np.concatenate(query_sets)
            owner = np.repeat(np.arange(len(query_sets)), [len(q) for q in query_sets])
            begin = np.concatenate(([0], np.cumsum([len(q) for q in query_sets])[:-1]))
            block = min(self.block_for(count), len(queries))
            for at in range(0, len(queries), block):
                part = queries[at:at + block]
                scores = self._score_on_card(fields, name, part, count)
                # Lay sau khi cham: _score_on_card co the cap lai (va giai phong) bo dem nay.
                unused = self._temporary("unused", 4 * docs)
                for group in np.unique(owner[at:at + block]).tolist():
                    low = max(int(begin[group]), at)
                    high = min(int(begin[group]) + len(query_sets[group]), at + len(part))
                    self._late.reset_status()
                    self._late.launch(docs, unused, [high - low, count, int(low == begin[group]),
                                                     low - at, group * docs],
                                      [(scores, len(part) * count), (first, docs),
                                       (length, docs), (total, docs * len(query_sets))])
                    self._late.check()
            found = total.download(docs * len(query_sets), np.float32)
            return [found[group * docs:(group + 1) * docs] for group in range(len(query_sets))]

    def hits(self, fields, name, queries, count, floor):
        """Loc nguong ngay tren card: moi luong duyet mot phan cua mot hang diem va chi giu toi
        da 'cap' muc dat nguong; chi phan nay duoc keo ve. Hang nao co luong vuot 'cap' (nguong
        qua thap) thi tinh lai bang duong day du, nen ket qua van la tat ca muc >= floor."""
        if not len(queries) or not count:
            return [(np.zeros(0, np.int32), np.zeros(0, np.float32)) for _ in queries]
        if self.oversize(name, fields[name]):
            return Hits.hits(self, fields, name, queries, count, floor)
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
                if self.oversize(item.name, matrix):
                    raise ValueError(f"field {item.name} ({matrix.nbytes} bytes) does not fit the "
                                     "card vector budget; custom algorithms need it resident")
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
        if algorithm.program.returns == "none":     # khong tra gi thi khong chep 4 byte moi luong ve
            return None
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
        width, height, score = ((1, 1, self._score_one) if len(queries) == 1
                                else (self.width, _TILE, self._score))
        padded = -(-len(queries) // width) * width
        batch = np.zeros((padded, dim), np.float32)
        batch[:len(queries)] = queries
        q = self._temporary("q", batch.nbytes).upload(batch)
        out = self._temporary("out", 4 * padded * count)
        tiles = -(-count // height)
        threads = padded // width * tiles
        # Runner ghi gia tri tra ve cua moi luong vao bo dem dau tien: phai tach khoi 'out'.
        unused = self._temporary("unused", 4 * threads)
        score.reset_status()
        score.launch(threads, unused, [dim, capacity, count, tiles],
                     [(vectors, matrix.size), (q, batch.size), (out, padded * count)])
        score.check()
        return out

    def close(self):
        with self.lock:
            self._bind()
            self._free_states()
            for runner in self._runners.values():
                runner.close()
            self._runners = OrderedDict()
            self._top.close()
            self._retriever.close()
            self._writer.close()
            self._codes.close()
            if self._late is not None:
                self._late.close()
                self._late = None
            super().close()      # drop_mirrors() dong ca bo duyet
            for buffer in self._buffers.values():
                buffer.free()
            self._buffers, self._owner_key, self._masks = {}, None, {}
            self._allowed_ones = 0

    def _bind(self):
        """Ngu canh CUDA gan voi luong: luong khac luong tao ra phai gan lai truoc khi goi."""
        self.gpu._ck(self.gpu.cu.cuCtxSetCurrent(self._context))

    def _copy(self, matrix):
        return self.gpu.alloc(matrix.nbytes).upload(matrix.T)

    def _update(self, buffer, matrix, rows):
        capacity, dim = matrix.shape
        block = max(self.score_bytes // (32 * dim), 1)     # moi lo toi da 1/8 bo dem diem
        for start in range(0, len(rows), block):
            part = np.asarray(rows[start:start + block], np.uint32)
            packed = np.ascontiguousarray(matrix[part], np.float32)
            x = self._temporary("x", packed.nbytes).upload(packed)
            where = self._temporary("put_rows", part.nbytes).upload(part)
            unused = self._temporary("unused", packed.nbytes)
            self._put.reset_status()
            self._put.launch(packed.size, unused, [dim, capacity],
                             [(buffer, matrix.size), (x, packed.size), (where, len(part))])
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
