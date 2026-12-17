"""Kho ban ghi co bang canh luon dung: them, sua, xoa chi tinh lai phan bi anh huong.

Bat bien: sau moi thao tac, danh sach lang gieng giong bang dung lai tu dau tren cac ban ghi
con song. Rieng co 'cut' co the con bat sau khi muc bi an ngoai K da bi xoa (biet chac thi phai
quet them): chi ton mot lan quet du phong, khong doi ket qua. Danh sach co 'cut' luon day K muc.
Bang dung gan dung (ivf.py) chi co bat bien yeu hon: moi muc la dung, co the thieu.

Loi goi khong an toan khi nhieu luong cung dung; DurableStore them khoa.
"""
import concurrent.futures
import functools
import heapq
import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict

import numpy as np

from .algorithm import Dim, Rows, Stride
from .card_walk import WalkPlan
from . import graph
from .community import KERNEL_EDGES, louvain
from .compute import CpuCompute, GpuCompute, beaten
from .config import ChainConfig
from .edges import EdgeTable, best, fill_rows, write_list
from .files import replace_file
from .hybrid import diversify, fuse
from .index import SearchIndex
from .ivf import Ivf, fill_approximate
from .links import Links, sides
from .parts import PartStore
from .textindex import TextIndex
from .traverse import remember, table_neighbors, traverse
from .vectors import MemoryVectors

FORMAT_VERSION = 1
NORM_TOLERANCE = 1e-3
INITIAL_CAPACITY = 1024
MAX_ATTRIBUTES = 32         # thuoc tinh moi ban ghi
MAX_NAME_LENGTH = 64
MAX_VALUE_LENGTH = 256
MAX_INTEGER = 2**53         # so nguyen an toan trong JSON
MAX_TEXT_LENGTH = 1 << 20   # ky tu van ban moi ban ghi
SELECTIVE_SHARE = 64        # selective=True: tinh rieng cac dong duoc loc khi chung <= 1/64 so dong (results/selective.md)
HAND_OFF_SHARE = 16         # duong ngan nhat: NumPy chay toi khi mot buoc phai mo > 1/16 so nut canh
WHERE_MASKS = 32            # so mat na dieu kien where giu lai (xem _where_mask)
ANY_SIMILARITY = 1e-6       # tim lai: lay moi do giong duong, thu hang quyet dinh
PARALLEL_TEXT = 20_000      # tu so van ban nay tim lai chay phan tu khoa song song voi phan vector


@functools.lru_cache(maxsize=None)
def _side_thread():
    return concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="syngraph-text")


def plain_config(config):
    """Cau hinh dang JSON de so sanh voi ban da luu."""
    return json.loads(json.dumps(asdict(config)))


class EdgeStore:
    """Moi ban ghi co khoa (chuoi) do ung dung dat va mot so dong noi bo dung trong bang.
    So dong co the doi khi sua ban ghi (DurableStore), nen ung dung chi nen giu khoa.

    Truong vector bi thieu duoc luu la vector 0, khong khop voi ai (nen nguong phai > 0).
    """

    def __init__(self, config, dim, k, capacity=INITIAL_CAPACITY, compute=None, vectors=None):
        if config.threshold <= 0:
            raise ValueError("threshold must be > 0")
        if dim < 1 or k < 1 or capacity < 1:
            raise ValueError("dim, k and capacity must be >= 1")
        self.config, self.dim, self.k = config, dim, k
        self.compute = compute or CpuCompute()
        self.vectors = vectors or MemoryVectors()
        self.names = sorted({name for relation in config.relations for name in relation})
        self.fields = self.vectors.resize(self.names, None, capacity, dim)
        self.table = EdgeTable.empty(len(config.relations), capacity, k)
        self.alive = np.zeros(capacity, bool)
        self.keys = []          # dong -> khoa, None neu dong trong
        self.rows = {}          # khoa -> dong
        self._free = []         # dong dung lai duoc ngay
        self._placed = []       # dong da dinh truoc cho cac lan cap ke tiep, xem place_next
        self._retired = []      # dong cho ban chup moi roi moi dung lai (vectors.keeps_rows)
        self.attributes = {}    # khoa -> {ten: gia tri}, chi ban ghi co thuoc tinh
        self._attribute_codes = {}      # ten -> ma gia tri cua tung dong (-1: khong co)
        self._attribute_values = {}     # ten -> {gia tri: ma}
        self._where_masks = {}          # (dieu kien, so dong) -> mat na chi doc; xoa khi thuoc tinh doi
        self._links = Links()           # lien ket nguoi dung khai bao
        self._layout = 0                # doi khi cach xep khoa vao dong doi
        self._indexes = {}              # truong -> SearchIndex (tim gan dung, khong luu xuong dia)
        self._graphs = {}               # chon canh -> (dau van tay, GraphIndex), xem graph_index
        self._texts = TextIndex()       # van ban di kem ban ghi (tim theo tu khoa)
        self.parts = PartStore(getattr(self.vectors, "directory", None))     # nhieu vector / ban ghi

    @classmethod
    def build(cls, config, dim, k, records, compute=None, approximate=None):
        """Nap lan dau: ghi het vector roi tinh bang mot luot (nhanh hon upsert tung cai).
        records: day (khoa, {truong: vector}). approximate: Ivf(...) de dung gan dung."""
        capacity = max(len(records), 1) if hasattr(records, "__len__") else INITIAL_CAPACITY
        store = cls(config, dim, k, capacity=capacity, compute=compute)
        store.bulk_load(records, approximate)
        return store

    def bulk_load(self, records, approximate=None):
        """Chi cho kho chua tung co ban ghi. Loi giua chung de lai kho do dang: bo kho do."""
        if self.keys:
            raise ValueError("bulk_load needs an empty store")
        for record in records:
            key, vectors, attributes = self._unpack(record)
            checked = self.check(key, vectors)
            attributes = self.check_attributes(attributes) or {}
            if key in self.rows:
                raise ValueError(f"duplicate key: {key}")
            row = self._allocate(key)
            self._write(row, checked)
            self._set_attributes(row, key, attributes)
        used = self._used()
        if approximate is None:
            for r in range(len(self.config.relations)):
                fill_rows(self.table, self.fields, self.config, r, np.arange(len(used)), used,
                          self.compute)
        else:
            fill_approximate(self.table, self.fields, self.config, used, approximate)

    def __len__(self):
        return len(self.rows)

    def check(self, key, vectors):
        """Kiem khoa va vector truoc khi thay doi bat cu gi. Tra ve {truong: vector float32}."""
        if not isinstance(key, str):
            raise TypeError("key must be a string")
        if "\x00" in key:
            raise ValueError("key must not contain NUL characters")
        key.encode("utf-8")     # nua ky tu (surrogate) khong ghi ra tep duoc
        if not isinstance(vectors, Mapping):
            raise TypeError("vectors must be a mapping")
        unknown = set(vectors) - set(self.names)
        if unknown:
            raise ValueError(f"unknown fields: {sorted(unknown)}")
        return {name: self._check_vector(name, vector)
                for name, vector in vectors.items() if vector is not None}

    @staticmethod
    def _unpack(record):
        """(khoa, vector) hoac (khoa, vector, thuoc tinh) -> bo ba; thieu thuoc tinh la None."""
        if len(record) == 2:
            return (*record, None)
        if len(record) == 3:
            return tuple(record)
        raise ValueError("a record is (key, vectors) or (key, vectors, attributes)")

    def check_attributes(self, attributes):
        """Kiem thuoc tinh {ten: gia tri}; gia tri la chuoi hoac so nguyen (khong phai bool, so
        thuc: so sanh bang tren so thuc de sai). None giu nguyen, tra ve None. Tra ve ban sao."""
        if attributes is None:
            return None
        if not isinstance(attributes, Mapping):
            raise TypeError("attributes must be a mapping")
        if len(attributes) > MAX_ATTRIBUTES:
            raise ValueError(f"at most {MAX_ATTRIBUTES} attributes per record")
        checked = {}
        for name, value in attributes.items():
            self._check_attribute_name(name)
            self._check_attribute_value(name, value)
            checked[name] = value
        return checked

    @staticmethod
    def _check_attribute_name(name):
        if not isinstance(name, str):
            raise TypeError("attribute names must be strings")
        if not name or len(name) > MAX_NAME_LENGTH:
            raise ValueError(f"attribute names must have 1 to {MAX_NAME_LENGTH} characters")
        name.encode("utf-8")

    @staticmethod
    def _check_attribute_value(name, value):
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise TypeError(f"attribute {name}: value must be a string or an integer")
        if isinstance(value, str):
            if len(value) > MAX_VALUE_LENGTH:
                raise ValueError(f"attribute {name}: text longer than {MAX_VALUE_LENGTH}")
            value.encode("utf-8")
        elif abs(value) > MAX_INTEGER:
            raise ValueError(f"attribute {name}: integer outside +-2**53")

    @classmethod
    def check_where(cls, where):
        """{ten: gia tri hoac danh sach gia tri} -> {ten: [gia tri]}. Cac dieu kien la VA; cac gia
        tri trong mot danh sach la HOAC."""
        if not isinstance(where, Mapping):
            raise TypeError("where must be a mapping")
        checked = {}
        for name, wanted in where.items():
            cls._check_attribute_name(name)
            wanted = list(wanted) if isinstance(wanted, (list, tuple, set, frozenset)) else [wanted]
            for value in wanted:
                cls._check_attribute_value(name, value)
            checked[name] = wanted
        return checked

    def upsert(self, key, vectors, attributes=None):
        """Them hoac thay toan bo vector cua mot ban ghi. attributes: None giu thuoc tinh hien co,
        {} xoa het, con lai thay het. Tra ve so dong."""
        checked = self.check(key, vectors)
        attributes = self._resolve_attributes(key, self.check_attributes(attributes))
        row = old = self.rows.get(key)
        if row is not None:
            self._unlink(row)
            if self.vectors.keeps_rows:
                self._set_attributes(row, key, {})      # dong cu khong con mang thuoc tinh
                self.keys[row] = None
                self._retired.append(row)
                row = None
        if row is None:
            row = self._allocate(key)
        self._moved(key, old, row)
        self._write(row, checked)
        self._set_attributes(row, key, attributes)
        own, takers = self._relate(row)
        for r, ((ids, sims), offered) in enumerate(zip(own, takers)):
            other = ids != row
            write_list(self.table, r, row, ids[other], sims[other])
            self._offer(r, row, *offered)
        return row

    def _update_settings(self):
        """(cac cap (ten truong, truong nguon) cua quan he, settings chi muc moi truong); None neu
        co truong ma chi muc khong dat update_probes (khi do cap nhat quet het)."""
        relations = self.config.relations
        pairs = {pair for query, target in relations for pair in ((target, query), (query, target))}
        probes = {name: getattr(self._indexes.get(name), "settings", None) for name in
                  {name for name, _ in pairs}}
        if not all(settings is not None and settings.update_probes for settings in probes.values()):
            return pairs, None
        return pairs, probes

    def shares_scan(self):
        """Nhieu ban ghi moi co the dung chung mot lan quet (_upsert_many) ma ket qua van giong het
        them tung ban ghi: can tinh diem khong phu thuoc lo (card) va cap nhat khong di qua chi muc
        gan dung (khi do upsert tung ban ghi chi cham vai cum, con _upsert_many quet het)."""
        return self.compute.batch_bit_exact and self._update_settings()[1] is None

    def _relate(self, row):
        """Nhu compute.relate(). Neu chi muc cua moi truong can quet dat update_probes thi chi cham
        cac cum gan: nhanh hon nhieu o du lieu lon, nhung danh sach cua ban ghi va cua nguoi khac co
        the thieu muc nam o cum khong duoc cham (do: results/incremental.md)."""
        relations = self.config.relations
        pairs, probes = self._update_settings()
        if probes is None:
            return self.compute.relate(self.fields, self.table, relations, row, self._used(),
                                       self.config.threshold, self.k + 2)
        used, near = self._used(), {}
        for name, source in pairs:
            query = self.fields[source][row]
            index = self._indexes[name]
            rows = index.candidates(query, index.settings.update_probes)
            rows = np.sort(rows[used[rows]])
            found = self.compute.score_hits(self.fields, name, query, rows, self.config.threshold)
            if found is None:
                scores = self.fields[name][rows] @ query
                hit = scores >= self.config.threshold
                found = rows[hit], scores[hit]
            near[name, source] = found
        own, takers = [], []
        for r, (query, target) in enumerate(relations):
            ids, sims = near[target, query]
            own.append(best(ids, sims, self.k + 2))
            ids, sims = near[query, target]
            ids, sims = ids[ids != row], sims[ids != row]
            keep = ~beaten(self.table, r, ids, sims, row) | ~self.table.cut[r, ids]
            takers.append((ids[keep], sims[keep]))
        return own, takers

    def check_many(self, records):
        """Kiem het lo va so huu ban sao vector truoc khi sua kho."""
        checked, seen = [], set()
        for record in records:
            key, vectors, attributes = self._unpack(record)
            values = self.check(key, vectors)
            attributes = self._resolve_attributes(key, self.check_attributes(attributes))
            if key in seen:
                raise ValueError(f"duplicate key in batch: {key}")
            seen.add(key)
            checked.append((key, {name: value.copy() for name, value in values.items()},
                            attributes))
        return checked

    def upsert_many(self, records):
        """Them/sua theo lo, tra ve cac dong theo thu tu dau vao. Khoa trung bi tu choi.
        Loi tinh/cap phat sau kiem tra co the de lai kho do dang, can nap lai."""
        return self._upsert_many(self.check_many(records))

    def _upsert_many(self, records):
        """Dau vao da kiem tra; DurableStore dung sau khi ghi nhat ky."""
        if not records:
            return []
        old = np.array([self.rows[key] for key, _, _ in records if key in self.rows], np.int32)
        repairs = []
        for r, affected in enumerate(self.compute.holders(self.table, len(self.keys), old)):
            cut = self.table.cut[r, affected]
            repairs.append(affected[cut])
            # Danh sach khong bi cat biet du het cac muc con lai, khong can quet lai.
            for node in affected[~cut]:
                ids, sims = self.table.ids[r, node], self.table.sims[r, node]
                keep = (ids >= 0) & ~np.isin(ids, old)
                write_list(self.table, r, node, ids[keep], sims[keep])
        self.alive[old] = False
        self.table.ids[:, old] = -1
        self.table.sims[:, old] = 0
        self.table.cut[:, old] = False
        self.table.touch(old)
        rows = []
        for key, values, attributes in records:
            row = old_row = self.rows.get(key)
            if row is not None and self.vectors.keeps_rows:
                self._set_attributes(row, key, {})
                self.keys[row] = None
                self._retired.append(row)
                row = None
            if row is None:
                row = self._allocate(key)
            self._moved(key, old_row, row)
            self._write(row, values)
            self._set_attributes(row, key, attributes)
            rows.append(row)
        nodes = np.array(rows, np.int32)
        alive = self._used()
        for r, (query, target) in enumerate(self.config.relations):
            rebuild = np.union1d(nodes, repairs[r])
            rebuild = rebuild[alive[rebuild]]
            fill_rows(self.table, self.fields, self.config, r, rebuild, alive, self.compute)
            others = alive.copy()      # 'rebuild' vua tinh lai tu dau, khong can chao them
            others[rebuild] = False
            block = self.compute.block_for(len(alive))
            for start in range(0, len(nodes), block):
                part = nodes[start:start + block]
                found = self.compute.takers(self.fields, query, self.fields[target][part],
                                            self.table, r, part, others, self.config.threshold)
                offers = {}
                for new, (ids, sims) in zip(part, found):
                    late = beaten(self.table, r, ids, sims, new)
                    self.table.cut[r, ids[late]] = True
                    self.table.touch(ids[late])
                    for node, score in zip(ids[~late], sims[~late]):
                        new_ids, new_sims = offers.setdefault(int(node), ([], []))
                        new_ids.append(new)
                        new_sims.append(score)
                for node, (new_ids, new_sims) in offers.items():
                    ids, sims = self.table.ids[r, node], self.table.sims[r, node]
                    keep = ids >= 0
                    cut = self.table.cut[r, node]
                    write_list(self.table, r, node,
                               np.concatenate((ids[keep], np.array(new_ids, np.int32))),
                               np.concatenate((sims[keep], np.array(new_sims, np.float32))))
                    self.table.cut[r, node] |= cut
                    self.table.touch(node)
        return rows

    def check_link(self, source, target, kind, weight=1.0):
        """Kiem mot lien ket truoc khi thay doi bat cu gi; tra ve (nguon, dich, kieu, trong so)."""
        for key in (source, target):
            if not isinstance(key, str):
                raise TypeError("link ends must be record keys")
            if key not in self.rows:
                raise KeyError(key)
        if source == target:
            raise ValueError("a record cannot link to itself")
        self._check_link_kind(kind)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError("link weight must be a number")
        if not 0 < weight <= 1:
            raise ValueError("link weight must be > 0 and <= 1")
        return source, target, kind, float(weight)

    @staticmethod
    def _check_link_kind(kind):
        if not isinstance(kind, str):
            raise TypeError("link type must be a string")
        if not kind or len(kind) > MAX_NAME_LENGTH:
            raise ValueError(f"link type must have 1 to {MAX_NAME_LENGTH} characters")
        kind.encode("utf-8")

    def check_links(self, links):
        """Kiem ca lo; moi muc (nguon, dich, kieu) hoac (nguon, dich, kieu, trong so)."""
        checked, seen = [], set()
        for link in links:
            if len(link) not in (3, 4):
                raise ValueError("a link is (source, target, type) or (source, target, type, weight)")
            found = self.check_link(*link)
            if found[:3] in seen:
                raise ValueError(f"duplicate link in batch: {found[:3]}")
            seen.add(found[:3])
            checked.append(found)
        return checked

    def link(self, source, target, kind, weight=1.0):
        """Khai bao 'source' -[kind]-> 'target'; da co thi thay trong so."""
        self._links.add(*self.check_link(source, target, kind, weight))

    def link_many(self, links):
        """Nhieu lien ket; mot muc sai thi khong them muc nao."""
        for link in self.check_links(links):
            self._links.add(*link)

    def reinforce(self, updates, evidence, rate=None):
        """Cung co / lam yeu lien ket DA KHAI BAO khi co xac nhan tu ngoai. updates: [(nguon, dich,
        kieu, tin hieu trong [-1, 1])]; evidence: chuoi bat buoc (cai gi xac nhan); rate: buoc doi
        he so moi tin hieu (mac dinh 0,1). He so nam trong [0,25; 4]; trong so dung = min(1, trong
        so khai bao x he so). Mot muc sai thi khong doi muc nao. Tra ve so lien ket doi he so."""
        return self._links.reinforce(updates, evidence, rate)

    def decay_learned(self, fraction):
        """Keo moi he so hoc duoc ve 1 mot doan 'fraction' trong (0, 1]. Tra ve so lien ket doi."""
        return self._links.decay(fraction)

    def rollback_learned(self, version):
        """Ve trang thai he so o 'version' (xem learned_info()). Tra ve so lien ket doi."""
        return self._links.rollback(version)

    def learned_info(self):
        """{"version", "links": so lien ket co he so, "history": [(version, bang chung, so lien ket)]}."""
        learned = self._links.learned
        return {"version": learned.version, "links": len(learned.coef),
                "history": [(v, evidence, len(old)) for v, evidence, old in learned.history]}

    def unlink(self, source, target, kind):
        self._links.remove(source, target, kind)

    def links(self, key, direction="both"):
        """Lien ket cua mot ban ghi: [(nguon, dich, kieu, trong so)]. direction: out, in, both."""
        if key not in self.rows:
            raise KeyError(key)
        return self._links.listing(key, direction)

    def get(self, key):
        """Lay lai mot ban ghi: {"vectors": {truong: vector}, "attributes": {...}}. Truong khong co
        vector (luu la toan 0) khong co trong ket qua."""
        row = self.rows[key]
        found = {"vectors": {name: np.array(matrix[row]) for name, matrix in self.fields.items()
                             if matrix[row].any()},
                 "attributes": self.get_attributes(key)}
        if key in self._texts.texts:
            found["text"] = self._texts.texts[key]
        if self.parts.has(row):
            found["part_count"] = int(self.parts.count[row])
        return found

    def list_keys(self, after=None, limit=1000, allowed_keys=None, where=None):
        """Mot trang khoa theo thu tu chuoi, lay cac khoa lon hon 'after'. Dung khoa cuoi trang lam
        'after' cua trang sau; ghi xen giua cac trang khong lam lap hay sot khoa khong doi."""
        if after is not None and not isinstance(after, str):
            raise TypeError("after must be a key")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be an integer >= 1")
        allowed = self._allowed(allowed_keys, where)
        return heapq.nsmallest(limit, (
            key for key, row in self.rows.items()
            if (after is None or key > after) and (allowed is None or allowed[row])))

    def delete(self, key):
        row = self.rows.pop(key)
        self._layout += 1
        self._links.drop(key)
        self._unlink(row)
        self._set_attributes(row, key, {})
        self._texts.drop(key)
        self.parts.remove(row)
        self.keys[row] = None
        if self.vectors.keeps_rows:
            self._retired.append(row)
        else:
            self._write(row, {})
            self.alive[row] = False
            self._free.append(row)

    def prefetch(self, threads=4, block_bytes=16 << 20):
        """Doc truoc vector nam tren dia (memmap) vao bo nho dem cua he dieu hanh bang nhieu luong
        doc song song (doc ngau nhien/song song nhanh hon doc noi tiep tren SSD, xem
        results/disk_read.md). Khong doi du lieu. Tra ve so byte da cham toi."""
        matrices = [(matrix, len(self.keys)) for matrix in self.fields.values()]
        matrices.append((self.parts.matrix, self.parts.used))
        jobs = []
        for matrix, rows in matrices:
            if isinstance(matrix, np.memmap) and rows:
                step = max(block_bytes // (4 * matrix.shape[1]), 1)
                jobs += [(matrix, a, min(a + step, rows)) for a in range(0, rows, step)]
        if not jobs:
            return 0
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max(threads, 1)) as pool:
            list(pool.map(lambda job: float(job[0][job[1]:job[2]].sum(dtype=np.float64)), jobs))
        return sum(4 * (b - a) * matrix.shape[1] for matrix, a, b in jobs)

    def warm(self, prefetch=True, graph=False, threads=4):
        """Chay thu mot cau hoi tren moi truong de ban sao tren card / ban nen / trang tep duoc
        tao truoc, de cau hoi that dau tien khong phai tra gia. Khong doi trang thai kho.
        prefetch: doc truoc vector tren dia vao bo nho dem he dieu hanh (song song).
        graph: dung san chi muc do thi (de pagerank/duong di/thanh phan dau tien khong phai dung)."""
        used = len(self.keys)
        if used:
            if prefetch:
                self.prefetch(threads)
            if graph:
                self.graph_index()
            zero = np.zeros((1, self.dim), np.float32)
            for name in self.fields:
                self.compute.search(self.fields, name, zero, self._used(), 1.0, 1)
            if self.parts.records:
                self.parts.search(self.compute, np.zeros((1, self.parts.dim), np.float32), 1,
                                  self._used())
            self.compute.prepare_walk(self.table)
            self.compute.prepare_write(self.table)

    def run(self, algorithm, threads, scalars=(), arrays=()):
        """Chay thuat toan rieng tren vector cua kho (xem algorithm.py). Cac tham so Dim(), Rows()
        va Stride(truong) duoc thay bang gia tri hien tai cua kho. Tra ve gia tri moi luong."""
        resolved = []
        for value in scalars:
            if isinstance(value, Dim):
                value = self.dim
            elif isinstance(value, Rows):
                value = len(self.keys)
            elif isinstance(value, Stride):
                if value.field not in self.fields:
                    raise ValueError(f"unknown field: {value.field}")
                value = self.fields[value.field].shape[0]
            resolved.append(value)
        return self.compute.run_algorithm(algorithm, threads, resolved, list(arrays),
                                          self.fields, self.alive)

    def hot_state(self, kind, size, initial=None):
        """Bo nho nong tren noi tinh cua kho, dung lai giua cac lan run(); khong luu xuong dia."""
        return self.compute.state(kind, size, initial)

    def release_retired(self):
        """Goi sau khi ban chup tren dia khong con tro toi cac dong da bo."""
        self._free.extend(self._retired)
        self._retired = []

    # Vi tri dong anh huong toi bit cua diem (lam tron theo vi tri trong ma tran) va thu tu khi
    # bang diem, nen kho ben ghi dong vao nhat ky de chay lai va ban sao dat dung nhu may ghi.
    def next_rows(self, count):
        """Cac dong ma 'count' lan cap dong moi ke tiep se lay (count >= 1)."""
        free = self._free[-count:][::-1]
        return free + list(range(len(self.keys), len(self.keys) + count - len(free)))

    def reuses_retired(self, rows):
        """Trong 'rows' co dong da bo ma ban chup hien tai con tro toi khong."""
        return not set(self._retired).isdisjoint(rows)

    def place_next(self, rows):
        """Buoc cac lan cap dong moi ke tiep lay dung 'rows', theo thu tu. Chi ghi nho: so dong
        dang dung chi tang dung luc cap, vi no quyet dinh co cua phep nhan."""
        self._placed = rows[::-1]

    def neighbors(self, allowed=None, stats=None, min_strength=None):
        """Ham lang gieng cho traverse(). allowed: mat na theo dong (loc pham vi cua ung dung).
        Quan he la chi so quan he cua cau hinh, hoac (chieu, kieu lien ket)."""
        used = self._usable_rows(allowed)
        similar = table_neighbors(self.table, self.fields, used, self.config, stats, self.compute,
                                  min_strength)

        def neighbors(node, r):
            if isinstance(r, int):
                return similar(node, r)
            got = []
            for other, weight in self._links.of(self.keys[node], *r).items():
                row = self.rows[other]
                if used[row] and (min_strength is None or weight >= min_strength):
                    got.append((row, weight))
            got.sort(key=lambda pair: (-pair[1], pair[0]))
            return got[:self.config.per_node_limit]
        return neighbors

    def build_index(self, field, settings=None):
        """Dung (lai) chi muc tim gan dung cho mot truong; settings: Ivf(...). Tra ve thong tin."""
        if field not in self.names:
            raise ValueError(f"unknown field: {field}")
        index = SearchIndex(self.fields[field], self._used(), settings or Ivf())
        self._indexes[field] = index
        return index.info()

    def index_info(self):
        return {field: index.info() for field, index in self._indexes.items()}

    def has_index(self, field, settings=None):
        """Da co chi muc cua 'field' dung cung cai dat chua (None: cai dat mac dinh)."""
        index = self._indexes.get(field)
        return index is not None and index.settings == (settings or Ivf())

    def index_state(self):
        """Cac chi muc tim gan dung duoi dang mang de ghi vao ban chup: {ten: mang}."""
        found = {}
        meta = []
        for number, (field, index) in enumerate(self._indexes.items()):
            meta.append({"field": field, "settings": asdict(index.settings)})
            for name, array in index.state().items():
                found[f"index_{number}_{name}"] = np.asarray(array)
        if meta:
            found["index_meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), np.uint8)
        return found

    def restore_indexes(self, saved):
        """Nguoc voi index_state(); 'saved' co the la ban chup cu khong co chi muc. Goi truoc khi
        chay lai nhat ky de cac dong sua sau ban chup duoc danh dau 'changed'."""
        if "index_meta" not in saved:
            return
        for number, item in enumerate(json.loads(saved["index_meta"].tobytes())):
            field = item["field"]
            if field not in self.names:
                raise ValueError(f"search index saved for an unknown field: {field}")
            state = {name: saved[f"index_{number}_{name}"]
                     for name in ("centroids", "sizes", "members", "changed", "indexed")}
            if state["centroids"].shape[1:] != (self.dim,):
                raise ValueError(f"search index of {field} has the wrong dimension")
            self._indexes[field] = SearchIndex.from_state(Ivf(**item["settings"]), state,
                                                          len(self.keys))

    # ---- thuat toan do thi (xem graph.py)

    def graph_index(self, allowed_keys=None, where=None, min_strength=None, relations=None,
                    links=None, direction="out"):
        """Chi muc do thi cua cac canh da chon; dung lai neu bang canh / lien ket chua doi.
        Khi co pham vi (allowed_keys, where) thi dung moi, khong nho lai."""
        _, kinds = self._route(min_strength=min_strength, relations=relations, links=links,
                               direction=direction)
        allowed = self._allowed(allowed_keys, where)
        if allowed is None:
            signature = (tuple(kinds), min_strength)
            # Them/xoa/chuyen dong doi _layout; sua bang canh doi table.version.
            stamp = (id(self.table), self.table.version, self._links.version, self._layout)
            cached = self._graphs.get(signature)
            if cached is not None and cached[0] == stamp:
                return cached[1]
            built = graph.build_index(self, kinds, min_strength, self._used().copy())
            for old in self._graphs.values():
                old[1].release()
            self._graphs = {signature: (stamp, built)}      # mot chi muc dung lai la du
            return built
        return graph.build_index(self, kinds, min_strength, self._usable_rows(allowed))

    def _graph_engine(self, engine):
        if engine not in (None, "auto", "numpy", "kernel"):
            raise ValueError("engine must be 'auto', 'numpy' or 'kernel'")
        if engine in (None, "auto"):
            return "kernel" if isinstance(self.compute, GpuCompute) else "numpy"
        return engine

    def graph_info(self, **scope):
        return self.graph_index(**scope).info()

    def _pagerank_args(self, limit, damping, iterations, tolerance):
        if isinstance(damping, bool) or not 0 < damping < 1:
            raise ValueError("damping must be between 0 and 1")
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
            raise ValueError("iterations must be an integer >= 1")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be an integer >= 1")
        if isinstance(tolerance, bool) or not 0 <= tolerance < math.inf:
            raise ValueError("tolerance must be finite and >= 0")

    def _teleport(self, g, personalize):
        """Vector 'nhay ve' (tong 1) tu danh sach khoa / {khoa: trong so}; None neu rong."""
        tele = np.zeros(g.n, np.float64)
        if personalize is None:
            tele[g.live] = 1.0
        else:
            weights = dict.fromkeys(personalize, 1.0) if not isinstance(personalize, Mapping) \
                else dict(personalize)
            for key, weight in weights.items():
                if key not in self.rows:
                    raise KeyError(key)
                if isinstance(weight, bool) or not 0 < weight < math.inf:
                    raise ValueError("personalize weights must be finite and > 0")
                if g.live[self.rows[key]]:
                    tele[self.rows[key]] += weight
        if not tele.sum():
            return None
        return tele / tele.sum()

    def _ranked(self, g, rank, limit, done, delta, engine):
        # Chi sap xep nhom dung dau (nguong = diem thu 'limit' lon nhat; gom ca cac dong bang diem
        # nguong de giu thu tu: diem giam dan, dong nho truoc), thay vi sap xep ca trieu dong.
        score = np.where(g.live, rank.astype(np.float64), -np.inf)
        count = min(limit, int(g.live.sum()))
        if count == 0:
            candidates = np.arange(0)
        elif count < g.n:
            threshold = np.partition(score, g.n - count)[g.n - count]
            candidates = np.flatnonzero(score >= threshold)
        else:
            candidates = np.arange(g.n)
        order = candidates[np.lexsort((candidates, -score[candidates]))]
        order = order[g.live[order]][:limit]
        return {"ranks": [(self.keys[row], float(rank[row])) for row in order],
                "iterations": int(done), "delta": float(delta), "engine": engine}

    def pagerank(self, limit=10, damping=0.85, iterations=50, tolerance=1e-6, personalize=None,
                 engine=None, **scope):
        """Diem PageRank cua cac ban ghi (tong = 1). personalize: danh sach khoa hoac {khoa: trong
        so}: nhay ngau nhien chi quay ve cac khoa nay (xep hang theo do gan chung).
        Tra ve {"ranks": [(khoa, diem)] giam dan, "iterations", "delta", "engine"}."""
        return self.pagerank_many(limit, damping, iterations, tolerance, [personalize], engine,
                                  **scope)[0]

    def pagerank_many(self, limit=10, damping=0.85, iterations=50, tolerance=1e-6,
                      personalizations=(None,), engine=None, split_hubs=None, max_columns=None,
                      **scope):
        """PageRank cho nhieu bo 'nhay ve' cung luc (moi phan tu cua personalizations nhu
        'personalize' cua pagerank). Tren card, mot lan doc canh phuc vu moi bo; moi bo cho dung
        ket qua nhu goi rieng (cung don vi so, cung so vong). split_hubs: so canh toi da moi
        luong cho nut nhieu canh vao (tuy chon; doi thu tu cong nen lech o bit cuoi so voi
        khong chia). Tra ve danh sach ket qua cung dang voi pagerank()."""
        self._pagerank_args(limit, damping, iterations, tolerance)
        if split_hubs is not None and (isinstance(split_hubs, bool) or not isinstance(split_hubs, int)
                                       or split_hubs < 2):
            raise ValueError("split_hubs must be an integer >= 2")
        engine = self._graph_engine(engine)
        g = self.graph_index(**scope)
        teles = [self._teleport(g, item) for item in personalizations]
        results = [None] * len(teles)
        todo = [i for i, tele in enumerate(teles) if tele is not None]
        for i in range(len(teles)):
            if teles[i] is None:
                results[i] = {"ranks": [], "iterations": 0, "delta": 0.0, "engine": engine}
        if engine == "kernel":
            # gioi han bo nho: ~ (cur, nxt, tele) 12 byte moi (nut, cot), toi da ~256 MB moi lan
            width = max_columns or max(1, (256 << 20) // (12 * max(g.n, 1)))
            for start in range(0, len(todo), width):
                part = todo[start:start + width]
                tele = np.stack([teles[i] for i in part], axis=1)
                rank, done, delta = graph.pagerank_kernel_many(
                    self, g, damping, iterations, tolerance, tele, split=split_hubs)
                for column, i in enumerate(part):
                    results[i] = self._ranked(g, rank[:, column], limit, done[column],
                                              delta[column], engine)
        else:
            for i in todo:
                rank, done, delta = graph.pagerank_numpy(g, damping, iterations, tolerance,
                                                         teles[i])
                results[i] = self._ranked(g, rank, limit, done, delta, engine)
        return results

    def shortest_path(self, source, target, max_depth=None, engine=None, **scope):
        """Duong it buoc nhat tu 'source' den 'target' theo canh co huong da chon. Nhieu duong
        bang nhau thi lay duong co dong nho nhat o moi buoc (ket qua on dinh). Tra ve
        {"hops", "path": [khoa], "strengths": [do manh moi buoc]} hoac None neu khong toi duoc."""
        for key in (source, target):
            if key not in self.rows:
                raise KeyError(key)
        automatic = engine in (None, "auto")
        engine = self._graph_engine(engine)
        g = self.graph_index(**scope)
        a, b = self.rows[source], self.rows[target]
        if not (g.live[a] and g.live[b]):
            return None
        depth = g.n if max_depth is None else max_depth
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
            raise ValueError("max_depth must be an integer >= 0")
        if a == b:
            return {"hops": 0, "path": [source], "strengths": []}
        if engine == "kernel" and not automatic:
            dist = graph.bfs_kernel(self, g, a, b, depth)
            rows = graph.walk_back(g, dist, b) if dist[b] >= 0 else None
        else:
            # Mac dinh: tim hai dau bang NumPy chi cham vai nghin nut (ket qua giong het, xem
            # shortest_rows). Tren card, neu ca hai phia deu phai mo qua nhieu canh thi quay ve tim mot
            # dau: NumPy vai buoc dau roi noi tiep tren card (xem bfs_levels).
            budget = g.n // HAND_OFF_SHARE if engine == "kernel" else None
            rows, done = graph.shortest_rows(g, a, b, depth, budget)
            if not done:
                dist, level, done = graph.bfs_levels(g, a, b, depth, budget)
                if not done:
                    dist = graph.bfs_kernel(self, g, a, b, depth, dist, level)
                else:
                    engine = "numpy"
                rows = graph.walk_back(g, dist, b) if dist[b] >= 0 else None
            else:
                engine = "numpy"
        if rows is None:
            return None
        strengths = []
        for here, there in zip(rows, rows[1:]):
            span = g.out.idx[g.out.ptr[here]:g.out.ptr[here + 1]] == there
            strengths.append(float(g.out.w[g.out.ptr[here]:g.out.ptr[here + 1]][span].max()))
        return {"hops": len(rows) - 1, "path": [self.keys[row] for row in rows],
                "strengths": strengths, "engine": engine}

    def components(self, limit=10, sample=5, engine=None, **scope):
        """Cac thanh phan lien thong (bo qua chieu canh). Tra ve {"count", "sizes": [..], "largest":
        [{"size", "keys": [toi da 'sample' khoa dau]}]} voi 'limit' thanh phan lon nhat."""
        engine = self._graph_engine(engine)
        g = self.graph_index(**scope)
        if not g.live.any():
            return {"count": 0, "sizes": [], "largest": [], "engine": engine}
        label = graph.components_kernel(self, g) if engine == "kernel" \
            else graph.components_numpy(g)
        live_rows = np.flatnonzero(g.live)
        labels, counts = np.unique(label[live_rows], return_counts=True)
        order = np.lexsort((labels, -counts))[:limit]
        largest = []
        for position in order:
            members = live_rows[label[live_rows] == labels[position]]
            largest.append({"size": int(counts[position]),
                            "keys": [self.keys[row] for row in members[:sample]]})
        return {"count": len(labels), "sizes": [item["size"] for item in largest],
                "largest": largest, "engine": engine}

    # ---- van ban va nhieu vector di kem ban ghi

    def check_text(self, key, text):
        """Kiem truoc khi ghi; None hoac chuoi rong la xoa. Tra ve chuoi."""
        if key not in self.rows:
            raise KeyError(key)
        if text is None:
            return ""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError(f"text longer than {MAX_TEXT_LENGTH} characters")
        text.encode("utf-8")
        return text

    def check_texts(self, records):
        """records: [(khoa, van ban)], khoa khac nhau."""
        checked = [(key, self.check_text(key, text)) for key, text in records]
        if len({key for key, _ in checked}) != len(checked):
            raise ValueError("duplicate key in batch")
        return checked

    def set_text(self, key, text):
        """Dat van ban cua mot ban ghi da co (cho tim theo tu khoa). None hoac "" la xoa."""
        self._texts.set(key, self.rows.get(key), self.check_text(key, text))

    def set_texts(self, records):
        for key, text in self.check_texts(records):
            self._texts.set(key, self.rows[key], text)

    def check_parts(self, records):
        """records: [(khoa, danh sach vector hoac None)]. Kiem het truoc khi ghi: khoa co that,
        khong lap, moi vector do dai 1 va cung so chieu (chung cho ca kho)."""
        checked, seen, dim = [], set(), self.parts.dim
        for key, vectors in records:
            if key not in self.rows:
                raise KeyError(key)
            if key in seen:
                raise ValueError(f"duplicate key in batch: {key}")
            seen.add(key)
            found = self.parts.check(vectors)
            if len(found):
                if dim is not None and found.shape[1] != dim:
                    raise ValueError(f"parts must be vectors of {dim} values")
                dim = found.shape[1]
            checked.append((key, found))
        return checked

    def set_parts(self, key, vectors):
        """Thay danh sach vector phu cua mot ban ghi (vi du moi doan / moi tu mot vector), dung
        cho search_parts. None hoac [] la xoa."""
        self.set_parts_many([(key, vectors)])

    def set_parts_many(self, records):
        for key, vectors in self.check_parts(records):
            self.parts.set(self.rows[key], vectors, self.compute)

    def get_parts(self, key):
        return self.parts.get(self.rows[key])

    def search_parts(self, queries, limit, allowed_keys=None, where=None):
        """Cham diem muon (MaxSim): diem ban ghi = tong, theo tung vector cau hoi, cua do giong lon
        nhat voi mot vector phu cua ban ghi. Tra ve [(khoa, diem)] giam dan."""
        return self.search_parts_many([queries], limit, allowed_keys, where)[0]

    def search_parts_many(self, query_sets, limit, allowed_keys=None, where=None):
        """Nhu search_parts() cho nhieu nhom cau hoi cung bo loc: vector cua ban ghi chi doc/cham
        mot lan cho ca lo; ket qua moi nhom giong het tung bit so voi hoi rieng."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be an integer >= 1")
        query_sets = [self._check_queries(queries) for queries in query_sets]
        if not query_sets:
            return []
        used = self._filtered(allowed_keys, where)
        if not self.parts.records or not used.any():
            return [[] for _ in query_sets]
        return [[(self.keys[row], float(score)) for row, score in zip(rows.tolist(),
                                                                      scores.tolist())]
                for rows, scores in self.parts.search_many(self.compute, query_sets, limit, used)]

    def hybrid_search(self, limit, vectors=None, text=None, parts=None, weights=None,
                      text_weight=1.0, parts_weight=1.0, candidates=None, diversity=0.0,
                      diversity_field=None, min_score=None, allowed_keys=None, where=None,
                      probes=None, rank_constant=60):
        """Gop nhieu cach tim thanh mot bang xep hang (RRF), roi tuy chon bot cac ket qua trung y
        (MMR). vectors: {truong: vector cau hoi}; text: chuoi (BM25); parts: danh sach vector
        (MaxSim). weights: {truong: trong so}; text_weight, parts_weight cho hai nguon kia.
        candidates: moi nguon lay chung nay muc (mac dinh max(5 * limit, 50)). diversity trong
        [0, 1]; do giong giua cac ket qua do tren 'diversity_field' (mac dinh truong dau tien trong
        'vectors'). min_score: nguong do giong cho nguon vector. Tra ve [(khoa, diem gop)]."""
        return self.hybrid_search_many(
            [{"vectors": vectors, "text": text, "parts": parts}], limit, weights=weights,
            text_weight=text_weight, parts_weight=parts_weight, candidates=candidates,
            diversity=diversity, diversity_field=diversity_field, min_score=min_score,
            allowed_keys=allowed_keys, where=where, probes=probes, rank_constant=rank_constant)[0]

    def hybrid_search_many(self, requests, limit, weights=None, text_weight=1.0, parts_weight=1.0,
                           candidates=None, diversity=0.0, diversity_field=None, min_score=None,
                           allowed_keys=None, where=None, probes=None, rank_constant=60):
        """Nhu hybrid_search() cho nhieu cau cung tuy chon va bo loc. requests: danh sach
        {"vectors", "text", "parts"} (thieu khoa la None). Ket qua moi cau giong het tung bit so voi
        hoi rieng; phan dung chung duoc lam mot lan: tim tu khoa ca lo (thong ke pham vi mot lan),
        cham nhieu vector ca lo (vector ban ghi doc/cham mot lan), va tren may tinh ma diem moi cau
        khong phu thuoc lo (compute.batch_bit_exact) thi moi truong vector tinh ca lo."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be an integer >= 1")
        candidates = max(5 * limit, 50) if candidates is None else candidates
        if isinstance(candidates, bool) or not isinstance(candidates, int) or candidates < limit:
            raise ValueError("candidates must be an integer >= limit")
        if isinstance(diversity, bool) or not 0 <= diversity <= 1:
            raise ValueError("diversity must be between 0 and 1")
        if isinstance(rank_constant, bool) or not 0 <= rank_constant < math.inf:
            raise ValueError("rank_constant must be finite and >= 0")
        floor = ANY_SIMILARITY if min_score is None else min_score
        if not floor > 0:
            raise ValueError("min_score must be > 0")
        weights = dict(weights or {})
        plans = [self._hybrid_plan(request, weights, text_weight, parts_weight, diversity,
                                   diversity_field) for request in requests]
        if not plans:
            return []
        used = self._filtered(allowed_keys, where)
        if not used.any():
            return [[] for _ in plans]
        filtered = allowed_keys is not None or where is not None
        rankings = [[] for _ in plans]
        texts = [i for i, plan in enumerate(plans) if plan["text"] is not None]
        sets = [i for i, plan in enumerate(plans) if plan["parts"] is not None]
        found_words, pending = None, None
        if texts:
            # Khong loc thi moi van ban deu duoc phep: dung thong ke cong san, khoi quet lai.
            words = functools.partial(self._texts.search_many, [plans[i]["text"] for i in texts],
                                      candidates, used if filtered else None)
            # Kho lon va con phan vector: tim tu khoa tren luong phu trong luc tinh vector.
            if (len(texts) < len(plans) or any(plan["queries"] or plan["parts"] is not None
                                               for plan in plans)) \
                    and len(self._texts) >= PARALLEL_TEXT:
                pending = _side_thread().submit(words)
        try:
            by_field = {}
            for i, plan in enumerate(plans):
                for name, query in plan["queries"].items():
                    by_field.setdefault(name, []).append((i, query))
            vector_rows = {}
            for name, asked in by_field.items():
                if probes is None and self.compute.batch_bit_exact and len(asked) > 1:
                    found = self.compute.search(self.fields, name,
                                                np.stack([query for _, query in asked]), used,
                                                floor, candidates)
                    rows = [ids for ids, _ in found]
                elif probes is None:
                    rows = [self.compute.search(self.fields, name, query[None], used, floor,
                                                candidates)[0][0] for _, query in asked]
                else:
                    rows = [self._search_index(query, name, candidates, floor, used, filtered,
                                               probes)[0] for _, query in asked]
                for (i, _), ids in zip(asked, rows):
                    vector_rows[i, name] = ids.tolist()
            for i, plan in enumerate(plans):
                rankings[i] += [vector_rows[i, name] for name in plan["queries"]]
        finally:
            if pending is not None:     # khong de luong phu con doc kho sau khi ham tra ve
                concurrent.futures.wait([pending])
        if texts:
            found_words = pending.result() if pending is not None else words()
            for i, (rows, _) in zip(texts, found_words):
                rankings[i].append(rows.tolist())
        if sets:
            if self.parts.records:
                found = self.parts.search_many(self.compute, [plans[i]["parts"] for i in sets],
                                               candidates, used)
            else:
                found = [(np.zeros(0, np.int64), None)] * len(sets)
            for i, (rows, _) in zip(sets, found):
                rankings[i].append(rows.tolist())
        answers = []
        for plan, ranking in zip(plans, rankings):
            merged = fuse(ranking, plan["shares"], rank_constant)
            if diversity and merged:
                merged = self._diverse(merged[:candidates], plan["diversity_field"], limit,
                                       diversity)
            answers.append([(self.keys[row], float(score)) for row, score in merged[:limit]])
        return answers

    def _diverse(self, merged, field, limit, diversity):
        """MMR tren [(dong, diem)] da xep: bot cac muc trung y theo vector 'field'."""
        chosen = diversify(np.array(self.fields[field][[row for row, _ in merged]]),
                           np.array([score for _, score in merged]), limit, diversity)
        return [merged[i] for i in chosen]

    def retrieve(self, vector, field, limit, **options):
        """Tim theo vector -> duyet lien ket tu cac muc tim duoc -> xep hang lai, trong mot lan goi.
        Tuy chon va ket qua: xem retrieve_many()."""
        return self.retrieve_many([vector], field, limit, **options)[0]

    def retrieve_many(self, vectors, field, limit, seeds=10, min_score=None, allowed_keys=None,
                      where=None, vector_weight=1.0, graph_weight=1.0, diversity=0.0,
                      rank_constant=60, probes=None, paths=False, **walk):
        """Voi moi cau hoi: (1) lay 'seeds' ban ghi co vector 'field' giong nhat (>= min_score);
        (2) duyet tu chung nhu expand(), diem hat giong la do giong; (3) xep hang lai ca hat giong
        lan ban ghi duyet toi bang RRF cua hai thu hang: do giong voi cau hoi (trong so
        vector_weight) va diem duong di (graph_weight; hat giong tinh bang do giong cua no), roi tuy
        chon MMR (diversity). walk: max_hops, min_strength, relations, links, direction. Tra ve
        moi cau [(khoa, diem gop)], paths=True thi [(khoa, diem gop, duong di)] (hat giong: []).

        Tren card, ca ba buoc noi nhau ngay tren card (card_retrieve.py), may chu chi nhan so dong
        va diem; ket qua giong het tung bit so voi ghep search() -> expand() -> tinh diem. Card
        khong lam duoc (tim gan dung, bo loc rat hep, truong qua lon...) thi ghep nhu vay."""
        if field not in self.names:
            raise ValueError(f"unknown field: {field}")
        for name, value in (("limit", limit), ("seeds", seeds)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        for name, value in (("vector_weight", vector_weight), ("graph_weight", graph_weight),
                            ("rank_constant", rank_constant)):
            if isinstance(value, bool) or not 0 <= value < math.inf:
                raise ValueError(f"{name} must be finite and >= 0")
        if isinstance(diversity, bool) or not 0 <= diversity <= 1:
            raise ValueError("diversity must be between 0 and 1")
        floor = ANY_SIMILARITY if min_score is None else min_score
        if not floor > 0:
            raise ValueError("min_score must be > 0")
        hops, kinds = self._route(**walk)
        queries = [self._check_vector(field, vector) for vector in vectors]
        used = self._used()
        allowed = self._allowed(allowed_keys, where)
        if allowed is not None:
            used = used & allowed
        if not queries or not used.any():
            return [[] for _ in queries]

        min_strength = walk.get("min_strength")

        def plan(starts):
            return WalkPlan(starts, self._usable_rows(allowed), kinds, hops, self.config,
                            min_strength, paths, self._link_lists,
                            (self._links, self._links.version, self._layout), self.fields)

        done = [None] * len(queries)
        if probes is None:
            done = self.compute.retrieve(self.table, plan([]), field, queries, used, floor,
                                         seeds) or done
        rest = [i for i, found in enumerate(done) if found is None]
        if rest:
            composed = self._compose(plan, [queries[i] for i in rest], field, used, floor, seeds,
                                     allowed, probes)
            for i, found in zip(rest, composed):
                done[i] = found
        answers = []
        for hits, sims, found, via, found_sims in done:
            answers.append(self._rerank(field, hits, sims, found, via, found_sims, limit,
                                        (vector_weight, graph_weight), rank_constant, diversity,
                                        paths))
        return answers

    def _compose(self, plan, queries, field, used, floor, seeds, allowed, probes):
        """retrieve() ghep tu cac buoc roi (ban tham chieu cua duong tren card): tim, duyet, tinh do
        giong cua ban ghi duyet toi. Tra ve moi cau (dong hat giong, do giong, [(dong, diem duong
        di)], via, do giong cac dong do)."""
        if probes is None and self.compute.batch_bit_exact and len(queries) > 1:
            found = self.compute.search(self.fields, field, np.stack(queries), used, floor, seeds)
        elif probes is None:
            found = [self.compute.search(self.fields, field, query[None], used, floor, seeds)[0]
                     for query in queries]
        else:
            found = [self._search_index(query, field, seeds, floor, used, allowed is not None,
                                        probes) for query in queries]
        starts = [dict(zip(ids.tolist(), sims.tolist())) for ids, sims in found]
        wanted = plan(starts)
        walked = self.compute.walk(self.table, wanted)
        neighbors = remember(self.neighbors(allowed, None, wanted.floor or None))
        answers = []
        for i, (query, (ids, sims), start) in enumerate(zip(queries, found, starts)):
            if walked is None or walked[i] is None:
                via = {} if wanted.paths else None
                reached = traverse(start, neighbors, self.config, wanted.hops, wanted.kinds, via)
            else:
                reached, via = walked[i]
            answers.append((ids, sims, reached, via, self._similar(field, query, reached)))
        return answers

    def _similar(self, field, query, reached):
        """Do giong voi cau hoi cua cac dong trong [(dong, diem)], cung thu tu."""
        rows = np.fromiter((row for row, _ in reached), np.int64, len(reached))
        order = np.argsort(rows)
        sims = np.empty(len(rows), np.float32)
        if len(rows):
            found = self.compute.score_hits(self.fields, field, query, rows[order], -math.inf)
            sims[order] = self.fields[field][rows[order]] @ query if found is None else found[1]
        return sims

    def _rerank(self, field, hits, sims, found, via, found_sims, limit, shares, rank_constant,
                diversity, paths):
        """Gop thu hang theo do giong va theo diem duong di (bang diem: dong nho truoc)."""
        hits = np.asarray(hits, np.int64)
        rows = np.concatenate((hits, np.fromiter((row for row, _ in found), np.int64, len(found))))
        if not len(rows):
            return []
        alike = np.concatenate((np.asarray(sims, np.float64), np.asarray(found_sims, np.float64)))
        reached = np.concatenate((np.asarray(sims, np.float64),
                                  np.fromiter((score for _, score in found), np.float64,
                                              len(found))))
        merged = fuse([rows[np.lexsort((rows, -alike))], rows[np.lexsort((rows, -reached))]],
                      shares, rank_constant)
        if diversity:
            merged = self._diverse(merged, field, limit, diversity)
        merged = merged[:limit]
        if not paths:
            return [(self.keys[row], float(score)) for row, score in merged]
        return [(self.keys[row], float(score), self._path_to(row, via)) for row, score in merged]

    def _hybrid_plan(self, request, weights, text_weight, parts_weight, diversity,
                     diversity_field):
        """Kiem tra mot cau tim lai; tra ve cau da chuan hoa va trong so tung nguon."""
        if not isinstance(request, Mapping) or set(request) - {"vectors", "text", "parts"}:
            raise ValueError("each request needs only 'vectors', 'text', 'parts'")
        vectors, text, parts = (request.get(name) for name in ("vectors", "text", "parts"))
        vectors = dict(vectors or {})
        unknown = set(vectors) - set(self.names)
        if unknown or set(weights) - set(vectors):
            raise ValueError(f"unknown fields: {sorted(unknown | (set(weights) - set(vectors)))}")
        queries = {name: self._check_vector(name, vector) for name, vector in vectors.items()}
        if text is not None and not isinstance(text, str):
            raise TypeError("text must be a string")
        parts = None if parts is None else self._check_queries(parts)
        if not queries and text is None and parts is None:
            raise ValueError("give at least one of vectors, text, parts")
        shares = [weights.get(name, 1.0) for name in queries]
        shares += [text_weight] * (text is not None) + [parts_weight] * (parts is not None)
        if any(isinstance(w, bool) or not 0 < w < math.inf for w in shares):
            raise ValueError("weights must be finite and > 0")
        field = None
        if diversity:
            field = diversity_field or next(iter(queries), None)
            if field not in self.names:
                raise ValueError("diversity needs 'diversity_field' (a vector field)")
        return {"queries": queries, "text": text, "parts": parts, "shares": shares,
                "diversity_field": field}

    def _check_queries(self, queries):
        found = self.parts.check(queries)
        if not len(found):
            raise ValueError("give at least one query vector")
        return found

    def _filtered(self, allowed_keys, where):
        allowed = self._allowed(allowed_keys, where)
        used = self._used()
        return used if allowed is None else used & allowed

    def communities(self, limit=10, sample=5, resolution=1.0, engine=None, **scope):
        """Chia ban ghi thanh cac nhom lien ket chat (Louvain, xem community.py). resolution > 1
        cho nhom nho hon. sample: so khoa tieu bieu moi nhom (None: moi thanh vien). Tra ve
        {"count", "modularity", "levels", "sizes", "largest": [{"size", "keys"}]} voi 'limit' nhom
        lon nhat; khoa xep theo tong trong so canh trong nhom, manh truoc."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be an integer >= 1")
        if sample is not None and (isinstance(sample, bool) or not isinstance(sample, int)
                                   or sample < 0):
            raise ValueError("sample must be None or an integer >= 0")
        if isinstance(resolution, bool) or not 0 < resolution < math.inf:
            raise ValueError("resolution must be finite and > 0")
        forced = engine == "kernel"
        engine = self._graph_engine(engine)
        g = self.graph_index(**scope)
        live = np.flatnonzero(g.live)
        if not len(live):
            return {"count": 0, "modularity": 0.0, "levels": 0, "sizes": [], "largest": [],
                    "engine": engine}
        label, score, levels, on_kernel = louvain(g.n, g.src, g.dst, g.w, float(resolution), engine,
                                                  self, 0 if forced else KERNEL_EDGES)
        engine = "kernel" if on_kernel else "numpy"
        labels, first, counts = np.unique(label[live], return_index=True, return_counts=True)
        order = np.lexsort((first, -counts))[:limit]
        inside = label[g.src] == label[g.dst]
        strength = (np.bincount(g.src[inside], g.w[inside], minlength=g.n)
                    + np.bincount(g.dst[inside], g.w[inside], minlength=g.n))
        largest = []
        for position in order:
            members = live[label[live] == labels[position]]
            members = members[np.lexsort((members, -strength[members]))][:sample]
            largest.append({"size": int(counts[position]),
                            "keys": [self.keys[row] for row in members.tolist()]})
        return {"count": len(labels), "modularity": score, "levels": levels,
                "sizes": [item["size"] for item in largest], "largest": largest, "engine": engine}

    def search(self, vector, field, limit, min_score=None, allowed_keys=None, where=None,
               probes=None, selective=False):
        """Ban ghi co vector 'field' giong 'vector' nhat: [(khoa, do giong)].
        min_score: mac dinh la nguong cua cau hinh. allowed_keys va where (loc theo thuoc tinh,
        xem check_where) thu hep tap ban ghi; dung ca hai thi phai thoa ca hai.
        probes: None quet toan bo (chinh xac). So nguyen: tim GAN DUNG bang chi muc (build_index),
        chi cham vai cum; co the sot ket qua, do giong lech ~1e-7 so voi quet toan bo.
        selective=True: khi bo loc giu it dong (<= 1/SELECTIVE_SHARE = 1/64 so dong) thi chi tinh diem cho
        cac dong do (nhanh hon nhieu o bo loc hep). Cung tap khoa, nhung do giong co the lech ~1e-7
        so voi quet toan bo (nhan tung dong khac nhan ca ma tran o bit cuoi) nen day la tuy chon
        luc chay, khong bao gio la mac dinh. Bo loc rong van quet toan bo.
        Tren card, mac dinh da tu cham rieng cac dong khop khi chung <= 1/GATHER_SHARE (compute.py) va
        giong het tung bit voi quet toan bo, nen o day selective cham hon mac dinh (1M x 768: 10,9 so voi 1,5 ms)."""
        if field not in self.names:
            raise ValueError(f"unknown field: {field}")
        floor = self.config.threshold if min_score is None else min_score
        if not floor > 0 or limit < 1:
            raise ValueError("min_score must be > 0 and limit >= 1")
        if selective and probes is not None:
            raise ValueError("selective and probes cannot be combined")
        query = self._check_vector(field, vector)
        used = self._used()
        allowed = self._allowed(allowed_keys, where)
        if allowed is not None:
            used = used & allowed
        if not used.any():
            return []
        if selective and allowed is not None and self._is_selective(used):
            ids, sims = self._score_rows(np.flatnonzero(used), query, field, floor, limit)
        elif probes is None:
            ids, sims = self.compute.search(self.fields, field, query[None], used, floor, limit)[0]
        else:
            ids, sims = self._search_index(query, field, limit, floor, used,
                                           allowed is not None, probes)
        return [(self.keys[row], float(sim)) for row, sim in zip(ids.tolist(), sims.tolist())]

    def _search_index(self, query, field, limit, floor, used, filtered, probes):
        if isinstance(probes, bool) or not isinstance(probes, int) or probes < 1:
            raise ValueError("probes must be an integer >= 1")
        index = self._indexes.get(field)
        if index is None:
            raise ValueError(f"field {field} has no search index; call build_index first")
        # Bo loc hep hon phan chi muc se cham: cham thang phan duoc loc, vua re hon vua chinh xac.
        if filtered and np.count_nonzero(used) <= index.expected(probes):
            rows = np.flatnonzero(used)
        else:
            found = self.compute.score_clusters(self.fields, field, query, index, probes, used,
                                                floor, limit)
            if found is not None:
                return found
            rows = index.candidates(query, probes)
            rows = np.sort(rows[used[rows]])        # doc theo thu tu dong: it nhay trong bo nho
        return self._score_rows(rows, query, field, floor, limit)

    def _is_selective(self, used):
        return np.count_nonzero(used) * SELECTIVE_SHARE <= len(used)

    def _score_rows(self, rows, query, field, floor, limit):
        """Chi tinh diem cho 'rows' (xep tang dan), lay 'limit' dong tot nhat >= floor. Tren card
        diem giong het tung bit voi quet toan bo; khong thi nhan tren may chu (lech ~1e-7)."""
        found = self.compute.score_rows(self.fields, field, query, rows, floor, limit)
        if found is not None:
            return found
        scores = self.fields[field][rows] @ query
        hit = scores >= floor
        return best(rows[hit], scores[hit], limit)

    def search_many(self, vectors, field, limit, min_score=None, allowed_keys=None, fast=False,
                    where=None, probes=None, selective=False):
        """Nhu search() cho nhieu cau hoi. Mac dinh (fast=False) goi search() tung cau: ket qua
        giong het tung bit. fast=True tinh diem ca lo bang mot phep nhan ma tran: nhanh hon, nhung
        lam tron so thuc khac nen do giong lech ~1e-7 (khoa va thu tu van giong). Theo nguyen tac
        cua du an, doi ket qua chi duoc la tuy chon luc chay. Rieng may tinh ma diem moi cau khong
        phu thuoc co bao nhieu cau di cung (compute.batch_bit_exact, hien la card), ca lo van
        giong het tung bit nen mac dinh cung tinh ca lo (100k dong x 100 cau: 124 -> 6 ms)."""
        if field not in self.names:
            raise ValueError(f"unknown field: {field}")
        floor = self.config.threshold if min_score is None else min_score
        if not floor > 0 or limit < 1:
            raise ValueError("min_score must be > 0 and limit >= 1")
        if fast and probes is not None:
            raise ValueError("fast and probes cannot be combined")
        if selective and (fast or probes is not None):
            raise ValueError("selective cannot be combined with fast or probes")
        queries = [self._check_vector(field, vector) for vector in vectors]
        if selective or not (fast or (probes is None and self.compute.batch_bit_exact)):
            return [self.search(query, field, limit, floor, allowed_keys, where, probes, selective)
                    for query in queries]
        if not queries:
            return []
        used = self._used()
        allowed = self._allowed(allowed_keys, where)
        if allowed is not None:
            used = used & allowed
        if not used.any():
            return [[] for _ in queries]
        batch = np.stack(queries)
        return [[(self.keys[row], float(sim)) for row, sim in zip(ids.tolist(), sims.tolist())]
                for ids, sims in self.compute.search(self.fields, field, batch, used, floor, limit)]

    def expand(self, seeds, allowed_keys=None, stats=None, where=None, *, paths=False, **walk):
        """Duyet nhieu buoc tu {khoa: diem}. Tra ve [(khoa, diem)]. Khoa la khong co: KeyError.
        walk: tuy chon cach duyet, xem _walk. paths=True tra ve [(khoa, diem, duong di)], duong di
        la cac buoc tu mot hat giong: {"from", "to", "strength", "relation": [truong hoi, truong
        tim]} hoac {..., "link": kieu, "direction": "out"/"in"}. diem = diem hat giong x tich cua
        (strength x hop_decay) tren duong."""
        if stats is None:       # cung duong voi expand_many: cau lon thi chay tren card
            return self.expand_many([seeds], allowed_keys, where=where, paths=paths, **walk)[0]
        start = self._seed_rows(seeds)
        neighbors, hops, kinds = self._walk(allowed_keys, stats, where, **walk)
        return self._answer(start, neighbors, hops, kinds, paths)

    def expand_many(self, seed_sets, allowed_keys=None, stats=None, where=None, *, paths=False,
                    **walk):
        """Nhu expand() cho nhieu tap hat giong. Ket qua tung tap giong het expand() rieng le.
        Noi tinh co walk() (card) thi ca lo duyet ngay tai do; con lai duyet tren CPU, danh sach
        lang gieng cua mot nut chi doc mot lan cho ca lo. Xin 'stats' (dem so lan doc bang tren
        CPU) thi ca lo chay tren CPU."""
        starts = [self._seed_rows(seeds) for seeds in seed_sets]
        hops, kinds = self._route(**walk)
        allowed = self._allowed(allowed_keys, where)
        min_strength = walk.get("min_strength")
        done = None
        if stats is None:
            done = self.compute.walk(self.table, WalkPlan(
                starts, self._usable_rows(allowed), kinds, hops, self.config, min_strength, paths,
                self._link_lists, (self._links, self._links.version, self._layout), self.fields))
        neighbors = remember(self.neighbors(allowed, stats, min_strength))
        results = []
        for i, start in enumerate(starts):
            if done is None or done[i] is None:
                results.append(self._answer(start, neighbors, hops, kinds, paths))
            else:
                results.append(self._present(*done[i], paths))
        return results

    def _walk(self, allowed_keys, stats, where, **options):
        """Kiem tuy chon va chuan bi duyet: (ham lang gieng, do sau, cac quan he se di)."""
        hops, kinds = self._route(**options)
        allowed = self._allowed(allowed_keys, where)
        return self.neighbors(allowed, stats, options.get("min_strength")), hops, kinds

    def _route(self, max_hops=None, min_strength=None, relations=None, links=None,
               direction="out"):
        """(do sau, cac quan he se di) theo tuy chon.
        max_hops: do sau (mac dinh theo cau hinh). min_strength: bo canh yeu hon muc nay.
        relations: cac cap (truong hoi, truong tim) cua cau hinh se di; None la tat ca, [] la khong.
        links: cac kieu lien ket se di; None la tat ca, [] la khong. direction: chieu lien ket."""
        hops = self.config.max_hops if max_hops is None else max_hops
        if isinstance(hops, bool) or not isinstance(hops, int) or hops < 1:
            raise ValueError("max_hops must be an integer >= 1")
        if min_strength is not None and (isinstance(min_strength, bool)
                                         or not 0 < min_strength < math.inf):
            raise ValueError("min_strength must be finite and > 0")
        link_sides = sides(direction)
        if relations is None:
            kinds = list(range(len(self.config.relations)))
        else:
            wanted = [tuple(pair) for pair in relations]
            unknown = [pair for pair in wanted if pair not in self.config.relations]
            if unknown:
                raise ValueError(f"unknown relations: {unknown}")
            kinds = [i for i, pair in enumerate(self.config.relations) if pair in wanted]
        if links is None:
            types = self._links.kinds()
        else:
            if isinstance(links, str):
                raise TypeError("links must be a list of link types")
            for kind in links:
                self._check_link_kind(kind)
            types = sorted(set(links))
        kinds += [(side, kind) for kind in types for side in link_sides]
        return hops, kinds

    def _usable_rows(self, allowed):
        used = self._used()
        return used if allowed is None else used & allowed[:len(used)]

    def _link_lists(self, key):
        """{dong: [(dong kia, trong so)] manh truoc, dong nho truoc} cua mot (chieu, kieu)."""
        rows = self.rows
        return {rows[source]: sorted(((rows[other], weight) for other, weight in others.items()),
                                     key=lambda pair: (-pair[1], pair[0]))
                for source, others in self._links.adjacency(*key)}

    def _answer(self, start, neighbors, hops, kinds, paths):
        via = {} if paths else None
        return self._present(traverse(start, neighbors, self.config, hops, kinds, via), via, paths)

    def _present(self, found, via, paths):
        """[(dong, diem)] -> [(khoa, diem)] hoac kem duong di."""
        if not paths:
            return [(self.keys[row], score) for row, score in found]
        return [(self.keys[row], score, self._path_to(row, via)) for row, score in found]

    def _path_to(self, row, via):
        steps = []
        while row in via:       # hat giong khong co buoc den: dung o do
            parent, r, strength = via[row]
            step = {"from": self.keys[parent], "to": self.keys[row], "strength": strength}
            if isinstance(r, int):
                step["relation"] = list(self.config.relations[r])
            else:
                step["direction"], step["link"] = r
            steps.append(step)
            row = parent
        return steps[::-1]

    def _seed_rows(self, seeds):
        if not all(0 < score < float("inf") for score in seeds.values()):
            raise ValueError("seed scores must be finite and > 0")
        return {self.rows[key]: float(score) for key, score in seeds.items()}

    def _allowed(self, allowed_keys, where):
        """Mat na dong duoc phep theo danh sach khoa va/hoac thuoc tinh; None neu khong loc."""
        mask = None if allowed_keys is None else self._mask(allowed_keys)
        if where is not None:
            by_attribute = self._where_mask(self.check_where(where))
            mask = by_attribute if mask is None else mask & by_attribute
        return mask

    def _where_mask(self, where):
        """Mat na dong thoa 'where' (da qua check_where). Tinh lai ton ~2 ms moi 1 trieu dong nen
        giu lai cho toi khi thuoc tinh doi; tra ve mat na chi doc (nguoi goi khong duoc sua)."""
        signature = (len(self.keys), tuple((name, tuple(wanted)) for name, wanted in where.items()))
        mask = self._where_masks.get(signature)
        if mask is None:
            mask = self._compute_where_mask(where)
            mask.flags.writeable = False
            if len(self._where_masks) >= WHERE_MASKS:
                self._where_masks.clear()
            self._where_masks[signature] = mask
        return mask

    def _compute_where_mask(self, where):
        mask = np.ones(len(self.keys), bool)
        for name, wanted in where.items():
            codes = self._attribute_codes.get(name)
            if codes is None:
                return np.zeros(len(self.keys), bool)       # chua ban ghi nao co thuoc tinh nay
            values = self._attribute_values[name]
            mask &= np.isin(codes[:len(self.keys)], [values[v] for v in wanted if v in values])
        return mask

    def _resolve_attributes(self, key, attributes):
        """None: giu thuoc tinh hien co cua khoa (rong neu khoa moi)."""
        return dict(self.attributes.get(key, {})) if attributes is None else attributes

    def _set_attributes(self, row, key, attributes):
        if attributes:
            self.attributes[key] = dict(attributes)
        else:
            self.attributes.pop(key, None)
        had = any(codes[row] >= 0 for codes in self._attribute_codes.values())
        for codes in self._attribute_codes.values():
            codes[row] = -1
        if had or attributes:
            self._where_masks.clear()
        for name, value in attributes.items():
            if name not in self._attribute_codes:
                self._attribute_codes[name] = np.full(len(self.alive), -1, np.int32)
                self._attribute_values[name] = {}
            values = self._attribute_values[name]
            self._attribute_codes[name][row] = values.setdefault(value, len(values))

    def set_attributes(self, key, attributes):
        """Thay het thuoc tinh cua mot ban ghi da co, khong dung toi vector ({} la xoa het)."""
        row = self.rows[key]
        checked = self.check_attributes(attributes)
        if checked is None:
            raise TypeError("attributes must be a mapping")
        self._set_attributes(row, key, checked)

    def get_attributes(self, key):
        if key not in self.rows:
            raise KeyError(key)
        return dict(self.attributes.get(key, {}))

    def save(self, path):
        """Ghi toan bo ra mot tep; ghi tep tam roi doi ten de khong de lai tep do dang."""
        state = self.state()
        meta = {"version": FORMAT_VERSION, "dim": self.dim, "k": self.k,
                "config": plain_config(self.config)}
        used = len(self.keys)
        replace_file(path, lambda f: np.savez(
            f, meta=np.array(json.dumps(meta)),
            keys=np.array([key or "" for key in state.pop("keys")], dtype=np.str_),
            attributes=np.array(json.dumps(state.pop("attributes"))),
            links=np.array(json.dumps(state.pop("links"))),
            learned=np.array(json.dumps(state.pop("learned"))),
            texts=np.array(json.dumps(state.pop("texts", {}))),
            **state, **self.parts.state(used), **self._parts_data(),
            **{f"field_{name}": matrix[:used] for name, matrix in self.fields.items()}))

    @classmethod
    def load(cls, path, config: ChainConfig, compute=None):
        with np.load(os.fspath(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta["version"] != FORMAT_VERSION:
                raise ValueError(f"unsupported store version {meta['version']}")
            if meta["config"] != plain_config(config):
                raise ValueError("stored edge table was built with a different config; rebuild it")
            used = len(data["alive"])
            store = cls(config, meta["dim"], meta["k"], capacity=max(used, 1), compute=compute)
            for name, matrix in store.fields.items():
                matrix[:used] = data[f"field_{name}"]
            # Tep luu tu truoc khi co thuoc tinh / lien ket thi khong co cac muc nay.
            attributes = json.loads(str(data["attributes"])) if "attributes" in data.files else None
            links = json.loads(str(data["links"])) if "links" in data.files else None
            texts = json.loads(str(data["texts"])) if "texts" in data.files else None
            learned = json.loads(str(data["learned"])) if "learned" in data.files else None
            store.restore(data["keys"].tolist(), data["alive"], data["ids"], data["sims"],
                          data["cut"], attributes, links, texts, learned)
            if "parts_data" in data.files:
                store.parts.restore(data, data["parts_data"])
        return store

    def _parts_data(self):
        if not self.parts.records:
            return {}
        return {"parts_data": self.parts.matrix[:self.parts.used]}

    def state(self):
        """Moi thu cua bang tru vector, de ghi ra dia."""
        used = len(self.keys)
        state = {"keys": self.keys, "alive": self.alive[:used], "ids": self.table.ids[:, :used],
                 "sims": self.table.sims[:, :used], "cut": self.table.cut[:, :used],
                 "attributes": self.attributes, "links": self._links.all(),
                 "learned": self._links.learned.state()}
        if self._texts.texts:
            state["texts"] = self._texts.texts
        return state

    def restore(self, keys, alive, ids, sims, cut, attributes=None, links=None, texts=None,
                learned=None):
        """Nguoc voi state(), cho kho moi tao co du suc chua; vector da duoc nap san.
        attributes: {khoa: {ten: gia tri}}, links: [[nguon, dich, kieu, trong so]], learned: he so
        hoc duoc (None: ban chup cu chua co)."""
        used = len(alive)
        self.alive[:used] = alive
        self.table.ids[:, :used] = ids
        self.table.sims[:, :used] = sims
        self.table.cut[:, :used] = cut
        self.table.touch(slice(0, used))
        self._layout += 1
        for row, key in enumerate(keys):
            if self.alive[row]:
                self.keys.append(key)
                self.rows[key] = row
            else:
                self.keys.append(None)
                self._free.append(row)
        for key, found in (attributes or {}).items():
            if key not in self.rows:
                raise ValueError(f"attributes saved for a record that is not stored: {key}")
            self._set_attributes(self.rows[key], key, self.check_attributes(found))
        for link in links or ():
            try:
                self.link(*link)
            except KeyError as error:
                raise ValueError(f"link saved for a record that is not stored: {error}") from error
        for key, text in (texts or {}).items():
            if key not in self.rows:
                raise ValueError(f"text saved for a record that is not stored: {key}")
            self._texts.set(key, self.rows[key], text)
        if learned:
            self._links.learned.restore(learned)
            for link in self._links.learned.coef:
                if not self._links.has(*link):
                    raise ValueError(f"learned weight saved for a link that is not stored: {link}")

    def _used(self):
        return self.alive[:len(self.keys)]

    def _moved(self, key, old, row):
        """Ban ghi duoc viet sang dong khac: van ban va nhieu vector di theo."""
        if old is not None and old != row:
            self._texts.move(key, row)
            self.parts.move(old, row)

    def _mask(self, keys):
        mask = np.zeros(len(self.keys), bool)
        mask[[self.rows[key] for key in keys if key in self.rows]] = True
        return mask

    def _check_vector(self, name, vector):
        vector = np.asarray(vector)
        if vector.dtype == np.bool_:
            raise TypeError(f"field {name}: boolean values are not vectors")
        vector = vector.astype(np.float32, copy=False)
        if vector.shape != (self.dim,):
            raise ValueError(f"field {name}: expected {self.dim} values, got {vector.shape}")
        if not abs(float(np.linalg.norm(vector)) - 1) <= NORM_TOLERANCE:
            raise ValueError(f"field {name}: vector must have length 1")
        return vector

    def _write(self, row, checked):
        for index in self._indexes.values():
            index.changed(row)
        for name, matrix in self.fields.items():
            matrix[row] = checked.get(name, 0)
            self.vectors.wrote(name, row, matrix[row])
            self.compute.changed(name, row, matrix)
        self.alive[row] = True

    def _allocate(self, key):
        if self._placed:
            row = self._placed.pop()
            if row != len(self.keys):
                self._free.remove(row)      # ValueError: nhat ky dat vao dong khong trong
        elif self._free:
            row = self._free.pop()
        else:
            row = len(self.keys)
        if row == len(self.keys):
            if row == len(self.alive):
                self._grow()
            self.keys.append(key)
        else:
            self.keys[row] = key
        self.rows[key] = row
        self._layout += 1
        return row

    def _grow(self):
        old = len(self.alive)
        self.fields = self.vectors.resize(self.names, self.fields, 2 * old, self.dim)
        table = EdgeTable.empty(len(self.config.relations), 2 * old, self.k)
        table.ids[:, :old] = self.table.ids
        table.sims[:, :old] = self.table.sims
        table.cut[:, :old] = self.table.cut
        self.table = table
        self.alive = np.concatenate([self.alive, np.zeros(old, bool)])
        for name, codes in self._attribute_codes.items():
            self._attribute_codes[name] = np.concatenate([codes, np.full(old, -1, np.int32)])

    def _unlink(self, row):
        """Go ban ghi khoi moi danh sach. Danh sach da bi cat thi phai tinh lai vi khong biet
        muc thu K+1 la ai."""
        self.alive[row] = False
        for r, holders in enumerate(self.compute.holders(self.table, len(self.keys), [row])):
            truncated = self.table.cut[r, holders]
            fill_rows(self.table, self.fields, self.config, r, holders[truncated], self._used(),
                      self.compute)
            for node in holders[~truncated]:
                ids, sims = self.table.ids[r, node], self.table.sims[r, node]
                keep = ids != row
                ids[:-1], sims[:-1] = ids[keep], sims[keep]
                ids[-1], sims[-1] = -1, 0
            self.table.touch(holders)
        self.table.ids[:, row] = -1
        self.table.sims[:, row] = 0
        self.table.cut[:, row] = False
        self.table.touch(row)

    def _offer(self, r, row, nodes, scores):
        """Chen ban ghi 'row' vao danh sach cua nhung ban ghi ma no lot vao top K. nodes, scores:
        cac danh sach phai doi (compute.takers/relate da loai nhung danh sach giu nguyen, du voi
        du lieu that hang chuc nghin ban ghi dat nguong)."""
        late = beaten(self.table, r, nodes, scores, row)
        self.table.cut[r, nodes[late]] = True      # day roi, ban moi dung sau: chi bat co
        self.table.touch(nodes)
        for node, score in zip(nodes[~late].tolist(), scores[~late]):
            ids, sims = self.table.ids[r, node], self.table.sims[r, node]
            count = int(np.count_nonzero(ids >= 0))
            position = int(np.count_nonzero(
                (sims[:count] > score) | ((sims[:count] == score) & (ids[:count] < row))))
            if count == self.k:
                self.table.cut[r, node] = True
            if position < self.k:
                ids[position + 1:] = ids[position:-1].copy()
                sims[position + 1:] = sims[position:-1].copy()
                ids[position], sims[position] = row, score
