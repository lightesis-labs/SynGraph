"""Kho ban ghi co bang canh luon dung: them, sua, xoa chi tinh lai phan bi anh huong.

Bat bien: sau moi thao tac, danh sach lang gieng giong bang dung lai tu dau tren cac ban ghi
con song. Rieng co 'cut' co the con bat sau khi muc bi an ngoai K da bi xoa (biet chac thi phai
quet them): chi ton mot lan quet du phong, khong doi ket qua. Danh sach co 'cut' luon day K muc.
Bang dung gan dung (ivf.py) chi co bat bien yeu hon: moi muc la dung, co the thieu.

Loi goi khong an toan khi nhieu luong cung dung; DurableStore them khoa.
"""
import heapq
import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict

import numpy as np

from .algorithm import Dim, Rows, Stride
from .compute import CpuCompute
from .config import ChainConfig
from .edges import EdgeTable, best, fill_rows, set_list, write_list
from .files import replace_file
from .index import SearchIndex
from .ivf import Ivf, fill_approximate
from .links import Links, sides
from .traverse import remember, table_neighbors, traverse
from .vectors import MemoryVectors

FORMAT_VERSION = 1
NORM_TOLERANCE = 1e-3
INITIAL_CAPACITY = 1024
MAX_ATTRIBUTES = 32         # thuoc tinh moi ban ghi
MAX_NAME_LENGTH = 64
MAX_VALUE_LENGTH = 256
MAX_INTEGER = 2**53         # so nguyen an toan trong JSON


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
        self._links = Links()           # lien ket nguoi dung khai bao
        self._indexes = {}              # truong -> SearchIndex (tim gan dung, khong luu xuong dia)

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
        row = self.rows.get(key)
        if row is not None:
            self._unlink(row)
            if self.vectors.keeps_rows:
                self._set_attributes(row, key, {})      # dong cu khong con mang thuoc tinh
                self.keys[row] = None
                self._retired.append(row)
                row = None
        if row is None:
            row = self._allocate(key)
        self._write(row, checked)
        self._set_attributes(row, key, attributes)
        used = self._used()
        scans = {}

        def scan(target, source):
            """Diem cua vector 'source' cua ban ghi moi voi moi vector 'target'. Cac quan he
            doi xung can cung mot lan quet nen giu lai dung chung."""
            if (target, source) not in scans:
                scans[target, source] = self.compute.scores(
                    self.fields, target, self.fields[source][row:row + 1], len(used),
                    self.config.threshold)[0]
            return scans[target, source]

        for r, (query, target) in enumerate(self.config.relations):
            set_list(self.table, r, row, scan(target, query), used, self.config.threshold)
            self._offer(r, row, scan(query, target))
        return row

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
        for r in range(len(self.config.relations)):
            affected = np.isin(self.table.ids[r, :len(self.keys)], old).any(axis=1)
            repairs.append(np.flatnonzero(affected & self.table.cut[r, :len(self.keys)]))
            # Danh sach khong bi cat biet du het cac muc con lai, khong can quet lai.
            for node in np.flatnonzero(affected & ~self.table.cut[r, :len(self.keys)]):
                ids, sims = self.table.ids[r, node], self.table.sims[r, node]
                keep = (ids >= 0) & ~np.isin(ids, old)
                write_list(self.table, r, node, ids[keep], sims[keep])
        self.alive[old] = False
        self.table.ids[:, old] = -1
        self.table.sims[:, old] = 0
        self.table.cut[:, old] = False
        rows = []
        for key, values, attributes in records:
            row = self.rows.get(key)
            if row is not None and self.vectors.keeps_rows:
                self._set_attributes(row, key, {})
                self.keys[row] = None
                self._retired.append(row)
                row = None
            if row is None:
                row = self._allocate(key)
            self._write(row, values)
            self._set_attributes(row, key, attributes)
            rows.append(row)
        nodes = np.array(rows, np.int32)
        alive = self._used()
        for r, (query, target) in enumerate(self.config.relations):
            rebuild = np.union1d(nodes, repairs[r])
            rebuild = rebuild[alive[rebuild]]
            fill_rows(self.table, self.fields, self.config, r, rebuild, alive, self.compute)
            skip = ~alive.copy()
            skip[rebuild] = True
            block = self.compute.block_for(len(alive))
            for start in range(0, len(nodes), block):
                part = nodes[start:start + block]
                found = self.compute.hits(self.fields, query, self.fields[target][part],
                                          len(alive), self.config.threshold)
                offers = {}
                for new, (ids, sims) in zip(part, found):
                    keep = ~skip[ids]
                    ids, sims = ids[keep], sims[keep]
                    beaten = self._beaten(r, ids, sims, new)
                    self.table.cut[r, ids[beaten]] = True
                    for node, score in zip(ids[~beaten], sims[~beaten]):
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
        return {"vectors": {name: np.array(matrix[row]) for name, matrix in self.fields.items()
                            if matrix[row].any()},
                "attributes": self.get_attributes(key)}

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
        self._links.drop(key)
        self._unlink(row)
        self._set_attributes(row, key, {})
        self.keys[row] = None
        if self.vectors.keeps_rows:
            self._retired.append(row)
        else:
            self._write(row, {})
            self.alive[row] = False
            self._free.append(row)

    def warm(self):
        """Chay thu mot cau hoi tren moi truong de ban sao tren card / ban nen / trang tep duoc
        tao truoc, de cau hoi that dau tien khong phai tra gia. Khong doi trang thai kho."""
        used = len(self.keys)
        if used:
            zero = np.zeros((1, self.dim), np.float32)
            for name in self.fields:
                self.compute.scores(self.fields, name, zero, used, 1.0)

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
        used = self._used()
        if allowed is not None:
            used = used & allowed[:len(used)]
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

    def search(self, vector, field, limit, min_score=None, allowed_keys=None, where=None,
               probes=None):
        """Ban ghi co vector 'field' giong 'vector' nhat: [(khoa, do giong)].
        min_score: mac dinh la nguong cua cau hinh. allowed_keys va where (loc theo thuoc tinh,
        xem check_where) thu hep tap ban ghi; dung ca hai thi phai thoa ca hai.
        probes: None quet toan bo (chinh xac). So nguyen: tim GAN DUNG bang chi muc (build_index),
        chi cham vai cum; co the sot ket qua, do giong lech ~1e-7 so voi quet toan bo."""
        if field not in self.names:
            raise ValueError(f"unknown field: {field}")
        floor = self.config.threshold if min_score is None else min_score
        if not floor > 0 or limit < 1:
            raise ValueError("min_score must be > 0 and limit >= 1")
        query = self._check_vector(field, vector)
        used = self._used()
        allowed = self._allowed(allowed_keys, where)
        if allowed is not None:
            used = used & allowed
        if not used.any():
            return []
        if probes is None:
            scores = self.compute.scores(self.fields, field, query[None], len(used), floor)[0]
            hit = np.flatnonzero((scores >= floor) & used)
            ids, sims = best(hit, scores[hit], limit)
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
            rows = index.candidates(query, probes)
            rows = np.sort(rows[used[rows]])        # doc theo thu tu dong: it nhay trong bo nho
        scores = self.fields[field][rows] @ query
        hit = scores >= floor
        return best(rows[hit], scores[hit], limit)

    def search_many(self, vectors, field, limit, min_score=None, allowed_keys=None, fast=False,
                    where=None, probes=None):
        """Nhu search() cho nhieu cau hoi. Mac dinh (fast=False) goi search() tung cau: ket qua
        giong het tung bit. fast=True tinh diem ca lo bang mot phep nhan ma tran: nhanh hon, nhung
        lam tron so thuc khac nen do giong lech ~1e-7 (khoa va thu tu van giong). Theo nguyen tac
        cua du an, doi ket qua chi duoc la tuy chon luc chay."""
        if field not in self.names:
            raise ValueError(f"unknown field: {field}")
        floor = self.config.threshold if min_score is None else min_score
        if not floor > 0 or limit < 1:
            raise ValueError("min_score must be > 0 and limit >= 1")
        if fast and probes is not None:
            raise ValueError("fast and probes cannot be combined")
        queries = [self._check_vector(field, vector) for vector in vectors]
        if not fast:
            return [self.search(query, field, limit, floor, allowed_keys, where, probes)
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
        scores = self.compute.scores(self.fields, field, batch, len(used), floor)
        results = []
        for row_scores in scores:
            hit = np.flatnonzero((row_scores >= floor) & used)
            ids, sims = best(hit, row_scores[hit], limit)
            results.append([(self.keys[row], float(sim))
                            for row, sim in zip(ids.tolist(), sims.tolist())])
        return results

    def expand(self, seeds, allowed_keys=None, stats=None, where=None, *, paths=False, **walk):
        """Duyet nhieu buoc tu {khoa: diem}. Tra ve [(khoa, diem)]. Khoa la khong co: KeyError.
        walk: tuy chon cach duyet, xem _walk. paths=True tra ve [(khoa, diem, duong di)], duong di
        la cac buoc tu mot hat giong: {"from", "to", "strength", "relation": [truong hoi, truong
        tim]} hoac {..., "link": kieu, "direction": "out"/"in"}. diem = diem hat giong x tich cua
        (strength x hop_decay) tren duong."""
        start = self._seed_rows(seeds)
        neighbors, hops, kinds = self._walk(allowed_keys, stats, where, **walk)
        return self._answer(start, neighbors, hops, kinds, paths)

    def expand_many(self, seed_sets, allowed_keys=None, stats=None, where=None, *, paths=False,
                    **walk):
        """Nhu expand() cho nhieu tap hat giong. Ket qua tung tap giong het expand() rieng le;
        khac o cho danh sach lang gieng cua mot nut chi doc mot lan cho ca lo (cac tap hat giong
        chong len nhau thi tiet kiem duoc)."""
        starts = [self._seed_rows(seeds) for seeds in seed_sets]
        neighbors, hops, kinds = self._walk(allowed_keys, stats, where, **walk)
        neighbors = remember(neighbors)
        return [self._answer(start, neighbors, hops, kinds, paths) for start in starts]

    def _walk(self, allowed_keys, stats, where, max_hops=None, min_strength=None, relations=None,
              links=None, direction="out"):
        """Kiem tuy chon va chuan bi duyet: (ham lang gieng, do sau, cac quan he se di).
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
        allowed = self._allowed(allowed_keys, where)
        return self.neighbors(allowed, stats, min_strength), hops, kinds

    def _answer(self, start, neighbors, hops, kinds, paths):
        via = {} if paths else None
        found = traverse(start, neighbors, self.config, hops, kinds, via)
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
        for codes in self._attribute_codes.values():
            codes[row] = -1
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
            **state, **{f"field_{name}": matrix[:used] for name, matrix in self.fields.items()}))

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
            store.restore(data["keys"].tolist(), data["alive"], data["ids"], data["sims"],
                          data["cut"], attributes, links)
        return store

    def state(self):
        """Moi thu cua bang tru vector, de ghi ra dia."""
        used = len(self.keys)
        return {"keys": self.keys, "alive": self.alive[:used], "ids": self.table.ids[:, :used],
                "sims": self.table.sims[:, :used], "cut": self.table.cut[:, :used],
                "attributes": self.attributes, "links": self._links.all()}

    def restore(self, keys, alive, ids, sims, cut, attributes=None, links=None):
        """Nguoc voi state(), cho kho moi tao co du suc chua; vector da duoc nap san.
        attributes: {khoa: {ten: gia tri}}, links: [[nguon, dich, kieu, trong so]] (None: ban chup
        cu chua co)."""
        used = len(alive)
        self.alive[:used] = alive
        self.table.ids[:, :used] = ids
        self.table.sims[:, :used] = sims
        self.table.cut[:, :used] = cut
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

    def _used(self):
        return self.alive[:len(self.keys)]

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
        used = len(self.keys)
        for r in range(len(self.config.relations)):
            holders = np.flatnonzero((self.table.ids[r, :used] == row).any(axis=1))
            truncated = self.table.cut[r, holders]
            fill_rows(self.table, self.fields, self.config, r, holders[truncated], self._used(),
                      self.compute)
            for node in holders[~truncated]:
                ids, sims = self.table.ids[r, node], self.table.sims[r, node]
                keep = ids != row
                ids[:-1], sims[:-1] = ids[keep], sims[keep]
                ids[-1], sims[-1] = -1, 0
        self.table.ids[:, row] = -1
        self.table.sims[:, row] = 0
        self.table.cut[:, row] = False

    def _offer(self, r, row, scores):
        """Chen ban ghi 'row' vao danh sach cua nhung ban ghi ma no lot vao top K."""
        used = self._used()
        takers = (scores >= self.config.threshold) & used
        takers[row] = False
        takers = np.flatnonzero(takers)
        # Voi du lieu that, hang chuc nghin ban ghi dat nguong nhung rat it danh sach doi: loai
        # phan con lai bang NumPy (chi can bat co 'cut'), khong duyet tung cai.
        beaten = self._beaten(r, takers, scores[takers], row)
        self.table.cut[r, takers[beaten]] = True
        for node in takers[~beaten]:
            ids, sims, score = self.table.ids[r, node], self.table.sims[r, node], scores[node]
            count = int(np.count_nonzero(ids >= 0))
            position = int(np.count_nonzero(
                (sims[:count] > score) | ((sims[:count] == score) & (ids[:count] < row))))
            if count == self.k:
                self.table.cut[r, node] = True
            if position < self.k:
                ids[position + 1:] = ids[position:-1].copy()
                sims[position + 1:] = sims[position:-1].copy()
                ids[position], sims[position] = row, score

    def _beaten(self, r, nodes, scores, row):
        """Danh sach nao trong 'nodes' da day K muc ma muc nao cung dung truoc (diem 'scores', dong
        'row'): ban ghi moi khong lot vao duoc."""
        last_ids, last_sims = self.table.ids[r, nodes, -1], self.table.sims[r, nodes, -1]
        return (last_ids >= 0) & ((last_sims > scores) | ((last_sims == scores) & (last_ids < row)))
