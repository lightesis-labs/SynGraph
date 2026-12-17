"""Kho ben: moi thao tac da tra ve thanh cong van con sau khi tien trinh chet hoac mat dien.

Thu muc gom: meta.json (cau hinh), vectors/ (float32, sua tai cho), snapshot.npz (bang canh va
khoa), journal.log (cac thao tac sau ban chup), lock. Nhieu vector moi ban ghi nam trong
vectors/parts_<so>.f32 (chi ghi noi duoi, xem parts.py).

Vi sao ban chup khong can chep vector: kho khong ghi de dong ma ban chup dang dung. Sua ban ghi
thi viet sang dong khac; dong cu chi dung lai sau ban chup ke tiep. Nho vay chay lai nhat ky
thay dung nhung vector nhu lan chay dau.

Hai khoa: _mutex (doc va sua bo nho) va co _grouping tren cung khoa do. Nhom ghi le (upsert_group)
ep dia khi KHONG giu _mutex de nguoi doc khong phai cho; trong luc do co _grouping bat, moi thao
tac ghi khac doi (_writing), nguoi doc van chay va chua thay gi cua nhom.
"""
import io
import json
import logging
import os
import shutil
import struct
import threading
import time
import zipfile
import zlib
from collections import deque
from contextlib import contextmanager
from functools import partial
from itertools import islice

import numpy as np

from .compute import CpuCompute
from .files import lock_file, replace_file, sync_directory, sync_file
from .journal import CorruptStore, Journal
from .parts import NAME as PARTS
from .store import INITIAL_CAPACITY, NORM_TOLERANCE, EdgeStore, plain_config
from .vectors import DiskVectors, VectorFileDamaged

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
CHECK_ROWS = 8192
APPLY_SLICE = 0.05      # giay: mot luot ap nhom ghi le toi da chung nay roi nhuong cho viec doc
APPLY_CHUNK = 16        # so ban ghi chung mot lan doc kho (EdgeStore._upsert_many); lon hon thi moi
                        # ban ghi re hon nhung mot luot dai hon, nguoi doc phai cho lau hon
GROWTH_ROOM = 4        # chua them 1/4 so ban ghi khi mo lai
# PUT: ghi vector, giu thuoc tinh hien co. PUT_ATTRIBUTES: nhu PUT nhung thay het thuoc tinh.
# SET_ATTRIBUTES: chi doi thuoc tinh. Nhat ky cu chi co PUT va DELETE; ban cu khong doc duoc nhat
# ky co thao tac 3 va 4, nhung nhat ky bi lam rong o moi lan chup va khi dong.
# LINK / UNLINK: khoa la nguon, than la JSON [dich, kieu, trong so] / [dich, kieu].
# BATCH: ca mot lan upsert_many (khoa rong), than la cac muc [do dai][BATCH_ITEM][khoa][than PUT /
# PUT_ATTRIBUTES]. Phai chay lai ca lo mot luot: tinh theo lo lam tron khac tinh tung ban ghi, nen
# chay lai tung ban ghi (nhu truoc 2026-12-14) cho bang canh lech bit.
# SET_TEXT: than la JSON chuoi. SET_PARTS: than la [so vector u32][so chieu u32][float32...].
PUT, DELETE, PUT_ATTRIBUTES, SET_ATTRIBUTES, LINK, UNLINK, BATCH = 1, 2, 3, 4, 5, 6, 7
SET_TEXT, SET_PARTS = 8, 9
# LEARN: khoa rong, than la JSON [ten thao tac, doi so...]: ["reinforce", bang chung, buoc, [[nguon,
# dich, kieu, tin hieu]...]], ["decay", doan], ["rollback", phien ban]. Ban cu khong doc duoc.
LEARN = 10
# Co them vao PUT / PUT_ATTRIBUTES: than bat dau bang dong [u32] ma ban ghi duoc dat vao. Nhat ky
# truoc 2026-12-14 khong co, chay lai thi tu cap dong.
ROW = 0x80
OPERATION = struct.Struct("<QBI")     # so thu tu, loai, do dai khoa
BATCH_ITEM = struct.Struct("<BI")     # loai, do dai khoa
LENGTH = struct.Struct("<I")          # do dai mot doan theo sau (JSON, muc cua lo)
SHAPE = struct.Struct("<II")          # so vector, so chieu cua SET_PARTS


class StoreFailed(RuntimeError):
    """Kho da dong hoac gap loi giua chung; phai mo lai de phuc hoi tu nhat ky."""


class DurableStore:
    """Dung duoc tu nhieu luong. Mot thu muc chi mot noi mo tai mot thoi diem.

    Tu chup khi nhat ky lon hon checkpoint_bytes hoac dai hon checkpoint_operations thao tac.
    Moi thao tac phai chay lai khi mo sau su co, nen gioi han so thao tac cung la gioi han thoi
    gian phuc hoi; doi lai moi lan chup ghi ca bang canh.
    """

    def __init__(self, directory, config, dim, k, compute=None, checkpoint_bytes=256 << 20,
                 checkpoint_operations=2000, keep_changes_bytes=0):
        """keep_changes_bytes: giu lai trong bo nho chung nay byte thao tac gan nhat cho may du
        phong keo ve (0: khong giu). Xem changes()."""
        self.directory = os.fspath(directory)
        self.config, self.dim, self.k = config, dim, k
        self._owns_compute = compute is None     # tu tao thi tu dong; duoc dua vao thi chi bo ban sao
        self.compute = compute or CpuCompute()
        self._states = []
        self.checkpoint_bytes = checkpoint_bytes
        self.checkpoint_operations = checkpoint_operations
        self._pending = 0     # so thao tac trong nhat ky chua nam trong ban chup
        self.keep_changes_bytes = keep_changes_bytes
        self._changes, self._changes_size = deque(), 0      # (so thu tu, chuoi truoc no, noi dung)
        # Gia tri noi chuoi: CRC cua moi thao tac da co, de may du phong phat hien lich su lech.
        self._sequence, self._chain = 0, 0
        # Khoa cua compute: nhieu kho dung chung mot compute (mot card) phai xep hang voi nhau.
        self._mutex = self.compute.lock
        # Bat trong luc mot nhom ghi le dang ep dia ngoai khoa: thao tac ghi khac phai doi.
        self._grouping, self._idle = False, threading.Condition(self._mutex)
        self._store, self._journal, self._lock = None, None, None
        os.makedirs(self.directory, exist_ok=True)
        self._lock = lock_file(self._path("lock"))
        try:
            self._open()
        except BaseException:
            self._release()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()

    def __len__(self):
        with self._mutex:
            return len(self._usable())

    def __contains__(self, key):
        with self._mutex:
            return key in self._usable().rows

    @contextmanager
    def _writing(self):
        """Khoa cho thao tac doi kho: nhu _mutex, nhung doi nhom ghi le dang do xong da."""
        with self._mutex:
            while self._grouping:
                self._idle.wait()
            yield

    def upsert(self, key, vectors, attributes=None):
        """attributes: None giu thuoc tinh hien co cua khoa, {} xoa het, con lai thay het."""
        with self._writing():
            store = self._usable()
            checked = store.check(key, vectors)
            resolved = store._resolve_attributes(key, store.check_attributes(attributes))
            operation, body = self._encode_put(store, key, checked, resolved,
                                               store.next_rows(1)[0])
            self._commit(operation, key, body, lambda: store.upsert(key, checked, resolved))

    def set_attributes(self, key, attributes):
        """Thay het thuoc tinh cua mot ban ghi da co, khong dung toi vector ({} la xoa het)."""
        with self._writing():
            store = self._usable()
            if key not in store.rows:
                raise KeyError(key)
            checked = store.check_attributes(attributes)
            if checked is None:
                raise TypeError("attributes must be a mapping")
            self._commit(SET_ATTRIBUTES, key, self._json_body(checked),
                         lambda: store.set_attributes(key, checked))

    def set_text(self, key, text):
        """Van ban cua mot ban ghi da co, cho tim theo tu khoa (None hoac "" la xoa)."""
        self.set_texts([(key, text)])

    def set_texts(self, records):
        """[(khoa, van ban)]: ep nhat ky mot lan; mot muc sai thi khong ghi gi."""
        with self._writing():
            store = self._usable()
            checked = store.check_texts(records)
            if checked:
                self._commit_many([(SET_TEXT, key, self._json_body(text)) for key, text in checked],
                                  lambda: store.set_texts(checked))

    def set_parts(self, key, vectors):
        """Nhieu vector cua mot ban ghi da co (None hoac [] la xoa); xem EdgeStore.set_parts."""
        self.set_parts_many([(key, vectors)])

    def set_parts_many(self, records):
        with self._writing():
            store = self._usable()
            checked = store.check_parts(records)
            if checked:
                self._commit_many(
                    [(SET_PARTS, key, SHAPE.pack(*vectors.shape) + vectors.astype("<f4").tobytes())
                     for key, vectors in checked], lambda: store.set_parts_many(checked))

    def get_parts(self, key):
        with self._mutex:
            return self._usable().get_parts(key)

    def search_parts(self, queries, limit, allowed_keys=None, where=None):
        with self._mutex:
            return self._usable().search_parts(queries, limit, allowed_keys, where)

    def search_parts_many(self, query_sets, limit, allowed_keys=None, where=None):
        with self._mutex:
            return self._usable().search_parts_many(query_sets, limit, allowed_keys, where)

    def retrieve(self, *args, **options):
        """EdgeStore.retrieve duoi khoa cua kho."""
        with self._mutex:
            return self._usable().retrieve(*args, **options)

    def retrieve_many(self, *args, **options):
        """EdgeStore.retrieve_many duoi khoa cua kho."""
        with self._mutex:
            return self._usable().retrieve_many(*args, **options)

    def hybrid_search(self, *args, **options):
        """EdgeStore.hybrid_search duoi khoa cua kho."""
        with self._mutex:
            return self._usable().hybrid_search(*args, **options)

    def hybrid_search_many(self, *args, **options):
        """EdgeStore.hybrid_search_many duoi khoa cua kho."""
        with self._mutex:
            return self._usable().hybrid_search_many(*args, **options)

    def communities(self, **options):
        with self._mutex:
            return self._usable().communities(**options)

    def get_attributes(self, key):
        with self._mutex:
            return self._usable().get_attributes(key)

    def get(self, key):
        with self._mutex:
            return self._usable().get(key)

    def list_keys(self, after=None, limit=1000, allowed_keys=None, where=None):
        with self._mutex:
            return self._usable().list_keys(after, limit, allowed_keys, where)

    def link(self, source, target, kind, weight=1.0):
        with self._writing():
            store = self._usable()
            checked = store.check_link(source, target, kind, weight)
            self._commit(LINK, source, self._json_body(checked[1:]), lambda: store.link(*checked))

    def link_many(self, links):
        """Ghi lo, ep nhat ky mot lan; mot muc sai thi khong ghi gi."""
        with self._writing():
            store = self._usable()
            checked = store.check_links(links)
            if checked:
                self._commit_many([(LINK, link[0], self._json_body(link[1:])) for link in checked],
                                  lambda: store.link_many(checked))

    def unlink(self, source, target, kind):
        with self._writing():
            store = self._usable()
            if not store._links.has(source, target, kind):
                raise KeyError(f"no link {kind!r} from {source!r} to {target!r}")
            self._commit(UNLINK, source, self._json_body((target, kind)),
                         lambda: store.unlink(source, target, kind))

    def links(self, key, direction="both"):
        with self._mutex:
            return self._usable().links(key, direction)

    def reinforce(self, updates, evidence, rate=None):
        """Xem EdgeStore.reinforce; thanh cong thi con sau su co."""
        with self._writing():
            store = self._usable()
            checked, rate = store._links.learned.check_reinforce(updates, evidence, rate)
            for link, _ in checked:
                if not store._links.has(*link):
                    raise KeyError(f"no link {link[2]!r} from {link[0]!r} to {link[1]!r}")
            body = ["reinforce", evidence, rate, [[*link, signal] for link, signal in checked]]
            return self._learn(body, lambda: store.reinforce(
                [(*link, signal) for link, signal in checked], evidence, rate))

    def decay_learned(self, fraction):
        with self._writing():
            store = self._usable()
            store._links.learned.check_decay(fraction)
            return self._learn(["decay", fraction], lambda: store.decay_learned(fraction))

    def rollback_learned(self, version):
        with self._writing():
            store = self._usable()
            store._links.learned.check_rollback(version)
            return self._learn(["rollback", version], lambda: store.rollback_learned(version))

    def learned_info(self):
        with self._mutex:
            return self._usable().learned_info()

    def _learn(self, body, apply):
        changed = []
        self._commit(LEARN, "", self._json_body(body), lambda: changed.append(apply()))
        return changed[0]

    @staticmethod
    def _put_body(store, checked):
        body = [struct.pack("<B", len(checked))]
        for name, vector in checked.items():
            body += [struct.pack("<H", store.names.index(name)), vector.astype("<f4").tobytes()]
        return b"".join(body)

    @staticmethod
    def _json_body(value):
        blob = json.dumps(value).encode("utf-8")
        return LENGTH.pack(len(blob)) + blob

    @classmethod
    def _encode_put(cls, store, key, checked, attributes, row):
        """(loai thao tac, than). Thuoc tinh sau cung bang cai kho dang giu thi ghi PUT: chay lai
        PUT giu nguyen thuoc tinh nen ket qua van dung va nhat ky gon hon."""
        place, body = LENGTH.pack(row), cls._put_body(store, checked)
        if attributes == store.attributes.get(key, {}):
            return PUT | ROW, place + body
        return PUT_ATTRIBUTES | ROW, place + cls._json_body(attributes) + body

    def upsert_many(self, records):
        """Ghi lo thanh mot thao tac: sau su co hoac con ca lo, hoac khong con gi cua no. Nguoi
        doc/ghi khac chi thay trang thai truoc hoac sau ca lo. Moi ban ghi la (khoa, vector) hoac
        (khoa, vector, thuoc tinh)."""
        with self._writing():
            store = self._usable()
            checked = store.check_many(records)
            if not checked:
                return []
            items = []
            rows = store.next_rows(len(checked))
            for (key, vectors, attributes), row in zip(checked, rows):
                operation, body = self._encode_put(store, key, vectors, attributes, row)
                encoded = key.encode("utf-8")
                item = BATCH_ITEM.pack(operation, len(encoded)) + encoded + body
                items.append(LENGTH.pack(len(item)) + item)
            return self._commit_many([(BATCH, "", b"".join(items))],
                                     lambda: store._upsert_many(checked), len(checked))

    def upsert_group(self, records, run=None, check=None, applied=None):
        """Nhu goi upsert() lan luot cho tung ban ghi nhung chi ep dia mot lan: cung bit, cung
        nhat ky. records: [(khoa, vector, thuoc tinh hoac None)], cac khoa phai khac nhau. Ban ghi
        sai khong lam hong ban ghi khac. Tra ve [None hoac ngoai le] theo thu tu.

        Khac upsert_many: moi ban ghi la mot thao tac rieng (khong phai tat ca hoac khong gi).
        Dia duoc ep khi khong giu khoa doc nen nguoi doc khong phai cho; ho chi thay ban ghi moi
        sau khi ca nhom da xuong dia, lan luot tung ban ghi.
        run(viec): chay 'viec' tren luong tinh (card gan voi luong). check(vi_tri): goi duoi khoa
        kho truoc moi ban ghi; nem ngoai le de tu choi ban ghi do (vi du thieu quyen).
        applied(cac_vi_tri): goi sau moi luot voi cac ban ghi vua ap xong (da xuong dia va doc
        duoc), de tra loi som, khong doi het nhom."""
        records = list(records)
        if len({key for key, _, _ in records}) != len(records):
            raise ValueError("records of a group need distinct keys")
        run = run or (lambda work: work())
        errors, prepared = [None] * len(records), []

        def prepare():
            with self._writing():
                store = self._usable()
                if not records:
                    return
                # Kho tren dia khong ghi de dong cu nen moi ban ghi lay dung mot dong moi.
                rows = store.next_rows(len(records))
                for position, (key, vectors, attributes) in enumerate(records):
                    try:
                        if check is not None:
                            check(position)
                        checked = {name: vector.copy()      # nguoi goi sua mang cung khong sao
                                   for name, vector in store.check(key, vectors).items()}
                        resolved = store._resolve_attributes(key,
                                                             store.check_attributes(attributes))
                        operation, body = self._encode_put(store, key, checked, resolved,
                                                           rows[len(prepared)])
                        encoded = key.encode("utf-8")
                        payload = OPERATION.pack(self._sequence + len(prepared) + 1, operation,
                                                 len(encoded)) + encoded + body
                    except Exception as error:
                        errors[position] = error
                        continue
                    prepared.append((position, payload, (key, checked, resolved)))
                self._grouping = bool(prepared)

        prepare()          # chi doc kho, khong can luong tinh: bot mot lan xep hang sau cac cau doc
        if not prepared:
            return errors
        left = deque(prepared)

        def apply_slice():
            """Ap den khi het hoac het luot (APPLY_SLICE), de viec doc dang cho duoc chen vao. Moi
            APPLY_CHUNK ban ghi dung chung mot lan quet kho khi ket qua van giong het ap tung ban
            ghi (store.shares_scan: card, khong chi muc gan dung); khong thi ap tung ban ghi."""
            until, positions = time.perf_counter() + APPLY_SLICE, []
            store = self._usable()
            size = APPLY_CHUNK if store.shares_scan() else 1
            while left:
                chunk = [left.popleft() for _ in range(min(size, len(left)))]
                records = [record for _, _, record in chunk]
                self._apply_logged_many(
                    [payload for _, payload, _ in chunk],
                    partial(store.upsert, *records[0]) if len(records) == 1
                    else partial(store._upsert_many, records))
                positions.extend(position for position, _, _ in chunk)
                if time.perf_counter() >= until:
                    break
            if not left:
                with self._mutex:
                    self._grouping = False
                    self._idle.notify_all()
                    self._maybe_checkpoint()
            return positions

        try:
            try:
                self._journal.append_many([payload for _, payload, _ in prepared])
            except BaseException:
                run(self._fail)     # qua run(): ben goi (giay thue ghi) thay ngay kho da hong
                raise
            while left:
                positions = run(apply_slice)
                if applied is not None:
                    applied(positions)
        finally:
            if left:        # loi giua chung: khong de thao tac ghi khac doi mai
                with self._mutex:
                    self._grouping = False
                    self._idle.notify_all()
        return errors

    def _fail(self):
        with self._mutex:
            self._store = None

    def _apply_logged_many(self, payloads, apply):
        """Ap cac thao tac lien nhau da nam chac trong nhat ky bang mot lan 'apply'."""
        with self._mutex:
            self._usable()
            try:
                for payload in payloads:
                    self._record(self._sequence + 1, payload)
                    self._sequence += 1
                apply()
            except BaseException:
                self._store = None
                raise
            self._pending += len(payloads)

    def delete(self, key):
        with self._writing():
            store = self._usable()
            if key not in store.rows:
                raise KeyError(key)
            self._commit(DELETE, key, b"", lambda: store.delete(key))

    def load(self, records, approximate=None):
        """Nap mot luot vao kho chua tung co ban ghi (xem EdgeStore.bulk_load). Diem chac chan la
        luc ham tra ve: sap giua chung thi kho van rong."""
        with self._writing():
            store = self._usable()
            if store.keys:
                raise ValueError("load needs an empty store")
            try:
                store.bulk_load(records, approximate)
                # Nap mot luot khong qua nhat ky: ban sao cu khong duoc keo tiep, phai chep lai.
                self._sequence += 1
                self._chain = int.from_bytes(os.urandom(4), "little")
                self._forget_changes()
                self.checkpoint()
            except BaseException:
                self._reload()
                raise

    def check_vector(self, field, vector):
        """Kiem mot vector cau hoi cua 'field' (so chieu, do dai 1); tra ve ban float32."""
        with self._mutex:
            return self._usable()._check_vector(field, vector)

    def search(self, vector, field, limit, min_score=None, allowed_keys=None, where=None,
               probes=None, selective=False):
        with self._mutex:
            return self._usable().search(vector, field, limit, min_score, allowed_keys, where,
                                         probes, selective)

    def search_many(self, vectors, field, limit, min_score=None, allowed_keys=None, fast=False,
                    where=None, probes=None, selective=False):
        with self._mutex:
            return self._usable().search_many(vectors, field, limit, min_score, allowed_keys, fast,
                                              where, probes, selective)

    def build_index(self, field, settings=None):
        """Dung (lai) chi muc tim gan dung; giu khoa suot luc dung (ghi phai cho). Xem EdgeStore.
        Ghi ban chup ngay sau do de chi muc song qua lan khoi dong lai (khong phai dung lai)."""
        with self._writing():
            info = self._usable().build_index(field, settings)
            self.checkpoint()
            return info

    def ensure_index(self, field, settings=None):
        """Nhu build_index nhung dung lai chi muc da luu neu cung cai dat. Them khoa 'restored'."""
        with self._writing():
            store = self._usable()
            if store.has_index(field, settings):
                return {**store.index_info()[field], "restored": True}
            return {**self.build_index(field, settings), "restored": False}

    def index_info(self):
        with self._mutex:
            return self._usable().index_info()

    def expand(self, seeds, allowed_keys=None, stats=None, where=None, **options):
        """Tuy chon (paths, max_hops, min_strength, relations, links, direction): EdgeStore.expand."""
        with self._mutex:
            return self._usable().expand(seeds, allowed_keys, stats, where, **options)

    def expand_many(self, seed_sets, allowed_keys=None, stats=None, where=None, **options):
        with self._mutex:
            return self._usable().expand_many(seed_sets, allowed_keys, stats, where, **options)

    def graph_info(self, **scope):
        with self._mutex:
            return self._usable().graph_info(**scope)

    def pagerank(self, **options):
        """EdgeStore.pagerank duoi khoa cua kho."""
        with self._mutex:
            return self._usable().pagerank(**options)

    def pagerank_many(self, **options):
        """EdgeStore.pagerank_many duoi khoa cua kho."""
        with self._mutex:
            return self._usable().pagerank_many(**options)

    def shortest_path(self, source, target, **options):
        with self._mutex:
            return self._usable().shortest_path(source, target, **options)

    def components(self, **options):
        with self._mutex:
            return self._usable().components(**options)

    def run(self, algorithm, threads, scalars=(), arrays=()):
        """Chay thuat toan rieng duoi khoa cua kho; xem EdgeStore.run."""
        with self._mutex:
            return self._usable().run(algorithm, threads, scalars, arrays)

    def hot_state(self, kind, size, initial=None):
        with self._mutex:
            state = self._usable().hot_state(kind, size, initial)
            self._states.append(state)
            return state

    def warm(self, **options):
        """Nap truoc du lieu vao noi tinh (card, ban nen, bo nho dem); xem EdgeStore.warm."""
        with self._mutex:
            self._usable().warm(**options)

    def checkpoint(self):
        """Ghi ban chup roi lam rong nhat ky."""
        with self._writing():
            store = self._usable()
            store.vectors.flush(store.fields)
            self._write_snapshot(store, self._sequence)
            self._journal.reset()
            self._pending = 0
            store.release_retired()

    def close(self):
        with self._writing():
            if self._lock is None:
                return
            try:
                if self._store is not None:
                    self.checkpoint()
            finally:
                self._release()

    def _path(self, name):
        return os.path.join(self.directory, name)

    def _usable(self):
        if self._store is None:
            raise StoreFailed("store is closed or failed; open it again")
        return self._store

    def _release(self):
        # Ban sao giu tham chieu toi tep dang anh xa nen phai bo. Compute do nguoi dung dua vao co
        # the dang phuc vu kho khac: khong dong no (se giai phong state cua kho khac).
        for state in self._states:
            state.free()
        self._states = []
        if self._owns_compute:
            self.compute.close()
        else:
            self.compute.drop_mirrors()
        self._store = None
        if self._journal is not None:
            self._journal.close()
            self._journal = None
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def _meta(self):
        return {"format": FORMAT_VERSION, "dim": self.dim, "k": self.k,
                "config": plain_config(self.config)}

    def _open(self):
        if not os.path.exists(self._path("meta.json")):
            self._create()
        try:
            with open(self._path("meta.json"), encoding="utf-8") as f:
                found = json.load(f)
        except ValueError as error:
            raise CorruptStore(f"cannot read meta.json in {self.directory}: {error}") from error
        if found != self._meta():
            raise ValueError(f"{self.directory} was built with a different format, size or config; "
                             "rebuild it")
        self._journal = Journal(self._path("journal.log"))
        self._reload()

    def _create(self):
        others = set(os.listdir(self.directory)) - {"lock"}
        if others:
            raise CorruptStore(f"{self.directory} has files but no meta.json (not a store, or its "
                               f"creation was interrupted); not touching it: {sorted(others)}")
        store = self._empty_store(1)
        store.vectors.flush(store.fields)
        self._chain = int.from_bytes(os.urandom(4), "little")    # moi kho mot lich su rieng
        self._write_snapshot(store, 0)
        replace_file(self._path("meta.json"),
                     lambda f: f.write(json.dumps(self._meta(), indent=1).encode("utf-8")))

    def _empty_store(self, capacity):
        return EdgeStore(self.config, self.dim, self.k, capacity=capacity, compute=self.compute,
                         vectors=DiskVectors(self._path("vectors")))

    def _forget_changes(self):
        self._changes.clear()
        self._changes_size = 0

    def _write_snapshot(self, store, sequence):
        generation = store.parts.generation
        store.parts.flush()
        state = store.state()
        texts = state.pop("texts", None)
        extra = {**store.parts.state(len(state["alive"])), **store.index_state()}
        if texts:
            extra["texts"] = np.frombuffer(json.dumps(texts).encode("utf-8"), np.uint8)
        keys = np.frombuffer(json.dumps(state.pop("keys")).encode("utf-8"), np.uint8)
        attributes = np.frombuffer(json.dumps(state.pop("attributes")).encode("utf-8"), np.uint8)
        links = np.frombuffer(json.dumps(state.pop("links")).encode("utf-8"), np.uint8)
        learned = np.frombuffer(json.dumps(state.pop("learned")).encode("utf-8"), np.uint8)
        # Ma kiem cua cac dong vector; chi dong con song la duoc kiem lai luc mo (vectors.adopt).
        row_crc = store.vectors.checksums(len(state["alive"]))
        replace_file(self._path("snapshot.npz"),
                     lambda f: np.savez(f, keys=keys, attributes=attributes, links=links, learned=learned,
                                        row_crc=row_crc, sequence=np.uint64(sequence),
                                        chain=np.uint64(self._chain), **extra, **state))
        if store.parts.generation != generation or store.parts.matrix is None:
            self.compute.forget(PARTS)       # ban sao cu giu tep cu, Windows khong xoa duoc
        store.parts.discard_obsolete()

    def _reload(self):
        """Dung lai trang thai trong bo nho tu ban chup va nhat ky tren dia."""
        self.compute.drop_mirrors()
        self._store = None
        try:
            with open(self._path("snapshot.npz"), "rb") as f:
                with np.load(io.BytesIO(f.read()), allow_pickle=False) as data:
                    snapshot = {name: data[name] for name in data.files}
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile) as error:
            raise CorruptStore(f"cannot read the snapshot in {self.directory}: {error}") from error
        used = len(snapshot["alive"])
        vectors = DiskVectors(self._path("vectors"))
        names = {name for relation in self.config.relations for name in relation}
        if not vectors.holds(names, used, self.dim):
            raise CorruptStore(f"vector files in {self.directory} are missing or cut short")
        # Chua san cho de cac lan ghi dau sau khi mo khong phai cap phat lai ca bang va dung
        # lai ban sao tren card (nhiều giây ở 20.000 bản ghi).
        store = self._empty_store(max(used + used // GROWTH_ROOM, INITIAL_CAPACITY))
        # Ban chup luu tu truoc khi co thuoc tinh / lien ket / ma kiem thi thieu cac muc do.
        attributes, links, texts, learned = (
            json.loads(snapshot[name].tobytes()) if name in snapshot else None
            for name in ("attributes", "links", "texts", "learned"))
        try:
            store.restore(json.loads(snapshot["keys"].tobytes()), snapshot["alive"],
                          snapshot["ids"], snapshot["sims"], snapshot["cut"], attributes, links,
                          texts, learned)
            store.parts.restore(snapshot)
            store.restore_indexes(snapshot)
            store.vectors.adopt(store.fields, snapshot["alive"], snapshot.get("row_crc"))
        except VectorFileDamaged as error:
            raise CorruptStore(f"{self.directory}: {error}") from error
        except (ValueError, TypeError) as error:
            raise CorruptStore(f"the snapshot in {self.directory} is inconsistent: {error}") from error
        self._check_vector_files(store, snapshot["alive"])
        store.parts.remove_strays()     # truoc khi chay lai: tep ban chup dang tro toi la tep dung
        self._sequence = int(snapshot["sequence"])
        self._chain = int(snapshot["chain"]) if "chain" in snapshot else 0
        self._forget_changes()
        self._pending = 0
        for payload in self._journal.records():
            self._replay(store, payload)
        self._store = store

    def _check_vector_files(self, store, alive):
        """Vector con song phai dai 1 (hoac toan 0 neu thieu truong). Bat duoc NaN, so lon, byte
        hong lam lech do dai; khong bat duoc bit hong rat nho (xem docs/THIET_KE.md)."""
        for name, matrix in store.fields.items():
            for start in range(0, len(alive), CHECK_ROWS):
                part = np.flatnonzero(alive[start:start + CHECK_ROWS]) + start
                with np.errstate(invalid="ignore", over="ignore"):    # NaN/inf: tinh la hong
                    length = np.linalg.norm(matrix[part], axis=1)
                bad = ~((np.abs(length - 1) <= NORM_TOLERANCE) | (length == 0))
                if bad.any():
                    raise CorruptStore(f"vector file of field {name} in {self.directory} is "
                                       f"damaged at row {int(part[bad][0])}")

    def _replay(self, store, payload):
        sequence, operation, length = OPERATION.unpack_from(payload)
        if sequence <= self._sequence:
            return      # da nam trong ban chup (sap giua luc chup va luc cat nhat ky)
        offset = OPERATION.size + length
        key = payload[OPERATION.size:offset].decode("utf-8")
        count = 1       # so ban ghi trong thao tac, de tinh luc chup
        puts = self._read_puts(store, payload)
        if puts is not None:
            rows = [row for *_, row in puts if row is not None]
            if rows:
                store.place_next(rows)
            if operation == BATCH:
                store.upsert_many([record[:3] for record in puts])
            else:
                store.upsert(*puts[0][:3])
            count = len(puts)
        elif operation == SET_ATTRIBUTES:
            store.set_attributes(key, self._read_json(payload, offset)[0])
        elif operation == LINK:
            store.link(key, *self._read_json(payload, offset)[0])
        elif operation == UNLINK:
            store.unlink(key, *self._read_json(payload, offset)[0])
        elif operation == LEARN:
            self._replay_learn(store, self._read_json(payload, offset)[0])
        elif operation == DELETE:
            store.delete(key)
        elif operation == SET_TEXT:
            store.set_text(key, self._read_json(payload, offset)[0])
        elif operation == SET_PARTS:
            count, dim = SHAPE.unpack_from(payload, offset)
            vectors = np.frombuffer(payload, "<f4", count * dim, offset + SHAPE.size)
            store.set_parts(key, vectors.reshape(count, dim) if count else None)
        else:
            raise CorruptStore(f"unknown journal operation {operation}")
        self._record(sequence, payload)
        self._sequence = sequence
        self._pending += count

    @staticmethod
    def _replay_learn(store, body):
        action, *arguments = body
        if action == "reinforce":
            evidence, rate, updates = arguments
            store.reinforce(updates, evidence, rate)
        elif action == "decay":
            store.decay_learned(*arguments)
        elif action == "rollback":
            store.rollback_learned(*arguments)
        else:
            raise CorruptStore(f"unknown learning action {action!r}")

    def _read_puts(self, store, payload):
        """[(khoa, vector, thuoc tinh, dong)] cua mot thao tac ghi vector; None neu la loai khac."""
        _, operation, length = OPERATION.unpack_from(payload)
        offset = OPERATION.size + length
        if operation & ~ROW in (PUT, PUT_ATTRIBUTES):
            key = payload[OPERATION.size:offset].decode("utf-8")
            return [(key, *self._read_put(store, operation, payload, offset))]
        if operation != BATCH:
            return None
        puts = []
        while offset < len(payload):
            (size,) = LENGTH.unpack_from(payload, offset)
            offset += LENGTH.size
            item = payload[offset:offset + size]
            offset += size
            put, key_length = BATCH_ITEM.unpack_from(item)
            start = BATCH_ITEM.size + key_length
            puts.append((item[BATCH_ITEM.size:start].decode("utf-8"),
                         *self._read_put(store, put, item, start)))
        return puts

    def _read_put(self, store, operation, payload, offset):
        """Nguoc voi _encode_put: (vector, thuoc tinh hoac None la giu thuoc tinh hien co, dong
        hoac None)."""
        attributes, row = None, None
        if operation & ROW:
            (row,) = LENGTH.unpack_from(payload, offset)
            offset += LENGTH.size
        if operation & ~ROW == PUT_ATTRIBUTES:
            attributes, offset = self._read_json(payload, offset)
        elif operation & ~ROW != PUT:
            raise CorruptStore(f"unknown journal operation {operation} in a batch")
        vectors = {}
        count, offset = payload[offset], offset + 1
        for _ in range(count):
            (index,), offset = struct.unpack_from("<H", payload, offset), offset + 2
            vectors[store.names[index]] = np.frombuffer(payload, "<f4", self.dim, offset)
            offset += 4 * self.dim
        return vectors, attributes, row

    @staticmethod
    def _read_json(payload, offset):
        try:
            (length,) = LENGTH.unpack_from(payload, offset)
            offset += LENGTH.size
            return json.loads(payload[offset:offset + length].decode("utf-8")), offset + length
        except (struct.error, ValueError) as error:
            raise CorruptStore(f"journal record has unreadable JSON: {error}") from error

    def position(self):
        """(so thu tu thao tac cuoi, gia tri noi chuoi) cua kho."""
        with self._mutex:
            self._usable()
            return self._sequence, self._chain

    def changes(self, after, chain, limit_bytes=8 << 20):
        """Cac thao tac sau vi tri (after, chain) cua mot ban sao: (trang thai, [noi dung]).
        "ok": day la phan tiep theo (co the rong). "behind": may nay khong con giu du, ban sao phai
        chep lai. "diverged": hai ben khong cung lich su, khong duoc ap gi."""
        with self._mutex:
            self._usable()
            if after >= self._sequence:
                same = after == self._sequence and chain == self._chain
                return ("ok" if same else "diverged"), []
            floor = self._changes[0][0] - 1 if self._changes else self._sequence
            if after < floor:
                return "behind", []
            found, size = [], 0
            for _, before, payload in islice(self._changes, after - floor, None):
                if not found and before != chain:
                    return "diverged", []
                if found and size + len(payload) > limit_bytes:
                    break
                found.append(payload)
                size += len(payload)
            return "ok", found

    def apply_changes(self, payloads):
        """Ap cac thao tac lay tu changes() cua kho goc, dung thu tu, ghi nhat ky truoc."""
        with self._writing():
            store = self._usable()
            for expected, payload in enumerate(payloads, self._sequence + 1):
                if len(payload) < OPERATION.size or OPERATION.unpack_from(payload)[0] != expected:
                    raise ValueError(f"changes are not the next ones (expected {expected})")
            if not payloads:
                return
            try:
                for payload in payloads:
                    rows = [row for *_, row in self._read_puts(store, payload) or ()]
                    # May goc dung lai dong nay sau ban chup cua no; ban sao phai chup truoc.
                    if store.reuses_retired(rows):
                        self.checkpoint()
                    self._journal.append(payload)
                    self._replay(store, payload)
            except BaseException:
                self._store = None
                raise
            self._maybe_checkpoint()

    def _record(self, sequence, payload):
        """Noi mot thao tac vao chuoi va vao phan giu cho may du phong."""
        if self.keep_changes_bytes:
            self._changes.append((sequence, self._chain, payload))
            self._changes_size += len(payload)
            while self._changes and self._changes_size > self.keep_changes_bytes:
                self._changes_size -= len(self._changes.popleft()[2])
        self._chain = zlib.crc32(payload, self._chain)

    def backup(self, directory):
        """Chep nong ra thu muc moi (hoac rong), mo duoc nhu mot kho. Ghi se cho trong luc chep:
        chup mot ban roi chep ban chup va cac dong vector (chi phan dang dung); meta.json ghi cuoi
        cung nen ban chep do dang khong mo duoc (mo se tu choi) thay vi mo ra sai."""
        target = os.path.abspath(os.fspath(directory))
        source = os.path.abspath(self.directory)
        with self._writing():
            store = self._usable()
            if os.path.splitdrive(target)[0].lower() == os.path.splitdrive(source)[0].lower() \
                    and os.path.commonpath([target, source]) == source:
                raise ValueError("the backup must be outside the store directory")
            os.makedirs(target, exist_ok=True)
            if os.listdir(target):
                raise ValueError(f"backup target is not empty: {target}")
            self.checkpoint()
            rows = len(store.keys)
            os.makedirs(os.path.join(target, "vectors"))
            for i in range(len(store.names)):
                self._copy(store.vectors.path(i), os.path.join(target, "vectors",
                                                              os.path.basename(store.vectors.path(i))),
                           4 * rows * self.dim)
            if store.parts.records:
                source_parts = store.parts.path()
                self._copy(source_parts, os.path.join(target, "vectors",
                                                      os.path.basename(source_parts)),
                           4 * store.parts.used * store.parts.dim)
            self._copy(self._path("snapshot.npz"), os.path.join(target, "snapshot.npz"), None)
            sync_directory(os.path.join(target, "vectors"))
            replace_file(os.path.join(target, "meta.json"),
                         lambda f: f.write(json.dumps(self._meta(), indent=1).encode("utf-8")))

    @staticmethod
    def _copy(source, destination, size):
        """Chep 'size' byte dau (None: het) roi ep xuong dia."""
        with open(source, "rb") as src, open(destination, "wb") as dst:
            if size is None:
                shutil.copyfileobj(src, dst, 8 << 20)
            else:
                left = size
                while left:
                    chunk = src.read(min(left, 8 << 20))
                    if not chunk:
                        raise CorruptStore(f"{source} is shorter than the rows in use")
                    dst.write(chunk)
                    left -= len(chunk)
            dst.flush()
            sync_file(dst.fileno())

    def _commit(self, operation, key, body, apply):
        """Ghi nhat ky truoc, sua bo nho sau."""
        self._commit_many([(operation, key, body)], apply)

    def _commit_many(self, operations, apply, records=None):
        """operations: [(loai, khoa, than)]. Ep nhat ky mot lan roi moi sua bo nho. records: so ban
        ghi bi ghi, neu khac so thao tac."""
        # Ma hoa het truoc khi ghi de loi dau vao khong de lai nhat ky nua lo.
        payloads = []
        for sequence, (operation, key, body) in enumerate(operations, self._sequence + 1):
            encoded = key.encode("utf-8")
            payloads.append(OPERATION.pack(sequence, operation, len(encoded)) + encoded + body)
        try:
            self._journal.append_many(payloads)
            for payload in payloads:
                self._record(self._sequence + 1, payload)
                self._sequence += 1
            result = apply()
        except BaseException:
            # Khong con biet chac bo nho va dia khop nhau; mo lai se phuc hoi tu nhat ky.
            self._store = None
            raise
        self._pending += records or len(payloads)
        self._maybe_checkpoint()
        return result

    def _maybe_checkpoint(self):
        if (self._journal.size > self.checkpoint_bytes
                or self._pending >= self.checkpoint_operations):
            try:
                self.checkpoint()
            except OSError:
                # Thao tac da nam trong nhat ky nen van thanh cong; lan sau thu chup lai.
                log.exception("checkpoint of %s failed", self.directory)
