"""May chu HTTP cho mot DurableStore. Chay: python -m server.app cau_hinh.json

Ma bi mat lay tu bien moi truong: FUZZYGRAPH_TOKEN la ma quan tri, cac ma khac khai o 'users'
(xem access.py). Nghe ngoai may (khong phai 127.0.0.1) thi bat buoc co ma. Khong co TLS: dung sau
mot proxy neu di qua mang khong tin cay. Cau hinh 'primary' bien may nay thanh may du phong chi
doc (xem replica.py). Cau hinh 'failover' cho phep tu chuyen may qua mot trong tai (failover.py).
"""
import argparse
import base64
import ipaddress
import json
import logging
import os
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from syngraph import (ChainConfig, CompressedCompute, CpuCompute, DurableStore, GpuCompute,
                        Ivf, MlxCompute, StoreFailed)
from syngraph.system import prefer_performance

from . import failover, replica
from .access import ADMIN, READ, WRITE, User, find_user, load_users
from .lean_http import LeanRequestHandler

log = logging.getLogger("syngraph.server")
MAX_LENGTH_DIGITS = 18      # dai hon thi chac chan vuot moi gioi han; tranh doi chuoi so khong lo

COMPUTE = {"cpu": CpuCompute, "compressed": CompressedCompute, "cuda": GpuCompute,
           "mlx": MlxCompute}
RELATION_SETTINGS = ("relations", "threshold", "hop_decay", "max_hops", "beam", "per_node_limit",
                     "max_results")
REQUIRED = ("data", "dim", "k") + RELATION_SETTINGS
DEFAULTS = {"host": "127.0.0.1", "port": 8765, "compute": "cpu", "max_body_bytes": 16 << 20,
            "checkpoint_bytes": 256 << 20, "checkpoint_operations": 2000, "request_timeout": 30,
            "warm": True, "backup_dir": None, "search_index": None, "users": [], "primary": None,
            "replica_buffer_bytes": 64 << 20, "failover": None, "replication": None,
            "access_log": False, "readers": 0}
ATTRIBUTES_SUFFIX = "/attributes"
TEXT_SUFFIX = "/text"
PARTS_SUFFIX = "/parts"
LINKS_SUFFIX = "/links"
MAX_PAGE = 10000            # so khoa toi da mot trang /records/list
GROUP_LIMIT = 64            # so lan ghi le toi da mot nhom (mot lan ep dia)
SEARCH_LIMIT = 256          # so cau tim toi da lay ra moi luot
MAX_READERS = 64            # so tien trinh chi doc toi da
ADMIN_PATHS = ("/index", "/checkpoint", "/backup", "/promote", "/replica/snapshot",
               "/replica/changes", "/links/decay", "/links/rollback", "/links/learned")


class BadRequest(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def read_settings(path):
    with open(path, encoding="utf-8") as f:
        given = json.load(f)
    missing = [name for name in REQUIRED if name not in given]
    unknown = sorted(set(given) - set(REQUIRED) - set(DEFAULTS))
    if missing or unknown:
        raise ValueError(f"config {path}: missing {missing}, unknown {unknown}")
    settings = {**DEFAULTS, **given}
    if settings["compute"] not in COMPUTE:
        raise ValueError(f"compute must be one of {sorted(COMPUTE)}")
    for name in ("warm", "access_log"):
        if not isinstance(settings[name], bool):
            raise ValueError(f"{name} must be true or false")
    readers = settings["readers"]
    if isinstance(readers, bool) or not isinstance(readers, int) or not 0 <= readers <= MAX_READERS:
        raise ValueError(f"readers must be a whole number from 0 to {MAX_READERS}")
    folder = os.path.dirname(os.path.abspath(path))
    settings["data"] = os.path.join(folder, settings["data"])
    if settings["backup_dir"] is not None:
        if not isinstance(settings["backup_dir"], str) or not settings["backup_dir"]:
            raise ValueError("backup_dir must be a folder path or null")
        settings["backup_dir"] = os.path.join(folder, settings["backup_dir"])
    if settings["search_index"] is not None:
        settings["search_index"] = index_settings(settings["search_index"])
    if settings["primary"] is not None:
        settings["primary"] = primary_settings(settings["primary"])
    if settings["failover"] is not None:
        settings["failover"] = failover.settings(settings["failover"])
    if settings["replication"] is not None:
        settings["replication"] = replication_settings(settings["replication"])
    buffer = settings["replica_buffer_bytes"]
    if isinstance(buffer, bool) or not isinstance(buffer, int) or buffer < 0:
        raise ValueError("replica_buffer_bytes must be a number of bytes, 0 or more")
    return settings


def replication_settings(given):
    """Ghi dong bo mot phan: {"wait_for": so may du phong, "timeout_seconds": thoi gian doi toi da}."""
    if not isinstance(given, dict) or set(given) != {"wait_for", "timeout_seconds"}:
        raise ValueError("replication needs 'wait_for' (standbys) and 'timeout_seconds'")
    wait, timeout = given["wait_for"], given["timeout_seconds"]
    if isinstance(wait, bool) or not isinstance(wait, int) or wait < 1:
        raise ValueError("replication.wait_for must be a whole number, 1 or more")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0:
        raise ValueError("replication.timeout_seconds must be > 0")
    return {"wait_for": wait, "timeout_seconds": float(timeout)}


def primary_settings(given):
    """May chinh cua mot may du phong: {"url", "token_env", "poll_seconds", "wait_seconds"}."""
    if not isinstance(given, dict) or set(given) - {"url", "token_env", "poll_seconds",
                                                    "wait_seconds"} \
            or not isinstance(given.get("url"), str) \
            or not given["url"].startswith(("http://", "https://")) \
            or not isinstance(given.get("token_env"), str):
        raise ValueError("primary needs 'url' (http or https), 'token_env' and optionally "
                         "'poll_seconds'")
    poll = given.get("poll_seconds", 1.0)
    if isinstance(poll, bool) or not isinstance(poll, (int, float)) or not poll > 0:
        raise ValueError("poll_seconds must be > 0")
    wait = given.get("wait_seconds", 0)
    if isinstance(wait, bool) or not isinstance(wait, (int, float)) \
            or not 0 <= wait <= replica.LONG_POLL_LIMIT:
        raise ValueError(f"wait_seconds must be between 0 and {replica.LONG_POLL_LIMIT}")
    return {"url": given["url"].rstrip("/"), "token_env": given["token_env"], "poll_seconds": poll,
            "wait_seconds": wait}


def index_settings(given):
    """{"fields": [...], cac tham so cua Ivf} -> (cac truong, Ivf)."""
    if not isinstance(given, dict) or not isinstance(given.get("fields"), list) \
            or not all(isinstance(name, str) for name in given["fields"]):
        raise ValueError("search_index needs 'fields': a list of field names")
    try:
        return given["fields"], Ivf(**{k: v for k, v in given.items() if k != "fields"})
    except TypeError as error:
        raise ValueError(f"search_index: {error}") from error


def chain_config(settings):
    relations = settings["relations"]
    if not relations or not all(isinstance(pair, list) and len(pair) == 2
                                and all(isinstance(name, str) for name in pair)
                                for pair in relations):
        raise ValueError("relations must be a non-empty list of [query field, target field]")
    values = {name: settings[name] for name in RELATION_SETTINGS}
    return ChainConfig(**{**values, "relations": tuple(tuple(pair) for pair in relations)})


def is_loopback(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def field_of(body, name, kind, default=...):
    """Lay body[name] dung kieu; thieu ma khong co mac dinh, hoac sai kieu: loi 400."""
    value = body.get(name, default)
    if value is default and default is not ...:
        return value
    if value is ... or isinstance(value, bool) or not isinstance(value, kind):
        raise BadRequest(400, f"'{name}' is missing or has the wrong type")
    return value


def flag_of(body, name):
    """Cong true/false, mac dinh false; kieu khac: loi 400."""
    value = body.get(name, False)
    if not isinstance(value, bool):
        raise BadRequest(400, f"'{name}' must be true or false")
    return value


def keys_of(body):
    keys = field_of(body, "allowed_keys", list, None)
    if keys is not None and not all(isinstance(key, str) for key in keys):
        raise BadRequest(400, "'allowed_keys' must be a list of strings")
    return keys


def filter_options(body, user):
    """Bo loc chung: danh sach khoa va/hoac dieu kien thuoc tinh (kho tu kiem gia tri), luon bi
    thu vao pham vi cua nguoi goi."""
    return {"allowed_keys": keys_of(body),
            "where": user.narrow(field_of(body, "where", dict, None))}


def search_options(body, user):
    return {"field": field_of(body, "field", str), "limit": field_of(body, "limit", int),
            "min_score": field_of(body, "min_score", (int, float), None),
            "probes": field_of(body, "probes", int, None),
            "selective": flag_of(body, "selective"), **filter_options(body, user)}


def role_needed(method, path):
    if path in ADMIN_PATHS:
        return ADMIN
    if method in ("PUT", "DELETE") or (method == "POST"
                                      and path in ("/records/batch", "/links", "/links/feedback", "/texts",
                                                 "/parts")):
        return WRITE
    return READ


def walk_options(body):
    """Tuy chon cach duyet cua /expand (kho tu kiem gia tri)."""
    paths = body.get("paths", False)
    if not isinstance(paths, bool):
        raise BadRequest(400, "'paths' must be true or false")
    options = {"paths": paths, "max_hops": field_of(body, "max_hops", int, None),
               "min_strength": field_of(body, "min_strength", (int, float), None),
               "links": field_of(body, "links", list, None),
               "direction": field_of(body, "direction", str, "out")}
    relations = field_of(body, "relations", list, None)
    if relations is not None and not all(
            isinstance(pair, list) and len(pair) == 2 and all(isinstance(n, str) for n in pair)
            for pair in relations):
        raise BadRequest(400, "'relations' must be a list of [query field, target field]")
    return {**options, "relations": relations}


MAX_GRAPH_LIMIT = 10_000


def graph_options(body, user):
    """Tuy chon chon canh va pham vi chung cho /graph/*."""
    relations = field_of(body, "relations", list, None)
    if relations is not None and not all(
            isinstance(pair, list) and len(pair) == 2 and all(isinstance(n, str) for n in pair)
            for pair in relations):
        raise BadRequest(400, "'relations' must be a list of [query field, target field]")
    engine = field_of(body, "engine", str, None)
    return {"engine": engine, "relations": relations,
            "min_strength": field_of(body, "min_strength", (int, float), None),
            "links": field_of(body, "links", list, None),
            "direction": field_of(body, "direction", str, "out"), **filter_options(body, user)}


def graph_limit(body, default):
    limit = field_of(body, "limit", int, default)
    if not 1 <= limit <= MAX_GRAPH_LIMIT:
        raise BadRequest(400, f"'limit' must be between 1 and {MAX_GRAPH_LIMIT}")
    return limit


def link_of(item):
    """Mot lien ket trong than yeu cau -> (nguon, dich, kieu, trong so)."""
    if not isinstance(item, dict) or set(item) - {"source", "target", "type", "weight"}:
        raise BadRequest(400, "a link has 'source', 'target', 'type' and optionally 'weight'")
    return (field_of(item, "source", str), field_of(item, "target", str),
            field_of(item, "type", str), field_of(item, "weight", (int, float), 1.0))


def feedback_of(item):
    """Mot phan hoi trong than yeu cau -> (nguon, dich, kieu, tin hieu)."""
    if not isinstance(item, dict) or set(item) - {"source", "target", "type", "signal"}:
        raise BadRequest(400, "a feedback has 'source', 'target', 'type' and 'signal'")
    return (field_of(item, "source", str), field_of(item, "target", str),
            field_of(item, "type", str), field_of(item, "signal", (int, float)))


def record_json(key, record):
    return {"key": key, "attributes": record["attributes"],
            "vectors": {name: vector.tolist() for name, vector in record["vectors"].items()},
            **{name: record[name] for name in ("text", "part_count") if name in record}}


def number_map(body, name):
    """body[name] la {ten: so} (hoac khong co)."""
    found = field_of(body, name, dict, None)
    if found is not None and not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                     for v in found.values()):
        raise BadRequest(400, f"'{name}' must map names to numbers")
    return found


def hybrid_options(body, user):
    """Tuy chon cua /search/hybrid (kho tu kiem gia tri)."""
    options = {"vectors": field_of(body, "vectors", dict, None),
               "text": field_of(body, "text", str, None),
               "parts": field_of(body, "parts", list, None),
               "weights": number_map(body, "weights"),
               "candidates": field_of(body, "candidates", int, None),
               "diversity_field": field_of(body, "diversity_field", str, None),
               "min_score": field_of(body, "min_score", (int, float), None),
               "probes": field_of(body, "probes", int, None), **filter_options(body, user)}
    for name, default in (("text_weight", 1.0), ("parts_weight", 1.0), ("diversity", 0.0)):
        options[name] = field_of(body, name, (int, float), default)
    return options


def retrieve_options(body, user):
    """Tuy chon cua /search/graph: tim vector roi di tiep tren do thi (kho tu kiem gia tri)."""
    options = {"field": field_of(body, "field", str),
               "seeds": field_of(body, "seeds", int, 10),
               "min_score": field_of(body, "min_score", (int, float), None),
               "probes": field_of(body, "probes", int, None),
               **filter_options(body, user), **walk_options(body)}
    for name, default in (("vector_weight", 1.0), ("graph_weight", 1.0), ("diversity", 0.0)):
        options[name] = field_of(body, name, (int, float), default)
    return options


def batch_of(body, name, kind):
    """{"records": [{"key": ..., name: ...}]} -> [(khoa, gia tri)]; gia tri null la xoa."""
    records = field_of(body, "records", list)
    if not all(isinstance(record, dict) and set(record) == {"key", name} for record in records):
        raise BadRequest(400, f"records need exactly 'key' and '{name}'")
    return [(field_of(record, "key", str),
             None if record[name] is None else field_of(record, name, kind)) for record in records]


def seeds_of(seeds, name):
    if not isinstance(seeds, dict) or not all(
            isinstance(s, (int, float)) and not isinstance(s, bool) for s in seeds.values()):
        raise BadRequest(400, f"'{name}' must map keys to numbers")
    return seeds


# Thoi gian cua yeu cau dang xu ly tren luong nay: [cho luong kho, lam, co nhom lon nhat]. Gui lai
# trong dau Server-Timing de ben goi biet cau cham vi xep hang hay vi tinh lau.
_TIMING = threading.local()


def _note_timing(queue, work, group):
    parts = getattr(_TIMING, "parts", None)
    if parts is not None:       # chi luong dang tra loi mot yeu cau moi ghi
        parts[0] += queue
        parts[1] += work
        parts[2] = max(parts[2], group)


class Waiting:
    """Mot viec dang xep hang de duoc gom voi viec khac: group quyet dinh gom voi ai, value la
    du lieu cua rieng no, reply nhan ket qua hoac loi cua rieng no. queued/started/size chi de
    do: luc vao hang, luc luong kho bat dau ca nhom, va so cau trong nhom."""
    __slots__ = ("group", "value", "reply", "queued", "started", "size")

    def __init__(self, group, value):
        self.group, self.value, self.reply = group, value, Future()
        self.queued, self.started, self.size = time.perf_counter(), None, 1


class Service:
    """Moi viec voi kho chay tren mot luong rieng: card do hoa gan voi luong, va kho von da xu
    ly lan luot tung thao tac. Thao tac doi kho di qua them mot luong ghi (_change) nen chung
    lan luot voi nhau, con viec doc van chen vao duoc luc luong ghi dang cho dia."""

    def __init__(self, settings, token):
        self.users = load_users(settings["users"], token, os.environ)
        if not self.users and not is_loopback(settings["host"]):
            raise ValueError("set FUZZYGRAPH_TOKEN (or 'users') before listening on a non-local "
                             "address")
        self.data = os.path.abspath(settings["data"])
        self.backup_dir = settings["backup_dir"]
        self.index_fields, self.index_settings = settings["search_index"] or ([], Ivf())
        self.follower, self._promoting = None, threading.Lock()
        self.acks, self.replication = replica.Acks(), settings["replication"]
        self.keeper, self._sequence = None, None    # giay thue va so thu tu thao tac moi nhat
        self._on_sequence, self.readers = None, None    # tien trinh chi doc (readers.py)
        primary, watch = settings["primary"], settings["failover"]
        if primary and watch and failover.was_promoted(self.data) \
                and not os.path.exists(os.path.join(self.data, replica.MARKER)):
            log.warning("this node was promoted earlier: running as the primary, 'primary' in the "
                        "config is ignored")
            primary = None
        if primary:
            # 'token' chi co khi tien trinh chinh tu dung tien trinh doc; cau hinh khong dat duoc.
            primary_token = primary.get("token") \
                or self._secret(primary["token_env"], "token of the primary")
        if watch:
            arbiter_token = self._secret(watch["token_env"], "token of the arbiter")
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._writer = ThreadPoolExecutor(max_workers=1)
        self._queue_lock, self._searches, self._puts = threading.Lock(), [], []
        self._draining = False      # da co mot viec "tra loi cau tim" nam trong hang luong kho
        try:
            if primary:
                replica.prepare(self.data, primary["url"], primary_token,
                                lambda folder: DurableStore(folder, chain_config(settings),
                                                            settings["dim"], settings["k"]).close())
            self.store = self._run(lambda: DurableStore(
                settings["data"], chain_config(settings), settings["dim"], settings["k"],
                compute=COMPUTE[settings["compute"]](),
                checkpoint_bytes=settings["checkpoint_bytes"],
                checkpoint_operations=settings["checkpoint_operations"],
                keep_changes_bytes=settings["replica_buffer_bytes"]))
            if settings["warm"]:
                started = time.perf_counter()
                self._run(self.store.warm)
                log.info("warmed %d records in %.2f s", len(self.store),
                         time.perf_counter() - started)
            for name in self.index_fields:
                log.info("search index of %s: %s", name,
                         self._run(lambda: self.store.ensure_index(name, self.index_settings)))
            if primary:
                self.follower = replica.Follower(
                    primary["url"], primary_token, primary["poll_seconds"],
                    lambda: self._run(self.store.position),
                    lambda changes: self._change(lambda: self.store.apply_changes(changes)),
                    primary["wait_seconds"], primary.get("id"))
                self.follower.start()
            if watch:
                self.keeper = failover.Keeper(watch, arbiter_token, self.data)
                self.keeper.save()      # giu ten may qua cac lan khoi dong
                self._sequence = self._run(self.store.position)[0]
                self.keeper.start(self._renew)
        except BaseException:
            if self.follower is not None:
                self.follower.stop()
            self._writer.shutdown()
            self._worker.shutdown()
            raise

    @staticmethod
    def _secret(name, what):
        value = os.environ.get(name)
        if not value:
            raise ValueError(f"environment variable {name} ({what}) is not set")
        return value

    def _run(self, work):
        queued, spent = time.perf_counter(), []

        def timed():
            started = time.perf_counter()
            try:
                return work()
            finally:
                spent.append((started, time.perf_counter()))
        try:
            return self._dispatch(timed)
        finally:
            if spent:
                _note_timing(spent[0][0] - queued, spent[0][1] - spent[0][0], 1)

    def _dispatch(self, work):
        return self._worker.submit(self._job, work).result()

    def _change(self, work):
        """Thao tac doi kho: xep sau cac thao tac ghi truoc no roi chay tren luong kho. Bat buoc
        di qua day: goi thang tren luong kho trong luc mot nhom ghi dang do se ket."""
        return self._writer.submit(self._run, work).result()

    def _search(self, vector, options):
        """Cac cau tim cung cho, cung bo loc duoc tinh trong mot luot khi may tinh cho ket qua
        giong het tung bit (card). Khong doi them: chi gom nhung cau da xep hang san."""
        if options["probes"] is not None or options["selective"] \
                or not self.store.compute.batch_bit_exact:
            return self._run(lambda: self.store.search(vector, **options))
        return self._queued(Waiting(("search", json.dumps(options, sort_keys=True)),
                                    (vector, options)))

    def _hybrid(self, limit, options):
        """Tim lai: cac cau cung tuy chon va bo loc dang cho duoc tinh chung mot luot
        (hybrid_search_many, ket qua tung cau giong het tung bit so voi hoi rieng)."""
        request = {name: options.pop(name) for name in ("vectors", "text", "parts")}
        key = json.dumps([limit, options], sort_keys=True, default=repr)
        return self._queued(Waiting(("hybrid", key), (request, limit, options)))

    def _parts(self, queries, limit, options):
        key = json.dumps([limit, options], sort_keys=True, default=repr)
        return self._queued(Waiting(("parts", key), (queries, limit, options)))

    def _graph(self, vector, limit, options):
        """Tim vector roi duyet: cac cau cung tuy chon va bo loc dang cho duoc tinh chung mot luot
        (retrieve_many, ket qua tung cau giong het tung bit so voi hoi rieng)."""
        key = json.dumps([limit, options], sort_keys=True, default=repr)
        return self._queued(Waiting(("graph", key), (vector, limit, options)))

    def _queued(self, waiting):
        """Xep mot cau tim vao hang cho; luong kho gom cac cau cung nhom. Khong doi them: chi gom
        nhung cau da xep hang san."""
        with self._queue_lock:
            self._searches.append(waiting)
            schedule, self._draining = not self._draining, True
        if schedule:    # mot viec cho moi dot cau tim: luot ghi chi phai doi toi da mot dot
            try:
                self._worker.submit(self._job, self._answer_searches)
            except BaseException:       # luong kho da dong: cau sau van thu xep viec moi
                with self._queue_lock:
                    self._draining = False
                raise
        try:
            return waiting.reply.result()
        finally:
            if waiting.started is not None:
                _note_timing(waiting.started - waiting.queued,
                             time.perf_counter() - waiting.started, waiting.size)

    def _answer_searches(self):
        """Tren luong kho: lay cac cau dang cho, gom theo bo loc."""
        with self._queue_lock:
            taken, self._searches = self._searches[:SEARCH_LIMIT], self._searches[SEARCH_LIMIT:]
            self._draining = more = bool(self._searches)
        if more:        # con thua: xep dot sau ra cuoi hang, sau cac luot ghi dang doi
            self._worker.submit(self._job, self._answer_searches)
        groups = {}
        for item in taken:
            groups.setdefault(item.group, []).append(item)
        for items in groups.values():
            started = time.perf_counter()
            for item in items:
                item.started, item.size = started, len(items)
            self._answer_group(items)

    def _answer_group(self, items):
        kind = items[0].group[0]
        if kind != "search":
            self._answer_many(kind, items)
            return
        together, vectors = [], []
        for item in items if len(items) > 1 else ():
            vector, options = item.value
            try:
                vectors.append(self.store.check_vector(options["field"], vector))
            except Exception:
                continue        # tra loi rieng o duoi de loi chi ve dung nguoi gui
            together.append(item)
        if len(together) > 1:
            try:
                found = self.store.search_many(vectors, **together[0].value[1])
            except Exception:
                log.debug("grouped search failed, answering one by one", exc_info=True)
            else:
                for item, result in zip(together, found):
                    item.reply.set_result(result)
        for item in items:
            if not item.reply.done():
                vector, options = item.value
                try:
                    item.reply.set_result(self.store.search(vector, **options))
                except BaseException as error:
                    item.reply.set_exception(error)

    def _answer_many(self, kind, items):
        """Tim lai / nhieu vector: thu ca nhom; loi o mot cau thi tra loi rieng tung cau de loi chi
        ve dung nguoi gui."""
        _, limit, options = items[0].value
        if len(items) > 1:
            try:
                if kind == "hybrid":
                    found = self.store.hybrid_search_many([item.value[0] for item in items], limit,
                                                          **options)
                elif kind == "graph":
                    found = self.store.retrieve_many([item.value[0] for item in items], limit=limit,
                                                     **options)
                else:
                    found = self.store.search_parts_many([item.value[0] for item in items], limit,
                                                         **options)
            except Exception:
                log.debug("grouped %s search failed, answering one by one", kind, exc_info=True)
            else:
                for item, result in zip(items, found):
                    item.reply.set_result(result)
        for item in items:
            if not item.reply.done():
                value, limit, options = item.value
                try:
                    if kind == "hybrid":
                        found = self.store.hybrid_search(limit, **value, **options)
                    elif kind == "graph":
                        found = self.store.retrieve(value, limit=limit, **options)
                    else:
                        found = self.store.search_parts(value, limit, **options)
                    item.reply.set_result(found)
                except BaseException as error:
                    item.reply.set_exception(error)

    def _put(self, user, key, vectors, attributes):
        """Cac lan ghi le cung cho vao chung mot nhom: moi ban ghi van la mot thao tac rieng (cung
        bit, cung nhat ky), chi ep dia mot lan, va viec doc khong phai cho lan ep do."""
        waiting = Waiting(key, (user, vectors, attributes))
        with self._queue_lock:
            self._puts.append(waiting)
        self._writer.submit(self._write_waiting)
        try:
            waiting.reply.result()
        finally:
            if waiting.started is not None:     # cho luong ghi / ghi ca nhom (ep dia, ap vao kho)
                _note_timing(waiting.started - waiting.queued,
                             time.perf_counter() - waiting.started, waiting.size)

    def _write_waiting(self):
        """Tren luong ghi. Nhom dung truoc khoa trung de hai lan ghi mot khoa giu dung thu tu."""
        with self._queue_lock:
            count, keys = 0, set()
            for item in self._puts[:GROUP_LIMIT]:
                if item.group in keys:
                    break
                keys.add(item.group)
                count += 1
            taken, self._puts = self._puts[:count], self._puts[count:]
        if not taken:
            return
        started = time.perf_counter()
        for item in taken:
            item.started, item.size = started, len(taken)

        def check(position):
            user, _, attributes = taken[position].value
            self._check_lease()         # co the da xep hang qua han
            self._may_write(user, taken[position].group, attributes)

        def applied(positions):
            for position in positions:
                taken[position].reply.set_result(None)

        try:
            errors = self.store.upsert_group(
                [(item.group, item.value[1], item.value[2]) for item in taken],
                run=self._run, check=check, applied=applied)
        except BaseException as error:
            errors = [error] * len(taken)
        for item, error in zip(taken, errors):
            if item.reply.done():
                continue
            if error is None:
                item.reply.set_result(None)
            else:
                item.reply.set_exception(error)

    def _job(self, work):
        """Chay tren luong kho. Co trong tai hoac tien trinh doc thi nho so thu tu sau moi viec, de
        luong gia han khong phai xep hang sau mot viec dai (va ngung gia han khi kho da hong), va
        tien trinh doc biet minh da bat kip chua truoc khi ai do nhan duoc tra loi cua lan ghi."""
        try:
            return work()
        finally:
            if self.keeper is not None or self._on_sequence is not None:
                try:
                    sequence = self.store.position()[0]
                except StoreFailed:
                    sequence = None
                if sequence != self._sequence or self._on_sequence is None:
                    self._sequence = sequence
                    if self._on_sequence is not None:
                        self._on_sequence(sequence)

    @property
    def sequence(self):
        """So thu tu thao tac moi nhat da ap; None khi kho hong. Chi theo doi sau watch_sequence."""
        return self._sequence

    def watch_sequence(self, changed):
        """Goi changed(so thu tu) tren luong kho moi khi kho doi, va mot lan ngay luc nay."""
        def start():
            self._on_sequence, self._sequence = changed, None
        self._run(start)

    def copy_store(self, folder):
        """Chep nong kho vao thu muc trong."""
        self._change(lambda: self.store.backup(folder))

    def close(self):
        self.acks.close()
        try:
            if self.keeper is not None:
                self.keeper.stop()
            if self.follower is not None:
                self.follower.stop()
            self._change(self.store.close)
        finally:
            self._writer.shutdown()
            self._worker.shutdown()

    def handle(self, method, path, body, user):
        """Tra ve noi dung tra loi (dict), hoac replica.Download."""
        need = role_needed(method, path)
        if user.role < need:
            raise BadRequest(403, "this token may not do that")
        if need != WRITE:
            return self._route(method, path, body, user)
        if self.follower is not None:
            raise BadRequest(409, "this server is a standby: write to the primary, or promote it")
        self._check_lease()
        reply = self._route(method, path, body, user)
        # Het han giua chung thi khong duoc bao thanh cong: may khac co the da nhan ghi.
        self._check_lease("; the write may or may not survive")
        self.acks.wrote()
        if self.replication is not None:
            self._confirm_by_standbys()
        return reply

    def _confirm_by_standbys(self):
        """Ghi dong bo mot phan: chi bao xong khi du may du phong da ghi thao tac xuong dia."""
        target = self._run(lambda: self.store.position()[0])
        wait, timeout = self.replication["wait_for"], self.replication["timeout_seconds"]
        if not self.acks.wait_for(target, wait, timeout):
            raise BadRequest(503, f"the write is stored on this server but {wait} standby(s) did "
                                  f"not confirm it within {timeout:g} s; it may be lost if this "
                                  "server fails")

    def _check_lease(self, consequence=""):
        keeper = self.keeper
        if keeper is not None and not keeper.valid():
            raise BadRequest(503, "this server does not hold the write lease: "
                                  f"{keeper.status()['reason']}{consequence}")

    def _route(self, method, path, body, user):
        if method == "GET" and path == "/health":
            if user.scope is not None:      # so ban ghi la thong tin ngoai pham vi
                return {"status": "ok"}
            reply = {"status": "ok", "records": self._run(lambda: len(self.store))}
            follower = self.follower
            if follower is not None:
                reply["replication"] = follower.status()
            if self.readers is not None:
                reply["readers"] = self.readers.status()
            if self.keeper is not None:
                lease = self.keeper.status()
                if follower is not None and lease["writable"]:      # duoc cap, chua nang xong
                    lease.update(writable=False, reason="being promoted")
                reply["failover"] = lease
            return reply
        if method == "POST" and path == "/records/batch":
            records = field_of(body, "records", list)
            if not all(isinstance(record, dict) for record in records):
                raise BadRequest(400, "'records' must contain objects")
            if any(set(record) - {"key", "vectors", "attributes"} for record in records):
                raise BadRequest(400, "records may only contain 'key', 'vectors' and 'attributes'")
            values = [(field_of(record, "key", str), field_of(record, "vectors", dict),
                       field_of(record, "attributes", dict, None)) for record in records]
            self._write(user, [(key, attributes) for key, _, attributes in values],
                        lambda: self.store.upsert_many(values))
            return {"stored": len(values)}
        if path.startswith("/records/") and path.endswith(ATTRIBUTES_SUFFIX) \
                and len(path) > len("/records/") + len(ATTRIBUTES_SUFFIX):
            key = unquote(path[len("/records/"):-len(ATTRIBUTES_SUFFIX)], errors="strict")
            if method == "GET":
                return {"attributes": self._for(user, [key],
                                                lambda: self.store.get_attributes(key))}
            if method == "PUT":
                attributes = field_of(body, "attributes", dict)
                self._for(user, [key], lambda: (self._may_write(user, key, attributes),
                                                self.store.set_attributes(key, attributes)),
                          write=True)
                return {"stored": key}
        elif path.startswith("/records/") and path.endswith(TEXT_SUFFIX) and method == "PUT" \
                and len(path) > len("/records/") + len(TEXT_SUFFIX):
            key = unquote(path[len("/records/"):-len(TEXT_SUFFIX)], errors="strict")
            text = None if body.get("text") is None else field_of(body, "text", str)
            self._for(user, [key], lambda: self.store.set_text(key, text), write=True)
            return {"stored": key}
        elif path.startswith("/records/") and path.endswith(PARTS_SUFFIX) \
                and method in ("GET", "PUT") and len(path) > len("/records/") + len(PARTS_SUFFIX):
            key = unquote(path[len("/records/"):-len(PARTS_SUFFIX)], errors="strict")
            if method == "GET":
                found = self._for(user, [key], lambda: self.store.get_parts(key))
                return {"parts": found.tolist()}
            vectors = None if body.get("parts") is None else field_of(body, "parts", list)
            self._for(user, [key], lambda: self.store.set_parts(key, vectors), write=True)
            return {"stored": key}
        elif method == "GET" and path.startswith("/records/") and path.endswith(LINKS_SUFFIX) \
                and len(path) > len("/records/") + len(LINKS_SUFFIX):
            key = unquote(path[len("/records/"):-len(LINKS_SUFFIX)], errors="strict")
            found = self._for(user, [key], lambda: [
                link for link in self.store.links(key)
                if user.scope is None or not self._hidden(user, link[:2])])
            return {"links": [dict(zip(("source", "target", "type", "weight"), link))
                              for link in found]}
        elif method == "POST" and path == "/records/list":
            after = field_of(body, "after", str, None)
            limit = field_of(body, "limit", int, 1000)
            if not 1 <= limit <= MAX_PAGE:
                raise BadRequest(400, f"'limit' must be 1 to {MAX_PAGE}")
            options = filter_options(body, user)
            keys = self._run(lambda: self.store.list_keys(after, limit, **options))
            return {"keys": keys, "next": keys[-1] if len(keys) == limit else None}
        elif path.startswith("/records/") and path != "/records/":
            key = unquote(path[len("/records/"):], errors="strict")
            if method == "GET":
                return record_json(key, self._for(user, [key], lambda: self.store.get(key)))
            if method == "PUT":
                vectors = field_of(body, "vectors", dict)
                attributes = field_of(body, "attributes", dict, None)
                self._put(user, key, vectors, attributes)
                return {"stored": key}
            if method == "DELETE":
                self._for(user, [key], lambda: self.store.delete(key), write=True)
                return {"deleted": key}
        if method == "POST" and path == "/search":
            vector, rest = field_of(body, "vector", list), search_options(body, user)
            return {"results": self._search(vector, rest)}
        if method == "POST" and path == "/search/batch":
            vectors, rest = field_of(body, "vectors", list), search_options(body, user)
            if not all(isinstance(vector, list) for vector in vectors):
                raise BadRequest(400, "'vectors' must be a list of vectors")
            fast = flag_of(body, "fast")
            return {"results": self._run(
                lambda: self.store.search_many(vectors, fast=fast, **rest))}
        if method == "POST" and path in ("/texts", "/parts"):
            name, kind, store = (("text", str, self.store.set_texts) if path == "/texts"
                                 else ("parts", list, self.store.set_parts_many))
            records = batch_of(body, name, kind)
            self._for(user, list(dict.fromkeys(key for key, _ in records)),
                      lambda: store(records), write=True)
            return {"stored": len(records)}
        if method == "POST" and path == "/search/hybrid":
            limit, options = field_of(body, "limit", int), hybrid_options(body, user)
            return {"results": self._hybrid(limit, options)}
        if method == "POST" and path == "/search/graph":
            vector, limit = field_of(body, "vector", list), field_of(body, "limit", int)
            return {"results": self._graph(vector, limit, retrieve_options(body, user))}
        if method == "POST" and path == "/search/parts":
            queries, limit = field_of(body, "vectors", list), field_of(body, "limit", int)
            options = filter_options(body, user)
            return {"results": self._parts(queries, limit, options)}
        if method == "POST" and path == "/graph/communities":
            options = graph_options(body, user)
            extra = {"limit": graph_limit(body, 10), "sample": field_of(body, "sample", int, 5),
                     "resolution": field_of(body, "resolution", (int, float), 1.0)}
            if not 0 <= extra["sample"] <= MAX_PAGE:
                raise BadRequest(400, f"'sample' must be between 0 and {MAX_PAGE}")
            return self._run(lambda: self.store.communities(**extra, **options))
        if method == "POST" and path == "/links":
            links = [link_of(item) for item in field_of(body, "links", list)]
            self._for(user, list(dict.fromkeys(key for link in links for key in link[:2])),
                      lambda: self.store.link_many(links), write=True)
            return {"stored": len(links)}
        if method == "POST" and path == "/links/feedback":
            updates = [feedback_of(item) for item in field_of(body, "updates", list)]
            evidence = field_of(body, "evidence", str)
            rate = field_of(body, "rate", (int, float), None)
            changed = self._for(user, list(dict.fromkeys(key for u in updates for key in u[:2])),
                                lambda: self.store.reinforce(updates, evidence, rate), write=True)
            return {"changed": changed}
        if method == "POST" and path == "/links/decay":
            fraction = field_of(body, "fraction", (int, float))
            return {"changed": self._change(lambda: self.store.decay_learned(fraction))}
        if method == "POST" and path == "/links/rollback":
            version = field_of(body, "version", int)
            return {"changed": self._change(lambda: self.store.rollback_learned(version))}
        if method == "POST" and path == "/links/learned":
            return self._run(self.store.learned_info)
        if method == "DELETE" and path == "/links":
            source, target, kind, _ = link_of(body)
            self._for(user, [source, target], lambda: self.store.unlink(source, target, kind),
                      write=True)
            return {"deleted": True}
        if method == "POST" and path == "/expand":
            seeds = seeds_of(body["seeds"] if "seeds" in body else None, "seeds")
            options = {**filter_options(body, user), **walk_options(body)}
            return {"results": self._for(user, seeds,
                                         lambda: self.store.expand(seeds, **options))}
        if method == "POST" and path == "/expand/batch":
            seed_sets = [seeds_of(seeds, "seed_sets") for seeds in field_of(body, "seed_sets", list)]
            options = {**filter_options(body, user), **walk_options(body)}
            every = list(dict.fromkeys(key for seeds in seed_sets for key in seeds))
            return {"results": self._for(user, every,
                                         lambda: self.store.expand_many(seed_sets, **options))}
        if method == "POST" and path == "/graph/pagerank":
            options = graph_options(body, user)
            personalize = body.get("personalize")
            if personalize is not None and not (
                    isinstance(personalize, list) and all(isinstance(k, str) for k in personalize)
                    or isinstance(personalize, dict) and all(
                        isinstance(v, (int, float)) and not isinstance(v, bool)
                        for v in personalize.values())):
                raise BadRequest(400, "'personalize' must be a list of keys or a map key -> weight")
            extra = {"limit": graph_limit(body, 10),
                     "damping": field_of(body, "damping", (int, float), 0.85),
                     "iterations": field_of(body, "iterations", int, 50),
                     "tolerance": field_of(body, "tolerance", (int, float), 1e-6),
                     "personalize": personalize}
            return self._for(user, list(personalize or ()),
                             lambda: self.store.pagerank(**extra, **options))
        if method == "POST" and path == "/graph/path":
            options = graph_options(body, user)
            source, target = field_of(body, "source", str), field_of(body, "target", str)
            depth = field_of(body, "max_depth", int, None)
            found = self._for(user, [source, target],
                              lambda: self.store.shortest_path(source, target, max_depth=depth,
                                                               **options))
            return {"path": found}
        if method == "POST" and path == "/graph/components":
            options = graph_options(body, user)
            sample = field_of(body, "sample", int, 5)
            if not 0 <= sample <= 1000:
                raise BadRequest(400, "'sample' must be between 0 and 1000")
            return self._run(lambda: self.store.components(
                limit=graph_limit(body, 10), sample=sample, **options))
        if method == "POST" and path == "/graph/info":
            options = graph_options(body, user)
            options.pop("engine")
            return self._run(lambda: self.store.graph_info(**options))
        if method == "POST" and path == "/index":
            name = field_of(body, "field", str)
            return self._run(lambda: self.store.build_index(name, self.index_settings))
        if method == "POST" and path == "/checkpoint":
            self._change(self.store.checkpoint)
            return {"status": "ok"}
        if method == "POST" and path == "/backup":
            target = self._backup_target(field_of(body, "name", str))
            self._change(lambda: self.store.backup(target))
            return {"backup": os.path.basename(target)}
        if method == "GET" and path == "/replica/snapshot":
            return self._snapshot()
        if method == "POST" and path == "/replica/changes":
            after, chain = field_of(body, "after", int), field_of(body, "chain", int)
            who = body.get("id", "anonymous")
            wait = body.get("wait", 0)
            if not isinstance(who, str) or not 0 < len(who) <= 64:
                raise BadRequest(400, "'id' must be a text of 1 to 64 characters")
            if isinstance(wait, bool) or not isinstance(wait, (int, float)) \
                    or not 0 <= wait <= replica.LONG_POLL_LIMIT:
                raise BadRequest(400, f"'wait' must be between 0 and {replica.LONG_POLL_LIMIT}")
            status, changes, sequence = self._pull_changes(who, after, chain, wait)
            reply = {"status": status, "sequence": sequence,
                     "changes": [base64.b64encode(item).decode("ascii") for item in changes]}
            if self.keeper is not None:
                reply["epoch"] = self.keeper.epoch
            return reply
        if method == "POST" and path == "/promote":
            force = body.get("force", False)
            if not isinstance(force, bool):
                raise BadRequest(400, "'force' must be true or false")
            self._promote(force)
            return {"promoted": True}
        raise BadRequest(404, "unknown endpoint")

    def _pull_changes(self, who, after, chain, wait):
        """Tra loi mot cau keo cua may du phong. Cau keo cho biet may du phong da toi 'after', nen
        la xac nhan (chi khi chuoi khop: status ok). Chua co gi moi va wait > 0 thi giu cau toi khi
        co thao tac ghi (hoac het 'wait' giay)."""
        deadline = time.monotonic() + wait
        while True:
            seen = self.acks.writes()
            status, changes, sequence = self._run(
                lambda: (*self.store.changes(after, chain), self.store.position()[0]))
            if status == "ok" and who != replica.LOCAL_READER:
                self.acks.record(who, after)
            left = deadline - time.monotonic()
            if changes or status != "ok" or left <= 0:
                return status, changes, sequence
            self.acks.wait_write(seen, left)
            if self.acks.closed():          # may chu dang tat: tra loi rong, khong dung vao kho nua
                return status, changes, sequence

    def _snapshot(self):
        """Chep nong kho ra thu muc tam canh thu muc du lieu de gui cho may du phong."""
        folder = tempfile.mkdtemp(prefix=os.path.basename(self.data) + ".snapshot-",
                                  dir=os.path.dirname(self.data))
        try:
            self.copy_store(folder)
            return replica.Download(folder)
        except BaseException:
            shutil.rmtree(folder)
            raise

    def _promote(self, force):
        """Nang may du phong theo yeu cau. Co trong tai thi van phai duoc trong tai cap quyen;
        'force' chi bo qua gioi han tut lai, khong bao gio bo qua giay dang con han."""
        if self.follower is None:
            raise BadRequest(409, "this server is not a standby")
        if self.keeper is None:
            with self._promoting:
                if self.follower is None:
                    raise BadRequest(409, "this server is not a standby")
                self._take_over()
            return
        refusal = self._renew(force)
        if self.follower is not None:
            raise BadRequest(409, f"not promoted: {refusal}")

    def _renew(self, force=False):
        """Mot lan xin giay; may du phong duoc cap thi nang luon. Tra ve ly do neu khong duoc."""
        with self._promoting:
            sequence, follower = self._sequence, self.follower
            if sequence is None:
                self.keeper.drop("the store failed")
                return self.keeper.reason
            if follower is not None:
                if follower.primary_epoch not in (None, self.keeper.epoch):
                    self.keeper.save(epoch=follower.primary_epoch)
                if not force and follower.state not in replica.CANDIDATE_STATES:
                    return f"the standby is {follower.state}; only 'force' promotes it now"
            if not self.keeper.ask(sequence, standby=follower is not None, force=force):
                return self.keeper.reason
            if follower is not None:
                self._take_over()

    def _take_over(self):
        """May du phong thanh may chinh: ngung keo, bo dau ban sao, nhan ghi."""
        self.follower.stop()
        self._run(self.store.position)      # kho da hong thi StoreFailed, khong nang cap
        if self.keeper is not None:
            self.keeper.save(promoted=True)     # truoc khi bo dau: sap giua chung van mo lai duoc
        os.remove(os.path.join(self.data, replica.MARKER))
        self.follower = None
        log.warning("promoted: this server now accepts writes")

    def _backup_target(self, name):
        """Ban sao chi nam trong thu muc backup_dir cua cau hinh; ten la mot cap thu muc."""
        if self.backup_dir is None:
            raise BadRequest(404, "backups are off: set 'backup_dir' in the config")
        if name in ("", ".", "..") or any(mark in name for mark in "/\\:\0"):
            raise BadRequest(400, "'name' must be a plain folder name")
        return os.path.join(self.backup_dir, name)

    def _hidden(self, user, keys):
        """Khoa khong co hoac ngoai pham vi cua nguoi goi; khong phan biet hai truong hop. Goi tren
        luong cua kho."""
        return [key for key in keys if key not in self.store or (
            user.scope is not None and not user.allows(self.store.get_attributes(key)))]

    def _for(self, user, keys, work, write=False):
        """Kiem khoa roi lam viec trong cung mot luot tren luong kho, khong ai chen giua duoc."""
        def checked():
            if write:
                self._check_lease()     # co the da xep hang qua han
            missing = self._hidden(user, keys)
            if missing:
                raise BadRequest(404, f"unknown keys: {missing[:10]}")
            return work()
        return self._change(checked) if write else self._run(checked)

    def _write(self, user, records, work):
        """records: [(khoa, thuoc tinh moi hoac None)]. Kiem quyen het roi moi ghi."""
        def checked():
            self._check_lease()
            for key, attributes in records:
                self._may_write(user, key, attributes)
            return work()
        return self._change(checked)

    def _may_write(self, user, key, attributes):
        """Nguoi bi gioi han chi ghi vao ban ghi trong pham vi, va ghi xong no van o trong do."""
        if user.scope is None:
            return
        current = self.store.get_attributes(key) if key in self.store else None
        after = (current or {}) if attributes is None else attributes
        if (current is not None and not user.allows(current)) or not user.allows(after):
            raise BadRequest(403, f"'{key}' is outside what this token may write")


class Handler(LeanRequestHandler):
    protocol_version = "HTTP/1.1"
    # Dau va than tra loi ghi hai lan; de Nagle bat thi tren Linux moi yeu cau qua ket noi giu
    # nguyen ket 44 ms cho ben kia xac nhan (so do: results/concurrency.md).
    disable_nagle_algorithm = True

    def setup(self):
        self.timeout = self.server.request_timeout
        super().setup()

    def do_GET(self):
        self._serve()

    do_PUT = do_POST = do_DELETE = do_GET

    def log_request(self, code="-", size="-"):
        # Ghi tung yeu cau thanh cong ton dang ke khi dong nguoi goi: chi ghi khi cau hinh bat.
        if self.server.access_log or int(code) >= 400:
            super().log_request(code, size)

    def log_message(self, template, *arguments):
        log.info("%s " + template, self.address_string(), *arguments)

    def _answer(self):
        user = self._authorize()
        body = self._body()
        return self.server.service.handle(self.command, urlsplit(self.path).path, body, user)

    def _serve(self):
        _TIMING.parts, began = [0.0, 0.0, 0], time.perf_counter()
        try:
            reply, status = self._answer(), 200
        except BadRequest as error:
            reply, status = {"error": str(error)}, error.status
        except (ValueError, TypeError, OverflowError) as error:
            reply, status = {"error": str(error)}, 400
        except KeyError as error:
            reply, status = {"error": f"unknown key: {error}"}, 404
        except StoreFailed as error:
            reply, status = {"error": str(error)}, 503
        except TimeoutError:
            self.close_connection = True
            reply, status = {"error": "request took too long to arrive"}, 408
        except Exception:
            log.exception("request failed: %s %s", self.command, self.path)
            reply, status = {"error": "internal error"}, 500
        if not isinstance(reply, dict):     # ban sao kho, hoac tra loi chuyen tiep
            self._send_other(reply)
            return
        data = json.dumps(reply).encode("utf-8")
        (queue, work, group), _TIMING.parts = _TIMING.parts, None
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        # Chuan Server-Timing (ms): cho luong kho, tinh, ca yeu cau trong may chu; group = co nhom.
        spent = (time.perf_counter() - began) * 1e3
        self.send_header("Server-Timing", f"queue;dur={queue * 1e3:.3f}, "
                         f"work;dur={work * 1e3:.3f}, server;dur={spent:.3f}, group;desc={group}")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_reply(data)

    def _send_other(self, download):
        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(download.length))
            self.send_header("Connection", "close")
            self.end_headers()
            download.send(self.wfile)
        except OSError:
            log.warning("sending the snapshot to %s was interrupted", self.address_string(),
                        exc_info=True)
        finally:
            download.close()

    def _body(self):
        """Doc va giai ma noi dung JSON."""
        data = self._raw_body()
        if not data:
            return {}
        try:
            body = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError) as error:
            raise BadRequest(400, f"body is not valid JSON: {error}") from error
        if not isinstance(body, dict):
            raise BadRequest(400, "body must be a JSON object")
        return body

    def _raw_body(self):
        """Doc noi dung. Khong doc duoc tron ven thi dong ket noi sau khi tra loi."""
        length = self.headers.get("Content-Length")
        if length is None:
            if self.command in ("GET", "DELETE") and "Transfer-Encoding" not in self.headers:
                return b""
            self.close_connection = True
            raise BadRequest(411, "Content-Length is required")
        if not (length.isascii() and length.isdigit() and len(length) <= MAX_LENGTH_DIGITS):
            self.close_connection = True
            raise BadRequest(400, "bad Content-Length")
        size = int(length)
        if size > self.server.max_body_bytes:
            self.close_connection = True
            raise BadRequest(413, "request body is too large")
        data = self.rfile.read(size)
        if len(data) < size:
            self.close_connection = True
            raise BadRequest(400, "request body is cut short")
        return data

    def _authorize(self):
        """Nguoi goi la ai. Khong cau hinh ma nao (chi nghe trong may) thi ai cung la quan tri."""
        users = self.server.service.users
        if not users:
            return User(ADMIN)
        user = find_user(users, self.headers.get("Authorization", ""))
        if user is None:
            self.close_connection = True      # than chua doc: khong dung lai ket noi nay
            raise BadRequest(401, "missing or wrong token")
        return user


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # Mac dinh cua socketserver chi cho 5 ket noi xep hang: nhieu nguoi goi cung luc thi bi cat.
    request_queue_size = socket.SOMAXCONN

    def __init__(self, settings, token):
        if ":" in settings["host"]:
            self.address_family = socket.AF_INET6
        self.max_body_bytes = settings["max_body_bytes"]
        self.request_timeout = settings["request_timeout"]
        self.access_log = settings["access_log"]
        self.service, self.pool = None, None
        if settings["readers"] and not settings["replica_buffer_bytes"]:
            raise ValueError("readers need replica_buffer_bytes > 0")
        super().__init__((settings["host"], settings["port"]), Handler)
        try:
            self.service = Service(settings, token)
            if settings["readers"]:
                from .readers import ReaderPool      # readers.py dung lai Handler cua tep nay
                self.pool = ReaderPool(self, settings, token)
                self.service.readers = self.pool
        except BaseException:
            self.server_close()
            raise

    def process_request(self, request, client_address):
        if self.pool is None or not self.pool.hand_over(request):
            super().process_request(request, client_address)

    def server_close(self):
        super().server_close()
        if self.pool is not None:
            pool, self.pool = self.pool, None
            pool.close()
        if self.service is not None:
            service, self.service = self.service, None
            service.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="synGraph HTTP server")
    parser.add_argument("config", help="JSON config file")
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not prefer_performance() and sys.platform == "win32":
        log.warning("Windows did not accept the request to keep full speed; scans may be slow")
    server = Server(read_settings(arguments.config), os.environ.get("FUZZYGRAPH_TOKEN"))

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    log.info("listening on %s port %s", *server.server_address[:2])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("stopping")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
