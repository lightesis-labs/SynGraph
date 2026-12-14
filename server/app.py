"""May chu HTTP cho mot DurableStore. Chay: python -m server.app cau_hinh.json

Ma bi mat lay tu bien moi truong: FUZZYGRAPH_TOKEN la ma quan tri, cac ma khac khai o 'users'
(xem access.py). Nghe ngoai may (khong phai 127.0.0.1) thi bat buoc co ma. Khong co TLS: dung sau
mot proxy neu di qua mang khong tin cay. Cau hinh 'primary' bien may nay thanh may du phong chi
doc (xem replica.py).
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
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from syngraph import (ChainConfig, CompressedCompute, CpuCompute, DurableStore, GpuCompute,
                        Ivf, MlxCompute, StoreFailed)
from syngraph.system import prefer_performance

from . import replica
from .access import ADMIN, READ, WRITE, User, find_user, load_users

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
            "replica_buffer_bytes": 64 << 20}
ATTRIBUTES_SUFFIX = "/attributes"
LINKS_SUFFIX = "/links"
MAX_PAGE = 10000            # so khoa toi da mot trang /records/list
ADMIN_PATHS = ("/index", "/checkpoint", "/backup", "/promote", "/replica/snapshot",
               "/replica/changes")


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
    if not isinstance(settings["warm"], bool):
        raise ValueError("warm must be true or false")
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
    buffer = settings["replica_buffer_bytes"]
    if isinstance(buffer, bool) or not isinstance(buffer, int) or buffer < 0:
        raise ValueError("replica_buffer_bytes must be a number of bytes, 0 or more")
    return settings


def primary_settings(given):
    """May chinh cua mot may du phong: {"url", "token_env", "poll_seconds"}."""
    if not isinstance(given, dict) or set(given) - {"url", "token_env", "poll_seconds"} \
            or not isinstance(given.get("url"), str) \
            or not given["url"].startswith(("http://", "https://")) \
            or not isinstance(given.get("token_env"), str):
        raise ValueError("primary needs 'url' (http or https), 'token_env' and optionally "
                         "'poll_seconds'")
    poll = given.get("poll_seconds", 1.0)
    if isinstance(poll, bool) or not isinstance(poll, (int, float)) or not poll > 0:
        raise ValueError("poll_seconds must be > 0")
    return {"url": given["url"].rstrip("/"), "token_env": given["token_env"], "poll_seconds": poll}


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
            "probes": field_of(body, "probes", int, None), **filter_options(body, user)}


def role_needed(method, path):
    if path in ADMIN_PATHS:
        return ADMIN
    if method in ("PUT", "DELETE") or (method == "POST" and path in ("/records/batch", "/links")):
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


def link_of(item):
    """Mot lien ket trong than yeu cau -> (nguon, dich, kieu, trong so)."""
    if not isinstance(item, dict) or set(item) - {"source", "target", "type", "weight"}:
        raise BadRequest(400, "a link has 'source', 'target', 'type' and optionally 'weight'")
    return (field_of(item, "source", str), field_of(item, "target", str),
            field_of(item, "type", str), field_of(item, "weight", (int, float), 1.0))


def record_json(key, record):
    return {"key": key, "attributes": record["attributes"],
            "vectors": {name: vector.tolist() for name, vector in record["vectors"].items()}}


def seeds_of(seeds, name):
    if not isinstance(seeds, dict) or not all(
            isinstance(s, (int, float)) and not isinstance(s, bool) for s in seeds.values()):
        raise BadRequest(400, f"'{name}' must map keys to numbers")
    return seeds


class Service:
    """Moi viec voi kho chay tren mot luong rieng: card do hoa gan voi luong, va kho von da xu
    ly lan luot tung thao tac."""

    def __init__(self, settings, token):
        self.users = load_users(settings["users"], token, os.environ)
        if not self.users and not is_loopback(settings["host"]):
            raise ValueError("set FUZZYGRAPH_TOKEN (or 'users') before listening on a non-local "
                             "address")
        self.data = os.path.abspath(settings["data"])
        self.backup_dir = settings["backup_dir"]
        self.index_fields, self.index_settings = settings["search_index"] or ([], Ivf())
        self.follower, self._promoting = None, threading.Lock()
        primary = settings["primary"]
        if primary:
            primary_token = os.environ.get(primary["token_env"])
            if not primary_token:
                raise ValueError(f"environment variable {primary['token_env']} (token of the "
                                 "primary) is not set")
        self._worker = ThreadPoolExecutor(max_workers=1)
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
                         self._run(lambda: self.store.build_index(name, self.index_settings)))
            if primary:
                self.follower = replica.Follower(
                    primary["url"], primary_token, primary["poll_seconds"],
                    lambda: self._run(self.store.position),
                    lambda changes: self._run(lambda: self.store.apply_changes(changes)))
                self.follower.start()
        except BaseException:
            self._worker.shutdown()
            raise

    def _run(self, work):
        return self._worker.submit(work).result()

    def close(self):
        try:
            if self.follower is not None:
                self.follower.stop()
            self._run(self.store.close)
        finally:
            self._worker.shutdown()

    def handle(self, method, path, body, user):
        """Tra ve noi dung tra loi (dict), hoac replica.Download."""
        need = role_needed(method, path)
        if user.role < need:
            raise BadRequest(403, "this token may not do that")
        if need == WRITE and self.follower is not None:
            raise BadRequest(409, "this server is a standby: write to the primary, or promote it")
        if method == "GET" and path == "/health":
            if user.scope is not None:      # so ban ghi la thong tin ngoai pham vi
                return {"status": "ok"}
            reply = {"status": "ok", "records": self._run(lambda: len(self.store))}
            follower = self.follower
            if follower is not None:
                reply["replication"] = follower.status()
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
                                                self.store.set_attributes(key, attributes)))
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
                self._write(user, [(key, attributes)],
                            lambda: self.store.upsert(key, vectors, attributes))
                return {"stored": key}
            if method == "DELETE":
                self._for(user, [key], lambda: self.store.delete(key))
                return {"deleted": key}
        if method == "POST" and path == "/search":
            vector, rest = field_of(body, "vector", list), search_options(body, user)
            return {"results": self._run(lambda: self.store.search(vector, **rest))}
        if method == "POST" and path == "/search/batch":
            vectors, rest = field_of(body, "vectors", list), search_options(body, user)
            if not all(isinstance(vector, list) for vector in vectors):
                raise BadRequest(400, "'vectors' must be a list of vectors")
            fast = body.get("fast", False)
            if not isinstance(fast, bool):
                raise BadRequest(400, "'fast' must be true or false")
            return {"results": self._run(
                lambda: self.store.search_many(vectors, fast=fast, **rest))}
        if method == "POST" and path == "/links":
            links = [link_of(item) for item in field_of(body, "links", list)]
            self._for(user, list(dict.fromkeys(key for link in links for key in link[:2])),
                      lambda: self.store.link_many(links))
            return {"stored": len(links)}
        if method == "DELETE" and path == "/links":
            source, target, kind, _ = link_of(body)
            self._for(user, [source, target], lambda: self.store.unlink(source, target, kind))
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
        if method == "POST" and path == "/index":
            name = field_of(body, "field", str)
            return self._run(lambda: self.store.build_index(name, self.index_settings))
        if method == "POST" and path == "/checkpoint":
            self._run(self.store.checkpoint)
            return {"status": "ok"}
        if method == "POST" and path == "/backup":
            target = self._backup_target(field_of(body, "name", str))
            self._run(lambda: self.store.backup(target))
            return {"backup": os.path.basename(target)}
        if method == "GET" and path == "/replica/snapshot":
            return self._snapshot()
        if method == "POST" and path == "/replica/changes":
            after, chain = field_of(body, "after", int), field_of(body, "chain", int)
            status, changes, sequence = self._run(
                lambda: (*self.store.changes(after, chain), self.store.position()[0]))
            return {"status": status, "sequence": sequence,
                    "changes": [base64.b64encode(item).decode("ascii") for item in changes]}
        if method == "POST" and path == "/promote":
            self._promote()
            return {"promoted": True}
        raise BadRequest(404, "unknown endpoint")

    def _snapshot(self):
        """Chep nong kho ra thu muc tam canh thu muc du lieu de gui cho may du phong."""
        folder = tempfile.mkdtemp(prefix=os.path.basename(self.data) + ".snapshot-",
                                  dir=os.path.dirname(self.data))
        try:
            self._run(lambda: self.store.backup(folder))
            return replica.Download(folder)
        except BaseException:
            shutil.rmtree(folder)
            raise

    def _promote(self):
        """May du phong thanh may chinh: ngung keo, bo dau ban sao, nhan ghi."""
        with self._promoting:
            if self.follower is None:
                raise BadRequest(409, "this server is not a standby")
            self.follower.stop()
            self._run(self.store.position)      # kho da hong thi StoreFailed, khong nang cap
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

    def _for(self, user, keys, work):
        """Kiem khoa roi lam viec trong cung mot luot tren luong kho, khong ai chen giua duoc."""
        def checked():
            missing = self._hidden(user, keys)
            if missing:
                raise BadRequest(404, f"unknown keys: {missing[:10]}")
            return work()
        return self._run(checked)

    def _write(self, user, records, work):
        """records: [(khoa, thuoc tinh moi hoac None)]. Kiem quyen het roi moi ghi."""
        def checked():
            for key, attributes in records:
                self._may_write(user, key, attributes)
            return work()
        return self._run(checked)

    def _may_write(self, user, key, attributes):
        """Nguoi bi gioi han chi ghi vao ban ghi trong pham vi, va ghi xong no van o trong do."""
        if user.scope is None:
            return
        current = self.store.get_attributes(key) if key in self.store else None
        after = (current or {}) if attributes is None else attributes
        if (current is not None and not user.allows(current)) or not user.allows(after):
            raise BadRequest(403, f"'{key}' is outside what this token may write")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        self.timeout = self.server.request_timeout
        super().setup()

    def do_GET(self):
        self._serve()

    do_PUT = do_POST = do_DELETE = do_GET

    def log_message(self, template, *arguments):
        log.info("%s " + template, self.address_string(), *arguments)

    def _serve(self):
        try:
            user = self._authorize()
            body = self._body()
            reply, status = self.server.service.handle(self.command, urlsplit(self.path).path,
                                                       body, user), 200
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
        if isinstance(reply, replica.Download):
            self._send_download(reply)
            return
        data = json.dumps(reply).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _send_download(self, download):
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
        """Doc va giai ma noi dung. Khong doc duoc tron ven thi dong ket noi sau khi tra loi."""
        length = self.headers.get("Content-Length")
        if length is None:
            if self.command in ("GET", "DELETE") and "Transfer-Encoding" not in self.headers:
                return {}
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
        if not data:
            return {}
        try:
            body = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError) as error:
            raise BadRequest(400, f"body is not valid JSON: {error}") from error
        if not isinstance(body, dict):
            raise BadRequest(400, "body must be a JSON object")
        return body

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

    def __init__(self, settings, token):
        if ":" in settings["host"]:
            self.address_family = socket.AF_INET6
        self.max_body_bytes = settings["max_body_bytes"]
        self.request_timeout = settings["request_timeout"]
        self.service = None
        super().__init__((settings["host"], settings["port"]), Handler)
        try:
            self.service = Service(settings, token)
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        super().server_close()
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
