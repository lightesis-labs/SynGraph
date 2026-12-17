"""Trong tai cho viec tu chuyen may: cap "giay thue" quyen ghi (xem failover.py).

Chay tren may THU BA: python -m server.arbiter trong_tai.json. Ma bi mat lay tu bien moi truong ten
trong 'token_env'; nghe ngoai may thi bat buoc co ma. Trang thai ghi xuong dia truoc khi tra loi:
dung xoa tep nay, no la cho duy nhat nho may chinh cu da het quyen.

Quy tac cap:
- Giay dang con han: chi chinh tien trinh dang giu duoc gia han.
- Het han: may vua giu duoc lay lai; may khac chi duoc khi du lieu cua no cung doi voi may vua giu
  va khong tut qua 'max_lag_operations' thao tac (roi doi tang mot).
- Chua tung cap cho ai: may du phong khong duoc lay truoc.
- Vua khoi dong lai: coi nhu giay vua duoc gia han, cho het mot han moi cap cho tien trinh khac.
"""
import argparse
import json
import logging
import os
import signal
import socket
import threading
import time
from http.server import ThreadingHTTPServer

from syngraph.files import lock_file, replace_file

from .access import load_users
from .app import BadRequest, Handler, field_of, is_loopback
from .failover import positive

log = logging.getLogger("syngraph.arbiter")

DEFAULTS = {"host": "127.0.0.1", "port": 8766, "ttl_seconds": 10.0, "grace_seconds": 2.0,
            "max_lag_operations": 1000, "request_timeout": 30}
REQUIRED = ("state", "token_env")
MAX_BODY_BYTES = 4096
EMPTY = {"epoch": 0, "node": None, "run": None, "sequence": 0, "lease_seconds": 0}


def read_settings(path):
    with open(path, encoding="utf-8") as f:
        given = json.load(f)
    missing = [name for name in REQUIRED if name not in given]
    unknown = sorted(set(given) - set(REQUIRED) - set(DEFAULTS))
    if missing or unknown:
        raise ValueError(f"config {path}: missing {missing}, unknown {unknown}")
    values = {**DEFAULTS, **given}
    positive("ttl_seconds", values["ttl_seconds"])
    positive("grace_seconds", values["grace_seconds"])
    lag = values["max_lag_operations"]
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 0:
        raise ValueError("max_lag_operations must be a whole number, 0 or more")
    for name in REQUIRED:
        if not isinstance(values[name], str) or not values[name]:
            raise ValueError(f"{name} must be a non-empty string")
    values["state"] = os.path.join(os.path.dirname(os.path.abspath(path)), values["state"])
    return values


class Arbiter:
    """Phan quyet dinh. handle()/users theo dung giao dien app.Handler can."""

    def __init__(self, settings, token):
        self.users = load_users([], token, os.environ)
        if not self.users and not is_loopback(settings["host"]):
            raise ValueError(f"set {settings['token_env']} before listening on a non-local address")
        self.ttl, self.grace = settings["ttl_seconds"], settings["grace_seconds"]
        self.max_lag = settings["max_lag_operations"]
        self.path = settings["state"]
        self._mutex = threading.Lock()
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._lock = lock_file(self.path + ".lock")     # hai trong tai chung tep la hai quyet dinh
        try:
            self.state = self._load()
        except BaseException:
            self._lock.close()
            raise
        # Khong biet lan gia han cuoi cach day bao lau, nen cho nhu vua gia han (tinh ca han cu
        # neu cau hinh vua duoc rut ngan).
        self._expires = time.monotonic() + max(self.ttl, self.state["lease_seconds"]) + self.grace

    def close(self):
        self._lock.close()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                found = json.load(f)
        except FileNotFoundError:
            return dict(EMPTY)
        except ValueError as error:
            raise ValueError(f"cannot read {self.path}: {error}") from error
        if not isinstance(found, dict) or set(found) != set(EMPTY):
            raise ValueError(f"{self.path} is damaged")
        return found

    def _save(self, state):
        if state != self.state:
            data = json.dumps(state).encode("utf-8")
            replace_file(self.path, lambda f: f.write(data))
            self.state = state

    def handle(self, method, path, body, user):
        if method == "POST" and path == "/lease":
            return self.lease(
                field_of(body, "node", str), field_of(body, "run", str),
                field_of(body, "epoch", int), field_of(body, "sequence", int),
                _flag(body, "standby"), _flag(body, "force"))
        if method == "GET" and path == "/status":
            with self._mutex:
                return {**self.state, "seconds_left": max(0.0, self._expires - time.monotonic())}
        raise BadRequest(404, "unknown endpoint")

    def lease(self, node, run, epoch, sequence, standby, force):
        with self._mutex:
            state = dict(self.state)
            if epoch > state["epoch"]:     # trong tai mat trang thai: ban ghi cu thuoc lich su cu
                state.update(epoch=epoch, node=None, run=None)
                self._save(dict(state))
            now = time.monotonic()
            refusal = self._refusal(state, node, run, epoch, sequence, standby, force, now)
            if refusal:
                return {"granted": False, "reason": refusal, "epoch": state["epoch"],
                        "lease_seconds": self.ttl}
            if node != state["node"]:
                state["epoch"] += 1
                log.warning("write lease goes to node %s (epoch %d, operation %d)", node,
                            state["epoch"], sequence)
            state.update(node=node, run=run, sequence=sequence, lease_seconds=self.ttl)
            self._save(state)
            self._expires = now + self.ttl + self.grace
            return {"granted": True, "epoch": state["epoch"], "lease_seconds": self.ttl}

    def _refusal(self, state, node, run, epoch, sequence, standby, force, now):
        """Ly do khong cap (None: cap)."""
        if node != state["node"] and epoch != state["epoch"]:
            return (f"this data is from epoch {epoch}, the latest is {state['epoch']}: another node "
                    "has taken over since")
        if now < self._expires:
            if run == state["run"] and node == state["node"]:
                return None
            return "another process holds the lease, or the arbiter has just started"
        if state["node"] is None and standby and not force:
            return "no primary is on record; a standby does not go first"
        behind = state["sequence"] - sequence if state["node"] is not None else 0
        if behind > self.max_lag and not force:
            return f"this data is {behind} operations behind (limit {self.max_lag})"
        return None


def _flag(body, name):
    value = body.get(name)
    if not isinstance(value, bool):
        raise BadRequest(400, f"'{name}' must be true or false")
    return value


class QuietHandler(Handler):
    """Moi may xin giay vai giay mot lan: khong ghi tung yeu cau o muc INFO."""

    def log_message(self, template, *arguments):
        log.debug("%s " + template, self.address_string(), *arguments)


class ArbiterServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = socket.SOMAXCONN

    def __init__(self, settings, token):
        if ":" in settings["host"]:
            self.address_family = socket.AF_INET6
        self.max_body_bytes = MAX_BODY_BYTES
        self.request_timeout = settings["request_timeout"]
        self.access_log = True      # QuietHandler da ha xuong muc DEBUG
        self.service = None
        super().__init__((settings["host"], settings["port"]), QuietHandler)
        try:
            self.service = Arbiter(settings, token)
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        super().server_close()
        if self.service is not None:
            self.service.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="synGraph failover arbiter")
    parser.add_argument("config", help="JSON config file")
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = read_settings(arguments.config)
    server = ArbiterServer(settings, os.environ.get(settings["token_env"]))

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    log.info("arbiter listening on %s port %s", *server.server_address[:2])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("stopping")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
