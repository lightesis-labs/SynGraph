"""Tu chuyen may du phong: phia may kho (may chinh va may du phong). Trong tai o arbiter.py.

Hai may khong tu quyet duoc (mat duong noi giua chung thi ca hai tuong may kia chet), nen may thu ba
cap mot "giay thue" co han: chi may dang giu giay moi nhan ghi.

- May giu giay tinh han tu luc GUI loi xin, trong tai tinh tu luc NHAN roi cong them khoang du: han
  cua may giu luon het truoc khi trong tai cap giay cho may khac, neu dong ho hai may chay lech nhau
  it hon khoang du.
- Moi lan giay sang may khac thi "doi" (epoch) tang mot. May mang doi cu khong bao gio duoc cap lai,
  nen may chinh cu song lai khong nhan ghi.
"""
import http.client
import json
import logging
import os
import threading
import time
import uuid

from syngraph.files import replace_file

from .replica import open_url

log = logging.getLogger("syngraph.server")

STATE_FILE = "failover.json"      # trong thu muc du lieu: ten may, doi cua du lieu, da duoc nang chua
DEFAULTS = {"renew_seconds": 1.0, "timeout_seconds": 2.0}
# Xin lai it nhat ba lan trong mot han, de lo mot hai lan khong mat giay.
RENEWALS_PER_LEASE = 3


def positive(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
        raise ValueError(f"{name} must be a number > 0")
    return value


def settings(given):
    """Muc 'failover' cua cau hinh may kho: {"arbiter", "token_env", "renew_seconds"?,
    "timeout_seconds"?}."""
    if not isinstance(given, dict) or set(given) - {"arbiter", "token_env", *DEFAULTS} \
            or not isinstance(given.get("arbiter"), str) \
            or not given["arbiter"].startswith(("http://", "https://")) \
            or not isinstance(given.get("token_env"), str):
        raise ValueError("failover needs 'arbiter' (http or https), 'token_env' and optionally "
                         "'renew_seconds', 'timeout_seconds'")
    values = {**DEFAULTS, **given}
    for name in DEFAULTS:
        positive(name, values[name])
    return {**values, "arbiter": values["arbiter"].rstrip("/")}


class Keeper:
    """Giu (hoac cho lay) giay thue. tick() la mot lan xin, do may kho dua vao; no goi ask()."""

    def __init__(self, options, token, data):
        self.url, self.token = options["arbiter"], token
        self.renew_seconds, self.timeout_seconds = (options["renew_seconds"],
                                                    options["timeout_seconds"])
        self.path = os.path.join(data, STATE_FILE)
        self.run = uuid.uuid4().hex     # moi lan chay mot khac: hai tien trinh khong dung chung giay
        self.node, self.epoch, self.promoted = load_state(self.path)
        self.reason = "no lease yet"
        self._lease_seconds = None
        self._until = (0.0, 0.0)        # (dong ho don dieu, dong ho tuong)
        self._stop, self._thread = threading.Event(), None

    def valid(self):
        """Con giu giay khong. Xet ca hai dong ho: may vua ngu day (Linux: dong ho don dieu dung
        khi ngu) hay gio he thong bi van thi mot trong hai van bao het han."""
        return time.monotonic() < self._until[0] and time.time() < self._until[1]

    def drop(self, reason):
        self._until, self.reason = (0.0, 0.0), reason

    def save(self, epoch=None, promoted=None):
        epoch = self.epoch if epoch is None else epoch
        promoted = self.promoted if promoted is None else promoted
        data = json.dumps({"node": self.node, "epoch": epoch, "promoted": promoted})
        replace_file(self.path, lambda f: f.write(data.encode("utf-8")))
        self.epoch, self.promoted = epoch, promoted

    def ask(self, sequence, standby, force=False):
        """Xin hoac gia han giay. True: dang giu. Khong goi duoc trong tai thi giu han cu."""
        started, started_wall = time.monotonic(), time.time()
        timeout = self.timeout_seconds
        if self._lease_seconds:
            timeout = min(timeout, self._lease_seconds / RENEWALS_PER_LEASE)
        request = {"node": self.node, "run": self.run, "epoch": self.epoch, "sequence": sequence,
                   "standby": standby, "force": force}
        try:
            with open_url(f"{self.url}/lease", self.token, request, timeout) as reply:
                got = json.load(reply)
            granted, epoch = got["granted"], int(got["epoch"])
            seconds = positive("lease_seconds", got["lease_seconds"])
            reason = None if granted else str(got["reason"])
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as error:
            if not self.valid():
                self._say(f"cannot reach the arbiter: {error}")
            return False
        self._lease_seconds = seconds
        if not granted:
            self._say(reason)
            self._until = (0.0, 0.0)
            return False
        if epoch != self.epoch:
            self.save(epoch=epoch)      # ghi doi xuong dia truoc khi nhan ghi
        if self.reason is not None:
            log.info("holding the write lease (epoch %d)", epoch)
        self._until, self.reason = (started + seconds, started_wall + seconds), None
        return True

    def status(self):
        writable = self.valid()
        return {"writable": writable, "epoch": self.epoch,
                "reason": None if writable else self.reason or "the lease expired"}

    def start(self, tick):
        self._thread = threading.Thread(target=self._run, args=(tick,), name="lease", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _say(self, reason):
        if reason != self.reason:
            log.warning("no write lease: %s", reason)
        self.reason = reason

    def _run(self, tick):
        while not self._stop.is_set():
            try:
                tick()
            except Exception as error:      # luong nay chet la may mat giay mai mai
                log.exception("renewing the lease failed")
                self.drop(f"renewing failed: {error}")
            interval = self.renew_seconds
            if self._lease_seconds:
                interval = min(interval, self._lease_seconds / RENEWALS_PER_LEASE)
            self._stop.wait(interval)


def load_state(path):
    """(ten may, doi, da duoc nang) luu trong thu muc du lieu; chua co thi tao ten moi (chua ghi)."""
    try:
        with open(path, encoding="utf-8") as f:
            found = json.load(f)
    except FileNotFoundError:
        return uuid.uuid4().hex, 0, False
    except ValueError as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if not isinstance(found, dict) or not isinstance(found.get("node"), str) \
            or not isinstance(found.get("epoch"), int) \
            or not isinstance(found.get("promoted"), bool):
        raise ValueError(f"{path} is damaged")
    return found["node"], found["epoch"], found["promoted"]


def was_promoted(data):
    """Thu muc du lieu nay tung la ban sao roi duoc trong tai nang len (nen nay la may chinh)."""
    return load_state(os.path.join(data, STATE_FILE))[2]
