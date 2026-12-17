"""Bo khach goi may chu synGraph qua HTTP, chia viec doc cho nhieu may.

Mot tien trinh Python chi tra loi khoang 3.000 phep doi thi (GIL). Cach de doc dong nguoi hon la chay
them may du phong (moi may mot tien trinh, xem server/replica.py) va chia viec doc cho chung. Cac he khac
(driver cua Neo4j, Milvus) cung chia o phia khach nen khong can mot may chia tai rieng, vua de thanh diem
nghen vua phai tu chiu GIL.

- Doc (tim, di lien ket, duong ngan nhat, doc ban ghi) chia vong tron giua moi may con song.
- Ghi chi gui toi may chinh. May chinh la may khong co muc "replication" trong /health; neu may du phong
  tra 409 (may chinh doi cho) thi hoi lai /health cua cac may roi gui lai MOT lan.
- Mot may khong tra loi duoc thi bi bo qua trong `pause` giay roi thu lai; doc thu tiep may khac.
- Ghi khong tu gui lai khi mang dut giua chung (khong biet da ghi chua), tra loi loi cho nguoi goi.
- May du phong co the cham sau may chinh mot chut (~0,2 s): doc ngay sau khi ghi co the chua thay. Can doc
  thay ngay thi goi `read_after_write=True` (doc cung may chinh) hoac `primary_read(...)`.
"""
import http.client
import itertools
import json
import threading
import time
from urllib.parse import urlsplit

READ_POSTS = frozenset((
    "/search", "/search/batch", "/search/hybrid", "/search/parts", "/search/graph",
    "/expand", "/expand/batch",
    "/graph/pagerank", "/graph/path", "/graph/components", "/graph/communities", "/graph/info",
    "/records/list"))
WRITE_POSTS = frozenset(("/records/batch", "/links", "/links/feedback", "/texts", "/parts"))


class ServerError(Exception):
    def __init__(self, status, body):
        super().__init__(f"{status}: {body}")
        self.status, self.body = status, body


class Down(Exception):
    """Khong noi duoc toi may (khac voi may tra loi loi)."""


def is_read(method, path):
    if method == "GET":
        return True
    return method == "POST" and path in READ_POSTS


class Cluster:
    def __init__(self, urls, token=None, timeout=30.0, pause=2.0, read_after_write=False):
        if isinstance(urls, str):
            urls = [urls]
        if not urls:
            raise ValueError("at least one server url is needed")
        self.members = []
        for url in urls:
            parts = urlsplit(url)
            if parts.scheme != "http" or not parts.hostname:
                raise ValueError(f"not an http url: {url!r}")
            self.members.append((parts.hostname, parts.port or 80))
        self.token, self.timeout, self.pause = token, timeout, pause
        self.read_after_write = read_after_write
        self._local = threading.local()
        self._lock = threading.Lock()
        self._turn = itertools.count()
        self._down = {}                  # may -> thoi diem duoc thu lai
        self._primary = None

    # -- mot yeu cau -------------------------------------------------------------------------
    def _connection(self, member):
        connections = self._local.__dict__.setdefault("connections", {})
        connection = connections.get(member)
        if connection is None:
            connection = connections[member] = http.client.HTTPConnection(*member, timeout=self.timeout)
        return connection

    def _drop(self, member):
        connection = self._local.__dict__.setdefault("connections", {}).pop(member, None)
        if connection is not None:
            connection.close()

    def _send(self, member, method, path, body):
        data = None if body is None else json.dumps(body)
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        for attempt in (0, 1):
            connection = self._connection(member)
            try:
                connection.request(method, path, data, headers)
                response = connection.getresponse()
                raw = response.read()
            except (OSError, http.client.HTTPException) as error:
                self._drop(member)
                # Noi nhanh da bi may kia dong (keep-alive het han): chi doc moi thu lai mot lan.
                if attempt == 0 and isinstance(error, (http.client.RemoteDisconnected,
                                                        ConnectionResetError, BrokenPipeError)) \
                        and is_read(method, path):
                    continue
                raise Down(str(error)) from error
            return response.status, json.loads(raw) if raw else {}
        raise Down("unreachable")

    def request(self, method, path, body=None):
        if is_read(method, path) and not self.read_after_write:
            return self._read(method, path, body)
        if is_read(method, path):
            return self._to_primary(method, path, body)
        return self._write(method, path, body)

    def primary_read(self, method, path, body=None):
        """Doc tu may chinh (thay moi ghi ngay)."""
        return self._to_primary(method, path, body)

    # -- doc: chia vong tron -----------------------------------------------------------------
    def _alive(self):
        now = time.monotonic()
        with self._lock:
            live = [m for m in self.members if self._down.get(m, 0) <= now]
        return live or list(self.members)

    def _read(self, method, path, body):
        live = self._alive()
        start = next(self._turn)
        error = None
        for i in range(len(live)):
            member = live[(start + i) % len(live)]
            try:
                return self._answer(*self._send(member, method, path, body))
            except Down as e:
                error = e
                with self._lock:
                    self._down[member] = time.monotonic() + self.pause
        raise Down(f"no server answered: {error}")

    @staticmethod
    def _answer(status, reply):
        if status >= 400:
            raise ServerError(status, reply)
        return reply

    # -- ghi: chi may chinh ------------------------------------------------------------------
    def _find_primary(self):
        for member in self.members:
            try:
                status, health = self._send(member, "GET", "/health", None)
            except Down:
                continue
            if status == 200 and "replication" not in health:
                with self._lock:
                    self._primary = member
                return member
        raise Down("no primary found")

    def _to_primary(self, method, path, body):
        member = self._primary or self._find_primary()
        status, reply = self._send(member, method, path, body)
        if status == 409:               # may nay khong con la may chinh (da doi)
            member = self._find_primary()
            status, reply = self._send(member, method, path, body)
        return self._answer(status, reply)

    def _write(self, method, path, body):
        try:
            return self._to_primary(method, path, body)
        except Down:
            with self._lock:
                self._primary = None
            raise

    # -- tien cho nguoi goi -------------------------------------------------------------------
    def get(self, path):
        return self.request("GET", path)

    def post(self, path, body=None):
        return self.request("POST", path, body or {})

    def put(self, path, body=None):
        return self.request("PUT", path, body or {})

    def delete(self, path, body=None):
        return self.request("DELETE", path, body)

    def close(self):
        connections = self._local.__dict__.get("connections", {})
        for connection in connections.values():
            connection.close()
        connections.clear()
