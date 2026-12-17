"""May du phong: chep ca kho tu may chinh mot lan, roi keo tiep cac thao tac moi.

Sao chep KHONG dong bo: may chinh tra loi nguoi ghi truoc khi may du phong nhan, nen may chinh mat
dot ngot thi may du phong co the thieu vai giay cuoi. May du phong khong bao gio tu xoa du lieu cua
no: lech lich su hoac tut lai qua xa thi dung keo va bao trong /health.
"""
import base64
import http.client
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import urllib.request
import uuid

from syngraph import CorruptStore
from syngraph.files import replace_over, sync_directory, sync_file

log = logging.getLogger("syngraph.server")

MARKER = "replica.json"        # co trong thu muc du lieu: day la ban sao, chua duoc nang len
COPY_CHUNK = 1 << 20
FETCH_TIMEOUT = 30
LONG_POLL_LIMIT = 10        # giay toi da may chinh giu mot cau keo khi chua co thao tac moi
MAX_STANDBYS = 64           # so may du phong toi da may chinh nho xac nhan
LOCAL_READER = "local-reader"   # ten cua tien trinh doc cung may: khong tinh la may da xac nhan
SNAPSHOT_TIMEOUT = 600         # may chinh chep xong ban sao moi gui byte dau
CANDIDATE_STATES = ("following", "unreachable")     # duoc tu xin quyen ghi (xem failover.py)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


# Khong qua proxy va khong theo chuyen huong: ma truy cap chi duoc toi dung may chinh.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def open_url(url, token, body=None, timeout=FETCH_TIMEOUT):
    request = urllib.request.Request(
        url, data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    return OPENER.open(request, timeout=timeout)


class Download:
    """Tra loi cua GET /replica/snapshot: mot dong JSON liet ke [ten tep, so byte], roi noi dung cac
    tep noi tiep. folder la thu muc tam chua ban sao, bi xoa khi close()."""

    def __init__(self, folder):
        self.folder = folder
        names = sorted(os.path.relpath(os.path.join(directory, name), folder).replace(os.sep, "/")
                       for directory, _, found in os.walk(folder) for name in found)
        self.files = [(name, os.path.getsize(os.path.join(folder, name))) for name in names]
        self.header = json.dumps({"files": self.files}).encode("utf-8") + b"\n"
        self.length = len(self.header) + sum(size for _, size in self.files)

    def send(self, out):
        out.write(self.header)
        for name, _ in self.files:
            with open(os.path.join(self.folder, name), "rb") as source:
                shutil.copyfileobj(source, out, COPY_CHUNK)

    def close(self):
        try:
            shutil.rmtree(self.folder)
        except OSError:
            log.exception("could not remove the temporary snapshot %s", self.folder)


def _store_file(name):
    """Ten tep may chinh gui -> cac phan duong dan; chi nhan dung nhung tep cua mot kho."""
    parts = name.split("/")
    if parts in (["meta.json"], ["snapshot.npz"]):
        return parts
    if len(parts) == 2 and parts[0] == "vectors" and parts[1] not in ("", ".", "..") \
            and not any(mark in parts[1] for mark in "\\:\0"):
        return parts
    raise ValueError(f"the primary sent an unexpected file name: {name!r}")


def fetch_snapshot(url, token, folder):
    with open_url(f"{url}/replica/snapshot", token, timeout=SNAPSHOT_TIMEOUT) as reply:
        for name, size in json.loads(reply.readline())["files"]:
            path = os.path.join(folder, *_store_file(name))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as out:
                left = size
                while left:
                    chunk = reply.read(min(left, COPY_CHUNK))
                    if not chunk:
                        raise OSError("the snapshot download was cut short")
                    out.write(chunk)
                    left -= len(chunk)
                out.flush()
                sync_file(out.fileno())
            sync_directory(os.path.dirname(path))


def prepare(data, url, token, verify):
    """Dam bao 'data' la mot ban sao: da co thi giu, trong thi chep tu may chinh. Chep vao thu muc
    tam va verify(thu muc) truoc khi doi ten, nen chep do dang khong bao gio duoc dung."""
    if os.path.exists(os.path.join(data, MARKER)):
        return
    if os.path.isdir(data) and set(os.listdir(data)) - {"lock"}:
        raise ValueError(f"{data} holds a store that is not a standby copy (it may have been "
                         "promoted). Remove 'primary' from the config, or empty the folder to copy "
                         "from the primary again")
    data = os.path.abspath(data)
    os.makedirs(os.path.dirname(data), exist_ok=True)
    partial = tempfile.mkdtemp(prefix=os.path.basename(data) + ".partial-",
                               dir=os.path.dirname(data))
    try:
        log.info("copying the store from %s", url)
        fetch_snapshot(url, token, partial)
        failure = None
        try:
            verify(partial)
        except (CorruptStore, ValueError) as error:
            # Khong giu lai error: vet goi cua no con giu cac tep dang mo, Windows khong cho xoa.
            failure = type(error), str(error)
        if failure:
            raise failure[0](failure[1])
        with open(os.path.join(partial, MARKER), "w", encoding="utf-8") as out:
            json.dump({"primary": url}, out)
            out.flush()
            sync_file(out.fileno())
        if os.path.isdir(data):
            if os.path.exists(os.path.join(data, "lock")):
                os.remove(os.path.join(data, "lock"))
            os.rmdir(data)
        # Tren Windows, phan mem quet tep co the con giu cac tep vua chep them vai giay.
        replace_over(partial, data, attempts=200)
        sync_directory(os.path.dirname(data))
    finally:
        if os.path.isdir(partial):
            shutil.rmtree(partial)


class Acks:
    """So thu tu moi nhat moi may du phong da ap va ghi xuong dia (lay tu truong 'after' cua cau keo
    hop le), de may chinh doi tai khi can ghi chi bao xong sau khi du may du phong da nhan.
    Cung la noi bao 'vua co thao tac ghi' cho cac cau keo dang cho."""

    def __init__(self):
        self._signal = threading.Condition()
        self._after, self._writes, self._closed = {}, 0, False

    def record(self, who, after):
        with self._signal:
            self._after[who] = after
            while len(self._after) > MAX_STANDBYS:      # bo may xac nhan it nhat (da tat tu lau)
                del self._after[min(self._after, key=self._after.get)]
            self._signal.notify_all()

    def count(self, target):
        with self._signal:
            return sum(after >= target for after in self._after.values())

    def wait_for(self, target, needed, timeout):
        """True khi it nhat 'needed' may da xac nhan toi 'target' trong 'timeout' giay."""
        with self._signal:
            return self._signal.wait_for(
                lambda: self._closed or sum(a >= target for a in self._after.values()) >= needed,
                timeout) and not self._closed

    def writes(self):
        with self._signal:
            return self._writes

    def wrote(self):
        with self._signal:
            self._writes += 1
            self._signal.notify_all()

    def wait_write(self, seen, timeout):
        """Cho toi khi co thao tac ghi sau lan doc writes() = seen (hoac het gio / dong may)."""
        with self._signal:
            self._signal.wait_for(lambda: self._closed or self._writes != seen, timeout)

    def closed(self):
        with self._signal:
            return self._closed

    def close(self):
        with self._signal:
            self._closed = True
            self._signal.notify_all()


class Follower:
    """Luong keo thao tac moi tu may chinh. position() -> (so thu tu, gia tri noi chuoi) cua kho
    du phong; apply(noi dung) ap chung vao kho.

    state: starting, following, unreachable (thu lai tiep), behind / diverged / failed (da dung)."""

    def __init__(self, url, token, poll_seconds, position, apply, wait_seconds=0.0,
                 identity=None):
        self.url, self.token, self.poll_seconds = url, token, poll_seconds
        self.wait_seconds = wait_seconds    # > 0: nho may chinh giu cau keo toi khi co thao tac moi
        self.identity = identity or uuid.uuid4().hex    # de may chinh dem moi may du phong mot lan
        self.position, self.apply = position, apply
        self.state, self.primary_sequence, self.contact = "starting", None, None
        self.primary_epoch = None       # doi cua du lieu vua keo (chi khi may chinh co trong tai)
        self._stop, self._applying = threading.Event(), threading.Lock()
        self._thread = threading.Thread(target=self._run, name="follower", daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        """Ham nay tra ve thi luong khong con dung toi kho. Khong doi loi goi mang dang treo: may
        chinh dung im chinh la luc can chuyen may."""
        self._stop.set()
        with self._applying:
            pass

    def status(self):
        age = None if self.contact is None else round(time.monotonic() - self.contact, 1)
        return {"state": self.state, "primary": self.url, "sequence": self.position()[0],
                "primary_sequence": self.primary_sequence, "seconds_since_contact": age}

    def _become(self, state, level, message, *arguments):
        if state != self.state:
            log.log(level, "standby " + message, *arguments)
        self.state = state

    def _run(self):
        try:
            while not self._stop.is_set():
                if not self._step():
                    self._stop.wait(self.poll_seconds)
        except Exception:
            self.state = "failed"
            log.exception("standby stopped copying")

    def _step(self):
        """Mot luot keo. True: may chinh con nua, keo tiep ngay."""
        with self._applying:
            if self._stop.is_set():
                return False
            sequence, chain = self.position()
        started = time.monotonic()
        request = {"after": sequence, "chain": chain, "id": self.identity}
        if self.wait_seconds:
            request["wait"] = self.wait_seconds
        try:
            with open_url(f"{self.url}/replica/changes", self.token, request) as reply:
                got = json.load(reply)
            status, latest = got["status"], got["sequence"]
            epoch = got.get("epoch")
            if epoch is not None:
                epoch = int(epoch)
            changes = [base64.b64decode(item, validate=True) for item in got["changes"]]
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as error:
            self._become("unreachable", logging.WARNING, "cannot reach the primary: %s", error)
            return False
        self.primary_sequence, self.contact = latest, time.monotonic()
        if status != "ok":
            state = status if status in ("behind", "diverged") else "failed"
            self._become(state, logging.ERROR, "stopped copying (%s): empty the data folder and "
                         "restart to copy from the primary again", status)
            self._stop.set()
            return False
        with self._applying:
            if self._stop.is_set():
                return False
            self.apply(changes)
        self.primary_epoch = epoch
        self._become("following", logging.INFO, "follows %s", self.url)
        # Co thao tac vua ap thi hoi lai ngay: cau sau mang so thu tu moi (xac nhan cho may chinh).
        # Mot may chinh khong giu cau keo (tra ve ngay) thi nghi poll_seconds, khong hoi lien tuc.
        return bool(changes) or (self.wait_seconds > 0 and time.monotonic() - started > 0.05)
