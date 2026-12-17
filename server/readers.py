"""Tien trinh chi doc: dung nhieu nhan khi dong nguoi hoi.

Mot tien trinh Python moi luc chi chay ma cua mot luong, nen may chu mot tien trinh dung o vai nghin
cau di lien ket moi giay du may con nhan ranh. Khi cau hinh "readers": N, may chu chay them N tien
trinh. Cong khong doi (nguoi goi khong phai doi gi): tien trinh chinh nhan ket noi roi giao lan luot
cho cac tien trinh doc va chinh no. Moi tien trinh giu mot ban sao cua kho va keo thao tac moi tu
tien trinh chinh nhu may du phong.

Khong de nhieu tien trinh cung accept tren mot o nghe: tren Windows, accept "khong chan" tren o nghe
dung chung thinh thoang van treo (tien trinh khac lay mat ket noi giua luc kiem va luc nhan).

/expand va /graph/path duoc tien trinh doc tu tra loi khi ban sao da bat kip tien trinh chinh (nen ai
vua ghi xong hoi lai van thay du lieu moi); moi yeu cau khac, va moi cau hoi luc ban sao con cham,
duoc chuyen nguyen ven qua tien trinh chinh.

Gia phai tra: moi tien trinh doc them mot ban sao tren dia va bo nho rieng, va ap lai moi lan ghi.
"""
import http.client
import json
import logging
import multiprocessing
import os
import secrets
import shutil
import signal
import socket
import sys
import threading
import time
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from multiprocessing import reduction
from urllib.parse import urlsplit

from syngraph.system import prefer_performance, trim_working_set

from . import replica
from .access import ADMIN, User
from .app import BadRequest, Handler, Service

log = logging.getLogger("syngraph.server")

LOCAL_PATHS = ("/expand", "/graph/path")    # chi doc do thi: ban sao CPU cho cung ket qua
RESTART_SECONDS = 5
STOP_SECONDS = 15
WATCH_SECONDS = 0.2
RELAY_CHUNK = 1 << 20


class ForwardingHandler(Handler):
    """Handler cua tien trinh doc: viec doc do thi tra loi tai cho, con lai chuyen qua tien trinh
    chinh qua mot ket noi giu nguyen theo tung ket noi cua nguoi goi."""
    upstream, upstream_used = None, 0.0

    def _answer(self):
        if self.command == "POST" and urlsplit(self.path).path in LOCAL_PATHS \
                and self.server.caught_up():
            return super()._answer()
        self._authorize()           # sai ma thi tu choi truoc khi doc than, nhu tien trinh chinh
        body = self._raw_body()
        headers = {name: self.headers.get(name) for name in ("Authorization", "Content-Type")
                   if name in self.headers}
        headers["Content-Length"] = str(len(body))
        # Tien trinh chinh dong ket noi nhan roi sau request_timeout: khong dung lai ket noi da lau.
        if self.upstream is not None \
                and time.monotonic() - self.upstream_used > self.server.request_timeout / 2:
            self.upstream.close()
        if self.upstream is None:
            self.upstream = http.client.HTTPConnection(*self.server.primary_address,
                                                       timeout=replica.SNAPSHOT_TIMEOUT)
        try:
            self.upstream.request(self.command, self.path, body, headers)
            reply = self.upstream.getresponse()
        except (OSError, http.client.HTTPException) as error:
            self.upstream.close()
            log.warning("could not pass %s %s to the primary: %s", self.command, self.path, error)
            raise BadRequest(503, "the primary process did not answer; a write may or may not "
                                  "have been applied") from error
        self.upstream_used = time.monotonic()
        return reply

    def _send_other(self, reply):
        try:
            self.send_response(reply.status)
            for name in ("Content-Type", "Content-Length", "Server-Timing"):
                if reply.headers[name] is not None:
                    self.send_header(name, reply.headers[name])
            if reply.will_close and reply.headers["Content-Type"] != "application/json":
                self.close_connection = True        # ban sao kho: dong sau khi gui xong
            if self.close_connection:
                self.send_header("Connection", "close")
            if int(reply.headers["Content-Length"]) <= RELAY_CHUNK:
                self.send_reply(reply.read())
            else:
                self.end_headers()
                shutil.copyfileobj(reply, self.wfile, RELAY_CHUNK)
        except (OSError, http.client.HTTPException):
            self.close_connection = True
            self.upstream.close()
            log.warning("relaying a reply to %s was interrupted", self.address_string(),
                        exc_info=True)

    def finish(self):
        try:
            super().finish()
        finally:
            if self.upstream is not None:
                self.upstream.close()


# Chuyen mot ket noi da nhan sang tien trinh khac: Windows chep o mang theo ma tien trinh dich,
# cac he khac gui mo ta tep qua ong noi.
if hasattr(socket.socket, "share"):
    def _give(pipe, connection, pid):
        pipe.send_bytes(connection.share(pid))

    def _take(pipe):
        return socket.fromshare(pipe.recv_bytes())
else:
    def _give(pipe, connection, pid):
        reduction.send_handle(pipe, connection.fileno(), pid)

    def _take(pipe):
        return socket.socket(fileno=reduction.recv_handle(pipe))


class ReaderServer(ThreadingHTTPServer):
    """Phuc vu cac ket noi tien trinh chinh giao cho (khong tu mo cong)."""
    daemon_threads = True

    def __init__(self, address, settings, service, primary_address, published):
        super().__init__(address, ForwardingHandler, bind_and_activate=False)
        self.socket.close()
        self.service = service
        self.max_body_bytes = settings["max_body_bytes"]
        self.request_timeout = settings["request_timeout"]
        self.access_log = settings["access_log"]
        self.primary_address, self.published = primary_address, published

    def caught_up(self):
        latest, mine = self.published.value, self.service.sequence
        return latest >= 0 and mine is not None and mine >= latest

    def receive(self, pipe):
        while True:
            try:
                connection = _take(pipe)
            except (EOFError, OSError):
                return                      # tien trinh chinh da dong ong: dang tat
            try:
                address = connection.getpeername()
            except OSError:
                connection.close()          # nguoi goi da bo di
                continue
            self.process_request(connection, address)


class ReaderService(Service):
    """Kho CPU chi doc: luong nhan yeu cau tu lam viec khi den luot, khong gui qua luong thu hai."""

    def __init__(self, settings, token):
        self._store_turn = threading.Lock()
        super().__init__(settings, token)

    def _dispatch(self, work):
        return self._job(work)

    def _job(self, work):
        with self._store_turn:     # bao gom ca viec ap thay doi tu tien trinh chinh
            return super()._job(work)


def _serve_reads(settings, token, pipe, address, primary_address, published, ready, number, stop):
    """Than cua mot tien trinh doc."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)        # tien trinh chinh bao dung qua 'stop'
    logging.basicConfig(level=settings["log_level"],
                        format=f"%(asctime)s %(levelname)s reader {number}: %(message)s")
    prefer_performance()
    service = ReaderService(settings, token)
    try:
        service.watch_sequence(lambda sequence: None)
        # Luc mo kho phai doc de kiem vector. Cau hoi do thi sau do chi can bang canh.
        trim_working_set()
        server = ReaderServer(address, settings, service, primary_address, published)
        threading.Thread(target=server.receive, args=(pipe,), name="receive", daemon=True).start()
        ready[number] = 1
        parent = multiprocessing.parent_process()
        while not stop.value and parent.is_alive():
            time.sleep(WATCH_SECONDS)
            if service.follower.state in ("behind", "diverged", "failed") \
                    or service.sequence is None:
                log.error("this copy can no longer follow: restarting with a fresh one")
                break
        ready[number] = 0                   # thoi giao ket noi moi cho tien trinh nay
    finally:
        service.close()


@contextmanager
def _environment(values):
    """Dat bien moi truong trong luc tao tien trinh con; bien da dat san thi giu nguyen."""
    added = [name for name in values if name not in os.environ]
    os.environ.update({name: values[name] for name in added})
    try:
        yield
    finally:
        for name in added:
            del os.environ[name]


class ReaderPool:
    """Chay va trong nom cac tien trinh doc cua mot Server."""

    def __init__(self, server, settings, token):
        self.server, self.service, self.token = server, server.service, token
        self.count = settings["readers"]
        context = multiprocessing.get_context("spawn")      # fork khong an toan khi da co luong
        self.context = context
        self.published = context.Value("q", -1, lock=False)
        self.ready = context.Array("b", self.count, lock=False)
        # Co chung thay vi context.Event: tien trinh bi giet giua luc cho Event lam set() treo mai.
        self.stop_readers = context.Value("b", 0, lock=False)
        self.processes, self.pipes = [None] * self.count, [None] * self.count
        self._turn = 0
        self.folders = [f"{os.path.abspath(settings['data'])}.reader-{number}"
                        for number in range(self.count)]
        internal = secrets.token_urlsafe(32)
        if self.service.users:      # khong cau hinh ma nao thi cong noi bo cung khong can
            self.service.users.append((internal, User(ADMIN)))

        def publish(sequence):
            self.published.value = -1 if sequence is None else sequence
            self.service.acks.wrote()       # danh thuc cau keo dang cho cua cac tien trinh doc

        self.service.watch_sequence(publish)
        # Cong rieng chi trong may de tien trinh doc keo thao tac moi va chuyen yeu cau.
        self.primary = InternalServer(settings, self.service)
        address = self.primary.server_address[:2]
        url = f"http://{address[0]}:{address[1]}"
        threading.Thread(target=self.primary.serve_forever, name="readers-primary",
                         daemon=True).start()
        self.settings = {**settings, "readers": 0, "compute": "cpu", "warm": False,
                         "search_index": None, "backup_dir": None, "failover": None,
                         "replication": None, "log_level": log.getEffectiveLevel(),
                         "primary": {"url": url, "token": internal, "poll_seconds": 0.2,
                                     "wait_seconds": replica.LONG_POLL_LIMIT,
                                     "id": replica.LOCAL_READER}}
        self.address = address
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._supervise, name="readers", daemon=True)
        self._thread.start()

    def status(self):
        ready = sum(bool(self.ready[number]) for number, process in enumerate(self.processes)
                    if process is not None and process.is_alive())
        return {"configured": self.count, "ready": ready}

    def hand_over(self, connection):
        """Giao ket noi moi cho tien trinh doc toi luot. False: tien trinh chinh tu phuc vu (toi luot
        no, hoac tien trinh toi luot chua san sang). Chi luong nhan ket noi goi ham nay."""
        self._turn = (self._turn + 1) % (self.count + 1)
        if self._turn == self.count or not self.ready[self._turn]:
            return False
        try:
            _give(self.pipes[self._turn], connection, self.processes[self._turn].pid)
        except OSError:
            log.warning("could not hand a connection to reader %d", self._turn, exc_info=True)
            return False
        connection.close()      # chi dong ban cua tien trinh nay; tien trinh doc giu ban rieng
        return True

    def _supervise(self):
        while not self._stop.is_set():
            for number, process in enumerate(self.processes):
                if self._stop.is_set() or (process is not None and process.is_alive()):
                    continue
                if process is not None:
                    log.warning("reader %d stopped (exit code %s), starting it again", number,
                                process.exitcode)
                try:
                    self._start(number)
                except Exception:
                    log.exception("could not start reader %d", number)
            self._stop.wait(RESTART_SECONDS)

    def _start(self, number):
        """Ban sao moi tinh moi lan chay: khong dung lai ban cu co the da lech."""
        folder = self.folders[number]
        self.ready[number] = 0
        if os.path.isdir(folder):
            names = set(os.listdir(folder)) - {"lock"}
            if names and replica.MARKER not in names:
                raise ValueError(f"{folder} is not a reader copy; move it away")
            shutil.rmtree(folder)
        os.makedirs(folder)
        self.service.copy_store(folder)
        with open(os.path.join(folder, replica.MARKER), "w", encoding="utf-8") as out:
            json.dump({"primary": self.settings["primary"]["url"]}, out)
        threads = str(max(1, (os.cpu_count() or 1) // (self.count + 1)))
        theirs, ours = self.context.Pipe()
        process = self.context.Process(
            target=_serve_reads, name=f"syngraph-reader-{number}", daemon=True,
            args=({**self.settings, "data": folder}, self.token, theirs,
                  self.server.server_address[:2], self.address, self.published, self.ready,
                  number, self.stop_readers))
        # Moi tien trinh mot phan nhan khi tinh ma tran, khong tien trinh nao gianh ca may.
        with _environment({"OPENBLAS_NUM_THREADS": threads, "OMP_NUM_THREADS": threads}):
            process.start()
        theirs.close()
        previous, self.pipes[number] = self.pipes[number], ours
        self.processes[number] = process
        if previous is not None:
            previous.close()

    def close(self):
        self._stop.set()
        self._thread.join()
        self.stop_readers.value = 1
        self.service.acks.wrote()
        for process in self.processes:
            if process is not None:
                process.join(STOP_SECONDS)
                if process.is_alive():
                    log.warning("%s did not stop in time", process.name)
                    process.terminate()
                    process.join()
        for pipe in self.pipes:
            if pipe is not None:
                pipe.close()
        self.primary.shutdown()
        self.primary.server_close()
        for folder in self.folders:
            if os.path.exists(os.path.join(folder, replica.MARKER)):
                # Python 3.12 doi onerror (nhan exc_info) thanh onexc (nhan loi); 3.11 chi co onerror.
                handler = "onexc" if sys.version_info >= (3, 12) else "onerror"
                shutil.rmtree(folder, **{handler: lambda _, path, error: log.warning(
                    "could not remove %s: %s", path, error)})


class InternalServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = socket.SOMAXCONN   # nhieu tien trinh doc co the goi ve cung luc

    def __init__(self, settings, service):
        super().__init__(("127.0.0.1", 0), Handler)
        self.service = service
        self.max_body_bytes = settings["max_body_bytes"]
        self.request_timeout = settings["request_timeout"]
        self.access_log = settings["access_log"]

    def handle_error(self, request, client_address):
        # Tien trinh doc dung giua mot cau keo dang cho la chuyen thuong, khong can vet goi.
        if isinstance(sys.exc_info()[1], ConnectionError):
            log.debug("a reader went away before its reply")
        else:
            super().handle_error(request, client_address)
