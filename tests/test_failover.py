"""Tu chuyen may qua trong tai: quy tac cap giay, va ba tien trinh that bi giet, dong bang, cat mang."""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from nodes import ADMIN, BASE, X, Y, Z, Node
from support import ROOT
from test_replica import wait_for

from server import arbiter, failover
from server.access import ADMIN as ADMIN_ROLE, User

TTL, GRACE, RENEW, POLL = 1.5, 0.5, 0.2, 0.05
ENVIRONMENT = {"T_ARBITER": "arbiter-token", "T_PRIMARY": ADMIN, "FUZZYGRAPH_TOKEN": ADMIN,
               "OPENBLAS_NUM_THREADS": "1"}


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


class Process(Node):
    """Mot may chu (hoac trong tai) chay o tien trinh rieng, co cong co dinh de khoi dong lai."""

    def __init__(self, folder, module, settings, token=ADMIN):
        os.makedirs(folder, exist_ok=True)
        self.folder, self.module, self.token = folder, module, token
        self.port = free_port()
        self.path = os.path.join(folder, "config.json")
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({**settings, "port": self.port}, f)
        self.log = os.path.join(folder, "log.txt")
        self.process = None
        self.start()

    @property
    def address(self):
        return "127.0.0.1", self.port

    def start(self):
        executable, environment = sys.executable, {**os.environ, **ENVIRONMENT}
        if sys.platform == "win32" and sys.executable != sys._base_executable:
            # python.exe cua venv chi la cai khoi dong: no de ra tien trinh that, nen dong bang no
            # khong dong bang may chu. Chay thang python goc (nhu multiprocessing van lam).
            executable = sys._base_executable
            environment["__PYVENV_LAUNCHER__"] = sys.executable
        with open(self.log, "ab") as out:
            self.process = subprocess.Popen(
                [executable, "-m", self.module, self.path], cwd=ROOT, env=environment,
                stdout=out, stderr=out)
        wait_for(self._listening, 60)

    def _listening(self):
        if self.process.poll() is not None:
            with open(self.log, encoding="utf-8", errors="replace") as f:
                raise AssertionError(f"{self.module} stopped:\n{f.read()}")
        try:
            with socket.create_connection(self.address, timeout=1):
                return True
        except OSError:
            return False

    def stop(self):
        """Giet thang: khong cho dong kho hay bao truoc."""
        if self.process is not None:
            self.process.kill()
            self.process.wait(30)
            self.process = None

    def freeze(self, frozen):
        if sys.platform == "win32":
            import ctypes
            ntdll = ctypes.WinDLL("ntdll")
            call = ntdll.NtSuspendProcess if frozen else ntdll.NtResumeProcess
            status = call(ctypes.c_void_p(int(self.process._handle)))
            if status:
                raise OSError(f"cannot freeze the process: {status:#x}")
        else:
            self.process.send_signal(signal.SIGSTOP if frozen else signal.SIGCONT)


class Link:
    """Duong noi TCP di qua bai kiem, cat duoc: mo phong mat mang giua hai may."""

    def __init__(self, target):
        self.target, self.cut = target, False
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.url = "http://127.0.0.1:%d" % self.listener.getsockname()[1]
        self.open = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                client, _ = self.listener.accept()
            except OSError:
                return
            if self.cut:
                client.close()
                continue
            try:
                server = socket.create_connection(self.target, timeout=5)
            except OSError:
                client.close()
                continue
            self.open += [client, server]
            for source, sink in ((client, server), (server, client)):
                threading.Thread(target=self._pipe, args=(source, sink), daemon=True).start()

    def _pipe(self, source, sink):
        try:
            while data := source.recv(65536):
                if self.cut:
                    break
                sink.sendall(data)
        except OSError:
            pass        # mot dau dong: dong luon dau kia
        finally:
            source.close()
            sink.close()

    def partition(self, cut):
        self.cut = cut

    def close(self):
        self.listener.close()
        for connection in self.open:
            connection.close()


class ClusterTest(unittest.TestCase):
    """Trong tai + may chinh + may du phong, moi cai mot tien trinh."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.arbiter = self.process("arbiter", "server.arbiter", {
            "state": "arbiter.json", "token_env": "T_ARBITER", "ttl_seconds": TTL,
            "grace_seconds": GRACE, "max_lag_operations": 3})
        self.link = Link(self.arbiter.address)      # duong tu may chinh toi trong tai
        self.addCleanup(self.link.close)
        self.primary = self.node("primary", self.link.url)
        self.wait_writable(self.primary)
        self.assertEqual(self.put(self.primary, "rain"), 200)

    def process(self, name, module, settings):
        made = Process(os.path.join(self.folder.name, name), module, settings)
        self.addCleanup(made.stop)
        return made

    def node(self, name, arbiter_url=None, **settings):
        return self.process(name, "server.app", {
            **BASE, "failover": {"arbiter": arbiter_url or self.arbiter.url,
                                 "token_env": "T_ARBITER", "renew_seconds": RENEW}, **settings})

    def standby(self, **settings):
        made = self.node("standby", primary={"url": self.primary.url, "token_env": "T_PRIMARY",
                                             "poll_seconds": POLL}, **settings)
        self.wait_caught_up(made)
        return made

    def health(self, node):
        return node.call("GET", "/health")[1]

    def put(self, node, key):
        return node.call("PUT", f"/records/{key}", {"vectors": {"cause": X}})[0]

    def keys(self, node):
        return node.call("POST", "/records/list", {})[1]["keys"]

    def wait_writable(self, node, seconds=20):
        wait_for(lambda: self.health(node)["failover"]["writable"], seconds)

    def wait_caught_up(self, node):
        def caught_up():
            status = self.health(node)["replication"]
            return status["state"] == "following" \
                and status["sequence"] == status["primary_sequence"]
        wait_for(caught_up)
        time.sleep(3 * RENEW)      # doi may du phong ghi nho doi cua du lieu

    def assert_fenced(self, node):
        status, reply = node.call("PUT", "/records/late", {"vectors": {"cause": Z}})
        self.assertEqual(status, 503, reply)
        self.assertIn("write lease", reply["error"])
        for method, path, body in (
                ("DELETE", "/records/rain", None),
                ("POST", "/records/batch", {"records": [{"key": "b", "vectors": {"cause": X}}]}),
                ("PUT", "/records/rain/attributes", {"attributes": {"a": 1}}),
                ("POST", "/links", {"links": []}),
                ("DELETE", "/links", {"source": "rain", "target": "rain", "type": "t"})):
            self.assertEqual(node.call(method, path, body)[0], 503, (method, path))

    def test_a_dead_primary_is_replaced_and_stays_out_when_it_returns(self):
        standby = self.standby()
        self.assertFalse(self.health(standby)["failover"]["writable"])
        self.assertEqual(self.put(standby, "x"), 409)
        self.primary.stop()
        wait_for(lambda: "replication" not in self.health(standby))
        self.wait_writable(standby)
        self.assertEqual(self.put(standby, "after"), 200)
        self.assertEqual(self.keys(standby), ["after", "rain"])

        self.primary.start()
        time.sleep(TTL + GRACE)
        self.assert_fenced(self.primary)
        self.assertIn("epoch", self.health(self.primary)["failover"]["reason"])
        self.assertEqual(self.keys(self.primary), ["rain"])        # van doc duoc, du cu

        # May moi chet: may cu khong duoc lay lai quyen, du khong con ai giu.
        standby.stop()
        time.sleep(TTL + GRACE + 3 * RENEW)
        self.assert_fenced(self.primary)
        # May da nang mo lai van la may chinh, du cau hinh con 'primary'.
        standby.start()
        self.wait_writable(standby)
        self.assertEqual(self.keys(standby), ["after", "rain"])
        self.assertEqual(self.put(standby, "again"), 200)

    def test_the_old_primary_rejoins_as_standby_and_can_take_over_again(self):
        standby = self.standby()
        self.primary.stop()
        self.wait_writable(standby)
        self.assertEqual(self.put(standby, "after"), 200)
        shutil.rmtree(os.path.join(self.primary.folder, "data"))
        with open(self.primary.path, encoding="utf-8") as f:
            settings = json.load(f)
        with open(self.primary.path, "w", encoding="utf-8") as f:
            json.dump({**settings, "primary": {"url": standby.url, "token_env": "T_PRIMARY",
                                               "poll_seconds": POLL}}, f)
        self.primary.start()
        self.wait_caught_up(self.primary)
        self.assertEqual(self.keys(self.primary), ["after", "rain"])
        standby.stop()
        wait_for(lambda: "replication" not in self.health(self.primary))
        self.assertEqual(self.health(self.primary)["failover"]["epoch"], 3)
        self.assertEqual(self.put(self.primary, "third"), 200)

    def test_a_partitioned_primary_stops_before_the_standby_starts(self):
        standby = self.standby()
        accepted = {"primary": [], "standby": []}
        stop = threading.Event()

        def write(name, node):
            number = 0
            while not stop.is_set():
                sent = time.monotonic()
                if self.put(node, f"{name}{number}") == 200:
                    accepted[name].append((sent, time.monotonic()))
                number += 1
                time.sleep(0.02)

        writers = [threading.Thread(target=write, args=pair)
                   for pair in (("primary", self.primary), ("standby", standby))]
        for writer in writers:
            writer.start()
        try:
            wait_for(lambda: len(accepted["primary"]) > 5)
            self.link.partition(True)
            wait_for(lambda: len(accepted["standby"]) > 5)
        finally:
            stop.set()
            for writer in writers:
                writer.join(30)
        last_old = max(done for _, done in accepted["primary"])
        first_new = min(sent for sent, _ in accepted["standby"])
        # Lan ghi cuoi duoc nhan o may cu xong truoc khi may moi nhan lan ghi dau (ca khoang du).
        self.assertGreater(first_new - last_old, GRACE / 2)
        self.assert_fenced(self.primary)
        self.link.partition(False)
        time.sleep(3 * RENEW)
        self.assert_fenced(self.primary)

    def test_a_frozen_primary_that_wakes_up_takes_no_writes(self):
        standby = self.standby()
        self.primary.freeze(True)
        try:
            self.wait_writable(standby)
            self.assertEqual(self.put(standby, "after"), 200)
        finally:
            self.primary.freeze(False)
        self.assert_fenced(self.primary)        # ngay lap tuc, khong doi lan xin giay ke tiep

    def test_without_the_arbiter_writes_stop_and_nobody_takes_over(self):
        standby = self.standby()
        self.arbiter.stop()
        time.sleep(TTL + GRACE)
        self.assert_fenced(self.primary)
        self.assertEqual(self.keys(self.primary), ["rain"])
        self.assertEqual(standby.call("POST", "/promote")[0], 409)
        self.assertEqual(standby.call("POST", "/promote", {"force": True})[0], 409)
        self.assertEqual(self.put(standby, "x"), 409)

        self.arbiter.start()
        self.wait_writable(self.primary)
        time.sleep(TTL + GRACE)
        self.assertEqual(self.put(self.primary, "back"), 200)
        self.assertIn("replication", self.health(standby))

    def test_a_restarted_primary_waits_for_its_own_lease_then_continues(self):
        stopped_at = time.monotonic()
        self.primary.stop()
        self.primary.start()
        if time.monotonic() - stopped_at >= TTL:
            self.skipTest("may khoi dong lai cham hon thoi han giay: giay cu da het han san")
        self.assert_fenced(self.primary)        # tien trinh moi: giay cu chua het han
        self.wait_writable(self.primary)
        self.assertEqual(self.put(self.primary, "back"), 200)
        self.assertEqual(self.health(self.primary)["failover"]["epoch"], 1)

    def test_a_standby_far_behind_is_refused_unless_forced(self):
        standby = self.standby()
        standby.stop()
        for number in range(8):
            self.assertEqual(self.put(self.primary, f"k{number}"), 200)
        time.sleep(3 * RENEW)                   # trong tai biet may chinh toi dau
        self.primary.stop()
        standby.start()
        time.sleep(TTL + GRACE + 3 * RENEW)
        self.assertEqual(self.put(standby, "x"), 409)
        status, reply = standby.call("POST", "/promote")
        self.assertEqual(status, 409, reply)
        self.assertIn("behind", reply["error"])
        self.assertEqual(standby.call("POST", "/promote", {"force": True})[0], 200)
        self.assertEqual(self.put(standby, "x"), 200)

    def test_force_does_not_break_a_live_lease(self):
        standby = self.standby()
        status, reply = standby.call("POST", "/promote", {"force": True})
        self.assertEqual(status, 409, reply)
        self.assertEqual(self.put(self.primary, "still"), 200)


class RulesTest(unittest.TestCase):
    """Quy tac cua trong tai voi dong ho gia."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.now = 1000.0
        clock = mock.patch.object(arbiter.time, "monotonic", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        self.made = None
        self.addCleanup(lambda: self.made and self.made.close())

    def open(self, **changes):
        if self.made is not None:
            self.made.close()
        settings = {**arbiter.DEFAULTS, "state": os.path.join(self.folder.name, "s.json"),
                    "token_env": "T", "ttl_seconds": 10, "grace_seconds": 2,
                    "max_lag_operations": 5, **changes}
        self.made = arbiter.Arbiter(settings, "token")
        return self.made

    def ask(self, node, epoch=0, sequence=0, standby=False, force=False, run=None):
        return self.made.lease(node, run or node, epoch, sequence, standby, force)

    def test_nobody_is_granted_right_after_a_start(self):
        self.open()
        self.assertFalse(self.ask("a")["granted"])
        self.now += 12
        self.assertFalse(self.ask("b", standby=True)["granted"])    # du phong khong di truoc
        self.assertEqual(self.ask("a"), {"granted": True, "epoch": 1, "lease_seconds": 10})

    def test_takeover_needs_expiry_the_same_epoch_and_a_small_lag(self):
        self.open()
        self.now += 12
        self.ask("a", sequence=100)
        self.now += 11.9                          # het han cua may giu nhung chua het khoang du
        self.assertFalse(self.ask("b", 1, 100, standby=True)["granted"])
        self.now += 0.1
        self.assertIn("behind", self.ask("b", 1, 94, standby=True)["reason"])
        self.assertIn("epoch", self.ask("c", 0, 100, standby=True)["reason"])
        self.assertEqual(self.ask("b", 1, 95, standby=True)["epoch"], 2)
        self.now += 12
        self.assertIn("epoch", self.ask("a", 1, 100)["reason"])
        self.assertIn("epoch", self.ask("a", 1, 100, force=True)["reason"])

    def test_the_holder_renews_and_a_twin_process_does_not(self):
        self.open()
        self.now += 12
        self.ask("a", run="first")
        self.now += 5
        self.assertTrue(self.ask("a", 1, run="first")["granted"])
        self.assertFalse(self.ask("a", 1, run="second")["granted"])
        self.now += 12
        self.assertEqual(self.ask("a", 1, run="second")["epoch"], 1)

    def test_a_restart_keeps_the_record_and_waits_the_longest_lease(self):
        self.open()
        self.now += 12
        self.ask("a", sequence=7)
        self.open(ttl_seconds=1)
        self.now += 11.9                          # han cu 10 giay van duoc ton trong
        self.assertFalse(self.ask("b", 1, 7, standby=True)["granted"])
        self.assertTrue(self.ask("a", 1, 7, run="a")["granted"])

    def test_a_node_with_a_newer_epoch_outranks_a_lost_record(self):
        self.open()                               # trang thai moi: nhu vua bi xoa
        self.assertFalse(self.ask("new", 2)["granted"])
        self.now += 12
        self.assertIn("epoch", self.ask("old", 1)["reason"])
        self.assertEqual(self.ask("new", 2)["epoch"], 3)

    def test_two_arbiters_cannot_share_a_state_file(self):
        self.open()
        with self.assertRaises(RuntimeError):
            arbiter.Arbiter({**arbiter.DEFAULTS, "state": self.made.path, "token_env": "T"}, "t")

    def test_status_and_requests(self):
        self.open()
        admin = User(ADMIN_ROLE)
        self.assertEqual(self.made.handle("GET", "/status", {}, admin)["epoch"], 0)
        with self.assertRaises(arbiter.BadRequest):
            self.made.handle("POST", "/lease", {"node": "a"}, admin)


class NodeTest(unittest.TestCase):
    """Mot may kho trong bai kiem, khong co trong tai that."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        for patch in (mock.patch.dict(os.environ, {"T_ARBITER": "t"}),
                      mock.patch.object(failover.Keeper, "start")):      # khong tu xin giay
            patch.start()
            self.addCleanup(patch.stop)
        self.node = Node(folder.name,
                         failover={"arbiter": "http://127.0.0.1:9", "token_env": "T_ARBITER"})
        self.addCleanup(self.node.stop)
        self.service = self.node.server.service

    def put(self, vector):
        return self.node.call("PUT", "/records/a", {"vectors": {"cause": vector}})

    def hold(self):
        held = [True]
        self.service.keeper.valid = lambda: held[0]
        return held

    def test_no_writes_without_a_lease(self):
        self.assertEqual(self.put(X)[0], 503)
        self.assertEqual(self.node.call("GET", "/health")[1]["records"], 0)

    def test_a_write_that_outlives_the_lease_is_not_reported_as_stored(self):
        held, upsert = self.hold(), self.service.store.upsert_group     # duong ghi le cua may chu

        def slow(*arguments, **options):
            errors = upsert(*arguments, **options)
            held[0] = False             # giay het han trong luc ghi
            return errors

        with mock.patch.object(self.service.store, "upsert_group", slow):
            status, reply = self.put(Y)
        self.assertEqual(status, 503)
        self.assertIn("may or may not survive", reply["error"])

    def test_a_standby_granted_but_not_yet_promoted_is_not_reported_writable(self):
        self.hold()
        follower = mock.Mock(**{"status.return_value": {}})
        with mock.patch.object(self.service, "follower", follower):
            lease = self.node.call("GET", "/health")[1]["failover"]
        self.assertFalse(lease["writable"], lease)

    def test_a_node_whose_store_failed_stops_renewing(self):
        self.hold()
        with mock.patch.object(self.service.store._journal, "append_many",
                               side_effect=OSError("disk")), \
                self.assertLogs("syngraph.server", "ERROR"):
            self.assertEqual(self.put(X)[0], 500)
        with mock.patch.object(self.service.keeper, "ask") as ask:
            self.assertEqual(self.service._renew(), "the store failed")
        ask.assert_not_called()


class SettingsTest(unittest.TestCase):
    def test_bad_settings_are_rejected(self):
        good = {"arbiter": "http://x", "token_env": "T"}
        self.assertEqual(failover.settings(good)["renew_seconds"], 1.0)
        for bad in ("http://x", {**good, "arbiter": "x"}, {**good, "renew_seconds": 0},
                    {**good, "timeout_seconds": True}, {**good, "other": 1}, {"arbiter": "http://x"}):
            with self.assertRaises(ValueError, msg=bad):
                failover.settings(bad)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "a.json")
            for bad in ({"state": "s"}, {"state": "s", "token_env": "T", "ttl_seconds": 0},
                        {"state": "s", "token_env": "T", "max_lag_operations": -1},
                        {"state": "s", "token_env": "T", "what": 1}):
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(bad, f)
                with self.assertRaises(ValueError, msg=bad):
                    arbiter.read_settings(path)


if __name__ == "__main__":
    unittest.main()
