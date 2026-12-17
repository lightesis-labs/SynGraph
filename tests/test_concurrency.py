"""Nhieu nguoi goi cung luc qua HTTP: doc, ghi, ghi lo, xoa, lien ket, sao luu; sau do doi chieu bat
bien cua kho voi bang dung lai tu dau, voi nhung gi tung nguoi goi duoc bao thanh cong, voi kho mo
lai va voi may du phong."""
import http.client
import json
import os
import random
import statistics
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

from nodes import ADMIN, Node
from support import assert_matches_rebuild
from test_replica import wait_for

DIM, CLIENTS, ROUNDS = 16, 16, 120
SETTINGS = {"dim": DIM, "k": 8, "threshold": 0.3, "checkpoint_operations": 150}


def vectors(rng):
    made = {}
    for name in ("effect", "cause"):
        vector = np.array([rng.gauss(0, 1) for _ in range(DIM)], np.float32)
        made[name] = (vector / np.linalg.norm(vector)).tolist()
    return made


class Caller:
    """Mot nguoi goi: mot ket noi giu nguyen, va so tay nhung gi may chu da bao thanh cong."""

    def __init__(self, number, node):
        self.name, self.rng = f"c{number}", random.Random(number)
        self.connection = http.client.HTTPConnection(*node.address, timeout=60)
        self.owned = {}         # khoa rieng cua nguoi goi -> phien ban trong thuoc tinh
        self.version = 0

    def call(self, method, path, body=None):
        self.connection.request(method, path, None if body is None else json.dumps(body),
                                {"Authorization": f"Bearer {ADMIN}"})
        response = self.connection.getresponse()
        return response.status, json.loads(response.read())

    def expect(self, allowed, method, path, body=None):
        status, reply = self.call(method, path, body)
        if status not in allowed:
            raise AssertionError(f"{method} {path}: {status} {reply}")
        return status, reply

    def record(self, key):
        self.version += 1
        return {"key": key, "vectors": vectors(self.rng), "attributes": {"v": self.version}}

    def step(self):
        rng = self.rng
        mine, shared = f"{self.name}-{rng.randrange(8)}", f"shared-{rng.randrange(12)}"
        choice = rng.randrange(14)
        if choice < 2:
            made = self.record(mine)
            self.expect((200,), "PUT", f"/records/{mine}",
                        {"vectors": made["vectors"], "attributes": made["attributes"]})
            self.owned[mine] = self.version
        elif choice == 2:
            made = [self.record(f"{self.name}-{i}") for i in rng.sample(range(8), 4)]
            made.append(self.record(shared))
            self.expect((200,), "POST", "/records/batch", {"records": made})
            self.owned.update({item["key"]: item["attributes"]["v"] for item in made[:-1]})
        elif choice == 3:
            self.expect((200,) if mine in self.owned else (404,), "DELETE", f"/records/{mine}")
            self.owned.pop(mine, None)
        elif choice == 4:
            self.expect((200,), "PUT", f"/records/{shared}", {"vectors": vectors(rng)})
        elif choice == 5:
            self.expect((200, 404), "DELETE", f"/records/{shared}")
        elif choice == 6:
            self.expect((200, 404), "POST", "/links", {"links": [
                {"source": mine, "target": shared, "type": "t"}]})
        elif choice == 7:
            self.expect((200, 404), "DELETE", "/links",
                        {"source": mine, "target": shared, "type": "t"})
        elif choice == 8:
            self.expect((200,), "POST", "/search",
                        {"field": "cause", "vector": vectors(rng)["cause"], "limit": 5})
        elif choice == 9:
            self.expect((200, 404), "POST", "/expand", {"seeds": {shared: 1.0}, "paths": True})
        elif choice == 10:
            status, reply = self.expect((200, 404), "GET", f"/records/{mine}")
            # Khoa rieng: chi minh ghi, nen phai thay dung lan ghi cuoi cua minh.
            found = reply["attributes"]["v"] if status == 200 else None
            if found != self.owned.get(mine):
                raise AssertionError(f"{mine}: read {found}, last stored {self.owned.get(mine)}")
        elif choice == 11:
            self.expect((200,), "POST", "/records/list", {"limit": 20})
        elif choice == 12:
            self.expect((200,), "GET", "/health")
        elif rng.random() < 0.2:
            self.expect((200,), "POST", "/checkpoint", {})


def run_together(callers, rounds):
    """Moi nguoi goi chay 'rounds' buoc tren luong rieng; tra ve loi dau tien cua tung luong."""
    errors = []
    start = threading.Barrier(len(callers))

    def work(caller):
        try:
            start.wait(30)
            for _ in range(rounds):
                caller.step()
        except Exception as error:      # gom lai de bai kiem bao dung loi
            errors.append(f"{caller.name}: {type(error).__name__}: {error}")

    threads = [threading.Thread(target=work, args=(caller,)) for caller in callers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(300)
    return errors


def contents(node):
    """Moi thu doc duoc cua kho qua HTTP."""
    keys = node.call("POST", "/records/list", {"limit": 10000})[1]["keys"]
    return {key: (node.call("GET", f"/records/{key}")[1],
                  node.call("GET", f"/records/{key}/links")[1]) for key in keys}


class ConcurrencyTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)

    def node(self, name, **settings):
        node = Node(os.path.join(self.folder.name, name), **{**SETTINGS, **settings})
        self.addCleanup(node.stop)
        return node

    def test_mixed_work_leaves_the_store_consistent(self):
        environment = mock.patch.dict(os.environ, {"PRIMARY_TOKEN": ADMIN})
        environment.start()
        self.addCleanup(environment.stop)
        primary = self.node("primary", backup_dir="backups")
        standby = self.node("standby", primary={"url": primary.url, "token_env": "PRIMARY_TOKEN",
                                                "poll_seconds": 0.01})
        callers = [Caller(number, primary) for number in range(CLIENTS)]
        for caller in callers:
            self.addCleanup(caller.connection.close)
        stop, backups = threading.Event(), []

        def back_up():
            while not stop.wait(0.3):
                backups.append(primary.call("POST", "/backup", {"name": f"b{len(backups)}"})[0])

        thread = threading.Thread(target=back_up)
        thread.start()
        try:
            self.assertEqual(run_together(callers, ROUNDS), [])
        finally:
            stop.set()
            thread.join(60)
        self.assertEqual(set(backups) - {200}, set())

        stored = contents(primary)
        owned = {key: version for caller in callers for key, version in caller.owned.items()}
        self.assertEqual({key: record[0]["attributes"]["v"] for key, record in stored.items()
                          if not key.startswith("shared-")}, owned)
        service = primary.server.service
        service._run(lambda: assert_matches_rebuild(self, service.store._store))

        def caught_up():
            status = standby.call("GET", "/health")[1]["replication"]
            self.assertIn(status["state"], ("starting", "following"))
            return status["sequence"] == service.store.position()[0]

        wait_for(caught_up, 60)
        self.assertEqual(contents(standby), stored)
        primary.stop()
        primary.start()
        self.assertEqual(contents(primary), stored)

    def test_many_clients_connecting_at_once_are_all_answered(self):
        node = self.node("node")
        failures, start = [], threading.Barrier(100)

        def ask():
            start.wait(30)
            for _ in range(5):
                try:
                    status, _ = node.call("GET", "/health")     # moi lan mot ket noi moi
                    if status != 200:
                        failures.append(status)
                except OSError as error:
                    failures.append(repr(error))

        threads = [threading.Thread(target=ask) for _ in range(100)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(120)
        self.assertEqual(failures, [])

    def test_a_kept_connection_does_not_stall_between_requests(self):
        """Tra loi ghi hai lan (dau, than) ma khong tat Nagle thi moi yeu cau tren ket noi giu
        nguyen ket khoang 40 ms (Linux) toi 200 ms cho xac nhan."""
        node = self.node("node")
        caller = Caller(0, node)
        self.addCleanup(caller.connection.close)
        times = []
        for _ in range(30):
            started = time.perf_counter()
            caller.expect((200,), "POST", "/records/list", {})
            times.append(time.perf_counter() - started)
        self.assertLess(statistics.median(times), 0.03)


if __name__ == "__main__":
    unittest.main()
