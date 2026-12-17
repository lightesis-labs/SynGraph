"""Gom viec den cung luc: nhom ghi le ep dia mot lan, nguoi doc khong cho dia, cau tim dong thoi
tinh thanh mot luot. Ket qua phai giong het khi lam tung cai."""
import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

import crash_writer
from support import CONFIG, DIM, ROOT  # noqa: F401

from server.app import Server, read_settings
from syngraph import DurableStore, GpuCompute, StoreFailed, journal

try:
    GpuCompute(os.environ.get("SYNBIT_PATH")).close()
    CARD = True
except Exception:
    CARD = False


def wait_until(condition, seconds=10):
    end = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > end:
            raise AssertionError("dieu kien khong xay ra kip")
        time.sleep(0.005)


class GroupTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.fields = crash_writer.pool()

    def open(self, name, **options):
        store = DurableStore(os.path.join(self.folder.name, name), CONFIG, DIM, crash_writer.K,
                             **options)
        self.addCleanup(store.close)
        return store

    def records(self, keys, attributes=None, first=0):
        return [(key, crash_writer.vectors(self.fields, first + i), attributes)
                for i, key in enumerate(keys)]

    def journal_bytes(self, store):
        with open(os.path.join(store.directory, "journal.log"), "rb") as f:
            return f.read()

    def state(self, store):
        inner = store._store
        used = len(inner.keys)
        return (list(inner.keys), dict(inner.attributes), inner.table.ids[:, :used].tobytes(),
                inner.table.sims[:, :used].tobytes(), inner.table.cut[:, :used].tobytes(),
                inner.fields[CONFIG.relations[0][0]][:used].tobytes(), store._sequence)

    def test_group_is_bit_identical_to_single_writes_with_one_sync(self):
        one, many = self.open("one"), self.open("many")
        many._chain = one._chain        # hai kho moi co ma chuoi ngau nhien khac nhau
        # Them moi, sua khoa cu (cap dong moi), doi thuoc tinh va giu thuoc tinh.
        rounds = [self.records([f"r{i}" for i in range(30)]),
                  self.records(["r3", "r7", "new", "r29"], first=100),
                  self.records(["r5"], {"owner": "a"}, first=140) + self.records(["r6"], first=141),
                  self.records(["r5", "r8"], first=160)]
        for records in rounds:
            for record in records:
                one.upsert(*record)
            with mock.patch("syngraph.journal.sync_file", wraps=journal.sync_file) as sync:
                self.assertEqual(many.upsert_group(records), [None] * len(records))
            self.assertEqual(sync.call_count, 1)
        self.assertEqual(self.journal_bytes(many), self.journal_bytes(one))
        self.assertEqual(self.state(many), self.state(one))
        want = self.state(many)
        many._release()                 # tien trinh chet: mo lai phai chay lai dung nhu cu
        again = DurableStore(many.directory, CONFIG, DIM, crash_writer.K)
        self.addCleanup(again.close)
        got = self.state(again)
        self.assertEqual(got[0], want[0])
        self.assertEqual(got[1:], want[1:])

    def test_one_bad_record_does_not_fail_the_others(self):
        store = self.open("s")
        good = self.records(["a", "b"])
        bad = ("c", {CONFIG.relations[0][0]: np.ones(DIM, np.float32)}, None)    # do dai khac 1

        def check(position):
            if position == 0:
                raise PermissionError("khong duoc ghi")

        errors = store.upsert_group([good[0], bad, good[1]], check=check)
        self.assertIsInstance(errors[0], PermissionError)
        self.assertIsInstance(errors[1], ValueError)
        self.assertIsNone(errors[2])
        self.assertEqual(store.list_keys(), ["b"])
        with self.assertRaises(ValueError):
            store.upsert_group(self.records(["x", "x"]))
        self.assertEqual(store.upsert_group([]), [])

    def test_reads_do_not_wait_for_the_disk_and_see_only_synced_records(self):
        store = self.open("s")
        store.upsert(*self.records(["old"])[0])
        reached, release = threading.Event(), threading.Event()
        real = journal.sync_file

        def slow(descriptor):
            reached.set()
            release.wait(10)
            real(descriptor)

        with mock.patch("syngraph.journal.sync_file", slow):
            writer = threading.Thread(target=store.upsert_group, args=(self.records(["new"]),))
            writer.start()
            self.assertTrue(reached.wait(10))
            found = []
            reader = threading.Thread(target=lambda: found.append(store.list_keys()))
            reader.start()
            reader.join(5)
            self.assertEqual(found, [["old"]])          # doc xong khi dia chua xong
            deleter = threading.Thread(target=store.delete, args=("old",))
            deleter.start()
            deleter.join(0.2)
            self.assertTrue(deleter.is_alive())         # thao tac ghi khac phai cho nhom xong
            release.set()
            writer.join(10)
            deleter.join(10)
        self.assertEqual(store.list_keys(), ["new"])

    def test_failed_sync_reports_every_record_and_stops_the_store(self):
        store = self.open("s")
        with mock.patch("syngraph.journal.sync_file", side_effect=OSError("dia hong")):
            with self.assertRaises(OSError):
                store.upsert_group(self.records(["a", "b"]))
        with self.assertRaises(StoreFailed):
            store.list_keys()

    def test_group_checkpoints_after_all_records(self):
        store = self.open("s", checkpoint_operations=3)
        store.upsert_group(self.records([f"r{i}" for i in range(8)]))
        self.assertEqual(store._pending, 0)
        store.upsert_group(self.records(["r0", "r1"], first=50))
        want = self.state(store)
        store._release()
        again = DurableStore(store.directory, CONFIG, DIM, crash_writer.K)
        self.addCleanup(again.close)
        self.assertEqual(self.state(again)[:2], want[:2])
        self.assertEqual(len(again), 8)


DIM3 = {"data": "data", "dim": 3, "k": 4, "relations": [["effect", "cause"]], "threshold": 0.7,
        "hop_decay": 0.5, "max_hops": 3, "beam": 4, "per_node_limit": 4, "max_results": 10,
        "port": 0}


class ServerGroupingTest(unittest.TestCase):
    compute = "cpu"

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        path = os.path.join(self.folder.name, "config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({**DIM3, "compute": self.compute}, f)
        users = [{"role": "write", "token_env": "SCOPED_TOKEN",
                  "where": {"team": "a"}}]
        settings = {**read_settings(path), "users": users}
        with mock.patch.dict(os.environ, {"SCOPED_TOKEN": "scoped-token"}):
            self.server = Server(settings, "admin-token")
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.service = self.server.service
        self.store = self.service.store

    def call(self, method, path, body=None, token="admin-token"):
        connection = http.client.HTTPConnection(*self.server.server_address[:2], timeout=30)
        try:
            connection.request(method, path, None if body is None else json.dumps(body),
                               {"Authorization": f"Bearer {token}"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def together(self, pool, queue, requests):
        """Giu luong 'pool' ban, gui het cac yeu cau, doi chung xep hang du, roi tha."""
        release = threading.Event()
        blocker = pool.submit(release.wait, 20)
        replies = [None] * len(requests)

        def send(i):
            replies[i] = self.call(*requests[i])

        threads = [threading.Thread(target=send, args=(i,)) for i in range(len(requests))]
        for thread in threads:
            thread.start()
        try:
            wait_until(lambda: len(queue()) == len(requests))
        finally:
            release.set()
        for thread in threads:
            thread.join(30)
        blocker.result()
        return replies

    def fill(self, n=12):
        rng = np.random.default_rng(0)
        for i in range(n):
            vector = rng.standard_normal(3).astype(np.float32)
            vector /= np.linalg.norm(vector)
            status, _ = self.call("PUT", f"/records/k{i}", {
                "vectors": {"cause": vector.tolist()}, "attributes": {"team": "ab"[i % 2]}})
            self.assertEqual(status, 200)

    def queries(self):
        search = {"field": "cause", "limit": 5, "min_score": 0.1}
        same = [("POST", "/search", {**search, "vector": v})
                for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [0.6, 0.8, 0])]
        return same + [
            ("POST", "/search", {**search, "vector": [1, 0, 0], "limit": 1}),     # nhom khac
            ("POST", "/search", {**search, "vector": [1, 0, 0]}, "scoped-token"),  # pham vi khac
            ("POST", "/search", {**search, "vector": [2, 0, 0]}),                  # sai do dai
            ("POST", "/search", {**search, "vector": [1, 0]}),                     # sai so chieu
        ]

    def check_grouped_searches(self, exact):
        self.fill()
        requests = self.queries()
        alone = [self.call(*request) for request in requests]
        compute = self.store.compute
        calls = []

        def counted(fields, name, queries, used, floor, limit, real=compute.search):
            calls.append(len(queries))
            return real(fields, name, queries, used, floor, limit)

        with mock.patch.object(compute, "search", counted):
            replies = self.together(self.service._worker, lambda: self.service._searches, requests)
        self.assertEqual([status for status, _ in replies], [200] * 6 + [400] * 2)
        if exact:
            self.assertEqual(replies, alone)
        else:           # CPU tinh ca lo lam tron khac: chi dung de dem luot
            for (_, got), (_, want) in zip(replies[:6], alone[:6]):
                self.assertEqual([k for k, _ in got["results"]], [k for k, _ in want["results"]])
        return calls

    def test_concurrent_searches_with_the_same_filter_are_scored_together(self):
        with mock.patch.object(self.store.compute, "batch_bit_exact", True):
            calls = self.check_grouped_searches(exact=False)
        # Bon cau cung bo loc di mot luot; cau sai tra loi rieng, khong lam hong luot cua nguoi khac.
        self.assertEqual(sorted(calls), [1, 1, 4])

    def test_searches_are_grouped_only_when_the_compute_keeps_bits(self):
        self.fill()
        requests = self.queries()[:4]
        with mock.patch.object(self.store, "search_many", side_effect=AssertionError) as many:
            replies = self.together(self.service._worker, lambda: range(
                self.service._worker._work_queue.qsize()), requests)
        self.assertEqual(many.call_count, 0)
        self.assertEqual([status for status, _ in replies], [200] * 4)

    def test_waiting_searches_take_one_place_in_the_store_queue(self):
        """Moi dot cau tim chi chiem mot cho trong hang luong kho, nen luot ghi den sau chi doi
        toi da mot dot (truoc day moi cau mot cho: ghi bi doi rat lau khi nhieu nguoi tim).
        Dot qua SEARCH_LIMIT thi phan con lai xep ra cuoi hang, khong bi bo quen."""
        self.fill()
        search = {"field": "cause", "limit": 3, "min_score": 0.1}
        requests = [("POST", "/search", {**search, "vector": [0.6, 0.8, 0] if i % 2 else [0, 0.8, 0.6]})
                    for i in range(5)]
        alone = [self.call(*request) for request in requests]
        queue = self.service._worker._work_queue
        with mock.patch.object(self.store.compute, "batch_bit_exact", True), \
                mock.patch("server.app.SEARCH_LIMIT", 2):
            sizes = []
            replies = self.together(self.service._worker, lambda: (
                sizes.append(queue.qsize()), self.service._searches)[1], requests)
        self.assertEqual(sizes[-1], 1)          # 5 cau dang doi, chi mot viec trong hang
        self.assertEqual([status for status, _ in replies], [200] * 5)
        for (_, got), (_, want) in zip(replies, alone):
            self.assertEqual([k for k, _ in got["results"]], [k for k, _ in want["results"]])
        self.assertFalse(self.service._draining)
        self.assertEqual(self.call(*requests[0])[0], 200)       # dot sau van duoc xep viec

    def test_concurrent_single_writes_share_one_sync(self):
        self.fill(4)
        put = [("PUT", f"/records/n{i}", {"vectors": {"cause": [1, 0, 0]}}) for i in range(5)]
        put += [("PUT", "/records/bad", {"vectors": {"cause": [2, 0, 0]}}),
                ("PUT", "/records/k1", {"vectors": {"cause": [1, 0, 0]}}, "scoped-token"),
                ("PUT", "/records/mine", {"vectors": {"cause": [0, 1, 0]},
                                          "attributes": {"team": "a"}}, "scoped-token")]
        with mock.patch("syngraph.journal.sync_file", wraps=journal.sync_file) as sync:
            replies = self.together(self.service._writer, lambda: self.service._puts, put)
        self.assertEqual([status for status, _ in replies], [200] * 5 + [400, 403, 200])
        self.assertEqual(sync.call_count, 1)
        self.assertEqual(self.call("GET", "/health")[1]["records"], 10)

    def test_single_writes_report_their_wait_and_group_in_server_timing(self):
        connection = http.client.HTTPConnection(*self.server.server_address[:2], timeout=30)
        self.addCleanup(connection.close)
        connection.request("PUT", "/records/w", json.dumps({"vectors": {"cause": [1, 0, 0]}}),
                           {"Authorization": "Bearer admin-token"})
        response = connection.getresponse()
        response.read()
        self.assertEqual(response.status, 200)
        parts = dict(part.strip().split(";", 1)
                     for part in response.getheader("Server-Timing").split(","))
        self.assertEqual(parts["group"], "desc=1")
        self.assertGreater(float(parts["work"].split("=")[1]), 0)       # ep dia + ap vao kho

    def test_writes_to_the_same_key_keep_their_order(self):
        put = [("PUT", "/records/same", {"vectors": {"cause": [1, 0, 0]}}),
               ("PUT", "/records/same", {"vectors": {"cause": [0, 1, 0]}}),
               ("PUT", "/records/other", {"vectors": {"cause": [0, 0, 1]}})]
        replies = self.together(self.service._writer, lambda: self.service._puts, put)
        self.assertEqual([status for status, _ in replies], [200] * 3)
        self.assertEqual(self.call("GET", "/health")[1]["records"], 2)


@unittest.skipUnless(CARD, "can card NVIDIA va SYNBIT_PATH")
class CardServerGroupingTest(ServerGroupingTest):
    compute = "cuda"

    def test_concurrent_searches_with_the_same_filter_are_scored_together(self):
        calls = self.check_grouped_searches(exact=True)     # tren card: giong het tung bit
        self.assertEqual(sorted(calls), [1, 1, 4])

    def test_searches_are_grouped_only_when_the_compute_keeps_bits(self):
        self.skipTest("card giu dung bit: luon gom")


if __name__ == "__main__":
    unittest.main()
