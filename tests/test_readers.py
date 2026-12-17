"""Tien trinh chi doc: cung cau tra loi, vua ghi xong hoi lai van thay, tu chay lai khi chet."""
import json
import os
import time
import unittest

from server.app import Server
from test_server import TOKEN, ServerTest, X

from server import readers


class ReadersTest(ServerTest):
    """Chay lai toan bo kiem thu cua may chu voi hai tien trinh doc cung nhan ket noi."""

    def settings(self, **changes):
        return super().settings(**{"readers": 2, **changes})

    def wait_ready(self, count=2):
        deadline = time.monotonic() + 120
        while self.server.pool.status()["ready"] < count:
            self.assertLess(time.monotonic(), deadline, "readers did not start")
            time.sleep(0.05)

    def start(self, token=TOKEN):
        super().start(token)
        self.wait_ready()

    def test_config_of_readers_is_checked(self):
        for changes in ({"readers": -1}, {"readers": True}, {"readers": 1000}):
            with self.assertRaises(ValueError):
                self.settings(**changes)
        with self.assertRaises(ValueError):
            Server(self.settings(data="other", replica_buffer_bytes=0), TOKEN)

    def test_a_write_is_seen_at_once_and_readers_answer_it(self):
        self.fill()
        for turn in range(40):      # moi lan ghi: hoi ngay, qua nhieu ket noi moi
            key = f"new{turn}"
            self.assertEqual(self.call("PUT", f"/records/{key}", {"vectors": {"cause": X}})[0], 200)
            status, reply = self.call("POST", "/expand", {"seeds": {"rain": 1.0}})
            self.assertEqual(status, 200, reply)
            self.assertIn(key, [found for found, _ in reply["results"]])
            ask = {"source": "rain", "target": key, "max_depth": 1}
            status, reply = self.call("POST", "/graph/path", ask)
            self.assertEqual(status, 200, reply)
            self.assertEqual(reply["path"]["path"], ["rain", key])
            self.assertEqual(self.call("DELETE", f"/records/{key}")[0], 200)
            self.assertEqual(self.call("POST", "/graph/path", ask)[0], 404)
            self.assertNotIn(key, json.dumps(self.call("POST", "/expand",
                                                       {"seeds": {"rain": 1.0}})[1]))
        self.assertEqual(self.call("GET", "/health")[1]["readers"],
                         {"configured": 2, "ready": 2})

    def test_new_connections_take_turns_between_the_processes(self):
        self.fill()
        handle, here = self.server.service.handle, []

        def counting(method, target, *rest):
            if target == "/expand":
                here.append(target)
            return handle(method, target, *rest)

        self.server.service.handle = counting
        deadline = time.monotonic() + 60
        while True:             # ban sao con cham thi chuyen ve tien trinh chinh: cho bat kip
            here.clear()
            for _ in range(30):
                self.assertEqual(self.call("POST", "/expand", {"seeds": {"rain": 1}})[0], 200)
            if len(here) == 10:     # moi tien trinh mot phan ba
                break
            self.assertLess(time.monotonic(), deadline, f"the main process answered {len(here)}")

    def test_readers_pass_on_what_they_do_not_answer_themselves(self):
        self.fill()
        for _ in range(20):     # du nhieu de chac chan co ket noi roi vao tien trinh doc
            self.assertEqual(self.call("POST", "/search", {"field": "cause", "vector": X,
                                                           "limit": 5})[1]["results"],
                             [["wet floor/1", 1.0]])
            self.assertEqual(self.call("POST", "/expand", {"seeds": {"missing": 1}})[0], 404)
            self.assertEqual(self.call("POST", "/expand", {"seeds": {"rain": 1}}, token="bad")[0],
                             401)
            self.assertEqual(self.call("POST", "/nowhere", {})[0], 404)

    def test_a_reader_that_dies_is_started_again_and_close_leaves_nothing(self):
        self.fill()
        readers.RESTART_SECONDS, before = 0.2, readers.RESTART_SECONDS
        self.addCleanup(setattr, readers, "RESTART_SECONDS", before)
        self.stop()
        self.start()
        first = self.server.pool.processes[0]
        first.kill()
        first.join()
        deadline = time.monotonic() + 120
        while self.server.pool.processes[0] is first:
            self.assertLess(time.monotonic(), deadline, "the reader was not started again")
            time.sleep(0.05)
        self.wait_ready()
        self.assertEqual(self.call("GET", "/health")[1]["records"], 3)
        processes, folders = list(self.server.pool.processes), self.server.pool.folders
        self.stop()
        self.assertEqual([p.is_alive() for p in processes], [False, False])
        self.assertEqual([folder for folder in folders if os.path.exists(folder)], [])


del ServerTest      # khong de unittest chay lai lop goc trong tep nay


if __name__ == "__main__":
    unittest.main()
