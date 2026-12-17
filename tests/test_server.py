"""May chu: chay that tren 127.0.0.1, goi qua HTTP."""
import http.client
import json
import os
import socket
import tempfile
import threading
import unittest
from urllib.parse import quote

from support import ROOT  # noqa: F401  (dua bench/ vao duong dan)

from server.app import Server, chain_config, read_settings

BASE = {"data": "data", "dim": 3, "k": 4, "relations": [["effect", "cause"]], "threshold": 0.7,
        "hop_decay": 0.5, "max_hops": 3, "beam": 4, "per_node_limit": 4, "max_results": 10,
        "port": 0, "max_body_bytes": 4096}
X, Y, Z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
TOKEN = "test-token"


class ServerTest(unittest.TestCase):
    compute = "cpu"

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.server = None
        self.addCleanup(self.stop)
        self.start()

    def settings(self, **changes):
        path = os.path.join(self.folder.name, "config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({**BASE, "compute": self.compute, **changes}, f)
        return read_settings(path)

    def start(self, token=TOKEN):
        self.server = Server(self.settings(), token)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    def call(self, method, path, body=None, token=TOKEN, raw=None, headers=None):
        connection = http.client.HTTPConnection(*self.server.server_address[:2], timeout=30)
        try:
            data = raw if raw is not None else (None if body is None else json.dumps(body))
            sent = {"Authorization": f"Bearer {token}"} if token else {}
            connection.request(method, path, data, {**sent, **(headers or {})})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def fill(self):
        for key, vectors in (("rain", {"effect": X}), ("wet floor/1", {"cause": X, "effect": Y}),
                             ("trượt", {"cause": Y, "effect": Z})):
            status, reply = self.call("PUT", "/records/" + quote(key, safe=""), {"vectors": vectors})
            self.assertEqual((status, reply), (200, {"stored": key}))

    def test_write_search_expand_and_restart(self):
        self.fill()
        for _ in range(2):
            health = self.call("GET", "/health")[1]
            self.assertEqual((health["status"], health["records"]), ("ok", 3))
            status, reply = self.call("POST", "/expand", {"seeds": {"rain": 1.0}})
            self.assertEqual((status, reply["results"]), (200, [["wet floor/1", 0.5], ["trượt", 0.25]]))
            status, reply = self.call("POST", "/search", {"field": "cause", "vector": X, "limit": 5})
            self.assertEqual((status, reply["results"]), (200, [["wet floor/1", 1.0]]))
            self.stop()
            self.start()
        self.assertEqual(self.call("POST", "/checkpoint", {})[0], 200)
        self.assertEqual(self.call("DELETE", "/records/rain")[0], 200)
        self.assertEqual(self.call("DELETE", "/records/rain")[0], 404)
        self.assertEqual(self.call("GET", "/health")[1]["records"], 2)

    def test_token(self):
        for token in (None, "wrong", TOKEN + "x"):
            self.assertEqual(self.call("GET", "/health", token=token)[0], 401)
            self.assertEqual(self.call("PUT", "/records/k", {"vectors": {}}, token=token)[0], 401)
        self.assertEqual(self.call("GET", "/health")[1]["records"], 0)

    def test_batch_write_validate_update_and_restart(self):
        records = [{"key": "rain", "vectors": {"effect": X}},
                   {"key": "wet", "vectors": {"cause": X}}]
        self.assertEqual(self.call("POST", "/records/batch", {"records": records}),
                         (200, {"stored": 2}))
        for bad in ([records[0], records[0]], [records[0], {"key": "bad", "vectors": {"cause": [0]}}],
                    [None], [{"key": 3, "vectors": {}}], [{**records[0], "extra": 1}]):
            self.assertEqual(self.call("POST", "/records/batch", {"records": bad})[0], 400)
        self.assertEqual(self.call("POST", "/records/batch", {"records": []}), (200, {"stored": 0}))
        self.assertEqual(self.call("POST", "/records/batch", {"records": records}, token=None)[0], 401)
        self.assertEqual(self.call("POST", "/expand", {"seeds": {"rain": 1}})[1]["results"],
                         [["wet", 0.5]])
        self.assertEqual(self.call("POST", "/records/batch", {"records": [
            {"key": "wet", "vectors": {"cause": Y}}]})[0], 200)
        self.stop()
        self.start()
        self.assertEqual(self.call("GET", "/health")[1]["records"], 2)
        self.assertEqual(self.call("POST", "/expand", {"seeds": {"rain": 1}})[1]["results"], [])
        self.stop()
        with self.assertRaises(ValueError):
            Server(self.settings(host="0.0.0.0"), None)
        self.start(token=None)
        self.assertEqual(self.call("GET", "/health", token=None)[0], 200)

    def test_attributes_filters_and_batches(self):
        self.fill()
        owner = {"owner": "an"}
        self.assertEqual(self.call("PUT", "/records/" + quote("trượt", safe="") + "/attributes",
                                   {"attributes": owner}), (200, {"stored": "trượt"}))
        self.assertEqual(self.call("POST", "/records/batch", {"records": [
            {"key": "rain", "vectors": {"effect": X}, "attributes": {"owner": "binh"}}]})[0], 200)
        self.assertEqual(self.call("PUT", "/records/" + quote("wet floor/1", safe=""), {
            "vectors": {"cause": X, "effect": Y}, "attributes": owner})[0], 200)
        expand = {"seeds": {"rain": 1.0}, "where": {"owner": ["an"]}}
        expected = [["wet floor/1", 0.5], ["trượt", 0.25]]
        for _ in range(2):
            self.assertEqual(self.call("GET", "/records/rain/attributes"),
                             (200, {"attributes": {"owner": "binh"}}))
            self.assertEqual(self.call("POST", "/expand", expand)[1]["results"], expected)
            self.assertEqual(self.call("POST", "/expand", {**expand, "where": {"owner": "binh"}})
                             [1]["results"], [])
            status, reply = self.call("POST", "/expand/batch", {
                "seed_sets": [{"rain": 1.0}, {"wet floor/1": 1.0}], "where": {"owner": "an"}})
            self.assertEqual((status, reply["results"]), (200, [expected, [["trượt", 0.5]]]))
            for fast in (False, True):
                status, reply = self.call("POST", "/search/batch", {
                    "vectors": [X, Y], "field": "cause", "limit": 5, "fast": fast,
                    "where": {"owner": "an"}})
                self.assertEqual(status, 200)
                self.assertEqual([[key for key, _ in hits] for hits in reply["results"]],
                                 [["wet floor/1"], ["trượt"]])
            status, reply = self.call("POST", "/search", {
                "vector": X, "field": "cause", "limit": 5, "where": {"owner": "an"},
                "selective": True})
            self.assertEqual((status, [key for key, _ in reply["results"]]),
                             (200, ["wet floor/1"]))
            self.assertEqual(self.call("POST", "/search", {
                "vector": X, "field": "cause", "limit": 5, "where": {"owner": "binh"}})[1],
                {"results": []})
            self.stop()
            self.start()
        self.assertEqual(self.call("PUT", "/records/rain", {"vectors": {"effect": Y}})[0], 200)
        self.assertEqual(self.call("GET", "/records/rain/attributes")[1],
                         {"attributes": {"owner": "binh"}}, "PUT without attributes keeps them")
        cases = [
            (404, "GET", "/records/nobody/attributes", None),
            (404, "PUT", "/records/nobody/attributes", {"attributes": {}}),
            (400, "PUT", "/records/rain/attributes", {"attributes": {"owner": 1.5}}),
            (400, "PUT", "/records/rain/attributes", {"attributes": ["owner"]}),
            (400, "POST", "/expand", {"seeds": {"rain": 1}, "where": {"owner": True}}),
            (400, "POST", "/expand", {"seeds": {"rain": 1}, "where": ["owner"]}),
            (400, "POST", "/expand/batch", {"seed_sets": [{"rain": "1"}]}),
            (400, "POST", "/expand/batch", {"seed_sets": {"rain": 1}}),
            (404, "POST", "/expand/batch", {"seed_sets": [{"rain": 1}, {"nobody": 1}]}),
            (400, "POST", "/search/batch", {"vectors": X, "field": "cause", "limit": 1}),
            (400, "POST", "/search/batch", {"vectors": [X], "field": "cause", "limit": 1,
                                            "fast": "yes"}),
            (400, "POST", "/search", {"vector": X, "field": "cause", "limit": 1,
                                      "selective": "yes"}),
            (400, "POST", "/records/batch", {"records": [
                {"key": "rain", "vectors": {"effect": X}, "attributes": "binh"}]}),
        ]
        for status, method, path, body in cases:
            with self.subTest(path=path, body=body):
                self.assertEqual(self.call(method, path, body)[0], status)
        self.assertEqual(self.call("GET", "/records/rain/attributes")[1],
                         {"attributes": {"owner": "binh"}})
        self.assertEqual(self.call("POST", "/expand/batch", {"seed_sets": []}),
                         (200, {"results": []}))

    def test_links_paths_and_records(self):
        self.fill()
        links = [{"source": "trượt", "target": "rain", "type": "after", "weight": 0.5}]
        self.assertEqual(self.call("POST", "/links", {"links": links}), (200, {"stored": 1}))
        self.assertEqual(self.call("GET", "/records/rain/links"), (200, {"links": links}))
        status, reply = self.call("POST", "/expand",
                                  {"seeds": {"trượt": 1.0}, "paths": True, "relations": []})
        self.assertEqual(status, 200)
        self.assertEqual(reply["results"][0], ["rain", 0.25, [
            {"from": "trượt", "to": "rain", "strength": 0.5, "direction": "out", "link": "after"}]])
        self.assertEqual(self.call("POST", "/expand", {
            "seeds": {"rain": 1.0}, "direction": "in", "links": ["after"], "relations": [],
            "max_hops": 1})[1]["results"], [["trượt", 0.25]])
        status, reply = self.call("POST", "/expand/batch", {
            "seed_sets": [{"rain": 1.0}], "relations": [["effect", "cause"]], "links": [],
            "min_strength": 0.9, "paths": True})
        self.assertEqual([[hit[0] for hit in hits] for hits in reply["results"]],
                         [["wet floor/1", "trượt"]])
        self.assertEqual(self.call("GET", "/records/" + quote("wet floor/1", safe="")), (200, {
            "key": "wet floor/1", "attributes": {}, "vectors": {"cause": X, "effect": Y}}))
        self.assertEqual(self.call("POST", "/records/list", {"limit": 2}),
                         (200, {"keys": ["rain", "trượt"], "next": "trượt"}))
        self.assertEqual(self.call("POST", "/records/list", {"limit": 2, "after": "trượt"}),
                         (200, {"keys": ["wet floor/1"], "next": None}))
        cases = [
            (404, "GET", "/records/nobody", None),
            (404, "GET", "/records/nobody/links", None),
            (404, "POST", "/links", {"links": [{"source": "rain", "target": "no", "type": "x"}]}),
            (400, "POST", "/links", {"links": [{"source": "rain", "target": "rain", "type": "x"}]}),
            (400, "POST", "/links", {"links": [{**links[0], "weight": 2}]}),
            (400, "POST", "/links", {"links": [{**links[0], "extra": 1}]}),
            (400, "POST", "/links", {"links": ["rain"]}),
            (404, "DELETE", "/links", {"source": "rain", "target": "trượt", "type": "after"}),
            (400, "DELETE", "/links", {}),
            (400, "POST", "/records/list", {"limit": 0}),
            (400, "POST", "/records/list", {"limit": 10001}),
            (400, "POST", "/expand", {"seeds": {"rain": 1}, "max_hops": 0}),
            (400, "POST", "/expand", {"seeds": {"rain": 1}, "paths": "yes"}),
            (400, "POST", "/expand", {"seeds": {"rain": 1}, "relations": [["cause", "effect"]]}),
            (400, "POST", "/expand", {"seeds": {"rain": 1}, "relations": ["effect"]}),
            (400, "POST", "/expand", {"seeds": {"rain": 1}, "links": [1]}),
            (400, "POST", "/expand", {"seeds": {"rain": 1}, "direction": "sideways"}),
        ]
        for status, method, path, body in cases:
            with self.subTest(path=path, body=body):
                self.assertEqual(self.call(method, path, body)[0], status)
        self.stop()
        self.start()
        self.assertEqual(self.call("GET", "/records/rain/links")[1], {"links": links})
        self.assertEqual(self.call("DELETE", "/links", {
            "source": "trượt", "target": "rain", "type": "after"}), (200, {"deleted": True}))
        self.assertEqual(self.call("GET", "/records/rain/links")[1], {"links": []})

    def test_approximate_search_is_asked_for_by_the_request(self):
        self.fill()
        search = {"field": "cause", "vector": X, "limit": 5}
        self.assertEqual(self.call("POST", "/search", {**search, "probes": 2})[0], 400,
                         "no index built")
        self.assertEqual(self.call("POST", "/index", {"field": "cause"})[1]["indexed"], 2)
        self.assertEqual(self.call("POST", "/search", {**search, "probes": 8})[1],
                         self.call("POST", "/search", search)[1])
        for bad in ({**search, "probes": 0}, {**search, "probes": "2"}):
            self.assertEqual(self.call("POST", "/search", bad)[0], 400)
        self.assertEqual(self.call("POST", "/index", {"field": "nope"})[0], 400)
        self.stop()
        self.server = Server(self.settings(search_index={"fields": ["cause"], "probes": 4}), TOKEN)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.assertEqual(self.call("POST", "/search", {**search, "probes": 4})[1]["results"],
                         [["wet floor/1", 1.0]])
        for wrong in ({"fields": "cause"}, {"fields": [], "surprise": 1}, {"probes": 2},
                      {"fields": [], "probes": 0}):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                self.settings(search_index=wrong)

    def test_backup_goes_only_into_the_configured_folder(self):
        self.fill()
        self.assertEqual(self.call("POST", "/backup", {"name": "b1"})[0], 404, "off by default")
        self.stop()
        self.server = Server(self.settings(backup_dir="backups"), TOKEN)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        for name in ("", ".", "..", "../x", "a/b", "a\\b", "C:x"):
            with self.subTest(name=name):
                self.assertEqual(self.call("POST", "/backup", {"name": name})[0], 400)
        self.assertEqual(self.call("POST", "/backup", {"name": "b1"}), (200, {"backup": "b1"}))
        self.assertEqual(self.call("POST", "/backup", {"name": "b1"})[0], 400, "never overwrites")
        self.stop()
        with open(os.path.join(self.folder.name, "copy.json"), "w", encoding="utf-8") as f:
            json.dump({**BASE, "compute": self.compute, "data": "backups/b1"}, f)
        self.server = Server(read_settings(os.path.join(self.folder.name, "copy.json")), TOKEN)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.assertEqual(self.call("POST", "/expand", {"seeds": {"rain": 1.0}})[1]["results"],
                         [["wet floor/1", 0.5], ["trượt", 0.25]])

    def test_bad_requests_change_nothing(self):
        self.fill()
        cases = [
            (400, "PUT", "/records/k", {"vectors": {"cause": [2, 0, 0]}}),
            (400, "PUT", "/records/k", {"vectors": {"cause": [float("nan"), 0, 0]}}),
            (400, "PUT", "/records/k", {"vectors": {"cause": {"x": 1}}}),
            (400, "PUT", "/records/k", {"vectors": [X]}),
            (400, "PUT", "/records/k", {}),
            (400, "PUT", "/records/bad%00key", {"vectors": {}}),
            (400, "PUT", "/records/%ff", {"vectors": {}}),
            (400, "POST", "/search", {"field": "nope", "vector": X, "limit": 1}),
            (400, "POST", "/search", {"field": "cause", "vector": X, "limit": True}),
            (400, "POST", "/search", {"field": "cause", "vector": X, "limit": 1, "min_score": "1"}),
            (400, "POST", "/expand", {"seeds": {"rain": "1"}}),
            (400, "POST", "/expand", {"seeds": {"rain": 10 ** 400}}),
            (400, "POST", "/expand", {"seeds": {"rain": 1}, "allowed_keys": [1]}),
            (404, "POST", "/expand", {"seeds": {"nobody": 1}}),
            (404, "POST", "/nothing", {}),
            (404, "PUT", "/records/", {"vectors": {}}),
        ]
        for status, method, path, body in cases:
            with self.subTest(path=path, body=body):
                self.assertEqual(self.call(method, path, body)[0], status)
        for raw in ("{", "[1]", "\"x\"", "[" * 3000):
            self.assertEqual(self.call("POST", "/expand", raw=raw)[0], 400)
        self.assertEqual(self.call("GET", "/health")[1]["records"], 3)

    def test_body_limits(self):
        for length, status in (("999999", 413), ("abc", 400), (None, 411)):
            connection = http.client.HTTPConnection(*self.server.server_address[:2], timeout=30)
            try:
                connection.putrequest("POST", "/search")
                connection.putheader("Authorization", f"Bearer {TOKEN}")
                if length is not None:
                    connection.putheader("Content-Length", length)
                connection.endheaders()
                self.assertEqual(connection.getresponse().status, status)
            finally:
                connection.close()

    def raw_exchange(self, request, wait=5):
        """Gui nguyen byte, tra ve moi thu server tra truoc khi dong hoac het 'wait' giay."""
        with socket.create_connection(self.server.server_address[:2], timeout=wait) as sock:
            sock.sendall(request)
            received = b""
            try:
                while chunk := sock.recv(4096):
                    received += chunk
            except TimeoutError:
                pass
            return received

    def test_unreadable_body_closes_the_connection(self):
        """Do dai khong hop le: tra 400 roi dong, khong doc phan sau nhu mot yeu cau moi."""
        auth = f"Authorization: Bearer {TOKEN}\r\n".encode()
        for length in (b"\xb2", b"9" * 5000, b"-1"):
            reply = self.raw_exchange(b"POST /search HTTP/1.1\r\nHost: x\r\n" + auth
                                      + b"Content-Length: " + length + b"\r\n\r\n{}"
                                      + b"GET /health HTTP/1.1\r\nHost: x\r\n" + auth + b"\r\n")
            self.assertEqual(reply.count(b"HTTP/1.1 "), 1, reply)
            self.assertIn(b"400", reply.split(b"\r\n")[0])

    def test_token_is_checked_before_the_body_is_read(self):
        status, reply = self.call("POST", "/search", raw="x" * 4000, token=None)
        self.assertEqual(status, 401, reply)

    def test_slow_body_gets_a_timeout_reply(self):
        self.stop()
        self.server = Server(self.settings(request_timeout=1), TOKEN)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        reply = self.raw_exchange(
            b"POST /search HTTP/1.1\r\nHost: x\r\n"
            + f"Authorization: Bearer {TOKEN}\r\n".encode() + b"Content-Length: 50\r\n\r\n{}")
        self.assertIn(b" 408 ", reply.split(b"\r\n")[0] + b" ")

    def test_header_lines_and_connection_reuse(self):
        ask = f"GET /health HTTP/1.1\r\nauthorization: Bearer {TOKEN}\r\n".encode()
        reply = self.raw_exchange(ask + b"\r\n" + ask + b"CONNECTION: Close\r\n\r\n" + ask + b"\r\n")
        self.assertEqual(reply.count(b"HTTP/1.1 200 "), 2, reply)
        old = ask.replace(b"HTTP/1.1", b"HTTP/1.0") + b"\r\n"
        self.assertEqual(self.raw_exchange(old + old).count(b"HTTP/1.1 200 "), 1)
        body = b'{"seeds": {}}'
        head = (ask.replace(b"GET /health", b"POST /expand") + b"Expect: 100-continue\r\n"
                + b"Connection: close\r\nContent-Length: %d\r\n\r\n" % len(body))
        reply = self.raw_exchange(head + body)
        self.assertTrue(reply.startswith(b"HTTP/1.1 100 "), reply)
        self.assertIn(b"HTTP/1.1 200 ", reply)

    def test_bad_header_lines_are_refused(self):
        for lines, status in ((b"no colon\r\n", 400), (b"Host : x\r\n", 400),
                              (b"Host: x\r\n folded\r\n", 400),
                              (b"Content-Length: 2\r\nContent-Length: 3\r\n", 400),
                              (b"X: y\r\n" * 101, 431), (b"X: " + b"y" * 70000 + b"\r\n", 431)):
            reply = self.raw_exchange(b"GET /health HTTP/1.1\r\n" + lines + b"\r\n")
            self.assertTrue(reply.startswith(b"HTTP/1.1 %d " % status), (lines[:40], reply[:80]))
        for line, status in ((b"GET /health HTTP/2.0", 505), (b"GET /health", 400)):
            self.assertIn(b"%d" % status, self.raw_exchange(line + b"\r\n\r\n"))

    def test_access_log_is_off_unless_asked_for_but_errors_are_logged(self):
        with self.assertLogs("syngraph.server", "INFO") as logs:
            self.call("GET", "/health")
            self.call("GET", "/nowhere")
        self.assertEqual(len(logs.output), 1, logs.output)
        self.assertIn("/nowhere", logs.output[0])
        self.stop()
        self.server = Server(self.settings(access_log=True), TOKEN)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        with self.assertLogs("syngraph.server", "INFO") as logs:
            self.call("GET", "/health")
        self.assertIn("/health", logs.output[0])

    def test_concurrent_requests(self):
        errors = []

        def work(number):
            for i in range(20):
                key = f"c{number}-{i}"
                if self.call("PUT", f"/records/{key}", {"vectors": {"cause": X, "effect": X}})[0] != 200 \
                        or self.call("POST", "/expand", {"seeds": {key: 1.0}})[0] != 200:
                    errors.append(key)

        threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(self.call("GET", "/health")[1]["records"], 120)

    def test_text_parts_hybrid_and_communities(self):
        self.fill()
        self.assertEqual(self.call("PUT", "/records/rain/text", {"text": "heavy rain"}),
                         (200, {"stored": "rain"}))
        self.assertEqual(self.call("POST", "/texts", {"records": [
            {"key": "wet floor/1", "text": "floor is wet after rain"}]}), (200, {"stored": 1}))
        self.assertEqual(self.call("PUT", "/records/wet%20floor%2F1/parts",
                                   {"parts": [X, Y]})[0], 200)
        self.assertEqual(self.call("POST", "/parts", {"records": [
            {"key": "rain", "parts": [Z]}]}), (200, {"stored": 1}))
        for _ in range(2):
            self.assertEqual(self.call("GET", "/records/rain")[1]["text"], "heavy rain")
            self.assertEqual(self.call("GET", "/records/rain")[1]["part_count"], 1)
            self.assertEqual(self.call("GET", "/records/rain/parts")[1], {"parts": [Z]})
            reply = self.call("POST", "/search/parts", {"vectors": [X, Y], "limit": 5})[1]
            self.assertEqual(reply["results"], [["wet floor/1", 2.0], ["rain", 0.0]])
            status, reply = self.call("POST", "/search/hybrid", {
                "text": "rain", "vectors": {"cause": X}, "limit": 5, "diversity": 0.3,
                "diversity_field": "cause"})
            self.assertEqual(status, 200, reply)
            self.assertEqual({key for key, _ in reply["results"]}, {"rain", "wet floor/1"})
            status, reply = self.call("POST", "/graph/communities", {"sample": 10})
            self.assertEqual((status, sum(reply["sizes"])), (200, 3), reply)
            self.stop()
            self.start()
        for path, body in (("/search/hybrid", {"limit": 3}), ("/search/hybrid", {"text": "a"}),
                           ("/search/hybrid", {"text": "a", "limit": 3, "weights": {"cause": "x"}}),
                           ("/search/parts", {"vectors": [], "limit": 3}),
                           ("/search/parts", {"vectors": [[1, 0]], "limit": 3}),
                           ("/texts", {"records": [{"key": "rain"}]}),
                           ("/parts", {"records": [{"key": "rain", "parts": [[2, 0, 0]]}]}),
                           ("/graph/communities", {"sample": -1}),
                           ("/graph/communities", {"resolution": 0})):
            self.assertEqual(self.call("POST", path, body)[0], 400, (path, body))
        self.assertEqual(self.call("PUT", "/records/zz/text", {"text": "a"})[0], 404)
        self.assertEqual(self.call("POST", "/parts", {"records": [
            {"key": "rain", "parts": None}]})[0], 200)
        self.assertEqual(self.call("GET", "/records/rain/parts")[1], {"parts": []})

    def test_concurrent_hybrid_and_parts_are_grouped_with_the_same_answers(self):
        self.fill()
        self.call("POST", "/texts", {"records": [{"key": "rain", "text": "heavy rain"},
                                                 {"key": "wet floor/1", "text": "wet rain floor"}]})
        self.call("POST", "/parts", {"records": [{"key": "rain", "parts": [Z, X]},
                                                 {"key": "wet floor/1", "parts": [X, Y]}]})
        asks = [("/search/hybrid", {"text": "rain", "vectors": {"cause": X}, "limit": 3}),
                ("/search/hybrid", {"text": "floor", "limit": 3}),
                ("/search/hybrid", {"parts": [Y], "vectors": {"effect": Z}, "limit": 3}),
                ("/search/hybrid", {"vectors": {"cause": [1, 0]}, "limit": 3}),     # loi rieng
                ("/search/parts", {"vectors": [X, Y], "limit": 5}),
                ("/search/parts", {"vectors": [Z], "limit": 5})] * 4
        alone = [self.call("POST", path, body) for path, body in asks]
        self.assertEqual([status for status, _ in alone[:6]], [200, 200, 200, 400, 200, 200])
        together = [None] * len(asks)

        def ask(i):
            together[i] = self.call("POST", *asks[i])
        threads = [threading.Thread(target=ask, args=(i,)) for i in range(len(asks))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(together, alone)

    def test_search_then_walk_in_one_call(self):
        self.fill()
        ask = {"field": "cause", "vector": X, "limit": 5, "paths": True}
        status, reply = self.call("POST", "/search/graph", ask)
        self.assertEqual(status, 200, reply)
        found = {key: path for key, _, path in reply["results"]}
        self.assertEqual(found["wet floor/1"], [])      # hat giong: tim thay bang vector
        self.assertTrue(found["trượt"])                 # den bang duyet, co duong di
        asks = [ask, {**ask, "vector": Y}, {**ask, "vector": [1, 0]}] * 4       # cau giua loi rieng
        alone = [self.call("POST", "/search/graph", body) for body in asks]
        self.assertEqual([status for status, _ in alone[:3]], [200, 200, 400])
        together = [None] * len(asks)

        def send(i):
            together[i] = self.call("POST", "/search/graph", asks[i])
        threads = [threading.Thread(target=send, args=(i,)) for i in range(len(asks))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(together, alone)
        for bad in ({"limit": 0}, {"seeds": 0}, {"field": "none"}, {"diversity": 2}):
            self.assertEqual(self.call("POST", "/search/graph", {**ask, **bad})[0], 400, bad)

    def test_warm_up_keeps_the_data_and_can_be_switched_off(self):
        self.fill()
        self.stop()
        for warm in (True, False):
            self.server = Server(self.settings(warm=warm), TOKEN)
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
            self.assertEqual(self.call("GET", "/health")[1]["records"], 3)
            self.assertEqual(self.call("POST", "/search", {"field": "cause", "vector": X,
                                                           "limit": 1})[1]["results"][0][0],
                             "wet floor/1")
            self.stop()

    def test_example_config_is_valid(self):
        settings = read_settings(os.path.join(ROOT, "server", "config.example.json"))
        self.assertEqual(len(chain_config(settings).relations), 2)

    def test_config_is_checked(self):
        for changes in ({"compute": "abacus"}, {"surprise": 1}, {"warm": "yes"}, {"access_log": 1}):
            with self.assertRaises(ValueError):
                self.settings(**changes)
        for relations in ([], [["only one"]], "cause"):
            with self.assertRaises(ValueError):
                Server(self.settings(data="other", relations=relations), TOKEN)


class CudaServerTest(ServerTest):
    """Card do hoa gan ngu canh voi luong: kiem may chu goi dung luong."""
    compute = "cuda"

    @classmethod
    def setUpClass(cls):
        from syngraph import GpuCompute
        try:
            GpuCompute().close()
        except (ImportError, OSError, RuntimeError) as error:
            raise unittest.SkipTest(f"khong dung duoc card qua Synbit: {error}")


class MlxServerTest(ServerTest):
    compute = "mlx"

    @classmethod
    def setUpClass(cls):
        from syngraph import MlxCompute
        try:
            MlxCompute()
        except ImportError as error:
            raise unittest.SkipTest(f"khong co MLX: {error}")


if __name__ == "__main__":
    unittest.main()
