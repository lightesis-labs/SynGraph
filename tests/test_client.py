"""Bo khach chia doc cho nhieu may: ghi chi toi may chinh, doc chia vong tron, bo qua may chet."""
import os
import tempfile
import unittest
from unittest import mock

from nodes import ADMIN, X, Y, Node
from support import ROOT  # noqa: F401
from test_replica import wait_for

from syngraph.client import Cluster, Down, ServerError, is_read


class ClusterTest(unittest.TestCase):
    def setUp(self):
        environment = mock.patch.dict(os.environ, {"PRIMARY_TOKEN": ADMIN})
        environment.start()
        self.addCleanup(environment.stop)
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.primary = self.node("primary")
        self.standbys = [self.node(f"standby{i}", primary={
            "url": self.primary.url, "token_env": "PRIMARY_TOKEN", "poll_seconds": 0.02})
            for i in range(2)]
        self.urls = [node.url for node in (*self.standbys, self.primary)]   # may chinh o CUOI
        self.cluster = Cluster(self.urls, ADMIN, pause=0.2)
        self.addCleanup(self.cluster.close)

    def node(self, name, **settings):
        node = Node(os.path.join(self.folder.name, name), **settings)
        self.addCleanup(node.stop)
        return node

    def test_which_calls_are_reads(self):
        self.assertTrue(is_read("GET", "/records/a"))
        self.assertTrue(is_read("POST", "/expand"))
        self.assertTrue(is_read("POST", "/graph/path"))
        for method, path in (("PUT", "/records/a"), ("DELETE", "/records/a"), ("POST", "/links"),
                             ("POST", "/records/batch"), ("POST", "/checkpoint")):
            self.assertFalse(is_read(method, path), (method, path))

    def test_writes_find_the_primary_even_when_listed_last(self):
        self.cluster.put("/records/rain", {"vectors": {"effect": X}})
        self.assertEqual(self.primary.call("POST", "/records/list", {})[1]["keys"], ["rain"])
        wait_for(lambda: all(node.call("POST", "/records/list", {})[1]["keys"] == ["rain"]
                             for node in self.standbys))

    def test_reads_are_spread_over_every_server(self):
        self.cluster.put("/records/rain", {"vectors": {"effect": X}})
        wait_for(lambda: all(n.call("POST", "/records/list", {})[1]["keys"] == ["rain"]
                             for n in self.standbys))
        asked = []
        send = self.cluster._send

        def spy(member, method, path, body):
            asked.append(member)
            return send(member, method, path, body)
        with mock.patch.object(self.cluster, "_send", spy):
            for _ in range(6):
                self.assertEqual(self.cluster.post("/records/list")["keys"], ["rain"])
        self.assertEqual(len(set(asked)), 3)
        self.assertEqual(sorted(asked.count(member) for member in set(asked)), [2, 2, 2])

    def test_a_dead_server_is_skipped_and_a_standby_write_is_rejected(self):
        self.standbys[0].stop()
        self.cluster.put("/records/rain", {"vectors": {"effect": X}})
        wait_for(lambda: self.standbys[1].call("POST", "/records/list", {})[1]["keys"] == ["rain"])
        for _ in range(8):
            self.assertEqual(self.cluster.post("/records/list")["keys"], ["rain"])
        direct = Cluster([self.standbys[1].url], ADMIN)
        self.addCleanup(direct.close)
        with self.assertRaises(Down):          # chi co may du phong thi khong co may chinh
            direct.put("/records/x", {"vectors": {"effect": Y}})

    def test_read_after_write_goes_to_the_primary(self):
        strict = Cluster(self.urls, ADMIN, read_after_write=True)
        self.addCleanup(strict.close)
        for i in range(10):
            strict.put(f"/records/r{i}", {"vectors": {"effect": X}})
            self.assertIn(f"r{i}", strict.post("/records/list")["keys"])

    def test_errors_carry_the_status(self):
        with self.assertRaises(ServerError) as caught:
            self.cluster.get("/records/missing")
        self.assertEqual(caught.exception.status, 404)

    def test_bad_arguments(self):
        for bad in ([], ["ftp://x"], ["http://"]):
            with self.assertRaises(ValueError):
                Cluster(bad)


if __name__ == "__main__":
    unittest.main()
