"""May du phong: chep ban dau, keo tiep, nang len, va cac truong hop khong duoc tu y ghi de."""
import os
import shutil
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

from nodes import ADMIN, X, Y, Z, Node
from support import ROOT  # noqa: F401

from server import replica
from syngraph import ChainConfig, CorruptStore, DurableStore

CONFIG = ChainConfig(relations=(("effect", "cause"),), threshold=0.7, hop_decay=0.5, max_hops=3,
                     beam=4, per_node_limit=4, max_results=10)


def wait_for(condition, seconds=20):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.02)


class ChangesTest(unittest.TestCase):
    """Dong thao tac cua kho, khong qua mang."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)

    def open(self, name, **options):
        store = DurableStore(os.path.join(self.folder.name, name), CONFIG, 3, 4, **options)
        self.addCleanup(store.close)
        return store

    def copy(self, store, name):
        store.backup(os.path.join(self.folder.name, name))
        return self.open(name)

    def pull(self, source, target):
        status, changes = source.changes(*target.position())
        target.apply_changes(changes)
        return status

    def test_every_operation_reaches_the_copy(self):
        source = self.open("a", keep_changes_bytes=1 << 20)
        source.upsert("r", {"effect": X})
        target = self.copy(source, "b")
        source.upsert_many([("w", {"cause": X, "effect": Y}, {"team": "a"}), ("s", {"cause": Y})])
        source.upsert("r", {"effect": X, "cause": Z}, {"team": "b"})
        source.set_attributes("s", {"team": "c"})
        source.link_many([("r", "s", "next", 0.5), ("w", "r", "back")])
        source.unlink("w", "r", "back")
        source.delete("w")
        self.assertEqual(self.pull(source, target), "ok")
        self.assertEqual(target.position(), source.position())
        self.assertEqual(target.list_keys(), source.list_keys())
        for key in source.list_keys():
            self.assertEqual(target.links(key), source.links(key))
            self.assertEqual(target.get_attributes(key), source.get_attributes(key))
        self.assertEqual(target.expand({"r": 1.0}, paths=True), source.expand({"r": 1.0},
                                                                              paths=True))
        # Ban sao ben: mo lai van dung vi tri va du lieu.
        position = target.position()
        target.close()
        self.assertEqual(self.open("b").position(), position)

    def test_changes_come_in_bounded_parts(self):
        source = self.open("a", keep_changes_bytes=1 << 20)
        target = self.copy(source, "b")
        for i in range(10):
            source.upsert(f"k{i}", {"cause": X})
        status, first = source.changes(*target.position(), limit_bytes=1)
        self.assertEqual((status, len(first)), ("ok", 1))
        rounds = 0
        while target.position() != source.position():
            status, changes = source.changes(*target.position(), limit_bytes=80)
            target.apply_changes(changes)
            rounds += 1
        self.assertGreater(rounds, 2)
        self.assertEqual(len(target), 10)
        self.assertEqual(source.changes(*source.position()), ("ok", []))

    def test_a_copy_that_cannot_continue_is_told_so(self):
        source = self.open("a", keep_changes_bytes=100)
        source.upsert("r", {"cause": X})
        target = self.copy(source, "b")
        for i in range(20):
            source.upsert(f"k{i}", {"cause": Y})
        self.assertEqual(source.changes(*target.position()), ("behind", []))
        sequence, chain = source.position()
        self.assertEqual(source.changes(sequence, chain ^ 1), ("diverged", []))
        self.assertEqual(source.changes(sequence + 1, chain), ("diverged", []))
        self.assertEqual(source.changes(-1, chain)[0], "behind")

    def test_two_histories_of_the_same_length_do_not_mix(self):
        source = self.open("a", keep_changes_bytes=1 << 20)
        source.upsert("r", {"cause": X})
        target = self.copy(source, "b")
        target.upsert("only-here", {"cause": Y})        # ban sao bi ghi rieng
        source.upsert("only-there", {"cause": Z})
        source.upsert("more", {"cause": Z})
        self.assertEqual(source.changes(*target.position()), ("diverged", []))
        self.assertEqual(self.open("c").position()[0], 0)
        self.assertNotEqual(self.open("d").position()[1], self.open("e").position()[1])

    def test_out_of_order_changes_write_nothing(self):
        source = self.open("a", keep_changes_bytes=1 << 20)
        target = self.copy(source, "b")
        source.upsert("r", {"cause": X})
        source.upsert("s", {"cause": Y})
        changes = source.changes(*target.position())[1]
        for wrong in (changes[1:], changes[::-1], [b""]):
            with self.assertRaises(ValueError):
                target.apply_changes(wrong)
        self.assertEqual(len(target), 0)
        target.apply_changes(changes)                   # kho van dung duoc
        self.assertEqual(len(target), 2)

    def test_after_a_restart_recent_changes_are_still_served(self):
        source = self.open("a", keep_changes_bytes=1 << 20, checkpoint_operations=10 ** 6)
        target = self.copy(source, "b")
        source.upsert("r", {"cause": X})
        directory = os.path.join(self.folder.name, "a")
        crashed = os.path.join(self.folder.name, "crashed")
        shutil.copytree(directory, crashed, ignore=shutil.ignore_patterns("lock"))
        reopened = self.open("crashed", keep_changes_bytes=1 << 20)
        self.assertEqual(reopened.position(), source.position())
        self.assertEqual(self.pull(reopened, target), "ok")
        self.assertEqual(target.list_keys(), ["r"])


    def test_a_store_saved_before_replication_can_be_followed(self):
        old = self.open("a")
        old.upsert("r", {"cause": X})
        old.close()
        path = os.path.join(self.folder.name, "a", "snapshot.npz")
        with np.load(path) as data:
            saved = {name: data[name] for name in data.files if name != "chain"}
        np.savez(path, **saved)
        source = self.open("a", keep_changes_bytes=1 << 20)
        target = self.copy(source, "b")
        source.upsert("s", {"cause": Y})
        self.assertEqual(self.pull(source, target), "ok")
        self.assertEqual(target.list_keys(), ["r", "s"])


class StandbyTest(unittest.TestCase):
    """Hai may chu that noi voi nhau qua HTTP."""

    def setUp(self):
        environment = mock.patch.dict(os.environ, {"PRIMARY_TOKEN": ADMIN, "T_READ": "r"})
        environment.start()
        self.addCleanup(environment.stop)
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.primary = self.node("primary")
        for key, vectors in (("rain", {"effect": X}), ("wet", {"cause": X, "effect": Y})):
            self.assertEqual(self.primary.call("PUT", f"/records/{key}",
                                               {"vectors": vectors})[0], 200)

    def node(self, name, **settings):
        node = Node(os.path.join(self.folder.name, name), **settings)
        self.addCleanup(node.stop)
        return node

    def standby(self, name="standby", **settings):
        return self.node(name, primary={"url": self.primary.url, "token_env": "PRIMARY_TOKEN",
                                        "poll_seconds": 0.02}, **settings)

    def keys(self, node):
        return node.call("POST", "/records/list", {})[1]["keys"]

    def replication(self, node):
        return node.call("GET", "/health")[1]["replication"]

    def test_copy_follow_refuse_writes_and_promote(self):
        standby = self.standby(users=[{"token_env": "T_READ", "role": "read"}])
        self.assertEqual(self.keys(standby), ["rain", "wet"])
        self.primary.call("PUT", "/records/slip", {"vectors": {"cause": Y}})
        self.primary.call("POST", "/links", {"links": [
            {"source": "rain", "target": "slip", "type": "next"}]})
        self.primary.call("DELETE", "/records/wet")
        wait_for(lambda: self.keys(standby) == ["rain", "slip"]
                 and standby.call("GET", "/records/rain/links")[1]["links"])
        status = self.replication(standby)
        self.assertEqual(status["state"], "following")
        self.assertEqual(status["sequence"], status["primary_sequence"])
        self.assertEqual(standby.call("PUT", "/records/x", {"vectors": {"cause": Z}})[0], 409)
        self.assertEqual(standby.call("DELETE", "/records/rain")[0], 409)
        self.assertEqual(standby.call("POST", "/promote", token="r")[0], 403)

        self.primary.stop()
        wait_for(lambda: self.replication(standby)["state"] == "unreachable")
        self.assertEqual(self.keys(standby), ["rain", "slip"])      # van doc duoc
        self.assertEqual(standby.call("POST", "/promote")[0], 200)
        self.assertEqual(standby.call("POST", "/promote")[0], 409)
        self.assertEqual(standby.call("PUT", "/records/x", {"vectors": {"cause": Z}})[0], 200)
        self.assertNotIn("replication", standby.call("GET", "/health")[1])

        # May da nang khong tu quay lai lam du phong roi ghi de du lieu moi.
        standby.stop()
        with self.assertRaisesRegex(ValueError, "not a standby copy"):
            standby.start()

    def test_restart_keeps_serving_and_resumes(self):
        standby = self.standby()
        standby.stop()
        self.primary.call("PUT", "/records/slip", {"vectors": {"cause": Y}})
        standby.start()
        wait_for(lambda: "slip" in self.keys(standby))
        standby.stop()
        self.primary.stop()
        standby.start()                                 # may chinh tat: van mo va doc duoc
        self.assertEqual(self.keys(standby), ["rain", "slip", "wet"])
        wait_for(lambda: self.replication(standby)["state"] == "unreachable")

    def test_a_standby_left_too_far_behind_stops_and_keeps_its_data(self):
        self.primary.stop()
        self.primary = self.node("primary", replica_buffer_bytes=0)
        standby = self.standby()
        standby.stop()
        port = self.primary.server.server_address[1]
        self.primary.call("PUT", "/records/slip", {"vectors": {"cause": Y}})
        self.assertEqual(port, self.primary.server.server_address[1])
        standby.start()
        wait_for(lambda: self.replication(standby)["state"] == "behind")
        self.assertEqual(self.keys(standby), ["rain", "wet"])

    def test_first_copy_needs_the_primary_and_leaves_nothing_behind(self):
        url = self.primary.url
        self.primary.stop()
        folder = os.path.join(self.folder.name, "late")
        with self.assertRaises(OSError):
            Node(folder, primary={"url": url, "token_env": "PRIMARY_TOKEN"})
        self.assertEqual(os.listdir(folder), ["config.json"])

    def test_first_copy_with_a_different_config_is_refused_and_removed(self):
        folder = os.path.join(self.folder.name, "other")
        with self.assertRaisesRegex(ValueError, "different format, size or config"):
            Node(folder, threshold=0.8,
                 primary={"url": self.primary.url, "token_env": "PRIMARY_TOKEN"})
        self.assertEqual(os.listdir(folder), ["config.json"])
        # May chinh khong giu lai ban chup tam.
        self.assertEqual(sorted(os.listdir(os.path.join(self.folder.name, "primary"))),
                         ["config.json", "data"])

    def test_a_damaged_copy_is_refused_and_removed(self):
        fetch = replica.fetch_snapshot

        def damaged(url, token, folder):
            fetch(url, token, folder)
            vectors = os.path.join(folder, "vectors")
            with open(os.path.join(vectors, sorted(os.listdir(vectors))[0]), "r+b") as f:
                first = f.read(1)
                f.seek(0)
                f.write(bytes([first[0] ^ 0xFF]))

        folder = os.path.join(self.folder.name, "damaged")
        with mock.patch.object(replica, "fetch_snapshot", damaged):
            with self.assertRaises(CorruptStore):
                Node(folder, primary={"url": self.primary.url, "token_env": "PRIMARY_TOKEN"})
        self.assertEqual(os.listdir(folder), ["config.json"])

    def test_promote_does_not_wait_for_a_hung_primary(self):
        standby = self.standby()
        asked, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def hang(*arguments, **options):
            asked.set()
            release.wait(30)
            raise OSError("released")

        with mock.patch.object(replica, "open_url", hang):
            self.assertTrue(asked.wait(20))
            started = time.monotonic()
            self.assertEqual(standby.call("POST", "/promote")[0], 200)
            self.assertLess(time.monotonic() - started, 5)
        release.set()
        self.assertEqual(standby.call("PUT", "/records/x", {"vectors": {"cause": Z}})[0], 200)

    def test_a_standby_whose_store_failed_cannot_be_promoted(self):
        standby = self.standby()
        service = standby.server.service
        with mock.patch.object(service.store, "_replay", side_effect=OSError("disk")), \
                self.assertLogs("syngraph.server", "ERROR"):
            self.primary.call("PUT", "/records/slip", {"vectors": {"cause": Y}})
            wait_for(lambda: service.follower.state == "failed")
        self.assertEqual(standby.call("GET", "/health")[0], 503)
        self.assertEqual(standby.call("POST", "/promote")[0], 503)
        self.assertTrue(os.path.exists(os.path.join(standby.folder, "data", "replica.json")))

    def test_copy_taken_while_the_primary_is_being_written(self):
        stop, written = threading.Event(), []

        def write():
            while not stop.is_set() and len(written) < 300:
                key = f"k{len(written):03}"
                self.assertEqual(self.primary.call("PUT", f"/records/{key}",
                                                   {"vectors": {"cause": Y}})[0], 200)
                written.append(key)

        thread = threading.Thread(target=write)
        thread.start()
        try:
            wait_for(lambda: len(written) > 20)
            standby = self.standby()
        finally:
            thread.join(60)
            stop.set()
        wait_for(lambda: self.keys(standby) == self.keys(self.primary))
        self.assertEqual(self.replication(standby)["state"], "following")

    def test_bad_settings_are_rejected(self):
        for primary in ({"url": "ftp://x", "token_env": "PRIMARY_TOKEN"}, {"url": "http://x"},
                        {"url": "http://x", "token_env": "PRIMARY_TOKEN", "poll_seconds": 0},
                        {"url": "http://x", "token_env": "NOT_SET"}, "http://x"):
            with self.assertRaises(ValueError, msg=primary):
                Node(os.path.join(self.folder.name, "bad"), primary=primary)
        for value in (-1, "1", True):
            with self.assertRaises(ValueError):
                Node(os.path.join(self.folder.name, "bad"), replica_buffer_bytes=value)


if __name__ == "__main__":
    unittest.main()
