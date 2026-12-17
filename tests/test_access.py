"""Phan quyen: vai tro, pham vi theo thuoc tinh, cau hinh sai."""
import os
import tempfile
import threading
import unittest
from unittest import mock

from nodes import ADMIN, X, Y, Z, Node

from server.access import load_users

USERS = [{"token_env": "T_READ", "role": "read"},
         {"token_env": "T_WRITE", "role": "write"},
         {"token_env": "T_A", "role": "write", "where": {"team": "a"}},
         {"token_env": "T_A_READ", "role": "read", "where": {"team": ["a"]}}]
TOKENS = {"T_READ": "r", "T_WRITE": "w", "T_A": "a", "T_A_READ": "ar"}


class RoleTest(unittest.TestCase):
    def setUp(self):
        environment = mock.patch.dict(os.environ, TOKENS)
        environment.start()
        self.addCleanup(environment.stop)
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.node = Node(folder.name, users=USERS)
        self.addCleanup(self.node.stop)
        self.call = self.node.call
        # a1 -> b1 -> a2 theo do giong; a1 co lien ket khai bao toi a2 va b1.
        for key, team, vectors in (("a1", "a", {"effect": X}), ("b1", "b", {"cause": X, "effect": Y}),
                                   ("a2", "a", {"cause": Y})):
            self.assertEqual(self.call("PUT", f"/records/{key}", {
                "vectors": vectors, "attributes": {"team": team}})[0], 200)
        self.assertEqual(self.call("POST", "/links", {"links": [
            {"source": "a1", "target": "a2", "type": "next"},
            {"source": "a1", "target": "b1", "type": "next"}]})[0], 200)

    def state(self):
        keys = self.call("POST", "/records/list", {})[1]["keys"]
        return [(self.call("GET", f"/records/{key}")[1],
                 self.call("GET", f"/records/{key}/links")[1]) for key in keys]

    def test_each_role_reaches_only_its_endpoints(self):
        write = ("PUT", "/records/new", {"vectors": {"cause": Z}})
        admin = ("POST", "/checkpoint", None)
        read = ("POST", "/search", {"vector": X, "field": "cause", "limit": 3})
        for token, expected in (("r", (200, 403, 403)), ("w", (200, 200, 403)),
                                (ADMIN, (200, 200, 200))):
            found = tuple(self.call(*request, token=token)[0] for request in (read, write, admin))
            self.assertEqual(found, expected, token)
        for token in (None, "wrong", "r "):
            self.assertEqual(self.call(*read, token=token)[0], 401)
        for method, path in (("GET", "/replica/snapshot"), ("POST", "/replica/changes"),
                             ("POST", "/promote"), ("POST", "/backup"), ("POST", "/index")):
            self.assertEqual(self.call(method, path, {}, token="w")[0], 403, path)

    def test_a_scoped_token_sees_only_its_records(self):
        for token in ("a", "ar"):
            self.assertEqual(self.call("GET", "/health", token=token)[1], {"status": "ok"})
            self.assertEqual(self.call("POST", "/records/list", {}, token=token)[1]["keys"],
                             ["a1", "a2"])
            for suffix in ("", "/links", "/attributes"):
                hidden = self.call("GET", f"/records/b1{suffix}", token=token)
                missing = self.call("GET", f"/records/zz{suffix}", token=token)
                self.assertEqual(hidden[0], 404)
                self.assertEqual(hidden[1]["error"].replace("b1", "?"),
                                 missing[1]["error"].replace("zz", "?"))
            links = self.call("GET", "/records/a1/links", token=token)[1]["links"]
            self.assertEqual([link["target"] for link in links], ["a2"])
            for request in ({"vector": X, "field": "cause", "limit": 5},
                            {"vector": X, "field": "cause", "limit": 5, "where": {"team": "b"}},
                            {"vector": X, "field": "cause", "limit": 5,
                             "where": {"team": ["a", "b"]}},
                            {"vector": X, "field": "cause", "limit": 5, "allowed_keys": ["b1"]}):
                reply = self.call("POST", "/search", request, token=token)[1]
                self.assertEqual(reply["results"], [], request)     # chi b1 giong X
            self.assertEqual(self.call("POST", "/expand", {"seeds": {"b1": 1.0}}, token=token)[0],
                             404)
            # b1 la nut trung gian duy nhat cua duong giong nhau: khong di xuyen qua no.
            reply = self.call("POST", "/expand", {"seeds": {"a1": 1.0}, "paths": True},
                              token=token)[1]
            self.assertEqual([item[0] for item in reply["results"]], ["a2"])
            self.assertNotIn("b1", str(reply))
            batch = self.call("POST", "/expand/batch",
                              {"seed_sets": [{"a1": 1.0}], "links": []}, token=token)[1]
            self.assertEqual(batch["results"], [[]])
        everything = self.call("POST", "/expand", {"seeds": {"a1": 1.0}, "links": []})[1]
        self.assertEqual([item[0] for item in everything["results"]], ["b1", "a2"])

    def test_graph_endpoints_respect_roles_and_scope(self):
        # Lien ket a1 -> a2 va a1 -> b1: nguoi gioi han o nhom a khong thay b1 trong bat ky ket qua.
        everyone = self.call("POST", "/graph/components", {"limit": 5, "sample": 10})
        self.assertEqual(everyone[0], 200)
        self.assertEqual(everyone[1]["largest"][0]["size"], 3)
        path = self.call("POST", "/graph/path", {"source": "a1", "target": "a2", "links": ["next"],
                                                 "relations": []}, token="r")
        self.assertEqual(path[1]["path"]["hops"], 1)
        for token in ("a", "ar"):
            ranks = self.call("POST", "/graph/pagerank", {"limit": 10}, token=token)[1]["ranks"]
            self.assertEqual({key for key, _ in ranks}, {"a1", "a2"})
            comps = self.call("POST", "/graph/components", {"sample": 10}, token=token)[1]
            self.assertNotIn("b1", str(comps))
            info = self.call("POST", "/graph/info", {}, token=token)[1]
            self.assertEqual(info["nodes"], 2)
            self.assertEqual(self.call("POST", "/graph/path", {"source": "a1", "target": "b1"},
                                       token=token)[0], 404)
            self.assertEqual(self.call("POST", "/graph/pagerank", {"personalize": ["b1"]},
                                       token=token)[0], 404)
        for bad in ({"limit": 0}, {"limit": 10 ** 9}, {"damping": 1.5}, {"engine": "x"},
                    {"personalize": "a1"}):
            self.assertEqual(self.call("POST", "/graph/pagerank", bad)[0], 400, bad)
        self.assertEqual(self.call("POST", "/graph/pagerank", {}, token=None)[0], 401)

    def test_text_parts_and_communities_respect_the_scope(self):
        for key in ("a1", "b1"):
            self.assertEqual(self.call("PUT", f"/records/{key}/text", {"text": "shared word"})[0], 200)
            self.assertEqual(self.call("PUT", f"/records/{key}/parts", {"parts": [X]})[0], 200)
        for token in ("a", "ar"):
            for path, body in (("/search/hybrid", {"text": "shared word", "limit": 9}),
                               ("/search/parts", {"vectors": [X], "limit": 9}),
                               ("/search/graph", {"field": "effect", "vector": X, "limit": 9}),
                               ("/graph/communities", {"sample": 9})):
                status, reply = self.call("POST", path, body, token=token)
                self.assertEqual(status, 200, reply)
                self.assertNotIn("b1", str(reply), path)
                self.assertIn("a1", str(reply), path)
            self.assertEqual(self.call("GET", "/records/b1/parts", token=token)[0], 404)
        self.assertEqual(self.call("GET", "/records/a1/parts", token="r")[0], 200)
        self.assertEqual(self.call("PUT", "/records/a1/text", {"text": "x"}, token="r")[0], 403)
        for suffix, body in (("text", {"text": "x"}), ("parts", {"parts": None})):
            self.assertEqual(self.call("PUT", f"/records/b1/{suffix}", body, token="a")[0], 404)
            self.assertEqual(self.call("POST", "/" + suffix + ("s" if suffix == "text" else ""), {
                "records": [{"key": "b1", **body}]}, token="a")[0], 404)
        self.assertEqual(self.call("GET", "/records/b1", token="w")[1]["text"], "shared word")

    def test_where_outside_the_scope_matches_nothing(self):
        for where in ({"team": "b"}, {"team": []}, {"kind": "x"}):
            reply = self.call("POST", "/records/list", {"where": where}, token="a")
            self.assertEqual((reply[0], reply[1]["keys"]), (200, []), where)
        self.assertEqual(self.call("POST", "/records/list", {"where": {"team": [[1]]}},
                                   token="a")[0], 400)

    def test_scoped_writes_stay_inside_the_scope(self):
        before = self.state()
        inside, outside = {"team": "a"}, {"team": "b"}
        refused = [
            ("PUT", "/records/n", {"vectors": {"cause": Z}}, 403),              # khong thuoc tinh
            ("PUT", "/records/n", {"vectors": {"cause": Z}, "attributes": outside}, 403),
            ("PUT", "/records/b1", {"vectors": {"cause": Z}, "attributes": inside}, 403),
            ("PUT", "/records/a1", {"vectors": {"cause": Z}, "attributes": {}}, 403),
            ("PUT", "/records/a1/attributes", {"attributes": outside}, 403),
            ("PUT", "/records/b1/attributes", {"attributes": inside}, 404),
            ("POST", "/records/batch", {"records": [
                {"key": "n", "vectors": {"cause": Z}, "attributes": inside},
                {"key": "b1", "vectors": {"cause": Z}}]}, 403),
            ("DELETE", "/records/b1", None, 404),
            ("POST", "/links", {"links": [{"source": "a1", "target": "a2", "type": "see"},
                                          {"source": "a1", "target": "b1", "type": "see"}]}, 404),
            ("DELETE", "/links", {"source": "a1", "target": "b1", "type": "next"}, 404),
        ]
        for method, path, body, status in refused:
            self.assertEqual(self.call(method, path, body, token="a")[0], status, (path, body))
        self.assertEqual(self.state(), before)      # bi tu choi thi khong ghi gi
        for method, path, body in (
                ("PUT", "/records/n", {"vectors": {"cause": Z}, "attributes": inside}),
                ("PUT", "/records/n", {"vectors": {"cause": Y}}),       # giu thuoc tinh
                ("PUT", "/records/n/attributes", {"attributes": {"team": "a", "x": 1}}),
                ("POST", "/links", {"links": [{"source": "n", "target": "a1", "type": "see"}]}),
                ("DELETE", "/links", {"source": "n", "target": "a1", "type": "see"}),
                ("DELETE", "/records/n", None)):
            self.assertEqual(self.call(method, path, body, token="a")[0], 200, (method, path))
        self.assertEqual(self.call("PUT", "/records/a1/attributes", {"attributes": inside},
                                   token="ar")[0], 403)
        self.assertEqual(self.state(), before)

    def test_scope_holds_while_another_caller_moves_the_record(self):
        """Quan tri chuyen a2 qua lai giua hai nhom; nguoi nhom a khong bao gio nhan duoc a2 kem
        thuoc tinh nhom b (kiem quyen va doc nam trong cung mot luot)."""
        stop, seen = threading.Event(), []

        def move():
            team = "b"
            while not stop.is_set():
                self.call("PUT", "/records/a2/attributes", {"attributes": {"team": team}})
                team = "a" if team == "b" else "b"

        thread = threading.Thread(target=move)
        thread.start()
        try:
            for _ in range(200):
                status, reply = self.call("GET", "/records/a2", token="a")
                seen.append(status)
                if status == 200:
                    self.assertEqual(reply["attributes"], {"team": "a"})
        finally:
            stop.set()
            thread.join()
        self.assertLessEqual(set(seen), {200, 404})


class SettingsTest(unittest.TestCase):
    def test_bad_user_lists_are_rejected(self):
        environment = {"A": "secret", "B": "secret", "EMPTY": "", "C": "other"}
        reader = {"token_env": "A", "role": "read"}
        for entries in ("A", [1], [{"role": "read"}], [{"token_env": "A"}],
                        [{**reader, "role": "owner"}], [{**reader, "extra": 1}],
                        [{**reader, "token_env": "MISSING"}], [{**reader, "token_env": "EMPTY"}],
                        [reader, {"token_env": "B", "role": "write"}],
                        [{**reader, "where": {}}], [{**reader, "where": None}],
                        [{**reader, "where": {"team": [[1]]}}],
                        [{**reader, "role": "admin", "where": {"team": "a"}}]):
            with self.assertRaises(ValueError, msg=entries):
                load_users(entries, None, environment)
        with self.assertRaises(ValueError):
            load_users([reader], "secret", environment)     # trung ma quan tri
        self.assertEqual(len(load_users([reader], "other", environment)), 2)

    def test_users_alone_require_a_token_even_on_this_machine(self):
        with mock.patch.dict(os.environ, {"T_READ": "r"}), \
                tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            node = Node(folder, token=None, users=[{"token_env": "T_READ", "role": "read"}])
            try:
                self.assertEqual(node.call("GET", "/health", token=None)[0], 401)
                self.assertEqual(node.call("GET", "/health", token="r")[0], 200)
                self.assertEqual(node.call("POST", "/checkpoint", token="r")[0], 403)
            finally:
                node.stop()


if __name__ == "__main__":
    unittest.main()
