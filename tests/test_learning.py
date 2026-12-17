"""Trong so hoc duoc: chi doi khi co xac nhan, co tran/san, suy giam, quay lui, ben qua khoi dong lai."""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from nodes import ADMIN, X, Y, Node
from support import CONFIG, DIM

from syngraph import DurableStore, EdgeStore
from syngraph.learning import CAP, FLOOR, MAX_HISTORY, Learned

K = 8


def lonely(store, keys="pqrs"):
    """Ban ghi chi noi voi nhau bang lien ket khai bao (vector truc giao)."""
    for i, key in enumerate(keys):
        vector = np.zeros(DIM, np.float32)
        vector[i] = 1
        store.upsert(key, {"a": vector})


def weight(store, source="p", target="q", kind="has"):
    return {(s, t, k): w for s, t, k, w in store.links(source)}[(source, target, kind)]


class LearnedTest(unittest.TestCase):
    def test_bad_input_is_rejected_before_anything_changes(self):
        learned = Learned()
        good = [("p", "q", "has", 0.5)]
        for updates, evidence, rate in (
                (good, "", None), (good, "   ", None), (good, None, None), (good, 5, None),
                (good, "ok", 0), (good, "ok", 1.5), (good, "ok", True),
                ([("p", "q", "has", 2)], "ok", None), ([("p", "q", "has", float("nan"))], "ok", None),
                ([("p", "q", "has", "1")], "ok", None), ([("p", "q", "has")], "ok", None),
                (good + good, "ok", None)):
            with self.assertRaises((ValueError, TypeError), msg=(updates, evidence, rate)):
                learned.check_reinforce(updates, evidence, rate)
        self.assertEqual((learned.coef, learned.version), ({}, 0))

    def test_coefficients_stay_between_floor_and_cap(self):
        learned = Learned()
        for _ in range(200):
            checked, rate = learned.check_reinforce([("p", "q", "has", 1)], "ok", 1.0)
            learned.reinforce(checked, "ok", rate)
        self.assertEqual(learned.coef[("p", "q", "has")], CAP)
        for _ in range(200):
            checked, rate = learned.check_reinforce([("p", "q", "has", -1)], "ok", 1.0)
            learned.reinforce(checked, "ok", rate)
        self.assertEqual(learned.coef[("p", "q", "has")], FLOOR)

    def test_no_change_does_not_bump_the_version(self):
        learned = Learned()
        self.assertEqual(learned.reinforce([], "ok", 0.1), 0)
        checked, rate = learned.check_reinforce([("p", "q", "has", 0)], "ok", None)
        self.assertEqual(learned.reinforce(checked, "ok", rate), 0)
        self.assertEqual(learned.version, 0)

    def test_rollback_restores_exact_earlier_states(self):
        learned = Learned()
        states = [dict(learned.coef)]
        for signal in (1, 0.5, -1):
            checked, rate = learned.check_reinforce([("p", "q", "has", signal)], "ok", None)
            learned.reinforce(checked, "ok", rate)
            states.append(dict(learned.coef))
        learned.rollback(1)
        self.assertEqual((learned.coef, learned.version), (states[1], 1))
        learned.rollback(0)
        self.assertEqual((learned.coef, learned.version), ({}, 0))
        for bad in (-1, 1, True, "0", 1.0):
            with self.assertRaises((ValueError, TypeError), msg=bad):
                learned.rollback(bad)

    def test_history_is_bounded_and_older_versions_are_refused(self):
        learned = Learned()
        for i in range(MAX_HISTORY + 10):
            checked, rate = learned.check_reinforce([("p", "q", "has", 1 if i % 2 else -1)],
                                                    "ok", 0.01)
            learned.reinforce(checked, "ok", rate)
        self.assertEqual(len(learned.history), MAX_HISTORY)
        with self.assertRaises(ValueError):
            learned.rollback(5)
        learned.rollback(learned.version - MAX_HISTORY)         # xa nhat con duoc phep
        self.assertEqual(learned.version, 10)

    def test_decay_pulls_toward_one_and_drops_neutral_entries(self):
        learned = Learned()
        checked, rate = learned.check_reinforce([("p", "q", "has", 1)], "ok", 0.5)
        learned.reinforce(checked, "ok", rate)
        learned.decay(0.5)
        self.assertAlmostEqual(learned.coef[("p", "q", "has")], 1.25)
        learned.decay(1.0)
        self.assertEqual(learned.coef, {})
        for bad in (0, -0.1, 1.1, True, "x"):
            with self.assertRaises((ValueError, TypeError), msg=bad):
                learned.decay(bad)

    def test_state_round_trip(self):
        learned = Learned()
        checked, rate = learned.check_reinforce([("p", "q", "has", 1), ("q", "r", "has", -1)],
                                                "ok", None)
        learned.reinforce(checked, "ok", rate)
        other = Learned()
        other.restore(learned.state())
        self.assertEqual((other.coef, other.version, other.history),
                         (learned.coef, learned.version, learned.history))


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.store = EdgeStore(CONFIG, DIM, K, capacity=4)
        lonely(self.store)
        self.store.link("p", "q", "has", 0.5)
        self.store.link("q", "r", "has", 1.0)

    def test_effective_weight_changes_and_never_passes_one(self):
        self.store.reinforce([("p", "q", "has", 1), ("q", "r", "has", 1)], "ok", 0.4)
        self.assertAlmostEqual(weight(self.store), 0.5 * 1.4, places=6)
        self.assertEqual(weight(self.store, "q", "r"), 1.0)
        self.store.reinforce([("p", "q", "has", -1)], "ok", 1.0)
        self.assertAlmostEqual(weight(self.store), 0.5 * 0.4, places=6)

    def test_traversal_follows_the_learned_weight(self):
        before = dict(self.store.expand({"p": 1.0}))["q"]
        self.store.reinforce([("p", "q", "has", 1)], "ok", 0.5)
        after = dict(self.store.expand({"p": 1.0}))["q"]
        self.assertAlmostEqual(after / before, 1.5, places=5)
        self.store.rollback_learned(0)
        self.assertEqual(dict(self.store.expand({"p": 1.0}))["q"], before)

    def test_unknown_link_and_missing_evidence_change_nothing(self):
        with self.assertRaises(KeyError):
            self.store.reinforce([("p", "r", "has", 1)], "ok")
        with self.assertRaises(ValueError):
            self.store.reinforce([("p", "q", "has", 1)], "")
        self.assertEqual(self.store.learned_info()["version"], 0)

    def test_redeclaring_or_removing_a_link_forgets_its_coefficient(self):
        self.store.reinforce([("p", "q", "has", 1)], "ok", 0.5)
        self.store.link("p", "q", "has", 0.5)
        self.assertEqual(weight(self.store), 0.5)
        self.store.reinforce([("p", "q", "has", 1)], "ok", 0.5)
        self.store.unlink("p", "q", "has")
        self.store.link("p", "q", "has", 0.5)
        self.assertEqual(weight(self.store), 0.5)

    def test_save_and_load_keep_the_overlay_and_old_files_still_load(self):
        self.store.reinforce([("p", "q", "has", 1)], "ok", 0.5)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = os.path.join(folder, "s.npz")
            self.store.save(path)
            loaded = EdgeStore.load(path, CONFIG)
            self.assertEqual(loaded.learned_info(), self.store.learned_info())
            self.assertEqual(weight(loaded), weight(self.store))
            with np.load(path, allow_pickle=False) as data:        # tep cu: khong co muc 'learned'
                old = {name: data[name] for name in data.files if name != "learned"}
            np.savez(path, **old)
            self.assertEqual(EdgeStore.load(path, CONFIG).learned_info()["version"], 0)

    def test_graph_cache_sees_the_new_weights(self):
        self.store.link("p", "s", "has", 0.5)           # p tach hai nhanh: trong so moi co nghia
        before = dict(self.store.pagerank(limit=4)["ranks"])
        self.store.reinforce([("p", "q", "has", 1)], "ok", 0.5)
        after = dict(self.store.pagerank(limit=4)["ranks"])
        self.assertGreater(after["q"], before["q"])
        self.assertLess(after["s"], before["s"])


class DurableTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "store")

    def open(self, **options):
        store = DurableStore(self.path, CONFIG, DIM, K, **options)
        self.addCleanup(store.close)
        return store

    def test_journal_replay_checkpoint_and_rollback_survive_reopen(self):
        store = self.open()
        lonely(store)
        store.link("p", "q", "has", 0.5)
        store.reinforce([("p", "q", "has", 1)], "ok", 0.3)
        store.decay_learned(0.25)
        store.reinforce([("p", "q", "has", 1)], "again", 0.1)
        want = store.learned_info()
        store.close()
        store = self.open()                                       # chi phat lai nhat ky
        self.assertEqual(store.learned_info(), want)
        store.checkpoint()
        store.rollback_learned(1)
        want = store.learned_info()
        store.close()
        store = self.open()                                       # ban chup + nhat ky quay lui
        self.assertEqual(store.learned_info(), want)
        self.assertEqual(want["version"], 1)
        store.checkpoint()
        store.close()
        self.assertEqual(self.open().learned_info(), want)        # chi con ban chup

    def test_rejected_input_is_not_journaled(self):
        store = self.open()
        lonely(store)
        store.link("p", "q", "has", 0.5)
        for call in (lambda: store.reinforce([("p", "q", "has", 1)], ""),
                     lambda: store.reinforce([("p", "r", "has", 1)], "ok"),
                     lambda: store.decay_learned(2), lambda: store.rollback_learned(3)):
            with self.assertRaises((ValueError, TypeError, KeyError)):
                call()
        store.close()
        self.assertEqual(self.open().learned_info()["version"], 0)

    def test_replay_does_not_depend_on_the_default_rate(self):
        store = self.open()
        lonely(store)
        store.link("p", "q", "has", 0.5)
        store.reinforce([("p", "q", "has", 1)], "ok")             # dung toc do mac dinh luc ghi
        want = weight(store)
        store.close()
        with mock.patch("syngraph.learning.DEFAULT_RATE", 0.9):
            self.assertEqual(weight(self.open()), want)


class ServerTest(unittest.TestCase):
    USERS = [{"token_env": "T_W", "role": "write"}, {"token_env": "T_A", "role": "write",
                                                      "where": {"team": "a"}}]

    def setUp(self):
        environment = mock.patch.dict(os.environ, {"T_W": "w", "T_A": "a"})
        environment.start()
        self.addCleanup(environment.stop)
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.node = Node(folder.name, users=self.USERS)
        self.addCleanup(self.node.stop)
        self.call = self.node.call
        for key, team, vector in (("a1", "a", X), ("a2", "a", Y), ("b1", "b", X)):
            self.call("PUT", f"/records/{key}", {"vectors": {"effect": vector},
                                                 "attributes": {"team": team}})
        self.call("POST", "/links", {"links": [{"source": "a1", "target": "a2", "type": "next",
                                                "weight": 0.5},
                                               {"source": "a1", "target": "b1", "type": "next",
                                                "weight": 0.5}]})

    def feedback(self, token=ADMIN, **extra):
        body = {"updates": [{"source": "a1", "target": "a2", "type": "next", "signal": 1}],
                "evidence": "checked by hand", "rate": 0.5, **extra}
        return self.call("POST", "/links/feedback", body, token=token)

    def test_feedback_changes_the_weight_and_admin_paths_are_admin_only(self):
        self.assertEqual(self.feedback(), (200, {"changed": 1}))
        links = self.call("GET", "/records/a1/links")[1]["links"]
        self.assertIn(0.75, [item["weight"] for item in links if item["target"] == "a2"])
        self.assertEqual(self.feedback(token="w")[0], 200)
        for path, body in (("/links/decay", {"fraction": 0.5}), ("/links/rollback", {"version": 0}),
                           ("/links/learned", {})):
            self.assertEqual(self.call("POST", path, body, token="w")[0], 403, path)
        self.assertEqual(self.call("POST", "/links/learned", {})[1]["version"], 2)
        self.assertEqual(self.call("POST", "/links/decay", {"fraction": 0.5})[0], 200)
        self.assertEqual(self.call("POST", "/links/rollback", {"version": 0})[1], {"changed": 1})

    def test_scoped_user_cannot_touch_links_outside_the_scope(self):
        self.assertEqual(self.feedback(token="a")[0], 200)
        outside = {"updates": [{"source": "a1", "target": "b1", "type": "next", "signal": 1}],
                   "evidence": "x"}
        self.assertIn(self.call("POST", "/links/feedback", outside, token="a")[0], (403, 404))
        self.assertEqual(self.call("POST", "/links/learned", {})[1]["links"], 1)

    def test_bad_requests_are_400_or_404(self):
        update = {"source": "a1", "target": "a2", "type": "next", "signal": 1}
        for body in ({"updates": [update]}, {"updates": [update], "evidence": ""},
                     {"updates": [{**update, "signal": 5}], "evidence": "x"},
                     {"updates": [{**update, "signal": "1"}], "evidence": "x"},
                     {"updates": [{**update, "extra": 1}], "evidence": "x"},
                     {"updates": ["a1"], "evidence": "x"}, {"updates": [update, update],
                                                          "evidence": "x"},
                     {"updates": [update], "evidence": "x", "rate": 0}, {"evidence": "x"}):
            self.assertEqual(self.call("POST", "/links/feedback", body)[0], 400, body)
        missing = {"updates": [{**update, "type": "none"}], "evidence": "x"}
        self.assertEqual(self.call("POST", "/links/feedback", missing)[0], 404)
        for path, body in (("/links/decay", {"fraction": 2}), ("/links/rollback", {"version": 9}),
                           ("/links/rollback", {"version": "0"})):
            self.assertEqual(self.call("POST", path, body)[0], 400, path)


if __name__ == "__main__":
    unittest.main()
