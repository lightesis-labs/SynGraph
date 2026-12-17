"""Truy van khai bao: giong expand() tung bit khi la mot buoc lap, va giong mot cach tinh vet can
viet rieng (di tung duong) tren do thi nho ngau nhien."""
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from support import CONFIG, DIM, POOL, make

from syngraph import ChainConfig, DurableStore, EdgeStore, StoreFailed
from syngraph.query import Limits, QueryError, run_query

# Vector +-0.25 tren 16 chieu: dai dung 1, moi tich vo huong la boi so cua 1/8 va tinh dung tung
# bit, nen cach vet can va kho phai ra cung mot so; lai co rat nhieu diem bang nhau.
SMALL = ChainConfig(relations=(("c", "a"), ("a", "b")), threshold=0.35, hop_decay=0.8,
                    max_hops=3, beam=3, per_node_limit=3, max_results=1000)
WIDTH = 16
KINDS = ("x", "y")
COLORS = ("red", "green", "blue")
WIDE = 1000         # beam du lon de khong cat gi


def vectors_of(pool, i):
    return {name: matrix[i] for name, matrix in pool.items()}


def small_graph(rng, records=22):
    store = EdgeStore(SMALL, WIDTH, k=2, capacity=4)    # K nho: nhieu danh sach bi cat

    def vectors():
        return {name: (rng.integers(0, 2, WIDTH).astype(np.float32) * 2 - 1) / 4
                for name in ("a", "b", "c") if rng.random() < 0.9}

    def attributes(i):
        found = {"color": COLORS[rng.integers(3)]} if rng.random() < 0.8 else {}
        if rng.random() < 0.7:
            found["rank"] = int(rng.integers(4)) if i % 5 else "high"
        return found

    for i in range(records):
        store.upsert(f"n{i}", vectors(), attributes(i))
    for i in rng.choice(records, 3, replace=False).tolist():      # xoa va ghi lai: dao thu tu dong
        store.delete(f"n{i}")
        store.upsert(f"m{i}", vectors(), attributes(i))
    keys = list(store.rows)
    for _ in range(40):
        source, target = rng.choice(keys, 2, replace=False).tolist()
        store.link(source, target, KINDS[rng.integers(2)], float(rng.integers(1, 5)) / 4)
    return store


class Oracle:
    """Tinh ket qua tu dinh nghia, khong dung bang canh va khong dung duyet cua kho: doc vector,
    lien ket va thuoc tinh roi di het moi duong."""

    def __init__(self, store):
        self.row = dict(store.rows)
        records = {key: store.get(key) for key in self.row}
        self.vectors = {key: record["vectors"] for key, record in records.items()}
        self.attributes = {key: record["attributes"] for key, record in records.items()}
        self.links = [link for key in self.row for link in store.links(key, "out")]

    def matches(self, key, where):
        return all(self.attributes[key].get(name) in (w if isinstance(w, list) else [w])
                   for name, w in (where or {}).items())

    def rank(self, scores):
        return sorted(scores.items(), key=lambda x: (-x[1], self.row[x[0]]))

    def similarity(self, one, field_one, other, field_other):
        a, b = self.vectors[one].get(field_one), self.vectors[other].get(field_other)
        return 0.0 if a is None or b is None else float(np.dot(a, b))

    def edges(self, node, step, exact):
        """[(nut toi, do manh)] cua mot nut theo tuy chon cua buoc."""
        limit = step.get("per_node_limit", SMALL.per_node_limit)
        floor = step.get("min_strength", 0.0)
        allowed = [key for key in self.row if self.matches(key, step.get("where"))]
        found = []
        for query, target in step.get("relations", SMALL.relations):
            got = {other: self.similarity(node, query, other, target)
                   for other in allowed if other != node}
            got = {other: s for other, s in got.items() if s >= max(SMALL.threshold, floor)}
            found += self.rank(got)[:limit]
        sides = {"out": ["out"], "in": ["in"], "both": ["out", "in"]}[step.get("direction", "out")]
        every_link = exact and "per_node_limit" not in step
        for kind in step.get("links", KINDS):
            for side in sides:
                got = {}
                for source, target, name, weight in self.links:
                    here, there = (source, target) if side == "out" else (target, source)
                    if here == node and name == kind and there in allowed and weight >= floor:
                        got[there] = weight
                found += self.rank(got)[:None if every_link else limit]
        return found

    def walks(self, nodes, step, exact, length, banned):
        """Diem lon nhat cua moi nut cuoi tren moi duong dai 'length' khong di vao 'banned'."""
        best = {}

        def follow(node, score, left):
            for other, strength in self.edges(node, step, exact):
                if other in banned:
                    continue
                value = score * strength * SMALL.hop_decay
                if left == 1:
                    best[other] = max(value, best.get(other, 0.0))
                else:
                    follow(other, value, left - 1)

        for node, score in nodes.items():
            follow(node, score, length)
        return best

    def step(self, step, nodes, seen):
        banned = set(seen) if step.get("new_only") else set()
        if "repeat" not in step:
            found = self.walks(nodes, step, True, 1, banned)
            seen |= set(found)
            return dict(self.rank(found)[:step.get("beam")])
        low, high = step["repeat"]
        banned |= set(nodes)
        # Buoc lap (beam du lon): mot nut thuoc chang ngan nhat toi duoc no.
        reached, levels = set(banned), []
        frontier = set(nodes)
        for _ in range(high):
            frontier = {other for node in frontier
                        for other, _ in self.edges(node, step, False)} - reached
            levels.append(frontier)
            reached |= frontier
        found = {key: score for key, score in nodes.items() if self.matches(key, step.get("where"))
                 } if low == 0 else {}
        for length, level in enumerate(levels, 1):
            walked = self.walks(nodes, step, False, length, banned)
            seen |= level
            if length >= low:
                found.update({key: walked[key] for key in level})
        return dict(self.rank(found))

    def branch(self, spec):
        (kind, value), = spec["from"].items()
        if kind == "keys":
            nodes = dict(value)
        elif kind == "where":
            nodes = dict(self.rank({key: 1.0 for key in self.row if self.matches(key, value)}))
        elif kind == "search":
            got = {}
            for key in self.row:
                vector = self.vectors[key].get(value["field"])
                score = 0.0 if vector is None else float(np.dot(vector, value["vector"]))
                if score >= value.get("min_score", SMALL.threshold):
                    got[key] = score
            nodes = dict(self.rank(got)[:value["limit"]])
        else:
            parts = [self.branch(part) for part in value]
            keys = set(parts[0]).union(*parts[1:]) if kind == "union" \
                else set(parts[0]).intersection(*parts[1:])
            pick = max if kind == "union" else min
            nodes = dict(self.rank({key: pick(p[key] for p in parts if key in p) for key in keys}))
        seen = set(nodes)
        for step in spec.get("steps", []):
            nodes = self.step(step, nodes, seen)
        return {key: score for key, score in nodes.items() if self.matches(key, spec.get("where"))}


def random_query(rng, store, depth=0):
    keys = list(store.rows)

    def pick(values):
        chosen = [v for v in values if rng.random() < 0.5]
        return chosen or [values[rng.integers(len(values))]]

    def where():
        return {"color": pick(COLORS)}

    kind = ("keys", "where", "search", "union", "intersect")[rng.integers(5 if depth < 2 else 3)]
    if kind == "keys":
        value = {key: float(rng.integers(1, 5)) / 4
                 for key in rng.choice(keys, int(rng.integers(1, 4)), replace=False).tolist()}
    elif kind == "where":
        value = where()
    elif kind == "search":
        value = {"field": ("a", "b", "c")[rng.integers(3)], "limit": int(rng.integers(1, 6)),
                 "vector": [float(x) for x in (rng.integers(0, 2, WIDTH) * 2 - 1) / 4]}
    else:
        value = [random_query(rng, store, depth + 1) for _ in range(int(rng.integers(2, 4)))]
    steps = []
    for _ in range(int(rng.integers(0, 3))):
        step = {}
        if rng.random() < 0.5:
            chosen = pick(SMALL.relations) if rng.random() < 0.7 else []
            step["relations"] = [list(pair) for pair in chosen]
        if rng.random() < 0.5:
            step["links"] = pick(KINDS) if rng.random() < 0.7 else []
        if rng.random() < 0.5:
            step["direction"] = ("out", "in", "both")[rng.integers(3)]
        if rng.random() < 0.3:
            step["min_strength"] = 0.5
        if rng.random() < 0.3:
            step["where"] = where()
        if rng.random() < 0.3:
            step["per_node_limit"] = int(rng.integers(1, 6))
        if rng.random() < 0.3:
            step["new_only"] = True
        if rng.random() < 0.4:
            low = int(rng.integers(0, 3))
            step["repeat"] = [low, max(1, low + int(rng.integers(0, 2)))]
            step["beam"] = WIDE
        elif rng.random() < 0.2:
            step["beam"] = int(rng.integers(1, 5))
        steps.append(step)
    spec = {"from": {kind: value}, "steps": steps}
    if rng.random() < 0.3:
        spec["where"] = where()
    return spec


def check_path(test, store, starts, key, score, path):
    """Cac buoc noi nhau tu mot diem xuat phat toi key, la canh that, nhan lai ra dung diem."""
    at = path[0]["from"] if path else key
    test.assertIn(at, starts)
    value = starts[at]
    for step in path:
        test.assertEqual(step["from"], at)
        at = step["to"]
        value = value * step["strength"] * store.config.hop_decay
        if "link" in step:
            source, target = step["from"], step["to"]
            if step["direction"] == "in":
                source, target = target, source
            test.assertIn((source, target, step["link"], step["strength"]), store.links(source))
        else:
            query, target = step["relation"]
            got = float(store.get(step["to"])["vectors"][target]
                        @ store.get(step["from"])["vectors"][query])
            test.assertAlmostEqual(got, step["strength"], places=5)
    test.assertEqual(at, key)
    test.assertEqual(value, score)


class OracleTest(unittest.TestCase):
    def test_random_queries_match_brute_force(self):
        nonempty = 0
        for seed in range(12):
            rng = np.random.default_rng(seed)
            store = small_graph(rng)
            oracle = Oracle(store)
            for number in range(40):
                query = random_query(rng, store)
                with self.subTest(seed=seed, number=number, query=query):
                    want = oracle.rank(oracle.branch(query))
                    got = run_query(store, {**query, "limit": 1000})["results"]
                    self.assertEqual(got, want)
                    self.assertEqual(run_query(store, {**query, "count": True}),
                                     {"count": len(want)})
                    nonempty += bool(want)
        self.assertGreater(nonempty, 200)       # phan lon truy van phai that su ra ket qua

    def test_random_paths_explain_their_scores(self):
        checked = 0
        for seed in range(8):
            rng = np.random.default_rng(100 + seed)
            store = small_graph(rng)
            for number in range(40):
                query = random_query(rng, store)
                if "keys" not in query["from"]:
                    continue
                with self.subTest(seed=seed, number=number, query=query):
                    plain = run_query(store, {**query, "limit": 1000})["results"]
                    found = run_query(store, {**query, "limit": 1000, "paths": True})["results"]
                    self.assertEqual([(key, score) for key, score, _ in found], plain)
                    for key, score, path in found:
                        check_path(self, store, query["from"]["keys"], key, score, path)
                        checked += len(path)
        self.assertGreater(checked, 100)


class SameAsExpandTest(unittest.TestCase):
    """Vector that (co lam tron), cau hinh cua bo kiem chung, K nho de phai quet bo sung."""

    def setUp(self):
        self.pool = make("abc", POOL, DIM, np.random.default_rng(3))
        self.store = EdgeStore(CONFIG, DIM, 2)
        for i in range(160):
            self.store.upsert(f"k{i}", vectors_of(self.pool, i), {"lang": ("vi", "en")[i % 2]})
        for i in range(0, 30, 7):
            self.store.delete(f"k{i}")
        for i in range(1, 140, 5):
            if f"k{i + 1}" in self.store.rows and f"k{i}" in self.store.rows:
                self.store.link(f"k{i}", f"k{i + 1}", KINDS[i % 2], 0.95)

    def check(self, seeds, step, scope=None, **options):
        hops = options.get("max_hops", CONFIG.max_hops)
        for paths in (False, True):
            want = self.store.expand(seeds, paths=paths, **options, **(scope or {}))
            query = {"from": {"keys": seeds}, "steps": [{"repeat": [1, hops], **step}],
                     "paths": paths}
            got = run_query(self.store, query, **(scope or {}))["results"]
            self.assertEqual(got, want)
        return bool(want)

    def test_every_option_of_expand(self):
        options = [
            {}, {"max_hops": 1}, {"max_hops": 5}, {"min_strength": 0.8}, {"links": []},
            {"relations": []}, {"relations": [("c", "a"), ("a", "c")]}, {"links": ["x"]},
            {"direction": "both"}, {"direction": "in", "relations": []},
        ]
        found = 0
        for option in options:
            step = {name: value for name, value in option.items() if name != "max_hops"}
            if "relations" in step:
                step["relations"] = [list(pair) for pair in step["relations"]]
            for seeds in ({"k1": 1.0}, {"k8": 0.7, "k1": 0.9, "k33": 0.9}, {"k99": 1.0}):
                with self.subTest(option=option, seeds=seeds):
                    found += self.check(seeds, step, **option)
        self.assertGreater(found, 15)

    def test_filters_and_caller_scope(self):
        seeds = {"k1": 1.0, "k3": 0.8}
        where = {"lang": "en"}
        query = {"from": {"keys": seeds}, "steps": [{"repeat": [1, 3], "where": where}]}
        self.assertEqual(run_query(self.store, query)["results"],
                         self.store.expand(seeds, where=where))
        self.assertTrue(self.check(seeds, {}, scope={"where": where}))
        allowed = [f"k{i}" for i in range(90)]
        self.assertTrue(self.check(seeds, {}, scope={"allowed_keys": allowed}))


class MeaningTest(unittest.TestCase):
    """Cau hoi tren mot do thi nho chi co lien ket khai bao."""

    def setUp(self):
        self.store = EdgeStore(SMALL, WIDTH, 4)
        for key, kind, age in (("lan", "person", 30), ("minh", "person", 25), ("an", "person", None),
                               ("acme", "company", None), ("globex", "company", None),
                               ("rocket", "product", None), ("drill", "product", None)):
            self.store.upsert(key, {}, {"kind": kind, **({} if age is None else {"age": age})})
        self.store.link_many([
            ("lan", "acme", "works_at"), ("minh", "acme", "works_at", 0.5),
            ("an", "globex", "works_at"), ("acme", "rocket", "makes"),
            ("acme", "drill", "makes", 0.5), ("globex", "drill", "makes")])

    def keys(self, query):
        return [key for key, _ in run_query(self.store, query)["results"]]

    def step(self, kind, direction="out", **options):
        return {"relations": [], "links": [kind], "direction": direction, **options}

    def test_path_pattern_colleagues(self):
        query = {"from": {"keys": ["lan"]},
                 "steps": [self.step("works_at"), self.step("works_at", "in")]}
        self.assertEqual(self.keys(query), ["lan", "minh"])
        query["steps"][1]["new_only"] = True
        self.assertEqual(self.keys(query), ["minh"])

    def test_every_declared_link_is_followed_unless_limited(self):
        for i in range(12):
            self.store.upsert(f"e{i}", {})
            self.store.link(f"e{i}", "acme", "works_at")
        query = {"from": {"keys": ["acme"]}, "steps": [self.step("works_at", "in")], "count": True}
        self.assertEqual(run_query(self.store, query), {"count": 14})
        query["steps"][0]["per_node_limit"] = 5
        self.assertEqual(run_query(self.store, query), {"count": 5})

    def test_intersection_union_and_group(self):
        makers = [{"from": {"keys": [key]}, "steps": [self.step("makes", "in")]}
                  for key in ("rocket", "drill")]
        self.assertEqual(self.keys({"from": {"intersect": makers}}), ["acme"])
        self.assertEqual(self.keys({"from": {"union": makers}}), ["acme", "globex"])
        everyone = {"from": {"union": makers}, "steps": [self.step("works_at", "in")]}
        self.assertEqual(run_query(self.store, {**everyone, "group_by": "kind"}),
                         {"groups": [("person", 3)], "count": 3})
        self.assertEqual(
            run_query(self.store, {"from": {"where": {}}, "group_by": "kind", "limit": 2}),
            {"groups": [("person", 3), ("company", 2)], "count": 7})
        self.assertEqual(
            run_query(self.store, {"from": {"where": {"kind": "person"}}, "group_by": "age"}),
            {"groups": [(25, 1), (30, 1), (None, 1)], "count": 3})

    def test_order_by_attribute_puts_missing_last_both_ways(self):
        query = {"from": {"where": {"kind": "person"}}, "order": {"attribute": "age"}}
        self.assertEqual(self.keys(query), ["minh", "lan", "an"])
        query["order"]["descending"] = True
        self.assertEqual(self.keys(query), ["lan", "minh", "an"])
        query["limit"] = 1
        self.assertEqual(self.keys(query), ["lan"])

    def test_optional_step_and_final_filter(self):
        query = {"from": {"keys": ["lan"]}, "steps": [self.step("works_at", repeat=[0, 1])]}
        self.assertEqual(self.keys(query), ["lan", "acme"])
        self.assertEqual(self.keys({**query, "where": {"kind": "company"}}), ["acme"])

    def test_scope_hides_records_from_every_part_of_the_query(self):
        scope = {"kind": ["person", "product"]}
        through = {"from": {"keys": ["lan"]},
                   "steps": [self.step("works_at"), self.step("makes")]}
        self.assertEqual(self.keys(through), ["rocket", "drill"])
        self.assertEqual(run_query(self.store, through, where=scope), {"results": []})
        with self.assertRaises(KeyError):
            run_query(self.store, {"from": {"keys": ["acme"]}}, where=scope)
        everything = {"from": {"where": {}}, "count": True}
        self.assertEqual(run_query(self.store, everything, where=scope), {"count": 5})
        self.assertEqual(run_query(self.store, everything, allowed_keys=iter(["lan", "gone"])),
                         {"count": 1})
        self.assertEqual(run_query(self.store, everything), {"count": 7})     # kho khong doi

    def test_search_source_stays_inside_the_scope(self):
        unit = np.full(WIDTH, 0.25, np.float32)
        self.store.upsert("secret", {"a": unit}, {"kind": "company"})
        self.store.upsert("open", {"a": unit}, {"kind": "person"})
        query = {"from": {"search": {"field": "a", "vector": unit.tolist(), "limit": 5}}}
        self.assertEqual(self.keys(query), ["secret", "open"])
        got = run_query(self.store, query, where={"kind": "person"})["results"]
        self.assertEqual([key for key, _ in got], ["open"])

    def test_empty_inputs(self):
        for source in ({"keys": []}, {"keys": {}}, {"where": {"kind": []}},
                       {"where": {"nobody": "has"}}):
            with self.subTest(source=source):
                query = {"from": source, "steps": [self.step("makes")]}
                self.assertEqual(run_query(self.store, query), {"results": []})
        empty = EdgeStore(SMALL, WIDTH, 4)
        self.assertEqual(run_query(empty, {"from": {"where": {}}, "steps": [{}]}),
                         {"results": []})

    def test_result_is_json(self):
        query = {"from": {"keys": ["lan"]}, "steps": [self.step("works_at")], "paths": True}
        sent = json.loads(json.dumps(query))
        reply = json.loads(json.dumps(run_query(self.store, sent)))
        self.assertEqual(reply["results"][0][0], "acme")
        self.assertEqual(reply["results"][0][2][0]["link"], "works_at")


class RejectionTest(unittest.TestCase):
    def setUp(self):
        self.store = EdgeStore(SMALL, WIDTH, 4)
        self.store.upsert("a", {})
        self.store.upsert("b", {})
        self.store.link("a", "b", "x")

    def test_malformed_queries(self):
        keys = {"keys": ["a"]}
        search = {"field": "a", "vector": [0.25] * WIDTH, "limit": 3}
        nested = keys
        for _ in range(6):
            nested = {"union": [{"from": nested}]}
        bad = [
            None, [], {}, {"from": keys, "limits": 1}, {"from": {}}, {"from": {"keys": ["a"],
            "where": {}}}, {"from": {"keys": "a"}}, {"from": {"keys": [1]}},
            {"from": {"keys": {"a": 0}}}, {"from": {"keys": {"a": float("nan")}}},
            {"from": {"keys": {"a": "1"}}}, {"from": {"keys": {"a": True}}},
            {"from": {"keys": {"a": 10 ** 400}}}, {"from": {"union": []}},
            {"from": {"union": [{"from": keys, "limit": 1}]}}, {"from": nested},
            {"from": {"search": {"field": "a"}}}, {"from": {"search": {**search, "limit": 0}}},
            {"from": {"search": {**search, "field": "zz"}}},
            {"from": {"search": {**search, "vector": [1.0]}}},
            {"from": {"search": {**search, "min_score": 0}}},
            {"from": {"search": {**search, "probes": 2}}},
            {"from": keys, "steps": {}}, {"from": keys, "steps": [1]},
            {"from": keys, "steps": [{"min_strenght": 1}]},
            {"from": keys, "steps": [{"min_strength": "1"}]},
            {"from": keys, "steps": [{"links": "x"}]}, {"from": keys, "steps": [{"links": 1}]},
            {"from": keys, "steps": [{"relations": ["ca"]}]},
            {"from": keys, "steps": [{"relations": [["a", "c"]]}]},
            {"from": keys, "steps": [{"direction": "up"}]},
            {"from": keys, "steps": [{"direction": ["out"]}]},
            {"from": keys, "steps": [{"where": ["color"]}]},
            {"from": keys, "steps": [{"repeat": 2}]}, {"from": keys, "steps": [{"repeat": [2, 1]}]},
            {"from": keys, "steps": [{"repeat": [0, 0]}]}, {"from": keys, "steps": [{"beam": 0}]},
            {"from": keys, "steps": [{"per_node_limit": True}]},
            {"from": keys, "steps": [{"new_only": 1}]}, {"from": keys, "where": 1},
            {"from": keys, "limit": 0}, {"from": keys, "paths": "yes"},
            {"from": keys, "order": "key"}, {"from": keys, "order": {}},
            {"from": keys, "order": {"attribute": 1}}, {"from": keys, "count": True, "limit": 1},
            {"from": keys, "count": True, "paths": True},
            {"from": keys, "group_by": "color", "order": "score"}, {"from": keys, "group_by": ""},
        ]
        for query in bad:
            with self.subTest(query=str(query)[:80]), self.assertRaises(QueryError):
                run_query(self.store, query)

    def test_unknown_start_key(self):
        with self.assertRaises(KeyError):
            run_query(self.store, {"from": {"keys": ["ghost"]}})

    def test_message_names_the_place(self):
        query = {"from": {"keys": ["a"]}, "steps": [{}, {"direction": "up"}]}
        with self.assertRaisesRegex(QueryError, r"query\.steps\[1\]: direction"):
            run_query(self.store, query)

    def test_work_limits_fail_loudly(self):
        keys = {"keys": ["a"]}
        cases = [
            (Limits(branches=2), {"from": {"union": [{"from": keys}, {"from": keys}]}}),
            (Limits(steps=1), {"from": keys, "steps": [{}, {}]}),
            (Limits(hops=3), {"from": keys, "steps": [{"repeat": [1, 2]}, {"repeat": [1, 2]}]}),
            (Limits(keys=1), {"from": {"keys": ["a", "b"]}}),
            (Limits(nodes=1), {"from": {"where": {}}}),
            (Limits(edges=1), {"from": keys, "steps": [{}]}),
            (Limits(results=5), {"from": keys, "limit": 6}),
            (Limits(beam=5), {"from": keys, "steps": [{"beam": 6}]}),
            (Limits(per_node_limit=5), {"from": keys, "steps": [{"per_node_limit": 6}]}),
        ]
        for limits, query in cases:
            with self.subTest(limits=limits):
                run_query(self.store, query)        # voi gioi han mac dinh thi chay duoc
                with self.assertRaises(QueryError):
                    run_query(self.store, query, limits=limits)

    def test_full_scans_are_limited(self):
        unit = np.full(WIDTH, 0.25, np.float32)
        store = EdgeStore(SMALL, WIDTH, 1)
        for i in range(6):
            store.upsert(f"k{i}", {name: unit for name in "abc"})
        query = {"from": {"where": {}}, "steps": [{}]}
        self.assertTrue(run_query(store, query)["results"])
        with self.assertRaisesRegex(QueryError, "full scans"):
            run_query(store, query, limits=Limits(scans=3))


class DurableTest(unittest.TestCase):
    def setUp(self):
        self.pool = make("abc", POOL, DIM, np.random.default_rng(5))
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "store")
        self.query = {"from": {"keys": ["k0", "k1"]},
                      "steps": [{"repeat": [1, 3]}, {"direction": "both"}], "paths": True}

    def fill(self, store, count):
        for i in range(count):
            store.upsert(f"k{i}", vectors_of(self.pool, i))

    def test_same_answer_as_memory_and_after_reopen(self):
        memory = EdgeStore(CONFIG, DIM, 8)
        self.fill(memory, 80)
        with DurableStore(self.path, CONFIG, DIM, 8) as store:
            self.fill(store, 80)
            want = run_query(store, self.query)
            self.assertTrue(want["results"])
            self.assertEqual([r[0] for r in run_query(memory, self.query)["results"]],
                             [r[0] for r in want["results"]])
        with DurableStore(self.path, CONFIG, DIM, 8) as store:
            self.assertEqual(run_query(store, self.query), want)
        with self.assertRaises(StoreFailed):
            run_query(store, self.query)

    def test_queries_while_another_thread_writes(self):
        with DurableStore(self.path, CONFIG, DIM, 8, checkpoint_operations=40) as store:
            self.fill(store, 40)

            def write():
                for i in range(40, 200):
                    store.upsert(f"k{i}", vectors_of(self.pool, i))
                    store.upsert(f"k{i % 30 + 5}", vectors_of(self.pool, i + 200))

            with ThreadPoolExecutor(max_workers=1) as writer:
                writing = writer.submit(write)
                while not writing.done():
                    self.assertTrue(run_query(store, self.query)["results"])
                writing.result()        # loi o luong ghi (neu co) hien ra o day


if __name__ == "__main__":
    unittest.main()
