"""Truy van khai bao: mot doi tuong JSON/dict mo ta diem xuat phat, cac buoc di va cach tra ket
qua. Mo ta day du va vi du: docs/TRUY_VAN.md.

Diem giong expand(): diem con = diem cha x do manh canh x hop_decay, moi nut giu duong cho diem
cao nhat, bang diem thi dong nho truoc. Ban Python nay la chuan de doi chieu.
"""
import copy
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from .durable import DurableStore
from .traverse import hop, ranked

SOURCES = ("keys", "search", "where", "union", "intersect")
BRANCH_FIELDS = ("from", "steps", "where")
QUERY_FIELDS = (*BRANCH_FIELDS, "order", "limit", "paths", "count", "group_by")
STEP_FIELDS = ("relations", "links", "direction", "min_strength", "where", "beam",
               "per_node_limit", "repeat", "new_only")
SEARCH_FIELDS = ("field", "vector", "limit", "min_score", "probes")


class QueryError(ValueError):
    """Truy van sai cau truc, sai gia tri, hoac vuot gioi han."""


@dataclass(frozen=True)
class Limits:
    """Chan khoi luong viec cua mot truy van; noi goi (vd may chu) chinh, truy van khong chinh
    duoc. Vuot thi bao QueryError, khong cat bot am tham."""
    depth: int = 4              # union/intersect long nhau
    branches: int = 32          # tong so nhanh
    steps: int = 16             # tong so buoc
    hops: int = 32              # tong so chang (cong max cua cac repeat)
    keys: int = 10_000          # khoa xuat phat cua mot nhanh
    nodes: int = 100_000        # so nut cua mot tap trung gian
    edges: int = 1_000_000      # tong so canh doc
    scans: int = 2_000          # so lan phai quet toan bo vi danh sach lang gieng bi cat
    beam: int = 100_000
    per_node_limit: int = 10_000
    results: int = 10_000       # "limit" lon nhat


def run_query(store, query, *, allowed_keys=None, where=None, limits=Limits()):
    """Chay mot truy van tren EdgeStore hoac DurableStore (giu khoa cua kho suot truy van).

    Tra ve {"results": [(khoa, diem)]}, them duong di (khoa, diem, duong) neu "paths": true;
    "count": true tra {"count": n}; "group_by" tra {"groups": [(gia tri, so)], "count": n}.

    allowed_keys, where: pham vi cua noi goi (vd phan quyen), khong nam trong truy van. Ban ghi
    ngoai pham vi coi nhu khong ton tai: khong xuat phat, khong di qua, khong tra ve.
    Loi: QueryError (truy van sai), KeyError (khoa xuat phat khong co)."""
    if isinstance(store, DurableStore):
        with store._mutex:
            return run_query(store._usable(), query, allowed_keys=allowed_keys, where=where,
                             limits=limits)
    scope = {"allowed_keys": None if allowed_keys is None else list(allowed_keys), "where": where}
    mask = store._allowed(**scope)
    if mask is not None:
        store = copy.copy(store)        # chi doc: cung du lieu, "con song" bi thu vao pham vi
        store.alive = store._used() & mask
    return _Run(store, scope, limits).answer(query)


def _object(value, at, fields):
    if not isinstance(value, Mapping):
        raise QueryError(f"{at}: must be an object")
    unknown = [name for name in value if name not in fields]
    if unknown:
        raise QueryError(f"{at}: unknown fields {unknown}; allowed: {list(fields)}")
    return value


def _list(value, at):
    if not isinstance(value, (list, tuple)):
        raise QueryError(f"{at}: must be a list")
    return value


def _integer(value, at, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise QueryError(f"{at}: must be an integer from {low} to {high}")
    return value


def _boolean(value, at):
    if not isinstance(value, bool):
        raise QueryError(f"{at}: must be true or false")
    return value


def _number(value, at):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QueryError(f"{at}: must be a number")
    return value


def _checked(at, work, *arguments):
    """Goi ham kiem/tinh cua kho; loi gia tri cua no duoc gan vi tri trong truy van."""
    try:
        return work(*arguments)
    except (TypeError, ValueError, OverflowError) as error:
        raise QueryError(f"{at}: {error}") from error


class _Run:
    """Mot lan chay. Tap nut la {dong: (diem, vet)} theo thu tu hang; vet la None hoac
    (vet truoc, dong cha, quan he, do manh, dong) de dung duong di."""

    def __init__(self, store, scope, limits):
        self.store, self.scope, self.limits = store, scope, limits
        self.visible = store._used()
        self.paths = False
        self.used = {"branches": 0, "steps": 0, "hops": 0, "edges": 0}
        self.stats = {}

    def answer(self, query):
        query = _object(query, "query", QUERY_FIELDS)
        self.paths = _boolean(query.get("paths", False), "paths")
        counting = _boolean(query.get("count", False), "count")
        group = query.get("group_by")
        if group is not None:
            _checked("group_by", self.store._check_attribute_name, group)
        if counting or group is not None:
            refused = ["order", "paths"] + ([] if group is not None else ["limit"])
            found = [name for name in refused if query.get(name)]
            if found:
                raise QueryError(f"query: {found} cannot be used with count/group_by")
        order = self._order(query.get("order", "score"))
        limit = query.get("limit")
        if limit is not None:
            _integer(limit, "limit", 1, self.limits.results)
        nodes = self.branch(query, "query", 0)
        if group is not None:
            return self._groups(nodes, group, limit)
        if counting:
            return {"count": len(nodes)}
        found = self._sorted(nodes, order)
        found = found[:self.store.config.max_results if limit is None else limit]
        return {"results": [self._result(row, *nodes[row]) for row in found]}

    def branch(self, spec, at, depth):
        self._spend("branches", 1, at)
        if "from" not in spec:
            raise QueryError(f"{at}: 'from' is missing")
        nodes = self.source(spec["from"], f"{at}.from", depth)
        self._check_size(nodes, at)
        seen = set(nodes)
        for i, step in enumerate(_list(spec.get("steps", []), f"{at}.steps")):
            nodes = self.step(step, nodes, seen, f"{at}.steps[{i}]")
        if spec.get("where") is not None:
            mask = self._where(spec["where"], f"{at}.where")
            nodes = {row: value for row, value in nodes.items() if mask[row]}
        return nodes

    def source(self, spec, at, depth):
        spec = _object(spec, at, SOURCES)
        if len(spec) != 1:
            raise QueryError(f"{at}: give exactly one of {list(SOURCES)}")
        (kind, value), = spec.items()
        at = f"{at}.{kind}"
        if kind == "keys":
            return self._from_keys(value, at)
        if kind == "search":
            return self._from_search(value, at)
        if kind == "where":
            rows = np.flatnonzero(self.visible & self._where(value, at))
            return {row: (1.0, None) for row in rows.tolist()}
        return self._combine(kind, value, at, depth + 1)

    def _from_keys(self, value, at):
        """Danh sach khoa (diem 1) hoac {khoa: diem}; giu thu tu da cho nhu expand()."""
        if isinstance(value, (list, tuple)):
            if not all(isinstance(key, str) for key in value):
                raise QueryError(f"{at}: keys must be strings")
            value = dict.fromkeys(value, 1.0)
        elif not isinstance(value, Mapping):
            raise QueryError(f"{at}: must be a list of keys or an object of key: score")
        if len(value) > self.limits.keys:
            raise QueryError(f"{at}: at most {self.limits.keys} keys")
        for key, score in value.items():
            _number(score, f"{at}[{key!r}]")
        for key in value:
            row = self.store.rows.get(key)
            if row is None or not self.visible[row]:
                raise KeyError(key)
        seeds = _checked(at, self.store._seed_rows, value)
        return {row: (score, None) for row, score in seeds.items()}

    def _from_search(self, value, at):
        spec = _object(value, at, SEARCH_FIELDS)
        missing = [name for name in ("field", "vector", "limit") if name not in spec]
        if missing:
            raise QueryError(f"{at}: missing {missing}")
        limit = _integer(spec["limit"], f"{at}.limit", 1, self.limits.nodes)
        min_score = spec.get("min_score")
        if min_score is not None:
            _number(min_score, f"{at}.min_score")
        # Dua ca pham vi vao search(): tim gan dung voi bo loc hep thi no quet chinh xac.
        found = _checked(at, lambda: self.store.search(
            spec["vector"], spec["field"], limit, min_score, probes=spec.get("probes"),
            **self.scope))
        return {self.store.rows[key]: (score, None) for key, score in found}

    def _combine(self, kind, value, at, depth):
        """union: nut co trong bat ky nhanh nao, lay diem cao nhat. intersect: nut co trong moi
        nhanh, lay diem thap nhat (mat xich yeu nhat). Duong di la cua nhanh cho diem do; bang
        diem thi nhanh dung truoc."""
        if depth > self.limits.depth:
            raise QueryError(f"{at}: branches nested deeper than {self.limits.depth}")
        specs = _list(value, at)
        if not specs:
            raise QueryError(f"{at}: needs at least one branch")
        branches = [self.branch(_object(spec, f"{at}[{i}]", BRANCH_FIELDS), f"{at}[{i}]", depth)
                    for i, spec in enumerate(specs)]
        merged = dict(branches[0])
        for other in branches[1:]:
            if kind == "union":
                for row, found in other.items():
                    if row not in merged or found[0] > merged[row][0]:
                        merged[row] = found
            else:
                merged = {row: other[row] if other[row][0] < found[0] else found
                          for row, found in merged.items() if row in other}
        self._check_size(merged, at)
        return _in_rank_order(merged)

    def step(self, spec, nodes, seen, at):
        spec = _object(spec, at, STEP_FIELDS)
        self._spend("steps", 1, at)
        repeat = spec.get("repeat")
        low, high = (1, 1) if repeat is None else self._repeat(repeat, f"{at}.repeat")
        self._spend("hops", high, at)
        new_only = _boolean(spec.get("new_only", False), f"{at}.new_only")
        beam = spec.get("beam")
        if beam is not None:
            _integer(beam, f"{at}.beam", 1, self.limits.beam)
        elif repeat is not None:
            beam = self.store.config.beam       # nhu expand()
        neighbors, kinds, allowed = self._edges(spec, repeat is None, at)

        # Buoc thuong: moi nut ke deu tinh. Buoc lap: nhu expand(), khong quay lai nut da toi.
        visited = set(nodes) if repeat is not None else set()
        if new_only:
            visited |= seen
        found = {}
        if low == 0:
            found = {row: value for row, value in nodes.items()
                     if allowed is None or allowed[row]}
        frontier = nodes
        for number in range(1, high + 1):
            frontier = self._hop(frontier, neighbors, kinds, visited, at)
            seen.update(frontier)
            if repeat is not None:
                visited.update(frontier)
            if number >= low:
                found.update(frontier)
                self._check_size(found, at)
            if beam is not None:
                frontier = dict(list(frontier.items())[:beam])
            if not frontier:
                break
        if repeat is None:
            return frontier
        return _in_rank_order(found)

    def _repeat(self, value, at):
        if len(_list(value, at)) != 2:
            raise QueryError(f"{at}: must be [min, max]")
        high = _integer(value[1], f"{at}[1]", 1, self.limits.hops)
        return _integer(value[0], f"{at}[0]", 0, high), high

    def _edges(self, spec, exact, at):
        """(ham lang gieng, cac quan he se di, mat na where hoac None) cua mot buoc. Kiem tuy chon
        bang dung ham cua expand(). Buoc thuong (exact) doc het lien ket khai bao; con lai moi nut
        chi lay per_node_limit canh manh nhat cua moi quan he."""
        per_node = spec.get("per_node_limit")
        if per_node is not None:
            _integer(per_node, f"{at}.per_node_limit", 1, self.limits.per_node_limit)
        options = {name: spec.get(name) for name in ("min_strength", "relations", "links")}
        options["direction"] = spec.get("direction", "out")
        if options["links"] is not None:
            _list(options["links"], f"{at}.links")
        if options["relations"] is not None:
            for pair in _list(options["relations"], f"{at}.relations"):
                if len(_list(pair, f"{at}.relations")) != 2:
                    raise QueryError(f"{at}.relations: each is [query field, target field]")
        where = spec.get("where")
        similar = self._per_node(per_node or self.store.config.per_node_limit)
        neighbors, _, kinds = _checked(
            at, lambda: similar._walk(None, self.stats, where, **options))
        allowed = self.store._allowed(None, where)
        if exact and per_node is None:
            declared = self._per_node(max(len(self.store.keys), 1))
            linked = declared.neighbors(allowed, None, options["min_strength"])
            by_similarity = neighbors

            def neighbors(node, kind):
                return (by_similarity if isinstance(kind, int) else linked)(node, kind)
        return neighbors, kinds, allowed

    def _per_node(self, limit):
        """Kho nhu cu nhung moi nut lay toi da 'limit' canh cho moi quan he."""
        view = copy.copy(self.store)
        view.config = replace(self.store.config, per_node_limit=limit)
        return view

    def _hop(self, frontier, neighbors, kinds, visited, at):
        def counted(node, kind):
            got = neighbors(node, kind)
            self._spend("edges", len(got) + 1, at)     # tra ma khong co canh cung ton
            if self.stats.get("fallback", 0) > self.limits.scans:
                raise QueryError(f"{at}: too many full scans (more than {self.limits.scans}); "
                                 "narrow the query or lower per_node_limit/beam")
            return got
        via = {} if self.paths else None
        scores = {row: value[0] for row, value in frontier.items()}
        step = hop(scores, counted, kinds, self.store.config.hop_decay, visited, via)
        self._check_size(step, at)
        trails = {}
        if via is not None:
            trails = {row: (frontier[parent][1], parent, kind, strength, row)
                      for row, (parent, kind, strength) in via.items()}
        return {row: (score, trails.get(row)) for row, score in ranked(step)}

    def _where(self, where, at):
        return _checked(at, self.store._where_mask, _checked(at, self.store.check_where, where))

    def _spend(self, name, amount, at):
        self.used[name] += amount
        limit = getattr(self.limits, name)
        if self.used[name] > limit:
            raise QueryError(f"{at}: query needs more than {limit} {name}")

    def _check_size(self, nodes, at):
        if len(nodes) > self.limits.nodes:
            raise QueryError(f"{at}: more than {self.limits.nodes} records at once; "
                             "add a filter or a beam")

    def _order(self, order):
        """None: theo diem. (ten thuoc tinh, giam dan) neu xep theo thuoc tinh."""
        if order == "score":
            return None
        if not isinstance(order, Mapping):
            raise QueryError("order: must be 'score' or {'attribute': name, 'descending': bool}")
        _object(order, "order", ("attribute", "descending"))
        if "attribute" not in order:
            raise QueryError("order: 'attribute' is missing")
        _checked("order.attribute", self.store._check_attribute_name, order["attribute"])
        return order["attribute"], _boolean(order.get("descending", False), "order.descending")

    def _attribute(self, row, name):
        return self.store.attributes.get(self.store.keys[row], {}).get(name)

    def _sorted(self, nodes, order):
        """Cac dong theo thu tu tra ve. Xep theo thuoc tinh: ban ghi thieu thuoc tinh dung cuoi
        (ca khi giam dan); cung gia tri thi diem cao roi dong nho truoc."""
        rows = [row for row, _ in ranked({row: value[0] for row, value in nodes.items()})]
        if order is None:
            return rows
        name, descending = order
        having = [row for row in rows if self._attribute(row, name) is not None]
        having.sort(key=lambda row: _value_key(self._attribute(row, name)), reverse=descending)
        return having + [row for row in rows if self._attribute(row, name) is None]

    def _groups(self, nodes, name, limit):
        counts = {}
        for row in nodes:
            value = self._attribute(row, name)
            counts[value] = counts.get(value, 0) + 1
        groups = sorted(counts.items(), key=lambda item: (
            -item[1], item[0] is None, () if item[0] is None else _value_key(item[0])))
        return {"groups": groups[:limit], "count": len(nodes)}

    def _result(self, row, score, trail):
        key = self.store.keys[row]
        if not self.paths:
            return key, score
        steps = []
        while trail is not None:
            before, parent, kind, strength, to = trail
            steps += self.store._path_to(to, {to: (parent, kind, strength)})
            trail = before
        return key, score, steps[::-1]


def _in_rank_order(nodes):
    return {row: nodes[row] for row, _ in ranked({row: v[0] for row, v in nodes.items()})}


def _value_key(value):
    """Thuoc tinh la so nguyen hoac chuoi: so truoc, chuoi sau."""
    return isinstance(value, str), value
