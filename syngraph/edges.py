"""Canh mem giua cac ban ghi. Vector da chuan hoa (do dai 1) nen tich vo huong = cosine."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .compute import CpuCompute, best

# So dong nhieu nhat nhat ky sua giu lai; hoi xa hon thi quet 'stamps' ca bang.
LOG_ROWS = 4096


def live_search(fields, relation, node, allowed, config, compute=None):
    """Quet toan bo: chuan dung de doi chieu. Tra ve [(id, do giong)].
    compute: de None thi quet thang bang NumPy."""
    query, target = relation
    if compute is not None:
        # Xin du mot muc vi chinh ban ghi nay co the nam trong do.
        ids, sims = compute.search(fields, target, fields[query][node:node + 1], allowed,
                                   config.threshold, config.per_node_limit + 1)[0]
        other = ids != node
        return list(zip(ids[other].tolist(), sims[other].tolist()))[:config.per_node_limit]
    sims = fields[target][:len(allowed)] @ fields[query][node]
    mask = (sims >= config.threshold) & allowed
    mask[node] = False
    hit = np.flatnonzero(mask)
    ids, sims = best(hit, sims[hit], config.per_node_limit)
    return list(zip(ids.tolist(), sims.tolist()))


@dataclass
class EdgeTable:
    ids: np.ndarray    # [quan he, ban ghi, K] int32, o trong = -1
    sims: np.ndarray   # [quan he, ban ghi, K] float32
    cut: np.ndarray    # [quan he, ban ghi] bool: co the con lang gieng vuot nguong ngoai K

    def __post_init__(self):
        # Dong nao doi sau lan nao, de ban sao tren card chi chep lai phan do.
        self.version = 0
        self.stamps = np.zeros(self.cut.shape[1], np.int64)
        # Nhat ky cac lan sua gan nhat, de hoi "doi gi tu lan truoc" khong phai quet ca bang.
        # Du cho moi lan hoi tu phien ban _floor tro di.
        self._log, self._logged, self._floor = deque(), 0, 0

    def touch(self, rows):
        """Ai sua ids/sims/cut phai bao cac dong da sua."""
        self.version += 1
        self.stamps[rows] = self.version
        if not isinstance(rows, slice):
            rows = np.asarray(rows)
            if rows.dtype == bool:
                rows = np.flatnonzero(rows)
            rows = np.where(rows < 0, rows + len(self.stamps), rows)    # -1 la dong cuoi
        if isinstance(rows, slice) or rows.size > LOG_ROWS:
            self._log.clear()
            self._logged, self._floor = 0, self.version
            return
        rows = rows.astype(np.int64).reshape(-1)     # ban sao: noi goi co the sua mang cua ho
        self._log.append((self.version, rows))
        self._logged += len(rows)
        while self._logged > LOG_ROWS or len(self._log) > LOG_ROWS:
            self._floor, dropped = self._log.popleft()
            self._logged -= len(dropped)

    def changed_since(self, version):
        """Cac dong da sua sau phien ban 'version', tang dan."""
        if version < self._floor:
            return np.flatnonzero(self.stamps > version)
        recent = []
        for at, rows in reversed(self._log):
            if at <= version:
                break
            recent.append(rows)
        return np.unique(np.concatenate(recent)) if recent else np.zeros(0, np.int64)

    @classmethod
    def empty(cls, relations, rows, k):
        return cls(np.full((relations, rows, k), -1, np.int32),
                   np.zeros((relations, rows, k), np.float32),
                   np.zeros((relations, rows), bool))


def write_list(table, r, node, ids, sims):
    """Ghi danh sach cua 'node' cho quan he r tu moi ung vien da dat nguong."""
    k = table.ids.shape[2]
    top_ids, top_sims = best(ids, sims, k)
    table.ids[r, node] = -1
    table.sims[r, node] = 0
    table.ids[r, node, :len(top_ids)] = top_ids
    table.sims[r, node, :len(top_ids)] = top_sims
    table.cut[r, node] = len(ids) > k
    table.touch(node)


def set_list(table, r, node, scores, alive, threshold):
    """Ghi danh sach cua 'node' cho quan he r tu diem cua no voi moi ban ghi."""
    mask = (scores >= threshold) & alive
    mask[node] = False
    hit = np.flatnonzero(mask)
    write_list(table, r, node, hit, scores[hit])


def fill_rows(table, fields, config, r, nodes, alive, compute):
    """Tinh lai danh sach cua cac ban ghi 'nodes' cho quan he r, chi xet ban ghi con song."""
    query, target = config.relations[r]
    block = compute.block_for(len(alive))
    # K muc, them mot cho chinh no va mot de biet danh sach co bi cat khong: noi tinh chi tra ve
    # chung ay, du co bao nhieu muc dat nguong.
    limit = table.ids.shape[2] + 2
    for start in range(0, len(nodes), block):
        part = nodes[start:start + block]
        found = compute.search(fields, target, fields[query][part], alive, config.threshold, limit)
        for node, (ids, sims) in zip(part, found):
            other = ids != node
            write_list(table, r, node, ids[other], sims[other])


def build_table(fields, config, k, compute=None):
    compute = compute or CpuCompute()
    n = len(fields[config.relations[0][0]])
    table = EdgeTable.empty(len(config.relations), n, k)
    for r in range(len(config.relations)):
        fill_rows(table, fields, config, r, np.arange(n), np.ones(n, bool), compute)
    return table
