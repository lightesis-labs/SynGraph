"""Canh mem giua cac ban ghi. Vector da chuan hoa (do dai 1) nen tich vo huong = cosine."""
from dataclasses import dataclass

import numpy as np

from .compute import CpuCompute


def best(ids, sims, limit):
    """limit muc giong nhat; bang diem thi id nho truoc."""
    order = np.lexsort((ids, -sims))[:limit]
    return ids[order], sims[order]


def live_search(fields, relation, node, allowed, config, compute=None):
    """Quet toan bo: chuan dung de doi chieu. Tra ve [(id, do giong)].
    compute: de None thi quet thang bang NumPy."""
    query, target = relation
    if compute is None:
        sims = fields[target][:len(allowed)] @ fields[query][node]
    else:
        sims = compute.scores(fields, target, fields[query][node:node + 1], len(allowed),
                              config.threshold)[0]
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
    for start in range(0, len(nodes), block):
        part = nodes[start:start + block]
        found = compute.hits(fields, target, fields[query][part], len(alive), config.threshold)
        for node, (ids, sims) in zip(part, found):
            keep = alive[ids] & (ids != node)
            write_list(table, r, node, ids[keep], sims[keep])


def build_table(fields, config, k, compute=None):
    compute = compute or CpuCompute()
    n = len(fields[config.relations[0][0]])
    table = EdgeTable.empty(len(config.relations), n, k)
    for r in range(len(config.relations)):
        fill_rows(table, fields, config, r, np.arange(n), np.ones(n, bool), compute)
    return table
