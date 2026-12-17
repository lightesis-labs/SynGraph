"""Dung bang GAN DUNG cho du lieu lon: chia vector thanh cum, moi cau hoi chi quet vai cum gan
nhat. Danh sach tim duoc la tap con cua danh sach that; probes = so cum thi trung ban chinh xac.
"""
from dataclasses import dataclass

import numpy as np

from .edges import write_list

CHUNK = 8192
QUERY_BLOCK = 2048


@dataclass(frozen=True)
class Ivf:
    probes: int = 8              # so cum moi cau hoi quet
    lists: int | None = None     # so cum; de None thi lay can bac hai so vector
    train_per_list: int = 64     # so vector mau moi cum khi tim tam cum
    iterations: int = 8
    seed: int = 0
    # None: them/sua mot ban ghi quet het kho nhu cu (chinh xac). So nguyen: chi quet chung ay cum
    # de tim danh sach cua ban ghi va cac danh sach no lot vao, bang canh co the sot muc. La cai dat
    # cua chi muc (ghi trong ban chup) de chay lai nhat ky cho ra cung ket qua.
    update_probes: int | None = None

    def __post_init__(self):
        if self.probes < 1 or (self.lists is not None and self.lists < 1) \
                or self.train_per_list < 1 or self.iterations < 0 \
                or (self.update_probes is not None
                    and (isinstance(self.update_probes, bool)
                         or not isinstance(self.update_probes, int) or self.update_probes < 1)):
            raise ValueError(f"invalid approximate settings: {self}")


def _nearest(matrix, rows, centroids, count):
    """Voi moi dong: 'count' cum co tam gan nhat, khong sap thu tu. [len(rows), count]."""
    out = np.empty((len(rows), count), np.int64)
    for start in range(0, len(rows), CHUNK):
        scores = matrix[rows[start:start + CHUNK]] @ centroids.T
        out[start:start + CHUNK] = np.argpartition(-scores, count - 1, axis=1)[:, :count]
    return out


def _cluster(matrix, rows, settings):
    """Phan cum theo huong (k-means tren mat cau). Tra ve tam cum va cac dong cua tung cum."""
    rng = np.random.default_rng(settings.seed)
    lists = min(settings.lists or max(round(len(rows) ** 0.5), 1), len(rows))
    sample = np.asarray(matrix[np.sort(rng.choice(
        rows, min(len(rows), lists * settings.train_per_list), replace=False))])
    centroids = sample[rng.choice(len(sample), lists, replace=False)]
    everyone = np.arange(len(sample))
    for _ in range(settings.iterations):
        labels = _nearest(sample, everyone, centroids, 1)[:, 0]
        sums = np.zeros_like(centroids)
        np.add.at(sums, labels, sample)
        length = np.linalg.norm(sums, axis=1, keepdims=True)
        centroids = np.where(length > 0, sums / np.where(length > 0, length, 1), centroids)
    labels = _nearest(matrix, rows, centroids, 1)[:, 0]
    order = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[order], np.arange(1, lists))
    return centroids, np.split(rows[order], bounds)


def cluster_rows(matrix, nodes, settings):
    """Phan cum cac dong 'nodes' co vector khac 0 (dong toan 0 khong khop voi ai). Tra ve (tam cum,
    cac dong cua tung cum, so dong duoc xep)."""
    usable = np.concatenate(
        [np.empty(0, np.int64)]
        + [part[np.any(matrix[part] != 0, axis=1)]
           for part in (nodes[s:s + CHUNK] for s in range(0, len(nodes), CHUNK))])
    if not len(usable):
        return np.empty((0, matrix.shape[1]), np.float32), [], 0
    return (*_cluster(matrix, usable, settings), len(usable))


def _search(matrix, members, queries, probed, threshold):
    """Moi cum quet mot lan cho tat ca cau hoi tro toi no. Tra ve (cau hoi, dong, diem)."""
    positions = np.repeat(np.arange(len(queries)), probed.shape[1])
    order = np.argsort(probed.ravel(), kind="stable")
    lists, starts = np.unique(probed.ravel()[order], return_index=True)
    found = [(np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32))]
    for cluster, asking in zip(lists, np.split(positions[order], starts[1:])):
        rows = members[cluster]
        if not len(rows):
            continue
        scores = queries[asking] @ matrix[rows].T
        query, column = np.nonzero(scores >= threshold)
        found.append((asking[query], rows[column], scores[query, column]))
    return tuple(np.concatenate(parts) for parts in zip(*found))


def fill_approximate(table, fields, config, alive, settings):
    """Dien moi danh sach cua cac ban ghi con song; bang dua vao phai dang rong."""
    nodes = np.flatnonzero(alive)
    clusters = {}
    for r, (query, target) in enumerate(config.relations):
        if target not in clusters:
            clusters[target] = cluster_rows(fields[target], nodes, settings)
        centroids, members, indexed = clusters[target]
        if not indexed:
            continue
        probes = min(settings.probes, len(centroids))
        # Xep cau hoi theo cum gan nhat de mot khoi cau hoi doc lai cung cac cum (do doc dia).
        primary = _nearest(fields[query], nodes, centroids, 1)[:, 0]
        ordered = nodes[np.argsort(primary, kind="stable")]
        for start in range(0, len(ordered), QUERY_BLOCK):
            block = ordered[start:start + QUERY_BLOCK]
            queries = fields[query][block]
            asked, rows, sims = _search(fields[target], members, queries,
                                        _nearest(fields[query], block, centroids, probes),
                                        config.threshold)
            keep = rows != block[asked]
            asked, rows, sims = asked[keep], rows[keep], sims[keep]
            order = np.argsort(asked, kind="stable")
            bounds = np.searchsorted(asked[order], np.arange(1, len(block)))
            for node, part in zip(block, np.split(order, bounds)):
                write_list(table, r, node, rows[part], sims[part])
