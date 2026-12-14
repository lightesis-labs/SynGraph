"""Chi muc tim GAN DUNG: chia vector mot truong thanh cum, cau hoi chi cham cac vector o vai cum
gan nhat. Chi dung khi cau hoi yeu cau (probes); mac dinh kho van quet toan bo. Nam trong bo nho,
khong luu xuong dia: mo lai kho thi dung lai.

Ban ghi them / sua sau luc dung khong duoc xep cum: chung nam trong danh sach 'changed' va luon
duoc cham, nen van tim thay; danh sach cang dai cau hoi cang cham (dung lai chi muc de don).
"""
import numpy as np

from .ivf import cluster_rows


class SearchIndex:
    def __init__(self, matrix, used, settings):
        self.settings = settings
        self.centroids, self.members, self.indexed = cluster_rows(matrix, np.flatnonzero(used),
                                                                  settings)
        self._changed = set()
        self._sorted = np.empty(0, np.int64)    # ban da xep cua _changed; None: can xep lai

    def changed(self, row):
        self._changed.add(row)
        self._sorted = None

    def expected(self, probes):
        """So ban ghi mot cau hoi se cham, uoc luong."""
        lists = len(self.members)
        listed = self.indexed * min(probes, lists) / lists if lists else 0
        return listed + len(self._changed)

    def candidates(self, query, probes):
        """Cac dong can cham cho mot cau hoi, khong trung."""
        if self._sorted is None:
            self._sorted = np.sort(np.fromiter(self._changed, np.int64, len(self._changed)))
        lists = len(self.members)
        if not lists:
            return self._sorted
        probes = min(probes, lists)
        nearest = np.argpartition(-(self.centroids @ query), probes - 1)[:probes]
        rows = np.concatenate([self.members[i] for i in nearest])
        if len(self._sorted):
            rows = np.concatenate((rows[~np.isin(rows, self._sorted)], self._sorted))
        return rows

    def info(self):
        return {"lists": len(self.members), "indexed": self.indexed, "changed": len(self._changed),
                "probes": self.settings.probes}
