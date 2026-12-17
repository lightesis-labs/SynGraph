"""Chi muc tim GAN DUNG: chia vector mot truong thanh cum, cau hoi chi cham cac vector o vai cum
gan nhat. Chi dung khi cau hoi yeu cau (probes); mac dinh kho van quet toan bo. Nam trong bo nho;
DurableStore ghi no vao ban chup (state / from_state) nen mo lai kho khong phai dung lai.

Ban ghi them / sua sau luc dung khong duoc xep cum: chung nam trong danh sach 'changed' va luon
duoc cham, nen van tim thay; danh sach cang dai cau hoi cang cham (dung lai chi muc de don).

layout() / span(): thu tu cac dong xep theo cum de GpuCompute giu mot ban sao xep lien theo cum tren
card; mot cum khi do la mot khuc lien, doc nhanh hon nhat tung dong rai (compute.score_clusters).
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
        self._layout = None

    @classmethod
    def from_state(cls, settings, state, rows):
        """Nguoc voi state(). 'rows': so dong cua kho luc ghi; muc nao tro ra ngoai thi ValueError."""
        index = cls.__new__(cls)
        index.settings = settings
        index.centroids = state["centroids"]
        sizes = state["sizes"]
        members = state["members"]
        changed = state["changed"]
        if index.centroids.ndim != 2 or len(index.centroids) != len(sizes) \
                or int(sizes.sum()) != len(members) or (sizes < 0).any():
            raise ValueError("the saved search index does not fit together")
        for rows_found in (members, changed):
            if len(rows_found) and (rows_found.min() < 0 or rows_found.max() >= rows):
                raise ValueError("the saved search index points outside the stored rows")
        index.members = np.split(members, np.cumsum(sizes)[:-1]) if len(sizes) else []
        index.indexed = int(state["indexed"])
        index._changed = set(changed.tolist())
        index._sorted = None
        index._layout = None
        return index

    def state(self):
        """Cac mang de ghi vao ban chup (np.savez); moi mang chi la so."""
        changed = np.sort(np.fromiter(self._changed, np.int64, len(self._changed)))
        return {"centroids": self.centroids,
                "sizes": np.fromiter((len(part) for part in self.members), np.int64,
                                     len(self.members)),
                "members": np.concatenate([np.empty(0, np.int64)] + list(self.members)),
                "changed": changed, "indexed": np.int64(self.indexed)}

    def changed(self, row):
        self._changed.add(row)
        self._sorted = None

    def expected(self, probes):
        """So ban ghi mot cau hoi se cham, uoc luong."""
        lists = len(self.members)
        listed = self.indexed * min(probes, lists) / lists if lists else 0
        return listed + len(self._changed)

    def nearest(self, query, probes):
        """Cac cum co tam gan 'query' nhat (toi da 'probes' cum, khong sap thu tu)."""
        probes = min(probes, len(self.members))
        return np.argpartition(-(self.centroids @ query), probes - 1)[:probes]

    def changed_rows(self):
        """Cac dong them / sua sau luc dung (tang dan): luon duoc cham, vector trong cum da cu."""
        if self._sorted is None:
            self._sorted = np.sort(np.fromiter(self._changed, np.int64, len(self._changed)))
        return self._sorted

    def layout(self):
        """(dong xep theo cum, diem bat dau cua tung cum trong do): cum i la order[start[i]:start[i+1]].
        Card giu mot ban sao vector theo thu tu nay de moi cum nam lien khoi."""
        if self._layout is None:
            sizes = np.fromiter((len(part) for part in self.members), np.int64, len(self.members))
            self._layout = (np.concatenate([np.empty(0, np.int64)] + list(self.members)),
                            np.concatenate(([0], np.cumsum(sizes))))
        return self._layout

    def span(self, clusters):
        """Cac vi tri trong layout() cua moi dong cua cac cum 'clusters'."""
        _, starts = self.layout()
        lengths = starts[clusters + 1] - starts[clusters]
        shift = np.repeat(starts[clusters] - (np.cumsum(lengths) - lengths), lengths)
        return np.arange(int(lengths.sum())) + shift

    def candidates(self, query, probes):
        """Cac dong can cham cho mot cau hoi, khong trung."""
        changed = self.changed_rows()
        if not len(self.members):
            return changed
        rows = np.concatenate([self.members[i] for i in self.nearest(query, probes)])
        if len(changed):
            rows = np.concatenate((rows[~np.isin(rows, changed)], changed))
        return rows

    def info(self):
        return {"lists": len(self.members), "indexed": self.indexed, "changed": len(self._changed),
                "probes": self.settings.probes}
