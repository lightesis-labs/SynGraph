"""Tinh diem bang MLX (thu vien mang cua Apple): tren may Apple chay bang chip do hoa.

Synbit khong dung duoc tren Mac (xem docs/THIET_KE.md), nen day la duong rieng. Ma nay da duoc
kiem tren MLX ban CPU; toc do tren chip Apple chua do.
"""
import importlib

import numpy as np

from .compute import MirroredCompute


class MlxCompute(MirroredCompute):
    def __init__(self, score_bytes=256 << 20):
        super().__init__()
        self.mx = importlib.import_module("mlx.core")
        self.device = str(self.mx.default_device())
        self.score_bytes = score_bytes

    def block_for(self, count):
        return max(self.score_bytes // (4 * max(count, 1)), 1)

    def scores(self, fields, name, queries, count, floor):
        if not len(queries) or not count:
            return np.zeros((len(queries), count), np.float32)
        vectors = self._sync(name, fields[name])
        scores = self._array(queries) @ vectors[:count].T
        self.mx.eval(scores)
        return np.array(scores)

    def _array(self, values):
        return self.mx.array(np.ascontiguousarray(values, np.float32))

    def _copy(self, matrix):
        copy = self._array(matrix)
        self.mx.eval(copy)
        return copy

    def _update(self, copy, matrix, rows):
        copy[self.mx.array(np.array(rows))] = self._array(matrix[rows])
        self.mx.eval(copy)
