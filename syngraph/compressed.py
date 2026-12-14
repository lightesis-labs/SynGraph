"""Quet tren ban nen int8 (ton 1/4 bo nho), tinh lai bang float32 nhung dong co the dat nguong.

Voi v^ la ban giai nen cua v: |q.v - q.v^| <= |q| * |v - v^|. Luu |v - v^| cua tung vector nen
dong nao co diem gan dung + can sai so < floor thi chac chan khong dat; cac dong con lai doc
vector goc (co the nam tren dia) de tinh chinh xac.
"""
from typing import NamedTuple

import numpy as np

from .compute import MirroredCompute

CHUNK = 4096


class Codes(NamedTuple):
    codes: np.ndarray    # [dong, dim] int8
    scale: np.ndarray    # [dong] float32
    error: np.ndarray    # [dong] float32, do dai cua v - v^


def encode(vectors):
    scale = np.abs(vectors).max(axis=1) / np.float32(127)
    codes = np.rint(vectors / np.where(scale > 0, scale, 1)[:, None]).astype(np.int8)
    error = np.linalg.norm(vectors - codes * scale[:, None], axis=1)
    return Codes(codes, scale.astype(np.float32), error.astype(np.float32))


class CompressedCompute(MirroredCompute):
    def __init__(self, block=2000):
        super().__init__()
        self.block = block

    def block_for(self, count):
        return self.block

    def scores(self, fields, name, queries, count, floor):
        out = np.zeros((len(queries), count), np.float32)
        if not len(queries) or not count:
            return out
        matrix = fields[name]
        codes, scale, error = self._sync(name, matrix)
        norms = np.linalg.norm(queries, axis=1)
        rounding = matrix.shape[1] * np.finfo(np.float32).eps    # can sai so lam tron float32
        asked, rows = [], []
        for start in range(0, count, CHUNK):
            part = slice(start, min(start + CHUNK, count))
            # Nhan 'scale' sau phep nhan ma tran: B x CHUNK so, nho hon nhieu so voi CHUNK x dim.
            approximate = (queries @ codes[part].astype(np.float32).T) * scale[part]
            out[:, part] = approximate
            query, row = np.nonzero(approximate + norms[:, None] * error[part] + rounding >= floor)
            asked.append(query)
            rows.append(row + start)
        asked, rows = np.concatenate(asked), np.concatenate(rows)
        order = np.argsort(rows, kind="stable")      # doc vector goc theo thu tu tren dia
        for start in range(0, len(order), CHUNK):
            pick = order[start:start + CHUNK]
            out[asked[pick], rows[pick]] = np.einsum(
                "ij,ij->i", matrix[rows[pick]], queries[asked[pick]])
        return out

    def _copy(self, matrix):
        copy = Codes(np.empty(matrix.shape, np.int8), np.empty(len(matrix), np.float32),
                     np.empty(len(matrix), np.float32))
        for start in range(0, len(matrix), CHUNK):
            part = slice(start, start + CHUNK)
            copy.codes[part], copy.scale[part], copy.error[part] = encode(matrix[part])
        return copy

    def _update(self, copy, matrix, rows):
        copy.codes[rows], copy.scale[rows], copy.error[rows] = encode(matrix[rows])
