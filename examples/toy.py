"""Vector gia cho cac vi du: moi khai niem mot chieu rieng, de doc ket qua bang mat.

Dung that thi thay vector() bang mo hinh nhung cua ban (vector float32 do dai 1) va chon nguong
(threshold) theo mo hinh do."""
import numpy as np


class Concepts:
    def __init__(self, *names):
        self.names = names
        self.dim = len(names)

    def vector(self, *wanted):
        out = np.zeros(self.dim, np.float32)
        for name in wanted:
            out[self.names.index(name)] = 1
        return out / np.linalg.norm(out)
