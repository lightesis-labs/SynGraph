"""Du lieu nhan tao dung chung cho test va do."""
import numpy as np


def make(names, n, dim, rng, noise=0.5):
    """Moi vector = mot 'khai niem' + nhieu; hai ban cung khai niem co cosine ~ 1/(1+noise^2)
    (mac dinh ~0,8)."""
    concepts = rng.standard_normal((max(n // 8, 1), dim), dtype=np.float32)
    concepts /= np.linalg.norm(concepts, axis=1, keepdims=True)
    fields = {}
    for name in names:
        jitter = rng.standard_normal((n, dim), dtype=np.float32) * np.float32(noise / np.sqrt(dim))
        v = concepts[rng.integers(0, len(concepts), n)] + jitter
        fields[name] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return fields
