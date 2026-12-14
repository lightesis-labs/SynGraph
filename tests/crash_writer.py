"""Tien trinh bi giet giua chung trong test_durable: ghi lien tuc, bao so thao tac da xong."""
import sys

import numpy as np

from support import CONFIG, DIM, make

from syngraph import DurableStore

K, POOL, CHECKPOINT_BYTES = 4, 200, 20_000


def pool():
    return make("abc", POOL, DIM, np.random.default_rng(9))


def vectors(fields, i):
    return {name: matrix[i] for name, matrix in fields.items()}


def operations():
    """Day thao tac co dinh: (khoa, chi so vector) hoac (khoa, None) de xoa."""
    rng = np.random.default_rng(21)
    alive = set()
    while True:
        key = f"key-{rng.integers(150)}"
        if key in alive and rng.random() < 0.3:
            alive.discard(key)
            yield key, None
        else:
            alive.add(key)
            yield key, int(rng.integers(POOL))


def main(directory):
    fields = pool()
    store = DurableStore(directory, CONFIG, DIM, K, checkpoint_bytes=CHECKPOINT_BYTES)
    for number, (key, i) in enumerate(operations()):
        if i is None:
            store.delete(key)
        else:
            store.upsert(key, vectors(fields, i))
        print(number, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
