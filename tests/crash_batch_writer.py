"""Tien trinh con ghi lo, chi bao tong so ban ghi sau khi lo da thanh cong."""
import sys

from crash_writer import POOL, K, pool, vectors
from support import CONFIG, DIM

from syngraph import DurableStore

BATCH = 8


def main(directory):
    fields = pool()
    store = DurableStore(directory, CONFIG, DIM, K, checkpoint_operations=32)
    start = 0
    while True:
        store.upsert_many([(str(i), vectors(fields, i % POOL)) for i in range(start, start + BATCH)])
        start += BATCH
        print(start, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
