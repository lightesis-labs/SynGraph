"""Noi chua vector goc float32: trong RAM, hoac tep anh xa vao bo nho (du lieu lon hon RAM).

resize() tra ve moi truong mot mang [capacity, dim] giu nguyen cac dong cu.
keeps_rows: kho khong duoc ghi de dong ma ban chup tren dia con dung (xem durable.py).
wrote(): kho bao moi lan ghi mot dong; tep tren dia dung de giu ma kiem (CRC32) tung dong.
"""
import logging
import os
import zlib

import numpy as np

from .files import sync_directory, sync_file

log = logging.getLogger(__name__)


class VectorFileDamaged(ValueError):
    """Mot dong vector tren dia khac ma kiem da ghi luc chup."""

    def __init__(self, name, row):
        super().__init__(f"vector file of field {name} is damaged at row {row} "
                         "(checksum differs from the one saved at the last snapshot)")
        self.name, self.row = name, row


class MemoryVectors:
    keeps_rows = False

    def resize(self, names, fields, capacity, dim):
        grown = {name: np.zeros((capacity, dim), np.float32) for name in names}
        for name, matrix in (fields or {}).items():
            grown[name][:len(matrix)] = matrix
        return grown

    def wrote(self, name, row, vector):
        pass


class DiskVectors:
    """Moi truong mot tep; ten tep theo thu tu truong nen ten truong khong lot vao duong dan.

    Giu them ma kiem CRC32 cua tung dong (crc[truong, dong]), cap nhat moi lan ghi. Ban chup luu
    ma kiem cua cac dong con song; khi mo lai so lai de bat byte/bit hong tren dia. Dong con song
    trong ban chup khong bi ghi de cho den ban chup ke tiep (durable.py) nen ma kiem do dung."""

    keeps_rows = True

    def __init__(self, directory):
        self.directory = os.fspath(directory)
        os.makedirs(self.directory, exist_ok=True)
        self.names = []
        self.crc = np.zeros((0, 0), np.uint32)

    def path(self, index):
        return os.path.join(self.directory, f"field_{index}.f32")

    def holds(self, names, rows, dim):
        """Moi tep co du 'rows' dong khong. Tep cut ma cu anh xa thi se bi lap so 0 am tham."""
        return all(os.path.isfile(self.path(i)) and os.path.getsize(self.path(i)) >= 4 * rows * dim
                   for i in range(len(names)))

    def resize(self, names, fields, capacity, dim):
        for matrix in (fields or {}).values():
            matrix.flush()
        grown = {}
        for i, name in enumerate(names):
            mode = "r+" if os.path.exists(self.path(i)) else "w+"
            grown[name] = np.memmap(self.path(i), np.float32, mode, shape=(capacity, dim))
        crc = np.zeros((len(names), capacity), np.uint32)
        kept = min(self.crc.shape[1], capacity)
        crc[:self.crc.shape[0], :kept] = self.crc[:, :kept]
        self.names, self.crc = list(names), crc
        return grown

    def wrote(self, name, row, vector):
        self.crc[self.names.index(name), row] = zlib.crc32(vector)

    def checksums(self, rows):
        """Ma kiem cua 'rows' dong dau, de luu vao ban chup."""
        return self.crc[:, :rows].copy()

    def adopt(self, fields, alive, saved=None):
        """Goi khi mo lai, truoc khi chay lai nhat ky. Co 'saved' (ma kiem cua ban chup): so lai
        tung dong con song, sai thi bao VectorFileDamaged. Khong co (ban chup cu chua luu ma kiem):
        tinh tu tep nhu dang co, tuc la tin tep o lan mo nay; tu ban chup sau se duoc bao ve."""
        rows = len(alive)
        if saved is not None and saved.shape != (len(self.names), rows):
            raise ValueError(f"saved checksums have shape {saved.shape}, expected "
                             f"{(len(self.names), rows)}")
        alive_rows = np.flatnonzero(alive)
        for i, name in enumerate(self.names):
            matrix = fields[name]
            found = np.zeros(rows, np.uint32)
            for row in alive_rows.tolist():
                found[row] = zlib.crc32(matrix[row])
            if saved is not None:
                bad = alive_rows[found[alive_rows] != saved[i][alive_rows]]
                if len(bad):
                    raise VectorFileDamaged(name, int(bad[0]))
            self.crc[i, :rows] = found
        if saved is None and rows:
            log.warning("snapshot has no vector checksums (older store); trusting the vector "
                        "files in %s as they are", self.directory)

    def flush(self, fields):
        for i, matrix in enumerate(fields.values()):
            matrix.flush()
            with open(self.path(i), "r+b") as f:
                sync_file(f.fileno())
        sync_directory(self.directory)
