"""Nhat ky ghi noi tiep. Moi ban ghi: do dai, ma kiem cua do dai, ma kiem cua noi dung, noi dung.

Duoi do dang (ghi chua xong luc sap: thao tac do chua he duoc bao thanh cong) thi cat bo.
Sai ma kiem o giua tep la hong du lieu: dung lai va bao loi, khong tu bo phan phia sau.
"""
import logging
import os
import struct
import zlib

from .files import sync_directory, sync_file

MAGIC = b"FGJ1\n"
HEADER = struct.Struct("<III")

log = logging.getLogger(__name__)


class CorruptStore(RuntimeError):
    """Du lieu tren dia sai; can nguoi xem, khong tu sua."""


class Journal:
    def __init__(self, path):
        self.path = os.fspath(path)
        self._file = open(self.path, "r+b" if os.path.exists(self.path) else "w+b")
        head = self._file.read(len(MAGIC))
        if len(head) < len(MAGIC) and MAGIC.startswith(head):
            self.reset()
            sync_directory(os.path.dirname(os.path.abspath(self.path)))
        elif head != MAGIC:
            self._file.close()
            raise CorruptStore(f"not a journal file: {self.path}")

    @property
    def size(self):
        return os.fstat(self._file.fileno()).st_size

    def records(self):
        """Tra lan luot noi dung cac ban ghi nguyen ven; cat duoi do dang neu co."""
        offset, size = len(MAGIC), self.size
        while offset < size:
            self._file.seek(offset)
            header = self._file.read(HEADER.size)
            if len(header) < HEADER.size:
                break
            length, length_check, check = HEADER.unpack(header)
            if zlib.crc32(header[:4]) != length_check:
                if self._zero_from(offset):
                    break
                raise CorruptStore(f"journal header damaged at byte {offset}: {self.path}")
            end = offset + HEADER.size + length
            if end > size:
                break
            payload = self._file.read(length)
            if zlib.crc32(payload) != check:
                if self._zero_from(end):
                    break
                raise CorruptStore(f"journal record damaged at byte {offset}: {self.path}")
            yield payload
            offset = end
        if offset < size:
            log.warning("dropping %d unfinished bytes at the end of %s", size - offset, self.path)
            self._truncate(offset)

    def append(self, payload):
        """Tra ve khi noi dung da xuong dia. Ghi hong thi cat lai nhu chua ghi."""
        self.append_many([payload])

    def append_many(self, payloads):
        """Nhieu khung cu, mot lan ep dia. Sap giua chung co the giu mot phan dau lo."""
        offset = self.size
        try:
            self._file.seek(offset)
            wrote = False
            for payload in payloads:
                length = struct.pack("<I", len(payload))
                self._file.write(length + struct.pack("<II", zlib.crc32(length), zlib.crc32(payload)))
                self._file.write(payload)
                wrote = True
            if not wrote:
                return
            self._file.flush()
            sync_file(self._file.fileno())
        except OSError:
            self._truncate(offset)
            raise

    def reset(self):
        self._file.seek(0)
        self._file.write(MAGIC)
        self._truncate(len(MAGIC))

    def close(self):
        self._file.close()

    def _truncate(self, size):
        self._file.flush()
        self._file.truncate(size)
        sync_file(self._file.fileno())

    def _zero_from(self, offset):
        self._file.seek(offset)
        while chunk := self._file.read(1 << 20):
            if chunk.count(0) != len(chunk):
                return False
        return True
