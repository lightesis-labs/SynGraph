"""Thuat toan rieng: nguoi dung viet kernel Synbit, chay tren vector va trang thai cua kho.

Xem docs/THUAT_TOAN_RIENG.md. Tep nay chi chua phan dung chung (kiem dau vao, kieu du lieu);
viec chay that nam trong CpuCompute / GpuCompute.
"""
import importlib
import os
import sys
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np

MAX_THREADS = 2 ** 31 - 1   # chi so luong (index) la i32
KINDS = {"f32": np.float32, "i32": np.int32, "u32": np.uint32}


def synbit_module(name, path=None):
    """Nap synbit.<name>; path (hoac bien moi truong SYNBIT_PATH) la thu muc chua goi synbit."""
    path = path or os.environ.get("SYNBIT_PATH")
    if path and path not in sys.path:
        sys.path.append(path)
    return importlib.import_module(f"synbit.{name}")


class AlgorithmFault(RuntimeError):
    """Kernel loi luc chay (chi so vuot bien, het ngan sach vong lap); CPU va card cung nem loi nay.
    Mang NumPy cua nguoi goi khong bi doi; State co the da ghi do."""


@dataclass(frozen=True)
class Field:
    """Vector cua mot truong, chi doc. Phan tu i cua dong t nam o i * stride + t."""
    name: str


@dataclass(frozen=True)
class Live:
    """1 neu dong dang song, 0 neu khong; do dai bang suc chua cua kho. Chi doc."""


@dataclass(frozen=True)
class Dim:
    """Tham so: so chieu cua vector."""


@dataclass(frozen=True)
class Stride:
    """Tham so: khoang cach giua hai phan tu lien tiep cua mot vector trong Field (suc chua)."""
    field: str


@dataclass(frozen=True)
class Rows:
    """Tham so: so dong da cap phat (dong song nam trong khoang nay; xem Live)."""


class Algorithm:
    """Kernel da bien dich. Dung lai duoc cho nhieu lan chay va nhieu kho."""

    def __init__(self, source, synbit_path=None):
        isa = synbit_module("isa", synbit_path)
        self.program = synbit_module("rust_core", synbit_path).compile_source(source)
        self.written = frozenset(a for op, _, a, _ in map(isa.unpack, self.program.code)
                                 if isa.NAMES[op] in isa.WRITES)

    def check(self, owner, threads, scalars, arrays, fields):
        """Kiem moi dau vao truoc khi cham toi card. Day la cho duy nhat tu choi dau vao sai,
        nen CPU va card tu choi nhu nhau. owner: compute dang chay.
        Tra ve (so luong, tham so) da chuan hoa thanh int/float cua Python."""
        program = self.program
        if isinstance(threads, (bool, np.bool_)) or not isinstance(threads, (int, np.integer)):
            raise TypeError("threads must be an integer")
        if not 0 <= threads <= MAX_THREADS:
            raise ValueError(f"threads must be between 0 and {MAX_THREADS}")
        threads = int(threads)
        if len(scalars) != len(program.scalars):
            raise ValueError(f"expected {len(program.scalars)} scalars, got {len(scalars)}")
        scalars = [self._scalar(slot, value, kind)
                   for slot, (value, kind) in enumerate(zip(scalars, program.scalars))]
        if len(arrays) != len(program.arrays):
            raise ValueError(f"expected {len(program.arrays)} arrays, got {len(arrays)}")
        arrays_seen = []
        for slot, (item, kind) in enumerate(zip(arrays, program.arrays)):
            written = slot in self.written
            if isinstance(item, Field):
                if item.name not in fields:
                    raise ValueError(f"unknown field: {item.name}")
                self._need(slot, kind, "f32", "a Field")
                self._read_only(slot, written, "a Field")
            elif isinstance(item, Live):
                if kind == "f32":
                    raise TypeError(f"array {slot}: Live holds integers, kernel declares f32")
                self._read_only(slot, written, "Live")
            elif isinstance(item, State):
                if item.kind != kind:
                    raise TypeError(f"array {slot}: state is {item.kind}, kernel declares {kind}")
                item.check_open()
                if item.owner is not owner:
                    raise ValueError(f"array {slot}: the state belongs to another compute")
                if any(item is other for other in arrays_seen):
                    raise ValueError(f"array {slot}: the same state is bound twice")
                arrays_seen.append(item)
            elif isinstance(item, np.ndarray):
                if item.dtype != KINDS[kind] or item.ndim != 1:
                    raise TypeError(f"array {slot}: need a 1-D {np.dtype(KINDS[kind])} array")
                if written and not item.flags.writeable:
                    raise ValueError(f"array {slot}: the kernel writes it but it is read-only")
                if any(isinstance(other, np.ndarray) and np.shares_memory(item, other)
                       for other in arrays_seen):
                    raise ValueError(f"array {slot}: overlaps another array argument")
                arrays_seen.append(item)
            else:
                raise TypeError(f"array {slot}: unsupported argument {type(item).__name__}")
        return threads, scalars

    @staticmethod
    def _scalar(slot, value, kind):
        """Khong ep am tham: so thuc cho i32/u32, chuoi, None, bool, so ngoai khoang deu bi tu choi
        (neu khong se bi cat/doi thanh NaN ma khong bao)."""
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"scalar {slot}: a boolean is not a number")
        if kind == "f32":
            if not isinstance(value, (int, float, np.integer, np.floating)):
                raise TypeError(f"scalar {slot}: need a number for f32, got {type(value).__name__}")
            try:
                return float(value)
            except OverflowError:
                raise ValueError(f"scalar {slot}: integer too large for f32") from None
        if not isinstance(value, (int, np.integer)):
            raise TypeError(f"scalar {slot}: need an integer for {kind}, got {type(value).__name__}")
        low, high = (-2 ** 31, 2 ** 31 - 1) if kind == "i32" else (0, 2 ** 32 - 1)
        if not low <= value <= high:
            raise ValueError(f"scalar {slot}: {int(value)} does not fit {kind}")
        return int(value)

    @staticmethod
    def _need(slot, kind, wanted, what):
        if kind != wanted:
            raise TypeError(f"array {slot}: {what} holds {wanted}, kernel declares {kind}")

    @staticmethod
    def _read_only(slot, written, what):
        if written:
            raise ValueError(f"array {slot}: {what} is read-only but the kernel writes it")

    def returned(self, words):
        """Gia tri tra ve cua cac luong theo kieu da khai bao; None neu kernel khong tra gi."""
        if self.program.returns == "none":
            return None
        return words.view(KINDS[self.program.returns]).copy()


class State:
    """Bo nho nong nam lai tren noi tinh giua cac lan chay. Tao bang compute.state()."""

    def __init__(self, owner, kind, size):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {sorted(KINDS)}")
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 0:
            raise ValueError("size must be a non-negative integer")
        self.owner, self.kind, self.size, self.closed = owner, kind, int(size), False
        # Khoa cua compute: doc/ghi/giai phong xep hang sau lan chay dang dung bo nho nay, ke ca
        # khi lan chay do den tu kho khac dung chung compute.
        self.lock = getattr(owner, "lock", None) or nullcontext()

    def check_open(self):
        if self.closed:
            raise ValueError("state is closed")

    def read(self):
        """Ban chep cua toan bo trang thai, dung kieu."""
        with self.lock:
            self.check_open()
            return self._read().view(KINDS[self.kind]).copy()

    def write(self, values):
        """Thay toan bo trang thai; phai dung kieu va do dai."""
        values = np.asarray(values)
        if values.dtype != KINDS[self.kind] or values.shape != (self.size,):
            raise ValueError(f"need {self.size} values of {np.dtype(KINDS[self.kind])}")
        with self.lock:
            self.check_open()
            self._write(np.ascontiguousarray(values).view(np.uint32))

    def free(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self._release()
                self.owner._states.remove(self)
