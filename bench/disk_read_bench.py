"""Do doc ngau nhien tu o dia, bo qua bo nho dem cua Windows (FILE_FLAG_NO_BUFFERING), theo so luong
doc song song. Tra loi cau hoi: doc nhieu dong vector tu dia cung luc co nhanh hon doc lan luot khong.

Chay (Windows): python bench/disk_read_bench.py <thu_muc> [GiB] [ket_qua.json]
Moi luong mo tay cam rieng (SetFilePointerEx + ReadFile tren tay cam dung chung khong an toan);
ctypes tra GIL luc goi ReadFile nen cac luong chay song song that su. Tep thu tao ngau nhien,
xoa khi xong. Chi do tren o dia; chua do duong doc cua kho (memmap) khi nguoi dung doi doc nhieu."""
import ctypes
import json
import mmap
import os
import random
import sys
import threading
import time

GENERIC_READ, GENERIC_WRITE = 0x80000000, 0x40000000
CREATE_ALWAYS, OPEN_EXISTING = 2, 3
FILE_FLAG_NO_BUFFERING, FILE_FLAG_RANDOM_ACCESS = 0x20000000, 0x10000000
FILE_SHARE_READ, FILE_SHARE_WRITE = 1, 2
SECTOR = 4096
BLOCKS = (4096, 65536)
THREADS = (1, 2, 4, 8, 16, 32)
READS = {4096: 16000, 65536: 8000}      # tong so lan doc moi cau hinh
REPEATS = 3


def kernel():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    for name in ("ReadFile", "WriteFile"):
        getattr(k32, name).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                                       ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    k32.SetFilePointerEx.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                                     ctypes.c_uint32]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    return k32


def make_file(k32, path, size):
    buf = mmap.mmap(-1, 1 << 20)        # bo dem can hang trang cho NO_BUFFERING
    view = (ctypes.c_char * (1 << 20)).from_buffer(buf)
    handle = k32.CreateFileW(path, GENERIC_WRITE, 0, None, CREATE_ALWAYS, 0, None)
    for _ in range(size >> 20):
        buf.seek(0)
        buf.write(os.urandom(1 << 20))
        written = ctypes.c_uint32(0)
        if not k32.WriteFile(handle, view, 1 << 20, ctypes.byref(written), None):
            raise SystemExit(f"write failed: {ctypes.get_last_error()}")
    k32.CloseHandle(handle)
    del view
    buf.close()


def worker(k32, path, size, block, reads, seed, failures):
    buf = mmap.mmap(-1, block)
    view = (ctypes.c_char * block).from_buffer(buf)
    handle = k32.CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, None,
                             OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, None)
    rng = random.Random(seed)
    got = ctypes.c_uint32(0)
    for _ in range(reads):
        offset = rng.randrange(0, size - block) // SECTOR * SECTOR
        k32.SetFilePointerEx(handle, offset, None, 0)
        if not k32.ReadFile(handle, view, block, ctypes.byref(got), None) or got.value != block:
            failures.append(ctypes.get_last_error())
            break
    k32.CloseHandle(handle)
    del view
    buf.close()


def run(k32, path, size, block, threads, seed):
    failures = []
    per_thread = READS[block] // threads
    pool = [threading.Thread(target=worker,
                             args=(k32, path, size, block, per_thread, seed * 100 + i, failures))
            for i in range(threads)]
    start = time.perf_counter()
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    elapsed = time.perf_counter() - start
    if failures:
        raise SystemExit(f"read failed: {failures[0]}")
    return per_thread * threads / elapsed


def main():
    folder, gib = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    out = sys.argv[3] if len(sys.argv) > 3 else None
    os.makedirs(folder, exist_ok=True)
    k32, path, size = kernel(), os.path.join(folder, "rand.bin"), int(gib * (1 << 30))
    make_file(k32, path, size)
    report = {"folder": folder, "file_gib": gib, "repeats": REPEATS, "unit": "reads per second",
              "results": {}}
    try:
        for block in BLOCKS:
            for threads in THREADS:
                rates = sorted(run(k32, path, size, block, threads, seed)
                               for seed in range(1, REPEATS + 1))
                median = rates[len(rates) // 2]
                report["results"][f"{block}B_x{threads}"] = {
                    "iops_median": round(median), "mb_per_s": round(median * block / 1e6, 1),
                    "iops_all": [round(r) for r in rates]}
                print(f"{folder[:2]} block {block:6d} B, {threads:2d} threads: "
                      f"{median:9.0f} reads/s, {median * block / 1e6:7.1f} MB/s", flush=True)
    finally:
        os.remove(path)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
