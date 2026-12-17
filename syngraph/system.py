"""Thiet lap rieng cho tien trinh dang chay. Thu vien khong tu goi: may chu va bo do moi goi."""
import ctypes
import sys


def prefer_performance():
    """Windows day tien trinh chay nen sang nhan tiet kiem dien sau vai giay, lam moi phep quet
    cham di nhieu lan. Ham nay xin khong bi ha toc do. He dieu hanh khac: khong lam gi.
    Tra ve True neu Windows nhan yeu cau."""
    if sys.platform != "win32":
        return False
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG),
                    ("state", wintypes.ULONG)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                             wintypes.DWORD]
    # 4 = ProcessPowerThrottling; control 1 = toc do chay; state 0 = tat viec ha toc do.
    request = State(1, 1, 0)
    return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(request),
                                             ctypes.sizeof(request)))


def trim_working_set():
    """Tra cac trang tep da doc luc mo kho cho Windows; lan doc sau van thay du byte cu."""
    if sys.platform != "win32":
        return
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    trim = kernel.K32EmptyWorkingSet
    trim.argtypes = [wintypes.HANDLE]
    trim.restype = wintypes.BOOL
    if not trim(kernel.GetCurrentProcess()):
        import logging
        logging.getLogger(__name__).debug("could not trim reader working set", exc_info=ctypes.WinError())
