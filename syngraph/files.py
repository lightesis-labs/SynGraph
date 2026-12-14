"""Ghi xuong dia cho chac: ep dia, thay tep tron ven, khoa thu muc."""
import os
import sys
import time


def sync_file(descriptor):
    if sys.platform == "darwin":
        import fcntl
        # fsync cua macOS khong bat o dia xa bo dem cua no; F_FULLFSYNC moi lam viec do.
        fcntl.fcntl(descriptor, fcntl.F_FULLFSYNC)
    else:
        os.fsync(descriptor)


def sync_directory(path):
    """Cho viec doi ten / tao tep cung xuong dia. Windows khong cho mo thu muc kieu nay."""
    if sys.platform != "win32":
        descriptor = os.open(path, os.O_RDONLY)
        try:
            sync_file(descriptor)
        finally:
            os.close(descriptor)


def replace_file(path, write):
    """write(tep) ghi vao tep tam; chi khi da xuong dia moi doi ten de len ban cu."""
    path = os.fspath(path)
    temporary = path + ".tmp"
    with open(temporary, "wb") as f:
        write(f)
        f.flush()
        sync_file(f.fileno())
    replace_over(temporary, path)
    sync_directory(os.path.dirname(os.path.abspath(path)))


def replace_over(source, destination, attempts=20, wait=0.05):
    """os.replace; tren Windows no co the bi tu choi (PermissionError) trong choc lat khi mot
    chuong trinh khac (quet virus, lap chi muc) dang mo tep dich. Thu lai vai lan roi moi bao loi
    that; he khac khong thu lai vi PermissionError o do la loi quyen that."""
    for attempt in range(attempts):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if sys.platform != "win32" or attempt == attempts - 1:
                raise
            time.sleep(wait)


def lock_file(path):
    """Khoa doc quyen giua cac tien trinh; dong tep tra ve la nha khoa."""
    handle = open(path, "a+b")
    try:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        handle.close()
        raise RuntimeError(f"store is already open in another place: {path}") from error
    return handle
