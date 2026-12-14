"""Ai duoc lam gi: moi ma truy cap mot vai (doc / ghi / quan tri) va tuy chon mot pham vi theo
thuoc tinh. May chu ep pham vi; yeu cau cua nguoi goi chi thu hep them, khong noi rong duoc.

Ma bi mat khong nam trong cau hinh: moi nguoi dung ghi ten bien moi truong chua ma.
"""
import hmac
from dataclasses import dataclass

from syngraph import EdgeStore

READ, WRITE, ADMIN = 1, 2, 3
ROLES = {"read": READ, "write": WRITE, "admin": ADMIN}


@dataclass(frozen=True)
class User:
    role: int
    scope: dict | None = None     # {ten thuoc tinh: [gia tri duoc phep]}; None: moi ban ghi

    def allows(self, attributes):
        """Ban ghi co thuoc tinh nay co trong pham vi khong."""
        return self.scope is None or all(
            name in attributes and attributes[name] in values
            for name, values in self.scope.items())

    def narrow(self, where):
        """Gop bo loc cua yeu cau voi pham vi: chi con phan thoa ca hai."""
        if self.scope is None:
            return where
        if where is None:
            return self.scope
        asked = EdgeStore.check_where(where)
        return {**asked, **{name: [v for v in values if name not in asked or v in asked[name]]
                            for name, values in self.scope.items()}}


def load_users(entries, main_token, environ):
    """[(ma, User)]. entries: muc 'users' cua cau hinh; main_token: ma quan tri chung (co the None).
    Sai bat ky dieu gi thi bao loi de may chu khong khoi dong voi quyen khac y muon."""
    users = [(main_token, User(ADMIN))] if main_token else []
    if not isinstance(entries, list):
        raise ValueError("users must be a list")
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {"token_env", "role", "where"} \
                or not isinstance(entry.get("token_env"), str) or entry.get("role") not in ROLES:
            raise ValueError("each user needs 'token_env', 'role' (read, write or admin) and "
                             "optionally 'where'")
        name, role = entry["token_env"], ROLES[entry["role"]]
        token = environ.get(name)
        if not token:
            raise ValueError(f"environment variable {name} (user token) is not set")
        if any(token == other for other, _ in users):
            raise ValueError(f"the token in {name} is already used by another user")
        scope = None
        if "where" in entry:
            try:
                scope = EdgeStore.check_where(entry["where"])
            except TypeError as error:
                raise ValueError(f"user {name}: {error}") from error
            if not scope:
                raise ValueError(f"user {name}: an empty 'where' restricts nothing; remove it")
            if role == ADMIN:
                raise ValueError(f"user {name}: an admin sees everything; 'where' is not allowed")
        users.append((token, User(role, scope)))
    return users


def find_user(users, header):
    """Nguoi dung ung voi dong Authorization; None neu sai. So moi ma de thoi gian khong lo ma."""
    given = header.encode("utf-8", "surrogateescape")
    found = None
    for token, user in users:
        if hmac.compare_digest(given, f"Bearer {token}".encode("utf-8")):
            found = user
    return found
