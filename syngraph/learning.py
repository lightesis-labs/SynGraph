"""Hệ số học được phủ lên trọng số liên kết: trọng số dùng = min(1, trọng số khai báo x hệ số).

Quy tắc (xem docs/LO_TRINH.md, giai đoạn P3):
- Hệ số nằm trong [FLOOR, CAP], mặc định 1 (không đổi). Trần chặn việc tự củng cố vô hạn.
- Chỉ đổi khi có xác nhận từ ngoài: mỗi lần củng cố phải kèm 'evidence' (ai/cái gì xác nhận).
- Suy giảm: kéo mọi hệ số về 1 theo một tỉ lệ, do người gọi chủ động gọi (không theo đồng hồ,
  nên chạy lại nhật ký cho đúng kết quả cũ).
- Phiên bản: mỗi thao tác tăng 'version' và giữ giá trị cũ để quay lui; chỉ giữ MAX_HISTORY gần nhất.
Chỉ liên kết do người dùng khai báo có hệ số; cạnh "giống nhau" tính sẵn thì không.
"""
import math

FLOOR, CAP = 0.25, 4.0
DEFAULT_RATE = 0.1
MAX_HISTORY = 64
NEUTRAL = 1e-6      # hệ số cách 1 chưa tới mức này thì coi là 1 và bỏ khỏi bảng


def _number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return float(value)


class Learned:
    def __init__(self):
        self.coef = {}          # (nguồn, đích, kiểu) -> hệ số khác 1
        self.version = 0
        self.history = []       # [(version sau thao tác, bằng chứng, {liên kết: hệ số cũ})]

    def check_reinforce(self, updates, evidence, rate):
        """Chuẩn hóa [(nguồn, đích, kiểu, tín hiệu trong [-1, 1])]; chưa đổi gì."""
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("evidence is required: say what confirmed the change")
        rate = _number(DEFAULT_RATE if rate is None else rate, "rate", 0.0, 1.0)
        if not rate > 0:
            raise ValueError("rate must be > 0")
        seen, checked = set(), []
        for update in updates:
            if len(update) != 4:
                raise ValueError("an update is (source, target, type, signal)")
            link, signal = tuple(update[:3]), _number(update[3], "signal", -1.0, 1.0)
            if not math.isfinite(signal):
                raise ValueError("signal must be finite")
            if link in seen:
                raise ValueError(f"duplicate link in batch: {link}")
            seen.add(link)
            checked.append((link, signal))
        return checked, rate

    def reinforce(self, checked, evidence, rate):
        """Cộng rate x tín hiệu vào hệ số, kẹp trong [FLOOR, CAP]. Trả về số liên kết đổi."""
        new = {link: min(CAP, max(FLOOR, self.coef.get(link, 1.0) + rate * signal))
               for link, signal in checked}
        return self._apply(new, evidence)

    @staticmethod
    def check_decay(fraction):
        fraction = _number(fraction, "fraction", 0.0, 1.0)
        if not fraction > 0:
            raise ValueError("fraction must be > 0")
        return fraction

    def decay(self, fraction):
        """Kéo mọi hệ số về 1 một đoạn 'fraction' trong (0, 1]. Trả về số liên kết đổi."""
        fraction = self.check_decay(fraction)
        return self._apply({link: 1.0 + (c - 1.0) * (1.0 - fraction)
                            for link, c in self.coef.items()}, f"decay {fraction}")

    def check_rollback(self, version):
        if isinstance(version, bool) or not isinstance(version, int):
            raise TypeError("version must be an integer")
        oldest = self.history[0][0] - 1 if self.history else self.version
        if not oldest <= version <= self.version:
            raise ValueError(f"version must be between {oldest} and {self.version}")

    def rollback(self, version):
        """Về đúng trạng thái ở 'version' (phải còn trong lịch sử). Trả về số liên kết đổi."""
        self.check_rollback(version)
        changed = set()
        while self.history and self.history[-1][0] > version:
            _, _, old = self.history.pop()
            for link, c in old.items():
                self._set(link, c)
            changed.update(old)
        self.version = version
        return len(changed)

    def forget(self, link):
        """Liên kết bị gỡ hoặc khai báo lại: bỏ hệ số của nó. Trả về True nếu có."""
        return self.coef.pop(link, None) is not None

    def _set(self, link, c):
        if abs(c - 1.0) < NEUTRAL:
            self.coef.pop(link, None)
        else:
            self.coef[link] = c

    def _apply(self, new, evidence):
        old = {link: self.coef.get(link, 1.0) for link, c in new.items()
               if abs(c - self.coef.get(link, 1.0)) > 0}
        if not old:
            return 0
        for link in old:
            self._set(link, new[link])
        self.version += 1
        self.history.append((self.version, evidence, old))
        del self.history[:-MAX_HISTORY]
        return len(old)

    def state(self):
        """Dạng JSON để ghi bản chụp."""
        return {"version": self.version,
                "coef": [[*link, c] for link, c in sorted(self.coef.items())],
                "history": [[v, evidence, [[*link, c] for link, c in sorted(old.items())]]
                            for v, evidence, old in self.history]}

    def restore(self, state):
        self.version = int(state["version"])
        self.coef = {tuple(entry[:3]): float(entry[3]) for entry in state["coef"]}
        self.history = [(int(v), evidence, {tuple(entry[:3]): float(entry[3]) for entry in old})
                        for v, evidence, old in state["history"]]

