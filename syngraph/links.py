"""Lien ket do nguoi dung khai bao: co huong, co kieu, co trong so (do manh) trong (0, 1].
Gan theo khoa nen khong doi khi ban ghi duoc sua (ban ghi co the chuyen sang dong khac).
Trong so doc ra (of, adjacency, listing) la trong so dung = trong so khai bao x he so hoc duoc
(learning.py), toi da 1; all() tra trong so khai bao de ghi ra dia."""
from .learning import Learned

OUT, IN = "out", "in"
DIRECTIONS = {"out": (OUT,), "in": (IN,), "both": (OUT, IN)}


def sides(direction):
    """Cac chieu lien ket ung voi 'out', 'in' hoac 'both'."""
    if direction not in DIRECTIONS:
        raise ValueError("direction must be 'out', 'in' or 'both'")
    return DIRECTIONS[direction]


class Links:
    def __init__(self):
        self._sides = {OUT: {}, IN: {}}     # chieu -> {khoa: {kieu: {khoa kia: trong so}}}
        self._counts = {}                   # kieu -> so lien ket
        self.version = 0                    # doi sau moi lan them/go/hoc, cho ban sao o noi khac
        self.learned = Learned()

    def has(self, source, target, kind):
        return target in self._sides[OUT].get(source, {}).get(kind, {})

    def _used(self, key, side, kind, others):
        """Trong so dung cua cac lien ket 'others' ({khoa kia: trong so khai bao})."""
        coef = self.learned.coef
        if not coef:
            return others
        found = {}
        for other, weight in others.items():
            c = coef.get((key, other, kind) if side == OUT else (other, key, kind))
            found[other] = weight if c is None else min(1.0, weight * c)
        return found

    def of(self, key, side, kind):
        """{khoa kia: trong so dung} cua mot khoa theo chieu va kieu (chi doc)."""
        return self._used(key, side, kind, self._sides[side].get(key, {}).get(kind, {}))

    def adjacency(self, side, kind):
        """(khoa, {khoa kia: trong so dung}) cua moi khoa co lien ket kieu nay theo chieu nay."""
        for key, kinds in self._sides[side].items():
            if kind in kinds:
                yield key, self._used(key, side, kind, kinds[kind])

    def kinds(self):
        return sorted(self._counts)

    def add(self, source, target, kind, weight):
        """Them, hoac thay trong so neu da co."""
        if not self.has(source, target, kind):
            self._counts[kind] = self._counts.get(kind, 0) + 1
        self.learned.forget((source, target, kind))     # khai bao lai: bat dau lai he so
        self.version += 1
        self._sides[OUT].setdefault(source, {}).setdefault(kind, {})[target] = weight
        self._sides[IN].setdefault(target, {}).setdefault(kind, {})[source] = weight

    def remove(self, source, target, kind):
        if not self.has(source, target, kind):
            raise KeyError(f"no link {kind!r} from {source!r} to {target!r}")
        self.learned.forget((source, target, kind))
        self.version += 1
        for side, key, other in ((OUT, source, target), (IN, target, source)):
            kinds = self._sides[side][key]
            del kinds[kind][other]
            if not kinds[kind]:
                del kinds[kind]
            if not kinds:
                del self._sides[side][key]
        self._counts[kind] -= 1
        if not self._counts[kind]:
            del self._counts[kind]

    def drop(self, key):
        """Go moi lien ket di va den mot khoa (khi ban ghi bi xoa)."""
        for source, target, kind, _ in self.listing(key, "both"):
            self.remove(source, target, kind)

    def listing(self, key, direction):
        """[(nguon, dich, kieu, trong so)] cua mot khoa, xep theo nguon, dich, kieu."""
        found = set()
        for side in sides(direction):
            for kind, others in self._sides[side].get(key, {}).items():
                for other, weight in self._used(key, side, kind, others).items():
                    pair = (key, other) if side == OUT else (other, key)
                    found.add((*pair, kind, weight))
        return sorted(found)

    def all(self):
        """Moi lien ket, de ghi ra dia."""
        return [[source, target, kind, weight]
                for source, kinds in self._sides[OUT].items()
                for kind, others in kinds.items() for target, weight in others.items()]

    def reinforce(self, updates, evidence, rate=None):
        """Doi he so hoc duoc cua cac lien ket DA KHAI BAO (xem learning.py). Tra ve so lien ket doi."""
        checked, rate = self.learned.check_reinforce(updates, evidence, rate)
        for (source, target, kind), _ in checked:
            if not self.has(source, target, kind):
                raise KeyError(f"no link {kind!r} from {source!r} to {target!r}")
        return self._learn(self.learned.reinforce, checked, evidence, rate)

    def decay(self, fraction):
        return self._learn(self.learned.decay, fraction)

    def rollback(self, version):
        return self._learn(self.learned.rollback, version)

    def _learn(self, action, *args):
        changed = action(*args)
        if changed:
            self.version += 1       # chi muc do thi / bo nho dem theo version
        return changed
