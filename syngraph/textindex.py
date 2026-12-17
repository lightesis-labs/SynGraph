"""Tim theo tu khoa (BM25) tren van ban di kem ban ghi. Chi muc dao nam trong RAM, dung lai tu
van ban da luu luc mo kho.

Tach tu khong dua vao danh sach tu cua ngon ngu nao: chuan hoa NFKC + chu thuong, giu chu, so va
dau ghep cua Unicode, con lai la cho ngat. He chu viet khong dat dau cach giua cac tu (Han, Kana,
Thai...) thi cat thanh cap ky tu lien tiep. Ung dung co bo tach tu rieng thi truyen 'tokenize'.
"""
import math
import unicodedata

import numpy as np

K1, B = 1.2, 0.75       # hang so BM25 thong dung

# Khoang ma Unicode cua cac he chu khong tach tu bang dau cach.
_UNSPACED = ((0x0E00, 0x0EFF), (0x1000, 0x109F), (0x1780, 0x17FF), (0x3040, 0x30FF),
             (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x3FFFF))


class _Kept(dict):
    """Bang cho str.translate, tinh dan: chu (L), so (N), dau ghep (M) giu nguyen, con lai thanh
    dau cach."""

    def __missing__(self, code):
        char = chr(code)
        value = self[code] = char if unicodedata.category(char)[0] in "LNM" else " "
        return value


_KEPT = _Kept()


def _unspaced(char):
    code = ord(char)
    return any(first <= code <= last for first, last in _UNSPACED)


def tokenize(text):
    words = unicodedata.normalize("NFKC", text).casefold().translate(_KEPT).split()
    tokens = []
    for word in words:
        if word.isascii() or not any(map(_unspaced, word)):
            tokens.append(word)
            continue
        start = 0
        for end in range(1, len(word) + 1):
            if end == len(word) or _unspaced(word[end]) != _unspaced(word[start]):
                run = word[start:end]
                if _unspaced(run[0]) and len(run) > 1:
                    tokens += [run[i:i + 2] for i in range(len(run) - 1)]
                else:
                    tokens.append(run)
                start = end
    return tokens


class TextIndex:
    """Moi van ban co mot so tai lieu on dinh; rows[tai lieu] la dong hien tai cua ban ghi (ban ghi
    doi dong khi duoc sua, chi muc khong phai sua theo)."""

    def __init__(self, tokenizer=tokenize):
        self.tokenize = tokenizer
        self.texts = {}             # khoa -> van ban
        self._doc = {}              # khoa -> so tai lieu
        self._terms = []            # so tai lieu -> cac tu khac nhau cua no
        self._free = []
        self.rows = np.zeros(0, np.int64)
        self.lengths = np.zeros(0, np.int64)
        self._held = np.zeros(0, bool)      # so tai lieu dang co van ban
        self._total = 0             # tong do dai moi tai lieu
        self._postings = {}         # tu -> {tai lieu: so lan}
        self._arrays = {}           # tu -> (tai lieu, so lan), bo khi tu do doi

    def __len__(self):
        return len(self.texts)

    def set(self, key, row, text):
        """Dat hoac thay van ban cua mot ban ghi; chuoi rong la xoa."""
        self.drop(key)
        if not text:
            return
        counts = {}
        for token in self.tokenize(text):
            counts[token] = counts.get(token, 0) + 1
        if self._free:
            doc = self._free.pop()
        else:
            doc = len(self._terms)
            self._terms.append(())
            if doc == len(self.rows):
                size = max(2 * doc, 1024)
                self.rows = np.resize(self.rows, size)
                self.lengths = np.resize(self.lengths, size)
                self._held = np.resize(self._held, size)
        self.texts[key], self._doc[key] = text, doc
        self.rows[doc], self.lengths[doc] = row, sum(counts.values())
        self._held[doc] = True
        self._total += int(self.lengths[doc])
        self._terms[doc] = tuple(counts)
        for term, count in counts.items():
            self._postings.setdefault(term, {})[doc] = count
            self._arrays.pop(term, None)

    def drop(self, key):
        doc = self._doc.pop(key, None)
        if doc is None:
            return
        del self.texts[key]
        for term in self._terms[doc]:
            postings = self._postings[term]
            del postings[doc]
            if not postings:
                del self._postings[term]
            self._arrays.pop(term, None)
        self._total -= int(self.lengths[doc])
        self._terms[doc], self.lengths[doc] = (), 0
        self._held[doc] = False
        self._free.append(doc)

    def move(self, key, row):
        doc = self._doc.get(key)
        if doc is not None:
            self.rows[doc] = row

    def _term(self, term):
        got = self._arrays.get(term)
        if got is None:
            postings = self._postings.get(term)
            if postings is None:
                return None
            got = self._arrays[term] = (
                np.fromiter(postings.keys(), np.int64, len(postings)),
                np.fromiter(postings.values(), np.float64, len(postings)))
        return got

    def search(self, query, limit, used=None):
        """(dong, diem BM25) cua toi da 'limit' ban ghi. used: mat na theo dong (None: tat ca).
        Thong ke (so tai lieu, do dai trung binh, do hiem cua tu) tinh tren dung tap duoc phep, nen
        diem khong lo gi ve ban ghi ngoai pham vi cua nguoi hoi."""
        return self.search_many([query], limit, used)[0]

    def search_many(self, queries, limit, used=None):
        """Nhu search() cho nhieu cau cung pham vi 'used'. Thong ke pham vi, phan loc theo pham vi
        cua tung tu va o cong don chi lam mot lan cho ca lo; moi cau van cong theo dung thu tu nhu
        khi hoi rieng nen diem giong het tung bit."""
        nothing = np.zeros(0, np.int64), np.zeros(0, np.float64)
        if used is None:
            count, total = len(self.texts), self._total
        else:
            docs = np.flatnonzero(self._held[:len(self._terms)])
            docs = docs[used[self.rows[docs]]]
            count, total = len(docs), int(self.lengths[docs].sum())
        if not count or not total:
            return [nothing for _ in queries]
        average = total / count
        terms = {}          # tu -> (tai lieu, phan cong cua mot lan xuat hien) hoac None
        total_of = np.zeros(len(self._terms))
        found = []
        for query in queries:
            wanted = {}
            for token in self.tokenize(query):
                wanted[token] = wanted.get(token, 0) + 1
            # Cong don vao mot o cho moi tai lieu (khong sap xep): cac tu cong dung thu tu cau hoi
            # nen tong giong het tung bit; moi muc deu > 0 nen o khac 0 la tai lieu khop.
            touched = []
            for term, repeats in wanted.items():
                if term not in terms:
                    terms[term] = self._weights(term, used, count, average)
                got = terms[term]
                if got is None:
                    continue
                docs, tf, rarity, spread, once = got
                # Giu dung thu tu phep tinh cua cong thuc goc de diem giong het tung bit.
                total_of[docs] += once if repeats == 1 else (
                    repeats * rarity * tf * (K1 + 1) / spread)      # docs khong lap
                touched.append(docs)
            if not touched:
                found.append(nothing)
                continue
            if len(touched) == 1:
                docs = touched[0]
            elif sum(map(len, touched)) * 8 > len(total_of):
                # Danh sach dai (tu pho bien): quet o khac 0 re hon sap xep; cung tap, cung thu tu
                # tang dan nhu np.unique vi moi muc cong vao deu > 0.
                docs = np.flatnonzero(total_of)
            else:
                docs = np.unique(np.concatenate(touched))
            score = total_of[docs]
            total_of[docs] = 0      # tra o ve 0 cho cau sau
            keep = score != 0
            docs, score = docs[keep], score[keep]
            if not len(docs):
                found.append(nothing)
                continue
            rows = self.rows[docs]
            if limit < len(rows):       # chi sap phan co the lot vao
                keep = score >= np.partition(score, len(score) - limit)[len(score) - limit]
                rows, score = rows[keep], score[keep]
            order = np.lexsort((rows, -score))[:limit]
            found.append((rows[order], score[order]))
        return found

    def _weights(self, term, used, count, average):
        """(tai lieu trong pham vi chua tu, so lan, do hiem, tf + norm, diem khi tu xuat hien mot
        lan trong cau hoi)."""
        got = self._term(term)
        if got is None:
            return None
        docs, tf = got
        if used is not None:
            keep = used[self.rows[docs]]
            docs, tf = docs[keep], tf[keep]
        if not len(docs):
            return None
        rarity = math.log(1 + (count - len(docs) + 0.5) / (len(docs) + 0.5))
        norm = K1 * (1 - B + B * self.lengths[docs] / average)
        spread = tf + norm
        return docs, tf, rarity, spread, rarity * tf * (K1 + 1) / spread
