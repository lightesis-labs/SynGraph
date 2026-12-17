"""Gop nhieu bang xep hang (tim theo nghia, theo tu khoa, nhieu vector) va loc ket qua trung y.

Gop bang RRF (reciprocal rank fusion): chi dung thu hang nen khong phai quy doi thang diem giua
BM25 va do giong. Da dang hoa bang MMR: moi buoc lay muc can bang giua "lien quan" va "khong giong
cac muc da lay".
"""
import numpy as np


def fuse(rankings, weights, constant):
    """rankings: cac day so dong (so nguyen) xep tu tot nhat; weights: trong so tung day. Tra ve (dong, diem) giam
    dan, bang diem thi dong nho truoc. Moi dong cong diem theo dung thu tu cac day nhu cach cong
    tung dong mot, nen diem giong het tung bit."""
    rows = np.concatenate([np.asarray(ranking, np.int64) for ranking in rankings]) \
        if len(rankings) else np.zeros(0, np.int64)
    unique, inverse = np.unique(rows, return_inverse=True)
    scores = np.zeros(len(unique))
    start = 0
    for ranking, weight in zip(rankings, weights):
        at = inverse[start:start + len(ranking)]
        start += len(ranking)
        gain = weight / (constant + np.arange(1, len(ranking) + 1))
        if len(at) and np.bincount(at).max() > 1:       # dong lap trong mot day: cong tung buoc
            np.add.at(scores, at, gain)
        else:
            scores[at] += gain
    order = np.lexsort((unique, -scores))
    return list(zip(unique[order].tolist(), scores[order].tolist()))


def diversify(vectors, scores, limit, diversity):
    """Vi tri cua toi da 'limit' muc theo MMR. vectors [n, d] do dai 1 (hoac 0), scores [n] >= 0
    xep giam dan, diversity trong [0, 1]: 0 giu nguyen thu tu lien quan, 1 chi lo khac nhau."""
    top = scores[0] if len(scores) and scores[0] > 0 else 1.0
    relevance = (1 - diversity) * (np.asarray(scores, np.float64) / top)
    closest = np.zeros(len(scores))     # giong nhat voi mot muc da chon
    left = np.ones(len(scores), bool)
    chosen = []
    while len(chosen) < min(limit, len(scores)):
        value = np.where(left, relevance - diversity * closest, -np.inf)
        best = int(np.argmax(value))    # bang nhau: muc dung truoc
        chosen.append(best)
        left[best] = False
        closest = np.maximum(closest, vectors @ vectors[best])
    return chosen
