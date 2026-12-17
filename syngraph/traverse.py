"""Duyet nhieu buoc: diem con = diem cha x do giong x he so giam, giu 'beam' nhanh moi buoc."""
from .edges import live_search


def traverse(seeds, neighbors, config, max_hops=None, kinds=None, via=None):
    """seeds: {id: diem}. neighbors(node, quan he) -> [(id, do manh)].
    max_hops: None la theo cau hinh. kinds: cac quan he se di (mac dinh chi so cac quan he cua cau
    hinh). via: tu dien rong de nhan {id: (id cha, quan he, do manh)} cua buoc cho diem cao nhat."""
    visited, parents, found = set(seeds), dict(seeds), {}
    if kinds is None:
        kinds = range(len(config.relations))
    for _ in range(config.max_hops if max_hops is None else max_hops):
        step = hop(parents, neighbors, kinds, config.hop_decay, visited, via)
        visited.update(step)
        found.update(step)
        parents = dict(ranked(step)[:config.beam])
        if not parents:
            break
    return ranked(found)[:config.max_results]


def ranked(scores):
    """[(id, diem)] diem cao truoc; bang diem thi id nho truoc."""
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def hop(parents, neighbors, kinds, decay, visited, via=None):
    """Mot chang: tu {id cha: diem} ra {id: diem tot nhat} cua cac nut khong nam trong 'visited'.
    Bang diem thi giu duong den gap truoc (theo thu tu cua 'parents' roi 'kinds')."""
    step = {}
    for node, score in parents.items():
        for r in kinds:
            for other, sim in neighbors(node, r):
                value = score * sim * decay
                if other not in visited and value > step.get(other, 0.0):
                    step[other] = value
                    if via is not None:
                        via[other] = (node, r, sim)
    return step


def remember(neighbors):
    """Boc neighbors(node, r) de moi cap (node, r) chi doc mot lan; ket qua khong doi vi bang
    khong thay doi giua cac cau hoi cua cung mot lo."""
    seen = {}

    def cached(node, r):
        got = seen.get((node, r))
        if got is None:
            got = seen[(node, r)] = neighbors(node, r)
        return got
    return cached


def table_neighbors(table, fields, allowed, config, stats=None, compute=None, floor=None):
    """Doc bang, loc pham vi sau. Danh sach bi cat ma loc xong con thieu thi quet song phep do,
    nho vay ket qua van giong het quet song. floor: bo cac canh yeu hon muc nay (cao hon nguong
    cua cau hinh moi co tac dung)."""
    def strong(pairs):
        return pairs if floor is None else [(i, s) for i, s in pairs if s >= floor]

    def neighbors(node, r):
        got = strong([(int(i), float(s)) for i, s in zip(table.ids[r, node], table.sims[r, node])
                      if i >= 0 and allowed[i]])[:config.per_node_limit]
        # Muc bi cat di deu yeu hon muc cuoi danh sach: muc cuoi da duoi floor thi khong can quet.
        short = bool(table.cut[r, node]) and len(got) < config.per_node_limit \
            and (floor is None or float(table.sims[r, node, -1]) >= floor)
        if stats is not None:
            stats["total"] = stats.get("total", 0) + 1
            stats["fallback"] = stats.get("fallback", 0) + short
        if not short:
            return got
        return strong(live_search(fields, config.relations[r], node, allowed, config, compute))
    return neighbors
