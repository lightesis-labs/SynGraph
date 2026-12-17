"""Tim theo vector -> duyet lien ket -> do giong cac muc duyet toi, noi nhau ngay tren card.

Ghep tu cac buoc roi thi hat giong tim duoc phai keo ve may chu, dong goi lai roi gui len cho kernel
duyet, va moi cau mot lan chay de tinh do giong cac muc duyet toi. O day: diem cua lo cau hoi ->
chon top tren card -> kernel 'seed' viet thang thanh hat giong cho kernel duyet -> kernel 'alike'
tinh do giong cac muc duyet toi cho ca lo mot lan. May chu chi nhan so dong va diem, roi gop thu
hang (vai chuc muc moi cau).

Diem giong het tung bit voi ban ghep: cung kernel tinh diem, cung cach chon top, cung kernel duyet,
va 'alike' cong dung thu tu i = 0..dim-1 nhu kernel tinh diem.
"""
import numpy as np

# Do giong float32 (chuan, > 0) -> hat giong cua kernel duyet: [so hat, (dong, nua cao, nua thap cua
# float64) x k]. values doc nhu u32 de lay dung tung bit.
_SEED = """def seed(t: index, values: u32s, ids: u32s, held: u32s, out: u32s, k: i32, b: i32):
    at = t * (1 + 3 * k)
    n = i32(held[t])
    out[at] = u32(n)
    i = 0
    while i < n:
        bits = values[i * b + t]
        out[at + 1 + 3 * i] = ids[i * b + t]
        out[at + 2 + 3 * i] = (((bits >> u32(23)) + u32(896)) << u32(20)) | ((bits & u32(8388607)) >> u32(3))
        out[at + 3 + 3 * i] = bits << u32(29)
        i += 1
"""

# Mot luong moi (cau, muc duyet toi): tich vo huong, cong theo dung thu tu cua kernel tinh diem.
_ALIKE = """def alike(t: index, v: f32s, q: f32s, found: u32s, out: f32s, dim: i32, stride: i32, wanted: i32, width: i32, size: i32):
    c = t // wanted
    m = t % wanted
    if m < i32(found[c * width]):
        row = i32(found[c * width + 1 + m * size])
        s = 0.0
        i = 0
        at = row
        p = c * dim
        while i < dim:
            a = q[p + i]
            b = v[at]
            s += b * a
            i += 1
            at += stride
        out[t] = s
"""


class CardRetriever:
    """compute: GpuCompute so huu."""

    def __init__(self, compute):
        self.compute = compute
        self._seed = self._alike = None
        self.launches = 0       # so lo da chay tron tren card (de kiem va do)

    def close(self):
        for runner in (self._seed, self._alike):
            if runner is not None:
                runner.close()
        self._seed = self._alike = None

    def run(self, table, plan, name, queries, used, floor, seeds):
        """Xem Hits.retrieve. Goi khi da giu compute.lock."""
        compute = self.compute
        matrix = plan.fields[name]
        count = len(used)
        # floor >= so chuan nho nhat: moi hat giong la float32 chuan (doi sang float64 bang bit).
        if (seeds > compute.top_limit or floor < np.finfo(np.float32).tiny or not plan.supported()
                or not compute._walker.fits(table)):
            return None
        compute._bind()
        if compute.oversize(name, matrix) or compute._few_rows(used) is not None:
            return None
        job = compute._walker.job(table, plan, seeds)
        if job is None:
            return None
        if self._seed is None:
            self._seed = compute.compile(_SEED)
            self._alike = compute.compile(_ALIKE)
        compute._codes.forget(name)
        chunk = min(compute.block_for(count), job.batch)
        results = []
        for base in range(0, len(queries), chunk):
            results += self._chunk(job, name, np.stack(queries[base:base + chunk]), used, floor,
                                   seeds)
        return results

    def _chunk(self, job, name, queries, used, floor, k):
        compute, plan = self.compute, job.plan
        matrix = plan.fields[name]
        capacity, dim = matrix.shape
        n, count = len(queries), len(used)

        scores = compute._score_on_card(plan.fields, name, queries, count)
        allowed = compute.mask("search_allowed", used)
        (values, ids, held), _ = compute._top.reduce(scores, n, count, allowed, floor, k, 0)
        width = 1 + 3 * k
        seeds = compute._temporary("retrieve_seeds", 4 * n * width)
        unused = compute._temporary("retrieve_unused", 4 * n)
        self._seed.reset_status()
        self._seed.launch(n, unused, [k, n], [(values, n * k), (ids, n * k), (held, n),
                                              (seeds, n * width)])
        self._seed.check()

        while True:
            state, words = compute._walker.step(job, seeds, n)
            missing = np.flatnonzero(state == 2)
            if not len(missing):
                break
            # Tinh bu dung lai cac bo dem cua phep tim ('q', 'out', top_*), khong dung 'seeds'.
            needed = set()
            for line in words[missing]:
                needed.update(line[1:1 + int(line[0])].tolist())
            compute._walker.patch(job, needed)

        # Cau hoi can bo dem rieng: tinh bu o tren dung bo dem 'q'.
        asked = compute._temporary("retrieve_q", queries.nbytes).upload(queries)
        vectors = compute._sync(name, matrix)
        threads = n * plan.wanted
        alike = compute._temporary("retrieve_alike", 4 * threads)
        spare = compute._temporary("retrieve_spare", 4 * threads)
        self._alike.reset_status()
        self._alike.launch(threads, spare, [dim, capacity, plan.wanted, job.stride, job.row_size], [
            (vectors, matrix.size), (asked, queries.size),
            (compute._buffers["walk_out"], job.stride * n), (alike, threads)])
        self._alike.check()
        self.launches += 1

        lines = seeds.download(n * width, np.uint32).reshape(n, width)
        sims = alike.download(threads, np.float32).reshape(n, plan.wanted)
        decoded = compute._walker._decode(words, state.tolist(), plan, job.row_size)
        rows = lines[:, 1::3].astype(np.int64)
        exact = ((lines[:, 2::3].astype(np.uint64) << np.uint64(32))
                 | lines[:, 3::3]).view(np.float64)      # chinh la do giong float32
        results = []
        for q, answer in enumerate(decoded):
            if answer is None:      # duyet khong lam y het duoc: cau nay ghep tu cac buoc roi
                results.append(None)
                continue
            found, via = answer
            held = int(lines[q, 0])
            results.append((rows[q, :held], exact[q, :held], found, via, sims[q, :len(found)].copy()))
        return results
