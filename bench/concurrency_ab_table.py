import glob, json, statistics as st, sys
rows = {}
for path in glob.glob(sys.argv[1] + "/*.json"):
    c, side, w, rnd = path.replace("\\", "/").split("/")[-1][:-5].split("_")
    for r in json.load(open(path))["rows"]:
        rows.setdefault((c, w, r["clients"]), {}).setdefault(side, []).append(r)
def med(v, k):
    a = [x[k] for x in v if k in x]
    return f"{st.median(a):g}" if a else "-"
def rng(v, k):
    a = [x[k] for x in v]
    return f"{min(a):g}-{max(a):g}"
for key in sorted(rows, key=lambda k: (k[0], k[1], k[2])):
    v = rows[key]
    b, a = v["before"], v["after"]
    err = sum(x["errors"] for x in a + b)
    line = [*map(str, key), f"rps {med(b,'requests_per_second')} -> {med(a,'requests_per_second')}",
            f"range {rng(b,'requests_per_second')} / {rng(a,'requests_per_second')}",
            f"p50 {med(b,'p50_ms')} -> {med(a,'p50_ms')}", f"p99 {med(b,'p99_ms')} -> {med(a,'p99_ms')}", f"err {err}"]
    if key[1] == "mixed":
        line += [f"read p50 {med(b,'read_p50_ms')}->{med(a,'read_p50_ms')} p99 {med(b,'read_p99_ms')}->{med(a,'read_p99_ms')}",
                 f"write p50 {med(b,'write_p50_ms')}->{med(a,'write_p50_ms')} p99 {med(b,'write_p99_ms')}->{med(a,'write_p99_ms')}"]
    print(" | ".join(line))
