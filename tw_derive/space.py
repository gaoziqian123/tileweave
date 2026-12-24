"""The DERIVED variant space as source (2026-12-20 derive3): derive.derive_variants -> legality (weak register bound) -> tw_gen renderer (gen.from_desc,
gen.render; R24 fused blocks via caller.fused_variants + gen.fuse).  Sources with the same text are one variant (the first name kept, or a name in prefer).
The only source of in-block variants (2026-12-20: tw_gen's rule enumeration removed; no rule-version comparison any more).
usage: <tilelang venv python> space.py <tw_gen dir> <out dir> [problem ..] [a+b=name: two blocks in one row loop ..]      writes space.json (descriptors, names, render status) and sources.json"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import caller   # noqa: E402
import derive   # noqa: E402
from graph import Graph  # noqa: E402


def load_gen(d):
    sys.path.insert(0, str(d))
    import gen
    from problems import P
    return gen, P


def block_space(gen, p, prefer=()):
    """{name: (descriptor, variant, source)} of the fitting derived descriptors that render; and the refused ones"""
    vs, _, _ = derive.derive_variants(p)
    g = Graph(p)
    e = gen.Eqs(p)
    out, refused, seen = {}, [], {}
    for d in vs:
        if not d["fits"]:
            continue
        d["hoist"] = caller.hoist(g, d)
        try:
            v = gen.from_desc(d, p)
            t = gen.render(e, v)
        except AssertionError as x:
            refused.append(dict(desc={k: d[k] for k in ("carry", "order", "B", "U", "exp", "split", "lanes", "pair32", "rows_tail")}, why=str(x)[:200]))
            continue
        n = gen.name(v)
        h = hashlib.sha256(t.encode()).hexdigest()
        if h in seen and n in prefer and seen[h] not in prefer:          # same text: keep a preferred name
            old = seen[h]
            od = out.pop(old)
            d.setdefault("same_source", []).extend([old] + od[0].get("same_source", []))
            seen[h] = n
            out[n] = (d, v, t)
            continue
        if h in seen:
            out[seen[h]][0].setdefault("same_source", []).append(n)
            continue
        assert n not in out, n
        seen[h] = n
        out[n] = (d, v, t)
    return out, refused


def fused_space(gen, P, names, fn):
    probs = [P[n] for n in names]
    spaces = [[d for d, v, t in block_space(gen, p)[0].values()] for p in probs]
    combos, why = caller.fused_variants(probs, spaces, disjoint=True)
    out, refused = {}, []
    for c in combos:
        vs = [gen.from_desc(d, p) for d, p in zip(c["blocks"], probs)]
        try:
            r = gen.fuse(probs, fn, combos=[vs], disjoint=True)
        except AssertionError as x:
            refused.append(dict(names=[gen.name(v) for v in vs], why=str(x)[:200]))
            continue
        for n, (vv, t) in r.items():
            out[n] = (c, vv, t)
    return out, refused, why


if __name__ == "__main__":
    gen, P = load_gen(sys.argv[1])
    outd = Path(sys.argv[2])
    outd.mkdir(parents=True, exist_ok=True)
    fuse = [x for x in sys.argv[3:] if "+" in x]                          # a+b=name: also the blocks a and b in one row loop, written as name_fused
    probs = [x for x in sys.argv[3:] if "+" not in x] or sorted(P)
    space, sources = {}, {}
    for k in probs:
        s, refused = block_space(gen, P[k])
        space[k] = dict(variants=len(s), refused=refused,
                        names={n: dict(desc={kk: vv for kk, vv in d.items() if kk != "reg_detail"}, variant=v) for n, (d, v, t) in s.items()})
        sources[k] = {n: t for n, (d, v, t) in s.items()}
        print(k, "derived fitting renderable", len(s), "refused", len(refused), flush=True)
    for x in fuse:
        names, out = x.split("=")
        f, refused, why = fused_space(gen, P, names.split("+"), out)
        space[f"{out}_fused"] = dict(variants=len(f), refused=refused, legality=why or "R24 legal: maps over rows, equal rows, fixed columns, no dependence edge, disjoint buffers (premise)",
                                     names={n: dict(B=c["B"], split=c["split"], rows_tail=c["rows_tail"], variants=vv) for n, (c, vv, t) in f.items()})
        sources[f"{out}_fused"] = {n: t for n, (c, vv, t) in f.items()}
        print(f"{out}_fused", len(f), "refused", len(refused))
    (outd / "space.json").write_text(json.dumps(space, indent=1, default=str) + "\n")
    (outd / "sources.json").write_text(json.dumps(sources) + "\n")
