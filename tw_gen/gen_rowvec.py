"""Renderer of the blocks of per-row values (rules R37 .. R39: tw_derive/rowvec.py)."""
import re
import sys
from pathlib import Path

_d = Path(__file__).resolve().parents[1] / "tw_derive"
if str(_d) not in sys.path:
    sys.path.insert(0, str(_d))
import rowvec as V            # noqa: E402
from graph import Graph       # noqa: E402

SYM = {"add": "{} + {}", "sub": "{} - {}", "mul": "{} * {}", "max": "H.max({}, {})", "min": "H.min({}, {})", "exp": 'H.exp({}, numeric="hvx_f32")',
       "log": 'H.log({}, numeric="hvx_f32")', "inv": 'H.inverse({}, numeric="hvx_f32")', "where": "H.select({} > {}, {}, {})", "exp2": 'H.exp2({}, numeric="hvx_f16")'}


def render(p, v):
    g = Graph(p)
    fn, args = re.match(r"def (\w+)\((.*)\):", p["signature"]).groups()
    rows = p["axes"]["i"][0]
    head, out, memo, k = [], [], {}, [0]
    at = "g * 64:g * 64 + 64"

    def var(text, x="v"):
        k[0] += 1
        out.append(f"{x}{k[0]} = {text}")
        return f"{x}{k[0]}"

    def once(key, text):
        if key not in memo:
            memo[key] = var(text)
        return memo[key]

    def typ(e):
        if e[0] == "cumsum_i":
            return "float32"
        if e[0] == "ref":
            return typ(g.defs[e[1]])
        if e[0] == "load":
            return g.t[e[1]].dtype
        if e[0] == "const":
            return None
        if e[0] in ("exp2", "half"):
            return "float16"
        if e[0] in ("exp", "log", "inv", "wide"):
            return "float32"
        return "float32" if "float32" in [typ(x) for x in g.kids(e)] else "float16"

    def to(x, have, want):
        if have == want or have is None:
            return x
        return once(("to", x, want), f'H.cast({x}, "float32")' if want == "float32" else f'H.cast({x}, "float16", numeric="qf32_convert")')

    def const(c, t):
        key = ("const", c, t)
        if key not in memo:
            memo[key] = f"fix{len(head)}"
            head.append(f"fix{len(head)} = H.broadcast({c!r}, \"{t}\", shape=(64,))")
        return memo[key]

    def value(e, want=None):
        t = typ(e)
        if e[0] == "const":
            return const(e[1], want or "float32")
        if e[0] == "ref":
            x = value(g.defs[e[1]])
        elif e[0] == "load" and V.single(g.t[e[1]]):
            if e not in memo:
                memo[e] = f"fix{len(head)}"
                head.append(f'fix{len(head)} = H.broadcast({g.t[e[1]].param}[{g.t[e[1]].index[0]}], "{g.t[e[1]].dtype}", shape=(64,))')
            x = memo[e]
        elif e[0] == "load":
            x = once(e, f"H.load_vector({g.t[e[1]].param}[{at}])")
        elif e[0] == "half":
            x = to(value(e[1]), typ(e[1]), "float16")
        elif e[0] == "wide":
            x = to(value(e[1]), typ(e[1]), "float32")
        elif e[0] == "cumsum_i":
            x = scan(e)
        else:
            ot = "float32" if e[0] in ("exp", "log", "inv") else t
            x = once(e, SYM[e[0]].format(*(value(q, ot) for q in g.kids(e))))
        return to(x, t, want or t)

    def scan(e):
        """R38"""
        if e in memo:
            return memo[e]
        k[0] += 1
        n, c = k[0], f"carry{k[0]}"
        head.append(f'{c} = H.broadcast(0.0, "float32", shape=(32,))')
        src = e[1]
        while src[0] == "ref":
            src = g.defs[src[1]]
        if src[0] == "load" and g.t[src[1]].dtype == "float32":
            part = [f"{g.t[src[1]].param}[g * 64 + {h * 32}:g * 64 + {h * 32 + 32}]" for h in (0, 1)]
        else:
            x = value(src, "float32")
            out.append(f'a{n} = H.local_vector_array(shape=(2, 32), dtype="float32")')
            out.append(f"b{n} = a{n}.reshape(1, 64)")
            out.append(f"H.store_vector(b{n}[0, :64], {x})")
            part = [f"a{n}[{h}, :32]" for h in (0, 1)]
        out.append(f's{n} = H.local_vector_array(shape=(2, 32), dtype="float32")')
        out.append(f"t{n} = s{n}.reshape(1, 64)")
        for h in (0, 1):
            y = var(f"H.load_vector({part[h]})")
            for w in (1, 2, 4, 8, 16):
                y = var(f"{y} + H.shift_lanes({y}, {w})")
            y = var(f"{y} + {c}")
            out.append(f"{c} = H.broadcast_lane({y}, 31)")
            out.append(f"H.store_vector(s{n}[{h}, :32], {y})")
        memo[e] = var(f"H.load_vector(t{n}[0, :64])")
        return memo[e]

    for o in g.outs:
        t, e = g.t[o], g.defs[o]
        if e[0] == "load" and V.strided(g.t[e[1]]):                    # R39
            x = g.t[e[1]]
            ix = ", ".join(at if q.replace(" ", "") == "i" else q for q in x.index)
            out.append(f'H.gather_vector({x.param}[{ix}], {t.param}[{at}], check="static")')
        elif t.fmt == "diag":
            out.append(f"H.scatter_diagonal({t.param}, first_row=g * 64, values={value(e, 'float16')}, valid_rows={rows} - g * 64)")
        else:
            out.append(f"H.store_vector({t.param}[{at}], {value(e, t.dtype)})")
    n = f"H.ceildiv({rows}, 64)"
    if v["split"] == "one":
        loop, ind = ["    if tid == 0:", *("        " + l for l in head), f"        for g in H.serial({n}):"], 12
    elif v["split"] == "turn":
        loop, ind = [*("    " + l for l in head), f"    for g in H.serial(tid, {n}, nworkers):"], 8
    else:
        loop, ind = [*("    " + l for l in head), f"    part = H.ceildiv({n}, nworkers)", f"    for g in H.serial(H.min(tid * part, {n}), H.min(tid * part + part, {n})):"], 8
    text = ["@H.inline", f"def {fn}_w1({args}):", *loop, *(" " * ind + l for l in out), "", "",
            "@H.worker", p["signature"], "    H.stack_budget(65536)", *(f'    {x} = H.scalar_cast({x}, "int32")' for x in p["runtime"]), f"    {fn}_w1({args})"]
    clash = [t.param for t in g.t.values() if re.search(rf"^\s*(for {t.param} in|{t.param} = )", "\n".join(text), re.M)]
    assert not clash, f"buffer parameters {clash} are also names of the rendered code; rename them"
    return "\n".join(text) + "\n"
