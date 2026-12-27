"""Every example as formulas in NumPy (long double, for its exponent range): the serial program block by block, the formulas of @vector / @matrix / @transfer / @main and the
equations of every @block, on the operator's own normal and stress inputs, next to the independent float64 references of tw_gen/ref.  Formats are ignored: no rounding, no tiles.
Nothing the text leaves out is filled in: an undefined value, lengths that do not fit, or a value that is never written (NaN) is an error.
tests/test_formulas.py compares the results; tw_pick/cases.py takes the inputs of every block out of the same runs (Program.tap).

CASES  {example: generator of (kind of the inputs, {output: NMSE against the reference})}
NMSE   {example: largest error the operator may have on the phone}: the rule of ggml's test-backend-ops for the operator, normal and stress inputs alike"""
import ast
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tw_gen/ref"), str(ROOT / "tw_gen"), str(ROOT / "tw_kernel/steps")]
from problems import lang  # noqa: E402
import premises  # noqa: E402
EX = ROOT / "examples/hexagon"


F = np.longdouble                # x87: the precision is not needed, its exponent range is (KDA e^-G, G down to about -5000 in the stress inputs)
assert np.finfo(F).maxexp > 10000, "needs the 80-bit long double of x86"


def solve_unit_lower(m):
    assert np.array_equal(m, np.tril(m)) and (np.diag(m) == 1).all(), "inverse: not a unit lower triangular matrix"
    x = np.eye(len(m), dtype=F)
    for r in range(1, len(m)):
        x[r] -= m[r, :r] @ x[:r]
    return x


MATH = dict(exp=np.exp, exp2=np.exp2, log=np.log, sqrt=np.sqrt, f16=lambda x: x, f32=lambda x: x, tril=np.tril, inverse=solve_unit_lower, rsqrt=lambda x: 1 / np.sqrt(x),
            concat=lambda *a: np.concatenate(a), zeros=lambda *n: np.zeros(n), relu=lambda x: np.maximum(x, 0), min=np.minimum, max=np.maximum, where=np.where,
            sum_j=lambda x: x.sum(1, keepdims=True), max_j=lambda x: x.max(1, keepdims=True), sum_i=lambda x: x.sum(0, keepdims=True), max_i=lambda x: x.max(0, keepdims=True),
            cumsum_i=lambda x: np.cumsum(x, 0), min_j=lambda x: x.min(1, keepdims=True), log2e=1.4426950408889634, inf=np.inf)


def _mm(a, b):
    if np.ndim(a) and np.ndim(b):
        return a @ b
    assert (a if np.ndim(b) else b) == 0, "a matrix product with a number other than the start value 0"
    return 0.


MATH["_mm"] = _mm


class Plain(ast.NodeTransformer):
    """x >> Format -> x;  a @ b -> _mm(a, b), which takes the start value 0 of an accumulator"""
    def visit_BinOp(s, n):
        s.generic_visit(n)
        if isinstance(n.op, ast.RShift):
            return n.left
        return ast.Call(ast.Name("_mm", ast.Load()), [n.left, n.right], []) if isinstance(n.op, ast.MatMult) else n


def value(node, env):
    e = Plain().visit(ast.parse(ast.unparse(node), mode="eval"))
    with np.errstate(all="ignore"):
        return eval(compile(ast.fix_missing_locations(e), "<formula>", "eval"), {}, env)


def fmt(n):
    """format annotation -> (kind, index texts, transposed, own columns, state)"""
    T = own = state = False
    while not (isinstance(n, ast.Subscript) and n.value.id != "State"):
        if isinstance(n, ast.Attribute):
            T, n = True, n.value
        elif isinstance(n, ast.Call):
            own, n = own or n.func.attr == "cols", n.func.value
        else:
            state, n = True, n.slice
    it = n.slice.elts if isinstance(n.slice, ast.Tuple) else [n.slice]
    return n.value.id, [ast.unparse(x) for x in it[1:]] or ["i"], T, own, state


class Program:
    tap = None                                                             # tap(block, {argument: value over i and j}, rows, columns, scalars): called for every call of a @block
    def __init__(s, name, tensors, loops, **sizes):
        s.tree, s.tensors, s.loops, s.sizes = ast.parse((EX / f"{name}.py").read_text()), tensors, loops, sizes
        s.defs, s.used, axes = {}, set(), {}
        s.proven = premises.proven(EX / f"{name}.py")
        for n in s.tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
                axes[n.targets[0].id] = n.value
            elif isinstance(n, ast.FunctionDef):
                d = n.decorator_list[0]
                s.defs[n.name] = (d.id if isinstance(d, ast.Name) else d.func.id, n, dict(axes))
        s.blocks = {k for k, (e, _, _) in s.defs.items() if e == "block"}
        s.values = {}

    # -- a @block: its equations over the rows i and the columns j
    def block(s, name, args):
        _, f, axes = s.defs[name]
        s.used.add(name)
        ps = f.args.args
        dfl = [None] * (len(ps) - len(f.args.defaults)) + f.args.defaults
        env = dict(MATH, **s.sizes, **{k: F(ast.literal_eval(v.args[0])) for k, v in axes.items() if v.func.id == "const"})
        scalars = [k for k, v in axes.items() if v.func.id == "scalar"]
        env.update({k: s.now[k] for k in scalars if k in s.now})
        n = lambda ax: int(axes[ax].args[0].value) if axes[ax].args and str(axes[ax].args[0].value).isdigit() else None
        given, rows, width = [], set(), set()
        for p, d, a in zip(ps, dfl, list(args[:len(ps)]) + [None] * (len(ps) - len(args))):
            kind, ix, T, own, state = fmt(p.annotation)
            if a is None:
                a = ast.literal_eval(d.args[0] if isinstance(d, ast.Call) else d)
            a = np.asarray(a, F)
            assert not np.isnan(a).any(), f"{name}: {p.arg} holds values nobody wrote"
            a = a.T if T else a
            if a.ndim == 1 and kind != "Vec":
                a = a[None]
            if a.ndim == 0 or ix == ["None"]:
                assert a.ndim == 0 or a.shape[0] == 1 or kind == "Vec", f"{name}: {p.arg} is one row, got {a.shape}"
            elif not any("i" in [x.id for x in ast.walk(ast.parse(e)) if isinstance(x, ast.Name)] for e in ix):
                k = eval(ix[0], {}, env)
                a = a.reshape(-1)[k] if kind == "Vec" and a.size > 1 else a[k:k + 1] if kind != "Vec" and len(a) > 1 else a
            else:
                r = 0
                while all(eval(e, {}, dict(env, i=r)) < m for e, m in zip(ix, a.shape)):
                    r += 1
                r = min(r, int(np.prod(a.shape[:len(ix)]))) if len(ix) > 1 else r
                rows.add(r)
                given.append((p.arg, a, ix, kind))
                a = a[tuple(np.array([eval(e, {}, dict(env, i=q)) for q in range(r)]) for e in ix)]
                a = a.reshape(-1, 1) if kind == "Vec" else a
            if a.ndim == 2 and kind != "Vec" and not own:
                width.add(a.shape[1])
            env[p.arg] = a
        assert len(rows) <= 1, f"{name}: the arguments have {sorted(rows)} rows"
        assert len(width) <= 1, f"{name}: the arguments have {sorted(width)} columns"
        given_as = {k.arg: ast.literal_eval(k.value) for d in s.defs[name][1].decorator_list if isinstance(d, ast.Call) for k in d.keywords if k.arg in ("falling", "le")}
        lang.premises(dict(falling=given_as.get("falling", ()), order=given_as.get("le") or s.proven.get(name, ())), env.get)      # what the derived code relies on, written or proven
        r, c = (rows or {n("i") or 1}).pop(), (width or {n("j") if "j" in axes else 1}).pop() or 1
        assert not n("i") or r % n("i") == 0, f"{name}: {r} rows, the block takes {n('i')}"
        assert "j" not in axes or not width or not n("j") or c % n("j") == 0, f"{name}: {c} columns, the block takes {n('j')}"
        env.update(i=np.arange(r)[:, None], j=np.arange(c)[None], I=np.eye(r))
        if Program.tap:
            Program.tap(name, {p.arg: env[p.arg] for p in ps}, r, c, {k: env[k] for k in scalars if k in env})
        outs, states = [], [p.arg for p in ps if fmt(p.annotation)[4]]
        for st in f.body:
            t = st.targets[0].id
            y = env[t] = value(st.value, env)
            if isinstance(st.value, ast.BinOp) and isinstance(st.value.op, ast.RShift):
                kind, ix, *_ = fmt(st.value.right)
                y = np.atleast_2d(y)
                y = np.broadcast_to(y, (r if ix != ["None"] else 1, y.shape[1] if kind in ("Vec", "Diag") else c))
                if kind == "Diag":
                    y = np.diag(y[:, 0])
                elif kind == "Vec" or ix == ["None"]:
                    y = y.reshape(-1)
                elif len(ix) > 1:                              # rows i go to [index 0, index 1]
                    at = [np.array([eval(e, {}, dict(env, i=q)) for q in range(r)]) for e in ix]
                    z = np.full((at[0].max() + 1, at[1].max() + 1, y.shape[1]), np.nan)
                    z[tuple(at)] = y
                    y = z
                outs.append(y)
        outs += [env[x].reshape(-1) for x in states]
        return outs[0] if len(outs) == 1 else tuple(outs)

    # -- a block of formulas
    def formulas(s, name, args, loc):
        _, f, _ = s.defs[name]
        env = dict(MATH, **s.sizes, **loc, **s.tensors)
        env.update({b: (lambda *a, b=b: s.block(b, a)) for b in s.blocks})
        env.update({p.arg: a for p, a in zip(f.args.args, args)})
        own = {}
        for st in f.body:
            js = {len(np.atleast_2d(env[x.id])[0]) for x in ast.walk(st.value) if isinstance(x, ast.Name) and np.ndim(env.get(x.id, 0)) and x.id in own}
            env["j"] = np.arange(max(js))[None] if js and len(js - {1}) <= 1 else None               # the column index of the value in the statement
            v, t = value(st.value, env), st.targets[0]
            v = tuple(int(np.squeeze(x)) for x in v) if isinstance(st.value, ast.Tuple) and isinstance(t, ast.Name) else v
            many = isinstance(t, ast.Tuple)
            for x, y in zip(t.elts if many else [t], v if many else [v]):
                if isinstance(x, ast.Name):
                    env[x.id] = own[x.id] = y
                    continue
                b, ix = x.value.id, value(ast.Subscript(ast.Name("_index", ast.Load()), x.slice, ast.Load()), dict(env, _index=np.s_))
                if b in s.tensors:
                    s.tensors[b][ix] = y
                    continue
                ix = ix if isinstance(ix, tuple) else (ix,)
                need = [z.stop if isinstance(z, slice) and z.stop else q for z, q in zip(ix, np.shape(y))]          # a buffer grows to hold what is stored; NaN: not written
                old = np.asarray(env[b], F) if b in env else np.empty([0] * len(need), F)
                new = np.full([max(q) for q in zip(need, old.shape)], np.nan, F)
                new[tuple(slice(0, q) for q in old.shape)] = old
                new[ix] = y
                env[b] = own[b] = new
        return own

    # -- the serial program
    def run(s):
        f, = [f for e, f, _ in s.defs.values() if e == "kernel"]
        miss = [a.arg for a in f.args.args if a.arg not in s.tensors]
        assert not miss, f"tensors {miss} have no value"
        s.walk(f.body, {})
        left = s.blocks - s.used
        assert not left, f"blocks never used: {sorted(left)}"
        return s.tensors

    # a value belongs to the loop iteration it was first written in; a later write in an inner loop, or in another loop over the same variable, replaces it
    def key(s, name, loc):
        here = {(k, str(v)) for k, v in loc.items()}
        return max((k for k in s.values if k[0] == name and k[1] <= here), key=lambda k: len(k[1]), default=None)

    def get(s, name, loc):
        k = s.key(name, loc)
        if not k and name not in loc and name not in s.tensors:            # made in a loop that is not around the reader: an array over that loop
            all_ = [q for q in s.values if q[0] == name]
            names = {a for q in all_ for a, _ in q[1]} - set(loc)
            here = {(a, str(v)) for a, v in loc.items()}
            all_ = [q for q in all_ if {x for x in q[1] if x[0] not in names} <= here]
            assert all_ and len(names) == 1, f"{name} has no value here"
            return np.stack([s.values[q] for q in sorted(all_, key=lambda q: int(dict(q[1])[min(names)]))])
        return loc[name] if name in loc else s.values[k] if k else s.tensors[name]

    def put(s, name, loc, v): s.values[s.key(name, loc) or (name, frozenset((k, str(x)) for k, x in loc.items()))] = v

    def walk(s, body, loc):
        for st in body:
            if isinstance(st, ast.For):
                r = s.loops[st.target.id]
                for x in r(loc, lambda n: s.get(n, loc)) if callable(r) else r:
                    s.walk(st.body, dict(loc, **{st.target.id: x}))
                continue
            t = st.targets[0]
            outs = [x.id for x in t.elts] if isinstance(t, ast.Tuple) else [t.id]
            if not isinstance(st.value, ast.Call):
                v = ast.literal_eval(st.value)
                for o, x in zip(outs, v if isinstance(v, tuple) else [v]):
                    s.put(o, loc, x)
                continue
            args, s.now = [], loc
            for a in st.value.args:
                if isinstance(a, ast.Call):                    # prev(x): the last value of x of this head; written before the loop or in the chunk before
                    a = a.args[0]
                e = {x.id: s.get(x.id, loc) for x in ast.walk(a) if isinstance(x, ast.Name)}
                args.append(value(a, e))
            name = st.value.func.id
            if name in s.blocks:
                r = s.block(name, args)
                r = dict(zip(outs, r if len(outs) > 1 else [r]))
            else:
                r = s.formulas(name, args, loc)
            for o in outs:
                if o in s.tensors:
                    if name in s.blocks:                       # an equation block writes a tensor itself: the caller gives its place
                        s.loops["store"](s.tensors, o, r[o], loc)
                else:
                    s.put(o, loc, r[o])


def nmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(b)
    if a.shape != b.shape or not (np.isfinite(a) == m).all() or not np.array_equal(a[~m], b[~m]):
        return float("inf")
    e, z = ((a[m] - b[m]) ** 2).sum(), (b[m] ** 2).sum()
    return float(e / z if z else e)


D = 128
f64 = lambda a: {k: np.asarray(v, float) for k, v in a.items()}


def chunked(x):                     # [T, H, ..] -> [chunk, H, 64, ..]
    return np.moveaxis(x.reshape(len(x) // 64, 64, *x.shape[1:]), 2, 1)


def pieces(n, size): return [slice(x, min(x + size, n)) for x in range(0, n, size)]


SHARE = 0, 1                                               # (k, n): the cases below go through every n-th kind of input only, from the k-th on (tw_pick/cases.py, several processes)
share = lambda kinds: list(kinds)[SHARE[0]::SHARE[1]]


def gdn_prefill():
    import gdn_stress as G
    import ops_ref as R
    for kind in share((*G.KINDS, *R.KINDS["gdn_prefill"])):
        T = 192
        a = f64(G.inputs(T, kind) if kind in G.KINDS else R.gdn_prefill_inputs(dict(T=T, HK=16, HV=32), kind))
        ref = G.oracle(a)
        t = {n: chunked(a[n]) for n in ("Q", "K", "V")}
        t.update({n: chunked(a[n][..., None])[..., 0] for n in ("gates", "betas")}, S0=a["S0"], S1=np.full((32, D, D), np.nan), output=np.full((T // 64, 32, 64, D), np.nan))
        for n in ("gates", "betas"):                           # the block fetches one copy for all heads: [chunk, token, head]
            t[n] = PerHead(a[n].reshape(T // 64, 64, 32))
        Program("gdn_prefill", t, dict(h=range(32), c=range(T // 64)), tokens=T).run()
        yield kind, dict(output=nmse(np.moveaxis(t["output"], 1, 2).reshape(T, 32, D), ref["output"]), S1=nmse(t["S1"], ref["S1"]))


class PerHead:
    """gates[c, h]: the rows of the chunk for every head; the block takes column h of it (gdn_col)"""
    def __init__(s, x): s.x = x
    def __getitem__(s, k): return s.x[k[0]]


def kda_prefill():
    import kda_inputs as I
    import kda_oracle as O
    for gate, s0, x in share((("kimi", "random", 1), ("weak", "random", 1), ("stress", "random", 1), ("kimi", "zero", 1), ("kimi", "random", 8), ("weak", "random", 8), ("stress", "random", 8))):
        T, H = 192, 4
        a = f64(I.make_inputs(T, H, gate=gate, s0=s0)[0])
        a.update(v=a["v"] * x, S0=a["S0"] * x)
        ref = O.kda_oracle(a["q"], a["k"], a["v"], a["g"], a["beta"], a["S0"])
        t = dict(Q=chunked(a["q"]), K=chunked(a["k"]), V=chunked(a["v"]), G=chunked(a["g"]), Beta=chunked(a["beta"][..., None])[..., 0], S0=a["S0"],
                 S1=np.full((H, D, D), np.nan), O=np.full((T // 64, H, 64, D), np.nan))
        Program("kda_prefill", t, dict(c=range(T // 64), hg=range(H)), T=T, n_heads=H).run()
        yield f"{gate}/{s0}/{x}", dict(O=nmse(np.moveaxis(t["O"], 1, 2).reshape(T, H, D), ref["O"]), S1=nmse(t["S1"], ref["S1"]))


def mamba2_prefill():
    import mamba2_inputs as I
    import mamba2_oracle as O
    for var in share(("real", "real_x8", "dt_big", "weak_decay", "mixed_heads")):
        T, H, G = 192, 32, 1 if "real" in var else 4
        a = f64(I.make_inputs(T, H, G, variant=var.split("_x")[0])[0])
        if var == "real_x8":
            a.update(x=a["x"] * 8, S0=a["S0"] * 8)
        if var == "dt_big":                    # cum would reach -32521 and e^-cum leave even this exponent range; the block itself is checked on it by tw_gen/check_high.py
            a["dt"] = a["dt"] / 4
        ref = O.mamba2_oracle(a["x"], a["dt"], a["A"], a["B"], a["C"], a["S0"], a["dt_bias"])
        ch = lambda x: x.reshape(T // 64, 64, *x.shape[1:])
        t = dict(X=chunked(a["x"]), DT=ch(a["dt"]), A_diag=a["A"], Bm=chunked(a["B"]), Cm=chunked(a["C"]), dt_bias=a["dt_bias"], S0=a["S0"],
                 S1=np.full_like(a["S0"], np.nan), Y=np.full((T // 64, H, 64, 64), np.nan))
        Program("mamba2_prefill", t, dict(w=range(1), c=range(T // 64), b=range(G), hg=range(H)), T=T, n_heads=H, n_groups=G).run()
        yield var, dict(Y=nmse(np.moveaxis(t["Y"], 1, 2).reshape(T, H, 64), ref["O"]), S1=nmse(t["S1"], ref["S1"]))


def dsa_indexer():
    import dsa_indexer_inputs as I
    import dsa_indexer_oracle as O
    for kind in share(("synth", "all_negative", "masked_rows", "mask_finite", "w_tiny", "q_x16")):
        a = I.make_variant(kind, 32, 256, 64, D)
        ref = O.oracle(**a)
        t = dict(f64(a), res=np.full((32, 256), np.nan))
        Program("dsa_indexer", t, dict(t=range(32)), T=32).run()
        yield kind, dict(res=nmse(t["res"], ref))


def gdn_decode():
    import ops_ref as R
    for kind in share(R.every_kind("gdn_decode")):
        a = f64(R.inputs_of("gdn_decode", dict(HK=16, HV=32), kind))
        ref = R.gdn_decode_oracle(a)
        t = dict(q=a["Q"], k=a["K"], v=a["V"], g=a["gates"], beta=a["betas"], S0=a["S0"], S1=np.full((32, D, D), np.nan), o=np.full((32, 1, D), np.nan))
        store = lambda T, o, y, loc: T[o].__setitem__((loc["hv"], loc["t"]), y)
        Program("gdn_decode", t, dict(hv=range(32), t=range(1), store=store), HK=16).run()
        yield kind, dict(o=nmse(t["o"], ref["output"]), S1=nmse(t["S1"], ref["S1"]))


def fa_prefill_range():
    import ops_ref as R
    for kind in share((k for k in R.every_kind("fa_prefill") if k not in ("lpadz", "norow"))):
        # lpadz, norow: queries without any key are 0 / 0 in the formula and 0 by the rule of the operator; they are among the inputs of the whole kernels (whole_cases.py)
        S, H, KVH = 256, 8, 2
        a = f64(R.inputs_of("fa_prefill", dict(S=S, H=H, KVH=KVH), kind))
        ref = R.fa_oracle(a)
        t = dict({n: a[n] for n in ("Q", "K", "V", "mask")}, output=np.full((H, S, D), np.nan))

        def kv(loc, get):
            lo, hi = get("kv_range")                           # rounded out to 64
            return [slice(x, x + 64) for x in range(lo // 64 * 64, -(-hi // 64) * 64, 64)]
        Program("fa_prefill_range", t, dict(q_rows=pieces(S, 32), h=range(KVH), kv_rows=kv), G=H // KVH, gqa=H // KVH, D=D, S=S).run()
        yield kind, dict(output=nmse(t["output"], ref["output"]))




def fa_decode():
    import ops_ref as R
    for kind in share(R.every_kind("fa_decode")):
        KV, H, KVH = 256, 8, 2
        a = f64(R.fa_decode_inputs(dict(KV=KV, H=H, KVH=KVH), kind))
        ref = R.fa_oracle(a)
        out = np.full(np.shape(ref["output"]), np.nan)
        t = dict(Q=a["Q"], K=a["K"], V=a["V"], mask=a["mask"], output=out)
        store = lambda T, o, y, loc: T[o].reshape(KVH, H // KVH, D).__setitem__(loc["kh"], y)
        t["Q"] = a["Q"].reshape(H, D)
        t["mask"] = a["mask"].reshape(-1)
        Program("fa_decode", t, dict(kh=range(KVH), blk=pieces(KV, 64), store=store), G=H // KVH, KVH=KVH).run()
        yield kind, dict(output=nmse(out, ref["output"]))


def _gemm():
    import ops_ref as R
    for kind in share(R.every_kind("gemm_prefill")):
        a = f64(R.inputs_of("gemm_prefill", dict(M=64, N=96, K=128), kind))
        yield kind, a["X"], a["W"]


class Packed(dict):
    """the packed weights: Wp[cols] is the piece of columns cols"""
    def __setitem__(s, k, v): super().__setitem__(str(k), v)
    def __getitem__(s, k): return super().__getitem__(str(k))


def gemm_prefill_packed():
    """gemm_pack_weight, then gemm_prefill_packed on its result"""
    for kind, X, W in share(_gemm()):
        Y, Wp = np.full((64, 96), np.nan), Packed()
        Program("gemm_pack_weight", dict(W=W, Wp=Wp), dict(cols=pieces(96, 32))).run()
        Program("gemm_prefill_packed", dict(X=X, Wp=Wp, Y=Y), dict(rows=pieces(64, 32), cols=pieces(96, 32))).run()
        yield kind, dict(Y=nmse(Y, X @ W.T))


def gemm_decode():
    for kind, X, W in share(_gemm()):
        Y = np.full(96, np.nan)
        Program("gemm_decode", dict(X=X[0], W=W, Y=Y), dict(g=pieces(96, 32), store=lambda T, o, y, loc: T[o].__setitem__(loc["g"], y))).run()
        yield kind, dict(Y=nmse(Y, W @ X[0]))


CASES = {f.__name__: f for f in (gdn_prefill, kda_prefill, mamba2_prefill, dsa_indexer, gdn_decode, fa_prefill_range, fa_decode, gemm_prefill_packed, gemm_decode)}
NMSE = dict(fa_prefill_range=5e-4, fa_decode=5e-4, gemm_prefill_packed=5e-4, gemm_decode=5e-4,
            gdn_prefill=5e-3, gdn_decode=1e-7, kda_prefill=5e-3, mamba2_prefill=2e-7, dsa_indexer=1e-6)
