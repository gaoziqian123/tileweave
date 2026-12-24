"""Inputs and right answers for one call of a block (calls.py), made from the operator's own inputs, normal and stress (tw_gen/formulas.py): the serial program of the example is run as
formulas in NumPy, the inputs of every call of the block are kept, fitted to the size of the call (a longer call repeats rows and columns, a shorter one takes the first ones),
rounded to the element type of the buffer and put where the formats say.  The answer is the equations on exactly what the buffers hold, in long double.  No operator is known here.

    taken(example)                              {block: [(kind, inputs over i and j, rows, columns, scalars)]}
    loads(problem, call, taken[block], lanes)   [(kind, {argument: content}, {argument: answer})]; an answer is NaN where anything may stand"""
import ast
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for d in ("tw_front", "tw_gen", "tw_kernel"):
    if str(ROOT / d) not in sys.path:
        sys.path.insert(0, str(ROOT / d))
import formulas as TF  # noqa: E402

F, NP = TF.F, {"float16": np.float16, "float32": np.float32, "int32": np.int32}
DIAG = np.array([r // 2 * 64 + 2 * r + r % 2 for r in range(32)])
up = lambda a, m: -(-a // m) * m


def taken(example, share=(0, 1)):
    """share: (k, n): of the k-th, k+n-th .. kind of input only"""
    out, TF.SHARE = {}, share
    TF.Program.tap = lambda name, env, r, c, scalars: out.setdefault(name, []).append([None, {k: np.array(v, F) for k, v in env.items()}, r, c, scalars])
    try:
        for k, _ in TF.CASES[Path(example).stem]():
            for q, calls in out.items():
                new = [[k, *x[1:]] for x in calls if x[0] is None]
                keep = {id(x) for n in (2, 6) for x in chosen(new, min(n, len(new)))} if new else ()       # as many as loads() takes of a kind
                out[q] = [x for x in calls if x[0] is not None] + [x for x in new if id(x) in keep]
    finally:
        TF.Program.tap, TF.SHARE = None, (0, 1)
    return out


def merged(parts):
    """what taken() gives for share (0, n), (1, n) .. put together, the kinds in the order of the operator's list"""
    out = {}
    for q in dict.fromkeys(q for p in parts for q in p):
        groups = []
        for p in parts:
            g = {}
            for x in p.get(q, ()):
                g.setdefault(x[0], []).append(x)
            groups.append(list(g.values()))
        out[q] = [x for k in range(max(map(len, groups))) for g in groups if k < len(g) for x in g[k]]
    return out


def spread(items, n):
    """n of the items, evenly over the list"""
    return [items[(2 * k + 1) * len(items) // (2 * n)] for k in range(n)]


def special(x):
    """per input of a call: no value, some values or all values are infinite or as large as a masked score; no row, some rows or all rows are zero.  The code of a block treats them differently"""
    def case(a):
        a = np.nan_to_num(np.asarray(a, np.float64), nan=0.0)
        if not a.size:
            return 0, 0
        masked, zero = np.mean(~(np.abs(a) < 65504)), np.mean(~np.any(a, axis=-1)) if a.ndim > 1 and a.shape[-1] > 1 else 0
        return tuple(int(s > 0) + int(s == 1) for s in (masked, zero))
    return tuple(map(case, x[1].values()))


def chosen(xs, n):
    """n of the calls, evenly over the list; but every case of special() that occurs is among them, if need be with more than n"""
    out, seen = [], {}
    for x in xs:
        seen.setdefault(special(x), []).append(x)
    if len(seen) > 1:
        out = [v[len(v) // 2] for v in seen.values()]
    return out + spread(xs, n - len(out)) if n > len(out) else out


def tiles(a, order):
    """rows x columns -> 32 x 32 tiles, two rows interleaved, in storage order; leading dimensions stay"""
    *lead, r, c = a.shape
    x = a.reshape(-1, r // 32, 32, c // 32, 32).transpose(0, 1, 3, 2, 4).reshape(-1, r // 32, c // 32, 16, 2, 32).swapaxes(4, 5)
    return (x if order == "row" else x.swapaxes(1, 2)).reshape(*lead, r * c)


class Block:
    """the equations of a translated @block on the buffers of one call"""
    def __init__(s, problem, call):
        import derived
        s.p, s.call, T = problem, call, problem["tensors"]
        sig = [x for x in re.split(r",\s*", re.search(r"def \w+\((.*)\):", problem["signature"])[1]) if x not in ("tid", "nworkers")]
        s.given = dict(zip(s.names(sig), call.args))
        if call.fn.endswith("_span"):                                         # the block's own output is the group of flags inside the form
            s.given[next(t.param for q, t in T.items() if q in derived.outputs(problem))] = s.given["flags"]
        s.num = {k: v[1] for k, v in s.given.items() if v[0] == "num"}
        s.absent = {t.param for t in T.values() if s.given[t.param][0] == "none"}
        n = lambda e: None if e is None else int(eval(e, {}, dict(s.num)))
        (i, _, _), j = problem["axes"]["i"], problem["axes"].get("j") or ("1", None, 1)
        s.rows, s.cols, s.room = n(i), n(j[0]), n(j[1]) or n(j[0])
        if call.fn.endswith("_span"):
            s.cols = s.room = s.num["width_"]
        s.out = derived.outputs(problem)
        s.inputs = [q for q in T if q not in s.out]
        s.shape = {k: v[1] for k, v in s.given.items() if v[0] == "buf"}

    def beside(s):
        """numbers among the arguments that are no length: they say which column or row is taken, not how much work there is"""
        used = " ".join(str(x) for ax in s.p["axes"].values() for x in ax if x) + " " + " ".join(s.p["facts"]) + " first_row width_"
        return [k for k in s.num if not re.search(rf"\b{k}\b", used)]

    def names(s, sig):
        """the arguments of the function that is called: its own text for the forms written around a block (derived.py)"""
        fn, base = s.call.fn, re.search(r"def (\w+)\(", s.p["signature"])[1]
        if fn == f"{base}_stream":
            src = next(t.param for q, t in s.p["tensors"].items() if q not in __import__("derived").outputs(s.p))
            dst = next(t.param for t in s.p["tensors"].values() if t.param != src)
            rows = s.p["axes"]["i"][0]
            return [src, "ring", dst, "first_row", rows, *(x for x in sig if x not in (src, dst, rows))]
        if fn == f"{base}_span":
            dst = next(t.param for q, t in s.p["tensors"].items() if q in __import__("derived").outputs(s.p))
            return [*(x for x in sig if x != dst), "flags", "span", "width_"]
        return sig

    # -- where element (i, j) of a value is: the rows of the buffer (one index per leading dimension), or None: the same for every row
    def place(s, q):
        t, n = s.p["tensors"][q], s.rows
        first = s.num.get("first_row", 0) if s.call.fn.endswith("_stream") and q in s.inputs else 0
        at = [np.array([eval(e, {}, dict(s.num, i=r)) for r in range(n)]) for e in t.index]
        if first:
            at[0] = at[0] + first
        return at

    def view(s, q, buf):
        """the buffer as [rows .., columns]; a leading dimension of length 1 more than the format has is dropped"""
        t = s.p["tensors"][q]
        x = buf.swapaxes(-1, -2) if t.view else buf
        want = len(t.index) + (0 if t.fmt == "vec" else 1)
        if t.fmt == "diag":
            return x
        while x.ndim > want and x.shape[0] == 1:
            x = x[0]
        if x.ndim == want - 1 and not t.index == ():
            x = x[None]
        assert x.ndim == want, f"{q}: {buf.shape} for the index {t.index}"
        return x

    def put(s, q, buf, v, cols):
        """v over i and j -> the buffer"""
        t, x, at = s.p["tensors"][q], s.view(q, buf), s.place(q)
        if t.fmt == "diag":
            r = np.arange(s.rows)
            x.reshape(-1, 32, 32)[r // 32, r % 32, r % 32] = np.broadcast_to(v, (s.rows, 1))[:, 0]
        elif t.fmt == "vec":
            x[tuple(at)] = np.broadcast_to(v, (s.rows, 1))[:, 0]
        elif not at:
            x[:cols] = np.broadcast_to(v, (s.rows, cols))[0]
        else:
            x[(*at, slice(0, cols))] = np.broadcast_to(v, (s.rows, cols))

    def get(s, q, buf, cols):
        t, x, at = s.p["tensors"][q], s.view(q, buf), s.place(q)
        if t.fmt == "vec":
            return x[tuple(at)].reshape(-1, 1)
        return (x[None, :cols] if not at else x[(*at, slice(0, cols))]).astype(F)

    def width(s, q): return int((s.p.get("cols") or {}).get(q, s.cols))

    def solve(s, env):
        """{output: value over i and j} (long double)"""
        e = dict(TF.MATH, wide=lambda x: x, half=lambda x: x, **{k: F(v) for k, v in s.p["consts"].items()}, **{k: v for k, v in s.num.items()}, **env)
        e.update(i=np.arange(s.rows)[:, None], j=np.arange(s.cols)[None], I=np.eye(s.rows))
        for line in s.p["eqs"].split("\n"):
            if line.strip():
                st = ast.parse(line.strip()).body[0]
                e[st.targets[0].id] = TF.value(st.value, e)
        return {q: e[q] for q in s.out}

    def one(s, src):
        """({parameter: content}, {parameter: answer}) for one kept call"""
        _, env, r0, c0, _ = src
        T, buf, want = s.p["tensors"], {}, {}
        for k, (kind, *a) in s.given.items():
            if kind == "buf" and k not in ("ring", "flags", "span"):
                buf[k] = np.zeros(a[0], NP[a[1]])
        for q in s.inputs:
            t = T[q]
            if t.param in s.absent:
                continue
            v = np.atleast_2d(env[q])
            v = v[np.arange(s.rows) % len(v)][:, np.arange(s.width(q) if t.fmt != "vec" else 1) % v.shape[1]]
            with np.errstate(over="ignore"):
                s.put(q, buf[t.param], v.astype(NP[t.dtype]), s.width(q))
        read = {q: s.get(q, buf[T[q].param], s.width(q)).astype(F) if T[q].param not in s.absent else F(T[q].absent) for q in s.inputs}
        TF.lang.premises(s.p, read.get)
        res = s.solve(read)
        for q, v in res.items() if not s.call.fn.endswith("_span") else ():
            t = T[q]
            y = want.setdefault(t.param, np.full(s.given[t.param][1], np.nan, F))
            if t.fmt == "diag":                                               # the places beside the diagonal: 0, set by the caller
                k = up(s.rows, 32) // 32
                z = np.zeros((k, 32, 32), F)
                z[:, np.arange(32), np.arange(32)] = np.nan
                y.reshape(-1, 32, 32)[:k] = z
            s.put(q, y, v, s.cols)
            if t.fmt in ("row", "tile") and t.index == ("i",) and not t.view:
                x = s.view(q, y)
                if t.pad_j == 0:
                    x[:s.rows, s.cols:s.room] = 0
                if t.pad_i == 0:
                    x[s.rows:up(s.rows, 32)] = 0
        if s.call.fn.endswith("_span"):                                       # the range of the columns that are set, rounded out to 64
            u = np.nonzero(np.atleast_2d(res[s.out[0]])[0])[0]
            want = {"span": np.full(s.given["span"][1], np.nan, F)}
            want["span"][:2] = (u[0] // 64 * 64, min(up(u[-1] + 1, 64), s.cols)) if len(u) else (0, 0)
        return buf, want

    def stored(s, param, x, diag=False):
        """values -> storage order (flat, leading dimension of the lanes kept by the caller)"""
        layout = s.given[param][3]
        if any(t.fmt == "diag" for t in s.p["tensors"].values() if t.param == param):
            y = np.zeros((x.size // 1024, 1024), x.dtype)
            z = x.reshape(-1, 32, 32)
            y[:] = tiles(z, "row").reshape(-1, 1024)
            return y.reshape(-1)
        if "tile32" in layout:
            assert "inner_transpose" not in layout, "a layout with turned tiles has no rule here"
            return tiles(x, "column" if "tile_order='column'" in layout else "row").reshape(-1)
        return x.reshape(-1)


def loads(problem, call, kept, per_kind=2):
    """one entry per input kind and turn: ({parameter: [lanes, elements]}, {parameter: [lanes, elements]}); lanes: 6 when every thread has its own buffers, else 1"""
    b, lanes, out = Block(problem, call), 6 if call.how == "own" else 1, []
    kinds = {}
    for x in kept:
        kinds.setdefault(x[0], []).append(x)
    for kind, xs in kinds.items():
        src = chosen(xs, lanes if lanes > 1 else min(per_kind, len(xs)))
        src += spread(xs, -len(src) % lanes)
        for k in range(len(src) // lanes):
            pairs = [b.one(x) for x in src[k * lanes:(k + 1) * lanes]]
            ins = {p: np.stack([b.stored(p, i[p]) for i, _ in pairs]) for p in pairs[0][0]}
            wants = {p: np.stack([b.stored(p, w[p]) for _, w in pairs]) for p in pairs[0][1]}
            out.append((f"{kind}#{k}" if len(src) > lanes or lanes == 1 else kind, ins, wants))
    return b, out
