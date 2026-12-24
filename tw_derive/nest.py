"""Blocks with matrix operations (2026-12-22 derive-highlevel): `a @ b.T`, `tril(x, k)`, `inverse(I + L)` next to the element-wise operations, on small matrices of
a size known when HexTile compiles.  The front end writes general operations; this module proves what may be fused, reordered or rewritten.  Nothing here names a
block, an operator or a shape.

Every value has a shape (rows, columns); 1 broadcasts: a Vec is a column (n x 1: one value per ROW, scales rows), its .T is a row (1 x n: scales columns).

Rules (each: property used -> what it allows)
 R40 demand     tril(x, k) reads the places j <= i + k of x only.  The demand goes down through element-wise operations; inverse(I + L) reads L strictly below the
                diagonal.  Places nobody reads are not computed.  (definition of the operations)
 R41 fusion     value row i of an element-wise operation needs rows i of its operands; row i of a @ w.T restricted to j <= i needs rows <= i of w; row i of
                inverse(I + L) needs L row i and result rows < i.  So all equations of a block run in ONE loop over i; only the factor w and the result of
                the inverse are stored.  An unrestricted product reads every row of w: w is computed in a loop of its own before (fission).  (dependences)
 R42 traversal  the inner sum of a product is a sum over an associative, commutative +: any order, split into partial sums.  'dot': row i with row j, reduction over
                the lanes (uses R40, no transpose of the factors); 'outer': a scalar of row i times a register over j (needs w by columns; for inner length 1
                that is the transposed vector itself).
 R43 exponents  factors that contain exp: (a exp(x_i)) (b exp(y_j)) = a b exp(x_i + y_j).  exp(x) and exp(y) alone may leave the range of float32 although the
                product does not, so they are never evaluated alone.  Two legal evaluations:
                'direct'  exp(x_i + y_j) per pair (always legal);
                'roll'    a diagonal scaling of the inner index that moves with the row: with D_i = exp(x_i) (one entry per inner index),
                          U W^T = (U D_i^-1) (W D_i)^T, and W D_i = (W D_(i-1)) exp(x_i - x_(i-1)): row i multiplies the stored factor by one ratio.  The stored
                          entry IS b exp(x_i + y_j), the exact factor of the pair, so it leaves the range only if the pair does.  Legal: x does not rise from
                          row to row (premise of the caller, `falling=`): then every ratio is <= 1 and an entry that has reached 0 stays 0, as the exact one.
                          Error: at most one rounding per row more than 'direct'; entries below 2^-126 may be flushed: an absolute error below
                          2^-126 |a b| per term.  Rows that enter at i = j start with exp(x_j + y_j); terms that cancel symbolically (y = -x) give exactly 1.
 R44 inverse    X = inverse(I + L), L strictly lower triangular (required; proven from tril(.., k < 0)): (I + L) X = I gives X_i = e_i - sum_{s < i} L[i, s] X_s
                (induction over i; X is lower triangular with unit diagonal, so the columns behind i are 0).  inverse(I + L) @ B: the same with B_i for e_i, the
                inverse is not formed.  The sum over s is reorderable (R42); B rows are taken together: the common s < first row in one loop, the s inside the
                group in order.
 R45 row count  rows are taken in blocks of 4 (one 4-way lane reduction, two tile row pairs); B of them share one pass over the stored rows (B = 1, 2, 4).
 R46 sum state  a sum that lives in registers across a loop is rounded to float32 after every operation ('ieee'), or kept in the wider register state of the machine and
                rounded once at its end ('state').  Property: one rounding instead of many is never less accurate; legal while the states stay in registers (the
                machine does not spill them correctly): at most 4 rows x 2 registers of them live in the loop.
 R49 row pairs  ('pair') the rows of an inverse are kept as they are stored, float16 with rows 2s, 2s + 1 interleaved.  sum_s L[i, s] X_s over s = 2t, 2t + 1 is then one
                widening product of a register with the pair (L[i, 2t], L[i, 2t + 1]) in every lane pair: half the broadcasts and loads of the row form.  Property: the
                sum over s may be split (R42), a product of two float16 values is exact in the wide state (R46).  Legal: the inverse is read by float16 tile
                outputs only, so every X_s is rounded to float16 anyway; here later rows read the rounded X_s and L rounded to float16.
All arithmetic is float32: float16 inputs are widened (exact), float16 outputs rounded once at the store.
"""
import ast
import re

import device_hexagon as D

W32, GROUP = D.lanes("float32"), 4
OPS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}
ELEM = ("add", "sub", "mul", "max", "min", "exp", "inv", "wide", "half")


class Refused(Exception):
    pass


def applies(p):
    return re.search(r"\btril\(|\binverse\(|@|\.T\b", p["eqs"]) is not None or (
        re.search(r"\bwhere\(i\b[^,]*> j,", p["eqs"]) is not None and any(t.dtype == "float32" for t in p["tensors"].values())) or (      # a float32 triangle mask (R31 has float16 only)
        narrow(p))


def narrow(p):
    """a matrix with a fixed odd number of 32-column tiles and a tile output: a tile row pair is one register of 32 columns, the 64-column engine cannot store it.
    With a number of rows that is no multiple of 32 there is no such matrix: the 64-column engine takes it (it stores half units for a copy, R48)"""
    n, m = (str(p["axes"][a][0]) for a in "ij") if "j" in p["axes"] else ("", "")
    outs = {ln.split("=", 1)[0].strip() for ln in p["eqs"].strip().splitlines()}
    return n.isdigit() and m.isdigit() and int(n) % W32 == 0 and int(m) % (2 * W32) == W32 and any(t.fmt == "tile" and k in outs for k, t in p["tensors"].items())


class Nest:
    def __init__(s, p):
        s.p, s.t, s.defs = p, p["tensors"], {}
        s.n, s.m = (int(p["axes"][a][0]) if str(p["axes"][a][0]).isdigit() else None for a in "ij")
        if s.n is None or s.m is None or s.n % W32 or s.m % W32:
            raise Refused("rows and columns must be numbers, multiples of 32")
        s.width = p.get("cols", {})
        for line in p["eqs"].strip().splitlines():
            a = ast.parse(line.strip()).body[0]
            s.defs[a.targets[0].id] = s.expr(a.value)
        s.outs = [n for n in s.t if n in s.defs]
        s.falling = set(p.get("falling", ()))
        s.need = s.demands()
        s.products = {}
        for v in s.defs:
            s.find(s.defs[v])
        for o in s.outs:
            if s.shape(s.defs[o]) != (s.n, s.m) or s.t[o].fmt not in ("row", "tile"):
                raise Refused(f"output {o}: shape {s.shape(s.defs[o])} into {s.t[o].fmt}")

    # ---- equations
    def expr(s, n):
        e = s.expr
        if isinstance(n, ast.BinOp):
            if isinstance(n.op, ast.MatMult):
                a, b = e(n.left), e(n.right)
                if s.full(a)[0] == "inverse":
                    return ("solve", s.full(a)[1], b)
                return ("matmul", a, b)
            if isinstance(n.op, ast.Div):
                return ("mul", e(n.left), ("inv", e(n.right)))
            return s.fold((OPS[type(n.op)], e(n.left), e(n.right)))
        if isinstance(n, ast.UnaryOp):
            x = e(n.operand)
            return ("const", -x[1]) if x[0] == "const" else ("sub", ("const", 0.0), x)
        if isinstance(n, ast.Constant):
            return ("const", float(n.value))
        if isinstance(n, ast.Name):
            return ("const", s.p["consts"][n.id]) if n.id in s.p["consts"] else ("ref", n.id) if n.id in s.defs else ("load", n.id)
        if isinstance(n, ast.Attribute):
            x = e(n.value)
            return x[1] if x[0] == "T" else ("T", x)
        f = n.func.id
        if f == "tril":
            return ("tril", e(n.args[0]), int(ast.literal_eval(n.args[1])) if len(n.args) > 1 else 0, 0.0)
        if f == "where":                                               # where(i + k > j, x, c): places j <= i + k - 1 of x, the constant c elsewhere
            from graph import tri_cond
            k, c = tri_cond(n.args[0]), e(n.args[2])
            if k is None or c[0] != "const":
                raise Refused("where in a block with matrix operations: a triangle mask with a constant outside")
            return ("tril", e(n.args[1]), k - 1, c[1])
        if f == "inverse":
            a = n.args[0]
            if not (isinstance(a, ast.BinOp) and isinstance(a.op, ast.Add) and isinstance(a.left, ast.Name) and a.left.id == "I"):
                raise Refused("inverse(..) is defined here for I + L")
            L = e(a.right)
            if s.lower(L) >= 0:
                raise Refused("inverse(I + L): L must be strictly lower triangular, written with tril(.., -1)")
            return ("inverse", L)
        if f not in ELEM:
            raise Refused(f"{f} in a block with matrix operations")
        return (f, *(e(a) for a in n.args))

    @staticmethod
    def fold(e):
        k, a, b = e
        if a[0] == b[0] == "const":
            return ("const", {"add": a[1] + b[1], "sub": a[1] - b[1], "mul": a[1] * b[1]}[k])
        return e

    def full(s, e):
        while e[0] == "ref":
            e = s.defs[e[1]]
        return e

    @staticmethod
    def kids(e):
        return [k for k in e[1:] if isinstance(k, tuple)]

    def shape(s, e):
        k = e[0]
        if k == "const":
            return (1, 1)
        if k == "ref":
            return s.shape(s.defs[e[1]])
        if k == "load":
            t = s.t[e[1]]
            if t.fmt == "vec":
                return (s.n, 1)
            if t.fmt == "row" and t.index == ():
                return (1, s.width.get(e[1], s.m))
            return (s.n, s.width.get(e[1], s.m))
        if k == "T":
            return s.shape(e[1])[::-1]
        if k == "matmul":
            a, b = s.shape(e[1]), s.shape(e[2])
            if a[1] != b[0]:
                raise Refused(f"product of {a} and {b}")
            return (a[0], b[1])
        if k == "solve":
            return s.shape(e[2])
        if k in ("tril", "inverse"):
            return s.shape(e[1])
        out = [1, 1]
        for x in s.kids(e):
            for d, v in enumerate(s.shape(x)):
                if v != 1 and out[d] not in (1, v):
                    raise Refused(f"shapes do not fit in {k}")
                out[d] = max(out[d], v)
        return tuple(out)

    def lower(s, e):
        """largest k such that the value may be nonzero at j = i + k (a big number: not triangular)"""
        k = e[0]
        if k == "ref":
            return s.lower(s.defs[e[1]])
        if k == "tril":
            return min(e[2], s.lower(e[1])) if e[3] == 0.0 else 10**6
        if k == "inverse":
            return 0
        if k == "mul":
            return min(s.lower(x) for x in s.kids(e))
        if k in ("add", "sub"):
            return max(-10**6 if x == ("const", 0.0) else s.lower(x) for x in s.kids(e))
        if k in ("wide", "half"):
            return s.lower(e[1])
        return 10**6

    # ---- R40
    def demands(s):
        need = {}

        def down(e, k):
            op = e[0]
            if op == "ref":
                need[e[1]] = max(k, need.get(e[1], -10**6))
                down(s.defs[e[1]], need[e[1]])
            elif op == "tril":
                down(e[1], min(k, e[2]))
            elif op in ("inverse", "solve"):
                down(e[1], -1)
                if op == "solve":
                    down(e[2], 10**6)
            elif op in ("matmul", "T"):
                for x in s.kids(e):
                    down(x, 10**6)
            else:
                for x in s.kids(e):
                    down(x, k)
        for o in s.outs:
            need[o] = 10**6
        for v in reversed(list(s.defs)):
            if v in need:
                down(s.defs[v], need[v])
        return need

    # ---- R43
    def linear(s, e, sign=1.0, out=None):
        """exponent as a sum of terms {tree: coefficient}"""
        out = {} if out is None else out
        k = e[0]
        if k == "ref":
            return s.linear(s.defs[e[1]], sign, out)
        if k in ("add", "sub"):
            s.linear(e[1], sign, out)
            return s.linear(e[2], sign if k == "add" else -sign, out)
        if k == "mul" and "const" in (e[1][0], e[2][0]):
            c, x = (e[1], e[2]) if e[1][0] == "const" else (e[2], e[1])
            return s.linear(x, sign * c[1], out)
        if e != ("const", 0.0):
            out[e] = out.get(e, 0.0) + sign
            if out[e] == 0.0:
                del out[e]
        return out

    def factor(s, e):
        """(plain factors, exponent) of a multiplicative tree"""
        k = e[0]
        if k == "ref":
            return s.factor(s.defs[e[1]])
        if k == "mul":
            (a, x), (b, y) = s.factor(e[1]), s.factor(e[2])
            z = dict(x)
            for t, c in y.items():
                z[t] = z.get(t, 0.0) + c
                if z[t] == 0.0:
                    del z[t]
            return a + b, z
        if k == "exp":
            return [], s.linear(e[1])
        return [e], {}

    def find(s, e):
        if e[0] == "matmul" and e not in s.products:
            a, b = e[1], e[2]
            f = s.full(b)
            byrow = f[0] == "T"
            (pa, x), (pb, y) = s.factor(a), s.factor(f[1] if byrow else f)
            s.products[e] = dict(inner=s.shape(a)[1], cols=s.shape(b)[1], left=pa, right=pb, x=x, y=y, byrow=byrow)
        for k in s.kids(e):
            s.find(k)

    def falls(s, x):
        """x never rises from row to row: every term does (premise falling=), with a positive coefficient; terms equal on every row do not matter"""
        return all(s.shape(t)[0] == 1 or t[0] == "load" and t[1] in s.falling and c > 0 for t, c in x.items())

    def region(s, e, default=10**6):
        """R40: the demand on a product: over every place where it is read"""
        ks = []

        def look(x, k):
            if x == e:
                ks.append(k)
                return
            if x[0] == "tril":
                look(x[1], min(k, x[2]))
            elif x[0] in ("inverse", "solve"):
                look(x[1], -1)
                if x[0] == "solve":
                    look(x[2], 10**6)
            elif x[0] != "ref":
                for y in s.kids(x):
                    look(y, k if x[0] in ELEM else 10**6)
        for v, d in s.defs.items():
            if v in s.need:
                look(d, s.need[v])
        return max(ks, default=default)


# ================================================================ variants
def options(g, pr):
    """(traversal, exponent rule) of one product, with the reason of a refusal"""
    out, why = [], []
    m, exps = pr["inner"], bool(pr["x"] or pr["y"])
    if not exps:
        ways = ["plain"]
    else:
        ways = ["direct"]
        if not pr["x"] or g.falls(pr["x"]):
            ways.append("roll")
        else:
            why.append("roll: the exponent of the left factor is not known to fall from row to row")
    for w in ways:
        if m == 1:
            out.append(("outer", w))
        else:
            if pr["byrow"] and m % 64 == 0 and pr["cols"] % GROUP == 0:
                out.append(("dot", w))
            if w == "plain":
                out.append(("outer", w))
    return out, why


def derive_variants(p):
    try:
        g = Nest(p)
        prods = list(g.products)
        opts, why = [], []
        for e in prods:
            o, y = options(g, g.products[e])
            opts.append(o)
            why += y
    except Refused as x:
        return [], [None], [dict(refused=[str(x)])]
    common = [o for o in opts[0] if all(o in q for q in opts)] if opts else [("none", "plain")]     # one choice for the products of a block (they share the loop)
    sums = any(o[0] in ("dot",) or g.products[prods[0]]["inner"] > 1 for o in common) if opts else False
    batch = sums or any(x[0] in ("inverse", "solve") for d in g.defs.values() for x in every(g, d))
    out = []
    solves = [x for d in g.defs.values() for x in every(g, d) if x[0] in ("inverse", "solve")]
    for (tr, w), B, state in ((o, b, q) for o in common for b in ((1, 2, 4) if batch else (1,)) for q in ("ieee", "state", *(("pair",) if pairs(g, solves) else ()))):
        if state == "pair" and (B == 1 or 2 * B * max(g.shape(x)[1] // W32 for x in solves) > 8):          # R49, R46: two half sums per row
            continue
        regs = B * max([g.shape(x)[1] // W32 for x in solves] + [sum(g.products[e]["cols"] // W32 for e in prods if g.products[e]["inner"] > 1) if tr == "outer" else 0])
        if state == "state" and not 0 < regs <= 8:                     # R46
            continue
        if True:
            out.append(dict(kind="nest", carry="none", carrier=None, order="N", traversal=tr, exponent=w, B=B, sums=state, U=1, exp="", split="one", lanes=0, pair32=None, layouts=[],
                            paths=[], rows_tail="divides", zero_rows=[], copies=1, regs=[0], reg_detail=[dict(binding=False)], fits=True, regs_strict=[0],
                            fits_strict=True, cols=dict(remainder_groups="none", version_full=False, end=None)))
    return out, [g], [dict(refused=why)]


def pairs(g, solves):
    """R49: every inverse is itself a float16 tile output and nothing else reads it"""
    alone = lambda x: sum(x in every(g, d) for d in g.defs.values()) == 1
    names = lambda x: [v for v, d in g.defs.items() if d == x]
    return bool(solves) and all(x[0] == "inverse" and alone(x) and (n := names(x)) and n[0] in g.outs and g.t[n[0]].fmt == "tile" and g.t[n[0]].dtype == "float16"
                                and not any(("ref", n[0]) in every(g, d) for d in g.defs.values()) for x in solves)


def every(g, e):
    out = [e]
    for k in g.kids(e):
        out += every(g, k)
    return out


def info(p):
    g = Nest(p)
    return dict(kind="nest", shapes={v: g.shape(g.defs[v]) for v in g.defs}, demand=g.need,
                products=[dict(inner=q["inner"], cols=q["cols"], left=[str(x) for x in q["left"]], right=[str(x) for x in q["right"]], x={str(k): v for k, v in q["x"].items()},
                               y={str(k): v for k, v in q["y"].items()}, region=g.region(e), options=options(g, q)) for e, q in g.products.items()],
                exp=[""], sizes={}, carries=["none"], passes=1, crossing=[], le_facts=[], padding=None, at={}, sccs=[], step=1, group=None, lanes=[0], end=None,
                why={}, rules={}, optional=[], absent_copy=None)


# ---- screen
def canon(p, d):
    return tuple(map(str, ("nest", d["traversal"], d["exponent"], d["B"], d["sums"])))


def features(p, d, shape, threads=6):
    """the FEATS of screen.py: ops and memory moves counted on the rendered program (trip counts are numbers); no fitted term beyond them"""
    import sys
    from pathlib import Path
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tw_gen"))
    import gen_nest
    c = gen_nest.count(p, d)
    return np.array([c["ops"], c["chain"], c["turns"], 1.0, 0.0, 0.0, 0.0, 1.0])
