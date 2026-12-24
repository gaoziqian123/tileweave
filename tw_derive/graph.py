"""Dependence graph of the equations over the iteration space (i rows, j columns), and what follows from it.

nodes  every named value (an equation, a reduction, the argument of a reduction) and every tensor that is read
edges  (u, v, kind):  map   - v at (i, j) [or i] reads u at the same (i, j) [or i]
                      bcast - v at (i, j) reads the per-row value u at i (every j of the row)
                      reduce- v at i reads u at every j of row i (max_j / sum_j)
                      state - v of this call is u of the next call (carried across calls; never inside one call)
"""
import ast
import math
import struct

import device_hexagon as D
import facts as F
import widen as WD
import layout as LY

is16 = lambda x: math.isinf(x) or struct.unpack("<e", struct.pack("<e", x))[0] == x


def tri_cond(c):
    """R31 (2026-12-21 derive-allops3): the condition i + k > j of a lower-triangle mask (k a non-negative integer), else None"""
    if not (len(c.ops) == 1 and isinstance(c.comparators[0], ast.Name) and c.comparators[0].id == "j"):
        return None
    a = c.left
    if isinstance(a, ast.Name) and a.id == "i":
        return 0
    if isinstance(a, ast.BinOp) and isinstance(a.op, ast.Add) and isinstance(a.left, ast.Name) and a.left.id == "i" and isinstance(a.right, ast.Constant) \
            and isinstance(a.right.value, int) and a.right.value >= 0:
        return a.right.value
    return None


class Graph:
    OPS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}

    def __init__(s, p, absent=False):
        """absent: the copy of the block for a call without its optional tensors (R18): each is its constant, the equations folded"""
        s.p = p
        s.gone = {n: t.absent for n, t in p["tensors"].items() if absent and getattr(t, "absent", None) is not None}
        s.t = {n: t for n, t in p["tensors"].items() if n not in s.gone}
        s.optional = [n for n, t in p["tensors"].items() if getattr(t, "absent", None) is not None]
        s.defs, s.order = {}, []
        s.nred = 0
        for line in p["eqs"].strip().splitlines():
            a = ast.parse(line.strip()).body[0]
            s.add(a.targets[0].id, s.expr(a.value))
        s.state = dict(p["state"])                                   # old -> new
        s.outs = [n for n in s.t if n in s.defs]
        WD.rewrite(s.defs, s.typ, {n for n in s.outs if s.t[n].dtype == "float32"}, s.kids)      # R47
        s.written = {s.t[n].param for n in s.outs}
        s.edges = s.build_edges()

    # ---------------------------------------------------------------- parsing
    def add(s, name, e):
        s.defs[name] = e
        s.order.append(name)

    def expr(s, n):
        return s.fold(s.expr0(n))

    @staticmethod
    def fold(e):
        """R18 (general algebra): c op c evaluated; identity laws of facts.IDENTITY (x + 0, 0 + x, x - 0, x * 1, 1 * x); where over two
        constants decided.  Each rewrite is exact for every float operand, +-inf included."""
        if not isinstance(e, tuple) or e[0] in ("const", "load", "ref"):
            return e
        c = [x[1] if isinstance(x, tuple) and x[0] == "const" else None for x in e[1:]]
        k = e[0]
        if k in ("add", "sub", "mul", "max") and None not in c:
            return ("const", {"add": c[0] + c[1], "sub": c[0] - c[1], "mul": c[0] * c[1], "max": max(c)}[k])
        if k == "inv" and c[0] not in (None, 0.0):
            return ("const", 1.0 / c[0])
        if k in F.IDENTITY:
            ident, side = F.IDENTITY[k]
            if c[1] == ident:
                return e[1]
            if side == "both" and c[0] == ident:
                return e[2]
        if k == "where" and None not in c[:2]:
            return e[3] if c[0] > c[1] else e[4]
        return e

    def expr0(s, n):
        if isinstance(n, ast.BinOp):
            if isinstance(n.op, ast.Div):                              # no division primitive: a product with the reciprocal
                return ("mul", s.expr(n.left), s.fold(("inv", s.expr(n.right))))
            return (s.OPS[type(n.op)], s.expr(n.left), s.expr(n.right))
        if isinstance(n, ast.UnaryOp):
            return ("const", -s.expr(n.operand)[1])
        if isinstance(n, ast.Constant):
            return ("const", float(n.value))
        if isinstance(n, ast.Name):
            if n.id == "inf":
                return ("const", math.inf)
            if n.id in s.gone:
                return ("const", float(s.gone[n.id]))
            if n.id in s.p["consts"]:
                return ("const", s.p["consts"][n.id])
            return ("ref", n.id) if n.id in s.defs else ("load", n.id)
        f = n.func.id
        if f == "rsqrt":                                               # 2026-12-22 qwen35-ops-a: the device form of rsqrt (device RSQRT_FORM, float32)
            return s.expr0(ast.parse(D.RSQRT_FORM.format(ast.unparse(n.args[0])), mode="eval").body)
        if f in ("max_j", "sum_j"):
            arg = s.expr(n.args[0])
            if arg[0] != "ref":
                an = f"{f[:3]}{s.nred}_arg"
                s.add(an, arg)
                arg = ("ref", an)
            rn = f"{f[:3]}{s.nred}"
            s.nred += 1
            s.add(rn, (f, arg))
            return ("ref", rn)
        if f == "where":
            c = n.args[0]
            k = tri_cond(c)
            if k is not None:                                          # R31 (2026-12-21 derive-allops3): lower-triangle mask, depends on the column
                return ("tri", k, s.expr(n.args[1]), s.expr(n.args[2]))
            return ("where", s.expr(c.left), s.expr(c.comparators[0]), s.expr(n.args[1]), s.expr(n.args[2]))
        return (f, *(s.expr(a) for a in n.args))

    @staticmethod
    def kids(e):
        return [k for k in e[1:] if isinstance(k, tuple)]

    def leaves_kinds(s, e):
        out = {e[0]}
        for k in s.kids(e):
            out |= s.leaves_kinds(k)
        return out

    def leaves(s, e, kind):
        out = {e[1]} if e[0] == kind else set()
        for k in s.kids(e):
            out |= s.leaves(k, kind)
        return out

    # ---------------------------------------------------------------- domains and edges
    def domain(s, name):
        """'ij' or 'i': a tensor from the axes of its layout map; a value from what it reads (a reduction removes j)"""
        if name in s.t and name not in s.defs:
            return D.FORMAT_AXES[s.t[name].fmt]
        e = s.defs[name]
        if e[0] in ("max_j", "sum_j"):
            return "i"
        if "tri" in s.leaves_kinds(e):                                  # R31: a triangle mask reads the column index
            return "ij"
        refs = s.leaves(e, "ref") | s.leaves(e, "load")
        return "ij" if any(s.domain(r) == "ij" for r in refs) else "i"

    def build_edges(s):
        E = []
        for v in s.order:
            e = s.defs[v]
            for u in s.leaves(e, "ref") | s.leaves(e, "load"):
                if e[0] in ("max_j", "sum_j"):
                    kind = "reduce"
                elif s.domain(v) == "ij" and s.domain(u) == "i":
                    kind = "bcast"
                else:
                    kind = "map"
                E.append((u, v, kind))
        for old, new in s.state.items():
            E.append((new, old, "state"))
        return E

    def preds(s, v, kinds=("map", "bcast", "reduce")):
        return [u for u, w, k in s.edges if w == v and k in kinds]

    def sccs(s):
        """Tarjan on the whole graph, state edges included; returns the components with more than one node"""
        nodes = sorted({x for u, v, _ in s.edges for x in (u, v)})
        succ = {n: [v for u, v, _ in s.edges if u == n] for n in nodes}
        idx, low, stack, on, out, c = {}, {}, [], set(), [], [0]

        def visit(n):
            idx[n] = low[n] = c[0]
            c[0] += 1
            stack.append(n)
            on.add(n)
            for m in succ[n]:
                if m not in idx:
                    visit(m)
                    low[n] = min(low[n], low[m])
                elif m in on:
                    low[n] = min(low[n], idx[m])
            if low[n] == idx[n]:
                comp = []
                while True:
                    m = stack.pop()
                    on.discard(m)
                    comp.append(m)
                    if m == n:
                        break
                out.append(sorted(comp))
        for n in nodes:
            if n not in idx:
                visit(n)
        return [x for x in out if len(x) > 1]

    # ---------------------------------------------------------------- R1: passes = longest path, reduce edges weigh 1
    def avail(s, v, memo=None):
        """first loop over j in which v is ready at every column"""
        memo = {} if memo is None else memo
        if v in memo:
            return memo[v]
        if v not in s.defs:
            r = 0
        else:
            r = 0
            for u, w, k in s.edges:
                if w == v and k != "state":
                    r = max(r, s.avail(u, memo) + (1 if k == "reduce" else 0))
        memo[v] = r
        return r

    def passes(s):
        """loop of every value over (i, j) and of the argument of every reduction (the loop the reduction runs in)"""
        at = {v: s.avail(v) for v in s.defs if s.domain(v) == "ij"}
        n = 1 + max(at.values(), default=0)
        return at, n

    def readers(s, v):
        """loops that read v: an (i, j) reader reads it in its loop, a reduction in the loop of its argument"""
        at, _ = s.passes()
        out = set()
        for u, w, k in s.edges:
            if u == v and k in ("map", "bcast", "reduce") and w in at:
                out.add(at[w])
            if u == v and k == "reduce":
                out.add(at[v])
        return out

    def crossing(s):
        """R2: (i, j) values read in a later loop than the one that computes them"""
        at, _ = s.passes()
        return [v for v in at if any(k > at[v] for k in s.readers(v))]

    def recompute_ok(s, v, k):
        """R2 recompute: v can be computed again in loop k: every leaf is a tensor the block does not write (or a state read before the
        block writes it), a constant, or a per-row value ready before loop k"""
        e = s.defs[v]
        for u in s.preds(v):
            if u in s.defs:
                if s.domain(u) == "ij":
                    if not s.recompute_ok(u, k):
                        return False
                elif s.avail(u) > k:
                    return False
            else:
                if s.t[u].param in s.written and u not in s.state:
                    return False
        return True

    # ---------------------------------------------------------------- R12: widths
    def typ(s, n):
        """None = a constant (takes the width of its operation)"""
        if isinstance(n, str):
            if n in s.defs:
                return s.typ(s.defs[n])
            return "float16" if s.t[n].dtype == "float16" or s.holds16(n) else "float32"
        k = n[0]
        if k == "const":
            return None
        if k in ("ref", "load"):
            return s.typ(n[1])
        if k == "sum_j":
            assert s.typ(n[1]) in D.SUM_IN_TYPES, f"sum_j of {s.typ(n[1])} values: no row-sum primitive for that width on the device"
            return D.SUM_ACC
        if k in ("inv", "div"):
            return D.INV_TYPE
        if k in ("exp", "log"):                                        # 2026-12-21: natural exp / log exist in one width (device layer); a float16 operand is widened
            assert (D.EXP_TYPES if k == "exp" else D.LOG_TYPES) == ("float32",)
            return "float32"
        if k == "half":                                                # 2026-12-21: rounding to float16 written in the equations (device narrow primitive)
            return "float16"
        if k == "mulw":                                                # R47: product of two float16 values, exact in float32
            return "float32"
        if k == "wide":                                                # 2026-12-21 derive-allops3: exact widening to float32 written in the equations (R30)
            return "float32"
        ts = [s.typ(x) for x in s.kids(n)]
        if k == "exp2":
            assert ts[0] in D.EXP2_TYPES
        return "float32" if "float32" in ts else "float16"

    def holds16(s, name):
        """a state holds float16 values only: its first value is one, and its update is a selection (max/where) whose other operands are
        float16 -- a selection returns one of its operands, so the set of float16 values is closed under it (induction over the calls)"""
        new = s.state.get(name)
        t = s.t[name]
        if new is None or t.init is None or not is16(t.init):
            return False

        def sel(e):
            if e == ("load", name):
                return True
            if e[0] == "ref":
                return sel(s.defs[e[1]]) if s.defs[e[1]][0] in F.SELECTIONS else s.typ(e) == "float16"
            if e[0] in F.SELECTIONS:
                return all(sel(x) for x in s.kids(e))
            if e[0] == "const":
                return is16(e[1])
            return s.typ(e) == "float16"
        return s.defs[new][0] in F.SELECTIONS and sel(s.defs[new])

    # ---------------------------------------------------------------- R8: order facts (difference bounds a <= b) and intervals
    def le_facts(s):
        """a <= b at every (i, j): max(.., a, ..) >= a; max_j(a) >= a; a value equal to one of these"""
        # premise of the caller (2026-12-21): p["order"] = ((a, b), ..): input a <= input b at every (i, j) the block reads -- stated by the
        # caller like the disjoint-buffer premise of R24 and checked by the host test with inputs that satisfy it; absent -> no fact
        facts = {(("load", a), ("load", b)) for a, b in s.p.get("order", ())}
        for v, e in s.defs.items():
            if e[0] == "max":
                facts |= {(x, ("ref", v)) for x in s.kids(e)}
            if e[0] == "max_j":
                facts.add((e[1], ("ref", v)))
        changed = True
        while changed:                                                 # transitive closure
            changed = False
            for a, b in list(facts):
                for c, d in list(facts):
                    if b == c and (a, d) not in facts:
                        facts.add((a, d))
                        changed = True
        return facts

    def nonpositive(s, e):
        if e[0] == "sub" and (e[1], e[2]) in s.le_facts() or e[0] == "sub" and e[1] == e[2]:
            return True
        lo, hi = s.interval(e)
        return hi <= 0

    def interval(s, e):
        k = e[0]
        if k == "const":
            return (e[1], e[1])
        if k == "ref":
            return s.interval(s.defs[e[1]])
        if k == "load":
            return (-math.inf, math.inf)
        if k == "max_j":
            return s.interval(e[1])
        r = [s.interval(x) for x in s.kids(e)]
        if k == "add":
            return (r[0][0] + r[1][0], r[0][1] + r[1][1])
        if k == "sub":
            return (r[0][0] - r[1][1], r[0][1] - r[1][0])
        if k == "max":
            return (max(x[0] for x in r), max(x[1] for x in r))
        if k == "exp2":
            return (2 ** r[0][0] if r[0][0] > -1e9 else 0.0, 2 ** min(r[0][1], 1e3))
        if k == "where":
            return (min(r[2][0], r[3][0]), max(r[2][1], r[3][1]))
        if k == "min":
            return (min(x[0] for x in r), min(x[1] for x in r))
        if k == "tri":
            return (min(r[0][0], r[1][0]), max(r[0][1], r[1][1]))
        return (-math.inf, math.inf)

    def exps(s):
        out = []
        for v in s.order:
            stack = [s.defs[v]]
            while stack:
                e = stack.pop()
                if e[0] == "exp2":
                    out.append(e)
                stack += [x for x in s.kids(e) if x[0] != "ref"]
        return out

    # ---------------------------------------------------------------- R9/R10: padding of invalid columns from monoid identities
    def evaluate(s, e, env):
        """value of e when the (i, j) values in env are constants and the per-row values are any finite number (None if unknown)"""
        k = e[0]
        if k == "const":
            return e[1]
        if k == "ref":
            v = e[1]
            if v in env:
                return env[v]
            if s.domain(v) != "ij":
                return "row"
            return s.evaluate(s.defs[v], env)
        if k == "load":
            return "row" if s.domain(e[1]) == "i" else None
        a = [s.evaluate(x, env) for x in s.kids(e)]
        if k == "where":
            return a[2] if a[2] == a[3] else None
        if k == "tri":
            return a[0] if a[0] == a[1] else None
        if None in a:
            return None
        if "row" in a:                                                 # one finite unknown operand
            c = [x for x in a if x != "row"]
            if k in ("sub", "add") and c and math.isinf(c[0]):
                return c[0] if k == "add" or a[0] != "row" else -c[0]
            if k == "max" and c and c[0] == -math.inf:
                return "row"
            return None
        if k == "add":
            return a[0] + a[1]
        if k == "sub":
            return a[0] - a[1]
        if k in ("mul", "mulw"):
            return a[0] * a[1]
        if k == "max":
            return max(a)
        if k == "min":
            return min(a)
        if k == "exp2":
            return 0.0 if a[0] == -math.inf else 2 ** a[0]
        return None

    def padding(s):
        """R9: the earliest (i, j) value whose replacement by one constant gives every demand at an invalid column its value: the identity
        of every reduction (monoid), the padding of every output.  Returns (value, constant, demands) or the list of values that need one."""
        at, _ = s.passes()
        demands = {}
        for v, e in s.defs.items():
            if e[0] in F.MONOIDS:
                demands[e[1][1]] = F.MONOIDS[e[0]]["identity"]
        for o in s.outs:
            if s.domain(o) == "ij" and s.t[o].pad_j is not None:
                demands[o] = float(s.t[o].pad_j)
        if not demands:
            return dict(value=None, demands={}, note="no reduction and no padded output: nothing to replace")
        ij = [v for v in s.order if v in at]
        consts = sorted({c for c in demands.values()} | {-math.inf, 0.0}, key=str)
        for v in ij:
            for c in consts:
                ok = all(s.evaluate(("ref", d), {v: c}) == want for d, want in demands.items())
                if ok:
                    return dict(value=v, constant=c, demands=demands)
        return dict(value=None, demands=demands)
