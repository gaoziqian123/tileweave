"""Renderer of the blocks with matrix operations (rules R40 .. R46: tw_derive/nest.py).  One loop over groups of 4 rows inside every 32-row strip; every line carries
its trip count and its number of vector instructions (count(), used by the screen)."""
import sys
from pathlib import Path

for _d in (Path(__file__).resolve().parents[1] / "tw_derive",):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import device_hexagon as D  # noqa: E402
import nest as N            # noqa: E402

W32, GROUP = N.W32, N.GROUP
EXP_OPS = 70                # vector instructions of one self_hvx_exp_f32 register (counted in hvx_vector_impl.h; a ranking input)
SYM = {"add": "{} + {}", "sub": "{} - {}", "mul": "{} * {}", "max": "H.max({}, {})", "min": "H.min({}, {})", "exp": 'H.exp({}, numeric="hvx_f32")',
       "inv": 'H.inverse({}, numeric="hvx_f32")'}


class Body:
    def __init__(s, p, v):
        s.g, s.p, s.v, s.k = N.Nest(p), p, v, 0
        s.top, s.lines, s.ind, s.trips, s.memo, s.ops, s.chain, s.turns = [], [], 1, 1, {}, 0, 0, 0
        s.strip = []                                                   # lines before the group loop of the current strip
        s.S = s.g.n // W32
        s.qf = v.get("sums", "ieee") == "state"

    # ---- text
    def new(s, x="v"):
        s.k += 1
        return f"{x}{s.k}"

    def put(s, text, ops=0):
        s.lines.append("    " * s.ind + text)
        s.ops += ops * s.trips

    def loop(s, head, trips):
        s.put(head)
        s.ind += 1
        s.trips *= trips
        s.turns += s.trips

    def end(s, trips):
        s.ind -= 1
        s.trips /= trips

    def var(s, text, ops=1, x="v"):
        a = s.new(x)
        s.put(f"{a} = {text}", ops)
        return a

    def hoist(s, where, key, text, ops, trips):
        """a value that does not change in the loop: before all strips (top) or before the group loop of a strip"""
        if key not in s.memo:
            a = s.new("h")
            if callable(text):
                text = text()
            where.append(f"    {a} = {text}")
            s.ops += ops * trips
            s.memo[key] = a
        return s.memo[key]

    def const(s, c, width=W32):
        return s.hoist(s.top, ("const", c, width), f'H.broadcast({c!r}, "float32", shape=({width},))', 0, 1)

    def index(s, name, i):
        import re
        return ", ".join(re.sub(r"\bi\b", f"({i})", x) for x in s.g.t[name].index)

    def local(s, name, r, c):
        """an explicit float32 array (rows of one register, seen as r x c)"""
        s.bytes = getattr(s, "bytes", 0) + r * c * 4
        s.top.append(f'    {name}l = H.local_vector_array(shape=({r * c // 32}, 32), dtype="float32")')
        s.top.append(f"    {name} = {name}l.reshape({r}, {c})")

    # ---- R46 partial sums
    def start(s, x, ops=0):
        return s.var(f"H.qf32_from({x})" if s.qf else x, ops, "a")

    def step(s, a, sign, y, x):
        """a += sign * y * x inside a sum: two operations, each with its rounding ('ieee'), or the two bare operations of the wide state ('state')"""
        s.put(f"{a} = H.qf32_{'add' if sign == '+' else 'sub'}({a}, H.qf32_mul({y}, {x}))" if s.qf else f"{a} = {a} {sign} {y} * {x}", 1 if s.qf else 2)

    def finish(s, a):
        if s.qf:
            s.put(f"{a} = H.qf32_round({a})", 0.5)

    # ---- values that depend on the row only (n x 1): one register holds the 32 rows of a strip, row i is a lane of it
    def column(s, e, I, back=0):
        """register of the rows of strip I (back = 1: of the rows before them; row -1 stands for row 0)"""
        g, k = s.g, e[0]
        key = ("col", e, I, back)
        if key in s.memo:
            return s.memo[key]
        if k == "const":
            return s.const(e[1])
        if k == "ref":
            return s.column(g.defs[e[1]], I, back)
        if back:
            a, prev = s.column(e, I), s.column(e, max(I - 1, 0))
            return s.hoist(s.strip, key, f"H.insert_lanes(H.shift_lanes({a}, 1), H.broadcast_lane({prev}, {31 if I else 0}), 0, 1)", 4, 1)
        if k == "load":
            t = g.t[e[1]]
            assert t.fmt == "vec"
            ix = ", ".join(t.index[:-1]) + ", " if len(t.index) > 1 else ""
            last = t.index[-1].replace(" ", "")
            off = "" if last == "i" else last.replace("+i", "").replace("i+", "") + " + "
            r = f"{t.param}[{ix}{off}{I * 32}:{off}{I * 32 + 32}]"
            return s.hoist(s.strip, key, f"H.load_vector({r})" if t.dtype == "float32" else f'H.cast(H.load_vector({r}), "float32")', 1, 1)
        if k == "wide":
            return s.column(e[1], I)
        a = [s.column(x, I) for x in g.kids(e)]
        return s.hoist(s.strip, key, SYM[k].format(*a), EXP_OPS if k == "exp" else 1, 1)

    def splat(s, reg, I, i):
        return s.once(("splat", reg, i), f"H.broadcast_lane({reg}, {i} - {I * 32})" if I else f"H.broadcast_lane({reg}, {i})", 1)

    # ---- values that do not depend on the row (1 x m)
    def across(s, e, J, width=W32):
        g, k = s.g, e[0]
        if k == "const":
            return s.const(e[1], width)
        if k == "ref":
            return s.across(g.defs[e[1]], J, width)
        if k == "wide":
            return s.across(e[1], J, width)
        key = ("across", e, J, width)
        if key in s.memo:
            return s.memo[key]
        if k == "T":
            x = g.full(e[1])
            if x[0] != "load":
                a = [s.across(("T", y), J, width) if g.shape(y) != (1, 1) else s.across(y, J, width) for y in g.kids(x)]
                return s.hoist(s.top, key, SYM[x[0]].format(*a), (EXP_OPS if x[0] == "exp" else 1) * width // 32, 1)
            t = g.t[x[1]]
            assert t.fmt == "vec", "the transpose of a matrix outside a product"
            last = t.index[-1].replace(" ", "")
            off = "" if last == "i" else last.replace("+i", "").replace("i+", "") + " + "
            ix = ", ".join(t.index[:-1]) + ", " if len(t.index) > 1 else ""
        elif k == "load":
            t, off, ix = g.t[e[1]], "", ""
        else:
            a = [s.across(x, J, width) for x in g.kids(e)]
            return s.hoist(s.top, key, SYM[k].format(*a), (EXP_OPS if k == "exp" else 1) * width // 32, 1)
        r = f"H.load_vector({t.param}[{ix}{off}{J * width}:{off}{J * width + width}])"
        return s.hoist(s.top, key, r if t.dtype == "float32" else f'H.cast({r}, "float32")', width // 32, 1)

    # ---- one row of a value: a register of `width` columns
    def once(s, key, text, ops):
        if key not in s.memo:
            s.memo[key] = s.var(text() if callable(text) else text, ops)
        return s.memo[key]

    def row(s, e, i, r, I, J, width=W32):
        """i: text of the row; r: its place in the group of 4 (None: any row); I: its strip; J: column chunk of `width`"""
        g, k = s.g, e[0]
        sh = g.shape(e)
        if k == "ref":
            if (e[1], i, J, width) in s.memo:
                return s.memo[(e[1], i, J, width)]
            return s.row(g.defs[e[1]], i, r, I, J, width)
        if sh[0] == 1:
            return s.across(e, J, width)
        if sh[1] == 1:
            x = s.splat(s.column(e, I), I, i)
            return x if width == W32 else s.once(("wide splat", x), f'H.broadcast(H.extract({x}, 0), "float32", shape=({width},))', 1)
        key = ("row", e, i, J, width)
        if key in s.memo:
            return s.memo[key]
        n = width // 32
        if J > I and width == W32 and k in ("mul", "tril") and g.lower(e) <= 0:
            return s.const(0.0)                                        # a tile above the diagonal of a lower triangular value
        if k == "load":
            t = g.t[e[1]]
            at = f"{J * width}:{J * width + width}"
            if t.fmt == "tile":
                assert width == W32 and r is not None and t.index == ("i",)
                pair = ("pair", e, i if r % 2 == 0 else None, J)
                base = s.rowname[r // 2 * 2]
                z = s.memo.get(("pair", e, base, J))
                if z is None:
                    z = s.new("w")
                    s.put(f'{z} = H.local_vector_array(shape=(2, 32), dtype="float32")')
                    s.put(f'H.copy(dst={z}[0:2, 0:32], src={t.param}[{base}:{base} + 2, {at}], cast="float32", numeric="unpack_pair_f16_f32")', 2)
                    s.memo[("pair", e, base, J)] = z
                return s.once(key, f"H.load_vector({z}[{r % 2}, 0:32])", 0)
            ld = f"H.load_vector({t.param}[{s.index(e[1], i)}, {at}])"
            return s.once(key, ld if t.dtype == "float32" else f'H.cast({ld}, "float32")', n)
        if k == "wide":
            return s.row(e[1], i, r, I, J, width)
        if k == "half":
            x = s.row(e[1], i, r, I, J, width)
            return s.once(key, f'H.cast(H.cast({x}, "float16", numeric="qf32_convert"), "float32")', 2)
        if k == "tril":
            x = s.row(e[1], i, r, I, J, width)
            if g.lower(e[1]) <= e[2] or ("exact zeros", x) in s.memo and s.memo[("exact zeros", x)] <= e[2]:
                return x                                               # the places above are 0 already
            assert width == W32
            if J < I and e[2] >= -1:
                return x
            lane, up = f"{i} - {I * 32}" if I else f"{i}", 1 + e[2]
            at = f"{lane} + {up}" if up else lane
            if J > I or up not in (0, 1):                              # the count of kept lanes of this register, cut to 0 .. 32
                if e[3] == 0.0 and J > I and up <= 1:
                    return s.const(0.0)
                at = f"H.max(0, H.min(32, {i} + {up - J * 32}))"
            return s.once(key, f"H.keep({x}, {at}, fill={e[3]!r})", 3)
        if k == "matmul":
            raise AssertionError("a product row is computed by its own loop")
        a = [s.row(x, i, r, I, J, width) for x in g.kids(e)]
        return s.once(key, SYM[k].format(*a), (EXP_OPS if k == "exp" else 1) * n)

    def product(s, fs, i, r, I, J, width=W32):
        """product of the plain factors at row i"""
        if not fs:
            return None
        x = s.row(fs[0], i, r, I, J, width)
        for f in fs[1:]:
            x = s.once(("mul", x, y := s.row(f, i, r, I, J, width)), f"{x} * {y}", width // 32)
        return x

    def exponent(s, x, i, r, I, J, width, prev=None):
        """sum of the terms at row i (minus the same at row prev)"""
        acc = None
        for t, c in x.items():
            if prev is not None and s.g.shape(t)[0] == 1:
                continue
            a = s.row(t, i, r, I, J, width)
            if prev is not None:
                b = s.row(t, prev, None, I, J, width)
                a = s.once(("dif", a, b), f"{a} - {b}", width // 32)
            if abs(c) != 1.0:
                a = s.once(("scale", a, abs(c)), f"{a} * {s.const(abs(c), width)}", width // 32)
            if acc is None:
                acc = a if c > 0 else s.once(("neg", a), f"{s.const(0.0, width)} - {a}", width // 32)
            else:
                acc = s.once(("sum", acc, a, c > 0), f"{acc} {'+' if c > 0 else '-'} {a}", width // 32)
        return acc

    def exp(s, x, width):
        return s.once(("exp", x), f'H.exp({x}, numeric="hvx_f32")', EXP_OPS * width // 32)


class Render(Body):
    """the whole block"""

    def run(s):
        g, v = s.g, s.v
        s.prods = list(g.products.items())
        s.inv = [e for d in g.defs.values() for e in N.every(g, d) if e[0] in ("inverse", "solve")]
        s.tr, s.ex, s.B = v["traversal"], v["exponent"], v["B"]
        s.x = {}
        for e in s.inv:                                                # R44: the result rows (stored: later rows read them)
            c = g.shape(e)[1]
            s.x[e] = s.new("x")
            if v.get("sums") == "pair":                                # R49: a register per row pair and 32 columns
                s.top.append(f'    {s.x[e]} = H.local_vector_array(shape=({g.n // 2 * (c // 32)}, 64), dtype="float16")')
                continue
            s.local(s.x[e], g.n, c)
        s.before()
        for I in range(s.S):
            keep = {k: v for k, v in s.memo.items() if k[0] in ("const", "across") or k[0] == "col"}
            s.memo, s.strip = keep, []
            mark = len(s.lines)
            s.loop(f"for nb in H.serial(8):", 8)
            s.group(I)
            s.end(8)
            s.lines[mark:mark] = s.strip
        return s.top + s.lines

    # ---- stored factors of the products
    def before(s):
        g = s.g
        s.w = {}
        for e, q in s.prods:
            region = g.region(e)
            q["region"], q["tri"] = region, region <= 0
            if region > 0 and region < 10**6:
                q["region"] = 10**6
            if s.tr == "dot":
                key = (tuple(q["right"]), tuple(sorted((str(k), c) for k, c in q["y"].items())), tuple(sorted((str(k), c) for k, c in q["x"].items())) if s.ex == "roll" else None, q["tri"])
                plain = s.ex != "roll" and len(q["right"]) == 1 and q["right"][0][0] == "load" and g.t[q["right"][0][1]].dtype == "float32"
                if plain:
                    s.w[e] = None                                      # read from the operand itself
                    continue
                if key not in s.w:
                    name = s.new("st")
                    temp = s.p.get("temp")
                    if temp and not any(x == temp[0] for x in s.w.values()):
                        name = temp[0]
                    else:
                        s.local(name, q["cols"], q["inner"])
                    s.w[key] = name
                    if not q["tri"]:                                   # R41: every row is read by row 0: a loop of its own before
                        s.store_all(e, q, name)
                s.w[e] = s.w[key]
            elif s.tr == "outer" and q["inner"] > 1 and q["byrow"]:     # the factor by columns
                key = ("t", tuple(q["right"]))
                if key not in s.w:
                    a, b = s.new("st"), s.new("st")
                    s.local(a, q["cols"], q["inner"])
                    s.local(b, q["inner"], q["cols"])
                    s.store_all(e, q, a)
                    s.put(f"H.convert_layout({a}[0:{q['cols']}, 0:{q['inner']}].transpose(1, 0), {b}[0:{q['inner']}, 0:{q['cols']}])",
                          5 * q["cols"] * q["inner"] // 32)
                    s.w[key] = b
                s.w[e] = s.w[key]
            else:
                s.w[e] = None

    def store_all(s, e, q, name):
        """rows j of the right factor, b_j exp(y_j + x_0) (roll) or b_j, all j"""
        g, n, m = s.g, q["cols"], q["inner"]
        assert n == g.n, "the right factor has the rows of the block"
        for I in range(n // 32):
            s.strip = []
            mark = len(s.lines)
            s.loop("for nb in H.serial(8):", 8)
            s.names(I)
            for r in range(4):
                i = s.rowname[r]
                for h in range(m // 64) if m % 64 == 0 else ():
                    x = s.product(q["right"], i, r, I, h, 64)
                    if s.ex == "roll":
                        z = s.exponent(q["y"], i, r, I, h, 64)
                        z0 = s.exponent(q["x"], "0", None, 0, h, 64)
                        z = z if z0 is None else z0 if z is None else s.once(("sum", z, z0, True), f"{z} + {z0}", 2)
                        if z is not None:
                            f = s.exp(z, 64)
                            x = f if x is None else s.once(("mul", x, f), f"{x} * {f}", 2)
                    s.put(f"H.store_vector({name}[{i}, {h * 64}:{h * 64 + 64}], {x or s.const(1.0, 64)})", 2)
                assert m % 64 == 0, "inner length: a multiple of 64"
            s.end(8)
            s.lines[mark:mark] = s.strip
            s.memo = {k: v for k, v in s.memo.items() if k[0] in ("const", "across", "col")}

    def names(s, I):
        s.rowname = {}
        base = f"nb * 4 + {I * 32}" if I else "nb * 4"
        s.first = s.var(base, 0, "i")
        for r in range(4):
            s.rowname[r] = s.first if r == 0 else s.var(f"{s.first} + {r}", 0, "i")
        s.memo = {k: v for k, v in s.memo.items() if k[0] in ("const", "across", "col")}

    # ---- one group of 4 rows
    def group(s, I):
        g = s.g
        s.names(I)
        s.done = {}
        if s.prods:
            getattr(s, s.tr)(I)
        for e in s.inv:
            (s.forward_pairs if s.v.get("sums") == "pair" else s.forward)(e, I)
        for o in g.outs:
            t = g.t[o]
            if s.v.get("sums") == "pair" and g.defs[o] in s.inv:       # R49: stored by forward_pairs
                continue
            for J in range(g.m // 32):
                xs = [s.value(g.defs[o], r, I, J) for r in range(4)]
                if t.fmt == "tile":
                    for r in (0, 2):
                        s.put(f'H.zip_store({t.param}[{s.rowname[r]}:{s.rowname[r]} + 2, {J * 32}:{J * 32 + 32}], {xs[r]}, {xs[r + 1]}, numeric="qf32_convert")', 3)
                elif t.dtype == "float32":
                    for r in range(4):
                        s.put(f"H.store_vector({t.param}[{s.index(o, s.rowname[r])}, {J * 32}:{J * 32 + 32}], {xs[r]})", 1)
                else:
                    for r in range(4):
                        s.pend = getattr(s, "pend", {})
                        s.pend[(o, r, J)] = xs[r]
            if t.fmt == "row" and t.dtype == "float16":
                assert g.m % 64 == 0, "float16 rows of 64 columns"
                for r in range(4):
                    for J in range(0, g.m // 32, 2):
                        z = s.new("w")
                        s.put(f'{z}l = H.local_vector_array(shape=(2, 32), dtype="float32")')
                        s.put(f"{z} = {z}l.reshape(1, 64)")
                        for h in (0, 1):
                            s.put(f"H.store_vector({z}l[{h}, 0:32], {s.pend[(o, r, J + h)]})", 0)
                        s.put(f'H.store_vector({t.param}[{s.index(o, s.rowname[r])}, {J * 32}:{J * 32 + 64}], H.cast(H.load_vector({z}[0, :64]), "float16", numeric="qf32_convert"))', 3)

    def value(s, e, r, I, J):
        """row r of the group: finished product and inverse rows come from s.done, everything else is element-wise"""
        for x, rows in s.done.items():                                 # rows that a loop of their own made
            s.memo[("row", x, s.rowname[r], J, W32)] = rows[r][J]
        return s.row(e, s.rowname[r], r, I, J)

    # ---- R42 outer
    def outer(s, I):
        g = s.g
        P = {e: [[None] * (q["cols"] // 32) for _ in range(4)] for e, q in s.prods}
        for e, q in s.prods:
            if q["inner"] == 1:
                s.outer1(e, q, I, P[e])
        many = [(e, q) for e, q in s.prods if q["inner"] > 1]
        if many:
            m = many[0][1]["inner"]
            assert all(q["inner"] == m for _, q in many) and m % 32 == 0
            for r0 in range(0, 4, s.B):
                rows = range(r0, r0 + s.B)
                acc = {}
                for (e, q), r in ((x, r) for x in many for r in rows):
                    for J in range(q["cols"] // 32):
                        if q["tri"] and J > I:
                            continue
                        acc[(e, r, J)] = s.start('H.broadcast(0.0, "float32", shape=(32,))')
                for cc in range(m // 32):
                    u = {(e, r): s.product(q["left"], s.rowname[r], r, I, cc) or s.const(1.0) for e, q in many for r in rows}
                    save = dict(s.memo)
                    s.loop("for nc in H.serial(32):", 32)
                    for e, q in many:
                        for J in range(q["cols"] // 32):
                            if q["tri"] and J > I:
                                continue
                            src = f"{s.w[e]}[{cc * 32} + nc, {J * 32}:{J * 32 + 32}]" if s.w[e] else None
                            w = s.once(("w", s.w[e], cc, J), f"H.load_vector({src})", 1) if src else s.byrow_factor(q, cc, J)
                            for r in rows:
                                x = s.once(("lane", u[(e, r)]), f"H.broadcast_lane({u[(e, r)]}, nc)", 1)
                                a = acc[(e, r, J)]
                                s.step(a, "+", x, w)
                                s.chain += s.trips / s.B
                    s.end(32)
                    s.memo = save
                for (e, r, J), a in acc.items():
                    s.finish(a)
                    P[e][r][J] = a
        for e, q in s.prods:
            s.done[e] = P[e]

    def byrow_factor(s, q, cc, J):
        x = None
        for f in q["right"]:
            f = s.g.full(f)
            assert f[0] == "load" and s.g.t[f[1]].fmt == "row" and s.g.t[f[1]].dtype == "float32", "a right factor by columns is a float32 row operand"
            t = s.g.t[f[1]]
            y = s.once(("rf", f, cc, J), f"H.load_vector({t.param}[{s.index(f[1], f'{cc * 32} + nc')}, {J * 32}:{J * 32 + 32}])", 1)
            x = y if x is None else s.once(("mul", x, y), f"{x} * {y}", 1)
        return x

    def outer1(s, e, q, I, out):
        """inner length 1: row i = u_i w[:]"""
        g = s.g
        n = q["cols"] // 32
        tr = lambda x: ("T", x)
        right = [(f if g.shape(f)[0] == 1 else tr(f)) for f in q["right"]]
        right = [f for f in right]
        ylin = {(k if g.shape(k)[0] == 1 else tr(k)): c for k, c in q["y"].items()}
        for J in range(n):
            if q["tri"] and J > I:
                for r in range(4):
                    out[r][J] = s.const(0.0)
                continue
            w = None
            for f in right:
                y = s.across(f, J)
                w = y if w is None else s.hoist(s.top, ("mul", w, y, "top"), f"{w} * {y}", 1, 1)
            if s.ex == "roll":
                st = s.state(e, q, J, w, ylin)
            for r in range(4):
                i = s.rowname[r]
                lane = f"{i} - {I * 32}" if I else i
                if s.ex == "roll" and q["x"]:
                    ratio = s.splat(s.ratio(q["x"], I), I, i)
                    nx = s.var(f"{st} * {ratio}", 1)
                    s.chain += s.trips
                    s.put(f"{st} = {nx}" if not (q["tri"] and J == I) else f"{st} = H.keep({nx}, {lane}, fill={st})", 2 if q["tri"] and J == I else 0)
                    cur = st
                elif s.ex == "roll" or s.ex == "plain":
                    cur = st if s.ex == "roll" else w or s.const(1.0)
                else:
                    a = None
                    for t, c in q["x"].items():
                        y = s.splat(s.column(t, I), I, i) if g.shape(t)[0] != 1 else s.across(t, J)
                        a = s.term(a, y, c)
                    for t, c in ylin.items():
                        a = s.term(a, s.across(t, J), c)
                    if q["tri"] and J == I:                            # R40: places above the diagonal are not read; keep them finite
                        a = s.once(("cut", a, i), f"H.keep({a}, {lane} + 1, fill=0.0)", 3)
                    cur = s.exp(a, 32)
                    if w is not None:
                        cur = s.once(("mul", cur, w), f"{cur} * {w}", 1)
                for f in q["left"]:
                    if g.shape(f) == (1, 1) and g.full(f) == ("const", 1.0):
                        continue
                    y = s.splat(s.column(f, I), I, i)
                    cur = s.var(f"{cur} * {y}", 1)
                if s.ex == "roll" and cur == st:
                    cur = s.var(f"{st} * {s.const(1.0)}", 0) if False else s.copy(st)
                out[r][J] = cur

    def copy(s, x):
        a = s.new("v")
        s.put(f"{a} = {x}")
        return a

    def term(s, a, y, c):
        if abs(c) != 1.0:
            y = s.once(("scale", y, abs(c)), f"{y} * {s.const(abs(c))}", 1)
        if a is None:
            return y if c > 0 else s.once(("neg", y), f"{s.const(0.0)} - {y}", 1)
        return s.once(("sum", a, y, c > 0), f"{a} {'+' if c > 0 else '-'} {y}", 1)

    def ratio(s, x, I):
        """register over the rows of strip I: exp(x_i - x_(i-1)) (row 0: 1)"""
        a = None
        key = ("col", "ratio", tuple(sorted((str(k), c) for k, c in x.items())), I)
        if key in s.memo:
            return s.memo[key]
        for t, c in x.items():
            if s.g.shape(t)[0] == 1:
                continue
            y = f"{s.column(t, I)} - {s.column(t, I, 1)}"
            y = s.hoist(s.strip, ("col", "dif", t, I), y, 1, 1)
            if abs(c) != 1.0:
                y = s.hoist(s.strip, ("col", "scl", t, c, I), f"{y} * {s.const(abs(c))}", 1, 1)
            a = (y if c > 0 else s.hoist(s.strip, ("col", "neg", y), f"{s.const(0.0)} - {y}", 1, 1)) if a is None else s.hoist(
                s.strip, ("col", "sum", a, y, c > 0), f"{a} {'+' if c > 0 else '-'} {y}", 1, 1)
        return s.hoist(s.strip, key, f'H.exp({a}, numeric="hvx_f32")', EXP_OPS, 1)

    def state(s, e, q, J, w, ylin):
        """the stored factor of the outer form: one register per 32 columns, over all rows of the block; its start: the entry of the column's own first row"""
        key = ("const", "state", tuple(map(str, q["right"])), tuple(sorted((str(k), c) for k, c in q["y"].items())), tuple(sorted((str(k), c) for k, c in q["x"].items())), q["tri"], J)
        if key in s.memo:
            return s.memo[key]
        lin = {}
        own = {(k if s.g.shape(k)[0] == 1 else ("T", k)): c for k, c in q["x"].items()} if q["tri"] else {}
        for d in (ylin, own):
            for t, c in d.items():
                lin[t] = lin.get(t, 0.0) + c
                if lin[t] == 0.0:
                    del lin[t]
        a = None
        for t, c in lin.items():
            y = s.across(t, J)
            if abs(c) != 1.0:
                y = s.hoist(s.top, ("across", "scl", y, c), f"{y} * {s.const(abs(c))}", 1, 1)
            a = (y if c > 0 else s.hoist(s.top, ("across", "neg", y), f"{s.const(0.0)} - {y}", 1, 1)) if a is None else s.hoist(
                s.top, ("across", "sum", a, y, c > 0), f"{a} {'+' if c > 0 else '-'} {y}", 1, 1)
        if not q["tri"] and q["x"]:                                    # every column enters at row 0
            for t, c in q["x"].items():
                y = s.across(t, J) if s.g.shape(t)[0] == 1 else s.hoist(s.top, ("across", "row0", t), f"H.broadcast_lane({s.top_column(t)}, 0)", 1, 1)
                if abs(c) != 1.0:
                    y = s.hoist(s.top, ("across", "scl", y, c), f"{y} * {s.const(abs(c))}", 1, 1)
                a = (y if c > 0 else s.hoist(s.top, ("across", "neg", y), f"{s.const(0.0)} - {y}", 1, 1)) if a is None else s.hoist(
                    s.top, ("across", "sum", a, y, c > 0), f"{a} {'+' if c > 0 else '-'} {y}", 1, 1)
        f = s.const(1.0) if a is None else s.hoist(s.top, ("across", "exp", a), f'H.exp({a}, numeric="hvx_f32")', EXP_OPS, 1)
        x = f if w is None else w if a is None else s.hoist(s.top, ("across", "mul", f, w), f"{f} * {w}", 1, 1)
        st = s.new("s")
        s.top.append(f"    {st} = {x}")
        s.memo[key] = st
        return st

    def top_column(s, t):
        return s.across(("T", t), 0)

    # ---- R42 dot
    def dot(s, I):
        g = s.g
        m = s.prods[0][1]["inner"]
        assert all(q["inner"] == m for _, q in s.prods)
        H2 = range(m // 64)
        P = {e: [[s.const(0.0)] * (q["cols"] // 32) for _ in range(4)] for e, q in s.prods}
        tri = all(q["tri"] for _, q in s.prods)
        assert tri or not any(q["tri"] for _, q in s.prods), "products with and without a triangle in one block"
        u, rho = {}, {}
        for r in range(4):
            i = s.rowname[r]
            for h in H2:
                for e, q in s.prods:
                    u[(e, r, h)] = s.product(q["left"], i, r, I, h, 64)
                    if s.ex == "roll" and q["x"]:
                        prev = s.rowname[r - 1] if r else s.once(("prev",), f"H.max({s.first} - 1, 0)", 0)
                        rho[(e, r, h)] = s.exp(s.exponent(q["x"], i, r, I, h, 64, prev), 64)
        S = range(I + 1) if tri else range(s.prods[0][1]["cols"] // 32)
        for J in S:
            for e, q in s.prods:
                for r in range(4):
                    if P[e][r][J] == s.const(0.0):
                        P[e][r][J] = s.var('H.broadcast(0.0, "float32", shape=(32,))', 0, "y")
        for J in S:
            full = J < I or not tri
            trips = 8 if full else 3.5
            for r0 in range(0, 4, s.B):
                s.loop(f"for nc in H.serial({J * 8}, {J * 8 + 8}):" if full else f"for nc in H.serial({J * 8}, nb + {I * 8}):" if I else "for nc in H.serial(nb):", trips)
                s.pairs(I, J, [("nc * 4 + %d" % jj if jj else "nc * 4") for jj in range(4)], range(r0, r0 + s.B), u, rho, P, H2, f"nc * 4 - {J * 32}" if J else "nc * 4")
                s.end(trips)
        if tri:
            s.corner(I, u, rho, P, H2)
        for e, q in s.prods:
            s.done[e] = P[e]
            if tri:
                for r in range(4):
                    s.memo[("exact zeros", P[e][r][I])] = min(q["region"], 0)

    def right(s, e, q, j, r, h):
        """stored or read row j of the right factor"""
        name = s.w[e]
        if name:
            return s.once(("wr", name, j, h), f"H.load_vector({name}[{j}, {h * 64}:{h * 64 + 64}])", 2)
        t = s.g.t[q["right"][0][1]]
        return s.once(("wr", t.param, j, h), f"H.load_vector({t.param}[{s.index(q['right'][0][1], j)}, {h * 64}:{h * 64 + 64}])", 2)

    def pairs(s, I, J, js, rows, u, rho, P, H2, lane):
        """4 rows j of the right factors with some rows of the group"""
        save = dict(s.memo)
        acc = {}
        stored = {}
        for jj, j in enumerate(js):
            for h in H2:
                for e, q in s.prods:
                    w = stored.get((s.w[e], j, h)) if s.w[e] and s.ex == "roll" else None
                    w = w or [s.right(e, q, j, None, h)]
                    for n, r in enumerate(rows):
                        if s.ex == "roll" and q["x"]:
                            if len(w) <= n + 1:
                                w.append(s.var(f"{w[-1]} * {rho[(e, r, h)]}", 2))
                                s.chain += s.trips
                            x = w[n + 1]
                        elif s.ex == "direct":
                            x = s.direct(q, w[0], j, r, I, h)
                        else:
                            x = w[0]
                        y = u[(e, r, h)]
                        x = x if y is None else s.var(f"{x} * {y}", 2)
                        a = acc.get((e, r, jj))
                        acc[(e, r, jj)] = x if a is None else s.var(f"{a} + {x}", 2)
                    if s.w[e] and s.ex == "roll" and (s.w[e], j, h) not in stored:
                        stored[(s.w[e], j, h)] = w
                        if q["x"]:
                            s.put(f"H.store_vector({s.w[e]}[{j}, {h * 64}:{h * 64 + 64}], {w[-1]})", 2)
        s.reduce(acc, rows, P, J, lane)
        s.memo = save

    def direct(s, q, w, j, r, I, h):
        x = s.exponent(q["x"], s.rowname[r], r, I, h, 64)
        y = s.exponent(q["y"], j, None, 0, h, 64)
        z = x if y is None else y if x is None else s.once(("sum", x, y, True), f"{x} + {y}", 2)
        return s.once(("mul", w, f := s.exp(z, 64)), f"{w} * {f}", 2)

    def reduce(s, acc, rows, P, J, lane):
        z = None
        for e, q in s.prods:
            for r in rows:
                four = [acc.get((e, r, jj)) for jj in range(4)]
                if four == [None] * 4:
                    continue
                four = [x or s.const(0.0, 64) for x in four]
                t = s.new("t")
                s.put(f"{t} = H.reduce_sum_f32x4({', '.join(four)})", 20)
                s.put(f"{P[e][r][J]} = H.insert_lanes({P[e][r][J]}, {t}, {lane}, 4)", 3)

    def corner(s, I, u, rho, P, H2):
        """the triangle j <= i inside the group: a row of the right factor enters at i = j with b_j exp(x_j + y_j)"""
        acc, cur = {}, {}
        for r in range(4):
            i = s.rowname[r]
            for h in H2:
                for e, q in s.prods:
                    key = s.w[e]
                    for jj in range(r + 1):
                        if jj > r + q["region"]:
                            if not (s.ex == "roll" and jj == r):
                                continue
                        ck = (key or e, jj, h)
                        if s.ex == "roll":
                            if (ck, r) not in cur:
                                if jj == r:
                                    b = s.product(q["right"], s.rowname[jj], jj, I, h, 64)
                                    lin = dict(q["y"])
                                    for t, c in q["x"].items():
                                        lin[t] = lin.get(t, 0.0) + c
                                        if lin[t] == 0.0:
                                            del lin[t]
                                    if lin:
                                        f = s.exp(s.exponent(lin, i, r, I, h, 64), 64)
                                        b = f if b is None else s.var(f"{b} * {f}", 2)
                                    cur[(ck, r)] = b or s.const(1.0, 64)
                                else:
                                    cur[(ck, r)] = s.var(f"{cur[(ck, r - 1)]} * {rho[(e, r, h)]}", 2) if q["x"] else cur[(ck, r - 1)]
                            x = cur[(ck, r)]
                            if jj > r + q["region"]:
                                continue
                        else:
                            x = s.product(q["right"], s.rowname[jj], jj, I, h, 64)
                            if s.ex == "direct":
                                a, b = s.exponent(q["x"], i, r, I, h, 64), s.exponent(q["y"], s.rowname[jj], jj, I, h, 64)
                                f = s.exp(s.once(("sum", a, b, True), f"{a} + {b}", 2) if a and b else a or b, 64)
                                x = f if x is None else s.once(("mul", x, f), f"{x} * {f}", 2)
                            x = x or s.const(1.0, 64)
                        y = u[(e, r, h)]
                        x = x if y is None else s.var(f"{x} * {y}", 2)
                        a = acc.get((e, r, jj))
                        acc[(e, r, jj)] = x if a is None else s.var(f"{a} + {x}", 2)
        lane = f"{s.first} - {I * 32}" if I else s.first
        s.reduce(acc, range(4), P, I, lane)
        done = set()
        for e, q in s.prods:
            if s.w[e] and s.w[e] not in done:                          # the rows of the group as they stand at its last row
                done.add(s.w[e])
                for jj in range(4):
                    for h in H2:
                        x = cur[((s.w[e], jj, h), 3)] if s.ex == "roll" else s.product(q["right"], s.rowname[jj], jj, I, h, 64) or s.const(1.0, 64)
                        s.put(f"H.store_vector({s.w[e]}[{s.rowname[jj]}, {h * 64}:{h * 64 + 64}], {x})", 2)

    # ---- R44
    def forward(s, e, I):
        g, X = s.g, s.x[e]
        inv = e[0] == "inverse"
        cols = g.shape(e)[1] // 32
        low = g.full(e[1])
        if low[0] == "tril" and low[2] >= -1:                          # R40: only L[i, s], s < i, is read: the mask itself is not needed
            low = low[1]
        L = [[s.value(low, r, I, S) for S in range(I + 1)] for r in range(4)]
        K = range(I + 1) if inv else range(cols)
        acc, zero = {}, s.const(0.0)
        for r in range(4):
            i = s.rowname[r]
            lane = f"{i} - {I * 32}" if I else i
            for k in K:
                if inv:
                    x = f"H.keep(H.keep({zero}, {lane}, fill=1.0), {lane} + 1, fill=0.0)" if k == I else 'H.broadcast(0.0, "float32", shape=(32,))'
                else:
                    x = s.value(e[2], r, I, k)
                acc[(r, k)] = s.start(x, 4 if inv else 0)
        for r0 in range(0, 4, s.B):
            rows = range(r0, r0 + s.B)
            for S in range(I + 1):
                trips = 32 if S < I else 14 + r0
                save = dict(s.memo)
                hi = f"{S * 32 + 32}" if S < I else s.rowname[r0]
                s.loop(f"for nc in H.serial({S * 32}, {hi}):", trips)
                xs = {k: s.var(f"H.load_vector({X}[nc, {k * 32}:{k * 32 + 32}])", 1) for k in K if not inv or k <= S}
                for r in rows:
                    y = s.var(f"H.broadcast_lane({L[r][S]}, {'nc - %d' % (S * 32) if S else 'nc'})", 1)
                    for k, x in xs.items():
                        s.step(acc[(r, k)], "-", y, x)
                    s.chain += s.trips / s.B
                s.end(trips)
                s.memo = save
            for r in rows:                                             # the s inside the group, in order
                for t in range(r0, r):
                    y = s.var(f"H.broadcast_lane({L[r][I]}, {s.rowname[t]}{f' - {I * 32}' if I else ''})", 1)
                    for k in K:
                        s.step(acc[(r, k)], "-", y, acc[(t, k)])
                for k in K:
                    s.finish(acc[(r, k)])
                    s.put(f"H.store_vector({X}[{s.rowname[r]}, {k * 32}:{k * 32 + 32}], {acc[(r, k)]})", 1)
        s.done[e] = [[acc[(r, k)] if (r, k) in acc else zero for k in range(cols)] for r in range(4)]

    # ---- R49
    def joined(s, lo, hi):
        """two registers of 32 float32 / wide-state lanes as one of 64"""
        a = s.new("w")
        s.put(f'{a}l = H.local_vector_array(shape=(2, 32), dtype="float32")')
        s.put(f"{a} = {a}l.reshape(1, 64)")
        for h, x in enumerate((lo, hi)):
            s.put(f"H.store_vector({a}l[{h}, 0:32], {x})")
        return f"H.load_vector({a}[0, :64])"

    def halves(s, x):
        a = s.new("w")
        s.put(f'{a}l = H.local_vector_array(shape=(2, 32), dtype="float32")')
        s.put(f"{a} = {a}l.reshape(1, 64)")
        s.put(f"H.store_vector({a}[0, :64], {x})")
        return [f"H.load_vector({a}l[{h}, 0:32])" for h in (0, 1)]

    def half_rows(s, low, I, S):
        """rows 0 .. 3 of the group of L, columns of tile S, in float16: [(register, first lane)]"""
        g = s.g
        if low[0] == "load" and g.t[low[1]].fmt == "tile":
            t, a, b = g.t[low[1]], s.new("t"), s.new("t")
            for x in (a, b):
                s.put(f'{x} = H.local_vector_array(shape=(2, 64), dtype="float16")')
            for h in (0, 1):
                s.put(f"H.tile_load({a}[{h}:{h + 1}, :], {t.param}[{s.place(I, 2 * h)}:{s.place(I, 2 * h)} + 2, {S * 32}:{S * 32 + 32}])", 1)
            s.put(f"H.unzip_rows({b}[0, :], {b}[1, :], {a}[0:2, :])", 2)
            x = [s.var(f"H.load_vector({b}[{h}, :64])", 0) for h in (0, 1)]
            return [(x[r % 2], r // 2 * 32) for r in range(4)]
        v = [s.value(low, r, I, S) for r in range(4)]
        x = [s.var(f'H.cast({s.joined(v[h], v[h + 1])}, "float16", numeric="qf32_convert")', 3) for h in (0, 2)]
        return [(x[r // 2], r % 2 * 32) for r in range(4)]

    @staticmethod
    def place(I, r):
        return " + ".join(["nb * 4"] + [str(x) for x in (I * 32 + r,) if x])

    def forward_pairs(s, e, I):
        g, X = s.g, s.x[e]
        cols = g.shape(e)[1] // 32
        low = g.full(e[1])
        if low[0] == "tril" and low[2] >= -1:                          # as in forward()
            low = low[1]
        low = g.full(low)
        L = [s.half_rows(low, I, S) for S in range(I + 1)]
        one = s.hoist(s.top, ("const", "one16"), 'H.broadcast(1.0, "float16", shape=(64,))', 0, 1)
        zero = s.var(f"H.qf32_from({s.const(0.0)})", 0.5)
        out = next(g.t[o].param for o in g.outs if g.defs[o] == e)
        mul = lambda pair, x: f'H.qf32_widen_mul({pair}, {x}, accumulate_dtype="float32")'
        half0 = s.hoist(s.top, ("const", "zero16"), 'H.broadcast(0.0, "float16", shape=(64,))', 0, 1)
        wide0 = s.hoist(s.top, ("const", "wide0"), mul(half0, half0), 1, 1)            # not the word 0: a state next to the smallest exponent does not survive memory in the v79 build without the qfloat pass
        acc = {(r, k): s.var(wide0, 0, "a") for r in range(4) for k in range(I + 1)}
        pair_no = lambda q: " + ".join(["nb * 2"] + [str(x) for x in (I * 16 + q,) if x])          # the row pair of rows 2q, 2q + 1 of the group
        def minus(r, k, S, nc, x):
            reg, at = L[S][r]
            s.put(f"{acc[(r, k)]} = H.qf32_sub({acc[(r, k)]}, {mul(s.once(('pair', r, S, nc), f'H.broadcast_pair({reg}, {at // 2} + {nc})' if at else f'H.broadcast_pair({reg}, {nc})', 2), x)})", 4)
        for q0 in range(0, 2, s.B // 2):
            qs = range(q0, q0 + s.B // 2)
            for S in range(I + 1):
                trips = 16 if S < I else 7 + q0
                save = dict(s.memo)
                s.loop(f"for nc in H.serial({S * 16}, {S * 16 + 16 if S < I else pair_no(q0)}):", trips)
                for k in range(S + 1):
                    x = s.var(f"H.load_vector({X}[nc{f' * {cols} + {k}' if cols > 1 else ''}, :64])", 1)
                    for r in (2 * q + h for q in qs for h in (0, 1)):
                        minus(r, k, S, f"nc - {S * 16}" if S else "nc", x)
                s.chain += s.trips
                s.end(trips)
                s.memo = save
            for q in qs:
                me = f"nb * 2 + {q}" if q else "nb * 2"                # of the pairs of this tile
                (a, at), (b, bt) = L[I][2 * q], L[I][2 * q + 1]
                rows = []
                for k in range(I + 1):
                    if q > q0:                                         # the pair before this one in the group
                        for r in (2 * q, 2 * q + 1):
                            minus(r, k, I, f"nb * 2 + {q - 1}", last[k])
                    first = s.var("H.qf32_add({}, {})".format(*s.halves(acc[(2 * q, k)])), 1)
                    even = s.var(f'H.qf32_half_zip({s.joined(first, zero)}, accumulate_dtype="float16")', 1)
                    if k == I:
                        even = s.var(f"H.insert_lanes({even}, {one}, nb * 8{f' + {4 * q}' if q else ''}, 1)", 3)
                    y = s.once(("in pair", q), f'H.broadcast({b}[nb * 4 + {bt + 2 * q}], "float16", shape=(64,))', 2)
                    p = s.halves(mul(y, even))[0]
                    second = s.var("H.qf32_sub(H.qf32_add({}, {}), {})".format(*s.halves(acc[(2 * q + 1, k)]), p), 4)
                    z = s.var(f'H.qf32_half_zip({s.joined(first, second)}, accumulate_dtype="float16")', 1)
                    if k == I:                                         # the diagonal: lanes (c, row of the pair) = (2q, 0), (2q + 1, 1)
                        z = s.var(f"H.insert_lanes(H.insert_lanes({z}, {one}, nb * 8{f' + {4 * q}' if q else ''}, 1), {one}, nb * 8 + {4 * q + 3}, 1)", 6)
                    rows.append(z)
                    at_x = pair_no(q) if cols == 1 else f"({pair_no(q)}) * {cols} + {k}"
                    s.put(f"H.store_vector({X}[{at_x}, :64], {z})", 1)
                    s.put(f"H.tile_store({out}[{s.place(I, 2 * q)}:{s.place(I, 2 * q)} + 2, {k * 32}:{k * 32 + 32}], {X}[{at_x}:{at_x} + 1, :])", 1)
                last = rows
        for k in range(I + 1, cols):                                   # above the diagonal
            for q in (0, 1):
                s.put(f"H.fill({out}[{s.place(I, 2 * q)}:{s.place(I, 2 * q)} + 2, {k * 32}:{k * 32 + 32}], 0)", 1)


def render(p, v):
    b = Render(p, v)
    lines = b.run()
    sig = p["signature"]
    fn = sig[4:sig.index("(")]
    args = sig[sig.index("(") + 1:sig.rindex(")")]
    text = ["@H.inline", f"def {fn}_w1({args}):", "    if tid == 0:", *("    " + l for l in lines), "", "",
            "@H.worker", sig, "    H.stack_budget(65536)", *(f'    {x} = H.scalar_cast({x}, "int32")' for x in p["runtime"]), f"    {fn}_w1({args})"]
    import re
    clash = sorted({t.param for t in b.g.t.values() if re.search(rf"^\s*(for {t.param} in|{t.param} = )", "\n".join(text), re.M)})
    assert not clash, f"buffer parameters {clash} are also names of the rendered code; rename them"
    return "\n".join(text) + "\n"


_COUNT = {}


def count(p, d):
    key = (repr(sorted((k, str(v)) for k, v in p.items())), d["traversal"], d["exponent"], d["B"], d.get("sums", "ieee"))
    if key not in _COUNT:
        b = Render(p, d)
        b.run()
        _COUNT[key] = dict(ops=b.ops, chain=b.chain, turns=b.turns)
    return _COUNT[key]


def stack(p, d):
    """bytes of the explicit local arrays"""
    import re
    t = render(p, d)
    return sum(int(a) * int(b) * 4 for a, b in re.findall(r"local_vector_array\(shape=\((\d+), (\d+)\), dtype=\"float32\"", t))
