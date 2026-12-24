"""The block records of an outer program (what every block reads, writes, moves, multiplies, calls and holds on chip), derived from its example file:
the slices of @transfer, the products of @matrix, the equations of @block and the lengths of the loops.  Read by check.py, to_solver.py and outer/generate.py.
No operator name appears here; what has no rule is refused.

    records(example, arch) -> {"blocks": [..]}         usage: records.py <examples/case.py> [v79 | v81]   prints them as JSON

Tool-side data, literals in steps/schedules/<case>.py: BLOCK_ABI (names in the kernel functions), VARIANTS and STREAM_DEPTH (derived.py), FUSE (common.py) and
  WORK = {vector block: (turns that the workers share, {operation: amount per turn})}, on the calling thread {operation: amount}     the cost model, operations: calib/blocks.json

Rules
  lengths   a loop variable of steps(n, "B") is its actual length, the buffers have room for B; a value carries both lengths of its axes
  buffers   tiles: both lengths rounded up to 32;  rows: whole vectors;  one value per row: 64;  a diagonal: one tile per 32 rows
  tiles     the left factor of a product has its tiles row by row, the right factor column by column; a value that only products read the same way; for a block row by row.
            A factor read from a tensor whose lengths are the other way round is a transposed one
  matrix    a sum of products, one of them D @ X with D a diagonal: scale the old value X;  z = x @ y * c
  main      a block that works on one row of numbers only (diagonals, one value per row, merging the parts) runs on the calling thread, whole tiles of a diagonal
  parts     a value that is one number per row where it is made (max_j / sum_j) and has an index of its own (rows of an unknown length) where max_i / sum_i of it is read:
            the block is run in parts, every worker takes a contiguous share of the columns; the reader gets the number of parts
  lengths of a block without a remainder path are rounded up to its grain when all its operands are on chip"""
import ast
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import derived as D

HERE, BYTES = Path(__file__).resolve().parent, C.TYPES
text = ast.unparse


class RecordError(SystemExit):
    pass


def number(s): return re.fullmatch(r"\d+", s) is not None


class Records:
    def __init__(self, example, arch="v81"):
        self.path = Path(example).resolve()
        self.F = C._serial_front()
        self.sk, self.tree = C.parse(self.path), ast.parse(self.path.read_text())
        self.defs, self.P, self.arch = self.F.definitions(self.tree), D.problems_of(self.path), arch
        data = lambda n, d: D.literal(self.path, n, d)
        self.abi, self.work, self.depth, self.fused = data("BLOCK_ABI", {}), data("WORK", {}), data("STREAM_DEPTH", {}), data("FUSE", {})
        kernel, = [n for n in self.tree.body if isinstance(n, ast.FunctionDef) and any(text(d) == "kernel" for d in n.decorator_list)]
        self.calls, self.start = {}, {}
        for s in ast.walk(kernel):
            if isinstance(s, ast.Assign) and self.F.start_values(s):
                for t, v in zip(s.targets[0].elts if isinstance(s.targets[0], ast.Tuple) else s.targets, s.value.elts if isinstance(s.value, ast.Tuple) else [s.value]):
                    self.start[t.id] = float(ast.literal_eval(v))
            elif isinstance(s, ast.Assign) and isinstance(s.value, ast.Call):
                self.calls[s.value.func.id] = s.value
        self.full = {v: b for v, _, b in self.sk.tiles}                # loop variable -> room
        self.vals, self.count, self.use = {}, {}, {}
        self.uses()

    def no(self, b, why): raise RecordError(f"{self.path.name}: {b}: {why}")

    # ---- lengths ----
    def room(self, e):
        class T(ast.NodeTransformer):
            visit_Name = lambda s, n: ast.Name(self.full.get(n.id, n.id))
        return text(T().visit(ast.parse(e, mode="eval").body))

    def up(self, e, m):
        """a length rounded up to m, if it is not a multiple of it anyway"""
        if number(e):
            return str(C.align_up(int(e), m))
        fixed = e in self.sk.derived and number(self.sk.derived[e]) and int(self.sk.derived[e]) % m == 0
        return e if fixed or self.multiple.get(e, 1) % m == 0 else f"align_up({e}, {m})"

    def minus(self, b, hi, lo):
        """hi - lo as one name or number"""
        names = sorted({n.id for x in (hi, lo) for n in ast.walk(ast.parse(x)) if isinstance(n, ast.Name)})
        rng, pts = random.Random(1), []
        for _ in range(5):
            v = {n: rng.randrange(3, 999) for n in names}
            pts.append((v, eval(hi, {}, v) - eval(lo, {}, v)))
        for c in names:
            if all(v[c] == d for v, d in pts):
                return c
        if len({d for _, d in pts}) == 1:
            return str(pts[0][1])
        self.no(b, f"the length of {lo}:{hi} is not a name or a number")

    # ---- who uses a value and how ----
    def body(self, b):
        """[(definition, {parameter: argument node}, [results])] of a block of the serial program: one, or two when FUSE made one of two"""
        out = []
        for n in self.fused.get(b, [b]):
            c = self.calls[n]
            out.append((n, self.defs[n], [a for a in c.args if not (isinstance(a, ast.Name) and a.id in self.sk.loopvars())]))
        return out

    def uses(self):
        self.multiple = {}                                             # size of the shape -> the grain the blocks ask of it (derived.py grain checks the shapes)
        for n, p in self.P.items():
            for ax, (valid, full, m) in p["axes"].items():
                if valid in self.sk.shape and full in (None, valid):
                    self.multiple[valid] = max(self.multiple.get(valid, 1), m)
        for b in self.sk.blocks:
            for n, (eng, fn, form), args in self.body(b):
                if eng == "matrix":
                    for t in self.terms(b, fn)[1]:
                        if "diag" in t:
                            self.use.setdefault(t["diag"][1], set()).add("right")
                        for w, r in zip(t.get("product", ()), ("left", "right")):
                            self.use.setdefault(w, set()).add(r)
                else:
                    for a in args:
                        a = a.value if isinstance(a, ast.Subscript) else a
                        self.use.setdefault(a.id, set()).add("rows" if eng != "transfer" else "copy")

    def layout(self, w):
        u = self.use.get(w, set()) - {"copy"}
        if {"left", "right"} <= u:
            self.no(w, "is a left and a right factor")
        if "rows" in u and "right" in u:
            u = u - {"rows"}                                            # the products decide, a block takes tiles in any order
        return "tile_cols" if "right" in u else "tile_rows"

    # ---- matrix ----
    def terms(self, b, fn):
        """(result, [{"product": (a, b), "scale": text} | {"diag": (d, x)}])"""
        if len(fn.body) != 1 or not isinstance(fn.body[0], ast.Assign) or not isinstance(fn.body[0].targets[0], ast.Name):
            self.no(b, "a matrix block of this generator is one assignment to a value")
        st, out = fn.body[0], []

        def one(e, scale=None):
            if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Add):
                one(e.left, scale)
                one(e.right, scale)
            elif isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Mult, ast.Div)) and not scale:
                c = e.right if isinstance(e.op, ast.Mult) else ast.BinOp(ast.Constant(1), ast.Div(), e.right)
                if {n.id for n in ast.walk(c) if isinstance(n, ast.Name)} - {"log2e", "sqrt", *self.sk.derived, *self.sk.shape}:
                    self.no(b, f"`{text(e)}`: the scale of a product is a constant")
                one(e.left, text(c).replace("log2e", repr(1.4426950408889634)))
            elif isinstance(e, ast.BinOp) and isinstance(e.op, ast.MatMult) and isinstance(e.left, ast.Name) and isinstance(e.right, ast.Name):
                d = self.kind_of(e.left.id) == "diag"
                if d and scale:
                    self.no(b, f"`{text(e)}`: a scaled diagonal")
                out.append({"diag": [e.left.id, e.right.id]} if d else {"product": [e.left.id, e.right.id], **({"scale": scale} if scale else {})})
            else:
                self.no(b, f"`{text(e)}`: a matrix block is a sum of products of two values")
        one(st.value)
        if sum("diag" in t for t in out) > 1 or sum("product" in t for t in out) > 1:
            self.no(b, "more than one product, or more than one diagonal")
        return st.targets[0].id, out

    def kind_of(self, w):
        """format of a value, from the block that makes it"""
        for b in self.sk.blocks:
            if w in self.sk.blocks[b].writes:
                n, (eng, fn, form), _ = self.body(b)[-1]
                if eng == "vector" or eng == "main":
                    q, _, _ = self.equations(b)
                    outs = self.results(self.P[q])
                    return self.P[q]["tensors"][outs[self.sk.blocks[b].writes.index(w)]].fmt if len(outs) == len(self.sk.blocks[b].writes) else "row"
                return "tile"
        self.no(w, "nobody makes this value")

    def matrix(self, b):
        fn = self.defs[b][1]
        z, ts = self.terms(b, fn)
        r, work, rows, cols = {}, [], None, None
        for t in ts:
            r.update(t)
            if "product" in t:
                x, y = (self.vals[w] for w in t["product"])
                (m, k), (k2, n) = x["dims"], y["dims"][::-1] if y["layout"] == "tile_rows_t" else y["dims"]
                if self.up(k[1], 32) != self.up(k2[1], 32):
                    self.no(b, f"{t['product']}: {k[1]} and {k2[1]} do not match")
                rows, cols, inner = m, n, k
        d = next((t["diag"] for t in ts if "diag" in t), None)
        if d and rows is None:
            rows, cols = self.vals[d[1]]["dims"]
        tiles = lambda e: str(C.ceildiv(int(self.size(e)), 32)) if self.size(e) else f"({e} // 32)" if self.up(e, 32) == e else f"ceildiv({e}, 32)"
        if "product" in r:
            work.append(dict(op="tile_mul", amount=f"{tiles(rows[0])} * {tiles(inner[0])} * {tiles(cols[0])}"))
        if d and "product" in r:
            work.append(dict(op="diag_tile", amount=f"0 if first else {tiles(rows[0])} * {tiles(cols[0])}" if d[1] == z else f"{tiles(rows[0])} * {tiles(cols[0])}"))
        work.append(dict(op="tile_out" if "product" in r else "diag_tile_only", amount=f"{tiles(rows[0])} * {tiles(cols[0])}"))
        self.vals[z] = dict(dims=[rows, cols], layout=self.layout(z), type="float16")
        return dict(r, engine="matrix", work=work, **self.hold({z: self.tile(z)}))

    def size(self, e): return e if number(e) else self.sk.derived[e] if e in self.sk.derived and number(self.sk.derived[e]) else None

    # ---- buffers ----
    def tile(self, w):
        v = self.vals[w]
        return dict(shape=[self.up(a[1], 32) for a in v["dims"]], type="float16", layout=v["layout"])

    def hold(self, buffers, temps={}):
        byte = lambda y: " * ".join(f"({s})" for s in y["shape"]) + f" * {BYTES[y['type']]}"
        return dict(memory={n: byte(y) for n, y in buffers.items()}, temps={n: byte(y) for n, y in temps.items()}, buffers={**buffers, **temps})

    # ---- transfers ----
    def slices(self, b, e, tensor):
        """a slice of a tensor -> (region, [(length, room)] of the axes that stay)"""
        dims = self.sk.types[tensor][1]
        ix = (e.slice.elts if isinstance(e.slice, ast.Tuple) else [e.slice]) if isinstance(e, ast.Subscript) else []
        region, out = [], []
        for d, x in zip(dims, [*ix, *[ast.Slice()] * (len(dims) - len(ix))]):
            if isinstance(x, ast.Slice) and x.lower is x.upper is x.step is None:
                region.append(":")
                out.append((d, d))
            elif isinstance(x, ast.Slice) and x.step is None:
                lo, n = text(x.lower) if x.lower else "0", self.minus(b, text(x.upper), text(x.lower) if x.lower else "0")
                region.append([lo, n])
                out.append((n, self.room(n)))
            elif isinstance(x, ast.Name) and x.id in self.full:
                region.append(x.id)
                out.append((x.id, self.full[x.id]))
            elif isinstance(x, ast.Name) and x.id == self.sk.heads[0]:
                region.append(x.id)
            else:
                self.no(b, f"`{text(x)}` in a slice")
        return region, out

    def split(self, b, fn):
        """(tensor, slice, value, load?) of the one statement of a transfer block"""
        st = fn.body[0] if len(fn.body) == 1 else None
        if not isinstance(st, ast.Assign) or len(st.targets) != 1:
            self.no(b, "a transfer block of this generator is one copy")
        t, v = st.targets[0], st.value
        base = lambda e: getattr(e.value if isinstance(e, ast.Subscript) else e, "id", None)
        if base(v) in self.sk.types and isinstance(t, ast.Name):
            return base(v), v, t.id, True
        if base(t) in self.sk.types and isinstance(v, ast.Name):
            return base(t), t, v.id, False
        self.no(b, f"`{text(st)}` is no copy between a tensor and a value")

    def transfer(self, b):
        t, e, w, load = self.split(b, self.defs[b][1])
        blk = self.sk.blocks[b]
        if t not in (blk.params if load else blk.writes) or w not in (blk.writes if load else blk.params):      # the outer code copies what the call names
            self.no(b, f"the copy is between {t} and {w}, the call is {b}({', '.join(blk.params)}) -> {', '.join(blk.writes)}")
        region, dims = self.slices(b, e, t)
        size = BYTES[self.sk.types[t][0]]
        r = dict(engine="transfer", region=region, work=[dict(op="dma_kib", amount=" * ".join(a for a, _ in dims) + f" * {size} / 1024")])
        if not load:
            self.same_axes(b, e, dims, self.vals[w]["dims"], w)
            return dict(r, **self.hold({}))
        kind, limits = self.sk.types[t][0], []
        if w not in self.use:
            self.no(b, f"nobody reads {w}")
        u = self.use[w]
        if u & {"left", "right"}:                                      # a tensor that holds tiles: which lengths does the product want?
            lay, other = self.layout(w), self.factor_beside(w)
            if lay == "tile_cols" and other and self.up(self.vals[other]["dims"][1][1], 32) != self.up(dims[0][1], 32):
                lay = "tile_rows_t"
            self.vals[w] = dict(dims=dims, layout=lay, type=kind)
            limits = [dict(expr=f"{full} % 32 == 0", reason="the tensor holds whole 32 x 32 tiles") for a, full in dims if a in self.full]
            buf = dict(shape=[a[1] for a in dims], type=kind, layout=lay)
        else:
            self.vals[w] = dict(dims=dims, layout="rows", type=kind)
            buf = dict(shape=[*(a[1] for a in dims[:-1]), self.up(dims[-1][1], 64)], type=kind, layout="rows")
        return dict(r, limits=limits, **self.hold({w: buf}))

    def same(self, a, b): return (self.size(a) or a) == (self.size(b) or b)

    def same_axes(self, b, e, dims, have, w):
        """the slice that a value is written to has the lengths of the value, axis by axis; an axis of a diagonal or of parts is not compared"""
        if len(dims) == len(have) and not all(self.same(x[0], y[0]) for x, y in zip(dims, have)):
            self.no(b, f"`{text(e)}` is {' x '.join(x for x, _ in dims)}, {w} is {' x '.join(x for x, _ in have)}")

    def factor_beside(self, w):
        """the left factor of the product that has w on the right"""
        for b in self.sk.blocks:
            if self.defs.get(b, ("",))[0] == "matrix":
                for t in self.terms(b, self.defs[b][1])[1]:
                    if "product" in t and t["product"][1] == w:
                        return t["product"][0]

    # ---- vector blocks ----
    @staticmethod
    def results(p):
        """the results of a problem in the order of the call: outputs, then the new states"""
        outs = [n for n in D.outputs(p) if n not in p["state"].values()]
        return outs + list(p["state"].values())

    def equations(self, b):
        """(name of the @block behind a vector block, its arguments, range?)"""
        n, (eng, fn, form), args = next(x for x in self.body(b) if x[1][0] in ("vector", "main"))
        if form == "equations":
            return n, args, None
        got = self.F.column_range(fn)[0]
        inner = {a.arg: a for a in fn.args.args}
        if got:
            (out, (q, arg)), = got.items()
            return q, [ast.Name(arg)], out
        st = fn.body[0] if len(fn.body) == 1 else None
        c = st.value if isinstance(st, ast.Assign) else None
        if not (isinstance(c, ast.Call) and c.func.id in self.P and all(isinstance(a, ast.Name) and a.id in inner for a in c.args)):
            self.no(b, "a vector block of this generator is one @block, called on its arguments")
        return c.func.id, c.args, None

    def vector(self, b):
        q, args, span = self.equations(b)
        p, x, abi = self.P[q], self.sk.blocks[b], self.abi.get(q, {})
        T, outs = p["tensors"], self.results(p)
        fn_args = [a.arg for a in self.defs[q][1].args.args]
        back = {(v[0] if isinstance(v, (list, tuple)) else v): k for k, v in abi.get("sizes", {}).items()}
        plain = lambda e: text(_Rename(back).visit(ast.parse(e, mode="eval").body))
        steps = [d for n, d, _ in self.body(b) if d[0] == "transfer"]
        copy = self.split(b, steps[0][1]) if steps else None
        given, near, axis = {}, True, {}
        for name, a in zip(fn_args, args):
            w = a.value.id if isinstance(a, ast.Subscript) else a.id
            if copy and copy[3] and w == copy[2]:                      # the block fetches its rows itself
                region, dims = self.slices(b, copy[1], copy[0])
                given[name], near = (copy[0], region), False
            elif w not in self.vals and w in self.start:               # a state: its lengths come from the other operands
                given[name] = w
                continue
            else:
                v = self.vals[w]
                dims = v["dims"]
                if isinstance(a, ast.Subscript):                       # x[:, piece]: the columns of this turn in a buffer of the whole loop
                    ix = a.slice.elts if isinstance(a.slice, ast.Tuple) else [a.slice]
                    k = [i.id for i in ix if isinstance(i, ast.Name)]
                    if k != [ix[-1].id if isinstance(ix[-1], ast.Name) else None] or len(ix) != len(dims):
                        self.no(b, f"`{text(a)}`: only the last axis of a value can be cut")
                    given[name], dims = f"window({w}, {k[0]})", [*dims[:-1], (k[0], self.full[k[0]])]
                else:
                    given[name] = w
            t = T[name]
            run = dims[::-1] if t.view == "T" else dims
            ix = [plain(i) for i in t.index]
            if len(ix) == 2 and (m := re.fullmatch(r"i % (\w+)", ix[0])) and ix[1] == f"i // {m[1]}":
                axis.setdefault("i", (f"{run[1][0]} * {m[1]}", f"{run[1][1]} * {m[1]}"))
            elif ix == ["i"]:
                axis.setdefault("i", run[0])
            if t.fmt in ("row", "tile"):
                axis.setdefault("j", run[-1])
            for ax, d in (*([("i", run[0])] if ix == ["i"] else []), *([("j", run[-1])] if t.fmt in ("row", "tile") else [])):
                if not self.same(axis[ax][0], d[0]):
                    self.no(b, f"{q}: {name} has {d[0]} {'rows' if ax == 'i' else 'columns'}, the operands before it {axis[ax][0]}")
        value = {}
        for ax, (valid, full, m) in p["axes"].items():
            known = {*self.full, *self.sk.shape, *self.sk.derived}
            words = lambda e: {n.id for n in ast.walk(ast.parse(e)) if isinstance(n, ast.Name)}
            e = plain(valid)
            if not words(e) <= known:
                if ax not in axis:
                    self.no(b, f"the length {valid} of {q} is not known")
                value[valid], e = axis[ax][0], axis[ax][0]
                if full not in (None, valid):
                    value[full] = axis[ax][1]
            elif words(e):
                if e in self.full and ax in axis and not self.same(axis[ax][0], e):
                    self.no(b, f"{q} is written for {e} {'rows' if ax == 'i' else 'columns'}, its operands have {axis[ax][0]}")
                value.setdefault(valid, e)
            r = self.room(e)
            if full not in (None, valid) and full in self.full.values() and full != r:
                self.no(b, f"{q}: {valid} is stored with room for {full}, the loop has {r}")
            axis[ax] = (e, r)
        main = span is None and (b in self.merges() or not any(t.fmt in ("row", "tile") and "i" in "".join(t.index) for t in T.values()))
        i, j = axis["i"], axis["j"]
        buffers, results, temps, limits, far = {}, {}, {}, [], None
        for o, w in zip(outs, x.writes if not span else [None] * len(outs)):
            t = T[o]
            if copy and not copy[3]:                                   # the block writes its rows where the transfer would put them
                region, dims = self.slices(b, copy[1], copy[0])
                if t.fmt in ("row", "tile") and [plain(k) for k in t.index] == ["i"]:
                    self.same_axes(b, copy[1], dims, [i, j], copy[2])
                far = copy[0]
                results[o] = f"{far}[{', '.join(':' if e == ':' else f'start({e}):start({e}) + {e}' if isinstance(e, str) else f'{e[0]}:{e[0]} + {e[1]}' for e in region)}]"
                near = False
                continue
            if w is None:
                continue
            results[o] = w
            dims, lay, shape = [i, j], "rows", None
            if t.fmt == "tile":
                lay = self.layout(w)
                shape = [self.up(i[1], 32), self.up(j[1], 32)]
            elif t.fmt == "diag":
                dims, lay, shape = [i], "diag", [f"{self.up(i[1], 32)} // 32", "32", "32"]
            elif t.fmt == "vec":
                dims, shape = [i], [self.up(i[1], 64)]
            else:
                ix = [plain(k) for k in t.index]
                if ix == ["i"]:
                    shape = [i[1], self.up(j[1], 64)]
                elif not ix:
                    dims, shape = [j], [self.up(j[1], 64)]
                elif len(ix) == 2 and (m := re.fullmatch(r"i % (\w+)", ix[0])) and ix[1] == f"i // {m[1]}" and i[0].endswith(f" * {m[1]}"):
                    cut = lambda e: e[: -len(f" * {m[1]}")]
                    dims = [(m[1], m[1]), (cut(i[0]), cut(i[1])), j]
                    shape = [m[1], cut(i[1]), self.up(j[1], 64)]
                else:
                    self.no(b, f"the result {o} with the index {ix}")
            lead = []
            if w in self.parted():
                lead = ["threads"]
            self.vals[w] = dict(dims=[*([("threads", "threads")] * len(lead)), *dims], layout=lay, type=t.dtype)
            if w not in buffers and w in self.owned(b):
                buffers[w] = dict(shape=lead + shape, type=t.dtype, layout=lay, **({"init": self.start[w]} if w in self.start else {}))
        for ax, (valid, full, m) in p["axes"].items():
            r = self.room(axis[ax][0])
            if full not in (None, valid) and r in self.full.values() and m > 32:
                limits.append(dict(expr=f"{r} % {m} == 0", reason=f"{q} works on groups of {m} and its buffers have room for {r}"))
        # the call
        sig = [s.strip() for s in re.search(r"def \w+\((.*)\):", p["signature"])[1].split(",")][2:]
        fn = re.search(r"def (\w+)", p["signature"])[1]
        put = {T[n].param: g for n, g in given.items() if isinstance(g, str)}
        put.update({T[o].param: w for o, w in results.items() if T[o].param not in put})
        if p["temp"]:
            name, rows = p["temp"]
            put[name] = name
            temps[name] = dict(shape=["threads", str(rows), self.up_always(j[1], 128)], type="float16", layout="rows")
        for ax, (valid, full, m) in p["axes"].items():
            if valid in sig or valid in value:
                e = axis[ax][0]
                fact = any(isinstance(v, (list, tuple)) and v[1] % m == 0 and re.search(rf"\b{k}\b", e) for k, v in abi.get("sizes", {}).items())
                if m > 1 and full in (None, valid) and near and not number(e) and not fact and self.up(e, m) != e:
                    e = f"align_up({e}, {m})"
                if ax == "i" and main and any(t.fmt == "diag" for t in T.values()):
                    e = self.up_always(e, 32)
                put[valid] = e
            if full in sig:
                put.setdefault(full, axis[ax][1])
        for s in sig:
            if s not in put:
                lay = next((T[o].param for o in outs if T[o].layout == s), None)
                put[s] = f"layout({put[lay]})" if lay else plain(s)
        if b in self.merges():                                        # the number of parts is the number of workers that made them
            put[p["axes"]["i"][0]] = self.count[self.merges()[b]]
        kind = "main" if main or span else "vector"
        if span:
            flags, rng = T[outs[0]].param + "_flags", x.writes[0]
            temps[flags] = dict(shape=["64"], type="float16", layout="rows")
            buffers[rng] = dict(shape=["32"], type="int32", layout="rows")
            self.vals[rng] = dict(dims=[("2", "2")], layout="rows", type="int32")
            width = next(v["dims"][-1][0] for a in args for v in [self.vals[a.id]])
            call = f"{fn}_span({', '.join(put[s] for s in sig if s != T[outs[0]].param)}, {flags}, {rng}, {width})"
        elif copy and copy[3]:
            src, dst = T[outs and next(iter(given))].param, T[outs[0]].param
            region = given[next(iter(given))][1]
            if not (isinstance(region[0], str) and region[0] in self.full) or any(e != ":" for e in region[1:]):
                self.no(b, "a block that fetches its own rows takes whole rows of the tensor")
            valid, ring = p["axes"]["i"][0], "row_bufs"
            R = int(re.match(r"[a-z]*[A-Z]+b(\d+)", D.variant(self.path, q, self.arch))[1])
            temps[ring] = dict(shape=["threads", str(self.depth[b]), str(R), j[1]], type=T[next(iter(given))].dtype, layout="rows")
            rest = [put[s] for s in sig if s not in (src, dst, valid)]
            call = f"{fn}_stream({', '.join([copy[0], ring, put[dst], f'start({region[0]})', put[valid], *rest])})"
        elif b in self.partition():
            m = p["axes"]["j"][2]
            self.count[b] = f"min(threads, ceildiv({j[0]}, {m}))"
            call = f"{fn}_parts({', '.join(put[s] for s in sig)})"
        else:
            call = f"{fn}_w1(0, 1, {', '.join(put[s] for s in sig)})" if main else f"{fn}({', '.join(put[s] for s in sig)})"
        r = dict(engine=kind, call=call, limits=limits, **self.hold(buffers, temps))
        w = self.work.get(b)
        if w is None:
            self.no(b, "has no entry in WORK")
        split, ops = w if isinstance(w, (list, tuple)) else (None, w)
        if (split is None) != (kind == "main"):
            self.no(b, f"runs on the {'calling thread: WORK has no turns' if kind == 'main' else 'workers: WORK gives the turns they share'}")
        return dict(r, work=[dict(op=o, amount=a) for o, a in ops.items()], **({"parallel": split} if split else {}),
                    **({"workers": self.count[b]} if b in self.count else {}))

    def up_always(self, e, m): return str(C.align_up(int(e), m)) if number(e) else f"align_up({e}, {m})"
    def owned(self, b): return [w for w in self.sk.blocks[b].writes if next(x for x in self.sk.blocks if w in self.sk.blocks[x].writes) == b]

    # ---- parts of the columns ----
    def parted(self):
        """{value: (block that makes it per part, blocks that merge the parts)}"""
        if not hasattr(self, "_parted"):
            self._parted, eq = {}, {}
            for b in self.sk.blocks:
                if self.body(b)[-1][1][0] in ("vector", "main") or self.body(b)[0][1][0] in ("vector", "main"):
                    q, args, span = self.equations(b)
                    eq[b] = (self.P[q], q, [a.arg for a in self.defs[q][1].args.args], args)
            known = {*self.sk.shape, *self.sk.derived, *self.full}
            for b, (p, q, names, args) in eq.items():
                valid = p["axes"]["i"][0]
                if not valid.isidentifier() or valid in known | {"rows"}:
                    continue
                for n, a in zip(names, args):
                    made = [(m, e[0]) for m, e in eq.items() if isinstance(a, ast.Name) and a.id in self.sk.blocks[m].writes and m != b]
                    if tuple(p["tensors"][n].index) != ("i",) or not made:
                        continue
                    (m, mp), = made
                    o = self.results(mp)[self.sk.blocks[m].writes.index(a.id)]
                    how = re.search(rf"(?:^|\n)\s*{o}\s*=\s*(max|sum)_j\((.*)\)\s*(?:\n|$)", mp["eqs"])
                    n = p["tensors"][n].param if n not in p["eqs"] else n
                    read = re.findall(rf"(\w+)\({n}\)|\b{n}\b", p["eqs"])
                    if mp["tensors"][o].fmt != "vec" or not how or read != [f"{how[1]}_i"]:
                        self.no(b, f"{a.id}: {q} reads one row per part, so it takes max_i of a max_j or sum_i of a sum_j of {m} and nothing else")
                    self._parted[a.id] = (m, b)
        return self._parted

    def partition(self): return {m for m, _ in self.parted().values()}
    def merges(self): return {b: m for m, b in self.parted().values()}

    def all(self):
        out = []
        for b, x in self.sk.blocks.items():
            engines = {d[0] for _, d, _ in self.body(b)}
            r = self.matrix(b) if engines == {"matrix"} else self.transfer(b) if engines == {"transfer"} else self.vector(b)
            out.append(dict(name=b, reads=self.sk.reads(x), writes=list(x.writes), **{"limits": [], "questions": [], **r}))
        return dict(blocks=out)


class _Rename(ast.NodeTransformer):
    def __init__(self, m): self.m = m
    def visit_Name(self, n): return ast.parse(str(self.m.get(n.id, n.id)), mode="eval").body


def records(example, arch="v81"): return Records(example, arch).all()


if __name__ == "__main__":
    print(json.dumps(records(sys.argv[1], *sys.argv[2:3]), indent=1))
