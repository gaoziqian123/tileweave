"""The whole kernel of a ring program with @matrix blocks in its items (examples/<case>.py: a loop that fetches its input, serial_front.loop_kinds "items", alone or in one
loop each(n)) as HexTile source, with a plan of ring.py (depth, lead, item size) and an order of turns.py.  The rules for calls, slices and products are those of
ring_generate.py and lag_generate.py (base classes); nothing is taken from a hand-written kernel, no operator name appears here, what has no rule is refused (GenError).

    text, params = generate("examples/x.py", plan, shape, arch)       usage: queue_generate.py <example> <out dir> [--shape N] [--arch v79|v81] [--plan json]

Tool-side data, literal KERNEL in schedules/<case>.py: tensors, workers, build, off as in ring_generate.py, and
  sizes    {name: (a, b)}: a size of the formulas that is a / b, a and b sizes of the shape; a dimension can be the text "b * name"
  us       {@block: (µs per dispatch, µs per element of the item)}, "tile": µs per 32 x 32 x 32 product     prices for the order of the steps, estimates

One stream   The items of all turns of the outer loop, one after the other, are one stream run by the calling thread; the blocks of an item are dispatched one by one, the
             products go to the queue of the matrix engine (ticket per product), turns.py says which step works ahead or behind and what waits for what
Threads      a block runs on the workers if one of its axes has the length of the item: its own loop over groups of that axis is shared, or, if the axis is its columns and
             its other results are max_j / sum_j of them, every worker takes a contiguous share of the columns.  Other blocks run on the calling thread
Parts        such a max_j / sum_j is a row of the part's results per worker; its reader merges the parts: it takes the value with its rows as an axis of an unknown length
             under the same max_i / sum_i.  Its columns are then the rows of the value; more of them than there are may be computed
Start values x = c in front of the item loop: a buffer the block updates in place is set to c in the first item of a turn of the outer loop; for a product that adds to the
             old value (c = 0) the first product has no such term
Behind       a call behind the item loop runs with the last item of the outer turn; a result that fills rows of a tensor is written there directly
Matrix       z = x @ y * c;  z = d @ z + x @ y with d a diagonal.  A factor that is a piece of a tensor stored by rows is fetched as a whole once and turned into tiles for
             all turns of the outer loop, by the block of the program whose equation is y = x (rows -> tiles)
Rows         behind the length of a value the block says what is there (pad_i, tw_gen/problems.py): 0, or "kept": finite numbers.  The buffers start as 0.  A row of a product
             depends on the same row of the left factor and of d @ z only: finite is enough there.  An inner length of a product that is not a whole number of tiles needs 0
             behind it in both factors, "kept" does not do"""
import ast
import dataclasses
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lag_generate as L  # noqa: E402
import premises  # noqa: E402
import ring  # noqa: E402
import ring_generate as R  # noqa: E402
import serial_front as F  # noqa: E402
import turns  # noqa: E402
from ring_generate import GenError, Store, View  # noqa: E402

SUBMIT, WAIT, JOB, JOIN = ring.SUBMIT, ring.WAIT, 0.384, 0.011         # µs of the calling thread: a DMA, its wait, a product, its wait (calib-H)


class Start:
    """a value given in front of the item loop, before a block has said what it is"""
    def __init__(s, name, value): s.name, s.value = name, value


class QueueGen(L.LagGen):
    def __init__(s, path, plan, arch, data=None):
        k = dict(data or R.literal(F.schedule_of(path), "KERNEL"))
        s.ratio, s.us = k.pop("sizes", {}), k.pop("us", {})
        super().__init__(path, plan, arch, k)
        s.kinds = {}
        s.layouts_of = {}
        for n, p in list(s.P.items()):                                       # an optional input is given here; a layout parameter is filled in by invoke()
            T = p["tensors"]
            s.layouts_of[n] = [t.param for t in T.values() if t.layout]
            sig = p["signature"]
            for x in {t.layout for t in T.values() if t.layout}:
                sig = sig.replace(f", {x})", ")")
            s.P[n] = dict(p, signature=sig, tensors={q: dataclasses.replace(t, absent=None, layout=None) for q, t in T.items()})
            s.source[n] = (s.source[n][0], re.split(r"\n\n\n@H\.inline\ndef \w+_absent_w1\(", s.source[n][1])[0])
            if len(s.layouts_of[n]) > 1 or len(re.findall(r"^def ", s.source[n][1], re.M)) != 1:
                raise GenError(f"{path}: {n}: its code has no rule in this generator")

    # -- the parts of the program
    def phases(s):
        s.win = []
        s.sizes = sorted({w for t in s.tensors.values() for d in t.dims for w in re.findall(r"[A-Za-z_]\w*", d[0])})
        s.outer, body = None, s.kernel.body
        fors = lambda b: [x for x in b if isinstance(x, ast.For)]
        one = lambda b: fors(b)[0] if len(fors(b)) == 1 else s.no(s.kernel, "one loop that fetches its input, or one loop each(n) around it")
        node = one(body)
        if s.loop_kinds[id(node)] == "each":
            if len(body) != 1:
                s.no(body[0], "a statement beside the outer loop has no rule in this generator")
            s.outer, body = node, node.body
            node = one(body)
        if s.loop_kinds[id(node)] != "items" or fors(node.body):
            s.no(node, "the loop that fetches its input is the innermost loop of this generator")
        k = body.index(node)
        s.parts_of = [("start", x) for x in body[:k]] + [("item", x) for x in node.body] + [("last", x) for x in body[k + 1:]]
        a = node.iter.args
        n, par = ast.unparse(a[0]), ast.literal_eval(a[1]) if len(a) > 1 else None
        if n not in s.sizes or par is None or not isinstance(s.plan.get(par), int) or s.plan[par] % 64:
            s.no(node, f"{ast.unparse(node.iter)}: a size of the kernel, in pieces of a size of the plan that is a multiple of 64")
        s.length, s.piece = n, s.plan[par]
        s.loops = [dict(kind="items", var=node.target.id, extent=n, text="first_", count=("len_", str(s.piece)))]
        if s.outer:
            m = ast.unparse(s.outer.iter.args[0])
            if m not in s.sizes and not m.isdigit() or not isinstance(s.outer.target, ast.Name):
                s.no(s.outer, f"each({m}): not a size of the kernel")
            s.loops.insert(0, dict(kind="items", var=s.outer.target.id, extent=m, text="turn_", count=None))

    # -- buffers.  kind: ring (filled by DMA), item (one value per item), state (updated in place along the items), once (made in front of the loop), main (fetched once)
    def lead(s, st): return {"ring": [f"u_ % {s.plan['depth']}"], "item": [f"SLOT_{st.name}"], "state": [f"HEAD_{st.name}"]}.get(st.kind, [])

    def copies_of(s, st): return s.plan["depth"] if st.kind == "ring" else s.pick["slots"][st.name] if st.kind in ("item", "state") else 0

    def room_for(s, node, n, got=None):
        """the room of a length"""
        if n == "len_" or n == "part_":
            return str(s.piece)
        if n.isdigit():
            return n
        if n in s.sizes:
            return str(-(-s.size(n) // 32) * 32)
        s.no(node, f"no room for the length {n}")

    def size(s, n): return s.piece if n in ("len_", "part_") else super().size(n)

    def second(s, v): s.no(s.fn, f"{v.st.name[:-4]} is a left and a right factor: no rule for it in this generator")

    def tiles(s, d, grain=1):
        n = d[0]
        return s.room_for(None, n) if n == "len_" or n == "part_" or n in s.sizes or n.isdigit() else None

    def temp(s, name, dtype, dims):
        s.no(s.kernel, f"{name}: memory beside the values of the program has no rule in this generator")

    def make(s, node, name, dtype, dims, tile=False, kind="item"):
        st = Store(name + "_buf", dtype, dims, kind)
        if any(x.name == st.name for x in s.stores):
            s.no(node, f"{name} is made twice in an item")
        st.tile, st.value, st.diag, st.parts, st.flat = tile, name, False, None, None
        s.stores.append(st)
        return st

    def fresh(s, node, name, dtype, dims, scope, tile=False):
        return R.whole(s.make(node, name, dtype, [(d[0], s.room_for(node, d[0])) for d in dims], tile), scope)

    def diagonal(s, node, name, n, scope):
        m = -(-int(s.room_for(node, n)) // 32)
        st = s.make(node, name, "float16", [(str(m), str(m)), ("32", "32"), ("32", "32")])
        st.diag, st.rows = True, n
        return R.whole(st, scope)

    def pad(s, node, name, q, v, grain, fill):
        n = v.dims[-1][0]
        grain = max(grain, 32 if v.st.tile else s.LANES_OF(v.st.dtype))
        if n.isdigit() and int(n) % grain == 0:
            return
        if v.st.kind == "tensor" or fill is not None:
            s.no(node, f"{name}: the columns of {q} behind the length must be there{'' if fill is None else f' and hold {fill}'}: no rule for it in this generator")
        s.at(v.st)["lanes"] = max(s.at(v.st)["lanes"], grain)

    def near(s, node, v, scope):
        if v.st.kind == "tensor":
            s.no(node, f"{v.st.name[:-4]}: a block reads what a transfer has fetched")
        return v

    def text(s, v, exact=False):
        return super().text(View(v.st, [(x[0], x[1], (x[3], x[3])) if len(x) == 4 else x for x in v.idx], v.scope), exact)

    def element(s, v, dtype, node, scope):
        s.no(node, "a block that takes one element has no rule in this generator")

    # -- a call on the threads or on the calling thread
    def lengths(s, p, params, args):
        """{length name of the block: length in the program}"""
        out = {}
        for q, v in zip(params, args):
            t = p["tensors"][q]
            d = v.dims
            for ax, m in (("i", 0), ("j", -1)):
                a = p["axes"].get(ax)
                if a and (ax == "i" and t.index == ("i",) or ax == "j" and t.fmt in ("row", "tile")):
                    out.setdefault(a[0], d[(-1 - m) if t.view else m][0])
        return out

    def merges(s, node, name, value):
        """the readers of a value by rows take max_i / sum_i of it where it was made by max_j / sum_j"""
        made = lambda n, r: re.search(rf"^\s*{r} = (max|sum)_j\(\w+\)$", s.P[n]["eqs"], re.M)
        n, r = value
        how = made(n, r)
        eqs, param = s.P[name]["eqs"], node
        return bool(how) and len(re.findall(rf"\b{param}\b", eqs)) == len(re.findall(rf"\b{how[1]}_i\({param}\)", eqs)) > 0

    def vector_step(s, st, name, args, outs):
        p, fn = s.P[name], s.defs[name][1]
        T, params, results = p["tensors"], [a.arg for a in fn.args.args], R.derived.outputs(p)
        if len(params) != len(args) or len(outs) != len(results):
            s.no(st, f"{name} takes {len(params)} values and gives {len(results)}")
        if p["temp"] or p["state"] or p["facts"]:
            s.no(st, f"{name}: scratch memory, states or compile-time sizes have no rule in this generator")
        args, reset = list(args), []
        for k, (q, v) in enumerate(zip(params, args)):                              # what a start value is, says the first block that reads it
            t = T[q]
            if isinstance(v, Start):
                c = p["axes"].get("j", ("", 0, 0))[0]
                if t.fmt != "row" or t.index != () or not c.isdigit():
                    s.no(st, f"{name}: {v.name} has a start value: only one row of a fixed length has a rule here")
                b = s.make(st, v.name, t.dtype, [(c, c)], kind="state")
                reset.append((b, v.value))
                args[k] = s.now[v.name] = R.whole(b)
            elif t.index == ("0",) and t.fmt == "row" and len(v.dims) == 1:                 # a list as a matrix of one row
                if v.st.flat is None:
                    if v.st.kind != "ring":
                        s.no(st, f"{name}: {q} is a row of a matrix, the value is a list")
                    v.st.flat = True
                    v.st.dims = [("1", "1")] + v.st.dims
                    v.idx.insert(0, ("at", "0"))
                args[k] = View(v.st, [("run", "0", ("1", "1"))] + v.idx[1:])
        parts = [(q, v) for q, v in zip(params, args) if v.st.parts]
        if parts:
            return s.merge(st, name, args, outs, parts, reset)
        long = s.lengths(p, params, args)
        ix, jx = p["axes"].get("i"), p["axes"].get("j")
        own = re.search(r"^    for \w+ in H\.serial\(tid, (.*), nworkers\):$", s.source[name][1], re.M)
        over = [a for a, n in long.items() if n == "len_" and own and re.search(rf"\b{a}\b", own[1])]
        s.mode = "0, 1"
        s.lines, s.deep = [], 1
        view = lambda k, o: s.place(st, o, [(long.get(x, x),) * 2 for x in ([ix[0]] if T[results[k]].index == ("i",) else []) + ([jx[0]] if T[results[k]].fmt != "vec" else [])], s.around) if o in s.tensors else o
        for k, o in enumerate(outs):
            if o in s.tensors and (T[results[k]].fmt != "row" or T[results[k]].pad_i is not None or not jx[0].isdigit() or int(jx[0]) % s.LANES_OF(T[results[k]].dtype)):
                s.no(st, f"{name}: {o} is a tensor: only rows of whole registers are written there directly")
        if over:
            s.mode = "tid, nworkers"
            got = s.call(st, name, args, [view(k, o) for k, o in enumerate(outs)], s.around, ())
            count = re.sub(rf"\b({'|'.join(over)})\b", str(s.piece), own[1])               # a constant: HexTile takes no other step of a loop; in a shorter item some have nothing to do
        elif jx and long.get(jx[0]) == "len_":
            got, count = s.in_parts(st, name, args, outs, long)
        else:
            got, count = s.call(st, name, args, [view(k, o) for k, o in enumerate(outs)], s.around, ()), None
        s.note(name, args, got, results)
        s.add(name, "cpu", args, got, count, reset)
        return got

    def note(s, name, args, got, results):
        """what the block leaves behind the length of a tile buffer: rows "zero" / "finite" / None = unknown, columns 0?"""
        for v, r in zip(got, results):
            t = s.P[name]["tensors"][r]
            v.st.behind = ({0: "zero", "kept": "finite"}.get(t.pad_i), t.pad_j == 0)
            v.st.made = (name, r)

    def in_parts(s, st, name, args, outs, long):
        """every worker computes a contiguous share of the columns; its max_j / sum_j is a row of its own"""
        p, T = s.P[name], s.P[name]["tensors"]
        valid, full, m = p["axes"]["j"]
        results = R.derived.outputs(p)
        bad = [x for ok, x in ((full not in (None, valid) and m % 64 == 0, "a room of its own for the columns, in whole registers"), (not any(o in s.tensors for o in outs), "results in buffers"),
                               (not re.search(r"\bj\b|cumsum_j|\btril\b|\binverse\b|@", p["eqs"]), "columns that do not depend on their number"),
                               (all(t.view is None and t.fmt in ("row", "tile", "vec") and t.index in (("i",), ("0",)) for t in T.values()), "values stored by rows or tiles")) if not ok]
        if bad:
            s.no(st, f"{name} cannot run in parts, it needs: {'; '.join(bad)}")
        groups = f"H.ceildiv(len_, {m})"
        s.emit(f"from_ = {groups} * tid // nworkers")
        s.emit(f"to_ = {groups} * (tid + 1) // nworkers")
        s.emit(f"part_ = H.min(len_ - from_ * {m}, (to_ - from_) * {m})")

        def cut(v):
            if v.idx[-1][1] != "0" or v.dims[-1][0] != "len_":
                s.no(st, f"{name}: {v.st.name}: its columns are not those of the item")
            s.at(v.st)["lanes"] = max(s.at(v.st)["lanes"], m)
            return View(v.st, v.idx[:-1] + [("run", f"from_ * {m}", ("part_", str(s.piece)), f"(to_ - from_) * {m}")])
        given = [cut(v) if T[q].fmt != "vec" else v for q, v in zip([a.arg for a in s.defs[name][1].args.args], args)]
        n = long[p["axes"]["i"][0]]
        put, whole = [], []
        for o, r in zip(outs, results):
            t = T[r]
            if t.fmt == "vec":
                if not re.search(rf"^\s*{r} = (max|sum)_j\(\w+\)$", p["eqs"], re.M) or int(s.room_for(st, n)) > 64:
                    s.no(st, f"{name}: {r} is not one max_j / sum_j per row, for at most 64 rows")
                b = s.make(st, o, t.dtype, [("nw_", str(s.workers)), (n, "64")])
                b.parts = f"H.max(1, H.min(workers, {groups}))"
                put.append(View(b, [("at", "tid"), ("run", "0", (n, "64"))]))
                whole.append(R.whole(b))
            else:
                b = s.make(st, o, t.dtype, [(n, s.room_for(st, n)), ("len_", str(s.piece))], t.fmt == "tile")
                whole.append(R.whole(b))
                put.append(cut(whole[-1]))
        s.call(st, name, given, put, s.around, ())
        return whole, groups

    def merge(s, st, name, args, outs, parts, reset):
        """the parts are the rows, the rows of the value are the columns"""
        p = s.P[name]
        params, c, i = [a.arg for a in s.defs[name][1].args.args], p["axes"]["j"][0], p["axes"].get("i")
        lens = {v.st.dims[1] for _, v in parts}
        if not (c.isdigit() and int(c) == 64 and i and not i[0].isdigit() and len(lens) == 1 and not re.search(r"\bj\b|_j\b|@", p["eqs"])) or len({v.st.parts for _, v in parts}) != 1:
            s.no(st, f"{name}: the reader of the parts has them as its rows and 64 independent columns")
        for q, v in parts:
            if not s.merges(q, name, v.st.made):
                s.no(st, f"{name}: {q} is one number per row and part: the reader merges the parts with the same max_i / sum_i")
        n, keep = lens.pop(), {}
        given = []
        for q, v in zip(params, args):
            if v.st.parts:
                x = View(v.st, [("run", "0", (v.st.parts, str(s.workers))), ("run", "0", (c, c))])
            else:
                if len(v.dims) != 1 or s.room_of_row(v) < 64 or v.dims[0][0] not in (n[0], c):
                    s.no(st, f"{name}: {q} is not a row of the values that are merged")
                x = View(v.st, v.idx[:-1] + [("run", "0", (c, c))])
                keep[id(x)] = v
            x.own = True
            given.append(x)
        s.mode, s.lines, s.deep = "0, 1", [], 1
        got = []
        for o, v in zip(outs, s.call(st, name, given, outs, s.around, ())):
            old = keep.get(id(v))
            if old is not None and s.now.get(o) is not old:
                s.no(st, f"{name} updates {old.st.value} in place: its result has the name of that argument in the serial program")
            v.st.dims[-1] = (n[0], "64")
            got.append(R.whole(v.st))
        s.note(name, args, got, R.derived.outputs(p))
        s.add(name, "cpu", args, got, None, reset)
        return got

    def room_of_row(s, v): return int(s.shape(v.st)[-1])

    def place(s, node, tensor, dims, loops):
        """also a tensor whose first dimension is `m * g`, m the turns of the outer loop, for a result of g rows"""
        st, left = s.tensors[tensor], [d[0] for d in dims]
        if len(loops) == 1 and left and st.dims[0][0] == f"{loops[0]['extent']} * {left[0]}" and left[1:] == [d[0] for d in st.dims[1:]]:
            return View(st, [("run", f"{loops[0]['text']} * {left[0]}", (left[0], left[0]))] + [("run", "0", d) for d in st.dims[1:]])
        return super().place(node, tensor, dims, loops)

    def invoke(s, node, name, call, got):
        fn = re.search(r"def (\w+)", s.source[name][1])[1]
        lay = [f"LAYOUT_{x.st.name}" for x in call if not isinstance(x, str) and x.st.tile and s.layouts_of[name] and x in got]
        s.emit(f"{fn}({s.mode}, {', '.join([x if isinstance(x, str) else s.text(x) for x in call] + lay)})")

    # -- products
    def sub(s, v, node, loops, scope):
        return s.staged(super().sub(v, node, loops, scope), node) if v.st.kind == "tensor" and s.engine == "matrix" else super().sub(v, node, loops, scope)

    def staged(s, v, node):
        """a piece of a tensor stored by rows as tiles, made once for all turns of the outer loop"""
        n = len(v.st.dims)
        if not s.outer or n != 2 or v.st.dtype != "float16" or [x[0] for x in v.idx] != ["run", "run"] or v.idx[1][1] != "0" or not v.idx[0][1].startswith("turn_ * "):
            s.no(node, f"`{ast.unparse(node)}`: a factor from a tensor is a group of rows per turn of the outer loop")
        find = [k for k, p in s.P.items() if p["eqs"].strip() == "y = x" and p["tensors"]["x"].fmt == "row" and p["tensors"]["x"].view is None and p["tensors"]["y"].fmt == "tile"
                and p["axes"]["j"][0] == v.dims[1][0] and p["tensors"]["y"].pad_i == 0]
        if not find:
            s.no(node, f"`{ast.unparse(node)}`: no block y = x (rows -> tiles, zeros behind the last row) of that width in the program")
        name = v.st.name[:-4]
        g, w = v.dims
        if name not in s.stage:
            raw = s.make(node, name, v.st.dtype, list(v.st.dims), kind="main")
            til = s.make(node, name + "_tiles", v.st.dtype, [(s.loops[0]["extent"],) * 2, (g[0], s.room_for(node, g[0])), w], True, kind="once")
            til.behind = ("zero", False)
            keep = s.lines, s.deep, s.mode
            s.lines, s.deep, s.mode = [], 2, "0, 1"
            s.call(node, find[0], [View(raw, [("run", f"turn_ * {g[0]}", g), ("run", "0", w)])], [View(til, [("at", "turn_"), ("run", "0", til.dims[1]), ("run", "0", w)])], s.around, ())
            s.stage[name] = raw, til, s.lines, v.st
            s.lines, s.deep, s.mode = keep
            s.read.append((v.st.name, node))
        _, til, _, _ = s.stage[name]
        return View(til, [("at", "turn_"), ("run", "0", til.dims[1]), ("run", "0", w)])

    def combined(s, st, e, factor, tile, now):
        """t = [d @ t +] x @ y [* c], one product of the queue"""
        def terms(x): return terms(x.left) + terms(x.right) if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Add) else [x]
        scale, product, prefix = 1.0, None, None
        for x in terms(e):
            c = 1.0
            while isinstance(x, ast.BinOp) and isinstance(x.op, (ast.Mult, ast.Div)):
                k = s.number(x.right)
                c, x = (c * k if isinstance(x.op, ast.Mult) else c / k), x.left
            if not (isinstance(x, ast.BinOp) and isinstance(x.op, ast.MatMult)):
                s.no(st, f"`{ast.unparse(x)}`: a sum of products of two values")
            l = now.get(x.left.id) if isinstance(x.left, ast.Name) else None
            if isinstance(l, View) and l.st.diag:
                if prefix or c != 1.0 or not isinstance(x.right, ast.Name):
                    s.no(st, f"`{ast.unparse(x)}`: one diagonal, without a scale")
                prefix = l, now.get(x.right.id), x.right.id
            elif product:
                s.no(st, f"`{ast.unparse(e)}`: more than one product of two matrices")
            else:
                product, scale = (factor(x.left, 1), factor(x.right, 0)), c
        if not product or not isinstance(st.targets[0], ast.Name):
            s.no(st, f"`{ast.unparse(st)}`: a product x @ y gives a value")
        (a, b), t = product, st.targets[0].id
        (m, k), (k2, n) = a.dims, b.dims
        if k[0] != k2[0]:
            s.no(st, f"`{ast.unparse(st)}`: {m[0]} x {k[0]} @ {k2[0]} x {n[0]}")
        if not (k[0].isdigit() and int(k[0]) % 32 == 0) and not (a.st.behind[1] and b.st.behind[0] == "zero"):
            s.no(st, f"`{ast.unparse(st)}`: the length {k[0]} is not a whole number of tiles: both factors must hold 0 behind it")
        s.at(a.st)["orders"].add("row")
        s.at(b.st)["orders"].add("column")
        d = s.fresh(st, t, "float16", [m, n], (), True)
        d.st.behind, d.st.made = ("finite" if a.st.behind[0] and prefix else a.st.behind[0], False), (None, None)
        now[t] = d
        R_, C_ = lambda v: int(s.shape(v.st)[-2]), lambda v: int(s.shape(v.st)[-1])
        many = lambda x: str(-(-int(x) // 32)) if x.isdigit() else f"H.ceildiv({x}, 32)"
        step = lambda v: (C_(v) * 64, 2048) if s.order_of(v.st) == "row" else (2048, R_(v) * 64)          # bytes from a tile to the one below, to the one beside
        rows = str(-(-int(s.room_for(st, m[0])) // 32) * 32)
        out = f"dst={s.text(d)}, lhs={s.text(a)}, rhs={s.text(b)}"
        tail = (f"valid_m={rows}, valid_n={n[0]}, valid_k={k[0]}, {'scale=scale%d_, ' % s.op if scale != 1.0 else ''}slot=0, m_tiles={many(rows)}, n_tiles={many(n[0])}, k_tiles={many(k[0])}, "
                f"lhs_row_stride={step(a)[0]}, rhs_col_stride={step(b)[1]}, dst_row_stride={step(d)[0]}, dst_col_stride={step(d)[1]}, completion=\"wait_hmx\"")
        if scale != 1.0:
            s.scales[s.op] = scale
        job = f"job{s.op}_[u_ % JOBS{s.op}]"
        reads = [a, b]
        if not prefix:
            s.emit(f"{job} = H.hmx_submit({out}, {tail})")
        else:
            g, old, name = prefix
            if not (isinstance(old, Start) and old.value == 0 and name == t):
                s.no(st, f"`{ast.unparse(st)}`: d @ {name}: the old value of the result, with the start value 0")
            if g.st.rows != m[0] or not (a.st.behind[0]):
                s.no(st, f"`{ast.unparse(st)}`: the rows behind {m[0]} must be finite in {ast.unparse(e)}")
            prev = s.text(d).replace(f"SLOT_{d.st.name}", f"LAST_{d.st.name}")
            s.emit("if first_ == 0:")
            s.emit(f"    {job} = H.hmx_submit({out}, {tail})")
            s.emit("else:")
            s.emit(f"    {job} = H.hmx_submit({out}, prefix=({s.text(g)}, {prev}), {tail}, prefix_lhs_row_stride=2048, prefix_rhs_row_stride={step(d)[0]}, prefix_rhs_col_stride={step(d)[1]})")
            reads.append(g)
        size = lambda x: math.ceil(int(s.room_for(st, x)) / 32)
        s.add(s.fn.name, "hmx", reads, [d], None, [], size(m[0]) * size(n[0]) * size(k[0]) * s.us.get("tile", 0.0025), d.st if prefix else None)
        return True

    def number(s, e):
        ok = (ast.BinOp, ast.UnaryOp, ast.Constant, ast.operator, ast.unaryop, ast.Load, ast.Call, ast.Name)
        if not all(isinstance(x, ok) and (not isinstance(x, ast.Name) or x.id in ("sqrt", "log2e")) for x in ast.walk(e)):
            s.no(e, f"`{ast.unparse(e)}`: the scale of a product is a constant")
        return float(eval(compile(ast.Expression(e), "constant", "eval"), {"sqrt": math.sqrt, "log2e": 1.4426950408889634, "__builtins__": {}}))

    # -- the steps of an item
    def add(s, name, engine, reads, writes, count, reset, us=None, old=None):
        fixed, each = s.us.get(name, (0.3 if count else 0.1, 0.0))
        s.steps.append(dict(name=name, engine=engine, when=s.when, reads=[(v.st.name, 0) for v in reads if v.st.kind in ("item", "state", "ring")] + ([(old.name, -1)] if old else []),
                            writes=[v.st.name for v in writes if v.st.kind in ("item", "state")], us=us if us is not None else fixed + each * s.piece, lines=s.lines, count=count,
                            reset=reset, op=s.op, joins=[v.st.name for v in reads if v.st.kind == "ring"]))
        if s.when == "last" and s.steps[-1]["joins"]:
            s.no(s.kernel, f"{name} behind the item loop reads what a transfer of the last item brought: no rule for it in this generator")
        s.op += 1

    def walk_all(s):
        for when, st in s.parts_of:
            s.when, s.around = when, s.loops if when == "item" else s.loops[:-1]
            if when == "start":
                if not F.start_values(st):
                    s.no(st, f"`{ast.unparse(st)}`: in front of the item loop there are start values")
                t, v = st.targets[0], ast.literal_eval(st.value)
                for x, y in zip(t.elts if isinstance(t, ast.Tuple) else [t], v if isinstance(v, tuple) else [v]):
                    s.now[x.id] = Start(x.id, y)
                continue
            if not (isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) and all(isinstance(a, ast.Name) for a in st.value.args)):
                s.no(st, f"`{ast.unparse(st)}` has no rule in this generator")
            t, name = st.targets[0], st.value.func.id
            outs = [x.id for x in t.elts] if isinstance(t, ast.Tuple) else [t.id]
            s.engine, s.fn, form = s.defs[name]
            args = []
            for a in st.value.args:
                v = R.whole(s.tensors[a.id]) if a.id in s.tensors else s.now.get(a.id)
                if v is None:
                    s.no(st, f"{a.id} has no value here")
                if s.engine == "transfer" and v.st.kind != "tensor":
                    s.no(st, f"{name}: only fetches have a rule in this generator")
                args.append(v)
            if s.engine == "transfer":
                if when != "item" or s.steps:
                    s.no(st, f"{name}: a transfer stands in front of the blocks of the item")
                n = len(s.stores)
                s.phase = "fetch"
                s.transfer(st, s.one_by_one(s.fn), args, outs, s.loops, ())
                for b in s.stores[n:]:
                    b.value, b.diag, b.parts, b.flat, b.behind, b.made = b.name[:-4], False, None, None, (None, False), (None, None)
            elif s.engine == "matrix":
                if when != "item":
                    s.no(st, f"{name}: a product behind the item loop has no rule in this generator")
                s.lines, s.deep, s.given = [], 1, set()
                k = len(s.steps)
                s.matrix(s.fn, args)
                x = s.steps[k]
                if len(s.steps) != k + 1 or len(outs) != 1:
                    s.no(st, f"{name}: one product per block")
                b = next(b for b in s.stores if b.name == x["writes"][0])
                if b.value != s.fn.body[0].targets[0].id or outs != [b.value]:
                    s.no(st, f"{name}: the result has the name {b.value} in the block")
                s.now[outs[0]] = R.whole(b)
            elif s.engine == "vector" and form == "equations":
                got = s.vector_step(st, name, args, outs)
                for o, v in zip(outs, got):
                    if o in s.tensors:
                        s.written.add(v.st.name)
                    else:
                        if isinstance(s.now.get(o), Start):
                            s.no(st, f"{o} has a start value that nothing reads")
                        s.now[o] = v
            else:
                s.no(st, f"{name}: a @{s.engine} composition has no rule in this generator")

    @staticmethod
    def one_by_one(fn):
        """a, b = X[..], Y[..] as two statements"""
        body = []
        for st in fn.body:
            t, v = (st.targets[0], st.value) if isinstance(st, ast.Assign) and len(st.targets) == 1 else (None, None)
            two = isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) and len(t.elts) == len(v.elts)
            body += [ast.copy_location(ast.Assign([x], y), st) for x, y in zip(t.elts, v.elts)] if two else [st]
        return ast.copy_location(ast.FunctionDef(fn.name, fn.args, body, fn.decorator_list), fn)

    def run(s):
        true = premises.proven(s.path)
        for n, p in s.P.items():
            miss = [f"{a} <= {b}" for a, b in p.get("order", ()) if (a, b) not in true.get(n, ())]
            if miss or p.get("falling"):
                raise GenError(f"{s.path}: {n}: the premise {', '.join(miss) or 'falling'} does not follow from the serial program")
        for _ in range(3):
            s.now, s.steps, s.stores, s.fetches, s.main, s.stage, s.scales, s.op = {}, [], [], [], [], {}, {}, 0
            s.read, s.used, s.written, s.puts, s.z, s.k, s.shared, s.names, s.outs, s.made = [], set(), set(), [], "u_", 0, {}, {}, (), set()
            s.engine, s.copies, s.pending, s.fetched, s.buf, s.numbers = None, {}, {}, [], {}, {}
            s.walk_all()
        for t, st in s.read:
            if t in s.written:
                s.no(st, f"{t[:-4]} is read and written: the items are not independent of each other")
        idle = [n for n, t in s.tensors.items() if t.name not in s.written | {r for r, _ in s.read}]
        if idle or set(s.P) - s.used:
            raise GenError(f"{s.path}: never used: {idle + sorted(set(s.P) - s.used)}")
        s.pick = s.order()
        text = s.kernel_text()
        stored = lambda tree: {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        own = set().union(*(stored(ast.parse(t)) for _, t in s.source.values()))
        outer = [f for f in ast.parse(text).body if isinstance(f, ast.FunctionDef) and not any(f.name == re.search(r"def (\w+)", t)[1] for _, t in s.source.values())]
        both = own & (set().union(*(stored(f) for f in outer)) | set(s.sizes) | {b.name for b in s.stores} | {t.name for t in s.tensors.values()} | {"workers", "tid", "nworkers"})
        if both:
            raise GenError(f"names of the outer code that a block assigns too: {sorted(both)}")
        return text

    def bytes_of(s, st): return math.prod(int(eval(x, {}, dict(s.default))) for x in s.shape(st)) * (4 if st.dtype == "float32" else 2)

    def order(s):
        """the order of the steps: plan["order"] = [[first step of the node, shift], ..] or the pick of turns.py"""
        D, lead = s.plan["depth"], s.plan["lead"]
        us = dict(submit=SUBMIT, wait=JOIN, job=JOB)
        kib = {b.name: math.prod(int(x[1]) for x in b.dims) * (4 if b.dtype == "float32" else 2) / 1024 for b in s.stores if b.kind == "ring"}
        s.bufs = {b.name: dict(kind=b.kind, us=ring.dma_us(kib[b.name], 1) if b.kind == "ring" else 0.0, bytes=s.bytes_of(b)) for b in s.stores if b.kind in ("item", "state", "ring")}
        outer = int(eval(s.loops[0]["extent"], {}, dict(s.default))) if s.outer else 1
        blocks = -(-int(s.default[s.length]) // s.piece)
        fixed = sum(s.bytes_of(b) * (D if b.kind == "ring" else 1) for b in s.stores if b.kind in ("ring", "main", "once"))
        s.nodes = turns.nodes_of(s.steps)
        if "order" in s.plan:
            at = {n[0]: q for q, n in enumerate(s.nodes)}
            order = [(at.get(k), a) for k, a in s.plan["order"]]
            r = turns.check(s.steps, s.bufs, order, D, lead, us)
            if r is None:
                raise GenError(f"the plan {s.plan} is not legal")
            return dict(order=order, slots=r[0], waits=r[1])
        got = turns.solve(s.steps, s.bufs, D, lead, outer, blocks, us, ring.CAPACITY - fixed)
        if not got:
            raise GenError(f"the plan {s.plan} is not legal: no order of the steps gives the serial result")
        s.all = got
        return got[0]

    # -- the text
    def names_in(s, lines, extra=()):
        used = set(re.findall(r"\w+", s.fill_in("\n".join(lines))))
        return [n for n in [*(t.name for t in s.tensors.values()), *(b.name for b in s.stores), *s.sizes, *extra] if n in used]

    def fill_in(s, text):
        """the places that depend on the order of the steps and on the use of the tiles"""
        by = {b.name: b for b in s.stores}
        mod = lambda e, n: f"{e} % {n}" if n > 1 else "0"
        text = re.sub(r"\bSLOT_(\w+)", lambda m: mod("u_", s.copies_of(by[m[1]])), text)
        text = re.sub(r"\bLAST_(\w+)", lambda m: mod(f"(u_ + {s.copies_of(by[m[1]]) - 1})", s.copies_of(by[m[1]])), text)
        text = re.sub(r"\bHEAD_(\w+)", lambda m: mod("turn_", s.copies_of(by[m[1]])), text)
        text = re.sub(r"\bLAYOUT_(\w+)", lambda m: s.layout(by[m[1]]), text)
        return text

    def layout(s, st):
        if not st.tile:
            return "ROW"
        o, (r, c) = s.order_of(st), map(int, s.shape(st)[-2:])
        s.layouts[f"{o.upper()}_{r}_{c}"] = (f'H.layout.physical_tile32(zip=2, tile_order="{o}", byte_row_stride={c * 64 if o == "row" else 2048}, '
                                             f'byte_column_stride={2048 if o == "row" else r * 64}, slot_plane_stride={r * c * 2}, slot_bytes={r * c * 2}, padded_rows={r})')
        return f"{o.upper()}_{r}_{c}"

    def kernel_text(s):
        D, lead, P, out = s.plan["depth"], s.plan["lead"], s.piece, []
        s.layouts = {}
        add = lambda k, *t: out.extend("    " * k + x for x in t)
        ints = ("u_", "turn_", "first_", "len_")
        turns_, order, waits = s.loops[0]["extent"] if s.outer else "1", s.pick["order"], s.pick["waits"]
        ahead, behind = max(0, *(a for _, a in order)), max(0, *(-a for _, a in order))
        jobs = {}                                                                    # tickets of a product: those that somebody still waits for
        for k, x in enumerate(s.steps):
            if x["engine"] == "hmx":
                a = next(a for q, a in order if k in s.nodes[q])
                back = [a - next(b for q, b in order if w in s.nodes[q]) - r for w, l in waits.items() for j, r in l if j == k]
                jobs[k] = max([0] + back) + 1
        # the threads
        for name, (raw, til, lines, src) in s.stage.items():
            use = s.names_in([*lines, turns_])
            add(0, "@H.worker", f"def {name}_tiles_worker(tid, nworkers, {', '.join(use)}):", f"    H.stack_budget({L.STACK})", f"    for turn_ in H.serial(tid, {turns_}, nworkers):")
            out.extend(lines)
            add(0, "", "")
        for x in s.steps:
            if x["count"]:
                x["use"] = s.names_in(x["lines"], ints)
                add(0, "@H.worker", f"def {x['name']}_worker(tid, nworkers, {', '.join(x['use'])}):", f"    H.stack_budget({L.STACK})")
                out.extend(x["lines"])
                add(0, "", "")
        # the calling thread
        tens = [t.name for t in s.tensors.values()]
        add(0, "@H.prim_func", f"def {s.kernel.name}({', '.join(t + ': H.Tensor' for t in tens)}, {', '.join(f'{x}={s.default[x]}' for x in s.sizes)}, workers={s.workers}):")
        add(1, f"H.annotate_layout({{{', '.join(t + ': ROW' for t in tens)}}})")
        for b in s.stores:
            d = [str(n) for n in [s.copies_of(b)] if n] + s.shape(b)
            add(1, f'{b.name} = H.alloc_vtcm(({", ".join(d)}{"," * (len(d) == 1)}), "{b.dtype}")')
        add(1, f"H.annotate_layout({{{', '.join(f'{b.name}: {s.layout(b)}' for b in s.stores if not b.diag)}}})")
        add(1, f"blocks_ = H.ceildiv({s.length}, {P})", f"items_ = {turns_} * blocks_")
        for k, c in s.scales.items():
            add(1, f'scale{k}_ = H.scalar_cast(H.scalar("float32", {c!r}), "float16", numeric="ieee_rne")')
        for q, (name, (raw, til, lines, src)) in enumerate(s.stage.items()):
            add(1, f"main{q}_ = H.dma_submit({s.text(R.whole(raw), True)}, {src.name})")
        ringq = {b.name: q for q, (b, _) in enumerate(s.fetches)}
        for q in ringq.values():
            add(1, f'in{q}_ = H.alloc_ticket_array({D}, engine="dma")')
        for k, n in jobs.items():
            add(1, f'job{s.steps[k]["op"]}_ = H.alloc_ticket_array({n}, engine="hmx")')

        def where(k, at):
            """the names of an item"""
            add(k, f"u_ = {at}")
            if s.outer:
                add(k, "turn_ = u_ // blocks_", f"first_ = u_ % blocks_ * {P}")
            else:
                add(k, f"first_ = u_ * {P}")
            add(k, f"len_ = H.min({P}, {s.length} - first_)")

        def fetch(k, at):
            where(k, at)
            for q, (b, v) in enumerate(s.fetches):
                add(k, f"in{q}_[u_ % {D}] = H.dma_submit({s.text(s.view_of[b.name], True)}, {s.text(v, True)})")
        s.view_of = {b.name: View(b, ([("at", "0")] if b.flat else []) + [("run", "0", d) for d in b.dims[1 if b.flat else 0:]]) for b, _ in s.fetches}
        add(1, f"for p_ in H.serial(H.min({lead}, items_)):")
        fetch(2, "p_")
        for b in s.stores:                                                           # while the first transfers are on their way
            if b.diag or b.tile and b.kind == "item" and b.dims[0][0] in s.sizes and s.size(b.dims[0][0]) % 32 and b.made != (None, None):
                add(1, f"H.fill({b.name}, 0)")
        for q, (name, (raw, til, lines, src)) in enumerate(s.stage.items()):
            add(1, f"H.wait_dma(main{q}_)", f"H.work_run({name}_tiles_worker, H.min(workers, {turns_}), {', '.join(s.names_in([*lines, turns_]))})")
        here, joiner = None, {}                                                      # the step that waits for a transfer: the first one that reaches the item
        for q, a in order:
            for k in s.nodes[q]:
                for b in s.steps[k]["joins"]:
                    if b not in joiner or a > joiner[b][0]:
                        joiner[b] = a, k
        add(1, f"for t_ in H.serial(items_{f' + {ahead + behind}' if ahead + behind else ''}):")
        plus = lambda e, n: e if n == 0 else f"{e} + {n}" if n > 0 else f"{e} - {-n}"
        for q, a in order:
            for part in ("item", "last"):
                steps = [k for k in s.nodes[q] if s.steps[k]["when"] == part]
                if not steps:
                    continue
                low, high, u = a < ahead, a > -behind, plus("t_", a - ahead)
                cond = ([f"{u} >= 0"] if low else []) + ([f"{u} < items_"] if high else []) + ([f"({u}) % blocks_ == blocks_ - 1"] if part == "last" else [])
                k0 = 3 if cond else 2
                if here != (cond, u):                                               # the same item as the steps before: the same `if`
                    if cond:
                        add(2, f"if {' and '.join(cond)}:")
                    where(k0, u)
                here = cond, u
                for k in steps:
                    x = s.steps[k]
                    for b in x["joins"]:
                        if joiner[b][1] == k:
                            add(k0, f"H.wait_dma(in{ringq[b]}_[u_ % {D}])")
                    for j, r in waits.get(k, []):
                        c = [f"u_ >= {-r}"] * (r < 0) + [f"u_ + {r} < items_"] * (r > 0)
                        n = jobs[j]
                        at = f"({plus('u_', r)}) % {n}" if n > 1 else "0"
                        t = f"H.wait_hmx(job{s.steps[j]['op']}_[{at}])"
                        add(k0, f"if {c[0]}:", "    " + t) if c else add(k0, t)
                    if x["reset"]:
                        add(k0, "if first_ == 0:", *(f"    H.fill({s.text(R.whole(b))}, {float(c)!r})" for b, c in x["reset"]))
                    if x["count"]:
                        add(k0, f"H.work_run({x['name']}_worker, H.max(1, H.min(workers, {x['count']})), {', '.join(x['use'])})")
                    else:
                        out.extend("    " * (k0 - 1) + re.sub(r"JOBS\d+", str(jobs.get(k, 1)), y).replace("[u_ % 1]", "[0]") for y in x["lines"])
        u = plus("t_", -ahead)
        add(2, f"if {f'{u} >= 0 and ' if ahead else ''}{plus('t_', lead - ahead)} < items_:")
        fetch(3, plus("t_", lead - ahead))
        add(1, "H.drain()")
        blocks = "\n\n\n".join(f"# {n} {v}: derived from the equations of {s.path.name}\n{t}" for n, (v, t) in s.source.items())
        body = s.fill_in("\n".join(out))
        return (f'"""Generated by tw_kernel/steps/queue_generate.py from {s.path.name}; plan {json.dumps(s.plan, sort_keys=True)}, order {[(s.nodes[q][0], a) for q, a in order]}.  Do not edit."""\n\n'
                "from tilelang.hexagon import language as H\n\nROW = H.layout.row_major()\n" + "".join(f"{k} = {v}\n" for k, v in sorted(s.layouts.items())) + "\n\n" + blocks + "\n\n\n" + body + "\n")


def build(path, plan, shape, arch="v81", data=None):
    g = QueueGen.__new__(QueueGen)
    k = data or R.literal(F.schedule_of(path), "KERNEL")
    g.default = dict(shape)
    for n, (a, b) in k.get("sizes", {}).items():
        if int(shape[a]) % int(shape[b]):
            raise GenError(f"{n} = {a} / {b}: {shape[a]} is not a multiple of {shape[b]}")
        g.default[n] = int(shape[a]) // int(shape[b])
    g.__init__(path, plan, arch, data)
    miss = [x for x in g.sizes if x not in g.default]
    if miss:
        raise GenError(f"the shape gives no {miss}")
    return g, g.run()


def generate(path, plan, shape, arch="v81", data=None):
    """data: the KERNEL data of a program without a file in schedules/"""
    R.choice.check_shape(path, arch, shape)
    g, text = build(path, plan, shape, arch, data)
    dim = lambda d: int(eval(d, {}, dict(g.default)))
    params = dict(entry=g.kernel.name, tensor_specs={t.name: dict(shape=[dim(d[0]) for d in t.dims], dtype=t.dtype) for t in g.tensors.values()},
                  specializations=dict({x: g.default[x] for x in g.sizes}, workers=g.workers))
    return text, params


def main():
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    m = ring.load(a[0])
    shape = m.SHAPES[int(opt("--shape", 0))]
    plan = json.loads(opt("--plan", "null")) or ring.solve(a[0], [shape])["results"][0]["pick"]
    text, params = generate(a[0], plan, shape, opt("--arch", "v81"))
    o = Path(a[1])
    o.mkdir(parents=True, exist_ok=True)
    (o / "kernel.py").write_text(text)
    (o / "params.json").write_text(json.dumps(dict(params, plan=plan), indent=1) + "\n")
    print(o / "kernel.py", plan)


if __name__ == "__main__":
    main()
