"""The code of every block of a step program (examples/<case>.py: a chain over chunks per head, solved by solve.py, stepped by generate.py) and its on-chip buffers.
The rules for calls, compositions, slices, matrix products and tile orders are those of lag_generate.py (base class); here is only what a step program does differently:
where a buffer lives, how a transfer is issued, and that the blocks are functions which generate.py calls.  What has no rule is refused (GenError).

Tool-side data, literals of schedules/<case>.py: KERNEL (tensors, workers = heads of a group, build, as in ring_generate.py) and TWO_SLOTS, the values that need a
buffer for two chunks because the plans run their writer for the next chunk before the last reader of this one (program.check() refuses a plan when one is missing).

    s = StepBlocks("examples/x.py", "v81")
    s.buffers   {name: dict(shape, dtype, layout, slot, shared, temp)} as program.py wants them        s.layouts   {name: layout expression}
    s.calls     {block: dict(call=text of the call with the fields of generate.py, work=tile counts of a matrix block)}
    s.code      {block: function}      s.derived    the code of the @block equations

Buffers   a value of the serial program: one per head of the group (and per chunk modulo 2: what a transfer inside the chunk loop writes, and TWO_SLOTS); a value inside a
          composition: one per worker
Transfer  x = X[..]: one DMA into the buffer of the head.  All transfers of a block go through the queue of one thread in order: the last ticket stands for all of them.
          A column of a tensor whose last dimension runs over the heads, x = X[c, h]: worker 0 fetches the columns of the whole group with one transfer of rows; a reader takes column h
Matrix    every product for all heads of the group, then the next product (heads are independent of each other), so that a product does not wait for the one it depends on
Last chunk what only makes values for the next chunk is not computed in the last one"""
import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lag_generate as L  # noqa: E402
import ring_generate as R  # noqa: E402
import serial_front as F  # noqa: E402
from ring_generate import GenError, Store, View  # noqa: E402


class Strips:
    """A composition with a @block of n rows (or columns) used on values with m = c n rows: the block stands for its own n rows, so the call is c calls.  Legal: row i of every
    result needs row i of the arguments only (checked on the equations).  The calls that follow and take a value made here, along an axis without a fixed length, go into the same
    loop, so that such a value is one piece long.  concat(a, b) as an argument: the pieces of a, then the pieces of b.
    run() -> (the function with one statement per call and the loop variables pieceK as indices, {id of a statement: ((turns, loops, first, last), buffers to make, part)})"""
    def __init__(s, gen, fn, args):
        s.g, s.fn, s.shape, s.n = gen, fn, {a.arg: [d[0] for d in v.dims] for a, v in zip(fn.args.args, args)}, 0

    def flat(s, body):
        """every call of a @block as a statement of its own"""
        out = []

        def lift(e):
            for k, a in enumerate(e.args):
                if isinstance(a, ast.Call) and isinstance(a.func, ast.Name) and a.func.id in s.g.P:
                    lift(a)
                    s.n += 1
                    out.append(ast.Assign([ast.Name(f"part{s.n}", ast.Store())], a, lineno=a.lineno))
                    e.args[k] = ast.Name(f"part{s.n}", ast.Load())
        import copy
        for st in body:
            st = copy.deepcopy(st)
            if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call):
                lift(st.value)
            out.append(st)
        return out

    def dims(s, e):
        """the lengths of an argument, or None (not known here)"""
        if isinstance(e, ast.Name):
            return s.shape.get(e.id)
        if isinstance(e, ast.Call) and ast.unparse(e.func) == "concat":
            d = [s.dims(a) for a in e.args]
            if any(x is None or not x[0].isdigit() or x[1:] != d[0][1:] for x in d):
                return None
            return [str(sum(int(x[0]) for x in d))] + d[0][1:]
        if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and s.shape.get(e.value.id):
            it, d, out = e.slice.elts if isinstance(e.slice, ast.Tuple) else [e.slice], s.shape[e.value.id], []
            for x, n in zip(it, d):
                if isinstance(x, ast.Slice):
                    lo, hi = ast.unparse(x.lower) if x.lower else "0", ast.unparse(x.upper) if x.upper else n
                    if not (lo.isdigit() and hi.isdigit()) and (lo, hi) != ("0", n):
                        return None
                    out.append(str(int(hi) - int(lo)) if lo.isdigit() and hi.isdigit() else n)
            return out + d[len(it):]
        return None

    def call(s, st):
        """(problem, [(argument, tensor, dimension of axis i, of axis j)]) of a statement that is one call"""
        e = st.value if isinstance(st, ast.Assign) else None
        if not (isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in s.g.P):
            return None
        p, params = s.g.P[e.func.id], [a.arg for a in s.g.defs[e.func.id][1].args.args]
        return p, [(a, p["tensors"][q], *s.axes(p["tensors"][q])) for q, a in zip(params, e.args)]

    @staticmethod
    def axes(t):
        """which dimension of a value runs along i and along j"""
        i = 0 if t.index == ("i",) else None
        j = None if t.fmt == "vec" else 1 if t.index else 0
        return (1, 0) if t.view == "T" and i == 0 else (i, j)

    def lengths(s, st):
        """{axis: length} that the arguments of a call have, None when they do not agree or are not known"""
        p, args = s.call(st)
        n = {}
        for a, t, i, j in args:
            d = s.dims(a)
            if d is None:
                return None
            for ax, k in (("i", i), ("j", j)):
                if k is not None and k < len(d) and n.setdefault(ax, d[k]) != d[k]:
                    return None
        return n

    def record(s, st, n):
        """the lengths of the results"""
        p, _ = s.call(st)
        ts = st.targets[0].elts if isinstance(st.targets[0], ast.Tuple) else [st.targets[0]]
        for x, r in zip(ts, R.derived.outputs(p)):
            t = p["tensors"][r]
            size = lambda ax: n.get(ax, p["axes"][ax][0] if ax in p["axes"] else "1")
            if isinstance(x, ast.Name):
                s.shape[x.id] = ([size("i")] if t.index == ("i",) else []) + ([size("j")] if t.fmt != "vec" else [])

    def independent(s, p, ax):
        """no result needs another row (column) than its own"""
        words = set(re.findall(r"\w+", p["eqs"]))
        return not (p["state"] or ax in words or any(w.endswith(f"_{ax}") for w in words) or {"inverse", "tril"} & words or "@" in p["eqs"])

    def cut(s, st):
        """(axis, n, c) when the block has n rows (columns) and the values c n, c > 1"""
        n = s.lengths(st)
        for ax in "ij" if n else "":
            own = s.call(st)[0]["axes"].get(ax, ("",))[0]
            if ax in n and own.isdigit() and n[ax].isdigit() and int(n[ax]) > int(own) and int(n[ax]) % int(own) == 0:
                if not s.independent(s.call(st)[0], ax):
                    s.g.no(st, f"`{ast.unparse(st)}`: the block has {own} {'rows' if ax == 'i' else 'columns'}, the values {n[ax]}, and its {'rows' if ax == 'i' else 'columns'} depend on each other")
                return ax, int(own), int(n[ax]) // int(own)
        return None

    def run(s):
        import copy
        body, new, info, at = s.flat(s.fn.body), [], {}, 0
        names = lambda e: {x.id for x in ast.walk(e) if isinstance(x, ast.Name)}
        targets = lambda st: [x for x in (st.targets[0].elts if isinstance(st.targets[0], ast.Tuple) else [st.targets[0]])]
        while at < len(body):
            st = body[at]
            c = s.cut(st) if s.call(st) else None
            if c is None:
                if s.call(st):
                    s.record(st, s.lengths(st) or {})
                elif isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name) and (d := s.dims(st.value)):
                    s.shape[st.targets[0].id] = d
                new.append(st)
                at += 1
                continue
            ax, n, turns = c
            group, along = [(st, ax)], {}                                            # along: {a value: the dimension that is cut}
            s.record(st, s.lengths(st))
            made = {x.id: s.axes(s.call(st)[0]["tensors"][r])["ij".index(ax)] for x, r in zip(targets(st), R.derived.outputs(s.call(st)[0])) if isinstance(x, ast.Name)}
            along.update({k: v for k, v in made.items() if v is not None})
            while at + len(group) < len(body):
                nx = body[at + len(group)]
                got = s.call(nx)
                hit = {("i" if along[a.id] == i else "j") for a, t, i, j in got[1] if isinstance(a, ast.Name) and a.id in along} if got else set()
                if len(hit) != 1:
                    break
                bx = hit.pop()
                own = got[0]["axes"][bx]
                if own[0].isdigit() or n % own[2] or not s.independent(got[0], bx) or any(isinstance(a, ast.Name) and a.id not in along for a, *_ in got[1]):
                    break
                s.record(nx, s.lengths(nx))
                along.update({x.id: v for x, r in zip(targets(nx), R.derived.outputs(got[0])) if isinstance(x, ast.Name) and (v := s.axes(got[0]["tensors"][r])["ij".index(bx)]) is not None})
                group.append((nx, bx))
            later = set().union(*(names(x) for x in body[at + len(group):])) | set(s.g.outs)
            joined = next((a for a, *_ in s.call(st)[1] if isinstance(a, ast.Call)), None)
            parts = [int(s.dims(a)[0]) for a in joined.args] if joined else [n * turns]
            if any(isinstance(a, ast.Call) for a, *_ in s.call(st)[1] if a is not joined) or joined and (ax != "i" or any(x % n for x in parts)):
                s.g.no(st, f"`{ast.unparse(st)}`: concat(..) has a rule for one argument, along the rows, in whole pieces of the block")
            first, make = 0, []
            for q, size in enumerate(parts):
                var = lambda total, off: dict(kind="piece", var=f"piece{n}_{total}_{off}", extent=str(total), text=f"{off} + u_ * {n}" if off else f"u_ * {n}", count=(str(n),) * 2)
                loops = {}

                def index(e, dim, whole=n * turns, off=first):
                    l = loops.setdefault((whole, off), var(whole, off))
                    return ast.Subscript(e, ast.Tuple([ast.Slice(), ast.Name(l["var"], ast.Load())], ast.Load()) if dim else ast.Name(l["var"], ast.Load()), ast.Load())
                for m, (x, bx) in enumerate(group):
                    p, args = s.call(x)
                    y = copy.deepcopy(x)
                    for k, (a, t, i, j) in enumerate(args):
                        dim = i if bx == "i" else j
                        if a is joined:
                            y.value.args[k] = index(copy.deepcopy(joined.args[q]), 0, size, 0)
                        elif dim is not None and not (isinstance(a, ast.Name) and a.id in along and a.id not in later):
                            y.value.args[k] = index(copy.deepcopy(a), dim)
                    ts = []
                    for z, r in zip(targets(y), R.derived.outputs(p)):
                        if z.id in later:
                            t = p["tensors"][r]
                            if q == 0 and z.id not in s.known(args) and z.id not in {a.arg for a in s.fn.args.args}:
                                make.append((z.id, t.dtype, [(v, v) for v in s.shape[z.id]], t.fmt == "tile"))
                            z = index(ast.Name(z.id, ast.Load()), along[z.id])
                        ts.append(z)
                    y.targets = [ast.Tuple(ts, ast.Store()) if len(ts) > 1 else ts[0]]
                    ast.fix_missing_locations(y)
                    info[id(y)] = ((size // n, loops, m == 0, m == len(group) - 1), make if q == 0 and m == 0 else [], q)
                    new.append(y)
                for y in new[-len(group):]:
                    (a, _, b, d), *mk = info[id(y)]
                    info[id(y)] = ((a, list(loops.values()), b, d), *mk)
                first += size
            at += len(group)
        fn = copy.copy(s.fn)
        fn.body = new
        return fn, info

    @staticmethod
    def known(args): return {a.id for a, *_ in args if isinstance(a, ast.Name)}


class StepBlocks(L.LagGen):
    FIELDS = dict(tid=None, b=None, g=None, sl="{lp}", start="{start}", head="{head}", hb="{hb}", n="{n}", more="{has_next}")          # parameters of a block and what generate.py puts there

    def __init__(s, path, arch, data=None, two=None):
        R.Gen.__init__(s, path, {}, arch, data)
        s.default, s.kinds, s.shared_by_group = {}, {o: "value" for c in s.p["calls"] for o in c["outs"] if o not in s.tensors}, set()
        s.phases()
        fetched = {o for c in s.item if s.defs[c["block"]][0] == "transfer" for o in c["outs"] if o not in s.tensors}
        s.two = fetched | set(two if two is not None else R.literal(F.schedule_of(path), "TWO_SLOTS"))
        s.run()

    # -- the parts of the program
    def phases(s):
        s.pre, s.item, s.post = [], [], []
        first = next((n for n, c in enumerate(s.p["calls"]) if any(l["kind"] == "chunks" for l in c["loops"])), None)
        for n, c in enumerate(s.p["calls"]):
            kinds = [l["kind"] for l in c["loops"]]
            if first is None or kinds not in (["heads"], ["heads", "chunks"]):
                raise GenError(f"{s.path}:{c['line']}: {c['block']} in the loops {kinds} has no rule in this generator: a loop each(n) and a loop steps(length, size) inside it")
            c["n"] = n
            (s.item if len(kinds) == 2 else s.pre if n < first else s.post).append(c)
        loops = {l["id"]: l for c in s.p["calls"] for l in c["loops"]}
        if len(loops) != 2:
            raise GenError(f"{s.path}: {len(loops)} loops, one over the heads and one over the chunks have a rule")
        s.heads, (s.length, chunk) = next(l["args"][0] for l in loops.values() if l["kind"] == "heads"), next(l["args"] for l in loops.values() if l["kind"] == "chunks")
        s.chunk = int(chunk)
        carried = {a for c in s.item for a, prev in c["args"] if prev}
        after = {a for c in s.post for a, _ in c["args"]} | {a for c in s.item for a, prev in c["args"] if not prev}
        s.next_only = carried - after

    def loops_of(s, c, k):
        put = dict(heads=dict(text="head", inner=s.me, count=None), chunks=dict(text="start", inner="sl", count=(str(s.chunk),) * 2))
        ext = dict(heads=s.heads, chunks=s.length)
        return [dict(kind=l["kind"], var=l["var"], extent=ext[l["kind"]], **put[l["kind"]]) for l in c["loops"]]

    # -- buffers
    def lead(s, st):
        if st.kind == "value":
            return ["g"] + ["sl"] * (st.name in s.two) + ([] if st.name in s.shared_by_group else [s.me])
        return ["tid"] if st.kind == "temp" else []

    def leading(s, st, plan=None):
        return ["G"] + ["2"] * (st.name in s.two) + ([] if st.name in s.shared_by_group else ["GROUP"]) if st.kind == "value" else ["GROUP"] if st.kind == "temp" else []

    def fresh(s, node, name, dtype, dims, scope, tile=False):
        if s.kinds.get(name) is None or name not in s.outs:
            st = s.temp(name, dtype, dims)
            st.tile = tile
            return R.whole(st, scope)
        if name in s.made:
            s.no(node, f"{name} gets two different buffers in one block")
        s.made.add(name)
        old = s.buf.get(name)
        if old is None:
            s.buf[name] = old = Store(name, dtype, dims, "value")
            old.tile = tile
            s.stores.append(old)
        elif [d[0] for d in old.dims] != [d[0] for d in dims] or dtype is not None and old.dtype != dtype:
            s.no(node, f"{name} has two shapes")
        return s.use(name)

    def temp(s, name, dtype, dims):
        """values inside blocks: one worker runs one block at a time, so blocks share a buffer of the same kind and size"""
        n = sum(1 for x in s.inside if x[:2] == (dtype, tuple(dims)))
        key = (dtype, tuple(dims), n)
        s.inside.append(key)
        if dtype is None or key not in s.pool:
            st = super().temp("in_" + name, dtype, dims)
            if dtype is None:
                return st
            s.pool[key] = st
        return s.pool[key]

    def use(s, name):
        st = s.buf[name]
        if name in s.shared_by_group:
            return View(st, [("run", "0", st.dims[0]), ("at", s.me)])
        return R.whole(st)

    def pad(s, node, name, q, v, grain, fill):
        """a block of whole tiles (its columns are a number, a multiple of 32) loads 32 columns at a time and uses nothing behind them"""
        j = s.P[name]["axes"]["j"]
        if not (j[0].isdigit() and int(j[0]) % 32 == 0 and v.dims[-1][0] == j[0] and fill is None):
            super().pad(node, name, q, v, grain, fill)

    # -- transfers
    def near(s, node, v, scope):
        if v.st.kind == "tensor":
            s.no(node, f"`{ast.unparse(node)}` reads the tensor {v.st.name[:-4]} in a vector block: a step program fetches it in a @transfer block")
        return v

    def join(s, st): pass

    def fetch(s, node, v, scope, name):
        s.read.append((v.st.name, node))
        if name not in s.outs or s.engine != "transfer":
            s.no(node, f"`{ast.unparse(node)}`: a slice of a tensor becomes a value of the serial program in a @transfer block")
        column = len(v.idx) == 2 and v.idx[0][0] == "run" and v.idx[1] == ("at", "head") and v.st.dims[1][0] == s.heads
        s.group_fetch.append(column)
        if not column:
            new = s.fresh(node, name, v.st.dtype, v.dims, scope)
            s.emit(f"last = H.dma_submit({s.move(node, new, v)})")
            return new
        s.shared_by_group.add(name)
        first, (n, _), width, size = v.idx[0][1], v.idx[0][2], v.st.dims[1][0], 4 if v.st.dtype == "float32" else 2
        s.made.add(name)
        if name not in s.buf:
            s.buf[name] = st = Store(name, v.st.dtype, [(n, n), ("GROUP", "GROUP")], "value")
            s.stores.append(st)
        at = "g * 2 + sl" if name in s.two else "g"
        s.emit(f"last = H.dma_submit(dst=b.{name}[{', '.join(s.lead(s.buf[name]))}], src={v.st.name}[{first}:{first} + {n}, hb:hb + n], src_offset=({first} * {width} + hb) * {size}, "
               f"dst_offset=({at}) * {n} * GROUP * {size}, rows={n}, row_elements=n, src_stride={width} * {size}, dst_stride=GROUP * {size})")
        return s.use(name)

    def copy(s, node, to, v):
        if v.st.kind != "value" or s.engine != "transfer":
            s.no(node, f"`{ast.unparse(node)}`: a tensor gets a value of the serial program in a @transfer block")
        if v.st.tile:
            s.no(node, f"`{ast.unparse(node)}` stores tiles")
        s.written.add(to.st.name)
        s.emit(f"last = H.dma_submit({s.move(node, to, v)})")

    def constant(s, e): return None

    # -- calls
    def element(s, v, dtype, node, scope):
        s.no(node, "one element of a buffer as an argument has no rule in this generator")

    def call(s, node, name, args, outs, loops, scope):
        """also a block that takes one column of a matrix, Vec[.., i, h]: the matrix and the number of the column"""
        p, params = s.P[name], [a.arg for a in s.defs[name][1].args.args]
        put = {}
        for q, v in zip(params, args):
            t = p["tensors"][q]
            if t.fmt == "vec" and len(t.index) == 2 and t.index[0] == "i":
                if len(v.idx) < 2 or v.idx[-1][0] != "at" or v.idx[-2][0] != "run" or len(v.dims) != 1:
                    s.no(node, f"{name}: {q} is one column of a matrix, the value is {len(v.dims)}-dimensional and contiguous")
                put[q] = v
        if not put:
            return super().call(node, name, args, outs, loops, scope)
        if len(put) > 1:
            s.no(node, f"{name}: columns of two matrices")
        (q, v), = put.items()
        t, col = p["tensors"][q], p["tensors"][q].index[1]
        if not re.fullmatch(r"[A-Za-z_]\w*", col):
            s.no(node, f"{name}: the column {col} of {q} is no name")
        import dataclasses
        flat, sig = dataclasses.replace(t, index=("i",)), p["signature"]
        s.P[name] = dict(p, tensors=dict(p["tensors"], **{q: flat}), signature=re.sub(rf", {col}(?=[,)])", "", sig, count=1))
        s.column_of = (t.param, View(v.st, v.idx[:-1], v.scope), v.idx[-1][1], [a for a in re.search(r"def \w+\((.*)\):", sig)[1].split(", ")[2:]], col)
        try:
            return super().call(node, name, args, outs, loops, scope)
        finally:
            s.P[name], s.column_of = p, None

    column_of = None

    def invoke(s, node, name, call, got):
        if s.column_of:
            param, matrix, at, order, col = s.column_of
            rest = iter(call)
            call = [at if a == col else next(rest) for a in order]
            call = [View(matrix.st, matrix.idx, matrix.scope) if a == param else x for a, x in zip(order, call)]
        super().invoke(node, name, call, got)

    # -- strips: a block of n rows (columns) for values that have m = c n of them
    def vector(s, fn, args, outs, loops, scope):
        fn, s.strips = Strips(s, fn, args).run()
        super().vector(fn, args, outs, loops, scope)

    def pieces(s, body):
        """the statements for the base class; the buffers of values that are made piece by piece come first"""
        run = []
        for st in body:
            if id(st) not in s.strips:
                run.append(st)
                continue
            yield from R.Gen.pieces(run)
            run = []
            for name, dtype, dims, tile in s.strips[id(st)][1]:
                s.now[name] = s.fresh(st, name, dtype, dims, (), tile)
            if s.strips[id(st)][0][2]:                                               # the values inside the loop over the first part are over when the loop over the next part starts
                s.mark = len(s.inside) if s.strips[id(st)][2] == 0 else s.mark
                del s.inside[s.mark:]
            yield st, s.strips[id(st)][0]
        yield from R.Gen.pieces(run)

    def text(s, v, exact=False): return ("b." if v.st.kind != "tensor" else "") + super().text(v, exact)

    def statement(s, fn, st, outs, loops):
        before = len(s.lines)
        super().statement(fn, st, outs, loops)
        s.lines[before:] = ["    " * s.base + "if more:"] if len(s.lines) > before else []

    def block(s, c, phase):
        """the function of one block"""
        engine, fn, form = s.defs[c["block"]]
        s.engine, s.me = engine, "h" if engine == "matrix" else "tid"
        s.k, s.phase, s.base, s.deep = c["n"], phase, 1, 1
        s.lines, s.made, s.idle, s.pending, s.group_fetch, s.inside = [], set(), None, {}, [], []
        s.outs, s.around, s.scope, s.now = c["outs"], s.loops_of(c, c["n"]), (), {}
        args = []
        for (a, prev), x in zip(c["args"], c["nodes"]):
            if a not in s.tensors and a not in s.buf:
                s.no(fn, f"{c['block']}: {a} has no value here")
            if prev and a in s.two:
                s.no(fn, f"{c['block']}: prev({a}): the value of the chunk before has one buffer")
            if isinstance(x, ast.Subscript):
                s.no(fn, f"{c['block']}: a piece of {a} as an argument has no rule in this generator")
            args.append(R.whole(s.tensors[a]) if a in s.tensors else s.use(a))
        s.given = {v.st for v in args}
        work = None
        if engine == "matrix":
            if phase != "item":
                s.no(fn, f"{c['block']}: a matrix block outside the chunk loop has no rule in this generator")
            s.deep, s.work = 2, [0, 0]
            s.matrix(fn, args)
            if any("scales_" in x for x in s.lines):
                s.no(fn, f"{c['block']}: a product of a function of a product has no rule in this generator")
            s.lines, work = ["    with H.hmx_sequence():"] + s.lines, dict(tile_mul=s.work[0], tile_out=s.work[1])
        elif engine not in ("vector", "transfer"):
            s.no(fn, f"{c['block']}: a @{engine} block has no rule in this generator")
        elif form == "equations":
            s.call(fn, c["block"], args, c["outs"], s.around, ())
        else:
            s.vector(fn, args, c["outs"], s.around, ())
        if engine == "transfer":
            if len(set(s.group_fetch)) > 1:
                s.no(fn, f"{c['block']}: transfers for one head and for the whole group in one block")
            s.lines.append("    return last")
        body = "\n".join(s.lines)
        words = set(re.findall(r"\w+", body))
        tens = [t.name for t in s.tensors.values() if t.name in words]
        names = (["b", "g", "n"] if engine == "matrix" else ["tid", "b", "g"]) + [f for f in s.FIELDS if f in words and f not in ("tid", "b", "g", "n") or f == "n" and engine != "matrix" and "n" in words] + tens
        plain = lambda t: re.sub(rf"\b({'|'.join(s.tensors)})_ddr\b", r"\1", t)
        fill = lambda a: s.FIELDS.get(a) or plain(a)
        s.code[c["block"]] = plain(f"@H.inline\ndef {c['block']}({', '.join(names)}):\n{body}\n")
        s.calls[c["block"]] = dict(call=f"{c['block']}({', '.join(fill(a) for a in names)})", **({"work": work} if work else {}))

    def in_pieces(s, node, t, dims):
        """a value whose pieces are the results of matrix products, made here or in later blocks: constant slices of one dimension that cover it without a gap; no block
        between its first and its last piece reads it"""
        name, cuts, last = t.value.id, [], None
        if name not in s.outs:
            s.no(node, f"`{ast.unparse(t)}`: {name} is no value of the serial program")
        for c in s.item:
            fn = s.defs[c["block"]][1]
            mine = [x.targets[0] for x in fn.body if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Subscript) and ast.unparse(x.targets[0].value) == name]
            if name in c["outs"] and mine:
                cuts, last = cuts + mine, c["n"]
        at = [(x.slice.elts if isinstance(x.slice, ast.Tuple) else [x.slice]) for x in cuts]
        full = lambda e: isinstance(e, ast.Slice) and e.lower is e.upper is e.step is None
        const = lambda e: isinstance(e, ast.Slice) and e.step is None and isinstance(e.lower, ast.Constant) and isinstance(e.upper, ast.Constant)
        dim = [d for d in (0, 1) if all(len(x) == 2 and const(x[d]) and full(x[1 - d]) for x in at)]
        if len(dim) != 1:
            s.no(node, f"{name}: its pieces are not constant slices of one dimension")
        end = 0
        for lo, hi in sorted((x[dim[0]].lower.value, x[dim[0]].upper.value) for x in at):
            if lo != end or hi <= lo:
                s.no(node, f"{name}: its pieces leave a gap or overlap at {end}")
            end = hi
        for c in s.item:
            if s.k < c["n"] < last and any(a == name for a, _ in c["args"]) and name not in c["outs"]:
                s.no(node, f"{name}: {c['block']} reads it before all its pieces are made")
        dims[dim[0]] = (str(end),) * 2
        return s.fresh(node, name, "float16", dims, (), True)

    def product(s, node, d, a, b):
        m, k, n = (s.size(x) // 32 for x in (d.dims[0][0], a.dims[1][0], d.dims[1][0]))
        s.work[0] += m * k * n
        s.work[1] += m * n
        s.emit("for h in H.serial(n):")
        s.emit(f"    H.hmx_product(dst={s.text(d)}, lhs={s.text(a)}, rhs={s.text(b)}, scales=b.scales[0:128])")

    def run(s):
        for turn in range(3):                                                        # the sizes, orders and types that later blocks ask for are known in the last turn
            s.names, s.stores, s.read, s.used, s.written, s.numbers, s.copies, s.fetched, s.buf, s.pool, s.shared = {}, [], [], set(), set(), {}, {}, [], {}, {}, {}
            s.code, s.calls = {}, {}
            for phase, calls in (("pre", s.pre), ("item", s.item), ("post", s.post)):
                for c in calls:
                    s.block(c, phase)
        for t, st in s.read:
            if t in s.written:
                s.no(st, f"{t[:-4]} is read and written: the chunks are not independent of each other")
        idle = [n for n, t in s.tensors.items() if t.name not in s.written | {r for r, _ in s.read}]
        if idle or set(s.P) - s.used:
            raise GenError(f"{s.path}: never used: {idle + sorted(set(s.P) - s.used)}")
        s.layouts = {}
        s.buffers = {}
        for st in s.stores:
            d = dict(shape=f"({', '.join(s.room_of(st, None))})", dtype=st.dtype, layout=s.layout(st))
            if st.kind == "value" and st.name in s.two:
                d["slot"] = "chunk"
            if st.name in s.shared_by_group:
                d["shared"] = True
            if st.kind != "value":
                d["temp"] = True
            s.buffers[st.name] = d
        s.buffers["scales"] = dict(shape="(1024,)", dtype="float16", layout="ROW", temp=True)
        s.derived = [f"# {n} {v}: derived from the equations of {s.path.name}\n{t}" for n, (v, t) in s.source.items()]
        taken = {n.id for t in s.derived for n in ast.walk(ast.parse(t)) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} & ({"h", "u_", "last"} | set(s.tensors))
        if taken:
            raise GenError(f"names of the outer code that a block assigns too: {sorted(taken)}")
