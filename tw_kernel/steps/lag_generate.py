"""The whole kernel of a lag program (examples/<case>.py: a chain along prev(..); heads, chunks, windows: serial_front.loop_kinds) as HexTile source, with a plan of lag.py.
Same rules for calls, compositions and slices as ring_generate.py (its class is the base of this one); nothing is taken from a hand-written kernel, no operator name
appears here, a program without a rule is refused (GenError).

    text, params = generate("examples/x.py", plan, shape, arch)       usage: lag_generate.py <example> <out dir> [--shape N] [--arch v79|v81] [--plan json]

Tool-side data, literal KERNEL in schedules/<case>.py: tensors, workers, build, off as in ring_generate.py.

The serial program
  x = first(..)                                    outside all loops: a block whose columns (or rows) are independent of each other; the workers share them in
                                                   pieces, a piece of a tensor is fetched by DMA
  for t in each(n): ..                             the only loop, no prev(..): the item chain below with one chunk; the turns take the place of the heads
  for h in each(n): x = first(..)                  one call per head in front of the chunk loop, and behind it: a work_run over the resident heads
  [for w in steps(T):]  for c in steps(w, 64):  calls outside the loop over the heads: the window part.  Calls that wait for no other engine share a work_run, the matrix
                                                   calls of one level are one job of the matrix engine
  for c in steps(..): for h in each(n):            the item chain.  The pairs (chunk, head) of a window, counted head by head, chunk after chunk, are cut into items of
                                                   workers * hpw pairs.  Plan cut = "run": the cut does not stop at the end of a chunk; "chunk": every chunk
                                                   starts a new item, so that a head stays with its worker.  Step k runs block b of item (k - off[b]) / stride
Buffers    slot: made in an item, slots * item pairs      head: read through prev(..), one per resident head      window: made in the window part, one per turn of its
           loops; a loop that the reader does not have is a dimension of the value there      others: one per worker (one per pair of an item if a DMA stores it)
Transfers  a slice of a tensor given to a block or a name is fetched by DMA: issued in front of the blocks of the pair (into a slot or head buffer: in front of its own
           block), joined at the first use.  X[..] = x is a DMA joined at the end of the job.  A tensor read as a whole is fetched once by the calling thread
Matrix     z = x @ y, one product; a piece of a buffer by constant bounds.  The left factor needs its tiles row by row, the right one column by column; a value that is used
           in both ways is made twice
           z = x @ relu(y @ w): a column of z needs the same column of w only; more than 1024 columns are done in strips of 1024
Last chunk what only makes values for the next chunk is not computed in the last one"""
import ast
import json
import math
import re
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import lag  # noqa: E402
import ring_generate as R  # noqa: E402
import serial_front as F  # noqa: E402
from common import WAIT  # noqa: E402
from ring_generate import GenError, Store, View  # noqa: E402

LONG = 300                  # a block with more lines than this becomes a C function of its own (own register allocation)
STACK = 65536               # bytes of register candidates of a function (HexTile stack_budget); the frame itself is checked after compiling
DONE, STOPPED, WORKER = 32, 64, 96                # sync = team: the cells, one cache line each: steps the matrix job has done, stop, steps of every worker


class LagGen(R.Gen):
    def __init__(s, path, plan, arch, data=None):
        super().__init__(path, plan, arch, data)
        if "H" in s.sizes:
            raise GenError("KERNEL: no size can be called H, the generated code uses that name")
        s.kinds = F.buffer_kinds(s.p)
        s.phases()
        for c in s.win:                                                              # values that stay in the window part
            s.kinds.update({o: "window" for o in c["outs"] if o not in s.tensors and o not in s.kinds})

    # -- the parts of the program
    def phases(s):
        s.once, s.pre, s.win, s.item, s.post = [], [], [], [], []
        flat = all(c["flat"] for c in s.p["calls"])
        chunk = ("1", 1) if flat else None                                          # no chunk loop: one chunk, the turns of the only loop are its heads
        for n, c in enumerate(s.p["calls"]):
            kinds = [l["kind"] for l in c["loops"]]
            where = [k for k in kinds if k != "windows"]
            if not kinds and not (s.pre or s.win or s.item):
                s.once.append(c)
            elif flat and kinds == ["heads"]:
                s.item.append(c)
            elif where == ["heads"] and kinds == where:
                (s.post if s.item else s.pre).append(c)
            elif where == ["chunks", "heads"]:
                s.item.append(c)
            elif where[:1] == ["chunks"] and set(where[1:]) <= {"each"} and kinds[0] == "windows" and not s.item:
                s.win.append(c)
            else:
                raise GenError(f"{s.path}:{c['line']}: {c['block']} in the loops {kinds} has no rule in this generator")
            c["n"] = n
            for l in c["loops"]:
                if l["kind"] == "windows":
                    s.length = l["args"][0]
                if l["kind"] == "chunks":
                    a = l["args"][0]
                    outer = next((w for w in c["loops"] if w["kind"] == "windows"), None)
                    if outer and a != outer["var"]:
                        raise GenError(f"{s.path}:{c['line']}: steps({a}, ..) in a loop over the pieces {outer['var']}")
                    this = (outer["args"][0] if outer else a, int(l["args"][1]))
                    if chunk not in (None, this):
                        raise GenError(f"{s.path}:{c['line']}: two chunk loops of different lengths")
                    chunk = this
        if not s.item:
            raise GenError(f"{s.path}: no loop steps(length, size) with a loop each(n) inside that has a prev(..), and no single loop each(n) with a @matrix block")
        s.length, s.chunk = chunk
        s.heads = next(l["args"][0] for l in s.item[0]["loops"] if l["kind"] == "heads")
        for c in s.pre + s.item + s.post:
            if next(l["args"][0] for l in c["loops"] if l["kind"] == "heads") != s.heads:
                raise GenError(f"{s.path}:{c['line']}: two head loops of different lengths")
        for c in s.p["calls"]:
            for a, prev in c["args"]:
                if a in s.kinds and prev and c not in s.item:
                    raise GenError(f"{s.path}:{c['line']}: prev({a}) outside the item loop")
        carried = {a for a, k in s.kinds.items() if k == "head"}
        for c in s.item:                                                             # a carried value read without prev() is the one of this chunk
            for a, prev in c["args"]:
                if a in carried and not prev and not any(a in x["outs"] for x in s.item[:s.item.index(c)]):
                    raise GenError(f"{s.path}:{c['line']}: {a} is read before this chunk makes it: write prev({a})")
        after = {a for c in s.post for a, _ in c["args"]} | {a for c in s.item for a, prev in c["args"] if not prev}
        s.next_only = carried - after

    def loops_of(s, c, k):
        """the loops around a call as the index rules want them: text = place in a tensor, inner = place in a buffer"""
        out = []
        for l in c["loops"]:
            v, a = l["var"], l["args"]
            if l["kind"] == "heads":
                out.append(dict(kind="heads", var=v, extent=a[0], text=f"base_ + h{k}_", inner=f"h{k}_", count=None))
            elif l["kind"] == "chunks":
                out.append(dict(kind="chunks", var=v, extent=s.length, text=f"t{k}_", inner=f"c{k}_", count=(str(s.chunk),) * 2))
            elif l["kind"] == "each":
                if not (a[0].isdigit() or a[0] in s.sizes) or len(a) != 1:
                    raise GenError(f"{s.path}:{c['line']}: each({', '.join(a)}): not a size of the kernel")
                out.append(dict(kind="each", var=v, extent=a[0], text=f"{v}{k}_", inner=f"{v}{k}_", count=None))
        return out

    # -- buffers
    def at(s, st): return s.attr.setdefault(st.name, dict(lanes=1, fill=False, slots=False, rows=1, orders=set(), each=False))

    def lead(s, st):
        return {"slot": [f"s{s.k}_", "j_"], "head": [f"h{s.k}_"], "temp": ["j_" if s.at(st)["each"] else "tid"]}.get(st.kind, [])

    def leading(s, st, plan):
        """the numbers of buffers in front of the dimensions"""
        pairs = plan["team"] * plan["hpw"]
        return {"slot": [plan["slots"], pairs], "head": [plan["resident"]], "temp": [pairs if s.at(st)["each"] else s.workers]}.get(st.kind, [])

    def temp(s, name, dtype, dims):
        if name in s.kinds:                                               # the buffer of a value of the serial program has that name
            s.names.setdefault(name + "_buf", 1)
        return super().temp(name, dtype, dims)

    def scratch(s, node, name, dims, scope):
        """memory that a block uses while it runs: one per worker for all calls"""
        k = tuple(dims)
        if k not in s.shared:
            s.shared[k] = s.temp(name, "float32", dims)
        return R.whole(s.shared[k], scope)

    def fresh(s, node, name, dtype, dims, scope, tile=False):
        kind = s.kinds.get(name) if name in s.outs else None
        if kind is None:
            st = s.temp(name, dtype, dims)
            st.tile = tile
            return R.whole(st, scope)
        if name in s.made:
            s.no(node, f"{name} gets two different buffers in one block")
        s.made.add(name)
        lead = [(l["extent"] if l["kind"] == "each" else "window_",) * 2 for l in s.around] if kind == "window" else []
        old = s.buf.get(name)
        if old is None:
            s.buf[name] = old = Store(name + "_buf", dtype, lead + dims, kind)
            old.loops, old.tile, old.vars = len(lead), tile, [l["var"] for l in s.around] if lead else []
            s.stores.append(old)
        elif [d[0] for d in old.dims] != [d[0] for d in lead + dims] or (dtype is not None and old.dtype != dtype):
            s.no(node, f"{name} has two shapes")
        return s.use(name)

    def use(s, name):
        """a buffer of the serial program as the present call sees it"""
        st = s.buf[name]
        mine = {l["var"]: l["inner"] for l in s.around}
        idx = [("at", mine[v]) if v in mine else ("run", "0", d) for v, d in zip(getattr(st, "vars", []), st.dims)]
        return View(st, idx + [("run", "0", d) for d in st.dims[st.loops:]])

    def pad(s, node, name, q, v, grain, fill):
        n, own = v.dims[-1][0], 32 if v.st.tile else s.LANES_OF(v.st.dtype)
        grain = max(grain, own)
        if n.isdigit() and int(n) % grain == 0:
            return
        if v.st.kind == "tensor" or v.idx[-1][1] != "0" or v.st.dims[-1][0] != n:
            s.no(node, f"{name}: {q} has {n} columns and the block reads up to a multiple of {grain}: only a buffer of the kernel has room for that")
        if fill is not None and v.st not in s.fetched:
            s.no(node, f"{name}: the columns of {q} behind the length must hold {fill}: only a fetched buffer does")
        a = s.at(v.st)
        a["lanes"] = max(a["lanes"], grain)
        a["fill"] |= fill is not None

    def tiles(s, d, grain=1):
        """also a size of the kernel that is a whole number of tiles in this shape; one row: the first one of a tile, nobody reads the others"""
        n = s.size(d[0])
        return "32" if d[0] == "1" else d[1] if n and n % max(32, grain) == 0 else None

    def size(s, t): return int(t) if t.isdigit() else int(s.default[t]) if t in s.sizes else s.PIECE if t == f"m{s.k}_" else None

    LANES_OF = staticmethod(lambda dtype: 64 if dtype == "float16" else 32)

    # -- transfers
    def near(s, node, v, scope):
        if v.st.kind == "tensor":
            v = s.fetch(node, v, scope, None)
            v.own = True
        s.join(v.st)
        return v

    def join(s, st):
        if st in s.pending:
            s.emit(f"H.wait_dma(in{s.k}_[{s.pending.pop(st)}])")

    def fetch(s, node, v, scope, name):
        s.read.append((v.st.name, node))
        if all(x[0] == "run" and x[1] == "0" and x[2] == d for x, d in zip(v.idx, v.st.dims)):          # the whole tensor
            if name in s.kinds and name in s.outs:
                s.no(node, f"{name} is a whole tensor")
            old = s.whole_of.get(v.st.name)
            if old is None:
                s.whole_of[v.st.name] = old = Store(v.st.name[:-4] + "_buf", v.st.dtype, v.st.dims, "main")
                s.stores.append(old)
                s.main.append((old, f"{s.text(R.whole(old), True)}, {s.text(v, True)}"))
                s.fetched.append(old)
            return R.whole(old, scope)
        new = s.fresh(node, name or v.st.name[:-4], v.st.dtype, v.dims, scope)
        q = s.nfetch
        s.nfetch += 1
        s.fetched.append(new.st)
        line = f"in{s.k}_[{q}] = H.dma_submit({s.move(node, new, v)})"
        (s.early if new.st.kind == "temp" else s.first).append(line)
        s.pending[new.st] = q
        return new

    def move(s, node, to, v):
        """dst, src of a transfer; a column of a tensor goes element by element"""
        runs = [n for n, x in enumerate(v.idx) if x[0] == "run"]
        if not runs:
            s.no(node, f"one element of {v.st.name[:-4]} is no transfer")
        if runs[-1] == len(v.idx) - 1:
            return f"dst={s.text(to, True)}, src={s.text(v, True)}"
        if len(v.idx) != 2 or runs != [0] or v.st.kind != "tensor":
            s.no(node, f"`{ast.unparse(node)}`: a transfer of a slice with gaps has no rule, only a column of a matrix")
        n, size, (_, col), first = v.dims[0][0], 4 if v.st.dtype == "float32" else 2, v.idx[1], v.idx[0][1]
        room = s.shape(to.st)[-1]
        lead, sizes = s.lead(to.st), s.leading(to.st, s.plan)
        at = "0"
        for x, m in zip(lead, sizes):
            at = x if at == "0" else f"({at}) * {m} + {x}"
        return (f"dst={s.text(to, True)}.reshape({n}, 1), src={v.st.name}[{first}:{first} + {n}, {col}:{col} + 1], src_offset=({first} * {v.st.dims[1][0]} + {col}) * {size}, "
                f"dst_offset=({at}) * {int(room) * size}, rows={n}, row_elements=1, src_stride={v.st.dims[1][0]} * {size}, dst_stride={size}")

    def name(s, node, name, v, scope):
        if v.st.kind == "tensor":
            v = s.fetch(node, v, scope, name)
        if name in s.outs and s.buf.get(name) is not v.st:
            s.no(node, f"{name} is a value of the serial program: it must be a buffer of its own, not a piece or a second name of another one")
        return v

    def copy(s, node, to, v):
        s.join(v.st)
        if v.st.kind == "tensor":
            s.no(node, f"`{ast.unparse(node)}` copies a tensor to a tensor")
        s.written.add(to.st.name)
        if v.st.kind == "temp" and s.phase == "item":
            s.at(v.st)["each"] = True
        if v.st.tile:
            s.no(node, f"`{ast.unparse(node)}` stores tiles")
        q = s.nstore
        s.nstore += 1
        s.emit(f"out{s.k}_[{'q_ * %d + ' % s.count if s.phase == 'item' else ''}{q}] = H.dma_submit({s.move(node, to, v)})")
        if v.st.kind != "temp" or s.phase != "item":
            s.behind.append(f"H.wait_dma(out{s.k}_[{'q_ * %d + ' % s.count if s.phase == 'item' else ''}{q}])")
        else:
            s.late.append(q)

    def constant(s, e):
        ok = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.operator, ast.unaryop, ast.Load)
        if not all(isinstance(x, ok) or isinstance(x, ast.Call) and ast.unparse(x.func) == "sqrt" or isinstance(x, ast.Name) and x.id == "sqrt" for x in ast.walk(e)):
            return None
        x = float(eval(compile(ast.Expression(e), "constant", "eval"), {"sqrt": math.sqrt, "__builtins__": {}}))
        if x not in s.numbers:
            s.numbers[x] = st = Store(f"number{len(s.numbers)}_", "float32", [("1", "1")], "const")
            s.at(st)["lanes"] = 32
            s.stores.append(st)
        return R.whole(s.numbers[x])

    # -- calls
    def invoke(s, node, name, call, got):
        fn, body = re.search(r"def (\w+)", s.source[name][1])[1], s.source[name][1]
        args = lambda put: ", ".join(x if isinstance(x, str) else s.text(put.get(id(x), x)) for x in call)
        lines = [f"{fn}(0, 1, {args({})})"]
        both = [v for v in got if s.at(v.st)["orders"] == {"row", "column"}]
        if both:
            if any(x is v for v in got for x in call if not isinstance(x, str) and v.st in s.given):
                s.no(node, f"{name} updates a buffer in place and its result is needed in two orders of the tiles")
            lines.append(f"{fn}(0, 1, {args({id(v): s.second(v) for v in both})})")
        for x in lines:
            if len(body.splitlines()) > LONG:
                s.emit("with H.outline():")
                x = "    " + x
            s.emit(x)

    def second(s, v):
        """the copy of a value with the other order of the tiles"""
        if v.st not in s.copies:
            s.copies[v.st] = st = Store(v.st.name + "_c", v.st.dtype, v.st.dims, v.st.kind)
            st.tile, st.loops = True, v.st.loops
            s.at(st)["orders"] = {"column"}
            s.stores.append(st)
        return View(s.copies[v.st], v.idx, v.scope)

    def statement(s, fn, st, outs, loops):
        """what only makes a value for the next chunk is not computed in the last chunk"""
        s.deep = s.base
        if s.phase != "item" or st is None:
            return
        if s.idle is None:
            names = lambda e, c: {x.id for x in ast.walk(e) if isinstance(x, ast.Name) and isinstance(x.ctx, c)}
            live, s.idle = set(outs) - s.next_only, set()                    # by the text: a run of pieces is a new statement
            for x in reversed(fn.body):
                t = x.targets[0]
                holds = names(t, ast.Store) | {y.value.id for y in ast.walk(t) if isinstance(y, ast.Subscript) and isinstance(y.value, ast.Name)}
                if holds & live:
                    live |= names(x.value, ast.Load)
                elif holds & s.next_only or holds & s.feeds(fn, x, s.next_only):
                    s.idle.add(ast.unparse(x))
        if ast.unparse(st) in s.idle:
            for b in list(s.pending):
                s.join(b)
            s.emit(f"if from_ + c{s.k}_ + 1 < {s.length} // {s.chunk}:")
            s.deep = s.base + 1

    @staticmethod
    def feeds(fn, st, last):
        """the names behind st that go into the values `last`"""
        need = set(last)
        for x in reversed(fn.body):
            if x is st:
                return need
            if {y.id for y in ast.walk(x.targets[0]) if isinstance(y, ast.Name)} & need:
                need |= {y.id for y in ast.walk(x.value) if isinstance(y, ast.Name)}
        return need

    def block(s, c, phase, deep):
        """the code of one call: (fetches that may go first, code)"""
        s.k, s.phase, s.base, s.deep = c["n"], phase, deep, deep
        s.lines, s.early, s.first, s.pending, s.behind, s.late, s.made, s.idle = [], [], [], {}, [], [], set(), None
        s.outs, s.around, s.scope, s.nfetch, s.nstore = c["outs"], s.loops_of(c, s.k), (), 0, 0
        s.count = s.stores_of.get(s.k, 1)
        engine, fn, form = s.defs[c["block"]]
        if phase == "once" and (engine, form) != ("vector", "equations"):
            s.no(fn, f"{c['block']}: outside all loops only a @block has a rule")
        args = []
        for (a, _), x in zip(c["args"], c["nodes"]):
            if a not in s.tensors and a not in s.buf:
                s.no(fn, f"{c['block']}: {a} has no value here")
            v = R.whole(s.tensors[a]) if a in s.tensors else s.use(a)
            args.append(s.sub(v, x, s.around, ()) if isinstance(x, ast.Subscript) else v)
        s.given = {v.st for v in args}
        if engine == "matrix":
            if phase not in ("window", "item"):
                s.no(fn, f"{c['block']}: a matrix block outside the chunk loop has no rule in this generator")
            s.matrix(fn, args)
            return [], s.lines
        if engine not in ("vector", "transfer"):
            s.no(fn, f"{c['block']}: a @{engine} block has no rule in this generator")
        s.now = {}
        if phase == "once":
            s.shared_out(fn, c, args)
        elif form == "equations":
            got = s.call(fn, c["block"], args, c["outs"], s.around, ())
            for o, v in zip(c["outs"], got):
                if o in s.tensors:
                    s.copy(fn, s.place(fn, o, v.dims, s.around), v)
        else:
            s.vector(fn, args, c["outs"], s.around, ())
        s.deep = s.base
        for st in list(s.pending):
            s.join(st)
        for x in s.behind:
            s.emit(x)
        s.stores_of[s.k], s.fetches_of[s.k] = s.nstore, s.nfetch
        s.waits[s.k] = s.late
        pre = "    " * deep
        return [pre + x for x in s.early], [pre + x for x in s.first] + s.lines

    STRIP = 1024                                                                    # columns of the inner product of z = x @ f(y @ w) that are made at a time
    PIECE = 128                                                                     # rows or columns of a piece of a block outside the loops

    def shared_out(s, fn, c, args):
        """a block outside the loops in pieces of its long axis"""
        p, name = s.P[c["block"]], c["block"]
        words = set(re.findall(r"\w+", p["eqs"]))
        for ax in "ji":
            q = p["axes"].get(ax)
            carry = [t for t in p["tensors"].values() if ax == "i" and t.index not in (("i",),) or ax == "j" and t.fmt not in ("row", "tile")]
            if q and q[0] and not q[0].isdigit() and s.PIECE % q[2] == 0 and not carry and not p["state"] and not {ax} & words and not {w for w in words if re.fullmatch(rf"\w+_{ax}", w)}:
                break
        else:
            s.no(fn, f"{name}: no axis of a named length whose elements are independent of each other")
        T, params = p["tensors"], [a.arg for a in fn.args.args]
        long = lambda a, t: ("ij".index(a)) ^ (t.view == "T")                      # the dimension of an argument that axis a runs along
        n = {v.dims[long(ax, T[q])][0] for q, v in zip(params, args)}
        if len(n) != 1:
            s.no(fn, f"{name}: the long axis has the lengths {sorted(n)}")
        n = n.pop()
        first, run = f"g{s.k}_", (f"m{s.k}_", str(s.PIECE))
        def cut(v, k):
            idx = list(v.idx)
            idx[k] = ("run", first, run)
            return View(v.st, idx, v.scope)
        results, outs = R.derived.outputs(p), []
        val = lambda a: p["axes"][a][0] if p["axes"][a][0].isdigit() else next(v.dims[long(a, T[q])][0] for q, v in zip(params, args))
        for o, q in zip(c["outs"], results):
            if o in s.tensors or T[q].fmt not in ("row", "tile") or T[q].view:
                s.no(fn, f"{name}: the result {o} has no rule outside the loops")
            d = [(val(a),) * 2 for a in "ij"]
            if T[q].fmt == "tile" and not all(s.tiles(x) for x in d):
                s.no(fn, f"{name}: the tiles {o} are {d[0][0]} x {d[1][0]}")
            outs.append(cut(s.fresh(fn, o, T[q].dtype, d, (), T[q].fmt == "tile"), long(ax, T[q])))
        s.turns_of[s.k] = f"H.ceildiv({n}, {s.PIECE})", [f"{first} = y_ * {s.PIECE}", f"{run[0]} = H.min({n} - {first}, {s.PIECE})"]
        s.call(fn, name, [cut(v, long(ax, T[q])) for q, v in zip(params, args)], outs, s.around, ())

    def matrix(s, fn, args):
        now = dict(zip([a.arg for a in fn.args.args], args))

        def factor(e, axis):
            v = now.get(e.value.id if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) else getattr(e, "id", None))
            if v is None:
                s.no(e, f"`{ast.unparse(e)}` is not a value or a piece of a value")
            v = s.sub(v, e, s.around, ()) if isinstance(e, ast.Subscript) else v
            tile(e, v)
            if s.size(v.dims[axis][0]) > 32:
                s.at(v.st)["orders"].add("row" if axis else "column")
                if not axis and "row" in s.at(v.st)["orders"]:
                    v = s.second(v)
            return v

        def tile(e, v):
            if v.st.dtype != "float16" or not v.st.tile or len(v.dims) != 2 or not all(s.tiles(d) for d in v.dims):
                s.no(e, f"`{ast.unparse(e)}`: a product takes and gives float16 tiles, whole ones")

        def strips(st, e, chain):
            """z = x @ f(y @ w), f = relu or nothing"""
            y, w = factor(chain.left, 1), factor(chain.right, 0)
            x, t = factor(e.left, 1), st.targets[0]
            (a, b), (c, n) = y.dims, w.dims
            if b[0] != c[0] or x.dims[1][0] != a[0] or not isinstance(t, ast.Name):
                s.no(st, f"`{ast.unparse(st)}`: {x.dims[0][0]} x {x.dims[1][0]} @ ({a[0]} x {b[0]} @ {c[0]} x {n[0]})")
            wide = min(s.STRIP, s.size(n[0]))
            part = s.temp("strip", "float16", [a, (str(wide),) * 2])
            part.kind, part.tile = "main", True
            s.at(part)["orders"].add("column" if s.size(a[0]) > 32 else "row")
            now[t.id] = d = now[t.id] if t.id in now else s.fresh(st, t.id, "float16", [x.dims[0], n], (), True)
            tile(t, d)
            if [q[0] for q in d.dims] != [x.dims[0][0], n[0]] or d.st in (x.st, y.st, w.st) or d.st in s.copies or part in s.copies:
                s.no(st, f"`{ast.unparse(st)}`: the result is {x.dims[0][0]} x {n[0]}, in one order of the tiles and another buffer than its factors")
            f = ', store="relu"' if chain is not e.right else ""

            def two(first, m):
                run = lambda v: View(v.st, v.idx[:-1] + [("run", first, (m, "-"))], v.scope)
                p = View(part, [("run", "0", a), ("run", "0", (m, "-"))])
                s.emit(f"H.hmx_product(dst={s.text(p)}, lhs={s.text(y)}, rhs={s.text(run(w))}, scales=scales_[0:128]{f})")
                s.emit(f"H.hmx_product(dst={s.text(run(d))}, lhs={s.text(x)}, rhs={s.text(p)}, scales=scales_[0:128])")
            many, rest = divmod(s.size(n[0]), wide)
            s.emit(f"for g_ in H.serial({many}):")
            s.deep += 1
            two(f"g_ * {wide}", str(wide))
            s.deep -= 1
            if rest:
                two(str(many * wide), str(rest))
        for st in fn.body:
            e = st.value if isinstance(st, ast.Assign) and len(st.targets) == 1 else None
            if e is not None and s.combined(st, e, factor, tile, now):
                continue
            y = e.right if isinstance(e, ast.BinOp) and isinstance(e.op, ast.MatMult) else None
            y = y.args[0] if isinstance(y, ast.Call) and ast.unparse(y.func) == "relu" and len(y.args) == 1 else y
            if isinstance(y, ast.BinOp) and isinstance(y.op, ast.MatMult):
                strips(st, e, y)
                continue
            if not (isinstance(e, ast.BinOp) and isinstance(e.op, ast.MatMult)):
                s.no(st, f"`{ast.unparse(st)}`: a matrix block has the form z = x @ y or z = x @ relu(y @ w)")
            a, b, t = factor(e.left, 1), factor(e.right, 0), st.targets[0]
            (m, k), (k2, n) = [d[0] for d in a.dims], [d[0] for d in b.dims]
            if k != k2:
                s.no(st, f"`{ast.unparse(st)}`: {m} x {k} @ {k2} x {n}")
            if isinstance(t, ast.Name):
                now[t.id] = d = now[t.id] if t.id in now and [x[0] for x in now[t.id].dims] == [m, n] else s.fresh(st, t.id, "float16", [a.dims[0], b.dims[1]], (), True)
            else:
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id not in now:
                    now[t.value.id] = s.in_pieces(st, t, [a.dims[0], b.dims[1]])
                d = factor(t, 0)
                s.at(d.st)["orders"].discard("column") if d.st not in s.copies else None
            tile(t, d)
            if [x[0] for x in d.dims] != [m, n] or d.st in (a.st, b.st):
                s.no(st, f"`{ast.unparse(st)}`: the result is {m} x {n} and another buffer than its factors")
            if d.st in s.copies:
                s.no(st, f"`{ast.unparse(st)}`: a product whose result is needed in two orders of the tiles")
            s.product(st, d, a, b)

    def in_pieces(s, node, t, dims):
        """the buffer of a value that is written piece by piece, at its first piece"""
        s.no(node, f"`{ast.unparse(t)}`: {t.value.id} is not a value here")

    def product(s, node, d, a, b): s.emit(f"H.hmx_product(dst={s.text(d)}, lhs={s.text(a)}, rhs={s.text(b)}, scales=scales_[0:128])")

    def combined(s, st, e, factor, tile, now): return False                      # another rule for the statement (queue_generate.py)

    # -- the program
    def run(s):
        P = s.plan
        if lag.missing(P):
            raise GenError(lag.missing(P))
        s.stores_of, s.fetches_of, s.waits = {}, {}, {}
        for x in ("hpw", "slots", "team", "stride", "window", "resident"):
            if not (isinstance(P.get(x), int) and P[x] > 0):
                raise GenError(f"the plan has no {x}")
        for turn in range(3):
            s.names, s.stores, s.main, s.read, s.used, s.written = {}, [], [], [], set(), set()
            s.turns_of = {}
            s.buf, s.whole_of, s.numbers, s.copies, s.fetched, s.code, s.shared = {}, {}, {}, {}, [], {}, {}
            for phase, calls, deep in (("once", s.once, 2), ("pre", s.pre, 2), ("window", s.win, 3), ("item", s.item, 3), ("post", s.post, 2)):
                for c in calls:
                    s.code[c["n"]] = s.block(c, phase, deep)
        for t, st in s.read:
            if t in s.written:
                s.no(st, f"{t[:-4]} is read and written: the items are not independent of each other")
        idle = [n for n, t in s.tensors.items() if t.name not in s.written | {r for r, _ in s.read}]
        if idle or set(s.P) - s.used:
            raise GenError(f"{s.path}: never used: {idle + sorted(set(s.P) - s.used)}")
        text = s.kernel_text()
        stored = lambda tree: {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        own = set().union(*(stored(ast.parse(t)) for _, t in s.source.values()))
        outer = [f for f in ast.parse(text).body if isinstance(f, ast.FunctionDef) and not any(f.name == re.search(r"def (\w+)", t)[1] for _, t in s.source.values())]
        both = own & (set().union(*(stored(f) for f in outer)) | set(s.sizes) | {b.name for b in s.stores} | {t.name for t in s.tensors.values()} | {"workers", "tid", "nworkers"})
        if both:
            raise GenError(f"names of the outer code that a block assigns too: {sorted(both)}")
        return text

    def levels(s):
        """the window calls in groups: a call goes one group behind a producer on another engine or in other loops"""
        at, groups = {}, {}
        for c in s.win:
            eng, ids = s.defs[c["block"]][0], [l["id"] for l in c["loops"]]
            n = 0
            for x in s.win[:s.win.index(c)]:
                if {a for a, _ in c["args"]} & set(x["outs"]):
                    same = s.defs[x["block"]][0] == eng == "vector" and [l["id"] for l in x["loops"]] == ids
                    n = max(n, at[x["n"]] + (not same))
            while n in groups and groups[n][0] != eng:
                n += 1
            at[c["n"]] = n
            groups.setdefault(n, (eng, []))[1].append(c)
        return [groups[n] for n in sorted(groups)]

    def order_of(s, st):
        o = s.at(st)["orders"]
        return "column" if o == {"column"} else "row"

    def layout(s, st):
        if not st.tile:
            return "ROW"
        o = s.order_of(st)
        if not all(d[0].isdigit() and int(d[0]) % 32 == 0 for d in st.dims[-2:]):
            s.layouts[f"{o.upper()}_TILES"] = f'H.layout.tile32(zip=2, tile_order="{o}")'
            return f"{o.upper()}_TILES"
        r, c = int(st.dims[-2][0]), int(st.dims[-1][0])
        s.layouts[f"{o.upper()}_{r}_{c}"] = (f'H.layout.physical_tile32(zip=2, tile_order="{o}", byte_row_stride={c * 64 if o == "row" else 2048}, '
                                             f'byte_column_stride={2048 if o == "row" else r * 64}, slot_plane_stride={r * c * 2}, slot_bytes={r * c * 2})')
        return f"{o.upper()}_{r}_{c}"

    def room_of(s, st, plan): return [str(x) for x in s.leading(st, plan)] + s.shape(st)

    def footprint(s, shape, plan):
        """bytes of the on-chip buffers for a plan (after run())"""
        env = dict(shape, window_=plan["window"], H=type("H", (), dict(align_up=staticmethod(lambda a, b: -(-a // b) * b))))
        return 2048 + sum(math.prod(eval(d, {}, env) for d in s.room_of(st, plan)) * (4 if st.dtype == "float32" else 2) for st in s.stores)

    def kernel_text(s):
        P, out = s.plan, []
        add = lambda k, *t: out.extend("    " * k + x for x in t)
        W, HPW, SL, ST, C = s.workers, P["hpw"], P["slots"], P["stride"], s.chunk
        s.layouts = {}
        tens = [t.name for t in s.tensors.values()]
        shared = [b.name for b in s.stores]
        names = "NAMES_"                                                       # replaced by the names the function uses, when its text is there
        vec = [c for c in sorted((c for c in s.item if s.defs[c["block"]][0] != "matrix"), key=lambda c: P["order"].index(c["block"]))]
        mat = [c for c in s.item if s.defs[c["block"]][0] == "matrix"]

        def worker(name, args): add(0, "@H.worker", f"def {name}(tid, nworkers, {names}{''.join(', ' + a for a in args)}):", f"    H.stack_budget({STACK})")

        def tickets(k, c, m=1):
            n = c["n"]
            if s.fetches_of.get(n):
                add(k, f'in{n}_ = H.alloc_ticket_array({s.fetches_of[n]}, engine="dma")')
            if s.stores_of.get(n):
                add(k, f'out{n}_ = H.alloc_ticket_array({s.stores_of[n] * m}, engine="dma")')

        def turn(c):
            """the pieces of a block outside the loops"""
            add(1, f"for z_ in H.serial(H.ceildiv({s.turns_of[c['n']][0]} - tid, nworkers)):", "    y_ = tid + z_ * nworkers", *("    " + x for x in s.turns_of[c["n"]][1]))
            out.extend(s.code[c["n"]][0] + s.code[c["n"]][1])
        team, first = P.get("sync") == "team", []
        if team:                                                             # a block outside the loops goes to the front of the team when only its matrix job reads the result: that one waits for all workers
            reads = lambda o: [x for x in s.p["calls"] if any(a == o for a, _ in x["args"])]
            first = [c for c in s.once if not s.pre and not s.win and all(x in mat for o in c["outs"] for x in reads(o))]
        for c in s.once:
            if c in first:
                continue
            worker(f"{c['block']}_worker", [])
            tickets(1, c)
            turn(c)
            add(0, "", "")
        # calls per head in front of and behind the chunk loop
        for c in s.pre + s.post:
            n = c["n"]
            worker(f"{c['block']}_worker", ["base_", "nb_"])
            tickets(1, c)
            add(1, "for z_ in H.serial(H.ceildiv(nb_ - tid, nworkers)):", f"    h{n}_ = tid + z_ * nworkers")
            out.extend(s.code[n][0] + s.code[n][1])
            add(0, "", "")
        # the window part
        stages = s.levels()
        turns = {}
        for q, (eng, calls) in enumerate(stages):
            if eng == "matrix":
                add(0, "@H.worker", f"def window{q}_worker(tid, nworkers, {names}, scales_, from_, nwc_):", "    with H.hmx_sequence():")
                for c in calls:
                    k = 2
                    for l in s.loops_of(c, c["n"]):
                        add(k, f"for {l['inner']} in H.serial({'nwc_' if l['kind'] == 'chunks' else l['extent']}):")
                        k += 1
                    out.extend("    " * (k - 3) + x for x in s.code[c["n"]][1])
                add(0, "", "")
                continue
            bodies = []                                                      # calls in the same loops are one body
            for c in calls:
                ids = [l["id"] for l in c["loops"]]
                if bodies and bodies[-1][0] == ids:
                    bodies[-1][1].append(c)
                else:
                    bodies.append((ids, [c]))
            worker(f"window{q}_worker", ["from_", "nwc_"])
            for c in calls:
                tickets(1, c)
            sizes = [" * ".join(["nwc_"] + [l["extent"] for l in s.loops_of(b[1][0], 0) if l["kind"] == "each"]) for b in bodies]
            turns[q] = " + ".join(sizes)
            add(1, f"for z_ in H.serial(H.ceildiv({turns[q]} - tid, nworkers)):", "    y_ = tid + z_ * nworkers")
            low = "0"
            for (ids, cs), size in zip(bodies, sizes):
                high = size if low == "0" else f"{low} + {size}"
                add(2, f"if y_ >= {low} and y_ < {high}:")
                for c in cs:
                    n, rest = c["n"], f"(y_ - ({low}))" if low != "0" else "y_"
                    ls = s.loops_of(c, n)
                    inner = [l for l in ls if l["kind"] == "each"]
                    every = " * ".join(l["extent"] for l in inner) or "1"
                    add(3, f"c{n}_ = {rest} // ({every})" if inner else f"c{n}_ = {rest}", f"t{n}_ = (from_ + c{n}_) * {C}")
                    for m, l in enumerate(inner):
                        below = " * ".join(x["extent"] for x in inner[m + 1:])
                        add(3, f"{l['inner']} = {rest}{f' // ({below})' if below else ''} % {l['extent']}")
                    out.extend(s.code[n][0] + s.code[n][1])
                low = high
            add(0, "", "")
        # the item chain
        own = P["cut"] == "chunk"                                            # a chunk is row_ pairs long: its heads and nothing up to the end of its last item
        row, ints = "row_" if own else "nb_", ["base_", "nb_", "from_", "row_" if own else "total_"]

        def where(k, n, per):
            add(k, f"n{n}_ = i{n}_ * {per} + j_", f"c{n}_ = n{n}_ // {row}", f"h{n}_ = n{n}_ - c{n}_ * {row}", f"s{n}_ = i{n}_ % {SL}")
        per = f"nworkers * {HPW}" if HPW > 1 else "nworkers"
        def step(name, vec):
            worker(name, ints + [f"i{c['n']}_" for c in vec])
            for c in vec:
                tickets(1, c, HPW)
            body(vec)
            add(0, "", "")

        def body(vec, finished=None):
            """the vector blocks of one step; finished: said when nobody has to wait for more than the stores to main memory"""
            add(1, f"for q_ in H.serial({HPW}):", "    j_ = tid + q_ * nworkers")
            has = lambda c: f"if i{c['n']}_ >= 0 and i{c['n']}_ * {per}{' % row_ + j_ < nb_' if own else ' + j_ < total_'}:"

            def head(c):
                add(2, has(c))
                where(3, c["n"], per)
                add(3, f"t{c['n']}_ = (from_ + c{c['n']}_) * {C}")
            first = [c for c in vec[1:] if s.code[c["n"]][0]]
            for c in first:
                head(c)
                out.extend(s.code[c["n"]][0])
            for c in vec:
                head(c)
                out.extend((s.code[c["n"]][0] if c not in first else []) + s.code[c["n"]][1])
            late = [c for c in vec if s.waits.get(c["n"])]
            if finished:
                add(1, finished)
            if late:
                add(1, f"for q_ in H.serial({HPW}):", "    j_ = tid + q_ * nworkers")
                for c in late:
                    add(2, has(c))
                    add(3, *(f"H.wait_dma(out{c['n']}_[q_ * {s.stores_of[c['n']]} + {q}])" for q in s.waits[c["n"]]))
        sets = {}                                                            # blocks that can meet in a step: the same offset modulo the stride
        for c in vec:
            sets.setdefault(P["off"][c["block"]] % ST, []).append(c)
        for q, cs in sets.items() if not team else ():
            step(f"step{q}_worker", cs)
        jobs = []

        def products(here):
            for c in here:
                n = c["n"]
                add(2, f"if i{n}_ >= 0:", f"    for j_ in H.serial(H.min(per_, {f'nb_ - i{n}_ * per_ % row_' if own else f'total_ - i{n}_ * per_'})):")
                where(4, n, "per_")
                out.extend("    " + x for x in s.code[n][1])
        for after in (False, True):
            here = [c for c in mat if bool(P["after"].get(c["block"])) == after]
            here.sort(key=lambda c: (-P["off"][c["block"]], s.item.index(c)))                     # the items of a step in order, then the calls of the program
            jobs.append(here)
            if not here or team:
                continue
            add(0, "@H.worker", f"def matrix{int(after)}_worker(tid, nworkers, {names}, scales_, base_, nb_, {ints[3]}, per_{''.join(', i%d_' % c['n'] for c in here)}):", "    with H.hmx_sequence():")
            products(here)
            add(0, "", "")
        span, items = max(P["off"].values()) + 1, f"{ST} * (items_ - 1)" if ST > 1 else "items_ - 1"

        def index(k, c):
            n, o = c["n"], P["off"][c["block"]]
            add(k, f"i{n}_ = -1", f"if k_ >= {o} and " + (f"(k_ - {o}) % {ST} == 0 and " if ST > 1 else "") + (f"(k_ - {o}) // {ST}" if ST > 1 else f"k_ - {o}") + " < items_:",
                f"    i{n}_ = " + (f"(k_ - {o}) // {ST}" if ST > 1 else f"k_ - {o}"))
        if team:
            if jobs[1] or not jobs[0]:
                raise GenError("sync = team needs matrix blocks, all of them beside a step")
            worker("team_worker", ["cells_", *ints, "items_"])
            for c in first + vec:
                tickets(1, c, HPW if c in vec else 1)
            if first:
                add(1, "if base_ + from_ == 0:")
                for c in first:
                    here = len(out)
                    turn(c)
                    out[here:] = ["    " + x for x in out[here:]]
            add(1, f"H.atomic_store(cells_[{WORKER} + 32 * tid], 1)", f"for k_ in H.serial({items} + {span}):")
            here = len(out)
            for c in vec:
                index(1, c)
            add(1, f"matrix_wait(cells_, {DONE}, k_)")
            body(vec, f"H.atomic_store(cells_[{WORKER} + 32 * tid], k_ + 2)")
            out[here:] = ["    " + x for x in out[here:]]
            add(0, "", "", "@H.worker", f"def team_matrix_worker(tid, nworkers, {names}, scales_, cells_, base_, nb_, {ints[3]}, items_, per_, w_):", f"    for k_ in H.serial({items} + {span}):")
            for c in jobs[0]:
                index(2, c)
            add(2, "for z_ in H.serial(w_):", f"    matrix_wait(cells_, {WORKER} + 32 * z_, k_ + 1)", f"if H.atomic_load(cells_[{STOPPED}]) == 0:", "    with H.hmx_sequence():")
            here = len(out)
            products(jobs[0])
            out[here:] = ["        " + x for x in out[here:]]
            add(3, f"H.atomic_store(cells_[{DONE}], k_ + 1)")
            add(0, "", "")
        # the calling thread
        add(0, "@H.prim_func", f"def {s.kernel.name}({', '.join(t + ': H.Tensor' for t in tens)}, workers: int, {', '.join(f'{x}={s.default[x]}' for x in s.sizes)}):")
        add(1, f"H.annotate_layout({{{', '.join(t + ': ROW' for t in tens)}}})")
        for b in s.stores:
            d = [re.sub(r"\bwindow_\b", str(P["window"]), x) for x in s.room_of(b, P)]
            add(1, f'{b.name} = H.alloc_vtcm(({", ".join(d)}{"," * (len(d) == 1)}), "{b.dtype}")')
        add(1, 'scales_ = H.alloc_vtcm((1024,), "float16")')
        add(1, f"H.annotate_layout({{scales_: ROW, {', '.join(b.name + ': ' + s.layout(b) for b in s.stores)}}})")
        if mat or any(e == "matrix" for e, _ in stages):
            add(1, "H.hmx_scales(scales_[0:128], 1.0)", 'stop_ = H.alloc_ddr((8,), "int32")', "H.fill(stop_, 0)")
        if team:
            add(1, f'cells_ = H.alloc_ddr(({WORKER + 32 * W},), "int32")', "H.fill(cells_, 0)")
        for x, st in s.numbers.items():
            add(1, f"H.fill({st.name}, {x!r})")
        for b in s.stores:
            if s.at(b)["fill"]:
                add(1, f"H.fill({b.name}, 0)")
        for q, (_, t) in enumerate(s.main):
            add(1, f"main{q}_ = H.dma_submit({t})")
        for q in range(len(s.main)):
            add(1, f"H.wait_dma(main{q}_)")
        for c in s.once:
            if c in first:
                continue
            add(1, f"H.work_run({c['block']}_worker, H.min(H.min(workers, {W}), {s.turns_of[c['n']][0]}), {names})")
        chunks = f"{s.length} // {C}"
        add(1, f"for base_ in H.serial(0, {s.heads}, {P['resident']}):", f"    nb_ = H.min({s.heads} - base_, {P['resident']})",
            f"    w_ = H.max(1, H.min(H.min(workers, {P['team']}), nb_{'' if own else f' // {HPW}'}))", f"    per_ = w_ * {HPW}")
        if own:
            add(2, "row_ = H.align_up(nb_, per_)")
        for c in s.pre:
            add(2, f"H.work_run({c['block']}_worker, H.min(H.min(workers, {W}), nb_), {names}, base_, nb_)")
        add(2, f"for from_ in H.serial(0, {chunks}, {P['window']}):", f"    nwc_ = H.min({chunks} - from_, {P['window']})")
        for q, (eng, _) in enumerate(stages):
            if eng == "matrix":
                add(3, f"H.hmx_run(window{q}_worker, {names}, scales_, from_, nwc_, cancel=stop_[0])", "H.wait_hmx_run()")
            else:
                add(3, f"H.work_run(window{q}_worker, H.min(H.min(workers, {W}), {turns[q]}), {names}, from_, nwc_)")
        add(3, f"total_ = nwc_ * {row}", "items_ = H.ceildiv(total_, per_)")
        if team:
            add(3, f"H.fill(cells_[0:{STOPPED}], 0)", f"H.fill(cells_[{WORKER}:{WORKER + 32 * W}], 0)",
                f"H.hmx_run(team_matrix_worker, {names}, scales_, cells_, base_, nb_, {ints[3]}, items_, per_, w_, cancel=cells_[{STOPPED}])",
                f"H.work_run(team_worker, w_, {names}, cells_, {', '.join(ints)}, items_)", "H.wait_hmx_run()")
        else:
            add(3, f"for k_ in H.serial({items} + {span}):")
            for c in s.item:
                index(4, c)
        some = lambda cs: " or ".join(f"i{c['n']}_ >= 0" for c in cs)
        beside, behind = jobs
        go = lambda a, cs: f"H.hmx_run(matrix{a}_worker, {names}, scales_, base_, nb_, {ints[3]}, per_, {', '.join('i%d_' % c['n'] for c in cs)}, cancel=stop_[0])"
        if team:
            beside, sets = [], {}
        if beside:
            add(4, f"if {some(beside)}:", "    " + go(0, beside))
        for q, cs in sets.items():
            add(4, f"if {some(cs)}:", f"    H.work_run(step{q}_worker, w_, {names}, {', '.join(ints)}, {', '.join('i%d_' % c['n'] for c in cs)})")
        if beside:
            add(4, f"if {some(beside)}:", "    H.wait_hmx_run()")
        if behind:
            add(4, f"if {some(behind)}:", "    " + go(1, behind), "    H.wait_hmx_run()")
        for c in s.post:
            add(2, f"H.work_run({c['block']}_worker, H.min(H.min(workers, {W}), nb_), {names}, base_, nb_)")
        if team:                                                             # a thread that gave up: the region is outside its buffer, the kernel returns an error instead of wrong numbers
            add(1, f"stopped_ = H.select_scalar(H.atomic_load(cells_[{STOPPED}]) != 0, 1, 0)", "H.hmx_scales(scales_[stopped_ * 1024:stopped_ * 1024 + 128], 1.0)")
        add(1, "H.drain()")
        whole = "\n".join(out)
        parts, every = re.split(r"(?=^@H\.(?:worker|prim_func)$)", whole, flags=re.M), [*tens, *shared, *s.sizes]
        need = {}
        for q, x in enumerate(parts[:-1]):
            fn = re.search(r"^def (\w+)\(", x, re.M)
            if fn:
                used = set(re.findall(r"\w+", x))
                need[fn[1]] = [n for n in every if n in used]
                parts[q] = x.replace("NAMES_", ", ".join(need[fn[1]]), 1)
        parts[-1] = re.sub(r"(\w+_worker)(,.*?)NAMES_", lambda y: y[1] + y[2] + ", ".join(need[y[1]]), parts[-1])
        out = ["".join(parts)]
        blocks = "\n\n\n".join(f"# {n} {v}: derived from the equations of {s.path.name}\n{t}" for n, (v, t) in s.source.items())
        return (f'"""Generated by tw_kernel/steps/lag_generate.py from {s.path.name}; plan {json.dumps(P, sort_keys=True)}.  Do not edit."""\n\n'
                "from tilelang.hexagon import language as H\n\nROW = H.layout.row_major()\n" + "".join(f"{k} = {v}\n" for k, v in sorted(s.layouts.items())) + "\n\n"
                + (WAIT if team else "") + blocks + "\n\n\n" + "\n".join(out) + "\n")


def build(path, plan, shape, arch="v81", data=None):
    g = LagGen(path, plan, arch, data)
    miss = [x for x in g.sizes if x not in shape]
    if miss:
        raise GenError(f"the shape gives no {miss}")
    g.default = shape
    return g, g.run()


def generate(path, plan, shape, arch="v81", data=None):
    """data: the KERNEL data of a program without a file in schedules/"""
    R.choice.check_shape(path, arch, shape)
    g, text = build(path, plan, shape, arch, data)
    m = lag.tables(path)
    nb = {min(plan["resident"], int(shape[g.heads]) - h) for h in range(0, int(shape[g.heads]), plan["resident"])}
    for b in nb:
        for w in range(1, g.workers + 1):
            err = lag.check(m, plan, b, w)
            if err:
                raise GenError(f"the plan {plan} is not legal for {b} heads and {w} workers: {err[0]}")
    dim = lambda d: int(shape.get(d, d))
    params = dict(entry=g.kernel.name, tensor_specs={t.name: dict(shape=[dim(d[0]) for d in t.dims], dtype=t.dtype) for t in g.tensors.values()},
                  specializations={x: shape[x] for x in g.sizes})
    return text, params


def main():
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    m = lag.load(a[0])
    shape = m.SHAPES[int(opt("--shape", 0))]
    plan = json.loads(opt("--plan", "null")) or lag.solve(a[0], [shape])["results"][0]["pick"]
    text, params = generate(a[0], plan, shape, opt("--arch", "v81"))
    o = Path(a[1])
    o.mkdir(parents=True, exist_ok=True)
    (o / "kernel.py").write_text(text)
    (o / "params.json").write_text(json.dumps(dict(params, plan=plan), indent=1) + "\n")
    print(o / "kernel.py", plan)


if __name__ == "__main__":
    main()
