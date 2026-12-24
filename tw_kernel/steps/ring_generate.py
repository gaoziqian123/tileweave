"""The whole kernel of a ring program (examples/<case>.py with one loop that fetches its input, "items" below: serial_front.loop_kinds) as HexTile source: the loops and the calls of @kernel, the slices of
@transfer, the compositions of @vector and the equations of @block, with a plan of ring.py (depth, lead, store, item size).
Nothing is taken from a hand-written kernel, no operator name appears here.  What has no rule is refused (GenError); there is no fallback.

    text, params = generate("examples/x.py", plan, shape, arch)       usage: ring_generate.py <example> <out dir> [--shape N] [--arch v79|v81] [--plan json]

Tool-side data, literal KERNEL in schedules/<case>.py:
  tensors  {parameter of @kernel: (dtype, dim, ..)}    a dim is a number or the name of a size of the shape
  workers  number of worker threads
  shares   {name: (total, multiple)}    steps(name, ..): every worker owns one contiguous share of `total`, a multiple of `multiple` long;
                                        the loop over a size: the items go round robin over the workers
  build    {architecture: (-mllvm options of the package, ..)}      off  {architecture: (HexTile rules that are switched off, ..)}      temps  "local" | "vtcm": where the per-worker buffers between blocks are

Rules
  each(n)           the loop variable is one index       steps(n, "p")  it stands for the next plan["p"] indices (fewer at the end)
  each(n)           an inner loop, one index
  @transfer         x = X[..] in front of the item loop: the calling thread fetches once.  In the item loop: a buffer with `depth` slots per worker, DMA
                    issued `lead` items ahead and joined in front of the blocks.  X[..] = x: DMA out of the slot, joined as plan["store"] says.
                    Serial order in an item: fetches, blocks, stores (what the plans of ring.py are checked for)
  @block call       the derived code of the equations; its lengths come from the arguments and must agree.  A result goes to a per-worker buffer; if the block
                    writes a buffer it reads, the serial program must give the result the same name; a result that is stored by a transfer gets slots
  result = tensor   the loop variables around the call give the place: outermost loop, first dimension; every loop and every dimension must match
  one element       X[a, t] of a narrower type is widened when a block takes a wide one
  index             a loop variable whose loop covers the dimension, x % n with n the dimension, a number inside it, a slice inside it; else refused
  a value that one iteration hands to the next must be updated in place; any other reassignment of an outer name in a loop is refused"""
import ast
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for d in (HERE, HERE.parent, ROOT / "tw_gen"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
import choice  # noqa: E402
import derived  # noqa: E402
import ring  # noqa: E402
import serial_front as F  # noqa: E402

DT = dict(f16="float16", f32="float32")
LANES = 64                              # elements a block may touch at once: one float16 register, two float32 registers


class GenError(F.SerialError):
    pass


def literal(path, name):
    n = next((n.value for n in ast.parse(Path(path).read_text()).body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == name), None)
    if n is None:
        raise GenError(f"{path}: no {name}: the tool-side data of the kernel are missing")
    return ast.literal_eval(n)


class Store:
    """a buffer: a tensor of the kernel, `main` (fetched once), `ring` (slots, filled by DMA), `temp` (per worker; attr slots: stored by DMA later)"""
    def __init__(s, name, dtype, dims, kind):
        s.name, s.dtype, s.dims, s.kind = name, dtype, dims, kind        # dims: (valid length, room) texts
        s.tile, s.loops = False, 0                                       # stored in 32 x 32 tiles; leading dimensions that are loops


class View:
    """idx, one per dimension of the buffer: ("at", text) or ("run", first, (valid, room)); scope: the loops it lives in"""
    def __init__(s, st, idx, scope=()):
        s.st, s.idx, s.scope = st, idx, scope
        s.wide, s.own = None, False                                      # own: made for one argument, no name holds it

    @property
    def dims(s): return [x[2] for x in s.idx if x[0] == "run"]


def whole(st, scope=()): return View(st, [("run", "0", d) for d in st.dims], scope)


class Gen:
    def __init__(s, path, plan, arch, data=None):
        s.path, s.plan, s.arch = Path(path), dict(plan), arch
        s.p = F.parse(path)
        s.tree = ast.parse(s.path.read_text())
        s.defs = F.definitions(s.tree)
        s.kernel = next(n for n in s.tree.body if isinstance(n, ast.FunctionDef) and any(ast.unparse(d) == "kernel" for d in n.decorator_list))
        s.loop_kinds = F.loop_kinds(s.kernel, s.defs, s.path)
        k = data or literal(F.schedule_of(path), "KERNEL")
        if set(k) - {"tensors", "workers", "shares", "temps", "build", "off"}:
            raise GenError(f"KERNEL: unknown keys {sorted(set(k))}")
        s.tensors = {n: Store(n + "_ddr", DT[v[0]], [(str(d), str(d)) for d in v[1:]], "tensor") for n, v in k["tensors"].items()}
        s.workers, s.shares, s.temps = k["workers"], k.get("shares", {}), k.get("temps", "local")
        s.variants = choice.names(path, arch, data)
        s.build = k.get("build", {}).get(arch, ())
        params = [a.arg for a in s.kernel.args.args]
        if list(s.tensors) != params:
            raise GenError(f"KERNEL tensors {list(s.tensors)}, the kernel takes {params}")
        s.sizes = sorted({d for v in k["tensors"].values() for d in v[1:] if not isinstance(d, int)} | {t for t, _ in s.shares.values() if not isinstance(t, int)})
        import problems
        s.P = {n: problems.lang.translate(b) for n, b in problems.blocks_of(s.path.resolve()).items()}
        s.attr, s.source = {}, {}
        for n in s.P:
            if n not in s.variants:
                raise GenError(f"KERNEL blocks: no variant for {n}")
            v = s.variants[n]
            try:
                derived.options(s.P[n], v, arch, s.build, f"{s.path} {n}")
            except SystemExit as x:
                raise GenError(str(x))
            s.source[n] = (v, derived.render(s.P[n], v).split("\n\n\n@H.worker")[0].rstrip("\n"))

    def no(s, node, msg): raise GenError(f"{s.path}:{getattr(node, 'lineno', '?')}: {msg}")

    # -- buffers
    def at(s, st): return s.attr.setdefault(st.name, dict(lanes=1, fill=False, slots=False, rows=1))

    def lead(s, st):
        if st.kind == "ring" or st.kind == "temp" and s.at(st)["slots"]:
            return ["tid", s.slot(st)]
        return ["tid"] if st.kind == "temp" and s.temps == "vtcm" else []

    def slot(s, st):
        D = s.plan["depth"] if st.kind == "ring" or s.plan["store"] == "async" else 1
        return f"{s.z} % {D}" if D > 1 else "0"

    def shape(s, st):
        """the room of a buffer: rows and columns rounded up to what its blocks touch"""
        a, d = s.at(st), [x[1] for x in st.dims]
        up = lambda t, m: t if m == 1 else str(-(-int(t) // m) * m) if t.isdigit() else f"H.align_up({t}, {m})"
        if d:
            d[-1] = up(d[-1], a["lanes"])
        if len(d) > st.loops + 1:
            d[st.loops] = up(d[st.loops], a["rows"])
        return d

    def text(s, v, exact=False):
        """a view as an argument (the padding is part of it) or, exact, its valid elements"""
        room = s.shape(v.st)
        ix = [x[1] if x[0] == "at" else ":" if x[1] == "0" and x[2] == d and (not exact or x[2][0] == r) else f"{'' if x[1] == '0' else x[1]}:{x[2][0]}" if x[1] == "0" else f"{x[1]}:{x[1]} + {x[2][0]}"
              for x, d, r in zip(v.idx, v.st.dims, room)]
        ix = s.lead(v.st) + ix
        while ix and ix[-1] == ":":
            ix.pop()
        return v.st.name + (f"[{', '.join(ix)}]" if ix else "")

    # -- loops and indices
    def index(s, node, st_dims, node_of, loops, bare=False):
        """the subscript of a tensor or a buffer -> [("at", text) | ("run", first, dim)]"""
        it = list(node.elts) if isinstance(node, ast.Tuple) else [node]
        if len(it) > len(st_dims):
            s.no(node_of, f"`{ast.unparse(node_of)}`: {len(it)} indices, the value has {len(st_dims)} dimensions")
        by = {l["var"]: l for l in loops}
        out = []
        for e, d in zip(it, st_dims):
            t = ast.unparse(e)
            if isinstance(e, ast.Name) and e.id in by:
                l = by[e.id]
                if l["extent"] != d[0]:
                    s.no(node_of, f"`{ast.unparse(node_of)}`: the loop over {e.id} covers {l['extent']}, the dimension has {d[0]}")
                out.append(("run", l["text"], l["count"]) if l["count"] else ("at", l["text"]))
            elif isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mod) and isinstance(e.left, ast.Name) and e.left.id in by and ast.unparse(e.right) == d[0] and not by[e.left.id]["count"] and not bare:
                out.append(("at", f"{s.par(by[e.left.id]['text'])} % {d[0]}"))
            elif s.scaled(e, by, d[0]) and not bare:
                out.append(("at", f"{s.par(by[e.left.left.id]['text'])} * {d[0]} // {ast.unparse(e.right)}"))
            elif isinstance(e, ast.Constant) and isinstance(e.value, int) and d[0].isdigit() and 0 <= e.value < int(d[0]) and not bare:
                out.append(("at", str(e.value)))
            elif s.group(e, by, d[0]):
                g = s.group(e, by, d[0])
                out.append(("run", f"{s.par(by[e.lower.left.id]['text'])} * {g}", (g, g)))
            elif isinstance(e, ast.Slice) and e.step is None and not (bare and (e.lower or e.upper)):
                lo, hi = (ast.unparse(e.lower) if e.lower else "0"), (ast.unparse(e.upper) if e.upper else d[0])
                if lo == "0" and hi == d[0]:
                    out.append(("run", "0", d))
                elif lo.isdigit() and hi.isdigit() and d[0].isdigit() and int(lo) < int(hi) <= int(d[0]):
                    n = str(int(hi) - int(lo))
                    out.append(("run", lo, (n, n)))
                else:
                    s.no(node_of, f"`{ast.unparse(node_of)}`: the slice {t} is not shown to be inside {d[0]}")
            else:
                s.no(node_of, f"`{ast.unparse(node_of)}`: the index {t} is not shown to {'cover' if bare else 'be inside'} the dimension {d[0]}")
        return out + [("run", "0", d) for d in st_dims[len(it):]]

    @staticmethod
    def scaled(e, by, n):
        """x * n // m with x a loop variable below m: below n"""
        return (isinstance(e, ast.BinOp) and isinstance(e.op, ast.FloorDiv) and isinstance(e.left, ast.BinOp) and isinstance(e.left.op, ast.Mult)
                and isinstance(e.left.left, ast.Name) and e.left.left.id in by and ast.unparse(e.left.right) == n
                and by[e.left.left.id]["extent"] == ast.unparse(e.right) and not by[e.left.left.id]["count"])

    @staticmethod
    def group(e, by, n):
        """x * g:(x + 1) * g with x a loop variable below m, of a dimension m * g: the x-th group of g -> g"""
        m = re.fullmatch(r"(\w+) \* (\w+):\((\w+) \+ 1\) \* (\w+)", ast.unparse(e)) if isinstance(e, ast.Slice) else None
        return m[2] if m and m[1] == m[3] and m[2] == m[4] and m[1] in by and not by[m[1]]["count"] and n == f"{by[m[1]]['extent']} * {m[2]}" else None

    @staticmethod
    def par(t): return t if re.fullmatch(r"\w+", t) else f"({t})"

    def sub(s, v, node, loops, scope):
        """v[node]: the runs of v are indexed"""
        new, idx = s.index(node.slice, v.dims, node, loops), []
        for x in v.idx:
            if x[0] == "at":
                idx.append(x)
                continue
            y = new.pop(0)
            first = y[1] if x[1] == "0" else x[1] if y[1] == "0" else f"{s.par(x[1])} + {s.par(y[1])}"
            idx.append((y[0], first) + y[2:])
        return View(v.st, idx, scope)

    def place(s, node, tensor, dims, loops):
        """where a result goes: the loops from outside to inside index the first dimensions, the result fills the others"""
        st = s.tensors[tensor]
        idx, left, rest = [], [d[0] for d in dims], list(st.dims)
        for l in loops:
            if not rest or rest[0][0] != l["extent"]:
                s.no(node, f"{tensor}{[d[0] for d in st.dims]}: the loop over {l['var']} ({l['extent']}) gives no place in it")
            rest.pop(0)
            if l["count"]:
                if not left or left.pop(0) != l["count"][0]:
                    s.no(node, f"{tensor}: the result does not have one row for every {l['var']}")
                idx.append(("run", l["text"], l["count"]))
            else:
                idx.append(("at", l["text"]))
        if left == ["1"] and not rest:
            left = []
        if left != [d[0] for d in rest]:
            s.no(node, f"{tensor}: a result of {left} does not fill the dimensions {[d[0] for d in rest]}")
        return View(st, idx + [("run", "0", d) for d in rest])

    # -- a call of a @block
    def temp(s, name, dtype, dims):
        base = name + "_buf"
        s.names[base] = s.names.get(base, 0) + 1
        st = Store(base + (str(s.names[base]) if s.names[base] > 1 else ""), dtype, dims, "temp")
        s.stores.append(st)
        return st

    def fresh(s, node, name, dtype, dims, scope, tile=False):
        """a new buffer for a result"""
        if tile:
            s.no(node, f"{name} is stored in tiles: no rule for it in this generator")
        st = s.temp(name, dtype, dims)
        st.tile = tile
        return whole(st, scope)

    def diagonal(s, node, name, n, scope): s.no(node, f"{name} is a diagonal: no rule for it in this generator")

    def scratch(s, node, name, dims, scope): return s.fresh(node, name, "float32", dims, scope)

    def near(s, node, v, scope): return v                                # where a block may read it: here, the place itself

    @staticmethod
    def one_row(v):
        """X[a, t] of a matrix X as a matrix of one row, if the row is there"""
        k = next((n for n, x in enumerate(v.idx) if x[0] == "run"), 0) - 1
        return View(v.st, v.idx[:k] + [("run", v.idx[k][1], ("1", "1"))] + v.idx[k + 1:], v.scope) if k >= 0 else v

    def tiles(s, d, grain=1):
        """the room of (valid length, room) if the length is a whole number of tiles, and of what a block computes at a time"""
        return d[1] if d[0].isdigit() and int(d[0]) % max(32, grain) == 0 else None

    def element(s, v, dtype, node, scope):
        """one element as a vector of one: in place, or widened into a buffer"""
        if v.st.dtype == dtype:
            k = max(i for i, x in enumerate(v.idx) if x[0] == "at")
            t = v.idx[k][1]
            return View(v.st, v.idx[:k] + [("run", t, ("1", "1"))] + v.idx[k + 1:], v.scope)
        if (v.st.dtype, dtype) != ("float16", "float32"):
            s.no(node, f"an element of {v.st.dtype} for a block that takes {dtype}")
        if v.wide is None or v.wide.scope != scope[:len(v.wide.scope)]:
            st = s.temp("wide", dtype, [("1", "1")])
            s.at(st)["lanes"] = LANES
            v.wide = whole(st, scope)
            s.emit(f'{s.text(v.wide)}[0] = H.scalar_cast({s.text(v)}, "float32", numeric="gate_compat")' if not s.lead(st) else
                   f'{st.name}[{", ".join(s.lead(st))}, 0] = H.scalar_cast({s.text(v)}, "float32", numeric="gate_compat")')
        return v.wide

    def call(s, node, name, args, outs, loops, scope):
        """args: views; outs: names, None, or the views the results go to -> the views of the results"""
        p, fn = s.P[name], s.defs[name][1]
        T, params, wide = p["tensors"], [a.arg for a in fn.args.args], p.get("cols") or {}
        results = derived.outputs(p)
        for what, bad in (("states", p["state"]), ("scratch memory by thread", p["temp"] and f"{p['temp'][0]}[tid" in s.source[name][1]), ("compile-time sizes", p["facts"])):
            if bad:
                s.no(node, f"{name}: {what} have no rule in this generator")
        if len(args) != len(params) or outs is not None and len(outs) != len(results):
            s.no(node, f"{name} takes {len(params)} values and gives {len(results)}")
        length = {}

        def bind(sym, got, what):
            """the length of an axis: a number, or a name that the first argument with that axis fixes"""
            want = sym if sym.isdigit() else length.setdefault(sym, got)
            if want != got:
                s.no(node, f"{name}: {what} is {got} long, the block takes {sym}{'' if sym == want else ' = ' + want}")
        i, j = p["axes"].get("i"), p["axes"].get("j")
        many = i and i[2] > 1 and not i[0].isdigit()                               # the rows are computed in groups, their number is a name
        bound, given = {}, {}
        for q, v in zip(params, args):
            t = T[q]
            if t.fmt not in ("row", "vec", "tile") or t.layout or t.absent is not None or t.view not in (None, "T"):
                s.no(node, f"{name}: {q} is a {t.fmt} {t.layout or ''}{t.view or ''}: no rule for it in this generator")
            if len(v.dims) == 0 and t.fmt == "vec" and t.index == ("0",):
                v = s.element(v, t.dtype, node, scope)
            if i and i[0] == "1" and t.index == ("i",) and t.fmt != "vec" and len(v.dims) == 1:
                v = s.one_row(v)
            v = s.near(node, v, scope)
            if v.st.dtype != t.dtype or v.st.tile != (t.fmt == "tile"):
                s.no(node, f"{name}: {q} is {t.dtype} {t.fmt}, the value is {v.st.dtype} {'tile' if v.st.tile else 'row'}")
            d = v.dims
            if len(d) != (1 if t.fmt == "vec" or t.index == () else 2):
                s.no(node, f"{name}: {q} has {len(d)} dimension(s) here")
            rows, cols = (d[-1], d[0]) if t.view else (d[0], d[-1])
            x = t.index[0] if len(t.index) == 1 else None
            if t.index == ("i",):
                bind(i[0], rows[0], f"{q} (rows)")
                if many:
                    s.room(node, name, q, v, "lanes" if t.view else "rows", i[2])
            elif x is not None and re.fullmatch(r"\d+|i \+ \d+", x) and not t.view:
                last = int(x.split()[-1]) + (int(i[0]) if x.startswith("i") and i[0].isdigit() else 1)
                if not (x == "0" and t.fmt == "vec") and not (rows[0].isdigit() and last <= int(rows[0]) and (not x.startswith("i") or i[0].isdigit())):
                    s.no(node, f"{name}: row {x} of {q} is not shown to be inside {rows[0]}")
            elif t.index:
                s.no(node, f"{name}: the index {t.index} of {q} has no rule in this generator")
            if t.fmt != "vec":
                if q in wide:
                    if cols[0] != str(wide[q]):
                        s.no(node, f"{name}: {q} has {cols[0]} columns, the block takes {wide[q]}")
                else:
                    bind(j[0], cols[0], f"{q} (columns)")
                    if not t.view and not (t.fmt == "tile" and cols[0].isdigit() and int(cols[0]) % 32 == 0):        # tiles are whole
                        s.pad(node, name, q, v, j[2], t.pad_j)
            if t.param in bound:                                                  # two arguments in one parameter: two readings of one buffer
                u = bound[t.param]
                if u.st is not v.st or [y[1] for y in u.idx] != [y[1] for y in v.idx]:
                    s.no(node, f"{name}: {given[t.param][0]} and {q} are one parameter of the block, the values are different buffers")
                if len(u.dims) and u.dims[0][0].isdigit() and v.dims[0][0].isdigit() and int(u.dims[0][0]) > int(v.dims[0][0]):
                    v = u
            bound[t.param], given[t.param] = v, (q, v)
        if i and not i[0].isdigit() and i[0] not in length:
            s.no(node, f"{name}: nothing gives the number of rows")
        if j and not j[0].isdigit() and j[0] not in length:
            s.no(node, f"{name}: nothing gives the number of columns")
        val = lambda n: n if n.isdigit() else length[n]
        got = []
        for k, r in enumerate(results):
            t = T[r]
            if t.param in given:                                                  # the block writes a buffer it reads
                q, v = given[t.param]
                same = outs is not None and isinstance(outs[k], View) and outs[k].st is v.st and outs[k].idx == v.idx          # the same piece of the same buffer
                if not v.own and not same and (outs is None or s.now.get(outs[k]) is not v):
                    s.no(node, f"{name} updates {q} in place: its result has the name of that argument in the serial program")
                if any(x is not v and x.st is v.st for x in args):
                    s.no(node, f"{name} updates {q} in place and reads the same buffer as another argument")
                if v.st.kind in ("tensor", "main"):
                    s.no(node, f"{name} updates {v.st.name[:-4]} in place: it is not a buffer of the worker")
                got.append(v)
                continue
            if t.fmt == "diag":
                bound[t.param] = v = s.diagonal(node, outs[k] if outs else name, val(i[0]), scope)
                got.append(v)
                continue
            if t.fmt not in ("row", "vec", "tile") or t.layout or t.view or t.index not in ((), ("i",)):
                s.no(node, f"{name}: the result {r} is a {t.fmt} {t.layout or ''} {t.index}: no rule for it in this generator")
            tall = s.tiles((val(i[0]),) * 2) if t.fmt == "tile" else None
            if t.fmt == "tile" and not (tall and s.tiles((val(j[0]),) * 2, j[2])):
                s.no(node, f"{name}: the tiles {r} are {val(i[0])} x {val(j[0])}")
            if outs is not None and isinstance(outs[k], View):
                v = outs[k]
                a = s.at(v.st)
                if a.get("zero"):                                                  # a buffer of zeros(..) is what is written into it
                    a["dtype"], a["tile"] = v.st.dtype, v.st.tile = t.dtype, t.fmt == "tile"
                if (v.st.dtype, v.st.tile) != (t.dtype, t.fmt == "tile"):
                    s.no(node, f"{name}: {r} is {t.dtype} {t.fmt}, its place is {v.st.dtype} {'tile' if v.st.tile else 'row'}")
                want = ([val(i[0])] if t.index == ("i",) else []) + ([val(j[0])] if t.fmt != "vec" else [])
                if [d[0] for d in v.dims] != want:
                    s.no(node, f"{name}: {r} is {want}, its place is {[d[0] for d in v.dims]}")
            else:
                room = tall or "1" * (val(i[0]) == "1") or next((x.dims[0][1] for q, x in zip(params, args) if T[q].index == ("i",) and x.dims and not T[q].view), val(i[0]))
                dims = ([(val(i[0]), room)] if t.index == ("i",) else []) + ([(val(j[0]), val(j[0]))] if t.fmt != "vec" else [])
                v = s.fresh(node, outs[k] if outs else name, t.dtype, dims, scope, t.fmt == "tile")
                if t.fmt != "tile":
                    a = s.at(v.st)
                    # as wide as the block computes and not wider: a transposition of a buffer with a longer row pitch is a slow one
                    a["lanes"] = max(a["lanes"], LANES if t.fmt == "vec" or j[2] == 1 else max(j[2], LANES if t.dtype == "float16" else LANES // 2))
                    if many and t.index == ("i",):
                        a["lanes" if t.fmt == "vec" else "rows"] = max(a["lanes" if t.fmt == "vec" else "rows"], i[2])
            bound[t.param] = v
            got.append(v)
        if p["temp"]:
            n = str(max([int(x) for x in wide.values()] + ([int(val(j[0]))] if j else [])))
            bound[p["temp"][0]] = s.scratch(node, p["temp"][0], [(str(p["temp"][1]),) * 2, (n, n)], scope)
        call = []
        for a in re.search(r"def \w+\((.*)\):", p["signature"])[1].split(", ")[2:]:
            if a in bound:
                call.append(bound[a])
            elif a in length:
                g = i[2] if i and a == i[0] and i[2] > 1 else j[2] if j and a == j[0] == j[1] and j[2] > 1 else 1
                call.append(length[a] if g == 1 or length[a].isdigit() and int(length[a]) % g == 0 else f"H.align_up({length[a]}, {g})")
            elif j and a == j[1]:
                call.append(f"H.align_up({val(j[0])}, {j[2]})")
            else:
                s.no(node, f"{name}: nothing gives its parameter {a}")
        s.used.add(name)
        s.invoke(node, name, call, got)
        return got

    def invoke(s, node, name, call, got):
        s.emit(f"{re.search(r'def (\w+)', s.source[name][1])[1]}(0, 1, {', '.join(x if isinstance(x, str) else s.text(x) for x in call)})")

    def room(s, node, name, q, v, axis, grain):
        """a block computes its rows in whole groups: the buffer has that many"""
        if v.st.kind == "tensor" or v.idx[-1 if axis == "lanes" else v.st.loops][1] != "0":
            s.no(node, f"{name}: {q} is read in groups of {grain} rows: only a buffer of the kernel has room for that")
        s.at(v.st)[axis] = max(s.at(v.st)[axis], grain)

    def pad(s, node, name, q, v, grain, fill):
        """a block reads whole registers: the columns behind the length exist, and hold 0 if it needs that"""
        n, grain = v.dims[-1][0], max(grain, LANES)
        if n.isdigit() and int(n) % grain == 0:
            return
        if v.st.kind not in ("main", "ring") or v.idx[-1][1] != "0" or v.st.dims[-1][0] != n:
            s.no(node, f"{name}: {q} has {n} columns and the block reads up to a multiple of {grain}: only a fetched buffer has room for that")
        a = s.at(v.st)
        a["lanes"] = max(a["lanes"], grain)
        a["fill"] |= fill is not None

    # -- the blocks of the serial program
    def set(s, node, name, v, scope):
        """a name gets a value; an outer one only if it is the same buffer"""
        old = s.now.get(name)
        if old is not None and old is not v and len(old.scope) < len(scope):
            s.no(node, f"{name} has a value from outside this loop and gets a new buffer in it: the next iteration would not see it")
        s.now[name] = v

    def get(s, node, name, scope):
        v = s.now.get(name)
        if v is None:
            s.no(node, f"{name} has no value here")
        if v.scope != scope[:len(v.scope)]:
            s.no(node, f"{name} was made inside a loop that is over")
        return v

    def result(s, node, name, v, loops, scope):
        if name in s.tensors:
            if v.st.dtype != s.tensors[name].dtype:
                s.no(node, f"{name} is {s.tensors[name].dtype}, the result is {v.st.dtype}")
            to = s.place(node, name, v.dims, loops)
            s.copy(node, to, v)
        else:
            s.set(node, name, v, scope)

    def copy(s, node, to, v):
        s.written.add(to.st.name)
        if to.dims:
            s.emit(f"H.copy(dst={s.text(to, True)}, src={s.text(v, True)})")
        else:
            s.emit(f"{s.text(to)} = {v.st.name}[{', '.join(s.lead(v.st) + ['0'])}]")

    def vector(s, fn, args, outs, loops, scope):
        """a composition: every call becomes a call of derived code"""
        outer, s.now = s.now, dict(zip([a.arg for a in fn.args.args], args))
        mine, names = scope, {l["var"] for l in loops}

        def place(x):
            """where the result of a call goes: a new buffer under this name, or a piece of a buffer that is there"""
            if isinstance(x, ast.Name):
                return x.id
            if isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name) and x.value.id not in s.tensors and x.value.id in s.now:
                return s.sub(s.get(x, x.value.id, mine), x, loops, mine)
            return "x"

        def value(e, want=None):
            if isinstance(e, ast.Name) and e.id not in names:
                return s.get(e, e.id, mine)
            if isinstance(e, ast.Subscript):
                return s.sub(one(e.value), e, loops, mine)
            if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in s.P and not e.keywords:
                return s.call(e, e.func.id, [one(a) for a in e.args], want, loops, mine)
            if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "zeros" and not e.keywords:
                d = [ast.unparse(a) for a in e.args]
                bad = [x for x in d if not (x.isdigit() or x in s.sizes)]
                if bad or not d:
                    s.no(e, f"`{ast.unparse(e)}`: {bad} is not a size")
                v = s.fresh(e, want[0] if want else "zeros", None, [(x, x) for x in d], mine)
                st = v.st
                s.at(st)["lanes"], s.at(st)["zero"] = LANES, True
                st.dtype, st.tile = s.at(st).get("dtype", "float32"), s.at(st).get("tile", False)          # what is written into it, known in the second pass
                s.emit(f"H.fill({s.text(v)}, 0)")
                return v
            c = s.constant(e)
            if c is not None:
                return c
            s.no(e, f"`{ast.unparse(e)}` has no rule in a composition: calls of @block equations, slices, names, zeros(..)")

        def one(e):
            v = value(e)
            if isinstance(v, list) and len(v) != 1:
                s.no(e, f"`{ast.unparse(e)}` gives {len(v)} values")
            return v[0] if isinstance(v, list) else v
        made, around = {}, loops
        for st, times in s.pieces(fn.body):
            loops = around
            if times and len(times) > 2:                                             # several calls in one loop over pieces: (turns, loop variables, first call, last call)
                if times[2]:
                    s.deep = s.base
                    s.emit(f"for u_ in H.serial({times[0]}):")
                    s.base += 1
                s.statement(fn, st, outs, loops)
                loops = loops + times[1]
                names = names | {l["var"] for l in times[1]}
            elif times:                                                              # the same call for every piece of its buffers
                s.statement(fn, st, outs, loops)
                s.emit(f"for u_ in H.serial({times[0]}):")
                s.deep += 1
                loops = loops + [dict(kind="piece", var=f"piece{n}", extent=str(times[0] * n), text=f"u_ * {n}", count=(str(n), str(n))) for n in times[1]]
                names = names | {f"piece{n}" for n in times[1]}
            if not isinstance(st, ast.Assign) or len(st.targets) != 1:
                s.no(st, f"`{ast.unparse(st)}` is not an assignment")
            t, e = st.targets[0], st.value
            if not times:
                s.statement(fn, st, outs, loops)
            ts = t.elts if isinstance(t, ast.Tuple) else [t]
            es = e.elts if isinstance(e, ast.Tuple) else [e]
            if len(es) == 1 and len(ts) > 1:
                vs = value(es[0], [place(x) for x in ts])
            else:
                if len(es) != len(ts):
                    s.no(st, f"`{ast.unparse(st)}`: {len(ts)} names, {len(es)} values")
                vs = []
                for x, y in zip(ts, es):
                    v = value(y, [place(x)])
                    vs += v if isinstance(v, list) else [v]
            for x, v in zip(ts, vs):
                if isinstance(x, ast.Name):
                    s.now[x.id] = made[x.id] = s.name(st, x.id, v, mine)
                elif isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name) and x.value.id not in s.tensors and x.value.id in s.now:
                    made[x.value.id] = s.now[x.value.id]                            # the call has written it there
                    if v.st is not made[x.value.id].st:
                        s.no(st, f"`{ast.unparse(st)}`: only the result of a @block call goes into a piece of a buffer")
                elif isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name) and x.value.id in outs and x.value.id in s.tensors:
                    to = s.target(st, x, v, loops)
                    s.copy(st, to, v)
                    made[x.value.id] = None
                else:
                    s.no(st, f"`{ast.unparse(x)}` is not a name or a slice of a tensor the call gives")
            if times and len(times) > 2:
                s.base -= times[3]
                s.deep = s.base
            elif times:
                s.deep -= 1
        s.statement(fn, None, outs, loops)
        s.now = outer
        return [made[o] for o in outs]

    @staticmethod
    def pieces(body):
        """statement k = 0, 1, .. of a run is the same but for its slices [k n : k n + n]: one statement and (how many, the lengths n), else (statement, None)"""
        def split(st):
            cut = [x for x in ast.walk(st) if isinstance(x, ast.Slice) and x.step is None and isinstance(x.lower, ast.Constant) and isinstance(x.upper, ast.Constant)]
            at = [(x.lower.value, x.upper.value - x.lower.value) for x in cut]

            class Put(ast.NodeTransformer):
                def visit_Slice(s, x): return ast.Name(f"piece{x.upper.value - x.lower.value}", ast.Load()) if x.upper is not None and any(x is y for y in cut) else x
            import copy
            memo = {id(x): x for x in cut}
            return at, ast.fix_missing_locations(Put().visit(copy.deepcopy(st, memo)))
        out, n = [], 0
        while n < len(body):
            st, m = body[n], 1
            at, one = split(st) if isinstance(st, ast.Assign) and not isinstance(st.targets[0], ast.Name) else ([], None)
            if at and all(a == 0 and k > 0 for a, k in at):
                while n + m < len(body) and isinstance(body[n + m], ast.Assign):
                    nxt, other = split(body[n + m])
                    if ast.dump(other) != ast.dump(one) or nxt != [(m * k, k) for _, k in at]:
                        break
                    m += 1
            out.append((one, (m, sorted({k for _, k in at}))) if m > 1 else (st, None))
            n += m
        return out

    def statement(s, fn, st, outs, loops): pass                          # called in front of every statement of a composition and behind the last one

    def name(s, node, name, v, scope): return v                          # a name gets a value

    def constant(s, e): return None                                      # a number for a block

    def target(s, node, x, v, loops):
        """T[..] = value: every loop variable is an index of its own, so that no iteration writes over another one"""
        st = s.tensors[x.value.id]
        idx = s.index(x.slice, st.dims, x, loops, bare=True)
        names = [e.id for e in ast.walk(x.slice) if isinstance(e, ast.Name)]
        if sorted(names) != sorted(l["var"] for l in loops):
            s.no(node, f"`{ast.unparse(x)}`: indexed by {names}, the loops around it are {[l['var'] for l in loops]}")
        to = View(st, idx)
        if len(v.dims) == len(to.dims) + 1 and v.dims[0][0] == "1":
            to = s.one_row(to)
        a, b = [d[0] for d in to.dims], [d[0] for d in v.dims]
        if a != b and not (a == [] and b == ["1"]):
            s.no(node, f"`{ast.unparse(x)}` has the lengths {a}, the value {b}")
        if v.st.dtype != st.dtype:
            s.no(node, f"`{ast.unparse(x)}` is {st.dtype}, the value is {v.st.dtype}")
        return to

    def transfer(s, call, fn, args, outs, loops, scope):
        local = dict(zip([a.arg for a in fn.args.args], args))
        item = [l for l in loops if l["kind"] == "items"]
        if any(l["kind"] != "items" for l in loops):
            s.no(call, f"{fn.name}: a transfer inside an inner loop has no rule: the plan moves data once per item")
        for st in fn.body:
            t, e = st.targets[0] if isinstance(st, ast.Assign) and len(st.targets) == 1 else None, getattr(st, "value", None)
            src = e.value if isinstance(e, ast.Subscript) else e
            if not isinstance(src, ast.Name) or src.id not in local:
                s.no(st, f"{fn.name}: `{ast.unparse(st)}`: a transfer is name = X[..] or X[..] = name")
            v = local[src.id]
            v = s.sub(v, e, loops, scope) if isinstance(e, ast.Subscript) else v
            if isinstance(t, ast.Name) and t.id not in s.tensors:                                  # a fetch
                if v.st.kind != "tensor":
                    s.no(st, f"{fn.name}: `{ast.unparse(st)}` does not read a tensor of the kernel")
                if s.phase != "fetch":
                    s.no(st, f"{fn.name}: a fetch behind a block or a store of the item: the plan fetches first")
                buf = Store(t.id + "_buf", v.st.dtype, v.dims, "ring" if item else "main")
                s.stores.append(buf)
                s.read.append((v.st.name, st))
                local[t.id] = new = whole(buf, scope)
                if item:
                    s.fetches.append((buf, v))
                else:
                    s.main.append((buf, f"{s.text(new, True)}, {s.text(v, True)}"))
                s.set(st, t.id, new, scope)
            elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id in s.tensors and item:      # a store
                if v.st.kind not in ("ring", "temp"):
                    s.no(st, f"{fn.name}: `{ast.unparse(st)}`: the source is not a buffer of the worker")
                to = s.target(st, t, v, loops)
                if v.st.kind == "temp":
                    if v.scope != scope:
                        s.no(st, f"{fn.name}: {src.id} is not a buffer of the item")
                    s.at(v.st)["slots"] = True
                s.phase = "store"
                s.written.add(to.st.name)
                s.puts.append((v.st.kind == "ring", f"{s.text(to, True)}, {s.text(v, True)}"))
            else:
                s.no(st, f"{fn.name}: `{ast.unparse(st)}` has no rule: name = X[..], or in the item loop X[..] = name")

    # -- the serial program
    def emit(s, line): s.lines.append("    " * s.deep + line)

    def loop(s, node, loops):
        kind, args = s.loop_kinds[id(node)], node.iter.args
        var = node.target.id if isinstance(node.target, ast.Name) else s.no(node, "one loop variable")
        n = ast.unparse(args[0]) if args else ""
        if kind == "items":
            if loops or s.item:
                s.no(node, "one loop that fetches its input, outermost")
            par = ast.literal_eval(args[1]) if len(args) > 1 else None
            share = s.shares.get(n)
            total = str(share[0]) if share else n
            if not share and not (n.isdigit() or n in s.sizes):
                s.no(node, f"{ast.unparse(node.iter)}: neither a size of the kernel nor a share (KERNEL shares)")
            if par is not None and par not in s.plan:
                s.no(node, f"the plan has no {par}")
            R = s.plan[par] if par is not None else None
            s.item = dict(kind=kind, var=var, extent=total, R=R, share=share[1] if share else None, text=var + "_i", count=(var + "_n", str(R)) if R else None)
            return s.item
        if kind == "each":
            if not (n.isdigit() or n in s.sizes) or len(args) != 1:
                s.no(node, f"each({n}): not a size of the kernel")
            return dict(kind=kind, var=var, extent=n, text=var + "_i", count=None)
        s.no(node, f"{ast.unparse(node.iter)}: a loop of the kind {kind} has no rule in this generator")

    def walk(s, body, loops, scope):
        for st in body:
            if isinstance(st, ast.For):
                l = s.loop(st, loops)
                if l["text"] in {x["text"] for x in loops} or st.orelse:
                    s.no(st, f"the loop variable {l['var']} is used twice")
                if l["kind"] == "each":
                    s.emit(f"for {l['text']} in H.serial({l['extent']}):")
                    s.phase = "blocks" if s.phase == "fetch" else s.phase
                    s.deep += 1
                s.walk(st.body, loops + [l], scope + (id(st),))
                if l["kind"] == "each":
                    s.deep -= 1
                else:
                    s.phase = "after"
                continue
            if not isinstance(st, ast.Assign):
                s.no(st, f"`{ast.unparse(st)}` has no rule in this generator")
            if not isinstance(st.value, ast.Call):
                s.no(st, f"start values have no rule in this generator: `{ast.unparse(st)}`")
            if s.phase == "after":
                s.no(st, "a call behind the item loop has no rule in this generator")
            t, name = st.targets[0], st.value.func.id
            outs = [x.id for x in t.elts] if isinstance(t, ast.Tuple) else [t.id]
            args = []
            for a in st.value.args:
                if not isinstance(a, ast.Name):
                    s.no(st, f"the argument `{ast.unparse(a)}` has no rule in this generator: write the slice in the block")
                args.append(whole(s.tensors[a.id]) if a.id in s.tensors else s.get(st, a.id, scope))
            engine, fn, form = s.defs[name]
            if engine == "transfer":
                s.transfer(st, fn, args, outs, loops, scope)
                continue
            if engine != "vector":
                s.no(st, f"{name}: a @{engine} block has no rule in this generator")
            if s.item is None:
                s.no(st, f"{name}: a vector block in front of the item loop has no rule in this generator")
            if s.phase == "store":
                s.no(st, f"{name}: a block behind a store of the item: the plan stores last")
            s.phase = "blocks"
            for a in args:
                if a.st.kind == "tensor":
                    s.read.append((a.st.name, st))
            if form == "equations":
                for o, v in zip(outs, s.call(st, name, args, outs, loops, scope)):
                    s.result(st, o, v, loops, scope)
            else:
                for o, v in zip(outs, s.vector(fn, args, outs, loops, scope)):
                    if v is not None:
                        s.result(st, o, v, loops, scope)

    def run(s):
        """twice: the first pass finds the room, the filling and the slots of the buffers"""
        for _ in range(2):
            s.now, s.lines, s.deep, s.item, s.names, s.stores, s.fetches, s.puts, s.main, s.read, s.phase, s.z = {}, [], 2, None, {}, [], [], [], [], [], "fetch", "z_"
            s.used, s.written = set(), set()
            s.walk(s.kernel.body, [], ())
        if s.item is None:
            raise GenError(f"{s.path}: no loop that fetches its input: a @transfer block that reads a tensor of the kernel in it")
        for t, st in s.read:
            if t in s.written:
                s.no(st, f"{t[:-4]} is read and written: the items are not independent of each other")
        idle = [n for n, t in s.tensors.items() if t.name not in s.written | {r for r, _ in s.read}]
        if idle or set(s.P) - s.used:
            raise GenError(f"{s.path}: never used: {idle + sorted(set(s.P) - s.used)}")
        same = any(x for x, _ in s.puts)
        if s.plan["store"] == "async" and not s.puts:
            raise GenError("the plan stores asynchronously, the program has no store transfer")
        err = [e for n in range(1, 7) for e in ring.check(s.plan, n, same)]
        if err:
            raise GenError(f"the plan {s.plan} is not legal: {err[0]}")
        text = s.source_text(same)
        stored = lambda tree: {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        own = set().union(*(stored(ast.parse(t)) for _, t in s.source.values()))          # inlining: an equal name would be the buffer of the caller
        mine = set().union(*(stored(f) for f in ast.parse(text).body if isinstance(f, ast.FunctionDef) and f.name in ("item_worker", s.kernel.name)))
        both = own & (mine | set(s.sizes) | {t.name for t in s.tensors.values()} | {"workers", "tid", "nworkers"})
        if both:
            raise GenError(f"names of the outer code that a block assigns too: {sorted(both)}")
        return text

    # -- the code of one worker and of the calling thread
    def split(s):
        """(lines that give n_ = items of this worker, z text -> (first index, number of indices or None), number of workers with work)"""
        it, w = s.item, []
        N, R, m = it["extent"], it["R"], it["share"]
        if m:
            w = [f"share_ = H.align_up(H.ceildiv({N}, nworkers), {m})", f"first_, last_ = H.min(tid * share_, {N}), H.min((tid + 1) * share_, {N})",
                 f"n_ = H.ceildiv(last_ - first_, {R})" if R else "n_ = last_ - first_"]
            return w, (lambda z: (f"first_ + {s.par(z)}" + (f" * {R}" if R else ""), "last_")), f"H.min(workers, H.ceildiv({N}, {m}))"
        items = f"H.ceildiv({N}, {R})" if R else N
        w = [f"n_ = H.ceildiv({items} - tid, nworkers)"]
        return w, (lambda z: (f"(tid + {s.par(z)} * nworkers) * {R}" if R else f"tid + {s.par(z)} * nworkers", N)), f"H.min(workers, {items})"

    def source_text(s, same):
        D, L, asy = s.plan["depth"], s.plan["lead"], s.plan["store"] == "async"
        R, var = s.item["R"], s.item["var"]
        head, where, active = s.split()
        out = []
        add = lambda k, t: out.append("    " * k + t)
        slot = lambda z: f"{s.par(z)} % {D}" if D > 1 else "0"

        def begin(k, z, name):
            first, last = where(z)
            add(k, f"{name}_i = {first}")
            if R:
                add(k, f"{name}_n = H.min({R}, {last} - {name}_i)")

        def fetch(k, z, join=True):
            """issue of the fetches of item z (z: a name); a slot that is stored from is free when that store is over"""
            if join and same and asy:
                add(k, f"if {z} >= {D}:")
                for q in range(len(s.puts)):
                    add(k + 1, f"H.wait_dma(out{q}_[{slot(z)}])")
            begin(k, z, "f" + var)
            ren = lambda t: re.sub(rf"\b{var}(_[in])\b", rf"f{var}\1", t)
            s.z = z
            for q, (buf, src) in enumerate(s.fetches):
                add(k, f"in{q}_[{slot(z)}] = H.dma_submit({ren(s.text(whole(buf), True))}, {ren(s.text(src, True))})")
            s.z = "z_"
        local = [b for b in s.stores if b.kind == "temp" and not s.at(b)["slots"] and s.temps == "local"]
        shared = [b for b in s.stores if b not in local]
        tens = [t.name for t in s.tensors.values()]
        worker = [*tens, *(b.name for b in shared), *s.sizes]
        add(0, "@H.worker")
        add(0, f"def item_worker(tid, nworkers, {', '.join(worker)}):")
        for b in local:
            add(1, f'{b.name} = H.alloc_local(({", ".join(s.shape(b))}{"," * (len(b.dims) == 1)}), "{b.dtype}")')
        if local:
            add(1, f"H.annotate_layout({{{', '.join(b.name + ': ROW' for b in local)}}})")
        for h in head:
            add(1, h)
        for q in range(len(s.fetches)):
            add(1, f'in{q}_ = H.alloc_ticket_array({D}, engine="dma")')
        for q in range(len(s.puts)):
            add(1, f'out{q}_ = H.alloc_ticket_array({D if asy else 1}, engine="dma")')
        if L > 0 and s.fetches:
            add(1, f"for p_ in H.serial(0, H.min({L}, n_)):")
            fetch(2, "p_", join=False)                                             # p_ < lead <= depth: the slots are new
        add(1, "for z_ in H.serial(n_):")
        if L == 0 and s.fetches:
            fetch(2, "z_")
        begin(2, "z_", var)
        for q in range(len(s.fetches)):
            add(2, f"H.wait_dma(in{q}_[{slot('z_')}])")
        if asy and not same:
            add(2, f"if z_ >= {D}:")
            for q in range(len(s.puts)):
                add(3, f"H.wait_dma(out{q}_[{slot('z_')}])")
        out.extend(s.lines)
        if L > 0 and s.fetches:
            add(2, f"if z_ + {L} < n_:")
            add(3, f"p_ = z_ + {L}")
            fetch(3, "p_")
        for q, (_, t) in enumerate(s.puts):
            add(2, f"out{q}_[{slot('z_') if asy else 0}] = H.dma_submit({t})")
        if s.puts and not asy:
            for q in range(len(s.puts)):
                add(2, f"H.wait_dma(out{q}_[0])")
        if asy:
            add(1, f"for p_ in H.serial(H.max(0, n_ - {D}), n_):")
            for q in range(len(s.puts)):
                add(2, f"H.wait_dma(out{q}_[{slot('p_')}])")
        out += ["", "", "@H.prim_func",
                f"def {s.kernel.name}({', '.join(t + ': H.Tensor' for t in tens)}, {', '.join(f'{x}={s.default[x]}' for x in s.sizes)}, workers={s.workers}):"]
        add(1, f"H.annotate_layout({{{', '.join(t + ': ROW' for t in tens)}}})")
        for b in shared:
            lead = [] if b.kind == "main" else ["workers", str(D if b.kind == "ring" or asy else 1)] if b.kind == "ring" or s.at(b)["slots"] else ["workers"]
            add(1, f'{b.name} = H.alloc_vtcm(({", ".join(lead + s.shape(b))}{"," * (len(lead + b.dims) == 1)}), "{b.dtype}")')
        if shared:
            add(1, f"H.annotate_layout({{{', '.join(b.name + ': ROW' for b in shared)}}})")
        for b in shared:
            if s.at(b)["fill"]:
                add(1, f"H.fill({b.name}, 0)")
        for q, (_, t) in enumerate(s.main):
            add(1, f"main{q}_ = H.dma_submit({t})")
        for q in range(len(s.main)):
            add(1, f"H.wait_dma(main{q}_)")
        add(1, f"H.work_run(item_worker, {active}, {', '.join(worker)})")
        add(1, "H.drain()")
        blocks = "\n\n\n".join(f"# {n} {v}: derived from the equations of {s.path.name}\n{t}" for n, (v, t) in s.source.items())
        return (f'"""Generated by tw_kernel/steps/ring_generate.py from {s.path.name}; plan {json.dumps(s.plan, sort_keys=True)}.  Do not edit."""\n\n'
                "from tilelang.hexagon import language as H\n\nROW = H.layout.row_major()\n\n\n" + blocks + "\n\n\n" + "\n".join(out) + "\n")


def generate(path, plan, shape, arch="v81", data=None):
    """data: the KERNEL data of a program without a file in schedules/"""
    choice.check_shape(path, arch, shape)
    g = Gen(path, plan, arch, data)
    miss = [x for x in g.sizes if x not in shape]
    if miss:
        raise GenError(f"the shape gives no {miss}")
    g.default = shape
    text = g.run()
    dim = lambda d: int(shape.get(d, d))
    params = dict(entry=g.kernel.name, tensor_specs={t.name: dict(shape=[dim(d[0]) for d in t.dims], dtype=t.dtype) for t in g.tensors.values()},
                  specializations=dict({x: shape[x] for x in g.sizes}, workers=g.workers))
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
