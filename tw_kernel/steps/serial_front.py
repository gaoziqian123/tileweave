"""Reads a serial program of examples/<case>.py and gives the solvers the tables they work on.

An example file holds the serial program (a function decorated with @kernel: loops and block calls in serial order) and the formulas of its
blocks: @block (equations of a vector block, tw_front/lang.py) or @vector / @matrix / @transfer / @main (a composition of @block calls, or
an operation of an engine).  The decorator gives the engine of a block.  The file is parsed (ast), not run.  A call `a, b = blk(x, prev(y))`
reads x and the value of y from the chunk before, and writes a and b; `x[t]` as an argument is the piece of x at a loop variable;
`a, b = 0, 0` gives start values.  A vector block that is no composition of @block calls is refused (check_formulas).  (The FA / GEMM prefill examples are read by tw_kernel/common.py parse.)

The tool-side data of a case are in schedules/<case>.py next to this file: the cost model (prices, shapes, plan enumeration, code templates),
and for a kernel generator the tensors, workers and block variants (KERNEL); the blocks and buffers of a step program come from
step_blocks.py.  It is run in the namespace that already holds the tables below, so it can use them.

    load("examples/gdn_prefill.py", "step")   ->  a module with the tables of the step solver (program.py)

Tables by solver:
  step    ENTRY, TENSORS (from the signature of the serial program), HEADS (the loop around the chain), CHUNK, CHUNKS (steps(length, size)), BLOCKS (name,
          engine, place, reads, writes; place = pre / chunk / post: before, inside or after
          the chunk loop; reads keep every argument, a prev() argument as "<name>@prev")
  lag     ORDER, ENGINE, READS, WRITES of the blocks inside the chunk and the head loop (the item chain; reads: on-chip buffers only) and BUFFERS, the kind of
          every on-chip buffer: "head" when read through prev(), "window" when written before the chain, else "slot"
  ring    STORES = ("sync",) when no transfer block inside the item loop writes a tensor of the kernel; STORE_FROM_FETCH = True
          when such a store reads a buffer that a transfer block of the same item wrote
"""
import ast
import re
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINES = ("vector", "matrix", "transfer", "main")


class SerialError(Exception):
    pass


def _deco(d):
    return d.id if isinstance(d, ast.Name) else d.func.id if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) else None


def definitions(tree):
    """{name: (engine, function node, "formula" | "equations")} of the blocks defined at module level"""
    defs = {}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            ds = [_deco(d) for d in n.decorator_list]
            if "block" in ds:
                defs[n.name] = ("vector", n, "equations")
            elif ds and ds[0] in ENGINES:
                defs[n.name] = (ds[0], n, "formula")
    return defs


PLAIN = ("zeros", "concat", "sqrt")      # allowed beside the calls of @block equations: a constant fill, two buffers read as one, constants


def column_range(fn):
    """{range name: (block, argument)} of the statements of fn that say "the range from the first to behind the last column j that a block marks":
        u = block(x);  e = max_j(where(u > 0, j + 1, 0));  r = min_j(where(u > 0, j, e)), e
    (names free, the last two may be one block behind each other only), and the ids of the nodes of the last two (tw_kernel/derived.py span has the code)"""
    made, ends, out, known = {}, {}, {}, set()
    for st in fn.body:
        if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
            continue
        t, v = st.targets[0].id, st.value
        text = ast.unparse(v)
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and len(v.args) == 1 and isinstance(v.args[0], ast.Name):
            made[t] = (v.func.id, v.args[0].id)
        for u in made:
            if text == f"max_j(where({u} > 0, j + 1, 0))":
                ends[t] = u
                known.add(st)
            for e, w in ends.items():
                if w == u and text == f"(min_j(where({u} > 0, j, {e})), {e})":
                    out[t] = made[u]
                    known.add(st)
    return out, ({id(x) for st in known for x in ast.walk(st)} if out else set())


def check_formulas(path, tree):
    """every vector / main block is a composition of @block calls (what has no equations has no derived code)"""
    defs = definitions(tree)
    blocks = {n for n, (_, _, form) in defs.items() if form == "equations"}
    for name, (eng, fn, form) in defs.items():
        if form != "formula" or eng not in ("vector", "main"):
            continue
        skip = column_range(fn)[1]
        for st in fn.body:
            index = {id(y) for x in ast.walk(st) if isinstance(x, ast.Subscript) for y in ast.walk(x.slice)}
            for x in ast.walk(st):
                if id(x) in skip or id(x) in index:
                    continue
                math = isinstance(x, (ast.BinOp, ast.UnaryOp, ast.Compare)) and any(isinstance(y, ast.Name) and y.id not in PLAIN for y in ast.walk(x))
                if math or isinstance(x, ast.Attribute) or isinstance(x, ast.Call) and not (isinstance(x.func, ast.Name) and x.func.id in blocks | set(PLAIN)):
                    raise SerialError(f"{path}:{fn.lineno}: {name}: `{ast.unparse(x)}` is not a @block call: write it as equations")


def assigned(fn):
    """the names a formula block assigns (a store X[...] = y assigns X)"""
    out = set()
    for st in fn.body:
        for t in st.targets if isinstance(st, ast.Assign) else []:
            for x in t.elts if isinstance(t, ast.Tuple) else [t]:
                while isinstance(x, ast.Subscript):
                    x = x.value
                if isinstance(x, ast.Name):
                    out.add(x.id)
    return out


def check_call(where, name, defs, args, outs):
    """a formula block: its parameters are the arguments of the call, its body assigns every name the call writes"""
    if name not in defs:
        raise SerialError(f"{where}: {name} is not defined (@block equations, or @vector / @matrix / @transfer / @main formulas)")
    eng, fn, form = defs[name]
    if form == "formula":
        params = [a.arg for a in fn.args.args]
        if params != list(args):
            raise SerialError(f"{where}: {name} is called with ({', '.join(args)}), its formulas take ({', '.join(params)})")
        miss = [w for w in outs if w not in assigned(fn)]
        if miss:
            raise SerialError(f"{where}: the formulas of {name} do not assign {miss}")
    return eng


def piece(a, loops):
    """x[t], x[:, t] as an argument, t a loop variable: the piece of x at t -> x"""
    if isinstance(a, ast.Subscript) and isinstance(a.value, ast.Name):
        ix = a.slice.elts if isinstance(a.slice, ast.Tuple) else [a.slice]
        if all(isinstance(x, ast.Name) and x.id in loops or isinstance(x, ast.Slice) and x.lower is x.upper is x.step is None for x in ix):
            return a.value
    return a


def _number(x):
    return isinstance(x, ast.Constant) and isinstance(x.value, (int, float)) or isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub) and _number(x.operand)


def start_values(s):
    """maxima, sums = -10000, 0"""
    return isinstance(s, ast.Assign) and all(_number(x) for x in (s.value.elts if isinstance(s.value, ast.Tuple) else [s.value]))


def loop_kinds(kernel, defs, path=""):
    """{id of a For node: what the loop is for the generators}, found from the values that go from turn to turn (the program says each(n) or
    steps(length, size) only):
      with a prev(..): a value goes along a loop over pieces, the chain
        chunks   steps(length, size), size a number: the loop of the chain        windows  steps(length): pieces of a length that the solver chooses
        heads    the each loop next around a prev(..) (one chain per turn, independent of each other), and an each loop outside the chain
        each     any other each loop
      without one:
        items    the loop that has a @transfer block with a tensor of the kernel in its own body: its turns fetch their input, the workers share them
                 (the generator checks that they do not depend on each other)
        heads    an each loop without inner loops that has a @matrix block: a chain of blocks per turn without a value for the next turn (lag generator)
        each, steps  as written"""
    fors = [n for n in ast.walk(kernel) if isinstance(n, ast.For)]
    where = lambda n: f"{path}:{n.lineno}"
    for n in fors:
        f = n.iter.func.id if isinstance(n.iter, ast.Call) and isinstance(n.iter.func, ast.Name) else None
        if f not in ("each", "steps") or len(n.iter.args) not in ((1,) if f == "each" else (1, 2)) or f == "each" and n.iter.keywords:
            raise SerialError(f"{where(n)}: a loop runs over each(n) or steps(length, size), not `{ast.unparse(n.iter)}`")
    is_prev = lambda x: isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "prev"
    chained = lambda n: any(is_prev(x) for x in ast.walk(n))
    out = {}
    if chained(kernel):
        inside = {id(y) for n in fors if n.iter.func.id == "steps" for y in ast.walk(n) if y is not n}
        for n in fors:
            if n.iter.func.id == "steps":
                out[id(n)] = "chunks" if len(n.iter.args) == 2 else "windows"
            else:
                last = chained(n) and not any(isinstance(y, ast.For) and y is not n and y.iter.func.id == "each" and chained(y) for y in ast.walk(n))
                out[id(n)] = "heads" if last or id(n) not in inside else "each"
        return out
    tensors = {a.arg for a in kernel.args.args}
    for n in fors:
        calls = [s.value for s in n.body if isinstance(s, (ast.Assign, ast.Expr)) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name)]
        fetch = any(defs.get(c.func.id, ("",))[0] == "transfer" and any(isinstance(a, ast.Name) and a.id in tensors for a in c.args) for c in calls)
        alone = n.iter.func.id == "each" and n in kernel.body and not any(isinstance(y, ast.For) and y is not n for y in ast.walk(n))
        product = any(defs.get(c.func.id, ("",))[0] == "matrix" for c in calls)
        out[id(n)] = "heads" if alone and product and not fetch else "items" if fetch else n.iter.func.id
    return out


def tensor_lengths(kernel, path):
    """{tensor: [length of every dimension]}: from the annotations of the kernel ("float16[M, K]"), else KERNEL tensors of the schedule file"""
    out = {}
    for a in kernel.args.args:
        m = isinstance(a.annotation, ast.Constant) and re.match(r"\w+\[(.*?)\]", str(a.annotation.value))
        if m:
            out[a.arg] = [x.strip() for x in m[1].split(",")]
    f = schedule_of(path)
    if not out and f.exists():
        for n in ast.parse(f.read_text()).body:
            if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "KERNEL" and isinstance(n.value, ast.Dict):
                d = {ast.unparse(k): v for k, v in zip(n.value.keys, n.value.values)}.get("'tensors'")
                out = {t: [str(x) for x in v[1:]] for t, v in ast.literal_eval(d).items()} if d is not None else {}
    return out


def check_lengths(kernel, defs, path):
    """a loop variable v of a loop over n, or v % m, as an index of a tensor: the dimension it stands at has the length n, or m.  Y[cols, rows] for Y[M, N] is refused.
    Looked at: the slices in the calls of the serial program and in the formulas of the blocks, with the loops around the call"""
    lengths = tensor_lengths(kernel, path)

    def slices(node, loops):
        for x in ast.walk(node):
            if not (isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name) and x.value.id in lengths):
                continue
            dims, ix = lengths[x.value.id], x.slice.elts if isinstance(x.slice, ast.Tuple) else [x.slice]
            if len(ix) > len(dims):
                raise SerialError(f"{path}:{x.lineno}: `{ast.unparse(x)}`: {x.value.id} has {len(dims)} dimensions")
            for n, (e, d) in enumerate(zip(ix, dims)):
                turn = isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mod) and isinstance(e.left, ast.Name) and e.left.id in loops
                got = ast.unparse(e.right) if turn else loops.get(e.id) if isinstance(e, ast.Name) else None
                if got is not None and got != d:
                    raise SerialError(f"{path}:{x.lineno}: `{ast.unparse(x)}`: {ast.unparse(e)} runs over {got}, dimension {n} of {x.value.id}[{', '.join(dims)}] has the length {d}")

    def walk(body, loops):
        for s in body:
            if isinstance(s, ast.For):
                n = ast.unparse(s.iter.args[0])
                walk(s.body, {**loops, s.target.id: loops.get(n, n)})              # pieces of a piece: the length of the whole
            elif isinstance(s, (ast.Assign, ast.Expr)) and isinstance(s.value, ast.Call):
                slices(s.value, loops)
                f = defs.get(getattr(s.value.func, "id", None))
                if f and f[2] == "formula":
                    for st in f[1].body:
                        slices(st, loops)
    walk(kernel.body, {})


def parse(path):
    path = Path(path)
    tree = ast.parse(path.read_text())
    check_formulas(path, tree)
    defs = definitions(tree)
    kernel = [n for n in tree.body if isinstance(n, ast.FunctionDef) and any(isinstance(d, ast.Name) and d.id == "kernel" for d in n.decorator_list)]
    if len(kernel) != 1:
        raise SerialError(f"{path}: one @kernel function (the serial program), not {len(kernel)}")
    kernel = kernel[0]
    kinds = loop_kinds(kernel, defs, path)
    check_lengths(kernel, defs, path)
    calls, order, decls = [], [], {}

    def walk(body, loops):
        for s in body:
            where = f"{path}:{s.lineno}"
            if isinstance(s, ast.For):
                if not (isinstance(s.iter, ast.Call) and isinstance(s.iter.func, ast.Name)):
                    raise SerialError(f"{where}: a loop runs over each(n) or steps(length, size)")
                loop = dict(kind=kinds[id(s)], args=[ast.unparse(a) for a in s.iter.args], var=ast.unparse(s.target), id=len(order))
                order.append(("loop", loop))
                walk(s.body, loops + [loop])
                order.append(("end", loop))
            elif isinstance(s, (ast.Assign, ast.Expr)) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name):
                c = s.value
                if isinstance(s, ast.Assign):
                    t = s.targets[0]
                    outs = [x.id for x in t.elts] if isinstance(t, ast.Tuple) else [t.id]
                else:
                    outs = []
                args = []
                for a in c.args:
                    a = piece(a, [l["var"] for l in loops])
                    if isinstance(a, ast.Name):
                        args.append((a.id, False))
                    elif isinstance(a, ast.Call) and isinstance(a.func, ast.Name) and a.func.id == "prev" and len(a.args) == 1 and isinstance(a.args[0], ast.Name):
                        args.append((a.args[0].id, True))
                    else:
                        raise SerialError(f"{where}: arguments of a block call are names, name[loop variable] or prev(name), not `{ast.unparse(a)}`")
                decls[c.func.id] = (check_call(where, c.func.id, defs, [a for a, _ in args], outs), {})
                call = dict(block=c.func.id, args=args, nodes=list(c.args), outs=outs, loops=list(loops), line=s.lineno, pos=len(order))
                calls.append(call)
                order.append(("call", call))
            elif start_values(s):
                pass                                        # start values: maxima, sums = -10000, 0
            else:
                raise SerialError(f"{where}: the serial program has loops and block calls only, not `{ast.unparse(s)}`")
    walk(kernel.body, [])
    for c in calls:
        c["flat"] = "chunks" not in kinds.values()
    called = [c["block"] for c in calls]
    formulas = sorted(n for n, (_, _, form) in defs.items() if form == "formula")
    if len(set(called)) != len(called) or set(formulas) - set(called):
        raise SerialError(f"{path}: every block is called once and every formula block is called (called {called}, formulas {formulas})")
    return dict(path=path, name=kernel.name, params=[a.arg for a in kernel.args.args], decls=decls, calls=calls, order=order)


def _in(c, kind):
    return next((l for l in c["loops"] if l["kind"] == kind), None)


def step_tables(p, variant=None):
    loops = {l["kind"]: l for c in p["calls"] for l in c["loops"]}
    ch, hd = loops["chunks"], loops.get("heads")
    t = dict(ENTRY=p["name"], TENSORS=list(p["params"]), CHUNK=int(ch["args"][1]), CHUNKS=f"{ch['args'][0]} // {ch['args'][1]}")
    if hd:
        t["HEADS"] = hd["args"][0]
    start = next(x[1]["id"] for x in p["order"] if x[0] == "loop" and x[1] is ch)
    blocks = []
    for c in p["calls"]:
        eng, kw = p["decls"][c["block"]]
        place = "chunk" if _in(c, "chunks") else "pre" if c["pos"] < start else "post"
        blocks.append(dict(name=c["block"], engine=eng, place=place, reads=[a + "@prev" * pr for a, pr in c["args"]], writes=list(c["outs"]), **kw))
    t["BLOCKS"] = blocks
    return t


def _chain(c):
    """a call of the item chain: inside the chunk loop, per head; without a chunk loop: per head"""
    return _in(c, "heads") and (_in(c, "chunks") or c["flat"])


def buffer_kinds(p):
    """on-chip buffers of a lag program (written by a block, used by the item chain): "head" (read through prev(): carried per head),
    "slot" (written in the chain), "window" (written before it) and "once" (written outside all loops)"""
    prev = {a for c in p["calls"] for a, pr in c["args"] if pr}
    used = {x for c in p["calls"] if _chain(c) for x in [a for a, _ in c["args"]] + c["outs"]}
    kinds = {}
    for c in p["calls"]:
        for w in c["outs"]:
            if w not in p["params"] and w in used:
                kinds.setdefault(w, "head" if w in prev else "slot" if _chain(c) else "window" if c["loops"] else "once")
    return kinds


def lag_tables(p):
    kinds = buffer_kinds(p)
    item = [c for c in p["calls"] if _chain(c)]
    return dict(BUFFERS=kinds, ORDER=[c["block"] for c in item], ENGINE={c["block"]: p["decls"][c["block"]][0] for c in item},
                READS={c["block"]: [a + "@prev" * pr for a, pr in c["args"] if a in kinds] for c in item},
                WRITES={c["block"]: [w for w in c["outs"] if w in kinds] for c in item})


def ring_tables(p):
    tensors = set(p["params"])
    item = [c for c in p["calls"] if _in(c, "items")]
    if not item:
        raise SerialError(f"{p['path']}: a ring program has a loop that fetches its input: a @transfer block that reads a tensor of the kernel in it")
    dma = [c for c in item if p["decls"][c["block"]][0] == "transfer"]
    stores = [c for c in dma if set(c["outs"]) & tensors]
    fetched = {w for c in dma if c not in stores for w in c["outs"]}
    t = {}
    if not stores:
        t["STORES"] = ("sync",)
    if any(a in fetched for c in stores for a, _ in c["args"]):
        t["STORE_FROM_FETCH"] = True
    t["ITEM_PARAMS"] = sorted({a.strip("\"'") for c in item for l in c["loops"] if l["kind"] == "items" for a in l["args"][1:]})
    return t


TABLES = dict(step=step_tables, lag=lambda p, v=None: lag_tables(p), ring=lambda p, v=None: ring_tables(p))


def schedule_of(path):
    """Ascend schedules are local. Hexagon and legacy programs can use the shared schedules."""
    own = Path(path).resolve().parent / "schedules" / Path(path).name
    if own.exists() or own.parent.parent.parts[-2:] == ("examples", "ascend"):
        return own
    return HERE / "schedules" / own.name


def load(spec, kind):
    """spec: examples/<case>.py, optionally :<variant>.  A module with the tables of the program and its cost model (schedules/<case>.py)."""
    spec = str(spec)
    path, _, variant = spec.partition(":") if not Path(spec).exists() else (spec, "", "")
    p = parse(path)
    sch = schedule_of(path)
    m = types.ModuleType(f"{kind}_{Path(path).stem}")
    m.__file__ = str(sch)
    vars(m).update(TABLES[kind](p, variant or None))
    exec(compile(sch.read_text(), str(sch), "exec"), vars(m))
    vars(m).pop("BLOCK_ABI", None)                 # data of the block frontend (tw_front/lang.py), not of a solver
    vars(m).pop("KERNEL", None)                    # data of the kernel generator (ring_generate.py)
    if variant:
        vars(m).update(m.VARIANTS[variant])
    if kind == "ring":
        miss = set(m.ITEM_PARAMS) - set(m.PARAMS)
        if miss:
            raise SerialError(f"{path}: item sizes {sorted(miss)} of the serial program have no values in PARAMS of {sch}")
    m.SERIAL = p
    return m
