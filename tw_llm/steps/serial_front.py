"""Reads a serial program of examples/<case>.py and gives the solvers the tables they work on.

An example file holds the whole operator: the serial program (a function decorated with @kernel: loops and block calls in serial order),
one line per block (`name = vector(...)` / `matrix(...)` / `transfer(...)`, keyword arguments = data for the generator), one line per on-chip
buffer (`name = buffer(...)`) and the equations of the vector blocks (tw_front @block).  The file is parsed (ast), not run.  A call
`a, b = blk(x, prev(y))` reads x and the value of y from the chunk before, and writes a and b.  A function with @block equations is a
vector block as well; it needs no line of its own.  (The FA / GEMM prefill examples use the docstring form of tw_llm/common.py parse instead.)

The cost model of a case (prices, shapes, plan enumeration, code templates) is in schedules/<case>.py next to this file; it is run in the
namespace that already holds the tables below, so it can use them.

    load("examples/gdn_prefill.py:d3", "step")   ->  a module with the tables of the step solver (program.py), variant d3

Tables by solver:
  step    ENTRY, TENSORS (from the signature of the serial program), HEADS (heads(n)), CHUNK, CHUNKS (chunks(length, size)), BUFFERS
          (buffer(shape, dtype, layout, **options); variant= keeps a buffer only in that variant), BLOCKS (name, engine, place, reads, writes,
          then the keyword arguments of the declaration; place = pre / chunk / post: before, inside or after the chunk loop; reads keep every
          argument, a prev() argument as "<name>@prev")
  lag     ORDER, ENGINE, READS, WRITES of the blocks inside the chunk loop (the item chain; reads: on-chip buffers only), BUFFERS
          (buffer("slot" | "head" | "window")), SOURCES (source= of the item blocks, if given)
  ring    STORES = ("sync",) when no transfer block inside the item loop (items(...)) writes a tensor of the kernel; STORE_FROM_FETCH = True
          when such a store reads a buffer that a transfer block of the same item wrote
  tokens  none (the program is parsed and checked only)
"""
import ast
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECL = ("vector", "matrix", "transfer")


class SerialError(Exception):
    pass


def _lit(n):
    """a literal, or dict(key=literal, ...)"""
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "dict" and not n.args:
        return {k.arg: _lit(k.value) for k in n.keywords}
    return ast.literal_eval(n)


def parse(path):
    path = Path(path)
    tree = ast.parse(path.read_text())
    buffers, decls, kernel, equations = [], {}, None, set()
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Call) \
                and isinstance(n.value.func, ast.Name):
            f, name = n.value.func.id, n.targets[0].id
            if f == "buffer":
                buffers.append((name, [_lit(a) for a in n.value.args], {k.arg: _lit(k.value) for k in n.value.keywords}))
            elif f in DECL:
                if n.value.args:
                    raise SerialError(f"{path}:{n.lineno}: {name} = {f}(...) takes keyword arguments only")
                decls[name] = (f, {k.arg: _lit(k.value) for k in n.value.keywords})
        elif isinstance(n, ast.FunctionDef) and any(isinstance(d, ast.Name) and d.id == "block" or isinstance(d, ast.Call) and getattr(d.func, "id", "") == "block"
                                                    for d in n.decorator_list):
            equations.add(n.name)                         # the equations of a vector block (tw_front @block) declare it as well
        elif isinstance(n, ast.FunctionDef) and any(isinstance(d, ast.Name) and d.id == "kernel" for d in n.decorator_list):
            if kernel is not None:
                raise SerialError(f"{path}: two @kernel functions")
            kernel = n
    if kernel is None:
        raise SerialError(f"{path}: no @kernel function (the serial program)")
    calls, order = [], []

    def walk(body, loops):
        for s in body:
            where = f"{path}:{s.lineno}"
            if isinstance(s, ast.For):
                if not (isinstance(s.iter, ast.Call) and isinstance(s.iter.func, ast.Name)):
                    raise SerialError(f"{where}: a loop runs over heads(..), chunks(..), windows(..), items(..), each(..), tiles(..) or tokens(..)")
                loop = dict(kind=s.iter.func.id, args=[ast.unparse(a) for a in s.iter.args], var=ast.unparse(s.target), id=len(order))
                order.append(("loop", loop))
                walk(s.body, loops + [loop])
                order.append(("end", loop))
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
                continue
            elif isinstance(s, (ast.Assign, ast.Expr)) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name):
                c = s.value
                if isinstance(s, ast.Assign):
                    t = s.targets[0]
                    outs = [x.id for x in t.elts] if isinstance(t, ast.Tuple) else [t.id]
                else:
                    outs = []
                args = []
                for a in c.args:
                    if isinstance(a, ast.Name):
                        args.append((a.id, False))
                    elif isinstance(a, ast.Call) and isinstance(a.func, ast.Name) and a.func.id == "prev" and len(a.args) == 1 and isinstance(a.args[0], ast.Name):
                        args.append((a.args[0].id, True))
                    else:
                        raise SerialError(f"{where}: arguments of a block call are names or prev(name), not `{ast.unparse(a)}`")
                if c.func.id not in decls and c.func.id in equations:
                    decls[c.func.id] = ("vector", {})
                if c.func.id not in decls:
                    raise SerialError(f"{where}: {c.func.id} is not declared (name = vector(...) / matrix(...) / transfer(...), or @block equations)")
                call = dict(block=c.func.id, args=args, outs=outs, loops=list(loops), line=s.lineno, pos=len(order))
                calls.append(call)
                order.append(("call", call))
            else:
                raise SerialError(f"{where}: the serial program has loops and block calls only, not `{ast.unparse(s)}`")
    walk(kernel.body, [])
    called = [c["block"] for c in calls]
    if sorted(set(called)) != sorted(decls) or len(set(called)) != len(called):
        raise SerialError(f"{path}: every declared block is called exactly once (declared {sorted(decls)}, called {called})")
    return dict(path=path, name=kernel.name, params=[a.arg for a in kernel.args.args], buffers=buffers, decls=decls, calls=calls, order=order)


def _in(c, kind):
    return next((l for l in c["loops"] if l["kind"] == kind), None)


def step_tables(p, variant=None):
    loops = {l["kind"]: l for c in p["calls"] for l in c["loops"]}
    ch, hd = loops["chunks"], loops.get("heads")
    t = dict(ENTRY=p["name"], TENSORS=list(p["params"]), CHUNK=int(ch["args"][1]), CHUNKS=f"{ch['args'][0]} // {ch['args'][1]}")
    if hd:
        t["HEADS"] = hd["args"][0]
    buf = {}
    for name, a, kw in p["buffers"]:
        kw = dict(kw)
        v = kw.pop("variant", None)
        if v is not None and v != variant:
            continue
        buf[name] = dict(shape=a[0], dtype=a[1], layout=a[2], **kw)
    t["BUFFERS"] = buf
    start = next(x[1]["id"] for x in p["order"] if x[0] == "loop" and x[1] is ch)
    blocks = []
    for c in p["calls"]:
        eng, kw = p["decls"][c["block"]]
        place = "chunk" if _in(c, "chunks") else "pre" if c["pos"] < start else "post"
        blocks.append(dict(name=c["block"], engine=eng, place=place, reads=[a + "@prev" * pr for a, pr in c["args"]], writes=list(c["outs"]), **kw))
    t["BLOCKS"] = blocks
    return t


def lag_tables(p):
    kinds = {name: a[0] for name, a, kw in p["buffers"]}
    item = [c for c in p["calls"] if _in(c, "chunks")]
    t = dict(ORDER=[c["block"] for c in item], ENGINE={c["block"]: p["decls"][c["block"]][0] for c in item},
             READS={c["block"]: [a + "@prev" * pr for a, pr in c["args"] if a in kinds] for c in item},
             WRITES={c["block"]: [w for w in c["outs"] if w in kinds] for c in item}, BUFFERS=kinds)
    src = {c["block"]: p["decls"][c["block"]][1]["source"] for c in item if "source" in p["decls"][c["block"]][1]}
    if src:
        t["SOURCES"] = src
    return t


def ring_tables(p):
    tensors = set(p["params"])
    item = [c for c in p["calls"] if _in(c, "items")]
    if not item:
        raise SerialError(f"{p['path']}: a ring program has an item loop: for x in items(...)")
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


TABLES = dict(step=step_tables, lag=lambda p, v=None: lag_tables(p), ring=lambda p, v=None: ring_tables(p), tokens=lambda p, v=None: {})


def schedule_of(path):
    return HERE / "schedules" / Path(path).name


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
    if variant:
        vars(m).update(m.VARIANTS[variant])
    if kind == "ring":
        miss = set(m.ITEM_PARAMS) - set(m.PARAMS)
        if miss:
            raise SerialError(f"{path}: item sizes {sorted(miss)} of the serial program have no values in PARAMS of {sch}")
    m.SERIAL = p
    return m
