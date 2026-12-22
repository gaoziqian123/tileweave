"""Reads a serial program of examples/<case>.py and gives the solvers the tables they work on.

An example file holds the serial program (a function decorated with @kernel: loops and block calls in serial order) and the formulas of its
blocks: @block (equations of a vector block, tw_front/lang.py) or @vector / @matrix / @transfer / @main (formulas of a block that keeps its
implementation).  The decorator gives the engine of a block.  The file is parsed (ast), not run.  A call `a, b = blk(x, prev(y))` reads x
and the value of y from the chunk before, and writes a and b.  (The FA / GEMM prefill examples are read by tw_llm/common.py parse.)

The tool-side data of a case are in schedules/<case>.py next to this file: the cost model (prices, shapes, plan enumeration, code templates),
the on-chip buffers of a step / lag program (BUFFERS) and the generator data of the blocks (BLOCK_CALLS, step programs).  It is run in the
namespace that already holds the tables below, so it can use them.

    load("examples/gdn_prefill.py:d3", "step")   ->  a module with the tables of the step solver (program.py), variant d3

Tables by solver:
  step    ENTRY, TENSORS (from the signature of the serial program), HEADS (heads(n)), CHUNK, CHUNKS (chunks(length, size)), BLOCKS (name,
          engine, place, reads, writes, then the generator data of BLOCK_CALLS[name]; place = pre / chunk / post: before, inside or after
          the chunk loop; reads keep every argument, a prev() argument as "<name>@prev")
  lag     ORDER, ENGINE, READS, WRITES of the blocks inside the chunk loop (the item chain; reads: on-chip buffers only).  The kind of an
          on-chip buffer follows from the program: "head" when read through prev(), "window" when written before the chunk loop, else
          "slot"; BUFFERS of schedules/<case>.py must agree
  ring    STORES = ("sync",) when no transfer block inside the item loop (items(...)) writes a tensor of the kernel; STORE_FROM_FETCH = True
          when such a store reads a buffer that a transfer block of the same item wrote
  tokens  none (the program is parsed and checked only)
"""
import ast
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


def parse(path):
    path = Path(path)
    tree = ast.parse(path.read_text())
    defs = definitions(tree)
    kernel = [n for n in tree.body if isinstance(n, ast.FunctionDef) and any(isinstance(d, ast.Name) and d.id == "kernel" for d in n.decorator_list)]
    if len(kernel) != 1:
        raise SerialError(f"{path}: one @kernel function (the serial program), not {len(kernel)}")
    kernel = kernel[0]
    calls, order, decls = [], [], {}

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
                decls[c.func.id] = (check_call(where, c.func.id, defs, [a for a, _ in args], outs), {})
                call = dict(block=c.func.id, args=args, outs=outs, loops=list(loops), line=s.lineno, pos=len(order))
                calls.append(call)
                order.append(("call", call))
            else:
                raise SerialError(f"{where}: the serial program has loops and block calls only, not `{ast.unparse(s)}`")
    walk(kernel.body, [])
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


def buffer_kinds(p):
    """on-chip buffers of a lag program (written by a block, used inside the chunk loop): "head" (read through prev(): carried per head),
    "window" (written before the chunk loop), and "slot" (written inside it)"""
    prev = {a for c in p["calls"] for a, pr in c["args"] if pr}
    used = {x for c in p["calls"] if _in(c, "chunks") for x in [a for a, _ in c["args"]] + c["outs"]}
    kinds = {}
    for c in p["calls"]:
        for w in c["outs"]:
            if w not in p["params"] and w in used:
                kinds.setdefault(w, "head" if w in prev else "slot" if _in(c, "chunks") else "window")
    return kinds


def lag_tables(p):
    kinds = buffer_kinds(p)
    item = [c for c in p["calls"] if _in(c, "chunks")]
    return dict(ORDER=[c["block"] for c in item], ENGINE={c["block"]: p["decls"][c["block"]][0] for c in item},
                READS={c["block"]: [a + "@prev" * pr for a, pr in c["args"] if a in kinds] for c in item},
                WRITES={c["block"]: [w for w in c["outs"] if w in kinds] for c in item})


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
    if kind == "step":                             # generator data of the blocks (schedules/<case>.py) after the tables of the program
        data = vars(m).pop("BLOCK_CALLS")
        if sorted(data) != sorted(b["name"] for b in m.BLOCKS):
            raise SerialError(f"{sch}: BLOCK_CALLS has {sorted(data)}, the program calls {sorted(b['name'] for b in m.BLOCKS)}")
        for b in m.BLOCKS:
            b.update(data[b["name"]])
    if kind == "lag" and dict(m.BUFFERS) != buffer_kinds(p):
        raise SerialError(f"{sch}: BUFFERS {dict(m.BUFFERS)} differ from the buffers of the program {buffer_kinds(p)}")
    if kind == "ring":
        miss = set(m.ITEM_PARAMS) - set(m.PARAMS)
        if miss:
            raise SerialError(f"{path}: item sizes {sorted(miss)} of the serial program have no values in PARAMS of {sch}")
    m.SERIAL = p
    return m
