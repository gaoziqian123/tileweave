"""Input frontend of the in-block lowering: a block written as a small Python function, translated into the problem dict of tw_gen/problems.py
(eqs, consts, axes, facts, runtime, signature, tensors, state, temp).  The body is parsed (ast), never executed.  Nothing downstream changes:
translate(block) is what tw_derive / tw_gen read.

    gqa = fact(2)                                # compile-time integer, divisible by 2
    i = rows()                                   # row axis; its length "rows" is known at run time
    j = cols("kv_rows", pad_to="BC", multiple=64)

    @block(names=dict(p="probabilities"), temp=("scratch", 4))
    def softmax(scores: Tile[f16], mask: Row[f16, i // gqa] = absent(0), m: State[Vec[f32]] = -10000., S: State[Vec[f32]] = 0.):
        s  = where(mask > -16, scores + mask * log2e, -inf)
        m2 = max(m, max_j(s))
        p  = exp2(s - m2)  >> Tile[f16].pad(cols=0)       # an output: its format after >>
        S  = S * r + sum_j(p)                              # a state: reassigned -> old S, new S2 (same buffer)
        m  = m2                                            # a state taking a value computed above: new name m2

Module level (read when @block runs, so i / j may be redefined before the next block):
  i = rows(length="rows", multiple=1)            axes["i"] = (length, None, multiple)
  j = cols(length, pad_to=length, multiple=)     axes["j"] = (length, pad_to, multiple); multiple defaults to the length if it is a number, else 1
  name = fact(d)                                 compile-time integer divisible by d (facts)
  name = scalar()                                run-time integer used in an index, e.g. Row[f32, first_row + i]
  name = const(v)                                a named constant (log2e is known)
Parameters: inputs Fmt[dtype, index..] (default index i); `= absent(v)`: optional, stands for v when not passed; State[Fmt[..]] = init: a state.
Formats: Row | Tile | Vec | Diag, dtypes f16 | f32.  Index None: no leading index (Row[f32, None]: the same row for every i); a constant index (Vec[f32, 0]): one
  value for every row (2026-12-21).  .pad(rows="any" | "kept" | 0 | None, cols=0 | None), .layout("layout").
  .T (inputs): the transposed view of the buffer -- element (i, j) of the block is element (j, i) of the buffer (2026-12-21 derive-allops2).
Functions: where(a > b, x, y), max(a, b), exp2, exp, log, half (round to float16), max_j / sum_j (over the columns), max_i / sum_i / cumsum_i (over the rows).
  pad defaults: inputs none; outputs rows "any" for tile / diag / vec (HMX reads whole 32-row tiles), none for row (the rows behind may be other data).
@block(name=kernel function name, names={python name: buffer parameter}, order=python names first in the signature, temp=(parameter, rows per thread),
       le=[(a, b)]: premise of the caller, input a <= input b at every place (2026-12-21; problem key "order", read by graph.le_facts for R8))
Blocks that are not derived (data movement, matrix-engine products, code of the calling thread, hand-written vector phases) are formulas
as well: @transfer / @matrix / @main / @vector on a function whose parameters are the arguments of its call in the serial program and whose
body assigns every name the call writes.  The body is read, never run and never derived (the block keeps its existing implementation):
  X[a:b, rows]        a slice of a tensor; a loop variable of the serial program stands for its piece      X[...] = y   a store
  a @ b, a.T          matrix product, transpose          x >> Tile[f16]   a change of format, as in @block
  f(x)                a @block of the file (its equations run on x), or plain math (exp, sqrt, tril, inv, diag, cumsum, sigmoid, ...)
Generated, by rule:
  tensors     required inputs, outputs (body order), states (old, new; parameter order), optional inputs
  signature   tid, nworkers, buffers (order= first, then tensor order), temp, index scalars, run-time lengths, compile-time lengths, layouts, facts
  runtime     names in the valid lengths that are not facts and not in the full length, then index scalars
"""
import ast
import inspect
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tw_gen"))
from problem_types import T  # noqa: E402

__all__ = ["block", "vector", "matrix", "transfer", "main", "Formula", "translate", "rows", "cols", "fact", "scalar", "const", "absent", "BlockError",
           "Tile", "Row", "Vec", "Diag", "State", "f16", "f32"]

KNOWN = {"log2e": 1.4426950408889634}
DTYPES = {"f16": "float16", "f32": "float32"}
FORMATS = {"Row": "row", "Tile": "tile", "Vec": "vec", "Diag": "diag"}
CALLS = {"where": 3, "max": 2, "exp2": 1, "max_j": 1, "sum_j": 1,
         "exp": 1, "log": 1, "half": 1, "wide": 1, "sum_i": 1, "max_i": 1, "cumsum_i": 1}     # 2026-12-21 derive-allops2: e^x, ln x (float32), float16 rounding, over i
CALLS["rsqrt"] = 1          # 2026-12-22 qwen35-ops-a: 1 / sqrt(x), float32 (tw_derive device_hexagon RSQRT_FORM)
CALLS["min"] = 2            # min(a, b), as max
AXES = ("i", "j")           # the row and the column index of an element, usable in a condition of where (e.g. where(i > j, x, 0))
BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)


class BlockError(Exception):
    pass


class _Sym:
    """placeholder values: annotations or defaults that Python evaluates (no `from __future__ import annotations`) do not fail"""
    def __getitem__(s, k): return s
    def __getattr__(s, k): return lambda *a, **kw: s
    def _op(s, o): return s
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __floordiv__ = __rfloordiv__ = __mod__ = __rmod__ = _op


class Rows(_Sym):
    def __init__(s, length, multiple): s.length, s.multiple = str(length), multiple


class Cols(_Sym):
    def __init__(s, length, pad_to, multiple): s.length, s.pad_to, s.multiple = str(length), str(pad_to), multiple


class Fact(_Sym):
    def __init__(s, d): s.d = d


class Scalar(_Sym):
    pass


class Const(_Sym):
    def __init__(s, v): s.v = float(v)


def rows(length="rows", multiple=1): return Rows(length, multiple)
def cols(length, pad_to=None, multiple=None):
    return Cols(length, length if pad_to is None else pad_to, multiple if multiple is not None else int(length) if str(length).isdigit() else 1)
def fact(d): return Fact(d)
def scalar(): return Scalar()
def const(v): return Const(v)
def absent(v): return v


Tile = Row = Vec = Diag = State = f16 = f32 = _Sym()


class Block:
    def __init__(s, fn, name, names, order, temp, le=None):
        s.fn, s.name, s.names, s.order, s.temp, s.le = fn, name or fn.__name__, dict(names or {}), order, temp, le
        s.env = {k: v for k, v in fn.__globals__.items() if isinstance(v, (Rows, Cols, Fact, Scalar, Const))}     # snapshot at definition
        s.file, s.first = inspect.getsourcefile(fn), fn.__code__.co_firstlineno

    def __call__(s, *a, **kw):
        raise BlockError(f"block {s.name} is a specification; translate() it")


def block(fn=None, *, name=None, names=None, order=None, temp=None, le=None):
    if fn is not None:
        return Block(fn, name, names, order, temp, le)
    return lambda f: Block(f, name, names, order, temp, le)


class Formula:
    """a block of the serial program that is not derived, written as formulas (see the module docstring); engine: vector | matrix | transfer | main"""
    def __init__(s, fn, engine):
        s.fn, s.engine, s.name = fn, engine, fn.__name__
        s.file, s.first = inspect.getsourcefile(fn), fn.__code__.co_firstlineno
        f = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
        for st in f.body:
            ok = isinstance(st, ast.Assign) and all(isinstance(t, (ast.Name, ast.Subscript)) or isinstance(t, ast.Tuple) and all(
                isinstance(x, (ast.Name, ast.Subscript)) for x in t.elts) for t in st.targets)
            if not ok:
                raise BlockError(f"{s.file}:{s.first + st.lineno - 1}: block {s.name}: a formula block has assignments only, not `{ast.unparse(st)}`")

    def __call__(s, *a, **kw):
        raise BlockError(f"block {s.name} is a formula; it is read, not run")


def vector(fn): return Formula(fn, "vector")
def matrix(fn): return Formula(fn, "matrix")
def transfer(fn): return Formula(fn, "transfer")
def main(fn): return Formula(fn, "main")


# ---------------------------------------------------------------- translation
class _Tr:
    def __init__(s, b):
        s.b = b
        src = textwrap.dedent(inspect.getsource(b.fn))
        s.src = src.splitlines()
        s.f = ast.parse(src).body[0]

    def err(s, node, msg):
        line = s.b.first + (node.lineno - 1 if node is not None else 0)
        raise BlockError(f"{s.b.file}:{line}: block {s.b.fn.__name__}: {msg}")

    # -- formats
    def fmt(s, n, where):
        """annotation -> dict(state, fmt, dtype, index, pad_i, pad_j, layout, set: explicitly given keys)"""
        out = dict(state=False, index=("i",), pad_i=None, pad_j=None, layout=None, view=None, set=set())
        while isinstance(n, ast.Attribute) and n.attr == "T" or isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if isinstance(n, ast.Attribute):                # Row[f16].T: a transposed view
                out["view"] = "T"
                n = n.value
                continue
            m, args, kw = n.func.attr, n.args, {k.arg: k.value for k in n.keywords}
            if m == "pad" and not args and set(kw) <= {"rows", "cols"}:
                for k, v in kw.items():
                    val = s.literal(v, where)
                    ok = ("any", "kept", 0, None) if k == "rows" else (0, None)
                    if val not in ok:
                        s.err(v, f"pad({k}=...) must be one of {ok}, not {val!r}")
                    out["pad_i" if k == "rows" else "pad_j"] = val
                    out["set"].add(k)
            elif m == "layout" and len(args) <= 1 and not kw:
                out["layout"] = s.literal(args[0], where) if args else "layout"
            else:
                s.err(n, f"unknown format method .{m}(...) in {where} (known: .pad(rows=, cols=), .layout(name), .T)")
            n = n.func.value
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == "State":
            inner = s.fmt(n.slice, where)
            inner["state"] = True
            return inner
        if not (isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in FORMATS):
            s.err(n, f"{where}: expected a format Row[..] | Tile[..] | Vec[..] | Diag[..] | State[..], got `{ast.unparse(n)}`")
        items = list(n.slice.elts) if isinstance(n.slice, ast.Tuple) else [n.slice]
        if not (isinstance(items[0], ast.Name) and items[0].id in DTYPES):
            s.err(n, f"{where}: first item of the format must be a dtype {tuple(DTYPES)}, got `{ast.unparse(items[0])}`")
        out.update(fmt=FORMATS[n.value.id], dtype=DTYPES[items[0].id])
        if len(items) > 1:
            for e in items[1:]:
                s.index_names(e, where)
            out["index"] = tuple(ast.unparse(e) for e in items[1:])
            if out["index"] == ("None",):           # Row[f32, None]: no leading index, one row for every i (2026-12-21)
                out["index"] = ()
        return out

    def literal(s, n, where):
        try:
            return ast.literal_eval(n)
        except ValueError:
            s.err(n, f"{where}: expected a literal, got `{ast.unparse(n)}`")

    def index_names(s, e, where):
        for x in ast.walk(e):
            if isinstance(x, ast.Name) and x.id != "i":
                v = s.b.env.get(x.id)
                if isinstance(v, Fact):
                    s.facts.setdefault(x.id, v.d)
                elif isinstance(v, Scalar):
                    s.scalars.setdefault(x.id, None)
                else:
                    s.err(x, f"unknown name `{x.id}` in the index of {where} (declare it at module level: {x.id} = fact(d) or scalar())")

    # -- expressions
    def expr(s, n, env, consts):
        """check the expression, rename references (state reassigned before) -> new ast"""
        for x in ast.walk(n):
            if isinstance(x, ast.BinOp) and not isinstance(x.op, BINOPS):
                s.err(x, f"unsupported operator `{ast.unparse(x)}` (supported: + - * /, where(a > b, x, y), {', '.join(c for c in CALLS if c != 'where')})")
            elif isinstance(x, ast.UnaryOp) and not (isinstance(x.op, ast.USub) and (isinstance(x.operand, ast.Constant) or
                                                                                     (isinstance(x.operand, ast.Name) and (x.operand.id == "inf" or x.operand.id in consts or x.operand.id in KNOWN)))):
                s.err(x, f"unsupported operator `{ast.unparse(x)}` (unary minus only on a constant)")
            elif isinstance(x, (ast.BoolOp, ast.IfExp, ast.Attribute, ast.Subscript, ast.Lambda, ast.Tuple, ast.List, ast.Dict, ast.Set)):
                s.err(x, f"unsupported expression `{ast.unparse(x)}`")
            elif isinstance(x, ast.Call):
                if not (isinstance(x.func, ast.Name) and x.func.id in CALLS):
                    s.err(x, f"unsupported function `{ast.unparse(x.func)}` (supported: {', '.join(CALLS)})")
                if len(x.args) != CALLS[x.func.id] or x.keywords:
                    s.err(x, f"{x.func.id} takes {CALLS[x.func.id]} positional arguments")
                if x.func.id == "where":
                    c = x.args[0]
                    if not (isinstance(c, ast.Compare) and len(c.ops) == 1 and isinstance(c.ops[0], ast.Gt)):
                        s.err(x, "where(c, x, y): the condition must be a single `a > b`")
            elif isinstance(x, ast.Constant) and not isinstance(x.value, (int, float)):
                s.err(x, f"unsupported constant {x.value!r}")
        for x in ast.walk(n):
            if isinstance(x, ast.Compare) and not any(isinstance(c, ast.Call) and c.func.id == "where" and c.args[0] is x for c in ast.walk(n)):
                s.err(x, f"a comparison is allowed only as the condition of where: `{ast.unparse(x)}`")
        calls = {id(c.func) for c in ast.walk(n) if isinstance(c, ast.Call)}

        class Ren(ast.NodeTransformer):
            def visit_Name(_, x):
                if id(x) in calls:
                    return x
                if x.id in env:
                    return ast.copy_location(ast.Name(env[x.id], ast.Load()), x)
                if x.id == "inf" or x.id in AXES:
                    return x
                v = s.b.env.get(x.id)
                if x.id in KNOWN or isinstance(v, Const):
                    consts.setdefault(x.id, KNOWN[x.id] if x.id in KNOWN else v.v)
                    return x
                s.err(x, f"unknown name `{x.id}` (not a parameter, an earlier assignment, a constant (log2e, name = const(v)) or inf)")
        return Ren().visit(n)

    def text(s, st, v, env, consts):
        """the equation text of value v of statement st; outer parentheses written around the whole value are kept"""
        e = ast.unparse(s.expr(v, env, consts))
        line = s.src[v.lineno - 1]
        k = v.col_offset - 1
        while k >= 0 and line[k] == " ":
            k -= 1
        if k >= 0 and line[k] == "(" and line[:k].rstrip().endswith("=") and not e.startswith("("):
            e = f"({e})"
        return e

    # -- the block
    def run(s):
        b, f = s.b, s.f
        s.facts, s.scalars = {}, {}
        if f.args.vararg or f.args.kwarg or f.args.kwonlyargs or f.args.posonlyargs:
            s.err(f, "only plain parameters")
        args = f.args.args
        defaults = [None] * (len(args) - len(f.args.defaults)) + list(f.args.defaults)
        params = {}
        for a, d in zip(args, defaults):
            if a.annotation is None:
                s.err(a, f"parameter `{a.arg}` has no format annotation")
            spec = s.fmt(a.annotation, f"parameter `{a.arg}`")
            spec["node"], spec["init"], spec["absent"] = a, None, None
            if spec["view"] and (spec["state"] or d is not None):
                s.err(a, f"`{a.arg}`: a transposed view (.T) is a plain input")
            if spec["state"]:
                if d is None:
                    s.err(a, f"state `{a.arg}` needs its first value: `{a.arg}: State[..] = value`")
                spec["init"] = float(s.literal(d, f"the first value of `{a.arg}`"))
            elif d is not None:
                if not (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "absent" and len(d.args) == 1):
                    s.err(d, f"default of input `{a.arg}` must be absent(value)")
                spec["absent"] = float(s.literal(d.args[0], f"absent() of `{a.arg}`"))
            params[a.arg] = spec
        env = {k: k for k in params}               # python name -> current equation name
        eqs, consts, outs, locals_, newstate, used = [], {}, {}, {}, {}, set()
        for st in f.body:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue
            if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
                s.err(st, f"only `name = expression [>> Format]` statements, got `{ast.unparse(st)}`")
            t, v, spec = st.targets[0].id, st.value, None
            if isinstance(v, ast.BinOp) and isinstance(v.op, ast.RShift):
                spec, v = s.fmt(v.right, f"the output `{t}`"), v.left
                if spec["state"]:
                    s.err(st, f"`{t}`: State[..] is for parameters only")
                if spec["view"]:
                    s.err(st, f"`{t}`: a transposed view (.T) is for inputs only")
            for x in ast.walk(v):
                if isinstance(x, ast.Name) and x.id in env:
                    used.add(env[x.id])
            if t in params and params[t]["state"]:
                if t in newstate:
                    s.err(st, f"state `{t}` is reassigned twice")
                if spec is not None:
                    s.err(st, f"state `{t}`: its format is the parameter's; no >> here")
                if isinstance(v, ast.Name) and v.id in locals_ and v.id not in outs:      # m = m2: the new value is named by the local
                    new = v.id
                else:
                    new = t + "2"
                    while new in env.values() or new in params or new in locals_:
                        new += "_"
                    eqs.append(f"{new} = {s.text(st, v, env, consts)}")
                    locals_[new] = st
                newstate[t] = new
                env[t] = new
                continue
            if t in params:
                s.err(st, f"`{t}` is an input parameter; it cannot be assigned")
            if t in locals_ or t in env:
                s.err(st, f"`{t}` is assigned twice (only states may be reassigned)")
            eqs.append(f"{t} = {s.text(st, v, env, consts)}")
            locals_[t], env[t] = st, t
            if spec is not None:
                outs[t] = spec
        for k, sp in params.items():
            if sp["state"] and k not in newstate:
                s.err(sp["node"], f"state `{k}` is never reassigned (write `{k} = <new value>` in the body)")
        for k, st in locals_.items():
            if k not in outs and k not in used and k not in newstate.values():
                s.err(st, f"`{k}` is never used and has no output format (write `{k} = ... >> Tile[f16]` or another format)")
        known = set(params) | set(locals_)
        for k in b.names:
            if k not in known:
                s.err(None, f"names= refers to `{k}`, not a parameter or an assignment of the block")

        # tensors: required inputs, outputs, states (old, new), optional inputs
        P = lambda k: b.names.get(k, k)
        mk = lambda param, sp, **kw: T(param, sp["dtype"], sp["fmt"], sp["index"], sp["pad_i"], sp["pad_j"], layout=sp["layout"], view=sp.get("view"), **kw)
        tensors = {}
        for k, sp in params.items():
            if not sp["state"] and sp["absent"] is None:
                tensors[k] = mk(P(k), sp)
        for k, sp in outs.items():
            sp = dict(sp)
            if "rows" not in sp["set"]:
                sp["pad_i"] = "any" if sp["fmt"] in ("tile", "diag", "vec") else None
            tensors[k] = mk(P(k), sp)
        for k, sp in params.items():
            if sp["state"]:
                tensors[k] = mk(P(k), sp, init=sp["init"])
                tensors[newstate[k]] = mk(P(k), dict(sp, pad_i=sp["pad_i"] if "rows" in sp["set"] else "any" if sp["fmt"] != "row" else None))
        for k, sp in params.items():
            if not sp["state"] and sp["absent"] is not None:
                tensors[k] = mk(P(k), sp, absent=sp["absent"])

        # axes, lengths, facts
        i, j = b.env.get("i"), b.env.get("j")
        if not isinstance(i, Rows) or not isinstance(j, Cols):
            s.err(f, "declare the axes before the block at module level: i = rows(..), j = cols(..)")
        names = lambda text: [x.id for x in ast.walk(ast.parse(text, mode="eval")) if isinstance(x, ast.Name)]
        lengths, ctime = [], []
        for text, full in ((i.length, "0"), (j.length, j.pad_to)):
            for n in names(text):
                if isinstance(b.env.get(n), Fact):
                    s.facts.setdefault(n, b.env[n].d)
                elif n not in names(full) and n not in lengths:
                    lengths.append(n)
        for n in names(j.pad_to):
            if isinstance(b.env.get(n), Fact):
                s.facts.setdefault(n, b.env[n].d)
            elif n not in ctime:
                ctime.append(n)
        facts = {}                                  # order: axes first, then indices
        for text in (i.length, j.length, j.pad_to):
            for n in names(text):
                if n in s.facts:
                    facts.setdefault(n, s.facts[n])
        facts.update({k: v for k, v in s.facts.items() if k not in facts})
        runtime = tuple(lengths + list(s.scalars))

        # signature
        first = b.order.split() if isinstance(b.order, str) else list(b.order or ())
        for k in first:
            if k not in tensors:
                s.err(None, f"order= refers to `{k}`, not a tensor of the block")
        buffers = []
        for k in first + list(tensors):
            if tensors[k].param not in buffers:
                buffers.append(tensors[k].param)
        layouts = []
        for t in tensors.values():
            if t.layout and t.layout not in layouts:
                layouts.append(t.layout)
        args = buffers + ([b.temp[0]] if b.temp else []) + list(s.scalars) + lengths + ctime + layouts + list(facts)
        out = dict(eqs="\n".join(eqs), consts=consts, axes=dict(i=(i.length, None, i.multiple), j=(j.length, j.pad_to, j.multiple)), facts=facts,
                   runtime=runtime, signature=f"def {b.name}(tid, nworkers, {', '.join(args)}):", tensors=tensors,
                   state={k: newstate[k] for k in params if k in newstate}, temp=tuple(b.temp) if b.temp else None)
        if b.le:                                    # premise of the caller: input a <= input b at every place (graph.le_facts, R8)
            for a_, b_ in b.le:
                if a_ not in tensors or b_ not in tensors:
                    s.err(f, f"le= names `{a_}` / `{b_}`: not tensors of the block")
            out["order"] = tuple((a_, b_) for a_, b_ in b.le)
        return out


def translate(b):
    """the problem dict (tw_gen/problems.py format) of a @block"""
    if not isinstance(b, Block):
        raise BlockError(f"translate() takes a @block, not {type(b).__name__}")
    return _Tr(b).run()
