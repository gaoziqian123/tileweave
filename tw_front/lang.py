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
  i = rows(length="rows", multiple=1)            axes["i"] = (length, None, multiple); multiple as for cols
  j = cols(length, pad_to=length, multiple=)     axes["j"] = (length, pad_to, multiple); multiple defaults to the length if it is a number, else 1
  name = fact(d)                                 compile-time integer divisible by d (facts)
  name = scalar()                                run-time integer used in an index, e.g. Row[f32, first_row + i]
  name = const(v)                                a named constant (log2e is known)
Parameters: inputs Fmt[dtype, index..] (default index i); `= absent(v)`: optional, stands for v when not passed; State[Fmt[..]] = init: a state.
Formats: Row | Tile | Vec | Diag, dtypes f16 | f32.  Index None: no leading index (Row[f32, None]: the same row for every i); a constant index (Vec[f32, 0]): one
  value for every row (2026-12-21).  .pad(rows="any" | "kept" | 0 | None, cols=0 | None), .layout("layout").
  .T (inputs): the transposed view of the buffer -- element (i, j) of the block is element (j, i) of the buffer (2026-12-21 derive-allops2).
Broadcasting: a Vec is a column, one value per row i, so b * x scales row i of x by b[i]; b.T is a row, x * b.T scales column j by b[j].
  A Row[.., None] is one row used by every i: it scales columns.
Matrix operations (tw_derive/nest.py): a @ b.T, tril(x), tril(x, -1), inverse(I + tril(x, -1)) with I the unit matrix; x.cols(n): a factor with
  its own number of columns.
Functions: where(a > b, x, y), max(a, b), exp2, exp, log, f16(x) and f32(x) (conversion to the type), max_j / sum_j (over the columns), max_i / sum_i / cumsum_i (over the rows).
  pad defaults: inputs none; outputs rows "any" for tile / diag / vec (HMX reads whole 32-row tiles), none for row (the rows behind may be other data).
@block(name=kernel function name, names={python name: buffer parameter}, order=python names first in the signature, temp=(parameter, rows per thread),
       falling=[a]: premise of the caller, the values of input a never rise from row to row (nest.py R43),
       le=[(a, b)]: premise of the caller, input a <= input b at every place (2026-12-21; problem key "order", read by graph.le_facts for R8)); in a file with a serial program
       it is derived from the program and need not be written, see _proven()
       The code of the block does not check a premise and gives finite wrong numbers when it is broken; the checks on the host do: premises() below.
The blocks of the serial program are @block, or a composition written as formulas: @vector / @main (vector threads / calling thread: calls of
@block equations, slices, copies, zeros(m, n)) and @transfer / @matrix (operations of the DMA and the matrix engine, not derived).  The
parameters are the arguments of the call in the serial program, the body assigns every name the call writes.  Formulas are read, never run:
  X[a:b, rows]        a slice of a tensor; a loop variable of the serial program stands for its piece      X[...] = y   a store
  a @ b, a.T          matrix product, transpose          f(x)   a @block of the file: its equations run on x
A @vector / @main contains nothing but calls of @block equations, slices, copies and zeros (checked by tw_kernel/steps/serial_front.py).
The kernel function of a block (tool side): an example holds the mathematics only.  Names of the generated function and its buffers, their order,
scratch, which padding must hold what, the grain of the axes and compile-time sizes are data of the kernel the block is called from, in the
literal BLOCK_ABI of tw_kernel/steps/schedules/<case>.py, {block: dict(..)}; "*" holds for every block of the file:
  name=, names=, order=, temp=, falling=, le=    as the arguments of @block, which a file outside examples/ writes in the decorator
  pad={value: dict(rows=, cols=)}, layout={value: "layout"}, absent={input: value}     as .pad(..), .layout(..), = absent(v)
  i=dict(multiple=), j=dict(pad_to=, multiple=)  the grain of an axis
  sizes={"G": ("gqa", 2)}                        G in the formulas is the compile-time parameter gqa, divisible by 2;  {"q_rows": "tokens"}: a
                                                 run-time length under the name of the parameter
A @block returns its outputs in the order of the body, then its states in the order of the parameters.
Generated, by rule:
  tensors     required inputs, outputs (body order), states (old, new; parameter order), optional inputs
  signature   tid, nworkers, buffers (order= first, then tensor order), temp, index scalars, run-time lengths, compile-time lengths, layouts, facts
  runtime     names in the valid lengths that are not facts and not in the full length, then index scalars
"""
import ast
import inspect
import math
import re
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
         "exp": 1, "log": 1, "f16": 1, "f32": 1, "sum_i": 1, "max_i": 1, "cumsum_i": 1}     # 2026-12-21 derive-allops2: e^x, ln x (float32), float16 rounding, over i
CALLS["rsqrt"] = 1          # 2026-12-22 qwen35-ops-a: 1 / sqrt(x), float32 (tw_derive device_hexagon RSQRT_FORM)
CALLS["min"] = 2            # min(a, b), as max
CALLS["tril"] = (1, 2)      # 2026-12-22 derive-highlevel: matrix operations, tw_derive nest.py
CALLS["inverse"] = 1
arity = lambda f: CALLS[f] if isinstance(CALLS[f], tuple) else (CALLS[f],)
CONVERT = {"f16": "half", "f32": "wide"}      # the conversions under the names of the problem dicts (tw_derive, tw_gen)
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


def rows(length="rows", multiple=None): return Rows(length, multiple if multiple is not None else int(length) if str(length).isdigit() else 1)
def cols(length, pad_to=None, multiple=None):
    return Cols(length, length if pad_to is None else pad_to, multiple if multiple is not None else int(length) if str(length).isdigit() else 1)
def fact(d): return Fact(d)
def scalar(): return Scalar()
def const(v): return Const(v)
def absent(v): return v


Tile = Row = Vec = Diag = State = f16 = f32 = _Sym()


class Block:
    def __init__(s, fn, name, names, order, temp, le=None, falling=None):
        s.fn, s.name, s.names, s.order, s.temp, s.le, s.falling = fn, name or fn.__name__, dict(names or {}), order, temp, le, tuple(falling or ())
        s.env = {k: v for k, v in fn.__globals__.items() if isinstance(v, (Rows, Cols, Fact, Scalar, Const))}     # snapshot at definition
        s.file, s.first = inspect.getsourcefile(fn), fn.__code__.co_firstlineno

    def __call__(s, *a, **kw):
        raise BlockError(f"block {s.name} is a specification; translate() it")


SCHEDULES = Path(__file__).resolve().parent.parent / "tw_kernel/steps/schedules"


def abi_of(file):
    """the literal BLOCK_ABI of the tool-side file of an example ({}: not an example, or none); literals and dict(..) only"""
    here = Path(file).resolve().parent
    f = next((f for f in (here / "schedules" / Path(file).name, SCHEDULES / Path(file).name) if f.exists()), None)          # beside the file: programs of the tests
    example = here.name == "examples" or here.parts[-2:] == ("examples", "hexagon")
    if f is None or not example and f.parent.parent != here:
        return {}
    n = next((n.value for n in ast.parse(f.read_text()).body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "BLOCK_ABI"), None)
    return {} if n is None else eval(compile(ast.Expression(n), str(f), "eval"), {"__builtins__": {}, "dict": dict})


ABI_KEYS = {"name", "names", "order", "temp", "falling", "le", "pad", "layout", "absent", "i", "j", "sizes"}


def with_abi(b):
    """a copy of the block with the data of its kernel function put in (module docstring); an entry may not repeat what the block says itself"""
    tab = abi_of(b.file)
    x = {**tab.get("*", {}), **tab.get(b.fn.__name__, {})}
    if set(x) - ABI_KEYS:
        raise BlockError(f"BLOCK_ABI of {b.fn.__name__}: unknown keys {sorted(set(x) - ABI_KEYS)}")
    if not x:
        return b, {}
    c = Block.__new__(Block)
    vars(c).update(vars(b))
    for k in ("name", "names", "order", "temp", "falling", "le"):
        if k in x:
            if getattr(b, k) and not (k == "name" and b.name == b.fn.__name__):
                raise BlockError(f"{b.file}: block {b.fn.__name__}: {k}= stands in the example and in BLOCK_ABI")
            setattr(c, k, x[k])
    c.env = dict(b.env)
    sizes = {k: v if isinstance(v, tuple) else (v, None) for k, v in x.get("sizes", {}).items()}
    ren = lambda s: re.sub(r"[A-Za-z_]\w*", lambda m: sizes[m[0]][0] if m[0] in sizes else m[0], s)
    for k, (new, d) in sizes.items():
        if d:
            c.env[new] = Fact(d)
    i, j = c.env.get("i"), c.env.get("j")
    if i is not None:
        c.env["i"] = Rows(ren(i.length), x.get("i", {}).get("multiple", i.multiple))
    if j is not None:
        g = x.get("j", {})
        c.env["j"] = Cols(ren(j.length), ren(g.get("pad_to", j.pad_to)), g.get("multiple", j.multiple))
    return c, dict(pad=x.get("pad", {}), layout=x.get("layout", {}), absent=x.get("absent", {}), sizes={k: v[0] for k, v in sizes.items()})


def block(fn=None, *, name=None, names=None, order=None, temp=None, le=None, falling=None):
    if fn is not None:
        return Block(fn, name, names, order, temp, le, falling)
    return lambda f: Block(f, name, names, order, temp, le, falling)


class Formula:
    """a block of the serial program written as formulas (see the module docstring); engine: vector | matrix | transfer | main"""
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


def _engine(e): return lambda fn: Formula(fn, e)


vector, matrix, transfer, main = (_engine(e) for e in ("vector", "matrix", "transfer", "main"))


# ---------------------------------------------------------------- translation
class _Tr:
    def __init__(s, b):
        s.b, s.abi = with_abi(b)
        src = textwrap.dedent(inspect.getsource(b.fn))
        s.src = src.splitlines()
        s.f = ast.parse(src).body[0]
        for x in ast.walk(s.f) if s.abi.get("sizes") else ():
            if isinstance(x, ast.Name) and x.id in s.abi["sizes"]:
                x.id = s.abi["sizes"][x.id]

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
            elif m == "cols" and len(args) == 1 and not kw:           # its own number of columns (a factor of a matrix product)
                out["cols"] = int(s.literal(args[0], where))
            elif m == "layout" and len(args) <= 1 and not kw:
                out["layout"] = s.literal(args[0], where) if args else "layout"
            else:
                s.err(n, f"unknown format method .{m}(...) in {where} (known: .pad(rows=, cols=), .cols(n), .layout(name), .T)")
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

    def tool_side(s, k, spec):
        """padding, layout parameter and default of a tensor from BLOCK_ABI"""
        for a, v in s.abi.get("pad", {}).get(k, {}).items():
            if a in spec["set"] or a not in ("rows", "cols") or v not in (("any", "kept", 0, None) if a == "rows" else (0, None)):
                s.err(None, f"BLOCK_ABI pad of `{k}`: {a}={v!r}")
            spec["pad_i" if a == "rows" else "pad_j"] = v
            spec["set"].add(a)
        spec["layout"] = s.abi.get("layout", {}).get(k, spec["layout"])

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
    def number(s, n, env):
        """an expression of numbers, log2e and sqrt(number), e.g. -20 * log2e or 1 / sqrt(128), is one constant; the code rounds it to the type it is used in"""
        def value(x):
            if isinstance(x, ast.Constant) and isinstance(x.value, (int, float)):
                return x.value
            if isinstance(x, ast.Name) and x.id in KNOWN and x.id not in env:
                return KNOWN[x.id]
            if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub):
                v = value(x.operand)
                return None if v is None else -v
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "sqrt" and len(x.args) == 1 and not x.keywords:
                v = value(x.args[0])
                return None if v is None or v < 0 else math.sqrt(v)
            if isinstance(x, ast.BinOp) and isinstance(x.op, BINOPS):
                a, b = value(x.left), value(x.right)
                if a is None or b is None or isinstance(x.op, ast.Div) and b == 0:
                    return None
                return a + b if isinstance(x.op, ast.Add) else a - b if isinstance(x.op, ast.Sub) else a * b if isinstance(x.op, ast.Mult) else a / b

        class Fold(ast.NodeTransformer):
            def generic_visit(_, x):
                if isinstance(x, (ast.BinOp, ast.Call)) and any(isinstance(y, ast.Name) for y in ast.walk(x)):
                    v = value(x)
                    if v is not None:
                        return ast.copy_location(ast.Constant(float(v)), x)
                return super().generic_visit(x)
        return Fold().visit(n)

    def expr(s, n, env, consts):
        """check the expression, rename references (state reassigned before) -> new ast"""
        n = s.number(n, env)
        for x in ast.walk(n):
            if isinstance(x, ast.BinOp) and isinstance(x.op, ast.MatMult) or isinstance(x, ast.Attribute) and x.attr == "T":
                continue
            if isinstance(x, ast.BinOp) and not isinstance(x.op, BINOPS):
                s.err(x, f"unsupported operator `{ast.unparse(x)}` (supported: + - * /, where(a > b, x, y), {', '.join(c for c in CALLS if c != 'where')})")
            elif isinstance(x, ast.UnaryOp) and not isinstance(x.op, ast.USub):
                s.err(x, f"unsupported operator `{ast.unparse(x)}`")
            elif isinstance(x, (ast.BoolOp, ast.IfExp, ast.Attribute, ast.Subscript, ast.Lambda, ast.Tuple, ast.List, ast.Dict, ast.Set)):
                s.err(x, f"unsupported expression `{ast.unparse(x)}`")
            elif isinstance(x, ast.Call):
                if not (isinstance(x.func, ast.Name) and x.func.id in CALLS):
                    s.err(x, f"unsupported function `{ast.unparse(x.func)}` (supported: {', '.join(CALLS)})")
                if len(x.args) not in arity(x.func.id) or x.keywords:
                    s.err(x, f"{x.func.id} takes {' or '.join(map(str, arity(x.func.id)))} positional arguments")
                if x.func.id == "inverse":
                    a = x.args[0]
                    if not (isinstance(a, ast.BinOp) and isinstance(a.op, ast.Add) and isinstance(a.left, ast.Name) and a.left.id == "I"):
                        s.err(x, "inverse(I + L), L strictly lower triangular: the only inverse of a block")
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

        units = {id(c.args[0].left) for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "inverse"}

        class Ren(ast.NodeTransformer):
            def visit_UnaryOp(_, x):
                """-x of a value is 0 - x (minus on a constant stays)"""
                if isinstance(x.operand, ast.Constant) or isinstance(x.operand, ast.Name) and x.operand.id not in env and (x.operand.id == "inf" or x.operand.id in KNOWN or isinstance(s.b.env.get(x.operand.id), Const)):
                    return _.generic_visit(x)
                return ast.copy_location(ast.BinOp(ast.Constant(0), ast.Sub(), _.visit(x.operand)), x)

            def visit_Name(_, x):
                if id(x) in calls and x.id in CONVERT:
                    return ast.copy_location(ast.Name(CONVERT[x.id], ast.Load()), x)
                if id(x) in calls or id(x) in units:                    # I: the unit matrix of inverse(I + L)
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
            elif a.arg in s.abi.get("absent", {}):
                spec["absent"] = float(s.abi["absent"][a.arg])
            s.tool_side(a.arg, spec)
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
                s.tool_side(t, spec)
                outs[t] = spec
        for k, sp in params.items():
            if sp["state"] and k not in newstate:
                s.err(sp["node"], f"state `{k}` is never reassigned (write `{k} = <new value>` in the body)")
        for k, st in locals_.items():
            if k not in outs and k not in used and k not in newstate.values():
                s.err(st, f"`{k}` is never used and has no output format (write `{k} = ... >> Tile[f16]` or another format)")
        known = set(params) | set(locals_)
        for k in {x for a in ("pad", "layout", "absent") for x in s.abi.get(a, {})}:
            if k not in known:
                s.err(None, f"BLOCK_ABI refers to `{k}`, not a parameter or an assignment of the block")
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
        if all(t.fmt in ("vec", "diag") for t in tensors.values()):  # one value per row everywhere: no column axis
            j = Cols("64", "64", 64)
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
        wide = {k: sp["cols"] for k, sp in params.items() if sp.get("cols")}
        if wide:                                    # factors of a matrix product with their own number of columns (tw_derive nest.py)
            out["cols"] = wide
        if b.falling:                               # premise of the caller: the values of these inputs never rise from row to row (nest.py R43)
            for a_ in b.falling:
                if a_ not in params:
                    s.err(f, f"falling= names `{a_}`: not an input of the block")
            out["falling"] = b.falling
        b.le = _proven(b)
        if b.le:                                    # premise of the caller: input a <= input b at every place (graph.le_facts, R8)
            for a_, b_ in b.le:
                if a_ not in tensors or b_ not in tensors:
                    s.err(f, f"le= names `{a_}` / `{b_}`: not tensors of the block")
            out["order"] = tuple((a_, b_) for a_, b_ in b.le)
        return out


class PremiseError(AssertionError):
    """an input breaks a premise (falling=, le=) that the code of the block relies on"""


def premises(p, value):
    """The premises of a problem on actual inputs, value(name) -> array with the rows of the block first (None: not known here).  Used by every check on the host
    (tests/test_formulas.py, test_ring_kernel.py, test_lag_kernel.py, tw_gen/check_high.py, check_ops.py); the kernel has no such check.  Numbers that are not finite
    are no reason to pass: NaN breaks a premise."""
    import numpy as np
    bad = []
    for a in p.get("falling", ()):
        x = value(a)
        if x is not None and len(x) > 1 and not (np.asarray(x)[1:] <= np.asarray(x)[:-1]).all():
            bad.append(f"falling= says that the values of `{a}` never rise from row to row, they do")
    for a, b in p.get("order", ()):
        x, y = value(a), value(b)
        if x is not None and y is not None and not (np.asarray(x) <= np.asarray(y)).all():
            bad.append(f"le= says `{a}` <= `{b}`, which does not hold everywhere")
    if bad:
        raise PremiseError("; ".join(bad))


def _proven(b):
    """premises a <= b that follow from the serial program in the file of the block (tw_kernel/steps/premises.py).  One that the file declares and the program does not prove is an error;
    a file without a serial program has nothing to prove it from: there the declaration counts and the host checks test it on their inputs"""
    if "@kernel" not in Path(b.file).read_text():
        return b.le
    d = str(Path(__file__).resolve().parents[1] / "tw_kernel/steps")
    if d not in sys.path:
        sys.path.insert(0, d)
    import premises
    true = premises.proven(b.file).get(b.fn.__name__, ())
    for x, y in b.le or ():
        if (x, y) not in true:
            raise BlockError(f"{b.file}: block {b.fn.__name__}: le= says {x} <= {y}, which does not follow from the serial program")
    return sorted(true) or None


def translate(b):
    """the problem dict (tw_gen/problems.py format) of a @block"""
    if not isinstance(b, Block):
        raise BlockError(f"translate() takes a @block, not {type(b).__name__}")
    return _Tr(b).run()
