"""What a block program does, counted in its HexTile text before anything is compiled: every operation times how often its loops turn, for the first thread.

    count(text)  -> {operation: times per call of the block}
An operation is the name of the H function with its element types and numeric forms, or an arithmetic operator with its element type; "element": a single number read from a buffer.
Loops are taken from the numbers in the program (the sizes of the call); a body counts as in its first turn, conditions on sizes are decided."""
import ast
import functools
import math

BYTES = {"float16": 2, "bfloat16": 2, "int16": 2, "uint16": 2, "float32": 4, "int32": 4, "uint32": 4}
NUM = dict(min=min, max=max, ceildiv=lambda a, b: -(-a // b), align_up=lambda a, b: -(-a // b) * b, scalar_cast=lambda a, *_: a)
VIEW = {"local_vector_array", "stack_budget", "serial", "work_run", "annotate_layout", "drain", "alloc_ticket_array", *NUM}
name = lambda f: f.attr if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "H" else None


class Count:
    def __init__(s, text):
        s.fns = {f.name: f for f in ast.parse(text).body if isinstance(f, ast.FunctionDef)}
        s.out = {}

    def add(s, k, n): s.out[k] = s.out.get(k, 0.0) + n

    def num(s, e, env):
        """a number, or None"""
        if isinstance(e, ast.Constant):
            return e.value if isinstance(e.value, (int, float)) else None
        if isinstance(e, ast.Name):
            v = env.get(e.id)
            return v if isinstance(v, (int, float)) else None
        if isinstance(e, ast.BinOp):
            a, b = s.num(e.left, env), s.num(e.right, env)
            if a is None or b is None:
                return None
            op = type(e.op).__name__
            try:
                return dict(Add=lambda: a + b, Sub=lambda: a - b, Mult=lambda: a * b, FloorDiv=lambda: a // b, Mod=lambda: a % b, Div=lambda: a / b, LShift=lambda: a << b, RShift=lambda: a >> b)[op]()
            except (KeyError, ZeroDivisionError, TypeError):
                return None
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub):
            a = s.num(e.operand, env)
            return None if a is None else -a
        if isinstance(e, ast.Call) and name(e.func) in NUM:
            a = [s.num(x, env) for x in e.args if not (isinstance(x, ast.Constant) and isinstance(x.value, str))]
            return None if None in a else NUM[name(e.func)](*a)
        if isinstance(e, ast.Compare) and len(e.ops) == 1:
            a, b = s.num(e.left, env), s.num(e.comparators[0], env)
            if a is None or b is None:
                return None
            return int(dict(Lt=a < b, LtE=a <= b, Gt=a > b, GtE=a >= b, Eq=a == b, NotEq=a != b).get(type(e.ops[0]).__name__, True))
        return None

    def typ(s, e, env):
        """element type of a vector or buffer expression"""
        if isinstance(e, ast.Name):
            v = env.get(e.id)
            return v if isinstance(v, str) else None
        if isinstance(e, ast.Subscript):
            return s.typ(e.value, env)
        if isinstance(e, ast.BinOp):
            t = [x for x in (s.typ(e.left, env), s.typ(e.right, env)) if x]
            return max(t, key=lambda x: BYTES.get(x, 4)) if t else None
        if isinstance(e, ast.UnaryOp):
            return s.typ(e.operand, env)
        if isinstance(e, ast.Call):
            says = [a.value for a in [*e.args, *(k.value for k in e.keywords)] if isinstance(a, ast.Constant) and a.value in BYTES]
            if says:
                return says[-1]
            t = [x for x in (s.typ(a, env) for a in e.args) if x]
            return max(t, key=lambda x: BYTES.get(x, 4)) if t else None
        return None

    def ops(s, e, env, n, inside=False):
        if isinstance(e, ast.Call):
            f = name(e.func)
            if f and f not in VIEW:
                says = [str(a.value) for a in [*e.args, *(k.value for k in e.keywords)] if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                of = [x for x in (s.typ(a, env) for a in e.args) if x]
                s.add(":".join([f, *(of[:1]), *says]), n)
            for a in [*e.args, *(k.value for k in e.keywords)]:
                s.ops(a, env, n, True)
        elif isinstance(e, ast.BinOp):
            if s.num(e, env) is None and s.typ(e, env):
                s.add(f"{type(e.op).__name__}:{s.typ(e, env)}", n)
            s.ops(e.left, env, n)
            s.ops(e.right, env, n)
        elif isinstance(e, ast.Subscript):
            at = e.slice.elts if isinstance(e.slice, ast.Tuple) else [e.slice]
            if s.typ(e, env) and not any(isinstance(x, ast.Slice) for x in at):
                s.add(f"element:{s.typ(e, env)}", n)
        elif isinstance(e, ast.UnaryOp):
            s.ops(e.operand, env, n)

    def turns(s, call, env):
        a = [s.num(x, env) for x in call.args]
        if None in a:
            return None, 1
        lo, hi, st = (0, a[0], 1) if len(a) == 1 else (a[0], a[1], a[2] if len(a) > 2 else 1)
        return lo, max(0, math.ceil((hi - lo) / st)) if st else 0

    def body(s, ss, env, n):
        for x in ss:
            if isinstance(x, ast.For):
                f = name(x.iter.func) if isinstance(x.iter, ast.Call) else None
                lo, k = s.turns(x.iter, env) if f in ("serial", "vectorized", "unroll") or getattr(x.iter.func, "id", None) == "range" else (None, 1)
                if lo is None and not (isinstance(x.iter, ast.Call) and any("reps" in ast.unparse(a) for a in x.iter.args)):
                    s.add("loop of unknown length", n)
                if k:
                    env[x.target.id] = lo
                    s.add("turn", n * k)
                    s.body(x.body, env, n * k)
            elif isinstance(x, ast.If):
                c = s.num(x.test, env)
                if c is None:
                    s.add("branch", n)
                s.body(x.body if c is None or c else x.orelse, env, n)
            elif isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name):
                v, t = x.value, x.targets[0].id
                z = s.num(v, env)
                if z is not None:
                    env[t] = z
                elif isinstance(v, ast.Call) and name(v.func) == "local_vector_array":
                    env[t] = next(k.value.value for k in v.keywords if k.arg == "dtype")
                    s.add("array", n)
                else:
                    s.ops(v, env, n)
                    env[t] = s.typ(v, env)
            elif isinstance(x, ast.Expr) and isinstance(x.value, ast.Call):
                c, f = x.value, name(x.value.func)
                g, args = (c.func.id, c.args) if isinstance(c.func, ast.Name) else (c.args[0].id, [None, None, *c.args[2:]]) if f == "work_run" else (None, ())
                if g in s.fns:
                    inner = {}
                    for p, a in zip([a.arg for a in s.fns[g].args.args], args):
                        inner[p] = 0 if a is None else s.num(a, env) if s.num(a, env) is not None else s.typ(a, env)
                    if f == "work_run":
                        inner[s.fns[g].args.args[1].arg] = env.get("workers", 6)
                    s.add("call", n)
                    s.body(s.fns[g].body, inner, n)
                else:
                    s.ops(c, env, n)


@functools.lru_cache(None)
def count(text):
    c = Count(text)
    p, env = c.fns["program"], dict(workers=6)
    for x in ast.walk(p):
        if isinstance(x, ast.Assign) and isinstance(x.value, ast.Call) and (name(x.value.func) or "").startswith("alloc_"):
            env[x.targets[0].id] = x.value.args[1].value
    c.body([x for x in p.body if not (isinstance(x, ast.Assign) and x.targets[0].id in env)], env, 1.0)
    return c.out
