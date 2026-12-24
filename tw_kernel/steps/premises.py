"""Premises of a block that follow from the serial program: input a <= input b at every place, for every call of the block (le=[(a, b)] of @block, tw_front/lang.py).

    proven("examples/x.py")   ->   {block: {(a, b), ..}}

The equations are followed from call to call.  An atom (call, name, type) stands for the elements of one row of a value of one call, rounded to that type; a value with one
number per row is above an atom when it is >= every element of that row.  The rules, each true for rounded numbers, -inf included (NaN is excluded: a comparison with it is false):
  max(x, y)          is above what x or y is above: a maximum returns one of its arguments, nothing is rounded
  max_j(x)           is above x and what x's rows are;   max_i(v), v one number per row and part (a @block result over j): the parts merged, above what v is above
  f16(x), f32(x), x >> Format[type]      a <= b gives round(a) <= round(b): an atom not rounded yet becomes one of that type; a rounded atom stays when the type holds its values
A name that the loop assigns later (a value of the item before) is unknown in the first call that reads it: nothing is assumed about it.  No other operation keeps a bound."""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serial_front as F  # noqa: E402

RAW = None
HOLDS = {("f16", "f16"), ("f16", "f32"), ("f32", "f32")}                # every value of the first type is a value of the second


def _format(e):
    """(expression, element type, format) of `e >> Format[type, ..].pad(..)`"""
    if not (isinstance(e, ast.BinOp) and isinstance(e.op, ast.RShift)):
        return e, RAW, None
    f = e.right
    while isinstance(f, (ast.Call, ast.Attribute)):
        f = f.func if isinstance(f, ast.Call) else f.value
    args = f.slice.elts if isinstance(f.slice, ast.Tuple) else [f.slice]
    return e.left, ast.unparse(args[0]), f.value.id


def _round(atoms, t):
    return {(c, n, t) if r is RAW else (c, n, r) for c, n, r in atoms if r is RAW or t is RAW or (r, t) in HOLDS}


class Value:
    """same: atoms this value is equal to (element by element); above: atoms of the row it is >= of; row: one number per row"""
    def __init__(s, same=(), above=(), row=False): s.same, s.above, s.row = set(same), set(above), row


def _seen(a, v):
    """a value as the parameter a: its rows are the rows of the block, or it is one number per row; every other view of it is unknown"""
    f = a.annotation
    if not isinstance(f, ast.Subscript) or not isinstance(f.value, ast.Name):
        return Value()
    n = f.slice.elts if isinstance(f.slice, ast.Tuple) else [f.slice]
    single = f.value.id == "Vec" and len(n) == 1 or f.value.id == "Row" and len(n) == 2 and ast.unparse(n[1]) == "None"
    rows = f.value.id in ("Tile", "Row") and len(n) == 1
    if v is not None and (single or rows if v.row else rows):            # one number per row and part is read as the rows of a matrix, a row per part
        return v
    return Value(row=single)


def _call(fn, args, call):
    """the results of one call, in the order of the equations: {name: Value}"""
    env, out = {a.arg: v for a, v in zip(fn.args.args, args)}, {}

    def value(e):
        if isinstance(e, ast.Name):
            return env.get(e.id, Value())
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and not e.keywords:
            f, x = e.func.id, [value(a) for a in e.args]
            if f == "max" and len(x) == 2:
                return Value((), {a for v in x for a in v.above | v.same}, True) if x[0].row and x[1].row else Value()
            if f == "max_j" and len(x) == 1:
                return Value((), x[0].above | x[0].same, True)
            if f == "max_i" and len(x) == 1 and x[0].row:
                return Value((), x[0].above | x[0].same, True)
            if f in ("f16", "f32") and len(x) == 1:
                return Value(_round(x[0].same, f), _round(x[0].above, f), x[0].row)
        return Value()
    for st in fn.body:
        e, t, form = _format(st.value)
        name, v = st.targets[0].id, value(e)
        same = v.same | {(call, name, RAW)} if t is RAW or not v.same else set(v.same)
        env[name] = Value(same, v.above, v.row)
        if t is not RAW:
            out[name] = Value(_round(env[name].same, t), _round(v.above, t), v.row or form == "Vec")
    return out


def proven(path):
    """{block: set of (a, b)} that hold in every call"""
    tree = ast.parse(Path(path).read_text())
    defs = F.definitions(tree)
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and "kernel" in [F._deco(d) for d in n.decorator_list])
    found, count = {}, [0]

    def names(t): return [x.id for x in ast.walk(t) if isinstance(x, ast.Name)]

    def walk(body, env):
        for st in body:
            if isinstance(st, ast.For):
                for n in {y for x in ast.walk(st) if isinstance(x, ast.Assign) for t in x.targets for y in names(t)}:
                    env.pop(n, None)                                     # may hold the value of another turn
                walk(st.body, env)
                for n in {y for x in ast.walk(st) if isinstance(x, ast.Assign) for t in x.targets for y in names(t)}:
                    env.pop(n, None)
            elif isinstance(st, ast.Assign):
                outs, c, got = names(st.targets[0]), st.value, {}
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and defs.get(c.func.id, (0, 0, 0))[2] == "equations" and not c.keywords:
                    fn = defs[c.func.id][1]
                    count[0] += 1
                    args = [_seen(p, env.get(a.id) if isinstance(a, ast.Name) else None) for p, a in zip(fn.args.args, c.args)]
                    par = [a.arg for a in fn.args.args]
                    here = {(p, q) for p, v in zip(par, args) for q, w in zip(par, args) if p != q and v.same & w.above}
                    found[fn.name] = found[fn.name] & here if fn.name in found else here
                    r = _call(fn, args, count[0])
                    if len(r) == len(outs):
                        got = dict(zip(outs, r.values()))
                for n in outs:
                    env.pop(n, None)
                env.update(got)
            else:                                                        # no rule: forget everything
                env.clear()
    walk(kernel.body, {})
    return found


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, {b: sorted(x) for b, x in proven(p).items() if x})
