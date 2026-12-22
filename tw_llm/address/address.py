"""Block address: check the six fields, normalise them, return one string.  Equal strings = same place in the block library.
usage: python address.py <answer.json>     prints id and address; exit 1 names the wrong field"""
import ast
import itertools
import json
import re
import sys
from fractions import Fraction

OPS = "map reduce_sum reduce_max scan_sum scan_prod scan_sum_before scan_prod_before softmax softmax_online tri_inverse active_range".split()
FUNCS = "exp log sqrt softplus relu abs max min".split()
FORMAT = re.compile(r"(row|tile|diag|vec)\.(f16|f32|i32)(@ddr)?")


def show(p):
    """A sum of products as text: {((atom, power), ...): factor}, everything sorted."""
    one = lambda m, c: "*".join([str(c)] * (c != 1 or not m) + [a if n == 1 else f"{a}^{n}" for a, n in m])
    return "+".join(sorted(one(m, c) for m, c in p.items())) or "0"


def times(p, q):
    out = {}
    for (m, c), (n, d) in itertools.product(p.items(), q.items()):
        e = dict(m)
        for a, k in n:
            e[a] = e.get(a, 0) + k
        m2 = tuple(sorted((a, k) for a, k in e.items() if k))
        out[m2] = out.get(m2, 0) + c * d
    return {m: c for m, c in out.items() if c}


def expand(n, to):
    """Syntax tree -> sum of products, so that (a+b)*s and s*b+a*s become the same."""
    if isinstance(n, ast.Name) and n.id in to:
        return {((to[n.id], 1),): Fraction(1)}
    if isinstance(n, ast.Constant) and type(n.value) in (int, float):
        return {(): Fraction(str(n.value))} if n.value else {}
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        return times({(): Fraction(-1)}, expand(n.operand, to))
    if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        p, q = expand(n.left, to), expand(n.right, to)
        if isinstance(n.op, ast.Mult):
            return times(p, q)
        if isinstance(n.op, ast.Div):
            if len(q) == 1:
                (m, c), = q.items()
                return times(p, {tuple((a, -k) for a, k in m): 1 / c})
            return times(p, {((f"({show(q)})", -1),): Fraction(1)})
        out = dict(p)
        for m, c in q.items():
            out[m] = out.get(m, 0) + (c if isinstance(n.op, ast.Add) else -c)
        return {m: c for m, c in out.items() if c}
    if isinstance(n, ast.Call) and getattr(n.func, "id", None) in FUNCS and not n.keywords:
        args = [show(expand(x, to)) for x in n.args]
        return {((f"{n.func.id}({','.join(sorted(args))})", 1),): Fraction(1)}
    raise ValueError(f"formula 里有不允许的写法：{ast.unparse(n)}")


def address(r):
    """The order of the inputs does not matter: of all orders take the one with the smallest text."""
    for k, words in (("op", OPS), ("use", ["none", "lhs", "rhs", "rhs_t"]), ("reorder", ["yes", "no"])):
        if r.get(k) not in words:
            raise ValueError(f"{k} 不在词表里：{r.get(k)}")
    for k in ("in", "out"):
        for f in r[k]:
            if not FORMAT.fullmatch(f):
                raise ValueError(f"{k} 的格式不对：{f}")
    names = [chr(97 + i) for i in range(len(r["in"]))]
    tree, best = ast.parse(r["formula"], mode="eval").body, []
    for p in itertools.permutations(range(len(names))):
        to = {"s": "s", "t": "t", **{names[old]: names[new] for new, old in enumerate(p)}}
        best.append(("+".join(r["in"][i] for i in p), show(expand(tree, to))))
    ins, f = min(best)
    return f"{r['op']}/{f}/{ins}>{'+'.join(sorted(r['out']))}/{r['use']}/{r['reorder']}"


if __name__ == "__main__":
    bad = 0
    for r in json.load(open(sys.argv[1])):
        try:
            print(r["id"], address(r))
        except (ValueError, KeyError, TypeError, SyntaxError) as x:
            bad, _ = 1, print(f"{r.get('id')} 错：{x}")
    sys.exit(bad)
