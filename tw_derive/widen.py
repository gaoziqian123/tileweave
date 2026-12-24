"""R47 (2026-12-22): width of an intermediate result that is read in float32.

R12 gives an operation of two float16 values the width float16: right when the result is stored or used in float16.  When the reader works in float32 (a float32
operation, a sum over a row or a column, a float32 output), the rounding to float16 in between is not in the equations, and it turns a result above 65504 into
infinity although the sum of the equations is finite.  Rule: a sum, difference or product of float16 values that some float32 reader takes is formed in float32:
the operands are widened (exact), and a product of two float16 values is exact in float32 (11 + 11 significand bits fit in 24).
Not applied where the range is proven: a product with a factor that is a constant |c| <= 1 cannot leave float16.
A row sum that alone reads such a product adds it with the widening multiply-add of the device: node ("mulw", a, b), else the operands get ("wide", x).

The rule looks at widths and readers only."""
ARITH = ("add", "sub", "mul")
SUMS = ("sum_j", "sum_i", "cumsum_i")


def bounded(e):
    return e[0] == "mul" and any(x[0] == "const" and abs(x[1]) <= 1 for x in e[1:])


def rewrite(defs, typ, out32, kids):
    """defs: name -> node, changed in place; typ(node) -> width; out32: names stored into a float32 output; returns the names / places changed"""
    changed = []

    def hit(e):
        return e[0] in ARITH and typ(e) == "float16" and not bounded(e)

    def wide(e):
        changed.append(e)
        return (e[0], *(x if x[0] == "const" else ("wide", x) for x in e[1:]))

    def read32(e):
        """e read by a float32 reader"""
        if e[0] == "ref" and e[1] in defs and hit(defs[e[1]]):
            defs[e[1]] = wide(defs[e[1]])
        return wide(e) if hit(e) else e

    def visit(e):
        if not isinstance(e, tuple) or not kids(e):
            return e
        e = tuple(visit(x) if isinstance(x, tuple) else x for x in e)
        if e[0] in SUMS or e[0] == "tri" and typ(e) == "float32" or e[0] not in ("tri", "max_j", "max_i", "half", "exp2", "where") and typ(e) == "float32":
            e = tuple(read32(x) if isinstance(x, tuple) else x for x in e)
        elif e[0] == "where" and typ(e) == "float32":
            e = (*e[:3], *(read32(x) for x in e[3:]))
        return e

    while True:                                                        # a widened value can make its reader a float32 one
        before = dict(defs)
        for n in list(defs):
            defs[n] = visit(defs[n])
            if n in out32:
                defs[n] = read32(defs[n])
        if defs == before:
            break
    refs = lambda e: ([e[1]] if e[0] == "ref" else []) + [r for x in kids(e) for r in refs(x)]
    readers = [r for e in defs.values() for r in refs(e)]
    for e in list(defs.values()):                                      # the widening multiply-add of a row sum
        if e[0] == "sum_j" and e[1][0] == "ref":
            m = defs[e[1][1]]
            if m[0] == "mul" and all(x[0] == "wide" for x in m[1:]) and readers.count(e[1][1]) == 1 and e[1][1] not in out32:
                defs[e[1][1]] = ("mulw", m[1][1], m[2][1])
    return changed
