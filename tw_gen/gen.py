"""Equations -> code inside a vector block (HexTile): the RENDERER.  No language model, no block or operator name.
The variant space is NOT enumerated here: it is derived from the equations and the device facts by tileweave/tw_derive (derive.derive_variants;
fused blocks: caller.fused_variants), screened there (screen.py), and each descriptor is turned into a renderer variant by from_desc(d, p), then
render(Eqs(p), v) / fuse(problems, fn, combos).  (2026-12-20: the hand-written rule enumeration -- variants(), ladder(), generate(), fused_variants(),
generate_from() -- was removed; the derived version is the only source of in-block variants.)

What the renderer does, by rule label (R..), as reference for the code below; the legality conditions are those that tw_derive derives.  map = element by element; reduction = the only place where an equation lets the order of a floating-point sum or maximum change.
 R1  passes      A value that depends on a finished reduction over j is computed in a later loop over j than the reduction.
 R2  carry       A map value of an earlier pass that a later pass reads: kept in the private buffer (legal: the buffer has a row for every row of the bundle), or computed again
                 (legal: it depends only on buffers that the block does not write, and on no reduction of its own pass).
 R3  bundle      B rows go through all passes together.  Legal: B is a multiple of the rows that one store writes (2 for a tile register), divides the group (R4), and rows of the
                 bundle behind the valid ones may be written (pad_i "any"), or B divides the number of rows, or B = 2, where the odd row is handled by R11.
 R4  group       Rows per work item = one register of the per-row vectors (64) if a per-row vector is written, else the bundle.  Two threads then never write the same register.
 R5  split       Work items go to the threads in turn or in contiguous shares.  Legal: every pair (i, j) is written by one item and the maps have no dependence between rows.
 R6  order       A pass works on registers in row order (one row) or in pair order (two rows interleaved, as in a tile register).  Legal in pair order: every value of the pass is float16,
                 because an element-by-element operation commutes with a fixed permutation of the elements and a widening would separate the rows differently.  Conversions are zip / unzip.
 R7  batch       U neighbouring groups of 64 columns per turn: all reads, then all arithmetic, then the reductions, then all writes.  Legal: iterations of a map are independent, reductions may
                 be reordered, no buffer written in a pass is read in it at another column.  Bound: B * U <= 8 values at the widest place, so that they, B sums and the constants fit into 32
                 registers; the state of the sum primitive must not be written to memory (checked again in the object code, spill.py).
 R8  primitives  exp2 for arguments <= 0 only if that is proven from the equations: x - max(.., x, ..) <= 0, and x - max_j(x) <= 0.  The general exp2 always.
 R9  columns     Columns behind the valid ones: the neutral element of a reduction, the padding value of an output.  The replacement is put on the earliest value from which constants
                 propagate to every later demand (interval arithmetic); where they do not, another one is placed.
 R10 empty       Groups of 64 columns behind the last valid one: no reduction, the outputs get their padding value.
 R11 rows        Rows behind the valid ones: pad_i "any": an index into another buffer is taken at the last valid row; when an output is a tile or diagonal buffer (read by HMX in tiles of 32
                 rows) and no output forbids padding (pad_i None), the rows are computed up to the next multiple of 32 (finite values: the tile inputs are finite there by the same rule), else
                 nothing else is done; 0: the value is replaced, whole pairs up to a multiple of 32 are written as 0; None: the row is not stored.  (2026-12-20 b2: the multiple-of-32 part)
 R12 widths      A pass calculates in float16 if the operands are float16.  max(state, float16 value) stays float16 if the state can hold float16 values only (its first value is one, and every
                 update is one).  A sum, and a product with a float32 value, is float32.  Division is a product with the reciprocal primitive.  A constant takes the width of its operation (in a
                 float32 operation its own value, not rounded to float16).  A float32 value stored into a float16 buffer is rounded once, at the store.
 R13 shared      An index i // c gives the same row for w neighbouring rows if c is a multiple of w (c is known when HexTile compiles): the value is read and converted once.  Equal values are computed once.
 R14 per row     A per-row value needed by a later pass is computed in the bundle and broadcast; the others once per group, on whole registers.  Outside a group (no per-row output) any
                 per-row expression is computed for its row on whole registers, every place the same value.
 R15 full        A length that equals its full length gets its own copy of the code, with the constant.
 R16 narrow end  Columns: full length a multiple of 32, not of 64, no reduction: the last 64 columns are done again (writes the same values twice).  Legal: full length >= 64, the block has only maps.
 R17 narrow      Full length 32 (below 64): every value float32 on 32 places, one register.  Legal: maps only, outputs float32 rows, inputs that change along j float16 tiles (both rows of a
                 pair widened at once, exact) or float32 rows.  R16 and R17 are both emitted; the length (a constant when HexTile compiles) picks one.
 R18 optional    A tensor marked optional (absent value c): a second copy of the block for the call without it (H.present), the tensor replaced by c and the equations folded
                 (c op c, x + 0, x - 0, x * 1, where over two constants: exact for every operand).  A choice that is not legal for one copy is not a variant.
 R19 f32 pairs   Variant: in a float32 pass in row order, a float16 tile input is widened both rows at once (copy unzip_f16_f32, exact) instead of read, split and converted; a float16 tile
                 output whose last operation is a product read by nothing else: the product in qf32 and both rows rounded once to float16 (zip_store qf32_state).  Legal: the qf32 value goes
                 only to that store (the language allows qf32 values only into qf32 operations and roundings).
 R20 lanes       Variant: outside a group, a per-row value of a vec buffer comes from a vector load of the 64 rows around it and the broadcast of its lane, instead of a scalar load.  Legal: a
                 vec buffer holds whole registers (64 rows), the bundle divides 64 so its rows (and a clamped row, R11) are in one register.
 R23 caller      Pick-time legality (no change to the code of a variant): a block is inlined into a caller function, whose local arrays share one stack budget
                 (HexTile storage_plan: the sum of the temporaries' bytes, no reuse; what does not fit goes to DDR, and a DDR array takes &hx_ddr_next, which
                 refuses every region_outline of the function).  A choice of variants for the blocks of a caller is legal only if the caller compiled with them has
                 no more DDR arrays and no fewer outlined functions than the caller with its existing blocks; the pick is the legal choice with the lowest sum of
                 prices.  Checked by compiling the caller (dev-block-gen3-20261220/scripts/context_sweep.py).  (2026-12-20 b3, after the phone runs f1 f2 e1 r1 k1)
 R24 fusion      Blocks that a caller runs one after the other on the same thread and rows: one loop over the bundles, every bundle through all of them.  Legal: all are maps over
                 rows (no group, no reduction across rows), equal row domains and row padding (R11), column lengths known when HexTile compiles, and no edge between them in
                 the dependence graph (no buffer written by one is read or written by another).  Variants: one variant per block with equal B and split.  (2026-12-20 b4)
 R21 strips      With R20: the loop over bundles is split into a loop over the 64-row registers and a loop over the bundles inside one; a value that depends on the bundle index p only
                 through p B // 64 and reads only buffers that the block does not write (the registers of R20) is computed once in the outer loop (loop-invariant code motion over the
                 quotient of the index).  Each thread keeps its set of bundles (turn: the residue mod nworkers; share: the contiguous range).  Legal: B divides 64; a clamped row (R11)
                 min(p B + r, rows - 1) lies in the register of p B because p B < align_up(rows, 32) and align_up(rows, 32) - 1, rows - 1 are in one register.  (2026-12-20 b3)

Switches (ON; from_desc sets all to 1): with 0 the renderer emits what a straight translation does instead.  They are legal too, under the same rules:
 joint  0: the rows of a bundle go through the passes one after the other       conv  0: tiles are converted to rows in a loop of their own before the passes, and back after them
 tree   0: every reduction is finished alone                                    state 0: per-row values are read, updated and written row by row          full 0: no R15
"""
import ast
import re
import struct

LOWEST, INF, GROUP = -65504., float("inf"), 64
f16bits = lambda x: struct.unpack("<H", struct.pack("<e", x))[0]
is16 = lambda x: struct.unpack("<e", struct.pack("<e", x))[0] == x
ON = dict(joint=1, conv=1, tree=1, state=1, full=1)


# ---------------------------------------------------------------- equations
class Eqs:
    """nodes: ("load", tensor) ("const", v) ("ref", name) (op, a, b..) ("max_j", ref) ("sum_j", ref); reductions and their arguments get names"""
    OPS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}

    def __init__(s, p, absent=False):
        """absent: the copy for the call without the optional tensors (R18): they are constants, folded away"""
        s.p, s.defs, s.red = p, {}, {}
        s.gone = {n: t.absent for n, t in p["tensors"].items() if absent and t.absent is not None}
        s.t = {n: t for n, t in p["tensors"].items() if n not in s.gone}
        s.optional = [t.param for t in p["tensors"].values() if t.absent is not None]
        for line in p["eqs"].strip().splitlines():
            n = ast.parse(line.strip()).body[0]
            s.defs[n.targets[0].id] = s.node(n.value)
        s.outs = [n for n in s.t if n in s.defs]
        s.passes()

    @staticmethod
    def fold(n):
        """R18: constant folding.  Only rewrites that are exact for every finite or infinite operand: c op c, x + 0, x - 0, x * 1, where over two constants"""
        k, c = n[0], [x[1] if isinstance(x, tuple) and x[0] == "const" else None for x in n[1:]]
        if k in ("add", "sub", "mul", "max") and None not in c:
            return ("const", {"add": c[0] + c[1], "sub": c[0] - c[1], "mul": c[0] * c[1], "max": max(c)}[k])
        if k == "inv" and c[0] not in (None, 0.):
            return ("const", 1. / c[0])
        if k == "add" and 0. in c:
            return n[2] if c[0] == 0. else n[1]
        if k == "sub" and c[1] == 0.:
            return n[1]
        if k == "mul" and 1. in c:
            return n[2] if c[0] == 1. else n[1]
        if k == "where" and None not in c[:2]:
            return n[3] if c[0] > c[1] else n[4]
        return n

    def node(s, n):
        if isinstance(n, ast.BinOp):
            a, b = s.node(n.left), s.node(n.right)
            return s.fold(("mul", a, s.fold(("inv", b)))) if isinstance(n.op, ast.Div) else s.fold((s.OPS[type(n.op)], a, b))
        if isinstance(n, ast.UnaryOp):
            return ("const", -s.node(n.operand)[1])
        if isinstance(n, ast.Constant):
            return ("const", float(n.value))
        if isinstance(n, ast.Name):
            if n.id in s.gone:
                return ("const", float(s.gone[n.id]))
            return ("const", INF) if n.id == "inf" else ("const", s.p["consts"][n.id]) if n.id in s.p["consts"] else ("ref", n.id) if n.id in s.defs else ("load", n.id)
        f = n.func.id
        if f in ("max_j", "sum_j"):
            name, arg = f"{f[:3]}{len(s.red)}", s.node(n.args[0])
            if arg[0] != "ref":
                s.defs[f"{name}_arg"], arg = arg, ("ref", f"{name}_arg")
            s.red[name] = s.defs[name] = (f, arg)
            return ("ref", name)
        if f == "where":
            c = n.args[0]
            assert isinstance(c.ops[0], ast.Gt)
            return s.fold(("where", s.node(c.left), s.node(c.comparators[0]), s.node(n.args[1]), s.node(n.args[2])))
        return s.fold((f, *(s.node(a) for a in n.args)))

    def kids(s, n): return [k for k in n[1:] if isinstance(k, tuple)]

    def two(s, n):
        """does the value depend on j"""
        if n[0] == "load":
            return s.t[n[1]].fmt in ("row", "tile")
        if n[0] == "ref":
            return s.two(s.defs[n[1]])
        return False if n[0] in ("max_j", "sum_j") else any(s.two(k) for k in s.kids(n))

    def lev(s, n):
        """R1.  j-value: the pass that computes it; per-row value: the first pass that may read it"""
        if n[0] == "ref":
            return s.lev(s.defs[n[1]])
        if n[0] in ("max_j", "sum_j"):
            return s.lev(n[1]) + 1
        return max([s.lev(k) for k in s.kids(n)], default=0)

    def uses(s, n):
        return ({n[1]} if n[0] == "ref" else set()).union(*(s.uses(k) for k in s.kids(n)))

    def type(s, n):
        """R12"""
        k = n[0]
        if k == "load":
            return "float16" if s.t[n[1]].dtype == "float16" or s.holds16(n[1]) else "float32"
        if k == "const":
            return "float16"
        if k == "ref":
            return s.type(s.defs[n[1]])
        if k == "sum_j":
            return "float32"
        if k == "exp2":
            assert s.type(n[1]) == "float16", "exp2 exists for float16 only"
        return "float32" if k == "inv" or "float32" in [s.type(x) for x in s.kids(n)] else "float16"

    def holds16(s, name):
        """state with float16 values only: the first value is one, and the update is a maximum of it and float16 values"""
        t, new = s.t[name], s.p["state"].get(name)
        if new is None or t.init is None or not is16(t.init) or s.defs[new][0] != "max":
            return False
        return all(k == ("load", name) or s.type(k) == "float16" for k in s.kids(s.defs[new]))

    # ---- R8: facts
    def geq(s, a, b):
        """is a >= b for every element"""
        if a == b:
            return True
        if a[0] == "ref":
            return s.geq(s.defs[a[1]], b)
        return any(s.geq(k, b) for k in s.kids(a)) if a[0] == "max" else a[0] == "max_j" and s.geq(a[1], b)

    def nonpositive(s, n):
        return n[0] == "sub" and s.geq(n[2], n[1]) or s.range(n)[1] <= 0

    def range(s, n, env=None):
        """interval of a value; env: names replaced by a constant (R9)"""
        k = n[0]
        if env and k == "ref" and n[1] in env:
            return (env[n[1]],) * 2
        if k == "const":
            return (max(n[1], LOWEST),) * 2
        if k == "ref":
            return s.range(s.defs[n[1]], env)
        if k == "load":                                  # finite; a state that only grows stays above its first value
            t, new = s.t[n[1]], s.p["state"].get(n[1])
            return (t.init if new and t.init is not None and s.geq(s.defs[new], n) else LOWEST, -LOWEST)
        if k == "max_j":
            return s.range(n[1])                         # over the valid columns, never the replaced value
        r = [s.range(x, env) for x in s.kids(n)]
        if k == "sub":
            return r[0][0] - r[1][1], r[0][1] - r[1][0]
        if k == "add":
            return r[0][0] + r[1][0], r[0][1] + r[1][1]
        if k == "max":
            return max(x[0] for x in r), max(x[1] for x in r)
        if k == "exp2":
            return tuple(0. if x <= -25 else 2. ** min(x, 1000) for x in r[0])
        if k == "where":
            return min(r[2][0], r[3][0]), max(r[2][1], r[3][1])
        return -INF, INF

    def passes(s):
        s.jmaps = [n for n, d in s.defs.items() if n not in s.red and s.two(d)]
        s.imaps = [n for n, d in s.defs.items() if n not in s.red and not s.two(d)]
        s.at = {n: s.lev(s.defs[n]) for n in s.jmaps}
        s.redat = {r: s.lev(d[1]) for r, d in s.red.items()}
        s.n = 1 + max([*s.at.values(), *s.redat.values()])
        readers = {n: {s.at[m] for m in s.jmaps if n in s.uses(s.defs[m])} | {s.redat[r] for r in s.red if n in s.uses(s.red[r])} for n in s.defs}
        s.cross = [n for n in s.jmaps if any(k > s.at[n] for k in readers[n])]          # R2
        s.inbundle = [n for n in s.imaps if readers[n]]                                 # R14
        s.atgroup = [n for n in s.imaps if n not in s.inbundle]
        wanted = set().union(*(s.uses(s.defs[n]) for n in s.atgroup), {n for n in s.inbundle if n in s.outs}, {r for r in s.red if r in s.outs})
        s.collect = [n for n in (*s.inbundle, *s.red) if n in wanted]
        s.perrow = [n for n in s.outs if s.t[n].fmt in ("vec", "diag")]
        s.rows = {n: s.t[n] for n in s.outs if s.t[n].fmt in ("row", "tile")}
        s.exps, todo = [], list(s.defs.values())
        while todo:
            n = todo.pop()
            s.exps += [n] if n[0] == "exp2" else []
            todo += s.kids(n)


# ---------------------------------------------------------------- helpers of the renderer
def walk(e, n):
    """every node below n, through named values"""
    out = [n]
    for k in e.kids(n):
        out += walk(e, e.defs[k[1]] if k[0] == "ref" else k)
    return out


def name(v):
    off = "".join(k[0] for k in ON if not v[k])
    q = v.get("pair32")
    w = ("m" + "".join(f"{x}{q[x]}" for x in sorted(q))) if isinstance(q, dict) else "w" if q else ""
    tail = {"remainder": "_r", "whole_zero": "_z"}.get(v.get("tail"), "")
    return f"{v['carry'][0]}{v['order']}b{v['B']}u{v['U']}{v['exp'][:1]}{v['split'][0]}" + w + ("l" if v.get("lanes") else "") + tail + (f"_{off}" if off else "")


def from_desc(d, p):
    """variant of the renderer for a descriptor of the derived space (tileweave/tw_derive derive.derive_variants).  A descriptor that the removed rule
    enumeration also produced gets the same variant dict as it did (same source; checked at the removal, dev-derive-only-20261220); the others carry the
    keys of the newer renderer features:
      carry 'outbuf', pair32 {param: bit} (mixed paths), tail 'remainder' | 'whole_zero'; a compile-time column remainder needs no key"""
    e = Eqs(p)
    v = dict(carry=d["carry"], order=d["order"], B=d["B"], U=d["U"], exp=d["exp"], split=d["split"], **ON)
    if d["pair32"] == "mixed":
        v["pair32"] = {e.t[t].param: int(pp in ("widen", "narrow")) for t, pp in (x.split(":") for x in d["paths"])}
    elif d["pair32"] == 1:
        v["pair32"] = 1
    if d["lanes"]:
        v["lanes"] = 1
    pads = [e.t[n].pad_i for n in e.outs]
    pad32 = all(x is not None for x in pads) and any(e.t[n].fmt in ("tile", "diag") and e.t[n].pad_i == "any" for n in e.outs)
    even = p["axes"]["i"][2]
    t = d["rows_tail"]
    if t == "remainder":                                              # not derived (tw_derive derive.facts_of: illegal, phone evidence); kept for diagnosis
        v["tail"] = "remainder"
    elif t == "guarded":                                              # one-row last bundle: computed for its first row inside the loop (no tail key)
        assert not pad32 and d["B"] == 2 and even % 2 == 1, "guarded tail: only a one-row last bundle without a 32-row tile output"
    elif t == "whole_zero":
        v["tail"] = "whole_zero"
    elif t == "whole":
        assert pad32, "whole bundle without a tile output of pad 'any': not rendered"
    return v


# ---------------------------------------------------------------- code
class Code:
    def __init__(s, e, v, share, tag="", qoff=None):
        s.e, s.v, s.share, s.B, s.U, s.tag = e, v, share, v["B"], v["U"], tag
        s.qoff, s.qoff2 = (f"q * {s.B}", f"q * {s.B // 2}") if qoff is None else (f"({qoff})", f"({qoff}) // 2")      # first row of the bundle inside the group
        assert v["joint"] or not v["conv"] and set(v["order"]) == {"R"}, "a tile register needs both rows"
        assert v["state"] or not v["joint"]
        s.group, s.out, s.ind, s.k, s.consts, s.consts32 = bool(e.perrow), [], 1, 0, {}, {}
        rows_ok = all(e.t[n].pad_i is not None for n in e.outs)
        s.pad32 = rows_ok and any(e.t[n].fmt in ("tile", "diag") and e.t[n].pad_i == "any" for n in e.outs)      # R11: the height that HMX reads
        s.base = f"g * {GROUP} + {s.qoff}" if s.group else f"p * {s.B}" if qoff is None else s.qoff
        s.carrier = {}                                                # carry 'outbuf': crossing value -> the output that the later pass overwrites at the same (i, j)
        if v["carry"] == "outbuf":
            for m in e.cross:
                s.carrier[m] = next(o for o, t in e.rows.items() if e.at[o] > e.at[m] and t.dtype == e.type(e.defs[m]) and t.pad_i is not None and t.fmt in ("tile", "row"))
        s.clamp = s.group or s.pad32 or v.get("tail") in ("whole_zero", "remainder")
        s.slots = {}                                                  # rows of the private buffer: name -> first row
        if v["carry"] == "kept":
            s.slots.update({m: n * s.B for n, m in enumerate(e.cross)})
        if not v["conv"]:
            ins, outs, at = [n for n, t in e.t.items() if t.fmt == "tile" and n not in e.defs], [n for n, t in e.rows.items() if t.fmt == "tile"], len(s.slots) * s.B
            assert v["carry"] == "kept" and len(outs) <= len(ins) and all(e.at[o] == e.n - 1 for o in outs)        # an output takes the place of an input that is read in earlier passes only
            s.slots.update({m: at + n * s.B for n, m in enumerate(ins)} | {m: at + n * s.B for n, m in enumerate(outs)})
            assert at + len(ins) * s.B <= e.p["temp"][1]

    def put(s, *lines): s.out += ["    " * s.ind + l for l in lines]
    def row(s, r): return s.base + (f" + {r}" if r else "")
    def temp(s, m, r, at): return f"{s.e.p['temp'][0]}[tid, {s.slots[m] + r}, {at}]"
    def const(s, v): return s.consts.setdefault(f16bits(max(v, LOWEST)), f"c{f16bits(max(v, LOWEST)):04x}")

    def const32(s, v, width=64):
        """R12: a constant in a float32 operation, with its own value (not rounded to float16)"""
        v = max(v, -3.4e38)
        return s.consts32.setdefault((v, width), f"d{s.tag}{len(s.consts32)}")

    def new(s, x):
        s.k += 1
        return f"{x}{s.tag}{s.k}"

    def ix(s, t, r):
        """leading indices of a row, computed before the loop over j.  R11: in another buffer the last valid row stands for the rows behind it"""
        i = f"({s.row(r)})" if not s.clamp else f"H.min({s.row(r)}, {s.e.p['axes']['i'][0]} - 1)"
        out = []
        for x in (re.sub(r"\bi\b", i, x) for x in s.e.t[t].index):
            if x not in s.ixs:
                s.ixs[x] = s.new("i")
            out.append(s.ixs[x])
        return ", ".join(out)

    # ---- one body: the registers of one pass for the column groups `cols`
    def p32(s, name):
        """R19 per tensor: pair32 is one bit for the variant, or a map parameter -> bit (mixed paths)"""
        q = s.v.get("pair32")
        return bool(q.get(s.e.t[name].param)) if isinstance(q, dict) else bool(q)

    def body(s, k, cols, sel, tail=None, only=None, zero=False):
        """cols: expressions of the groups ("=x": first column itself); sel: rows of the bundle; tail: valid columns if the last group is short; only: so many rows of the bundle are valid (R11)"""
        e, v, st = s.e, s.v, ([], [], [], [])
        order = "R" if only is not None or zero else v["order"][k]
        units = [(a, b) for a in range(s.B // 2) for b in (0, 1)] if order == "P" else sel
        pair32 = v.get("pair32") and order == "R" and v["conv"] and only is None and len(sel) % 2 == 0          # R19
        for col in cols:
            memo, at = {}, f"{col[1:]}:{col[1:]} + 64" if col[0] == "=" else f"{col} * 64:{col} * 64 + 64"

            def arr():
                a = s.new("z")
                st[0].append(f'{a} = H.local_vector_array(shape=(2, 64), dtype="float16")')
                return a

            def var(text, rank=1):
                a = s.new("v")
                st[rank].append(f"{a} = {text}")
                return a

            def once(key, make):
                if key not in memo:
                    memo[key] = make()
                return memo[key]

            def zipped(a, b):
                z = arr()
                st[1].append(f"H.zip_rows({z}[0:2, :], {a}, {b})")
                return z

            def unzipped(z):
                a = arr()
                st[1].append(f"H.unzip_rows({a}[0, :], {a}[1, :], {z}[0:2, :])")
                return a

            def load(t, u):
                x = e.t[t]
                if x.fmt == "tile":
                    if not v["conv"]:
                        return once((t, u), lambda: var(f"H.load_vector({s.temp(t, u, at)})", 0))
                    pr = u[0] if order == "P" else u // 2
                    def get():
                        z = arr()
                        st[0].append(f"H.tile_load({z}[0:2, :], {x.param}[{s.row(2 * pr)}:{s.row(2 * pr)} + 2, {at}])")
                        return z
                    z = once(("tile", t, pr), get)
                    if order == "P":
                        return once((t, u), lambda: var(f"H.load_vector({z}[{u[1]}, :64])"))
                    a = once(("rows", t, pr), lambda: unzipped(z))
                    return once((t, u), lambda: var(f"H.load_vector({a}[{u % 2}, :64])"))
                w = s.share if len(x.index) == 1 and re.fullmatch(r"i // \w+", x.index[0]) else 1     # R13
                one = lambda r: once((t, "row", r // w), lambda: var(f"H.load_vector({x.param}[{s.ix(t, r // w * w)}, {at}])", 0))
                if order == "R":
                    return one(u)
                a, b = one(2 * u[0]), one(2 * u[0] + 1)
                z = once((t, "pair", a, b), lambda: zipped(a, b))
                return once((t, "pair", a, b, u[1]), lambda: var(f"H.load_vector({z}[{u[1]}, :64])"))

            def value(n, u):
                """register of node n for unit u"""
                op = n[0]
                if op == "const":
                    return s.const(n[1])
                if not e.two(n):
                    return s.perrow_value(n, u, order)
                if op == "ref":
                    return named(n[1], u)
                if op == "load":
                    return load(n[1], u)
                a = wide_args(n, u) if e.type(n) == "float32" else [value(x, u) for x in e.kids(n)]
                text = {"add": "{} + {}", "sub": "{} - {}", "mul": "{} * {}", "max": "H.max({}, {})", "where": "H.select({} > {}, {}, {})", "exp2": s.exp2("{}", n),
                        "inv": 'H.inverse({}, numeric="hvx_f32")'}[op].format(*a)
                return once((text,), lambda: var(text))

            def wide_args(n, u):
                """operands of a float32 operation.  R12: a constant takes the width of its operation.  R19: a float16 tile read by it comes as float32 rows of the pair"""
                out = []
                for q in e.kids(n):
                    if q[0] == "const":
                        out.append(s.const32(q[1]))
                    elif pair32 and q[0] == "load" and e.t[q[1]].fmt == "tile" and s.p32(q[1]):
                        out.append(widened(q[1], u))
                    else:
                        x = value(q, u)
                        out.append(once(("wide", x), lambda x=x: var(f'H.cast({x}, "float32")')) if e.type(q) == "float16" else x)
                return out

            def widened(t, r):
                """R19: both rows of the pair in float32 at once (exact)"""
                def pair():
                    w = s.new("w")
                    st[0].extend([f'{w}l = H.local_vector_array(shape=(4, 32), dtype="float32")', f"{w} = {w}l.reshape(2, 64)",
                                  f'H.copy(dst={w}[0:2, 0:64], src={e.t[t].param}[{s.row(r // 2 * 2)}:{s.row(r // 2 * 2)} + 2, {at}], cast="float32", numeric="unzip_f16_f32")'])
                    return w
                w = once(("w32 pair", t, r // 2), pair)
                return once(("w32", t, r), lambda: var(f"H.load_vector({w}[{r % 2}, :64])", 0))

            def named(m, u):
                def make():
                    if e.at[m] < k and v["carry"] == "kept":
                        return kept(m, u)
                    if e.at[m] < k and v["carry"] == "outbuf":           # R2 outbuf: back from the output place that this pass overwrites
                        return load(s.carrier[m], u)
                    x = value(e.defs[m], u)
                    fill = s.fill(m) if tail else None               # R9: the first `tail` columns stay; in pair order two elements per column, 32 columns per register
                    return x if fill is None else var(f"H.keep({x}, {tail if order == 'R' else f'H.max(0, H.min(64, {tail} * 2 - {64 * u[1]}))'}, fill={fill})")
                return once((m, u), make)

            def kept(m, u):
                """R2: back from the private buffer, which holds the order of the pass that wrote it"""
                get = lambda r: once(("kept", m, r), lambda: var(f"H.load_vector({s.temp(m, r, at)})", 0))
                if ("R" if only is not None or zero else v["order"][e.at[m]]) == order:     # the order in which the writing pass stored it
                    return get(u if order == "R" else 2 * u[0] + u[1])
                if order == "P":
                    z = once(("kz", m, u[0]), lambda: zipped(get(2 * u[0]), get(2 * u[0] + 1)))
                    return var(f"H.load_vector({z}[{u[1]}, :64])")
                def back():
                    z = arr()
                    for h in (0, 1):
                        x = get(u // 2 * 2 + h)
                        st[1].append(f"H.store_vector({z}[{h}, :64], {x})")
                    return unzipped(z)
                z = once(("kz", m, u // 2), back)
                return var(f"H.load_vector({z}[{u % 2}, :64])")

            def readers(m):
                return [x for x, d in e.defs.items() if x != m and m in e.uses(d)]

            def stored(m, r):
                """R12: a float32 value stored into a float16 buffer is rounded once, at the store"""
                x = rowwise(m, r)
                t = e.t[s.carrier.get(m, m)]
                if e.type(e.defs[m]) == "float32" and t.dtype == "float16":
                    x = once(("narrow", m, r), lambda: var(f'H.cast({x}, "float16", numeric="qf32_convert")'))
                if zero and t.pad_i == 0:                          # whole_zero: a row behind the valid ones is replaced by 0 before the store
                    x = once(("zero", m, r), lambda: var(f"H.keep({x}, (({e.p['axes']['i'][0]}) - ({s.row(r)})) * 64, fill=0)"))
                return x

            def paired(m, pr):
                """array with the pair-order registers of rows 2 pr, 2 pr + 1"""
                def make():
                    if order == "R":
                        return zipped(*(s.const(0.) if only is not None and r >= only and e.t[s.carrier.get(m, m)].pad_i == 0 else stored(m, r) for r in (2 * pr, 2 * pr + 1)))
                    x = [named(m, (pr, h)) for h in (0, 1)]
                    z = arr()
                    st[1].extend(f"H.store_vector({z}[{h}, :64], {x[h]})" for h in (0, 1))
                    return z
                return once(("pz", m, pr), make)

            def rowwise(m, r):
                """value in row order, for a sum or a row store"""
                if order == "R":
                    return named(m, r)
                a = once(("rz", m, r // 2), lambda: unzipped(paired(m, r // 2)))
                return once(("rv", m, r), lambda: var(f"H.load_vector({a}[{r % 2}, :64])"))

            # what this pass has to deliver: reductions, carried values, outputs
            for red, (kind, (_, arg)) in e.red.items():
                if e.redat[red] == k and kind == "max_j":
                    st[2].extend([f"{red}{s.tag}_{n} = H.max({red}{s.tag}_{n}, {named(arg, u)})" for n, u in enumerate(units)])
                elif e.redat[red] == k:
                    xs = [rowwise(arg, r) for r in sel]
                    st[2].extend(f"{red}{s.tag}_{n} = H.lane_sum_add({red}{s.tag}_{n}, {x}, accumulate_dtype=\"float32\")" if v["tree"] else f"{red}{s.tag}_{n} = H.sum_accumulate({red}{s.tag}_{n}, {x}, numeric=\"qf32\")" for n, x in enumerate(xs))
            if v["carry"] == "kept":
                for m in e.cross:
                    if e.at[m] == k:
                        st[3].extend([f"H.store_vector({s.temp(m, u if order == 'R' else n, at)}, {named(m, u)})" for n, u in enumerate(units)])
            if v["carry"] == "outbuf":                                # R2 outbuf: into the output at its own (i, j), in the layout of the output
                for m in e.cross:
                    t = e.t[s.carrier[m]] if e.at[m] == k else None
                    if t is not None and t.fmt == "tile":
                        st[3].extend([f"H.tile_store({t.param}[{s.row(2 * pr)}:{s.row(2 * pr)} + 2, {at}], {paired(m, pr)}[0:2, :])" for pr in range(s.B // 2)])
                    elif t is not None:
                        st[3].extend(f"H.store_vector({t.param}[{s.ix(s.carrier[m], r)}, {at}], {stored(m, r)})" for r in (sel if only is None else range(only)))
            for m, t in e.rows.items():
                if e.at[m] != k:
                    continue
                if t.fmt == "tile" and v["conv"] and pair32 and s.p32(m) and t.dtype == "float16" and e.type(e.defs[m]) == "float32" and e.defs[m][0] == "mul" and not readers(m):
                    for pr in range(s.B // 2):                       # R19: the last product in qf32, both rows rounded once to float16
                        q = [once(("q32", m, r), lambda r=r: var("H.qf32_mul({}, {})".format(*wide_args(e.defs[m], r)))) for r in (2 * pr, 2 * pr + 1)]
                        st[3].append(f'H.zip_store({t.param}[{s.row(2 * pr)}:{s.row(2 * pr)} + 2, {at}], {q[0]}, {q[1]}, numeric="qf32_state")')
                    continue
                if t.fmt == "tile" and v["conv"]:
                    st[3].extend([f"H.tile_store({t.param}[{s.row(2 * pr)}:{s.row(2 * pr)} + 2, {at}], {paired(m, pr)}[0:2, :])" for pr in range(s.B // 2)])
                    continue
                for r in sel if only is None else range(only):
                    x = stored(m, r)
                    if t.dtype == "float32" and e.type(e.defs[m]) == "float16":
                        x = var(f'H.cast({x}, "float32")')
                    st[3].append(f"H.store_vector({s.temp(m, r, at)}, {x})" if t.fmt == "tile" else f"H.store_vector({t.param}[{s.ix(m, r)}, {at}], {x})")
        s.put(*(l for part in st for l in part))                      # R7: reads, arithmetic, reductions, writes

    def exp2(s, x, n):
        return f'H.exp2({x}, numeric="{"hvx_f16_neg_fixed" if s.v["exp"] == "neg" else "hvx_f16"}")'

    def fill(s, name):
        """R9: what the replaced columns of a named value must hold, None if an earlier replacement already gives it"""
        e, env = s.e, {}
        for m in e.jmaps:
            want = {LOWEST if kind == "max_j" else 0. for kind, a in e.red.values() if a == ("ref", m)} | ({0.} if m in e.rows and e.rows[m].pad_j == 0 else set())
            assert len(want) < 2, "one value needs two different constants"
            w = next(iter(want), None)
            follows = w is not None and env and e.range(e.defs[m], env) == (w, w)
            if m == name:
                return None if w is None or follows else s.const(w) if w else "0"
            if w is not None:
                env[m] = w

    # ---- per-row values
    def perrow_value(s, n, u, order):
        """broadcast of a per-row value to the registers of unit u, made before the loop over j (R14)"""
        key = (n, u if order == "R" else u[0])
        if key not in s.cast:
            if s.group and not s.v["state"]:
                return s.whole(n, u)
            s.cast[key] = x = s.new("b")
            if s.group:
                src, t = s.whole(n), s.e.type(n)
                s.pre.append(f"{x} = H.broadcast({src}[{s.qoff} + {u}], \"{t}\", shape=(64,))" if order == "R" else f"{x} = H.broadcast_pair({src}, {s.qoff2} + {u[0]})")
            else:
                s.pre.append(f"{x} = {s.element(n, u)}")
        return s.cast[key]

    def element(s, n, r, width=64):
        """R14 outside a group: a per-row expression of one row on whole registers, every place the same value (R12 widths)"""
        e, op = s.e, n[0]
        if op == "ref":
            return s.element(e.defs[n[1]], r, width)
        if op == "load":
            t = e.t[n[1]]
            row = s.row(r) if not s.clamp else f"H.min({s.row(r)}, {e.p['axes']['i'][0]} - 1)"
            assert t.dtype == "float32" or width == 64, "a float16 value on 32 places"
            if s.v.get("lanes") and t.fmt == "vec" and width == 64:      # R20: the register of the 64 rows around it, then its lane; R21: loaded once per register (s.regs)
                return f'H.broadcast({s.regs[t.param]}[({row}) % 64], "{t.dtype}", shape=(64,))'
            return f'H.broadcast({t.param}[{row}], "{t.dtype}", shape=({width},))'
        if op == "const":
            return s.const32(n[1], width) if width != 64 or e.type(n) == "float32" else s.const(n[1])
        wide = e.type(n) == "float32" or width != 64
        if wide:
            a = [s.const32(q[1], width) if q[0] == "const" else s.element(q, r, width) for q in e.kids(n)]
            a = [f'H.cast({x}, "float32")' if q[0] != "const" and e.type(q) == "float16" and width == 64 else x for x, q in zip(a, e.kids(n))]
        else:
            a = [s.element(q, r, width) for q in e.kids(n)]
        assert op != "exp2" or not wide, "exp2 exists for float16 only"
        return {"add": "({} + {})", "sub": "({} - {})", "mul": "({} * {})", "max": "H.max({}, {})", "exp2": s.exp2("{}", n), "inv": 'H.inverse({}, numeric="hvx_f32")'}[op].format(*a)

    def whole(s, n, r=None):
        """per-row expression on the 64 rows of the group (r: on one row, the same value in every place); reductions and bundle values come from s.irow"""
        e, op = s.e, n[0]
        if op == "ref":
            return s.irow[n[1]] if n[1] in s.irow else s.whole(e.defs[n[1]], r)
        if op == "load":
            if n[1] not in s.irow:
                t, x = e.t[n[1]], f"old_{n[1]}"
                text = f"H.load_vector({t.param}[g * 64:g * 64 + 64])" if s.v["state"] else f'H.broadcast({t.param}[{s.row(s.now)}], "{t.dtype}", shape=(64,))'
                s.start.append(f"{x} = " + (f'H.cast({text}, "float16", numeric="qf32_convert")' if t.dtype == "float32" and e.type(n) == "float16" else text))
                s.irow[n[1]] = x
            return s.irow[n[1]]
        if op == "const":
            return s.const(n[1])
        if e.type(n) == "float32":
            a = [s.const32(q[1]) if q[0] == "const" else s.whole(q, r) for q in e.kids(n)]
            a = [f'H.cast({x}, "float32")' if q[0] != "const" and e.type(q) == "float16" else x for x, q in zip(a, e.kids(n))]
        else:
            a = [s.whole(x, r) for x in e.kids(n)]
        return {"add": "({} + {})", "sub": "({} - {})", "mul": "({} * {})", "max": "H.max({}, {})", "exp2": s.exp2("{}", n), "inv": 'H.inverse({}, numeric="hvx_f32")'}[op].format(*a)

    def assign(s, x, n):
        """x = per-row expression, after the loads that it needs"""
        text = s.whole(n)
        s.put(*s.start, f"{x} = {text}")
        s.start = []

    def finish(s, red, sel):
        """one accumulator per row -> elements q * B + sel[0] .. of a per-row register.  The joint primitives take four and repeat the results with period four"""
        e, kind, n = s.e, s.e.red[red][0], len(sel)
        a = [f"{red}{s.tag}_{r}" for r in range(n)]
        if kind == "max_j" and s.v["order"][e.redat[red]] == "P" and not s.forced_r:      # forced_r: a bundle with rows behind the end runs in row order     # the pair-order accumulators of a pair become those of its two rows
            for pr in range(n // 2):
                z, y = s.new("z"), s.new("z")
                s.put(*(f'{x} = H.local_vector_array(shape=(2, 64), dtype="float16")' for x in (z, y)), *(f"H.store_vector({z}[{h}, :64], {a[2 * pr + h]})" for h in (0, 1)),
                      f"H.unzip_rows({y}[0, :], {y}[1, :], {z}[0:2, :])", *(f"w{s.tag}{2 * pr + h} = H.load_vector({y}[{h}, :64])" for h in (0, 1)))
            a = [f"w{s.tag}{r}" for r in range(n)]
        if s.v["tree"]:
            four = lambda i: f"H.{'lane_max_x4' if kind == 'max_j' else 'lane_sum_x4'}({', '.join(a[(i + r) % n] for r in range(4))})"
            parts = [(four(i), i, 4) for i in range(0, n, 4)]
        else:
            t = "float16" if kind == "max_j" else "float32"
            parts = [(f'H.broadcast({f"H.reduce_max({x}, axis=0, keepdims=True)" if kind == "max_j" else f"H.sum_finish({x})"}, "{t}", shape=(64,))', i, 1) for i, x in enumerate(a)]
        s.put(f"{red}{s.tag} = {parts[0][0]}", *(f"{red}{s.tag} = H.insert_lanes({red}{s.tag}, {x}, {s.qoff} + {i}, {c})" for x, i, c in parts[1:]))
        s.irow[red] = f"{red}{s.tag}"

    # ---- loops
    def loops(s, k, sel, only=None, zero=False):
        e, (valid, full, mult), U = s.e, s.e.p["axes"]["j"], s.U
        s.cast, s.pre, s.ixs = {}, [], {}
        mark = len(s.out)

        def block(head, cols, tail=None):
            s.put(head)
            s.ind += 1
            s.body(k, cols, sel, tail, only, zero)
            s.ind -= 1
        turns = [f"(u * {U} + {c})" if U > 1 else "u" for c in range(U)]
        if valid == full:                                            # width known when HexTile compiles
            block(f"for u in H.serial({full} // {64 * U}):", turns)
            if U > 1 and mult % (64 * U) and not (str(full).isdigit() and int(full) % (64 * U) == 0):     # compile-time remainder of the batch: U = 1 body
                block(f"for j in H.serial({full} // {64 * U} * {U}, {full} // 64):", ["j"])
            if mult % 64:                                            # R16, R17
                assert not e.red, "R16 needs a block without reductions"
                s.put(f"if {full} % 64 != 0:")
                s.ind += 1
                block(f"if {full} >= 64:", [f"=({full} - 64)"])
                s.put("else:")
                s.ind += 1
                s.narrow(sel, only)
                s.ind -= 2
        else:
            block(f"for u in H.serial(full // {U}):" if U > 1 else "for u in H.serial(full):", turns)
            if U > 1:
                block(f"for j in H.serial(full // {U} * {U}, full):", ["j"])
            block("if tail > 0:", ["full"], "tail")
        s.out[mark:mark] = ["    " * s.ind + l for l in (*(f"{x} = {t}" for t, x in s.ixs.items()), *s.pre)]

    def narrow(s, sel, only):
        """R17: a full length below 64 (32): every value float32 on 32 places, one register.  Legal: maps only, the outputs are float32 rows, the inputs that change
        along j are float16 tiles (widened in pairs of rows, exact) or float32 rows"""
        e, memo, at = s.e, {}, "0:32"
        assert all(t.fmt == "row" and t.dtype == "float32" for t in e.rows.values()) and not e.red and not e.perrow, "R17: float32 row outputs, maps only"

        def once(key, text, pre=None):
            if key not in memo:
                memo[key] = s.new("v")
                s.put(*(pre or []), f"{memo[key]} = {text}")
            return memo[key]

        def value(n, r):
            op = n[0]
            if op == "const":
                return s.const32(n[1], 32)
            if not e.two(n):
                return once(("row", n, r), s.element(n, r, 32))
            if op == "ref":
                return value(e.defs[n[1]], r)
            if op == "load":
                t = e.t[n[1]]
                if t.fmt == "tile":
                    def pair():
                        z = s.new("w")
                        s.put(f'{z} = H.local_vector_array(shape=(2, 32), dtype="float32")',
                              f'H.copy(dst={z}[0:2, 0:32], src={t.param}[{s.row(r // 2 * 2)}:{s.row(r // 2 * 2)} + 2, {at}], cast="float32", numeric="unpack_pair_f16_f32")')
                        return z
                    z = memo[("tile", n[1], r // 2)] = memo.get(("tile", n[1], r // 2)) or pair()
                    return once(("t", n[1], r), f"H.load_vector({z}[{r % 2}, 0:32])")
                assert t.dtype == "float32", "R17: float16 rows"
                return once(("l", n[1], r), f"H.load_vector({t.param}[{s.ix(n[1], r)}, {at}])")
            assert op in ("add", "sub", "mul", "max"), f"R17: {op}"
            a = [value(x, r) for x in e.kids(n)]
            return once((op, *a), {"add": "{} + {}", "sub": "{} - {}", "mul": "{} * {}", "max": "H.max({}, {})"}[op].format(*a))
        for r in sel if only is None else range(only):
            for m, t in e.rows.items():
                s.put(f"H.store_vector({t.param}[{s.ix(m, r)}, {at}], {value(e.defs[m], r)})")

    def bundle(s, only=None, zero=False):
        zrow = zero
        s.forced_r = only is not None or zero
        e, v = s.e, s.v
        valid, full, _ = e.p["axes"]["j"]
        rows = list(range(s.B))
        convert = lambda names, text: [s.put(f"for j in H.serial(H.ceildiv({valid}, 64)):"), [text(m, pr) for m in names for pr in range(s.B // 2)]]
        at = "j * 64:j * 64 + 64"

        def into(m, pr):
            z, a, r = s.new("z"), s.new("z"), 2 * pr
            s.put(*("    " + l for l in (*(f'{x} = H.local_vector_array(shape=(2, 64), dtype="float16")' for x in (z, a)), f"H.tile_load({z}[0:2, :], {e.t[m].param}[{s.row(r)}:{s.row(r)} + 2, {at}])",
                                         f"H.unzip_rows({a}[0, :], {a}[1, :], {z}[0:2, :])", *(f"H.store_vector({s.temp(m, r + h, at)}, H.load_vector({a}[{h}, :64]))" for h in (0, 1)))))

        def back(m, pr):
            z, r = s.new("z"), 2 * pr
            s.put(*("    " + l for l in (f'{z} = H.local_vector_array(shape=(2, 64), dtype="float16")', f"H.zip_rows({z}[0:2, :], H.load_vector({s.temp(m, r, at)}), H.load_vector({s.temp(m, r + 1, at)}))",
                                         f"H.tile_store({e.t[m].param}[{s.row(r)}:{s.row(r)} + 2, {at}], {z}[0:2, :])")))
        if not v["conv"]:
            convert([m for m in s.slots if m not in e.defs], into)
        for sel in [rows] if v["joint"] else [[r] for r in rows]:
            s.now = sel[0]
            if not v["state"]:
                s.irow = {}
            for k in range(e.n):
                for red, (kind, _) in e.red.items():
                    if e.redat[red] == k:
                        zero = 'H.vector(shape=(64,), dtype="float32", init=0)' if v["tree"] else 'H.vector(shape=(32,), dtype="qf32", init=0)'
                        s.put(*(f"{red}{s.tag}_{r} = " + (f'H.broadcast_bits(0x{f16bits(LOWEST):X}, "float16", shape=(64,))' if kind == "max_j" else zero) for r in range(len(sel))))
                s.loops(k, sel, only, zrow)
                for red in e.red:
                    if e.redat[red] == k:
                        s.finish(red, sel)
                for n in e.inbundle:                                 # R14
                    if e.lev(e.defs[n]) == k + 1:
                        text = s.whole(e.defs[n])
                        if not v["state"]:
                            s.put(*s.start)
                            s.start = []
                        s.put(f"{n}{s.tag}_b = {text}")
                        s.irow[n] = f"{n}{s.tag}_b"
            if v["state"]:
                for n in e.collect:
                    s.put(f"{n}_g = H.insert_lanes({n}_g, {s.irow[n]}, {s.row(sel[0]).split(' + ', 1)[1]}, {len(sel)})")
            elif s.group:
                s.results()
        if not v["conv"]:
            convert([m for m in s.slots if m in e.rows], back)
        empty = [t for t in e.rows.values() if t.pad_j == 0]         # R10
        if empty:
            s.put(f"for j in H.serial(H.ceildiv({valid}, 64), {full} // 64):")
            s.ind += 1
            for t in empty:
                s.zeros(t, at)
            s.ind -= 1

    def results(s):
        """per-row results: of the group, or of one row"""
        e = s.e
        for n in e.atgroup:
            s.assign(f"{n}_g", e.defs[n])
            s.irow[n] = f"{n}_g"
        rows = e.p["axes"]["i"][0]
        for n in e.perrow:
            t, x = e.t[n], s.irow[n]
            assert t.pad_i == "any", "per-row output with strict padding"
            wide = f'H.cast({x}, "float32")' if e.type(e.defs[n]) == "float16" and t.dtype == "float32" else x
            if not s.v["state"]:
                r = s.row(s.now)
                if t.fmt == "diag":                              # a tile holds rows 2a, 2a + 1 interleaved: row x, column x is element 64a + 2x + x % 2; the rest of the two rows is 0
                    if s.now % 2 == 0:
                        s.put(*(f"H.store_vector({t.param}[({r}) // 32, ({r}) % 32 + {h}, 0:32], H.vector(shape=(32,), dtype=\"float16\", init=0))" for h in (0, 1)))
                    s.put(f"d = ({r}) % 32", f"{t.param}[({r}) // 32, d // 2 * 2 + d // 16, (2 * d + d % 2) % 32] = H.extract({x}, 0)")
                else:
                    s.put(f"{t.param}[{r}] = H.extract({wide}, 0)")
            elif t.fmt == "diag":
                s.put(f"H.scatter_diagonal({t.param}, first_row=g * 64, values={x}, valid_rows={rows} - g * 64)")
            else:
                s.put(f"H.store_vector({t.param}[g * 64:g * 64 + 64], {wide})")

    def zeros(s, t, at):
        assert t.fmt == "tile", "padding of row buffers"
        z = s.new("z")
        s.put(f'{z} = H.local_vector_array(shape=(2, 64), dtype="float16")', *(f"H.store_vector({z}[{h}, :64], {s.const(0.)})" for h in (0, 1)),
              *(f"H.tile_store({t.param}[{s.row(2 * pr)}:{s.row(2 * pr)} + 2, {at}], {z}[0:2, :])" for pr in range(s.B // 2)))

    def items(s, var, n, first=None):
        """R5"""
        plus = f"{first} + " if first else ""
        if s.v["split"] == "turn":
            s.put(f"for {var} in H.serial({plus}tid, {n}, nworkers):")
        else:
            s.put(f"count = {n}" + (f" - {first}" if first else ""), "part = H.ceildiv(count, nworkers)", f"for {var} in H.serial({plus}H.min(tid * part, count), {plus}H.min(tid * part + part, count)):")
        s.ind += 1

    def strips(s, count):
        """R21: the loop over bundles split into a loop over 64-row registers and a loop over the G = 64 / B bundles in one, each thread keeping its bundles (turn: the same
        residue mod nworkers; share: the same contiguous range).  The registers of the vec inputs (R20) are loaded in the outer loop.  Legal: they are read only by the block,
        and a lane index depends on p only through p * B // 64: the row of a lane is min(p B + r, rows - 1), and p B < align_up(rows, 32) puts p B and rows - 1 into one register"""
        e, G = s.e, GROUP // s.B
        vecs = sorted({q[1] for n in e.jmaps for q in walk(e, e.defs[n]) if q[0] == "load" and e.t[q[1]].fmt == "vec"})
        if s.v["split"] == "turn":
            s.put(f"count = {count}", f"for g in H.serial(H.ceildiv(count, {G})):")
            first, step = f"g * {G} + (tid + nworkers - g * {G} % nworkers) % nworkers", "nworkers"
            last = f"H.min(g * {G} + {G}, count)"
        else:
            s.put(f"count = {count}", "part = H.ceildiv(count, nworkers)", "lo = H.min(tid * part, count)", "hi = H.min(tid * part + part, count)",
                  f"for g in H.serial(lo // {G}, H.ceildiv(hi, {G})):")
            first, last, step = f"H.max(lo, g * {G})", f"H.min(hi, g * {G} + {G})", None
        s.ind += 1
        s.regs = {}
        for t in vecs:
            s.regs[e.t[t].param] = x = s.new("r")
            s.put(f"{x} = H.load_vector({e.t[t].param}[g * 64:g * 64 + 64])")
        s.put(f"for p in H.serial({first}, {last}" + (f", {step}):" if step else "):"))
        s.ind += 1

    # ---- row tails of the derived space (R3 / R11): remainder bundle, zero padding in the whole bundle
    def rows_loop(s):
        """loop over the bundles for tail 'remainder' (rows // B full bundles) or 'whole_zero' (bundles up to the multiple of 32, rows behind the valid ones replaced by 0)"""
        rows = s.e.p["axes"]["i"][0]
        if s.v["tail"] == "remainder":
            count = f"{rows} // {s.B}"
        else:
            assert 32 % s.B == 0 and not s.group, "whole_zero: bundles inside the 32-row tiles"
            count = f"H.align_up({rows}, 32) // {s.B}"
        if s.v.get("lanes"):
            s.strips(count)
        else:
            s.items("p", count)
        if s.v["tail"] == "remainder":
            s.bundle()
        else:
            for head, zero in ((f"if p * {s.B} + {s.B} <= {rows}:", False), ("else:", True)):
                s.put(head)
                s.ind += 1
                s.bundle(zero=zero)
                s.ind -= 1

    def tail_rows(s):
        """after the loop over the bundles (indentation of the function body): the peeled last bundle and the rows behind the valid ones"""
        if s.v["tail"] != "remainder":
            return
        rows = s.e.p["axes"]["i"][0]
        s.put(f"if tid == ({rows}) // {s.B} % nworkers:")
        s.ind += 1
        first = f"({rows}) // {s.B} * {s.B}"
        s.put(f"rem{s.tag} = {rows} - {first}")
        s.peel(first)
        s.ind -= 1
        s.fill_rows()

    def peel(s, first):
        """the last bundle of r = rem rows (a run-time value): one copy of compile-time size per possible r (a multiple of gcd(row multiple, B)); a tile register takes both
        rows of a pair, so r is rounded up to the pair and the row behind is computed from the clamped row (pad 'any') or 0 (pad 0) or not stored (rows)"""
        e, B = s.e, s.B
        even = e.p["axes"]["i"][2]
        step = 2 if any(t.fmt == "tile" for t in e.t.values()) else 1
        for r in sorted({even * k % B for k in range(B)} - {0}):
            Bp = -(-r // step) * step
            s.put(f"if rem{s.tag} == {r}:")
            c = Code(e, dict(s.v, B=Bp, lanes=0, tail=None), s.share, tag=f"{s.tag}r{r}_", qoff=first)
            c.consts, c.consts32, c.ind, c.out = s.consts, s.consts32, s.ind + 1, []
            if s.group:
                c.irow, c.start = s.irow, s.start
            else:
                c.irow, c.start, c.now = {}, [], 0
            c.bundle(r if Bp != r else None)
            s.out += c.out

    def fill_rows(s):
        """rows behind the peeled bundle up to the multiple of 32 in every tile output that HMX reads (pad 0 or 'any'): 0, whole pairs, threads in turn"""
        e = s.e
        rows, (valid, full, _) = e.p["axes"]["i"][0], e.p["axes"]["j"]
        for t in e.rows.values():
            if t.fmt == "tile" and t.pad_i is not None:
                z = s.new("z")
                s.put(f"for pr in H.serial(H.ceildiv({rows}, 2) + tid, H.ceildiv({rows}, 32) * 16, nworkers):", f"    for j in H.serial({full} // 64):",
                      f'        {z} = H.local_vector_array(shape=(2, 64), dtype="float16")', *(f"        H.store_vector({z}[{h}, :64], {s.const(0.)})" for h in (0, 1)),
                      f"        H.tile_store({t.param}[2 * pr:2 * pr + 2, j * 64:j * 64 + 64], {z}[0:2, :])")

    def zero_rows(s):
        """R11 pad 0 rows of the default tails (the loop of text()), for a caller that emits the rows loop itself (R24 fusion)"""
        e, (rows, _, _), (_, full, _) = s.e, s.e.p["axes"]["i"], s.e.p["axes"]["j"]
        for t in e.rows.values():
            if t.pad_i == 0:
                s.items("p", f"H.ceildiv({rows}, 32) * {32 // s.B}", f"H.ceildiv({rows}, {s.B})")
                s.put(f"for j in H.serial({full} // 64):")
                s.ind += 1
                s.zeros(t, "j * 64:j * 64 + 64")
                s.ind -= 2

    def text(s):
        e, p = s.e, s.e.p
        rows, _, even = p["axes"]["i"]
        valid, full, _ = p["axes"]["j"]
        if valid != full:
            s.put(f"full = {valid} // 64", f"tail = {valid} - full * 64")
        s.irow, s.start, s.now = {}, [], 0
        if s.group:
            s.items("g", f"H.ceildiv({rows}, {GROUP})")
            mark = len(s.out)
            if s.v["state"]:
                for n in e.collect:
                    s.put(f'{n}_g = H.vector(shape=(64,), dtype="{e.type(e.defs[n])}", init=0)')
            top = f"H.align_up({rows}, 32)" if s.pad32 else rows
            if s.v.get("tail") == "remainder":                       # full bundles of the group, then the peeled last one (R3 remainder)
                s.put(f"for q in H.serial(H.min({GROUP // s.B}, ({rows} - g * {GROUP}) // {s.B})):")
            else:
                s.put(f"for q in H.serial(H.min({GROUP // s.B}, H.ceildiv({top} - g * {GROUP}, {s.B}))):")
            s.ind += 1
            s.bundle()
            s.ind -= 1
            if s.v.get("tail") == "remainder":
                first = f"H.min({GROUP}, {rows} - g * {GROUP}) // {s.B} * {s.B}"          # an expression, not a scalar: the analyzer sees that it is a multiple of B
                s.put(f"rem{s.tag} = H.min({GROUP}, {rows} - g * {GROUP}) - {first}")
                s.peel(first)
            if s.v["state"]:
                s.out[mark:mark] = ["    " * s.ind + l for l in s.start]
                s.start = []
                s.irow = {n: x for n, x in s.irow.items() if n in e.t and n not in e.defs} | {n: f"{n}_g" for n in e.collect}
                s.results()
            if s.v.get("tail") == "remainder":
                s.ind = 1
                s.fill_rows()
        elif s.v.get("tail") in ("remainder", "whole_zero"):
            s.rows_loop()
            s.ind = 1
            s.tail_rows()
        else:
            count = f"H.align_up({rows}, 32) // {s.B}" if s.pad32 else f"{rows} // {s.B}" if even % s.B == 0 else f"H.ceildiv({rows}, {s.B})"
            if s.v.get("lanes"):
                s.strips(count)
            else:
                s.items("p", count)
            if s.pad32 or even % s.B == 0:
                s.bundle()
            else:                                                    # R11: the second row of the last bundle may be behind the end
                for head, only in ((f"if p * {s.B} + 1 < {rows}:", None), ("else:", 1)):
                    s.put(head)
                    s.ind += 1
                    s.bundle(only)
                    s.ind -= 1
            s.ind -= 2 if s.v.get("lanes") else 1
            for t in e.rows.values():
                if t.pad_i == 0:
                    s.items("p", f"H.ceildiv({rows}, 32) * {32 // s.B}", f"H.ceildiv({rows}, {s.B})")
                    s.put(f"for j in H.serial({full} // 64):")
                    s.ind += 1
                    s.zeros(t, "j * 64:j * 64 + 64")
                    s.ind -= 2
        return ([f'    {x} = H.broadcast_bits(0x{b:04X}, "float16", shape=(64,))' for b, x in s.consts.items()] +
                [f'    {x} = H.broadcast({v!r}, "float32", shape=({w},))' for (v, w), x in s.consts32.items()] + s.out)


def render(e, v):
    """whole source of a variant, the signature of the specification unchanged.  R18: with optional tensors a second copy for the call without them"""
    p = e.p
    fn, args = re.match(r"def (\w+)\((.*)\):", p["signature"]).groups()
    valid, full, _ = p["axes"]["j"]
    copies = [(e, "")] + ([(Eqs(p, absent=True), "_absent")] if e.optional else [])
    text, calls = [], []
    for c, tag in copies:
        div = next((m[1] for t in c.t.values() if t.fmt == "row" and len(t.index) == 1 for m in [re.fullmatch(r"i // (\w+)", t.index[0])] if m), None)      # R13
        sure = min(p["facts"].get(div, 1), v["B"])
        shares = [w for w in (8, 4, 2, 1) if sure <= w <= v["B"]] if div and v["joint"] else [1]
        for w in shares:
            text += ["@H.inline", f"def {fn}{tag}_w{w}({args}):", *Code(c, v, w).text(), "", ""]
        out, ind = [], 0
        for n, w in enumerate(shares):
            last = n == len(shares) - 1
            if not last:
                out.append("    " * ind + f"if {div} % {w} == 0:")
            d = ind + (not last)
            call = lambda a, d: "    " * d + f"{fn}{tag}_w{w}({a})"
            out += ["    " * d + f"if {valid} == {full}:", call(re.sub(rf"\b{valid}\b", full, args), d + 1), "    " * d + "else:", call(args, d + 1)] if valid != full and v["full"] else [call(args, d)]      # R15
            if not last:
                out.append("    " * ind + "else:")
                ind += 1
        calls.append(out)
    text += ["@H.worker", p["signature"], "    H.stack_budget(65536)", *(f'    {x} = H.scalar_cast({x}, "int32")' for x in p["runtime"]),
             *(f"    H.annotate_layout({{{t.param}: {t.layout}}})" for t in e.t.values() if t.layout)]
    if len(calls) == 1:
        text += ["    " + l for l in calls[0]]
    else:
        text += [f"    if {' and '.join(f'H.present({x})' for x in e.optional)}:", *("        " + l for l in calls[0]), "    else:", *("        " + l for l in calls[1])]
    return "\n".join(text) + "\n"


def scratch(e, v, full):
    """bytes of the private buffer that a thread uses"""
    s = Code(e, v, 1).slots
    return (max(s.values()) + v["B"]) * full * 2 if s else 0


def fuse(problems, fn, combos, disjoint=True):
    """R24 fusion: blocks that a caller runs one after the other on the same thread and the same rows become one loop over the bundles, each bundle going through
    every block (the bodies one after the other).  Legal: every block is a map over rows (no per-row output, no reduction across rows: no group), the row domains are
    equal (the same row-count expression, the same padding to 32 rows: R11), the column lengths are known when HexTile compiles, and the blocks are independent in the
    dependence graph (no buffer that one writes is read or written by another; the caller passes distinct buffers): then every element is computed by the same
    operations from the same inputs, only the order of independent statements changes.  -> {name: (variants, source)}
    combos: the variants to fuse (lists of variant dicts, one per block; from the derived space: tw_derive caller.fused_variants + from_desc).  disjoint: PREMISE stated by the caller that the
    buffers it passes to different parameters do not overlap (parameter names are compared; without the premise there is no fusion).  Row tails: every block the same
    tail; pad 0 rows and the remainder bundle are emitted after the loop, block by block (2026-12-20 derive3)."""
    assert disjoint, "R24 needs the caller's premise that distinct parameters are distinct, non-overlapping buffers"
    es = [Eqs(p) for p in problems]
    sig = [re.match(r"def (\w+)\((.*)\):", p["signature"]).groups()[1].split(", ") for p in problems]
    args = list(dict.fromkeys(a for s in sig for a in s))
    for p, e in zip(problems, es):
        assert not e.perrow and not e.optional and p["axes"]["j"][0] == p["axes"]["j"][1], "R24: maps over rows, fixed columns"
        assert p["axes"]["i"][0] == problems[0]["axes"]["i"][0]
    outs = [{e.t[n].param for n in e.outs} for e in es]
    uses = [{t.param for t in e.t.values()} for e in es]
    assert all(not (outs[a] & uses[b]) for a in range(len(es)) for b in range(len(es)) if a != b), "R24: dependent blocks"
    out = {}
    for combo in [[(v, name(v)) for v in c] for c in combos]:
        cs = [Code(e, v, 1, tag="abcdefgh"[k]) for k, (e, (v, _)) in enumerate(zip(es, combo))]
        if len({c.pad32 for c in cs}) > 1 or len({c.v.get("tail") for c in cs}) > 1 or len({(c.B, c.v["split"]) for c in cs}) > 1:
            continue
        rows, _, even = problems[0]["axes"]["i"]
        B = cs[0].B
        rem = cs[0].v.get("tail") == "remainder"
        assert cs[0].v.get("tail") in (None, "remainder"), "R24: whole_zero not fused"
        if not rem and not cs[0].pad32 and any(p["axes"]["i"][2] % B for p in problems):
            continue                                              # the odd last bundle (R11) is not fused
        head = cs[0]
        head.out, head.ind = [], 1
        count = f"{rows} // {B}" if rem else f"H.align_up({rows}, 32) // {B}" if head.pad32 else f"{rows} // {B}"
        lanes = [c for c in cs if c.v.get("lanes")]
        if lanes:                                                  # R21 for the union of the vec registers
            regs = {}
            G = GROUP // B
            if head.v["split"] == "turn":
                head.put(f"count = {count}", f"for g in H.serial(H.ceildiv(count, {G})):")
                loop = f"for p in H.serial(g * {G} + (tid + nworkers - g * {G} % nworkers) % nworkers, H.min(g * {G} + {G}, count), nworkers):"
            else:
                head.put(f"count = {count}", "part = H.ceildiv(count, nworkers)", "lo = H.min(tid * part, count)", "hi = H.min(tid * part + part, count)",
                         f"for g in H.serial(lo // {G}, H.ceildiv(hi, {G})):")
                loop = f"for p in H.serial(H.max(lo, g * {G}), H.min(hi, g * {G} + {G})):"
            head.ind += 1
            for c in lanes:
                for t in sorted({q[1] for n in c.e.jmaps for q in walk(c.e, c.e.defs[n]) if q[0] == "load" and c.e.t[q[1]].fmt == "vec"}):
                    if c.e.t[t].param not in regs:
                        regs[c.e.t[t].param] = x = head.new("r")
                        head.put(f"{x} = H.load_vector({c.e.t[t].param}[g * 64:g * 64 + 64])")
            for c in cs:
                c.regs = regs
            head.put(loop)
            head.ind += 1
        else:
            head.items("p", count)
        body, header, ind = [], list(head.out), head.ind
        for c in cs:
            c.out, c.ind, c.irow, c.start, c.now = [], ind, {}, [], 0
            c.bundle()
            body += c.out
        for c in cs:                                               # after the loop: pad 0 rows (R11) or the peeled bundle and the rows behind it, block by block
            c.out, c.ind = [], 1
            if rem:
                c.irow, c.start, c.now = {}, [], 0
                c.tail_rows()
            else:
                c.zero_rows()
            body += c.out
        lines = header + body
        consts = {}
        for c in cs:
            consts.update({x: f'    {x} = H.broadcast_bits(0x{b:04X}, "float16", shape=(64,))' for b, x in c.consts.items()})
            consts.update({x: f'    {x} = H.broadcast({v!r}, "float32", shape=({w},))' for (v, w), x in c.consts32.items()})
        nm = "+".join(n for _, n in combo)
        text = "\n".join(["@H.inline", f"def {fn}_w1({', '.join(args)}):", *consts.values(), *lines, "", "",
                          "@H.worker", f"def {fn}({', '.join(args)}):", "    H.stack_budget(65536)",
                          *dict.fromkeys(f'    {x} = H.scalar_cast({x}, "int32")' for p in problems for x in p["runtime"]),
                          f"    {fn}_w1({', '.join(args)})"]) + "\n"
        out[nm] = ([v for v, _ in combo], text)
    return out

