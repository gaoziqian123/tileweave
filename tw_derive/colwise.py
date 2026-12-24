"""Reductions and scans over the ROW axis (2026-12-21 derive-allops2): sum_i(x), max_i(x) (one value per column) and cumsum_i(x) (inclusive prefix over
the rows, one value per (i, j)).  Derived from the same monoid laws as the row reductions over j (facts.MONOIDS) and the device facts; nothing here names
a block, an operator, a shape or a seed.

Laws used (facts.MONOIDS):
  sum_i / max_i   the monoid is associative and commutative: the rows may be visited in any order and split over B partial accumulators that are
                  combined at the end (a tree); the identity is the start value.  Columns never mix: every operation is a map over j or a reduction /
                  scan over i, so the columns are independent and column groups may go to different threads (R5 over column groups).
  cumsum_i        the prefix of an associative monoid: y_i = y_(i-1) (+) x_i.  The rows are visited in order (one accumulator, B = 1); the columns are
                  independent as above.
  A reduction over the threads of a caller (the merge of per-thread partials) is the same block with the thread index as the row axis: by
  associativity the reduction of the partials equals the reduction of all values (the two-stage form of a split reduction, R27).

The loop of such a block is column-major: column groups outside (split over the threads), the rows inside (in order); per-row (vec) operands are
broadcast at their row, row operands without i (index '()' or a constant row) are loaded once per column group.

Legality (each refusal names its reason; derive_variants returns no descriptor then):
  - no reduction over j in the same block (the row-major passes of derive.py would be needed as well);
  - every (i, j) tensor is in the row format (a tile register holds two rows: the column-major loop visits one row at a time);
  - outputs: (i, j) rows, or one row without i (the result of sum_i / max_i and maps of it); no per-row output;
  - the value of a reduction over i is not read by an (i, j) value (it is ready only after the last row);
  - column unit: 64 columns (one float16 register, a float32 pair) if the column multiple is a multiple of 64; 32 columns (one float32 register) if it
    is a multiple of 32 and every column tensor is float32; the valid columns equal the full columns (no column tail);
  - a parameter that is read and written (in place) is read only at the row being written (index equal to the written one): the read comes first in
    the same step.
"""
import math
import re

import device_hexagon as D
import facts as F
from graph import Graph

IOPS = F.ROW_AXIS_OPS                                                  # operation over i -> its monoid in facts.MONOIDS (the same law, other axis)
SCANS = ("cumsum_i",)
ROW_STEPS = (1, 2, 4)                                                 # partial accumulators per reduction (search grid, not a legality rule)


def applies(p):
    return any(re.search(rf"\b{k}\(", p["eqs"]) for k in IOPS)


def has_i(index):
    return any(re.search(r"\bi\b", x) for x in index)


class Col:
    """dependence facts of a column-major block"""

    def __init__(s, p):
        s.p, s.g = p, Graph(p)
        s.t, s.defs, s.order = s.g.t, s.g.defs, s.g.order
        s.outs = [n for n in s.t if n in s.defs]

    def tdom(s, name):
        t = s.t[name]
        if t.fmt == "vec":
            return "i"
        return "ij" if has_i(t.index) else "j"

    def dom(s, e):
        k = e[0]
        if k == "const":
            return ""
        if k == "load":
            return s.tdom(e[1])
        if k == "ref":
            return s.dom(s.defs[e[1]])
        if k in ("sum_i", "max_i"):
            return "j"
        if k == "cumsum_i":
            return "ij"
        ds = "".join(s.dom(x) for x in s.g.kids(e))
        return "ij" if "j" in ds and "i" in ds else "j" if "j" in ds else "i" if "i" in ds else ""

    def typ(s, e):
        """R12, with: a sum over i accumulates in float32 (SUM_ACC); a maximum keeps its operand's width; exp / log are float32 (device layer)"""
        k = e[0]
        if k == "const":
            return None
        if k == "load":
            return s.t[e[1]].dtype
        if k == "ref":
            return s.typ(s.defs[e[1]])
        if k in ("sum_i", "cumsum_i"):
            return D.SUM_ACC
        if k == "max_i":
            return s.typ(e[1])
        if k in ("exp", "log", "inv", "wide"):
            return "float32"
        if k in ("exp2", "half"):
            return "float16"
        ts = [s.typ(x) for x in s.g.kids(e)]
        return "float32" if "float32" in ts else "float16"

    def iops(s):
        out = []
        for v in s.order:
            stack = [s.defs[v]]
            while stack:
                e = stack.pop()
                if e[0] in IOPS:
                    out.append(e)
                stack += [x for x in s.g.kids(e) if x[0] != "ref"]
        return out

    def refusals(s):
        p, why = s.p, []
        if any(e[0] in F.MONOIDS for e in s.defs.values()):
            why.append("a reduction over j in the same block")
        for n, t in s.t.items():
            if s.tdom(n) == "ij" and t.fmt != "row":
                why.append(f"{n}: (i, j) tensor in format {t.fmt} (the column-major loop visits one row at a time)")
        for o in s.outs:
            d = s.dom(s.defs[o])
            if s.t[o].fmt != "row" or (d == "ij") != has_i(s.t[o].index) or d == "i":
                why.append(f"output {o}: domain {d} into format {s.t[o].fmt} index {s.t[o].index}")
        for v in s.order:                                              # a reduction value read by an (i, j) value
            if s.dom(s.defs[v]) == "ij":
                for r in s.g.leaves(s.defs[v], "ref"):
                    if s.defs[r][0] in ("sum_i", "max_i") or s.dom(s.defs[r]) == "j" and s.reads_red(r):
                        why.append(f"{v} reads the reduction over i {r} (ready only after the last row)")
        valid, full, mult = p["axes"]["j"]
        if valid != full:
            why.append("valid columns != full columns (no column tail in the column-major loop)")
        if s.width() is None:
            why.append(f"column multiple {mult}: no column unit (64; or 32 with float32 tensors only)")
        rd = {}
        for v in s.order:
            for x in s.g.leaves(s.defs[v], "load"):
                rd.setdefault(s.t[x].param, set()).add(tuple(s.t[x].index))
        for o in s.outs:
            par, ix = s.t[o].param, tuple(s.t[o].index)
            if par in rd and rd[par] != {ix}:
                why.append(f"in place {par}: read at {sorted(rd[par])}, written at {ix}")
        return why

    def reads_red(s, v):
        e = s.defs[v]
        if e[0] in ("sum_i", "max_i"):
            return True
        return any(s.reads_red(r) for r in s.g.leaves(e, "ref"))

    def width(s):
        mult = s.p["axes"]["j"][2]
        if mult % 64 == 0:
            return 64
        cols = [n for n in s.t if s.tdom(n) in ("ij", "j")]
        if mult % 32 == 0 and all(s.t[n].dtype == "float32" for n in cols):
            return 32
        return None

    def regs(s, B, U, W):
        """live registers of one step: accumulators (U groups x B partials, float32 pairs), j operands held per group, the deepest tree (weak bound,
        not binding: IEEE states survive memory)"""
        w = lambda dt: max(1, W * D.BYTES[dt or "float16"] // D.VBYTES)
        acc = sum(w(s.typ(e)) for e in s.iops()) * U * B
        held = sum(w(s.t[n].dtype) for n in s.t if s.tdom(n) == "j" and n not in s.defs) * U
        return acc + held + 3 * U


def derive_variants(p):
    """descriptors of the column-major block (same keys as derive.derive_variants where they apply)"""
    c = Col(p)
    why = c.refusals()
    if why:
        return [], [c.g], [dict(refused=why)]
    W = c.width()
    scan = any(e[0] in SCANS for e in c.iops())
    valid, full, mult = p["axes"]["j"]
    static = str(full).isdigit()
    groups = int(full) // W if static else None
    even = p["axes"]["i"][2]
    out = []
    for B in (1,) if scan else ROW_STEPS:
        for U in F.GRID_U:
            if static and U > max(groups, 1):
                continue
            for split in F.SPLITS:
                r = c.regs(B, U, W)
                out.append(dict(kind="colwise", carry="none", carrier=None, order="C", B=B, U=U, W=W, exp="", split=split, lanes=0, pair32=None, layouts=[],
                                paths=[], rows_tail="divides" if even % B == 0 else "steps", zero_rows=[], copies=1, regs=[r], reg_detail=[dict(binding=False)],
                                fits=True, regs_strict=[r], fits_strict=r <= D.NREGS, scan=scan,
                                cols=dict(remainder_groups="none" if static and groups % U == 0 or (mult // W) % U == 0 else "compile_time" if static else "runtime",
                                          version_full=False, end=None)))
    return out, [c.g], [dict()]


def info(p):
    c = Col(p)
    return dict(kind="colwise", refused=c.refusals(), iops=[str(e) for e in c.iops()], width=c.width(),
                domains={v: c.dom(c.defs[v]) for v in c.order}, types={v: c.typ(c.defs[v]) for v in c.order},
                exp=[""], sizes={}, carries=["none"], passes=1, crossing=[], le_facts=[], padding=None, at={}, sccs=[], step=1, group=None, lanes=[0],
                end=None, why={}, rules={}, optional=[], absent_copy=None)


# ---- screen (S1 key, stack, model features) of a column-major descriptor
def canon(p, d):
    return tuple(map(str, ("colwise", d["B"], d["U"], d["split"], d["W"])))


def features(p, d, shape, threads=6):
    """the FEATS of screen.py for the busiest thread: ops = rows x column groups x (operations per step); latency = the scan / reduction chain;
    iter = column turns x rows; bundle = rows / B; spill over NREGS"""
    import numpy as np
    c = Col(p)
    rows, valid, full = shape
    W, B, U = d["W"], d["B"], d["U"]
    groups = -(-full // W)
    mine = -(-(-(-groups // U)) // threads) * U if d["split"] == "turn" else -(-groups // threads)
    mine = max(1, min(mine, groups))
    ops = sum(1 for v in c.order for _ in [0]) + len(c.iops()) + sum(1 for n in c.t if n not in c.defs and c.tdom(n) == "ij") + len(c.outs)
    w = 2 if W == 64 and any(c.typ(c.defs[v]) == "float32" for v in c.order) else 1
    lat = rows * (1 if d.get("scan") else 1.0 / B)
    spill = max(0, c.regs(B, U, W) - D.NREGS)
    vec_in = sum(1 for n, t in c.t.items() if t.fmt == "vec" and n not in c.defs)
    return np.array([rows * mine * ops * w, mine * lat * ops / U, -(-mine // U) * rows, -(-rows // B) * -(-mine // U), rows * mine * spill,
                     rows * vec_in * -(-mine // U), 0.0, 1.0])
