"""Blocks of per-row values only (2026-12-22 derive-highlevel): every tensor holds one value per row (Vec, or the diagonal of tiles, Diag); no column axis.
Nothing here names a block, an operator or a shape.

R37 rows as lanes  one register holds 64 consecutive rows (the unit of a vec buffer, device VEC_ALLOC_ROWS), so an element-wise block is a loop over registers; the
                   registers are independent and go to the threads (R5).  A Diag output takes the register through the device's diagonal scatter (off-diagonal
                   places are the caller's zeros, as in R4).
R38 lane prefix    cumsum_i(x) inside one register by doubling: y = x + shift(x, 1), y + shift(y, 2), .. shift 2^k: after k steps lane l holds the sum of the last
                   2^k operands up to l.  Property: + is associative.  The last lane is carried to the next register, so the registers run in order on one thread.
R39 strided read   a Vec whose row index is not the last index (Vec[f32, i, h]) is a column of a buffer: a plain copy of it is the device's gather.
                   A Vec read at one fixed row (Vec[f32, 63]) is a broadcast, made once before the loop.
"""
import math
import re

import device_hexagon as D
import facts as F
from graph import Graph

ROWS = D.VEC_ALLOC_ROWS
ELEM = ("add", "sub", "mul", "max", "min", "where", "exp2", "exp", "log", "inv", "half", "wide")


def applies(p):
    return all(t.fmt in ("vec", "diag") for t in p["tensors"].values()) and not re.search(r"\b\w+_j\(|@|\btril\(|\binverse\(", p["eqs"])


def strided(t):
    return len(t.index) > 1 and re.search(r"\bi\b", t.index[-1]) is None


def single(t):
    """one fixed row of a per-row value (Vec[f32, 63]): the same number on every row"""
    return len(t.index) == 1 and t.index[0].isdigit()


def refusals(g):
    why = []
    for o in g.outs:
        t = g.t[o]
        if t.pad_i != "any":
            why.append(f"output {o}: rows behind the valid ones must be free (pad 'any'): whole registers are written")
        if strided(t) or t.index != ("i",):
            why.append(f"output {o}: index {t.index}")
    for v, e in g.defs.items():
        for k in kinds(g, e):
            if k not in ELEM and k not in ("const", "load", "ref", "cumsum_i"):
                why.append(f"{v}: {k}")
        for x in g.leaves(e, "load"):
            if strided(g.t[x]) and not (e == ("load", x) and v in g.outs and g.t[v].fmt == "vec" and g.t[v].dtype == g.t[x].dtype == "float32"):
                why.append(f"{v}: a strided operand is only copied to a float32 vec (the device gathers from memory to memory)")
            if g.t[x].index != ("i",) and not strided(g.t[x]) and not single(g.t[x]):
                why.append(f"{x}: index {g.t[x].index}")
    if g.state:
        why.append("states")
    return why


def kinds(g, e):
    return {e[0]}.union(*(kinds(g, k) for k in g.kids(e))) if g.kids(e) else {e[0]}


def scans(g):
    return any("cumsum_i" in kinds(g, e) for e in g.defs.values())


def derive_variants(p):
    g = Graph(p)
    why = refusals(g)
    if why:
        return [], [g], [dict(refused=why)]
    out = []
    for split in ("one",) if scans(g) else F.SPLITS:
        out.append(dict(kind="rowvec", carry="none", carrier=None, order="V", B=ROWS, U=1, exp="", split=split, lanes=0, pair32=None, layouts=[], paths=[],
                        rows_tail="whole", zero_rows=[], copies=1, regs=[0], reg_detail=[dict(binding=False)], fits=True, regs_strict=[0], fits_strict=True,
                        cols=dict(remainder_groups="none", version_full=False, end=None)))
    return out, [g], [dict()]


def info(p):
    g = Graph(p)
    return dict(kind="rowvec", refused=refusals(g), scan=scans(g), exp=[""], sizes={}, carries=["none"], passes=1, crossing=[], le_facts=[], padding=None, at={}, sccs=[],
                step=ROWS, group=ROWS, lanes=[0], end=None, why={}, rules={}, optional=[], absent_copy=None, types={v: g.typ(v) if "cumsum_i" not in kinds(g, g.defs[v]) else
                "float32" for v in g.defs})


def canon(p, d):
    return ("rowvec", d["split"])


def features(p, d, shape, threads=6):
    import numpy as np
    regs = math.ceil(shape[0] / ROWS)
    mine = regs if d["split"] == "one" else -(-regs // threads)
    g = Graph(p)
    ops = sum(len(kinds(g, e)) for e in g.defs.values())
    return np.array([mine * ops, mine, mine, mine, 0.0, 0.0, 0.0, 1.0])
