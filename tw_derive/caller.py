"""R21, R23, R24 as derivations (2026-12-20 derive3).  General part; device numbers only through device_hexagon.

R21 hoist      loop-invariant code motion over the quotient of the bundle index: with lanes (R20) the per-row operands of a vec tensor are read from the
               register of the 64 rows around the bundle; the loop over bundles p is split into g = p B // 64 and the bundles inside; a value is invariant
               over the inner loop iff every leaf is a tensor the block does not write (graph: no path from a written tensor) and its index depends on p only
               through p B // 64 (B | rows of a per-row register; a clamped row min(p B + r, rows - 1) stays in the register of p B because
               p B < align_up(rows, TILE_ROWS) and VEC_ALLOC_ROWS is a multiple of TILE_ROWS).
R24 fusion     blocks run one after the other by one caller on the same thread and the same rows: one loop over the bundles.  Legal iff every block is a
               map over rows (no reduce edge, no per-row output, no optional tensor), the row domains are equal (row count expression and row multiple),
               the columns are fixed (valid == full), there is NO dependence edge between the blocks (no tensor written by one is read or written by
               another) AND the caller passes non-overlapping buffers for distinct parameters (premise of the caller, stated explicitly), and every block
               ends its rows the same way (equal B, split, row tail).  Registers: the bodies run one after the other; each loop keeps its own peak; vec
               registers hoisted by R21 are live over all bodies (union).
R23 caller     a block inlined into a caller adds its arrays to the caller's storage plan (device: explicit arrays <= STACK_EXPLICIT_MAX, temporaries in
               the budget, greedy without reuse, the rest to DDR; a DDR array forbids outlining).  A choice of variants is legal iff the caller's plan with
               it has no more DDR arrays and no fewer outlined functions than with the caller's existing blocks.  The plan is the storage planner's own
               (compile of the caller up to C); stack_bytes(source) is the cheap pre-estimate of the explicit part.
"""
import itertools
import math
import re

import device_hexagon as D
import layout as LY
from graph import Graph


def hoist(g, desc):
    """R21: what moves out of the inner loop for a descriptor with lanes = 1 (None if lanes = 0)"""
    if not desc["lanes"]:
        return None
    rows_reg = LY.rows_per_register("vec", "float16")
    assert rows_reg % desc["B"] == 0 and D.VEC_ALLOC_ROWS % D.TILE_ROWS == 0
    vecs = sorted(x for x in g.t if g.t[x].fmt == "vec" and x not in g.defs and g.t[x].index == ("i",) and g.t[x].param not in g.written
                  and any(u == x and k == "bcast" for u, _, k in g.edges))
    return dict(strip_rows=rows_reg, bundles_per_strip=rows_reg // desc["B"], hoisted=[g.t[x].param for x in vecs],
                why="leaves not written by the block; index depends on p only through p*B//%d" % rows_reg)


def fusable(problems):
    """R24 legality of the blocks, from the graphs: (ok, reasons, dependence edges between blocks)"""
    gs = [Graph(p) for p in problems]
    why = []
    for k, (g, p) in enumerate(zip(gs, problems)):
        if any(kind == "reduce" for _, _, kind in g.edges):
            why.append(f"block {k}: reduce edge (a per-row value: the bundle belongs to a group)")
        if any(g.domain(o) == "i" for o in g.outs):
            why.append(f"block {k}: per-row output (group)")
        if g.optional:
            why.append(f"block {k}: optional tensor")
        if p["axes"]["j"][0] != p["axes"]["j"][1]:
            why.append(f"block {k}: columns not fixed")
        if (p["axes"]["i"][0], p["axes"]["i"][2]) != (problems[0]["axes"]["i"][0], problems[0]["axes"]["i"][2]):
            why.append(f"block {k}: other row domain")
    edges = []
    for a, b in itertools.permutations(range(len(gs)), 2):
        reads_b = {gs[b].t[x].param for x in gs[b].t}
        for o in gs[a].outs:
            if gs[a].t[o].param in reads_b:
                edges.append((a, gs[a].t[o].param, b))
    if edges:
        why.append(f"dependence edges between blocks: {edges}")
    return not why, why, edges


def fused_variants(problems, spaces, disjoint=True):
    """R24 variants: one fitting descriptor per block with equal B, split and row tail (whole_zero not fused).  spaces: derived descriptors per block.
    disjoint: the caller's premise (distinct parameters = non-overlapping buffers)"""
    ok, why, _ = fusable(problems)
    if not ok or not disjoint:
        return [], why + ([] if disjoint else ["no premise of disjoint buffers"])
    out = []
    for combo in itertools.product(*[[d for d in s if d["fits"]] for s in spaces]):
        keys = {(d["B"], d["split"], d["rows_tail"]) for d in combo}
        if len(keys) != 1 or combo[0]["rows_tail"] == "whole_zero":
            continue
        out.append(dict(blocks=list(combo), B=combo[0]["B"], split=combo[0]["split"], rows_tail=combo[0]["rows_tail"],
                        fits=all(d["fits"] for d in combo), regs=[d["regs"] for d in combo]))
    return out, []


def stack_bytes(source):
    """R23 pre-estimate: explicit local arrays of a block's source (bytes, rounded to whole registers as the storage plan does)"""
    n = 0
    for shape, dt in re.findall(r"H\.local_vector_array\(shape=\(([\d, ]+)\), dtype=\"(\w+)\"\)", source):
        c = math.prod(int(x) for x in shape.split(",") if x.strip())
        b = c * {"float16": 2, "float32": 4}[dt]
        n += -(-b // D.STACK_ROUND) * D.STACK_ROUND
    return n


def caller_legal(base, cand):
    """R23: counts of the caller compiled with the existing blocks (base) and with the candidate (cand): dicts with ddr_arrays, outlined"""
    return cand["ddr_arrays"] <= base["ddr_arrays"] and cand["outlined"] >= base["outlined"]
