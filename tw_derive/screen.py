"""Screening of the derived variant space BEFORE any render / compile (2026-12-20 derive3, user request: the number of variants must not explode).

S1 dedup      canonical key of a descriptor: the choices the derivation proves irrelevant for this problem are dropped from the key (pair32 / paths when no
              float32 loop has a float16 tile operand; exp when the block has no exp2; lanes when no vec operand; rows_tail when B divides the row multiple;
              cols remainder when U divides the groups).  One descriptor per key.
S2 score      analytic time model per descriptor and shape, from the derived graph only (no compile): per loop and row the vector loads, stores, format
              movements (zip / unzip / widen / narrow / cast per tensor and order), arithmetic nodes (exp2 / inverse weighted by their device sequence: 1 +
              number of splat constants), reduction updates, the critical path; rows computed (whole: up to TILE_ROWS; guarded / divides: the valid rows,
              guarded + the zeroed rows behind as stores; remainder: not derived); bundles * loops (per-bundle work: broadcasts, reduction finish); column groups / U (loop
              overhead); registers over NREGS (spill).  t = w . features, w >= 0 fitted (relative NNLS) on a SMALL FIXED SAMPLE of measured programs.
S3 dominance  memory m = scratch bytes per thread (kept: B * crossing rows * columns * 2).  A descriptor is dropped if another has m' <= m and
              (1 + margin) * t' <= t (epsilon-Pareto; theorem 1 / proposition 3a of docs/block-two-level-theory-zh.md: the front loses no optimum for a monotone
              outer cost, the margin absorbs model error).  Survivors ordered by t, at most `cap`.
Blocks fused by R24 run one after the other: t and m add (proposition 4), so the fused front is the front of the sums of the two block fronts.
"""
import math
import itertools

import numpy as np

import colwise as CW
import transpose as TR
import nest as NE
import rowvec as RV
import derive
import device_hexagon as D
import layout as LY
from graph import Graph

W = lambda dt: D.regs(dt) if dt else 1
NEW = {"nest": NE, "rowvec": RV}                                       # 2026-12-22 derive-highlevel: kinds with their own features / key
FEATS = ("ops", "latency", "iter", "bundle", "spill", "scalar_row", "lane_row", "fixed")


def prim_cost(kind, exp):
    k = f"exp2:{exp or 'any'}" if kind == "exp2" else kind
    return 1 + len(D.PRIM_REGS[k]["consts"]) if k in D.PRIM_REGS else 1


def tree_ops(g, e, exp, seen):
    """(ops, depth) of a tree in vector instructions per row and 64 columns"""
    k = e[0]
    if k in ("const", "load"):
        return 0, 0
    if k == "ref":
        if g.domain(e[1]) == "i" or e[1] in seen:
            return 0, 0
        seen.add(e[1])
        return tree_ops(g, g.defs[e[1]], exp, seen)
    kids = [tree_ops(g, x, exp, seen) for x in g.kids(e)]
    if k == "mulw":                                                # R47: one instruction, it also adds
        return 1 + sum(o for o, _ in kids), 1 + max([d for _, d in kids] + [0])
    own = W(g.typ(e)) * (prim_cost(k, exp) if k in ("exp2", "inv", "exp", "log") else 1)
    if W(g.typ(e)) == 2 and any(g.typ(x) == "float16" for x in g.kids(e) if x[0] != "const"):
        own += 1                                                   # the widening of a float16 operand
    return own + sum(o for o, _ in kids), own + max([d for _, d in kids] + [0])


def loop_features(g, c, d, k, exp):
    """per row and 64 columns: (ops, depth) of loop k for descriptor d"""
    order = d["order"][k]
    ops = sum(W(dt) for dt in c["loads"].values()) + sum(W(dt) for dt in c["stores"].values())
    io = [x for x in (*c["loads"], *c["stores"]) if not x.startswith("<")]
    for x in io:                                                   # format movement of each (i, j) tensor
        if g.domain(x) != "ij":
            continue
        fmt = g.t[x].fmt
        if c["f32"]:
            p = next((pp for t, pp in (q.split(":") for q in d["paths"]) if t == x), None)
            ops += len(p.split("+")) * 0.5 if p else (1 if fmt == "row" and g.t[x].dtype == "float16" else 0)
        elif (fmt == "tile") != (order == "P"):
            ops += 1                                               # zip / unzip of a pair (per row: one of two registers)
    for x in c["loads"]:                                           # carried values
        if x.startswith("<outbuf") and order == "R":
            ops += 1
    for x in c["stores"]:
        if x.startswith("<outbuf") and order == "R":
            ops += 1
    seen, depth = set(), 0
    for v in c["evaluated"]:
        o, dd = tree_ops(g, g.defs[v], exp, seen)
        ops += o
        depth = max(depth, dd)
    ops += sum(W(g.typ(r)) + (1 if kind == "sum_j" else 0) for r, kind in c["accs"].items() if c["acc_in"].get(r) != "mulw")
    ops += len(c["rowops"]) * (1 if order == "R" else 0.5)
    return ops, depth


def features(p, d, shape, threads=6):
    """feature vector of descriptor d at shape (rows, valid columns, full columns) for the BUSIEST of `threads` threads (items: groups of 64 rows when the block
    writes per-row values, else bundles; R4/R5); copies (R18): the first (present) copy"""
    if d.get("kind") in NEW:
        return NEW[d["kind"]].features(p, d, shape, threads)
    if d.get("kind") == "transpose":
        return TR.features(p, d, shape, threads)
    if d.get("kind") == "colwise":
        return CW.features(p, d, shape, threads)
    g = Graph(p)
    at, n = g.passes()
    rows, valid, full = shape[:3]
    env = shape[3] if len(shape) > 3 else {}                            # R34 (2026-12-21): values of names of the row extent, e.g. {"gqa": 4}
    B, U = d["B"], d["U"]
    tail = d["rows_tail"]
    rc = -(-rows // D.TILE_ROWS) * D.TILE_ROWS if tail in ("whole", "whole_zero") else rows
    zeros = (-(-rows // D.TILE_ROWS) * D.TILE_ROWS - rows) if tail in ("remainder", "guarded") else 0
    cg = -(-valid // 64)
    item = 64 if any(g.domain(o) == "i" for o in g.outs) else B
    rc = min(rc, -(-(-(-rc // item)) // threads) * item)                 # rows of the busiest thread
    if d.get("rowsplit"):                                              # R34: the threads take whole rows a of the axis A * n (n rows each)
        nn = env[d["rowsplit"][1]]
        rc = -(-(rows // nn) // threads) * nn
    zeros = -(-zeros // threads)
    bundles = -(-rc // B)
    ops = lat = spill = 0.0
    for k in range(n):
        c = derive.pass_content(g, k, d["carry"])
        o, dep = loop_features(g, c, d, k, d["exp"])
        if d.get("direct"):                                            # R29: the tile pair is read by the pair store itself (no register load of the tile)
            o -= sum(W(g.t[g.defs[x][1]].dtype) for x in d["direct_outputs"] if at[x] == k)
        ops += o
        lat += dep
    strict = d.get("regs_strict") or [0]
    spill = sum(max(0, r - D.NREGS) for r in strict[:n])
    out_tiles = sum(1 for o in g.outs if g.domain(o) == "ij" and g.t[o].fmt == "tile")
    vec_in = sum(1 for x in g.t if g.t[x].fmt == "vec" and x not in g.defs and any(u == x and kk == "bcast" for u, _, kk in g.edges))   # per-row operands read per row
    divs = len(derive.index_divisions(p)) if d.get("direct") and not d.get("rowsplit") else 0      # R34: run-time divisions per bundle (device INDEX_DIV_BUNDLES)
    return np.array([rc * cg * ops + zeros * (full // 64) * out_tiles,
                     rc * cg * lat / (B * U),
                     bundles * n * (-(-cg // U)),
                     bundles * n + bundles * divs * D.INDEX_DIV_BUNDLES,
                     rc * cg * spill,
                     rc * vec_in * (0 if d["lanes"] else 1),          # a scalar load + splat per row (memory latency on the scalar side)
                     rc * vec_in * (1 if d["lanes"] else 0),          # R20/R21: the lane of a register loaded once per 64 rows
                     1.0])


def scratch(p, d, full):
    if d.get("kind") in ("colwise", "transpose", *NEW) or d["carry"] != "kept":
        return 0
    g = Graph(p)
    return d["B"] * len(g.crossing()) * full * 2


def stack(p, d):
    """explicit local arrays of the rendered loop body, estimated from the descriptor (no render): per pair of rows and column group one 256-byte array per
    float16 tile operand / sink, two in row order (the tile and its rows), 512 bytes per float32 pair widened (R19), the arrays of every loop held together
    (sum, no reuse: device STACK_PLAN); the peeled remainder copies add the arrays of every smaller bundle.  Legal iff <= device STACK_EXPLICIT_MAX."""
    if d.get("kind") == "nest":
        import gen_nest
        return gen_nest.stack(p, d)
    if d.get("kind") in ("colwise", "transpose", "rowvec"):            # no local arrays: registers only
        return 0
    g = Graph(p)
    at, n = g.passes()
    per = 0
    for k in range(n):
        c = derive.pass_content(g, k, d["carry"])
        for x in (*c["loads"], *c["stores"]):
            nm = x.split(":")[-1].rstrip(">")
            t = g.t.get(nm) if not x.startswith("<") else None
            if d.get("direct") and t is not None and any(g.defs[o] == ("load", nm) for o in d["direct_outputs"]) and not any(
                    x2 == ("load", nm) for v in c["evaluated"] if v not in d["direct_outputs"] for x2 in walk_tree(g, g.defs[v])):
                continue                                               # R29: read only by pair stores -- no local array
            if x.startswith("<outbuf") or t is not None and t.fmt == "tile" and g.domain(nm) == "ij":
                per += 512 if c["f32"] and d["pair32"] not in (None, 0) else 256 * (2 if d["order"][k] == "R" else 1)
    pairs = max(1, d["B"] // 2) * d["U"]
    total = pairs * per
    if d["rows_tail"] == "remainder":
        total += sum(max(1, r // 2) for r in range(1, d["B"])) * d["U"] * per
    return total


def walk_tree(g, e):
    out = [e]
    for k in g.kids(e):
        out += walk_tree(g, k)
    return out


def canon(p, d):
    """S1: key without the choices that are irrelevant for this problem"""
    if d.get("kind") in NEW:
        return NEW[d["kind"]].canon(p, d)
    if d.get("kind") == "transpose":
        return TR.canon(p, d)
    if d.get("kind") == "colwise":
        return CW.canon(p, d)
    g = Graph(p)
    at, n = g.passes()
    f32_tile = any(derive.pass_content(g, k, d["carry"])["f32"] for k in range(n)) and any(g.t[x].fmt == "tile" and g.t[x].dtype == "float16" for x in g.t)
    even = p["axes"]["i"][2]
    key = [d["carry"], d["order"], d["B"], d["U"], d["split"]]
    key.append(tuple(d["paths"]) if f32_tile else None)
    key.append(d["exp"] if g.exps() else None)
    key.append(d["lanes"])
    key.append(d["rows_tail"] if even % d["B"] else "divides")
    key.append(d["cols"]["remainder_groups"])
    if d.get("direct"):                                                # R29 (2026-12-21): only on the appended descriptors, the old keys unchanged
        key.append("direct")
    if d.get("rowsplit"):                                              # R34
        key.append(("rowsplit",) + tuple(d["rowsplit"]))
    if d.get("crow"):                                                  # R36 (2026-12-22): only on the appended twins, the old keys unchanged
        key.append("crow")
    if d.get("wide"):                                                  # R50
        key.append("wide")
    return tuple(map(str, key))


def dedup(p, ds):
    out = {}
    for d in ds:
        out.setdefault(canon(p, d), d)
    return list(out.values())


def nnls(A, y):
    """min |A x - y|, x >= 0 (Lawson-Hanson)"""
    A, y = np.asarray(A, float), np.asarray(y, float)
    n, P, x = A.shape[1], np.zeros(A.shape[1], bool), np.zeros(A.shape[1])
    for _ in range(10 * n):
        w = A.T @ (y - A @ x)
        if P.all() or w[~P].max() < 1e-9:
            break
        P[np.argmax(np.where(P, -np.inf, w))] = True
        while True:
            s = np.zeros(n)
            s[P] = np.linalg.lstsq(A[:, P], y, rcond=None)[0]
            if s[P].min() > 0:
                x = s
                break
            q = P & (s <= 0)
            x = x + (x[q] / (x[q] - s[q])).min() * (s - x)
            P &= x > 1e-12
    return x


def fit(X, y):
    """weights w >= 0 with X w ~ y, relative errors"""
    X, y = np.asarray(X, float), np.asarray(y, float)
    w = nnls(X / y[:, None], np.ones(len(y)))
    return w, float(np.abs(X @ w / y - 1).max())


def fkey(p, d, shapes, threads=6):
    """tie key of front(): the feature vectors of d at all shapes (concatenated)"""
    return tuple(float(x) for s in shapes for x in features(p, d, s, threads=threads))


def predict(p, d, shapes, w):
    t = [float(features(p, d, s) @ w) for s in shapes]
    return math.exp(sum(math.log(max(x, 1e-9)) for x in t) / len(t))


def front(items, margin, cap, ties=True):
    """S3: items = [(name, t, m)] -> survivors (epsilon-Pareto with margin, then the cap by t).
    ties=True (derive3 criteria-v3): items may carry a 4th element = the feature vector (tuple); before the cap, keep ONE item per class of
    IDENTICAL feature vector AND identical m (the first in input = derivation order): such items coincide on both front axes under every
    weighting, so the class takes one cap slot instead of several.  Not classes: equal t alone (zero fitted weights make different programs
    collide; collapsing on t lost the measured best in 20 of 20 validation samples) and equal features with different m (the features do not
    separate the carry kinds; collapsing them replaced the measured-best FA class by its slower lower-memory twin).  Nothing else is pruned
    beyond the epsilon rule (plain Pareto without the margin lost the best in 20 of 20).  ties=False or 3-tuples = the criteria-v2 behaviour."""
    keep = [a for a in items if not any(b is not a and b[2] <= a[2] and (1 + margin) * b[1] <= a[1] for b in items)]
    if ties and keep and len(keep[0]) > 3:
        cls = {}
        for a in keep:                                          # input order: the first of a class represents it
            cls.setdefault((tuple(round(float(x), 9) for x in a[3]), a[2]), a)
        keep = list(cls.values())
    keep.sort(key=lambda a: a[1])
    return [a[:3] for a in keep[:cap]]
