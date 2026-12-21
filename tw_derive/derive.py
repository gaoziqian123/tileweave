"""Variant space of the in-block lowering, derived from the dependence graph (graph.py), the layout algebra (layout.py) and the monoid /
identity laws (facts.py), with the device facts of device_hexagon.py.  The source of the variant space: derive_variants(problem).

Nothing here names a block, an operator, a shape or a seed.  Nothing here reads tw_gen: descriptors become renderer variants in tw_gen gen.from_desc.

usage: python derive.py <problem module dir> <out dir>        (writes derivation.json, variants.json)
"""
import itertools
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import device_hexagon as D  # noqa: E402
import facts as F           # noqa: E402
import layout as LY         # noqa: E402
from graph import Graph     # noqa: E402

W = lambda dt: D.regs(dt) if dt else 1


# ================================================================ what one loop over j evaluates
def pass_content(g, k, carry):
    """trees of loop k.  carry: 'again' -> a crossing value is evaluated again where it is read; 'kept' -> read from the private buffer;
    'outbuf' -> read back from the output buffer that loop k overwrites at the same (i, j)"""
    at, n = g.passes()
    cross = g.crossing()
    loads, consts, rowops, f32, prims = {}, set(), {}, False, set()
    evaluated = []

    def walk(e, width):
        nonlocal f32
        kind = e[0]
        if kind == "const":
            consts.add((e[1], width or "float16"))
            return
        if kind == "load":
            t = g.t[e[1]]
            if g.domain(e[1]) == "ij":
                loads[e[1]] = t.dtype
            else:
                rowops[e[1]] = g.typ(e[1])
            return
        if kind == "ref":
            v = e[1]
            if g.domain(v) == "i":
                rowops[v] = g.typ(v)
                return
            if at[v] == k or carry == "again":
                if v not in evaluated:
                    evaluated.append(v)
                    walk(g.defs[v], g.typ(v))
                return
            loads[f"<{carry}:{v}>"] = D.SCRATCH_DTYPE
            return
        wt = g.typ(e)
        f32 |= wt == "float32"
        if kind in ("exp2", "inv"):
            prims.add(kind)
        for x in g.kids(e):
            if g.typ(x) == "float16" and wt == "float32" and x[0] != "const":
                prims.add("cast")
            walk(x, wt)

    roots = [v for v in at if at[v] == k]
    for v in roots:
        if v not in evaluated:
            evaluated.append(v)
            walk(g.defs[v], g.typ(v))
    accs = {r: e[0] for r, e in g.defs.items() if e[0] in F.MONOIDS and at[e[1][1]] == k}
    stores = {o: g.t[o].dtype for o in g.outs if o in at and at[o] == k}
    if carry in ("kept", "outbuf"):
        stores.update({f"<{carry}:{v}>": D.SCRATCH_DTYPE for v in cross if at[v] == k})
    f32 |= any(dt == "float32" for dt in stores.values())
    for o, dt in stores.items():
        nm = o.split(":")[-1].rstrip(">")
        if nm in g.defs and g.typ(nm) != dt:
            prims.add("narrow" if dt == "float16" else "cast")
    results = {}
    for o, dt in stores.items():
        nm = o.split(":")[-1].rstrip(">")
        results[nm] = max(results.get(nm, 0), W(dt))
    for r, e in g.defs.items():
        if r in accs:
            a = e[1][1]
            results[a] = max(results.get(a, 0), W(g.typ(a)))
    return dict(evaluated=evaluated, loads=loads, consts=consts, rowops=rowops, accs=accs, stores=stores, results=results, f32=f32,
                prims=sorted(prims))


# ================================================================ register count (R7), with the registers held inside primitives
def need(g, e, exp, held=None):
    """registers to evaluate a tree, Sethi-Ullman order (costliest operand first); a primitive needs at least its own peak (device layer)"""
    k = e[0]
    if k == "const":
        return 0
    if k == "load":
        return 0 if g.domain(e[1]) == "i" else W(g.t[e[1]].dtype)
    if k == "ref":
        if g.domain(e[1]) == "i":
            return 0                                                    # a per-row value: in the persistent registers
        if held is not None and e[1] in held:
            return held[e[1]]
        return need(g, g.defs[e[1]], exp, held)
    ks = sorted((need(g, x, exp, held) for x in g.kids(e)), reverse=True)
    w = W(g.typ(e))
    h, best = 0, 0
    for x in ks:
        best = max(best, h + x)
        h += min(x, w) if x else 0
    own = {"exp2": D.PRIM_REGS[f"exp2:{exp or 'any'}"]["temps"], "inv": D.PRIM_REGS["inv"]["temps"]}.get(k, 0)
    if w == 2 and any(g.typ(x) == "float16" for x in g.kids(e) if x[0] != "const"):
        own = max(own, D.PRIM_REGS["cast"]["temps"])
    return max(best, w, own)


def const_key(v, width):
    import struct
    v = max(v, -65504.0) if width == "float16" else max(v, -3.4e38)
    if width == "float16":
        return "h%04x" % struct.unpack("<H", struct.pack("<e", v))[0]
    return "w%08x" % struct.unpack("<I", struct.pack("<f", v))[0]


def registers(g, c, B, U, lanes, exp, lay, consts_occupy=True):
    """peak of live vector registers of one loop.  persist: per-row operands in the layout of the loop (a layout with r row bits among its
    lanes holds 2^r rows per register) and reduction states; consts: constants of the equations and of the primitives (shared by bit
    pattern); units: B * U unit chains, each at its own peak (device layer: interleaved)."""
    L = lay
    rows_in = 2 ** sum(1 for a, _ in L[0] if a == "i") if L else 1
    persist = 0
    for v, t in c["rowops"].items():
        per = max(1, math.ceil(B / rows_in)) * W(t)
        persist += per
    if lanes:
        persist += sum(W(g.t[x].dtype) for x in c["rowops"] if x in g.t and g.t[x].fmt == "vec")
    persist += sum(B * D.PRIM_REGS[kind]["state"] for kind in c["accs"].values())
    keys = {const_key(v, w) for v, w in c["consts"]}
    for pr in c["prims"]:
        keys |= set(D.PRIM_REGS[f"exp2:{exp or 'any'}" if pr == "exp2" else pr]["consts"])
    if any(kind == "sum_j" for kind in c["accs"].values()):
        keys |= set(D.PRIM_REGS["sum_j"]["consts"])
    consts = len(keys) if consts_occupy else 0
    # one unit: its loads, its evaluated trees, its results until the reduction / store, the reduction's transient registers
    Lu = sum(W(dt) for dt in c["loads"].values())
    held = {x.split(":")[-1].rstrip(">"): W(dt) for x, dt in c["loads"].items() if x.startswith("<")}
    arith = max([need(g, g.defs[v], exp, held) for v in c["evaluated"]] + [Lu, 0])
    Ru = sum(c["results"].values())
    red = Ru + (D.PRIM_REGS["sum_j"]["temps"] if "sum_j" in c["accs"].values() else 0)
    unit = max(arith, red, Ru)
    n = B * U
    units = n * unit if D.INTERLEAVE_UNITS else (n - 1) * max(Lu, Ru) + unit
    binding = any(D.PRIM_REGS[kind].get("format_lost_in_memory") for kind in c["accs"].values())
    return persist + consts + units, dict(persist=persist, consts=consts, unit=unit, units=n, binding=binding)


# ================================================================ per loop: layouts (R6, R19), for a given number of column bits
def pass_layouts(g, c, jbits=6):
    """options of a loop: (order letter, conversion paths of its float16 tile operands/sinks to/from float32, layout name).
    jbits: column bits of the unit (6 = 64 columns; 5 = the 32-column end of R17); a layout is used only if every lane bit is an index bit
    that exists (no idle lanes)."""
    def nat(x):
        return LY.native(D.SCRATCH_FMT, D.SCRATCH_DTYPE) if x.startswith("<") else LY.native(g.t[x].fmt, g.t[x].dtype)
    full = lambda L: all(a == "i" or b < jbits for a, b in L[0])
    io = [x for x in (*c["loads"], *c["stores"]) if x.startswith("<") or g.domain(x) == "ij"]
    natives = {x: nat(x) for x in io}
    fmts16 = {L for L in natives.values() if L and LY.width(L) == "float16"} if all(natives.values()) else set()
    if c["accs"] or c["rowops"]:                                     # broadcast operands and lane reductions: lanes = j bits only (row form)
        fmts16.add(LY.native("row", "float16"))
    tensors = [x for x in io if not x.startswith("<")]
    out = []
    if not c["f32"]:
        for L in sorted(fmts16, key=LY.name):
            if not full(L):
                continue
            if all(LY.paths(natives[x], L, 1) if x in c["loads"] else LY.paths(L, natives[x], 1) for x in io):
                out.append(("P" if LY.name(L) == "tile16" else "R", (), LY.name(L), L))
        return out
    cand = {LY.native(g.t[x].fmt, "float32") for x in tensors if g.t[x].dtype == "float32"}
    cand |= {M for L in fmts16 for p in ("widen", "cast") for M in LY.step(L, p)}
    cand.discard(None)
    for L in sorted(cand, key=LY.name):
        if not full(L):
            continue
        per = []
        for x in tensors:
            src = LY.native(g.t[x].fmt, g.t[x].dtype)
            ps = LY.paths(src, L) if x in c["loads"] else LY.paths(L, src)
            if not ps:
                break
            if g.t[x].fmt == "tile":
                per.append([(x, p) for p in ps])
        else:
            for combo in itertools.product(*per) if per else [()]:
                out.append(("R", combo, LY.name(L), L))
    return out


def pair32_of(paths):
    kinds = {tuple(pp) for _, pp in paths}
    if not paths:
        return None
    if kinds <= {("widen",), ("narrow",)}:
        return 1
    if all(pp[-1] == "cast" or pp[0] == "uncast" for _, pp in paths):
        return 0
    return "mixed"


# ================================================================ facts of one copy of the block
def facts_of(g, p):
    at, n = g.passes()
    cross = g.crossing()
    why = {}
    # ---- R2 carry
    if not cross:
        carries = ["none"]
    else:
        carries = []
        if all(g.recompute_ok(v, k) for v in cross for k in g.readers(v) if k > at[v]):
            carries.append("again")
        if p["temp"] and all(g.typ(v) == D.SCRATCH_DTYPE for v in cross):       # exact only if the value has the buffer's width
            carries.append("kept")
        for v in cross:
            outs = [o for o in g.outs if o in at and at[o] in g.readers(v) and at[o] > at[v] and g.t[o].dtype == g.typ(v)
                    and g.t[o].pad_i is not None]
            if outs:
                carries.append("outbuf")
                why["outbuf"] = f"{v} -> {g.t[outs[0]].param} ({g.t[outs[0]].fmt} {g.t[outs[0]].dtype}), overwritten at the same (i, j) in loop {at[outs[0]]}"
    # ---- R8
    exps = g.exps()
    exp = ["neg", "any"] if exps and all(g.nonpositive(e[1]) for e in exps) else ["any"] if exps else [""]
    # ---- R3/R4/R11 rows
    jt = [x for x in g.t if g.domain(x) == "ij"]
    step = max(LY.rows_per_register(g.t[x].fmt, "float16") for x in jt)            # rows that one register of a tile holds (row bits in lanes)
    perrow = [o for o in g.outs if g.domain(o) == "i"]
    group = None
    if perrow:                                                                    # R4: rows of one register of the per-row values written
        group = max([LY.rows_per_register(g.t[o].fmt, g.typ(o)) for o in perrow if g.t[o].fmt == "vec"] +
                    [LY.rows_per_register("vec", g.typ(v)) for v in g.defs if g.domain(v) == "i"])
    even = p["axes"]["i"][2]
    alloc = {"tile": D.TILE_ROWS, "diag": D.TILE_ROWS, "vec": D.VEC_ALLOC_ROWS}
    whole_ok = all(g.t[o].pad_i in ("any", 0) and g.t[o].fmt in alloc for o in g.outs)
    zero_rows = [g.t[o].param for o in g.outs if g.t[o].pad_i == 0]
    tile_any = any(g.t[o].pad_i == "any" and g.t[o].fmt in ("tile", "diag") for o in g.outs)      # rows behind the valid ones are read (R11)
    rows_reg = LY.rows_per_register("vec", "float16")                            # rows of one per-row register (2^(lane bits))
    sizes = {}
    for B in (2 ** e for e in range(int(math.log2(rows_reg)) + 1)):              # divisors of the per-row register: a bundle never straddles one
        if B % step or group and group % B:
            continue
        if even % B == 0:
            sizes[B] = ["divides"]                                                # no row is behind the last bundle
            continue
        sizes[B] = []
        if whole_ok and all(alloc[g.t[o].fmt] % B == 0 for o in g.outs):        # rows behind exist (allocated) and may be written
            sizes[B].append("whole_zero" if zero_rows else "whole")
        rems = sorted({r % B for r in range(even, even * B + 1, even)} - {0})       # rows of the last bundle that a row count of the multiple leaves
        if rems == [1] and not tile_any:                                          # one row: the last bundle computes its first row (guard in the loop),
            sizes[B].append("guarded")                                            # no peeled copy; not with a 32-row tile output of pad 'any' (R11)
        # tail 'remainder' (peeled last bundle(s), names *_r): ILLEGAL until a host reproducer exists -- wrong on the phone, dev-block-derive3-20261220 pick-fa-v3.json: 74 invalid measurements, all _r, NMSE up to 1e62
        if not sizes[B]:
            del sizes[B]
    # ---- R7 / R15 / R16 / R17 columns
    valid, full, mult = p["axes"]["j"]
    compile_time = full is not None and full not in p.get("runtime", ())
    static = str(full).isdigit()
    groups = int(full) // 64 if static else None
    end = None
    if mult % 64:
        idem = all(F.MONOIDS[e[0]]["idem"] for e in g.defs.values() if e[0] in F.MONOIDS)
        rd = {x for v in g.defs for x in g.leaves(g.defs[v], "load")}
        clash = ({g.t[x].param for x in rd if x in g.t} & g.written) - {g.t[s].param for s in g.state if s in g.t}
        end = dict(overlap=idem and not clash, narrow32=[])
        for cr in carries:
            for k in range(n):
                lay32 = pass_layouts(g, pass_content(g, k, cr), jbits=5)
                end["narrow32"].append(dict(carry=cr, loop=k, layouts=[x[2] for x in lay32]))
        end["narrow32_ok"] = all(x["layouts"] for x in end["narrow32"]) and not any(g.defs[r][0] in F.MONOIDS for r in g.defs)
    # ---- R20 lanes
    vecs = [x for x in g.t if g.t[x].fmt == "vec" and x not in g.defs and any(u == x and k == "bcast" for u, _, k in g.edges)]
    lanes_opts = [0, 1] if not perrow and vecs else [0]
    return dict(at=at, n=n, cross=cross, carries=carries, why=why, exp=exp, step=step, group=group, even=even, sizes=sizes,
                zero_rows=zero_rows, valid=valid, full=full, mult=mult, compile_time=compile_time, static=static, groups=groups, end=end,
                lanes=lanes_opts, vecs=vecs)


# ================================================================ the whole space
def derive_variants(p, consts_occupy=None):
    """descriptors of every derived variant (legal in every copy of the block, R18), with registers and what a renderer has to do.
    consts_occupy: None -> device default"""
    co = D.CONSTS_OCCUPY if consts_occupy is None else consts_occupy
    copies = [Graph(p)]
    if copies[0].optional:
        copies.append(Graph(p, absent=True))
    infos = [facts_of(g, p) for g in copies]
    f0 = infos[0]
    out = []
    for cr in f0["carries"]:
        if any(cr not in f["carries"] for f in infos[1:]):
            continue
        # per copy: layouts of every loop
        per_copy = []
        for g, f in zip(copies, infos):
            cs = [pass_content(g, k, cr) for k in range(f["n"])]
            per_copy.append((g, f, cs, [pass_layouts(g, c) for c in cs]))
        g, f, cs, lay = per_copy[0]
        for (B, tail), U, l, x, w in itertools.product([(b, t) for b, ts in f["sizes"].items() for t in ts], F.GRID_U, f["lanes"], f["exp"], F.SPLITS):
            if any(tail not in ff["sizes"].get(B, ()) for ff in infos[1:]):
                continue
            if cr == "kept" and B * len(f["cross"]) > p["temp"][1]:
                continue
            if l and LY.rows_per_register("vec", "float16") % B:
                continue
            if f["static"] and U > max(f["groups"], 1):
                continue
            for combo in itertools.product(*lay):
                order = "".join(o[0] for o in combo)
                paths = [q for o in combo for q in o[1]]
                regs, detail, strict = [], [], []
                fits = True
                for gg, ff, ccs, ll in per_copy:
                    # the other copy: same order letters; its own paths (the same tensors minus the absent ones)
                    if gg is not g:
                        cc = [next((o for o in opts if o[0] == order[k] and o[2] == combo[k][2]), None) for k, opts in enumerate(ll)]
                        if None in cc:
                            fits = None
                            break
                    else:
                        cc = combo
                    for k, c in enumerate(ccs):
                        r, d = registers(gg, c, B, U, l, x, cc[k][3], co)
                        r2, _ = registers(gg, c, B, U, l, x, cc[k][3], True)
                        regs.append(r)
                        strict.append(r2)
                        detail.append(d)
                if fits is None:
                    continue
                # R7: the bound binds only in a loop that carries a state whose format memory does not keep (device: qf32 lane-sum state);
                # elsewhere more live values than registers means spills, a cost and not an error -- the variant stays
                fits = all(r <= D.NREGS for r, d in zip(regs, detail) if d["binding"])
                desc = dict(carry=cr, carrier=f["why"].get("outbuf") if cr == "outbuf" else None, order=order, B=B, U=U, exp=x, split=w,
                            lanes=l, pair32=pair32_of(paths), layouts=[o[2] for o in combo],
                            paths=[f"{t}:{'+'.join(pp)}" for t, pp in paths],
                            rows_tail=tail, zero_rows=f["zero_rows"] if tail in ("whole_zero", "remainder", "guarded") else [],
                            cols=cols_of(f, U), copies=len(copies), regs=regs, reg_detail=detail, fits=fits,
                            regs_strict=strict, fits_strict=all(r <= D.NREGS for r, d in zip(strict, detail) if d["binding"]))
                out.append(desc)
    assert not any(d["rows_tail"] == "remainder" for d in out)                   # see facts_of: the peeled remainder tail is not derived
    return out, copies, infos


def cols_of(f, U):
    """R7 / R15 / R16 / R17: how the columns are covered for batch U"""
    valid, full, mult = f["valid"], f["full"], f["mult"]
    if valid != full:
        rem = "runtime"                                                          # valid length known at run time: a remainder loop and a tail
    elif U == 1 or mult % (64 * U) == 0 or f["static"] and f["groups"] % U == 0:
        rem = "none"
    else:
        rem = "compile_time"                                                     # the full length is known when HexTile compiles
    return dict(remainder_groups=rem, version_full=valid != full, end=None if not f["end"] else
                dict(overlap=f["end"]["overlap"], narrow32=f["end"]["narrow32_ok"]))


def rule_facts(g, p):
    """R10 R11 R13 R14 R15 R16: facts of the graph, the index functions and the monoid laws"""
    at, n = g.passes()
    out = {}
    out["R10"] = {r: f"{e[0]} identity {F.MONOIDS[e[0]]['identity']}: acc (+) e = acc, group skipped" for r, e in g.defs.items() if e[0] in F.MONOIDS}
    out["R11"] = {o: dict(pad_i=g.t[o].pad_i, fmt=g.t[o].fmt) for o in g.outs}
    sh = {}
    for x, t in g.t.items():
        for ix in t.index:
            m = re.fullmatch(r"i // (\w+)", ix)
            if m:
                c = p["facts"].get(m[1], 1)
                sh[x] = dict(index=ix, sure=[w for w in (1, 2, 4, 8, 16, 32, 64) if c % w == 0], runtime_check="w | " + m[1] + " for larger w")
    out["R13"] = sh
    rowvals = [v for v in g.defs if g.domain(v) == "i" and g.defs[v][0] not in F.MONOIDS]
    out["R14"] = dict(in_bundle=[v for v in rowvals if any(u == v and k == "bcast" for u, _, k in g.edges)],
                      per_group=[v for v in rowvals if not any(u == v and k == "bcast" for u, _, k in g.edges)])
    valid, full, _ = p["axes"]["j"]
    out["R15"] = f"version on {valid} == {full}: the tail loop and the guard fold away (constant propagation of the predicate)" if valid != full else "nothing to version"
    return out


def info_of(p):
    g = Graph(p)
    f = facts_of(g, p)
    return dict(passes=f["n"], at=f["at"], crossing=f["cross"], sccs=g.sccs(), types={v: g.typ(v) for v in g.defs}, step=f["step"],
                group=f["group"], exp=f["exp"], carries=f["carries"], sizes=f["sizes"], lanes=f["lanes"], end=f["end"], padding=g.padding(),
                why=f["why"], rules=rule_facts(g, p), optional=g.optional,
                absent_copy=({k: str(v) for k, v in Graph(p, absent=True).defs.items()} if g.optional else None),
                le_facts=sorted(f"{a} <= {b}" for a, b in [(str(a), str(b)) for a, b in g.le_facts()]))


if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
    from problems import P
    outd = Path(sys.argv[2])
    outd.mkdir(parents=True, exist_ok=True)
    info, var = {}, {}
    for name, p in P.items():
        vs, _, _ = derive_variants(p)
        info[name] = info_of(p)
        var[name] = vs
        print(f"{name:15s} derived {len(vs):5d} fitting {sum(v['fits'] for v in vs):5d}")
    (outd / "derivation.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    (outd / "variants.json").write_text(json.dumps(var, indent=0, default=str) + "\n")
