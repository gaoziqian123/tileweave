"""Transposes as layout maps (2026-12-21 derive-allops2).  A block  y = x  where x is a transposed view of its buffer (T(..., view="T")): element
(i, j) of the block is element (j, i) of the buffer.  Nothing here names a block, an operator, a shape or a seed.

Derivation:
  1. the equations are one copy y = x (no arithmetic: the block is a pure map of addresses);
  2. layout.block_address gives, for one TRANSPOSE_UNIT x TRANSPOSE_UNIT block, the address bits of the source view and of the destination format;
     layout.address_map is the F2 map between them (a permutation of the address bits) and layout.swaps_axes proves that it exchanges the buffer's row
     and column bits (a transpose of the block, up to the formats' own bit orders) -- a map that does not is not a transpose and is refused;
  3. the device layer says which (source format, destination format, width) the transposed-view primitive moves and with which networks;
  4. the lengths: both axes are whole blocks (multiples of the unit; the column multiple of the problem); the blocks are independent (a permutation of
     disjoint element sets), so they may go to the threads in turn or in shares (R5), or the whole map to one thread in one call.
Variants: grain (one call for the whole map -- only when both lengths are numbers, so the buffers' extents are the lengths -- or one call per
32 / 64 source rows), split, network.
"""
import device_hexagon as D
import facts as F
import layout as LY

GRAINS = ("whole", 32, 64)


def applies(p):
    return any(getattr(t, "view", None) == "T" for t in p["tensors"].values())


def analyse(p):
    """(facts, refusals)"""
    why = []
    lines = [l.strip() for l in p["eqs"].strip().splitlines()]
    ts = p["tensors"]
    src = [n for n, t in ts.items() if getattr(t, "view", None) == "T"]
    if len(lines) != 1 or len(src) != 1:
        return None, ["a transpose block is one copy y = x of one transposed view"]
    out, rhs = (x.strip() for x in lines[0].split("="))
    if rhs != src[0] or out not in ts:
        return None, [f"equation {lines[0]!r} is not a copy of the transposed view"]
    x, y = ts[src[0]], ts[out]
    if x.dtype != y.dtype:
        why.append(f"widths {x.dtype} -> {y.dtype}: a transpose here moves bits only (no conversion)")
    if x.fmt != "row":
        why.append(f"source format {x.fmt}: the transposed view is of a row buffer")
    nets = D.TRANSPOSE_NETWORKS.get((x.fmt, y.fmt, x.dtype))
    if nets is None:
        why.append(f"no transposed-view primitive for {x.fmt} -> {y.fmt} {x.dtype} (device layer)")
    unit = D.TRANSPOSE_UNIT
    ubits = unit.bit_length() - 1
    a, b = LY.block_address(x.fmt, "T", ubits), LY.block_address(y.fmt, None, ubits)
    ok, m = LY.swaps_axes(a, b)
    if not ok:
        why.append("the address map does not exchange row and column bits")
    ri, rj = p["axes"]["i"][2], p["axes"]["j"][2]
    if ri % unit or rj % unit:
        why.append(f"row multiple {ri} / column multiple {rj}: not whole {unit} x {unit} blocks")
    if p["axes"]["j"][0] != p["axes"]["j"][1]:
        why.append("valid columns != full columns")
    return dict(src=src[0], dst=out, map=m, src_bits=[f"{c}{k}" for c, k in a], dst_bits=[f"{c}{k}" for c, k in b], networks=nets, unit=unit), why


def derive_variants(p):
    f, why = analyse(p)
    if why:
        return [], [], [dict(refused=why)]
    rj = p["axes"]["j"][2]
    out = []
    static = str(p["axes"]["i"][0]).isdigit() and str(p["axes"]["j"][1]).isdigit()
    for grain in GRAINS:
        if grain != "whole" and rj % grain:
            continue
        if grain == "whole" and not static:          # one move of the whole buffers: their extents are the lengths only when both lengths are numbers
            continue
        for split in (("turn",) if grain == "whole" else F.SPLITS):
            for net in f["networks"]:
                out.append(dict(kind="transpose", carry="none", carrier=None, order="T", B=grain if grain != "whole" else 0, U=1, exp="", split=split,
                                lanes=0, pair32=None, layouts=[], paths=[], rows_tail="divides", zero_rows=[], copies=1, regs=[0], reg_detail=[dict(binding=False)],
                                fits=True, regs_strict=[0], fits_strict=True, grain=grain, network=net, map=f["map"],
                                cols=dict(remainder_groups="none", version_full=False, end=None)))
    return out, [], [f]


def info(p):
    f, why = analyse(p)
    return dict(kind="transpose", facts=f, refused=why, exp=[""], sizes={}, carries=["none"], passes=1, crossing=[], le_facts=[], padding=None)


def canon(p, d):
    return ("transpose", str(d["grain"]), d["split"], d["network"])


def features(p, d, shape, threads=6):
    """FEATS of screen.py: ops = words moved per network stage (blocks x unit^2 / unit x stages, device TRANSPOSE_STAGES), lat = blocks x stages of the
    busiest thread, iter = calls of the busiest thread"""
    import numpy as np
    rows, valid, full = shape
    u = D.TRANSPOSE_UNIT
    blocks = -(-full // u) * -(-rows // u)
    g = d["grain"]
    calls = 1 if g == "whole" else -(-full // g)
    mine = calls if g == "whole" else -(-calls // threads)
    per = blocks / calls
    stages = D.TRANSPOSE_STAGES[d["network"]]
    return np.array([mine * per * stages * u, mine * per * stages, mine, mine, 0.0, 0.0, 0.0, 1.0])
