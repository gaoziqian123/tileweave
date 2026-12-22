"""Formats as linear maps of index bits (over F2: every map here is a permutation of bits) and the data movements between them.

A layout of a unit of 128 elements (rows i0, columns j0..j5) = (lane bits from bit 0 up, set of register bits).  float16: 6 lane bits, float32: 5.
General part: only the algebra of bit permutations.  The formats and the primitives are bit maps given by the device layer.
An element-by-element operation commutes with any permutation of the elements, so a pass may compute in any layout in which all its
operands are; legality of a layout = every operand and every sink reaches it with the primitive movements of facts.PRIMITIVES.
"""
from functools import lru_cache
from itertools import product

import device_hexagon as D
import facts as F

UNIT = (("i", 0),) + tuple(("j", k) for k in range(6))


def lay(lanes, regs):
    return (tuple(lanes), frozenset(regs))


def native(fmt, dtype):
    """layout of a tensor in memory for the unit, from facts.FORMAT_LANES16; float32 = the same element order (cast of the float16 map)"""
    l16 = D.FORMAT_LANES16[fmt]
    if fmt in ("vec",):
        return None                                           # per-row: not a j layout
    base = lay(l16, [b for b in UNIT if b not in l16])
    if dtype == "float16":
        return base
    return step(base, "cast")[0] if fmt == "row" else None    # float32 tiles do not exist


def width(L):
    return "float16" if len(L[0]) == 6 else "float32"


def step(L, prim):
    """all results of one device primitive on layout L (the primitives are bit maps given by the device layer)"""
    return D.step(L, prim, width(L))


def paths(src, dst, most=2):
    """every irredundant sequence of at most `most` primitives that takes layout src to dst: no repeated layout, and the width changes at
    most once (a float16 -> float32 -> float16 round trip is exact but only moves bits that a float16 primitive moves too)"""
    found = [()] if src == dst else []
    frontier = [((), src, {src})]
    for _ in range(most):
        nxt = []
        for seq, L, seen in frontier:
            for p in D.PRIMITIVES:
                for M in step(L, p):
                    if M in seen or width(M) != width(L) and width(L) != width(src):          # second change of width
                        continue
                    if M == dst:
                        found.append(seq + (p,))
                    nxt.append((seq + (p,), M, seen | {M}))
        frontier = nxt
    return found


def reach(src, most=1):
    """layouts reachable from src with at most `most` primitives"""
    out, frontier = {src}, {src}
    for _ in range(most):
        frontier = {M for L in frontier for p in D.PRIMITIVES for M in step(L, p)} - out
        out |= frontier
    return out


def name(L):
    for fmt in ("row", "tile"):
        for dt in ("float16", "float32"):
            if native(fmt, dt) == L:
                return f"{fmt}{dt[-2:]}"
    return "(" + " ".join(f"{a}{k}" for a, k in L[0]) + " | " + " ".join(sorted(f"{a}{k}" for a, k in L[1])) + ")"


def rows_per_register(fmt, dtype):
    """rows that one register of the format holds = 2^(row bits among the lane bits)"""
    l16 = D.FORMAT_LANES16[fmt]
    lanes = l16 if dtype == "float16" else l16[:5] if fmt in ("row", "vec") else l16[1:]
    return 2 ** sum(1 for a, _ in lanes if a == "i")


def commute_ok(ops):
    """element-by-element ops commute with a fixed permutation: true for every op given here (maps); a reduction commutes only with a
    permutation that does not mix its rows, i.e. keeps the i bits apart from the reduced j bits -- every layout here keeps i bits as bits"""
    return all(o in F.MAPS for o in ops)


# ---------------------------------------------------------------- transposes as maps of address bits (2026-12-21 derive-allops2)
def block_address(fmt, view=None, unit=5):
    """address bits (lowest first) of the 2^unit x 2^unit elements of one block in a format, as index bits ('i', k) / ('j', k) of the BLOCK; view 'T':
    the buffer holds the transpose (block element (i, j) at buffer (j, i)).  row: the column bits fastest, then the rows; tile (device FORMAT_LANES16):
    the lane bits of the format (row bit 0, then the column bits), then the remaining row bits"""
    lanes16 = D.FORMAT_LANES16[fmt]
    if fmt == "row":
        bits = [("j", k) for k in range(unit)] + [("i", k) for k in range(unit)]
    else:
        lanes = [b for b in lanes16 if b[1] < unit]
        bits = lanes + [("i", k) for k in range(unit) if ("i", k) not in lanes]
    if view == "T":
        bits = [("j" if a == "i" else "i", k) for a, k in bits]
    return tuple(bits)


def address_map(src, dst):
    """F2 map (a permutation of address bits) that takes the address of a block element in src to its address in dst: dst position of every src bit"""
    assert sorted(src) == sorted(dst), "not the same index bits"
    return tuple(dst.index(b) for b in src)


def swaps_axes(src, dst):
    """(ok, map): the source's buffer-row bits (the high half of a row buffer's address) are block column bits and the destination's block row bits
    come from the source's buffer-column bits, i.e. the F2 map exchanges the roles of rows and columns (a transpose up to the formats' own orders)"""
    m = address_map(src, dst)
    unit = len(src) // 2
    ok = all(src[k][0] == "j" for k in range(unit, 2 * unit)) and all(src[k][0] == "i" for k in range(unit))
    return ok, m
