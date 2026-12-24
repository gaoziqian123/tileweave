# Formulas of no operator: they use every rule of tw_derive nest.py / rowvec.py with other shapes, names and expressions (host check: tw_gen/check_high.py).
from __future__ import annotations

from lang import Row, Tile, Vec, block, cols, f16, f32, rows  # noqa: F401

i = rows("192", multiple=64)


@block
def g_energy(x: Vec[f32]):
    e = cumsum_i(x * x)         >> Vec[f32]
    l = exp(0.5 * log(1 + e))   >> Vec[f32]


i = rows("64", multiple=64)
j = cols(64)


@block(falling=["s"])
def g_decay(s: Vec[f32]):
    y = tril(exp(s) @ exp(-s).T) >> Row[f16]


i = rows("96", multiple=32)


@block
def g_band(x: Row[f32], w: Vec[f32]):
    y = where(i + 3 > j, x * w, -1.5) >> Row[f32]


i = rows("64", multiple=64)


@block
def g_gram(a: Row[f32], b: Row[f32]):
    y = a @ b.T                 >> Row[f32]


@block
def g_inv(L: Row[f32]):
    x = inverse(I + tril(L, -1)) >> Row[f32]


j = cols(32)


@block
def g_solve(L: Row[f32].cols(64), B: Row[f32]):
    x = inverse(I + tril(L, -1)) @ B >> Row[f32]


i = rows("32", multiple=32)


@block
def g_rbf(w: Row[f32].cols(64), u: Row[f32].cols(64), z: Row[f32].cols(64), v: Row[f32].cols(64)):
    y = (w * exp(u)) @ (z * exp(v)).T >> Row[f32]


@block(falling=["u"])
def g_rbf_falling(w: Row[f32].cols(64), u: Row[f32].cols(64), z: Row[f32].cols(64), v: Row[f32].cols(64)):
    y = (w * exp(u)) @ (z * exp(v)).T >> Row[f32]


# float16 operands read in float32 (tw_derive widen.py, R47): products and differences above 65504, a finite result
i = rows("64", multiple=64)
j = cols(128)


@block
def g_dot16(a: Row[f16], b: Row[f16]):
    y = sum_j(a * b)            >> Vec[f32]


@block
def g_diff16(a: Row[f16], b: Row[f16]):
    y = sum_j(a - b)            >> Vec[f32]


@block
def g_prod32(a: Row[f16], b: Row[f16]):
    y = a * b                   >> Row[f32]


@block
def g_colsum(a: Row[f16], b: Row[f16]):
    y = sum_i(a * b)            >> Row[f32, None]


@block
def g_half16(a: Row[f16]):
    y = sum_j(0.5 * a)          >> Vec[f32]


@block
def g_scale16(x: Row[f32], s: Vec[f16], t: Vec[f16]):
    y = x + s * t               >> Row[f32]


@block
def g_vec16(s: Vec[f16], t: Vec[f16]):
    y = s * t                   >> Vec[f32]


# rows into tiles when the width is not a multiple of 64 (tw_gen/gen.py R48): 96 = one register and a half, 32 = half a register; the rows behind the last one are 0
i = rows()
j = cols(96)


@block
def g_pack96(a: Row[f16]):
    y = a                       >> Tile[f16].pad(rows=0)


@block
def g_pack_two(a: Row[f16], b: Row[f32]):
    y = a                       >> Tile[f16].pad(rows=0)
    z = 2.0 * b + 1.0           >> Row[f32]


j = cols(32)


@block
def g_pack32(a: Row[f16]):
    y = a                       >> Tile[f16].pad(rows=0)


@block
def g_pack32_by4(a: Row[f16, i // 4]):
    y = a                       >> Tile[f16].pad(rows=0)


# one number of a vector (row 5), a function of it
i = rows("1", multiple=1)


@block(names=dict(v="one", r="res"))
def g_one(v: Vec[f16, 5]):
    r = exp(f32(v))            >> Vec[f32]


# the inverse stored as float16 tiles (R49), from a computed matrix
i = rows("64", multiple=64)
j = cols(64)


@block
def g_inv16(a: Row[f32], w: Vec[f32]):
    z = inverse(I + tril(a * w, -1)) >> Tile[f16]


# one float32 value stored in float16 and used in another sum (R50: the wide state)
i = rows("32", multiple=32)
j = cols(64)


@block
def g_blend(x: Row[f32], q: Tile[f16], s: Vec[f32]):
    y = x * s + 2.0 * f32(q)
    h = y                       >> Row[f16]
    m = (y - x) * 0.5           >> Tile[f16]


# a number per row, rounded, against tiles (pair order)
@block
def g_rowscale(q: Tile[f16], w: Vec[f32]):
    z = q * f16(w) + q          >> Tile[f16]
