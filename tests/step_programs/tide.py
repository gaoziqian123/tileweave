# Not an operator: per head h a square matrix Z is carried from chunk to chunk.  Every chunk scales its rows by a column of weights, reads Z with them, writes the sum of the
# rows and what was read, and lets the products of the rows flow into Z, damped by the weight of row 9.
from __future__ import annotations

from lang import Row, Tile, Vec, block, cols, f16, f32, matrix, rows, scalar, transfer, vector  # noqa: F401
from serial_lang import each, kernel, prev, steps  # noqa: F401


@kernel
def tide(X, W, Z0, Y, Z1):
    for h in each(8):
        zq = fetch_z(Z0)
        zr, z = first(zq)
        for c in steps(length, 64):
            xr = fetch_x(X)
            wq = fetch_w(W)
            w, xs, xt = left(xr, wq)
            p, r = mix(xs, prev(z), xt)
            y = right(p, xr, w)
            Y = store_y(y)
            zr, z = flow(r, w, prev(zr))
        Z1 = store_z(zr)


@transfer
def fetch_z(Z0):
    zq = Z0[h]


@vector
def first(zq):
    zr, zh = both(zq)
    z = turned(zh)


i = rows(32)
j = cols(64)


@block
def both(x: Row[f32]):
    y = x                       >> Row[f32]
    low = x                     >> Row[f16]


i = rows("C", multiple=32)
j = cols("R", multiple=32)


@block
def turned(x: Row[f16].T):
    y = x                       >> Tile[f16].pad(rows=None)


@transfer
def fetch_x(X):
    xr = X[c, h]


@transfer
def fetch_w(W):
    wq = W[c, h]


i = rows(64)
h = scalar()


@block
def column(x: Vec[f32, i, h]):
    y = x                       >> Vec[f32]


j = cols(64)


@block
def scaled(x: Row[f32], s: Vec[f32]):
    y = x * s                   >> Tile[f16].pad(rows=None)
    low = x                     >> Row[f16]


@vector
def left(xr, wq):
    w = column(wq)
    xs, xh = scaled(xr, w)
    xt = turned(xh)


@matrix
def mix(xs, z, xt):
    p = xs @ z
    r = xt @ xs


@block
def mean(q: Tile[f16], x: Row[f32], s: Vec[f32]):
    y = (q - x) * (1 - s)       >> Row[f32]


@vector
def right(p, xr, w):
    y = mean(p, xr, w)


@transfer
def store_y(y):
    Y[c, h] = y


i = rows(32)


@block(names=dict(S="st", y="st"))
def damp(S: Row[f32], d: Vec[f32, 9], e: Tile[f16]):
    y = S * d + e               >> Row[f32]
    low = y                     >> Row[f16]


@vector
def flow(r, w, zr):
    zr, zh = damp(zr, w, r)
    z = turned(zh)


@transfer
def store_z(zr):
    Z1[h] = zr
