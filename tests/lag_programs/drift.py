# Not an operator: per head h a square matrix Z is carried from chunk to chunk; every chunk forms P = X^T M^2, mixes it with Z, and writes a row scaled by a column of
# weights; the tables M are shared by groups of heads.
from __future__ import annotations

from lang import Row, Tile, Vec, block, cols, f16, f32, matrix, rows, vector  # noqa: F401
from serial_lang import each, kernel, prev, steps  # noqa: F401


@kernel
def drift(X, U, M, Z0, Y, Z1):
    for h in each(n):
        z = first(Z0)
    for w in steps(L):
        for c in steps(w, 64):
            for k in each(kinds):
                m = table(M)
                mm = square(m)
        for c in steps(w, 64):
            for h in each(n):
                xt, x = left(X)
                p, q = mix(xt, mm, prev(z))
                Y, z = right(p, q, U, x)
    for h in each(n):
        Z1 = last(z)


i = rows(64)
j = cols(64)


@block
def tiles(x: Row[f32]):
    y = x                       >> Tile[f16]


@block
def narrow(x: Row[f32]):
    y = x                       >> Row[f16]


@block
def out(x: Row[f32], pt: Tile[f16], uc: Vec[f32], s: Vec[f32, 0]):
    y = uc * x + s * pt         >> Row[f32]


@block
def rows_of(q: Tile[f16]):
    y = q                       >> Row[f32]


@block
def turned(x: Row[f16].T):
    y = x                       >> Tile[f16]


@vector
def first(Z0):
    z = tiles(Z0[h])


@vector
def table(M):
    m = tiles(M[c, k])


@matrix
def square(m):
    mm = m @ m


@vector
def left(X):
    x = X[c, h]
    xt = turned(narrow(x))


@matrix
def mix(xt, mm, z):
    p = xt @ mm[h * kinds // n]
    q = z @ p


@vector
def right(p, q, U, x):
    Y[c, h] = out(x, p, U[c, h], 1 / sqrt(16))
    z = tiles(rows_of(q))


@vector
def last(z):
    Z1[h] = rows_of(z)
