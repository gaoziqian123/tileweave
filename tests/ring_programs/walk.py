# Not an operator: per item a state row is moved T steps (updated in place) and stored; every step writes the row it saw and one number.
from __future__ import annotations

from lang import Row, Vec, block, cols, f16, f32, rows, transfer, vector  # noqa: F401
from serial_lang import each, kernel  # noqa: F401


@kernel
def walk(P, d, w, Q, seen, size):
    for p in each(M):
        x = fetch_x(P)
        for u in each(U):
            size = energy(x, x)
            seen = narrow(x)
            x = step(x, d, w)
        Q = store_x(x)


@transfer
def fetch_x(P):
    x = P[p]


i = rows(1)
j = cols(64)


@block
def energy(x: Row[f32, None], y: Row[f32, None]):
    e = sum_j(x * y)            >> Vec[f32]


@block
def narrow(x: Row[f32, None]):
    y = x + x                   >> Row[f16, None]


@block(names=dict(x="x", z="x"))
def move(x: Row[f32, None], d: Row[f32, None], w: Vec[f32, 0]):
    z = x + w * d               >> Row[f32, None]


@vector
def step(x, d, w):
    x = move(x, d[u], w[p % MW, u])


@transfer
def store_x(x):
    Q[p] = x
