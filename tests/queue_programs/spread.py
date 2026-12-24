# Not an operator: per group b the rows of U against the rows of A in pieces, positive parts of the products, a running total and largest value per row of U, a sum that is scaled down on the way.
from __future__ import annotations

from lang import Diag, Row, Tile, Vec, block, cols, f16, f32, matrix, rows, transfer  # noqa: F401
from serial_lang import each, kernel, steps  # noqa: F401


@kernel
def spread(U, A, out):
    for b in each(M):
        acc, total, top = 0, 0, 1
        for r in steps(N, "B"):
            a = fetch(A)
            turned = turn(a)
            u = against(U, turned)
            sq, s, h = square(u)
            total, top, part = gather(s, h, total, top)
            keep = corner(part)
            up = upright(a)
            acc = collect(sq, up, keep, acc)
        out = finish(acc, total, top)


@transfer
def fetch(A):
    a = A[b, r]


i = rows(64)
j = cols("n", multiple=32)


@block
def turn(x: Row[f16].T):
    y = x                       >> Tile[f16]


i = rows("n")
j = cols(64)


@block
def upright(x: Row[f16]):
    y = x                       >> Tile[f16].pad(rows=0)


@matrix
def against(U, turned):
    u = U[b * R:(b + 1) * R] @ turned / 4


i = rows()
j = cols("n", pad_to="full", multiple=64)


@block
def square(raw: Tile[f16]):
    pos = max(raw, 0)           >> Tile[f16].pad(rows="kept", cols=0)
    tot = sum_j(pos)            >> Vec[f32]
    big = max_j(raw)            >> Vec[f16]


i = rows("nw")
j = cols(64)


@block(names=dict(t="t", t2="t", h="h", h2="h"))
def gather(s: Row[f32], g: Row[f16], t: Row[f32, None], h: Row[f32, None]):
    t2 = t + sum_i(s)           >> Row[f32, None]
    h2 = max(h, max_i(g))       >> Row[f32, None]
    p  = f16(h / h2)            >> Row[f16, None]


i = rows()


@block
def corner(f: Vec[f16]):
    y = f                       >> Diag[f16]


@matrix
def collect(sq, up, keep, acc):
    acc = keep @ acc + sq @ up


i = rows()
j = cols(64)


@block
def finish(a: Tile[f16], t: Vec[f32], h: Vec[f32]):
    y = a / (t + h)             >> Row[f32]
