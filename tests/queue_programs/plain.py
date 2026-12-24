# Not an operator: the rows of A times W, plus a row, in pieces; one loop, nothing goes from one piece to the next.
from __future__ import annotations

from lang import Row, Tile, block, cols, f16, f32, matrix, rows, transfer  # noqa: F401
from serial_lang import kernel, steps  # noqa: F401


@kernel
def plain(A, W, bias, C):
    for r in steps(N, "B"):
        a, w, c = fetch(A, W, bias)
        left = tiles(a)
        right = columns(w)
        z = times(left, right)
        C = shift(z, c)


@transfer
def fetch(A, W, bias):
    a, w, c = A[r], W, bias


i = rows("n")
j = cols(64)


@block
def tiles(x: Row[f16]):
    y = x                       >> Tile[f16].pad(rows=0)


i = rows(64)
j = cols(64)


@block
def columns(x: Row[f16].T):
    y = x                       >> Tile[f16]


@matrix
def times(left, right):
    z = left @ right * sqrt(2)


i = rows("n")
j = cols(64)


@block
def shift(z: Tile[f16], c: Row[f16, 0]):
    y = f32(z) + c              >> Row[f32]
