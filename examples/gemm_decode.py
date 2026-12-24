# GEMM decode: y = W x for one token, the weight rows in groups of `rows` rows.
from __future__ import annotations

from lang import Row, Vec, block, cols, f16, f32, rows, transfer  # noqa: F401
from serial_lang import kernel, steps  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def gemm_decode(X, W, Y):
    x = fetch_x(X)
    for g in steps(N, "rows"):
        w = fetch_w(W)
        Y = gd_dot(w, x)


# ---------------------------------------------------------------- the blocks
@transfer
def fetch_x(X):
    x = X


@transfer
def fetch_w(W):
    w = W[g]                                       # the rows of group g


# one dot product per weight row
i = rows()
j = cols("K")


@block
def gd_dot(w: Row[f16], x: Row[f16, None]):
    y = sum_j(w * x)            >> Vec[f32]
