# GEMM decode: y = W x for one token; every worker owns a band of about N / 6 weight rows and walks it in groups of `rows` rows.
from __future__ import annotations

from lang import Row, Vec, block, cols, f16, f32, rows, transfer  # noqa: F401
from serial_lang import items, kernel  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def gemm_decode(X, W, Y):
    x = fetch_x(X)
    for g in items(band, "rows"):
        w = fetch_w(W)
        Y = gd_dot(w, x)


# ---------------------------------------------------------------- the blocks
@transfer
def fetch_x(X):
    x = X


@transfer
def fetch_w(W):
    w = W[g]                                       # the rows of group g


# one dot product per weight row; written to Y by the worker
i = rows()
j = cols("K", pad_to="padded_k", multiple=64)


@block
def gd_dot(w: Row[f16], x: Row[f16, None].pad(cols=0)):
    y = sum_j(w * x)            >> Vec[f32]
