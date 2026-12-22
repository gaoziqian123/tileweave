# GEMM prefill with weights packed beforehand (examples/gemm_pack_weight.py): Y[M, N] = X[M, K] W[N, K]^T, Wp = W^T in matrix-engine
# tiles.
from __future__ import annotations

from lang import Row, Tile, block, cols, f16, f32, matrix, rows, transfer, vector  # noqa: F401
from serial_lang import kernel, tiles  # noqa: F401

SHAPE = ["M", "N", "K"]                      # tokens, output width, inner length; N and K multiples of 32, M any
DERIVED = {}


# ---------------------------------------------------------------- the serial program
@kernel
def gemm_prefill(X: "float16[M, K]", Wp: "float16[N, K], packed into tiles", Y: "float32[M, N]"):
    for rows in tiles(M, "BR"):
        x_tiles = layout_x(X, rows)
        for cols in tiles(N, "BC"):
            w_tiles = fetch_w(Wp, cols)
            acc = multiply(x_tiles, w_tiles, rows, cols)
            Y = store_y(acc, rows, cols)


# ---------------------------------------------------------------- the blocks
@vector
def layout_x(X, rows):
    x_tiles = gp_act(X[rows])                      # each thread: 2 rows at a time, fetched from DDR into its own scratch


# activation rows -> matrix-engine activation tiles
i = rows("2", multiple=2)
j = cols("K", multiple=64)


@block(names=dict(x="src", y="dst"))
def gp_act(x: Row[f16]):
    y = x                       >> Tile[f16].pad(rows=None)


@transfer
def fetch_w(Wp, cols):
    w_tiles = Wp[cols]


@matrix
def multiply(x_tiles, w_tiles, rows, cols):
    acc = x_tiles @ w_tiles


@vector
def store_y(acc, rows, cols):
    Y[rows, cols] = gp_stage(acc)                  # straight to DDR from the threads


# float16 tiles -> float32 rows
i = rows()
j = cols("cols", multiple=32)


@block(names=dict(x="src", y="dst"))
def gp_stage(x: Tile[f16]):
    y = x                       >> Row[f32]
