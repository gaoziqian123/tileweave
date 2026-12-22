# GEMM prefill with row-major weights: Y[M, N] = X[M, K] W[N, K]^T.  Input only: no block records or prices exist for it yet; the form
# that runs end to end is examples/gemm_prefill_packed.py.
from __future__ import annotations

from lang import Row, Tile, f16, f32, matrix, transfer, vector  # noqa: F401
from serial_lang import kernel, tiles  # noqa: F401

SHAPE = ["M", "N", "K"]                      # tokens, output width, inner length; N and K multiples of 32, M any
DERIVED = {}


# ---------------------------------------------------------------- the serial program
@kernel
def gemm_prefill(X: "float16[M, K]", W: "float16[N, K]", Y: "float32[M, N]"):
    for rows in tiles(M, "BR"):
        x_tiles = layout_x(X, rows)
        for cols in tiles(N, "BC"):
            w_raw = fetch_w(W, cols)
            w_tiles = layout_w(w_raw, cols)
            acc = multiply(x_tiles, w_tiles, rows, cols)
            Y = store_y(acc, rows, cols)


# ---------------------------------------------------------------- the blocks
@vector
def layout_x(X, rows):
    x_tiles = X[rows] >> Tile[f16]                 # each thread: 2 rows at a time, fetched from DDR into its own scratch


@transfer
def fetch_w(W, cols):
    w_raw = W[cols]


@vector
def layout_w(w_raw, cols):
    w_tiles = w_raw.T >> Tile[f16]


@matrix
def multiply(x_tiles, w_tiles, rows, cols):
    acc = x_tiles @ w_tiles


@vector
def store_y(acc, rows, cols):
    Y[rows, cols] = acc >> Row[f32]                # straight to DDR from the threads
