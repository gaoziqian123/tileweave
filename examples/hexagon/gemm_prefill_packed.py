# GEMM prefill with weights packed beforehand (examples/gemm_pack_weight.py): Y[M, N] = X[M, K] W[N, K]^T, Wp = W^T in matrix-engine
# tiles.
from __future__ import annotations

from lang import Row, Tile, block, cols, f16, f32, matrix, rows, transfer  # noqa: F401
from serial_lang import kernel, steps  # noqa: F401

SHAPE = ["M", "N", "K"]                      # tokens, output width, inner length; N a multiple of 32, K of 64, M any
DERIVED = {}


# ---------------------------------------------------------------- the serial program
@kernel
def gemm_prefill(X: "float16[M, K]", Wp: "float16[N, K], packed into tiles", Y: "float32[M, N]"):
    for rows in steps(M, "BR"):
        x_rows = fetch_x(X, rows)
        x_tiles = layout_x(x_rows)
        for cols in steps(N, "BC"):
            w_tiles = fetch_w(Wp, cols)
            acc = multiply(x_tiles, w_tiles, rows, cols)
            y_rows = layout_y(acc)
            Y = store_y(y_rows, rows, cols)


# ---------------------------------------------------------------- the blocks
@transfer
def fetch_x(X, rows):
    x_rows = X[rows]


# activation rows -> matrix-engine tiles; the rows beyond the last token are not read by anybody
i = rows()
j = cols("K")


@block
def layout_x(x: Row[f16]):
    y = x                       >> Tile[f16]


@transfer
def fetch_w(Wp, cols):
    w_tiles = Wp[cols]


@matrix
def multiply(x_tiles, w_tiles, rows, cols):
    acc = x_tiles @ w_tiles


# float16 tiles -> float32 rows
j = cols("cols")


@block
def layout_y(x: Tile[f16]):
    y = x                       >> Row[f32]


@transfer
def store_y(y_rows, rows, cols):
    Y[rows, cols] = y_rows
