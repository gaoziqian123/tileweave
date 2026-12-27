# GEMM weight packing: Wp = W^T in the tile format of the right matrix of the matrix engine, as examples/gemm_prefill_packed.py reads it.
# Input only: it parses as a ring program, no cost model exists for it yet.
from __future__ import annotations

from lang import Row, Tile, block, cols, f16, rows, transfer, vector  # noqa: F401
from serial_lang import kernel, steps  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def gemm_pack_weight(W, Wp):
    for cols in steps(N, "BC"):
        w_raw = fetch_w(W)
        w_tiles = layout_w(w_raw)
        Wp = store_w(w_tiles)


# ---------------------------------------------------------------- the blocks
@transfer
def fetch_w(W):
    w_raw = W[cols]


@vector
def layout_w(w_raw):
    w_tiles = tr_rt16(w_raw)


# weight rows -> the tiles of W^T
i = rows("C")
j = cols("R")


@block
def tr_rt16(x: Row[f16].T):
    y = x                       >> Tile[f16]


@transfer
def store_w(w_tiles):
    Wp[cols] = w_tiles
