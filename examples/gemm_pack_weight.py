# GEMM weight packing: Wp = W^T in the tile format of the right matrix of the matrix engine, as examples/gemm_prefill_packed.py reads it.
# Input only: it parses as a ring program, no cost model exists for it yet.
from __future__ import annotations

from lang import Tile, f16, transfer, vector  # noqa: F401
from serial_lang import items, kernel  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def gemm_pack_weight(W, Wp):
    for cols in items(N, "BC"):
        w_raw = fetch_w(W)
        w_tiles = layout_w(w_raw)
        Wp = store_w(w_tiles)


# ---------------------------------------------------------------- the blocks
@transfer
def fetch_w(W):
    w_raw = W[cols]


@vector
def layout_w(w_raw):
    w_tiles = w_raw.T >> Tile[f16]                 # split over the threads by tiles


@transfer
def store_w(w_tiles):
    Wp[cols] = w_tiles
