"""GEMM weight packing: row-major W[N, K] -> Wp, the same weights in the tile format of the right matrix of the matrix engine (tiles of
W^T), as examples/gemm_prefill_packed.py reads them.  The whole operator in one file.

1. the serial program: one item = a range of BC output columns (rows of W): fetch, rearrange, store.  It has the shape of a ring program
   (tw_llm/steps/ring.py: fetch of item z + L while item z is rearranged, D slots);
2. one line per block.

Input only for now: the program parses (tw_llm/steps/serial_front.py, form "ring"), but no cost model (schedules/gemm_pack_weight.py) exists,
so the ring solver does not run it.
"""
from __future__ import annotations

from serial_lang import items, kernel, transfer, vector  # noqa: F401


# ---------------------------------------------------------------- 1. the serial program
@kernel
def gemm_pack_weight(W, Wp):
    for cols in items(N, "BC"):
        w_raw = fetch_w(W)                 # the rows of W of these output columns, format unchanged
        w_tiles = layout_w(w_raw)          # -> tiles of W^T, split over the threads by tiles
        Wp = store_w(w_tiles)              # contiguous in Wp


# ---------------------------------------------------------------- 2. blocks
fetch_w  = transfer()
layout_w = vector()
store_w  = transfer()
