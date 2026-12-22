"""GEMM decode (y = W x, one token): the whole operator in one file.

1. the serial program: every worker owns a band of about N / 6 weight rows (an even count) and walks it in groups of `rows` rows; the item
   loop (items) is what the ring solver (tw_llm/steps/ring.py) pipelines: fetch of group g + L while group g is computed, D slots;
2. one line per block that is not a vector block with equations;
3. the equations of the vector block (tw_front @block).

The cost model (prices, shapes, item sizes, the code of a plan): tw_llm/steps/schedules/gemm_decode.py.
"""
from __future__ import annotations

from lang import Row, Vec, block, cols, f16, f32, rows  # noqa: F401
from serial_lang import items, kernel, transfer  # noqa: F401


# ---------------------------------------------------------------- 1. the serial program
@kernel
def gemm_decode(X, W, Y):
    x = fetch_x(X)                         # once, before the loop
    for g in items(band, "rows"):          # a group of `rows` weight rows of the worker's band
        w = fetch_w(W)
        Y = gd_dot(w, x)                   # written by the worker, no DMA store


# ---------------------------------------------------------------- 2. blocks
fetch_x = transfer()
fetch_w = transfer()


# ---------------------------------------------------------------- 3. equations: one dot product per weight row of a group
i = rows()
j = cols("K", pad_to="padded_k", multiple=64)


@block
def gd_dot(w: Row[f16], x: Row[f16, None].pad(cols=0)):
    y = sum_j(w * x)            >> Vec[f32]
