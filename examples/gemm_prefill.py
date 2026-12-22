"""GEMM prefill with row-major weights, Y[M, N] = X[M, K] W[N, K]^T: the whole operator in one file.

1. the blocks of the serial program: a function with a docstring is one block; its parameters are what it reads, the names after -> what it
   writes, the docstring is its description;
2. the serial program (@kernel): run block by block in the written order, it gives the correct result;
     for x in tiles(length, "size"): cut into pieces, x = the actual length of one piece (the last may be short); the size is chosen by the solver
3. notes on the structure for the solver.

Input only for now: the program parses (tw_llm/common.py parse) but no block records, library entries or prices exist for it, so the
pipeline does not run it.  The packed form that runs end to end: examples/gemm_prefill_packed.py.
"""
from __future__ import annotations

from serial_lang import kernel, tiles  # noqa: F401

SHAPE = ["M", "N", "K"]                      # tokens, output width, inner length; N and K multiples of 32, M any
DERIVED = {}


# ---------------------------------------------------------------- 1. blocks
def layout_x(X, rows) -> "x_tiles":
    """Rearrange this range of tokens of X (K float16 per row) into the left matrix of the matrix engine, tiles in row-major order.  Pad
    with zeros when the row count is not a multiple of the tile.  Every thread fetches 2 rows at a time from DDR into its own scratch and
    rearranges them."""


def fetch_w(W, cols) -> "w_raw":
    """Copy the rows of W for this range of output columns (K float16 per row) from DDR to on-chip memory, format unchanged."""


def layout_w(w_raw, cols) -> "w_tiles":
    """Rearrange these rows of W into the right matrix of the matrix engine (tiles of W^T), split over the threads by tiles."""


def multiply(x_tiles, w_tiles, rows, cols) -> "acc":
    """Compute this block of X W^T over the whole inner length K.  The result is float16 tiles, one row per token, one column per output
    column."""


def store_y(acc, rows, cols) -> "Y":
    """Convert this block of the result from float16 tiles to plain float32 rows and write them straight to the output tensor in DDR from the
    threads.  2 rows at a time; an odd last row by thread 0."""


# ---------------------------------------------------------------- 2. the serial program
@kernel
def gemm_prefill(X: "float16[M, K]", W: "float16[N, K]", Y: "float32[M, N]"):
    for rows in tiles(M, "BR"):
        x_tiles = layout_x(X, rows)
        for cols in tiles(N, "BC"):
            w_raw = fetch_w(W, cols)
            w_tiles = layout_w(w_raw, cols)
            acc = multiply(x_tiles, w_tiles, rows, cols)
            Y = store_y(acc, rows, cols)


# ---------------------------------------------------------------- 3. structure notes
STREAM = True
FIXED_SLOTS = {"x_tiles": 1}
MAX_SLOTS = 3
AHEAD = []
STEPS = [["fetch_w"], ["layout_w"], ["layout_x"], ["multiply"], ["store_y"]]
CLEAR_ON_SHORT = []
COEFFICIENTS = "gemm"
SHAPES = [[512, 2048, 2048], [960, 2048, 2048], [256, 4096, 4096], [960, 4096, 4096], [2048, 4096, 4096]]
