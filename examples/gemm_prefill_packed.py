"""GEMM prefill with weights packed beforehand, Y[M, N] = X[M, K] W[N, K]^T: the whole operator in one file.

1. the blocks of the serial program: a function with a docstring is one block; its parameters are what it reads, the names after -> what it
   writes, the docstring is its description (the prompt when an LLM fills the block's code);
2. the serial program (@kernel): run block by block in the written order, it gives the correct result;
     for x in tiles(length, "size"): cut into pieces, x = the actual length of one piece (the last may be short); the size is chosen by the solver
3. notes on the structure for the solver;
4. the equations of the vector blocks whose code can be derived (tw_front @block).

The program is parsed (tw_llm/common.py parse), never run.  Pipeline: tw_llm/pipeline.py gemm.  The weights are packed by
examples/gemm_pack_weight.py.
"""
from __future__ import annotations

from lang import Row, Tile, block, cols, f16, f32, rows  # noqa: F401
from serial_lang import kernel, tiles  # noqa: F401

SHAPE = ["M", "N", "K"]                      # tokens, output width, inner length; N and K multiples of 32, M any
DERIVED = {}


# ---------------------------------------------------------------- 1. blocks
def layout_x(X, rows) -> "x_tiles":
    """Rearrange this range of tokens of X (K float16 per row) into the left matrix of the matrix engine, tiles in row-major order.  Pad
    with zeros when the row count is not a multiple of the tile.  The raw rows of the whole range do not fit on chip, so every thread fetches
    from DDR and rearranges as it goes, 2 rows at a time: each thread has two on-chip scratch buffers of 2 rows and uses them in turn, one is
    rearranged while the next pair is copied into the other."""


def fetch_w(Wp, cols) -> "w_tiles":
    """Copy the part of the weights for this range of output columns from DDR to on-chip memory.  Wp is already in the tile format of the
    right matrix of the matrix engine (float16); this part is contiguous in DDR; format unchanged."""


def multiply(x_tiles, w_tiles, rows, cols) -> "acc":
    """Compute this block of X W^T over the whole inner length K.  The result is float16 tiles, one row per token, one column per output
    column."""


def store_y(acc, rows, cols) -> "Y":
    """Convert this block of the result from float16 tiles to plain float32 rows and write them straight to the output tensor in DDR from the
    threads, without an on-chip stage.  2 rows at a time."""


# ---------------------------------------------------------------- 2. the serial program
@kernel
def gemm_prefill(X: "float16[M, K]", Wp: "float16[N, K], packed into tiles", Y: "float32[M, N]"):
    for rows in tiles(M, "BR"):
        x_tiles = layout_x(X, rows)
        for cols in tiles(N, "BC"):
            w_tiles = fetch_w(Wp, cols)
            acc = multiply(x_tiles, w_tiles, rows, cols)
            Y = store_y(acc, rows, cols)


# ---------------------------------------------------------------- 3. structure notes, for the analysis and the solver only
# The inner loop is one pipeline; it drains at the end of every range of tokens.
STREAM = True
# Buffers with a fixed number of slots; the solver chooses the others, at most MAX_SLOTS.
FIXED_SLOTS = {"x_tiles": 1}
MAX_SLOTS = 3
AHEAD = []
# The order of the rows is chosen by the solver.  The first row starts first.
STEPS = [["fetch_w"], ["layout_x"], ["multiply"], ["store_y"]]
CLEAR_ON_SHORT = []
# The set of calibration coefficients to use; the shapes to solve for.
COEFFICIENTS = "gemm"
SHAPES = [[512, 2048, 2048], [960, 2048, 2048], [256, 4096, 4096], [960, 4096, 4096], [2048, 4096, 4096]]


# ---------------------------------------------------------------- 4. equations of the vector blocks
# the activation rows of one task (2 rows of the staging buffer) -> matrix-engine activation tiles
i = rows("2", multiple=2)
j = cols("K", multiple=64)


@block(names=dict(x="src", y="dst"))
def gp_act(x: Row[f16]):
    y = x                       >> Tile[f16].pad(rows=None)


# the float16 accumulator tiles of one chunk -> float32 rows of the output stage
i = rows()
j = cols("cols", multiple=32)


@block(names=dict(x="src", y="dst"))
def gp_stage(x: Tile[f16]):
    y = x                       >> Row[f32]
