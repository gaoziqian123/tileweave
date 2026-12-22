"""FlashAttention prefill with a mask: the whole operator in one file.

1. the blocks of the serial program: a function with a docstring is one block; its parameters are what it reads, the names after -> what it
   writes, the docstring is its description (the prompt when an LLM fills the block's code);
2. the serial program (@kernel): run block by block in the written order, it gives the correct result;
     for x in tiles(length, "size"): cut into pieces, x = the actual length of one piece (the last may be short); the size is chosen by the solver
     for x in each(n): one by one
     a parameter and a result with the same name: a state updated in place; `= None`: the state starts again here
3. notes on the structure for the solver;
4. the equations of the vector blocks whose code can be derived (tw_front @block).  A block that has both a description (1) and equations (4)
   is the same block written two ways: the LLM path fills it from the description, the derivation renders it from the equations.

The program is parsed (tw_llm/common.py parse), never run.  Pipeline: tw_llm/pipeline.py fa (block records -> library -> solver -> kernel).
Variants: examples/fa_prefill_nomask.py (no mask), examples/fa_prefill_range.py (only the unmasked range of K/V).
"""
from __future__ import annotations

from lang import Diag, Row, State, Tile, Vec, absent, block, cols, f16, f32, fact, rows, scalar  # noqa: F401
from serial_lang import each, kernel, tiles  # noqa: F401

SHAPE = ["S", "H", "KVH"]                    # sequence length, query heads, K/V heads
DERIVED = {"G": "H // KVH", "D": "128"}      # query heads per K/V head; head dimension


# ---------------------------------------------------------------- 1. blocks
def fetch_q(Q, h, q_rows) -> "q_raw":
    """Copy Q of the group of query heads of K/V head h, for this range of tokens, from DDR to on-chip memory, format unchanged."""


def layout_q(q_raw, q_rows) -> "q_tiles":
    """Rearrange Q into the left matrix of the matrix engine.  Rows ordered by token, then by head within the group: the rows of the heads
    of one token are next to each other.  Tiles in row-major order.  Pad when the row count is not a multiple of the tile."""


def fetch_k(K, h, kv_rows) -> "k_raw":
    """Copy K of head h for this range of tokens from DDR to on-chip memory, format unchanged."""


def fetch_v(V, h, kv_rows) -> "v_raw":
    """Copy V of head h for this range of tokens from DDR to on-chip memory, format unchanged."""


def fetch_mask(mask, q_rows, kv_rows) -> "mask_block":
    """Copy the rectangle of the mask for this range of query tokens and this range of K/V tokens from DDR to on-chip memory.  The mask is
    shared by all heads, one row per token."""


def layout_k(k_raw, kv_rows) -> "k_tiles":
    """Transpose K and rearrange it into tiles, the right matrix of Q K^T.  Pad the last block with zeros when it is not full."""


def multiply_qk(q_tiles, k_tiles, q_rows, kv_rows) -> "scores":
    """Compute Q K^T, scaled by log2(e) / sqrt(D), log2(e) = 1.4426950408889634; log2(e) because the softmax below takes powers of 2.
    One row of the result per (token, head), one column per K/V token."""


def layout_v(v_raw, kv_rows) -> "v_tiles":
    """Rearrange V into tiles, the right matrix of P V, not transposed, tiles in column-major order.  Pad the last block with zeros when it
    is not full."""


def softmax(scores, mask_block, maxima, sums, q_rows, kv_rows) -> "probs, rescale, maxima, sums":
    """Online softmax: K/V comes block by block; every row keeps the largest value so far (maxima) and the sum of the exponentials (sums),
    both float32.  For this block of scores: add the mask, take the row maximum and the larger of it and the old maxima, subtract it and
    take the exponential: probs (same format as scores).  When the maximum grows the earlier sum is multiplied by a rescale factor; update
    maxima and sums.  The rescale factor of every row goes to rescale, a diagonal matrix of which only the diagonal tiles are stored, for the
    next step on the matrix engine.  Each thread handles 4 rows at a time and needs its own float16 scratch: first the 4 masked rows of
    scores, the whole K/V block padded to 128 elements, read back for the exponentials once the maximum is known."""


def multiply_pv(probs, rescale, v_tiles, acc, q_rows, kv_rows) -> "acc":
    """Update the accumulated result of this head: acc = rescale acc + probs V.  The first block of a head has no old acc: only probs V.
    Tiles in column-major order."""


def invert_sums(sums, q_rows) -> "inverse":
    """After all K/V blocks: the reciprocal of sums of every row, as a diagonal matrix of which only the diagonal tiles are stored."""


def normalize(inverse, acc, q_rows) -> "out_tiles":
    """Compute inverse acc, the final result of this head, tiles in row-major order."""


def convert_out(out_tiles, q_rows) -> "out_stage":
    """Convert the result from float16 tiles to plain float32 rows on chip, in the order of the output tensor (head, then token).  The heads
    of one token are handled by the same thread."""


def write_out(out_stage, h, q_rows) -> "output":
    """Write the converted result from on-chip memory to the output tensor in DDR."""


# ---------------------------------------------------------------- 2. the serial program
@kernel
def fa_prefill(Q: "float16[H, S, D]", K: "float16[KVH, S, D]", V: "float16[KVH, S, D]", mask: "float16[S, S]",
               output: "float32[H, S, D]"):
    for q_rows in tiles(S, "BR"):
        for h in each(KVH):
            q_raw = fetch_q(Q, h, q_rows)
            q_tiles = layout_q(q_raw, q_rows)
            maxima = sums = acc = None
            for kv_rows in tiles(S, "BC"):
                k_raw = fetch_k(K, h, kv_rows)
                v_raw = fetch_v(V, h, kv_rows)
                mask_block = fetch_mask(mask, q_rows, kv_rows)
                k_tiles = layout_k(k_raw, kv_rows)
                scores = multiply_qk(q_tiles, k_tiles, q_rows, kv_rows)
                v_tiles = layout_v(v_raw, kv_rows)
                probs, rescale, maxima, sums = softmax(scores, mask_block, maxima, sums, q_rows, kv_rows)
                acc = multiply_pv(probs, rescale, v_tiles, acc, q_rows, kv_rows)
            inverse = invert_sums(sums, q_rows)
            out_tiles = normalize(inverse, acc, q_rows)
            out_stage = convert_out(out_tiles, q_rows)
            output = write_out(out_stage, h, q_rows)


# ---------------------------------------------------------------- 3. structure notes, for the analysis and the solver only
# The two inner loops (heads and K/V blocks) form one pipeline that does not stop between heads; it drains at the end of every query block.
STREAM = True
# Buffers with a fixed number of slots; the solver chooses the others.  mask_block does not depend on the head: fetched once per query block
# when the K/V blocks of one query block fit in its slots.
FIXED_SLOTS = {"q_raw": 1, "q_tiles": 2, "mask_block": 4, "maxima": 1, "sums": 1, "acc": 2, "inverse": 1, "out_tiles": 1, "out_stage": 2}
# Blocks that run one head ahead: once the Q layout of this head has read q_raw, the Q of the next head is fetched.
AHEAD = ["fetch_q"]
# Blocks in one row start right after each other with the same delay; the order of the rows is chosen by the solver.  The first row starts first.
STEPS = [["fetch_k", "fetch_v", "fetch_mask"], ["layout_q", "fetch_q", "layout_k"], ["multiply_qk"], ["layout_v"], ["softmax"],
         ["multiply_pv", "invert_sums", "normalize"], ["convert_out", "write_out"]]
# Buffers to clear before a short last query block.
CLEAR_ON_SHORT = ["probs", "q_tiles", "mask_block"]


# ---------------------------------------------------------------- 4. equations of the vector blocks
gqa = fact(2)                      # GQA group size: a multiple of 2
first_row = scalar()               # run-time offset of the first output row

# online softmax, one K/V block
i = rows()
j = cols("kv_rows", pad_to="BC", multiple=64)


@block(name="softmax_worker", names=dict(p="probabilities", r="diagonal", m="maxima", S="sums"), order="scores p m S r", temp=("scratch", 4))
def softmax(scores: Tile[f16],
            mask:   Row[f16, i // gqa] = absent(0),
            m:      State[Vec[f32]] = -10000.,
            S:      State[Vec[f32]] = 0.):
    s  = where(mask > -16, scores + mask * log2e, -inf)
    m2 = max(m, max_j(s))
    p  = exp2(s - m2)          >> Tile[f16].pad(cols=0)
    r  = exp2(m - m2)          >> Diag[f16]
    S  = S * r + sum_j(p)
    m  = m2


# layouts: Q rows (gqa heads interleaved) and V rows into matrix-engine tiles, output tiles back to rows
i = rows("q_rows * gqa", multiple=2)
j = cols(128)


@block(name="prepare_q", names=dict(x="raw", y="packed"))
def layout_q(x: Row[f16, i % gqa, i // gqa]):
    y = x >> Tile[f16].layout("layout")


i = rows("kv_rows")


@block(name="prepare_v", names=dict(x="v_raw", y="v_tiles"))
def layout_v(x: Row[f16]):
    y = x >> Tile[f16].pad(rows=0).layout("layout")


i = rows("tokens * gqa", multiple=2)


@block(name="store_output", names=dict(x="src", y="dst"))
def convert_out(x: Tile[f16]):
    y = x >> Row[f32, i % gqa, i // gqa]


# normalisation of the attention output
i = rows()
j = cols("cols", multiple=32)


@block(names=dict(a="acc", s="sums", y="output"))
def norm_out(a: Tile[f16], s: Vec[f32]):
    y = a / s >> Row[f32, first_row + i]


# K rows -> K^T tiles (the transpose of layout_k)
i = rows("128", multiple=32)
j = cols("kv_rows", multiple=32)


@block(names=dict(x="k_raw", y="k_t"))
def tr_kn(x: Row[f16].T):
    y = x                       >> Tile[f16].pad(rows=None)
