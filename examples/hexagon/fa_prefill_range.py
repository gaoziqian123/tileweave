# FlashAttention prefill with a mask, over the range of K/V the mask leaves open only: output = softmax(Q K^T / sqrt(D) + mask) V for
# every query head; the G = H / KVH query heads of one K/V head share its K and V.
from __future__ import annotations

from lang import Diag, Row, State, Tile, Vec, block, cols, f16, f32, main, matrix, rows, transfer, vector  # noqa: F401
from serial_lang import each, kernel, steps  # noqa: F401

SHAPE = ["S", "H", "KVH"]                    # sequence length, query heads, K/V heads
DERIVED = {"G": "H // KVH", "D": "128"}      # query heads per K/V head; head dimension


# ---------------------------------------------------------------- the serial program
@kernel
def fa_prefill(Q: "float16[H, S, D]", K: "float16[KVH, S, D]", V: "float16[KVH, S, D]", mask: "float16[S, S]",
               output: "float32[H, S, D]"):
    for q_rows in steps(S, "BR"):
        mask_rows = fetch_mask(mask, q_rows)
        kv_range = find_range(mask_rows, q_rows)
        for h in each(KVH):
            q_raw = fetch_q(Q, h, q_rows)
            q_tiles = layout_q(q_raw, q_rows)
            maxima, sums, acc = -10000, 0, 0
            for kv_rows in steps(S, "BC", within="kv_range", grid=64):     # [start, end) of kv_range, rounded out to 64
                k_raw = fetch_k(K, h, kv_rows)
                v_raw = fetch_v(V, h, kv_rows)
                k_tiles = layout_k(k_raw, kv_rows)
                scores = multiply_qk(q_tiles, k_tiles, q_rows, kv_rows)
                v_tiles = layout_v(v_raw, kv_rows)
                probs, rescale, maxima, sums = softmax(scores, mask_rows[:, kv_rows], maxima, sums, q_rows, kv_rows)
                acc = multiply_pv(probs, rescale, v_tiles, acc, q_rows, kv_rows)
            inverse = invert_sums(sums, q_rows)
            out_tiles = normalize(inverse, acc, q_rows)
            out_stage = convert_out(out_tiles, q_rows)
            output = write_out(out_stage, h, q_rows)


# ---------------------------------------------------------------- the blocks
@transfer
def fetch_mask(mask, q_rows):
    mask_rows = mask[q_rows, :]


# 1 for a column that some row does not mask (written for one group of 64 columns)
i = rows("q_rows")
j = cols(64)


@block
def kv_used(m: Row[f16]):
    u = where(max_i(m) > -16, 1, 0) >> Row[f16, None]


@main
def find_range(mask_rows, q_rows):
    used = kv_used(mask_rows)
    end = max_j(where(used > 0, j + 1, 0))                     # behind the last used column j; 0 when no column is used
    kv_range = min_j(where(used > 0, j, end)), end             # from the first used column on; (0, 0) when no column is used


@transfer
def fetch_q(Q, h, q_rows):
    q_raw = Q[h * G:(h + 1) * G, q_rows]


# Q rows -> matrix-engine tiles, the rows of the G heads of one token next to each other
i = rows("q_rows * G")
j = cols(128)


@block
def layout_q(x: Row[f16, i % G, i // G]):
    y = x                       >> Tile[f16]


@transfer
def fetch_k(K, h, kv_rows):
    k_raw = K[h, kv_rows]


@transfer
def fetch_v(V, h, kv_rows):
    v_raw = V[h, kv_rows]


@vector
def layout_k(k_raw, kv_rows):
    k_tiles = tr_kn(k_raw)


# K rows -> K^T tiles
i = rows(128)
j = cols("kv_rows")


@block
def tr_kn(x: Row[f16].T):
    y = x                       >> Tile[f16]


@matrix
def multiply_qk(q_tiles, k_tiles, q_rows, kv_rows):
    scores = q_tiles @ k_tiles * (log2e / sqrt(D))


# V rows -> matrix-engine tiles
i = rows("kv_rows")
j = cols(128)


@block
def layout_v(x: Row[f16]):
    y = x                       >> Tile[f16]


# online softmax of one K/V block (powers of 2: the scores carry log2 e)
i = rows()
j = cols("kv_rows")


@block
def softmax(scores: Tile[f16],
            mask:   Row[f16, i // G],
            m:      State[Vec[f32]] = -10000.,
            S:      State[Vec[f32]] = 0.):
    s  = where(mask > -16, scores + mask * log2e, -inf)
    m2 = max(m, max_j(s))
    p  = exp2(s - m2)           >> Tile[f16]
    r  = exp2(m - m2)           >> Diag[f16]
    S  = S * r + sum_j(p)
    m  = m2


@matrix
def multiply_pv(probs, rescale, v_tiles, acc, q_rows, kv_rows):
    acc = rescale @ acc + probs @ v_tiles


# 1 / sums as a diagonal matrix
i = rows()


@block
def invert_sums(s: Vec[f32]):
    y = 1 / s                   >> Diag[f16]


@matrix
def normalize(inverse, acc, q_rows):
    out_tiles = inverse @ acc


# output tiles -> float32 rows in the order of the output (head, then token)
i = rows("q_rows * G")
j = cols(128)


@block
def convert_out(x: Tile[f16]):
    y = x                       >> Row[f32, i % G, i // G]


@transfer
def write_out(out_stage, h, q_rows):
    output[h * G:(h + 1) * G, q_rows] = out_stage
