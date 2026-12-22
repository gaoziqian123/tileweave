# FlashAttention prefill with a mask, over the range of K/V the mask leaves open only: output = softmax(Q K^T / sqrt(D) + mask) V for
# every query head; the G = H / KVH query heads of one K/V head share its K and V.
from __future__ import annotations

from lang import Diag, Row, State, Tile, Vec, absent, block, cols, f16, f32, fact, main, matrix, rows, transfer, vector  # noqa: F401
from serial_lang import each, kernel, tiles  # noqa: F401

SHAPE = ["S", "H", "KVH"]                    # sequence length, query heads, K/V heads
DERIVED = {"G": "H // KVH", "D": "128"}      # query heads per K/V head; head dimension


# ---------------------------------------------------------------- the serial program
@kernel
def fa_prefill(Q: "float16[H, S, D]", K: "float16[KVH, S, D]", V: "float16[KVH, S, D]", mask: "float16[S, S]",
               output: "float32[H, S, D]"):
    for q_rows in tiles(S, "BR"):
        mask_rows = fetch_mask(mask, q_rows)
        kv_range = find_range(mask_rows, q_rows)
        for h in each(KVH):
            q_raw = fetch_q(Q, h, q_rows)
            q_tiles = layout_q(q_raw, q_rows)
            maxima = sums = acc = None
            for kv_rows in tiles(S, "BC", within="kv_range", grid=64):     # [start, end) of kv_range, rounded out to 64
                k_raw = fetch_k(K, h, kv_rows)
                v_raw = fetch_v(V, h, kv_rows)
                k_tiles = layout_k(k_raw, kv_rows)
                scores = multiply_qk(q_tiles, k_tiles, q_rows, kv_rows)
                v_tiles = layout_v(v_raw, kv_rows)
                probs, rescale, maxima, sums = softmax(scores, mask_rows, maxima, sums, q_rows, kv_rows)
                acc = multiply_pv(probs, rescale, v_tiles, acc, q_rows, kv_rows)
            inverse = invert_sums(sums, q_rows)
            out_tiles = normalize(inverse, acc, q_rows)
            out_stage = convert_out(out_tiles, q_rows)
            output = write_out(out_stage, h, q_rows)


# ---------------------------------------------------------------- the blocks
gqa = fact(2)                      # query heads per K/V head: a multiple of 2


@transfer
def fetch_mask(mask, q_rows):
    mask_rows = mask[q_rows, :]


@main
def find_range(mask_rows, q_rows):
    kv_range = column_range(mask_rows > -16)       # [start, end) holding every unmasked column; (0, 0) when none


@transfer
def fetch_q(Q, h, q_rows):
    q_raw = Q[h * G:(h + 1) * G, q_rows]


# Q rows -> matrix-engine tiles, the rows of the G heads of one token next to each other
i = rows("q_rows * gqa", multiple=2)
j = cols(128)


@block(name="prepare_q", names=dict(x="raw", y="packed"))
def layout_q(x: Row[f16, i % gqa, i // gqa]):
    y = x >> Tile[f16].layout("layout")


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
i = rows("128", multiple=32)
j = cols("kv_rows", multiple=32)


@block(names=dict(x="k_raw", y="k_t"))
def tr_kn(x: Row[f16].T):
    y = x                       >> Tile[f16].pad(rows=None)


@matrix
def multiply_qk(q_tiles, k_tiles, q_rows, kv_rows):
    scores = q_tiles @ k_tiles * (log2e / sqrt(D))


# V rows -> matrix-engine tiles
i = rows("kv_rows")
j = cols(128)


@block(name="prepare_v", names=dict(x="v_raw", y="v_tiles"))
def layout_v(x: Row[f16]):
    y = x >> Tile[f16].pad(rows=0).layout("layout")


# online softmax of one K/V block (powers of 2: the scores carry log2 e)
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


@matrix
def multiply_pv(probs, rescale, v_tiles, acc, q_rows, kv_rows):
    acc = rescale @ acc + probs @ v_tiles          # the first K/V block: probs @ v_tiles


@main
def invert_sums(sums, q_rows):
    inverse = diag(1 / sums)


@matrix
def normalize(inverse, acc, q_rows):
    out_tiles = inverse @ acc


# output tiles -> float32 rows in the order of the output (head, then token)
i = rows("tokens * gqa", multiple=2)
j = cols(128)


@block(name="store_output", names=dict(x="src", y="dst"))
def convert_out(x: Tile[f16]):
    y = x >> Row[f32, i % gqa, i // gqa]


@transfer
def write_out(out_stage, h, q_rows):
    output[h * G:(h + 1) * G, q_rows] = out_stage
