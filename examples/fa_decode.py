# FlashAttention decode, matrix-engine form: output = softmax(q K^T / sqrt(128) + mask) V for the query heads of every K/V head, K/V in
# blocks of BC rows; the columns of a block are cut into parts, every part has its own maxima and sums, and csm_max / csm_sum merge them.
from __future__ import annotations

from lang import Diag, Row, Tile, Vec, block, cols, f16, f32, matrix, rows, transfer  # noqa: F401
from serial_lang import each, kernel, steps  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def fa_decode(Q, K, V, mask, output):
    for kh in each(KVH):
        maxima, sums, acc = -10000, 0, 0
        for blk in steps(KV, "BC"):
            k_raw, v_raw, m = fetch_kv(K, V, mask)
            v_tiles = layout_v(v_raw)
            k_t = tr_kn(k_raw)
            scores = multiply_qk(Q, k_t)
            cs, pm = fad_max(scores, m)
            mrow, maxima, fac, sums = csm_max(pm, maxima, sums)
            p, ps = fad_exp(cs, mrow)
            sums = csm_sum(ps, sums)
            rescale = fac_diag(fac)
            acc = multiply_pv(p, v_tiles, rescale, acc)
        output = fad_norm(acc, sums)


# ---------------------------------------------------------------- the blocks
@transfer
def fetch_kv(K, V, mask):
    k_raw, v_raw, m = K[kh, blk], V[kh, blk], mask[blk]


# V rows -> matrix-engine tiles
i = rows("kv_rows")
j = cols(128)


@block
def layout_v(x: Row[f16]):
    y = x                       >> Tile[f16]


# K rows -> K^T tiles
i = rows(128)
j = cols("kv_rows")


@block
def tr_kn(x: Row[f16].T):
    y = x                       >> Tile[f16]


@matrix
def multiply_qk(Q, k_t):
    scores = Q[kh * G:(kh + 1) * G] @ k_t * (log2e / sqrt(128))          # the G = H / KVH query heads of K/V head kh


# column softmax of one K/V block, per part
i = rows()
j = cols("kv_cols")


@block
def fad_max(scores: Tile[f16], mask: Row[f16, 0]):
    s  = where(mask > -16, scores + mask * log2e, -inf)
    cs = s                     >> Row[f16]
    pm = max_j(s)              >> Vec[f16]


# merges of the parts (rows = the parts, columns = the query rows of the K/V head)
i = rows("nw")
j = cols(64)


@block
def csm_max(pm: Row[f16], m: Row[f32, None], S: Row[f32, None]):
    rm   = max_i(pm)
    mrow = max(rm, f16(m))      >> Row[f16, None]
    mc   = max(m, rm)           >> Row[f32, None]
    f    = exp2(f16(m - mc))    >> Row[f16, None]
    S2   = S * f                >> Row[f32, None]


i = rows()
j = cols("kv_cols")


@block
def fad_exp(cs: Row[f16], m: Vec[f16]):
    p  = exp2(cs - m)          >> Tile[f16]
    ps = sum_j(p)              >> Vec[f32]


i = rows("nw")
j = cols(64)


@block
def csm_sum(ps: Row[f32], S: Row[f32, None]):
    S2 = S + sum_i(ps)          >> Row[f32, None]


# the factors as a diagonal matrix
i = rows()


@block
def fac_diag(f: Vec[f16]):
    y = f                       >> Diag[f16]


@matrix
def multiply_pv(p, v_tiles, rescale, acc):
    acc = rescale @ acc + p @ v_tiles


# normalising store of one K/V head
i = rows()
j = cols(128)


@block
def fad_norm(a: Tile[f16], s: Vec[f32]):
    y = where(s > 0, a / s, 0) >> Row[f32]
