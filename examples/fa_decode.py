"""FlashAttention decode (one query token, grouped K/V heads), the matrix-engine form: the whole operator in one file.

1. the serial program: the coordinator runs the loops; every vector block inside is spread over the 6 workers.  One item = one block of BC
   K/V rows of one K/V head; the ring solver (tw_llm/steps/ring.py) chooses BC and the K / V ring (slots, how far ahead to fetch);
2. one line per block that is not a vector block with equations;
3. the equations of the vector blocks (tw_front @block).

The cost model (prices, shapes, on-chip bytes): tw_llm/steps/schedules/fa_decode.py.
"""
from __future__ import annotations

from lang import Row, Tile, Vec, absent, block, cols, f16, f32, rows  # noqa: F401
from serial_lang import each, items, kernel, matrix, transfer  # noqa: F401


# ---------------------------------------------------------------- 1. the serial program
@kernel
def fa_decode(Q, K, V, mask, output):
    for kh in each(KVH):
        for blk in items(KV, "BC"):
            k_raw, v_raw, m = fetch_kv(K, V, mask)
            v_tiles = layout_v(v_raw)
            k_t = tr_kn(k_raw)
            scores = hmx_qk(Q, k_t)
            cs, pm = fad_max(scores, m)                      # per worker, on its columns
            mrow, maxima, sums, fac = csm_max(pm, maxima, sums)
            p, ps = fad_exp(cs, mrow)
            sums = csm_sum(ps, sums)
            acc = hmx_pv(p, v_tiles, fac, acc)
        output = fad_norm(acc, sums)                         # after the last block of a head: the normalised output rows


# ---------------------------------------------------------------- 2. blocks
fetch_kv = transfer()
hmx_qk   = matrix()
hmx_pv   = matrix()


# ---------------------------------------------------------------- 3. equations
# the column-parallel softmax of one K/V block, called by each worker on its 64-column chunks
i = rows()
j = cols("kv_cols", pad_to="width", multiple=64)


@block
def fad_max(scores: Tile[f16], mask: Row[f16, 0] = absent(0)):
    s  = where(mask > -16, scores + mask * log2e, -inf)
    cs = s                     >> Row[f16].pad(rows="any")
    pm = max_j(s)              >> Vec[f16]


@block(le=[("cs", "m")])
def fad_exp(cs: Row[f16], m: Vec[f16]):
    p  = exp2(cs - m)          >> Tile[f16].pad(rows="kept", cols=0)
    ps = sum_j(p)              >> Vec[f32]


# the merges of the per-worker partials on the main thread (rows = the workers, columns = the query rows of the K/V head)
i = rows("nw", multiple=1)
j = cols(64)


@block(names=dict(pm="pmax", m="maxima", mc="maxima", S="sums", S2="sums", f="fac"), order="pm m mrow S f")
def csm_max(pm: Row[f16], m: Row[f32, None], S: Row[f32, None]):
    rm   = max_i(pm)
    mrow = max(rm, half(m))     >> Row[f16, None]
    mc   = max(m, rm)           >> Row[f32, None]
    f    = exp2(half(m - mc))   >> Row[f16, None]
    S2   = S * f                >> Row[f32, None]


@block(names=dict(ps="psum", S="sums", S2="sums"))
def csm_sum(ps: Row[f32], S: Row[f32, None]):
    S2 = S + sum_i(ps)          >> Row[f32, None]


# the normalising store of one K/V head
i = rows()
j = cols(128)


@block
def fad_norm(a: Tile[f16], s: Vec[f32]):
    y = where(s > 0, a / s, 0) >> Row[f32]


# V rows -> matrix-engine tiles
i = rows("kv_rows")


@block(name="prepare_v", names=dict(x="v_raw", y="v_tiles"))
def layout_v(x: Row[f16]):
    y = x >> Tile[f16].pad(rows=0).layout("layout")


# K rows -> K^T tiles
i = rows("128", multiple=32)
j = cols("kv_rows", multiple=32)


@block(names=dict(x="k_raw", y="k_t"))
def tr_kn(x: Row[f16].T):
    y = x                       >> Tile[f16].pad(rows=None)
