"""Mamba2 SSD prefill (chunks of 64 tokens): the whole operator in one file.

1. the serial program: per window of chunks, the window blocks prepare what every item of the window reads; then one item = (chunk c, a
   group of heads, one head per worker) runs A -> H -> B.  The state of a head is carried to the next chunk (prev()).  The lag solver
   (tw_llm/steps/lag.py) places block b of item i at step i + off[b], chooses slots, heads per worker and the window, and checks every
   read / write against that order;
2. one line per block (vector: one worker per head; matrix: all heads of the item on the matrix engine);
3. one line per on-chip buffer: "slot" (one per item in flight), "head" (carried per head), "window" (written once per window);
4. the equations of the vector blocks whose code is derived (tw_front @block).

The cost model (prices, shapes, plans, the code of a plan): tw_llm/steps/schedules/mamba2_prefill.py.
"""
from __future__ import annotations

from lang import Row, Tile, Vec, block, cols, f16, f32, rows  # noqa: F401
from serial_lang import buffer, chunks, heads, kernel, matrix, prev, transfer, vector, windows  # noqa: F401


# ---------------------------------------------------------------- 1. the serial program
@kernel
def mamba2_prefill(X, DT, A_log, Bm, Cm, S0, S1, Y):
    for w in windows(T):
        ct, btt = prep_group(Bm, Cm)               # B, C rows of each (chunk, group) -> C tiles, B^T tiles (row_tile16, row_half, tr_kn)
        cumT, dtsT = prep_scalars(DT, A_log)       # dt_s = softplus(dt + bias), cum = cumsum(dt_s A) (m_prep, tr_rr32)
        cbt = cb(ct, btt)                          # CB = C B^T per (chunk, group)
        cb32 = unpack(cbt)                         # CB tiles -> float32 (gp_stage)
        for c in chunks(T, 64):
            for hg in heads(n_heads):
                # fetch x; M tiles (the L recurrence), x tiles (m_x), S^T tiles (row_tile16); chunk 0: fetch S0, transpose it (tr_rr32)
                mt, xct, xwct, sct = A(X, S0, cb32, cumT, dtsT, prev(state))
                ydt, yot, dst = H(mt, xct, sct, xwct, ct, btt)          # y_diag = M x, y_off = C S^T, dS = B^T X~
                # y = y_diag + e^cum y_off (m_y), store y;  S = S e^cum_end + dS (m_s);  last chunk: transpose the state, store S1 (tr_rr32)
                Y, S1, state = B(ydt, yot, dst, cumT, prev(state))


# ---------------------------------------------------------------- 2. blocks
prep_group   = vector()
prep_scalars = vector()
cb           = matrix()
unpack       = vector()
A = vector(source="phase_a (v2 kernel.py:262-307 + derived m_x, row_tile16, tr_rr32; m_rec hand)")
H = matrix(source="job_h (v2 kernel.py:395-401, hmx_product)")
B = vector(source="phase_b (v2 kernel.py:310-366 + derived m_y, m_s, tr_rr32)")


# ---------------------------------------------------------------- 3. on-chip buffers
mt    = buffer("slot")
xct   = buffer("slot")
xwct  = buffer("slot")
sct   = buffer("slot")
ydt   = buffer("slot")
yot   = buffer("slot")
dst   = buffer("slot")
state = buffer("head")
cb32  = buffer("window")
cumT  = buffer("window")
dtsT  = buffer("window")
ct    = buffer("window")
btt   = buffer("window")


# ---------------------------------------------------------------- 4. equations of the vector blocks
# prep_scalars, per chunk, all heads (columns = heads, padded to hp): dt_s = softplus(dt + bias) (x above 20 stays x), cum = cumsum_t(dt_s A)
# in place; softplus written exactly as log1p(e^v) = log(u) e^v / (u - 1), u = 1 + e^v (e^v when u rounds to 1)
i = rows("64", multiple=64)
j = cols("hp", multiple=32)


@block(names=dict(dt="raw", bias="hv", a="hv", cum="raw"))
def m_prep(dt: Row[f32], bias: Row[f32, 1], a: Row[f32, 0]):
    v   = dt + bias
    x   = exp(v)
    u   = 1 + x
    dts = where(v > 20, v, where(u - 1 > 0, log(u) * x / (u - 1), x)) >> Row[f32]
    cum = cumsum_i(dts * a)     >> Row[f32]


# A: x tiles X = x and X~ = x w (w = dt_s e^{cum_end - cum_s} per row s), both as weight tiles
j = cols(64)


@block
def m_x(x: Row[f32], w: Vec[f32]):
    xc = x                      >> Tile[f16].pad(rows=None)
    xw = x * w                  >> Tile[f16].pad(rows=None)


# B: y = y_diag + y_off e^{cum_l}
@block
def m_y(a: Tile[f16], c: Tile[f16], e: Vec[f32]):
    y = a + c * e               >> Row[f32]


# B: S = S e^{cum_end} + dS
i = rows("128", multiple=128)


@block(names=dict(y="S"))
def m_s(S: Row[f32], d: Vec[f32, 0], e: Tile[f16]):
    y = S * d + e               >> Row[f32]


# prep_group / A: float32 rows -> float16 tiles (C activation tiles, S^T weight tiles)
i = rows(multiple=2)
j = cols("width", multiple=64)


@block(names=dict(x="src", y="dst"))
def row_tile16(x: Row[f32]):
    y = x                       >> Tile[f16].pad(rows=None)


# prep_group: B -> float16 rows
i = rows()
j = cols(128)


@block(names=dict(x="src", y="dst"))
def row_half(x: Row[f32]):
    y = x                       >> Row[f16]


# unpack: CB tiles -> float32 rows
j = cols("cols", multiple=32)


@block(names=dict(x="src", y="dst"))
def gp_stage(x: Tile[f16]):
    y = x                       >> Row[f32]


# transposes: B rows -> B^T tiles; a float16 / float32 row buffer -> its transpose (b16; the state s32 <-> state)
i = rows("128", multiple=32)
j = cols("kv_rows", multiple=32)


@block(names=dict(x="k_raw", y="k_t"))
def tr_kn(x: Row[f16].T):
    y = x                       >> Tile[f16].pad(rows=None)


i = rows("C", multiple=32)
j = cols("R", multiple=32)


@block(names=dict(x="src", y="dst"))
def tr_rr16(x: Row[f16].T):
    y = x                       >> Row[f16]


@block(names=dict(x="src", y="dst"))
def tr_rr32(x: Row[f32].T):
    y = x                       >> Row[f32]
