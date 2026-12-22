"""KDA prefill (Kimi delta attention, chunks of 64 tokens): the whole operator in one file.

1. the serial program: one item = (chunk c, a group of up to six heads, one head per worker); every item runs the same chain of blocks.
   The state of a head is carried to the next chunk: item i + P (the same heads, next chunk) reads what item i wrote (prev()).
   The lag solver (tw_llm/steps/lag.py) places block b of item i at step R i + off[b] and checks every read / write against that order;
2. one line per block (vector: one worker per head of the item; matrix: all heads of the item on the matrix engine);
3. one line per on-chip buffer: "slot" (one per item in flight) or "head" (carried per head to the next chunk);
4. the equations of the vector blocks whose code is derived (tw_front @block).

The cost model (prices, shapes, plans, the code of a plan): tw_llm/steps/schedules/kda_prefill.py.
"""
from __future__ import annotations

from lang import Row, Tile, Vec, block, cols, f16, f32, rows  # noqa: F401
from serial_lang import buffer, chunks, heads, kernel, matrix, prev, vector  # noqa: F401


# ---------------------------------------------------------------- 1. the serial program
@kernel
def kda_prefill(Q, K, V, G, Beta, S0, S1, O):
    for c in chunks(T, 64):
        for hg in heads(n_heads):
            # fetch q k v g beta; G = cumsum g (kda_g); gated operands (kda_a, kda_l, kda_rk); packing; diagonal blocks
            v, g, beta, qg_t, bkg_t, kd_ct, lq_t, lk_t, rk_ct, aqk_t, t_t, negt11_t = A(Q, K, V, G, Beta)
            # P = bkg S^T, O_inter = qg S^T, A_qk / A_kk off-diagonal, T_10
            p_t, ointer_t, aqk_t, akk10_t, x_t, t_t = H1(bkg_t, qg_t, prev(scol), lq_t, rk_ct, lk_t, t_t, negt11_t, aqk_t)
            r_ct = B(p_t, beta, v)                                  # R = beta v - P (kda_r)
            vnew_t = H2(t_t, r_ct)                                  # v_new = T R
            vnew_ct, vnewt_t = C(vnew_t)                            # v_new -> weight tiles, v_new^T (tr_kn)
            ointra_t, ds_t = H3(aqk_t, vnew_ct, vnewt_t, kd_ct)     # O_intra = A_qk v_new, dS = v_new^T kd
            # O = s (O_inter + O_intra), store O (kda_o); S = S e^G_C + dS (kda_s); S^T tiles for the next chunk (row_half, tr_kn)
            O, s, scol = D(ointer_t, ointra_t, g, ds_t, prev(s))


# ---------------------------------------------------------------- 2. blocks
A  = vector()
H1 = matrix()
B  = vector()
H2 = matrix()
C  = vector()
H3 = matrix()
D  = vector()


# ---------------------------------------------------------------- 3. on-chip buffers
v        = buffer("slot")
g        = buffer("slot")
beta     = buffer("slot")
qg_t     = buffer("slot")
bkg_t    = buffer("slot")
kd_ct    = buffer("slot")
lq_t     = buffer("slot")
lk_t     = buffer("slot")
rk_ct    = buffer("slot")
aqk_t    = buffer("slot")
t_t      = buffer("slot")
akk10_t  = buffer("slot")
x_t      = buffer("slot")
negt11_t = buffer("slot")
p_t      = buffer("slot")
ointer_t = buffer("slot")
r_ct     = buffer("slot")
vnew_t   = buffer("slot")
vnew_ct  = buffer("slot")
vnewt_t  = buffer("slot")
ointra_t = buffer("slot")
ds_t     = buffer("slot")
s        = buffer("head")
scol     = buffer("head")


# ---------------------------------------------------------------- 4. equations of the vector blocks, per head and 64-token chunk
# A: G = cumsum_t g (in place)
i = rows("64", multiple=64)
j = cols(128)


@block(names=dict(x="gt", y="gt"))
def kda_g(x: Row[f32]):
    y = cumsum_i(x)             >> Row[f32]


# A: qg = q e^max(G, -20), bkg = beta (k e^max(G, -20)), kd = k e^max(G_63 - G, -20)
@block(names=dict(g="gt", gc="gt", b="beta"))
def kda_a(g: Row[f32], gc: Row[f32, 63], q: Row[f32], k: Row[f32], b: Vec[f32]):
    eg  = exp(max(g, -20))
    qg  = q * eg                >> Tile[f16].pad(rows=None)
    bkg = b * (k * eg)          >> Tile[f16].pad(rows=None)
    kd  = k * exp(max(gc - g, -20)) >> Row[f16]


# A, rows 32..63: lq = q f, lk = beta (k f), f = e^max(G - G_32, -20)
i = rows("32", multiple=32)


@block(names=dict(x="gt", gr="gt", b="beta"))
def kda_l(x: Row[f32, i + 32], gr: Row[f32, 32], q: Row[f32, i + 32], k: Row[f32, i + 32], b: Vec[f32, i + 32]):
    f  = exp(max(x - gr, -20))
    lq = q * f                  >> Tile[f16].pad(rows=None)
    lk = b * (k * f)            >> Tile[f16].pad(rows=None)


# A, rows 0..31: rk = k e^max(G_32 - G, -20)
@block(names=dict(g="gt", gr="gt", y="rk"))
def kda_rk(g: Row[f32], gr: Row[f32, 32], k: Row[f32]):
    y = k * exp(max(gr - g, -20)) >> Row[f16]


# B: R = beta v - P (P = the matrix-engine tile bkg S^T), as weight tiles
i = rows("64", multiple=64)


@block(names=dict(p="pin"))
def kda_r(p: Tile[f16], b: Vec[f32], v: Row[f32]):
    y = b * v - p               >> Tile[f16].pad(rows=None)


# D: O = s (O_inter + O_intra)
@block
def kda_o(a: Tile[f16], c: Tile[f16], s: Vec[f32, 0]):
    y = a * s + c * s           >> Row[f32]


# A / C: float16 rows -> weight tiles (kd16 -> kd_ct, vnew16 -> vnew_ct)
@block(names=dict(x="src", y="dst"))
def kda_ct(x: Row[f16]):
    y = x                       >> Tile[f16].pad(rows=None)


# C: vnew_t -> float16 rows
@block(names=dict(x="src", y="dst"))
def kda_vr(x: Tile[f16]):
    y = x                       >> Row[f16]


# D: S = S e^{max(G_C, -87)} + dS (the decay row computed by the kernel)
i = rows("128", multiple=128)


@block(names=dict(y="S"))
def kda_s(S: Row[f32], d: Row[f32, None], e: Tile[f16]):
    y = S * d + e               >> Row[f32]


# D: the float32 -> float16 copy of S
i = rows()


@block(names=dict(x="src", y="dst"))
def row_half(x: Row[f32]):
    y = x                       >> Row[f16]


# transposes: K rows -> K^T tiles; a float16 row buffer -> its transpose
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
