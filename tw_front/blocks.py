"""The blocks of tw_gen/problems.py in the frontend style (lang.py).  translate(softmax) == problems.P["softmax"], and so on."""
from __future__ import annotations

from lang import Diag, Row, State, Tile, Vec, absent, block, cols, f16, f32, fact, rows, scalar  # noqa: F401

gqa = fact(2)                      # GQA group size: a multiple of 2
first_row = scalar()               # run-time offset of the first output row

# FlashAttention online softmax, one KV block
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


@block(names=dict(p="probs", r="rescale", m="maxima", S="sums"), order="scores p m S r", temp=("scratch", 4))
def softmax_nomask(scores: Tile[f16], m: State[Vec[f32]] = -10000., S: State[Vec[f32]] = 0.):
    s  = scores
    m2 = max(m, max_j(s))
    p  = exp2(s - m2)          >> Tile[f16].pad(cols=0)
    r  = exp2(m - m2)          >> Diag[f16]
    S  = S * r + sum_j(p)
    m  = m2


# layouts: Q rows (gqa heads interleaved) and V rows into HMX tiles, output tiles back to rows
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


# GDN prefill (gdn_prefill_v3/kernel_m6.py, phase p3), one head and one chunk of 64 rows: v' = beta (v - k S) and the decayed q k^T
j = cols(128)


@block(names=dict(u="ks", b="beta", y="vp"))
def gdn_gate(v: Row[f32], u: Tile[f16], b: Vec[f32]):
    y = b * (v - u) >> Tile[f16]


j = cols(64)


@block(names=dict(x="qk", d="decay", y="a"))
def gdn_decay(x: Tile[f16], d: Row[f16]):
    y = x * d >> Tile[f16]


# ---------------------------------------------------------------- 2026-12-21 derive-allops
# FA decode v3 (mode 5, csm=2): column-parallel softmax of one KV block, called by each thread on its 64-column chunks; the normalising store (hnorm=1)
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


j = cols(128)


@block
def fad_norm(a: Tile[f16], s: Vec[f32]):
    y = where(s > 0, a / s, 0) >> Row[f32]


# GDN decode (one value head, one token, per thread): the state update and the output of the token
i = rows("128", multiple=128)
j = cols(128)


@block(names=dict(u="ub", y="S"))
def gdd_update(S: Row[f32], a: Vec[f32, 0], k: Vec[f32], u: Row[f32, None]):
    y = S * a + k * u           >> Row[f32]


i = rows("1", multiple=1)


@block(names=dict(u="ub"))
def gdd_out(v: Row[f32, None], sk: Row[f32, None], oq: Row[f32, None], a: Vec[f32, 0], b: Vec[f32, 0], qk: Vec[f32, 0]):
    u = b * (v - a * sk)        >> Row[f32, None]
    o = a * oq + qk * u         >> Row[f16, None]


# GEMM prefill packed v2: activation rows of one task -> HMX activation tiles; FP16 accumulator tiles -> FP32 output rows
i = rows("2", multiple=2)
j = cols("K", multiple=64)


@block(names=dict(x="src", y="dst"))
def gp_act(x: Row[f16]):
    y = x                       >> Tile[f16].pad(rows=None)


i = rows()
j = cols("cols", multiple=32)


@block(names=dict(x="src", y="dst"))
def gp_stage(x: Tile[f16]):
    y = x                       >> Row[f32]


# GEMM decode: one dot product per weight row of a DMA group
i = rows()
j = cols("K", pad_to="padded_k", multiple=64)


@block
def gd_dot(w: Row[f16], x: Row[f16, None].pad(cols=0)):
    y = sum_j(w * x)            >> Vec[f32]


# KDA prefill: phase B weight operand, phase D output and state update, the float16 copy of the state
i = rows("64", multiple=64)
j = cols(128)


@block(names=dict(p="pin"))
def kda_r(p: Tile[f16], b: Vec[f32], v: Row[f32]):
    y = b * v - p               >> Tile[f16].pad(rows=None)


@block
def kda_o(a: Tile[f16], c: Tile[f16], s: Vec[f32, 0]):
    y = a * s + c * s           >> Row[f32]


i = rows("128", multiple=128)


@block(names=dict(y="S"))
def kda_s(S: Row[f32], d: Row[f32, None], e: Tile[f16]):
    y = S * d + e               >> Row[f32]


i = rows()


@block(names=dict(x="src", y="dst"))
def row_half(x: Row[f32]):
    y = x                       >> Row[f16]


# Mamba2 SSD prefill v2: x tiles, y combine, state update, float32 rows -> float16 tiles
i = rows("64", multiple=64)
j = cols(64)


@block
def m_x(x: Row[f32], w: Vec[f32]):
    xc = x                      >> Tile[f16].pad(rows=None)
    xw = x * w                  >> Tile[f16].pad(rows=None)


@block
def m_y(a: Tile[f16], c: Tile[f16], e: Vec[f32]):
    y = a + c * e               >> Row[f32]


i = rows("128", multiple=128)


@block(names=dict(y="S"))
def m_s(S: Row[f32], d: Vec[f32, 0], e: Tile[f16]):
    y = S * d + e               >> Row[f32]


i = rows(multiple=2)
j = cols("width", multiple=64)


@block(names=dict(x="src", y="dst"))
def row_tile16(x: Row[f32]):
    y = x                       >> Tile[f16].pad(rows=None)


# DSA indexer: row 0 of the w activation tiles
i = rows("1", multiple=1)
j = cols("heads", multiple=64)


@block(names=dict(x="src", y="dst"))
def dsa_w(x: Row[f16, None]):
    y = x                       >> Tile[f16]


# ---------------------------------------------------------------- 2026-12-21 derive-allops2
# GDN decode: q.k (one row of 128), and k^T S, q^T S (sums over the rows of the state)
i = rows("1", multiple=1)
j = cols(128)


@block(names=dict(q="qr", k="kr", qk="dot"))
def gdd_dot(q: Row[f32, None], k: Row[f32, None]):
    qk = sum_j(q * k)           >> Vec[f32]


i = rows("128", multiple=128)


@block(names=dict(k="kv", q="qv", sk="skr", oq="oqr"))
def gdd_proj(S: Row[f32], k: Vec[f32], q: Vec[f32]):
    sk = sum_i(k * S)           >> Row[f32, None]
    oq = sum_i(q * S)           >> Row[f32, None]


# KDA prefill, per head and 64-token chunk: the gate prefix sum (in place) and the decayed operands
i = rows("64", multiple=64)


@block(names=dict(x="gt", y="gt"))
def kda_g(x: Row[f32]):
    y = cumsum_i(x)             >> Row[f32]


@block(names=dict(g="gt", gc="gt", b="beta"))
def kda_a(g: Row[f32], gc: Row[f32, 63], q: Row[f32], k: Row[f32], b: Vec[f32]):
    eg  = exp(max(g, -20))
    qg  = q * eg                >> Tile[f16].pad(rows=None)
    bkg = b * (k * eg)          >> Tile[f16].pad(rows=None)
    kd  = k * exp(max(gc - g, -20)) >> Row[f16]


i = rows("32", multiple=32)


@block(names=dict(x="gt", gr="gt", b="beta"))
def kda_l(x: Row[f32, i + 32], gr: Row[f32, 32], q: Row[f32, i + 32], k: Row[f32, i + 32], b: Vec[f32, i + 32]):
    f  = exp(max(x - gr, -20))
    lq = q * f                  >> Tile[f16].pad(rows=None)
    lk = b * (k * f)            >> Tile[f16].pad(rows=None)


@block(names=dict(g="gt", gr="gt", y="rk"))
def kda_rk(g: Row[f32], gr: Row[f32, 32], k: Row[f32]):
    y = k * exp(max(gr - g, -20)) >> Row[f16]


# Mamba2 SSD prefill: dt_s = softplus(dt + bias) (log1p written exactly: log(u) e^v / (u - 1)), cum = cumsum over the chunk of dt_s A (in place)
i = rows("64", multiple=64)
j = cols("hp", multiple=32)


@block(names=dict(dt="raw", bias="hv", a="hv", cum="raw"))
def m_prep(dt: Row[f32], bias: Row[f32, 1], a: Row[f32, 0]):
    v   = dt + bias
    x   = exp(v)
    u   = 1 + x
    dts = where(v > 20, v, where(u - 1 > 0, log(u) * x / (u - 1), x)) >> Row[f32]
    cum = cumsum_i(dts * a)     >> Row[f32]


# FA decode csm_softmax: the merges of the per-thread partials (rows = the threads)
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


# Transposes (layout maps): K rows -> K^T tiles (FA prefill / decode, DSA key pack); row buffers -> their transposes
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
