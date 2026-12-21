"""The eight blocks of tw_gen/problems.py in the frontend style (lang.py).  translate(softmax) == problems.P["softmax"], and so on."""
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
