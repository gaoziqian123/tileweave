"""Equations of blocks that no program of examples/ calls; tw_gen/problems.py reads them with the examples.

1. small operators of Qwen3.5-0.8B (float32 rows in and out, as the ggml graph), one call = rows of one tensor.  Their serial program is the
   same for all of them: the row-stream form of tw_kernel/steps/rowstream.py (for every chunk of rows: fetch the rows, run the block, store
   the rows; shared rows such as weights once).  sigmoid(t) = 1 / (1 + exp(min(-t, 80))): the bound keeps exp finite; for t < -80 the
   value is below 2e-35 either way;
2. norm_out: the output of FA prefill in one block (inverse sums, normalisation, float32 rows), priced alone by tw_kernel/single;
3. tr_rr16: the transpose of a float16 row buffer into rows.
"""
from __future__ import annotations

from lang import Row, Tile, Vec, block, cols, const, f16, f32, rows, scalar  # noqa: F401

i = rows()
eps = const(1e-6)

# layer norm / final norm  y = x rsqrt(mean_j x^2 + eps) w, hidden 1024; q_norm / k_norm on rows of 256; the same on rows of 128
j = cols(1024, multiple=64)
c = const(1 / 1024)


@block
def qw_rms1024(x: Row[f32], w: Row[f32, None]):
    ss = sum_j(x * x)
    r  = rsqrt(ss * c + eps)
    y  = x * r * w              >> Row[f32]


j = cols(256, multiple=64)
c = const(1 / 256)


@block
def qw_rms256(x: Row[f32], w: Row[f32, None]):
    ss = sum_j(x * x)
    r  = rsqrt(ss * c + eps)
    y  = x * r * w              >> Row[f32]


j = cols(128, multiple=64)
c = const(1 / 128)


@block
def qw_rms128(x: Row[f32], w: Row[f32, None]):
    ss = sum_j(x * x)
    r  = rsqrt(ss * c + eps)
    y  = x * r * w              >> Row[f32]


# GDN output gated norm  y = x rsqrt(mean_j x^2 + eps) w silu(z), rows of 128 (token, value head)
@block
def qw_gnorm128(x: Row[f32], z: Row[f32], w: Row[f32, None]):
    ss = sum_j(x * x)
    r  = rsqrt(ss * c + eps)
    y  = x * r * w * (z * (1 / (1 + exp(min(0 - z, 80))))) >> Row[f32]


# GDN q / k L2 norm  y = x rsqrt(sum_j x^2 + eps), rows of 128 (token, key head)
@block
def qw_l2n128(x: Row[f32]):
    ss = sum_j(x * x)
    y  = x * rsqrt(ss + eps)    >> Row[f32]


# FFN silu(g) u on rows of 128 (the second half of the unfused gated norm, as ggml runs it)
@block(names=dict(g="gate", u="up"))
def qw_swiglu128(g: Row[f32], u: Row[f32]):
    y = g * (1 / (1 + exp(min(0 - g, 80)))) * u >> Row[f32]


# residual add, hidden 1024
j = cols(1024, multiple=64)


@block
def qw_add1024(a: Row[f32], b: Row[f32]):
    y = a + b                   >> Row[f32]


# FFN silu(g) u, rows of 3584
j = cols(3584, multiple=64)


@block(names=dict(g="gate", u="up"))
def qw_swiglu(g: Row[f32], u: Row[f32]):
    y = g * (1 / (1 + exp(min(0 - g, 80)))) * u >> Row[f32]


# gated attention output  x sigmoid(gate), rows of 2048
j = cols(2048, multiple=64)


@block
def qw_sgate(x: Row[f32], g: Row[f32]):
    y = x * (1 / (1 + exp(min(0 - g, 80)))) >> Row[f32]


# beta = sigmoid(b) of the [T, 16] tensor: one row per token, the 16 heads in a row of 64 lanes (the caller moves the 16 valid columns)
j = cols(64, multiple=64)


@block
def qw_beta64(b: Row[f32]):
    y = (1 / (1 + exp(min(0 - b, 80)))) >> Row[f32]


# g = softplus(a + dt) ssm_a (ssm_a = -exp(A_log)), the same rows of 64 lanes; dt / ssm_a per head (row 1 / 0 of hw); softplus in the exact
# log1p form (x above 20 stays x)
@block(names=dict(dt="hw", an="hw"))
def qw_gdec64(a: Row[f32], dt: Row[f32, 1], an: Row[f32, 0]):
    v  = a + dt
    x  = exp(v)
    u  = 1 + x
    sp = where(v > 20, v, where(u - 1 > 0, log(u) * x / (u - 1), x))
    g  = sp * an                >> Row[f32]


# FA prefill: y = acc / sums, float32 rows of the output from row first_row on
first_row = scalar()
i = rows()
j = cols("cols", multiple=32)


@block(names=dict(a="acc", s="sums", y="output"))
def norm_out(a: Tile[f16], s: Vec[f32]):
    y = a / s >> Row[f32, first_row + i]


# a float16 row buffer -> its transpose, as rows
i = rows("C", multiple=32)
j = cols("R", multiple=32)


@block(names=dict(x="src", y="dst"))
def tr_rr16(x: Row[f16].T):
    y = x                       >> Row[f16]
