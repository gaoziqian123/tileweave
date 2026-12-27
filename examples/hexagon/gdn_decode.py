# GDN decode: one token per step, a 128 x 128 float32 state S per value head; per token u = beta (v - a S^T k), S = a S + k u^T,
# o = a S^T q + (q . k) u with the decay a = exp(g).
from __future__ import annotations

from lang import Row, Vec, block, cols, f16, f32, rows, transfer, vector  # noqa: F401
from serial_lang import each, kernel  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def gdn_decode(q, k, v, g, beta, S0, S1, o):
    for hv in each(HV):
        S = fetch_state(S0)
        for t in each(T):
            qr, kr, vr, a, b = load_token(q, k, v, g, beta)
            qk = gdd_dot(qr, kr)
            sk, oq = gdd_proj(S, kr, qr)
            ub, o = gdd_out(vr, sk, oq, a, b, qk)
            S = gdd_update(S, a, kr, ub)
        S1 = store_state(S)


# ---------------------------------------------------------------- the blocks
@transfer
def fetch_state(S0):
    S = S0[hv]


@vector
def load_token(q, k, v, g, beta):
    qr, kr, vr = gdd_wide(q[hv % HK, t]), gdd_wide(k[hv % HK, t]), gdd_wide(v[hv, t])
    a = gdd_decay(g[hv, t])
    b = beta[hv, t]


# one row of 128 widened to float32
i = rows(1)
j = cols(128)


@block
def gdd_wide(x: Row[f16, None]):
    y = f32(x)                  >> Row[f32, None]


# the decay of the token, one number
@block
def gdd_decay(g: Vec[f16, 0]):
    a = exp(f32(g))             >> Vec[f32]


# q . k
@block
def gdd_dot(q: Row[f32, None], k: Row[f32, None]):
    qk = sum_j(q * k)           >> Vec[f32]


# k^T S and q^T S (sums over the rows of the state)
i = rows(128)


@block
def gdd_proj(S: Row[f32], k: Vec[f32], q: Vec[f32]):
    sk = sum_i(k * S)           >> Row[f32, None]
    oq = sum_i(q * S)           >> Row[f32, None]


# the output of the token
i = rows(1)


@block
def gdd_out(v: Row[f32, None], sk: Row[f32, None], oq: Row[f32, None], a: Vec[f32, 0], b: Vec[f32, 0], qk: Vec[f32, 0]):
    u = b * (v - a * sk)        >> Row[f32, None]
    o = a * oq + qk * u         >> Row[f16, None]


# the state update
i = rows(128)


@block
def gdd_update(S: Row[f32], a: Vec[f32, 0], k: Vec[f32], u: Row[f32, None]):
    y = S * a + k * u           >> Row[f32]


@transfer
def store_state(S):
    S1[hv] = S
