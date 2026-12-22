"""GDN decode (one token per step, a 128 x 128 float32 state per value head): the whole operator in one file.

1. the serial program: one item = one value head (worker w takes the heads w, w + 6, ...): fetch its state, run the tokens, store the state.
   The ring solver (tw_llm/steps/ring.py) pipelines the item loop (items): the fetch of head z + L while head z is computed, D slots; the
   state is updated in place, so the stored buffer is the fetched slot;
2. one line per block that is not a vector block with equations;
3. the equations of the vector blocks (tw_front @block), one value head and one token per call.

The cost model (prices, shapes, the code of a plan): tw_llm/steps/schedules/gdn_decode.py.
"""
from __future__ import annotations

from lang import Row, Vec, block, cols, f16, f32, rows  # noqa: F401
from serial_lang import each, items, kernel, transfer, vector  # noqa: F401


# ---------------------------------------------------------------- 1. the serial program
@kernel
def gdn_decode(q, k, v, g, beta, S0, S1, o):
    for hv in items(HV):
        S = fetch_state(S0)
        for t in each(T):
            qr, kr, vr, a, b = load_token(q, k, v, g, beta)      # three small float16 -> float32 copies and the scalar gate
            qk = gdd_dot(qr, kr)
            sk, oq = gdd_proj(S, kr, qr)
            ub, o = gdd_out(vr, sk, oq, a, b, qk)
            S = gdd_update(S, a, kr, ub)
        S1 = store_state(S)


# ---------------------------------------------------------------- 2. blocks
fetch_state = transfer()
load_token  = vector()
store_state = transfer()


# ---------------------------------------------------------------- 3. equations
# q.k (one row of 128)
i = rows("1", multiple=1)
j = cols(128)


@block(names=dict(q="qr", k="kr", qk="dot"))
def gdd_dot(q: Row[f32, None], k: Row[f32, None]):
    qk = sum_j(q * k)           >> Vec[f32]


# k^T S and q^T S (sums over the rows of the state)
i = rows("128", multiple=128)


@block(names=dict(k="kv", q="qv", sk="skr", oq="oqr"))
def gdd_proj(S: Row[f32], k: Vec[f32], q: Vec[f32]):
    sk = sum_i(k * S)           >> Row[f32, None]
    oq = sum_i(q * S)           >> Row[f32, None]


# the state update
@block(names=dict(u="ub", y="S"))
def gdd_update(S: Row[f32], a: Vec[f32, 0], k: Vec[f32], u: Row[f32, None]):
    y = S * a + k * u           >> Row[f32]


# the output of the token
i = rows("1", multiple=1)


@block(names=dict(u="ub"))
def gdd_out(v: Row[f32, None], sk: Row[f32, None], oq: Row[f32, None], a: Vec[f32, 0], b: Vec[f32, 0], qk: Vec[f32, 0]):
    u = b * (v - a * sk)        >> Row[f32, None]
    o = a * oq + qk * u         >> Row[f16, None]
