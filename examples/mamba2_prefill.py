# Mamba2 SSD prefill in chunks of 64 tokens, per head: S_t = e^(dt_t A) S_(t-1) + dt_t x_t B_t^T, y_t = S_t C_t with dt = softplus(dt +
# bias); within a chunk as matrix products with cum = cumsum(dt A).  The state S of a head is carried from chunk to chunk (prev).
from __future__ import annotations

from lang import Row, Tile, Vec, block, cols, f16, f32, matrix, rows, vector  # noqa: F401
from serial_lang import chunks, heads, kernel, prev, windows  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def mamba2_prefill(X, DT, A_log, Bm, Cm, S0, S1, Y):
    for w in windows(T):
        ct, btt = prep_group(Bm, Cm)
        cumT, dtsT = prep_scalars(DT, A_log)
        cbt = cb(ct, btt)
        cb32 = unpack(cbt)
        for c in chunks(T, 64):
            for hg in heads(n_heads):
                mt, xct, xwct, sct = A(X, S0, cb32, cumT, dtsT, prev(state))
                ydt, yot, dst = H(mt, xct, sct, xwct, ct, btt)
                Y, S1, state = B(ydt, yot, dst, cumT, prev(state))


# ---------------------------------------------------------------- the blocks (window: every (chunk, group) of the window; A, H, B: one
# head, one chunk)
@vector
def prep_group(Bm, Cm):
    ct = row_tile16(Cm[w])
    btt = tr_kn(row_half(Bm[w]))


@vector
def prep_scalars(DT, A_log):
    dts, cum = m_prep(DT[w], dt_bias, -exp(A_log))
    cumT, dtsT = tr_rr32(cum), tr_rr32(dts)


@matrix
def cb(ct, btt):
    cbt = ct @ btt                                 # C B^T


@vector
def unpack(cbt):
    cb32 = gp_stage(cbt)


@vector
def A(X, S0, cb32, cumT, dtsT, state):
    cum, dts = cumT[hg], dtsT[hg]
    mt = tril(cb32 * exp(cum[i] - cum[j]) * dts[j]) >> Tile[f16]     # M = CB L dt_s (hand-written recurrence)
    xct, xwct = m_x(X[c, hg], dts * exp(cum[63] - cum))
    sct = row_tile16(state)                        # chunk 0: state = tr_rr32(S0[hg])


@matrix
def H(mt, xct, sct, xwct, ct, btt):
    ydt = mt @ xct                                 # y_diag = M x
    yot = ct @ sct                                 # y_off = C S^T
    dst = btt @ xwct                               # dS = B^T x~


@vector
def B(ydt, yot, dst, cumT, state):
    cum = cumT[hg]
    Y[c, hg] = m_y(ydt, yot, exp(cum))
    state = m_s(state, exp(cum[63]), dst)
    S1[hg] = tr_rr32(state)                        # last chunk only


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


# A: X = x and X~ = x w (w = dt_s e^(cum_end - cum_s) per row s), both as weight tiles
j = cols(64)


@block
def m_x(x: Row[f32], w: Vec[f32]):
    xc = x                      >> Tile[f16].pad(rows=None)
    xw = x * w                  >> Tile[f16].pad(rows=None)


# B: y = y_diag + y_off e^cum
@block
def m_y(a: Tile[f16], c: Tile[f16], e: Vec[f32]):
    y = a + c * e               >> Row[f32]


# B: S = S e^cum_end + dS
i = rows("128", multiple=128)


@block(names=dict(y="S"))
def m_s(S: Row[f32], d: Vec[f32, 0], e: Tile[f16]):
    y = S * d + e               >> Row[f32]


# float32 rows -> float16 tiles (C activation tiles, S^T weight tiles)
i = rows(multiple=2)
j = cols("width", multiple=64)


@block(names=dict(x="src", y="dst"))
def row_tile16(x: Row[f32]):
    y = x                       >> Tile[f16].pad(rows=None)


# B -> float16 rows
i = rows()
j = cols(128)


@block(names=dict(x="src", y="dst"))
def row_half(x: Row[f32]):
    y = x                       >> Row[f16]


# CB tiles -> float32 rows
j = cols("cols", multiple=32)


@block(names=dict(x="src", y="dst"))
def gp_stage(x: Tile[f16]):
    y = x                       >> Row[f32]


# B rows -> B^T tiles
i = rows("128", multiple=32)
j = cols("kv_rows", multiple=32)


@block(names=dict(x="k_raw", y="k_t"))
def tr_kn(x: Row[f16].T):
    y = x                       >> Tile[f16].pad(rows=None)


# a float32 row buffer -> its transpose (the window scalars, the state)
i = rows("C", multiple=32)
j = cols("R", multiple=32)


@block(names=dict(x="src", y="dst"))
def tr_rr32(x: Row[f32].T):
    y = x                       >> Row[f32]
