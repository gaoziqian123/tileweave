# Mamba2 SSD prefill in chunks of 64 tokens, per head: S_t = e^(dt_t A) S_(t-1) + dt_t x_t B_t^T, y_t = S_t C_t with dt = softplus(dt +
# bias); within a chunk as matrix products with cum = cumsum(dt A).  The state S of a head is carried from chunk to chunk (prev).
from __future__ import annotations

from lang import Row, Tile, Vec, block, cols, f16, f32, matrix, rows, vector  # noqa: F401
from serial_lang import each, kernel, prev, steps  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def mamba2_prefill(X, DT, A_diag, Bm, Cm, dt_bias, S0, Y, S1):
    for hg in each(n_heads):
        state = load_state(S0)
    for w in steps(T):
        for c in steps(w, 64):
            cumT, dtsT = prep_scalars(DT, dt_bias, A_diag)
            for b in each(n_groups):
                ct, btt = prep_group(Bm, Cm)
                cbt = cb(ct, btt)
                cb32 = unpack(cbt)
        for c in steps(w, 64):
            for hg in each(n_heads):
                mt, xct, xwct, sct = A(X, cb32, cumT, dtsT, prev(state))
                ydt, yot, dst = H(mt, xct, sct, xwct, ct, btt)
                Y, state = B(ydt, yot, dst, cumT, prev(state))
    for hg in each(n_heads):
        S1 = store_state(state)


# ---------------------------------------------------------------- the blocks (one chunk c; b: one group of heads, B and C are shared by the
# heads of a group; hg: one head, its group is hg * n_groups // n_heads)
@vector
def load_state(S0):
    state = tr_rr32(S0[hg])                        # S^T


# a float32 row buffer -> its transpose (the window scalars, the state)
i = rows("C")
j = cols("R")


@block
def tr_rr32(x: Row[f32].T):
    y = x                       >> Row[f32]


@vector
def prep_group(Bm, Cm):
    ct = row_tile16(Cm[c, b])
    btt = tr_kn(row_half(Bm[c, b]))


# float32 rows -> float16 tiles (C activation tiles, S^T weight tiles)
i = rows()
j = cols("width")


@block
def row_tile16(x: Row[f32]):
    y = x                       >> Tile[f16]


# B -> float16 rows
j = cols(128)


@block
def row_half(x: Row[f32]):
    y = x                       >> Row[f16]


# B rows -> B^T tiles
i = rows(128)
j = cols("kv_rows")


@block
def tr_kn(x: Row[f16].T):
    y = x                       >> Tile[f16]


@vector
def prep_scalars(DT, dt_bias, A_diag):
    dts, cum = m_prep(DT[c], dt_bias, A_diag)
    cumT, dtsT = tr_rr32(cum), tr_rr32(dts)


# prep_scalars, per chunk, all heads (columns = heads): dt_s = softplus(dt + bias) (x above 20 stays x), cum = cumsum_t(dt_s A)
# in place; softplus written exactly as log1p(e^v) = log(u) e^v / (u - 1), u = 1 + e^v (e^v when u rounds to 1)
i = rows(64)
j = cols("hp")


@block
def m_prep(dt: Row[f32], bias: Row[f32, None], a: Row[f32, None]):
    v   = dt + bias
    x   = exp(v)
    u   = 1 + x
    dts = where(v > 20, v, where(u - 1 > 0, log(u) * x / (u - 1), x)) >> Row[f32]
    cum = cumsum_i(dts * a)     >> Row[f32]


@matrix
def cb(ct, btt):
    cbt = ct @ btt                                 # C B^T


@vector
def unpack(cbt):
    cb32 = gp_stage(cbt)


# CB tiles -> float32 rows
i = rows()
j = cols("cols")


@block
def gp_stage(x: Tile[f16]):
    y = x                       >> Row[f32]


@vector
def A(X, cb32, cumT, dtsT, state):
    cum, dts = cumT[hg], dtsT[hg]
    mt = m_lower(cb32[hg * n_groups // n_heads], cum, dts)
    xct, xwct = m_x(X[c, hg], m_w(cum, cum, dts))
    sct = row_tile16(state)


# A: M_ij = CB_ij e^(cum_i - cum_j) dt_j for i >= j; a Vec is a column (scales rows), .T of it a row (scales columns)
i = rows(64)
j = cols(64)


# falling: c never rises from row to row (dt > 0, A <= 0 and c is the running sum of dt A), so e^(c_i - c_j) <= 1 for i >= j
@block(falling=["c"])
def m_lower(cb: Row[f32], c: Vec[f32], d: Vec[f32]):
    y = tril(cb * (exp(c) @ exp(-c).T)) * d.T >> Tile[f16]


# A: w = dt_s e^(cum_63 - cum_s) per row s; B: e^cum and e^cum_63
@block
def m_w(c: Vec[f32], ce: Vec[f32, 63], d: Vec[f32]):
    w = d * exp(ce - c)         >> Vec[f32]


# A: X = x and X~ = x w (w from m_w), both as weight tiles
@block
def m_x(x: Row[f32], w: Vec[f32]):
    xc = x                      >> Tile[f16]
    xw = x * w                  >> Tile[f16]


@matrix
def H(mt, xct, sct, xwct, ct, btt):
    ydt = mt @ xct                                 # y_diag = M x
    yot = ct[hg * n_groups // n_heads] @ sct       # y_off = C S^T
    dst = btt[hg * n_groups // n_heads] @ xwct     # dS = B^T x~


@vector
def B(ydt, yot, dst, cumT, state):
    e, e_end = m_ec(cumT[hg], cumT[hg])
    Y[c, hg] = m_y(ydt, yot, e)
    state = m_s(state, e_end, dst)


@block
def m_ec(c: Vec[f32], ce: Vec[f32, 63]):
    e  = exp(c)                 >> Vec[f32]
    ee = exp(ce)                >> Vec[f32]


# B: y = y_diag + y_off e^cum
@block
def m_y(a: Tile[f16], c: Tile[f16], e: Vec[f32]):
    y = a + c * e               >> Row[f32]


# B: S = S e^cum_end + dS
i = rows(128)


@block
def m_s(S: Row[f32], d: Vec[f32, 0], e: Tile[f16]):
    y = S * d + e               >> Row[f32]


@vector
def store_state(state):
    S1[hg] = tr_rr32(state)
