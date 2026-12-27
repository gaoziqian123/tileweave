# KDA prefill (Kimi delta attention) in chunks of 64 tokens, per head: the gated delta rule with a decay per channel, G = cumsum g in
# the chunk; v_new = (I + L)^-1 (beta v - beta k e^G S^T), O = (q e^G S^T + A_qk v_new) / sqrt(128), S = S e^G_63 + v_new^T k e^(G_63 - G).
# The state S of a head is carried from chunk to chunk (prev).
from __future__ import annotations

from lang import Row, Tile, Vec, block, cols, f16, f32, matrix, rows, transfer, vector  # noqa: F401
from serial_lang import each, kernel, prev, steps  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def kda_prefill(Q, K, V, G, Beta, S0, O, S1):
    for hg in each(n_heads):
        s, scol = load_state(S0)
    for c in steps(T, 64):
        for hg in each(n_heads):
            v, g, beta, qg_t, bkg_t, kd_ct, lq_t, lk_t, rk_ct, aqk_t, t_t, negt11_t = A(Q, K, V, G, Beta)
            p_t, ointer_t, aqk_t, akk10_t, x_t, t_t = H1(bkg_t, qg_t, prev(scol), lq_t, rk_ct, lk_t, t_t, negt11_t, aqk_t)
            r_ct = B(p_t, beta, v)
            vnew_t = H2(t_t, r_ct)
            vnew_ct, vnewt_t = C(vnew_t)
            ointra_t, ds_t = H3(aqk_t, vnew_ct, vnewt_t, kd_ct)
            O, s, scol = D(ointer_t, ointra_t, g, ds_t, prev(s))
    for hg in each(n_heads):
        S1 = store_state(s)


# ---------------------------------------------------------------- the blocks (one head, one chunk of 64 rows)
@vector
def load_state(S0):
    s = S0[hg]
    scol = tr_kn(row_half(s))                      # S^T as tiles


# D: float32 -> float16 rows
i = rows()
j = cols(128)


@block
def row_half(x: Row[f32]):
    y = x                       >> Row[f16]


# C / D: rows -> transposed tiles (v_new^T, S^T)
i = rows(128)
j = cols("kv_rows")


@block
def tr_kn(x: Row[f16].T):
    y = x                       >> Tile[f16]


@vector
def A(Q, K, V, G, Beta):
    q, k, v, g, beta = Q[c, hg], K[c, hg], V[c, hg], G[c, hg], Beta[c, hg]
    g = kda_g(g)                                   # G = cumsum g
    qg_t, bkg_t, kd = kda_a(g, g, q, k, beta)      # q e^G, beta k e^G, k e^(G_63 - G)
    lq_t, lk_t = kda_l(g, g, q, k, beta)           # rows 32..63 relative to row 32
    rk = kda_rk(g[0:32], g, k[0:32])                           # rows 0..31 relative to row 32
    kd_ct, rk_ct = kda_ct(kd), tr_kn(rk)
    # A_qk and T = (I + L)^-1 in 32 x 32 pieces: the two diagonal ones here, the lower left ones in H1
    aqk_t, t_t = zeros(64, 64), zeros(64, 64)
    aqk_t[0:32, 0:32], t_t[0:32, 0:32] = kda_diag(q[0:32], k[0:32], g[0:32], beta[0:32])
    aqk_t[32:64, 32:64], t_t[32:64, 32:64] = kda_diag(q[32:64], k[32:64], g[32:64], beta[32:64])
    negt11_t = neg_tile(t_t[32:64, 32:64])


# A: G = cumsum_t g (in place)
i = rows(64)
j = cols(128)


@block
def kda_g(x: Row[f32]):
    y = cumsum_i(x)             >> Row[f32]


# A: qg = q e^max(G, -20), bkg = beta (k e^max(G, -20)), kd = k e^max(G_63 - G, -20)
@block
def kda_a(g: Row[f32], gc: Row[f32, 63], q: Row[f32], k: Row[f32], b: Vec[f32]):
    eg  = exp(max(g, -20))
    qg  = q * eg                >> Tile[f16]
    bkg = b * (k * eg)          >> Tile[f16]
    kd  = k * exp(max(gc - g, -20)) >> Row[f16]


# A, rows 32..63: lq = q f, lk = beta (k f), f = e^max(G - G_32, -20)
i = rows(32)


@block
def kda_l(x: Row[f32, i + 32], gr: Row[f32, 32], q: Row[f32, i + 32], k: Row[f32, i + 32], b: Vec[f32, i + 32]):
    f  = exp(max(x - gr, -20))
    lq = q * f                  >> Tile[f16]
    lk = b * (k * f)            >> Tile[f16]


# A, rows 0..31: rk = k e^max(G_32 - G, -20)
@block
def kda_rk(g: Row[f32], gr: Row[f32, 32], k: Row[f32]):
    y = k * exp(max(gr - g, -20)) >> Row[f16]


# A / C: float16 rows -> weight tiles
i = rows(64)


@block
def kda_ct(x: Row[f16]):
    y = x                       >> Tile[f16]


# A, a diagonal 32 x 32 piece: A_ij = sum_c q_ic k_jc e^(G_ic - G_jc) for i >= j, L_ij = beta_i sum_c k_ic k_jc e^(G_ic - G_jc) for i > j
i = rows(32)
j = cols(32)


# falling: every column of g never rises from row to row (the log decays are <= 0 and g is their running sum), so e^(g_i - g_j) <= 1 for i >= j
@block(falling=["g"])
def kda_diag(q: Row[f32].cols(128), k: Row[f32].cols(128), g: Row[f32].cols(128), b: Vec[f32]):
    w = k * exp(-g)
    A = tril((q * exp(g)) @ w.T) >> Tile[f16]
    L = tril(b * ((k * exp(g)) @ w.T), -1)
    X = inverse(I + L)          >> Tile[f16]


@block
def neg_tile(x: Tile[f16]):
    y = -x                      >> Tile[f16]


@matrix
def H1(bkg_t, qg_t, scol, lq_t, rk_ct, lk_t, t_t, negt11_t, aqk_t):
    p_t = bkg_t @ scol                             # scol = S^T
    ointer_t = qg_t @ scol
    aqk_t[32:64, 0:32] = lq_t @ rk_ct
    akk10_t = lk_t @ rk_ct
    x_t = akk10_t @ t_t[0:32, 0:32]
    t_t[32:64, 0:32] = negt11_t @ x_t


@vector
def B(p_t, beta, v):
    r_ct = kda_r(p_t, beta, v)


# B: R = beta v - P, as weight tiles
i = rows(64)
j = cols(128)


@block
def kda_r(p: Tile[f16], b: Vec[f32], v: Row[f32]):
    y = b * v - p               >> Tile[f16]


@matrix
def H2(t_t, r_ct):
    vnew_t = t_t @ r_ct


@vector
def C(vnew_t):
    vnew = kda_vr(vnew_t)
    vnew_ct, vnewt_t = kda_ct(vnew), tr_kn(vnew)


# C: tiles -> float16 rows
@block
def kda_vr(x: Tile[f16]):
    y = x                       >> Row[f16]


@matrix
def H3(aqk_t, vnew_ct, vnewt_t, kd_ct):
    ointra_t = aqk_t @ vnew_ct
    ds_t = vnewt_t @ kd_ct


@vector
def D(ointer_t, ointra_t, g, ds_t, s):
    O[c, hg] = kda_o(ointer_t, ointra_t, 1 / sqrt(128))
    s = kda_s(s, kda_dec(g), ds_t)
    scol = tr_kn(row_half(s))                      # S^T tiles for the next chunk


# D: O = s (O_inter + O_intra)
@block
def kda_o(a: Tile[f16], c: Tile[f16], s: Vec[f32, 0]):
    y = a * s + c * s           >> Row[f32]


# D: d = e^max(G_63, -87), one row; S = S d + dS scales the columns of S
i = rows(1)


@block
def kda_dec(g: Row[f32, 63]):
    y = exp(max(g, -87))        >> Row[f32, None]


i = rows(128)


@block
def kda_s(S: Row[f32], d: Row[f32, None], e: Tile[f16]):
    y = S * d + e               >> Row[f32]


@transfer
def store_state(s):
    S1[hg] = s
