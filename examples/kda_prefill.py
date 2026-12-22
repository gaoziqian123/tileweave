# KDA prefill (Kimi delta attention) in chunks of 64 tokens, per head: the gated delta rule with a decay per channel, G = cumsum g in
# the chunk; v_new = (I + L)^-1 (beta v - beta k e^G S^T), O = (q e^G S^T + A_qk v_new) / sqrt(128), S = S e^G_63 + v_new^T k e^(G_63 - G).
# The state S of a head is carried from chunk to chunk (prev).
from __future__ import annotations

from lang import Row, Tile, Vec, block, cols, f16, f32, matrix, rows, vector  # noqa: F401
from serial_lang import chunks, heads, kernel, prev  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def kda_prefill(Q, K, V, G, Beta, S0, S1, O):
    for c in chunks(T, 64):
        for hg in heads(n_heads):
            v, g, beta, qg_t, bkg_t, kd_ct, lq_t, lk_t, rk_ct, aqk_t, t_t, negt11_t = A(Q, K, V, G, Beta)
            p_t, ointer_t, aqk_t, akk10_t, x_t, t_t = H1(bkg_t, qg_t, prev(scol), lq_t, rk_ct, lk_t, t_t, negt11_t, aqk_t)
            r_ct = B(p_t, beta, v)
            vnew_t = H2(t_t, r_ct)
            vnew_ct, vnewt_t = C(vnew_t)
            ointra_t, ds_t = H3(aqk_t, vnew_ct, vnewt_t, kd_ct)
            O, s, scol = D(ointer_t, ointra_t, g, ds_t, prev(s))


# ---------------------------------------------------------------- the blocks (one head, one chunk of 64 rows)
@vector
def A(Q, K, V, G, Beta):
    q, k, v, g, beta = Q[c, hg], K[c, hg], V[c, hg], G[c, hg], Beta[c, hg]
    g = kda_g(g)                                   # G = cumsum g
    qg_t, bkg_t, kd = kda_a(g, g, q, k, beta)      # q e^G, beta k e^G, k e^(G_63 - G)
    lq_t, lk_t = kda_l(g, g, q, k, beta)           # rows 32..63 relative to row 32
    rk = kda_rk(g, g, k)                           # rows 0..31 relative to row 32
    kd_ct, rk_ct = kda_ct(kd), rk >> Tile[f16]
    # the two diagonal 32 x 32 blocks (i, j in one block): A_qk and T = (I + L)^-1
    aqk_t = tril(sum_c(q[i, c] * k[j, c] * exp(g[i, c] - g[j, c])))
    t_t = inverse(eye(32) + tril(beta[i] * sum_c(k[i, c] * k[j, c] * exp(g[i, c] - g[j, c])), -1))
    negt11_t = -t_t[32:64, 32:64]


@matrix
def H1(bkg_t, qg_t, scol, lq_t, rk_ct, lk_t, t_t, negt11_t, aqk_t):
    p_t = bkg_t @ scol                             # scol = S^T
    ointer_t = qg_t @ scol
    aqk_t[32:64, 0:32] = lq_t @ rk_ct.T
    akk10_t = lk_t @ rk_ct.T
    x_t = akk10_t @ t_t[0:32, 0:32]
    t_t[32:64, 0:32] = negt11_t @ x_t


@vector
def B(p_t, beta, v):
    r_ct = kda_r(p_t, beta, v)


@matrix
def H2(t_t, r_ct):
    vnew_t = t_t @ r_ct


@vector
def C(vnew_t):
    vnew = kda_vr(vnew_t)
    vnew_ct, vnewt_t = kda_ct(vnew), tr_kn(vnew)


@matrix
def H3(aqk_t, vnew_ct, vnewt_t, kd_ct):
    ointra_t = aqk_t @ vnew_ct
    ds_t = vnewt_t @ kd_ct


@vector
def D(ointer_t, ointra_t, g, ds_t, s):
    O[c, hg] = kda_o(ointer_t, ointra_t, 1 / sqrt(128))
    s = kda_s(s, exp(max(g[63], -87)), ds_t)
    scol = tr_kn(row_half(s))                      # S^T tiles for the next chunk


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


# B: R = beta v - P, as weight tiles
i = rows("64", multiple=64)


@block(names=dict(p="pin"))
def kda_r(p: Tile[f16], b: Vec[f32], v: Row[f32]):
    y = b * v - p               >> Tile[f16].pad(rows=None)


# D: O = s (O_inter + O_intra)
@block
def kda_o(a: Tile[f16], c: Tile[f16], s: Vec[f32, 0]):
    y = a * s + c * s           >> Row[f32]


# A / C: float16 rows -> weight tiles
@block(names=dict(x="src", y="dst"))
def kda_ct(x: Row[f16]):
    y = x                       >> Tile[f16].pad(rows=None)


# C: tiles -> float16 rows
@block(names=dict(x="src", y="dst"))
def kda_vr(x: Tile[f16]):
    y = x                       >> Row[f16]


# D: S = S d + dS, d = e^max(G_63, -87) per column
i = rows("128", multiple=128)


@block(names=dict(y="S"))
def kda_s(S: Row[f32], d: Row[f32, None], e: Tile[f16]):
    y = S * d + e               >> Row[f32]


# D: float32 -> float16 rows
i = rows()


@block(names=dict(x="src", y="dst"))
def row_half(x: Row[f32]):
    y = x                       >> Row[f16]


# C / D: rows -> transposed tiles (v_new^T, S^T)
i = rows("128", multiple=32)
j = cols("kv_rows", multiple=32)


@block(names=dict(x="k_raw", y="k_t"))
def tr_kn(x: Row[f16].T):
    y = x                       >> Tile[f16].pad(rows=None)
