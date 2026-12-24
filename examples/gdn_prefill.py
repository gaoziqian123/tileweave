# GDN prefill (gated delta rule) in chunks of 64 tokens, per value head: delta = (I + L)^-1 beta (v - k S) with the decays of the chunk,
# o = (q S + the masked, decayed q k^T delta) / sqrt(128), S = lam_63 S + (decayed k)^T delta.  The state S of a head is carried from
# chunk to chunk (prev).  A Vec is a column, one value per row i: b * x scales row i of x by b[i].
from __future__ import annotations

from lang import Row, Tile, Vec, block, cols, f16, f32, matrix, rows, scalar, transfer, vector  # noqa: F401
from serial_lang import each, kernel, prev, steps  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def gdn_prefill(Q, K, V, gates, betas, S0, S1, output):
    for h in each(32):
        qr, kr = fetch_state(S0)
        sr, state = p_state_pack(qr, kr)
        for c in steps(tokens, 64):
            graw, braw = fetch_gb(gates, betas)
            qr, kr, vr = fetch_qkv(Q, K, V)
            gv, beta, scan, gamma, lam, lamh, k, kp, kc, ktw = p1a(graw, braw, kr)
            kk = mul_kkt(k, ktw)
            q, qp, decay_a = p1b(gamma, lamh, qr)
            vi, qk, oi = mul_state(kp, prev(state), q, ktw, qp)
            l, inv, neg = p2(kk, decay_a, beta)
            vp, a = p3(vr, vi, beta, qk, decay_a)
            prod, inv, delta, oa, oi = solve_delta(l, inv, neg, vp, a, qp, prev(state), oi)
            dt = p4(decay_a, delta)
            out = p5(oi, oa)
            output = store_out(out)
            su = mul_update(dt, kc)
            sr, state = p6(lam, su, prev(sr))
        S1 = store_state(sr)


# ---------------------------------------------------------------- the blocks (one head, one chunk of 64 rows)
@transfer
def fetch_state(S0):
    qr, kr = S0[h, 0:64], S0[h, 64:128]            # staged in the slot of chunk -1 of the q / k rows


@vector
def p_state_pack(qr, kr):
    sr, s16 = gdn_sp(concat(qr, kr))
    state = tr_rt16(s16)


# the rows of S0, and the same rounded to float16
i = rows(32)
j = cols(128)


@block
def gdn_sp(x: Row[f32]):
    y = x                       >> Row[f32]
    h = x                       >> Row[f16]


# transpose of float16 rows, as tiles
i = rows("C")
j = cols("R")


@block
def tr_rt16(x: Row[f16].T):
    y = x                       >> Tile[f16]


@transfer
def fetch_gb(gates, betas):
    graw, braw = gates[c, h], betas[c, h]          # one copy for all heads of the group


@transfer
def fetch_qkv(Q, K, V):
    qr, kr, vr = Q[c, h % 16], K[c, h % 16], V[c, h]


@vector
def p1a(graw, braw, kr):
    gv, beta = gdn_col(graw), gdn_col(braw)        # the column of head h
    scan, gamma, lam, lamh = gdn_scan(gv)
    k, kp, k16, kc = gdn_pk(kr, lamh)              # k, lam k as tiles, k as float16 rows and as column tiles
    ktw = tr_rt16(k16)                             # k^T


i = rows(64)
h = scalar()


@block
def gdn_col(x: Vec[f32, i, h]):
    y = x                       >> Vec[f32]


# scan_i = g_0 + .. + g_i,  lam = e^clamp(scan, -20, 0)
@block
def gdn_scan(g: Vec[f32]):
    scan  = cumsum_i(g)         >> Vec[f32]
    gamma = scan                >> Vec[f16]
    lam   = exp(max(min(scan, 0), -20)) >> Vec[f32]
    lamh  = lam                 >> Vec[f16]


# k in float16: tiles, tiles of lam k, rows, column-order tiles
j = cols(128)


@block
def gdn_pk(x: Row[f32], l: Vec[f16]):
    t  = x                      >> Tile[f16]
    tp = x * l                  >> Tile[f16]
    r  = x                      >> Row[f16]
    c  = x                      >> Tile[f16]


@matrix
def mul_kkt(k, ktw):
    kk = k @ ktw


@vector
def p1b(gamma, lamh, qr):
    q, qp = gdn_pq(qr, lamh)
    decay_a = gdn_dc(gamma, gamma)


@block
def gdn_pq(x: Row[f32], l: Vec[f16]):
    t  = x                      >> Tile[f16]
    tp = x * l                  >> Tile[f16]


# decay_ij = 2^clamp((gamma_i - gamma_j) log2 e, -20 log2 e, 0) below the diagonal, 1 on it, 0 above
j = cols(64)


@block
def gdn_dc(gi: Vec[f16], gj: Row[f16, None]):
    e = exp2(max(min((gi - gj) * log2e, 0), -20 * log2e))
    d = where(i + 1 > j, where(i > j, e, 1), 0) >> Row[f16]


@matrix
def mul_state(kp, state, q, ktw, qp):
    vi = kp @ state
    qk = q @ ktw
    oi[:, 0:32] = qp @ state[:, 0:32]


@vector
def p2(kk, decay_a, beta):                         # (I + L)^-1 in 32 x 32 pieces: the two diagonal ones here, the lower left one in solve_delta
    l = gdn_l(kk, decay_a, beta)
    inv = zeros(64, 64)
    inv[0:32, 0:32] = gdn_inv(l[0:32, 0:32])
    inv[32:64, 32:64] = gdn_inv(l[32:64, 32:64])
    neg = neg_tile(inv[32:64, 32:64])


i = rows(64)
j = cols(64)


@block
def gdn_l(kk: Tile[f16], d: Row[f16], b: Vec[f32]):
    y = kk * d * f16(b)         >> Tile[f16]


i = rows(32)
j = cols(32)


@block
def gdn_inv(l: Tile[f16]):
    X = inverse(I + tril(l, -1)) >> Tile[f16]


@block
def neg_tile(x: Tile[f16]):
    y = -x                      >> Tile[f16]


@vector
def p3(vr, vi, beta, qk, decay_a):
    vp = gdn_gate(vr, vi, beta)
    a = gdn_decay(qk, decay_a)


i = rows()
j = cols(128)


@block
def gdn_gate(v: Row[f32], u: Tile[f16], b: Vec[f32]):
    y = b * (v - u)             >> Tile[f16]


j = cols(64)


@block
def gdn_decay(x: Tile[f16], d: Row[f16]):
    y = x * d                   >> Tile[f16]


@matrix
def solve_delta(l, inv, neg, vp, a, qp, state, oi):
    prod = l[32:64, 0:32] @ inv[0:32, 0:32]
    inv[32:64, 0:32] = neg @ prod
    delta = inv @ vp
    oa = a @ delta
    oi[:, 32:128] = qp @ state[:, 32:128]


@vector
def p4(decay_a, delta):
    dt = tr_rt16(gdn_d4(delta, decay_a[63]))


# 0 where the decay underflowed to 0, for any delta
i = rows(64)
j = cols(64)


@block
def gdn_d4(x: Tile[f16], d: Vec[f16]):
    y = where(d > 0, x * d, 0)  >> Row[f16]


@vector
def p5(oi, oa):
    out = gdn_o5(oi, oa)


j = cols(128)


@block
def gdn_o5(a: Tile[f16], c: Tile[f16]):
    y = (f32(a) + f32(c)) * (1 / sqrt(128)) >> Row[f32]


@transfer
def store_out(out):
    output[c, h] = out


@matrix
def mul_update(dt, kc):
    su = dt @ kc


@vector
def p6(lam, su, sr):
    sr, s16 = gdn_s6(sr, lam, su)
    state = tr_rt16(s16)                           # the state tiles of the next chunk


i = rows(32)
j = cols(128)


@block
def gdn_s6(S: Row[f32], d: Vec[f32, 63], e: Tile[f16]):
    y = S * d + e               >> Row[f32]
    h = y                       >> Row[f16]


@transfer
def store_state(sr):
    S1[h] = sr
