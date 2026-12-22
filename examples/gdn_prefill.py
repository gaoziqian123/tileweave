# GDN prefill (gated delta rule) in chunks of 64 tokens, per value head: delta = (I + L)^-1 beta (v - k S) with the decays of the chunk,
# o = (q S + the masked, decayed q k^T delta) / sqrt(128), S = lam_63 S + (decayed k)^T delta.  The state S of a head is carried from
# chunk to chunk (prev).
from __future__ import annotations

from lang import Row, Tile, Vec, block, cols, const, f16, f32, matrix, rows, transfer, vector  # noqa: F401
from serial_lang import chunks, heads, kernel, prev  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def gdn_prefill(Q, K, V, gates, betas, S0, S1, output):
    for h in heads(32):
        qr, kr = fetch_state(S0)
        sr, state = p_state_pack(qr, kr)
        for c in chunks(tokens, 64):
            graw, braw = fetch_gb(gates, betas)
            qr, kr, vr = fetch_qkv(Q, K, V)
            gv, beta, scan, gamma, lam, lamh, k, kp, kc, ktw = p1a(graw, braw, kr)
            kk = hmx_kk(k, ktw)
            q, qp, decay_a = p1b(gamma, lamh, qr)
            vi, qk, oi = hmx_h1(kp, prev(state), q, ktw, qp)
            l10, inv, neg = p2(kk, decay_a, beta)
            vp, a = p3(vr, vi, beta, qk, decay_a)
            prod, inv, delta, oa, oi = hmx_h2(l10, inv, neg, vp, a, qp, prev(state), oi)
            dt = p4(decay_a, delta)
            out = p5(oi, oa)
            output = store_out(out)
            su = hmx_h3(dt, kc)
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


@transfer
def fetch_gb(gates, betas):
    graw, braw = gates[c, h], betas[c, h]          # one copy for all heads of the group


@transfer
def fetch_qkv(Q, K, V):
    qr, kr, vr = Q[c, h % 16], K[c, h % 16], V[c, h]


@vector
def p1a(graw, braw, kr):
    gv, beta = graw, braw
    scan = cumsum(gv)
    gamma = half(scan)
    lam = exp(min(max(scan, -20), 0))
    lamh = half(lam)
    k, kp, k16, kc = gdn_pk(kr, lamh)              # k, lam k as tiles, k as float16 rows and as column tiles
    ktw = tr_rt16(k16)                             # k^T


@matrix
def hmx_kk(k, ktw):
    kk = k @ ktw


@vector
def p1b(gamma, lamh, qr):
    q, qp = gdn_pq(qr, lamh)
    decay_a = gdn_dc(gamma, gamma)


@matrix
def hmx_h1(kp, state, q, ktw, qp):
    vi = kp @ state
    qk = q @ ktw
    oi[:, 0:32] = qp @ state[:, 0:32]


@vector
def p2(kk, decay_a, beta):
    L = tril(beta * kk * decay_a, -1)
    inv = inverse(eye(64) + L)                     # the two diagonal 32 x 32 blocks here, the block below them in hmx_h2
    l10 = L[32:64, 0:32]
    neg = -inv[32:64, 32:64]


@vector
def p3(vr, vi, beta, qk, decay_a):
    vp = gdn_gate(vr, vi, beta)
    a = gdn_decay(qk, decay_a)


@matrix
def hmx_h2(l10, inv, neg, vp, a, qp, state, oi):
    prod = l10 @ inv[0:32, 0:32]
    inv[32:64, 0:32] = neg @ prod
    delta = inv @ vp
    oa = a @ delta
    oi[:, 32:128] = qp @ state[:, 32:128]


@vector
def p4(decay_a, delta):
    dt = tr_rt16(gdn_d4(delta, decay_a[63]))


@vector
def p5(oi, oa):
    out = gdn_o5(oi, oa)


@transfer
def store_out(out):
    output[c, h] = out


@matrix
def hmx_h3(dt, kc):
    su = dt @ kc


@vector
def p6(lam, su, sr):
    sr, s16 = gdn_s6(sr, lam, su)
    state = tr_rt16(s16)                           # the state tiles of the next chunk


@transfer
def store_state(sr):
    S1[h] = sr


# p3: v' = beta (v - k S) and the decayed q k^T
i = rows()
j = cols(128)


@block(names=dict(u="ks", b="beta", y="vp"))
def gdn_gate(v: Row[f32], u: Tile[f16], b: Vec[f32]):
    y = b * (v - u) >> Tile[f16]


j = cols(64)


@block(names=dict(x="qk", d="decay", y="a"))
def gdn_decay(x: Tile[f16], d: Row[f16]):
    y = x * d >> Tile[f16]


# p5: o = (o_inter + o_intra) / sqrt(128), the two float16 tiles added in float32
i = rows("64", multiple=64)
j = cols(128)
s = const(0.08838834764831845)


@block(names=dict(a="oi", c="oa", y="out"))
def gdn_o5(a: Tile[f16], c: Tile[f16]):
    y = (wide(a) + wide(c)) * s >> Row[f32]


# p4: dt rows = delta * d_i, d = row 63 of the decay matrix, 0 where d is 0 (an underflowed decay gives +0 for any delta)
j = cols(64)


@block(names=dict(x="delta", d="dl", y="h"))
def gdn_d4(x: Tile[f16], d: Vec[f16]):
    y = where(d > 0, x * d, 0) >> Row[f16]


# p1a: float32 rows of k -> float16 tiles, scaled tiles (row scale lamh_i), float16 rows, column-order tiles
j = cols(128)


@block(names=dict(x="src", l="lamh", t="tiles", tp="scaled", r="rows16", c="ctiles"), order="x t tp r l c")
def gdn_pk(x: Row[f32], l: Vec[f16]):
    t  = x                      >> Tile[f16].pad(rows=None)
    tp = x * l                  >> Tile[f16].pad(rows=None)
    r  = x                      >> Row[f16]
    c  = x                      >> Tile[f16].pad(rows=None)


# p1b: the same for q, tiles and scaled tiles only
@block(names=dict(x="src", l="lamh", t="tiles", tp="scaled"), order="x t tp l")
def gdn_pq(x: Row[f32], l: Vec[f16]):
    t  = x                      >> Tile[f16].pad(rows=None)
    tp = x * l                  >> Tile[f16].pad(rows=None)


# p1b: the decay matrix, rows t, columns s: 2^clamp((gamma_t - gamma_s) log2 e, -20 log2 e, 0) below the diagonal, 1 on it, 0 above;
# log2 e and -20 log2 e as the kernel holds them in float16
j = cols(64)
l2e = const(1.4423828125)
lo = const(-28.859375)


@block(names=dict(gi="gamma", gj="gamma", d="decay"))
def gdn_dc(gi: Vec[f16], gj: Row[f16, None]):
    e = exp2(max(min((gi - gj) * l2e, 0), lo))
    d = where(i + 1 > j, where(i > j, e, 1), 0) >> Row[f16]


# p6: S = S lam_63 + U in place, and its float16 rows
i = rows("32", multiple=32)
j = cols(128)


@block(names=dict(S="sr", d="lam", e="su", y="sr"))
def gdn_s6(S: Row[f32], d: Vec[f32, 63], e: Tile[f16]):
    y = S * d + e               >> Row[f32]
    h = y                       >> Row[f16]


# p_state_pack: the float32 rows of S0 copied into the state rows and rounded to float16 rows
@block(names=dict(x="raw", y="sr"))
def gdn_sp(x: Row[f32]):
    y = x                       >> Row[f32]
    h = x                       >> Row[f16]


# a float16 row buffer -> its transpose as tiles (k^T, the state and dt tiles)
i = rows("C", multiple=32)
j = cols("R", multiple=32)


@block(names=dict(x="src", y="dst"))
def tr_rt16(x: Row[f16].T):
    y = x                       >> Tile[f16].pad(rows=None)
