"""GDN prefill (gated delta net, chunks of 64 tokens): the whole operator in one file.

1. the serial program: one value head h, its chunks in order, every block runs to completion before the next one starts;
2. one line per block: the engine it runs on and the call the generator writes for one instance;
3. one line per on-chip buffer;
4. the equations of the vector blocks whose code is derived (tw_front @block).

Heads are independent; one worker owns one head of a group of six.  The matrix blocks run for all heads of a group, one after the other.
The solver (tw_llm/steps/solve.py) puts the chunk blocks into stages of a step loop and checks every read / write of this program against the
schedule; tw_llm/steps/generate.py writes the kernel.  Prices, shapes and the kernel signature: tw_llm/steps/schedules/gdn_prefill.py.
Variant d3 (`examples/gdn_prefill.py:d3`): the same program, the vector blocks call the derived code of the equations below (block code in
tw_llm/steps/blocks/gdn_d3) and use one more per-worker temporary, hx.
"""
from __future__ import annotations

from lang import Diag, Row, State, Tile, Vec, absent, block, cols, const, f16, f32, fact, rows, scalar  # noqa: F401
from serial_lang import buffer, chunks, heads, kernel, matrix, prev, transfer, vector  # noqa: F401


# ---------------------------------------------------------------- 1. the serial program
@kernel
def gdn_prefill(Q, K, V, gates, betas, S0, S1, output):
    for h in heads(32):
        qr, kr = fetch_state(S0)                       # the state S0[h], staged in the chunk "-1" slot of the q / k row buffers
        sr, state = p_state_pack(qr, kr)
        for c in chunks(tokens, 64):
            graw, braw = fetch_gb(gates, betas)        # one copy for all heads of a group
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


# ---------------------------------------------------------------- 2. blocks
# call: the text the generator writes for one instance.  {n}: heads of the group;  {lp}, {bf}: slot of the instance's chunk;  {has_next}: the
# chunk is not the last;  {start}: first token of the chunk;  {hb}: first head of the group;  {head}: the worker's head.
# work: tile counts of a matrix block (its price).  Block code: tw_llm/steps/blocks/gdn/<name>.py (kernel_m6 phases, p3 derived).
fetch_state  = transfer(call="fetch_state(tid, b, S0, g, {head})")
p_state_pack = vector(call="p_state_pack(tid, b, g)")
fetch_gb     = transfer(call="fetch_gb(b, gates, betas, g, {bf}, {hb}, {n}, {start})")
fetch_qkv    = transfer(call="fetch_qkv(tid, b, Q, K, V, g, {bf}, {hb}, {start})")
p1a          = vector(call="p1a(tid, b, g, {lp}, {bf})")
hmx_kk       = matrix(call="hmx_kk(b, g, {n})", work=dict(tile_mul=16, tile_out=4))
p1b          = vector(call="p1b(tid, b, g, {bf})")
hmx_h1       = matrix(call="hmx_h1(b, g, {n})", work=dict(tile_mul=56, tile_out=14))
p2           = vector(call="p2(tid, b, g)")
p3           = vector(call="p3(tid, b, g, {bf})")
hmx_h2       = matrix(call="hmx_h2(b, g, {n})", work=dict(tile_mul=58, tile_out=24))
p4           = vector(call="p4(tid, b, g)")
p5           = vector(call="p5(tid, b, g)")
store_out    = transfer(call="H.dma_submit(dst=output[{start}:{start} + 64, {head}, :], src=b.out[g, tid])", source="kernel_m6.py:548 (inline in job_hvx)")
# its second loop (k k^T of the next chunk) runs 0 times here: hmx_kk is a block of its own
hmx_h3       = matrix(call="hmx_h3(b, g, {n}, {lp}, 0)", work=dict(tile_mul=32, tile_out=16), unused=["k", "ktw", "kk"])
p6           = vector(call="p6(tid, b, g, {lp}, {has_next}, 0)")
store_state  = transfer(call="H.dma_submit(dst=S1[{head}], src=b.sr[g, tid])", source="kernel_m6.py:563 (inline in job_hvx)")


# ---------------------------------------------------------------- 3. on-chip buffers
# buffer(shape, dtype, layout): G = groups of a plan, GROUP = heads per group.  slot="chunk": slot c % 2 of chunk c (the chunk "-1" of the
# blocks before the loop is slot 1);  shared: one copy for the whole group (written by worker 0);  temp: per worker, inside one block only.
qr      = buffer("(G, 2, GROUP, 64, 128)", "float32", "ROW", slot="chunk")
kr      = buffer("(G, 2, GROUP, 64, 128)", "float32", "ROW", slot="chunk")
vr      = buffer("(G, 2, GROUP, 64, 128)", "float32", "ROW", slot="chunk")
sr      = buffer("(G, GROUP, 128, 128)", "float32", "ROW")
out     = buffer("(G, GROUP, 64, 128)", "float32", "ROW")
graw    = buffer("(G, 2, 64, GROUP)", "float32", "ROW", slot="chunk", shared=True)
braw    = buffer("(G, 2, 64, GROUP)", "float32", "ROW", slot="chunk", shared=True)
gv      = buffer("(G, GROUP, 64)", "float32", "ROW")
beta    = buffer("(G, GROUP, 64)", "float32", "ROW")
scan    = buffer("(G, GROUP, 64)", "float32", "ROW")
gamma   = buffer("(G, GROUP, 64)", "float16", "ROW")
lam     = buffer("(2, G, GROUP, 64)", "float32", "ROW", slot="chunk")
lamh    = buffer("(G, GROUP, 64)", "float16", "ROW")
decay_a = buffer("(G, GROUP, 64, 64)", "float16", "ROW")
q       = buffer("(G, GROUP, 64, 128)", "float16", "R128")
qp      = buffer("(G, GROUP, 64, 128)", "float16", "R128")
k       = buffer("(G, GROUP, 64, 128)", "float16", "R128")
kp      = buffer("(G, GROUP, 64, 128)", "float16", "R128")
ktw     = buffer("(G, GROUP, 128, 64)", "float16", "W64")
kc      = buffer("(G, 2, GROUP, 64, 128)", "float16", "B64", slot="chunk")
state   = buffer("(G, GROUP, 128, 128)", "float16", "B128")
kk      = buffer("(G, GROUP, 64, 64)", "float16", "R64")
qk      = buffer("(G, GROUP, 64, 64)", "float16", "R64")
vi      = buffer("(G, GROUP, 64, 128)", "float16", "R128")
oi      = buffer("(G, GROUP, 64, 128)", "float16", "R128")
inv     = buffer("(G, GROUP, 64, 64)", "float16", "R64")
a       = buffer("(G, GROUP, 64, 64)", "float16", "R64")
vp      = buffer("(G, GROUP, 64, 128)", "float16", "B64")
delta   = buffer("(G, GROUP, 64, 128)", "float16", "B64")
dt      = buffer("(G, GROUP, 128, 64)", "float16", "DT")
oa      = buffer("(G, GROUP, 64, 128)", "float16", "R128")
su      = buffer("(G, GROUP, 128, 128)", "float16", "S128")
l10     = buffer("(G, GROUP, 32, 32)", "float16", "ONE")
neg     = buffer("(G, GROUP, 32, 32)", "float16", "ONE")
prod    = buffer("(G, GROUP, 32, 32)", "float16", "ONE")
kh      = buffer("(GROUP, 64, 128)", "float16", "ROW", temp=True)        # inside p1a only
scales  = buffer("(1024,)", "float16", "ROW", temp=True)                 # matrix-engine scale vector, filled once
hx      = buffer("(GROUP, 64, 128)", "float16", "ROW", temp=True, variant="d3")    # float16 rows between a derived map and a derived transpose


# ---------------------------------------------------------------- 4. equations of the vector blocks (one head, one chunk of 64 rows)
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


# p5: o = (o_inter + o_intra) / sqrt(128), the two float16 tiles added in float32, float32 rows of the output stage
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


# p1b: the decay matrix of the chunk, rows t, columns s: 2^clamp((gamma_t - gamma_s) log2 e, -20 log2 e, 0) below the diagonal, 1 on it, 0
# above; log2 e and -20 log2 e as the kernel holds them in float16
j = cols(64)
l2e = const(1.4423828125)
lo = const(-28.859375)


@block(names=dict(gi="gamma", gj="gamma", d="decay"))
def gdn_dc(gi: Vec[f16], gj: Row[f16, None]):
    e = exp2(max(min((gi - gj) * l2e, 0), lo))
    d = where(i + 1 > j, where(i > j, e, 1), 0) >> Row[f16]


# p6: S = S lam_63 + U (U = the matrix-engine tile k^T dt) in place, and its float16 rows for the transpose into the next state tiles
i = rows("32", multiple=32)
j = cols(128)


@block(names=dict(S="sr", d="lam", e="su", y="sr"))
def gdn_s6(S: Row[f32], d: Vec[f32, 63], e: Tile[f16]):
    y = S * d + e               >> Row[f32]
    h = y                       >> Row[f16]


# p_state_pack: the float32 rows of S0 copied into the state rows and rounded to float16 rows for the transpose into the state tiles
@block(names=dict(x="raw", y="sr"))
def gdn_sp(x: Row[f32]):
    y = x                       >> Row[f32]
    h = x                       >> Row[f16]


# transposes: a float16 row buffer -> its transpose, as tiles (the state / dt tiles) or as rows
i = rows("C", multiple=32)
j = cols("R", multiple=32)


@block(names=dict(x="src", y="dst"))
def tr_rt16(x: Row[f16].T):
    y = x                       >> Tile[f16].pad(rows=None)


@block(names=dict(x="src", y="dst"))
def tr_rr16(x: Row[f16].T):
    y = x                       >> Row[f16]
