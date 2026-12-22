"""gdn_prefill written with serial semantics (TileWeave input draft).

Worker bodies: tilelang/examples/hexagon/gdn_prefill/kernel.py:50-242 verbatim
(phase1a .. phase6, `b.field[...]` record access, trace/profile statements kept).
Here only their declarations are written; `...  # kernel.py:N-M` stands for the verbatim body.

Everything marked NEED is not expressible in the design of 2026-12-08 (see gaps.md).
Buffers are declared once in a table (W.lane_buf) instead of one `out=` per block,
because 40+ buffers are shared by several blocks and written in place.
"""
from tilelang.hexagon import language as H
from tw import language as W

ROW = H.layout.row_major()
# Physical layouts: parameters are functions of (rows, cols, tile order) -> generator formula (storage.py).
# Stated here in terms of a *constructor* instead of 9 hand-written stride tuples:
R128 = W.tile_layout("row", rows=64, cols=128)                       # NEED: layout constructor from shape (replaces kernel.py:9-27)
R64 = W.tile_layout("row", rows=64, cols=64)
S128 = W.tile_layout("row", rows=128, cols=128)
DT = W.tile_layout("row", rows=128, cols=64)
KT = W.tile_layout("row", rows=64, cols=128, inner_transpose=True)
B128 = W.tile_layout("column", rows=128, cols=128)
B64 = W.tile_layout("column", rows=64, cols=128)
ONE = W.tile_layout("row", rows=32, cols=32)

# ---- per-lane buffers: shape WITHOUT the lane (head) dimension -------------------------
# NEED: W.lane_buf = a buffer with one copy per lane (head resident in the batch)
f16, f32 = "float16", "float32"
LB = dict(
    q=(f16, R128, (64, 128)), qp=(f16, R128, (64, 128)), k=(f16, R128, (64, 128)), kp=(f16, R128, (64, 128)),
    kt=(f16, KT, (64, 128)), kc=(f16, B64, (64, 128)), state=(f16, B128, (128, 128)),
    kk=(f16, R64, (64, 64)), qk=(f16, R64, (64, 64)), vi=(f16, R128, (64, 128)), oi=(f16, R128, (64, 128)),
    inv=(f16, R64, (64, 64)), a=(f16, R64, (64, 64)), vp=(f16, B64, (64, 128)), delta=(f16, R128, (64, 128)),
    dc=(f16, B64, (64, 128)), dt=(f16, DT, (128, 64)), oa=(f16, R128, (64, 128)), su=(f16, S128, (128, 128)),
    l10=(f16, ONE, (32, 32)), neg=(f16, ONE, (32, 32)), prod=(f16, ONE, (32, 32)),
    out=(f32, ROW, (64, 128)),
    # ROW intermediates: scan gamma lam lamh decay decay_a kh qh prime sh kkh qkh vih ah dh ih nh  (kernel.py:342-352)
)


# ---- vector blocks: declarations only ------------------------------------------------
# The workers read/write record fields (`b.k[tid]`, `b.sr[tid]`, ...).  The input states the
# interface in value style: `ins` (formals) and `out=` (names from LB).  The generator then binds
# record fields to buffers it allocates.
# NEED(M3): record-style workers -- either the generator maps `b.<field>` accesses to these
#           declared values, or the worker bodies are changed to take buffers (forbidden here).
def vec(out=(), updates=()):
    return W.block(lanes=True, out={n: W.lane_buf(*LB[n]) for n in out}, updates=updates)   # NEED: lanes=True (tid == lane)

@vec(out=("g", "beta", "scan", "gamma", "lam", "lamh", "k", "kp", "kh", "kt", "sh", "state"))
def phase1a(tid, nworkers, b, slot): ...                       # kernel.py:51-90   reads kr[slot], sr, graw[slot], braw[slot]

@vec(out=("q", "qp", "qh", "decay", "decay_a", "kc"))
def phase1b(tid, nworkers, b, slot, base, start): ...          # 101-133           reads qr, gamma, lamh, kh, k, lam

@vec(out=("inv", "neg", "l10"))
def phase2(tid, nworkers, b, slot): ...                        # 137-174           reads kk, beta, decay

@vec(out=("a", "vp"))
def phase3(tid, nworkers, b, slot, base, start): ...           # 178-194           reads qk, vi, vr, beta, decay_a, inv

@vec(out=("dc", "dt"))
def phase4(tid, nworkers, b, base, start): ...                 # 198-216           reads delta, decay_a

@vec(out=("out",))
def phase5(tid, nworkers, b, base, start): ...                 # 220-232           reads oi, oa

@vec(updates=("sr",))                                          # NEED: read-modify-write of a W.state by a block
def phase6(tid, nworkers, b, has_next): ...                    # 236-242           reads su, lam


# ENTRY-BEGIN
@W.kernel
def gdn_prefill(Q, K, V, gates, betas, S0, S1, output,
                tokens: H.Dynamic(max=1024, multiple_of=64) = 960):
    for hb in W.tiles(32, size=W.WORKERS, lanes=True):                  # NEED: tile size == worker count; tail tile has fewer lanes
        sr = W.state(f32, (128, 128), per_lane=True,                    # NEED: state init from / flush to external tensors
                     init=S0[hb], flush=S1[hb])
        for c in W.tiles(tokens, size=64, exact=True):                  # NEED: pinned size, no tail
            kr = W.fetch(K[c, (hb + W.lane) % 16, :])                   # NEED: per-lane index arithmetic in the slice
            qr = W.fetch(Q[c, (hb + W.lane) % 16, :])
            vr = W.fetch(V[c, hb + W.lane, :])
            graw = W.fetch(gates[c, hb], pad_to=6)                      # NEED: strided column fetch into padded buffer (kernel.py:251)
            braw = W.fetch(betas[c, hb], pad_to=6)
            g, beta, scan, gamma, lam, lamh, k, kp, kh, kt, sh, state = phase1a(kr, sr, graw, braw)
            kk = W.matmul(k, kt, transpose_rhs=True, mma_mode="shallow")
            vi = W.matmul(kp, state, mma_mode="shallow")
            q, qp, qh, decay, decay_a, kc = phase1b(qr, gamma, lamh, kh, k, lam)
            qk = W.matmul(q, kt, transpose_rhs=True, mma_mode="shallow")
            oi = W.matmul(qp, state, mma_mode="shallow")
            inv, neg, l10 = phase2(kk, beta, decay)
            prod = W.matmul(l10, inv[:32, :32], rhs_tile_interpretation="row_bytes", mma_mode="shallow")
            a, vp = phase3(qk, vi, vr, beta, decay_a, inv)
            inv[32:64, :32] = W.matmul(neg, prod, rhs_tile_interpretation="row_bytes", mma_mode="shallow")   # NEED: result into a sub-region of an existing buffer
            delta = W.matmul(inv, vp, mma_mode="shallow")
            dc, dt = phase4(delta, decay_a)
            oa = W.matmul(a, dc, mma_mode="shallow")
            su = W.matmul(dt, kc, mma_mode="shallow")
            out = phase5(oi, oa)
            W.store(out, output[c, hb + W.lane, :])                     # NEED: asynchronous write block (DMA out) issued by the coordinator
            phase6(sr, su, lam)
# ENTRY-END
