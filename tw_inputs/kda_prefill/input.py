"""kda_prefill written with serial semantics (TileWeave input draft).

Worker bodies: tilelang/examples/hexagon/kda_prefill/kernel.py:73-380 verbatim (FROZEN, read only;
`...  # kernel.py:N-M` stands for the verbatim body).  The A phase = a_load + a_operands + 2x diag_block.
"""
from tilelang.hexagon import language as H
from tw import language as W

f16, f32 = "float16", "float32"
ROW = H.layout.row_major()
R128 = W.tile_layout("row", rows=64, cols=128); R64 = W.tile_layout("row", rows=64, cols=64)
R32 = W.tile_layout("row", rows=32, cols=128); S128 = W.tile_layout("row", rows=128, cols=128)
DT = W.tile_layout("row", rows=128, cols=64); ONE = W.tile_layout("row", rows=32, cols=32)
B128 = W.tile_layout("column", rows=128, cols=128); B64 = W.tile_layout("column", rows=64, cols=128)
KT32 = W.tile_layout("row", rows=32, cols=128, inner_transpose=True)

LB = dict(   # per-lane buffers (without the lane dim); only the ones crossing block boundaries
    scol=(f16, B128, (128, 128)), qg_t=(f16, R128, (64, 128)), bkg_t=(f16, R128, (64, 128)),
    kd_ct=(f16, B64, (64, 128)), lq_t=(f16, R32, (32, 128)), lk_t=(f16, R32, (32, 128)),
    rk_ct=(f16, KT32, (32, 128)), aqk_t=(f16, R64, (64, 64)), t_t=(f16, R64, (64, 64)),
    akk10_t=(f16, ONE, (32, 32)), x_t=(f16, ONE, (32, 32)), negt11_t=(f16, ONE, (32, 32)),
    p_t=(f16, R128, (64, 128)), ointer_t=(f16, R128, (64, 128)), r_ct=(f16, B64, (64, 128)),
    vnew_t=(f16, R128, (64, 128)), vnew_ct=(f16, B64, (64, 128)), vnewt_t=(f16, DT, (128, 64)),
    ointra_t=(f16, R128, (64, 128)), ds_t=(f16, S128, (128, 128)),
    gl=(f32, ROW, (64, 128)), vl=(f32, ROW, (64, 128)), betal=(f32, ROW, (64,)),   # loaded copies (b.g after cumsum, b.v, b.beta) read by phase_b / phase_d
)
# block-internal scratch (g, q, k, v, beta, f32a, f32b, ds32, ql.., dq.., s16, kd16, rk16, r16, vnew16): per-lane, shared by
# several blocks in the hand version (f32a/f32b are reused by phase_b and phase_d).  NEED(M18): scratch aliasing across blocks.

def vec(out=(), updates=(), writes=(), reads_ext=()):
    return W.block(lanes=True, out={n: W.lane_buf(*LB[n]) for n in out}, updates=updates, writes=writes)


# NEED(M20): the workers DMA the external tensors themselves (q,k,v,g,beta in; o, s0, s1 in/out).
#            The design says in-worker DMA is invisible, which is fine here (nothing overlaps) -- but
#            then the block must take *whole tensors + tile starts*, not slices: `phase_a(q,k,v,g,beta, hb.start, c.start)`.
@vec(out=("qg_t", "bkg_t", "kd_ct", "lq_t", "lk_t", "rk_ct", "aqk_t", "t_t", "negt11_t", "gl", "vl", "betal"))     # aqk_t/t_t: only diag blocks + zero fill
def phase_a(tid, nworkers, b, q, k, v, g, beta, h0, t0): ...                                    # kernel.py:289-295 (+ a_load, a_operands, diag_block)
# NEED(N11): tail-batch variant phase_a_load + phase_a_split (302-318): same outputs, different worker split.

@vec(out=("scol", "S"))                                                                         # NEED(M4): block-initialised state (two buffers)
def phase_init(tid, nworkers, b, s0, h0): ...                                                   # 74-78

@vec(out=("r_ct",))
def phase_b(tid, nworkers, b): ...                                                              # 323-337   reads p_t, beta, v

@vec(out=("vnew_ct", "vnewt_t"))
def phase_c(tid, nworkers, b): ...                                                              # 342-351   reads vnew_t

@vec(updates=("S", "scol"), writes=("o",))
def phase_d(tid, nworkers, b, o, h0, t0, has_next): ...                                         # 356-380   reads ointer_t, ointra_t, ds_t, g

@vec(writes=("s1",))
def phase_final(tid, nworkers, b, s1, h0): ...                                                  # 82-85


# ENTRY-BEGIN
@W.kernel
def kda_prefill(q, k, v, g, beta, s0, o, s1, tokens=960, heads=32):
    for hb in W.tiles(heads, size=W.WORKERS, lanes=True):                       # NEED(M1,M2)
        S, scol = phase_init(s0, hb.start)                                      # NEED(M4): W.state(init=<block>)
        for c in W.tiles(tokens, size=64, exact=True):                          # NEED(M2)
            qg, bkg, kd, lq, lk, rk, aqk, T, negt11, gl, vl, betal = phase_a(q, k, v, g, beta, hb.start, c.start)
            with W.group(per_lane=True):                                        # NEED(M11): hmx_batch member set = one lane's products, head-major
                P = W.matmul(bkg, scol, mma_mode="shallow")
                Oi = W.matmul(qg, scol, mma_mode="shallow")
                aqk[32:64, 0:32] = W.matmul(lq, rk, transpose_rhs=True, mma_mode="shallow")                  # NEED(M7): result into sub-region
                akk10 = W.matmul(lk, rk, transpose_rhs=True, mma_mode="shallow")
                X = W.matmul(akk10, T[0:32, 0:32], rhs_tile_interpretation="row_bytes", mma_mode="shallow")
                T[32:64, 0:32] = W.matmul(negt11, X, rhs_tile_interpretation="row_bytes", mma_mode="shallow")
            R = phase_b(P, betal, vl)
            vnew = W.matmul(T, R, mma_mode="shallow")
            vnew_c, vnew_t = phase_c(vnew)
            with W.group(per_lane=True):
                Oa = W.matmul(aqk, vnew_c, mma_mode="shallow")
                dS = W.matmul(vnew_t, kd, mma_mode="shallow")
            S, scol = phase_d(Oi, Oa, dS, gl, S, o, hb.start, c.start, has_next=c.has_next)     # NEED(M9): c.has_next
        phase_final(S, s1, hb.start)
# ENTRY-END
