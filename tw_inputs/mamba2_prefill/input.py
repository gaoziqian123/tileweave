"""mamba2_prefill written with serial semantics (TileWeave input draft).

Worker bodies: tilelang/examples/hexagon/mamba2_prefill/kernel.py (FROZEN, read only), referenced by line range.
The hand version fuses B(i-2) and A(i) into one worker `job_pipe` (246-261) and flattens (chunk, sub-batch)
into one step index; the input below is the plain nested loop, and relies on the generator to rebuild both (NEED M12, M13).
"""
from tilelang.hexagon import language as H
from tw import language as W

f16, f32 = "float16", "float32"
ROW = H.layout.row_major()
A128 = W.tile_layout("row", rows=64, cols=128); A64 = W.tile_layout("row", rows=64, cols=64)
AT = W.tile_layout("row", rows=128, cols=64)
W128 = W.tile_layout("column", rows=128, cols=64); W64 = W.tile_layout("column", rows=64, cols=64)
S_ = 64   # chunk length (algorithmic constant)


# ---- once per kernel ---------------------------------------------------------------------
@W.coord(out={"hv": W.buf(f32, ROW, shape=lambda hpad: (2, hpad))})        # NEED(M15): coordinator statements (H.fill / H.copy, kernel.py:293-295)
def pad_heads(a, dt_bias, heads, hpad): ...

# ---- per head batch -----------------------------------------------------------------------
@W.block(lanes=True, out={"S": W.lane_buf(f32, ROW, (128, 64))}, parallel_over="heads")   # DMA s0 + transpose inside the worker
def job_init(tid, nworkers, b, s0, h0, nb): ...                             # 74-82   (state S^T [N][P], one per resident head)

@W.block(lanes=True, writes=("s1",))
def job_final(tid, nworkers, b, s1, h0, nb): ...                            # 85-93

# ---- per window (hoisted above the chunk loop) --------------------------------------------
@W.block(out={"ct": W.buf(f16, A128, shape=lambda win, groups: (win * groups, 64, 128)),
              "btt": W.buf(f16, AT, shape=lambda win, groups: (win * groups, 128, 64)),
              "bwt": W.buf(f16, W128, shape=lambda win, groups: (win * groups, 128, 64)),
              "cumT": W.buf(f32, ROW, shape=lambda win, hpad: (win, hpad, 64)),
              "dtsT": W.buf(f32, ROW, shape=lambda win, hpad: (win, hpad, 64))},
         domain=lambda win, groups: win * (groups + 1))                     # NEED(M21): heterogeneous items (group items + one scalar item per chunk)
def job_prep(tid, nworkers, b, bm, cm, dt, c0, nwc, groups, heads): ...    # 97-148 (DMA of bm, cm, dt inside)

@W.block(out={"cb32": W.buf(f32, ROW, shape=lambda win, groups: (win * groups, 64, 64))})
def job_unpack(tid, nworkers, b, n_items): ...                              # 151-157

# ---- per step (chunk, sub-batch of <=workers heads) ----------------------------------------
@W.block(lanes=True,
         out={"mt": W.lane_buf(f16, A64, (64, 64)), "xct": W.lane_buf(f16, W64, (64, 64)),
              "xwct": W.lane_buf(f16, W64, (64, 64)), "sct": W.lane_buf(f16, W128, (128, 64))})
def phase_a(tid, b, s, w, wg, h, hl, tx): ...                               # 186-216; reads cb32[wg], cumT, dtsT, state[hl]; DMA x inside (NEED M13/M20)

@W.block(lanes=True, updates=("S",), writes=("y",))
def phase_b(tid, b, y, s, w, h, hl, t0): ...                                # 220-243; reads ydt, yot, dst, cumT; DMA y inside, never waited (UNKNOWN: who guarantees y32 reuse)


# ENTRY-BEGIN
@W.kernel
def mamba2_prefill(x, dt, a, bm, cm, dt_bias, s0, y, s1, tokens=960, heads=48, groups=1, hpad=64):
    hv = pad_heads(a, dt_bias, heads, hpad)
    for hb in W.tiles(heads, size=W.RESIDENT):                              # NEED(M2): resident head count chosen by capacity, author value 48
        S = W.state(init=job_init(s0, hb), flush=job_final)                 # NEED(M4)
        for win in W.tiles(tokens, size=W.WINDOW * 64):                     # NEED(M14): two-level tiling; window = chunks prepared together
            ct, btt, bwt, cumT, dtsT = job_prep(bm, cm, dt, hv, win)
            for wg in W.each(win.chunks * groups):
                cbt = W.matmul(ct[wg], bwt[wg], mma_mode="shallow")
            cb32 = job_unpack(cbt)
            for c in W.tiles(win, size=64):
                for kb in W.tiles(hb, size=W.WORKERS, lanes=True):          # NEED(M12): pipeline over the *flattened* (c, kb) domain; carried S has distance nsub
                    mt, xct, xwct, sct = phase_a(x, cb32, cumT, dtsT, S, c, kb)
                    with W.group(per_lane=True):                            # NEED(M11): 3 products of one head in one hmx_batch
                        Yd = W.matmul(mt, xct, mma_mode="shallow")
                        Yo = W.matmul(ct[c, (hb + W.lane) // (heads // groups)], sct, mma_mode="shallow")
                        dS = W.matmul(btt[c, (hb + W.lane) // (heads // groups)], xwct, mma_mode="shallow")
                    S = phase_b(Yd, Yo, dS, cumT, S, y, c, kb)
# ENTRY-END
