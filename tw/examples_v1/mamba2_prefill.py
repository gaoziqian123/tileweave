"""Mamba2 prefill (SSD, chunk 64), serial semantics, table style.
Worker bodies are the handwritten ones.  The step loop over (chunk of the window, head lane tile) is written
serially: A stage, HMX batch, B stage.  The pipeline over it (delay, slots, fused dispatch, peeling) is derived."""
from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()
FLUSH = -64
SOFTPLUS_LIMIT = 20.0
STACK = 32768
JOBS = 6


@H.inline
def half(x):
    return H.cast(x, "float16", numeric="qf32_convert")


@H.inline
def expf(x):
    return H.exp(x, numeric="hvx_f32", underflow_flush_log2=FLUSH)


@TW.block(writes=("state", "s32"))
def job_init(tid, nworkers, b, s0, h0, nb):
    H.stack_budget(STACK)
    for k in H.serial((nb + nworkers - 1) // nworkers):
        hl = tid + k * nworkers
        if hl < nb:
            t = H.dma_submit(dst=b.s32[tid], src=s0[h0 + hl])
            H.wait_dma(t)
            H.convert_layout(b.s32[tid].transpose(1, 0), b.state[hl])


@TW.block(reads=("state",), writes=("s32",))
def job_final(tid, nworkers, b, s1, h0, nb):
    H.stack_budget(STACK)
    for k in H.serial((nb + nworkers - 1) // nworkers):
        hl = tid + k * nworkers
        if hl < nb:
            H.convert_layout(b.state[hl].transpose(1, 0), b.s32[tid])
            t = H.dma_submit(dst=s1[h0 + hl], src=b.s32[tid])
            H.wait_dma(t)


@H.inline
def prep_group(tid, b, bm, cm, wg, g, t0):
    """C activation tiles, B^T weight tiles (CB rhs), B^T activation tiles."""
    tb = H.dma_submit(dst=b.s32[tid], src=bm[t0:t0 + 64, g, :])
    tc = H.dma_submit(dst=b.c32[tid], src=cm[t0:t0 + 64, g, :])
    H.wait_dma(tb)
    H.wait_dma(tc)
    for l in H.serial(0, 64, 2):
        H.zip_store(b.ct[wg, l:l + 2, :128], H.load_vector(b.c32[tid, l, :128]),
                    H.load_vector(b.c32[tid, l + 1, :128]), numeric="qf32_convert")
    for s in H.serial(64):
        H.store_vector(b.b16[tid, s, :128], half(H.load_vector(b.s32[tid, s, :128])))
    H.convert_layout(b.b16[tid].transpose(1, 0), b.bwt[wg])
    H.convert_layout(b.b16[tid].transpose(1, 0), b.btt[wg])


@H.inline
def prep_scalars(tid, b, dt, w, t0, heads):
    """dt_s = softplus(dt + dt_bias) and cum = prefix(dt_s A) of one chunk, all heads."""
    hp = b.dts.shape[2]
    td = H.dma_submit(dst=b.raw[tid, :, 0:heads], src=dt[t0:t0 + 64, :])
    H.wait_dma(td)
    bias = H.load_vector(b.hv[1, :hp])
    for t in H.serial(64):
        v = H.keep(H.load_vector(b.raw[tid, t, :hp]), heads, fill=0.0) + bias
        sp = H.select(v > SOFTPLUS_LIMIT, v, H.log(1.0 + H.exp(v, numeric="hvx_f32"), numeric="hvx_f32"))
        H.store_vector(b.dts[tid, t, :hp], sp)
    a = H.load_vector(b.hv[0, :hp])
    prev = H.load_vector(b.dts[tid, 0, :hp]) * a
    H.store_vector(b.raw[tid, 0, :hp], prev)
    for t in H.serial(1, 64):
        cur = prev + H.load_vector(b.dts[tid, t, :hp]) * a
        H.store_vector(b.raw[tid, t, :hp], cur)
        prev = cur
    H.convert_layout(b.raw[tid].transpose(1, 0), b.cumT[w])
    H.convert_layout(b.dts[tid].transpose(1, 0), b.dtsT[w])


@TW.block(reads=("hv",), writes=("b16", "btt", "bwt", "c32", "ct", "cumT", "dts", "dtsT", "raw", "s32"))
def job_prep(tid, nworkers, b, bm, cm, dt, c0, nwc, groups, heads):
    H.stack_budget(STACK)
    n_items = nwc * (groups + 1)
    for k in H.serial((n_items + nworkers - 1) // nworkers):
        it = tid + k * nworkers
        if it < n_items:
            w = it // (groups + 1)
            r = it % (groups + 1)
            t0 = (c0 + w) * 64
            if r == groups:
                prep_scalars(tid, b, dt, w, t0, heads)
            else:
                prep_group(tid, b, bm, cm, w * groups + r, r, t0)


@TW.block(reads=("cbt",), writes=("cb32",))
def job_unpack(tid, nworkers, b, n_items):
    H.stack_budget(STACK)
    for k in H.serial((n_items + nworkers - 1) // nworkers):
        it = tid + k * nworkers
        if it < n_items:
            H.copy(dst=b.cb32[it], src=b.cbt[it], cast="float32", numeric="unzip_f16_f32")


@H.inline
def m_diag(tid, b, s, wg, cv, d, I):
    """Diagonal M tile (I, I): (CB * e^min(cum_l - cum_s, 0)) * dt_s, s <= l."""
    for r in H.serial(0, 32, 2):
        m0 = (H.load_vector(b.cb32[wg, 32 * I + r, 32 * I:32 * I + 32])
              * expf(H.min(H.broadcast_lane(cv, r) - cv, 0.0))) * d
        m1 = (H.load_vector(b.cb32[wg, 32 * I + r + 1, 32 * I:32 * I + 32])
              * expf(H.min(H.broadcast_lane(cv, r + 1) - cv, 0.0))) * d
        H.zip_store(b.mt[s, tid, 32 * I + r:32 * I + r + 2, 32 * I:32 * I + 32],
                    H.keep(m0, r + 1, fill=0.0), H.keep(m1, r + 2, fill=0.0), numeric="qf32_convert")


@H.inline
def x_tiles(tid, b, s, ws, J):
    """x and X~ = x (dt_s e^{cum_end - cum_s}) weight tiles, rows 32J..32J+31."""
    for r in H.serial(0, 32, 2):
        for pt in H.unroll(2):
            x0 = H.load_vector(b.x32[tid, 32 * J + r, 32 * pt:32 * pt + 32])
            x1 = H.load_vector(b.x32[tid, 32 * J + r + 1, 32 * pt:32 * pt + 32])
            H.zip_store(b.xct[s, tid, 32 * J + r:32 * J + r + 2, 32 * pt:32 * pt + 32], x0, x1,
                        numeric="qf32_convert")
            H.zip_store(b.xwct[s, tid, 32 * J + r:32 * J + r + 2, 32 * pt:32 * pt + 32],
                        x0 * H.broadcast_lane(ws, r), x1 * H.broadcast_lane(ws, r + 1), numeric="qf32_convert")


@H.inline
def phase_a(tid, b, s, w, wg, h, hl, tx):
    cv0 = H.load_vector(b.cumT[w, h, 0:32])
    cv1 = H.load_vector(b.cumT[w, h, 32:64])
    d0 = H.load_vector(b.dtsT[w, h, 0:32])
    d1 = H.load_vector(b.dtsT[w, h, 32:64])
    # M tiles [2 l][2 s]; tile (0, 1) is zero
    H.fill(b.mt[s, tid, 0:32, 32:64], 0.0)
    m_diag(tid, b, s, wg, cv0, d0, 0)
    m_diag(tid, b, s, wg, cv1, d1, 1)
    # off-diagonal tile (1, 0): a_l = e^{cum_l - cum_32}, column factor
    # e^{cum_32 - cum_31} e^{cum_31 - cum_s} dt_s
    c32 = H.broadcast_lane(cv1, 0)
    c31 = H.broadcast_lane(cv0, 31)
    al = expf(cv1 - c32)
    colf = (expf(c32 - c31) * expf(c31 - cv0)) * d0
    for r in H.serial(0, 32, 2):
        m0 = (H.load_vector(b.cb32[wg, 32 + r, 0:32]) * H.broadcast_lane(al, r)) * colf
        m1 = (H.load_vector(b.cb32[wg, 33 + r, 0:32]) * H.broadcast_lane(al, r + 1)) * colf
        H.zip_store(b.mt[s, tid, 32 + r:34 + r, 0:32], m0, m1, numeric="qf32_convert")
    # x and X~ weight tiles [2 p][2 s]
    cend = H.broadcast_lane(cv1, 31)
    ws0 = d0 * expf(cend - cv0)
    ws1 = d1 * expf(cend - cv1)
    H.wait_dma(tx)
    x_tiles(tid, b, s, ws0, 0)
    x_tiles(tid, b, s, ws1, 1)
    # fp16(S^T) weight tiles [2 p][4 n]
    for nn in H.serial(0, 128, 2):
        H.zip_store(b.sct[s, tid, nn:nn + 2, 0:64], H.load_vector(b.state[hl, nn, 0:64]),
                    H.load_vector(b.state[hl, nn + 1, 0:64]), numeric="qf32_convert")


@H.inline
def phase_b(tid, b, y, s, w, h, hl, t0):
    cv0 = H.load_vector(b.cumT[w, h, 0:32])
    cv1 = H.load_vector(b.cumT[w, h, 32:64])
    ec0 = expf(cv0)
    ec1 = expf(cv1)
    ecd = expf(H.broadcast_lane(cv1, 31))
    H.copy(dst=b.yd32[tid], src=b.ydt[s, tid], cast="float32", numeric="unzip_f16_f32")
    H.copy(dst=b.yo32[tid], src=b.yot[s, tid], cast="float32", numeric="unzip_f16_f32")
    for l in H.serial(32):
        for pt in H.unroll(2):
            H.store_vector(b.y32[tid, l, 32 * pt:32 * pt + 32],
                           H.load_vector(b.yd32[tid, l, 32 * pt:32 * pt + 32])
                           + H.load_vector(b.yo32[tid, l, 32 * pt:32 * pt + 32]) * H.broadcast_lane(ec0, l))
            H.store_vector(b.y32[tid, 32 + l, 32 * pt:32 * pt + 32],
                           H.load_vector(b.yd32[tid, 32 + l, 32 * pt:32 * pt + 32])
                           + H.load_vector(b.yo32[tid, 32 + l, 32 * pt:32 * pt + 32]) * H.broadcast_lane(ec1, l))
    H.dma_submit(dst=y[t0:t0 + 64, h, :], src=b.y32[tid])
    H.copy(dst=b.ds32[tid], src=b.dst[s, tid], cast="float32", numeric="unzip_f16_f32")
    for nn in H.serial(128):
        for pt in H.unroll(2):
            H.store_vector(b.state[hl, nn, 32 * pt:32 * pt + 32],
                           H.load_vector(b.state[hl, nn, 32 * pt:32 * pt + 32]) * ecd
                           + H.load_vector(b.ds32[tid, nn, 32 * pt:32 * pt + 32]))


@TW.block(reads=("cb32", "cumT", "dtsT", "state@lanes"), writes=("x32", "mt", "xct", "xwct", "sct"))
def stage_a(tid, nworkers, b, x, s, w, hb, h0, c0, hpg, groups):
    H.stack_budget(STACK)
    h = hb + tid
    tx = H.dma_submit(dst=b.x32[tid], src=x[(c0 + w) * 64:(c0 + w) * 64 + 64, h, :])
    phase_a(tid, b, s, w, w * groups + h // hpg, h, h - h0, tx)


@TW.block(reads=("cumT", "ydt", "yot", "dst"), writes=("yd32", "yo32", "y32", "ds32"), updates=("state@lanes",))
def stage_b(tid, nworkers, b, y, s, w, hb, h0, c0):
    H.stack_budget(STACK)
    h = hb + tid
    phase_b(tid, b, y, s, w, h, h - h0, (c0 + w) * 64)


@TW.fragment(writes=("hv",))
def load_head_vectors(b, a, dt_bias, hpad, heads):
    H.fill(b.hv[0:2, 0:hpad], 0.0)
    H.copy(dst=b.hv[0, 0:heads], src=a)
    H.copy(dst=b.hv[1, 0:heads], src=dt_bias)


@TW.kernel
def mamba2_prefill(x: H.Tensor, dt: H.Tensor, a: H.Tensor, bm: H.Tensor, cm: H.Tensor,
                   dt_bias: H.Tensor, s0: H.Tensor, y: H.Tensor, s1: H.Tensor, workers: int,
                   tokens=960, heads=48, groups=1, hpad=64, window=15, resident=48):
    b = TW.record(
        hv=TW.buf("float32", ROW, (2, hpad)),
        cumT=TW.buf("float32", ROW, (window, hpad, 64)),
        dtsT=TW.buf("float32", ROW, (window, hpad, 64)),
        ct=TW.buf("float16", TW.tile_layout("row"), (window * groups, 64, 128)),
        btt=TW.buf("float16", TW.tile_layout("row"), (window * groups, 128, 64)),
        bwt=TW.buf("float16", TW.tile_layout("column"), (window * groups, 128, 64)),
        cbt=TW.buf("float16", TW.tile_layout("row"), (window * groups, 64, 64)),
        cb32=TW.buf("float32", ROW, (window * groups, 64, 64)),
        state=TW.buf("float32", ROW, (resident, 128, 64)),
        mt=TW.buf("float16", TW.tile_layout("row"), (st.slots, st.lanes, 64, 64)),
        xct=TW.buf("float16", TW.tile_layout("column"), (st.slots, st.lanes, 64, 64)),
        xwct=TW.buf("float16", TW.tile_layout("column"), (st.slots, st.lanes, 64, 64)),
        sct=TW.buf("float16", TW.tile_layout("column"), (st.slots, st.lanes, 128, 64)),
        ydt=TW.buf("float16", TW.tile_layout("row"), (st.slots, st.lanes, 64, 64)),
        yot=TW.buf("float16", TW.tile_layout("row"), (st.slots, st.lanes, 64, 64)),
        dst=TW.buf("float16", TW.tile_layout("row"), (st.slots, st.lanes, 128, 64)),
        s32=TW.buf("float32", ROW, (JOBS, 64, 128)),
        c32=TW.buf("float32", ROW, (JOBS, 64, 128)),
        b16=TW.buf("float16", ROW, (JOBS, 64, 128)),
        raw=TW.buf("float32", ROW, (JOBS, 64, hpad)),
        dts=TW.buf("float32", ROW, (JOBS, 64, hpad)),
        x32=TW.buf("float32", ROW, (st.lanes, 64, 64)),
        y32=TW.buf("float32", ROW, (st.lanes, 64, 64)),
        yd32=TW.buf("float32", ROW, (st.lanes, 64, 64)),
        yo32=TW.buf("float32", ROW, (st.lanes, 64, 64)),
        ds32=TW.buf("float32", ROW, (st.lanes, 128, 64)),
    )
    hpg = heads // groups
    n_chunks = tokens // 64
    load_head_vectors(b, a, dt_bias, hpad, heads)
    for hr in TW.tiles(heads):
        nb = hr.count
        job_init(b, s0, hr.start, nb, threads=H.min(nb, workers))
        for cw in TW.tiles(n_chunks):
            nwc = cw.count
            job_prep(b, bm, cm, dt, cw.start, nwc, groups, heads, threads=H.min(nwc * (groups + 1), workers))
            for wg in TW.each(nwc * groups):
                TW.matmul(b.cbt[wg], b.ct[wg], b.bwt[wg], mma_mode="shallow")
            job_unpack(b, nwc * groups, threads=H.min(nwc * groups, workers))
            for st in TW.steps(nwc, lanes=nb):
                stage_a(b, x, st.slot, st.outer, hr.start + st.start, hr.start, cw.start, hpg, groups)
                with TW.batch("step", per_lane=True):
                    TW.matmul(b.ydt[st.slot, TW.lane], b.mt[st.slot, TW.lane], b.xct[st.slot, TW.lane], mma_mode="shallow")
                    TW.matmul(b.yot[st.slot, TW.lane], b.ct[st.outer * groups + (hr.start + st.start + TW.lane) // hpg],
                              b.sct[st.slot, TW.lane], mma_mode="shallow")
                    TW.matmul(b.dst[st.slot, TW.lane], b.btt[st.outer * groups + (hr.start + st.start + TW.lane) // hpg],
                              b.xwct[st.slot, TW.lane], mma_mode="shallow")
                stage_b(b, y, st.slot, st.outer, hr.start + st.start, hr.start, cw.start)
        job_final(b, s1, hr.start, nb, threads=H.min(nb, workers))
