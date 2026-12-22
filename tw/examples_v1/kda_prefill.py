"""KDA prefill (chunk 64, heads resident per batch), serial semantics, record style.
Worker bodies are the handwritten ones, unchanged; transfers inside workers are opaque."""
from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()
SCALE = 0.0883883461356163
EXP_FLOOR_F16 = -20.0
EXP_FLOOR_F32 = -87.0
MID_LIMIT = 80.0
STACK = 32768


@H.inline
def half(x):
    return H.cast(x, "float16", numeric="qf32_convert")


@H.inline
def wide(x):
    return H.cast(x, "float32", numeric="ieee_rne")


@H.inline
def pack_state(b, slot):
    # R5 S^T as weight tiles: row j of S (f32) -> f16 exactly as self
    # (convert of the two 32-column halves), then the 32x32 transpose.
    for r in H.serial(128):
        H.store_vector(b.s16[slot, r, :128], half(H.load_vector(b.s[slot, r, :128])))
    H.convert_layout(b.s16[slot].transpose(1, 0), b.scol[slot])


@TW.block(writes=("s", "s16", "scol"))
def phase_init(tid, nworkers, b, s0, h0):
    H.stack_budget(STACK)
    t = H.dma_submit(dst=b.s[tid], src=s0[h0 + tid])
    H.wait_dma(t)
    pack_state(b, tid)


@TW.block(reads=("s",))
def phase_final(tid, nworkers, b, s1, h0):
    H.stack_budget(STACK)
    t = H.dma_submit(dst=s1[h0 + tid], src=b.s[tid])
    H.wait_dma(t)


@H.inline
def a_load(tid, b, q, k, v, g, beta, head, t0):
    H.stack_budget(STACK)
    tq = H.dma_submit(dst=b.q[tid], src=q[t0:t0 + 64, head, :])
    tk = H.dma_submit(dst=b.k[tid], src=k[t0:t0 + 64, head, :])
    tv = H.dma_submit(dst=b.v[tid], src=v[t0:t0 + 64, head, :])
    tg = H.dma_submit(dst=b.g[tid], src=g[t0:t0 + 64, head, :])
    # beta[t0:t0+64, head]: 64 rows of one element, source stride H*4 bytes
    tb = H.dma_submit(dst=b.beta[tid].reshape(64, 1), src=beta[t0:t0 + 64, head:head + 1],
                      src_offset=(t0 * beta.shape[1] + head) * 4, dst_offset=tid * 256,
                      rows=64, row_elements=1, src_stride=beta.shape[1] * 4, dst_stride=4)
    H.wait_dma(tb)
    if phase_marks == 2:
        H.profile_mark(20)
    # G = cumsum_t g, every step pinned to sf (self kda_a_load).
    prev = H.load_vector(b.g[tid, 0, :128])
    for t in H.serial(1, 64):
        cur = H.round_to(prev + H.load_vector(b.g[tid, t, :128]), "float32")
        H.store_vector(b.g[tid, t, :128], cur)
        prev = cur
    if phase_marks == 2:
        H.profile_mark(21)


@H.inline
def a_operands(tid, b):
    H.stack_budget(STACK)
    gc = H.load_vector(b.g[tid, 63, :128])
    # inter-chunk operands: qg = q e^G, bkg = beta (k e^G), kd = k e^(G_C - G)
    for t in H.serial(0, 64, 2):
        g0 = H.load_vector(b.g[tid, t, :128])
        g1 = H.load_vector(b.g[tid, t + 1, :128])
        eg0 = H.exp(H.max(g0, EXP_FLOOR_F16), numeric="hvx_f32")
        eg1 = H.exp(H.max(g1, EXP_FLOOR_F16), numeric="hvx_f32")
        ed0 = H.exp(H.max(gc - g0, EXP_FLOOR_F16), numeric="hvx_f32")
        ed1 = H.exp(H.max(gc - g1, EXP_FLOOR_F16), numeric="hvx_f32")
        k0 = H.load_vector(b.k[tid, t, :128])
        k1 = H.load_vector(b.k[tid, t + 1, :128])
        qg0 = H.load_vector(b.q[tid, t, :128]) * eg0
        qg1 = H.load_vector(b.q[tid, t + 1, :128]) * eg1
        bkg0 = b.beta[tid, t] * H.round_to(k0 * eg0, "float32")
        bkg1 = b.beta[tid, t + 1] * H.round_to(k1 * eg1, "float32")
        H.store_vector(b.kd16[tid, t, :128], half(k0 * ed0))
        H.store_vector(b.kd16[tid, t + 1, :128], half(k1 * ed1))
        H.zip_store(b.qg_t[tid, t:t + 2, :128], qg0, qg1, numeric="qf32_convert")
        H.zip_store(b.bkg_t[tid, t:t + 2, :128], bkg0, bkg1, numeric="qf32_convert")
    if phase_marks == 2:
        H.profile_mark(22)
    # off-diagonal sub-block (rows 32..63 x cols 0..31), reference row G_32
    gr = H.load_vector(b.g[tid, 32, :128])
    for t in H.serial(32, 64, 2):
        x0 = H.load_vector(b.g[tid, t, :128])
        x1 = H.load_vector(b.g[tid, t + 1, :128])
        f0 = H.exp(H.max(x0 - gr, EXP_FLOOR_F16), numeric="hvx_f32")
        f1 = H.exp(H.max(x1 - gr, EXP_FLOOR_F16), numeric="hvx_f32")
        lq0 = H.load_vector(b.q[tid, t, :128]) * f0
        lq1 = H.load_vector(b.q[tid, t + 1, :128]) * f1
        lk0 = b.beta[tid, t] * H.round_to(H.load_vector(b.k[tid, t, :128]) * f0, "float32")
        lk1 = b.beta[tid, t + 1] * H.round_to(H.load_vector(b.k[tid, t + 1, :128]) * f1, "float32")
        H.zip_store(b.lq_t[tid, t - 32:t - 30, :128], lq0, lq1, numeric="qf32_convert")
        H.zip_store(b.lk_t[tid, t - 32:t - 30, :128], lk0, lk1, numeric="qf32_convert")
    if phase_marks == 2:
        H.profile_mark(23)
    for j in H.serial(32):
        gj = H.load_vector(b.g[tid, j, :128])
        rk = H.load_vector(b.k[tid, j, :128]) * H.exp(H.max(gr - gj, EXP_FLOOR_F16), numeric="hvx_f32")
        H.store_vector(b.rk16[tid, j, :128], half(rk))
    if phase_marks == 2:
        H.profile_mark(24)
    H.convert_layout(b.rk16[tid], b.rk_ct[tid], packing="scatter_f16_tiles", tiles=H.region(0, 4))
    H.convert_layout(b.kd16[tid], b.kd_ct[tid])
    # diagonal tiles of A_qk / T start from zero above the diagonal block
    H.fill(b.aqk_t[tid, 0:32, 32:64], 0.0)
    H.fill(b.t_t[tid, 0:32, 32:64], 0.0)
    if phase_marks == 2:
        H.profile_mark(25)


@H.inline
def diag_block(src, scr, b, blk):
    """Diagonal 32x32 block blk of head slot src, scratch of slot scr."""
    H.stack_budget(STACK)
    b0 = blk * 32
    gm = H.load_vector(b.g[src, b0 + 16, :128])
    # per-channel max |G_i - G_mid| -> fallback channels (dev > 80)
    dev = H.broadcast(0.0, "float32", shape=(128,))
    for i in H.serial(32):
        dev = H.max(dev, H.abs(H.load_vector(b.g[src, b0 + i, :128]) - gm))
    # per-channel scan from a function-local copy (self: float devs[128] on
    # the stack): scalar reads of VTCM are slow
    devs = H.alloc_scalar_array(128, "float32")
    H.store_vector(devs[:128], dev)
    fbl = H.alloc_scalar_array(128, "int32")
    n_fb = H.scalar("int32", 0)
    for c in H.serial(128):
        if devs[c] > MID_LIMIT:
            fbl[n_fb] = c
            n_fb = n_fb + 1
    if phase_marks == 2:
        H.profile_mark(26)
    # midpoint factors, +0 on the fallback channels
    for i in H.serial(32):
        ex = H.select(dev > MID_LIMIT, 0.0, H.load_vector(b.g[src, b0 + i, :128]) - gm)
        left = H.exp(ex, numeric="hvx_f32")
        right = H.exp(H.neg(ex), numeric="hvx_f32")
        H.store_vector(b.ql[scr, i, :128], H.select(dev > MID_LIMIT, 0.0, H.load_vector(b.q[src, b0 + i, :128]) * left))
        H.store_vector(b.kl[scr, i, :128], H.select(dev > MID_LIMIT, 0.0, H.load_vector(b.k[src, b0 + i, :128]) * left))
        H.store_vector(b.kr[scr, i, :128], H.select(dev > MID_LIMIT, 0.0, H.load_vector(b.k[src, b0 + i, :128]) * right))
    if phase_marks == 2:
        H.profile_mark(27)
    H.convert_layout(b.kr[scr].transpose(1, 0), b.krt[scr])
    H.convert_layout(b.ql[scr].transpose(1, 0), b.qlt[scr])
    H.convert_layout(b.kl[scr].transpose(1, 0), b.klt[scr])
    if n_fb > 0:
        H.convert_layout(b.k[src, b0:b0 + 32, :].transpose(1, 0), b.kt[scr])
        H.convert_layout(b.g[src, b0:b0 + 32, :].transpose(1, 0), b.gt[scr])
        H.convert_layout(b.q[src, b0:b0 + 32, :].transpose(1, 0), b.qt[scr])
    if phase_marks == 2:
        H.profile_mark(28)
    # main channel sums as diagonals: lane j = (row j, column (j+s)%32)
    for s0 in H.serial(0, 32, 4):
        aq = H.local_vector_array(shape=(4, 32), dtype="float32", init=0.0)
        ak = H.local_vector_array(shape=(4, 32), dtype="float32", init=0.0)
        for c in H.serial(128):
            kr = H.load_vector(b.krt[scr, c, :32])
            ql = H.load_vector(b.qlt[scr, c, :32])
            kl = H.load_vector(b.klt[scr, c, :32])
            for u in H.unroll(4):
                krs = H.rotate_lanes(kr, s0 + u)
                H.store_vector(aq[u, :32], H.load_vector(aq[u, :32]) + ql * krs)
                H.store_vector(ak[u, :32], H.load_vector(ak[u, :32]) + kl * krs)
        for u in H.unroll(4):
            H.store_vector(b.dq[scr, s0 + u, :32], H.load_vector(aq[u, :32]))
            H.store_vector(b.dk[scr, s0 + u, :32], H.load_vector(ak[u, :32]))
    # diagonals -> rows: after the transpose row i lane s = X[i][(i+s)%32]
    H.convert_layout(b.dq[scr].transpose(1, 0), b.dqt[scr])
    H.convert_layout(b.dk[scr].transpose(1, 0), b.dkt[scr])
    for i in H.serial(32):
        H.store_vector(b.dqt[scr, i, :32], H.rotate_lanes(H.load_vector(b.dqt[scr, i, :32]), (32 - i) % 32))
        H.store_vector(b.dkt[scr, i, :32], H.rotate_lanes(H.load_vector(b.dkt[scr, i, :32]), (32 - i) % 32))
    if phase_marks == 2:
        H.profile_mark(29)
    # fallback channels in row form, two rows per pass, products pinned to sf
    if n_fb > 0:
        for i in H.serial(0, 32, 2):
            aq0 = H.load_vector(b.dqt[scr, i, :32])
            ak0 = H.load_vector(b.dkt[scr, i, :32])
            aq1 = H.load_vector(b.dqt[scr, i + 1, :32])
            ak1 = H.load_vector(b.dkt[scr, i + 1, :32])
            for f in H.serial(n_fb):
                c = fbl[f]
                gt = H.load_vector(b.gt[scr, c, :32])
                kt = H.load_vector(b.kt[scr, c, :32])
                qt = H.load_vector(b.qt[scr, c, :32])
                d0 = H.min(H.max(H.broadcast_lane(gt, i) - gt, EXP_FLOOR_F32), 0.0)
                d1 = H.min(H.max(H.broadcast_lane(gt, i + 1) - gt, EXP_FLOOR_F32), 0.0)
                kw0 = kt * H.exp(d0, numeric="hvx_f32")
                kw1 = kt * H.exp(d1, numeric="hvx_f32")
                aq0 = aq0 + H.round_to(H.broadcast_lane(qt, i) * kw0, "float32")
                ak0 = ak0 + H.round_to(H.broadcast_lane(kt, i) * kw0, "float32")
                aq1 = aq1 + H.round_to(H.broadcast_lane(qt, i + 1) * kw1, "float32")
                ak1 = ak1 + H.round_to(H.broadcast_lane(kt, i + 1) * kw1, "float32")
            H.store_vector(b.dqt[scr, i, :32], aq0)
            H.store_vector(b.dkt[scr, i, :32], ak0)
            H.store_vector(b.dqt[scr, i + 1, :32], aq1)
            H.store_vector(b.dkt[scr, i + 1, :32], ak1)
    if phase_marks == 2:
        H.profile_mark(30)
    # A_qk diagonal tile (R10) and the strict-lower beta*A_kk rows L
    vbeta = H.load_vector(b.beta[src, b0:b0 + 32])
    for i in H.serial(0, 32, 2):
        aq0 = H.keep(H.load_vector(b.dqt[scr, i, :32]), i + 1, fill=0.0)
        aq1 = H.keep(H.load_vector(b.dqt[scr, i + 1, :32]), i + 2, fill=0.0)
        H.zip_store(b.aqk_t[src, b0 + i:b0 + i + 2, b0:b0 + 32], aq0, aq1, numeric="qf32_convert")
        H.store_vector(b.lrow[scr, i, :32], H.keep(H.broadcast_lane(vbeta, i) * H.load_vector(b.dkt[scr, i, :32]), i, fill=0.0))
        H.store_vector(b.lrow[scr, i + 1, :32], H.keep(H.broadcast_lane(vbeta, i + 1) * H.load_vector(b.dkt[scr, i + 1, :32]), i + 1, fill=0.0))
    if phase_marks == 2:
        H.profile_mark(31)
    # T_II = (I + L)^-1 by row forward substitution (rows in tr)
    for i in H.serial(0, 32, 2):
        acc0 = H.keep(H.keep(H.broadcast(0.0, "float32", shape=(32,)), i, fill=1.0), i + 1, fill=0.0)
        acc1 = H.keep(H.keep(H.broadcast(0.0, "float32", shape=(32,)), i + 1, fill=1.0), i + 2, fill=0.0)
        l0 = H.load_vector(b.lrow[scr, i, :32])
        l1 = H.load_vector(b.lrow[scr, i + 1, :32])
        for j in H.serial(i):
            tj = H.load_vector(b.tr[scr, j, :32])
            acc0 = acc0 - H.broadcast_lane(l0, j) * tj
            acc1 = acc1 - H.broadcast_lane(l1, j) * tj
        H.store_vector(b.tr[scr, i, :32], acc0)
        H.store_vector(b.tr[scr, i + 1, :32], acc1 - H.broadcast_lane(l1, i) * acc0)
    for r in H.serial(16):
        tr0 = H.load_vector(b.tr[scr, 2 * r, :32])
        tr1 = H.load_vector(b.tr[scr, 2 * r + 1, :32])
        H.zip_store(b.t_t[src, b0 + 2 * r:b0 + 2 * r + 2, b0:b0 + 32], tr0, tr1, numeric="qf32_convert")
        if blk == 1:
            H.zip_store(b.negt11_t[src, 2 * r:2 * r + 2, :32], H.neg(tr0), H.neg(tr1), numeric="qf32_convert")
    if phase_marks == 2:
        H.profile_mark(32)


@TW.block(writes=("q", "k", "v", "g", "beta"))
def phase_a_load(tid, nworkers, b, q, k, v, g, beta, h0, t0):
    H.stack_budget(STACK)
    a_load(tid, b, q, k, v, g, beta, h0 + tid, t0)


@TW.block(reads=("p_t", "v", "beta"), writes=("f32a", "r16", "r_ct"))
def phase_b(tid, nworkers, b):
    H.stack_budget(STACK)
    # P tiles -> f32 rows (self kda_unpack_64xD_f32): one packed register
    # expands both rows of a pair (explicit unpack_pair_f16_f32 policy)
    H.copy(dst=b.f32a[tid], src=b.p_t[tid], cast="float32", numeric="unpack_pair_f16_f32")
    if phase_marks == 2:
        H.profile_mark(33)
    for t in H.serial(64):
        r = b.beta[tid, t] * H.load_vector(b.v[tid, t, :128]) - H.load_vector(b.f32a[tid, t, :128])
        H.store_vector(b.r16[tid, t, :128], half(r))
    if phase_marks == 2:
        H.profile_mark(34)
    H.convert_layout(b.r16[tid], b.r_ct[tid])
    if phase_marks == 2:
        H.profile_mark(35)


@TW.block(reads=("vnew_t",), writes=("vnew16", "vnew_ct", "vnewt_t"))
def phase_c(tid, nworkers, b):
    H.stack_budget(STACK)
    for t in H.serial(64):
        H.store_vector(b.vnew16[tid, t, :128], H.load_vector(b.vnew_t[tid, t, :128]))
    if phase_marks == 2:
        H.profile_mark(36)
    H.convert_layout(b.vnew16[tid], b.vnew_ct[tid])
    H.convert_layout(b.vnew16[tid].transpose(1, 0), b.vnewt_t[tid])
    if phase_marks == 2:
        H.profile_mark(37)


@TW.block(reads=("ds_t", "ointer_t", "ointra_t", "g"), writes=("ds32", "f32a", "f32b", "s16", "scol"), updates=("s",))
def phase_d(tid, nworkers, b, o, h0, t0, has_next):
    H.stack_budget(STACK)
    H.copy(dst=b.f32a[tid], src=b.ointer_t[tid], cast="float32", numeric="unpack_pair_f16_f32")
    H.copy(dst=b.f32b[tid], src=b.ointra_t[tid], cast="float32", numeric="unpack_pair_f16_f32")
    if phase_marks == 2:
        H.profile_mark(38)
    for t in H.serial(64):
        H.store_vector(b.f32a[tid, t, :128],
                       (H.load_vector(b.f32a[tid, t, :128]) + H.load_vector(b.f32b[tid, t, :128])) * SCALE)
    to = H.dma_submit(dst=o[t0:t0 + 64, h0 + tid, :], src=b.f32a[tid])
    H.wait_dma(to)
    if phase_marks == 2:
        H.profile_mark(39)
    H.copy(dst=b.ds32[tid], src=b.ds_t[tid], cast="float32", numeric="unpack_pair_f16_f32")
    if phase_marks == 2:
        H.profile_mark(40)
    decay = H.exp(H.max(H.load_vector(b.g[tid, 63, :128]), EXP_FLOOR_F32), numeric="hvx_f32")
    for r in H.serial(128):
        H.store_vector(b.s[tid, r, :128], H.load_vector(b.s[tid, r, :128]) * decay + H.load_vector(b.ds32[tid, r, :128]))
    if phase_marks == 2:
        H.profile_mark(41)
    if has_next:
        pack_state(b, tid)
    if phase_marks == 2:
        H.profile_mark(42)


@TW.kernel(marks="phase_marks")
def kda_prefill(q: H.Tensor, k: H.Tensor, v: H.Tensor, g: H.Tensor, beta: H.Tensor,
                s0: H.Tensor, o: H.Tensor, s1: H.Tensor, workers: int, tokens=960, heads=32,
                phase_marks=False):
    b = TW.record(
        q=TW.buf("float32", ROW, (hb.lanes, 64, 128)),
        k=TW.buf("float32", ROW, (hb.lanes, 64, 128)),
        v=TW.buf("float32", ROW, (hb.lanes, 64, 128)),
        g=TW.buf("float32", ROW, (hb.lanes, 64, 128)),
        beta=TW.buf("float32", ROW, (hb.lanes, 64)),
        s=TW.buf("float32", ROW, (hb.lanes, 128, 128)),
        f32a=TW.buf("float32", ROW, (hb.lanes, 64, 128)),
        f32b=TW.buf("float32", ROW, (hb.lanes, 64, 128)),
        ds32=TW.buf("float32", ROW, (hb.lanes, 128, 128)),
        ql=TW.buf("float32", ROW, (hb.lanes, 32, 128)),
        kl=TW.buf("float32", ROW, (hb.lanes, 32, 128)),
        kr=TW.buf("float32", ROW, (hb.lanes, 32, 128)),
        qlt=TW.buf("float32", ROW, (hb.lanes, 128, 32)),
        klt=TW.buf("float32", ROW, (hb.lanes, 128, 32)),
        krt=TW.buf("float32", ROW, (hb.lanes, 128, 32)),
        kt=TW.buf("float32", ROW, (hb.lanes, 128, 32)),
        gt=TW.buf("float32", ROW, (hb.lanes, 128, 32)),
        qt=TW.buf("float32", ROW, (hb.lanes, 128, 32)),
        dq=TW.buf("float32", ROW, (hb.lanes, 32, 32)),
        dk=TW.buf("float32", ROW, (hb.lanes, 32, 32)),
        dqt=TW.buf("float32", ROW, (hb.lanes, 32, 32)),
        dkt=TW.buf("float32", ROW, (hb.lanes, 32, 32)),
        lrow=TW.buf("float32", ROW, (hb.lanes, 32, 32)),
        tr=TW.buf("float32", ROW, (hb.lanes, 32, 32)),
        devs=TW.buf("float32", ROW, (hb.lanes, 128)),
        s16=TW.buf("float16", ROW, (hb.lanes, 128, 128)),
        scol=TW.buf("float16", TW.tile_layout("column"), (hb.lanes, 128, 128)),
        qg_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        bkg_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        kd16=TW.buf("float16", ROW, (hb.lanes, 64, 128)),
        kd_ct=TW.buf("float16", TW.tile_layout("column"), (hb.lanes, 64, 128)),
        lq_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 32, 128)),
        lk_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 32, 128)),
        rk16=TW.buf("float16", ROW, (hb.lanes, 32, 128)),
        rk_ct=TW.buf("float16", TW.tile_layout("row", inner_transpose=True), (hb.lanes, 32, 128)),
        aqk_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 64)),
        t_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 64)),
        akk10_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 32, 32)),
        x_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 32, 32)),
        negt11_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 32, 32)),
        p_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        ointer_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        r16=TW.buf("float16", ROW, (hb.lanes, 64, 128)),
        r_ct=TW.buf("float16", TW.tile_layout("column"), (hb.lanes, 64, 128)),
        vnew_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        vnew16=TW.buf("float16", ROW, (hb.lanes, 64, 128)),
        vnew_ct=TW.buf("float16", TW.tile_layout("column"), (hb.lanes, 64, 128)),
        vnewt_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 128, 64)),
        ointra_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        ds_t=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 128, 128)),
    )
    for hb in TW.tiles(heads, lanes=True):
        phase_init(b, s0, hb)
        for c in TW.tiles(tokens, exact=True):
            phase_a_load(b, q, k, v, g, beta, hb, c.start)
            with TW.tasks("phase_a", reads=("q", "k", "g", "beta"),
                          writes=("aqk_t", "bkg_t", "kd16", "kd_ct", "lk_t", "lq_t", "qg_t", "rk16", "rk_ct", "t_t", "dk", "dkt", "dq", "dqt",
                                  "gt", "kl", "klt", "kr", "krt", "kt", "lrow", "negt11_t", "ql", "qlt", "qt", "tr")):
                a_operands(TW.lane, b)
                diag_block(TW.lane, TW.scratch, b, 0)
                diag_block(TW.lane, TW.scratch, b, 1)
            with TW.batch("h1", per_lane=True):
                TW.matmul(b.p_t[TW.lane], b.bkg_t[TW.lane], b.scol[TW.lane], mma_mode="shallow")
                TW.matmul(b.ointer_t[TW.lane], b.qg_t[TW.lane], b.scol[TW.lane], mma_mode="shallow")
                TW.matmul(b.aqk_t[TW.lane, 32:64, 0:32], b.lq_t[TW.lane], b.rk_ct[TW.lane], transpose_rhs=True, mma_mode="shallow")
                TW.matmul(b.akk10_t[TW.lane], b.lk_t[TW.lane], b.rk_ct[TW.lane], transpose_rhs=True, mma_mode="shallow")
                TW.matmul(b.x_t[TW.lane], b.akk10_t[TW.lane], b.t_t[TW.lane, 0:32, 0:32], rhs_tile_interpretation="row_bytes", mma_mode="shallow")
                TW.matmul(b.t_t[TW.lane, 32:64, 0:32], b.negt11_t[TW.lane], b.x_t[TW.lane], rhs_tile_interpretation="row_bytes", mma_mode="shallow")
            phase_b(b)
            with TW.batch("h2", per_lane=True):
                TW.matmul(b.vnew_t[TW.lane], b.t_t[TW.lane], b.r_ct[TW.lane], mma_mode="shallow")
            phase_c(b)
            with TW.batch("h3", per_lane=True):
                TW.matmul(b.ointra_t[TW.lane], b.aqk_t[TW.lane], b.vnew_ct[TW.lane], mma_mode="shallow")
                TW.matmul(b.ds_t[TW.lane], b.vnewt_t[TW.lane], b.kd_ct[TW.lane], mma_mode="shallow")
            phase_d(b, o, hb, c.start, c.has_next)
        phase_final(b, s1, hb)
