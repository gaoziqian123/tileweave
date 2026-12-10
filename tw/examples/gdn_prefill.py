"""GDN prefill (chunk 64, six resident heads), serial semantics, record style.
Worker bodies are the handwritten ones, unchanged."""
from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()


@H.inline
def half(x):
    return H.cast(x, "float16", numeric="qf32_convert")


@H.inline
def hf_sub(a, b):
    return H.sub(a, b, numeric="native_f16")


@H.inline
def prefix(v, carry):
    v = v + H.shift_lanes(v, 1)
    v = v + H.shift_lanes(v, 2)
    v = v + H.shift_lanes(v, 4)
    v = v + H.shift_lanes(v, 8)
    v = v + H.shift_lanes(v, 16)
    return v + carry


@TW.block(reads=("kr", "graw", "braw", "sr"), writes=("g", "beta", "scan", "gamma", "lam", "lamh", "k", "kp", "kh", "kt", "sh", "state"))
def phase1a(tid, nworkers, b, slot):
    H.trace_buffer(30000+tid,b.kr[slot,tid])
    H.trace_buffer(30010+tid,b.sr[tid])
    H.profile_mark(112+tid)
    H.gather_vector(b.graw[slot,:,tid],b.g[slot,tid])
    H.gather_vector(b.braw[slot,:,tid],b.beta[slot,tid])
    H.trace_buffer(30020+tid,b.g[slot,tid])
    H.trace_buffer(30030+tid,b.beta[slot,tid])
    H.profile_mark(128+tid)
    g0 = prefix(H.load_vector(b.g[slot,tid, :32]), H.broadcast(0.0, "float32", shape=(32,)))
    g1 = prefix(H.load_vector(b.g[slot,tid, 32:64]), H.broadcast_lane(g0, 31))
    H.store_vector(b.scan[tid, :32], g0)
    H.store_vector(b.scan[tid, 32:64], g1)
    H.store_vector(b.gamma[tid, :64], half(H.load_vector(b.scan[tid, :64])))
    for off in H.serial(0, 64, 32):
        gv = H.load_vector(b.scan[tid, off:off + 32])
        gv = H.clamp(gv,-20.0,0.0)
        H.store_vector(b.lam[tid, off:off + 32], H.exp(gv, numeric="hvx_f32"))
    H.store_vector(b.lamh[tid, :64], half(H.load_vector(b.lam[tid, :64])))
    H.profile_mark(144+tid)
    H.pack_f32_row_tiles(b.kr[slot,tid],b.k[tid],b.kp[tid],b.kh[tid],b.lamh[tid])
    H.convert_layout(b.kh[tid], b.kt[tid],packing="scatter_f16_tiles",tiles=H.region(0,8))
    H.profile_mark(160+tid)
    for v in H.serial(128):
        H.store_vector(b.sh[tid,v,:128],half(H.load_vector(b.sr[tid,v,:128])))
    H.convert_layout(b.sh[tid].transpose(1,0),b.state[tid])
    H.profile_mark(176+tid)
    H.trace_buffer(100+tid,b.scan[tid])
    H.trace_buffer(200+tid,b.gamma[tid])
    H.trace_buffer(300+tid,b.lam[tid])
    H.trace_buffer(400+tid,b.k[tid])
    H.trace_buffer(500+tid,b.state[tid])
    H.trace_buffer(30100+tid,b.k[tid])
    H.trace_buffer(30110+tid,b.kp[tid])
    H.trace_buffer(30120+tid,b.kt[tid])
    H.trace_buffer(30130+tid,b.kh[tid])
    H.trace_buffer(30140+tid,b.state[tid])
    H.trace_buffer(30150+tid,b.gamma[tid])
    H.trace_buffer(30160+tid,b.lam[tid])
    H.trace_buffer(30170+tid,b.lamh[tid])


@H.worker
def initialize_state(tid,nworkers,b):
    for v in H.serial(128):
        H.store_vector(b.sh[tid,v,:128],half(H.load_vector(b.sr[tid,v,:128])))
    H.convert_layout(b.sh[tid].transpose(1,0),b.state[tid])


@TW.block(reads=("qr", "gamma", "kh", "lamh"), writes=("q", "qp", "qh", "decay", "decay_a", "kc"))
def phase1b(tid, nworkers, b, slot, base, start):
    gamma_vector=H.load_vector(b.gamma[tid,:64])
    zero_vector=H.broadcast_bits(0,"float16",shape=(64,))
    neg20_vector=H.broadcast_bits(52480,"float16",shape=(64,))
    log2e_vector=H.broadcast_bits(15813,"float16",shape=(64,))
    H.trace_buffer(16000+(start//64*32+base+tid)*5,b.qr[slot,tid])
    H.trace_buffer(16001+(start//64*32+base+tid)*5,b.gamma[tid])
    H.trace_buffer(16002+(start//64*32+base+tid)*5,b.lamh[tid])
    H.pack_f32_row_tiles(b.qr[slot,tid],b.q[tid],b.qp[tid],b.qh[tid],b.lamh[tid])
    H.trace_buffer(16003+(start//64*32+base+tid)*5,b.q[tid])
    H.trace_buffer(16004+(start//64*32+base+tid)*5,b.qp[tid])
    H.trace_buffer(19000+(start//64*32+base+tid)*2,b.k[tid])
    H.trace_buffer(19001+(start//64*32+base+tid)*2,b.lam[tid])
    for t in H.serial(64):
        diff = hf_sub(H.broadcast(gamma_vector[t], "float16", shape=(64,)), gamma_vector)
        diff = H.clamp(diff,neg20_vector,zero_vector)
        if t == 4:
            H.trace_buffer(1700+tid,diff)
        scaled = diff * log2e_vector
        if t == 4:
            H.trace_buffer(1800+tid,scaled)
        ev = H.exp2(scaled, numeric="hvx_f16")
        if t == 4:
            H.trace_buffer(1900+tid,ev)
        ev = H.keep(ev, t, fill=0)
        H.store_vector(b.decay[tid, t, :64], ev)
        inclusive = H.keep(ev,t,fill=1)
        inclusive = H.keep(inclusive,t+1,fill=0)
        H.store_vector(b.decay_a[tid, t, :64], inclusive)
    H.convert_layout(b.kh[tid], b.kc[tid])
    H.trace_buffer(1100+tid,b.q[tid])
    H.trace_buffer(1200+tid,b.decay[tid])
    H.trace_buffer(1300+tid,b.kk[tid])


@TW.block(reads=("kk", "beta", "decay"), writes=("kkh", "ih", "nh", "inv", "l10", "neg"))
def phase2(tid, nworkers, b, slot):
    H.profile_mark(16+tid)
    # Every consumed row is written before use (z<t); highlanes are masked
    # before publication. lower_local receives all64complete rows below.
    inverse_rows = H.local_vector_array(shape=(32,64),dtype="float16",init=0)
    lower_local = H.local_vector_array(shape=(64,64),dtype="float16")
    beta_half = half(H.load_vector(b.beta[slot,tid,:64]))
    zero32=H.broadcast_bits(0,"float16",shape=(32,))
    zero64=H.broadcast_bits(0,"float16",shape=(64,))
    H.convert_layout(b.kk[tid], b.kkh[tid])
    H.profile_mark(64+tid)
    for t in H.serial(64):
        lv = (H.load_vector(b.kkh[tid, t, :64]) * H.load_vector(b.decay[tid, t, :64])) * beta_half[t]
        H.store_vector(lower_local[t, :64], lv)
        H.store_vector(b.ih[tid,t,:64],zero64)
    H.profile_mark(80+tid)
    for block in H.unroll(2):
        for t in H.serial(32):
            # One immutable coefficient row per recurrence, rather than
            # selecting a register from the complete 64-row array for every z.
            coefficient_row = H.load_vector(lower_local[block * 32 + t, :64])
            acc = H.load_vector(zero32[:32])
            for z in H.serial(t):
                coefficient = H.broadcast(coefficient_row[block * 32 + z], "float16", shape=(32,))
                acc = hf_sub(acc, coefficient * H.load_vector(inverse_rows[z, :32]))
            acc = H.keep(acc,t,fill=1)
            acc = H.keep(acc,t+1,fill=0)
            H.store_vector(inverse_rows[t, :32], acc)
            H.store_vector(b.ih[tid,block*32+t,block*32:block*32+32],acc)
        if block == 1:
            for t in H.serial(32):
                H.store_vector(b.nh[tid,t,:32],hf_sub(zero32,H.load_vector(inverse_rows[t,:32])))
    H.profile_mark(96+tid)
    H.convert_layout(b.ih[tid],b.inv[tid])
    H.convert_layout(b.nh[tid],b.neg[tid])
    H.convert_layout(lower_local[32:64,:32], b.l10[tid])
    H.trace_buffer(1400+tid,b.inv[tid])
    H.profile_mark(32+tid)


@TW.block(reads=("qk", "vi", "vr", "beta", "decay_a"), writes=("qkh", "vih", "ah", "prime", "a", "vp"))
def phase3(tid, nworkers, b, slot, base, start):
    H.trace_buffer(14000+(start//64*32+base+tid)*2,b.qk[tid])
    H.trace_buffer(14001+(start//64*32+base+tid)*2,b.decay_a[tid])
    H.convert_layout(b.vi[tid], b.vih[tid])
    H.convert_layout(b.qk[tid], b.qkh[tid])
    beta_vector = H.load_vector(b.beta[slot,tid,:64])
    for t in H.serial(64):
        vv = H.load_vector(b.vr[slot,tid, t, :128])
        vi = H.cast(H.load_vector(b.vih[tid, t, :128]), "float32", numeric="ieee_rne")
        H.store_vector(b.prime[tid, t, :128], half((vv - vi) * beta_vector[t]))
        H.store_vector(b.ah[tid, t, :64], H.load_vector(b.qkh[tid, t, :64]) * H.load_vector(b.decay_a[tid, t, :64]))
    H.convert_layout(b.prime[tid], b.vp[tid])
    H.convert_layout(b.ah[tid], b.a[tid])
    H.trace_buffer(12000+(start//64*32+base+tid)*2,b.a[tid])
    H.trace_buffer(3000+tid,b.inv[tid])
    H.trace_buffer(1500+tid,b.vi[tid])
    H.trace_buffer(1600+tid,b.vp[tid])


@TW.block(reads=("delta", "decay_a"), writes=("dh", "prime", "dc", "dt"))
def phase4(tid, nworkers, b, base, start):
    decay_last=H.load_vector(b.decay_a[tid,63,:64])
    H.trace_buffer(30200+tid,b.delta[tid])
    H.trace_buffer(30210+tid,b.decay_a[tid,63,:64])
    H.trace_buffer(3100+tid,b.delta[tid])
    H.convert_layout(b.delta[tid], b.dh[tid])
    H.convert_layout(b.dh[tid], b.dc[tid])
    for t in H.serial(64):
        scale=H.broadcast(decay_last[t],"float16",shape=(64,))
        for col in H.serial(0,128,64):
            dv=H.load_vector(b.dh[tid,t,col:col+64])
            product=dv*scale
            H.store_vector(b.prime[tid,t,col:col+64],H.select_bits_zero(scale,H.broadcast_bits(0,"float16",shape=(64,)),product))
    H.trace_buffer(12001+(start//64*32+base+tid)*2,b.dc[tid])
    H.convert_layout(b.prime[tid].transpose(1,0), b.dt[tid])
    H.trace_buffer(30300+tid,b.dh[tid])
    H.trace_buffer(30310+tid,b.dc[tid])
    H.trace_buffer(30320+tid,b.prime[tid])
    H.trace_buffer(30330+tid,b.dt[tid])


@TW.block(reads=("oi", "oa"), writes=("vih", "dh", "out"))
def phase5(tid, nworkers, b, base, start):
    H.trace_buffer(10000+(start//64*32+base+tid)*3,b.oi[tid])
    H.trace_buffer(10001+(start//64*32+base+tid)*3,b.oa[tid])
    H.trace_buffer(3200+tid,b.oa[tid])
    H.convert_layout(b.oi[tid], b.vih[tid])
    H.convert_layout(b.oa[tid], b.dh[tid])
    H.trace_buffer(21000+(start//64*32+base+tid)*2,b.vih[tid])
    H.trace_buffer(21001+(start//64*32+base+tid)*2,b.dh[tid])
    for t in H.serial(64):
        oi = H.cast(H.load_vector(b.vih[tid, t, :128]), "float32", numeric="ieee_rne")
        oa = H.cast(H.load_vector(b.dh[tid, t, :128]), "float32", numeric="ieee_rne")
        H.store_vector(b.out[tid, t, :128], (oi + oa) * 0.08838834764831845)
    H.trace_buffer(10002+(start//64*32+base+tid)*3,b.out[tid])


@TW.block(reads=("su", "lam"), writes=("sh",), updates=("sr",))
def phase6(tid, nworkers, b, has_next):
    H.convert_layout(b.su[tid], b.sh[tid])
    for v in H.serial(128):
        old = H.load_vector(b.sr[tid, v, :128])
        update = H.cast(H.load_vector(b.sh[tid, v, :128]), "float32", numeric="ieee_rne")
        new_state=old * b.lam[tid, 63] + update
        H.store_vector(b.sr[tid, v, :128], new_state)



@TW.kernel
def gdn_prefill(Q: H.Tensor, K: H.Tensor, V: H.Tensor, gates: H.Tensor, betas: H.Tensor, S0: H.Tensor,
                S1: H.Tensor, output: H.Tensor, workers=6, tokens: H.Dynamic(max=1024, multiple_of=64) = 960,
                trace_buffers=False, profile_phases=False):
    b = TW.record(
        qr=TW.buf("float32", ROW, (2, hb.lanes, 64, 128)),
        kr=TW.buf("float32", ROW, (2, hb.lanes, 64, 128)),
        vr=TW.buf("float32", ROW, (2, hb.lanes, 64, 128)),
        sr=TW.buf("float32", ROW, (hb.lanes, 128, 128)),
        g=TW.buf("float32", ROW, (c.slots, hb.lanes, 64)),
        beta=TW.buf("float32", ROW, (c.slots, hb.lanes, 64)),
        graw=TW.buf("float32", ROW, (2, 64, hb.lanes)),
        braw=TW.buf("float32", ROW, (2, 64, hb.lanes)),
        out=TW.buf("float32", ROW, (hb.lanes, 64, 128)),
        q=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        qp=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        k=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        kp=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        kt=TW.buf("float16", TW.tile_layout("row", inner_transpose=True), (hb.lanes, 64, 128)),
        kc=TW.buf("float16", TW.tile_layout("column"), (hb.lanes, 64, 128)),
        state=TW.buf("float16", TW.tile_layout("column"), (hb.lanes, 128, 128)),
        kk=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 64)),
        qk=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 64)),
        vi=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        oi=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        inv=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 64)),
        a=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 64)),
        vp=TW.buf("float16", TW.tile_layout("column"), (hb.lanes, 64, 128)),
        delta=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        dc=TW.buf("float16", TW.tile_layout("column"), (hb.lanes, 64, 128)),
        dt=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 128, 64)),
        oa=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 128)),
        su=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 128, 128)),
        l10=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 32, 32)),
        neg=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 32, 32)),
        prod=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 32, 32)),
        scan=TW.buf("float32", ROW, (hb.lanes, 64)),
        gamma=TW.buf("float16", ROW, (hb.lanes, 64)),
        lam=TW.buf("float32", ROW, (hb.lanes, 64)),
        lamh=TW.buf("float16", ROW, (hb.lanes, 64)),
        decay=TW.buf("float16", ROW, (hb.lanes, 64, 64)),
        decay_a=TW.buf("float16", ROW, (hb.lanes, 64, 64)),
        lower=TW.buf("float16", ROW, (hb.lanes, 64, 64)),
        rows=TW.buf("float16", ROW, (hb.lanes, 32, 32)),
        kh=TW.buf("float16", ROW, (hb.lanes, 64, 128)),
        qh=TW.buf("float16", ROW, (hb.lanes, 64, 128)),
        prime=TW.buf("float16", ROW, (hb.lanes, 64, 128)),
        sh=TW.buf("float16", ROW, (hb.lanes, 128, 128)),
        kkh=TW.buf("float16", ROW, (hb.lanes, 64, 64)),
        qkh=TW.buf("float16", ROW, (hb.lanes, 64, 64)),
        vih=TW.buf("float16", ROW, (hb.lanes, 64, 128)),
        ah=TW.buf("float16", ROW, (hb.lanes, 64, 64)),
        dh=TW.buf("float16", ROW, (hb.lanes, 64, 128)),
        ih=TW.buf("float16", ROW, (hb.lanes, 64, 64)),
        nh=TW.buf("float16", ROW, (hb.lanes, 32, 32)),
    )
    for hb in TW.tiles(32, lanes=True):
        TW.fetch(b.sr[TW.lane], S0[hb + TW.lane])
        for c in TW.tiles(tokens, exact=True):
            with TW.group("ready"):
                TW.fetch(b.qr[c.slot, TW.lane], Q[c.start:c.start + 64, (hb + TW.lane) % 16, :])
                TW.fetch(b.kr[c.slot, TW.lane], K[c.start:c.start + 64, (hb + TW.lane) % 16, :])
                TW.fetch(b.vr[c.slot, TW.lane], V[c.start:c.start + 64, hb + TW.lane, :])
                TW.fetch(b.graw[c.slot], gates[c.start:c.start + 64, hb:hb + hb.count])
                TW.fetch(b.braw[c.slot], betas[c.start:c.start + 64, hb:hb + hb.count])
            phase1a(b, c.slot)
            with TW.batch("kk"):
                TW.matmul(b.kk[TW.lane], b.k[TW.lane], b.kt[TW.lane], transpose_rhs=True, mma_mode="shallow")
            with TW.batch("vi"):
                TW.matmul(b.vi[TW.lane], b.kp[TW.lane], b.state[TW.lane], mma_mode="shallow")
            phase1b(b, c.slot, hb, c.start)
            with TW.batch("qk"):
                TW.matmul(b.qk[TW.lane], b.q[TW.lane], b.kt[TW.lane], transpose_rhs=True, mma_mode="shallow")
            with TW.batch("oi"):
                TW.matmul(b.oi[TW.lane], b.qp[TW.lane], b.state[TW.lane], mma_mode="shallow")
            phase2(b, c.slot)
            with TW.batch("prod"):
                TW.matmul(b.prod[TW.lane], b.l10[TW.lane], b.inv[TW.lane, :32, :32], rhs_tile_interpretation="row_bytes", mma_mode="shallow")
            phase3(b, c.slot, hb, c.start)
            with TW.batch("inv10"):
                TW.matmul(b.inv[TW.lane, 32:64, :32], b.neg[TW.lane], b.prod[TW.lane], rhs_tile_interpretation="row_bytes", mma_mode="shallow")
            with TW.batch("delta"):
                TW.matmul(b.delta[TW.lane], b.inv[TW.lane], b.vp[TW.lane], mma_mode="shallow")
            phase4(b, hb, c.start)
            with TW.batch("oa"):
                TW.matmul(b.oa[TW.lane], b.a[TW.lane], b.dc[TW.lane], mma_mode="shallow")
            with TW.batch("su"):
                TW.matmul(b.su[TW.lane], b.dt[TW.lane], b.kc[TW.lane], mma_mode="shallow")
            phase5(b, hb, c.start)
            TW.store(output[c.start:c.start + 64, hb + TW.lane, :], b.out[TW.lane])
            phase6(b, c.has_next)
        TW.store(S1[hb + TW.lane], b.sr[TW.lane])
