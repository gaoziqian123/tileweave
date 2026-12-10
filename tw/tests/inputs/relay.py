from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()


@TW.block(writes=("ga", "gb"))
def prime(tid, nworkers, b, coef, n):
    for k in H.serial(tid, n, nworkers):
        H.copy(dst=b.ga[k], src=coef[k, :, :], cast="float16")
        H.copy(dst=b.gb[k], src=coef[k, :, :], cast="float16")


@TW.block(reads=("gain", "total@lanes"), writes=("inp", "lhs", "rhs"))
def feed(tid, nworkers, b, src, s, base, row0):
    t = H.dma_submit(dst=b.inp[tid], src=src[row0 + base + tid, :, :])
    H.copy(dst=b.rhs[s, tid], src=b.total[base + tid], cast="float16")
    H.wait_dma(t)
    H.copy(dst=b.lhs[s, tid], src=b.inp[tid], cast="float16")
    H.copy(dst=b.lhs[s, tid, 0:32, 0:32], src=b.gain[0, 0:32, 0:32])


@TW.block(reads=("prod",), writes=("wide",), updates=("total@lanes",))
def fold(tid, nworkers, b, dst, s, base):
    H.copy(dst=b.wide[tid], src=b.prod[s, tid], cast="float32")
    for r in H.serial(64):
        H.store_vector(b.total[base + tid, r, :64], H.load_vector(b.total[base + tid, r, :64]) + H.load_vector(b.wide[tid, r, :64]))


@TW.kernel
def relay(src: H.Tensor, coef: H.Tensor, dst: H.Tensor, workers: int, rows=24, steps=8, group=12):
    b = TW.record(
        ga=TW.buf("float16", TW.tile_layout("row"), (4, 64, 64)),
        gb=TW.buf("float16", TW.tile_layout("column"), (4, 64, 64)),
        gain=TW.buf("float16", TW.tile_layout("row"), (4, 64, 64)),
        inp=TW.buf("float32", ROW, (st.lanes, 64, 64)),
        wide=TW.buf("float32", ROW, (st.lanes, 64, 64)),
        lhs=TW.buf("float16", TW.tile_layout("row"), (st.slots, st.lanes, 64, 64)),
        rhs=TW.buf("float16", TW.tile_layout("column"), (st.slots, st.lanes, 64, 64)),
        prod=TW.buf("float16", TW.tile_layout("row"), (st.slots, st.lanes, 64, 64)),
        total=TW.buf("float32", ROW, (group, 64, 64)),
    )
    for gr in TW.tiles(rows):
        nb = gr.count
        prime(b, coef, 4, threads=H.min(4, workers))
        for wg in TW.each(4):
            TW.matmul(b.gain[wg], b.ga[wg], b.gb[wg], mma_mode="shallow")
        for st in TW.steps(steps, lanes=nb):
            feed(b, src, st.slot, st.start, gr.start)
            with TW.batch("mul", per_lane=True):
                TW.matmul(b.prod[st.slot, TW.lane], b.lhs[st.slot, TW.lane], b.rhs[st.slot, TW.lane], mma_mode="shallow")
            fold(b, dst, st.slot, st.start)
