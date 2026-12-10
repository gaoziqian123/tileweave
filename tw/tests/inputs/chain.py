from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()


@TW.block(reads=("strip",), writes=("p", "q"))
def spread(tid, nworkers, b, slot):
    H.copy(dst=b.p[tid], src=b.strip[slot, :, 0:64], cast="float16")
    H.copy(dst=b.q[tid], src=b.strip[slot, :, 0:64], cast="float16")


@TW.block(reads=("s", "u"), writes=("res",))
def gather(tid, nworkers, b):
    H.copy(dst=b.res[tid], src=b.s[tid], cast="float32")
    H.copy(dst=b.res[tid], src=b.u[tid], cast="float32")


@TW.kernel
def chain(T: H.Tensor, U: H.Tensor, workers: int, n=640, width=96):
    b = TW.record(
        strip=TW.buf("float32", ROW, (c.slots, 64, 128)),
        p=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 64)),
        q=TW.buf("float16", TW.tile_layout("column"), (hb.lanes, 64, 64)),
        r=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 64)),
        s=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 64)),
        u=TW.buf("float16", TW.tile_layout("row"), (hb.lanes, 64, 64)),
        res=TW.buf("float32", ROW, (hb.lanes, 64, 64)),
    )
    for hb in TW.tiles(12, lanes=True):
        for c in TW.tiles(n, exact=True):
            TW.fetch(b.strip[c.slot], T[c.start:c.start + 64, hb:hb + hb.count])
            spread(b, c.slot)
            with TW.batch("first", per_lane=True):
                TW.matmul(b.r[TW.lane], b.p[TW.lane], b.q[TW.lane], mma_mode="shallow")
            with TW.batch("second", per_lane=True):
                TW.matmul(b.s[TW.lane], b.r[TW.lane], b.q[TW.lane], mma_mode="shallow")
            with TW.batch("side", per_lane=True):
                TW.matmul(b.u[TW.lane], b.p[TW.lane], b.q[TW.lane], mma_mode="shallow")
            gather(b)
            TW.store(U[c.start:c.start + 64, hb + TW.lane, :], b.res[TW.lane])
