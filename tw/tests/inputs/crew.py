from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()


@H.inline
def left_half(src, scr, b):
    H.store_vector(b.tmp[scr, :64], H.load_vector(b.x[src, :64]))
    H.store_vector(b.y[src, 0:32], H.load_vector(b.tmp[scr, 0:32]))


@H.inline
def right_half(src, scr, b, lo):
    H.store_vector(b.tmp[scr, :64], H.load_vector(b.x[src, :64]))
    H.store_vector(b.y[src, lo:lo + 32], H.load_vector(b.tmp[scr, 32:64]))


@TW.block(writes=("x",))
def bring(tid, nworkers, b, T, first, row):
    t = H.dma_submit(dst=b.x[tid], src=T[row, first + tid, :])
    H.wait_dma(t)


@TW.block(reads=("y",), writes=("z",))
def finish(tid, nworkers, b):
    H.store_vector(b.z[tid, :64], H.load_vector(b.y[tid, :64]) * 2.0)


@TW.kernel(marks="trace")
def crew(T: H.Tensor, U: H.Tensor, workers: int, n=640, heads=12, trace=0):
    b = TW.record(z=TW.buf("float32", ROW, (hb.lanes, 64)), x=TW.buf("float32", ROW, (hb.lanes, 64)),
                  y=TW.buf("float32", ROW, (hb.lanes, 64)), tmp=TW.buf("float32", ROW, (hb.lanes, 64)))
    for hb in TW.tiles(heads, lanes=True):
        for c in TW.tiles(n, exact=True):
            bring(b, T, hb, c.start)
            with TW.tasks("halves", reads=("x",), writes=("y", "tmp")):
                left_half(TW.lane, TW.scratch, b)
                right_half(TW.lane, TW.scratch, b, 32)
            finish(b)
            TW.store(U[c.start:c.start + 64, hb + TW.lane, :], b.z[TW.lane])
