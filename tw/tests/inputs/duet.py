from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()


@TW.block(reads=("ring",), writes=("acc",), engine="hmx_thread", protocol=("ring",))
def drainer(tid, nworkers, b, st, n):
    for k in H.serial(n):
        H.copy(dst=b.acc[k], src=b.ring[k % 4])


@TW.block(writes=("ring",), protocol=("ring",))
def filler(tid, nworkers, b, st, src, n):
    for k in H.serial(tid, n, nworkers):
        H.copy(dst=b.ring[k % 4], src=src[k, :])


@TW.kernel
def duet(src: H.Tensor, out: H.Tensor, workers: int, n=64):
    b = TW.record(ring=TW.buf("float32", ROW, (4, 64)), acc=TW.buf("float32", ROW, (64, 64)))
    st = TW.record(ctl=TW.buf("int32", ROW, (4,), storage="ddr"))
    drainer(b, st, n, cancel=st.ctl[0])
    filler(b, st, src, n, threads=workers)
