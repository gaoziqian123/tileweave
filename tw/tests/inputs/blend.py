from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()


@TW.block(out={"lt": TW.buf("float16", TW.tile_layout(order="row", padded=True), shape=lambda: (rmax, 64))}, tail="split", pad_tail=("lt",))
def pack_left(tid, nworkers, src, lt, n, layout):
    for r in H.serial(tid * 2, n, nworkers * 2):
        H.convert_layout(src[r:r + 2, :], lt[r:r + 2, :], layout=layout)


@TW.block(out={"rt": TW.buf("float16", TW.tile_layout(order="row", inner_transpose=True), shape=lambda r_raw: r_raw.shape)}, tail="split")
def pack_right(tid, nworkers, r_raw, rt, n, layout):
    if tid == 0:
        H.convert_layout(r_raw, rt, layout=layout, valid_rows=n, fill=0)


@TW.block(out={"ct": TW.buf("float16", TW.tile_layout(order="column"), shape=lambda c_raw: c_raw.shape)}, tail="split")
def pack_cols(tid, nworkers, c_raw, ct, n, layout):
    for pair in H.serial(tid, H.ceildiv(n, 2), nworkers):
        H.convert_layout(c_raw[2 * pair:2 * pair + 2, :], ct[2 * pair:2 * pair + 2, :], layout=layout, valid_rows=n - 2 * pair, fill=0)


@TW.block(out={"wt": TW.buf("float16", TW.tile_layout(order="row", padded=True), shape=lambda g: g.shape),
               "sc": TW.buf("float16", ROW, shape=lambda: (rmax // 32, 32, 32), init=0)},
          updates=("peak",), tail="split", pad_tail=("wt@rows",))
def weigh(tid, nworkers, g, wt, peak, sc, rows, n, CB):
    for r in H.serial(tid, rows, nworkers):
        v = H.load_vector(g[r, :n], shape=(CB,), fill=0)
        H.store_vector(peak[r:r + 1], H.max(H.load_vector(peak[r:r + 1]), H.reduce_max(v)))
        H.store_vector(wt[r, :CB], v)


@TW.block(writes=("dst",))
def emit_rows(tid, nworkers, src, dst, n):
    for r in H.serial(tid, n, nworkers):
        H.copy(dst=dst[r, :], src=src[r, :], cast="float32")


@TW.kernel
def blend(L: H.Tensor, R: H.Tensor, Cc: H.Tensor, res: H.Tensor, n: H.Dynamic(max=1024) = 768):
    rmax = H.align_up(rb.size, 32)
    for rb in TW.tiles(n):
        rows = H.align_up(rb.valid, 32)
        l_raw = TW.fetch(L[rb, :], shape=(rb.size, 64), clip=True)
        lt = pack_left(l_raw, rb.valid, lt.layout)
        peak = TW.state((H.align_up(rmax, 64),), "float32", init=0.0)
        acc = TW.state((rmax, 64), "float16", layout=TW.tile_layout(order="column", padded=True), init=0)
        for cb in TW.tiles(n):
            r_raw = TW.fetch(R[cb, :], shape=(cb.size, 64), clip=True)
            c_raw = TW.fetch(Cc[cb, :], shape=(cb.size, 64), clip=True)
            rt = pack_right(r_raw, cb.valid, rt.layout)
            ct = pack_cols(c_raw, cb.valid, ct.layout)
            g = TW.matmul(lt, rt, transpose_rhs=True, scale=1.0, out_layout=TW.tile_layout(order="row", padded=True), valid_m=rows, valid_n=cb.valid, valid_k=64)
            wt, sc = weigh(g, peak, rb.valid, cb.valid, cb.size)
            acc = TW.matmul(wt, ct, prefix=(sc, acc), valid_m=rows, valid_n=64, valid_k=cb.valid)
        emit_rows(acc[:rb.valid, :], res[rb, :], rb.valid)
