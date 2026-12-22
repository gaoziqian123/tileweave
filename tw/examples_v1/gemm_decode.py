"""GEMV (GEMM decode), serial semantics.  The row pipeline lives inside the worker and is
opaque to TileWeave: the entry is one fetch and one vector block."""
from __future__ import annotations

from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()


@TW.block(scratch={"weight_cache": TW.buf("float16", ROW, shape=lambda nworkers, K: (nworkers, 16, H.align_up(K, 64)))},
          writes=("Y",), threads=lambda nworkers, N: H.min(nworkers, H.ceildiv(N, 2)),
          work=lambda N: H.ceildiv(N, 2))
def gemv_worker(tid, nworkers, X, W, Y, weight_cache, N, K):
    band = H.align_up(H.ceildiv(N, nworkers), 2)
    first, last = H.min(tid * band, N), H.min((tid + 1) * band, N)
    # whole-group DMA of 8 rows: 2 slots, double buffered; group g + 1 is in flight while group g is computed.
    ready = H.alloc_ticket_array(2, engine="dma")
    for group in H.serial(0, H.min(2, H.ceildiv(last - first, 8))):
        start = first + group * 8
        count = H.min(8, last - start)
        ready[group] = H.dma_submit(
            weight_cache[tid, group * 8:group * 8 + count, :K],
            W[start:start + count, :],
        )
    for row in H.serial(first, last, 2):
        base = row - first
        slot = (base // 8) % 2
        if base % 8 == 0:
            H.wait_dma(ready[slot])
        crow = base % 16
        acc0 = H.vector(shape=(64,), dtype="float32", init=0)
        acc1 = H.vector(shape=(64,), dtype="float32", init=0)
        for k in H.serial(0, K, 64):
            valid = H.min(64, K - k)
            x = H.load_vector(X[k:k + valid], shape=(64,), fill=0)
            w0 = H.load_vector(weight_cache[tid, crow, k:k + valid], shape=(64,), fill=0)
            acc0 = H.mpyacc(acc0, w0, x, accumulate_dtype="float32")
            if row + 1 < last:
                w1 = H.load_vector(weight_cache[tid, crow + 1, k:k + valid], shape=(64,), fill=0)
                acc1 = H.mpyacc(acc1, w1, x, accumulate_dtype="float32")
        if row + 1 < last:
            sum0 = H.reduce_sum(acc0, axis=0, numeric="adjacent_qf32_descending", keepdims=True)
            sum1 = H.reduce_sum(acc1, axis=0, numeric="adjacent_qf32_descending", keepdims=True)
            Y[row] = H.extract(sum0, 0)
            Y[row + 1] = H.extract(sum1, 0)
        else:
            tail_sum = H.reduce_sum(acc0, axis=0, numeric="adjacent_qf32_ascending", keepdims=True)
            Y[row] = H.extract(tail_sum, 0)
        if (base % 8 == 6) or (row + 2 >= last):
            nxt = first + ((base // 8) + 2) * 8
            if nxt < last:
                count = H.min(8, last - nxt)
                ready[slot] = H.dma_submit(
                    weight_cache[tid, slot * 8:slot * 8 + count, :K],
                    W[nxt:nxt + count, :],
                )


@TW.kernel
def gemm_decode(X: H.Tensor, W: H.Tensor, Y: H.Tensor, N=4096, K=4096):
    x = TW.fetch(X[:K], pad=(H.align_up(K, 64),), fill=0)
    gemv_worker(x, W, Y, N, K)
