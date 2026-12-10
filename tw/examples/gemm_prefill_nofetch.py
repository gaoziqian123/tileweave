"""GEMM prefill written with serial semantics (perturbation b: no fetch block; prepare_weight reads the external tensor)."""
from __future__ import annotations

from tilelang.hexagon import language as H
from tw import language as TW

ROW = H.layout.row_major()
A32 = H.layout.tile32(zip=2, tile_order="row")
B32 = H.layout.tile32(zip=2, tile_order="row", inner_transpose=True)


@TW.block(out={"A": TW.buf("float16", A32, shape=lambda X: X.shape)},
          scratch={"staging": TW.buf("float16", ROW, shape=lambda nworkers, valid_k: (nworkers, 1, 2, valid_k))},
          work=lambda rows: H.ceildiv(rows, 2))
def prepare_activation(tid, nworkers, X, staging, A, first_row, rows, k0, valid_k):
    for task in H.serial(tid * 2, H.ceildiv(rows, 32) * 32, nworkers * 2):
        count = H.max(0, H.min(2, rows - task))
        H.fill(staging[tid, 0, :, :], 0)
        ready = H.alloc_ticket_array(2, engine="dma")
        if count > 0:
            ready[0] = H.dma_submit(
                dst=staging[tid, 0, :count, :valid_k],
                src=X[first_row + task:first_row + task + count, k0:k0 + valid_k],
            )
            H.wait_dma(ready[0])
        H.convert_layout(
            src=staging[tid, 0, :, :],
            dst=A[task:task + 2, :valid_k],
            layout=A32, valid_rows=2, fill=0,
        )


@TW.block(out={"packed": TW.buf("float16", B32, shape=lambda weight: weight.shape)},
          work=lambda cols, K: (cols // 32) * (K // 32))
def prepare_weight(tid, nworkers, weight, packed, first_col, cols, K):
    count = H.ceildiv((cols // 32) * (K // 32), nworkers)
    first = H.min(tid * count, (cols // 32) * (K // 32))
    last = H.min((tid + 1) * count, (cols // 32) * (K // 32))
    H.convert_layout(src=weight[first_col:first_col + cols, :K], dst=packed, layout=B32,
                     tiles=H.region(first, last - first), packing="scatter_f16_tiles")


@TW.block(writes=("output",), work=lambda rows: rows // 2)
def store_output(tid, nworkers, packed, output, first_row, first_col, rows, cols, BC):
    for pair in H.serial(tid, rows // 2, nworkers):
        row = pair * 2
        for col in H.serial(0, cols, 32):
            H.copy(
                dst=output[first_row + row:first_row + row + 2, first_col + col:first_col + col + 32],
                src=packed[row:row + 2, col:col + 32], cast="float32",
                numeric="unpack_pair_f16_f32",
            )
    if tid == 0 and rows % 2 != 0:
        for col in H.serial(0, cols, 32):
            H.copy(
                dst=output[first_row + rows - 1:first_row + rows, first_col + col:first_col + col + 32],
                src=packed[rows - 1:rows, col:col + 32], cast="float32",
                numeric="unpack_pair_f16_f32",
            )


@TW.kernel
def gemm_prefill(X: H.Tensor, W: H.Tensor, Y: H.Tensor, M: H.Dynamic(max=1024) = 960, N=4096, K=4096):
    for mr in TW.tiles(M):
        A = prepare_activation(X[mr, :K], mr.start, mr.valid, 0, K)
        for chunk in TW.tiles(N):
            B = prepare_weight(W[chunk, :K], chunk.start, chunk.valid, K)
            C = TW.matmul(A, B, transpose_rhs=True, scale=1.0)
            store_output(C, Y[mr, chunk], mr.start, chunk.start, mr.valid, chunk.size, chunk.size)
