"""gemm_prefill_packed 的 TileWeave 串行语义输入草稿（不可运行，仅供设计核对）。
写法与设计 §2.1 的 gemm_prefill 一致；区别只在权重已经是 B32，直接搬进来就能做矩阵乘。
worker 体沿用手写版 gemm_prefill_packed/kernel.py:21-56。
"""
from tilelang.hexagon import language as H
from tileweave import language as W
from tilelang.examples.hexagon.gemm_prefill_packed.kernel import (
    prepare_activation as _prep_a,   # :21-37
    store_output as _store,          # :40-56
    A32, B32, C32, ROW,
)

# NEED(G1): staging (workers, 1, 2, K) 是 worker 私有缓冲（:62）。
# NEED(G2): 手写 worker 取整张量 + (first_row, rows, k0, valid_k) / (slot, first_row, first_col, rows, cols, BC)，
#           不是切片视图。建议 W.block(bind=...) 把形参映射到 W.origin(t)/t.valid/W.slot(buf)。
prepare_activation = W.block(
    out=W.buf("float16", layout=A32, shape=lambda X, t: (t.size, X.shape[1])),
    scratch=W.per_worker((1, 2, "K"), "float16", layout=ROW),        # NEED(G1)
    bind=dict(first_row=W.origin("mr"), rows=W.valid("mr"), k0=0, valid_k=W.extent("K")),   # NEED(G2)
    tail="shared",                                                    # NEED(G7): 手写只有一个调用点，rows 作为运行时参数
)(_prep_a)

store_output = W.block(
    bind=dict(slot=W.slot("C"), first_row=W.origin("mr"), first_col=W.origin("ch"),
              rows=W.valid("mr"), cols=W.valid("ch"), BC=W.size("ch")),                     # NEED(G2)
    tail="shared",                                                    # NEED(G7)
)(_store)


@W.kernel
def gemm_prefill_packed(X: H.Tensor, Wp: H.Tensor(layout=B32), Y: H.Tensor,
                        M: H.Dynamic(max=1024) = 960, N=4096, K=4096):
    for mr in W.tiles(M):
        A = prepare_activation(X[mr, :])
        for ch in W.tiles(N, divides=True):          # NEED(G9): N % BC == 0 的声明（手写 :69 用 N // BC，无列尾块）
            B = W.fetch(Wp[ch, :])                   # NEED(G3): 结果沿用源的 B32 布局，不经 prepare 块；搬运描述符（src_offset 等 :77-80）由切片推出
            C = W.matmul(A, B, transpose_rhs=True)
            store_output(C, Y[mr, ch])
