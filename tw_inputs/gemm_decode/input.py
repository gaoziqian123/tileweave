"""gemm_decode 的 TileWeave 串行语义输入草稿（不可运行，仅供设计核对）。

worker 体沿用手写版 tilelang/examples/hexagon/gemm_decode/kernel.py:13-57，
这里直接 import，不复制。
"""
from tilelang.hexagon import language as H
from tileweave import language as W
from tilelang.examples.hexagon.gemm_decode.kernel import gemv_worker   # 手写 :13-57

# NEED(G1): worker 私有缓冲 weight_cache (workers, 16, padded_k)，原先由入口 alloc（:65）。
#   建议：@W.block 增加 scratch=W.per_worker(shape, dtype)；生成器负责按线程数乘出第 0 维并传入。
# NEED(G17): 线程数上限 min(workers, ceildiv(N, 2))（:70）；
#   建议：@W.block(max_workers=lambda N: H.ceildiv(N, 2))。
# NEED(G2): worker 形参 (X, W, Y, weight_cache, N, K) 使用整张量 + 标量，不是切片视图；
#   建议：@W.block(bind=dict(N=W.extent("N"), K=W.extent("K")))，让标量实参由 kernel 参数名绑定。
# NEED(G16): worker 内部自带 2 槽 × 8 行的权重 DMA 流水（:17-25, :29-30, :50-57），生成器看不见。
#   第一版只能整体作为不透明块（gaps 的 (c)）；建议见 gaps.md G16。
gemv = W.block(
    reads=("x", "Wt"), writes=("Y",),           # Y 在 worker 内逐元素写出（:45-46, :49）
    scratch=W.per_worker((16, "padded_k"), "float16", layout="row"),   # NEED(G1)
    max_workers=lambda N: H.ceildiv(N, 2),                              # NEED(G17)
)(gemv_worker)


@W.kernel
def gemm_decode(X: H.Tensor, Wt: H.Tensor, Y: H.Tensor, N=4096, K=4096):
    x = W.fetch(X, pad_to=64, fill=0)    # NEED(G5): 补零到 align_up(K,64)（手写 :63, :67-68），W.fetch 目前无补零选项
    gemv(x, Wt, Y)
