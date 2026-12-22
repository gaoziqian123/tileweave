"""gemm_pack_weight 的 TileWeave 串行语义输入草稿（不可运行，仅供设计核对）。
worker 体沿用 gemm_pack_weight/kernel.py:21-29（与 gemm_prefill 的 prepare_weight 相同，两个 kernel 应共用一个 @W.block）。
"""
from tilelang.hexagon import language as H
from tileweave import language as W
from tilelang.examples.hexagon.gemm_pack_weight.kernel import prepare_weight as _prep_w, B32

# NEED(G2): 手写 worker 取 (raw, packed, raw_slot, slot, cols, K)，整缓冲 + 两个槽位下标（:22, :49）。
prepare_weight = W.block(
    out=W.buf("float16", layout=B32, shape=lambda raw: raw.shape),
    bind=dict(raw_slot=W.slot("raw"), slot=W.slot("packed"), cols=W.size("ch"), K=W.extent("K")),   # NEED(G2)
)(_prep_w)


@W.kernel
def gemm_pack_weight(W_: H.Tensor, Wp: H.Tensor(layout=B32), N=4096, K=4096):
    for ch in W.tiles(N, divides=True):               # NEED(G9): N % BC == 0（:40）
        raw = W.fetch(W_[ch, :])
        packed = prepare_weight(raw)
        W.put(packed, Wp[ch, :], l2_prep_dst=True)    # NEED(G4): 异步写出（VTCM->DDR）的搬运块；描述符由切片推出；flags=1（:58）
