"""fa_decode 的 TileWeave 串行语义输入草稿（不可运行，仅供设计核对）。

手写版把 KV 块流水整个写在 worker 里（attention_worker :38-128）。
这里给两种写法：
  A. 第一版可行：整个 worker 是一个不透明向量块（gaps 的 (c)）。
  B. 目标写法：块内用嵌套 W 语法让生成器接管 worker 内的 KV 流水（需要 G16）。
"""
from tilelang.hexagon import language as H
from tileweave import language as W
from tilelang.examples.hexagon.fa_decode.kernel import attention_worker as _attn   # 手写 :38-128

# ---------- 写法 A：不透明块 ----------
# NEED(G1): cache 里的 5 个缓冲都按 tid 分区（:136-142）。
# NEED(G6): mask 可选；worker 内用 H.present(mask) 分支（:60,:68,:78,:122）。
attention = W.block(
    reads=("Q", "K", "V", W.optional("mask")),       # NEED(G6)
    writes=("output",),                              # worker 内直接写 output[head+g, :128]（:127）
    scratch=W.per_worker(                            # NEED(G1)
        q=((4, 128), "float16"), k=((2, 64, 128), "float16"), v=((2, 64, 128), "float16"),
        mask=((2, 64), "float16", W.zero_init()),    # NEED(G20): 入口一次性清零（:144）
        accumulator=((4, 128), "float32")),
)(_attn)


@W.kernel
def fa_decode(Q: H.Tensor, K: H.Tensor, V: H.Tensor, mask: H.Tensor, output: H.Tensor,
              KV: H.Dynamic(max=1024) = 960, heads=32, kv_heads=8, scale=0.0883883476):
    attention(Q, K, V, mask, output, scale=scale)


# ---------- 写法 B：目标（嵌套，worker 内部也由生成器调度） ----------
# NEED(G16): 在 @W.block 体内允许 W.tiles / W.fetch / W.state，作用域=单个 worker。
# 其中每个 worker 的 head 带、head 组大小（min(G - head%G, last-head, 4)）是数据依赖的，
# 作为 W.each(per_worker_band(heads), group=4) 之类的写法目前表达不了：
# NEED(G21): 按 worker 切分的带状循环，组大小由数据决定。
#
# @W.worker_kernel
# def attention_b(tid, Q, K, V, mask, output, KV, heads, kv_heads, scale):
#     for hg in W.each_band(heads, groups_of=lambda head: min(G - head % G, 4)):   # NEED(G21)
#         q = W.fetch(Q[hg, :])
#         m = W.state((4, 32), "float32", init=-10000.0)
#         l = W.state((4, 32), "float32", init=0.0)
#         O = W.state((4, 128), "float32", init=0.0)
#         for kb in W.tiles(KV, size=64):                 # NEED(G9): 块长固定 64（cache 形状）
#             k = W.fetch(K[kv_head(hg), kb, :])
#             v = W.fetch(V[kv_head(hg), kb, :])
#             mk = W.fetch(mask[kb]) if W.present(mask) else None      # NEED(G6)
#             attend_block(q, k, v, mk, m, l, O)          # 向量块：原 :70-116，原样
#         store_norm(O, l, output[hg, :])                 # 原 :124-127
