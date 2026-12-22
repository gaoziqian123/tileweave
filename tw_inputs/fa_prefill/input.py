"""fa_prefill 的 TileWeave 串行语义输入草稿（不可运行，仅供设计核对）。
基于设计 §2.5 的示意，补上手写版的全部细节。worker 体沿用 fa_prefill/kernel.py:
  prepare_q :183-188   prepare_k :191-198   prepare_v :201-205
  softmax_worker :173-180 (softmax_body :108-170)   store_output :208-216
"""
from tilelang.hexagon import language as H
from tileweave import language as W
from tilelang.examples.hexagon.fa_prefill import kernel as hand

# 布局：由 (BC, padded_rows) 的公式生成（手写 :231-237）。
# NEED(G8): 生成器按"物理布局公式"从缓冲声明推出 physical_tile32 的各步长和 hmx_submit 的 *_stride/*_tiles 参数。
Q32, K32, V32, S32, O32, O_ROW32 = (W.layout.tile32(zip=2, order="row"),
                                    W.layout.tile32(zip=2, order="row", inner_transpose=True),
                                    W.layout.tile32(zip=2, order="column"),
                                    W.layout.tile32(zip=2, order="row"),
                                    W.layout.tile32(zip=2, order="column"),
                                    W.layout.tile32(zip=2, order="row"))

# NEED(G2): 手写 worker 的形参 (raw, packed, q_rows/kv_rows, layout) 靠 W.valid / W.layout 绑定。
prepare_q = W.block(out=W.buf("float16", layout=Q32, pad_rows=32), bind=dict(q_rows=W.valid("qb"), layout=Q32))(hand.prepare_q)
prepare_k = W.block(out=W.buf("float16", layout=K32), bind=dict(kv_rows=W.valid("kb"), layout=K32))(hand.prepare_k)
prepare_v = W.block(out=W.buf("float16", layout=V32), bind=dict(kv_rows=W.valid("kb"), layout=V32))(hand.prepare_v)

# softmax：读 S、mask(可选)，读写 m、l；写 P、d。
# NEED(G1): scratch (workers, 2, align_up(BC,128)) 每 worker 私有。
# NEED(G6): mask 可选（:128, :290, :76）。
# NEED(G7): 满/尾拆调用点：q 方向 x kv 方向共 4 个调用点（:325-338）。
softmax = W.block(
    reads=("S", W.optional("mask"), "m", "l"), writes=("P", "d", "m", "l"),
    scratch=W.per_worker((2, "align_up(BC,128)"), "float16"),
    tail="split",
)(hand.softmax_worker)

store_output = W.block(tail="split")(hand.store_output)   # 两个调用点（:373-378）


@W.kernel
def fa_prefill(Q: H.Tensor, K: H.Tensor, V: H.Tensor, mask: H.Tensor, output: H.Tensor,
               seq: H.Dynamic(max=1024) = 960, scale=0.0883883476):
    qk_scale = W.scalar_f16(scale * 1.4426950408889634)       # NEED(G19): 协调线程上的标量（:225-226），按 ieee_rne 舍入
    for h in W.each(8):                                        # kv_head（:240）
        for qb in W.tiles(seq):                                # BR（:241）
            q = prepare_q(W.fetch(Q[4 * h:4 * h + 4, qb, :]))  # 取 Q：多平面切片（:251-256）
            m = W.state((qb.size * 4,), "float32", init=-10000.0)   # :272
            l = W.state((qb.size * 4,), "float32", init=0.0)        # :273
            O = W.state_tiles(layout=O32, init=0, rotate=2)    # NEED(G9c): 乒乓 2 槽，PV 不许原地（:297-299, :341）
            for kb in W.tiles(seq, multiple_of=64):            # BC（:287）；NEED(G9): BC 必须是 64 的倍数（§6.2）
                k = prepare_k(W.fetch(K[h, kb, :]))            # NEED(G12): 与 qb 无关，且 kb 只有一块时只做一次（:277, :292）
                v = prepare_v(W.fetch(V[h, kb, :]))            # 同上
                S = W.matmul(q, k, transpose_rhs=True, scale=qk_scale)
                mk = W.fetch(mask[qb, kb]) if W.present(mask) else None   # NEED(G6): 可选；手写还有 4 槽 mask 环 + 查找缓存（:34-40, :76-95）
                P, d = softmax(S, mk, m, l)                    # 写 m、l（状态参数），产出 P、d（:325-338）
                O = W.matmul(P, v, prefix=(d, O))              # 末块无 prefix 的特例：seq<=BC（:345-350） NEED(G10)
            # NEED(G11): 在线 softmax 收尾：协调线程算 1/l 的对角块（:362 build_inverse_diagonal，非 work_run）
            #            + k=0 的矩阵乘做归一化并把 O32（列序）转为 O_ROW32（行序）（:363-370）。
            #            建议组合件 W.finalize_online_softmax(O, l, out_layout=O_ROW32)。
            O_row = W.normalize(O, l, out_layout=O_ROW32)      # NEED(G11)
            store_output(O_row, output[4 * h:4 * h + 4, qb, :])  # 写外部张量切片（:373-378）
