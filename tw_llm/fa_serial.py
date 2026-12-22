"""FlashAttention prefill：串行骨架 + 每块一段 prompt。只解析，不执行。

写法
  带 docstring 的函数 = 一个块：参数是它读的，-> 后面是它写的，docstring 是 prompt。
  @kernel 的函数 = 串行骨架，按写出的顺序逐块执行就是正确结果。
  for 变量 in tiles(总长, "块大小名")：按块切，变量是这一块的实际长度（最后一块可能短）。块大小由求解器定。
  for 变量 in each(个数)：逐个执行。
  同名的参数和返回值 = 原地更新的状态；写成 None 表示从这里重新开始。
"""

SHAPE = ["S", "H", "KVH"]                    # 序列长度、query head 数、K/V head 数
DERIVED = {"G": "H // KVH", "D": "128"}      # 每个 K/V head 对应几个 query head；每个 head 的维度


def fetch_q(Q, h, q_rows) -> "q_raw":
    """把第 h 个 K/V head 对应的那组 query head、这一段 token 的 Q 从 DDR 取到片上，格式不变。"""


def layout_q(q_raw, q_rows) -> "q_tiles":
    """把 Q 重排成矩阵引擎的左矩阵。先按 token、再按组内 head 交错排行：同一个 token 的几个 head 的行挨在一起。
    tile 按行优先排列。行数不是 tile 整数倍时补齐。"""


def fetch_k(K, h, kv_rows) -> "k_raw":
    """把第 h 个 head 这一段 token 的 K 从 DDR 取到片上，格式不变。"""


def fetch_v(V, h, kv_rows) -> "v_raw":
    """把第 h 个 head 这一段 token 的 V 从 DDR 取到片上，格式不变。"""


def fetch_mask(mask, q_rows, kv_rows) -> "mask_block":
    """把 mask 中这一段 query token 对这一段 K/V token 的矩形从 DDR 取到片上。mask 所有 head 共用，每个 token 一行。"""


def layout_k(k_raw, kv_rows) -> "k_tiles":
    """把 K 转置并重排成 tile，作为 Q·K^T 的右矩阵。最后一块不满时补零。"""


def multiply_qk(q_tiles, k_tiles, q_rows, kv_rows) -> "scores":
    """算 Q·K^T，顺带乘上缩放系数 log2(e) / sqrt(D)，log2(e) = 1.4426950408889634；乘 log2(e) 是因为后面的 softmax 按 2 的幂算指数。结果每行对应一个 (token, head)，每列对应一个 K/V token。"""


def layout_v(v_raw, kv_rows) -> "v_tiles":
    """把 V 重排成 tile，作为 P·V 的右矩阵，不转置，tile 按列优先排列。最后一块不满时补零。"""


def softmax(scores, mask_block, maxima, sums, q_rows, kv_rows) -> "probs, rescale, maxima, sums":
    """在线 softmax：K/V 是一段一段来的，每行记住到目前为止的最大值 maxima 和指数和 sums（都是 float32）。
    对这一段分数：加 mask，求每行最大值并和旧的 maxima 取大者，减去它再取指数，得到 probs（格式同 scores）。
    最大值变大时，以前的和要乘一个缩放系数；更新 maxima 和 sums。
    每行的缩放系数写到 rescale，它是对角阵，只存对角线上的 tile，给下一步的矩阵引擎用。
    实现上每个线程一次处理 4 行，需要自己的 float16 临时缓冲：先存这 4 行加过 mask 的分数，长度是整段 K/V 补齐到 128 个元素，
    知道最大值后再读回来算指数。"""


def multiply_pv(probs, rescale, v_tiles, acc, q_rows, kv_rows) -> "acc":
    """更新这个 head 的累加结果：acc = rescale·acc + probs·V。每个 head 的第一段没有旧的 acc，只算 probs·V。tile 按列优先排列。"""


def invert_sums(sums, q_rows) -> "inverse":
    """所有 K/V 段处理完后，对每行的 sums 取倒数，写成只存对角 tile 的对角阵。"""


def normalize(inverse, acc, q_rows) -> "out_tiles":
    """算 inverse·acc，得到这个 head 的最终结果，tile 按行优先排列。"""


def convert_out(out_tiles, q_rows) -> "out_stage":
    """把结果从 tile 格式的 float16 转成普通行格式的 float32，放在片上，排列和输出张量一致（先 head 后 token）。
    同一个 token 的几个 head 由同一个线程处理。"""


def write_out(out_stage, h, q_rows) -> "output":
    """把转换好的结果从片上写回 DDR 的输出张量。"""


@kernel
def fa_prefill(Q: "float16[H, S, D]", K: "float16[KVH, S, D]", V: "float16[KVH, S, D]", mask: "float16[S, S]",
               output: "float32[H, S, D]"):
    for q_rows in tiles(S, "BR"):
        for h in each(KVH):
            q_raw = fetch_q(Q, h, q_rows)
            q_tiles = layout_q(q_raw, q_rows)
            maxima = sums = acc = None
            for kv_rows in tiles(S, "BC"):
                k_raw = fetch_k(K, h, kv_rows)
                v_raw = fetch_v(V, h, kv_rows)
                mask_block = fetch_mask(mask, q_rows, kv_rows)
                k_tiles = layout_k(k_raw, kv_rows)
                scores = multiply_qk(q_tiles, k_tiles, q_rows, kv_rows)
                v_tiles = layout_v(v_raw, kv_rows)
                probs, rescale, maxima, sums = softmax(scores, mask_block, maxima, sums, q_rows, kv_rows)
                acc = multiply_pv(probs, rescale, v_tiles, acc, q_rows, kv_rows)
            inverse = invert_sums(sums, q_rows)
            out_tiles = normalize(inverse, acc, q_rows)
            out_stage = convert_out(out_tiles, q_rows)
            output = write_out(out_stage, h, q_rows)


# ---- 人写的结构标注：只给分析程序和求解器用，翻译块信息时不用管 ----
# 内两层循环（head 和 K/V 段）连成一条流水线，跨 head 不停；每个 query 段结束时排空。
STREAM = True
# 份数固定的缓冲；没列出的由求解器决定份数。mask_block 与 head 无关，一个 query 段内的 K/V 段数不超过份数时只取一次。
FIXED_SLOTS = {"q_raw": 1, "q_tiles": 2, "mask_block": 4, "maxima": 1, "sums": 1, "acc": 2, "inverse": 1, "out_tiles": 1, "out_stage": 2}
# 提前一个 head 执行的块：当前 head 的 Q 布局读完 q_raw 后，就去取下一个 head 的 Q。
AHEAD = ["fetch_q"]
# 同一行里的块紧挨着启动、错开量相同；行与行之间的顺序由求解器定。第一行最先启动。
STEPS = [["fetch_k", "fetch_v", "fetch_mask"], ["layout_q", "fetch_q", "layout_k"], ["multiply_qk"], ["layout_v"], ["softmax"],
         ["multiply_pv", "invert_sums", "normalize"], ["convert_out", "write_out"]]
# 最后一个 query 段不满时，开始前要清零的缓冲。
CLEAR_ON_SHORT = ["probs", "q_tiles", "mask_block"]
