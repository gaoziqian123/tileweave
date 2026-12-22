"""examples/fa_prefill.py 各块的描述（LLM 路径：LLM 填块代码时的 prompt）。tw_llm/common.py parse 用 inspect.cleandoc 清理后放进
Block.prompt。原文取自改版前的 tw_llm/fa_serial.py（逐字未改）。只含字面量，用 ast 读取，不执行。"""
PROMPTS = {
    "fetch_q": """把第 h 个 K/V head 对应的那组 query head、这一段 token 的 Q 从 DDR 取到片上，格式不变。""",
    "layout_q": """把 Q 重排成矩阵引擎的左矩阵。先按 token、再按组内 head 交错排行：同一个 token 的几个 head 的行挨在一起。
    tile 按行优先排列。行数不是 tile 整数倍时补齐。""",
    "fetch_k": """把第 h 个 head 这一段 token 的 K 从 DDR 取到片上，格式不变。""",
    "fetch_v": """把第 h 个 head 这一段 token 的 V 从 DDR 取到片上，格式不变。""",
    "fetch_mask": """把 mask 中这一段 query token 对这一段 K/V token 的矩形从 DDR 取到片上。mask 所有 head 共用，每个 token 一行。""",
    "layout_k": """把 K 转置并重排成 tile，作为 Q·K^T 的右矩阵。最后一块不满时补零。""",
    "multiply_qk": """算 Q·K^T，顺带乘上缩放系数 log2(e) / sqrt(D)，log2(e) = 1.4426950408889634；乘 log2(e) 是因为后面的 softmax 按 2 的幂算指数。结果每行对应一个 (token, head)，每列对应一个 K/V token。""",
    "layout_v": """把 V 重排成 tile，作为 P·V 的右矩阵，不转置，tile 按列优先排列。最后一块不满时补零。""",
    "softmax": """在线 softmax：K/V 是一段一段来的，每行记住到目前为止的最大值 maxima 和指数和 sums（都是 float32）。
    对这一段分数：加 mask，求每行最大值并和旧的 maxima 取大者，减去它再取指数，得到 probs（格式同 scores）。
    最大值变大时，以前的和要乘一个缩放系数；更新 maxima 和 sums。
    每行的缩放系数写到 rescale，它是对角阵，只存对角线上的 tile，给下一步的矩阵引擎用。
    实现上每个线程一次处理 4 行，需要自己的 float16 临时缓冲：先存这 4 行加过 mask 的分数，长度是整段 K/V 补齐到 128 个元素，
    知道最大值后再读回来算指数。""",
    "multiply_pv": """更新这个 head 的累加结果：acc = rescale·acc + probs·V。每个 head 的第一段没有旧的 acc，只算 probs·V。tile 按列优先排列。""",
    "invert_sums": """所有 K/V 段处理完后，对每行的 sums 取倒数，写成只存对角 tile 的对角阵。""",
    "normalize": """算 inverse·acc，得到这个 head 的最终结果，tile 按行优先排列。""",
    "convert_out": """把结果从 tile 格式的 float16 转成普通行格式的 float32，放在片上，排列和输出张量一致（先 head 后 token）。
    同一个 token 的几个 head 由同一个线程处理。""",
    "write_out": """把转换好的结果从片上写回 DDR 的输出张量。""",
}
