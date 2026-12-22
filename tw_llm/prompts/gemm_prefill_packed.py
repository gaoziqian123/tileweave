"""examples/gemm_prefill_packed.py 各块的描述（LLM 路径：LLM 填块代码时的 prompt）。tw_llm/common.py parse 用 inspect.cleandoc 清理后放进
Block.prompt。原文取自改版前的 tw_llm/gemm_serial.py（逐字未改）。只含字面量，用 ast 读取，不执行。"""
PROMPTS = {
    "layout_x": """把 X 的这一段 token（每行 K 个 float16）重排成矩阵引擎的左矩阵，tile 按行优先排列。行数不是 tile 整数倍时补零。
    片上放不下整段的原始数据，所以由各个线程自己边从 DDR 取、边重排：一次 2 行，
    每个线程有两份 2 行大小的片上临时缓冲交替使用，重排其中一份时，另一份在搬下一组。""",
    "fetch_w": """把权重中这一段输出列对应的部分从 DDR 取到片上。Wp 已经是矩阵引擎右矩阵的 tile 格式（float16），
    这一段在 DDR 里是连续的，格式不变。""",
    "multiply": """算 X·W^T 的这一块，内积长度是完整的 K。结果是 tile 格式的 float16，每行对应一个 token，每列对应一个输出列。""",
    "store_y": """把这一块结果从 tile 格式的 float16 转成普通行格式的 float32，由线程直接写到 DDR 的输出张量，不在片上暂存。一次处理 2 行。""",
}
