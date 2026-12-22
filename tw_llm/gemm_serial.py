"""GEMM prefill（权重已预先打包）：串行骨架 + 每块一段 prompt。只解析，不执行。算的是 Y[M, N] = X[M, K] · W[N, K]^T。

写法
  带 docstring 的函数 = 一个块：参数是它读的，-> 后面是它写的，docstring 是 prompt。
  @kernel 的函数 = 串行骨架，按写出的顺序逐块执行就是正确结果。
  for 变量 in tiles(总长, "块大小名")：按块切，变量是这一块的实际长度（最后一块可能短）。块大小由求解器定。
"""

SHAPE = ["M", "N", "K"]                      # token 数、输出宽度、内积长度；N 和 K 都是 32 的倍数，M 任意
DERIVED = {}


def layout_x(X, rows) -> "x_tiles":
    """把 X 的这一段 token（每行 K 个 float16）重排成矩阵引擎的左矩阵，tile 按行优先排列。行数不是 tile 整数倍时补零。
    片上放不下整段的原始数据，所以由各个线程自己边从 DDR 取、边重排：一次 2 行，
    每个线程有两份 2 行大小的片上临时缓冲交替使用，重排其中一份时，另一份在搬下一组。"""


def fetch_w(Wp, cols) -> "w_tiles":
    """把权重中这一段输出列对应的部分从 DDR 取到片上。Wp 已经是矩阵引擎右矩阵的 tile 格式（float16），
    这一段在 DDR 里是连续的，格式不变。"""


def multiply(x_tiles, w_tiles, rows, cols) -> "acc":
    """算 X·W^T 的这一块，内积长度是完整的 K。结果是 tile 格式的 float16，每行对应一个 token，每列对应一个输出列。"""


def store_y(acc, rows, cols) -> "Y":
    """把这一块结果从 tile 格式的 float16 转成普通行格式的 float32，由线程直接写到 DDR 的输出张量，不在片上暂存。一次处理 2 行。"""


@kernel
def gemm_prefill(X: "float16[M, K]", Wp: "float16[N, K]，已打包成 tile", Y: "float32[M, N]"):
    for rows in tiles(M, "BR"):
        x_tiles = layout_x(X, rows)
        for cols in tiles(N, "BC"):
            w_tiles = fetch_w(Wp, cols)
            acc = multiply(x_tiles, w_tiles, rows, cols)
            Y = store_y(acc, rows, cols)


# ---- 人写的结构标注：只给分析程序和求解器用，翻译块信息时不用管 ----
# 内层循环连成一条流水线；每个 token 段结束时排空。
STREAM = True
# 份数固定的缓冲；没列出的由求解器决定份数，最多 MAX_SLOTS 份。
FIXED_SLOTS = {"x_tiles": 1}
MAX_SLOTS = 3
AHEAD = []
# 行与行之间的顺序由求解器定。第一行最先启动。
STEPS = [["fetch_w"], ["layout_x"], ["multiply"], ["store_y"]]
CLEAR_ON_SHORT = []
# 用哪一组校准系数；要求解的形状。
COEFFICIENTS = "gemm"
SHAPES = [[512, 2048, 2048], [960, 2048, 2048], [256, 4096, 4096], [960, 4096, 4096], [2048, 4096, 4096]]
