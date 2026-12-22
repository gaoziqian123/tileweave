# dsa_indexer 手写入口结构摘要

源：`tilelang/examples/hexagon/dsa_indexer/kernel.py`（冻结，只读，未 import）。入口 `dsa_indexer_prefill` 第 168–191 行（24 行）。worker：`job_hmx` 57–108（跑在矩阵线程上）、`job_hvx` 111–165（`work_run`，`workers` 个线程）。

## 1. 缓冲表（172–186 行）
布局 `AT = tile32(zip=2, tile_order="row")`、`WT = tile32(zip=2, tile_order="column")`（43–44 行）**没有 `physical_tile32` 的步长参数**：本 kernel 只用 `tile32`，没有槽位平面，ring 的第一维由编译器按 tile 布局自然排。

| 名 | 形状 | dtype | 布局 | 片上 | 说明 |
|---|---|---|---|---|---|
| `q` | [T][H][D] 外部 | f16 | ROW | 否 | 每 token 读 64 行×128 |
| `k` | [S][D] 外部 | f16 | ROW | 否 | |
| `w` | [T][H] 外部 | f16 | ROW | 否 | |
| `mask` | [T][S] 外部 | f32 或 f16：**未知**（`widen_add(addend=mask[to,:])`，注释说 `-inf` mux）| ROW | 否 | |
| `res` | [T][S] 外部 | f32 | ROW | 否 | 输出 |
| `b.scales` | (1024,) | f16 | ROW | 是 | 只用 `[0:128]`，其余是为 2048 字节对齐的占位（注释 8–9 行）；`hmx_scales(…,1.0)`（187）|
| `b.ktiles` | (dim, keys) = (128, 4096) | f16 | WT | 是 | k 的权重 tile，**一次装入、全程只读** |
| `b.qring` | (qr, heads, dim) = (8,64,128) | f16 | AT | 是 | q 激活 tile ring |
| `b.wring` | (qr, 32, heads) | f16 | AT | 是 | w 激活 tile ring；**只有第 0 行有效，1..31 行恒为 0**（入口一次 `fill(0)`，188 行；worker 只写第 0 行，162 行）|
| `b.xs` | (heads, group*32) = (64, 1024) | f16 | WT | 是 | X = relu(A·K_group) 暂存，作为后一次乘积的**权重操作数** |
| `b.oring` | (o_ring, 32, keys) = (26,32,4096) | f16 | AT | 是 | 输出 ring；只有第 0 行有用 |
| `st.ctl` | (8,) | int32 | | **DDR**（`alloc_ddr`，共享原子单元）| 单元：K_NEXT=0, K_DONE=1, Q_NEXT=2, O_NEXT=3, HMX_DONE=4, O_COUNT=5, ABORT=6（47–53 行）|
| `st.qready` | (qr,) | int32 | | DDR | "q/w 槽位已就绪"：值 = token 序号+1 |
| `st.ofree` | (o_ring,) | int32 | | DDR | "输出槽位已读空"：值 = token 序号+1 |

VTCM 顺序（注释 8–9 行）：scales | k tiles | q ring | w ring | X 暂存 | 输出 ring。`qr=8`、`o_ring=26` 由 `test_kernel.py` 按 VTCM 预算算出（注释 33–35 行），**入口只接收它们**。26×32×4096×2 B ≈ 6.8 MB，ring 深度实际上是"剩余容量"决定的。

## 2. 循环结构与迭代域
入口**没有循环**。两个 worker 并发：
- `job_hmx`（HMX 线程，1 个）：`for t in serial(tokens)`（73），每 token 内 `for g in serial(nfull)` 按列组做 2 个乘积（98–102），外加尾组（103–107）。
- `job_hvx`（`workers` 个线程）：先 `while more` 领取 k 的 tile 列（118–129，`K_CHUNK=2`，`atomic_fetch_add` 领任务）；再 `while run` 循环：领输出 token（139–148，`atomic_cas` 抢）→ 否则领 q/w token（150–163）→ 否则 `pause`（164–165）。

## 3. 调用点（入口里）
| 行 | 调用 | 说明 |
|---|---|---|
| 182–186 | `H.alloc_ddr` ×3 + `H.fill(…,0)` ×3 | 原子单元清零 |
| 187 | `H.hmx_scales(b.scales[0:128], 1.0)` | 填乘积缩放系数 |
| 188 | `H.fill(b.wring, 0.0)` | w ring 全部清零（之后 worker 只写第 0 行）|
| 189 | `H.hmx_run(job_hmx, b, st, tokens, keys, heads, qr, o_ring, group, cancel=st.ctl[ABORT])` | 矩阵线程上启动，立刻返回 |
| 190 | `H.work_run(job_hvx, workers, b, st, q, k, w, mask, res, …)` | 向量线程；与上一行的 worker 并行；同步 |
| 191 | `H.wait_hmx_run()` | 必须显式写 |
没有 `dma_submit`、`hmx_submit`、`wait_dma`（`hmx_run` 的入口不能同时用 `hmx_submit`，文档第 9.2、13 节）。入口没有 `H.drain()`。

## 4. 异步任务与握手（通过原子单元，不用 ticket）
| 事件 | 发布者 | 单元 | 等待者 | 行 |
|---|---|---|---|---|
| k 的 tile 全部装好 | HVX 线程，每装完一块 `fetch_add(K_DONE, c1-c0)` | `K_DONE` | HMX：`K_DONE >= keys/32`（66）| 129 / 66 |
| token t 的 q/w 已打包 | HVX，`atomic_store(qready[qs], tq+1)` | `qready[qs]` | HMX：`== t+1`（79）| 163 / 79 |
| token t 的乘积完成 | HMX，`atomic_store(HMX_DONE, t+1)` | `HMX_DONE` | HVX：`O_NEXT < HMX_DONE`（140）输出阶段；`tq < HMX_DONE + qr`（151）q 打包阶段（**这是 q 槽位"可复用"的条件**：用 HMX 进度代替 q 槽位的空闲单元）| 108 / 140, 151 |
| 输出槽位已读空 | HVX，`atomic_store(ofree[os], to+1)` | `ofree[os]` | HMX：`== t - o_ring + 1`（89，仅 `t >= o_ring`）| 147 / 89 |
| 全部输出完成 | HVX，`fetch_add(O_COUNT, 1)` | `O_COUNT` | HVX 退出条件：`>= tokens`（133）| 148 / 133 |
| 取消 | 运行时（`cancel=`）置 `ABORT` | `ABORT` | 两侧每个自旋点都检查（68, 81, 91, 135）| |

重叠关系：HMX 正在算 token t 时，HVX 在打包 t+1…t+qr-1 的 q/w 并输出 t-1…。k 的打包（HVX）与 HMX 的启动**不重叠**（HMX 先等 `K_DONE`）；k 打包期间 HVX 也不做 q 打包（领完 k 才进 token 循环；但 q/w 的"领取"不受 k 阻挡——实际顺序是先领完 k chunk 才开始 q，所以 token 0 的 q 要等 k 打包完才开始，**这是手写的实际行为**）。

## 5. 跨迭代携带的状态
- 无数值状态。每个 token 独立。
- 唯一的跨 token 约束是**环缓冲的占用**：`qring/wring`（`qr` 槽）和 `oring`（`o_ring` 槽），靠 `qready/ofree/HMX_DONE` 实现信用式流控。
- `xs` 是 HMX 内部暂存：每组 `g` 复用同一块 `xs[:, 0:gcols]`（99–107），无需同步（同一线程按序执行）。

## 6. 末尾不满的块 / "只做一次"
- 列方向：`nfull = keys // gcols`、`tail = keys - nfull*gcols`（60–62）；`tail > 0` 时多做一个尾组（103–107）——**入口里显式的第二个调用点**（`hmx_product` 两次）。这里 `keys=4096, group=32 → gcols=1024 → nfull=4, tail=0`。
- k 的最后一个 chunk 不满：`c1 = min(c0+K_CHUNK, nct)`（123）。
- token 方向：`if to + 1 < tokens`（144, 155）守卫 l2fetch。
- 只做一次：k 的打包（118–129），入口的 `scales`/`wring` 初始化。

## 7. 作者手定参数
| 参数 | 值 | 位置 |
|---|---|---|
| `qr`（q/w ring 深度）| 8 | 170（由 test_kernel 的 VTCM 预算算）|
| `o_ring` | 26 | 170（同上）|
| `group`（每次乘积的 k tile 列数）| 32 → `gcols=1024` | 170, 60 |
| `K_CHUNK` | 2（self 的 `DSA_K_CHUNK`）| 54 |
| `workers` | 运行时 1..6 | 169 |
| 向量单元优先级 | 先输出、再 q/w、再自旋 | 138–165 |
| `tokens, keys, heads, dim` | 960, 4096, 64, 128（静态）| 170 |
