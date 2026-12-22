# gemm_decode 入口结构摘要

源：`tilelang/examples/hexagon/gemm_decode/kernel.py`。入口 `gemm_decode` 在第 60–71 行（12 行）；worker `gemv_worker` 在第 13–57 行。**整条权重流水在 worker 里**，入口几乎没有调度。

## 缓冲表

| 名字 | 形状 | 类型 | 布局 | 片上 | 位置 |
|---|---|---|---|---|---|
| X, W, Y | 参数 | | ROW（行主序） | 否（DDR） | :62 |
| input_cache | (padded_k,)，padded_k = align_up(K,64) | f16 | ROW | 是（VTCM） | :63-64, :66 |
| weight_cache | (workers, 16, padded_k) | f16 | ROW | 是 | :65-66 |

- 无槽位维；weight_cache 的第 0 维是 worker 私有分区（tid），第 1 维 16 = 2 槽 × 8 行，槽位在 worker 内部用 `(base // 8) % 2` 管理（:28），不在入口。
- 无 physical_tile32，无步长参数。

## 循环结构

入口没有循环。worker 内有三层（均属 worker 体，生成器不动）：
- 行带：`H.serial(first, last, 2)`（:26），每个 worker 负责 `band = align_up(ceildiv(N, nworkers), 2)` 行（:15–16）；
- K 向：`H.serial(0, K, 64)`（:34）；
- 预取循环：`H.serial(0, min(2, ceildiv(last-first, 8)))`（:19）。

## 调用点（按入口书写顺序）

| # | 行 | 调用 | 所在循环 | 实参 |
|---|---|---|---|---|
| 1 | :67 | `H.fill(input_cache, 0)` | 无 | 整个缓冲清零（K 对齐到 64 的补零） |
| 2 | :68 | `ready = H.dma_submit(input_cache[:K], X)` | 无 | 整行 X，K 个元素 |
| 3 | :69 | `H.wait_dma(ready)` | 无 | 紧接提交，没有重叠 |
| 4 | :70 | `H.work_run(gemv_worker, H.min(workers, H.ceildiv(N, 2)), input_cache, W, Y, weight_cache, N, K)` | 无 | 线程数 = min(workers, ceildiv(N,2))；worker 拿整个 W 和 Y（不是切片）和 N、K |
| 5 | :71 | `H.drain()` | 无 | |

worker 内的 DMA（不在入口，列出供归类）：预提交 2 组 8 行（:19–25，`ready[group]`，来源 `W[start:start+count, :]`，目标 `weight_cache[tid, group*8 : +count, :K]`）；每 8 行的开头等 `ready[slot]`（:29–30）；每组最后一对行（`base%8==6`）或尾部（`row+2>=last`）后重新提交第 g+2 组到同一槽（:50–57）。

## 异步任务配对

- 入口：#2 与 #3 一对，同一语句序列内，无重叠（X 必须先到才能开始算）。
- worker 内：每个 `ready[slot]` 提交（:22、:54）与等待（:30）配对；预取距离 2 组（16 行），槽位 2，等待放在使用该组的第一行（`base % 8 == 0`），重新提交放在该槽最后一次被读之后。属 worker 私有 DMA（每个 worker 自己的两个 DMA 票据，:18）。
- 循环前预提交：在 worker 内（:19–25）。循环后无补等待（尾组的提交被条件 `nxt < last` 挡掉）。

## 携带状态

- 入口：无。
- worker：`ready[0..1]`（票据）；`acc0/acc1`（每行对重新初始化，不跨行对）。行对之间唯一的携带是槽位轮换。

## 末尾与"只做一次"

- 末尾不满：行带末尾奇数行用单行路径（`if row + 1 < last`，:39, :42, :47–49；单个调用点，worker 内用条件区分，没有两个调用点）；K 方向尾块用 `valid = min(64, K-k)` 加 `fill=0`（:35–37）。
- "只做一次"：入口里 fill + X 的搬运整个 kernel 只做一次（输入向量 X 对所有行共享，不随行带变化）。

## 作者手定参数

| 参数 | 值 | 行 | 说明 |
|---|---|---|---|
| workers | 6（默认） | :61 | 实际派 min(workers, ceildiv(N,2)) 个（:70） |
| 行分块 | 8 行/组，2 槽 | :19, :28, :50 | 写死在 worker 里 |
| 预取距离 | 2 组 | :19, :51 | 写死 |
| 每个 worker 缓存 | 16 行 × padded_k | :65 | 与上面两项耦合（16 = 2×8） |
| K 步长 | 64 | :34 | HVX 向量宽度相关 |
| N, K | 4096, 4096（默认） | :61 | 静态，无 Dynamic |
