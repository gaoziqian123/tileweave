# fa_decode 入口结构摘要

源：`tilelang/examples/hexagon/fa_decode/kernel.py`。入口 `fa_decode` 在第 131–146 行（16 行）；`attention_worker` 在 :38–128（91 行），`qk32` 内联函数在 :9–35。和 gemm_decode 一样，**整个流水（KV 块的 DMA 双缓冲、在线 softmax、PV 累加）在 worker 里**；入口只分配缓冲并派发。

## 缓冲表（入口 :136–142，包成 record `cache`）

| 名字 | 形状 | 类型 | 布局 | 片上 |
|---|---|---|---|---|
| Q, K, V, mask, output | 参数 | | ROW（:134） | 否 |
| cache.q | (workers, 4, 128) | f16 | ROW（:143） | 是 |
| cache.k | (workers, 2, 64, 128) | f16 | ROW | 是 |
| cache.v | (workers, 2, 64, 128) | f16 | ROW | 是 |
| cache.mask | (workers, 2, 64) | f16 | ROW | 是 |
| cache.accumulator | (workers, 4, 128) | f32 | ROW | 是 |

- 第 0 维都是 worker 私有分区（`cache.x[tid]`）；k/v/mask 的第 1 维 2 是双缓冲槽（`slot = block % 2`，worker :64）。dim=128、块长 64、GQA 组上限 4 写死。
- 无 physical_tile32。

## 循环结构

入口无循环。worker 内：
- 头循环 `while head < last`（:43），每个 worker 负责 `heads` 的一个带（`band = ceildiv(heads, nworkers)`，:40–41）；一次处理 `group = min(min(G - head%G, last-head), 4)` 个头（:46），G = heads // kv_heads；
- KV 块循环 `H.serial(0, blocks)`（:63），`blocks = ceildiv(KV, 64)`（:55）；
- 组内头循环 `H.serial(0, group)`（:70）；每个头内 qk32、softmax、PV（逐行 j 循环 :106）。

## 调用点

入口：

| 行 | 调用 | 说明 |
|---|---|---|
| :144 | `H.fill(cache.mask, 0)` | 整个 mask 缓存清零，一次 |
| :145 | `H.work_run(attention_worker, workers, Q, K, V, mask, output, cache, KV, heads, kv_heads, scale)` | 线程数 = workers（固定，不像 gemm_decode 取 min）；所有参数整张量 |
| :146 | `H.drain()` | |

worker 内的异步任务（不在入口，列出供归类）：
- Q：`qr = dma_submit(cache.q[tid,:group,:], Q[head:head+group,:])`（:51），`wait_dma(qr)`（:62，在预提交 K/V 之后）；
- 预提交 K、V、（mask）各 min(2, blocks) 块：`kr[block]`、`vr[block]`、`masks[block]`（:56–61），票据数组各 2（:52–54）；
- 每块开头等 `kr[slot]`、`vr[slot]`、（`masks[slot]`）（:66–69）；
- 每块末尾（block+2<blocks）重提交 K、V、（mask）到同一槽（:117–123）。

## 异步配对与重叠

- K/V/mask：预取距离 2（:56, :117），2 槽；重提交点在**整块的计算全部结束后**（:117 在 :70 的头循环之后），不是最后一次读之后。
- 重叠：块 b+1 的 DMA 与块 b 的计算（所有 group 头）并行。
- 循环前预提交（:56–61）；循环后没有补等待（守卫 `block+2<blocks`）；Q 的 DMA 每个头组一次，在 KV 循环外。
- mask 可选：`H.present(mask)`（:60, :68, :78, :122）决定是否搬运与等待。

## 携带状态

- 跨 KV 块：`maximum`（:47，寄存器向量 (4,32) f32，init -10000）、`sums`（:48，init 0）、`cache.accumulator[tid, g]`（:49，init 0，O 的累加，同址更新，没有乒乓）。
- 每块内：scores、probabilities（寄存器内）。

## 末尾与"只做一次"

- 末尾不满的块：`valid = min(KV - start, 64)`（:65）；同一 worker 调用点，用 `valid > 32`（:73）和 `H.keep(…, valid, …)`（:81, :93）、`j < valid`（:106）处理。无两个调用点。
- 头组尾：`group` 随 `head` 变（:46）。
- "只做一次"：`H.fill(cache.mask, 0)`（:144）；`H.fill(cache.k[tid], 0)`（:50，每头组一次，清 K 缓存的行尾补零）。无按条件跳过的 prepare（不用矩阵引擎，没有 K/V 准备）。

## 作者手定参数

| 参数 | 值 | 行 |
|---|---|---|
| workers | 6 | :133 |
| KV 块长 | 64（也是 cache.k/v 的形状） | :55, :138–140 |
| 槽位 | 2 | :138–140 |
| 预取距离 | 2 | :56, :117 |
| 头组上限 | 4（accumulator 与 q 的第 1 维） | :46, :137, :141 |
| dim | 128 | 多处 |
| heads, kv_heads | 32, 8 | :133 |
