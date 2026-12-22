# gemm_pack_weight 入口结构摘要

源：`tilelang/examples/hexagon/gemm_pack_weight/kernel.py`。入口 `gemm_pack_weight` 在第 32–61 行（30 行）；worker `prepare_weight` 在 :21–29（与 gemm_prefill 的同名 worker 相同，:23–24 注释）。没有矩阵乘，没有行块外层；流水是 DMA 进 → 向量块 → DMA 出。

## 缓冲表

| 名字 | 形状 | 类型 | 布局 | 片上 | 行 |
|---|---|---|---|---|---|
| W | (N, K) | f16 | ROW | 否 | :34 |
| Wp | (N, K) | f16 | B32（tile32 zip2 inner_transpose） | 否 | :34 |
| raw | (2, BC, K) | f16 | ROW | 是 | :35, :37 |
| packed | (2, BC, K) | f16 | B32 | 是 | :36, :37 |
| ready | 票据数组 2，dma | | | | :38 |
| stored | 票据数组 2，dma | | | | :39 |

- 无 physical_tile32，无步长参数；槽位是显式第 0 维，两个缓冲都是 2 槽，槽下标同为 `slot = chunk % 2`（:44）。

## 循环结构

- 单层 `chunk`：`H.serial(0, chunks)`（:43），`chunks = N // BC`（:40，N 必须整除 BC）。
- 预提交：`H.serial(0, min(2, chunks))`（:41）；收尾：`H.serial(0, min(2, chunks))`（:59）。

## 调用点（循环内顺序）

| 行 | 调用 | 位置 | 实参要点 |
|---|---|---|---|
| :41–42 | `ready[initial] = dma_submit(raw[initial], W[initial*BC:(initial+1)*BC, :K])` | 循环前 | 预提交 2 块，用切片形式（无显式描述符） |
| :45 | `wait_dma(ready[slot])` | chunk 首 | |
| :46–48 | `if chunk >= 2: wait_dma(stored[slot])` | chunk | 等的是 chunk-2 的**写出**，因为 packed[slot] 还是它的 DMA 源（:47 注释） |
| :49 | `work_run(prepare_weight, workers, raw, packed, slot, slot, BC, K)` | chunk | raw、packed 整缓冲加两个槽位下标（raw_slot = slot） |
| :50–51 | `if chunk+2<chunks: ready[slot] = dma_submit(raw[slot], W[(chunk+2)*BC:(chunk+3)*BC, :K])` | chunk | 在 prepare_weight 之后（raw[slot] 刚被读完）；切片形式 |
| :52–58 | `stored[slot] = dma_submit(dst=Wp[chunk*BC:(chunk+1)*BC, :K], src=packed[slot], src_offset=slot*BC*K*2, dst_offset=chunk*BC*K*2, row_elements=K, rows=BC, src_stride=K*2, dst_stride=K*2, flags=1)` | chunk | **写出方向的 DMA**（VTCM → DDR）；`flags=1` = SELF_DMA_L2_PREP_DST（注释 :54–55）；描述符显式 |
| :59–60 | `wait_dma(stored[last])` | 循环后 | 补等待，`last` 取 0..min(2,chunks)-1 |
| :61 | `H.drain()` | 末尾 | |

## 异步配对与重叠

- 读 DMA：提交 :42、:51，等待 :45；预取距离 2，raw 2 槽。
- 写 DMA：提交 :55，等待 :48（下一次复用该槽，距离 2）与 :60（收尾）。
- 重叠：chunk 的 prepare_weight（向量块）与 chunk+1 的读 DMA、chunk-1 的写 DMA 同时进行；读写 DMA 共用同一个 DMA 队列/引擎（是否按提交顺序串行未知）。
- 循环前预提交 :41；循环后补等待 :59。

## 携带状态

- 无数值上的携带依赖（各 chunk 独立）。
- 槽位轮换 `chunk % 2`；`stored[slot]` 是跨 2 轮的存储依赖。

## 末尾与"只做一次"

- 无尾块（N % BC == 0）；单调用点。
- 无"只做一次"。

## 作者手定参数

| 参数 | 值 | 行 |
|---|---|---|
| BC | 128 | :33 |
| workers | 6 | :33 |
| raw、packed 槽位 | 2、2 | :35–36 |
| 预取距离 | 2 | :41, :50 |
| 写 DMA 标志 | flags=1 | :58 |
