# gemm_prefill_packed 入口结构摘要

源：`tilelang/examples/hexagon/gemm_prefill_packed/kernel.py`。入口在第 59–102 行（44 行）。worker：`prepare_activation` :21–37，`store_output` :40–56。写法与 gemm_prefill（`gemm_prefill/kernel.py:64–99`）一致，区别是没有 raw 缓冲和 prepare_weight，权重已是 B32 布局，DMA 直接进 B。

## 缓冲表

| 名字 | 形状 | 类型 | 布局 | 片上 | 行 |
|---|---|---|---|---|---|
| X | (M, K) | f16 | ROW | 否 | :61 |
| Wp | (N, K) | f16 | **B32**（接口里声明的 tile32 zip2 inner_transpose） | 否 | :61 |
| Y | (M, N) | f32 | ROW | 否 | :61 |
| staging | (workers, 1, 2, K) | f16 | ROW | 是 | :62, :66 |
| A | (BR, K) | f16 | A32 = tile32(zip=2, tile_order=row) | 是 | :63, :66 |
| B | (**3**, BC, K) | f16 | B32 | 是 | :64, :66 |
| C | (2, BR, BC) | f16 | C32 | 是 | :65, :66 |
| ready | 票据数组 3，engine=dma | | | | :67 |
| done | 票据数组 2，engine=hmx | | | | :68 |

- 没有 physical_tile32：槽位是显式的第 0 维，步长由逻辑形状推出；矩阵乘提交也不带步长参数。
- 槽位下标：B 用 `ring = chunk % 3`（:83），C 用 `slot = chunk % 2`（:82），票据 `ready[ring]`、`done[slot]`。

## 循环结构

- 外层 `mr`：`H.serial(0, M, BR)`（:70），M 是 Dynamic(max=1024)；`rows = min(BR, M-mr)`（:71）。
- 内层 `chunk`：`H.serial(0, chunks)`（:81），`chunks = N // BC`（:69，要求 N 整除 BC，无列尾块）。
- 预取子循环：`H.serial(0, min(2, chunks))`（:76）。

## 调用点

| 行 | 调用 | 位置 | 实参要点 |
|---|---|---|---|
| :72 | `work_run(prepare_activation, workers, X, staging, A, mr, rows, 0, K)` | mr 循环、chunk 循环之前 | 整个 X 加偏移 (first_row=mr, rows, k0=0, valid_k=K)，不是切片；单调用点，M 尾块用 rows 传入 |
| :76–80 | `ready[initial] = dma_submit(dst=B[initial], src=Wp[initial*BC:(initial+1)*BC, :K], src_offset=initial*BC*K*2, dst_offset=initial*BC*K*2, row_elements=K, rows=BC, src_stride=K*2, dst_stride=K*2)` | mr 内、chunk 循环前（预提交 2 块） | 显式 transport 描述符；ready[initial] 对应 ring 槽 initial |
| :84 | `wait_dma(ready[ring])` | chunk 循环首 | |
| :85–86 | `done[slot] = hmx_submit(dst=C[slot], lhs=A, rhs=B[ring], transpose_rhs=True, scale=1.0, valid_m=rows, valid_n=BC, valid_k=K)` | chunk | 无步长参数 |
| :87–88 | `if chunk>0: wait_hmx(done[(chunk-1)%2])` | chunk | 先提交本块，再等上一块 |
| :89–97 | `if chunk+2<chunks: ready[ahead] = dma_submit(...)`，`ahead=(chunk+2)%3`，`src_offset=(chunk+2)*BC*K*2`，`dst_offset=ahead*BC*K*2` | chunk | 在 wait_hmx 之后；注释 :90–92 说明槽位 (chunk+2)%3 == (chunk-1)%3 刚被 hmx(chunk-1) 读完，chunk 0 时指向未用的槽 2 |
| :98–99 | `if chunk>0: work_run(store_output, workers, C, Y, (chunk-1)%2, mr, (chunk-1)*BC, rows, BC, BC)` | chunk | 单调用点；cols 恒为 BC |
| :100 | `wait_hmx(done[(chunks-1)%2])` | mr 内、chunk 循环后 | 补等待 |
| :101 | `work_run(store_output, ..., (chunks-1)%2, mr, (chunks-1)*BC, rows, BC, BC)` | mr 内、chunk 循环后 | 补写出，与 :99 是第二个调用点（循环体里的是 chunk-1，循环后的是最后一块） |
| :102 | `H.drain()` | 末尾 | |

## 异步配对与重叠

- DMA：提交 :77（预提交，块 0、1）与 :94（块 c+2，在块 c 循环里）；等待 :84（块 c 开头）。预取距离 2，B 环 3 槽。
- HMX：提交 :85，等待 :88（在**下一轮**提交之后——等的是 chunk-1）与 :100（最后一块）。重叠：hmx(chunk) 与 store_output(chunk-1) 同时跑；dma(chunk+2) 与二者也重叠。
- 每个 mr 迭代自成一套：DMA 与 HMX 都在 mr 迭代结束时清空（:100 之后没有在途 DMA，因为 chunk+2<chunks 守卫）；C 的槽位轮换 `chunk % 2` 从 mr 到 mr 重新从 0 开始（`chunks` 为偶数时才接得上，未知奇数情形，这里 N=4096、BC=128，chunks=32）。

## 携带状态

- 跨 chunk：ring/slot 轮换（纯标量函数 chunk）；无数值上的携带依赖（各列块独立）。
- 跨 mr：无；A 在 mr 开头被覆盖（:72）。注意 A 被上一 mr 的最后一次 hmx 读，该 hmx 在 :100 已等待完毕，所以覆盖安全。

## 末尾与"只做一次"

- 行尾（M 不被 BR 整除）：靠 rows 参数，单调用点。
- 列尾：不存在（N % BC == 0 是前提，:69）。
- "只做一次"：无。

## 作者手定参数

| 参数 | 值 | 行 |
|---|---|---|
| BR | 480 | :60 |
| BC | 128 | :60 |
| workers | 6 | :60 |
| B 环槽位 | 3 | :64（与预取距离 2 配套） |
| C 槽位 | 2 | :65 |
| 预取距离 | 2 | :76, :89 |
| staging 形状 (workers,1,2,K) | 每 worker 2 行 | :62 |
