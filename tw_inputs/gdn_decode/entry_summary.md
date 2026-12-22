# gdn_decode 手写入口结构摘要

源：`tilelang/examples/hexagon/gdn_decode/kernel.py`（只读）。入口 `gdn_decode` 在第 60–69 行，worker `gdn_decode_worker` 在第 17–57 行。

## 一句话
入口只做三件事：保留 VTCM 前缀、分配每个 worker 一份的状态缓冲、派发一次 `work_run`。没有 DMA、没有矩阵引擎、没有 ticket、没有重叠。head 的分配（`serial(tid, v_heads, nworkers)`）和 token 递推都在 worker 体内。

## 缓冲表
| 名字 | 形状 | dtype | 布局 | 片上 | 位置 |
|---|---|---|---|---|---|
| `Q,K,V` | 外部张量，按 `[hk, t]` / `[hv, t]` 取行（`Q[hk,t]` 一行 128） | 未知（worker 里 `cast="float32"`，源 dtype 由调用方给） | ROW（第 63 行） | 否 | 63 |
| `gates, betas` | 外部，`[hv, t]` 标量 | 未知（`scalar_cast` 到 f32） | ROW | 否 | 63 |
| `S0, S1` | 外部，`[hv]` 一份 128×128 | 未知（`H.copy` 无 cast，同 `state` 的 f32） | ROW | 否 | 63 |
| `output` | 外部，`[hv, t]` 一行 128 | f16（第 53 行 `cast="float16"`） | ROW | 否 | 63 |
| `state` | `(min(workers, v_heads), 128, 128)` | float32 | ROW（第 67 行） | 是，VTCM | 66–67 |
| `q,k,v,u,o`（worker 私有） | `(128,)` | float32 | ROW（第 25 行） | 局部（`alloc_local`，栈） | 20–25 |

`state` 的第一维是 worker 个数（每个 worker 用 `state[tid]`，第 19 行），不是槽位。不是 `physical_tile32`，没有步长参数。

## 入口语句
1. 第 63 行 `annotate_layout` 全部 ROW。
2. 第 65 行 `H.reserve_vtcm(2 MiB)`：注释写"保留原 decode VTCM 保留前缀；不是 buffer 的 layout 元数据"。作用是在 `state` 之前占住 2 MiB 前缀。**为什么需要，未知**（注释只说是兼容原实现）。
3. 第 66–67 行分配 `state`。
4. 第 68–69 行 `H.work_run(gdn_decode_worker, min(workers, v_heads), …)`：线程数 = min(workers, v_heads)。

## 循环结构与迭代域（都在 worker 里）
- `for hv in serial(tid, v_heads, nworkers)`（第 26 行）：head 轮转分配；`hk = hv % k_heads`（第 27 行，GQA 映射）。
- `for t in serial(tokens)`（第 29 行）：token 串行递推，**携带依赖**是 `S`（第 19 行 `state[tid]`）。
- 内层两个 `for dk in serial(128)`（第 38、54 行）：对状态逐行读、逐行写。

## 调用点
| 调用 | 位置 | 所在循环 | 说明 |
|---|---|---|---|
| `work_run` | 68 | 无（只做一次） | 实参：Q,K,V,gates,betas,S0,S1,output,state,tokens,k_heads,v_heads；线程数 `min(workers, v_heads)` |
| `H.copy(dst=S, src=S0[hv])` | 28 | head 循环 | worker 内同步拷贝，不是 DMA |
| `H.copy(dst=S1[hv], src=S)` | 57 | head 循环 | 同上 |
| 其余 | 30–56 | token 循环 | 全是向量代码 |

没有 `dma_submit` / `wait_*` / `hmx_*`。没有提交–等待配对，没有预提交，没有收尾补等待。

## 状态与特殊条件
- 跨迭代保留的状态：`S`（每 head 一份 128×128 f32，在 token 循环里原地更新，head 开始时从 `S0` 拷入、结束时拷到 `S1`）。
- 末尾不满的块：无分块；head 数不被线程数整除时最后一轮部分线程空闲（`serial(tid, v_heads, nworkers)` 自然处理）。
- "只做一次"：`work_run` 本身只一次；无条件。

## 作者手定参数
| 参数 | 值 | 位置 |
|---|---|---|
| `workers` | 6（默认，编译期） | 62 |
| `tokens` | 1（默认） | 62 |
| `k_heads, v_heads` | 16, 32 | 62 |
| VTCM 保留前缀 | 2 MiB | 65 |
| `state` 的 worker 维 | `min(workers, v_heads)` | 66 |
