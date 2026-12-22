# kda_prefill 手写入口结构摘要

源：`tilelang/examples/hexagon/kda_prefill/kernel.py`（**冻结，只读**，只用 cat/awk 读过，未 import、未写任何文件）。入口 `kda_prefill` 第 457–583 行。worker/inline：`phase_init` 73–78、`phase_final` 81–85、`a_load` 89–110、`a_operands` 113–164、`diag_block` 167–286（内联）、`phase_a` 289–295、`phase_a_load` 302–305、`phase_a_split` 308–318、`phase_b` 322–337、`phase_c` 341–351、`phase_d` 355–380、`trace_*` 384–454（调试）。

## 1. 缓冲表（462–497 行）
**第一维 6 = head 平面（lane）**，不是流水槽位。整个内层循环没有跨 chunk 的双缓冲，没有预取，因此没有任何"槽位下标表达式"。HMX 缓冲的 `physical_tile32` 参数是该缓冲 tile 行列数的函数（公式与 gdn_prefill 摘要第 1.2 节相同；本文件 25–44 行：R128/R64/R32/S128/DT/ONE/B128/B64/KT32）。

| 名 | 形状 | dtype | 布局 | 说明 |
|---|---|---|---|---|
| `q,k,v,g` | (6,64,128) | f32 | ROW | 由 `a_load` 内的 DMA 装入（92–95 行）；`g` 随后原地求前缀和（104–108）|
| `beta` | (6,64) | f32 | ROW | DMA，带步长（97–99）|
| `s` | (6,128,128) | f32 | ROW | **状态**（[dv][dk]），跨 chunk 携带 |
| `f32a,f32b` | (6,64,128) | f32 | ROW | 向量阶段暂存，**被不同 worker 复用**（phase_b 327, phase_d 358–359）|
| `ds32` | (6,128,128) | f32 | ROW | phase_d |
| `ql,kl,kr` / `qlt,klt,krt,kt,gt,qt` | (6,32,128) / (6,128,32) | f32 | ROW | `diag_block` 的 scratch（`scr` 槽）|
| `dq,dk,dqt,dkt,lrow,tr` | (6,32,32) | f32 | ROW | 同上 |
| `devs` | (6,128) | f32 | ROW | 声明了但本文件里没看到被使用（`diag_block` 用函数局部 `devs`，179 行）——**未知是否死缓冲** |
| `s16,scol` | (6,128,128) f16 | | ROW / B128 | 状态 f16 版 / HMX 权重 tile（`pack_state` 64–69 行）|
| `qg_t,bkg_t` | (6,64,128) f16 | | R128 | HMX 左操作数 |
| `kd16` / `kd_ct` | (6,64,128) | | ROW / B64 | |
| `lq_t,lk_t` | (6,32,128) | | R32 | |
| `rk16` / `rk_ct` | (6,32,128) | | ROW / KT32 | |
| `aqk_t,t_t` | (6,64,64) | | R64 | **被向量块和 HMX 分区域写**：向量写对角块（262, 282 行）与上三角清零（161–162），HMX 写 `[32:64, 0:32]`（530, 533 行）|
| `akk10_t,x_t,negt11_t` | (6,32,32) | | ONE | |
| `p_t,ointer_t` | (6,64,128) | | R128 | HMX 结果 |
| `r16` / `r_ct` | (6,64,128) | | ROW / B64 | |
| `vnew_t,vnew16,vnew_ct,vnewt_t` | (6,64,128)/(6,128,64) | | R128 / ROW / B64 / DT | |
| `ointra_t` / `ds_t` | (6,64,128) / (6,128,128) | | R128 / S128 | |

## 2. 循环结构与迭代域（498–583 行）
```
n_batch = min(workers, heads)                                    # 498   workers 是运行时标量 1..6
h0 = 0
while h0 < heads:                                                # 502   head batch；heads=32、workers=6 → 5 批×6 + 尾批 2
    nb = min(heads-h0, n_batch)                                  # 503
    split = nb < n_batch and 2*nb <= workers                     # 504   尾批拆分条件（运行时标量）
    n_split = min(min(nb, n_batch-nb), workers-2*nb) if split    # 505-507
    work_run(phase_init, nb, b, s0, h0)                          # 508
    for c in serial(tokens//64):                                 # 511   tokens=960 静态，无尾块
        t0 = c*64
        A:  split ? [work_run(phase_a_load, nb) ; work_run(phase_a_split, 2nb+n_split)] : work_run(phase_a, nb, …)   # 513-517
        HMX-1: for i in serial(nb): hmx_batch { 6 次 hmx_submit }          # 523-533
        wait_hmx(last)                                                      # 536
        B:  work_run(phase_b, nb)                                            # 541
        HMX-2: for i in serial(nb): hmx_batch { 1 次 }                       # 546-549
        wait_hmx(last)                                                       # 552
        C:  work_run(phase_c, nb)                                            # 557
        HMX-3: for i in serial(nb): hmx_batch { 2 次 }                       # 562-566
        wait_hmx(last)                                                       # 569
        D:  work_run(phase_d, nb, b, o, h0, t0, c+1 < tokens//64)            # 574
    work_run(phase_final, nb, b, s1, h0)                         # 579
    h0 += n_batch                                                # 582
H.drain()                                                        # 583
```
每个 worker 内部（`tid` = head = 槽位）自己做 DMA 进出（`a_load` 92–100、`phase_d` 365–366、`phase_init` 76–77、`phase_final` 84–85）。入口里**没有 `dma_submit`/`wait_dma`**。

## 3. 调用点
| # | 行 | 调用 | 线程/循环 | 实参要点 |
|---|---|---|---|---|
| 1 | 508 | `work_run(phase_init, nb, b, s0, h0)` | 每 batch 一次 | 内含 DMA `s0[h0+tid]→b.s[tid]`、`pack_state`（→`scol`）|
| 2 | 514–515 | `phase_a_load`（nb）+ `phase_a_split`（2nb+n_split）| 仅 split | 见第 6 节 |
| 3 | 517 | `phase_a`（nb）| 非 split | 内含 DMA q,k,v,g,beta（`h0+tid`, `t0`）、G 前缀和、`a_operands`、`diag_block(tid,tid,b,0)` 和 `…1` |
| 4 | 521, 540, 545, 556, 561, 573, 578 | `trace_*` | `trace_buffers` 开关 | 调试，不进输入 |
| 5 | 523–533 | HMX-1：每 head 一个 `hmx_batch`，**6 个乘积**按 head 优先、任务顺序提交：P=`bkg·scol`、O_inter=`qg·scol`、A_qk 非对角=`lq·rk_ct^T`、akk10=`lk·rk_ct^T`、X=`akk10·t_t[0:32,0:32]`（row_bytes）、T10=`negt11·x_t` → `t_t[32:64,0:32]`（最后一个，ticket `last`）| `i in serial(nb)` | 批内第 5、6 个乘积依赖本批里前面的结果，**批内不等待** |
| 6 | 536 | `wait_hmx(last)` | | 只等最后一个 head 的最后一个乘积 |
| 7 | 541 | `work_run(phase_b, nb, b)` | | 读 `p_t, beta, v`；写 `r16, r_ct`；内含 `H.copy(f32a ← p_t, unpack_pair_f16_f32)` |
| 8 | 546–549 | HMX-2：每 head 一个批，1 个乘积 `vnew_t = t_t·r_ct` | | |
| 9 | 552 | `wait_hmx(last)` | | |
| 10 | 557 | `work_run(phase_c, nb, b)` | | 读 `vnew_t`；写 `vnew16, vnew_ct, vnewt_t` |
| 11 | 562–566 | HMX-3：每 head 一个批，2 个乘积：`ointra = aqk_t·vnew_ct`、`ds_t = vnewt_t·kd_ct` | | |
| 12 | 569 | `wait_hmx(last)` | | |
| 13 | 574 | `work_run(phase_d, nb, b, o, h0, t0, has_next)` | | 读 `ointer_t, ointra_t, ds_t, g, s`；写 `o`（内含 DMA+等待）、原地更新 `s`；`has_next` 为真时 `pack_state`（重新生成 `scol`）|
| 14 | 579 | `work_run(phase_final, nb, b, s1, h0)` | | 内含 DMA `b.s[tid]→s1[h0+tid]` |

HMX 乘积都是 `mma_mode="shallow"`（批内要求）。`rhs_tile_interpretation="row_bytes"` 用于 532–533。

## 4. 异步任务的提交–等待配对和重叠
- HMX 每组都是"提交一整组 → 立刻 `wait_hmx(last)`（只等最后一个 head 的最后一个乘积，靠队列有序）→ 下一个向量相"。**没有任何重叠**：向量单元在 HMX 运行期间空闲，HMX 在向量相期间空闲。这是 H 语言里写出的"串行流水"，不是错误——冻结的 self 就是这个结构（注释 1–15 行）。
- DMA 全部在 worker 内（每 worker 自己的队列）。入口不提交 DMA，没有循环前预提交，没有循环后补等待。
- 循环前后的收尾：`phase_init`（每 batch 开头）、`phase_final`（每 batch 结尾）、最后 `H.drain()`。

## 5. 跨迭代携带的状态
- `s`（f32 状态）：phase_d 原地更新（374 行）；
- `scol`（f16 HMX 权重 tile）：phase_d 末尾 `pack_state`（378 行，**最后一个 chunk 跳过**，因为 `has_next` 为假）；phase_init 里首次生成。被 HMX-1 的前两个乘积在**下一个 chunk** 读（携带距离 1）。
- 其余缓冲都在一个 chunk 内产生并消耗。

## 6. 末尾不满的块 / "只做一次"
- chunk 方向无尾块（`tokens=960`，`tokens//64`）。
- **head 方向的尾批**：`heads=32, n_batch=6` → 最后一批 nb=2。若 `nb < n_batch and 2*nb <= workers`（504）就用拆分：`phase_a_load`（nb 个线程只做 DMA 与前缀和）+ `phase_a_split`（`2nb+n_split` 个线程：job j<nb 做 `a_operands`，nb≤job<2nb 做对角块 0（以及 `j>=n_split` 时对角块 1），job ≥2nb 用空闲槽 nb+j 的 scratch 做对角块 1，309–318 行）。目的：用空闲线程并行对角块工作。数值不变。
- 条件 `has_next`（574）：只影响 `pack_state` 是否执行。
- "只做一次"（每 batch）：`phase_init`、`phase_final`。

## 7. 作者手定参数
| 参数 | 值 | 位置 |
|---|---|---|
| `workers` | 运行时 1..6，且 = head batch 大小（lane 数）| 459, 498 |
| chunk | 64（算法常量）| 511 |
| `tokens, heads` | 960, 32（静态）| 459 |
| `STACK` | 32768（每个 worker 开头 `stack_budget`）| 50 |
| 数值常量 | `SCALE, EXP_FLOOR_*, MID_LIMIT=80` | 46–49 |
| `phase_marks`, `trace_buffers` | False | 460；worker 里直接使用名字 `phase_marks`（隐式转发，非形参）|
