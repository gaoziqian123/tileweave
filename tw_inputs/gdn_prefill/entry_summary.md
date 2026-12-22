# gdn_prefill 手写入口结构摘要

源：`tilelang/examples/hexagon/gdn_prefill/kernel.py`（只读）。入口 `gdn_prefill` 第 320–382 行；入口内联辅助 `prefetch` 第 245–253 行、`chunk_compute` 第 256–317 行（这两个也算入口代码，因为里面是 DMA/HMX 提交和等待）；worker `phase1a/1b/2/3/4/5/6` 第 50–242 行。

## 1. 缓冲表（第 325–352 行分配，353–361 行标布局）
**"槽位维"有两种，不要混淆**：
- 流水槽位（2 个，`slot = chunk % 2`）：只有 DMA 原始输入 `qr,kr,vr,g,beta,graw,braw`（326–329 行第一维 2）。
- "head 平面"（第一维 6）：其余所有缓冲第一维 6 = 同时驻留的 head 数 = workers。`physical_tile32` 的 `slot_plane_stride` 实际是"每个 head 一份的字节数"，不是流水槽位。HMX 阶段的缓冲都是单份（没有跨 chunk 双缓冲）。

### 1.1 外部原始输入（带 2 个流水槽位，f32，ROW）
| 名 | 形状 | 位置 | 说明 |
|---|---|---|---|
| `qr,kr,vr` | (2,6,64,128) | 326–327 | DMA 目标，每 head 一块 64×128 |
| `g,beta` | (2,6,64) | 328 | 由 `gather_vector` 从 `graw/braw` 转置而来（55–56 行） |
| `graw,braw` | (2,64,6) | 329 | 带步长的 DMA 目标，行距固定 6 个元素（`dst_stride=24` 字节，251–252 行），即使 `count<6` |
| `sr` | (6,128,128) | 327 | f32 状态，**跨 chunk 携带**；每个 head batch 开始时 DMA 自 `S0`（365），结束时 DMA 到 `S1`（380） |
| `out` | (6,64,128) | 330 | f32 输出暂存，phase5 写，随后 DMA/拷贝到 `output` |

### 1.2 HMX 操作数/结果（f16，物理布局 `physical_tile32`，353–361 行）
布局参数全是"该缓冲的 tile 行数×列数"的函数（我对照 4 个例子验算过）。记 R=行数，C=列数（逻辑 m×k 或 k×n）：
- 行优先 tile 序：`byte_row_stride = (C/32)*2048`，`byte_column_stride = 2048`，`slot_plane_stride = slot_bytes = (R/32)*byte_row_stride`。例：R128 = [64,128] → 8192 / 2048 / 16384 ✓；R64 = [64,64] → 4096 / 2048 / 8192 ✓；S128 = [128,128] → 8192 / 2048 / 32768 ✓；DT = [128,64] → 4096 / 2048 / 16384 ✓。
- 列优先 tile 序（权重 B）：`byte_row_stride = 2048`，`byte_column_stride = (R/32)*2048`，`plane = (C/32)*byte_column_stride`。例：B128 = [128,128] → 2048 / 8192 / 32768 ✓；B64 = 用于 [64,128] 的 kc/vp/dc（R=64, C=128）→ 2048 / 4096 / 16384 ✓。
- `inner_transpose=True`（KT）= 行优先布局 + tile 内转置，参数同 R128。
- ONE = [32,32] 单 tile：2048/2048/2048。

| 名 | 形状 | 布局 | 角色 |
|---|---|---|---|
| `q,qp` | (6,64,128) f16 | R128 | HMX 左操作数（`q`=Q*γ缩放前，`qp`=…，具体含义由 worker 决定，**未知**） |
| `k,kp` | (6,64,128) | R128 | 左操作数 |
| `kt` | (6,64,128) | KT | 右操作数（转置读） |
| `kc` | (6,64,128) | B64 | 右操作数（权重） |
| `state` | (6,128,128) | B128 | 右操作数 = f16 状态，由 `sr` 每 chunk 重新生成（phase1a 74–76 行） |
| `kk,qk,inv,a` | (6,64,64) | R64 | 结果/操作数；`inv` 被 HMX 部分写（`inv[h,32:64,:32]`，286 行） |
| `vi,oi,delta,oa` | (6,64,128) | R128 | 结果 |
| `vp,dc` | (6,64,128) | B64 | 右操作数 |
| `dt` | (6,128,64) | DT | 左操作数 |
| `su` | (6,128,128) | S128 | 结果 |
| `l10,neg,prod` | (6,32,32) | ONE | 小块 |

### 1.3 其余缓冲（ROW，向量 worker 的中间结果，338–352 行）
`scan,gamma,lam,lamh`（6,64）、`decay,decay_a,lower`（6,64,64）、`rows`（6,32,32）、`kh,qh,prime,sh,vih,dh`（f16 ROW）、`kkh,qkh,ah,ih`（6,64,64）、`nh`（6,32,32）。`lower`、`rows` 在我看到的 worker 里**未被使用**（未知是否死缓冲）。

## 2. 循环结构与迭代域
```
for base in serial(0, 32, 6)              # 362  head batch；32 = 5*6 + 2，尾批 count = min(6, 32-base) = 2
    count = min(6, 32-base)               # 363
    [DMA S0 -> sr[h] ... ; wait_dma(最后一个)]   # 364-366
    ready = alloc_ticket_array(2, "dma")  # 367
    预提交 chunk 0 的 prefetch             # 368-369
    for chunk in serial(tokens//64)       # 370  tokens: Dynamic(max=1024, multiple_of=64)，无尾块
        start = chunk*64; slot = chunk%2  # 371-372
        wait_dma(ready[slot])             # 375
        if chunk+1 < n: ready[(chunk+1)%2] = prefetch(next)   # 376-377
        chunk_compute(...)                # 378
    [DMA sr[h] -> S1 ... ; wait_dma(最后一个)]   # 379-381
H.drain()                                 # 382
```
`tokens//64`：chunk 大小 64 是算法常量（chunk64 数学），不是调优参数。

## 3. 调用点（按 `chunk_compute` 第 257–317 行的顺序，一个 chunk 内）
`(h)` 表示对 `h in serial(count)` 逐 head 提交，`work_run(…, count, …)` 的线程 tid = head。

| # | 行 | 调用 | 读 | 写 | 备注 |
|---|---|---|---|---|---|
| 1 | 259 | `work_run(phase1a, count, b, slot)` | `kr[slot], sr, graw[slot], braw[slot]` | `g,beta,scan,gamma,lam,lamh,k,kp,kh,kt,sh,state` | 同步 |
| 2 | 261–263 | `hmx_batch`：`kk[h] = k[h] @ kt[h]^T`（shallow）| k, kt | kk | `kk` 保存最后一个 head 的 ticket |
| 3 | 264–266 | `hmx_batch`：`vi[h] = kp[h] @ state[h]` | kp, state | vi | |
| 4 | 267 | `work_run(phase1b)` | `qr[slot], gamma, lamh, kh, k, lam` | `q,qp,qh,decay,decay_a,kc` | 与 2、3 重叠 |
| 5 | 269 | `wait_hmx(kk)` | | | 在提交 6 之前等（而不是在第一个读者 phase2 之前） |
| 6 | 270–275 | `hmx_batch`：`qk[h] = q@kt^T`；`hmx_batch`：`oi[h] = qp@state` | | qk, oi | |
| 7 | 276 | `work_run(phase2)` | kk, beta[slot], decay | inv, neg, l10 | 与 6 重叠 |
| 8 | 278 | `wait_hmx(qk)` | | | 在提交 9 之前等；其实 phase3 才第一个读 qk |
| 9 | 279–281 | `hmx_batch`：`prod[h] = l10[h] @ inv[h,:32,:32]`（`rhs_tile_interpretation="row_bytes"`）| l10, inv | prod | |
| 10 | 282 | `work_run(phase3, count, b, slot, base, start)` | qk, vi, vr[slot], beta[slot], decay_a, inv | a, vp | 与 9 重叠；`vi` 的完成由第 8 行等 `qk` 隐含（队列有序） |
| 11 | 284–287 | `hmx_batch`：`inv[h,32:64,:32] = neg[h] @ prod[h]`；`wait_hmx(inv10)` | neg, prod | inv 的子区域 | 提交后立刻等 |
| 12 | 288–291 | `hmx_batch`：`delta[h] = inv[h] @ vp[h]`；`wait_hmx(delta)` | inv, vp | delta | 提交后立刻等 |
| 13 | 292 | `work_run(phase4, count, b, base, start)` | delta, decay_a | dc, dt, prime | |
| 14 | 294–296 | `hmx_batch`：`oa[h] = a[h] @ dc[h]` | a, dc | oa | |
| 15 | 297–299 | `hmx_batch`：`su[h] = dt[h] @ kc[h]` | dt, kc | su | |
| 16 | 300 | `wait_hmx(oa)` | | | |
| 17 | 305 | `work_run(phase5)` | oi, oa | out | 与 15（su）重叠 |
| 18 | 307–312 | 每 head：`cpu_output` ? `H.copy(output[…], out[h])` : `out = dma_submit(output[start:start+64, base+h, :], out[h])` | out | output | `cpu_output` 是编译期开关 |
| 19 | 313 | `wait_hmx(su)` | | | |
| 20 | 314 | `work_run(phase6, count, b, has_next)` | su, sr, lam | sr（原地更新）| 与 18 的 DMA 重叠；`has_next` 形参未被使用 |
| 21 | 315–316 | `wait_dma(out)`（只等最后一个 head 的 ticket）| | | |

另有：`profile_mark(0..7)` 在每相之间（258, 260, 265, 268, 277, 283, 293, 306, 317 行；**无条件**，不受 `profile_phases` 控制）；调试用的 `trace_buffer` 循环（302–304 行）。

**预取**（`prefetch`，245–253 行，返回最后一个 ticket）：对 `h in serial(count)`：3 个 `dma_submit`：`Q[start:start+64,(base+h)%16,:]→qr[slot,h]`、`K[...(base+h)%16...]→kr[slot,h]`、`V[start:start+64, base+h, :]→vr[slot,h]`；再各 1 个带步长的 `dma_submit`：`gates[start:start+64, base:base+count]→graw[slot]`、`betas`同（`src_offset=(start*32+base)*4, dst_offset=slot*64*6*4, rows=64, row_elements=count, src_stride=128, dst_stride=24`）。共 `3*count+2` 个 DMA，**只返回最后一个（betas）的 ticket**，`wait_dma(ready[slot])` 只等它——依赖 DMA 队列按序完成。

## 4. 异步任务的提交–等待配对和重叠
| 任务 | 提交 | 等待 | 与什么重叠 |
|---|---|---|---|
| 下一 chunk 的 prefetch（DMA）| 376–377（chunk 开头，等完本 chunk 之后）| 下个迭代 375 | 整个 `chunk_compute` |
| kk, vi（HMX）| 262, 265 | 269（只等 kk，vi 靠队列有序）| phase1b |
| qk, oi | 272, 275 | 278（只等 qk）| phase2 |
| prod | 281 | 隐含：287 等 inv10 时 prod 已完成（队列有序）| phase3 |
| inv10 / delta | 286 / 290 | 287 / 291，提交即等 | 无 |
| oa, su | 296, 299 | 300（oa）、313（su）| phase5（与 su）、phase6 与输出 DMA |
| 输出 DMA | 312 | 316 | phase6 |
| 初始状态 / 终态 DMA | 365 / 380 | 366 / 381，提交即等 | 无 |

- 循环前预提交：`ready[0] = prefetch(chunk 0)`（369）。
- 循环内预提交：distance 1（376–377）。
- 循环后补等待：无（因为最后一个 chunk 不预取，`chunk+1 < tokens//64` 守卫）；终态 DMA 后 `wait_dma`，最后 `H.drain()`。
- **所有等待都只等一批里的最后一个 ticket**，正确性依赖 DMA/HMX 队列各自按提交序完成。**这个保证在 H 语言参考里怎么写：未知**（设计 §3.1 写 HMX "按提交顺序排队"；DMA 未写）。

## 5. 跨迭代携带的状态
- `sr`（f32 状态）：phase6 更新（241 行）；下一 chunk 的 phase1a 重新生成 `sh/state`（74–76 行）。chunk 间串行（距离 1）。
- `state`（f16 HMX 右操作数）：phase1a 写，同一 chunk 内 3 次读（vi, oi），chunk 内死亡；**不是**跨 chunk 携带。
- 其余缓冲全在 chunk 内产生、消耗。`g,beta` 虽有 2 个槽位，但生命期在一个 chunk 内（可只开 1 个槽位）；手写版开 2 个，是"随原始输入一起"的简化。

## 6. 末尾不满的块、"只做一次"
- chunk 方向：无尾块（`multiple_of=64`，整数个 chunk）。
- head 方向：尾批 count = 32 − 30 = 2；同一份代码用 `count` 参数，没有第二个调用点。
- "只做一次"：无（每个 head batch 都重做状态装载）。`has_next`（378）传给 phase6，但 phase6 不用它。

## 7. 作者手定参数
| 参数 | 值 | 位置 |
|---|---|---|
| `workers` | 6（默认），也是 head batch 大小 | 323, 362 |
| chunk 大小 | 64（算法常量）| 370 |
| 流水槽位数 | 2；预取距离 1 | 326, 372, 376 |
| 32 个 value head，16 个 qk head | 常量 | 362, 248–249 |
| `prefetch_enabled` / `cpu_output` / `trace_buffers` / `profile_phases` | True / False / False / False | 323 |
| MMA 方式 | 全部 `mma_mode="shallow"`（hmx_batch 的要求）| 各提交处 |
