# fa_prefill 入口结构摘要

源：`tilelang/examples/hexagon/fa_prefill/kernel.py`。入口 `fa_prefill` 在第 219–379 行（161 行）。入口调用的内联辅助：`alloc_fa_buffers` :9–31，`dma_cache` :34–40，`prefetch_kv` :43–54，`prefetch_next` :57–95，`build_inverse_diagonal` :98–105（合计 89 行，也属于调度代码）。worker：`softmax_worker` :173–180（体 `softmax_body` :108–170），`prepare_q` :183–188，`prepare_k` :191–198，`prepare_v` :201–205，`store_output` :208–216。

参数默认值（:220）：`seq` Dynamic(max=1024)=960，BR=192，BC=320，workers=6，scale=0.0883883476。dim=128、GQA 组 4、kv_heads 8 都写死。

## 缓冲表

`rows = align_up(BR*4, 32)`（:11；默认 768）；入口里 `padded_rows = (BR*4+31)//32*32`（:230，同值）。全部在 VTCM（:223，`alloc_fa_buffers` :14–31）。

| 名字 | 形状 | 类型 | 布局 | 行 |
|---|---|---|---|---|
| q_raw | (4, BR, 128) | f16 | 未标注（未知，按行主序用） | :15 |
| q | (rows, 128) | f16 | Q32 | :16, :238 |
| k_raw | (2, BC, 128) | f16 | 未标注 | :17 |
| v_raw | (2, BC, 128) | f16 | 未标注 | :18 |
| k | (2, BC, 128) | f16 | K32 | :19, :238 |
| v | (2, BC, 128) | f16 | V32 | :20, :238 |
| scores | (2, rows, BC) | f16 | S32 | :21, :238 |
| probabilities | (2, rows, BC) | f16 | S32 | :22, :238 |
| output | (2, rows, 128) | f16 | O32 | :23, :239 |
| output_row | (rows, 128) | f16 | O_ROW32 | :24, :239 |
| diagonal | (2, rows//32, 32, 32) | f16 | 未标注 | :25 |
| inverse | (rows//32, 32, 32) | f16 | 未标注 | :26 |
| maxima | (align_up(rows,64),) | f32 | — | :27 |
| sums | (align_up(rows,64),) | f32 | — | :28 |
| scratch | (workers, 2, align_up(BC,128)) | f16 | — | :29 |
| mask | (4, BR, BC) | f16 | 未标注 | :30 |

另有 DMA 票据：`k[2]`、`v[2]`、`mask[2]`（:45–47）、`mask_slot[2]` 标量（:48）、`mask_cache`（`source[4]` 标量、`ready[4]` 票据、`next` 标量，:36–38）、`qk_tickets[2]`（hmx，:275）、`qt`（q 的票据，:251）。

### physical_tile32 的参数（:231–237）

6 个布局，物理步长是 (BC, padded_rows, dim=128) 的函数。字节数按 f16（×2）算：

| 布局 | tile_order / transpose | byte_row_stride | byte_column_stride | slot_plane_stride = slot_bytes | padded_rows |
|---|---|---|---|---|---|
| Q32 | row | 8192 (= 4 tile × 2048) | 2048 | padded_rows × 256 | padded_rows |
| K32 | row, inner_transpose | 8192 | 2048 | BC × 256 | — |
| V32 | **column** | 2048 | BC × 64 | BC × 256 | — |
| S32 | row | BC × 64 | 2048 | padded_rows × BC × 2 | padded_rows |
| O32 | **column** | 2048 | padded_rows × 64 | padded_rows × 256 | padded_rows |
| O_ROW32 | row | 8192 | 2048 | padded_rows × 256 | padded_rows |

模式（可作公式候选，未验证）：2048 = 一个 32×32 f16 tile 的字节数；row 序的 `byte_row_stride` = (dim/32) × 2048；column 序的 `byte_column_stride` = (该缓冲的行数/32) × 2048 = 行数 × 64；`slot_plane_stride` = 行数 × (列数 × 2)。
矩阵乘提交里的步长参数是这些布局步长的直接复用：QK：`lhs_row_stride=8192`（Q32 行步）、`rhs_col_stride=8192`（K32 行步）、`dst_row_stride=BC*64`（S32 行步）、`dst_col_stride=2048`（S32 列步）；PV：`lhs_row_stride=BC*64`（S32）、`rhs_col_stride=BC*64`（V32 列步）、`dst_row_stride=2048`、`dst_col_stride=padded_rows*64`（O32）、`prefix_lhs_row_stride=2048`、`prefix_rhs_row_stride=2048`、`prefix_rhs_col_stride=padded_rows*64`（O32 列步）；归一化：`dst_row_stride=8192`、`dst_col_stride=2048`（O_ROW32）。`m_tiles=rows//32`，`n_tiles=ceildiv(valid_n,32)` 或 4，`k_tiles=4`（=128/32）或 `ceildiv(valid_k,32)`/`BC//32`。

## 循环结构与迭代域

| 层 | 行 | 范围 |
|---|---|---|
| kv_head | :240 | `H.serial(0, 8)`，写死 8 |
| q_start | :241 | `H.serial(0, seq, BR)`；`q_rows = min(BR, seq-q_start)`（:243），`rows = align_up(q_rows*4, 32)`（:244，覆盖入口外层 `rows` 名字） |
| block | :287 | `H.serial(0, ceildiv(seq, BC))`；`slot = block%2`，`kv_rows = min(BC, seq-block*BC)`（:288） |

## 调用点（按执行顺序；记 b = block）

### 每个 (kv_head, q_start) 的前导（:242–286）

| 行 | 调用 | 说明 |
|---|---|---|
| :242 | `mask_cache = dma_cache(slots=4)` | 每个 q_start 新建；`source[4]` 填 -1（:39） |
| :245–247 | `if q_rows<BR: for mslot in 4: fill(mask[mslot, :ceildiv(align_up(q_rows*4,32),4), :], 0)` | 尾块清零 mask 的行（填充行） |
| :251–256 | `qt = dma_submit(dst=q_raw, src=Q[kv_head*4:+4, q_start:+q_rows, :], slot=0, rows=4, row_elements=q_rows*128, src_offset=(kv_head*4*seq+q_start)*256, dst_offset=0, src_stride=seq*256, dst_stride=BR*256, completion="wait_dma")` | Q 的搬运；四个头平面，每平面 q_rows 行 |
| :257 → :44–54 | `prefetch_kv(...)`：`prefetch_next(block=0)`、`prefetch_next(block=1)` | 预提交 K、V（、mask）块 0、1 |
| :258 | `wait_dma(qt)` | 在预提交 K/V 之后才等 Q |
| :259–263 | `if q_rows==BR: work_run(prepare_q, workers, q_raw, q, BR, Q32) else: fill(q[:align_up(q_rows*4,32)], 0); work_run(prepare_q, ..., q_rows, Q32)` | 两个调用点；尾块先整体清零 q |
| :265–266 | `if seq > BC: fill(output[0, :align_up(q_rows*4,32), :], 0)` | PV 的初始 O 前缀 = 0 |
| :269–271 | `if q_rows<BR: for pslot in 2: fill(probabilities[pslot, :align_up(q_rows*4,32), :], 0)` | 填充行的概率清零 |
| :272–273 | `fill(maxima, -10000.0)`、`fill(sums, 0.0)` | 在线 softmax 状态初值 |
| :274 | `previous = 0` | O 乒乓的标量下标 |
| :275 | `qk_tickets = alloc_ticket_array(2, hmx)` | |
| :276 | `wait_dma(transfers.k[0])` | |
| :277–281 | `if q_start==0 or seq>BC: (seq>=BC ? work_run(prepare_k, ..., k_raw[0], k[0], BC, K32) : work_run(prepare_k, ..., min(BC,seq), K32))` | 准备 K 块 0；"只做一次"条件见下 |
| :282–286 | `qk_tickets[0] = hmx_submit(dst=scores[0], lhs=q, rhs=k[0], transpose_rhs=True, valid_m=rows, valid_n=min(BC,seq), valid_k=128, scale=qk_scale, slot=0, m_tiles, n_tiles, k_tiles=4, 步长…, completion="wait_hmx")` | QK(0) 提交 |

### block 循环体（:287–342）

| 序 | 行 | 调用 | 条件 | 实参要点 |
|---|---|---|---|---|
| 1 | :289 | `wait_dma(v[slot])` | | |
| 2 | :290–291 | `wait_dma(mask[slot])` | `H.present(mask)` | |
| 3 | :292–296 | `work_run(prepare_v, workers, v_raw[slot], v[slot], BC or kv_rows, V32)` | `q_start==0 or seq>BC`；两个调用点（`kv_rows==BC`） | |
| 4 | :297–305 | `pending_pv = hmx_submit(dst=output[1-previous], lhs=probabilities[1-slot], rhs=v[1-slot], prefix=(diagonal[1-slot], output[previous]), layout=O32, valid_m=rows, valid_n=128, valid_k=BC, slot=1-slot, …步长, completion="wait_hmx")` | `block>0` | 这是 PV(b-1)；`valid_k=BC`（非尾块） |
| 5 | :306–313 | `wait_dma(k[next_slot])`，`work_run(prepare_k, …, k_raw[next], k[next], BC or next_rows, K32)` | `block+1<nb`；两个调用点（`next_rows==BC`） | 准备 K 块 b+1 |
| 6 | :314–318 | `qk_tickets[next_slot] = hmx_submit(dst=scores[next_slot], lhs=q, rhs=k[next_slot], …)` | `block+1<nb` | QK(b+1) |
| 7 | :319 | `wait_hmx(qk_tickets[slot])` | | 等 QK(b) |
| 8 | :325–338 | `work_run(softmax_worker, workers, scores[slot], probabilities[slot], maxima, sums, diagonal[slot], optional_region(mask, mask[mask_slot[slot]]), scratch, rows_arg, kv_arg, BC)` | **四个调用点**：`q_rows==BR` × `kv_rows==BC`；rows_arg = BR*4 或 q_rows*4，kv_arg = BC 或 kv_rows | 写 probabilities、diagonal、maxima、sums |
| 9 | :339–341 | `if block>0: wait_hmx(pending_pv); previous = 1-previous` | | 等 PV(b-1)，翻转乒乓 |
| 10 | :342 → :57–95 | `prefetch_next(transfers, block+2, nb)` | 内部守卫 `block<limit` | 提交 K、V（、mask）块 b+2 到槽 b%2 |

`prefetch_next` 内部（:57–95）：`k[slot]`、`v[slot]` 的 dma_submit（:64–75，显式描述符：`src_offset=(head*seq+start)*256`，`dst_offset=slot*BC*256`，strides 256）；mask 部分（:76–95）：在 `mask_cache.source[0..3]` 里线性查找 `start`（:78–81），没找到则取 `cache.next % 4` 作槽、`cache.next += 1`，提交 `mask[q_start:+q_rows, start:+count]` 到 `mask[found, :q_rows, :count]`（:85–92），记 `cache.source[found] = start`；`transfers.mask[slot] = cache.ready[found]`、`transfers.mask_slot[slot] = found`。

### block 循环后的收尾（:343–378）

| 行 | 调用 | 说明 |
|---|---|---|
| :345–350 | `if seq<=BC: done = hmx_submit(dst=output[1-previous], lhs=probabilities[final_slot], rhs=v[final_slot], layout=O32, valid_k=final_rows, …)` 无 prefix | 只有一个 KV 块的情形，PV(0) 无前缀 |
| :351–359 | `else: done = hmx_submit(…, prefix=(diagonal[final_slot], output[previous]), …)` | PV(nb-1)（补提交）；`valid_k=final_rows` |
| :360–361 | `wait_hmx(done); previous = 1-previous` | |
| :362 → :98–105 | `build_inverse_diagonal(sums, inverse, rows)`：协调线程上的向量代码（`load_vector`、`inverse`、`scatter_diagonal`），非 work_run | 1/sums 构成对角块 |
| :363–369 | `done = hmx_submit(dst=output_row, prefix=(inverse, output[previous]), layout=O_ROW32, valid_k=0, k_tiles=0, …)` | **归一化**：k=0 的矩阵乘，O ← diag(1/l)·O，同时把 O32（列序）变成 O_ROW32（行序） |
| :370 | `wait_hmx(done)` | |
| :373–378 | `if q_rows==BR: work_run(store_output, workers, output_row[:BR*4,:], output[kv_head*4:+4, q_start:+BR, :], BR) else: …q_rows` | 两个调用点；直接写外部张量切片 |
| :379 | `H.drain()` | 全部循环之后 |

另：入口开头 :225–226 在协调线程算 `qk_scale`（FP32 乘 + 舍入到 f16 的标量）；:227–228 `fill(diagonal, 0)`、`fill(inverse, 0)` 整个 kernel 只做一次（填充行的对角块为零）。

## 异步配对与重叠

| 异步任务 | 提交 | 等待 | 重叠对象 |
|---|---|---|---|
| Q DMA | :251 | :258 | K/V 预提交（:257） |
| K[b] DMA | :64（预提交 b=0,1；循环里 b+2） | :276（b=0）、:309（b+1，在 prepare_k 之前） | |
| V[b] DMA | :70 | :289 | |
| mask[b] DMA | :86（经缓存） | :291 | |
| QK(0) | :282 | :319（b=0） | |
| QK(b+1) | :314 | :319（下一轮） | softmax(b)、prepare_v(b+1)… |
| PV(b-1) | :298 | :340 | softmax(b) |
| PV(最后) | :346/:352 | :360 | 无 |
| 归一化 | :363 | :370 | 无 |

- 三级错位：HMX 队列顺序为 `QK(0), QK(1), PV(0), QK(2), PV(1), QK(3), …, PV(nb-2), PV(nb-1)`（b=0 只提交 QK(1)；b≥1 提交 PV(b-1) 后提交 QK(b+1)；最后的 PV(nb-1) 在循环后补）。CPU 侧每个循环体：`prepare_v(b)` → 提交 PV(b-1) → `prepare_k(b+1)` → 提交 QK(b+1) → 等 QK(b) → `softmax(b)` → 等 PV(b-1) → 预取 b+2。
- 循环前预提交：Q、K/V/mask 块 0、1（:251, :257）；QK(0) 与 prepare_k(0)（:276–286）。
- 循环后补：PV 的最后一块（:345–359）、归一化、存储。
- 乒乓：`output[previous]`↔`output[1-previous]`，用标量 `previous` 在 :341、:361 翻转；`probabilities`、`scores`、`diagonal`、`k`、`v` 的槽位用 `block%2`。

## 携带状态

- `maxima`、`sums`（在线 softmax；softmax worker 读-改-写，:116, :168–169）；
- `output` 乒乓（PV 读上一轮 O 作 prefix，写另一槽）；
- `diagonal[slot]`（softmax(b) 写，PV(b) 读，:170, :299）；
- 标量：`previous`、`mask_cache`（`source[]`、`next`）；
- 跨 q_start 保留：`b.k[0]`、`b.v[0]`（当 `seq<=BC` 时，见下）；`diagonal`、`inverse` 零初值。

## 末尾不满的块

- Q 方向（q_rows<BR）：先清零 mask、q、probabilities 的填充行（:245–247, :262, :269–271）；`prepare_q`、`softmax`、`store_output` 各有满/尾调用点（:259–263, :325–338, :373–378）。
- KV 方向（kv_rows<BC）：`prepare_k`（:279–281, :310–313）、`prepare_v`（:293–296）、`softmax`（:327–338）有满/尾调用点；最后一块的 PV 单独补（`valid_k=final_rows`）；QK 的 `valid_n`=`next_rows`。
- softmax 有 2×2 = 4 个调用点（:325–338）。

## "只做一次"的条件

- `q_start == 0 or seq > BC`（:277, :292）：`seq<=BC` 时只有一个 KV 块，K/V 的准备结果留在 `k[0]`、`v[0]`，对同一 kv_head 的后续 q_start 复用，只在 q_start==0 做。`seq>BC` 时每个 q_start 都重新准备（块数 >1 时放不下）。注意：DMA 仍然每个 q_start 都发（:257 无条件），只是 prepare 被跳过。条件是"块数==1"，不是"块数<=槽数"（块数==2 时也可以留住，但手写没有）。
- `fill(diagonal, 0)`、`fill(inverse, 0)`（:227–228）：整个 kernel 一次。

## 作者手定参数

| 参数 | 值 | 行 |
|---|---|---|
| BR | 192 | :220 |
| BC | 320（须为 64 的倍数，设计 §6.2） | :220 |
| workers | 6 | :220 |
| 槽位 | 2（K、V、scores、probabilities、output、diagonal、k_raw、v_raw） | :13, 各 alloc |
| mask 缓存槽 | 4 | :242 |
| 预取距离 | 2（预提交块 0、1；循环里 b+2） | :52–53, :342 |
| QK 提前量 | 1（QK(b+1) 在 softmax(b) 之前） | :314 |
| PV 延后量 | 1（PV(b-1) 在 softmax(b) 期间） | :298 |
| dim / GQA / kv_heads | 128 / 4 / 8 | 多处 |
