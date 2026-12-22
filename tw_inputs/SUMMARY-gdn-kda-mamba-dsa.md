# TileWeave 输入草稿汇总：gdn_decode / gdn_prefill / kda_prefill / mamba2_prefill / dsa_indexer

日期 2026-12-08。每个 kernel 目录下有 `entry_summary.md`（手写入口结构）、`input.py`（W 语法串行输入草稿，`# NEED` 标缺口）、`gaps.md`（缺口与 §5.1 对照）。`input.py` 只做了 `ast.parse` 语法检查，没有被任何东西解析或执行。冻结目录（kda_prefill、mamba2_prefill、dsa_indexer）只用 cat/awk/Read 读过。

## 1. 入口行数对比
口径：非空、非纯注释行。手写 = 入口 `@H.prim_func` 函数；括号里是加上入口内联辅助（`prefetch`、`chunk_compute`，里面是 DMA/HMX 提交和等待）的数字。input.py = `# ENTRY-BEGIN..END` 之间（含 `@W.kernel`、`def` 行）。input.py 另有块声明（decorator + 签名，不含 worker 体）和缓冲表，不计入入口，但见下方"其它行"。

| kernel | 手写入口（prim_func）行号 | 手写入口行数 | input.py 入口行数 | input.py 全文件代码行（块声明+缓冲表+入口）| 备注 |
|---|---|---|---|---|---|
| gdn_decode | 60–69 | 9 | 5 | 20 | 单个向量块，无调度 |
| gdn_prefill | 320–382（另 245–317）| 63（含内联 133）| 29 | 74 | 其中约 10 行是 `# NEED` 才能写的语法 |
| kda_prefill | 457–583 | 122 | 21 | 58 | 手写含 7 处 `trace_*` 与 `phase_marks` 分支，约 30 行是调试 |
| mamba2_prefill | 264–349 | 83 | 18 | 52 | 手写含手工软件流水（lag、谓词、槽位）；输入里是普通嵌套循环，**依赖生成器重建流水（M12/M13，见 gaps）** |
| dsa_indexer | 168–191 | 24 | 10 | 39 | 入口本来就短；但协议（约 100 行）在两个 worker 里，输入把它交给生成器；`W.kernel(mode="stream")` 等是新语法 |

读数时的两点说明：
1. "input 入口行数"比手写小很多，**但前提是所有 `NEED` 都被实现**；今天的设计只覆盖其中一部分。
2. gdn_decode 的 5 行里 2 行是 `reserve_vtcm` 和装饰器，生成器没有可做的调度，对论文的"容易写"没有贡献。

## 2. 合并后的缺口清单（按出现的 kernel 数排序）
`GD`=gdn_decode、`GP`=gdn_prefill、`K`=kda_prefill、`M`=mamba2_prefill、`D`=dsa_indexer。类别：(a) 新语法元素、(b) 组合件、(c) 只能原样保留、(R) 调度规则/设计前提。

| # | 缺口 | kernel | 数 | 类 | §5.1 推手写顺序？ |
|---|---|---|---|---|---|
| 1 | **记录式 worker 的接口**：worker 通过 `b.字段[...]` 读写、共享一个 record；块实参常是"整张外部张量 + tile 起点"而非切片（`h0+tid` 在 worker 里算）。读写集合要靠声明（reads/writes/updates）或扫描 worker 体；设计 §2.4 假定"块拿到属于这一次调用的缓冲/切片" | GP, K, M, D | 4 | a | 不适用 |
| 2 | **钉死的块大小/无尾块/块大小=线程数**：chunk=64（算法常量）、head batch=workers、window、resident、group。设计 §2.3 说块大小由生成器定 | GP, K, M, D | 4 | a | 不适用；影响 §7 搜索空间 |
| 3 | **lane 维**：并行维是"驻留的 head"，`tid=head`，缓冲有 lane 维，HMX 按 lane 成批，尾批 lane 少。设计只有"线程数"自由参数 | GP, K, M | 3 | a | 不适用 |
| 4 | **状态**：`W.state` 从外部张量装入/写回、由块初始化、多缓冲（f32 状态 + f16 HMX tile）、块原地更新 | GP, K, M | 3 | a | 能（携带依赖，距离 1 或 nsub）|
| 5 | **HMX 成批规则**：`hmx_batch` 成员有两种合法分法（GP：同一乘积跨 lane；K/M：一个 lane 的多个乘积，head 优先），批内有依赖且不等待 | GP, K, M | 3 | a | **不能**：§5.1 没有"批"的概念；性能差异未知 |
| 6 | **只等最后一个 ticket（依赖 FIFO）**：几乎所有 `wait_*` 只等一批里最后一个。设计 §3.1 对 HMX 写了"按提交顺序排队"，DMA 没写；H 参考也没有。生成器能否同样做，**未知** | GP, K, M | 3 | R | 不适用；先确认语义 |
| 7 | **`W.matmul` 的参数面**：`mma_mode`、`rhs_tile_interpretation`、结果写入已有缓冲的**子区域**、操作数取子区域；`store="relu"`、`scales=`、`valid_m`（DSA，`hmx_product` 专有）；乘积→乘积链 | GP, K, D | 3 | a | 不适用 |
| 8 | **分区域写的依赖分析**：一个缓冲被向量块与 HMX 分区域写（KDA 的 `aqk_t`、`t_t`、GDN 的 `inv`）| GP, K | 2 | a | 能（§3.2 区域级，用 `tvm.arith`）|
| 9 | **物理布局构造器**：把 `physical_tile32(...)` 步长元组换成 `W.tile_layout(order, rows, cols)`。我对 GP 的 9 个、M 的 5 个布局逐个验算，公式一致（行优先：行步长=(C/32)·2048、列步长=2048、平面=(R/32)·行步长；列优先：行步长=2048、列步长=(R/32)·2048、平面=(C/32)·列步长；`inner_transpose` 另算）。**第 5.2 节"公式从现有 kernel 提取"的任务已有可用答案** | GP, K, M | 3 | a | 不适用 |
| 10 | **最后一轮标志** `c.last`：`has_next` 传给 phase6/phase_d；M 里是 `do_a/do_b` 谓词 | GP(未使用), K, M | 3 | a | 不适用 |
| 11 | **协调者语句**：`H.fill`、`H.copy`（同步拷贝）、`alloc_ddr` 原子单元、`hmx_scales`、`reserve_vtcm` | GD, M, D | 3 | a | 不适用 |
| 12 | **运行时线程数**：`workers: int` 运行时标量（K, M, D），产物对 1..6 通用；与生成器"选线程数"冲突；`M` 的 lag 选择依赖 `nsub=ceil(nb/workers)` | K, M, D | 3 | R | M 的 lag：能（若知道 workers≤6 上界）|
| 13 | 调试/剖面透传与隐式环境名：`profile_mark`（GP 入口无条件）、`trace_buffers`、worker 里直接用的 `phase_marks` | GP, K | 2 | a | 不适用；产物与手写必不同 |
| 14 | **worker 内 DMA 的边界**：KDA、MB 的装入/写出在 worker 里，生成器看不见；MB 还把 x 的 DMA 前移到 phase_b 之前（`job_pipe`）| K, M | 2 | c | **不能** |
| 15 | worker 内 scratch 在**不同块之间复用**（K 的 `f32a/f32b`，M 的 `s32`）| K, M | 2 | a/R | 存储规划需要别名分析，否则 VTCM 超用 |
| 16 | **等待位置与手写不同**：GP 的 `wait_hmx(kk)`、`wait_hmx(qk)`、`wait_hmx(inv10)`、输出 `wait_dma(out)`；M 的 "先等 H(i-1) 再提交 H(i)" | GP, M | 2 | R | **不能逐字推出**（语义等价）|
| 17 | `W.store`：协调者发出的异步写出块（DMA out）| GP | 1 | a | 不能（等待位置）|
| 18 | fetch 扩展：多 DMA 共用一个 ticket、列切片搬进更宽的缓冲（行距固定）、per-lane 取模下标 | GP | 1 | a | 能（预取距离、槽位）|
| 19 | **两层分块 + 窗口级块上提**（循环拆分，批处理 `window` 个 chunk 的准备）| M | 1 | a | **不能** |
| 20 | **跨两层循环的流水（展平）+ 谓词化前导/收尾 + 融合 `work_run`（`job_pipe`）**| M | 1 | a/b/c | 展平后能；融合不能 |
| 21 | **尾批变体**（`phase_a_load + phase_a_split`，用空闲线程并行块内子任务）| K | 1 | b | 不能 |
| 22 | **流式模式**（`hmx_run`）：矩阵线程 worker + 向量领取循环 + 计数单元 + 环 + 取消协议；`store="relu"` 迫使整个入口走这条路 | D | 1 | a/b | **不能**；需新规则"信用流控"（见 dsa gaps）|
| 23 | 动态领取（`fetch_add`/`cas`）与"下游优先"策略 | D | 1 | a/R | 不能 |
| 24 | 持久零初始化缓冲（`wring` 行 1..31 恒为 0）| D | 1 | a | 区域分析可得 |
| 25 | 线程数上限 `parallel=`（head 数）| GD | 1 | a | — |
| 26 | 编译期变体开关（`prefetch_enabled`、`cpu_output`）| GP | 1 | a | — |

**未知项**（没有猜）：
- DMA 是否按提交序完成、可只等最后一个（#6）。
- MB 的 `phase_b` 里 `dma_submit(y…)` 没有任何等待（237 行）：下一次覆写 `y32` 前由谁保证读完、`work_run` 返回是否排空 worker 的 DMA 队列（参考只写"worker 里 `H.drain` 只排空该 worker 自己的 DMA 队列"）。
- GDN prefill 的 `wait_hmx(inv10)`、`wait_hmx(delta)` 在 HMX→HMX 读后写时是否必需。
- `dsa_indexer` 的 `mask` 数据类型（f32 还是 f16）；GDN 的 `lower`、`rows`、KDA 的 `devs` 缓冲是否死缓冲。
- `W128` 等布局对 `slot_plane_stride` 的"逻辑形状"以什么为准：我按被标的缓冲的末两维计，6 个例子验算无矛盾。

**调度规则 §5.1 总判断**：
- 能直接推出手写顺序：KDA 的"提交即等"链；MB 的 `lag=2`/3 槽位/B 先于 A（前提 M12）；GDN prefill 的块先后与预取距离 1、2 槽。
- 不能或不确定：HMX 成批、各 `wait_*` 的具体位置（GP, M）、DSA（没有 ticket）、窗口上提、尾批变体、worker 内 DMA 前移。
- 所以第一级（C 逐字节相同）对这五个 kernel 都不现实；第二级（逐位输出相同）可行的前提是 §3 里 worker 体不变，而 MB、DSA 的 worker 体里混着调度，需要拆。

## 3. 我认为设计里最需要改的三点

1. **把"lane 维"和"钉死的块大小"写进输入语言和调度模型**（缺口 #2、#3、#5、#10，4 个 kernel 中 3 个直接受影响）。今天设计的并行模型是"全体 worker 一起做一个块，线程数是自由参数"；GDN prefill、KDA、Mamba2 的真实并行维是"驻留的 head 批"：块大小 = 线程数 = HMX 批成员数，尾批 lane 数更少，缓冲有 lane 维，物理布局的 `slot_plane_stride` 实际是 lane 平面。需要：`W.tiles(size=W.WORKERS, lanes=True)`、`W.lane`、`W.lane_buf`、`exact=True`、`c.last`，以及在 §5 里加一条"HMX 成批"规则（或让作者显式写 `W.group`）。同时 §7 的搜索空间要承认这些"钉死项"。
2. **块接口放宽，并明确队列语义**（缺口 #1、#6、#7、#8、#9）。五个 kernel 里四个的 worker 是记录式（`b.field`）、读写整张外部张量；`W.matmul` 要有子区域目标和 `mma_mode`/`rhs_tile_interpretation`（DSA 还要 `store="relu"`/`scales`）；依赖分析必须到区域级。并且设计 §3.1/§4.1 要明确"DMA、HMX 各自按提交序完成，等待可只等最后一个"是不是 H 的保证——如果是，写进去并让生成器利用；如果不是，则手写 kernel 里 11 处只等最后一个的写法都是未证明的。同时把 `W.tile_layout` 写进语法（§5.2 的公式已能从现有 kernel 提出，见缺口 #9）。
3. **状态与循环层次**（缺口 #4、#19、#20、#12）。`W.state` 要支持"从外部张量装入/写回/由块初始化/多缓冲"；Mamba2 说明 §5.1 的"对最内层循环做重叠"不够：要能在两层分块（窗口 × chunk × 子批）展平后的轴上做流水，且携带依赖距离（`nsub`）与运行时线程数有关。DSA 的流式模式（#22）我建议**第一版继续不做**：它 85% 是协议代码，输入里只能拆出约 12 行计算，且 `store="relu"` 的乘积只能走 `hmx_run`；若要覆盖，应作为"信用流控"新规则族单独设计，或作为一个单用组合件（计入行数，设计 §1.3 的第三档）。

补充：设计 §1.3 要求记录"单用组合件/原样片段"。按本次草稿，五个 kernel 里**单用**的有：KDA 尾批变体、MB 的 `job_pipe` 和窗口上提、DSA 的流式模式、GP 的 `W.store`/fetch 扩展——都应计入各自的"容易写"行数。
