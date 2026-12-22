# kda_prefill 的缺口

行号指 `tilelang/examples/hexagon/kda_prefill/kernel.py`（冻结，只读）。

## 总体判断
KDA 入口是"无重叠的串行链"：A → HMX1 → B → HMX2 → C → HMX3 → D，每个 HMX 组提交后立刻等。§5.1 对这种情形给出的就是手写顺序：异步块（HMX）依赖紧前的同步块，提交即在其后；紧跟的向量块读它的输出，所以等待紧随其后；空当里没有可重叠的同步块（唯一的向量单元要么在忙要么依赖 HMX）。**调度规则能推出手写顺序：能。**
难点全在"表达"：lane 维、分批策略、分区域写、状态由块初始化、尾批变体。

## (a) 新的语法元素（与算子无关）
| # | 内容 | 手写行 | §5.1 能否推出 |
|---|---|---|---|
| a1 | lane 维（同 gdn_prefill a1）：`W.tiles(heads, size=W.WORKERS, lanes=True)`；`tid`=head；每 lane 一份缓冲；`work_run` 线程数 = 当批 lane 数 `nb` | 498, 503, 所有 `work_run(…, nb, …)` | 与调度无关 |
| a2 | 钉死块大小且无尾块：`W.tiles(tokens, size=64, exact=True)` | 511 | 不适用 |
| a3 | 状态由块初始化，且是**两个缓冲**（`s` f32、`scol` f16 tile）；`phase_d` 原地更新其中两个；`phase_final` 在循环后消耗。需要 `W.state(init=<block call>)` 与多结果 | 74–78, 374–378, 81–85 | 能：携带依赖距离 1，块顺序严格 |
| a4 | `c.has_next`（"本轮不是最后一轮"）作为块实参 | 574, 377 | 不适用；更好的做法是让块看见 `c.last`，由生成器传布尔 |
| a5 | **HMX 成批规则**：`hmx_batch` 的成员 = "一个 lane 的所有乘积，按任务顺序"（head 优先），而不是"所有 lane 的同一个乘积"（gdn_prefill 的做法）。批内乘积有依赖（akk10→X→T10，530–533）且**批内不加等待**。需要 `with W.group(per_lane=True)` 之类的显式分批，或规则 | 523–533, 546–549, 562–566 | **不能**：§5.1 没有"分批"概念；两种分批都合法，性能与数值顺序的关系见 c1。必须作者声明 |
| a6 | `W.matmul` 结果写入已有缓冲的子区域，操作数取子区域，`rhs_tile_interpretation`、`mma_mode`（同 gdn_prefill a6）| 530, 532, 533 | 不适用 |
| a7 | 缓冲被**向量块和矩阵块分区域写**：`aqk_t` 的对角块由向量写（262）、`[32:64,0:32]` 由 HMX 写（530）、右上角由向量清零（161）；`t_t` 同。依赖分析必须到区域级，否则会把 HMX 写和向量写判成冲突 | 161–162, 262, 282, 530, 533 | 区域级分析（§3.2）已承诺；用 `tvm.arith` 即可。能 |
| a8 | 隐式环境名转发：worker 里直接用 `phase_marks == 2`（101, 109, …），不是形参（`H` 的作用域规则）。生成器要保证这个名字在入口环境里存在，或把它当编译期常量 | 460, worker 内多处 | 不适用 |
| a9 | 调试/剖面开关透传（`phase_marks`、`trace_buffers`、7 个 `trace_*` worker）| 500–578 | 不适用；输入里略去，二进制不同 |

## (b) 组合件
| # | 内容 | 手写行 | 备注 |
|---|---|---|---|
| b1 | **尾批拆分**（"tail split"）：`nb<n_batch and 2*nb<=workers` 时把 A 拆成 `phase_a_load`（nb 线程）+ `phase_a_split`（`2nb+n_split` 线程，用空闲槽的 scratch 并行对角块）。需要：一个 block 的**备选实现**（谓词 + worker + 线程数公式），以及空闲 lane 的 scratch 可借用 | 504–507, 513–517, 302–318 | 调度**不能**推出（它是"用空闲线程并行 block 内部的子任务"，超出 §5.1）；放进"变体"组合件：`W.block(variants=[(pred, worker, njobs)])`。仅被 KDA 使用 → 计入 KDA 的"单用组合件"行数。数值不变，只影响性能（尾批 2 个 head）|
| b2 | "分相链"（HMX 组→等→向量相）重复 3 次 | 523–574 | 不是组合件，规则直接推出 |

## (c) 只能原样保留的 H 片段
| # | 内容 | 手写行 |
|---|---|---|
| c1 | 各 `hmx_batch` 的**成员和提交顺序**：注释说与 self/ref 的 FIFO 顺序一致（"head-major, then task order"）。顺序对数值**不影响**（乘积互相独立，除批内依赖），**是否影响性能未知**；但为了与冻结 self 对照，保留 | 523–566 |
| c2 | 全部 worker（73–380）。包括 worker 内的 DMA（装入/写出）与 `wait_dma`，不暴露给生成器 | 73–380 |
| c3 | `H.stack_budget(STACK)`、`H.alloc_scalar_array`、`H.scalar("int32")` 等 worker 内语句，随 worker 原样 | 各处 |

## 与设计其它部分的冲突点
1. **设计 §3.1 "worker 内部 DMA 对 TileWeave 不可见"**：KDA 的 q/k/v/g/beta 是 worker 在 `a_load` 里自己 DMA 的，所以生成器看不到这些 DMA，也就不能把它们前移到上一块的 HMX 期间（手写也没有做）。若想得到重叠，要把装入改成 `W.fetch`（改 worker 体，违反"不改 worker 体"，或写新版本 worker）。**KDA 冻结，所以不做**。
2. 块实参：phase_a/phase_d 接收**整个外部张量 + tile 起点**（`q, hb.start, c.start`），不是切片，因为每个 lane 在 worker 里用 `h0+tid` 取自己的 head。设计 §2.4 的"块拿到的就是属于这一次调用的切片"不适用；需要"块接收整张量 + tile 标量"的写法（语法上只是普通实参，但读写集合分析要把整张量当作读/写，导致依赖分析保守——无害，因为外部张量只读或只写且互不重叠）。
3. 同一 `wait_hmx(last)`：只等最后一个 ticket，依赖队列有序（同 gdn_prefill S7，**未知**）。

## 入口行数
见 SUMMARY。
