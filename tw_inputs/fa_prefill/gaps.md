# fa_prefill 的缺口

编号 G* 在 SUMMARY-gemm-fa.md 里统一。

## (a) 新语法元素

| 编号 | 缺口 | 手写行号 | 建议 |
|---|---|---|---|
| G1 | worker 私有缓冲（softmax 的 scratch） | :29, :328 | `scratch=W.per_worker(...)` |
| G2 | worker 形参绑定（有效行数、布局、槽位） | :184, :192, :202, :260–263, :279–281 | `bind=` + `W.valid/W.slot/W.layout` |
| G6 | 可选张量 mask：搬运、等待、读取、`optional_region` 全部随之去留 | :76, :128, :290, :328 | `W.optional(mask)`；`W.fetch(mask[...])` 对可选张量返回可选缓冲 |
| G7 | 满/尾拆调用点：q 方向和 kv 方向各一维，softmax 有 2×2=4 个；prepare_q/prepare_k/prepare_v/store_output/最后 PV 各 2 个 | :259–263, :279–281, :293–296, :310–313, :325–338, :345–359, :373–378 | 生成规则：对 block 实参里出现的每个 tile 变量，满/尾各一支，笛卡尔积；这是 §5.3 已有的规则，但要说明"尾块多支只对写了 `tail="split"` 的 block 生成"，且调用点参数（BR*4 常量 vs q_rows*4）由 `t.size` / `t.valid` 代入 |
| G8 | **物理布局与矩阵乘步长公式**：6 个 physical_tile32 的步长是 (BC, padded_rows, dim) 的函数；hmx_submit 的 `m/n/k_tiles`、`lhs_row_stride`、`rhs_col_stride`、`dst_row/col_stride`、`prefix_*_stride` 是这些布局步长的复用 | :230–237, :282–286, :298–305, :314–318, :346–369 | 存储规划产出布局；`W.matmul` 的发射从操作数布局读步长；公式见 entry_summary 的表（待验证是否与算子无关） |
| G9 | `W.tiles` 的约束：BC 必须是 64 的倍数；tile 与 worker 内部 64 行分组耦合 | :122, :150；§6.2 | `W.tiles(seq, multiple_of=64)`；或 block 声明 `tile_multiple_of` |
| G9c | 携带状态 O 的**乒乓**：PV 的输出不能与前缀重叠，所以 O 必须 2 槽并逐轮翻转；标量 `previous` | :297–299, :341, :360–361 | `W.state_tiles(rotate=2)`；生成器管理 `previous` |
| G10 | 单块特例：只有一个 KV 块（`seq<=BC`）时，PV 无 prefix，且 O 不需要初始清零 | :265–266, :345–359 | `W.tiles` 的"仅一轮"特化：携带状态的初值是恒等元时，首轮省略 prefix；若总轮数静态可判为 1，整个携带路径删除 |
| G12 | **循环不变块的"只做一次"**：`prepare_k/prepare_v` 的输入不随 qb 变化；仅当 KV 只有 1 块时结果能保留 | :277, :292 | 自动：K、V 的 fetch 和 prepare 的迭代域不含 qb → 可以提升到 qb 之外；是否提升由容量条件决定（保留所需槽数 = kb 的块数）；条件 `seq>BC` 是用块数 ==1 判断，规则要写成"块数 ≤ 槽位数 且存放得下" 还是 "==1" 需要作者给 |
| G19 | 协调线程上的标量计算 | :225–226 | `W.scalar(...)`（或允许普通 Python 表达式作为协调块） |
| G20 | 入口一次性初始化（常量缓冲清零）与每个 qb 的初始化区分 | :227–228, :245–247, :262, :269–271 | 缓冲声明 `init=0`，并区分 "kernel 一次" 与 "每个 tile 一次"；尾块的填充行清零由"valid < size 时清零"规则统一生成 |
| G5 | 填充行清零（q、mask、probabilities）：尾块的 `q_rows*4` 不满 BR*4 时，填充行必须是 0 | :245–247, :262, :269–271 | 并入 G20 的"尾块填充规则"：缓冲声明 `pad=0` |
| G3 | fetch 描述符：`src_offset`、`dst_offset`、`row_elements`、`rows`、`src_stride`、`dst_stride`（含 `*256` 之类的字节数）由切片推出；Q 的 4 头平面切片是一个多平面描述符 | :64–75, :86–92, :251–256 | 同 packed 的 G3 |

## (b) 组合件

| 编号 | 缺口 | 手写行号 | 建议 |
|---|---|---|---|
| G13 | **三级流水**（QK 提前 1 轮、PV 延后 1 轮、softmax 居中）。设计 §5.1 的规则推不出（见下） | :276–286, :297–318, :339–341, :345–359 | 若规则补不全：做成组合件 `W.pipeline3(qk, softmax, pv)`，作用在 "matmul → 同步块 → 携带前缀的 matmul" 三元结构上；同时服务 fa_prefill 与未来 GDN 的 prefill |
| G11 | **在线 softmax 收尾**：1/l 对角块（协调线程向量代码）+ k=0 归一化矩阵乘 + O32→O_ROW32 | :98–105, :362–370 | `W.normalize(O, l, out_layout=...)` 组合件；fa_decode 的末尾 `O/l` 同构（:124–127） |
| G14 | **mask 块缓存**：`mask_cache` 4 槽 + 线性查找 + `cache.next` | :34–40, :76–95, :242 | 观察：`mask_cache` 在每个 q_start 新建（:242），每个 q_start 里 start 值不重复，所以命中路径看起来不可达，缓存实际是 4 槽轮转环（未验证）。若成立，用普通 `W.fetch(mask[qb, kb])`（2 槽）替代；但 mask 槽数 4 与手写不同，结果不再逐字节一致，需要作者确认 4 槽是否有意 |

## (c) 只能原样保留的 H 片段

| 编号 | 片段 | 行号 | 原因 |
|---|---|---|---|
| G15 | `build_inverse_diagonal`（协调线程上的 HVX 向量代码，不是 work_run） | :98–105, :362 | W 里的"协调块"只有标量/fill；这里是向量代码跑在主线程，种类不在 §3.1 的五种里。建议：增加"协调向量块"，或并入 G11 组合件，在组合件内部原样保留 |
| — | 4 个 worker 的体（prepare_q/k/v、softmax_body、store_output） | :108–216 | 是 block 体，本来就原样 |

## 调度规则 §5.1 能否推出手写版顺序

手写版循环体顺序（b = block）：`wait v(b)` → `prepare_v(b)` → 提交 `PV(b-1)` → `wait k(b+1)`、`prepare_k(b+1)` → 提交 `QK(b+1)` → `wait QK(b)` → `softmax(b)` → `wait PV(b-1)` → 预取 b+2。

| 手写行为 | 规则能否推出 |
|---|---|
| QK(b+1) 在 softmax(b) 之前提交（QK 提前 1 轮） | **不能**。§5.1 的规则 2："依赖的异步块在其依赖的最后一个同步块之后立刻提交"。按串行输入的顺序（prepare_k(b) → QK(b) → softmax(b)），QK(b) 在本轮 softmax(b) 之前，但依赖 prepare_k(b)，规则会得到：同一轮内 prepare_k(b)、提交 QK(b)、等 QK(b)、softmax(b)，HMX 与 softmax 没有重叠（等待立刻就要）。要让 QK(b+1) 在 softmax(b) 期间跑，需要把 prepare_k 和 QK 整体**跨迭代移位**。规则 4 说"空当里放下一轮或上一轮的同步块"，但没给出什么时候移、移几轮——这是软件流水里的 **modulo scheduling**（给每个节点一个阶段号），目标是让 HMX 在 softmax 期间不闲。§5.1 没有这个目标函数 |
| PV(b-1) 在 softmax(b) 期间跑（PV 延后 1 轮） | **不确定**。串行顺序里 PV(b) 在 softmax(b) 之后；§5.1 规则 2 给出"softmax(b) 完成后立刻提交 PV(b)"，即**本轮末尾**提交、下一轮才等。手写把它延后到下一轮 `prepare_v(b+1)` 之后才提交（:297–305）。差异是 prepare_v 夹在 softmax 与 PV 提交之间。两者合法，规则的版本提交更早；性能孰优未知（HMX 队列顺序相同：QK(b+1) 已在队列里时 PV 排在它后面，两种写法的队列顺序一致，我没找到手写版推迟的必然理由，未知） |
| prepare_v 在 prepare_k(b+1) 之前 | **不能**直接推出：规则只规定"同步块按书写顺序"，书写顺序是 prepare_k、prepare_v；手写是 prepare_v(b)、prepare_k(b+1)（k 被移位 1 轮、v 没有）。同样要靠 modulo scheduling 的阶段号（k 的消费者 QK 阶段比 v 的消费者 PV 早） |
| 等待 PV(b-1) 在 softmax(b) 之后、预取之前 | 能：等待放在第一个读者（O 的下一次读写者：PV(b)、乒乓翻转）之前 |
| K/V 预取距离 2，预取 b+2 放在循环尾（:342） | **不确定**：规则会在槽位释放时立刻提交。v_raw[b%2] 在 prepare_v(b) 后即释放，规则会在本轮早些提交；k_raw[b%2] 在 prepare_k(b)（上一轮）后释放，规则会更早提交。手写统一放在循环尾；字节不同，性能未知（DMA 提前可能与 prepare 抢带宽，未知） |
| O 乒乓 + `previous` 翻转时机 | 能（G9c：存储规划给 O 两个槽；翻转时机由等待 PV 决定） |
| 末尾补的 PV(nb-1)（`valid_k=final_rows`）、归一化、存储 | 能（收尾展开）；但归一化本身需 G11 |
| 循环前：prepare_k(0)、QK(0)、K/V 预取 | 能（依赖 modulo 阶段后得出的"序幕"） |
| 一次性：`q_start==0 or seq>BC` | 不能（G12，规则 §5.3 说"条件涉及容量，规则待定"） |

结论：**§5.1 现有的一条总原则不足以推出手写顺序；要补"跨迭代阶段分配"（modulo scheduling）一条，否则只能走 G13 组合件。** 这是我认为设计里最需要改的一点。
