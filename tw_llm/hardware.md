# 硬件说明（Hexagon v81，单个计算核）

## 执行部件

| engine | 能做什么 | 特点 |
|---|---|---|
| `main` | 主线程：控制、提交任务、等待，也能顺手做少量逐行计算 | 串行，只有 1 个 |
| `vector` | 逐元素计算、数据重排、类型转换 | 6 个线程。一个块分成若干份互不相关的工作，最慢的线程决定耗时；执行期间主线程也在等它 |
| `matrix` | tile 乘法，只认 tile 格式的 float16 | 1 个，任务排队，异步 |
| `transfer` | DDR 与片上内存之间的二维拷贝，不改变数据格式 | 1 个，任务排队，异步 |

## 内存和格式

- 片上内存共 8 MiB（8388608 字节），所有缓冲都从这里分。三种引擎都只在片上内存里工作；例外：向量线程可以直接写 DDR，但慢；也可以自己发起小块搬运，把 DDR 的数据取到自己的片上缓冲。
- 向量宽度 128 字节：64 个 float16，或 32 个 float32。
- tile 是 32×32 个 float16，2048 字节。矩阵引擎读写的缓冲必须由完整的 tile 组成：行数、列数都补齐到 32 的倍数。
- 对角阵只存对角线上的 tile：每 32 行 1 个 tile。
- 逐行的状态数组由向量引擎按 64 行一组整组读写，长度要补齐到 64 的倍数。
- 片上缓冲按 128 字节对齐，分配器自己处理，公式里不用算。
- 向 DDR 写时，一行不足 512 字节也按 512 字节计时。

## 基本操作

每个操作有一个测好的“每单位耗时”，这里只列单位。工作量 = 用了多少个单位。任务的提交、等待、线程启动、争用由求解器另算，不要写进工作量。

| op | engine | 1 个单位是 |
|---|---|---|
| `dma_kib` | transfer | 搬 1 KiB（1024 字节） |
| `tile_mul` | matrix | 一个左 tile 乘一个右 tile，加到累加器 |
| `tile_out` | matrix | 把累加好的一个结果 tile 写出。用了 `tile_mul` 的任务要另计 |
| `diag_tile` | matrix | 在同一任务的 `tile_mul` 之前，先把“对角 tile × 矩阵 tile”加到累加器；每个结果 tile 一次 |
| `diag_tile_only` | matrix | 任务里只有“对角 tile × 矩阵 tile”，没有 `tile_mul`；每个结果 tile 一次，已含写出 |
| `pack_pair_rowmajor` | vector | 把 2 行（每行 128 个 float16）重排成 tile，tile 按行优先排列 |
| `pack_pair_colmajor` | vector | 同上，tile 按列优先排列 |
| `pack_tile_transposed` | vector | 转置并重排出 1 个 tile，行数不满也能用 |
| `pack_strip_transposed` | vector | 把 32 行 × 128 列一次转置重排成 4 个 tile。比逐 tile 快得多，能用就用；但要求这个循环里每一块的实际行数都是 32 的倍数：总长能被块大小整除时成立；骨架里写了 `grid=` 的循环，起点和长度都是 grid 的倍数，只有碰到总长的最后一块例外。全程只能选一种，条件只能用尺寸写 |
| `softmax_group` | vector | 在线 softmax 中，64 行一组的固定开销。一组不能再拆给两个线程 |
| `softmax_cell` | vector | 在线 softmax 中，64 行 × 64 列的主体计算；列数不满 64 按 64 算。块大小在列方向必须是 64 的倍数 |
| `fetch_pack_kib` | vector | 线程自己从 DDR 取普通行格式的 float16 并重排成 tile（按行优先，2 行一组），每个线程两份缓冲交替，取和重排重叠。按取的数据量算，1 KiB |
| `fetch_pack_kib_1buf` | vector | 同上，但每个线程只有一份缓冲，取完再重排。1 KiB |
| `unpack_row` | vector | 把 tile 格式的 1 行（128 个 float16）转成 float32，写到片上 |
| `unpack_row_ddr` | vector | 同上，直接写到 DDR |
| `unpack_kib` | vector | 行宽不是 128 时用：把 tile 格式的 float16 转成 float32，写到片上。按写出的数据量算，1 KiB |
| `unpack_kib_ddr` | vector | 同上，直接写到 DDR |
| `invert_row` | main | 读 1 个 float32，取倒数，写到对角 tile 上 |
