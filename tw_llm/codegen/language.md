# HexTile 块体写法

块体是 Python 语法的函数，由编译器翻成 C，不会作为 Python 执行。可用的名字只有 `H`（语言）、参数、局部变量和自己写的辅助函数。不能 import，不能用列表、字典、推导式、`range`、`print`。

## 1. 函数和线程

- `@H.worker`：同一份代码由 `nworkers` 个线程并行执行，`tid` 是 0 到 nworkers-1。每个线程自己算出负责哪几份。两个线程不能写同一段内存，线程私有的缓冲用 `tid` 作第一维。
- `@H.inline`：在调用处展开。给 worker 写辅助函数也用它；参数可以是缓冲、数字、布局和向量值，可以 return。
- 常用分法有两种：轮流 `H.serial(tid, n, nworkers)`；连续段，每人 `H.ceildiv(n, nworkers)` 份，起止都用 `H.min(..., n)` 截住。
- 整数可以用 `+ - * // %`、比较、`if`。`H.min`、`H.max`、`H.ceildiv(a, b)`、`H.align_up(a, m)`。标量转类型：`H.scalar_cast(x, "int32")`。
- 循环只用 `for i in H.serial(n)`、`H.serial(lo, hi)`、`H.serial(lo, hi, step)`。`H.unroll(...)` 写法相同，请求展开，次数须是编译期常量且不超过 32。
- `H.present(x)`：可选参数是否传入，编译期决定。
- 循环和 `if` 里可以给外面的向量变量重新赋值（例如累加）。

## 2. 缓冲和向量

- 缓冲按逻辑下标访问：`buf[i, j]`、`buf[r0:r1, c:c + 64]`，下标不随内存布局改变。`buf[...].transpose(1, 0)` 是转置视图，不搬数据。
- 一个向量寄存器 128 字节：64 个 float16，或 32 个 float32。`shape=(64,)` 的 float32 向量占两个寄存器，用法相同。

| 写法 | 含义 |
|---|---|
| `H.load_vector(buf[r, c:c + 64])` | 从普通行格式读一行里的 64 个元素。也可以读一维缓冲 `buf[a:a + 64]` |
| `H.load_vector(buf[a:a + n], shape=(64,), fill=0)` | 只读 n 个（n 可以是运行时的值，1 到 64），其余填 fill |
| `H.store_vector(buf[r, c:c + 64], v)` | 写 64 个元素 |
| `H.vector(shape=(64,), dtype="float32", init=0)` | 常量初值的向量 |
| `H.broadcast(x, "float16", shape=(64,))` | 把标量或向量的一个元素 `v[i]` 复制到所有位置 |
| `H.broadcast_bits(0x3C00, "float16", shape=(64,))` | 按位模式给 float16 常量 |
| `+ - *`、`H.max(a, b)` | 逐元素，两边类型相同；向量和标量常量不要直接混算，先 broadcast |
| `H.select(a > b, x, y)` | 逐元素选择，条件只能用 `>` 或 `<` |
| `H.keep(v, n, fill=f)` | 保留前 n 个元素（1 到 64），其余换成 f；f 是 0 或同类型向量 |
| `H.cast(v, "float32")` | float16 转 float32，精确 |
| `H.cast(v, "float16", numeric="qf32_convert")` | float32 转 float16，舍入一次。`numeric` 要写 |
| `H.exp2(v, numeric="hvx_f16_neg_fixed")` | 只有 float16。算 2^(-\|v\|)，所以只能用于 v <= 0；NaN 和 Inf 得到 0 |
| `H.exp2(v, numeric="hvx_f16")` | 只有 float16。任意符号，较慢，结果与上一种不逐位相同 |
| `H.inverse(v, numeric="hvx_f32")` | 只有 float32，返回倒数的近似值。做除法时写成 `被除数 * H.inverse(...)` |

编译器不改变运算顺序，也不合并乘加：写成什么样就按什么样舍入。

## 3. tile 布局

tile 是 32×32 个 float16，2048 字节，即 16 个寄存器。zip=2 表示 tile 内两行交错：第 2i、2i+1 行在这个 tile 里的 64 个元素放在同一个寄存器，偶数位是第 2i 行，奇数位是第 2i+1 行。所以 tile 格式的数据总是两行一起处理最快。`inner_transpose=True` 表示每个 tile 内部行列互换。tile 之间按行优先或列优先排，只影响物理地址，不影响逻辑下标。

**整块重排**：`H.convert_layout(源区域, 目标区域, ...)`，含义是“目标[x, y] = 源[x, y]”，两边逻辑形状相同，类型都是 float16，区域是二维的（其余维给定一个下标）。源和目标可以一边是普通行格式、一边是 tile 格式。

| 参数 | 含义和条件 |
|---|---|
| `layout=L` | 目标的布局对象。参数里给了布局对象时必须写；目标的布局已由外层标注时不写 |
| `valid_rows=n, fill=0` | 源区域里第 n 行起（从区域起点数）视为 0。n 可以小于等于 0，也可以大于区域行数。fill 只能是 0 |
| `packing="scatter_f16_tiles", tiles=H.region(first, count)` | 只用于“普通行格式 → inner_transpose=True、按行优先的 tile”。两边必须写整个缓冲（不能切片）；只处理编号 first 起的 count 个 tile，tile 按行优先编号，count 要大于 0。可以和 valid_rows、fill、layout 一起用。这种目标布局用它最快 |
| `network="word_shuffle"` | 用寄存器洗牌做转置，逐位结果不变。只用于“普通行格式的转置视图 → 没有 tile 内转置的 tile”。区域的逻辑形状 (X, Y) 是编译期常量，X 是 64 的倍数，Y 是 32 的倍数，起点在 tile 角上。不满足时不报错，退回慢的写法 |

不带 packing 和 network 时，区域取“2 行 × 整行宽度”、从偶数行开始最快。

**寄存器级读写**：一个寄存器宽的 tile 数据叫 tile 向量。先声明局部数组 `z = H.local_vector_array(shape=(2, 64), dtype="float16")`（每行一个寄存器，声明在用它的循环体里），再用：

| 写法 | 含义 |
|---|---|
| `H.tile_load(z[0:2, :], t[r:r + 2, c:c + 64])` | 读 tile 缓冲的 2 行 × 64 列，得到两个 tile 向量。r 是偶数，c 是 32 的倍数 |
| `H.tile_store(t[r:r + 2, c:c + 64], z[0:2, :])` | 反过来写回 |
| `H.unzip_rows(a[0, :], a[1, :], z[0:2, :])` | 两个 tile 向量 → 两行，列按自然顺序。a 也是局部数组 |
| `H.zip_rows(z[0:2, :], a[0, :], a[1, :])` | 反过来 |

局部数组和向量变量之间用 `H.load_vector(a[0, :64])`、`H.store_vector(a[0, :64], v)`。只对 tile 做逐元素运算时不需要 unzip。

**tile → float32 行**：`H.copy(dst=f32区域, src=tile区域, cast="float32", numeric="unpack_pair_f16_f32")`。两边逻辑形状相同；行数是偶数，从偶数行开始，列从 tile 边界开始，宽度是 32 的倍数。dst 的一行要连续，行与行之间可以隔开。不满足时退回慢的写法。

**对角 tile**：`H.scatter_diagonal(dst, first_row=r, values=v, valid_rows=n)`。dst 是 [tile 数, 32, 32] 的 float16 缓冲，v 是 64 个 float16；把 v[i] 写到第 r+i 行的对角元素，非对角元素不动。r 是 64 的倍数。n 是有效行数，n <= 32 时只写前一个 tile，否则写两个 tile。

## 4. 四行一组的归约

| 写法 | 含义 |
|---|---|
| `H.lane_max_x4(a0, a1, a2, a3)` | 输入 4 个 float16 向量，结果的第 l 个元素是 a_(l % 4) 全部 64 个元素的最大值 |
| `s = H.lane_sum_add(s, v, accumulate_dtype="float32")` | 把 float16 向量 v 的 64 个元素加进状态 s。s 的初值是 `H.vector(shape=(64,), dtype="float32", init=0)`，中间值不能当数用 |
| `H.lane_sum_x4(s0, s1, s2, s3)` | 输出 64 个 float32，第 l 个元素是状态 s_(l % 4) 的总和 |
| `H.insert_lanes(dst, src, k, 4)` | 第 k 到 k+3 个元素取 src 的同位置元素，其余取 dst。k 是 4 的倍数时，正好放进上面两种结果 |

**求和状态只能留在寄存器里**：`lane_sum_add` 的状态 s 用一种特殊格式保存，被写到内存再读回时，值为 0 的状态会变成约 2.6e33，编译器不报错。寄存器一共 32 个，同时活着的向量太多时，C 编译器会自动把状态暂存到内存。所以：不要把 s 存进缓冲或局部数组；从第一次 `lane_sum_add` 到 `lane_sum_x4` 之间，同时活着的向量要少（`H.exp2` 内部的常量也占寄存器），这段时间用不到的向量先存进局部数组。只有某一段的和正好是 0 时才会出错（例如整段都被遮住），普通输入测不出来。

单行的写法：`H.reduce_max(v, axis=0, keepdims=True)`（float16，64 个元素）。

## 5. 例子（与任务无关）

两个普通行格式的矩阵逐元素取大，再乘常数；每行 n 个有效元素，其余写 0。

```python
@H.worker
def blend(tid, nworkers, a, b, out, rows, n):
    n = H.scalar_cast(n, "int32")
    half = H.broadcast_bits(0x3800, "float16", shape=(64,))
    for r in H.serial(tid, rows, nworkers):
        for j in H.serial(H.ceildiv(n, 64)):
            v = H.max(H.load_vector(a[r, j * 64:j * 64 + 64]), H.load_vector(b[r, j * 64:j * 64 + 64])) * half
            if n - j * 64 < 64:
                v = H.keep(v, n - j * 64, fill=0)
            H.store_vector(out[r, j * 64:j * 64 + 64], v)
```

tile 格式的矩阵原地处理：每对行里，偶数行加上奇数行，奇数行不变。

```python
@H.worker
def add_pairs(tid, nworkers, t, rows, cols):
    for p in H.serial(tid, rows // 2, nworkers):
        for j in H.serial(cols // 64):
            z = H.local_vector_array(shape=(2, 64), dtype="float16")
            a = H.local_vector_array(shape=(2, 64), dtype="float16")
            H.tile_load(z[0:2, :], t[p * 2:p * 2 + 2, j * 64:j * 64 + 64])
            H.unzip_rows(a[0, :], a[1, :], z[0:2, :])
            H.store_vector(a[0, :64], H.load_vector(a[0, :64]) + H.load_vector(a[1, :64]))
            H.zip_rows(z[0:2, :], a[0, :], a[1, :])
            H.tile_store(t[p * 2:p * 2 + 2, j * 64:j * 64 + 64], z[0:2, :])
```

## 6. 局部存储

编译器给一个函数的临时量默认 8192 字节栈。同时用很多向量变量或局部数组时，在函数第一句写 `H.stack_budget(字节数)`，8192 到 65536 之间的常量；线程栈一共 32 KiB，不要超过 24576。放不下的临时量会放到 DDR，很慢。

## 7. 起点要让编译器看得出对齐

快的写法要求编译器证明起始行是偶数、起始列是 32 或 64 的倍数。证明不了时，有的报错，有的悄悄变慢。

- 用步长为 1 的循环变量，把乘法直接写进切片：`t[p * 2:p * 2 + 2, j * 64:j * 64 + 64]`。
- 不要先算 `r = base + off` 再用 `t[r:r + 2, ...]`，也不要靠步长为 64 的循环变量。
- 切片的长度写成看得出的常量：`x:x + 64`。

## 8. 为常见情况特化

某个长度绝大多数时候等于编译期常量时，把主体写成 `@H.inline` 函数，在 worker 里分两支调用：相等时传常量，否则传实际值。编译器会为常量那一支去掉尾部处理。

```python
if n == LIMIT:
    blend_body(tid, nworkers, a, b, out, rows, LIMIT)
else:
    blend_body(tid, nworkers, a, b, out, rows, n)
```

## 9. 线程自己搬运数据

只有块的说明里写明由线程自己从 DDR 取数据时才用。每个线程有自己的搬运队列，提交后立即返回，搬运在后台按提交顺序进行。

| 写法 | 含义 |
|---|---|
| `t = H.alloc_ticket_array(2, engine="dma")` | 放 2 个搬运任务的凭据。在函数开头声明 |
| `t[i] = H.dma_submit(dst=片上区域, src=DDR区域)` | 开始搬运。两边类型相同（float16 或 float32）、都是普通行格式、逻辑形状相同；行数可以是运行时的值，但要大于 0 |
| `H.wait_dma(t[i])` | 等这次搬运完成。完成之前不能读 dst，也不能改 dst；编译器不检查。没有提交过的凭据不能等 |
| `H.fill(buf[i, :, :], 0)` | 整个区域填同一个值 |

函数返回之前，自己提交的每次搬运都要等完。

## 10. 标量变量和单个元素

主线程的块（`@H.inline`，没有 `tid`）常用；worker 里也可以用。

| 写法 | 含义 |
|---|---|
| `n = H.scalar("int32", 初值)` | 可以重新赋值的整数变量：`n = n + 1`，在循环和 `if` 里赋值也有效 |
| `while 条件:` | 条件用标量变量写，可以用 `and`。没有 `break`，要提前停就把标志变量放进条件 |
| `H.extract(v, i)` | 取向量 v 的第 i 个元素，得到标量，i 是常量。要比较或计算时 v 先转成 float32（`H.cast(v, "float32")`）：float16 标量的比较和运算要调用库函数，慢 |
| `buf[i] = x` | 把一个标量写进一维缓冲，类型与缓冲相同（int32、float32）。`buf[i]` 读出来是标量 |
