# mamba2_prefill 手写入口结构摘要

源：`tilelang/examples/hexagon/mamba2_prefill/kernel.py`（冻结，只读，未 import）。入口 `mamba2_prefill` 第 264–349 行。worker/inline：`job_init` 74–82、`job_final` 85–93、`prep_group` 97–110、`prep_scalars` 113–132、`job_prep` 135–148、`job_unpack` 151–157、`m_diag` 161–170、`x_tiles` 173–183、`phase_a` 186–216、`phase_b` 220–243、`job_pipe` 246–261。

## 1. 缓冲表（269–285 行分配，286–289 行标布局）
`SLOTS=3`（59 行，流水槽位）、`JOBS=6`（60 行，最大线程数）、`window=15`（chunk 数）、`resident=48`（常驻 head 数）、`hpad=64`、`groups=1`、`heads=48`。布局 `A128, A64, AT, W128, W64`（43–54 行）的步长是 tile 行列数的函数，规则同 gdn_prefill 摘要 §1.2：`A128`=行优先 [64,128]（8192/2048/16384），`A64`=行优先 [64,64]（4096/2048/8192），`AT`=行优先 [128,64]（4096/2048/16384），`W128`=列优先 [k=128,n=64]（2048/8192/16384：列步长 =128/32×2048，平面 = 64/32×8192），`W64`=列优先 [64,64]（2048/4096/8192）。我对 6 个布局逐个验算过，与"行列数的函数"的公式一致（`bwt`、`sct` 都是 (128,64) 的 W128，所以平面是 16384，与 gdn_prefill 的 [128,128] B128 的 32768 并不矛盾）。

| 名 | 形状 | dtype | 布局 | 作用域 / 说明 |
|---|---|---|---|---|
| `hv` | (2,hpad) | f32 | ROW | A 与 dt_bias，补零到 hpad；入口 293–295 行 `H.fill`/`H.copy` 填充（**协调者同步拷贝，不是 DMA**）|
| `cumT, dtsT` | (window,hpad,64) | f32 | ROW | **窗口级**：每 chunk 的 cum 与 dt_s（转置）；`prep_scalars` 写（131–132）|
| `ct` | (window·groups,64,128) | f16 | A128 | 窗口级：C 激活 tile |
| `btt` | (window·groups,128,64) | f16 | AT | 窗口级：B^T 激活 tile |
| `bwt` | 同上 | f16 | W128 | 窗口级：B^T 权重 tile（CB 的 rhs）|
| `cbt` | (window·groups,64,64) | f16 | A64 | CB 的 HMX 结果 |
| `cb32` | 同上 | f32 | ROW | `job_unpack` 展宽 |
| `state` | (resident,128,64) | f32 | ROW | **S^T，跨窗口、跨 chunk 携带**；`job_init` 写（82），`phase_b` 更新（241），`job_final` 读（91）|
| `mt` | (SLOTS,JOBS,64,64) | f16 | A64 | 流水槽位 × job：M 矩阵（decay 掩码后的 CB）|
| `xct, xwct` | (SLOTS,JOBS,64,64) | f16 | W64 | x、X~ 权重 tile |
| `sct` | (SLOTS,JOBS,128,64) | f16 | W128 | fp16(S^T) 权重 tile |
| `ydt, yot` | (SLOTS,JOBS,64,64) | f16 | A64 | HMX 结果 Y_diag、Y_off |
| `dst` | (SLOTS,JOBS,128,64) | f16 | AT | HMX 结果 dS^T |
| `s32,c32` | (JOBS,64,128) | f32 | ROW | job 私有暂存，**被 `job_init`/`job_final`/`prep_group` 三个 worker 共用**（80, 91, 100–101）|
| `b16` | (JOBS,64,128) | f16 | ROW | prep 暂存 |
| `raw,dts` | (JOBS,64,hpad) | f32 | ROW | prep_scalars 暂存 |
| `x32,y32,yd32,yo32` | (JOBS,64,64) | f32 | ROW | job 私有暂存（x 由 job 自己 DMA，255 行；y32 作为 DMA 源，237 行）|
| `ds32` | (JOBS,128,64) | f32 | ROW | 展宽的 dS^T |

"JOBS 维"= lane（线程/head 的位置 `tid`），"SLOTS 维"= 流水槽位 `s`，物理布局的 `slot_plane_stride` 把 (SLOTS,JOBS) 展平成平面下标。

## 2. 循环结构与迭代域
```
hv 填充                                                          # 293-295
for h0 in serial(0, heads, resident):                            # 297  head batch（resident=48=heads → 1 批）
    nb = min(heads-h0, resident); nsub = ceil(nb / workers)       # 298-299  nsub = 每 chunk 的子批数（48/6 = 8）
    work_run(job_init, min(nb, workers), …)                       # 300
    for c0 in serial(0, n_chunks, window):                       # 301  窗口（15 个 chunk；960/64=15 → 1 个窗口）
        nwc = min(n_chunks-c0, window)                            # 302  尾窗口用运行时 nwc，不是第二个调用点
        n_steps = nwc * nsub                                      # 303  一个 step = 一个 chunk 里的 ≤workers 个 head
        work_run(job_prep, min(nwc*(groups+1), workers), …)       # 304  窗口级准备
        for wg in serial(nwc*groups): hmx_submit(cbt[wg] = ct[wg]·bwt[wg])   # 306-307（逐个，无 batch）
        wait_hmx(last)                                            # 308
        work_run(job_unpack, min(nwc*groups, workers), …)         # 309
        lag = 2 if nsub >= 2 else 1                               # 311-313
        for i in serial(n_steps + lag):                           # 314  流水：每轮 [B(i-lag); A(i)] ‖ H(i-1)
            ib = i - lag; ia = i                                  # 315-316
            do_b = ib>=0; do_a = ia<n_steps                       # 317-322
            kb = (ib+nsub)%nsub; ka = ia%nsub                     # 323-324  子批号
            s_b = (ib+SLOTS)%SLOTS; s_a = ia%SLOTS                # 325-326  槽位下标；非活跃的一侧借用另一侧的槽（327-330）
            work_run(job_pipe, min(nb, workers), …,               # 331-333  一个 work_run 里先 B 后 A
                     do_b, s_b, w_b, hb_b, nh_b, do_a, s_a, w_a, hb_a, nh_a)
            if lag == 2 and 1 <= i <= n_steps: wait_hmx(last)     # 334-335  等 H(i-1)
            if do_a:                                              # 336
                for j in serial(nh_a):                            # 337  nh_a = min(workers, nb - ka*workers)
                    hmx_batch { Y_diag; Y_off; dS^T (3 个乘积) }  # 340-343
                if lag == 1: wait_hmx(last)                       # 344-345
        if lag == 2: wait_hmx(last)                               # 346-347
    work_run(job_final, min(nb, workers), …)                      # 348
H.drain()                                                         # 349
```

## 3. 调用点要点
| 行 | 调用 | 说明 |
|---|---|---|
| 300 | `job_init` | 每 batch 一次；内含 DMA `s0[h0+hl]→s32[tid]` + 等待 + `convert_layout(s32^T → state[hl])` |
| 304 | `job_prep` | 窗口级。`n_items = nwc*(groups+1)` 个**两种类型混合**的任务：`r==groups` 做 `prep_scalars`（softplus、前缀和、转置），否则 `prep_group`（C、B^T 的 tile）。内含 3 处 DMA+等待（100–103, 117–118）|
| 306–307 | `hmx_submit` CB | 逐个提交；`last` 保存最后一个 |
| 309 | `job_unpack` | `H.copy(cb32 ← cbt, unzip_f16_f32)` |
| 331–333 | `job_pipe` | **两个逻辑块在一个 worker 里**：`do_b` 则 `phase_b`（250–258）；`do_a` 则先 `dma_submit(x32[tid] ← x[…])`（255，**在 B 之前提交**），再 `phase_a`（内部 `wait_dma(tx)`，210）。`phase_b` 末尾 `dma_submit(y[…] ← y32)`（237）**没有等待** |
| 340–343 | `hmx_batch` | 每 head 3 个乘积：`ydt = mt·xct`、`yot = ct[wg]·sct`、`dst = btt[wg]·xwct`（`wg = w_a*groups + h//hpg`）|

## 4. 异步任务的提交–等待配对和重叠
- **H(i)**（每 step 的 HMX 批）：在 `work_run(job_pipe, …)`（B(i-lag), A(i)）**之后**、等完 H(i-1) 之后提交；在下一轮 `work_run` 期间运行，在该轮 `work_run` 之后（334–335）被等。重叠 = H(i-1) ‖ [B(i-2), A(i)]。
- **x 的 DMA**：在 job 内提交（255）、在同一 job 的 A 里等（210），与 `phase_b` 重叠；不是入口可见的提交。
- **y 的 DMA**：在 `phase_b` 里提交，**没有任何 wait**。哪个机制保证 `y32[tid]` 在下一次 `phase_b` 覆写前已被读完、以及 `H.drain()`（349，入口里排空）是否覆盖 worker 的 DMA：参考文档只说"在 worker 里 `H.drain` 只排空该 worker 自己的 DMA 队列"，`work_run` 返回时是否排空：**未知**。
- CB：提交一串 → `wait_hmx(last)` → `job_unpack`，无重叠。
- 循环前预提交：无（x 的 DMA 在 job 内）。流水的前导与收尾用**谓词化**表示：循环跑 `n_steps+lag` 轮，`do_a/do_b` 为假时对应一侧不执行；没有手工展开的前导/后补代码。末尾 346–347 补等最后一个 H。

## 5. 跨迭代携带的状态
- `state[hl]`（f32 S^T）：`phase_b` 写（241），`phase_a` 读（215，转成 fp16 tile）。同一 head 的两次访问相隔 `nsub` 个 step。这决定了 lag：A(i) 读 B(i-nsub) 的结果；`job_pipe` 里 B 先于 A，所以 `lag ≤ nsub` 且 B 要在 A 之前 → `nsub>=2` 取 lag=2，`nsub==1` 取 lag=1（B(i-1) 与 A(i) 同轮，但串行：H(i-1) 必须先等完，因此没有重叠）。
- `cumT, dtsT, cb32, ct, btt, bwt`：窗口内只读，由窗口级块写一次。
- 槽位缓冲 `mt…dst`：A 写 → H 读写 → B 读，生命期跨三个阶段，3 个槽位正好覆盖 [A(i), H(i-1), B(i-2)]。

## 6. 末尾不满的块 / "只做一次"
- 窗口尾部：`nwc = min(n_chunks-c0, window)`，运行时参数，没有第二个调用点。
- 子批尾部：`nh = min(workers, nb - k*workers)`（333），运行时参数；同一 `work_run` 线程数 `min(nb, workers)`。
- 流水头尾：谓词 `do_a/do_b`。
- 只做一次：`hv` 填充（293–295）、每 batch 的 `job_init/job_final`、每窗口的 `job_prep/CB/job_unpack`。

## 7. 作者手定参数
| 参数 | 值 | 位置 |
|---|---|---|
| `SLOTS` | 3（`lag=1` 时用不满）| 59 |
| `JOBS` | 6 | 60 |
| `window` | 15 chunk（受 VTCM 限制）| 267 |
| `resident` | 48（= heads）| 267 |
| `workers` | 运行时 1..6 | 266 |
| `lag` | 1 或 2，由 `nsub` 决定 | 311–313 |
| chunk 大小 | 64 | 291, 其余 |
| `hpad` | 64 | 267 |
| `FLUSH=-64, SOFTPLUS_LIMIT=20, STACK=32768` | 数值/栈常量 | 56–58 |
