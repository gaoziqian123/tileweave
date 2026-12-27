# 在同一个 TileWeave 入口使用 Hexagon 和 Ascend

本入口面向完整的本地工作区。当前公开导出清单 `tileweave/publish/MANIFEST` 未包含顶层 `targets.py` 和工作区的 `huawei/` 后端，单独的公开导出无法直接运行以下命令。

从工作区根目录执行下列命令。进入 `tileweave/` 目录时，把 `tileweave/targets.py` 改成 `targets.py`，把 `tilelang/` 和 `huawei/` 分别改成 `../tilelang/` 和 `../huawei/`。相对输出路径以调用者所在目录为准。建议为每次构建使用新目录。

```sh
python3 -B tileweave/targets.py list
python3 -B tileweave/targets.py list ascend --json
python3 -B tileweave/targets.py inspect hexagon gdn_decode
python3 -B tileweave/targets.py inspect ascend gdn_decode --json
python3 -B tileweave/targets.py inspect hexagon fa_prefill_range
out=$(mktemp -d)
py=tilelang/.venv/bin/python
"$py" -B tileweave/targets.py build hexagon gemm_decode "$out/h" --shape 0 --arch v81
python3 -B tileweave/targets.py build ascend gemm_decode "$out/plan" --extent 4096 --plan-only
python3 -B tileweave/targets.py build ascend gemm_decode "$out/a" --extent 4096
```

`list`、`inspect` 和 `build --dry-run` 仅需 Python 3.10+ 标准库和当前源码树。实际构建继承各自工具链的依赖。Hexagon 使用调用者的 Python 和原构建目录，Ascend 交给 [pipeline.sh](../../huawei/ascend910/solver/framework/pipeline.sh) 选择解释器和 TileLang 环境。两种构建都在子进程运行，失败会返回非零状态。入口不启动远端任务、整机测量或 `run_joint.sh`。

## 共享的前端和不同的算子契约

`inspect` 和 `build` 均读取物理示例。一般程序调用原版 [serial_front.parse](../tw_kernel/steps/serial_front.py)，Hexagon 两个 outer 程序调用 [common.parse](../tw_kernel/common.py)，后者也复用原版块定义和公式检查。输出含入口、顺序、引擎、读写和真实调度文件。引擎来自串行声明，实际硬件管线、存储、代价和同步由对应后端决定。解析时不执行示例。Hexagon 的调度位于 [tw_kernel/steps/schedules](../tw_kernel/steps/schedules)，Ascend 的调度位于 [examples/ascend/schedules](../examples/ascend/schedules)。旧 `tileweave/examples/*.py` 链接到 Hexagon 源码，旧 `huawei/ascend910/solver/framework/examples` 链接到 Ascend 源码。

| Hexagon 示例 | Ascend 对应示例 | 需要区分的内容 |
|---|---|---|
| fa_prefill_range | fa_dense、fa_causal | 动态范围与两种固定注意力语义 |
| gemm_prefill_packed | gemm_prefill | 权重布局和打包契约 |
| mamba2_prefill | mamba2_ssd | Ascend 保留 torch_npu 实测证据 |
| gdn_decode | gdn_decode | 读出与状态更新的先后顺序 |
| gdn_prefill | gdn_prefill | 原版 step 调度与 Ascend 六阶段计划 |
| kda_prefill | kda_prefill | Ascend 另读 kda_prefill_chunk |
| fa_decode、gemm_decode、dsa_indexer | 各自同名文件 | 分别核对形状、数据布局、参数和精度 |

例如 [Hexagon GDN decode](../examples/hexagon/gdn_decode.py) 先对旧状态执行 `gdd_proj`，用 `gdd_out` 形成输出，再执行 `gdd_update`。[Ascend GDN decode](../examples/ascend/gdn_decode.py) 先执行 `decay` 和 `predict`，执行 `update` 后用 `readout` 读取新状态。同族名称只用于查找相关示例，不能据此交换 ABI、参数或数值结果。

## 只读复核历史批次

`decode_joint` 和 `prefill_joint` 的 `provenance.sha256` 锁定了迁移前的 `serial_front.py`。迁移时修改了 `schedule_of`，使 Ascend 调度文件与 Hexagon 隔离，因此直接校验当前源码树时这一项会不匹配。旧文件保存在 `huawei/ascend910/solver/framework/fa_joint/measure03/snapshot/tileweave/tw_kernel/steps/serial_front.py`。

从工作区根目录运行以下命令。只在管道中将该项的读取路径指向快照，所有摘要和其他路径保持原样，不改写源码、快照或清单。

```sh
(
set -e
f=huawei/ascend910/solver/framework
for job in decode_joint prefill_joint; do
    (cd "$f/$job" &&
        sed 's|  .*/tileweave/tw_kernel/steps/serial_front.py$|  ../fa_joint/measure03/snapshot/tileweave/tw_kernel/steps/serial_front.py|' provenance.sha256 |
        sha256sum -c -)
done
)
```

## Hexagon 构建

```sh
"$py" -B tileweave/targets.py build hexagon kda_prefill "$out/lag" --shape 4 --arch v81
"$py" -B tileweave/targets.py build hexagon fa_decode "$out/queue" --shape 1
"$py" -B tileweave/targets.py build hexagon gdn_prefill "$out/step" --tokens 960 --rank 1
"$py" -B tileweave/targets.py build hexagon gemm_prefill_packed "$out/packed" --shape M=512,N=2048,K=2048
"$py" -B tileweave/targets.py build hexagon fa_prefill_range "$out/outer" --dry-run --load causal
```

- `lag_generate.py` 处理 KDA prefill、Mamba2 prefill 和 DSA，`ring_generate.py` 处理 GEMM decode 和 GDN decode，`queue_generate.py` 处理 FA decode。沿用原生 `--shape` 零基索引、`--arch` 和可选的 `--plan` JSON 字符串，生成 `kernel.py` 和 `params.json`。
- GDN prefill 用 `--tokens` 指定一个长度，先调用 `solve.py` 输出 `plans.json`，再按 `--rank` 调用 `generate.py` 输出 `kernel.py`。可用 `--plans FILE` 复用已有计划，另支持 `--form` 和 `--arch`。需要多长度或调整分组、阶段时直接运行 [原版 solve.py](../tw_kernel/steps/solve.py)，原命令见 [Quick start](../README.md#quick-start)。
- `fa_prefill_range` 与 `gemm_prefill_packed` 分别调用 `tw_kernel/pipeline.py fa_range` 和 `pipeline.py gemm`。默认补 `--small 0`，跳过小形状模拟器，仍会执行原版主机工具链的生成和编译步骤。可显式传 `--small N`，`--shape` 一组维度须放最后。FA 使用 `--load dense` 或 `--load causal`。请检查原生流水线报告中的各阶段结果，编译与模拟依赖 Hexagon SDK。
- `gemm_pack_weight` 只有输入描述和块 ABI，可用 `inspect`、`serial_front.parse` 或 `tests/test_examples.py` 检查。当前没有独立成本模型和整核生成器。

## Ascend 构建

```sh
bash huawei/ascend910/solver/framework/pipeline.sh --list
python3 -B tileweave/targets.py build ascend fa_strip "$out/strip" --extent 1024 --plan-only
python3 -B tileweave/targets.py build ascend fa_dense "$out/dense" --shape 1,16,512,128 --plan-only
python3 -B tileweave/targets.py build ascend gdn_prefill "$out/gdn" --extent 1024 --replay-lower
python3 -B tileweave/targets.py build ascend mamba2_ssd "$out/ssd" --plan-only
```

- `periodic` 包括 fa_strip 和 gemm_panel，走 records、实测或校准代价、原版 Joint、outer 和后端绑定。模型范围限于相应子流水。
- `fixed` 核验已有计划的图、形状和后端绑定，按对应模板发射。可用 `--plan-only` 停在主机计划。准确的维度顺序和 `--extent` 取值以 `pipeline.sh --list` 为准。
- `evidence+replay` 的 gdn_prefill 需要显式 `--plan-only` 或 `--replay-lower`。后者按历史入选计划重发射。mamba2_ssd 的 `evidence` 只支持 `--plan-only`，不生成 TileLang 内核。
- `kda_prefill_chunk` 是 `kda_prefill` 读取的分块描述。可单独 `inspect`，构建用 `build ascend kda_prefill OUT --extent 128`。

运行 `python3 -BS tileweave/tests/test_targets.py` 可检查全部示例的解析、参数分派、调用目录、非法请求和子进程退出码。实机采样与搜索实验入口仍由 [Ascend 框架](../../huawei/ascend910/solver/framework/README.md) 单独管理。
