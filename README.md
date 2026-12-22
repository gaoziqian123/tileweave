# TileWeave

TileWeave derives the schedule of a Hexagon NPU kernel from a description of the
operator with serial semantics.

The author writes the operator as a sequence of *blocks* inside tiled loops, as
if every step ran to completion before the next one started. Each block is a
worker on the vector threads, a matrix-engine product, a DMA transfer, or scalar
code on the calling thread. TileWeave builds the dependence graph of the block
instances, solves for the order, the delays and the buffer slots of the steps,
and emits an ordinary TileLang Hexagon kernel (HexTile) in which the steps
overlap. The code inside the vector blocks is derived from the block's
equations and data formats, without an LLM and without hand-written rewrite
rules.

The output is plain source for the Hexagon extension of TileLang. The TileLang
compiler checks and lowers it like a kernel written by hand; TileWeave adds no
path around the compiler.

## Layout

| Path | Contents |
|---|---|
| `tw/` | block-level front end and passes: input language, dependence analysis, instance offsets and waits, slot counts, emission of the kernel (`python -m tw.build`); inputs in `tw/examples/` and `tw/configs/`; pass tests and expected output in `tw/tests/` |
| `tw_opt/` | joint solver over order, delays and slots on an event graph of the block instances (`joint.py`, `sim.c`), the kernel models it is applied to (`kernels.py`), and its tests |
| `tw_cost/` | kernel cost descriptions and the cost pipeline used by `tw_opt` |
| `tw_front/` | input frontend of the in-block derivation: a block as a Python function of equations (parsed, not executed) |
| `tw_derive/` | in-block derivation: dependence graph of the equations, algebraic laws, layouts as bit maps, variant space, caller-level hoisting and fusion, screening before compile; `device_hexagon.py` holds the device facts |
| `tw_gen/` | `problems.py` (the blocks as data), `gen.py` (renderer to HexTile), host checks against FP64 references (`check_host.py`, `check_ops.py`) with the input generators and oracles in `ref/`, block build for the device |
| `tw_llm/` | serial programs of the operators and the outer schedule: `steps/` (step, lag, ring and token solvers and the kernel generator), `pipeline.py`, `to_solver.py` and `outer/` (block records -> block library -> solver -> kernel), `library/` (block library), `codegen/` and `single/` (filling and pricing single blocks), `reference/` and `runs/` (inputs of the pipeline and its tests) |
| `calib/` | hardware calibration used by the solvers: coefficients and contention (`calib-H.json`), the contention model (`predict.py`), the hardware description and fit helpers |
| `data/` | recorded configurations and schedules of the generated kernels (`stage9/`) and cost-model data read by `tw_opt` (`t7/`) |
| `heldout/` | FP64 references used by some checks |

## Quick start

Requirements: Python 3.10+ with NumPy, and gcc. The steps that turn HexTile
into C (host checks of the derived blocks, `pipeline.py`, `extract_gdn.py`)
also need a built TileLang checkout with the Hexagon extension (branch
`hexagon-backend` of https://github.com/gaoziqian123/tilelang-npu) and its
Python environment; point `TILELANG_ROOT` at it. Run from the repository root
unless a `cd` is shown.

```sh
export TILELANG_ROOT=/path/to/tilelang          # needed by the HexTile -> C steps
PY=$TILELANG_ROOT/.venv/bin/python              # any Python with NumPy for the other steps
mkdir -p out

# block-level passes and the joint solver
$PY -m tw.tests.test_passes
PATH=$(dirname $PY):$PATH sh tw/regress.sh      # regenerate seven kernels, compare with tw/tests/baseline
$PY -m tw.build generate tw/examples/gemm_prefill.py --config tw/configs/gemm_prefill.json --out out/gemm_prefill
$PY -m tw_opt.test_criterion out/criterion.json
$PY -m tw_opt.test_fa_rules out/fa_rules.json
$PY -m tw_opt.test_random 200 1 out/random.json 8

# in-block derivation: frontend, variant space and rendering, host checks (FP64 reference, NMSE rule)
$PY -B tw_front/test_front.py out/front
$PY -B tw_derive/space.py tw_gen out/space softmax gdn_gate gdn_decay       # FA prefill softmax, GDN prefill p3
$PY -B tw_gen/check_host.py softmax out/check-softmax.json out/space/sources.json --only nRb2u1t
$PY -B tw_derive/hostcheck.py tw_gen out/space/sources.json out/hostcheck.json gdn_decay
$PY -B tw_derive/space.py tw_gen out/space-ops kda_r m_x gdn_o5
$PY -c "import json; d = json.load(open('out/space-ops/sources.json'))['kda_r']; open('out/kda_r.py', 'w').write(next(iter(d.values())))"
$PY -B tw_gen/check_ops.py kda_r out/kda_r.py

# outer schedule of GDN prefill: solve, then generate the HexTile kernel; KDA / Mamba2 (lag), FA decode (ring)
cd tw_llm/steps
$PY -B solve.py gdn_serial.py --tokens 960 2048 --out ../../out/gdn-plans.json
$PY -B generate.py gdn_serial.py ../../out/gdn-plans.json ../../out/gdn_prefill_kernel.py --rank 1 --tokens 960
$PY -B lag.py lag_programs/kda.py --out ../../out/lag-kda.json
$PY -B ring.py ring_programs/fa_decode.py --out ../../out/ring-fa_decode.json
$PY -B extract_gdn.py ../../out/space/sources.json ../../out/gdn-blocks   # rebuilds blocks/gdn from TileLang + the derived pick
cd ../..

# FA prefill: block records -> library -> solver -> HexTile kernel -> C
cd tw_llm
$PY -B pipeline.py fa_nomask reference/nomask ../out/pipe-fa_nomask
cd ..
```

`pipeline.py` writes the plan (`plan.json`, `solve.txt`), the kernel of every
real shape (`large/<shape>/kernel.py`) and its C (`large/<shape>/gen/generated.c`).
Its last stages, compiling the C with the Hexagon tools and running small shapes
on the simulator, need the Hexagon SDK; without it they are reported as failed.

The variant names given to `--only` are keys of `out/space/sources.json`.

## Environment

| Variable | Used by | Default |
|---|---|---|
| `TILELANG_ROOT` | HexTile -> C: `tw_gen/check_host.py`, `check_ops.py`, `tw_llm/pipeline.py`, `outer/`, `single/`, `codegen/`, `steps/extract_gdn.py` | `../tilelang` next to this repository |
| `TW_LIBRARY` | `tw_gen/check_host.py`: library entries compared with the derived variants | `tw_llm/library/entries` |
| `HEXAGON_ENV` | Hexagon SDK and Android NDK root (`hexagon/6.7.0.0/...`, `android/ndk/...`): compile, simulator and device builds | none |
| `HEXAGON_TOOLS_BIN` | Hexagon tools `bin` directory, instead of the one under `HEXAGON_ENV` | from `HEXAGON_ENV` |
| `HEXAGON_OBJDUMP` | `tw_gen/spill.py` | `hexagon-llvm-objdump` |
| `HEXAGON_TREE` | Hexagon runtime library sources (`library/self`) and probe tools: compile and device builds | `../hexagon` |
| `TW_RESULTS` | measurement kits of the simulator and device runs (runner, replay programs, calibration packages) | `../hexagon-build/results` |
| `TW_CALIB_KIT` | `calib/fit.py` when refitting `calib-H.json` from device measurements | `calib/` |

`tw_gen/build_block.sh` lists its own required variables.

## Status

Research code. Everything in the quick start runs on a host. Steps that
compile for the device, run the Hexagon simulator or measure on a device need
the Hexagon SDK, the runtime library sources, the measurement kits and a
device, which are not part of this repository:

- `tw_gen/build_block.sh`, `tw_gen/spill.py`, `tw_gen/bench*.py`, `tw_derive/bench_derived.py` (device block programs)
- `tw_llm/outer/test_small.py`, `test_order.py`, `test_masks.py`, `test_names.py`, `test_large.sh`, `tw_llm/codegen/*build_check.sh` (simulator)
- `tw_llm/single/` (single-block pricing on a device; `selftest.py` replays a session with mocks, from a package built by `pack.py`)
- the compile and simulator stages of `tw_llm/pipeline.py`
