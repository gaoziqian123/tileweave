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
| `examples/` | one file per operator with two parts: the serial program and the formulas of its blocks (see "Writing an operator"); `fa_prefill_nomask.py` / `fa_prefill_range.py` are variants of FA prefill, `gdn_prefill.py:d3` a variant of GDN prefill |
| `tw/` | first version of the block-level front end and passes (blocks written as HexTile code): input language, dependence analysis, instance offsets and waits, slot counts, emission of the kernel (`python -m tw.build`); its inputs in `tw/examples_v1/` and `tw/configs/`; pass tests and expected output in `tw/tests/` |
| `tw_opt/` | joint solver over order, delays and slots on an event graph of the block instances (`joint.py`, `sim.c`), the kernel models it is applied to (`kernels.py`), and its tests |
| `tw_cost/` | kernel cost descriptions and the cost pipeline used by `tw_opt` |
| `tw_front/` | input front end: `lang.py` (a block as a Python function of equations or formulas, parsed, not executed), `serial_lang.py` (the names used by the serial programs), `test_front.py` |
| `tw_derive/` | in-block derivation: dependence graph of the equations, algebraic laws, layouts as bit maps, variant space, caller-level hoisting and fusion, screening before compile; `device_hexagon.py` holds the device facts |
| `tw_gen/` | `problems.py` (the equations of `examples/*.py` and of `extra_blocks.py` (blocks no example calls: small Qwen3.5 row operators, `norm_out`) as problem dicts, built on import), `gen.py` (renderer to HexTile), host checks against FP64 references (`check_host.py`, `check_ops.py`) with the input generators and oracles in `ref/`, block build for the device |
| `tw_llm/` | outer schedule and the LLM path: `steps/` (step, lag, ring and token solvers, the kernel generator, `serial_front.py` that reads a serial program of `examples/`, in `steps/schedules/` the tool-side data of every example (cost model, buffers, generator data of the blocks, structure notes for the solver), the block code of GDN prefill in `steps/blocks/`), `pipeline.py`, `to_solver.py` and `outer/` (block records -> block library -> solver -> kernel), `prompts/` (block descriptions for the LLM path), `library/` (block library), `codegen/` and `single/` (filling and pricing single blocks), `reference/` and `runs/` (inputs of the pipeline and its tests) |
| `tests/` | `test_examples.py`: the tables read from `examples/` against golden copies of the earlier data-table form (`tests/golden/`) |
| `calib/` | hardware calibration used by the solvers: coefficients and contention (`calib-H.json`), the contention model (`predict.py`), the hardware description and fit helpers |
| `data/` | recorded configurations and schedules of the generated kernels (`stage9/`) and cost-model data read by `tw_opt` (`t7/`) |
| `heldout/` | FP64 references used by some checks |

## Writing an operator

An operator is one file in `examples/` with two parts.  GDN prefill (`examples/gdn_prefill.py`) as an example.

1. The serial program: a plain function of loops and block calls in order, as if every block ran to completion before the next one.  A
   call reads its arguments and writes the names it assigns; `prev(x)` is the value of `x` from the chunk before.

```python
@kernel
def gdn_prefill(Q, K, V, gates, betas, S0, S1, output):
    for h in heads(32):
        qr, kr = fetch_state(S0)
        sr, state = p_state_pack(qr, kr)
        for c in chunks(tokens, 64):
            graw, braw = fetch_gb(gates, betas)
            qr, kr, vr = fetch_qkv(Q, K, V)
            gv, beta, scan, gamma, lam, lamh, k, kp, kc, ktw = p1a(graw, braw, kr)
            kk = hmx_kk(k, ktw)
            ...
            sr, state = p6(lam, su, prev(sr))
        S1 = store_state(sr)
```

2. The formulas of the blocks.  A vector block whose code is derived is a set of equations (`@block`, `tw_front/lang.py`); the code
   is derived from them and the data formats.  The gated value of phase p3, v' = beta (v - k S):

```python
i = rows()
j = cols(128)


@block(names=dict(u="ks", b="beta", y="vp"))
def gdn_gate(v: Row[f32], u: Tile[f16], b: Vec[f32]):
    y = b * (v - u) >> Tile[f16]
```

   Every other block (DMA transfers, matrix-engine products, code of the calling thread, hand-written vector phases) is written as
   formulas too, `@transfer` / `@matrix` / `@main` / `@vector`: its parameters are the arguments of its call, its body assigns what the
   call writes; it may call `@block` equations.  The decorator gives the engine.  These formulas are read, not derived; the block keeps
   its existing code.

```python
@vector
def p3(vr, vi, beta, qk, decay_a):
    vp = gdn_gate(vr, vi, beta)
    a = gdn_decay(qk, decay_a)


@matrix
def hmx_h2(l10, inv, neg, vp, a, qp, state, oi):
    prod = l10 @ inv[0:32, 0:32]
    inv[32:64, 0:32] = neg @ prod
    delta = inv @ vp
    ...
```

Nothing else is in the file.  What the tools need beyond the program is tool-side, per example: `tw_llm/steps/schedules/<case>.py`
(cost model, prices, shapes, on-chip buffers and generator data of the blocks, the structure notes of the FA / GEMM prefill solver) and
`tw_llm/prompts/<case>.py` (block descriptions for the LLM path; like `tw_llm/translate_prompt.md` they are kept in the original
Chinese, the exact text the LLM was given in the experiments).  `tw_llm/steps/serial_front.py` and `tw_llm/common.py` read the file
(parsed, not run); `tw_gen/problems.py` collects the `@block` equations of all examples for the derivation.

Which solver reads which example:

| Example | Read by |
|---|---|
| `gdn_prefill.py` (and `:d3`) | `steps/solve.py`, `steps/generate.py` (step program) |
| `kda_prefill.py`, `mamba2_prefill.py` | `steps/lag.py` |
| `fa_decode.py`, `gdn_decode.py`, `gemm_decode.py` | `steps/ring.py` |
| `dsa_indexer.py` | `steps/tokens.py` |
| `fa_prefill.py`, `fa_prefill_nomask.py`, `fa_prefill_range.py`, `gemm_prefill_packed.py` | `pipeline.py`, `to_solver.py`, `check.py`, `outer/` |
| `gemm_prefill.py`, `gemm_pack_weight.py` | input only: they parse, no block records or cost model exist yet |

All files: the equations of their `@block`s go to `tw_gen/problems.py`.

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

# the examples against the golden tables
$PY -B tests/test_examples.py

# block-level passes and the joint solver
$PY -m tw.tests.test_passes
PATH=$(dirname $PY):$PATH sh tw/regress.sh      # regenerate seven kernels, compare with tw/tests/baseline
$PY -m tw.build generate tw/examples_v1/gemm_prefill.py --config tw/configs/gemm_prefill.json --out out/gemm_prefill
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
$PY -B solve.py ../../examples/gdn_prefill.py --tokens 960 2048 --out ../../out/gdn-plans.json
$PY -B generate.py ../../examples/gdn_prefill.py ../../out/gdn-plans.json ../../out/gdn_prefill_kernel.py --rank 1 --tokens 960
$PY -B lag.py ../../examples/kda_prefill.py --out ../../out/lag-kda.json
$PY -B ring.py ../../examples/fa_decode.py --out ../../out/ring-fa_decode.json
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
| `HEXAGON_ENV` | Hexagon SDK and Android NDK root (`hexagon/6.7.0.0/...`, `android/ndk/...`): compile, simulator and device builds | `~/hexagon-env` |
| `HEXAGON_TOOLS_BIN` | Hexagon tools `bin` directory, instead of the one under `HEXAGON_ENV` | from `HEXAGON_ENV` |
| `HEXAGON_OBJDUMP` | `tw_gen/spill.py` | `hexagon-llvm-objdump` of the tools under `HEXAGON_ENV` |
| `HEXAGON_TREE` | Hexagon runtime library sources (`library/self`) and probe tools: compile and device builds | `../hexagon` |
| `TW_RESULTS` | measurement kits of the simulator and device runs (runner, replay programs, calibration packages) | `../hexagon-build/results` |
| `TW_CALIB_KIT` | `calib/fit.py` when refitting `calib-H.json` from device measurements | `calib/` |

`tw_gen/build_block.sh` lists its own variables (defaults: the kits under `TW_RESULTS`).

## Status

Research code. Everything in the quick start runs on a host. Steps that
compile for the device, run the Hexagon simulator or measure on a device need
the Hexagon SDK, the runtime library sources, the measurement kits and a
device, which are not part of this repository:

- `tw_gen/build_block.sh`, `tw_gen/spill.py`, `tw_gen/bench*.py`, `tw_derive/bench_derived.py` (device block programs)
- `tw_llm/outer/test_small.py`, `test_order.py`, `test_masks.py`, `test_names.py`, `test_large.sh`, `tw_llm/codegen/*build_check.sh` (simulator)
- `tw_llm/single/` (single-block pricing on a device; `selftest.py` replays a session with mocks, from a package built by `pack.py`)
- the compile and simulator stages of `tw_llm/pipeline.py`
