# TileWeave

TileWeave derives the schedule of a Hexagon NPU kernel from a description of the
operator with serial semantics.

The author writes the operator as a sequence of *blocks* inside tiled loops, as
if every step ran to completion before the next one started. Each block is a
worker on the vector threads, a matrix-engine product, a DMA transfer, or scalar
code on the calling thread. TileWeave builds the dependence graph of the block
instances, solves for the order, the delays and the buffer slots of the steps,
and emits an ordinary TileLang Hexagon kernel (HexTile) in which the steps
overlap. The code inside a vector block (`@block`) can be derived from the
block's equations and data formats, without an LLM. The rules that do it are
written by hand and general: none of them looks at the name of a block or an
operator. How much of an operator is generated is in "What runs".

The output is plain source for the Hexagon extension of TileLang. The TileLang
compiler checks and lowers it like a kernel written by hand; TileWeave adds no
path around the compiler.

![pipeline](docs/pipeline.png)

## Choose a target

The original Hexagon examples live in [examples/hexagon](examples/hexagon).
[Ascend examples](examples/ascend) share the serial frontend and keep separate
hardware schedules. Use the host dispatcher from this directory to compare
the programs or run the existing builders.

```sh
python3 -B targets.py list
python3 -B targets.py inspect hexagon gdn_decode
python3 -B targets.py inspect ascend gdn_decode
out=$(mktemp -d)
../tilelang/.venv/bin/python -B targets.py build hexagon gemm_decode "$out/h" --shape 0 --arch v81
python3 -B targets.py build ascend gemm_decode "$out/a" --extent 4096 --plan-only
```

See [target modes, matching operators and build options](docs/targets.md).
These commands run on the host. The results and HexTile walkthrough below
describe the original Hexagon workflow. Existing `examples/*.py` paths
still refer to the Hexagon sources.

## Results

Hexagon v81 phone, same session and inputs as ggml-hexagon (llama.cpp `03ab4fa02`); geometric mean over the shapes, above 1 = TileWeave is
faster. The variant of every block and the compiler options are chosen automatically from measurements on the phone.

| Operator | Shapes | vs ggml | Slower than ggml on |
|---|---:|---:|---:|
| KDA prefill | 10 | 4.47x | 0 |
| FA prefill, causal / dense | 9 / 9 | 1.84x / 1.81x | 0 / 0 |
| Mamba2 SSD prefill | 22 | 1.81x | 1 |
| FA decode | 13 | 1.53x | 0 |
| DSA indexer | 17 | 1.35x | 1 |
| GDN decode | 3 | 1.33x | 0 |
| GEMM decode | 9 | 1.12x | 0 |
| GDN prefill | 5 | 1.03x | 0 |
| GEMM prefill (packed weights) | 12 | 0.99x | 7 |

Reports (in Chinese): [performance, every shape and stress inputs](docs/PERFORMANCE.md) · [how formulas become vector code](docs/LOWERING.md) ·
[audit](docs/AUDIT.md)

## Layout

| Path | Contents |
|---|---|
| `examples/hexagon/`, `examples/ascend/` | Serial programs and block definitions for each target |
| `tw_front/` | reads the example files: `lang.py` (blocks), `serial_lang.py` (serial programs) |
| `tw_derive/` | derives the code of a block from its equations: laws, layouts, variant space, screening |
| `tw_gen/` | renders the derived variants to HexTile and checks them on the host against FP64 references |
| `tw_pick/` | chooses the derived variant of every block: plan, screen, host check, phone measurement, record |
| `tw_kernel/steps/` | solvers of the outer schedule, kernel generators, and `schedules/<case>.py`: the tool-side parameters of every example |
| `tw_kernel/` (rest) | FA / GEMM prefill pipeline: checks, solver input, generator (`outer/`), derived blocks (`derived.py`) |
| `tw_opt/`, `tw_cost/`, `tw/`, `calib/` | the joint solver, the cost pipeline, the dependence analysis they use, and the hardware calibration |
| `docs/` | performance report, audit report, how the formulas are lowered (in Chinese) |
| `tests/` | tests, with golden copies in `tests/golden/` |

## Writing an operator

A Hexagon operator has two parts. The example here is [GDN prefill](examples/hexagon/gdn_prefill.py).

1. The serial program: a plain function of loops and block calls in order, as if every block ran to completion before the next one.  A
   call reads its arguments and writes the names it assigns; `prev(x)` is the value of `x` from the chunk before.  There are two loops:
   `each(n)`, one by one, and `steps(length, size)`, piece by piece.  What runs side by side, one after the other or in a pipeline is not
   written; the tools find it from the values that go from turn to turn (`serial_front.py` `loop_kinds`).

```python
@kernel
def gdn_prefill(Q, K, V, gates, betas, S0, S1, output):
    for h in each(32):
        qr, kr = fetch_state(S0)
        sr, state = p_state_pack(qr, kr)
        for c in steps(tokens, 64):
            graw, braw = fetch_gb(gates, betas)
            qr, kr, vr = fetch_qkv(Q, K, V)
            gv, beta, scan, gamma, lam, lamh, k, kp, kc, ktw = p1a(graw, braw, kr)
            kk = mul_kkt(k, ktw)
            ...
            sr, state = p6(lam, su, prev(sr))
        S1 = store_state(sr)
```

2. The formulas of the blocks.  A vector block is a set of equations (`@block`, `tw_front/lang.py`); its code is derived from them and
   the data formats.  A `Vec` is a column, one value per row i, and scales rows; `.T` of it is a row and scales columns.  The inverse of a
   diagonal 32 x 32 piece of I + L, with L = tril(beta (k k^T) decay, -1):

```python
i = rows(32)
j = cols(32)


@block
def gdn_inv(kk: Tile[f16], d: Row[f16], b: Vec[f32]):
    X = inverse(I + tril(b * kk * d, -1)) >> Tile[f16]
```

   A step of the program that is more than one `@block` is a composition of them (`@vector`, or `@main` for the calling thread):
   calls, slices, copies, nothing else.  A DMA transfer (`@transfer`) or a matrix-engine product (`@matrix`) is an operation of that
   engine; its formulas say what it computes and are not derived.

```python
@vector
def p2(kk, decay_a, beta):
    l10 = gdn_l(kk[32:64, 0:32], decay_a[32:64, 0:32], beta[32:64])
    inv = zeros(64, 64)
    inv[0:32, 0:32] = gdn_inv(kk[0:32, 0:32], decay_a[0:32, 0:32], beta[0:32])
    ...


@matrix
def solve_delta(l10, inv, neg, vp, a, qp, state, oi):
    prod = l10 @ inv[0:32, 0:32]
    inv[32:64, 0:32] = neg @ prod
    delta = inv @ vp
    ...
```

   Only formulas and general words are allowed: the functions, loops and formats listed in `tests/test_words.py`, the blocks of the file
   itself, no names of the hardware.

`tests/test_formulas.py` runs all formulas and equations of a file in NumPy, in the order of the serial program, against an independent
float64 reference.

Nothing else is in the file.  The names, order, scratch and padding of the buffers of a generated function are in `BLOCK_ABI` of the tool-side
file.  Which derived variant a block uses is measured, never written by a person: `tw_pick/pick.py` times the variants on a phone and writes
`tw_kernel/picks/<architecture>.json`; the generators look it up there and stop when there is no valid record (`tw_pick/README.md`).  What the tools need beyond the program is tool-side, per example: `tw_kernel/steps/schedules/<case>.py`
(cost model, prices, shapes, on-chip buffers and generator data of the blocks, the structure notes of the FA / GEMM prefill solver).
`tw_kernel/steps/serial_front.py` and `tw_kernel/common.py` read the file
(parsed, not run); `tw_gen/problems.py` collects the `@block` equations of all examples for the derivation.

Which solver reads which example:

| Example | Read by |
|---|---|
| `gdn_prefill.py` | `steps/solve.py`, `steps/generate.py` (step program) |
| `kda_prefill.py`, `mamba2_prefill.py`, `dsa_indexer.py` | `steps/lag.py` (plan), `steps/lag_generate.py` (kernel) |
| `gdn_decode.py`, `gemm_decode.py` | `steps/ring.py` (plan), `steps/ring_generate.py` (kernel) |
| `fa_decode.py` | `steps/ring.py` (block length), `steps/turns.py` (order of the steps), `steps/queue_generate.py` (kernel), `steps/premises.py` (proves what a block relies on) |
| `fa_prefill_range.py`, `gemm_prefill_packed.py` | `pipeline.py`: `records.py` (what a block reads, writes and costs), `derived.py`, `to_solver.py`, `check.py`, `outer/` |
| `gemm_pack_weight.py` | input only: it parses, no block records or cost model exist yet |

All files: the equations of their `@block`s go to `tw_gen/problems.py`.

## What runs

"Derived" = code exists that is generated from the equations of the example.  DMA and matrix-engine blocks are engine operations in every
row.  "Whole kernel" = the serial program, the products, the transfers and the vector blocks all come from the example file.

| Example | Derived | Not derived | Default build of this repository |
|---|---|---|---|
| `gdn_prefill` | every vector block | - | whole kernel |
| `kda_prefill` | every vector block | - | whole kernel |
| `mamba2_prefill` | every vector block | - | whole kernel |
| `dsa_indexer` | every vector block (D a multiple of 64, a head count that is a multiple of 32) | - | whole kernel |
| `fa_decode` | every vector block | - | whole kernel |
| `gdn_decode` | every vector block | - | whole kernel |
| `gemm_decode` | the dot product | - | whole kernel |
| `fa_prefill_range` | every vector block; the search loop around the condition of `find_range` is a loop template written by a person (`tw_kernel/derived.py` SPAN); this is the only program that uses it | - | whole kernel |
| `gemm_prefill_packed` | the two format changes; `fetch_x` runs inside the loop of `layout_x`, that loop is a loop template written by a person (`tw_kernel/derived.py` STREAM); this is the only program that uses it, and a person names the pair to join (`FUSE`): the tool checks that joining is legal, it does not find it | - | whole kernel |
| `gemm_pack_weight` | the format change | - | none (input only) |

## Quick start

Requirements: Python 3.10+ with NumPy, and gcc. The steps that turn HexTile
into C (host checks of the derived blocks, `pipeline.py`)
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

# the formulas of the examples, run in NumPy (about one minute)
$PY -B tests/test_formulas.py

# the joint solver against exhaustive search
$PY -B -m tw_opt.test_random 200 1 out/random.json 8

# the kernel generators on programs that are no operators: outer code on NumPy arrays against the formulas
$PY -B tests/test_outer_kernel.py
$PY -B tests/test_lag_kernel.py
$PY -B tests/test_ring_kernel.py
$PY -B tests/test_queue_kernel.py
# the same for step programs (GDN prefill, a made-up program; about 7 minutes)
$PY -B tests/test_step_kernel.py
# an index of a tensor at a dimension of another length (Y[cols, rows] for Y[M, N]) is refused
$PY -B tests/test_lengths.py
# variants that are only right with an option of hexagon-clang are refused without it (KERNEL build / BUILD of the schedule file)
$PY -B tests/test_build_options.py
# every block of every example has a valid measured record; no record, another formula or a shape outside the range stops the generators
$PY -B tests/test_choice.py

# every variant of the blocks with triangles, inverses, products and one value per row (needs TileLang and gcc)
$PY -B tests/test_high.py

# in-block derivation: frontend, variant space and rendering, host checks (FP64 reference, NMSE rule)
$PY -B tw_front/test_front.py out/front
$PY -B tw_derive/space.py tw_gen out/space softmax gdn_gate gdn_decay       # FA prefill softmax, GDN prefill p3
$PY -B tw_gen/check_host.py softmax out/check-softmax.json out/space/sources.json --only nRb2u1t
$PY -B tw_derive/hostcheck.py tw_gen out/space/sources.json out/hostcheck.json gdn_decay
$PY -B tw_derive/space.py tw_gen out/space-ops kda_r m_x gdn_o5
$PY -c "import json; d = json.load(open('out/space-ops/sources.json'))['kda_r']; open('out/kda_r.py', 'w').write(next(iter(d.values())))"
$PY -B tw_gen/check_ops.py kda_r out/kda_r.py

# outer schedules and whole kernels: GDN prefill, KDA / Mamba2 / DSA (lag), decode operators (ring)
cd tw_kernel/steps
$PY -B solve.py ../../examples/gdn_prefill.py --tokens 960 2048 --out ../../out/gdn-plans.json
$PY -B generate.py ../../examples/gdn_prefill.py ../../out/gdn-plans.json ../../out/gdn_prefill_kernel.py --rank 1 --tokens 960
$PY -B lag.py ../../examples/kda_prefill.py --out ../../out/lag-kda.json
$PY -B lag_generate.py ../../examples/kda_prefill.py ../../out/kda_kernel --shape 4 --arch v81
$PY -B ring_generate.py ../../examples/gemm_decode.py ../../out/gemm_decode_kernel --shape 0 --arch v81
$PY -B queue_generate.py ../../examples/fa_decode.py ../../out/fa_decode_kernel --shape 1 --arch v81
cd ../..

# FA prefill: block records -> code of the blocks -> solver -> HexTile kernel -> C
cd tw_kernel
$PY -B pipeline.py fa_range ../out/pipe-fa_range --load causal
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
| `TILELANG_ROOT` | HexTile -> C: `tw_gen/check_host.py`, `check_ops.py`, `tw_kernel/pipeline.py`, `outer/`, `codegen/` | `../tilelang` next to this repository |
| `HEXAGON_ENV` | Hexagon SDK and Android NDK root (`hexagon/6.7.0.0/...`, `android/ndk/...`): compile, simulator and device builds | `~/hexagon-env` |
| `HEXAGON_TOOLS_BIN` | Hexagon tools `bin` directory, instead of the one under `HEXAGON_ENV` | from `HEXAGON_ENV` |
| `HEXAGON_OBJDUMP` | `tw_gen/spill.py` | `hexagon-llvm-objdump` of the tools under `HEXAGON_ENV` |
| `HEXAGON_TREE` | Hexagon runtime library sources (`library/self`) and probe tools: compile and device builds | `../hexagon` |
| `TW_RESULTS` | measurement kits of the simulator and device runs (runner, replay programs, calibration packages) | `../hexagon-build/results` |
| `TW_CALIB_KIT` | `calib/fit.py` when refitting `calib-H.json` from device measurements | `calib/` |

`tw_pick/README.md` lists the variables of the variant selection.

## Status

Research code. Everything in the quick start runs on a host. Steps that
compile for the device, run the Hexagon simulator or measure on a device need
the Hexagon SDK, the runtime library sources, the measurement kits and a
device, which are not part of this repository:

- `tw_pick/pick.py` from the step `package` on, `tw_gen/spill.py` (device block programs)
- `tw_kernel/outer/test_small.py` (simulator)
- the compile and simulator stages of `tw_kernel/pipeline.py`
