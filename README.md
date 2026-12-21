# TileWeave

TileWeave derives the schedule of a Hexagon NPU kernel from a description of the
operator with serial semantics.

The author writes the operator as a sequence of *blocks* inside tiled loops, as
if every step ran to completion before the next one started. Each block is a
worker on the vector threads, a matrix-engine product, a DMA transfer, or scalar
code on the calling thread. TileWeave builds the dependence graph of the block
instances and emits an ordinary TileLang Hexagon kernel in which the steps
overlap: it places the submissions and waits, chooses the number of slots of
each buffer, and writes the iterations before and after the steady state and
the code for partial tiles.

The output is plain source for the Hexagon extension of TileLang. The TileLang
compiler checks and lowers it like a kernel written by hand; TileWeave adds no
path around the compiler.

## Layout

| Path | Contents |
|---|---|
| `tw/language.py` | the input language (`TW.kernel`, `TW.block`, `TW.fragment`, `TW.tiles`, ...) |
| `tw/parse.py`, `tw/ir.py` | front end and block-level IR |
| `tw/deps.py` | dependence analysis over block instances |
| `tw/schedule.py` | instance offsets, wait placement |
| `tw/storage.py` | slot counts and on-chip memory check |
| `tw/params.py` | block sizes and thread counts |
| `tw/emit.py`, `tw/layout.py` | emission of the kernel and its layouts |
| `tw/build.py` | driver |
| `tw/examples/` | inputs for eleven kernels and one variant (GEMM, FlashAttention, Gated DeltaNet, Kimi Delta Attention, Mamba2 SSD, lightning indexer) |
| `tw/configs/` | per-kernel configuration (block sizes, thread count, prefetch distance) |
| `tw/tests/` | pass tests, constructed inputs that exercise the rules, and the expected output of seven kernels |

## In-block derivation

`tw_derive/` fills the vector blocks themselves without an LLM and without
hand-written rewrite rules. The input is the block's equations and tensor
formats; the variant space of the in-block code (state kept or recomputed,
pass order, rows per bundle, column groups, thread split, 32-bit pairing, lane
broadcast, caller-level hoisting and fusion) is derived from the dependence
graph of the equations, the monoid and identity laws of the operations, and
the index-bit maps (over F2) of the data formats. The Hexagon layer
(`tw_derive/device_hexagon.py`) supplies facts only (register width and count,
format bit maps, stack budget), each with a reason; it holds no rules. The
variants are screened before any compile (register bound, one variant per
identical estimate, Pareto front of the estimated time with a 10% margin, at
most 20), rendered to HexTile code by `tw_gen/gen.py`, checked on the host
against an independent FP64 reference with normal and stress inputs, and the
fastest is picked from device measurements.

![derived in-block lowering](docs/derive-flow-en.png)

| Path | Contents |
|---|---|
| `tw_front/lang.py`, `tw_front/blocks.py` | input frontend: a block as a Python function of equations (parsed, not executed) |
| `tw_gen/problems.py` | the same inputs as data (equations, axes, tensor formats, state) |
| `tw_derive/graph.py` | dependence graph, carried state, independence |
| `tw_derive/facts.py`, `tw_derive/layout.py` | algebraic laws; layouts as bit maps |
| `tw_derive/derive.py`, `tw_derive/caller.py` | variant space; caller-level hoisting, stack check, fusion |
| `tw_derive/screen.py` | screening before compile |
| `tw_gen/gen.py` | renderer to HexTile code |
| `tw_gen/check_host.py`, `tw_derive/hostcheck.py` | host checks (ggml NMSE rule) |

On a Snapdragon 8 Elite (Hexagon v79) the derived picks match the earlier
rule-based generator: whole-kernel time ratio 0.9975 for causal FlashAttention
prefill and 1.0004 for Gated DeltaNet prefill (geometric mean over three
shapes). Host checks need `TILELANG_ROOT`; the block build
(`tw_gen/build_block.sh`) and the object scan (`tw_gen/spill.py`) read the
Hexagon SDK paths from the environment variables listed in those files.

## Use

Generating a kernel needs only Python 3:

```sh
python3 -m tw.build generate tw/examples/gemm_prefill.py \
    --config tw/configs/gemm_prefill.json --out out/gemm_prefill
sh tw/regress.sh          # regenerate seven kernels and compare with tw/tests/baseline
```

`out/gemm_prefill/kernel.py` is the derived kernel. Compiling it to C, and the
scripts that compare derived kernels with hand-scheduled ones
(`tw/build_all.sh`, `tw/compare.sh`, `tw/variants.sh`, `tw/ablate.py`,
`tw/count.py`), need a TileLang checkout with the Hexagon extension; point
`TILELANG_ROOT` at it. The extension is on the `hexagon-backend` branch of
https://github.com/gaoziqian123/tilelang-npu.

## Status

Research code. Generation is self-contained: the examples carry their own
worker bodies. The derived kernels are source for the TileLang Hexagon
extension, so compiling and running them requires the checkout above and the
Hexagon SDK.
