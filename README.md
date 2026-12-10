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
