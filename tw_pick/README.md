# Which variant a block uses

One `@block` of an example becomes many programs that compute the same thing (`tw_derive`). Nobody picks one of them by name: `pick.py`
measures them on a phone and writes `tw_kernel/picks/<architecture>.json`; the generators look the block up there (`tw_kernel/choice.py`).

```
python -B tw_pick/pick.py gemm_decode fa_prefill_range --arch v81 --phone <serial>
```

| step | file | what it does |
|---|---|---|
| plan | `whole.py`, `calls.py` | generates the kernel for every shape (`SWEEP`, else `SHAPES`, of the schedule file) and follows its outer code: who calls a block, with which sizes, how often |
| screen | `ops.py`, `weights-<architecture>.json` | before anything is compiled: the operations in the text of every legal variant, times how often its loops turn, and the numbers of the derivation (`tw_derive/screen.py`) give an estimated time; the first 20 of a block are kept |
| build | `bench.py`, `phone.py` | one small program per variant and call: HexTile, then hexagon-clang with the options of the package. The same program in several examples is made and measured once |
| phone | `phone.py`, `runner/` | numbers checked against long-double answers on the operator's normal and stress inputs (`cases.py`; calls without, with some and with only masked values, the same for zero rows; rule: NMSE as in ggml), then timed. A program that takes the DSP process down is noted and the others go on |
| choose | `pick.py` | time of a shape = calls x time of a call; geometric mean over the shapes; the fastest. Within 2 % of it: least memory, then first derived. gcc then runs the C of the chosen one on this machine: writes beside a buffer, two threads at one place, a changed input. If it fails there, the next one |
| together | `pick.py` | the whole kernel of every shape becomes C with the chosen variants. Blocks that do not fit into one function together get variants with less stack; so do blocks that fit, but push a value to DDR, because HexTile then leaves the regions marked `H.outline()` inside one large function |
| final | `final.py` | the whole kernel, with up to three shapes, on the phone (the normal input of the operator is always there for the first of them): the chosen variants and, where that is another set, those with the least stack within 10 % of each block's time; both with the options of the package and with `-disable-handle-qfp` beside them. The fastest that is right on the inputs of the whole kernel (`tw_gen/whole_cases.py`) is taken; within 2 % the first of that list. An added option stands in the record (`package`); a package must be compiled with `choice.options(example, architecture)`: `python tw_kernel/choice.py <example> <architecture>` prints them, `choice.compiled_wrong` checks a command line |

A variant that fails anywhere is out. A block of which nothing is left is an error. All 9 examples on one architecture take about 40 minutes on 16 cores (sum of the steps of several runs).

A record is found by the equations of the block, the architecture, the options of the package and the serial program around it. It holds the
range of the shapes and a fingerprint of all variants with their code. Another formula, another rule that changes one of these variants, or a
shape outside the range: the generators stop and print the command to run. There is no default.

Environment: `TILELANG_ROOT`, `HEXAGON_ENV`, `HEXAGON_TREE` as in the main README; `RPCMEM_LIB` (static `rpcmem` library); `TW_PICK_WORK`
(folder for intermediate results, default `~/.cache/tw-pick`); `TW_PICK_RUN` (a command `<package directory> <serial>` that runs `run.sh` of the
package where the phone hangs; default: this machine); `ADB`.

`pick.py --all` measures every variant; `fit.py` fits the weights of the screen on those rows (`rows-<architecture>.jsonl` in the work folder) and says how well it ranks blocks it has not seen,
beside two other models (the numbers of the derivation alone; the packets of the object file, `static.py`).

Still given by a person: the number of threads, which two blocks run as one (`FUSE`), the loop templates, `STREAM_DEPTH`, the prices of the outer
solver, the options of the package (`BUILD`, `OFF`).
