#!/bin/bash
# test_large.sh <new output dir>     the plans of the solver for the real shapes: generate, HexTile -> C, C -> object.  Nothing is run, neither simulator nor phone.
set -u
H=$(cd "$(dirname "$0")" && pwd); W=$H/..; TL=$(cd "${TILELANG_ROOT:-$W/../../tilelang}" && pwd); L=${HEXAGON_TREE:-$TL/../hexagon}/library/self; mkdir "$1" || exit 2; O=$(cd "$1" && pwd); PY="${PYTHON:-$TL/.venv/bin/python} -B"
T=${HEXAGON_TOOLS_BIN:-${HEXAGON_ENV:-$HOME/hexagon-env}/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin}
F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -mhvx-length=128B -fvectorize -G0 -fdata-sections -ffunction-sections -mllvm -enable-xqf-gen=true -O3 -fno-lto -fno-strict-aliasing -ffp-contract=off -DSELF_HMX_SLOTS=32 -DSELF_HVX_INLINE_PRIMITIVES -I$L -I$L/include -w"
one(){ local d=$O/$1; mkdir "$d"
  { $PY "$H/generate.py" "$W/$2" "$W/$3" "$W/$4" "$5" "$W/$6" "$d/kernel.py" &&
    (cd "$TL" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$TL:$TL/3rdparty/tvm/python TVM_LIBRARY_PATH=$TL/build/lib $PY "$H/build.py" "$d/kernel.py" "$d/gen") &&
    $T/hexagon-clang $F $7 -c "$d/gen/generated.c" -o "$d/generated.o"; } > "$d/log" 2>&1 && echo "$1: OK $(tail -1 "$d/log")" || { echo "$1: 失败"; tail -5 "$d/log"; }; }
for s in S=256,H=32,KVH=8 S=512,H=16,KVH=8 S=960,H=32,KVH=8 S=1024,H=32,KVH=8; do
  one "fa-$s" ../examples/fa_prefill.py reference/outer/fa_prefill.json runs/fa-1/plan.json $s runs/fill-1/round1 "-mllvm -disable-handle-qfp" & done
for s in M=512,N=2048,K=2048 M=960,N=2048,K=2048; do
  one "gemm-$s" ../examples/gemm_prefill_packed.py reference/outer/gemm_prefill.json runs/gemm-2-after-answers/plan.json $s runs/gemm-fill-1/round2 "" & done
wait
[ "$(ls "$O"/*/generated.o 2>/dev/null | wc -l)" = 6 ]
