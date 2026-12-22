#!/bin/bash
# local (dev host, Tools 19.0.07, v79): bash run_local.sh <tag> <generated.c> <func> <rows> <kv> <BC> <BR> <mask>
set -u
TB=${PROJECT_ROOT}/hexagon-build/toolchains/6.6.0.0/tools/HEXAGON_Tools/19.0.07/Tools/bin
SRC=${PROJECT_ROOT}/hexagon/library/self
PY=${PROJECT_ROOT}/tilelang/.venv/bin/python
OUT=${SIMOUT:-${PROJECT_ROOT}/hexagon-build/results/dev-fa-realinput-20261210/sim/local}
mkdir -p $OUT; H=$(cd $(dirname $0) && pwd)
tag=$1 gen=$2 fn=$3 rows=$4 kv=$5 BC=$6 BR=$7 mk=$8
cd $OUT
$PY $H/mk.py make in-$tag.bin $rows $kv $BC $BR $mk
F="-m${ARCH:-v79} -mhvx=${ARCH:-v79} -mhvx-length=128B -mhmx -fvectorize -G0 -fdata-sections ${XQF:--mllvm -enable-xqf-gen=true} ${OPT:--O3} ${EXTRA:-} -fno-lto -fno-strict-aliasing -ffp-contract=off -DSELF_HVX_INLINE_PRIMITIVES -DSELF_HMX_SLOTS=32 -I$SRC -I$SRC/include -Wno-unused-variable -Wno-unused-function -Wno-unused-but-set-variable"
$TB/hexagon-clang $F -DGEN_C="\"$gen\"" -DFUNC=$fn -ffunction-sections -c $H/harness.c -o h-$tag.o > cc-$tag.log 2>&1 || { echo "CC FAIL"; tail -5 cc-$tag.log; exit 1; }
$TB/hexagon-clang -m${ARCH:-v79} -O2 h-$tag.o -o h-$tag.elf -Wl,--gc-sections -Wl,--unresolved-symbols=ignore-all -lm > ld-$tag.log 2>&1 || { echo "LD FAIL"; tail -5 ld-$tag.log; exit 1; }
timeout 900 $TB/hexagon-sim -m${ARCH:-v79} h-$tag.elf -- in-$tag.bin out-$tag.bin 2>&1 | grep -E '^ok|status|rror|exception' | head -3
$PY $H/mk.py check in-$tag.bin out-$tag.bin $rows $kv $BC
