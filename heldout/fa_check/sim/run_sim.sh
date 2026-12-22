#!/bin/bash
# remote (buildhost): bash run_sim.sh <case-tag> <generated.c> <func> <rows> <kv> <BC> <BR> <mask>
set -u
TB=${REMOTE_HOME}/env/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin
SRC=${REMOTE_HOME}/tmp-build/fa-realinput-20261210/src/hexagon/library/self
cd $(dirname $0)
tag=$1 gen=$2 fn=$3 rows=$4 kv=$5 BC=$6 BR=$7 mk=$8
python3 mk.py make in-$tag.bin $rows $kv $BC $BR $mk
F="-mv81 -mhvx=v81 -mhvx-length=128B -mhmx -fvectorize -G0 -fdata-sections ${XQF:--mllvm -enable-xqf-gen=true} ${OPT:--O3} ${EXTRA:-} -fno-lto -fno-strict-aliasing -ffp-contract=off -DSELF_HVX_INLINE_PRIMITIVES -DSELF_HMX_SLOTS=32 -I$SRC -I$SRC/include -Wno-unused-variable -Wno-unused-function -Wno-unused-but-set-variable"
$TB/hexagon-clang $F -DGEN_C="\"$gen\"" -DFUNC=$fn -ffunction-sections -c harness.c -o h-$tag.o > cc-$tag.log 2>&1 || { echo "CC FAIL"; tail -5 cc-$tag.log; exit 1; }
$TB/hexagon-clang -mv81 -O2 h-$tag.o -o h-$tag.elf -Wl,--gc-sections -Wl,--unresolved-symbols=ignore-all -lm > ld-$tag.log 2>&1 || { echo "LD FAIL"; tail -5 ld-$tag.log; exit 1; }
timeout 900 $TB/hexagon-sim -mv81 h-$tag.elf -- in-$tag.bin out-$tag.bin 2>&1 | grep -vE '^$|hexagon-sim|Copyright|Simulation|Core|Done|Total|Instr|Packet|Cycle' | head -5
python3 mk.py check in-$tag.bin out-$tag.bin $rows $kv $BC
