#!/bin/bash
# remote: bash run.sh  -> repro.c at several LIVE counts, -O0 / -O2 / -O2 -mllvm -disable-handle-qfp, hexagon-sim v81
TB=${REMOTE_HOME}/env/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin
SRC=${REMOTE_HOME}/tmp-build/fa-realinput-20261210/src/hexagon/library/self
cd $(dirname $0)
for live in 8 16 24 28 32; do for cfg in "O0:-O0" "O2:-O2" "O2noqfp:-O2 -mllvm -disable-handle-qfp"; do t=${cfg%%:*}; f=${cfg#*:}
  $TB/hexagon-clang -mv81 -mhvx=v81 -mhvx-length=128B -G0 -mllvm -enable-xqf-gen=true $f -fno-strict-aliasing -ffp-contract=off -DSELF_HVX_INLINE_PRIMITIVES -DLIVE=$live -I$SRC -I$SRC/include -w repro.c -o r-$live-$t.elf -lm 2> cc.log || { echo "CC FAIL"; head -5 cc.log; continue; }
  $TB/hexagon-llvm-objdump -d --no-show-raw-insn r-$live-$t.elf | awk '/<kernel>:/,/^$/' > r-$live-$t.dis
  echo "$t $(timeout 300 $TB/hexagon-sim -mv81 r-$live-$t.elf 2>&1 | grep LIVE) mixed_vmpy=$(grep -cE 'qf16 = vmpy\(v[0-9]+\.qf16,v[0-9]+\.hf\)' r-$live-$t.dis) spills=$(grep -cE 'vmem\(r29' r-$live-$t.dis)"
done; done
