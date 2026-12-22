#!/bin/bash
# build_check.sh <dir with <block>.py> <new output dir> [<block>]     with a block name: only that block from the directory, the others hand-written
# Assemble, compile, run two small shapes on the simulator, compare with the FP64 reference.  About a minute, no phone.  Exit 0 = passed; otherwise the last lines are the message for the LLM.
set -u
C=$(cd "$(dirname "$0")" && pwd); P=$(cd "$C/../../.." && pwd); IN=$(cd "$1" && pwd) || exit 2; mkdir "$2" || exit 2; O=$(cd "$2" && pwd); only=${3:-}
TL=${TILELANG_ROOT:-$P/tilelang}; PY="${PYTHON:-$TL/.venv/bin/python} -B"; R=${TW_RESULTS:-$P/hexagon-build/results}; S=$R/dev-hw-calib-20261215/h3-measure/scripts; GEN=$R/dev-fa-v3-20261210/scripts/gen1.py
T=${HEXAGON_TOOLS_BIN:-${HEXAGON_ENV:-$HOME/hexagon-env}/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin}; L=${HEXAGON_TREE:-$P/hexagon}/library/self
$PY "$C/assemble.py" "$IN" "$O/kernel.py" ${only:+--only $only} || exit 1
# flags of the phone package (the simulator has little VTCM, so scatters are done in software)
F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -mhvx-length=128B -fvectorize -G0 -fdata-sections -ffunction-sections -mllvm -enable-xqf-gen=true -O3 -fno-lto -fno-strict-aliasing -ffp-contract=off -mllvm -disable-handle-qfp -DSELF_HMX_SLOTS=32 -include $S/sw_scatter.h -I$L -I$L/include -w"
# the worker loop of the replay also counts the simulator cycles of every worker function
W='{ static struct { void *f; unsigned long long c; } w[64]; unsigned q = 0; while (w[q].f \&\& w[q].f != (void *)f) ++q; w[q].f = (void *)f; unsigned long long t0 = hexagon_sim_read_pcycles(); f(n, i, a); w[q].c += hexagon_sim_read_pcycles() - t0; printf("C %lx %llu\\n", (unsigned long)(uintptr_t)f, w[q].c); tick(); }'
sed "s|{ f(n, i, a); tick(); }|$W|" "$S/replay_num.c" > "$O/replay.c"; sed -i "1i #include <hexagon_sim_timer.h>" "$O/replay.c"; grep -q read_pcycles "$O/replay.c" || { echo "replay_num.c changed"; exit 2; }
one(){ local c=$1 d=$O/$1 p; mkdir "$d"; mapfile -t p < <($PY "$C/case.py" params "$c"); $PY "$C/case.py" make "$c" "$d/in.request"
  (cd "$TL" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$TL:$TL/3rdparty/tvm/python TVM_LIBRARY_PATH=$TL/build/lib timeout 900 $PY "$GEN" "$O/kernel.py" fa_prefill "${p[0]}" "${p[1]}" "$d/gen") > "$d/gen.log" 2>&1 || { echo "HexTile 编译失败："; $PY "$C/case.py" error "$d/gen.log" "$O/kernel.map.json"; return 1; }
  { $T/hexagon-clang $F -DSELF_HVX_INLINE_PRIMITIVES -DGEN_C="\"$d/gen/fa_prefill/generated.c\"" -DSS=${p[2]} -DHH=${p[3]} -DKH=${p[4]} -c "$O/replay.c" -o "$d/k.o" && $T/hexagon-clang $F -c "$L/hvx/reorder/f16.c" -o "$d/f.o" &&
    $T/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -mhvx-ieee-fp -O3 -I$L/include -c "$S/replay_mma.c" -o "$d/m.o" && $T/hexagon-clang -mv81 "$d/k.o" "$d/f.o" "$d/m.o" -o "$d/sim.elf" -Wl,--gc-sections -lm -lhexagon; } > "$d/cc.log" 2>&1 || { echo "生成的 C 编译失败："; grep -m3 error "$d/cc.log"; return 1; }
  nice timeout 900 $T/hexagon-sim --mv81 --quiet "$d/sim.elf" -- 1 18 0 "$d/in.request" "$d/out" > "$d/sim.log" 2>&1
  grep -q '^status 0 ' "$d/sim.log" || { echo "运行出错（越界访问、参数不合法或超时）：$(tail -2 "$d/sim.log")"; return 1; }
  $PY "$C/case.py" judge "$c" "$d/in.request" "$d/out"; local r=$?; $T/hexagon-nm "$d/sim.elf" > "$d/symbols"; $PY "$C/case.py" cycles "$d/sim.log" "$d/symbols" "$C/../reference/cycles-$c.json"; return $r; }
for c in a b; do one $c > "$O/$c.txt" 2>&1 & done; wait
grep -H . "$O/a.txt" "$O/b.txt" | sed "s|^$O/\(.\).txt:|形状 \1：|" | awk '!seen[substr($0, 5)]++ || /OK/'
[ "$(cat "$O/a.txt" "$O/b.txt" | grep -c '^OK NMSE')" = 2 ] && echo PASS || { echo FAIL; exit 1; }
