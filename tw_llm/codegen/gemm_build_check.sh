#!/bin/bash
# gemm_build_check.sh <dir with layout_x.py, store_y.py> <new output dir> [<block>]     the GEMM counterpart of build_check.sh, same use: with a block name only that block comes from the directory
# Outer code, compile, three small shapes on the simulator, FP64 reference.  No phone.  Exit 0 = passed; otherwise the last lines are the message for the LLM.
set -u
C=$(cd "$(dirname "$0")" && pwd); P=$(cd "$C/../../.." && pwd); IN=$(cd "$1" && pwd) || exit 2; mkdir "$2" || exit 2; O=$(cd "$2" && pwd); only=${3:-}
TL=${TILELANG_ROOT:-$P/tilelang}; PY="${PYTHON:-$TL/.venv/bin/python} -B"; S=${TW_RESULTS:-$P/hexagon-build/results}/dev-hw-calib-20261215/h3-measure/scripts
T=${HEXAGON_TOOLS_BIN:-${HEXAGON_ENV:-$HOME/hexagon-env}/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin}; L=${HEXAGON_TREE:-$P/hexagon}/library/self
F="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -mhvx-length=128B -fvectorize -G0 -fdata-sections -ffunction-sections -mllvm -enable-xqf-gen=true -O3 -fno-lto -fno-strict-aliasing -ffp-contract=off -DSELF_HMX_SLOTS=32 -I$L -I$L/include -w"
W='{ static struct { void *f; unsigned long long c; } w[64]; unsigned q = 0; while (w[q].f \&\& w[q].f != (void *)f) ++q; w[q].f = (void *)f; unsigned long long t0 = hexagon_sim_read_pcycles(); f(n, i, a); w[q].c += hexagon_sim_read_pcycles() - t0; printf("C %lx %llu\\n", (unsigned long)(uintptr_t)f, w[q].c); tick(); }'
# the queues of the FA replay, with a main() for the three tensors of GEMM
{ echo "#include <hexagon_sim_timer.h>"; sed "/^int main/,\$d; s|{ f(n, i, a); tick(); }|$W|" "$S/replay_num.c"; cat "$C/gemm_replay_main.c"; } > "$O/replay.c"; grep -q read_pcycles "$O/replay.c" || { echo "replay_num.c changed"; exit 2; }
one(){ local c=$1 d=$O/$1; mkdir "$d"; $PY "$C/gemm_case.py" make "$c" "$d/in.request"
  (cd "$TL" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$TL:$TL/3rdparty/tvm/python TVM_LIBRARY_PATH=$TL/build/lib timeout 900 $PY "$C/gemm_case.py" gen "$c" "$IN" "$d" ${only:+$only}) > "$d/gen.log" 2>&1
  case $? in 0) ;; 3) cat "$d/gen.log"; return 1;; *) echo "HexTile 编译失败："; $PY "$C/case.py" error "$d/gen.log" "$d/kernel.map.json"; return 1;; esac
  { $T/hexagon-clang $F -DSELF_HVX_INLINE_PRIMITIVES -DGEN_C="\"$d/gen/generated.c\"" -DSS=1 -c "$O/replay.c" -o "$d/k.o" && $T/hexagon-clang $F -c "$L/hvx/reorder/f16.c" -o "$d/f.o" &&
    $T/hexagon-clang -mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -mhvx-ieee-fp -O3 -I$L/include -c "$S/replay_mma.c" -o "$d/m.o" && $T/hexagon-clang -mv81 "$d/k.o" "$d/f.o" "$d/m.o" -o "$d/sim.elf" -Wl,--gc-sections -lm -lhexagon; } > "$d/cc.log" 2>&1 || { echo "生成的 C 编译失败："; grep -m3 error "$d/cc.log"; return 1; }
  nice timeout 900 $T/hexagon-sim --mv81 --quiet "$d/sim.elf" -- ${MODE:-1} 18 0 "$d/in.request" "$d/out" > "$d/sim.log" 2>&1
  grep -q '^status 0 ' "$d/sim.log" || { echo "运行出错（越界访问、参数不合法或超时）：$(tail -2 "$d/sim.log")"; return 1; }
  $PY "$C/gemm_case.py" judge "$c" "$d/in.request" "$d/out"; local r=$?; $T/hexagon-nm "$d/sim.elf" > "$d/symbols"; $PY "$C/case.py" cycles "$d/sim.log" "$d/symbols" "$C/../reference/gemm-cycles-$c.json"; return $r; }
for c in a b c; do one $c > "$O/$c.txt" 2>&1 & done; wait
grep -H . "$O/a.txt" "$O/b.txt" "$O/c.txt" | sed "s|^$O/\(.\).txt:|形状 \1：|" | awk '!seen[substr($0, 5)]++ || /OK/'
[ "$(cat "$O/a.txt" "$O/b.txt" "$O/c.txt" | grep -c '^OK NMSE')" = 3 ] && echo PASS || { echo FAIL; exit 1; }
