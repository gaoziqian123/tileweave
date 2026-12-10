#!/bin/sh
# usage: tw/variants.sh KERNEL OVERLAP_LOOP "PREFETCH_BUFS" OUT_ROOT
# Degraded variants for the cost-model ablation: one switch off at a time; each is generated and compiled on the host.
cd "$(dirname "$0")/.." || exit 1
T=${TILELANG_ROOT:?set TILELANG_ROOT to a tilelang checkout (branch hexagon-backend)}
K=$1; L=$2; P=$3; O=$4
run() { PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$T:$T/3rdparty/tvm/python" TVM_LIBRARY_PATH="$T/build/lib" "$T/.venv/bin/python" -m tw.build "$@"; }
one() { # name, compile-args, generate --set args...
  name=$1; cargs=$2; shift 2
  d=$O/$K-$name; rm -rf "$d"; mkdir -p "$d"
  if python3 -m tw.build generate tw/examples/$K.py --config tw/configs/$K.json --out "$d" "$@" > "$d/generate.log" 2>&1; then
    run compile "$d/kernel.py" --entry $K --specs-from $K --out "$d/c" $cargs > "$d/compile.log" 2>&1; rc=$?
    echo "exit code $rc" >> "$d/compile.log"
    entry=$(awk '/^@H.prim_func/{f=1} f' "$d/kernel.py" | grep -vc '^\s*$')
    # knock-on changes: what else moved besides the switch itself (slots, VTCM bytes, waits)
    side=$(python3 -c "
import json,sys
s=json.load(open('$d/storage.json')); print('vtcm', s['vtcm_bytes'], 'slots', ' '.join(f\"{b['name']}={b['slots']}\" for b in s['buffers'] if b.get('slots',1)>1) or '-')")
    echo "$K $name: generate OK, compile exit $rc, entry lines $entry, C lines $( [ -f "$d/c/generated.c" ] && wc -l < "$d/c/generated.c"), waits $(grep -c 'H.wait_' "$d/kernel.py"), $side"
  else echo "$K $name: generate FAILED: $(tail -1 "$d/generate.log")"; fi
}
one full ""
one threads1 "--set workers=1" --set workers.value=1
one no-pipeline "" --set tiles.$L.overlap=0
one sync-all "" --set sync_all=1
pf=""; for b in $P; do pf="$pf --set prefetch.$b.distance=0"; done
one noprefetch "" $pf
if grep -q 'tail="split"' tw/examples/$K.py; then one nosplit "" --set split_tails=0
else echo "$K nosplit: not applicable (no block declares tail=\"split\")"; fi
