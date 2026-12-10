#!/bin/sh
# usage: tw/build_all.sh OUT_ROOT [KERNEL ...]
# Generates every kernel with the one pipeline, compiles the generated and the handwritten version on the host,
# and prints one line per kernel.  compile.log / handwritten-compile.log end with the exit code.
cd "$(dirname "$0")/.." || exit 1
T=${TILELANG_ROOT:?set TILELANG_ROOT to a tilelang checkout (branch hexagon-backend)}
O=$1; shift
ALL="gemm_prefill gemm_prefill_packed gemm_pack_weight gemm_decode fa_decode fa_prefill gdn_decode gdn_prefill kda_prefill mamba2_prefill dsa_indexer"
entry() { case $1 in dsa_indexer) echo dsa_indexer_prefill;; *) echo $1;; esac; }
for k in ${@:-$ALL}; do
  d=$O/$k; mkdir -p "$d"; rm -rf "$d/c" "$d/handwritten-c"
  if ! python3 -m tw.build generate tw/examples/$k.py --config tw/configs/$k.json --out "$d" > "$d/generate.log" 2>&1; then
    echo "$k: generate FAILED: $(tail -1 "$d/generate.log")"; continue; fi
  if [ -f tw/configs/$k.case.json ]; then
    out=$(sh tw/compare_file.sh "$d" $(entry $k) $T/examples/hexagon/$k/kernel.py tw/configs/$k.case.json)
  else
    out=$(sh tw/compare.sh "$d" $k)
  fi
  echo "$k: $(echo "$out" | tr '\n' ';')"
done
rm -rf tw/__pycache__ tw/tests/__pycache__
