#!/bin/sh
# usage: tw/compare.sh RESULT_DIR ENTRY [--set k=v ...]
# Compiles RESULT_DIR/kernel.py and the handwritten ENTRY on the host, keeps both logs, prints the C diff size.
cd "$(dirname "$0")/.." || exit 1
T=${TILELANG_ROOT:?set TILELANG_ROOT to a tilelang checkout (branch hexagon-backend)}
R=$1; E=$2; shift 2
run() { PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$T:$T/3rdparty/tvm/python" TVM_LIBRARY_PATH="$T/build/lib" "$T/.venv/bin/python" -m tw.build "$@"; }
rm -rf "$R/c" "$R/handwritten-c"
run compile --specs-from "$E" --out "$R/handwritten-c" "$@" > "$R/handwritten-compile.log" 2>&1; hrc=$?; echo "exit code $hrc" >> "$R/handwritten-compile.log"; echo "handwritten exit $hrc"
run compile "$R/kernel.py" --entry "$E" --specs-from "$E" --out "$R/c" "$@" > "$R/compile.log" 2>&1; rc=$?; echo "exit code $rc" >> "$R/compile.log"; echo "generated exit $rc"
if [ $rc -eq 0 ]; then
  if cmp -s "$R/c/generated.c" "$R/handwritten-c/generated.c"; then echo "C IDENTICAL"; else
  echo "C differs: $(diff "$R/handwritten-c/generated.c" "$R/c/generated.c" | grep -c '^[<>]') diff lines; lines $(wc -l < "$R/handwritten-c/generated.c") vs $(wc -l < "$R/c/generated.c")"; fi
  diff "$R/handwritten-c/generated.c" "$R/c/generated.c" > "$R/c-diff.txt"
else tail -3 "$R/compile.log"; fi
