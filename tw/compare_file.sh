#!/bin/sh
# usage: tw/compare_file.sh RESULT_DIR ENTRY HANDWRITTEN_KERNEL.py CASE.json
# For kernels in frozen directories: the handwritten source is copied to RESULT_DIR/handwritten-src and compiled from there.
cd "$(dirname "$0")/.." || exit 1
T=${TILELANG_ROOT:?set TILELANG_ROOT to a tilelang checkout (branch hexagon-backend)}
R=$1; E=$2; H=$3; C=$4
run() { PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$T:$T/3rdparty/tvm/python" TVM_LIBRARY_PATH="$T/build/lib" "$T/.venv/bin/python" -B -m tw.compile_file "$@"; }
rm -rf "$R/c" "$R/handwritten-c"; mkdir -p "$R/handwritten-src"; cp "$H" "$R/handwritten-src/kernel.py"
run "$R/handwritten-src/kernel.py" $E $C "$R/handwritten-c" > "$R/handwritten-compile.log" 2>&1; hrc=$?; echo "exit code $hrc" >> "$R/handwritten-compile.log"; echo "handwritten exit $hrc"
run "$R/kernel.py" $E $C "$R/c" > "$R/compile.log" 2>&1; rc=$?; echo "exit code $rc" >> "$R/compile.log"; echo "generated exit $rc"
if [ $rc -eq 0 ]; then
  if cmp -s "$R/c/generated.c" "$R/handwritten-c/generated.c"; then echo "C IDENTICAL"; else
  echo "C differs: $(diff "$R/handwritten-c/generated.c" "$R/c/generated.c" | grep -c '^[<>]') diff lines; lines $(wc -l < "$R/handwritten-c/generated.c") vs $(wc -l < "$R/c/generated.c")"; fi
  diff "$R/handwritten-c/generated.c" "$R/c/generated.c" > "$R/c-diff.txt"
else grep -v "^  File\|^    " "$R/compile.log" | tail -3 | cut -c1-600; fi
rm -rf "$R/handwritten-src/__pycache__"
