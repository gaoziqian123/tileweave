#!/bin/bash
# generate the raw ggml inputs of one input list (lines: <name> <op> <dims> <kind>) into <work>/in/<name>/ (buildhost)
set -u
W=${1:?work}; LST=${2:?list}
cd $W || exit 90
mkdir -p in
while read name op dims kind; do
  [ -z "$name" ] && continue
  [ -f in/$name/inputs.json ] && { echo "have $name"; continue; }
  nice -n 10 python3 -B tool/mkin.py gen $op $dims $kind in/$name || { echo "GEN FAIL $name"; exit 3; }
done < $LST
echo "inputs done: $(ls in | wc -l) sets, $(du -sh in | cut -f1)"
