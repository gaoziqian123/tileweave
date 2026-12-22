#!/bin/sh
# usage: tw/regress.sh [save]  -- generated H text of the kernels that already pass must not change
cd "$(dirname "$0")/.." || exit 1
B=tw/tests/baseline; rc=0
for k in gemm_prefill gemm_prefill_packed gemm_pack_weight gemm_decode fa_decode fa_prefill gdn_decode; do
  d=$(mktemp -d)
  python3 -m tw.build generate tw/examples_v1/$k.py --config tw/configs/$k.json --out $d >/dev/null 2>$d/err || { echo "FAIL generate $k: $(tail -1 $d/err)"; rc=1; continue; }
  if [ "$1" = save ]; then mkdir -p $B; cp $d/kernel.py $B/$k.py; elif ! cmp -s $d/kernel.py $B/$k.py; then echo "CHANGED $k"; diff $B/$k.py $d/kernel.py | head -6; rc=1; fi
  rm -rf $d
done
python3 -m tw.tests.test_passes 2>&1 | grep -vc '^ok' | sed 's/^/test_passes non-ok lines: /'
rm -rf tw/__pycache__ tw/tests/__pycache__
[ $rc -eq 0 ] && echo "REGRESS OK"
