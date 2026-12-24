#!/bin/bash
# run.sh <serial> [processes per library] [seconds]     run the package beside this file on a phone; whoever shares the phone takes his lock around this script.
# Results: out/<library>-<k>.jsonl + .txt.  Goes on where an earlier run stopped (a library and process with "pick_done" is not run again).  Everything put on the phone is removed.
# environment: ADB (default "adb"), CORE_HZ is not checked here (phone.py judges the clocks that every point reports)
set -u
cd "$(dirname "$0")" || exit 1
S=${1:?serial}; N=${2:-3}; END=$(( $(date +%s) + ${3:-1500} )); A="${ADB:-adb} -s $S"; P=/data/local/tmp/tw-pick-$$-$(date +%s); mkdir -p out
sh_(){ timeout ${T:-60} $A shell "$@" < /dev/null | tr -d '\r'; }
[ "$(sh_ 'getprop ro.serialno')" = "$S" ] || { echo "phone $S not reachable"; exit 3; }
bat(){ sh_ "dumpsys battery | grep -m1 -E '^ *level:'" | grep -o '[0-9]*$'; }
B=$(bat); echo "battery $B"; [ "${B:-0}" -ge 20 ] || { echo "battery below 20 %"; exit 4; }
x=$(sh_ 'ps -A -o NAME' | grep -E '^(llama|test-backend|test-hexagon|compiler_run|gemm_packed|qnn|genie|snpe|ggml|kda_|mamba2_|dsa_|pick_run)' | sort -u | tr '\n' ' '); [ -z "$x" ] || { echo "somebody works on the phone: $x"; exit 5; }
trap 'T=120 sh_ "rm -rf $P"; echo "removed $P, battery $(bat)"' EXIT
sh_ "mkdir -p $P"; timeout 900 $A push pkg/. $P/ > out/push.txt 2>&1 < /dev/null || { echo "push failed"; tail -2 out/push.txt; exit 6; }
timeout 60 $A push pkg.sha256 $P/ > /dev/null 2>&1 < /dev/null
T=200 sh_ "cd $P && sha256sum -c pkg.sha256 | grep -vc OK" | grep -qx 0 || { echo "files differ after the push"; exit 7; }
sh_ "chmod 755 $P/pick_run"; rc=0
for k in $(seq $N); do for l in $(cat pkg/libs.txt); do
  grep -q '^pick_done' out/$l-$k.txt 2>/dev/null && continue
  [ $(date +%s) -lt $END ] || { echo "time is over"; rc=9; break 2; }
  for again in $(seq 40); do                                                 # a program that ends the DSP process (exit 10) or hangs is noted; the others go on in a new process
    timeout 340 $A shell "cd $P && LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 ADSP_LIBRARY_PATH=$P timeout -k 5 300 ./pick_run manifest.txt $l $l-$k.jsonl --seed $k${ARGS:+ $ARGS}; echo EXIT=\$?" < /dev/null 2>&1 | tr -d '\r' > out/$l-$k.txt
    grep -qE '^EXIT=(10|124|137|139|134)$' out/$l-$k.txt || break
    echo "$(date +%T) $l $k started again: $(grep pick_point out/$l-$k.txt | tail -1)"
  done
  timeout 100 $A pull $P/$l-$k.jsonl out/ > /dev/null 2>&1 < /dev/null; echo "$(date +%T) $l $k $(tail -2 out/$l-$k.txt | tr '\n' ' ')"
done; done
exit $rc
