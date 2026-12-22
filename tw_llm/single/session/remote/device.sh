#!/bin/bash
# tw_llm/single device session (runs on buildhost, detached, ONE devlock session).  Copy of dev-hw-calib-20261215/tool/remote/device.sh with another device directory,
# the points of the clock check from tool/gate.txt, and a time cap of 300 s:
# identity, lock, foreign-process, battery, space, hash and clock-gate (rule ramp50) parts are the same text; only the plan lines are new.
#   usage: device.sh <work> <ses> [lock wait s]      plan = <work>/ses-<ses>/plan.txt
#     gate <name>                 clock poll (pkg-cp, no power vote) while a short calibration run keeps the engines busy
#     cal <name> <samples> <seed> one cal_run process over all points, order shuffled by the seed -> pulled/<name>.jsonl
#     calx <name> <samples> <ids> [seed] the same for a list of points
# No adb forward created or removed, no adb server start, no logcat -c, only serial ${DEVICE_SERIAL}.  No new plan line later than CAP_S after the lock.
set -u
W=${1:?work}; SES=${2:?ses}; LOCKW=${3:-1500}
S=$W/ses-$SES; L=$S/logs; PUL=$S/pulled
ADBB=${ADBB:-${REMOTE_HOME}/env/android/platform-tools/adb}
SER=${DEVICE_SERIAL}
ADEV=${ADEV:-$SER}
P=/data/local/tmp/sbt-tw-$SES
RUNNERS="compiler_run cal_run"
mkdir -p $L $PUL; rm -f $S/device.done
log(){ echo "[$(date -Is)] $*" | tee -a $L/driver.log; }
done_marker(){ echo "$1" > $S/device.done; }
PORT=
for p in ${ADBPORTS:-5038}; do
  st=$(ANDROID_ADB_SERVER_PORT=$p timeout 20 $ADBB -s $ADEV get-state 2>&1 < /dev/null)
  echo "port $p: $st" >> $L/adb-state.txt
  [ "$st" = device ] && { PORT=$p; break; }
done
[ -n "$PORT" ] || { log "v81 phone not found on adb server ${ADBPORTS:-5038}: $(tr '\n' ' ' < $L/adb-state.txt)"; done_marker NODEVICE; exit 10; }
export ANDROID_ADB_SERVER_PORT=$PORT
ADB="$ADBB -s $ADEV"
idser=$($ADB shell getprop ro.serialno < /dev/null | tr -d '\r')
[ "$idser" = "$SER" ] || { log "identity mismatch: $ADEV reports serial '$idser' (want $SER)"; done_marker NODEVICE; exit 10; }
log "v81 phone on adb server $PORT"
rm -f $S/lockfifo; mkfifo $S/lockfifo
log "lock: requesting (wait <= $LOCKW s) through existing forward tcp:18022"
ssh -o BatchMode=yes -o IdentitiesOnly=yes -i ~/.ssh/id_ed25519 -p 18022 ${PHONE_USER}@127.0.0.1 "~/csm/moe-exp/devlock -w $LOCKW sh -c 'echo READY; read release'" < $S/lockfifo > $L/devlock.out 2> $L/devlock.err &
LOCKPID=$!; exec 3> $S/lockfifo
for i in $(seq 1 $((LOCKW + 60))); do grep -q READY $L/devlock.out 2>/dev/null && break; kill -0 $LOCKPID 2>/dev/null || break; sleep 1; done
if ! grep -q READY $L/devlock.out; then exec 3>&-; wait $LOCKPID; log "lock NOT acquired: $(tr '\n' ' ' < $L/devlock.err | cut -c1-300)"; rm -f $S/lockfifo; done_marker NOLOCK; exit 9; fi
log "lock ACQUIRED"
T0=$(date +%s); CAP_S=${CAP_S:-300}
DEPLOYED=0
finish(){
  if [ $DEPLOYED -eq 1 ]; then
    if [ -z "$($ADB shell "pidof $RUNNERS" < /dev/null | tr -d '\r')" ]; then
      $ADB shell "rm -rf $P; ls -d $P 2>&1" > $L/cleanup.txt 2>&1 < /dev/null; log "device dir removed: $(cat $L/cleanup.txt | tr '\n' ' ')"
    else log "runner alive; device dir kept"; fi
  fi
  log "lock releasing"; echo release >&3; exec 3>&-; wait $LOCKPID; log "lock RELEASED rc=$?"; rm -f $S/lockfifo
  }
trap finish EXIT
FOREIGN='kda_|mamba2_|dsa_|diff_gen|compiler_run|gemm_packed|cal_run|qnn-|llama|ggml_|genie|snpe|hmlir|mlir'
$ADB shell "getprop ro.product.model; date; cat /proc/uptime; df -k /data | tail -1; dumpsys battery | grep -E 'level|temperature'; ps -A -o PID,USER,STIME,NAME | grep -iE '$FOREIGN'" 2>&1 < /dev/null | tr -d '\r' > $L/preflight.txt
grep -q -iE "$FOREIGN" $L/preflight.txt && { log "foreign runner present; abort: $(grep -iE "$FOREIGN" $L/preflight.txt | tr '\n' ' ')"; done_marker FOREIGN; exit 11; }
BAT0=$(grep -m1 -E '^ *level:' $L/preflight.txt | awk '{print $2}'); BAT0=${BAT0:-0}
log "battery: start level $BAT0 %"
[ "$BAT0" -ge 20 ] || { log "battery level $BAT0 % below 20 %; abort"; done_marker LOWBAT; exit 13; }
[ "$BAT0" -ge "${BATFLOOR:-0}" ] || { log "battery level $BAT0 % below floor ${BATFLOOR} %; abort"; done_marker LOWBAT; exit 13; }
batlvl(){ $ADB shell "dumpsys battery | grep -m1 -E '^ *level:'" < /dev/null | tr -d '\r' | awk '{print $2}'; }
FREE_KB=$(grep -E '^/dev/block' $L/preflight.txt | tail -1 | awk '{print $4}'); FREE_KB=${FREE_KB:-0}
log "space: free $FREE_KB KiB on /data (peak use < 1 GB)"
[ "$FREE_KB" -gt 2000000 ] || { log "not enough free space on /data; abort"; done_marker NOSPACE; exit 12; }
$ADB shell "test ! -e $P && mkdir -p $P/out $P/cp $P/cal && echo MKDIR_OK" > $L/mkdir.txt 2>&1 < /dev/null
grep -q MKDIR_OK $L/mkdir.txt || { log "mkdir failed (dir exists?)"; done_marker MKDIRFAIL; exit 8; }
DEPLOYED=1
GENV="LD_LIBRARY_PATH=/vendor/lib64:/system/lib64"
thermal(){ $ADB shell "date; for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type 2>/dev/null); case \"\$t\" in *nsp*|*cdsp*|*hmx*|*hvx*|*skin*|*battery*) echo \"\$t \$(cat \$z/temp 2>/dev/null)\";; esac; done | sort | head -60" > $L/thermal-$1.txt 2>&1 < /dev/null; }
thermal start
nspmax(){ $ADB shell "for z in /sys/class/thermal/thermal_zone*; do case \$(cat \$z/type 2>/dev/null) in nsp*) cat \$z/temp 2>/dev/null;; esac; done" < /dev/null | tr -d '\r' | grep -E '^[0-9]+$' | sort -n | tail -1 | awk '{printf "%d", $1/1000}'; }
pushchk(){ # local devpath sha
  $ADB push $1 $P/$2 >> $L/push.log 2>&1 < /dev/null
  local x=$($ADB shell "sha256sum $P/$2" < /dev/null | tr -d '\r' | cut -d' ' -f1)
  echo "$3  $2  device=$x" >> $L/device-sha256.txt
  [ "$x" = "$3" ] || { log "DEVICE HASH MISMATCH $2"; return 1; }; return 0; }
STOP=0
hang(){ log "HANG $1"; STOP=1; }
for f in compiler_run libcompiler-run-v79.so; do pushchk $W/tool/pkg-cp/$f cp/$f $(grep "  $f\$" $W/tool/pkg-cp.sha256 | cut -d' ' -f1) || STOP=1; done
for f in cal_run libcal-skel.so; do pushchk $W/pkg/$f cal/$f $(grep "  $f\$" $W/pkg.sha256 | cut -d' ' -f1) || STOP=1; done
pushchk $W/tool/remote/cpwith.sh cpwith.sh $(sha256sum $W/tool/remote/cpwith.sh | cut -d' ' -f1) || STOP=1
$ADB shell "chmod 755 $P/cp/compiler_run $P/cal/cal_run" < /dev/null
cal_one(){ # name args...
  local n=$1 t0=$(date +%s) tp=$(nspmax); shift; [ $STOP -eq 1 ] && return 1
  timeout ${CAL_T:-60} $ADB shell "cd $P/cal && $GENV ADSP_LIBRARY_PATH=$P/cal ./cal_run $P/out/$n.jsonl $*; echo EXIT=\$?" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; local rc=$?
  $ADB exec-out cat $P/out/$n.jsonl > $PUL/$n.jsonl 2>> $L/pull.err < /dev/null; $ADB shell "rm -f $P/out/$n.jsonl" < /dev/null
  log "done $n rc=$rc $(grep -E 'EXIT=|cal_settle|cal_done|cal_point|cal_busy' $L/$n.stdout | tr '\r\n' '  ' | cut -c1-420) lines=$(wc -l < $PUL/$n.jsonl) $(( $(date +%s) - t0 ))s nsp_pre=${tp:-?}C"
  [ $rc -eq 124 ] && { hang $n; return 1; }
  grep -q 'cal_settle rc=0 ok=1' $L/$n.stdout || { log "CLOCK NOT HEALTHY in $n (no settled 1785.6 MHz) -> stop"; STOP=1; return 1; }
  grep -q 'EXIT=0' $L/$n.stdout || log "FAIL $n: see its stdout"; return 0; }
GATE_IDS=$(cat $W/tool/gate.txt)
gate_run(){ # name
  timeout 120 $ADB shell "sh $P/cpwith.sh $P 8000 1000 $P/out/$1.cp.txt $P/cal env $GENV ADSP_LIBRARY_PATH=$P/cal ./cal_run $P/out/$1.jsonl --samples 60 --target 3000 --ids $GATE_IDS; rm -f $P/out/$1.*" > $L/$1.stdout 2> $L/$1.stderr < /dev/null; local rc=$?
  log "done $1 rc=$rc $(grep -E 'WORK_EXIT|CP_EXIT|gap_clock' $L/$1.stdout | tr '\r\n' '  ' | cut -c1-600)"; [ $rc -eq 124 ] && { hang $1; return 1; }; return 0; }
batlvl(){ $ADB shell "dumpsys battery | grep -m1 -E '^ *level:'" < /dev/null | tr -d '\r' | awk '{print $2}'; }
clock_gate(){ # name  (dev-workload-sweep-core-20261208 device.sh clock_gate, rule ramp50)
  local f=$L/$1.stdout; [ -f $f ] || return 0
  local all=$(grep 'gap_clock core_hz' $f | sed 's/.*count=\([0-9]*\).*/\1/' | paste -sd+ | bc 2>/dev/null)
  local core=$(grep 'gap_clock core_hz=2112000000 ' $f | sed 's/.*count=\([0-9]*\).*/\1/' | paste -sd+ | bc 2>/dev/null)
  local coregood=$(grep 'gap_clock core_hz=2112000000 hmx_hz=1785600000 ' $f | sed 's/.*count=\([0-9]*\).*/\1/' | paste -sd+ | bc 2>/dev/null)
  local tr=$(grep 'gap_clock core_hz' $f | grep -v 'hmx_hz=1785600000 ' | grep -v 'core_hz=2112000000 ' | sed 's/.*count=\([0-9]*\).*/\1/' | paste -sd+ | bc 2>/dev/null)
  all=${all:-0}; core=${core:-0}; coregood=${coregood:-0}; tr=${tr:-0}
  log "clock gate $1: samples $all; core 2112 MHz samples $core, of them HMX 1785.6 MHz $coregood; transient samples (core not 2112, HMX not 1785.6) $tr: $(grep 'gap_clock core_hz' $f | grep -v 'hmx_hz=1785600000 ' | grep -v 'core_hz=2112000000 ' | tr -d '\r' | sed 's/gap_clock //' | paste -sd';')"
  if [ "$all" -gt 0 ] && [ "$core" -gt 0 ] && [ "$coregood" -ne "$core" ]; then
    local bad=$(grep 'gap_clock core_hz=2112000000 ' $f | grep -v 'hmx_hz=1785600000 ' | tr -d '\r')
    local nb=$(echo "$bad" | grep -c gap_clock)
    local bf=$(echo "$bad" | sed -n 's/.*first_ms=\([0-9]*\).*/\1/p' | head -1) bl=$(echo "$bad" | sed -n 's/.*last_ms=\([0-9]*\).*/\1/p' | head -1)
    local bc=$(echo "$bad" | sed -n 's/.*count=\([0-9]*\).*/\1/p' | head -1) bh=$(echo "$bad" | sed -n 's/.*hmx_hz=\([0-9]*\).*/\1/p' | head -1)
    local gf=$(grep 'gap_clock core_hz=2112000000 hmx_hz=1785600000 ' $f | sed -n 's/.*first_ms=\([0-9]*\).*/\1/p' | head -1)
    if [ "$nb" -eq 1 ] && [ -n "$bf" ] && [ -n "$bl" ] && [ -n "$gf" ] && [ "$bh" -lt 1785600000 ] && [ $((bl - bf)) -le 50 ] && [ "$bl" -lt "$gf" ] \
       && [ $((bc * 10)) -ge $(((bl - bf + 1) * 8)) ] && [ "$coregood" -gt 0 ]; then
      log "clock gate $1: HMX POWER-UP RAMP logged, not a trigger (rule ramp50): $bc samples core 2112 / HMX $bh, poll ms $bf..$bl ($((bl - bf + 1)) ms), first healthy sample at ms $gf, healthy samples $coregood"
      return 0
    fi
  fi
  if [ "$all" -eq 0 ] || [ "$core" -eq 0 ] || [ "$coregood" -ne "$core" ]; then log "CLOCK NOT HEALTHY (HMX 1785.6 at core 2112 expected; rule ramp50) -> stop"; STOP=1; fi
  return 0; }
while read op a b c d e f; do
  [ $STOP -eq 1 ] && break
  BL=$(batlvl); if [ -n "$BL" ] && [ $((BAT0 - BL)) -gt 5 ]; then log "battery dropped from $BAT0 % to $BL % (> 5 points) -> stop"; STOP=1; break; fi
  if [ $(( $(date +%s) - T0 )) -gt $CAP_S ]; then log "TIME CAP ${CAP_S}s reached before line: $op $a $b -> stop"; STOP=1; break; fi
  case $op in cal|calx) if [ $(( $(date +%s) - T0 + ${CAL_T:-60} )) -gt $((CAP_S + 60)) ]; then log "TIME CAP: $a could end later than $((CAP_S + 60)) s after the lock -> stop"; STOP=1; break; fi;; esac
  case $op in
  gate) gate_run $a; if [ -f $L/$a.stdout ] && ! grep -q "gap_clock core_hz" $L/$a.stdout; then log "clock sampler produced 0 sample lines for $a; retrying the gate run once"; cp $L/$a.stdout $L/$a.try1.stdout; gate_run $a; fi; clock_gate $a;;
  cal) cal_one $a --samples $b --seed $c || true;;
  calx) cal_one $a --samples $b --ids $c ${d:+--seed $d} || true;;
  *) log "unknown plan line: $op"; STOP=1;;
  esac
done < $S/plan.txt
thermal end
log "battery: end level $(batlvl) % (start $BAT0 %)"; log "session time under the lock $(( $(date +%s) - T0 )) s"
$ADB shell "df -k /data | tail -1; date; ls -R $P | head -30" > $L/df-after.txt 2>&1 < /dev/null
log "DONE STOP=$STOP"; done_marker "DONE STOP=$STOP"
