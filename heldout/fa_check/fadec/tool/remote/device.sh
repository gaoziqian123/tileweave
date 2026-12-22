#!/bin/bash
# dev-fa-realinput-20261210 r4 (fadec) session on V2546A (runs on buildhost, detached; ONE devlock session, no compute retries).
# Copy of tileweave/heldout/fa_dec_gdn_check/tool/remote/device.sh + ops 'perf' (--mode ab, warmup 3 + 20 samples) and
# 'cpgate' (clock poll concurrent with a --mode ab run; clock criterion of dev-unify-lowering-b3 clock_gate, user-approved
# 2026-12-08; on failure no further run is started).
# Derived from tileweave/heldout/fa_check/tool/remote/device.sh (dev-fa-realinput-20261210), itself from
# dev-workload-sweep-core-20261208/scripts/remote/device.sh (same lock handling / foreign-runner check /
# push hash checks / cleanup).  Correctness only: single-shot processes (--mode generated, --mode baseline, ggml
# warmup 0 + 1 sample); no timing is reported, so no clock gate is applied.
# Phone space: binaries of one package + ONE request at a time; every request/output is deleted right after its runs.
#   usage: device.sh <work> <ses> [lock wait s]
# No adb forward created/removed, no adb server restart, no logcat -c; only serial ${DEVICE_SERIAL}; nothing outside $P.
set -u
W=${1:?work}; SES=${2:?ses}; LOCKW=${3:-1500}
S=$W/ses-$SES; L=$S/logs; PUL=$S/pulled
ADBB=${REMOTE_HOME}/env/android/platform-tools/adb
SER=${DEVICE_SERIAL}
P=/data/local/tmp/fa-realinput-zg-$SES
RUNNERS="compiler_run ggml_native_op_shapes"
CUR=
rm -f $S/device.done
log(){ echo "[$(date -Is)] $*" | tee -a $L/driver.log; }
done_marker(){ echo "$1" > $S/device.done; }
PORT=
for p in 5037 5047; do
  st=$(ANDROID_ADB_SERVER_PORT=$p timeout 20 $ADBB -s $SER get-state 2>&1 < /dev/null)
  echo "port $p: $st" >> $L/adb-state.txt
  [ "$st" = device ] && { PORT=$p; break; }
done
[ -n "$PORT" ] || { log "V2546A not found on adb servers 5037/5047: $(tr '\n' ' ' < $L/adb-state.txt)"; done_marker NODEVICE; exit 10; }
export ANDROID_ADB_SERVER_PORT=$PORT
ADB="$ADBB -s $SER"
log "V2546A on adb server $PORT"
rm -f $S/lockfifo; mkfifo $S/lockfifo
log "lock: requesting (wait <= $LOCKW s) through existing forward tcp:18022"
ssh -o BatchMode=yes -o IdentitiesOnly=yes -i ~/.ssh/id_ed25519 -p 18022 u0_a371@127.0.0.1 "~/csm/moe-exp/devlock -w $LOCKW sh -c 'echo READY; read release'" < $S/lockfifo > $L/devlock.out 2> $L/devlock.err &
LOCKPID=$!; exec 3> $S/lockfifo
for i in $(seq 1 $((LOCKW + 60))); do grep -q READY $L/devlock.out 2>/dev/null && break; kill -0 $LOCKPID 2>/dev/null || break; sleep 1; done
if ! grep -q READY $L/devlock.out; then exec 3>&-; wait $LOCKPID; log "lock NOT acquired: $(tr '\n' ' ' < $L/devlock.err | cut -c1-300)"; rm -f $S/lockfifo; done_marker NOLOCK; exit 9; fi
log "lock ACQUIRED"
DEPLOYED=0
finish(){
  if [ $DEPLOYED -eq 1 ]; then
    if [ -z "$($ADB shell "pidof $RUNNERS" < /dev/null | tr -d '\r')" ]; then
      $ADB shell "rm -rf $P; ls -d $P 2>&1" > $L/cleanup.txt 2>&1 < /dev/null; log "device dir removed: $(cat $L/cleanup.txt | tr '\n' ' ')"
    else log "runner alive; device dir kept"; fi
  fi
  log "lock releasing"; echo release >&3; exec 3>&-; wait $LOCKPID; log "lock RELEASED rc=$?"; rm -f $S/lockfifo; }
trap finish EXIT
FOREIGN='kda_|mamba2_|dsa_|diff_gen|compiler_run|gemm_packed|qnn-|llama|ggml_|genie|snpe|hmlir|mlir'
$ADB shell "getprop ro.product.model; date; cat /proc/uptime; df -k /data | tail -1; dumpsys battery | grep -E 'level|temperature'; ps -A -o PID,USER,STIME,NAME | grep -iE '$FOREIGN'" 2>&1 < /dev/null | tr -d '\r' > $L/preflight.txt
grep -q -iE "$FOREIGN" $L/preflight.txt && { log "foreign runner present; abort: $(grep -iE "$FOREIGN" $L/preflight.txt | tr '\n' ' ')"; done_marker FOREIGN; exit 11; }
FREE_KB=$(grep -E '^/dev/block' $L/preflight.txt | tail -1 | awk '{print $4}'); FREE_KB=${FREE_KB:-0}
log "space: free $FREE_KB KiB on /data (need ~1 GB peak incl. margin)"
[ "$FREE_KB" -gt 1500000 ] || { log "not enough free space on /data; abort"; done_marker NOSPACE; exit 12; }
$ADB shell "test ! -e $P && mkdir -p $P/out $P/req $P/gout $P/g && echo MKDIR_OK" > $L/mkdir.txt 2>&1 < /dev/null
grep -q MKDIR_OK $L/mkdir.txt || { log "mkdir failed (dir exists?)"; done_marker MKDIRFAIL; exit 8; }
DEPLOYED=1
GENV="LD_LIBRARY_PATH=/vendor/lib64:/system/lib64"
pushchk(){ # local devpath sha
  $ADB push $1 $P/$2 >> $L/push.log 2>&1 < /dev/null
  local x=$($ADB shell "sha256sum $P/$2" < /dev/null | tr -d '\r' | cut -d' ' -f1)
  echo "$3  $2  device=$x" >> $L/device-sha256.txt
  [ "$x" = "$3" ] || { log "DEVICE HASH MISMATCH $2"; return 1; }; return 0; }
STOP=0
for f in ggml_native_op_shapes libggml-htp-v81.so; do pushchk $W/pkg-ggml/$f g/$f $(grep "  $f\$" $W/pkg-ggml.sha256 | cut -d' ' -f1) || STOP=1; done
$ADB shell "chmod 755 $P/g/ggml_native_op_shapes" < /dev/null
if [ -f $W/pkg-cp.sha256 ]; then
  $ADB shell "mkdir -p $P/cp" < /dev/null
  for f in compiler_run libcompiler-run-v79.so; do pushchk $W/pkg-cp/$f cp/$f $(grep "  $f\$" $W/pkg-cp.sha256 | cut -d' ' -f1) || STOP=1; done
  pushchk $W/tool/remote/cpwith.sh cpwith.sh $(sha256sum $W/tool/remote/cpwith.sh | cut -d' ' -f1) || STOP=1
  $ADB shell "chmod 755 $P/cp/compiler_run" < /dev/null
fi
clock_gate(){ # name.  Criterion (user-approved 2026-12-08): every poll sample taken while the core is at 2112 MHz reads
  # HMX 1785.6 MHz and there is at least one; samples with core not at 2112 MHz and HMX not 1785.6 MHz are logged only.
  local f=$L/$1.stdout
  local all=$(grep 'gap_clock core_hz' $f | sed 's/.*count=\([0-9]*\).*/\1/' | paste -sd+ | bc 2>/dev/null)
  local core=$(grep 'gap_clock core_hz=2112000000 ' $f | sed 's/.*count=\([0-9]*\).*/\1/' | paste -sd+ | bc 2>/dev/null)
  local coregood=$(grep 'gap_clock core_hz=2112000000 hmx_hz=1785600000 ' $f | sed 's/.*count=\([0-9]*\).*/\1/' | paste -sd+ | bc 2>/dev/null)
  local tr=$(grep 'gap_clock core_hz' $f | grep -v 'hmx_hz=1785600000 ' | grep -v 'core_hz=2112000000 ' | sed 's/.*count=\([0-9]*\).*/\1/' | paste -sd+ | bc 2>/dev/null)
  all=${all:-0}; core=${core:-0}; coregood=${coregood:-0}; tr=${tr:-0}
  log "clock gate $1: samples $all; core 2112 MHz samples $core, of them HMX 1785.6 MHz $coregood; transient $tr: $(grep 'gap_clock core_hz' $f | grep -v 'hmx_hz=1785600000 ' | grep -v 'core_hz=2112000000 ' | tr -d '\r' | sed 's/gap_clock //' | paste -sd';')"
  if [ "$all" -eq 0 ] || [ "$core" -eq 0 ] || [ "$coregood" -ne "$core" ]; then log "CLOCK NOT HEALTHY (HMX 1785.6 at core 2112 expected) -> stop"; STOP=1; fi; }
CUR=
while read op a b c d e f; do
  [ $STOP -eq 1 ] && break
  if [ "$op" = pkg ]; then
    [ -n "$CUR" ] && $ADB shell "rm -rf $P/p-$CUR" < /dev/null
    CUR=$a; $ADB shell "mkdir -p $P/p-$a" < /dev/null
    for f in compiler_run libcompiler-run-v79.so; do pushchk $W/pkg-$a/$f p-$a/$f $(grep "  $f\$" $W/pkg-$a.sha256 | cut -d' ' -f1) || STOP=1; done
    $ADB shell "chmod 755 $P/p-$a/compiler_run" < /dev/null
    log "package $a deployed"; continue
  fi
  if [ "$op" = perf ]; then   # perf <pkg> <entry> <name>: prepare.py seed-1234 request, --mode ab, warmup 3 + 20 samples each branch
    cfg=$a; e=$b; n=$c; rq=$W/reg/$cfg/package/requests/$e.request
    pushchk $rq req/$n.request $(sha256sum $rq | cut -d' ' -f1) || { STOP=1; break; }
    timeout 900 $ADB shell "cd $P/p-$cfg && $GENV ADSP_LIBRARY_PATH=$P/p-$cfg ./compiler_run $P/req/$n.request $P/out/$n.output --mode ab --samples 20; echo EXIT=\$?" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; rc=$?
    $ADB pull $P/out/$n.timing.json $PUL/$n.timing.json >> $L/pull.log 2>&1 < /dev/null
    $ADB shell "rm -f $P/out/$n.* $P/req/$n.request" < /dev/null
    log "done $n rc=$rc $(grep -E 'EXIT=|generated_median_us' $L/$n.stdout | tr '\r\n' '  ' | cut -c1-200)"
    [ $rc -eq 124 ] && { log "HANG $n"; STOP=1; }
    continue
  fi
  if [ "$op" = cpgate ]; then   # cpgate <name> <entry>: 8 s clock poll in $P/cp concurrent with --mode ab of <entry> in the current package
    n=$a; e=$b; rq=$W/reg/$CUR/package/requests/$e.request
    [ -f $W/pkg-cp.sha256 ] || { log "no clock-poll runner: $n not run, clock criterion NOT applied"; continue; }
    pushchk $rq req/$n.request $(sha256sum $rq | cut -d' ' -f1) || { STOP=1; break; }
    timeout 600 $ADB shell "sh $P/cpwith.sh $P 8000 1000 $P/out/$n.cp.txt $P/p-$CUR env $GENV ADSP_LIBRARY_PATH=$P/p-$CUR ./compiler_run $P/req/$n.request $P/out/$n.output --mode ab --samples 20; rm -rf $P/out/$n.* $P/req/$n.request" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; rc=$?
    log "done $n ($CUR $e) rc=$rc $(grep -E 'WORK_EXIT|CP_EXIT|gap_clock' $L/$n.stdout | tr '\r\n' '  ' | cut -c1-600)"
    [ $rc -eq 124 ] && { log "HANG $n"; STOP=1; break; }
    clock_gate $n; continue
  fi
  # run <pkg> <name> <entry> <self> <ggml> <dims>
  cfg=$a; n=$b; entry=$c; self=$d; gg=$e; dims=$f
  python3 -B $W/tool/remote/session.py mkreq $W $SES $n >> $L/mkreq.log 2>&1 < /dev/null || { log "MKREQ FAIL $n"; STOP=1; break; }
  pushchk $S/req/$n.request req/$n.request $(sha256sum $S/req/$n.request | cut -d' ' -f1) || { STOP=1; break; }
  rm -f $S/req/$n.request
  for br in gen self; do
    [ $br = self ] && [ "$self" != 1 ] && continue
    mode=generated; [ $br = self ] && mode=baseline
    timeout 600 $ADB shell "cd $P/p-$cfg && $GENV ADSP_LIBRARY_PATH=$P/p-$cfg ./compiler_run $P/req/$n.request $P/out/$n.$br.output --mode $mode; echo EXIT=\$?" > $L/$n.$br.stdout 2> $L/$n.$br.stderr < /dev/null; rc=$?
    $ADB pull $P/out/$n.$br.output $PUL/$n.$br.output >> $L/pull.log 2>&1 < /dev/null
    $ADB shell "rm -f $P/out/$n.$br.*" < /dev/null
    log "done $n.$br rc=$rc $(grep -E 'EXIT=|status=' $L/$n.$br.stdout | grep -v runtime_diag | tr '\r\n' '  ' | cut -c1-200)"
    [ $rc -eq 124 ] && { log "HANG $n.$br"; STOP=1; break; }
  done
  $ADB shell "rm -f $P/req/$n.request" < /dev/null
  if [ "$gg" = 1 ] && [ $STOP -eq 0 ]; then
    $ADB shell "mkdir -p $P/gin/$n" < /dev/null
    for fb in $S/gin/$n/*.bin; do r=$(basename $fb); pushchk $fb gin/$n/$r $(sha256sum $fb | cut -d' ' -f1) || STOP=1; done
    timeout 600 $ADB shell "cd $P/g && $GENV ADSP_LIBRARY_PATH=$P/g GGML_HEXAGON_NHVX=6 ./ggml_native_op_shapes $entry $P/gin/$n $P/gout --dims $dims --tag $n --warmup 0 --samples 1; echo EXIT=\$?" > $L/$n.ggml.stdout 2> $L/$n.ggml.stderr < /dev/null; rc=$?
    $ADB pull $P/gout/$entry.$n.out.bin $PUL/$n.ggml.out.bin >> $L/pull.log 2>&1 < /dev/null
    $ADB shell "rm -rf $P/gin/$n $P/gout/$entry.$n.out.bin" < /dev/null
    log "done $n.ggml rc=$rc $(grep -E 'EXIT=|^RESULT|^SUPPORTS_OP' $L/$n.ggml.stdout | tr '\r\n' '  ' | cut -c1-260)"
    [ $rc -eq 124 ] && { log "HANG $n.ggml"; STOP=1; }
  fi
  rm -rf $S/gin/$n
done < $S/plan.txt
$ADB shell "df -k /data | tail -1; date; ls -R $P | head -20" > $L/df-after.txt 2>&1 < /dev/null
log "DONE STOP=$STOP"; done_marker "DONE STOP=$STOP"
