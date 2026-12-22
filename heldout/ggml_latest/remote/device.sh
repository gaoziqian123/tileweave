#!/bin/bash
# dev-ggml-latest-baseline-20261210 device session on V2546A (runs on buildhost, detached; ONE devlock session, no compute
# retries).  Lock / preflight / push-with-hash / clock gate / cleanup copied from tileweave/heldout/qfp_full/remote/device.sh
# (12-09 rerun, itself from the audited dev-workload-sweep-core-20261208 device.sh); run functions are for ggml only.
#   usage: device.sh <work> <ses> [lock wait s]          plan = <work>/ses-<ses>/plan.txt (plan.py)
# Plan lines:
#   push <name> | drop <name>                                inputs <work>/in/<name>/*.bin <-> $P/in/<name>
#   gate <ms> <tag> <pkg> <exe> <op> <name> <dims> [extra]   timing process under the concurrent clock poll + gate
#   t <tag> <pkg> <exe> <op> <name> <dims> [extra]           timing process: warmup 3 + 20 samples
#   c <tag> <pkg> <exe> <op> <name> <dims> <kind> [extra]    correctness: warmup 0 + 1 sample, output pulled + FP64 check
#   u <tag> <pkg> <exe> <op> <name> <dims>                   support probe (warmup 0 + 1 sample, output not kept)
#   endgate                                                  final clock gate (poll with an idle-free short ggml run)
# Every ggml process: GGML_HEXAGON_NHVX=6 GGML_HEXAGON_PROFILE=1 (as the 12-08 / 12-09 ggml columns).
# Clock criterion (user-approved 2026-12-08, ramp50 amendment): every poll sample at core 2112 MHz must read HMX
# 1785.6 MHz, except one <= 50 ms HMX power-up ramp before the first healthy sample (logged only).  A failed gate or a
# hang stops the session.  Device access: no adb forward created/removed, no adb server (re)start, no logcat -c, only
# serial ${DEVICE_SERIAL}.
set -u
W=${1:?work}; SES=${2:?ses}; LOCKW=${3:-1500}
S=$W/ses-$SES; L=$S/logs; PUL=$S/pulled; RES=$S/res
ADBB=${REMOTE_HOME}/env/android/platform-tools/adb
SER=${DEVICE_SERIAL}
P=/data/local/tmp/ggml-latest-zg-$SES
RUNNERS="compiler_run ggml_op_bench ggml_native_op_shapes"
mkdir -p $L $PUL $RES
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
CKP=()
ckwait(){ while :; do local a=(); for p in "${CKP[@]}"; do kill -0 $p 2>/dev/null && a+=($p); done; CKP=("${a[@]}"); [ ${#CKP[@]} -lt $1 ] && break; sleep 1; done; }
finish(){
  if [ $DEPLOYED -eq 1 ]; then
    if [ -z "$($ADB shell "pidof $RUNNERS" < /dev/null | tr -d '\r')" ]; then
      $ADB shell "rm -rf $P; ls -d $P 2>&1" > $L/cleanup.txt 2>&1 < /dev/null; log "device dir removed: $(cat $L/cleanup.txt | tr '\n' ' ')"
    else log "runner alive; device dir kept"; fi
  fi
  log "lock releasing"; echo release >&3; exec 3>&-; wait $LOCKPID; log "lock RELEASED rc=$?"; rm -f $S/lockfifo
  ckwait 1; log "checks finished"; }
trap finish EXIT
FOREIGN='kda_|mamba2_|dsa_|diff_gen|compiler_run|gemm_packed|qnn-|llama|ggml_|genie|snpe|hmlir|mlir'
$ADB shell "getprop ro.product.model; date; cat /proc/uptime; df -k /data | tail -1; dumpsys battery | grep -E 'level|temperature'; ps -A -o PID,USER,STIME,NAME | grep -iE '$FOREIGN'" 2>&1 < /dev/null | tr -d '\r' > $L/preflight.txt
grep -q -iE "$FOREIGN" $L/preflight.txt && { log "foreign runner present; abort: $(grep -iE "$FOREIGN" $L/preflight.txt | tr '\n' ' ')"; done_marker FOREIGN; exit 11; }
FREE_KB=$(grep -E '^/dev/block' $L/preflight.txt | tail -1 | awk '{print $4}'); FREE_KB=${FREE_KB:-0}
log "space: free $FREE_KB KiB on /data (peak use < 1.5 GB)"
[ "$FREE_KB" -gt 3000000 ] || { log "not enough free space on /data; abort"; done_marker NOSPACE; exit 12; }
$ADB shell "test ! -e $P && mkdir -p $P/in $P/out $P/cp && echo MKDIR_OK" > $L/mkdir.txt 2>&1 < /dev/null
grep -q MKDIR_OK $L/mkdir.txt || { log "mkdir failed (dir exists?)"; done_marker MKDIRFAIL; exit 8; }
DEPLOYED=1
GENV="LD_LIBRARY_PATH=/vendor/lib64:/system/lib64"
thermal(){ $ADB shell "date; for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type 2>/dev/null); case \"\$t\" in *nsp*|*cdsp*|*hmx*|*hvx*|*skin*|*battery*) echo \"\$t \$(cat \$z/temp 2>/dev/null)\";; esac; done | sort | head -60" > $L/thermal-$1.txt 2>&1 < /dev/null; }
thermal start
pushchk(){ # local devpath sha
  $ADB push $1 $P/$2 >> $L/push.log 2>&1 < /dev/null
  local x=$($ADB shell "sha256sum $P/$2" < /dev/null | tr -d '\r' | cut -d' ' -f1)
  echo "$3  $2  device=$x" >> $L/device-sha256.txt
  [ "$x" = "$3" ] || { log "DEVICE HASH MISMATCH $2"; return 1; }; return 0; }
pushpkg(){ # localdir shafile devdir files...
  local d=$1 s=$2 dv=$3; shift 3; $ADB shell "rm -rf $P/$dv; mkdir -p $P/$dv" < /dev/null
  for f in "$@"; do pushchk $d/$f $dv/$f $(grep "  $f\$" $s | cut -d' ' -f1) || return 1; done
  $ADB shell "chmod 755 $P/$dv/compiler_run $P/$dv/ggml_op_bench $P/$dv/ggml_native_op_shapes 2>/dev/null" < /dev/null; return 0; }
STOP=0
hang(){ log "HANG $1"; STOP=1; }
pushpkg $W/pkg-new $W/pkg-new.sha256 new ggml_op_bench libggml-htp-v81.so || STOP=1
pushpkg $W/pkg-old $W/pkg-old.sha256 old ggml_native_op_shapes ggml_op_bench libggml-htp-v81.so || STOP=1
pushpkg $W/tool/pkg-cp $W/tool/pkg-cp.sha256 cp compiler_run libcompiler-run-v79.so || STOP=1
pushchk $W/tool/remote/cpwith.sh cpwith.sh $(sha256sum $W/tool/remote/cpwith.sh | cut -d' ' -f1) || STOP=1
GG="GGML_HEXAGON_NHVX=6 GGML_HEXAGON_PROFILE=1"
gcmd(){ # pkg exe op name dims tag warm samples extra -> device command (cd + env + run)
  echo "cd $P/$1 && $GENV ADSP_LIBRARY_PATH=$P/$1 $GG ./$2 $3 $P/in/$4 $P/out --dims $5 --tag $6 --warmup $7 --samples $8 $9"; }
summ(){ grep -E 'EXIT=|^RESULT|^SUPPORTS_OP|^KERNEL|WORK_EXIT' $1 | tr '\r\n' '  ' | cut -c1-520; }
trun(){ # tag pkg exe op name dims extra
  local n=$1; [ $STOP -eq 1 ] && return 1
  timeout 900 $ADB shell "$(gcmd $2 $3 $4 $5 $6 $n 3 20 "${7:-}"); echo EXIT=\$?; sha256sum $P/out/$4.$n.out.bin | sed s/^/OUTSHA\ /; rm -f $P/out/$4.$n.out.bin" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; local rc=$?
  log "done $n rc=$rc $(summ $L/$n.stdout) $(grep OUTSHA $L/$n.stdout | awk '{print substr($2,1,8)}')"
  [ $rc -eq 124 ] && { hang $n; return 1; }; return 0; }
grun(){ # ms tag pkg exe op name dims extra   (timing process under the concurrent clock poll)
  local ms=$1 n=$2; [ $STOP -eq 1 ] && return 1
  # 2026-12-11: a gap_clockpoll FastRPC call longer than ~9.8 s returns an RPC error (rc=-2147482611, no pair table;
  # seen at 15000 ms).  Cap the poll window at 8000 ms (the length of all gates that worked); criterion unchanged.
  [ "$ms" -gt 8000 ] && { log "gate $n: poll window $ms ms capped to 8000 ms (FastRPC call limit ~9.8 s)"; ms=8000; }
  timeout 900 $ADB shell "sh $P/cpwith.sh $P $ms 1000 $P/out/$n.cp.txt $P/$3 env $GENV ADSP_LIBRARY_PATH=$P/$3 $GG ./$4 $5 $P/in/$6 $P/out --dims $7 --tag $n --warmup 3 --samples 20 ${8:-}; rm -rf $P/out/$n.* $P/out/$5.$n.out.bin" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; local rc=$?
  log "done $n rc=$rc $(summ $L/$n.stdout) $(grep -E 'CP_EXIT' $L/$n.stdout | tr -d '\r')"
  [ $rc -eq 124 ] && { hang $n; return 1; }
  # 2026-12-11 amendment: the clock sampler itself can fail (g-kda_T2048: gap_clockpoll rc!=0, 0 pairs, CP_EXIT=4, no
  # sample lines).  Zero samples is a sampler failure, not evidence of a healthy or unhealthy clock: keep the failed
  # attempt as <tag>.try1.*, rerun the gate process ONCE under the same tag.  Criterion for samples unchanged.
  local all0=$(grep -c 'gap_clock core_hz' $L/$n.stdout)
  if [ "$all0" -eq 0 ] && [ -z "${GRETRY:-}" ]; then
    log "clock sampler produced 0 sample lines for $n ($(grep -E 'gap_clockpoll|CP_EXIT' $L/$n.stdout | tr -d '\r' | tr '\n' ' ')); retrying the gate run once"
    cp $L/$n.stdout $L/$n.try1.stdout; cp $L/$n.stderr $L/$n.try1.stderr
    GRETRY=1 grun "$@"; local r=$?; return $r
  fi
  clock_gate $n; return 0; }
crun(){ # tag pkg exe op name dims kind extra
  local n=$1; [ $STOP -eq 1 ] && return 1
  timeout 900 $ADB shell "$(gcmd $2 $3 $4 $5 $6 $n 0 1 "${8:-}"); echo EXIT=\$?" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; local rc=$?
  $ADB pull $P/out/$4.$n.out.bin $PUL/$n.out.bin >> $L/pull.log 2>&1 < /dev/null
  $ADB shell "rm -f $P/out/$4.$n.out.bin" < /dev/null
  log "done $n rc=$rc $(summ $L/$n.stdout)"
  [ $rc -eq 124 ] && { hang $n; return 1; }
  ckwait 2
  ( nice -n 10 python3 -B $W/tool/mkin.py check $4 $6 $7 $W/in/$5 $PUL/$n.out.bin $RES/$n.json > $L/$n.check.log 2>&1; sha256sum $PUL/$n.out.bin >> $L/pulled-sha256.txt; rm -f $PUL/$n.out.bin ) & CKP+=($!)
  return 0; }
urun(){ # tag pkg exe op name dims
  local n=$1; [ $STOP -eq 1 ] && return 1
  timeout 600 $ADB shell "$(gcmd $2 $3 $4 $5 $6 $n 0 1 ""); echo EXIT=\$?; rm -f $P/out/$4.$n.out.bin" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; local rc=$?
  log "done $n rc=$rc $(summ $L/$n.stdout)"; [ $rc -eq 124 ] && { hang $n; return 1; }; return 0; }
clock_gate(){ # name  (qfp_full device.sh clock_gate, rule ramp50, unchanged)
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
LASTGATE=
while read -r op a b c d e f g h i; do
  [ $STOP -eq 1 ] && break
  case $op in
  push)
    $ADB shell "mkdir -p $P/in/$a" < /dev/null
    for fb in $W/in/$a/*.bin; do pushchk $fb in/$a/$(basename $fb) $(sha256sum $fb | cut -d' ' -f1) || { STOP=1; break; }; done
    log "inputs $a pushed";;
  drop) $ADB shell "rm -rf $P/in/$a" < /dev/null;;
  gate) LASTGATE="$a $b $c $d $e $f $g $h"; grun $a $b $c $d $e $f $g "${h:-}" || true;;
  t) trun $a $b $c $d $e $f "${g:-}" || true;;
  c) crun $a $b $c $d $e $f $g "${h:-}" || true;;
  u) urun $a $b $c $d $e $f || true;;
  endgate)
    if [ -n "$LASTGATE" ]; then set -- $LASTGATE
      $ADB shell "test -d $P/in/$6" < /dev/null || { $ADB shell "mkdir -p $P/in/$6" < /dev/null; for fb in $W/in/$6/*.bin; do pushchk $fb in/$6/$(basename $fb) $(sha256sum $fb | cut -d' ' -f1); done; }
      grun $1 end-$2 $3 $4 $5 $6 $7 "${8:-}"; $ADB shell "rm -rf $P/in/$6" < /dev/null; fi;;
  '') ;;
  *) log "unknown plan line: $op";;
  esac
done < $S/plan.txt
thermal end
$ADB shell "df -k /data | tail -1; date; ls -R $P | head -30" > $L/df-after.txt 2>&1 < /dev/null
log "DONE STOP=$STOP"; done_marker "DONE STOP=$STOP"
