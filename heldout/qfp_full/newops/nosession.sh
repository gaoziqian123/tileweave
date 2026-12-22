#!/bin/bash
# dev-qfp-fix-full-rerun-20261210 newops session on V2546A (runs on buildhost, detached; ONE devlock session, no compute retries).
#   usage: nosession.sh <work> <ses> <plan file> [lock wait s]
# Derived from dev-workload-sweep-newops-20261208/remote/session.sh (lock / preflight / probe_run / cp_run / clock_gate),
# clock criterion user-approved 2026-12-08 with the ramp50 amendment (one <= 50 ms HMX power-up ramp before the first
# healthy sample is logged only).  Plan lines (noplan.py): dep | undep | mkin | crun | chk | prun | gate | drop.
# Correctness processes: warmup 0 + 1 sample, outputs pulled and checked by a background nops.py check (<= 3 at once),
# which deletes them afterwards.  Timing processes: warmup 3 + 20 samples, run.json pulled, output sha256 printed.
# Device access: no adb forward created/removed, no adb server (re)start, no logcat -c, only serial ${DEVICE_SERIAL}.
set -u
W=${1:?work}; SES=${2:?ses}; PLAN=${3:?plan}; LOCKW=${4:-1800}
N=$W/no; S=$N/ses-$SES; L=$S/logs; PUL=$S/pulled; IN=$S/in; R=$S/res
ADBB=${REMOTE_HOME}/env/android/platform-tools/adb
SER=${DEVICE_SERIAL}
P=/data/local/tmp/qfp-fix-zg-no-$SES
RUNNERS="compiler_run kda_gen_run kda_ref_run kda_self_run mamba2_gen_run mamba2_ref_run mamba2_self_run dsa_gen_run dsa_self_run"
test ! -e $S || { echo "$S exists"; exit 2; }
mkdir -p $L $PUL $IN $R
cp $PLAN $S/plan.txt
log(){ echo "[$(date -Is)] $*" | tee -a $L/driver.log; }
done_marker(){ echo "$1" > $S/device.done; }
PORT=
for p in 5037 5047; do
  st=$(ANDROID_ADB_SERVER_PORT=$p timeout 20 $ADBB -s $SER get-state 2>&1 < /dev/null)
  echo "port $p: $st" >> $L/adb-state.txt
  [ "$st" = device ] && { PORT=$p; break; }
done
[ -n "$PORT" ] || { log "V2546A not found on adb servers 5037/5047"; done_marker NODEVICE; exit 10; }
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
log "space: free $FREE_KB KiB on /data"
[ "$FREE_KB" -gt 2000000 ] || { log "not enough free space on /data; abort"; done_marker NOSPACE; exit 12; }
$ADB shell "test ! -e $P && mkdir -p $P/out $P/in $P/cp && echo MKDIR_OK" > $L/mkdir.txt 2>&1 < /dev/null
grep -q MKDIR_OK $L/mkdir.txt || { log "mkdir failed (dir exists?)"; done_marker MKDIRFAIL; exit 8; }
DEPLOYED=1
GENV="LD_LIBRARY_PATH=/vendor/lib64:/system/lib64"
thermal(){ $ADB shell "date; for z in /sys/class/thermal/thermal_zone*; do t=\$(cat \$z/type 2>/dev/null); case \"\$t\" in *nsp*|*cdsp*|*hmx*|*hvx*|*skin*|*battery*) echo \"\$t \$(cat \$z/temp 2>/dev/null)\";; esac; done | sort | head -60" > $L/thermal-$1.txt 2>&1 < /dev/null; }
thermal start
pushchk(){ # local devpath
  local h=$(sha256sum $1 | cut -d' ' -f1)
  $ADB push $1 $P/$2 >> $L/push.log 2>&1 < /dev/null
  local x=$($ADB shell "sha256sum $P/$2" < /dev/null | tr -d '\r' | cut -d' ' -f1)
  echo "$h  $2  device=$x" >> $L/device-sha256.txt
  [ "$x" = "$h" ] || { log "DEVICE HASH MISMATCH $2"; return 1; }; return 0; }
STOP=0
for f in compiler_run libcompiler-run-v79.so; do pushchk $W/tool/pkg-cp/$f cp/$f || STOP=1; done
grep -q "$(sha256sum $W/tool/pkg-cp/compiler_run | cut -d' ' -f1)" $W/tool/pkg-cp.sha256 || { log "pkg-cp hash not the recorded one"; STOP=1; }
pushchk $W/tool/remote/cpwith.sh cpwith.sh || STOP=1
$ADB shell "chmod 755 $P/cp/compiler_run" < /dev/null
hang(){ log "HANG $1"; STOP=1; }
run_one(){ # tag devdir exe warm samp pull args...
  local n=$1 dir=$2 exe=$3 wu=$4 sa=$5 pull=$6; shift 6; [ $STOP -eq 1 ] && return 1
  local O=$P/out/$n
  timeout 900 $ADB shell "mkdir $O && cd $P/$dir && $GENV ADSP_LIBRARY_PATH=\"$P/$dir;/vendor/lib/rfsa/adsp;/vendor/dsp\" ./$exe $* --output-dir $O --warmup $wu --samples $sa; echo EXIT=\$?; cd $O && sha256sum * | sed s/^/OUTSHA\ /" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; local rc=$?
  mkdir -p $PUL/$n
  if [ "$pull" = 1 ]; then $ADB pull "$O/." $PUL/$n/ >> $L/pull.log 2>&1 < /dev/null; else $ADB pull $O/run.json $PUL/$n/ >> $L/pull.log 2>&1 < /dev/null; fi
  $ADB shell "rm -rf $O" < /dev/null
  log "done $n rc=$rc $(grep -E 'EXIT=|BENCH|STATUS|CHECK|RESULT|RPC_ERROR' $L/$n.stdout | tr '\r\n' '  ' | cut -c1-360) $(grep OUTSHA $L/$n.stdout | grep -v run.json | awk '{print substr($2,1,8)}' | tr '\n' ' ')"
  [ $rc -eq 124 ] && { hang $n; return 1; }; return 0; }
cp_run(){ # name ms workdir cmd...
  local n=$1 ms=$2 wd=$3; shift 3; [ $STOP -eq 1 ] && return 1
  timeout 600 $ADB shell "sh $P/cpwith.sh $P $ms 1000 $P/out/$n.cp.txt $wd $*; rm -rf $P/out/$n.* $P/out/$n" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; local rc=$?
  log "done $n rc=$rc $(grep -E 'WORK_EXIT|CP_EXIT|gap_clock' $L/$n.stdout | tr '\r\n' '  ' | cut -c1-600)"
  [ $rc -eq 124 ] && { hang $n; return 1; }; return 0; }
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
sub(){ echo "$*" | sed -e "s|@PUL|$PUL|g" -e "s|@P|$P|g"; }
while read op rest; do
  [ $STOP -eq 1 ] && break
  set -- $(sub "$rest")
  case $op in
  dep) d=$1; src=$N/$2; $ADB shell "rm -rf $P/$d; mkdir -p $P/$d" < /dev/null
       for f in $(ls $src); do pushchk $src/$f $d/$f || STOP=1; done
       [ -f $src.sha256 ] && { for f in $(ls $src); do grep -q "^$(sha256sum $src/$f | cut -d' ' -f1)  $f\$" $src.sha256 || { log "LOCAL HASH MISMATCH $src/$f"; STOP=1; }; done; }
       $ADB shell "chmod 755 $P/$d/*_run" < /dev/null; log "deployed $d <- $2";;
  undep) $ADB shell "rm -rf $P/$1" < /dev/null;;
  mkin) python3 -B $N/tool/nops.py mkin $W $1 $2 $3 $IN/$4 >> $L/mkin.log 2>&1 < /dev/null || { log "MKIN FAIL $4"; STOP=1; break; }
        pushchk $IN/$4/inputs.bin in/$4.bin || { STOP=1; break; };;
  crun) n=$1 d=$2 e=$3; shift 3; run_one $n $d $e 0 1 1 "$@" || true;;
  chk) o=$1 k=$2 sh=$3 nm=$4; shift 4
       ckwait 3; ( python3 -B $N/tool/nops.py check $W $o $k $sh $IN/$nm $R/$nm.json "$@" >> $L/check.log 2>&1; for sp in "$@"; do rm -f ${sp#*=}/*.f32; done; rm -rf $IN/$nm ) < /dev/null & CKP+=($!);;
  prun) n=$1 d=$2 e=$3; shift 3; run_one $n $d $e 3 20 0 "$@" || true;;
  gate) n=$1 d=$2 e=$3; shift 3; $ADB shell "mkdir -p $P/out/$n" < /dev/null
        cp_run $n 6000 $P/$d env $GENV "ADSP_LIBRARY_PATH=\"$P/$d;/vendor/lib/rfsa/adsp;/vendor/dsp\"" ./$e "$@" --output-dir $P/out/$n --warmup 3 --samples 20 && clock_gate $n;;
  drop) $ADB shell "rm -f $P/in/$1.bin" < /dev/null;;
  *) log "unknown plan line $op";;
  esac
done < $S/plan.txt
thermal end
$ADB shell "df -k /data | tail -1; date; ls -R $P | head -30" > $L/df-after.txt 2>&1 < /dev/null
log "DONE STOP=$STOP"; done_marker "DONE STOP=$STOP"
