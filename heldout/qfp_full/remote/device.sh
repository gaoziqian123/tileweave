#!/bin/bash
# dev-qfp-fix-full-rerun-20261210 device session on V2546A (runs on buildhost, detached; ONE devlock session, no compute
# retries).  Derived from tileweave/heldout/fa_dec_gdn_check/tool/remote/device.sh (correctness) and
# dev-workload-sweep-core-20261208/scripts/remote/device.sh (six_run / ggml_run / gp_run / cp_run / clock_gate, audited).
#   usage: device.sh <work> <ses> [lock wait s]          plan = <work>/ses-<ses>/plan.txt (session.py planc / planp)
# Correctness lines:  pkg <pid> | run <pid> <name> <entry> <self> <ggml> <dims> | gpkg <cid> | gprun <cid> <name>
#   run: request built just before its push; gen (pkg-N --mode generated), genO (pkg-O --mode generated), self (pkg-N
#   --mode baseline, if enabled), ggml (warmup 0 + 1 sample, if owner); outputs pulled, checked by a background
#   session.py check1 (<= 3 concurrent) which deletes them.  No timing is reported from correctness lines.
# Performance lines:  pkg <pid> | base <cid> | gpkg <cid> | gate <name> [<cid>] | ab <name> n|o <cid> |
#   ggml <name> <op> <cid> <dims> [--w-plain] | gp <name> <stem> | endpkg
#   every timing process = warmup 3 + 20 samples; clock criterion (user-approved 2026-12-08) with the ramp50 amendment:
#   every poll sample at core 2112 MHz must read HMX 1785.6 MHz, except one <= 50 ms HMX power-up ramp before the first
#   healthy sample (logged only); a gemm_packed_run timing process must self-report core 2112 / HMX 1785.6.
#   A failed gate / hang stops the session (nothing further is run).
# Device access: no adb forward created/removed, no adb server (re)start, no logcat -c, only serial ${DEVICE_SERIAL}.
set -u
W=${1:?work}; SES=${2:?ses}; LOCKW=${3:-1500}
S=$W/ses-$SES; L=$S/logs; PUL=$S/pulled
ADBB=${REMOTE_HOME}/env/android/platform-tools/adb
SER=${DEVICE_SERIAL}
P=/data/local/tmp/qfp-fix-zg-$SES
RUNNERS="compiler_run ggml_native_op_shapes gemm_packed_run"
PY="python3 -B $W/tool/remote/session.py"
mkdir -p $L $PUL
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
log "space: free $FREE_KB KiB on /data (peak use < 1 GB)"
[ "$FREE_KB" -gt 2000000 ] || { log "not enough free space on /data; abort"; done_marker NOSPACE; exit 12; }
$ADB shell "test ! -e $P && mkdir -p $P/out $P/req $P/reqp $P/gout $P/g $P/gin $P/cp && echo MKDIR_OK" > $L/mkdir.txt 2>&1 < /dev/null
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
  $ADB shell "chmod 755 $P/$dv/*_run $P/$dv/compiler_run $P/$dv/ggml_native_op_shapes 2>/dev/null" < /dev/null; return 0; }
STOP=0
hang(){ log "HANG $1"; STOP=1; }
pushpkg $W/pkg-ggml $W/pkg-ggml.sha256 g ggml_native_op_shapes libggml-htp-v81.so || STOP=1
pushpkg $W/tool/pkg-cp $W/tool/pkg-cp.sha256 cp compiler_run libcompiler-run-v79.so || STOP=1
pushchk $W/tool/remote/cpwith.sh cpwith.sh $(sha256sum $W/tool/remote/cpwith.sh | cut -d' ' -f1) || STOP=1
CUR=
# ---------------------------------------------------------------- correctness functions
one(){ # name pkgdir mode br
  local n=$1 d=$2 mode=$3 br=$4
  timeout 600 $ADB shell "cd $P/$d && $GENV ADSP_LIBRARY_PATH=$P/$d ./compiler_run $P/req/$n.request $P/out/$n.$br.output --mode $mode; echo EXIT=\$?" > $L/$n.$br.stdout 2> $L/$n.$br.stderr < /dev/null; local rc=$?
  $ADB pull $P/out/$n.$br.output $PUL/$n.$br.output >> $L/pull.log 2>&1 < /dev/null
  $ADB shell "rm -f $P/out/$n.$br.*" < /dev/null
  log "done $n.$br rc=$rc $(grep -E 'EXIT=|status=' $L/$n.$br.stdout | grep -v runtime_diag | tr '\r\n' '  ' | cut -c1-200)"
  [ $rc -eq 124 ] && { hang $n.$br; return 1; }; return 0; }
run_line(){ # pid name entry self gg dims
  local pid=$1 n=$2 entry=$3 self=$4 gg=$5 dims=$6
  $PY mkreq $W $SES $n >> $L/mkreq.log 2>&1 < /dev/null || { log "MKREQ FAIL $n"; STOP=1; return 1; }
  pushchk $S/req/$n.request req/$n.request $(sha256sum $S/req/$n.request | cut -d' ' -f1) || { STOP=1; return 1; }
  rm -f $S/req/$n.request
  one $n n-$pid generated gen || return 1
  one $n o-$pid generated genO || return 1
  [ "$self" = 1 ] && { one $n n-$pid baseline self || return 1; }
  $ADB shell "rm -f $P/req/$n.request" < /dev/null
  if [ "$gg" = 1 ]; then
    $ADB shell "mkdir -p $P/gin/$n" < /dev/null
    for fb in $S/gin/$n/*.bin; do r=$(basename $fb); pushchk $fb gin/$n/$r $(sha256sum $fb | cut -d' ' -f1) || { STOP=1; return 1; }; done
    timeout 600 $ADB shell "cd $P/g && $GENV ADSP_LIBRARY_PATH=$P/g GGML_HEXAGON_NHVX=6 ./ggml_native_op_shapes $entry $P/gin/$n $P/gout --dims $dims --tag $n --warmup 0 --samples 1; echo EXIT=\$?" > $L/$n.ggml.stdout 2> $L/$n.ggml.stderr < /dev/null; local rc=$?
    $ADB pull $P/gout/$entry.$n.out.bin $PUL/$n.ggml.out.bin >> $L/pull.log 2>&1 < /dev/null
    $ADB shell "rm -rf $P/gin/$n $P/gout/$entry.$n.out.bin" < /dev/null
    log "done $n.ggml rc=$rc $(grep -E 'EXIT=|^RESULT|^SUPPORTS_OP' $L/$n.ggml.stdout | tr '\r\n' '  ' | cut -c1-260)"
    [ $rc -eq 124 ] && { hang $n.ggml; return 1; }
  fi
  rm -rf $S/gin/$n
  ckwait 3; $PY check1 $W $SES $n >> $L/check.log 2>&1 < /dev/null & CKP+=($!)
  return 0; }
gprun_line(){ # cid name
  local cid=$1 n=$2
  $PY mkgp $W $SES $n >> $L/mkreq.log 2>&1 < /dev/null || { log "MKGP FAIL $n"; STOP=1; return 1; }
  for k in pack gemm; do
    pushchk $S/reqp/$n-$k.request reqp/$n-$k.request $(sha256sum $S/reqp/$n-$k.request | cut -d' ' -f1) || { STOP=1; return 1; }
    rm -f $S/reqp/$n-$k.request
    local br=gpA; [ $k = pack ] && br=gpPK
    timeout 600 $ADB shell "cd $P/gp && $GENV ADSP_LIBRARY_PATH=$P/gp ./gemm_packed_run $P/reqp/$n-$k.request $P/out/$n.$br.output --warmup 0 --samples 1; echo EXIT=\$?" > $L/$n.$br.stdout 2> $L/$n.$br.stderr < /dev/null; local rc=$?
    $ADB pull $P/out/$n.$br.output $PUL/$n.$br.output >> $L/pull.log 2>&1 < /dev/null
    $ADB shell "rm -f $P/out/$n.$br.* $P/reqp/$n-$k.request" < /dev/null
    log "done $n.$br rc=$rc $(grep -E 'EXIT=|status=' $L/$n.$br.stdout | tr '\r\n' '  ' | cut -c1-200)"
    [ $rc -eq 124 ] && { hang $n.$br; return 1; }
  done
  ckwait 3; $PY check1 $W $SES $n >> $L/check.log 2>&1 < /dev/null & CKP+=($!)
  return 0; }
# ---------------------------------------------------------------- performance functions (core sweep, audited)
six_run(){ # name pkgdir cid      compiler_run --mode ab --samples 20 (warmup 3 each branch)
  local n=$1 pkg=$2 q=$3; [ $STOP -eq 1 ] && return 1
  timeout 900 $ADB shell "cd $P/$pkg && $GENV ADSP_LIBRARY_PATH=$P/$pkg ./compiler_run $P/req/$q.request $P/out/$n.output --mode ab --samples 20; echo EXIT=\$?; cd $P/out && sha256sum $n.output 2>/dev/null | sed s/^/OUTSHA\ /" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; local rc=$?
  $ADB exec-out cat $P/out/$n.timing.json > $PUL/$n.timing.json 2>> $L/pull.err < /dev/null
  $ADB shell "rm -f $P/out/$n.*" < /dev/null
  log "done $n rc=$rc $(grep -E 'EXIT=|generated_median_us|RPC_ERROR|status=' $L/$n.stdout | grep -v runtime_diag | tr '\r\n' '  ' | cut -c1-260) $(grep OUTSHA $L/$n.stdout | awk '{print substr($2,1,8)}' | tr '\n' ' ')"
  [ $rc -eq 124 ] && { hang $n; return 1; }; return 0; }
gp_run(){ # name request-stem    gemm_packed_run (warmup 3, 20 samples); reports its own clocks
  local n=$1 q=$2; [ $STOP -eq 1 ] && return 1
  timeout 900 $ADB shell "cd $P/gp && $GENV ADSP_LIBRARY_PATH=$P/gp ./gemm_packed_run $P/reqp/$q.request $P/out/$n.output --warmup 3 --samples 20; echo EXIT=\$?; cd $P/out && sha256sum $n.output | sed s/^/OUTSHA\ /" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; local rc=$?
  $ADB exec-out cat $P/out/$n.output.timing.json > $PUL/$n.timing.json 2>> $L/pull.err < /dev/null
  $ADB shell "rm -f $P/out/$n.*" < /dev/null
  log "done $n rc=$rc $(grep -E 'EXIT=|generated_median_us|gp_clock_loop|status=' $L/$n.stdout | tr '\r\n' '  ' | cut -c1-420) $(grep OUTSHA $L/$n.stdout | awk '{print substr($2,1,8)}')"
  [ $rc -eq 124 ] && { hang $n; return 1; }
  grep -q 'EXIT=0' $L/$n.stdout || return 0
  grep -q 'gp_clock_loop before_core_rc=0 before_core_hz=2112000000 before_hmx_rc=0 before_hmx_hz=1785600000 after_core_rc=0 after_core_hz=2112000000 after_hmx_rc=0 after_hmx_hz=1785600000' $L/$n.stdout || { log "CLOCK SELF-REPORT NOT HEALTHY in $n -> stop"; STOP=1; return 1; }
  return 0; }
ggml_run(){ # name op indir dims [extra]   upstream ggml-hexagon, GGML_HEXAGON_NHVX=6, warmup 3 + 20 samples
  local n=$1 e=$2 d=$3 dims=$4 x=${5:-}; [ $STOP -eq 1 ] && return 1
  timeout 900 $ADB shell "cd $P/g && $GENV ADSP_LIBRARY_PATH=$P/g GGML_HEXAGON_NHVX=6 GGML_HEXAGON_PROFILE=1 ./ggml_native_op_shapes $e $P/gin/$d $P/gout --dims $dims --tag $n --warmup 3 --samples 20 $x; echo EXIT=\$?; cd $P/gout && sha256sum $e.$n.out.bin | sed s/^/OUTSHA\ /" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; local rc=$?
  $ADB shell "rm -f $P/gout/$e.$n.out.bin" < /dev/null
  log "done $n rc=$rc $(grep -E 'EXIT=|^RESULT|^TEARDOWN|^SUPPORTS_OP' $L/$n.stdout | tr '\r\n' '  ' | cut -c1-330) $(grep OUTSHA $L/$n.stdout | awk '{print substr($2,1,8)}')"
  [ $rc -eq 124 ] && { hang $n; return 1; }; return 0; }
cp_run(){ # name ms pkgdir cid    clock poll concurrent with one compiler_run ab process
  local n=$1 ms=$2 pkg=$3 q=$4; [ $STOP -eq 1 ] && return 1
  timeout 900 $ADB shell "sh $P/cpwith.sh $P $ms 1000 $P/out/$n.cp.txt $P/$pkg env $GENV ADSP_LIBRARY_PATH=$P/$pkg ./compiler_run $P/req/$q.request $P/out/$n.output --mode ab --samples 20; rm -rf $P/out/$n.*" > $L/$n.stdout 2> $L/$n.stderr < /dev/null; local rc=$?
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
while read op a b c d e f; do
  [ $STOP -eq 1 ] && break
  case $op in
  pkg)
    [ -n "$CUR" ] && $ADB shell "rm -rf $P/n-$CUR $P/o-$CUR" < /dev/null
    CUR=$a
    pushpkg $W/pkg-N-$a $W/pkg-N-$a.sha256 n-$a compiler_run libcompiler-run-v79.so || { STOP=1; break; }
    pushpkg $W/pkg-O-$a $W/pkg-O-$a.sha256 o-$a compiler_run libcompiler-run-v79.so || { STOP=1; break; }
    log "package $a deployed";;
  run) run_line $a $b $c $d $e $f || true;;
  gpkg) pushpkg $W/pkg-gp-$a $W/pkg-gp-$a.sha256 gp gemm_packed_run libgemm-packed-skel.so || { STOP=1; break; }; log "gp package $a deployed";;
  gprun) gprun_line $a $b || true;;
  base)
    $PY mkbase $W $SES $a >> $L/mkreq.log 2>&1 < /dev/null || { log "MKBASE FAIL $a"; STOP=1; break; }
    pushchk $S/req/$a.request req/$a.request $(sha256sum $S/req/$a.request | cut -d' ' -f1) || { STOP=1; break; }
    $ADB shell "mkdir -p $P/gin/$a" < /dev/null
    for fb in $S/gin/$a/*.bin; do pushchk $fb gin/$a/$(basename $fb) $(sha256sum $fb | cut -d' ' -f1) || STOP=1; done
    for fq in $S/reqp/$a-*.request; do [ -f $fq ] && { pushchk $fq reqp/$(basename $fq) $(sha256sum $fq | cut -d' ' -f1) || STOP=1; }; done
    rm -rf $S/req/$a.request $S/gin/$a $S/reqp/$a-*.request
    log "base $a deployed";;
  gate) cp_run $a 8000 n-$CUR $b && clock_gate $a;;
  ab) d2=$b-$CUR; six_run $a $d2 $c || true;;
  ggml) ggml_run $a $b $c $d $e || true;;
  gp) gp_run $a $b || true;;
  endpkg)
    thermal after-$CUR
    $ADB shell "cd $P && rm -rf req/* gin/* reqp/* gp n-$CUR o-$CUR" < /dev/null
    log "block $CUR end; device dir: $($ADB shell "du -sh $P | cut -f1" < /dev/null | tr -d '\r')"
    CUR=;;
  *) log "unknown plan line: $op";;
  esac
done < $S/plan.txt
[ -n "$CUR" ] && $ADB shell "rm -rf $P/n-$CUR $P/o-$CUR" < /dev/null
thermal end
$ADB shell "df -k /data | tail -1; date; ls -R $P | head -30" > $L/df-after.txt 2>&1 < /dev/null
log "DONE STOP=$STOP"; done_marker "DONE STOP=$STOP"
