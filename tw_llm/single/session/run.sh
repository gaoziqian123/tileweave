#!/bin/bash
# session/run.sh <pack dir> <step> [<session>]      phone session of one package (dev host), after dev-hw-calib-20261215/scripts/run.sh
#   check     local checks only: package hashes, plan, scripts
#   go        check, upload to buildhost, one session under devlock, fetch, remove our directory on buildhost, prices
#   fetch     only fetch (connection lost, session still running or finished)
#   cleanup   remove our directory on buildhost
# Only phone ${DEVICE_SERIAL}.  Repeat a session: another name.   env: ADBPORTS (5038)  ADEV (Wi-Fi ip:port; default USB serial)  CAP_S (300)
set -u
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "${1:?pack dir}" && pwd) || exit 2; STEP=${2:?step}; id=${3:-s1}; PY="${PYTHON:-${TILELANG_ROOT:-$D/../../../tilelang}/.venv/bin/python} -B"
[[ "$id" =~ ^[A-Za-z0-9.-]+$ ]] || { echo "bad session name"; exit 2; }
NAME=$(basename "$R")-$(sha256sum < "$R/pkg.sha256" | cut -c1-8); [[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "pack dir name: only letters, digits, . _ -"; exit 2; }
W=${REMOTE_HOME}/tmp-build/single-tw-$NAME
Y(){ CM=$HOME/.cache/tsc-cm; mkdir -p $CM
  timeout ${YT:-600} ssh -o BatchMode=yes -o ConnectTimeout=120 -o ServerAliveInterval=30 -o ControlMaster=auto -o ControlPath=$CM/%C -o ControlPersist=3600 -o "ProxyCommand=ssh jump -W %h:%p" ${BUILD_HOST} "$@"; }
check(){ (cd "$R/pkg" && sha256sum -c --quiet ../pkg.sha256) && (cd "$R/tool/pkg-cp" && sha256sum -c --quiet ../pkg-cp.sha256) && bash -n "$R/tool/remote/device.sh" && $PY "$D/price.py" --check "$R"; }
upload(){ local t=$R/upload.txz s; tar -C "$R" --sort=name -cf - pkg pkg.sha256 tool | xz -T4 -6 > "$t" || return 1; s=$(sha256sum < "$t" | cut -c1-64)
  Y "mkdir -p $W && cat > $W/upload.txz" < "$t" && Y "cd $W && echo '$s  upload.txz' | sha256sum -c --quiet && rm -rf pkg tool && tar -xJf upload.txz && rm upload.txz && cd pkg && sha256sum -c --quiet ../pkg.sha256 && echo READY" | grep -q '^READY'; }
start(){ Y "test ! -e $W/ses-$id && mkdir -p $W/ses-$id/pulled $W/ses-$id/logs && cat > $W/ses-$id/plan.txt" < "$R/plan.txt" || { echo "session $id already exists on buildhost: fetch it, or use another name"; return 1; }
  Y "cd $W && (export CAP_S=${CAP_S:-300} ADBPORTS='${ADBPORTS:-5038}' ADEV=${ADEV:-${DEVICE_SERIAL}}; export DEVLOCK_WAIT=${DEVLOCK_WAIT:-900}; setsid nohup sh -c '${REMOTE_HOME}/bin/devlock run ${DEVICE_SERIAL} tilepipe -- bash tool/remote/device.sh $W $id 1500 > ses-$id.device.log 2>&1; echo \$? > ses-$id.done' < /dev/null > /dev/null 2>&1 &); echo started $id"; }
fetch(){ local t=0 o=$R/sessions/$id; until Y "test -f $W/ses-$id.done" 2>/dev/null; do [ $t -ge ${FETCH_WAIT:-2400} ] && { echo "SESSION NOT DONE YET $id: run fetch again later"; return 5; }; sleep ${POLL:-10}; t=$((t + ${POLL:-10})); done
  [ ! -e "$o" ] || { echo "$o exists"; return 2; }; mkdir -p "$o"; Y "cd $W && cp ses-$id.device.log ses-$id/ && cd ses-$id && tar -czf - --exclude=./lockfifo ." | tar -xzf - -C "$o" || return 1
  grep -E 'lock|DONE|HANG|MISMATCH|abort|removed|clock gate|CLOCK|FAIL|battery|TIME CAP|foreign|done ' "$o/logs/driver.log" | cut -c1-260
  grep -q '^DONE STOP=0' "$o/device.done" 2>/dev/null || { echo "SESSION DID NOT FINISH CLEANLY: $(cat "$o/device.done" 2>/dev/null)"; return 6; }; }
cleanup(){ Y "rm -rf $W; ls -d $W 2>&1"; }
case $STEP in
check) check;;
go) [ ! -e "$R/sessions/$id" ] || { echo "$R/sessions/$id exists"; exit 2; }; check || exit 2; upload || { echo "UPLOAD FAILED"; exit 4; }; start || exit 2; fetch; rc=$?; [ $rc = 5 ] && exit 5; cleanup; [ $rc = 0 ] || exit $rc; $PY "$D/price.py" "$R" $id;;
fetch) fetch || exit $?; cleanup; $PY "$D/price.py" "$R" $id;;
cleanup) cleanup;;
*) echo "unknown step $STEP"; exit 2;;
esac
