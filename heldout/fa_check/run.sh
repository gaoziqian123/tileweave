#!/bin/bash
# dev-fa-realinput-20261210 driver (dev host).   usage: run.sh <step> [args]
#   stage | upload | build [steps] | session <id> [session.py data args]  (data + device + check, detached; waits)
#   fetch <id> | cleanup
set -u
P=${PROJECT_ROOT}; PY=$P/tilelang/.venv/bin/python
FC=$P/tileweave/heldout/fa_check; R=$P/hexagon-build/results/dev-fa-realinput-20261210
W=${REMOTE_HOME}/tmp-build/fa-realinput-20261210
Y(){ CM=$HOME/.cache/fa-realinput-cm; mkdir -p $CM
  ssh -o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=auto -o ControlPath=$CM/%C -o ControlPersist=1800 -o "ProxyCommand=ssh jump -W %h:%p" ${BUILD_HOST} "$@"; }
waitfor(){ local t=0; while [ $t -lt $2 ]; do Y "test -f $1" 2>/dev/null && return 0; sleep 20; t=$((t + 20)); done; return 1; }
STEP=${1:?step}; shift
mkdir -p $R/logs $R/stage $R/sessions
case $STEP in
stage)
  T=$R/stage/tool; rm -rf $T; mkdir -p $T/handoff $T/preflight-registry $T/gen
  cp -r $FC/tool/* $T/; cp $FC/fa_ref.py $T/; cp $P/hexagon-build/scripts/handoff_config.py $T/handoff/
  rm -rf $T/__pycache__ $T/remote/__pycache__
  for d in $R/preflight/*/; do c=$(basename $d); cp $d/registry-sha256.json $T/preflight-registry/$c.json; done
  (cd $R/gen && find . -name generated.c -o -name lowering-manifest.json | cpio -pdm --quiet $T/gen)
  (cd $R/stage && tar -czf tool.tgz tool && find tool -type f | LC_ALL=C sort | xargs sha256sum > tool-sha256-local.txt)
  (cd $P && tar --exclude=__pycache__ --exclude='*.pyc' -cf $R/stage/src.tar hexagon/compiler_run hexagon/library hexagon/kernel)
  tar -tf $R/stage/src.tar | grep -v '/$' | LC_ALL=C sort | (cd $P && xargs sha256sum) > $R/stage/src-sha256-local.txt
  [ -f $R/stage/stage-ggml.tgz ] || (cd $P/llama.cpp && git archive 5aeac37a35b44fde4bdffaec9159f2fcb253b622 ggml | gzip > $R/stage/stage-ggml.tgz)
  rm -rf $T; (cd $R/stage && sha256sum src.tar tool.tgz stage-ggml.tgz | tee upload-sha256.txt; du -sh src.tar tool.tgz stage-ggml.tgz);;
upload)
  Y "mkdir -p $(dirname $W) && mkdir $W" || echo "remote dir exists: $W (re-upload)"
  for f in ${*:-src.tar tool.tgz stage-ggml.tgz}; do cat $R/stage/$f | Y "cat > $W/$f"; done
  Y "cd $W && sha256sum src.tar tool.tgz stage-ggml.tgz" | tee $R/logs/upload-sha256-remote.txt
  diff <(sort $R/stage/upload-sha256.txt) <(sort $R/logs/upload-sha256-remote.txt) && echo UPLOAD_OK;;
build)
  Y "cd $W && tar -xzf tool.tgz tool/remote/build.sh -O > build.sh && rm -f build.done && (PKGS='${PKGS:-}' MATRIX='${MATRIX:-matrix.json}' setsid nohup bash build.sh $W $* > build.stdout 2>&1 < /dev/null &) ; echo started"
  waitfor $W/build.done 5400 || echo "BUILD TIMEOUT"
  Y "cat $W/logs/build.log" > $R/logs/remote-build.log
  mkdir -p $R/remote-logs; Y "cd $W && tar -czf - logs/*sha256* logs/build.log logs/*.arch.txt logs/prepare-*.log logs/*.fa_prefill.c.o pkg-*.sha256 2>/dev/null" | tar -xzf - -C $R/remote-logs
  grep -E 'FAIL|DIFFERENT|built|done|CHANGED|unchanged' $R/logs/remote-build.log | cut -c1-220;;
session)
  id=$1; shift
  Y "cd $W && rm -f ses-$id.done && (MATRIX=${MATRIX:-matrix.json} setsid nohup sh -c 'python3 -B tool/remote/session.py data $W $id $* > ses-$id.data.log 2>&1 && bash tool/remote/device.sh $W $id 1500 > ses-$id.device.log 2>&1; python3 -B tool/remote/session.py check $W $id > ses-$id.check.log 2>&1; echo \$? > ses-$id.done' < /dev/null > /dev/null 2>&1 &); echo started $id"
  bash $0 fetch $id;;
fetch)
  id=$1
  waitfor $W/ses-$id.done 7200 || echo "SESSION TIMEOUT $id"
  mkdir -p $R/sessions/$id
  Y "cd $W && cp ses-$id.*.log ses-$id/ 2>/dev/null; cd ses-$id && tar -czf - --exclude=req --exclude=gin --exclude=exp --exclude=pulled --exclude=lockfifo ." | tar -xzf - -C $R/sessions/$id
  Y "cd $W/ses-$id && ls pulled/*.timing.json >/dev/null 2>&1 && tar -czf - pulled/*.timing.json" | tar -xzf - -C $R/sessions/$id 2>/dev/null
  echo "session $id: rc=$(Y "cat $W/ses-$id.done") $(cat $R/sessions/$id/device.done 2>/dev/null)"
  grep -E 'lock|DONE|HANG|MISMATCH|abort|removed' $R/sessions/$id/logs/driver.log | cut -c1-200
  cat $R/sessions/$id/ses-$id.check.log | cut -c1-260;;
cleanup)
  Y "rm -rf $W; ls -d $W 2>&1" | tee $R/logs/cleanup-remote.txt;;
*) echo "unknown step $STEP"; exit 2;;
esac
