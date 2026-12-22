#!/bin/bash
# dev-ggml-latest-baseline-20261210 driver (dev host; derived from tileweave/heldout/qfp_full/run.sh).
#   usage: run.sh <step> [args]
#   stage | upload | build [new] [old] | inputs <plan> | session <id> <plan> | fetch <id> | cleanup
set -u
P=${PROJECT_ROOT}; Q=$P/tileweave/heldout/ggml_latest; R=$P/hexagon-build/results/dev-ggml-latest-baseline-20261210
W=${REMOTE_HOME}/tmp-build/ggml-latest-20261210
Y(){ CM=$HOME/.cache/ggl-cm; mkdir -p $CM
  ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ControlMaster=auto -o ControlPath=$CM/%C -o ControlPersist=3600 -o "ProxyCommand=ssh jump -W %h:%p" ${BUILD_HOST} "$@"; }
waitfor(){ local t=0; while [ $t -lt $2 ]; do Y "test -f $1" 2>/dev/null && return 0; sleep 20; t=$((t + 20)); done; return 1; }
st(){ echo "$(date -Is) $*" >> $R/status.txt; }
STEP=${1:?step}; shift
mkdir -p $R/logs $R/stage $R/sessions
case $STEP in
stage)
  T=$R/stage/tool; rm -rf $T; mkdir -p $T
  cp -r $Q/tool/* $T/; cp $Q/driver/ggml_op_bench.cpp $T/; cp $P/tileweave/heldout/qfp_full/remote/ggml_native_op_shapes.cpp $T/
  cp -r $Q/remote $T/; cp $P/tileweave/heldout/qfp_full/remote/cpwith.sh $T/remote/
  mkdir -p $T/pkg-cp; CPD=$P/hexagon-build/results/dev-unify-refreeze-20261208/device
  cp $CPD/pkg-cp/* $T/pkg-cp/; cp $CPD/pkg-cp.sha256 $T/pkg-cp.sha256
  find $T -name __pycache__ -prune -exec rm -rf {} +
  (cd $R/stage && tar -czf tool.tgz tool && find tool -type f | LC_ALL=C sort | xargs sha256sum > tool-sha256-local.txt)
  [ -f $R/stage/stage-ggml-new.tgz ] || (cd $P/llama.cpp-latest && git archive 03ab4fa02a8cedfb6f2ff5b26245df9319179502 ggml | gzip -n > $R/stage/stage-ggml-new.tgz)
  [ -f $R/stage/stage-ggml-old.tgz ] || cp $P/hexagon-build/results/dev-qfp-fix-full-rerun-20261210/core/stage/stage-ggml.tgz $R/stage/stage-ggml-old.tgz
  rm -rf $T; (cd $R/stage && sha256sum tool.tgz stage-ggml-new.tgz stage-ggml-old.tgz | tee upload-sha256.txt; du -sh tool.tgz stage-ggml-*.tgz);;
upload)
  Y "mkdir -p $(dirname $W) && mkdir $W" || echo "remote dir exists: $W (re-upload)"
  for f in ${*:-tool.tgz stage-ggml-new.tgz stage-ggml-old.tgz}; do cat $R/stage/$f | Y "cat > $W/$f"; done
  Y "cd $W && sha256sum tool.tgz stage-ggml-new.tgz stage-ggml-old.tgz && rm -rf tool && tar -xzf tool.tgz" | tee $R/logs/upload-sha256-remote.txt
  diff <(sort $R/stage/upload-sha256.txt) <(sort $R/logs/upload-sha256-remote.txt) && echo UPLOAD_OK;;
build)
  Y "uptime; cd $W && rm -f build.done && (setsid nohup bash tool/remote/build.sh $W $* > build.stdout 2>&1 < /dev/null &) ; echo started"
  waitfor $W/build.done 5400 || echo "BUILD TIMEOUT"
  Y "cat $W/logs/build.log" > $R/logs/remote-build.log
  mkdir -p $R/remote-logs; Y "cd $W && tar -czf - logs pkg-*.sha256 2>/dev/null" | tar -xzf - -C $R/remote-logs
  cat $R/logs/remote-build.log | cut -c1-400;;
inputs)
  pl=$1; cat $pl | Y "cat > $W/inputs-$(basename $pl)"
  Y "cd $W && rm -f inputs.done && (setsid nohup sh -c 'bash tool/remote/mkinputs.sh $W inputs-$(basename $pl) > inputs.log 2>&1; echo \$? > inputs.done' < /dev/null > /dev/null 2>&1 &); echo started"
  waitfor $W/inputs.done 7200 || echo "INPUTS TIMEOUT"
  Y "cat $W/inputs.done; tail -3 $W/inputs.log; du -sh $W/in";;
session)
  id=$1; pl=$2
  Y "mkdir -p $W/ses-$id" && cat $pl | Y "cat > $W/ses-$id/plan.txt"
  Y "cd $W && rm -f ses-$id.done && (setsid nohup sh -c 'bash tool/remote/device.sh $W $id 1800 > ses-$id.device.log 2>&1; echo \$? > ses-$id.done' < /dev/null > /dev/null 2>&1 &); echo started $id"
  bash $0 fetch $id;;
fetch)
  id=$1
  waitfor $W/ses-$id.done ${FETCH_WAIT:-10800} || echo "SESSION NOT DONE YET $id"
  mkdir -p $R/sessions/$id
  Y "cd $W && cp ses-$id.*.log ses-$id/ 2>/dev/null; cd ses-$id && tar -czf - --exclude=pulled/*.bin --exclude=lockfifo ." | tar -xzf - -C $R/sessions/$id
  echo "session $id: rc=$(Y "cat $W/ses-$id.done 2>/dev/null") $(cat $R/sessions/$id/device.done 2>/dev/null)"
  grep -E 'lock|DONE|HANG|abort|removed|clock gate|CLOCK|FAIL|STOP' $R/sessions/$id/logs/driver.log | cut -c1-300 | tail -30;;
cleanup)
  Y "rm -rf $W; ls -d $W 2>&1" | tee $R/logs/cleanup-remote.txt;;
*) echo "unknown step $STEP"; exit 2;;
esac
