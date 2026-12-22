#!/bin/bash
# dev-qfp-fix-full-rerun-20261210 newops driver (dev host).   usage: run_no.sh stage | upload | build [steps] | session <ses> | fetch <ses>
set -u
P=${PROJECT_ROOT}; Q=$P/tileweave/heldout/qfp_full; R=$P/hexagon-build/results/dev-qfp-fix-full-rerun-20261210/newops
RS=$P/hexagon-build/results
W=${REMOTE_HOME}/tmp-build/qfp-fix-20261210; N=$W/no
Y(){ CM=$HOME/.cache/qfp-cm; mkdir -p $CM
  ssh -o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=auto -o ControlPath=$CM/%C -o ControlPersist=3600 -o "ProxyCommand=ssh jump -W %h:%p" ${BUILD_HOST} "$@"; }
waitfor(){ local t=0; while [ $t -lt $2 ]; do Y "test -f $1" 2>/dev/null && return 0; sleep 20; t=$((t + 20)); done; return 1; }
STEP=${1:?step}; shift
mkdir -p $R/logs $R/stage $R/sessions
case $STEP in
stage)
  U=$R/stage/up; rm -rf $U; mkdir -p $U/art/kda $U/art/ssd $U/art/dsa-frozen $U/art/dsa-sweep $U/bin/kda-self $U/bin/kda-ref $U/bin/dsa-self $U/tool
  python3 -B $Q/newops/noplan.py $U/tool/plans
  mv $U/tool/plans/kda.list $U/tool/plans/ssd.list $U/art/
  while read d t h; do s=$R/gen/kda/$d; [ -d $s ] || s=$RS/dev-qfp-fix-full-rerun-20261210/gen/after/kda/T$t; mkdir -p $U/art/kda/$d; cp $s/generated.c $U/art/kda/$d/; done < $U/art/kda.list
  while read d t h g; do s=$R/gen/ssd/$d; [ -d $s ] || s=$RS/gen-freeze-artifacts-20261208/current/mamba2/artifacts/$d; mkdir -p $U/art/ssd/$d; cp $s/generated.c $U/art/ssd/$d/; done < $U/art/ssd.list
  for v in T960_S4096_H64_D128 T960_S960_H64_D128 T960_S4096_H32_D128 T64_S96_H64_D128 T7_S32_H32_D64 T33_S160_H96_D192 T64_S320_H64_D128 T64_S512_H64_D128; do
    mkdir -p $U/art/dsa-frozen/$v; cp $RS/dev-qfp-fix-full-rerun-20261210/gen/after/dsa/$v/generated.c $U/art/dsa-frozen/$v/; echo $v >> $U/art/dsa-frozen.list; done
  for v in $(ls $R/gen/dsa); do mkdir -p $U/art/dsa-sweep/$v; cp $R/gen/dsa/$v/generated.c $U/art/dsa-sweep/$v/; echo $v >> $U/art/dsa-sweep.list; done
  B=$RS/codegen-kda-self-s3fix2-20261202/builds/f2/profile0/build; cp $B/libkda_self_skel.so $B/kda_self_run $U/bin/kda-self/
  B=$RS/codegen-kda-ref-f3c-20261202/builds/profile0/remote-artifacts; cp $B/libkda_ref_skel.so $B/kda_ref_run $U/bin/kda-ref/
  B=$RS/dev-dsa-indexer-self-freeze-20261207/build/s1/build; cp $B/libdsa_self_skel.so $B/dsa_self_run $U/bin/dsa-self/
  (cd $U/bin && sha256sum */* > ../bin.sha256); cat $U/bin.sha256
  cp $Q/newops/nops.py $Q/newops/nosession.sh $Q/newops/build.sh $U/tool/
  (cd $R/stage && tar -czf no-up.tgz -C up art bin tool bin.sha256 && find up -type f | LC_ALL=C sort | xargs sha256sum > up-sha256-local.txt)
  (cd $P && tar --exclude=__pycache__ --exclude='*.pyc' -cf $R/stage/no-src.tar hexagon/compiler_run hexagon/library hexagon/kernel/kda hexagon/kernel/mamba2 \
     hexagon/kernel/dsa_indexer hexagon/probes/kda-generated hexagon/probes/mamba2-generated hexagon/probes/dsa-indexer-generated \
     hexagon/probes/kda-ggml-ref hexagon/probes/mamba2-ggml-ref hexagon/probes/dsa-indexer-ref)
  tar -tf $R/stage/no-src.tar | grep -v '/$' | LC_ALL=C sort | (cd $P && xargs sha256sum) > $R/stage/no-src-sha256-local.txt
  rm -rf $U; (cd $R/stage && sha256sum no-src.tar no-up.tgz | tee upload-sha256.txt; du -sh no-src.tar no-up.tgz);;
upload)
  for f in ${*:-no-src.tar no-up.tgz}; do cat $R/stage/$f | Y "cat > $W/$f"; done
  Y "cd $W && sha256sum no-src.tar no-up.tgz" | tee $R/logs/upload-sha256-remote.txt
  diff <(sort $R/stage/upload-sha256.txt) <(sort $R/logs/upload-sha256-remote.txt) && echo UPLOAD_OK;;
build)
  Y "mkdir -p $N && cd $N && tar -xzf $W/no-up.tgz tool/build.sh -O > build.sh && rm -f build.done && (setsid nohup bash build.sh $W $* > build.stdout 2>&1 < /dev/null &) ; echo started"
  waitfor $N/build.done 9000 || echo "BUILD TIMEOUT"
  Y "cat $N/logs/build.log" > $R/logs/remote-build.log
  mkdir -p $R/remote-logs; Y "cd $N && tar -czf - logs/*sha256* logs/build.log logs/bin-check.txt logs/scan.txt logs/obj logs/*ninja-commands.txt logs/*-art-sha256.txt pkg-*.sha256 2>/dev/null" | tar -xzf - -C $R/remote-logs
  grep -E 'FAIL|MISMATCH|built|dsa|done|CHANGED|unchanged|scan|OK' $R/logs/remote-build.log | cut -c1-300;;
session)
  ses=$1
  Y "cd $N && rm -f ses-$ses.done && (setsid nohup sh -c 'bash tool/nosession.sh $W $ses tool/plans/$ses.plan 1800 > ses-$ses.device.log 2>&1; echo \$? > ses-$ses.done' < /dev/null > /dev/null 2>&1 &); echo started $ses"
  bash $0 fetch $ses;;
fetch)
  ses=$1
  waitfor $N/ses-$ses.done 14400 || echo "SESSION TIMEOUT $ses"
  mkdir -p $R/sessions/$ses
  Y "cd $N/ses-$ses && tar -czf - --exclude=in --exclude=lockfifo --exclude='*.f32' ." | tar -xzf - -C $R/sessions/$ses
  echo "session $ses: rc=$(Y "cat $N/ses-$ses.done") $(cat $R/sessions/$ses/device.done 2>/dev/null)"
  grep -E 'lock|DONE|HANG|MISMATCH|abort|removed|clock gate|CLOCK|FAIL' $R/sessions/$ses/logs/driver.log | cut -c1-260 | tail -30;;
*) echo "unknown step $STEP"; exit 2;;
esac
