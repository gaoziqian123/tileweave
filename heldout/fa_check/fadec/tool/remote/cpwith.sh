#!/system/bin/sh
# device-side helper: HMX/core clock poll (no power votes, diagnostic runner in $P/cp) in the
# background while <cmd> runs.   usage: cpwith.sh <P> <ms> <period_us> <outfile> <workdir> <cmd...>
P=$1; MS=$2; PER=$3; OUT=$4; WD=$5; shift 5
( cd $P/cp && LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 ADSP_LIBRARY_PATH=$P/cp ./compiler_run --clockpoll $MS $PER > $OUT 2>&1 ) &
CP=$!
sleep 1
cd $WD && "$@"
echo WORK_EXIT=$?
wait $CP
echo CP_EXIT=$?
cat $OUT
