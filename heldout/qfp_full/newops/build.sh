#!/bin/bash
# dev-qfp-fix-full-rerun-20261210 newops build on buildhost (SDK 6.7 / Tools 21.0.04, v81); own directory <work>/no only.
# probe() = the dev-workload-sweep-newops-20261208 remote/build.sh function (unchanged recipe) + optional policy override.
#   kda-<P>-<dir>  probes/kda-generated      P = N (generated_policy.cmake default, -disable-handle-qfp) | O (old flags)
#   ssd-<P>-<dir>  probes/mamba2-generated
#   dsa-<P>-<set>  probes/dsa-indexer-generated build_remote.sh (one skel, all shapes of the set; set = frozen | sweep)
#   m2ref, m2self  frozen Mamba2 ref (probes/mamba2-ggml-ref/prefill, default options) and self (kernel/mamba2/prefill,
#                  default options) rebuilt from the uploaded frozen sources (their archived binaries are not on any host)
#   KDA self / ref and DSA self binaries: archived frozen binaries (uploaded, hash-checked), not rebuilt
#   scan           generated objects of every N / O build: mixed qf x IEEE vmpy count
set -u
W=${1:?work}; shift; STEPS=${*:-unpack kda ssd dsa ref scan}
N=$W/no
SDK=${REMOTE_HOME}/env/hexagon/6.7.0.0; TOOLS=$SDK/tools/HEXAGON_Tools/21.0.04; NDK=${REMOTE_HOME}/env/android/ndk/25.2.9519653
export PATH=${REMOTE_HOME}/env/android/cmake/4.1.2/bin:$PATH
export HEXAGON_SDK_ROOT=$SDK ANDROID_NDK_ROOT=$NDK
OLDF="-O3 -fno-lto -fno-strict-aliasing -ffp-contract=off"
mkdir -p $N; cd $N || exit 90
L=$N/logs; mkdir -p $L $L/obj
log(){ echo "[$(date -Is)] $*" | tee -a $L/build.log; }
rm -f $N/build.done
has(){ case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
if has unpack; then
  rm -rf src art bin tool && mkdir src && tar -xf $W/no-src.tar -C src && tar -xzf $W/no-up.tgz
  (cd src && find hexagon -type f | LC_ALL=C sort | xargs sha256sum) > $L/src-sha256-remote.txt
  (find art bin tool -type f | LC_ALL=C sort | xargs sha256sum) > $L/stage-sha256-remote.txt
  log "unpacked: src $(wc -l < $L/src-sha256-remote.txt) files; policy $(sha256sum src/hexagon/compiler_run/generated_policy.cmake | cut -c1-16)"
  (cd bin && sha256sum -c ../bin.sha256 > $L/bin-check.txt 2>&1) && log "archived binaries hash OK" || log "ARCHIVED BINARY HASH MISMATCH"
fi
probe(){ # name pkgdir skel runner policy [cmake args]
  local n=$1 pkg=$2 skel=$3 run=$4 pol=$5; shift 5; local O=$N/build-$n root=$N/src
  local extra=(); [ "$pol" = O ] && extra=("-DHEXAGON_GENERATED_C_FLAGS=$OLDF")
  rm -rf $O pkg-$n
  cmake -S $root/hexagon/$pkg -B $O -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=$root/hexagon/library/ggml/src/ggml-hexagon/htp/cmake-toolchain.cmake \
    -DHEXAGON_SDK_ROOT=$SDK -DHEXAGON_TOOLS_ROOT=$TOOLS -DDSP_VERSION=v81 -DPREBUILT_LIB_DIR=toolv19_v81 "$@" "${extra[@]}" > $L/build-$n.configure.log 2>&1 \
    && cmake --build $O -v > $L/build-$n.build.log 2>&1 || { log "BUILD FAIL $n"; grep -E "error|Error" $L/build-$n.build.log | head -30; return 1; }
  sh $root/hexagon/$pkg/host/build_host.sh $O > $L/build-$n.host.log 2>&1 || { log "HOST BUILD FAIL $n"; tail -20 $L/build-$n.host.log; return 1; }
  (cd $O && ninja -t commands > $L/build-$n.ninja-commands.txt 2>&1)
  mkdir -p pkg-$n && cp $O/$skel $O/$run pkg-$n/ && (cd pkg-$n && sha256sum * > ../pkg-$n.sha256)
  mkdir -p $L/obj/$n; for o in $(find $O/CMakeFiles -name 'generated.c.obj'); do cp $o $L/obj/$n/; done
  log "built $n policy=$pol qfp_lines=$(grep -c disable-handle-qfp $L/build-$n.ninja-commands.txt) warnings=$(grep -ci 'warning:' $L/build-$n.build.log) $(cat pkg-$n.sha256 | tr '\n' ' ')"
  rm -rf $O; }
par(){ n=$((n+1)); [ $((n%4)) -eq 0 ] && wait; }
n=0
if has kda; then
  while read d t h; do
    for p in N O; do probe kda-$p-$d probes/kda-generated libkda_gen_skel.so kda_gen_run $p -DKDA_GENERATED_C=$N/art/kda/$d/generated.c -DKDA_GEN_TOKENS=$t -DKDA_GEN_HEADS=$h & par; done
  done < art/kda.list; wait
fi
if has ssd; then
  while read d t h g; do
    for p in N O; do probe ssd-$p-$d probes/mamba2-generated libmamba2_gen_skel.so mamba2_gen_run $p -DM2G_GENERATED_C=$N/art/ssd/$d/generated.c -DM2G_TOKENS=$t -DM2G_HEADS=$h -DM2G_GROUPS=$g & par; done
  done < art/ssd.list; wait
fi
if has ref; then
  probe m2ref probes/mamba2-ggml-ref/prefill libmamba2_ref_skel.so mamba2_ref_run N &
  probe m2self kernel/mamba2/prefill libmamba2_self_skel.so mamba2_self_run N &
  wait
fi
if has dsa; then
  for set in frozen sweep; do
    V=$(cut -d' ' -f1 art/dsa-$set.list | paste -sd';')
    for p in N O; do
      x=(); [ $p = O ] && x=("-DHEXAGON_GENERATED_C_FLAGS=$OLDF")
      bash src/hexagon/probes/dsa-indexer-generated/build_remote.sh $N dsa-$p-$set $N/art/dsa-$set "$V" "${x[@]}" > $L/build-dsa-$p-$set.stdout 2>&1
      mkdir -p pkg-dsa-$p-$set && cp dsa-$p-$set/libdsa_gen_skel.so dsa-$p-$set/dsa_gen_run pkg-dsa-$p-$set/ 2>/dev/null && (cd pkg-dsa-$p-$set && sha256sum * > ../pkg-dsa-$p-$set.sha256)
      mkdir -p $L/obj/dsa-$p-$set; for o in $(find dsa-$p-$set/CMakeFiles -name 'generated.c.obj'); do cp $o $L/obj/dsa-$p-$set/$(basename $(dirname $o)).generated.c.obj; done
      log "dsa $p $set: $(tail -3 $L/build-dsa-$p-$set.stdout | tr '\n' ' ') qfp_lines=$(grep -c disable-handle-qfp $L/dsa-$p-$set-ninja-commands.txt)"
      rm -rf dsa-$p-$set
    done
  done
fi
if has scan; then
  TB=$TOOLS/Tools/bin
  MIXRE='= vmpy\(v[0-9]+\.qf16,v[0-9]+\.hf\)|= vmpy\(v[0-9]+\.hf,v[0-9]+\.qf16\)|= vmpy\(v[0-9]+\.qf32,v[0-9]+\.sf\)|= vmpy\(v[0-9]+\.sf,v[0-9]+\.qf32\)'
  BRIEFRE='qf16 = vmpy\(v[0-9]+\.qf16,v[0-9]+\.hf\)|qf32 = vmpy\(v[0-9]+\.qf32,v[0-9]+\.sf\)'
  : > $L/scan.txt
  for o in $(cd $L/obj && find . -name '*.obj' | LC_ALL=C sort); do
    $TB/hexagon-llvm-objdump -d --no-show-raw-insn $L/obj/$o | sed -E 's/^ *[0-9a-f]+:\s*//' > $L/obj/$o.dis
    echo "$o lines=$(wc -l < $L/obj/$o.dis) mixed_brief=$(grep -cE "$BRIEFRE" $L/obj/$o.dis) mixed_any_order=$(grep -cE "$MIXRE" $L/obj/$o.dis) qf_ops=$(grep -cE '\.qf(16|32)' $L/obj/$o.dis) dis_sha=$(sed 1,2d $L/obj/$o.dis | sha256sum | cut -c1-16)" >> $L/scan.txt
  done
  log "scan: $(wc -l < $L/scan.txt) objects; with mixed vmpy (brief pattern): $(awk '{split($3,a,"=");if(a[2]>0)n++}END{print n+0}' $L/scan.txt)"
fi
(cd src && find hexagon -type f | LC_ALL=C sort | xargs sha256sum) > $L/src-sha256-remote-after.txt
cmp -s $L/src-sha256-remote.txt $L/src-sha256-remote-after.txt && log "src unchanged by build" || log "SRC CHANGED"
cat pkg-*.sha256 > $L/binaries-sha256.txt 2>/dev/null
df -h ${REMOTE_HOME} | tail -1 >> $L/build.log; du -sh $N >> $L/build.log
log "build done ($STEPS)"; echo DONE > $N/build.done
