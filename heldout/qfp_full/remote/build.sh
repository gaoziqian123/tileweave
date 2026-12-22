#!/bin/bash
# dev-qfp-fix-full-rerun-20261210 build on buildhost (SDK 6.7 / Tools 21.0.04, v81); own new directory only.
# Derived from tileweave/heldout/fa_dec_gdn_check/tool/remote/build.sh and dev-workload-sweep-core-20261208 build.sh.
#   usage: build.sh <work dir> [steps...]     steps: unpack ggml pkgs gps scan   (default all)
#   pkg-N-<pid>  six-entry compiler_run package, generated-C policy = generated_policy.cmake default (NEW: with
#                -mllvm -disable-handle-qfp), -DCURRENT_SELF_BASELINE=OFF (+ historical_<op>.c stubs from pack.py)
#   pkg-O-<pid>  the same registry with -DHEXAGON_GENERATED_C_FLAGS="-O3 -fno-lto -fno-strict-aliasing -ffp-contract=off"
#                (OLD policy, before the fix; configure-time override of the CACHE variable, no file edited)
#   pkg-gp-<cid> gemm-packed probe (gemm_pack_weight + gemm_prefill_packed of a packed GEMM config), NEW policy;
#                pkg-gpO-<cid>: same build tree, DSP sub-build reconfigured with the OLD flags (objects only, for the scan)
#   pkg-ggml     upstream ggml-hexagon (llama.cpp 5aeac37a3 git archive, unmodified) + shape-parametrized driver
#   pkg-F-<pid>  FINAL configuration (2026-12-10 user decision): generated_policy.cmake restored to the frozen policy (OLD flags)
#                + compiler_run/dsp/CMakeLists.txt appends -mllvm -disable-handle-qfp to fa_prefill / fa_decode only
#                (needs the two edited files in src/; JOBS (default 4) parallel, nice 10, one build stream)
#   PSUF=S MATRIX=<json> POLS="F O": extra packages pkg-FS-/pkg-OS-<pid> from reg<PSUF>/ (e.g. a matrix copy with self=false for
#                FA shapes the self kernel rejects, so the ab baseline branch is the empty stub and the generated branch can be timed)
#   scan         every generated object (.c.o of the registry generated sources / gemm-packed generated sources) of
#                every N and O build: hexagon-llvm-objdump -d; count mixed qf x IEEE vmpy forms
set -u
W=${1:?work dir}; shift; STEPS=${*:-unpack ggml pkgs gps scan}
SDK=${REMOTE_HOME}/env/hexagon/6.7.0.0; TOOLS=$SDK/tools/HEXAGON_Tools/21.0.04; NDK=${REMOTE_HOME}/env/android/ndk/25.2.9519653
export PATH=${REMOTE_HOME}/env/android/cmake/4.1.2/bin:$PATH
export HEXAGON_SDK_ROOT=$SDK ANDROID_NDK_ROOT=$NDK
OLDF="-O3 -fno-lto -fno-strict-aliasing -ffp-contract=off"
cd $W || exit 90
L=$W/logs; mkdir -p $L $L/obj
log(){ echo "[$(date -Is)] $*" | tee -a $L/build.log; }
rm -f $W/build.done
T=$W/tool
has(){ case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
if has unpack; then
  rm -rf src tool && mkdir src && tar -xf src.tar -C src && tar -xzf tool.tgz
  (cd src && find hexagon -type f | LC_ALL=C sort | xargs sha256sum) > $L/src-sha256-remote.txt
  (cd tool && find . -type f | LC_ALL=C sort | xargs sha256sum) > $L/tool-sha256-remote.txt
  log "unpacked: src $(wc -l < $L/src-sha256-remote.txt) files, tool $(wc -l < $L/tool-sha256-remote.txt) files; policy $(sha256sum src/hexagon/compiler_run/generated_policy.cmake | cut -c1-16)"
fi
RP=$(ls $T/rpcmem-*.a)
COMMON="-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a
  -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared -DPREBUILT_LIB_DIR=android_aarch64 -DHEXAGON_SDK_ROOT=$SDK
  -DHEXAGON_TOOLS_ROOT=$TOOLS -DHANDOFF_ARCH=v81 -DHANDOFF_VENDOR_LIB=$SDK/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so
  -DHANDOFF_RPCMEM=$RP"
OBJ_TB=$TOOLS/Tools/bin
MIXRE='= vmpy\(v[0-9]+\.qf16,v[0-9]+\.hf\)|= vmpy\(v[0-9]+\.hf,v[0-9]+\.qf16\)|= vmpy\(v[0-9]+\.qf32,v[0-9]+\.sf\)|= vmpy\(v[0-9]+\.sf,v[0-9]+\.qf32\)'
BRIEFRE='qf16 = vmpy\(v[0-9]+\.qf16,v[0-9]+\.hf\)|qf32 = vmpy\(v[0-9]+\.qf32,v[0-9]+\.sf\)'
keepobj(){ # tag dir-with-CMakeFiles names...
  local tag=$1 d=$2; shift 2; mkdir -p $L/obj/$tag
  for e in "$@"; do local o=$(find $d/CMakeFiles -name "$e.c.obj" | head -1); [ -n "$o" ] && cp $o $L/obj/$tag/$e.c.obj; done; }
six(){ # name registry policy(N|O)
  local v=$1 reg=$2 pol=$3; local O=$W/build-$v
  rm -rf $O pkg-$v
  local extra=(); [ "${pol:0:1}" = O ] && extra=("-DHEXAGON_GENERATED_C_FLAGS=$OLDF")
  cmake -S $W/src/hexagon/compiler_run -B $O $COMMON -DREGISTRY_DIR=$reg -DCOMPILER_POWER_PROFILE=2 \
    -DSELF_GENERATED_DIAGNOSTIC=OFF -DCURRENT_SELF_BASELINE=OFF "${extra[@]}" > $L/build-$v.configure.log 2>&1 \
    && nice -n 10 cmake --build $O -j${JOBS:-4} > $L/build-$v.build.log 2>&1 || { log "BUILD FAIL $v"; grep -E "error|Error" $L/build-$v.build.log | head -30; return 1; }
  local D=$O/compiler-run-dsp-prefix/src/compiler-run-dsp-build
  if [ "${pol:0:1}" = O ] && grep -q HEXAGON_GENERATED_QFP_OFF_ENTRIES $D/CMakeCache.txt; then
    # src with the per-entry option (compiler_run/dsp/CMakeLists.txt, 2026-12-10): the OLD configuration also clears the
    # entry list (the outer project does not forward it, so reconfigure the DSP sub-build directly)
    { cmake $D -DHEXAGON_GENERATED_QFP_OFF_ENTRIES= && nice -n 10 cmake --build $D -j${JOBS:-4}; } > $L/build-$v.oldentries.log 2>&1 \
      || { log "BUILD FAIL $v (old entries)"; return 1; }
  fi
  mkdir -p pkg-$v && cp $O/compiler_run $D/libcompiler-run-v79.so pkg-$v/ && (cd pkg-$v && sha256sum * > ../pkg-$v.sha256)
  (cd $D && ninja -t commands > $L/build-$v.dsp-ninja-commands.txt)
  grep -h "HANDOFF_ARCH\|DSP_VERSION\|HEXAGON_GENERATED_C_FLAGS\|CURRENT_SELF_BASELINE" $O/CMakeCache.txt $D/CMakeCache.txt > $L/build-$v.arch.txt
  local q=$(grep -c 'disable-handle-qfp' $L/build-$v.dsp-ninja-commands.txt)
  keepobj $v $D fa_prefill fa_decode gemm_prefill gemm_decode gdn_prefill gdn_decode
  log "built $v policy=$pol ninja_lines_with_disable_handle_qfp=$q warnings=$(grep -ci 'warning:' $L/build-$v.build.log) $(cat pkg-$v.sha256 | tr '\n' ' ')"
  rm -rf $O; }
if has ggml; then
  rm -rf ggmlb pkg-ggml && mkdir -p ggmlb/driver && tar -xzf stage-ggml.tgz -C ggmlb && cp $T/remote/ggml_native_op_shapes.cpp ggmlb/driver/
  cat > ggmlb/CMakeLists.txt <<'EOF'
cmake_minimum_required(VERSION 3.14)
project(ggml_native_prefill C CXX)
add_subdirectory(ggml)
add_executable(ggml_native_op_shapes driver/ggml_native_op_shapes.cpp)
target_link_libraries(ggml_native_op_shapes PRIVATE ggml ggml-hexagon)
EOF
  ( cd ggmlb
    sed -i -e '/^build_htp_skel(v73)$/d' -e '/^build_htp_skel(v75)$/d' -e '/^build_htp_skel(v79)$/d' ggml/src/ggml-hexagon/CMakeLists.txt
    FL="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -D_GNU_SOURCE"
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
      -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 "-DCMAKE_C_FLAGS=$FL" "-DCMAKE_CXX_FLAGS=$FL" \
      -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG" -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" \
      -DHEXAGON_SDK_ROOT=$SDK -DHEXAGON_TOOLS_ROOT=$TOOLS -DPREBUILT_LIB_DIR=android_aarch64 \
      -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_OPENCL=OFF \
      -DGGML_HEXAGON=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF && cmake --build build -j8 ) > $L/build-ggml.log 2>&1 \
    || { log "BUILD FAIL ggml"; tail -20 $L/build-ggml.log; }
  mkdir -p pkg-ggml && cp ggmlb/build/ggml_native_op_shapes ggmlb/build/ggml/src/ggml-hexagon/libggml-htp-v81.so pkg-ggml/ \
    && (cd pkg-ggml && sha256sum * > ../pkg-ggml.sha256) && log "built ggml $(cat pkg-ggml.sha256 | tr '\n' ' ')"
  rm -rf ggmlb
fi
if has pkgs; then
  for c in ${PKGS:-$(python3 -c "import json;print(' '.join(p['pkg'] for p in json.load(open('$T/matrix.json'))['packages']))")}; do
    RG=reg${PSUF:-}; rm -rf $RG/$c; mkdir -p $RG
    python3 -B $T/pack.py ${MATRIX:-$T/matrix.json} $T/gen $c $W/$RG/$c --prepare $W/src/hexagon/compiler_run/prepare.py --handoff $T/handoff > $L/prepare-$c.log 2>&1 \
      || { log "PREFLIGHT FAIL $c: $(tail -2 $L/prepare-$c.log | tr '\n' ' ')"; continue; }
    cmp -s $RG/$c/registry-sha256.json $T/preflight-registry/$c.json && r=same || r=DIFFERENT
    log "$c preflight PASS; registry vs dev-host preflight: $r"
    for pol in ${POLS:-N O}; do six $pol${PSUF:-}-$c $W/$RG/$c/registry $pol; done
  done
fi
if has gps; then
  for c in ${GPS:-$(python3 -c "import json;print(' '.join(c['id'] for c in json.load(open('$T/matrix.json'))['configs'] if c.get('packed')))")}; do
    art=$T/gen/$c; n=gp-$c; O=$W/build-$n; man=$art/gemm_prefill_packed/lowering-manifest.json
    N=$(python3 -c "import json;print(json.load(open('$man'))['specializations']['N'])")
    K=$(python3 -c "import json;print(json.load(open('$man'))['specializations']['K'])")
    M=$(python3 -c "import json;print(json.load(open('$man'))['specializations']['M'])")
    rm -rf $O pkg-$n
    cmake -S $W/src/hexagon/probes/gemm-packed/runner -B $O $COMMON -DGP_PACK_C=$art/gemm_pack_weight/generated.c \
      -DGP_GEMM_C=$art/gemm_prefill_packed/generated.c -DGP_N=$N -DGP_K=$K -DGP_M=$M -DGP_DYNAMIC=0 > $L/build-$n.configure.log 2>&1 \
      && cmake --build $O -j8 > $L/build-$n.build.log 2>&1 || { log "BUILD FAIL $n"; grep -E "error|Error" $L/build-$n.build.log | head -30; continue; }
    D=$O/gemm-packed-dsp-prefix/src/gemm-packed-dsp-build
    mkdir -p pkg-$n && cp $O/gemm_packed_run $D/libgemm-packed-skel.so pkg-$n/ && (cd pkg-$n && sha256sum * > ../pkg-$n.sha256)
    (cd $D && ninja -t commands > $L/build-$n.dsp-ninja-commands.txt)
    mkdir -p $L/obj/N-$n
    for o in $(find $D/CMakeFiles -name 'generated.c.obj'); do cp $o $L/obj/N-$n/$(basename $(dirname $o)).generated.c.obj; done
    log "built $n N=$N K=$K M=$M qfp_lines=$(grep -c disable-handle-qfp $L/build-$n.dsp-ninja-commands.txt) $(cat pkg-$n.sha256 | tr '\n' ' ')"
    # OLD-policy objects of the same tree: reconfigure the DSP sub-build only (CACHE override), rebuild, keep objects + skel hash
    cmake $D "-DHEXAGON_GENERATED_C_FLAGS=$OLDF" > $L/build-gpO-$c.configure.log 2>&1 && cmake --build $D > $L/build-gpO-$c.build.log 2>&1 \
      && { mkdir -p pkg-gpO-$c && cp $O/gemm_packed_run $D/libgemm-packed-skel.so pkg-gpO-$c/ && (cd pkg-gpO-$c && sha256sum * > ../pkg-gpO-$c.sha256)
           (cd $D && ninja -t commands > $L/build-gpO-$c.dsp-ninja-commands.txt); mkdir -p $L/obj/O-$n
           for o in $(find $D/CMakeFiles -name 'generated.c.obj'); do cp $o $L/obj/O-$n/$(basename $(dirname $o)).generated.c.obj; done
           log "built gpO-$c qfp_lines=$(grep -c disable-handle-qfp $L/build-gpO-$c.dsp-ninja-commands.txt) $(cat pkg-gpO-$c.sha256 | tr '\n' ' ')"; } \
      || log "BUILD FAIL gpO-$c"
    rm -rf $O
  done
fi
if has scan; then
  : > $L/scan${SCANSEL:+-$SCANSEL}.txt
  for o in $(cd $L/obj && find . -path "./${SCANSEL:-}*" -name '*.obj' | LC_ALL=C sort); do
    $OBJ_TB/hexagon-llvm-objdump -d --no-show-raw-insn $L/obj/$o | sed -E 's/^ *[0-9a-f]+:\s*//' > $L/obj/$o.dis
    echo "$o lines=$(wc -l < $L/obj/$o.dis) mixed_brief=$(grep -cE "$BRIEFRE" $L/obj/$o.dis) mixed_any_order=$(grep -cE "$MIXRE" $L/obj/$o.dis) qf_ops=$(grep -cE '\.qf(16|32)' $L/obj/$o.dis) dis_sha=$(sed 1,2d $L/obj/$o.dis | sha256sum | cut -c1-16)" >> $L/scan${SCANSEL:+-$SCANSEL}.txt
  done
  log "scan: $(wc -l < $L/scan${SCANSEL:+-$SCANSEL}.txt) objects (${SCANSEL:-all}); objects with mixed vmpy (brief|any order): $(awk '{split($3,a,"=");split($4,b,"=");if(a[2]>0||b[2]>0)n++}END{print n+0}' $L/scan${SCANSEL:+-$SCANSEL}.txt)"
fi
(cd src && find hexagon -type f | LC_ALL=C sort | xargs sha256sum) > $L/src-sha256-remote-after.txt
cmp -s $L/src-sha256-remote.txt $L/src-sha256-remote-after.txt && log "src unchanged by build" || log "SRC CHANGED"
cat pkg-*.sha256 > $L/binaries-sha256.txt 2>/dev/null
df -h ${REMOTE_HOME} | tail -1 >> $L/build.log; du -sh $W >> $L/build.log
log "build done ($STEPS)"; echo DONE > $W/build.done
