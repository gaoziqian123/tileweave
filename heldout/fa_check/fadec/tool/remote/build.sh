#!/bin/bash
# dev-fa-realinput-20261210 r4 (fadec) build on buildhost (SDK 6.7 / Tools 21.0.04, v81); own new directory only.
# Copy of tileweave/heldout/fa_dec_gdn_check/tool/remote/build.sh + per-config 'cflags' (HEXAGON_GENERATED_C_FLAGS
# cache override) + step 'cp' (clock-poll diagnostic runner, recipe of dev-unify-lowering-b3-20261208 build.sh).
#   usage: build.sh <work dir> [steps...]     steps: unpack ggml pkgs  (default all)
#   pkg-<id>   six-entry compiler_run package (fa_decode [+ gdn_prefill] = package <id>, other entries never run),
#              -DCURRENT_SELF_BASELINE=ON
#   pkg-ggml   upstream ggml-hexagon (llama.cpp 5aeac37a3 git archive, unmodified) + shape-parametrized single-op driver
#              (same recipe as dev-workload-sweep-core-20261208/scripts/remote/build.sh)
set -u
W=${1:?work dir}; shift; STEPS=${*:-unpack ggml pkgs cp}
SDK=${REMOTE_HOME}/env/hexagon/6.7.0.0; TOOLS=$SDK/tools/HEXAGON_Tools/21.0.04; NDK=${REMOTE_HOME}/env/android/ndk/25.2.9519653
export PATH=${REMOTE_HOME}/env/android/cmake/4.1.2/bin:$PATH
export HEXAGON_SDK_ROOT=$SDK ANDROID_NDK_ROOT=$NDK
cd $W || exit 90
L=$W/logs; mkdir -p $L
log(){ echo "[$(date -Is)] $*" | tee -a $L/build.log; }
rm -f $W/build.done
T=$W/tool
has(){ case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
if has unpack; then
  rm -rf src tool && mkdir src && tar -xf src.tar -C src && tar -xzf tool.tgz
  (cd src && find hexagon -type f | LC_ALL=C sort | xargs sha256sum) > $L/src-sha256-remote.txt
  (cd tool && find . -type f | LC_ALL=C sort | xargs sha256sum) > $L/tool-sha256-remote.txt
  log "unpacked: src $(wc -l < $L/src-sha256-remote.txt) files, tool $(wc -l < $L/tool-sha256-remote.txt) files"
fi
RP=$(ls $T/rpcmem-*.a)
COMMON="-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a
  -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared -DPREBUILT_LIB_DIR=android_aarch64 -DHEXAGON_SDK_ROOT=$SDK
  -DHEXAGON_TOOLS_ROOT=$TOOLS -DHANDOFF_ARCH=v81 -DHANDOFF_VENDOR_LIB=$SDK/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so
  -DHANDOFF_RPCMEM=$RP"
six(){ # name srcroot registry [extra cmake args]
  local v=$1 root=$2 reg=$3; shift 3; local O=$W/build-$v
  rm -rf $O pkg-$v
  cmake -S $root/hexagon/compiler_run -B $O $COMMON -DREGISTRY_DIR=$reg -DCOMPILER_POWER_PROFILE=2 \
    -DSELF_GENERATED_DIAGNOSTIC=OFF "$@" > $L/build-$v.configure.log 2>&1 \
    && cmake --build $O -j8 > $L/build-$v.build.log 2>&1 || { log "BUILD FAIL $v"; grep -E "error|Error" $L/build-$v.build.log | head -30; return 1; }
  local D=$O/compiler-run-dsp-prefix/src/compiler-run-dsp-build
  mkdir -p pkg-$v && cp $O/compiler_run $D/libcompiler-run-v79.so pkg-$v/ && (cd pkg-$v && sha256sum * > ../pkg-$v.sha256)
  (cd $D && ninja -t commands > $L/build-$v.dsp-ninja-commands.txt)
  grep -h "HANDOFF_ARCH\|DSP_VERSION\|HEXAGON_GENERATED_C_FLAGS\|CURRENT_SELF_BASELINE" $O/CMakeCache.txt $D/CMakeCache.txt > $L/build-$v.arch.txt
  for e in fa_decode gdn_prefill; do cp $D/CMakeFiles/compiler-run-v79.dir/*/$e.c.o $L/build-$v.$e.c.o 2>/dev/null || true; done
  log "built $v warnings=$(grep -ci 'warning:' $L/build-$v.build.log) $(cat pkg-$v.sha256 | tr '\n' ' ')"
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
  for c in ${PKGS:-$(python3 -c "import json;print(' '.join(c['id'] for c in json.load(open('$T/${MATRIX:-matrix.json}'))['configs']))")}; do
    rm -rf reg/$c; mkdir -p reg
    python3 -B $T/pack.py $T/${MATRIX:-matrix.json} $T/gen $c $W/reg/$c --prepare $W/src/hexagon/compiler_run/prepare.py --handoff $T/handoff > $L/prepare-$c.log 2>&1 \
      || { log "PREFLIGHT FAIL $c: $(tail -2 $L/prepare-$c.log | tr '\n' ' ')"; continue; }
    cmp -s reg/$c/registry-sha256.json $T/preflight-registry/$c.json && r=same || r=DIFFERENT
    log "$c preflight PASS; registry vs dev-host preflight: $r"
    cf=$(python3 -c "import json;print([x for x in json.load(open('$T/${MATRIX:-matrix.json}'))['configs'] if x['id']=='$c'][0].get('cflags',''))")
    EX=(); [ -n "$cf" ] && EX=("-DHEXAGON_GENERATED_C_FLAGS=$cf") && log "$c HEXAGON_GENERATED_C_FLAGS=$cf"
    six $c $W/src $W/reg/$c/registry -DCURRENT_SELF_BASELINE=ON "${EX[@]}"
  done
fi
if has cp; then   # clock-poll diagnostic runner (gap-profile runner as compiler_run + its two queue overlays), any six-entry registry
  rm -rf srccp && mkdir srccp && cp -r src/hexagon srccp/hexagon && rm -rf srccp/hexagon/compiler_run srccp/hexagon/probes
  cp -r src/hexagon/probes/ggml-gap-profile/runner srccp/hexagon/compiler_run
  cp src/hexagon/probes/ggml-gap-profile/overlay/library/self/queue/work/native.c srccp/hexagon/library/self/queue/work/native.c
  cp src/hexagon/probes/ggml-gap-profile/overlay/library/self/queue/hmx/native.c srccp/hexagon/library/self/queue/hmx/native.c
  six cp $W/srccp $W/reg/s960/registry -DCOMPILER_PHASE_PROFILE=OFF -DGAP_SEG_PROFILE=OFF
  rm -rf srccp
fi
(cd src && find hexagon -type f | LC_ALL=C sort | xargs sha256sum) > $L/src-sha256-remote-after.txt
cmp -s $L/src-sha256-remote.txt $L/src-sha256-remote-after.txt && log "src unchanged by build" || log "SRC CHANGED"
cat pkg-*.sha256 > $L/binaries-sha256.txt 2>/dev/null
df -h ${REMOTE_HOME} | tail -1 >> $L/build.log; du -sh $W >> $L/build.log
log "build done ($STEPS)"; echo DONE > $W/build.done
