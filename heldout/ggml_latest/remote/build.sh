#!/bin/bash
# dev-ggml-latest-baseline-20261210 build on buildhost (SDK 6.7 / Tools 21.0.04, v81); own new directory only.
# Recipe = tileweave/heldout/qfp_full/remote/build.sh step "ggml" (12-09 rerun), with: one build stream, -j<=4,
# nice 10, inner ExternalProject ninja limited by CMAKE_BUILD_PARALLEL_LEVEL=4, skel subproject built first alone.
#   usage: build.sh <work dir> [new] [old]
#   new: llama.cpp 03ab4fa02 `git archive ... ggml` (stage-ggml-new.tgz) + driver/ggml_op_bench.cpp -> pkg-new
#   old: llama.cpp 5aeac37a3 `git archive ... ggml` (stage-ggml-old.tgz, the 12-09 staging file) +
#        qfp_full ggml_native_op_shapes.cpp (unchanged, the 12-09 driver) + ggml_op_bench.cpp -DGGML_OLD_API -> pkg-old
# Only the skel list in ggml/src/ggml-hexagon/CMakeLists.txt is edited in the unpacked build copy (v81 only, as in
# the 12-09 build); no source file is changed.
set -u
W=${1:?work dir}; shift; STEPS=${*:-new old}
SDK=${REMOTE_HOME}/env/hexagon/6.7.0.0; TOOLS=$SDK/tools/HEXAGON_Tools/21.0.04; NDK=${REMOTE_HOME}/env/android/ndk/25.2.9519653
export PATH=${REMOTE_HOME}/env/android/cmake/4.1.2/bin:$PATH
export HEXAGON_SDK_ROOT=$SDK ANDROID_NDK_ROOT=$NDK CMAKE_BUILD_PARALLEL_LEVEL=4
cd $W || exit 90
L=$W/logs; mkdir -p $L
log(){ echo "[$(date -Is)] $*" | tee -a $L/build.log; }
rm -f $W/build.done
log "load before build: $(cat /proc/loadavg)"
one(){ # name stage-tgz drivers...
  local n=$1 tgz=$2; shift 2
  rm -rf b-$n pkg-$n && mkdir -p b-$n/driver && tar -xzf $tgz -C b-$n || { log "UNPACK FAIL $n"; return 1; }
  (cd b-$n && find ggml -type f | LC_ALL=C sort | xargs sha256sum) > $L/src-$n-sha256.txt
  local exes=""
  { echo 'cmake_minimum_required(VERSION 3.14)'; echo 'project(ggml_latest_bench C CXX)'; echo 'add_subdirectory(ggml)'; } > b-$n/CMakeLists.txt
  for spec in "$@"; do  # exe=src[:defs]
    local exe=${spec%%=*} rest=${spec#*=}; local src=${rest%%:*} defs=""; [ "$rest" != "$src" ] && defs=${rest#*:}
    cp $W/tool/$src b-$n/driver/$(basename $src)
    echo "add_executable($exe driver/$(basename $src))" >> b-$n/CMakeLists.txt
    echo "target_link_libraries($exe PRIVATE ggml ggml-hexagon)" >> b-$n/CMakeLists.txt
    [ -n "$defs" ] && echo "target_compile_definitions($exe PRIVATE $defs)" >> b-$n/CMakeLists.txt
    exes="$exes $exe"
  done
  sed -i -e '/^build_htp_skel(v73)$/d' -e '/^build_htp_skel(v75)$/d' -e '/^build_htp_skel(v79)$/d' -e '/^build_htp_skel(v85)$/d' b-$n/ggml/src/ggml-hexagon/CMakeLists.txt
  grep -n 'build_htp_skel(' b-$n/ggml/src/ggml-hexagon/CMakeLists.txt > $L/skels-$n.txt
  ( cd b-$n
    FL="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -D_GNU_SOURCE"
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
      -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 "-DCMAKE_C_FLAGS=$FL" "-DCMAKE_CXX_FLAGS=$FL" \
      -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG" -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" \
      -DHEXAGON_SDK_ROOT=$SDK -DHEXAGON_TOOLS_ROOT=$TOOLS -DPREBUILT_LIB_DIR=android_aarch64 \
      -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_OPENCL=OFF \
      -DGGML_HEXAGON=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
    && nice -n 10 cmake --build build --target htp-v81 -j1 && nice -n 10 cmake --build build -j4 ) > $L/build-$n.log 2>&1 \
    || { log "BUILD FAIL $n"; grep -nE 'error|Error' $L/build-$n.log | head -40 | tee -a $L/build.log; return 1; }
  mkdir -p pkg-$n && for e in $exes; do cp b-$n/build/$e pkg-$n/; done && cp b-$n/build/ggml/src/ggml-hexagon/libggml-htp-v81.so pkg-$n/ \
    && (cd pkg-$n && sha256sum * > ../pkg-$n.sha256)
  find b-$n/build -name 'compile_commands.json' -path '*htp*' | head -1 | xargs -r cp -t $L/ 2>/dev/null
  (cd b-$n/build && ninja -t commands > $L/ninja-commands-$n.txt 2>/dev/null)
  grep -c warning: $L/build-$n.log > $L/warnings-$n.txt
  log "built $n: $(tr '\n' ' ' < pkg-$n.sha256) warnings=$(cat $L/warnings-$n.txt)"
  rm -rf b-$n; }
case " $STEPS " in *" new "*) one new stage-ggml-new.tgz ggml_op_bench=ggml_op_bench.cpp ;; esac
case " $STEPS " in *" old "*) one old stage-ggml-old.tgz ggml_native_op_shapes=ggml_native_op_shapes.cpp ggml_op_bench=ggml_op_bench.cpp:GGML_OLD_API ;; esac
log "load after build: $(cat /proc/loadavg)"; df -h ${REMOTE_HOME} | tail -1 >> $L/build.log
log "build done ($STEPS)"; echo DONE > $W/build.done
