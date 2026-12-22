#!/bin/bash
# build_block.sh <cal dir: src/ list.txt cal_table.c> <out dir>    phone package of the block programs for Hexagon v79: <out>/pkg/{cal_run, libcal-skel.so}, <out>/obj/*.o, hashes.
# Recipe of dev-v79-port-20261216/scripts/build.sh, step calib; runner = own copy with run-time lengths; library sources = those of the whole-kernel packages (read only, used in place).
set -u
CAL=$(cd ${1:?cal dir} && pwd); mkdir -p ${2:?out dir}; O=$(cd $2 && pwd)
# environment (defaults: the measurement kits under $TW_RESULTS, default <tileweave>/../hexagon-build/results): BLOCK_RUNNER (CMake project of the block runner),
# HEXAGON_TREE (Hexagon library sources), HEXAGON_ENV (SDK + NDK root, default ~/hexagon-env), PYTHON (with TileLang), RPCMEM_LIB, REFERENCE_SKELS (known-good DSP libraries whose imports are allowed)
P=$(cd "$(dirname "$0")/../.." && pwd); RES=${TW_RESULTS:-$P/hexagon-build/results}
RUN=${BLOCK_RUNNER:-$RES/dev-block-gen-20261220/bench/runner}; TREE=${HEXAGON_TREE:-$RES/dev-switch-vs-full-20261220/device/build/src/hexagon}
E=${HEXAGON_ENV:-$HOME/hexagon-env}; SDK=$E/hexagon/6.7.0.0; TOOLS=$SDK/tools/HEXAGON_Tools/21.0.04; NDK=$E/android/ndk/25.2.9519653; BIN=$TOOLS/Tools/bin
RPCMEM_LIB=${RPCMEM_LIB:-$(ls $RES/dev-outer-phone-20261216/gemm/packages/tool/rpcmem-*.a 2>/dev/null)}
REFERENCE_SKELS=${REFERENCE_SKELS:-$RES/dev-v79-port-20261216/calib/pkg/cal/libcal-skel.so $RES/dev-switch-vs-full-20261220/device/set/pkg/S0-A/libcompiler-run-v79.so}
mkdir -p $O/pyshim; printf '#!/bin/sh\nexec %s "$@"\n' "${PYTHON:-${TILELANG_ROOT:-$P/tilelang}/.venv/bin/python}" > $O/pyshim/python3; chmod 755 $O/pyshim/python3
export PATH=$O/pyshim:$E/android/cmake/4.1.2/bin:$PATH HEXAGON_SDK_ROOT=$SDK ANDROID_NDK_ROOT=$NDK PYTHONDONTWRITEBYTECODE=1
rm -rf $O/b $O/pkg $O/obj
nice cmake -B $O/b -S $RUN -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_static -DPREBUILT_LIB_DIR=android_aarch64 \
  -DHEXAGON_SDK_ROOT=$SDK -DHEXAGON_TOOLS_ROOT=$TOOLS -DHANDOFF_ARCH=v79 -DHANDOFF_VENDOR_LIB=$SDK/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so -DHANDOFF_RPCMEM=${RPCMEM_LIB:?} -DHEXAGON_TREE=$TREE -DCAL_DIR=$CAL > $O/build.log 2>&1 \
  && nice cmake --build $O/b -j${JOBS:-24} >> $O/build.log 2>&1 || { grep -m8 -E 'error|Error|FAILED' $O/build.log; exit 1; }
D=$O/b/cal-dsp-prefix/src/cal-dsp-build; (cd $D && ninja -t commands | grep -E ' -c ') > $O/compile-commands.txt
n=$(wc -l < $CAL/list.txt); q=$(grep "$CAL/src/" $O/compile-commands.txt | grep -c -- '-disable-handle-qfp'); w=$(grep -vcE -- '-mv79 .*-mhvx=v79' $O/compile-commands.txt); f=$($BIN/hexagon-readelf -h $D/libcal-skel.so | grep -oE 'V[0-9]+$|V[0-9]+' | tail -1)
echo "programs $n, with -disable-handle-qfp $q, commands without v79 $w, elf $f"; [ $n = $q ] && [ $w = 0 ] && [ "$f" = V79 ] || exit 1
mkdir -p $O/pkg $O/obj; cp $O/b/cal_run $D/libcal-skel.so $O/pkg/; $BIN/hexagon-strip --strip-debug $O/pkg/libcal-skel.so; find $D -path '*/src/*.c.o*' -name '*_[59]*.c.o*' | while read -r x; do b=$(basename $x); cp $x $O/obj/${b%%.*}.o; done
new=$(comm -23 <($BIN/hexagon-nm -D --undefined-only $O/pkg/libcal-skel.so | awk '$(NF-1) != "w" {print $NF}' | sort -u) <( (for r in ${REFERENCE_SKELS:?}; do $BIN/hexagon-nm -D --undefined-only $r; done; for r in libgcc.so libc.so; do $BIN/hexagon-nm -D --defined-only $TOOLS/Tools/target/hexagon/lib/v79/G0/pic/$r; done) | awk '{print $NF}' | sort -u))
[ -z "$new" ] || { echo "unknown open symbols: $new"; exit 1; }
(cd $O/pkg && sha256sum * > ../pkg.sha256); ls -l $O/pkg | tail -2; echo "objects $(ls $O/obj | wc -l)"; rm -rf $O/b
