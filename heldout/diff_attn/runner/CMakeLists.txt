# Held-out differential-attention probe: standalone v81 FastRPC skel around one TileWeave-generated generated.c
# (entry diff_attn).  Mirrors hexagon/probes/mamba2-generated (read-only, not modified); HEXAGON_ROOT is the
# hexagon source snapshot (library/self, compiler_run/generated_policy.cmake).
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
#     -DCMAKE_TOOLCHAIN_FILE=<hexagon>/library/ggml/src/ggml-hexagon/htp/cmake-toolchain.cmake \
#     -DHEXAGON_SDK_ROOT=$SDK -DHEXAGON_TOOLS_ROOT=$SDK/tools/HEXAGON_Tools/21.0.04 -DDSP_VERSION=v81 \
#     -DPREBUILT_LIB_DIR=toolv19_v81 -DHEXAGON_ROOT=<hexagon> -DDIFF_GENERATED_C=<artifact>/generated.c \
#     -DDIFF_TOKENS=960 -DDIFF_HEADS=12
cmake_minimum_required(VERSION 3.22.2)
project(diff_generated_probe C ASM)
if(NOT DSP_VERSION STREQUAL "v81")
    message(FATAL_ERROR "built for v81 only (DSP_VERSION=${DSP_VERSION})")
endif()
foreach(v DIFF_GENERATED_C DIFF_TOKENS DIFF_HEADS HEXAGON_ROOT)
    if(NOT DEFINED ${v})
        message(FATAL_ERROR "${v} is required")
    endif()
endforeach()
set(M2G_DDR_BYTES 1048576 CACHE STRING "DDR workspace bytes handed to the generated entry")
include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)
set(HTP ${HEXAGON_ROOT}/library/ggml/src/ggml-hexagon/htp)
include(${HEXAGON_ROOT}/compiler_run/generated_policy.cmake)
hexagon_generated_c_policy(${DIFF_GENERATED_C})
add_library(diff_gen_skel SHARED dsp/adapter.c ${DIFF_GENERATED_C} ${CMAKE_CURRENT_BINARY_DIR}/diff_gen_iface_skel.c)
target_include_directories(diff_gen_skel PRIVATE
    ${HEXAGON_SDK_ROOT}/incs ${HEXAGON_SDK_ROOT}/incs/stddef ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/dsp
    ${HTP} ${HEXAGON_ROOT}/library/ggml/src/ggml-hexagon ${HEXAGON_ROOT}/library/ggml/src ${HEXAGON_ROOT}/library/ggml/include
    ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(diff_gen_skel PRIVATE NDEBUG=1 DIFF_TOKENS=${DIFF_TOKENS}u DIFF_HEADS=${DIFF_HEADS}u
    M2G_DDR_BYTES=${M2G_DDR_BYTES}u)
include(${HEXAGON_ROOT}/library/self/dsp.cmake)
self_add_dsp_sources(diff_gen_skel)
build_idl(dsp/diff_gen_iface.idl diff_gen_skel)
set_target_properties(diff_gen_skel PROPERTIES EXPORT_COMPILE_COMMANDS ON)
