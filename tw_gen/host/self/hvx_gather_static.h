#pragma once
/* host stand-in of hexagon/library/self/include/self/hvx_gather_static.h (2026-12-22 derive-highlevel) */
#include "self/hvx_vector.h"
static inline void self_hvx_gather_words_static(void *dst, const void *source, uint32_t extent, self_hvx_vec o) {
    for (int k = 0; k < 32; ++k) { assert(!(o.w[k] & 3) && o.w[k] <= extent - 4); memcpy((char *)dst + 4 * k, (const char *)source + o.w[k], 4); } }
static inline void self_hvx_gather_complete(const void *dst) { (void)dst; }
