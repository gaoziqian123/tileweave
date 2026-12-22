#pragma once
/* Host stand-in for hexagon/library/self/include/self/hvx_tile_rows.h (2026-12-21 derive-allops2): only self_hvx_rows32_to_weight_tiles, the default network of
   a float16 row -> weight-tile transposed move.  Same steps as the library function: per 64 columns 32 unaligned row loads, five rounds of
   vshuff(x[i + 16], x[i], -4) (word interleave: lo = words 0..15 of x[i] / x[i + 16] alternating, hi = words 16..31), the 32 vectors stored as tiles 2p, 2p + 1. */
#include "self/hvx_vector.h"

static inline void self_hvx_rows32_to_weight_tiles(void *dst, const void *src, size_t src_stride, uint32_t cols) {
    assert(cols && !(cols & 63u));
    for (uint32_t p = 0; p < cols / 64u; ++p) {
        self_hvx_vec a[32], b[32];
        for (uint32_t n = 0; n < 32; ++n) memcpy(&a[n], (const uint8_t *)src + (size_t)n * src_stride + (size_t)p * 128u, 128);
        self_hvx_vec *x = a, *y = b;
        for (uint32_t s = 0; s < 5; ++s) {
            for (uint32_t i = 0; i < 16; ++i) {
                for (uint32_t k = 0; k < 16; ++k) {
                    y[2 * i].w[2 * k] = x[i].w[k];
                    y[2 * i].w[2 * k + 1] = x[i + 16].w[k];
                    y[2 * i + 1].w[2 * k] = x[i].w[16 + k];
                    y[2 * i + 1].w[2 * k + 1] = x[i + 16].w[16 + k];
                }
            }
            self_hvx_vec *t = x; x = y; y = t;
        }
        uint8_t *o = (uint8_t *)dst + (size_t)p * 2u * 2048u;
        for (uint32_t i = 0; i < 32; ++i) memcpy(o + 128u * i, &x[i], 128);
    }
}
