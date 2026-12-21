#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
    SELF_OK = 0,
    SELF_INVALID,
    SELF_UNSUPPORTED,
    SELF_QUEUE_FULL,
    SELF_STALE_TICKET,
    SELF_PLATFORM_ERROR,
    SELF_VTCM_TOO_SMALL,
    SELF_NO_MEMORY
} self_status;

typedef enum { SELF_F16, SELF_F32, SELF_U8 } self_dtype;
typedef uint64_t self_dma_addr;

static inline size_t self_element_bytes(self_dtype type) {
    return type == SELF_F16 ? 2 : type == SELF_F32 ? 4 : type == SELF_U8 ? 1 : 0;
}
static inline size_t self_min(size_t a, size_t b) { return a < b ? a : b; }
static inline size_t self_align_up(size_t n, size_t a) { return (n + a - 1) / a * a; }
static inline size_t self_align_down(size_t n, size_t a) { return n / a * a; }

typedef struct { uint32_t mp, shift; } self_fastdiv;
static inline self_fastdiv self_fastdiv_init(uint32_t divisor) {
    self_fastdiv result = {0, 0};
    while (result.shift < 31 && (UINT32_C(1) << result.shift) < divisor) ++result.shift;
    result.mp = (uint32_t)((UINT64_C(1) << 32) * ((UINT64_C(1) << result.shift) - divisor) / divisor + 1);
    return result;
}
static inline uint32_t self_div(uint32_t n, const self_fastdiv *d) {
    return ((uint32_t)(((uint64_t)n * d->mp) >> 32) + n) >> d->shift;
}
