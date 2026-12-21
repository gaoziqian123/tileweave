#pragma once
#include "types.h"

// Tile products with explicit byte strides. Each output tile is
// prefix_lhs[r] * prefix_rhs[r,c] + sum_k(lhs[r,k] * rhs[c,k]).
// Prefix pointers may both be NULL; k_tiles may be zero for prefix-only scaling.
// FP16 32x32 tiles occupy 2048 bytes; reduction tiles are contiguous.
// Row/column strides move between tiles, not individual scalar rows/columns.
// Called exclusively by the HMX executor, which owns the native HMX lock.
typedef struct {
    void *dst;
    const void *lhs, *rhs, *scales;
    const void *prefix_lhs, *prefix_rhs;
    size_t lhs_row_stride, rhs_col_stride, dst_row_stride, dst_col_stride;
    size_t prefix_lhs_row_stride, prefix_rhs_row_stride, prefix_rhs_col_stride;
    uint32_t m_tiles, n_tiles, k_tiles;
} self_hmx_tile_mma_desc;

self_status self_hmx_tile_mma_f16(const void *descriptor);
self_status self_hmx_tile_mma_deep_f16(const void *descriptor);

// Several non-deep tile products in one HMX job. descs[0..count) execute in
// array order with exactly the per-descriptor sequence of
// self_hmx_tile_mma_f16, as if each were submitted separately in that order.
// Execution stops at the first descriptor that fails validation and returns
// its status; earlier descriptors have already executed. A NULL batch, NULL
// descs or count == 0 returns SELF_INVALID without HMX instructions. The batch
// record and descriptor array must stay valid until the job is waited for.
typedef struct {
    const self_hmx_tile_mma_desc *descs;
    uint32_t count;
} self_hmx_tile_mma_batch;

self_status self_hmx_tile_mma_f16_batch(const void *batch);
