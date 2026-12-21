#pragma once
#include "runtime.h"

typedef struct {
    self_dma_addr src, dst;
    size_t src_offset, dst_offset;
    self_dtype datatype;
    size_t row_elements, rows;
    size_t src_stride, dst_stride;
    // Zero keeps the legacy behavior (both queue rings emit src/dst bypass=1
    // with no cache maintenance). SELF_DMA_L2_PREP_DST is required when the
    // destination is a DDR region the DSP may hold stale/dirty L2 lines for:
    // the submit path then clean+invalidates the destination extent before
    // pushing the bypass descriptor, so no dirty line can later clobber or
    // shadow the DMA-written DDR data.
    uint32_t flags;
} self_dma_desc;

#if defined(SELF_RUNTIME_DIAGNOSTIC)
void self_dma_diagnostic_bind(self_runtime_diagnostic_sink *sink);
#endif

#define SELF_DMA_L2_PREP_DST 0x1u

self_status self_dma_submit(self_worker_ctx *, const self_dma_desc *, self_dma_ticket *);
self_status self_dma_wait(self_worker_ctx *, self_dma_ticket);
