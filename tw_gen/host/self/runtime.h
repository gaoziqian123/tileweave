#pragma once
#include "types.h"

#define SELF_MAX_WORKERS 10
#define SELF_HMX_SLOTS 32

typedef struct self_runtime self_runtime;
typedef void (*self_worker_fn)(unsigned n, unsigned i, void *args);
typedef self_status (*self_hmx_fn)(const void *args);

#if defined(SELF_RUNTIME_DIAGNOSTIC)
typedef struct {
    volatile uint32_t *data;
    size_t bytes;
} self_runtime_diagnostic_sink;
void self_runtime_diagnostic_bind(self_runtime_diagnostic_sink *sink);
void self_runtime_diagnostic_hmx_submit(self_status status);
void self_runtime_diagnostic_hmx_wait(self_status status);
void self_runtime_diagnostic_worker(unsigned tid, self_status status);
#endif

typedef struct {
    self_runtime *runtime;
    void *native_dma;
    unsigned tid;
    uint64_t submitted, retired;
    self_status status;
} self_worker_ctx;

typedef struct {
    self_hmx_fn fn;
    const void *args;
    uint64_t sequence;
    self_status status;
} self_hmx_slot;

struct self_runtime {
    void *native_work;
    void *native_hmx;
    uint8_t *vtcm;
    size_t vtcm_bytes;
    unsigned n_workers;
    uint32_t generation;
    self_worker_ctx workers[SELF_MAX_WORKERS];
    self_hmx_slot hmx_slots[SELF_HMX_SLOTS];
    uint64_t hmx_submitted, hmx_retired;
};

typedef struct {
    void *work_pool;
    // HMX, DMA queues and VTCM may be absent for work-only computations.
    // DMA/HMX submission rejects an unbound resource; VTCM pointer/size pair.
    void *hmx_queue;
    void *dma_queues[SELF_MAX_WORKERS];
    unsigned n_workers;
    void *vtcm;
    size_t vtcm_bytes;
} self_runtime_binding;

typedef struct {
    const void *owner;
    uint64_t sequence;
    uint32_t generation;
    bool no_op;
} self_ticket;
typedef self_ticket self_dma_ticket;
typedef self_ticket self_hmx_ticket;

self_status self_runtime_bind(self_runtime *, const self_runtime_binding *);
self_status self_work_run(self_runtime *, self_worker_fn, void *, unsigned n);
self_status self_runtime_drain(self_runtime *);
self_status self_hmx_submit(self_runtime *, self_hmx_fn, const void *, self_hmx_ticket *);
self_status self_hmx_wait(self_runtime *, self_hmx_ticket);

static inline self_worker_ctx *self_worker_context(self_runtime *rt, unsigned i) {
    return i < rt->n_workers ? &rt->workers[i] : NULL;
}
static inline void self_worker_record_status(self_worker_ctx *w, self_status status) {
    if (w->status == SELF_OK) w->status = status;
}
