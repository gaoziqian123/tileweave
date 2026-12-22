/* FastRPC session of the held-out differential-attention probe: the TileWeave-generated generated.c (entry
 * diff_attn, static T/H specialisation, 6 workers fixed by the artifact) on a caller-provided slab.
 * Platform code copied from hexagon/probes/mamba2-generated/dsp/adapter.c (read-only, not linked): power
 * votes, one cacheable VTCM+HMX resource, one self native DMA queue per worker, one native work queue (6
 * participants, 64 KiB stacks), one native HMX queue, a 1 MiB DDR workspace; the call runs on a compute thread
 * [HVX lock, clean+invalidate, wakeups, self_runtime_bind, t0, entry, t1, drain, suspend, clean+invalidate].
 * Only the entry is timed. */
#include "diff_wire.h"
#include "diff_gen_iface.h"
#include "self/buffer.h"
#include "self/runtime.h"
#include "queue/dma/native.h"
#include "queue/hmx/native.h"
#include "queue/work/native.h"
#include "AEEStdErr.h"
#include "HAP_compute_res.h"
#include "HAP_dcvs.h"
#include "HAP_farf.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include <qurt.h>
#include <qurt_hvx.h>
#include <stdlib.h>
#include <string.h>

#ifndef DIFF_TOKENS
#error "DIFF_TOKENS (artifact specialization) is required"
#endif
#ifndef DIFF_HEADS
#error "DIFF_HEADS (artifact specialization) is required"
#endif
#ifndef M2G_DDR_BYTES
#define M2G_DDR_BYTES (1u << 20)
#endif
#define MAMBA2_MAX_WORKERS 6u
#define M2G_STATUS_BASE 32

/* generated.c (compiler artifact) */
self_status diff_attn(self_buffer Q1, self_buffer Q2, self_buffer K1, self_buffer K2, self_buffer V,
                      self_buffer mask, self_buffer output, float lam, self_runtime *hx_runtime, void *hx_ddr,
                      size_t hx_ddr_bytes, void *hx_vtcm, size_t hx_vtcm_bytes);

#define M2G_DMA_CAPACITY 256u
#define M2G_WORK_CAPACITY 16u
#define M2G_WORK_STACK 65536u
#define M2G_COMPUTE_STACK (128u * 1024u)
#define M2G_HMX_CAPACITY 128u
#define M2G_HMX_STACK 16384u


typedef struct {
    qurt_mutex_t mutex;
    unsigned resource;
    void *vtcm;
    unsigned vtcm_bytes;
    void *dma_mem[MAMBA2_MAX_WORKERS];
    dma_queue_t dma[MAMBA2_MAX_WORKERS];
    struct htp_thread_trace dma_trace[MAMBA2_MAX_WORKERS];
    void *work_mem;
    work_queue_t work;
    void *hmx_mem;
    hmx_queue_t hmx;
    struct htp_thread_trace hmx_trace;
    void *stack;
    void *ddr;
    int powered;
    self_runtime rt;
} m2g_session;

typedef struct {
    m2g_session *s;
    self_buffer q1, q2, k1, k2, v, mask, out;
    float lam;
    uint32_t tokens, heads, workers;
    int status;
    uint64_t elapsed_us;
} m2g_job;

static int power_vote(m2g_session *s, int up) {
    HAP_power_request_t p;
    int rc = 0;
    if (up) {
        memset(&p, 0, sizeof(p));
        p.type = HAP_power_set_apptype;
        p.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
        if ((rc = HAP_power_set(s, &p))) return rc;
        memset(&p, 0, sizeof(p));
        p.type = HAP_power_set_DCVS_v3;
        p.dcvs_v3.set_dcvs_enable = 1;
        p.dcvs_v3.dcvs_enable = 0;
        p.dcvs_v3.set_bus_params = 1;
        p.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
        p.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
        p.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
        p.dcvs_v3.set_core_params = 1;
        p.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
        p.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
        p.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
        p.dcvs_v3.set_sleep_disable = 1;
        p.dcvs_v3.sleep_disable = 1;
        if ((rc = HAP_set_dcvs_v3_protected_bus_corners(&p, 1))) return rc;
        if ((rc = HAP_power_set(s, &p))) return rc;
    }
    memset(&p, 0, sizeof(p));
    p.type = HAP_power_set_HVX;
    p.hvx.power_up = up ? 1 : 0;
    if ((rc = HAP_power_set(s, &p)) && up) return rc;
    memset(&p, 0, sizeof(p));
    p.type = HAP_power_set_HMX;
    p.hmx.power_up = up ? 1 : 0;
    if ((rc = HAP_power_set(s, &p)) && up) return rc;
    if (up) {
        memset(&p, 0, sizeof(p));
        p.type = HAP_power_set_HMX_v2;
        p.hmx_v2.set_power = 1;
        p.hmx_v2.power_up = 1;
        p.hmx_v2.set_clock = 1;
        p.hmx_v2.min_corner = HAP_DCVS_EXP_VCORNER_MAX;
        p.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_MAX;
        p.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
        p.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
        if ((rc = HAP_power_set(s, &p))) return rc;
    }
    return 0;
}

static void session_destroy(m2g_session *s) {
    if (s->hmx) hmx_queue_free(s->hmx);
    free(s->hmx_mem);
    if (s->work) work_queue_free(s->work);
    for (unsigned i = 0; i < MAMBA2_MAX_WORKERS; ++i) {
        if (s->dma[i]) dma_queue_free(s->dma[i]);
        free(s->dma_mem[i]);
    }
    free(s->work_mem);
    free(s->stack);
    free(s->ddr);
    if (s->resource) HAP_compute_res_release(s->resource);
    if (s->powered) power_vote(s, 0);
    qurt_mutex_destroy(&s->mutex);
    free(s);
}

AEEResult diff_gen_iface_open(const char *uri, remote_handle64 *handle) {
    (void)uri;
    if (!handle) return AEE_EBADPARM;
    m2g_session *s = calloc(1, sizeof(*s));
    if (!s) return AEE_ENOMEMORY;
    qurt_mutex_init(&s->mutex);
    int rc = power_vote(s, 1);
    s->powered = 1;
    if (rc) { FARF(ERROR, "diff-gen: power rc=0x%08x", (unsigned)rc); goto fail; }

    unsigned vtcm_total = 8u * 1024u * 1024u;
    HAP_compute_res_query_VTCM(0, &vtcm_total, NULL, NULL, NULL);
    compute_res_attr_t attr;
    if ((rc = HAP_compute_res_attr_init(&attr)) ||
        (rc = HAP_compute_res_attr_set_serialize(&attr, 0)) ||
        (rc = HAP_compute_res_attr_set_cache_mode(&attr, 1)) ||
        (rc = HAP_compute_res_attr_set_vtcm_param_v2(&attr, vtcm_total, vtcm_total, vtcm_total)) ||
        (rc = HAP_compute_res_attr_set_hmx_param(&attr, 1))) {
        FARF(ERROR, "diff-gen: resource attr rc=0x%08x", (unsigned)rc);
        goto fail;
    }
    s->resource = HAP_compute_res_acquire(&attr, 1000000);
    if (!s->resource) { rc = AEE_ENOMEMORY; goto fail; }
    if ((rc = HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &s->vtcm, &s->vtcm_bytes)) || !s->vtcm) {
        if (!rc) rc = AEE_ENOMEMORY;
        goto fail;
    }
    for (unsigned i = 0; i < MAMBA2_MAX_WORKERS; ++i) {
        s->dma_mem[i] = memalign(dma_queue_alignof(), dma_queue_sizeof(M2G_DMA_CAPACITY));
        if (!s->dma_mem[i]) { rc = AEE_ENOMEMORY; goto fail; }
        s->dma[i] = dma_queue_init(s->dma_mem[i], M2G_DMA_CAPACITY, &s->dma_trace[i]);
        if (!s->dma[i]) { rc = AEE_EFAILED; goto fail; }
    }
    s->work_mem = memalign(work_queue_alignof(),
                           work_queue_sizeof(MAMBA2_MAX_WORKERS, M2G_WORK_CAPACITY, M2G_WORK_STACK));
    if (!s->work_mem) { rc = AEE_ENOMEMORY; goto fail; }
    s->work = work_queue_init(s->work_mem, MAMBA2_MAX_WORKERS, M2G_WORK_CAPACITY, M2G_WORK_STACK);
    if (!s->work) { rc = AEE_EFAILED; goto fail; }
    s->hmx_mem = memalign(hmx_queue_alignof(), hmx_queue_sizeof(M2G_HMX_CAPACITY, M2G_HMX_STACK));
    if (!s->hmx_mem) { rc = AEE_ENOMEMORY; goto fail; }
    s->hmx = hmx_queue_init(s->hmx_mem, M2G_HMX_CAPACITY, M2G_HMX_STACK, s->resource, &s->hmx_trace);
    if (!s->hmx) { rc = AEE_EFAILED; goto fail; }
    s->stack = memalign(128, M2G_COMPUTE_STACK);
    if (!s->stack) { rc = AEE_ENOMEMORY; goto fail; }
    s->ddr = memalign(128, M2G_DDR_BYTES);
    if (!s->ddr) { rc = AEE_ENOMEMORY; goto fail; }
    *handle = (remote_handle64)(uintptr_t)s;
    return AEE_SUCCESS;
fail:
    session_destroy(s);
    return rc ? rc : AEE_EFAILED;
}

AEEResult diff_gen_iface_close(remote_handle64 handle) {
    m2g_session *s = (m2g_session *)(uintptr_t)handle;
    if (!s) return AEE_EBADPARM;
    session_destroy(s);
    return AEE_SUCCESS;
}

static void compute_thread(void *opaque) {
    m2g_job *j = opaque;
    m2g_session *s = j->s;
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) < 0) { j->status = DIFF_ERR_PLATFORM; return; }
    qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    work_queue_wakeup(s->work);
    hmx_queue_wakeup(s->hmx);
    hmx_queue_flush(s->hmx);
    self_runtime_binding bind = {.work_pool = s->work, .hmx_queue = s->hmx, .n_workers = j->workers,
                                 .vtcm = s->vtcm, .vtcm_bytes = s->vtcm_bytes};
    for (unsigned i = 0; i < j->workers; ++i) bind.dma_queues[i] = s->dma[i];
    if (self_runtime_bind(&s->rt, &bind) != SELF_OK) {
        j->status = DIFF_ERR_PLATFORM;
    } else {
        uint64_t t0 = HAP_perf_get_time_us();
        const self_status st = diff_attn(j->q1, j->q2, j->k1, j->k2, j->v, j->mask, j->out, j->lam, &s->rt,
                                         s->ddr, M2G_DDR_BYTES, s->vtcm, s->vtcm_bytes);
        uint64_t t1 = HAP_perf_get_time_us();
        j->status = st == SELF_OK ? DIFF_OK : M2G_STATUS_BASE + (int)st;
        j->elapsed_us = t1 - t0;
        /* every ticket must be retired before the queues are suspended */
        if (self_runtime_drain(&s->rt) != SELF_OK && j->status == DIFF_OK) j->status = DIFF_ERR_PLATFORM;
    }
    hmx_queue_suspend(s->hmx);
    hmx_queue_flush(s->hmx);
    work_queue_suspend(s->work);
    qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    qurt_hvx_unlock();
}

AEEResult diff_gen_iface_prefill(remote_handle64 handle, unsigned char *slab, int slabLen, uint32 tokens,
                                 uint32 heads, float lam, int32 *status, uint64 *elapsed_us, uint32 *vtcm_bytes) {
    m2g_session *s = (m2g_session *)(uintptr_t)handle;
    if (!s || !status || !elapsed_us || !vtcm_bytes) return AEE_EBADPARM;
    *elapsed_us = 0;
    *vtcm_bytes = s->vtcm_bytes;
    /* the artifact is specialized for one (T, H) */
    if (tokens != DIFF_TOKENS || heads != DIFF_HEADS || !slab) {
        *status = DIFF_ERR_ARGUMENT;
        return AEE_SUCCESS;
    }
    diff_slab_offsets off;
    int st = diff_slab_build(tokens, heads, &off);
    if (st == DIFF_OK && (slabLen < 0 || (size_t)slabLen < off.bytes)) st = DIFF_ERR_SLAB_TOO_SMALL;
    if (st != DIFF_OK) { *status = st; return AEE_SUCCESS; }

    m2g_job j;
    memset(&j, 0, sizeof(j));
    j.s = s;
    j.tokens = tokens;
    j.heads = heads;
    j.workers = MAMBA2_MAX_WORKERS;
    j.lam = lam;
    const size_t qk = (size_t)heads * tokens * DIFF_D * 2u, vb = (size_t)heads * tokens * DIFF_DV * 2u;
#define DIFF_BUF(name, at, n, type) j.name = (self_buffer){.data = slab + off.at, .datatype = type, .bytes = (n)}
    DIFF_BUF(q1, q1, qk, SELF_F16);
    DIFF_BUF(q2, q2, qk, SELF_F16);
    DIFF_BUF(k1, k1, qk, SELF_F16);
    DIFF_BUF(k2, k2, qk, SELF_F16);
    DIFF_BUF(v, v, vb, SELF_F16);
    DIFF_BUF(mask, mask, (size_t)tokens * tokens * 2u, SELF_F16);
    DIFF_BUF(out, out, off.bytes - off.out, SELF_F32);
#undef DIFF_BUF
    j.status = DIFF_ERR_PLATFORM;

    qurt_mutex_lock(&s->mutex);
    int rc = HAP_compute_res_acquire_cached(s->resource, 10000000u);
    if (rc) {
        FARF(ERROR, "diff-gen: acquire_cached rc=0x%08x", (unsigned)rc);
        qurt_mutex_unlock(&s->mutex);
        *status = DIFF_ERR_PLATFORM;
        return AEE_SUCCESS;
    }
    qurt_thread_attr_t ta;
    qurt_thread_attr_init(&ta);
    qurt_thread_attr_set_stack_addr(&ta, s->stack);
    qurt_thread_attr_set_stack_size(&ta, M2G_COMPUTE_STACK);
    qurt_thread_attr_set_priority(&ta, (unsigned short)qurt_thread_get_priority(qurt_thread_get_id()));
    qurt_thread_attr_set_name(&ta, "diff-gen");
    qurt_thread_t tid;
    if (qurt_thread_create(&tid, &ta, compute_thread, &j) == QURT_EOK) {
        int exit_status;
        qurt_thread_join(tid, &exit_status);
    } else {
        j.status = DIFF_ERR_PLATFORM;
    }
    rc = HAP_compute_res_release_cached(s->resource);
    qurt_mutex_unlock(&s->mutex);
    if (rc && j.status == DIFF_OK) j.status = DIFF_ERR_PLATFORM;
    *status = j.status;
    *elapsed_us = j.elapsed_us;
    return AEE_SUCCESS;
}
