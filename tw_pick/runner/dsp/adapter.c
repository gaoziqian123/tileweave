/* Block programs on the phone, DSP side.  Queues, runtime, power votes and the thread that runs the program are those of the whole-kernel packages (hexagon/compiler_run).
 * run(): the program is called with no repetition to learn where its buffers are; for every load the inputs are copied there, one repetition runs, the results are copied out
 * (compared on the CPU, runner.cpp); then pairs of runs with few / many repetitions: (t_many - t_few) / (many - few) is one repetition without set-up. */
#include "pick_iface.h"
#include "pick_core.h"
#include "queue/work/native.h"
#include "queue/hmx/native.h"
#include "queue/dma/native.h"
#include "AEEStdErr.h"
#include "HAP_compute_res.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "HAP_dcvs.h"
#include <qurt.h>
#include <qurt_hvx.h>
#include <stdlib.h>
#include <string.h>

enum { WORKERS = 6, DMA_CAPACITY = 256, VTCM = 8 << 20, ARENA = 64 << 20, HEAD = 32, PER_RUN = 3, MOST = 24, PER_BUF = 3 };
typedef struct { qurt_mutex_t mutex; int voted; } session;
static struct { void *p; size_t n; } made[MOST]; static unsigned n_made;

int32_t compiler_generated_status(int32_t status, unsigned line, const char *function, const char *primitive) { (void)line; (void)function; (void)primitive; return status; }
self_status pick_alloc(void *base, size_t capacity, size_t *next, size_t bytes, self_dtype type, size_t alignment, self_buffer *out) {
    self_status s = self_buffer_alloc(base, capacity, next, bytes, type, alignment, out);
    if (s == SELF_OK && n_made < MOST) { made[n_made].p = out->data; made[n_made].n = bytes; ++n_made; }
    return s;
}

static void clock_read(void *ctx, int32_t *w) {
    HAP_power_response_t r;
    memset(&r, 0, sizeof(r)); r.type = HAP_power_get_clk_Freq; w[0] = HAP_power_get(ctx, &r); w[1] = (int32_t)r.clkFreqHz;
    memset(&r, 0, sizeof(r)); r.type = HAP_power_get_hmx_core_clk_Freq; w[2] = HAP_power_get(ctx, &r); w[3] = (int32_t)r.clkFreqHz;
}
static void flush(const void *p, size_t n) { qurt_mem_cache_clean((qurt_addr_t)p, n, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); }

typedef struct {
    const pick_entry *e; self_buffer d; self_runtime *rt; void *ddr, *vtcm; size_t vtcm_bytes; unsigned samples, target_us, loads, n_bufs; const uint32_t *bufs; uint8_t *data; void *ctx;
    uint64_t *out; unsigned cap; self_status status;
} job_t;

static self_status once(job_t *j, int32_t reps, uint64_t *ticks, uint64_t *cycles) {
    qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);      /* a run does not depend on what the one before left in the caches */
    n_made = 0;
    uint64_t c0 = HAP_perf_get_pcycles(), t0 = HAP_perf_get_qtimer_count();
    self_status s = j->e->fn(j->d, reps, 0, j->rt, j->ddr, ARENA, j->vtcm, j->vtcm_bytes), d = self_runtime_drain(j->rt);
    for (unsigned i = 0; i < WORKERS; ++i) dma_queue_flush(j->rt->workers[i].native_dma);
    uint64_t t1 = HAP_perf_get_qtimer_count(), c1 = HAP_perf_get_pcycles();
    *ticks = t1 - t0; *cycles = c1 - c0; return s != SELF_OK ? s : d;
}
/* bufs: per buffer of the program {bytes, given, asked}.  data: the given buffers of load 0, 1, .., then room for the asked ones of load 0, 1, ..
 * out: [0] magic [1] status [2] few [3] many [4] number of runs [5] what went wrong with the buffers (0: nothing) [8..11] clocks before [12..15] after; from HEAD: reps, ticks, pcycles per run */
static void measure(void *opaque) {
    job_t *j = opaque; uint64_t *o = j->out, t, c; int32_t w[4]; unsigned n = 0; size_t in = 0, all = 0;
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) < 0) { j->status = SELF_PLATFORM_ERROR; return; }
    clock_read(j->ctx, w); for (int i = 0; i < 4; ++i) o[8 + i] = (uint32_t)w[i];
    self_status s = once(j, 0, &t, &c);
    if (s == SELF_OK && n_made != j->n_bufs) { o[5] = 1000 + n_made; s = SELF_INVALID; }
    for (unsigned k = 0; s == SELF_OK && k < j->n_bufs; ++k) { if (made[k].n != j->bufs[PER_BUF * k]) { o[5] = 1 + k; s = SELF_INVALID; } if (j->bufs[PER_BUF * k + 1]) in += made[k].n; }
    const uint8_t *from = j->data; uint8_t *to = j->data + in * j->loads;
    for (unsigned l = 0; s == SELF_OK && l < j->loads; ++l) {
        for (unsigned k = 0; k < j->n_bufs; ++k) { if (j->bufs[PER_BUF * k + 1]) { memcpy(made[k].p, from, made[k].n); from += made[k].n; } else memset(made[k].p, 0x7F, made[k].n); }
        s = once(j, 1, &t, &c);
        for (unsigned k = 0; k < j->n_bufs; ++k) if (j->bufs[PER_BUF * k + 2]) { memcpy(to, made[k].p, made[k].n); to += made[k].n; all += made[k].n; }
    }
    flush(j->data + in * j->loads, all);
    int32_t few = 1, many = 4;
    if (s == SELF_OK && j->samples) {
        /* many repetitions take target_us or four times the set-up, if that is longer */
        uint64_t t4, tn; int32_t next = 16; s = once(j, 4, &t4, &c); if (s == SELF_OK) s = once(j, 4, &t4, &c);
        for (int k = 0; s == SELF_OK && k < 6; ++k) {
            many = next; s = once(j, many, &tn, &c); if (s != SELF_OK) break;
            double per = tn > t4 + 2 ? (double)(tn - t4) / (many - 4) : 2.0 / (many - 4), setup = (double)t4 - 4 * per, want = j->target_us * 19.2;
            if (want < 4 * setup) want = 4 * setup;
            want /= per; if (want > 1000000) want = 1000000;
            next = ((int32_t)(want / 4) + 1) * 4; if (next < 8) next = 8;
            if (next <= many * 5 / 4) { many = next; break; }
            if (next > many * 64) next = many * 64;
        }
        few = many / 4;
    }
    o[2] = few; o[3] = many;
    for (unsigned k = 0; s == SELF_OK && k < j->samples; ++k)                                    /* pairs, the order alternating */
        for (unsigned i = 0; s == SELF_OK && i < 2 && HEAD + PER_RUN * (n + 1) <= j->cap; ++i) { int32_t r = (k + i) & 1 ? many : few; s = once(j, r, &t, &c); uint64_t *p = o + HEAD + PER_RUN * n++; p[0] = r; p[1] = t; p[2] = c; }
    o[4] = n; clock_read(j->ctx, w); for (int i = 0; i < 4; ++i) o[12 + i] = (uint32_t)w[i];
    o[1] = (uint64_t)(int64_t)s; j->status = s; qurt_hvx_unlock();
}

AEEResult pick_iface_open(const char *uri, remote_handle64 *handle) {
    (void)uri; session *s = calloc(1, sizeof(*s)); if (!handle || !s) return AEE_ENOMEMORY;
    qurt_mutex_init(&s->mutex); *handle = (uintptr_t)s; return 0;
}
/* The vote sequence of compiler_run, COMPILER_POWER_PROFILE=2 (C). */
AEEResult pick_iface_power_on(remote_handle64 handle, int32 *words, int wordsLen) {
    session *s = (void *)(uintptr_t)handle; if (!s || !words || wordsLen < 16) return AEE_EBADPARM;
    memset(words, 0, wordsLen * sizeof(*words)); clock_read(s, (int32_t *)words + 8);
    HAP_power_request_t p; int error;
    memset(&p, 0, sizeof(p)); p.type = HAP_power_set_HVX; p.hvx.power_up = 1; error = words[0] = HAP_power_set(s, &p); if (error) return error;
    memset(&p, 0, sizeof(p)); p.type = HAP_power_set_HMX; p.hmx.power_up = 1; error = words[1] = HAP_power_set(s, &p); if (error) return error;
    s->voted = 1;
    memset(&p, 0, sizeof(p)); p.type = HAP_power_set_HMX_v2; p.hmx_v2.set_power = 1; p.hmx_v2.power_up = 1; p.hmx_v2.set_clock = 1;
    p.hmx_v2.min_corner = p.hmx_v2.max_corner = p.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX; p.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
    error = words[2] = HAP_power_set(s, &p); if (error) return error;
    memset(&p, 0, sizeof(p)); p.type = HAP_power_set_DCVS_v3; p.dcvs_v3.set_dcvs_enable = 1; p.dcvs_v3.dcvs_enable = 0;
    p.dcvs_v3.set_bus_params = 1; p.dcvs_v3.bus_params.min_corner = p.dcvs_v3.bus_params.max_corner = p.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    p.dcvs_v3.set_core_params = 1; p.dcvs_v3.core_params.min_corner = p.dcvs_v3.core_params.max_corner = p.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    p.dcvs_v3.set_sleep_disable = 1; p.dcvs_v3.sleep_disable = 1;
    error = words[3] = HAP_set_dcvs_v3_protected_bus_corners(&p, 1); if (error) return error;
    error = words[4] = HAP_power_set(s, &p); if (error) return error;
    clock_read(s, (int32_t *)words + 12); return 0;
}
/* Wait until core and HMX clock give the same two values ten times in a row, not counting the first 100 ms (power-up ramp: <= 50 ms on the v81 phone), or max_ms is over; no fixed value is asked for.  words: ok, ms, reads, core Hz, HMX Hz */
AEEResult pick_iface_settle(remote_handle64 handle, uint32 max_ms, int32 *words, int wordsLen) {
    if (!handle || !words || wordsLen < 8) return AEE_EBADPARM;
    memset(words, 0, wordsLen * sizeof(*words)); uint64_t t0 = HAP_perf_get_time_us(); int run = 0, n = 0; int32_t w[4], last[2] = {0, 0};
    do { clock_read((void *)(uintptr_t)handle, w); ++n; run = HAP_perf_get_time_us() - t0 >= 100000 && !w[0] && !w[2] && w[1] > 0 && w[3] > 0 && w[1] == last[0] && w[3] == last[1] ? run + 1 : 0; last[0] = w[1]; last[1] = w[3]; if (run >= 10) break; qurt_timer_sleep(2000); } while (HAP_perf_get_time_us() - t0 < (uint64_t)max_ms * 1000);
    words[0] = run >= 10; words[1] = (int32)((HAP_perf_get_time_us() - t0) / 1000); words[2] = n; words[3] = w[1]; words[4] = w[3]; return 0;
}
AEEResult pick_iface_info(remote_handle64 handle, uint32 index, unsigned char *id, int idLen, uint32 *count) {
    if (!handle || !count || idLen < 64) return AEE_EBADPARM;
    *count = pick_count; memset(id, 0, idLen); if (index < pick_count) strncpy((char *)id, pick_table[index].id, idLen - 1); return 0;
}
AEEResult pick_iface_close(remote_handle64 handle) {
    session *s = (void *)(uintptr_t)handle; if (!s) return AEE_EBADPARM; int error = 0, h = 0; HAP_power_request_t p;
    if (s->voted) { memset(&p, 0, sizeof(p)); p.type = HAP_power_set_HMX; error = HAP_power_set(s, &p); memset(&p, 0, sizeof(p)); p.type = HAP_power_set_HVX; h = HAP_power_set(s, &p); }
    qurt_mutex_destroy(&s->mutex); free(s); return error ? error : h;
}

/* slab: DDR of the program (ARENA), one page for its tensor argument, then the data */
AEEResult pick_iface_run(remote_handle64 handle, unsigned char *slab, int slabLen, uint32 index, uint32 loads, const uint32 *bufs, int bufsLen, uint32 samples, uint32 target_us, uint64 *out, int outLen) {
    session *s = (void *)(uintptr_t)handle;
    if (!s || !s->voted || !slab || ((uintptr_t)slab & 127) || index >= pick_count || !out || outLen < HEAD + PER_RUN || bufsLen % PER_BUF || bufsLen > PER_BUF * MOST) return AEE_EBADPARM;
    size_t need = ARENA + 4096; for (int k = 0; k < bufsLen; k += PER_BUF) need += (size_t)bufs[k] * loads * (!!bufs[k + 1] + !!bufs[k + 2]);
    if ((size_t)slabLen < need) return AEE_EBADPARM;
    memset(out, 0, outLen * sizeof(*out)); out[0] = 0x5049434Bu; out[1] = (uint64_t)-1000;
    job_t j = {.e = &pick_table[index], .ddr = slab, .samples = samples, .target_us = target_us, .loads = loads, .n_bufs = bufsLen / PER_BUF, .bufs = bufs, .data = slab + ARENA + 4096, .ctx = s, .out = out, .cap = outLen, .status = SELF_PLATFORM_ERROR};
    size_t off = ARENA; if (self_buffer_alloc(slab, slabLen, &off, 256, SELF_F32, 128, &j.d) != SELF_OK) return AEE_EBADPARM;
    qurt_mutex_lock(&s->mutex);
    int error = AEE_ENOMEMORY; unsigned resource = 0; void *work_mem = NULL, *hmx_mem = NULL, *stack = NULL, *dma_mem[WORKERS] = {0};
    dma_queue_t dma[WORKERS] = {0}; struct htp_thread_trace dma_trace[WORKERS] = {0}, trace = {0}; work_queue_t work = NULL; hmx_queue_t hmx = NULL;
    compute_res_attr_t attr; HAP_compute_res_attr_init(&attr); HAP_compute_res_attr_set_serialize(&attr, 0); HAP_compute_res_attr_set_vtcm_param_v2(&attr, VTCM, VTCM, VTCM); HAP_compute_res_attr_set_hmx_param(&attr, 1);
    resource = HAP_compute_res_acquire(&attr, 1000000); if (!resource) goto done;
    unsigned actual = 0; if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &j.vtcm, &actual) || actual < VTCM) goto done;
    j.vtcm_bytes = actual;
    for (unsigned i = 0; i < WORKERS; ++i) { dma_mem[i] = memalign(dma_queue_alignof(), dma_queue_sizeof(DMA_CAPACITY)); if (!dma_mem[i] || !(dma[i] = dma_queue_init(dma_mem[i], DMA_CAPACITY, &dma_trace[i]))) goto done; }
    work_mem = memalign(work_queue_alignof(), work_queue_sizeof(WORKERS, 8, 32768)); hmx_mem = memalign(hmx_queue_alignof(), hmx_queue_sizeof(32, 16384));
    if (!work_mem || !hmx_mem || !(work = work_queue_init(work_mem, WORKERS, 8, 32768))) goto done;
    qurt_thread_t caller = qurt_thread_get_id(); int priority = qurt_thread_get_priority(caller);   /* the sleeping HMX executor must preempt the polling workers */
    if (qurt_thread_set_priority(caller, priority > 1 ? priority - 1 : 1)) goto done;
    hmx = hmx_queue_init(hmx_mem, 32, 16384, resource, &trace); if (qurt_thread_set_priority(caller, priority) || !hmx) goto done;
    self_runtime rt; self_runtime_binding bind = {.work_pool = work, .hmx_queue = hmx, .n_workers = WORKERS, .vtcm = j.vtcm, .vtcm_bytes = actual};
    for (unsigned i = 0; i < WORKERS; ++i) bind.dma_queues[i] = dma[i];
    if (self_runtime_bind(&rt, &bind) != SELF_OK) { error = AEE_EFAILED; goto done; }
    j.rt = &rt; stack = memalign(128, 65536); if (!stack) goto done;
    qurt_thread_attr_t ta; qurt_thread_attr_init(&ta); qurt_thread_attr_set_stack_addr(&ta, stack); qurt_thread_attr_set_stack_size(&ta, 65536); qurt_thread_attr_set_priority(&ta, priority); qurt_thread_attr_set_name(&ta, "pick-main");
    qurt_thread_t th; if (qurt_thread_create(&th, &ta, measure, &j)) { error = AEE_EFAILED; goto done; }
    int ts; qurt_thread_join(th, &ts); error = 0;
done:
    if (work) work_queue_suspend(work);
    if (hmx) { hmx_queue_suspend(hmx); hmx_queue_flush(hmx); hmx_queue_free(hmx); }
    if (work) work_queue_free(work);
    for (unsigned i = 0; i < WORKERS; ++i) { if (dma[i]) dma_queue_free(dma[i]); free(dma_mem[i]); }
    free(stack); free(hmx_mem); free(work_mem); if (resource) HAP_compute_res_release(resource);
    qurt_mutex_unlock(&s->mutex); return error;
}
