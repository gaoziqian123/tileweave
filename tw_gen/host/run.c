/* One call of a block on the host: the generated C as it is, HVX registers in plain C (self/hvx_vector.h).  Buffers stay where they are between calls, so states go on.
 * Every worker starts from the same memory; changes are merged afterwards: a half word changed by two workers is a conflict.  4 KiB guards around every buffer. */
#include <stdio.h>
#include "self/runtime.h"
#include GENERATED
#include <stdlib.h>
enum { G = 4096, NB = 16 };
static struct { char *p; size_t n; } b[NB]; static int nb, conflicts, clash_buffer, guard, dry, inside; static char *V_, *D_, *old[NB], *sum[NB]; static unsigned char *who[NB];
int buffers(void) { return nb; } void *address_of(int i) { return b[i].p; } size_t size_of(int i) { return b[i].n; } int conflicts_(void) { return conflicts; } int clash(void) { return clash_buffer; } int guards(void) { return guard; }
self_status self_buffer_alloc(void *base, size_t cap, size_t *next, size_t bytes, self_dtype t, size_t al, self_buffer *o) {
    if (inside || nb >= NB) return SELF_INVALID;      /* a worker must not take memory: the pointer is shared */
    uintptr_t p = ((uintptr_t)base + *next + G + al - 1) / al * al; if (p + bytes + G > (uintptr_t)base + cap) return SELF_VTCM_TOO_SMALL;
    memset(o, 0, sizeof *o); o->data = (void *)p; o->datatype = t; o->bytes = bytes; *next = p + bytes + G - (uintptr_t)base; b[nb].p = (char *)p; b[nb++].n = bytes; return SELF_OK; }
static void guards_set(void) { for (int k = 0; k < nb; ++k) { memset(b[k].p - G, 0x7F, G); memset(b[k].p + b[k].n, 0x7F, G); } }
self_status self_work_run(self_runtime *r, self_worker_fn f, void *a, unsigned n) {
    if (dry) return SELF_OK;
    guards_set();
    for (int k = 0; k < nb; ++k) { old[k] = malloc(b[k].n); sum[k] = malloc(b[k].n); who[k] = calloc(b[k].n / 2 + 1, 1); memcpy(old[k], b[k].p, b[k].n); memcpy(sum[k], b[k].p, b[k].n); }
    for (unsigned i = 0; i < n; ++i) {
        inside = 1; f(n, i, a); inside = 0;
        for (int k = 0; k < nb; ++k) { uint16_t *p = (void *)b[k].p, *o = (void *)old[k], *m = (void *)sum[k]; for (size_t j = 0; j < b[k].n / 2; ++j) if (p[j] != o[j]) { if (who[k][j]) { ++conflicts; clash_buffer = k; } who[k][j] = 1; m[j] = p[j]; p[j] = o[j]; } }
    }
    for (int k = 0; k < nb; ++k) { memcpy(b[k].p, sum[k], b[k].n); free(old[k]); free(sum[k]); free(who[k]); for (int j = 0; j < G; ++j) if (b[k].p[-1 - j] != 0x7F || b[k].p[b[k].n + j] != 0x7F) guard = k + 1; }
    for (unsigned i = 0; i < n; ++i) if (r->workers[i].status) return r->workers[i].status;
    return SELF_OK; }
self_status self_dma_submit(self_worker_ctx *w, const self_dma_desc *d, self_dma_ticket *t) { return SELF_UNSUPPORTED; }
self_status self_dma_wait(self_worker_ctx *w, self_dma_ticket t) { return SELF_OK; }
self_status self_runtime_drain(self_runtime *r) { return SELF_OK; }
#ifndef FIVE
int run(void *data, size_t bytes, int x0, int x1, int only_addresses) {
    if (!V_) { V_ = aligned_alloc(4096, 8 << 20); D_ = aligned_alloc(4096, 1 << 20); memset(V_, 0x7F, 8 << 20); }
    self_runtime rt; memset(&rt, 0, sizeof rt); rt.native_work = rt.native_hmx = &rt; rt.n_workers = 6; rt.generation = 1; rt.vtcm = (uint8_t *)V_; rt.vtcm_bytes = 8 << 20; for (unsigned i = 0; i < 10; ++i) rt.workers[i] = (self_worker_ctx){&rt, &rt, i, 0, 0, SELF_OK};
    nb = 1; b[0].p = data; b[0].n = bytes; conflicts = guard = 0; dry = only_addresses; self_buffer d; memset(&d, 0, sizeof d); d.data = data; d.bytes = bytes; d.datatype = SELF_F32;
    return program(d, x0, x1, &rt, D_, 1 << 20, V_, 8 << 20);
}
#else
/* a phone block program (five tensors a b c y z, reps, rows, kv) once on the host: bench_gdn.py programs before they go to the phone */
static self_buffer wrap(void *p, size_t n, self_dtype t) { self_buffer x; memset(&x, 0, sizeof x); x.data = p; x.bytes = n; x.datatype = t; return x; }
int run5(void *a, size_t na, void *b_, size_t nb_, void *c, size_t nc, void *y, size_t ny, void *z, size_t nz, int reps, int rows, int kv) {
    if (!V_) { V_ = aligned_alloc(4096, 8 << 20); D_ = aligned_alloc(4096, 1 << 20); memset(V_, 0x7F, 8 << 20); }
    self_runtime rt; memset(&rt, 0, sizeof rt); rt.native_work = rt.native_hmx = &rt; rt.n_workers = 6; rt.generation = 1; rt.vtcm = (uint8_t *)V_; rt.vtcm_bytes = 8 << 20; for (unsigned i = 0; i < 10; ++i) rt.workers[i] = (self_worker_ctx){&rt, &rt, i, 0, 0, SELF_OK};
    nb = 0; conflicts = guard = 0; dry = 0;
    return tw_block_program(wrap(a, na, SELF_F16), wrap(b_, nb_, SELF_F16), wrap(c, nc, SELF_F16), wrap(y, ny, SELF_F32), wrap(z, nz, SELF_F32), reps, rows, kv, &rt, D_, 1 << 20, V_, 8 << 20);
}
#endif
