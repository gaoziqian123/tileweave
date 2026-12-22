/* One test program on hexagon-sim: the generated C is included unmodified, the worker code runs for real, one worker after the other.
 * Every allocation gets a guard of 4 KiB on both sides.  Inputs go into the buffers at allocation and before each call of the block; after each call
 * all buffers are written to the output file.  Every worker of a call starts from the same memory and the changes are put together afterwards: a half word
 * changed by two workers is a conflict, and a worker that relies on the result of another one gets a wrong result.
 * argv: input file, output file.   input: u32 {buffers, calls}, u32 bytes[buffers], contents of the buffers (buffer 0 is the DDR tensor), then per call u32 {buffer, bytes} + new content
 * output: per call all buffers; text: one line "CALL i conflicts c buffer b guard g buffer b cycles n" */
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_sim_timer.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include GEN_C
enum { G = 4096, NB = 16 };
static self_runtime rt; static FILE *in, *out;
static struct { char *p, *old, *sum; unsigned char *who; uint32_t n, want; } b[NB]; static unsigned nb, have, calls, done;
static void rd(void *p, size_t n) { for (size_t at = 0; at < n;) { size_t k = fread((char *)p + at, 1, n - at > 65536 ? 65536 : n - at, in); if (!k) { printf("short input\n"); exit(3); } at += k; } }
static void *mem(size_t n) { void *p = memalign(4096, n); if (!p) { printf("no memory\n"); exit(3); } return p; }
static char **first;                                                                                   /* first contents, read before the program starts */
static void take(char *p, size_t n) {
    if (have >= nb || b[have].want != n) { printf("buffer %u has %lu bytes, the test expects %lu\n", have, (unsigned long)n, (unsigned long)(have < nb ? b[have].want : 0)); exit(3); }
    b[have].p = p; b[have].n = n; b[have].old = mem(n); b[have].sum = mem(n); b[have].who = mem(n / 2); memset(p - G, 0x7F, G); memset(p + n, 0x7F, G); memcpy(p, first[have], n); ++have;
}
self_status self_buffer_alloc(void *base, size_t cap, size_t *next, size_t bytes, self_dtype t, size_t al, self_buffer *o) {
    uintptr_t p = ((uintptr_t)base + *next + G + al - 1) / al * al; if (p + bytes + G > (uintptr_t)base + cap) return SELF_VTCM_TOO_SMALL;
    memset(o, 0, sizeof *o); o->data = (void *)p; o->datatype = t; o->bytes = bytes; *next = p + bytes + G - (uintptr_t)base; take((char *)p, bytes); return SELF_OK; }
self_status self_work_run(self_runtime *r, self_worker_fn f, void *a, unsigned n) {
    uint32_t h[2]; unsigned clash = 0, cb = 0, guard = 0, gb = 0; unsigned long long most = 0;
    if (done >= calls || have != nb) { printf("unexpected call\n"); exit(3); }
    rd(h, 8); rd(b[h[0]].p, h[1]);
    for (unsigned k = 0; k < nb; ++k) { memcpy(b[k].old, b[k].p, b[k].n); memcpy(b[k].sum, b[k].p, b[k].n); memset(b[k].who, 0, b[k].n / 2); }
    for (unsigned i = 0; i < n; ++i) {
        unsigned long long t = hexagon_sim_read_pcycles(); f(n, i, a); t = hexagon_sim_read_pcycles() - t; if (t > most) most = t;
        for (unsigned k = 0; k < nb; ++k) for (size_t q = 0; q < b[k].n; q += 128) {
            size_t w = b[k].n - q < 128 ? b[k].n - q : 128; if (!memcmp(b[k].p + q, b[k].old + q, w)) continue;
            uint16_t *p = (uint16_t *)(b[k].p + q), *o = (uint16_t *)(b[k].old + q), *m = (uint16_t *)(b[k].sum + q); unsigned char *y = b[k].who + q / 2;
            for (size_t j = 0; j < w / 2; ++j) if (p[j] != o[j]) { if (y[j] && !clash++) cb = k; y[j] = 1; m[j] = p[j]; p[j] = o[j]; }
        }
    }
    for (unsigned k = 0; k < nb; ++k) memcpy(b[k].p, b[k].sum, b[k].n);
    for (unsigned k = 0; k < nb; ++k) for (int j = 0; j < G; ++j) if (b[k].p[-1 - j] != 0x7F || b[k].p[b[k].n + j] != 0x7F) { if (!guard++) gb = k; }
    for (unsigned k = 0; k < nb; ++k) for (size_t at = 0; at < b[k].n; at += 65536) fwrite(b[k].p + at, 1, b[k].n - at > 65536 ? 65536 : b[k].n - at, out);
    printf("CALL %u conflicts %u buffer %u guard %u buffer %u cycles %llu\n", done++, clash, cb, guard, gb, most);
    for (unsigned i = 0; i < n; ++i) if (rt.workers[i].status != SELF_OK) return rt.workers[i].status;
    return SELF_OK; }
self_status self_dma_submit(self_worker_ctx *w, const self_dma_desc *d, self_dma_ticket *t) { printf("the block started a transfer\n"); return SELF_UNSUPPORTED; }
self_status self_dma_wait(self_worker_ctx *w, self_dma_ticket t) { return SELF_OK; }
self_status self_runtime_drain(self_runtime *r) { return SELF_OK; }
int main(int argc, char **argv) {
    uint32_t h[2]; enum { D = 1 << 20, V = 8 << 20 }; char *vtcm = mem(V), *ddr = mem(D); in = fopen(argv[1], "rb"); out = fopen(argv[2], "wb"); if (!in || !out) { printf("no file\n"); return 3; }
    rd(h, 8); nb = h[0]; calls = h[1]; if (nb > NB) return 3; first = mem(sizeof(char *) * NB);
    for (unsigned k = 0; k < nb; ++k) rd(&b[k].want, 4);
    for (unsigned k = 0; k < nb; ++k) { first[k] = mem(b[k].want); rd(first[k], b[k].want); }
    memset(vtcm, 0x7F, V); memset(ddr, 0x7F, D);
    rt.vtcm = (uint8_t *)vtcm; rt.vtcm_bytes = V; rt.n_workers = 6; rt.generation = 1; rt.native_work = &rt; rt.native_hmx = &rt; for (unsigned i = 0; i < 6; ++i) { rt.workers[i].runtime = &rt; rt.workers[i].tid = i; rt.workers[i].native_dma = &rt; }
    self_buffer d; memset(&d, 0, sizeof d); d.data = (char *)mem(b[0].want + 2 * G) + G; d.bytes = b[0].want; d.datatype = DTYPE; take(d.data, d.bytes);
    self_status s = program(d, &rt, ddr, D, vtcm, V); fclose(out); printf("status %d calls %u\n", (int)s, done); return 0;
}
