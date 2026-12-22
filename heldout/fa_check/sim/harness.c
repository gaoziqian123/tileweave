/* Diagnostic hexagon-sim harness (dev-fa-realinput-20261210): runs one generated FA prefill
 * softmax worker (unmodified generated C, #included) on host-supplied scores/mask and dumps
 * probabilities / maxima / sums.  Build: -DGEN_C="path" -DFUNC=softmax_worker_NNN */
#include GEN_C
#include <stdio.h>
#include <stdlib.h>
#define ALN(n) (((n) + 4095) & ~(size_t)4095)
static char *vtcm_next;
static void vtcm_init(void) {
    unsigned cfg; __asm__ volatile("%0 = cfgbase" : "=r"(cfg));
    volatile unsigned *table = (volatile unsigned *)(uintptr_t)(cfg << 16);
    vtcm_next = (char *)(uintptr_t)(table[0x38 / 4] << 16);
    printf("vtcm base %p size field %u\n", (void *)vtcm_next, table[0x3c / 4]);
}
static void *xa(size_t n) { char *p = vtcm_next; vtcm_next += ALN(n); memset(p, 0, ALN(n)); return p; }
static self_buffer mk(void *p, size_t n) { self_buffer b; memset(&b, 0, sizeof b); b.data = p; b.bytes = n; return b; }
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"); if (!f) { printf("no input\n"); return 1; }
    int32_t hdr[6]; fread(hdr, 4, 6, f); vtcm_init();
    int rows = hdr[0], kv = hdr[1], BC = hdr[2], BR = hdr[3], workers = hdr[4], ralloc = hdr[5];
    size_t sb = (size_t)ralloc * BC * 2, mb = (size_t)4 * BR * BC * 2, xb = (size_t)workers * 2 * ((BC + 127) / 128 * 128) * 2;
    size_t mx = (size_t)((ralloc + 63) / 64 * 64) * 4, db = (size_t)(ralloc / 32) * 2048;
    void *S = xa(sb), *P = xa(sb), *M = xa(mb), *X = xa(xb), *MA = xa(mx), *SU = xa(mx), *DG = xa(db);
    fread(S, 1, sb, f); fread(M, 1, mb, f); fread(MA, 1, mx, f); fread(SU, 1, mx, f); fclose(f);
    for (int t = 0; t < workers; ++t) {
        self_status st = FUNC(t, workers, mk(S, sb), 0, mk(P, sb), 0, mk(MA, mx), mk(SU, mx), mk(DG, db), 0,
                              mk(M, mb), 0, mk(X, xb), rows, kv, BC, 0, 0, 0, 0, 0);
        if (st != SELF_OK) { printf("status %d tid %d\n", (int)st, t); return 2; }
    }
    FILE *o = fopen(argv[2], "wb"); fwrite(P, 1, sb, o); fwrite(MA, 1, mx, o); fwrite(SU, 1, mx, o); fwrite(DG, 1, db, o); fwrite(X, 1, xb, o); fclose(o);
    printf("ok rows=%d kv=%d BC=%d\n", rows, kv, BC);
    return 0;
}
