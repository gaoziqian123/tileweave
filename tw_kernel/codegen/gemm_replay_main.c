/* main() of the GEMM replay: argv = mode, fill seed, trace, request file, output file (see replay_num.c).  Other operators: -DNT=<tensors> -DCALL=<call of the kernel> */
#ifndef CALL
#define NT 3
#define CALL gemm_prefill_packed(B(0, SELF_F16), B(1, SELF_F16), B(2, SELF_F32), &rt, X, db, vtcm, vb)
#endif
int main(int argc, char **argv) {
    mode = atoi(argv[1]); unsigned fill = atoi(argv[2]); trace = atoi(argv[3]); rs = mode;
    size_t vb = 8u << 20, db = 1 << 20; char *vtcm = memalign(2 << 20, vb), *X = memalign(4096, db); uint32_t h[6], ds[3 * NT]; FILE *f = fopen(argv[4], "rb");
    if (!vtcm || !X || !f || fread(h, 4, 6, f) != 6 || h[1] != NT || fread(ds, 4, 3 * NT, f) != 3 * NT) { printf("bad request\n"); return 3; }
    char *m = memalign(4096, h[2] + 8192); if (!m) { printf("no memory\n"); return 3; }
    for (size_t at = 0; at < h[2];) { size_t n = fread(m + at, 1, h[2] - at > 65536 ? 65536 : h[2] - at, f); if (!n) { printf("short request\n"); return 3; } at += n; } fclose(f);
    fillr(X, db, fill + 6, 0); fillr(vtcm, vb, fill + 7, 1);
    rt.vtcm = (uint8_t *)vtcm; rt.vtcm_bytes = vb; rt.n_workers = 6; rt.generation = 1; rt.native_hmx = &rt; rt.native_work = &rt; for (unsigned i = 0; i < 6; ++i) { rt.workers[i].runtime = &rt; rt.workers[i].tid = i; rt.workers[i].native_dma = &rt; }
#define B(i, t) ({ self_buffer b_; memset(&b_, 0, sizeof b_); b_.data = m + ds[3 * i]; b_.bytes = ds[3 * i + 1]; b_.datatype = t; b_; })
    self_status st = CALL;
    f = fopen(argv[5], "wb"); if (!f) { printf("no output file\n"); return 3; } for (size_t at = 0; at < h[2]; at += 65536) fwrite(m + at, 1, h[2] - at > 65536 ? 65536 : h[2] - at, f); fclose(f);
    printf("status %d pending hmx %lu dma %lu products %lu transfers %lu\n", (int)st, (unsigned long)pendmax[0], (unsigned long)pendmax[1], (unsigned long)nh, (unsigned long)nd); return 0;
}
