/* Minimal reproduction (dev-fa-realinput-20261210): self_hvx_exp2_f16 (library inline body, unchanged) evaluated
 * on many simultaneously live vectors.  Under register pressure the E5 coefficient splat (raw qf16 bits 0x5082) is
 * spilled; the post-RA QFloat spill/refill fixup reloads it as IEEE hf and rewrites vmpy(qf16,qf16) into
 * vmpy(qf16,hf), i.e. E5 becomes 36.06.  Compare -O0 / -O2 / -O2 -mllvm -disable-handle-qfp. */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "self/hvx_vector.h"
#ifndef LIVE
#define LIVE 28
#endif
static HVX_Vector in[LIVE], out[LIVE];
__attribute__((noinline)) void kernel(HVX_Vector *o, const HVX_Vector *x) {
    HVX_Vector v[LIVE];
    for (int i = 0; i < LIVE; ++i) v[i] = x[i];
    for (int i = 0; i < LIVE; ++i) v[i] = self_hvx_exp2_f16(v[i]);
    HVX_Vector s = v[0];
    for (int i = 1; i < LIVE; ++i) s = self_hvx_max_f16(s, v[i]);   /* keep all results live together */
    for (int i = 0; i < LIVE; ++i) o[i] = self_hvx_sub_f16(v[i], self_hvx_sub_f16(s, s));
}
int main(void) {
    _Float16 *p = (_Float16 *)in;
    for (int i = 0; i < LIVE * 64; ++i) p[i] = (_Float16)(-0.0390625f * (float)(i % 128));   /* x in [-4.96, 0] */
    kernel(out, in);
    _Float16 *q = (_Float16 *)out; int bad = 0; double worst = 0;
    for (int i = 0; i < LIVE * 64; ++i) {
        double r = exp2((double)p[i]), e = fabs((double)q[i] - r) / r;
        if (e > 0.02) ++bad; if (e > worst) worst = e;
    }
    printf("LIVE=%d bad=%d/%d worst_rel=%.4f\n", LIVE, bad, LIVE * 64, worst);
    return 0;
}
