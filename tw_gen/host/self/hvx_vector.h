#pragma once
/* Host stand-in for the HVX register layer of the self library (only the calls that fa_prefill uses): every lane in plain C, IEEE rounding.  No Hexagon simulator.
   Rounding of qf16 / qf32 steps on the phone can differ by an ulp; the layout, the order of work, the masks and the special values are what is tested here. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <assert.h>
typedef union { _Float16 h[64]; uint16_t u[64]; int16_t i[64]; float f[32]; uint32_t w[32]; uint8_t b[128]; } __attribute__((aligned(128))) self_hvx_vec;
typedef struct { self_hvx_vec lo, hi; } self_hvx_vec_pair;
#define FN static inline
#define V self_hvx_vec
#define W self_hvx_vec_pair
#define H64 for (int k = 0; k < 64; ++k)
#define F32 for (int k = 0; k < 32; ++k)
FN V self_hvx_zero(void) { V r; memset(&r, 0, 128); return r; }
FN V self_hvx_splat_f16_bits(uint16_t x) { V r; H64 r.u[k] = x; return r; }
FN V self_hvx_splat_f32(float x) { V r; F32 r.f[k] = x; return r; }
FN V self_hvx_load128(const void *p) { assert(!((uintptr_t)p & 127)); V r; memcpy(&r, p, 128); return r; }
FN void self_hvx_store128(void *p, V v) { assert(!((uintptr_t)p & 127)); memcpy(p, &v, 128); }
FN V self_hvx_low(W p) { return p.lo; }
FN V self_hvx_high(W p) { return p.hi; }
FN W self_hvx_combine(V lo, V hi) { W r = {lo, hi}; return r; }
FN V self_hvx_add_f16(V a, V b) { H64 a.h[k] = (_Float16)(a.h[k] + b.h[k]); return a; }
FN V self_hvx_sub_f16(V a, V b) { H64 a.h[k] = (_Float16)(a.h[k] - b.h[k]); return a; }
FN V self_hvx_mul_f16(V a, V b) { H64 a.h[k] = (_Float16)(a.h[k] * b.h[k]); return a; }
FN V self_hvx_sub_native_f16(V a, V b) { return self_hvx_sub_f16(a, b); }
FN V self_hvx_add_f32(V a, V b) { F32 a.f[k] += b.f[k]; return a; }
FN V self_hvx_mul_f32(V a, V b) { F32 a.f[k] *= b.f[k]; return a; }
FN V self_hvx_sub_f32(V a, V b) { F32 a.f[k] -= b.f[k]; return a; }
FN V self_hvx_max_f16(V a, V b) { H64 if (b.h[k] > a.h[k] || a.h[k] != a.h[k]) a.h[k] = b.h[k]; return a; }
FN V self_hvx_select_gt_f16(V v, V m, V t, unsigned n, V f) { H64 if (!(k < (int)n && m.h[k] > t.h[k])) v.u[k] = f.u[k]; return v; }
FN V self_hvx_select_gt_f32(V yes, V a, V b, V no) { F32 if (!(a.f[k] > b.f[k])) yes.w[k] = no.w[k]; return yes; }   /* 2026-12-21: as hvx_vector_impl.h vmux(vcmp_gt sf) */
FN V self_hvx_keep_f16(V v, unsigned n, V f) { H64 if (k >= (int)n) v.u[k] = f.u[k]; return v; }
FN W self_hvx_zip_f16(V a, V b) { W r; F32 { r.lo.u[2*k] = a.u[k]; r.lo.u[2*k+1] = b.u[k]; r.hi.u[2*k] = a.u[32+k]; r.hi.u[2*k+1] = b.u[32+k]; } return r; }
FN W self_hvx_unzip_f16(V a, V b) { W r; F32 { r.lo.u[k] = a.u[2*k]; r.lo.u[32+k] = b.u[2*k]; r.hi.u[k] = a.u[2*k+1]; r.hi.u[32+k] = b.u[2*k+1]; } return r; }
FN V self_hvx_interleave_halves_f16(V a) { V r; F32 { r.u[2*k] = a.u[k]; r.u[2*k+1] = a.u[32+k]; } return r; }
FN W self_hvx_shuffle_words(V lo, V hi, unsigned g) { uint32_t o[64]; assert(g && g <= 16 && !(g & (g - 1))); for (unsigned k = 0; k < 32 / g; ++k) { memcpy(o + 2*k*g, lo.w + k*g, 4*g); memcpy(o + (2*k+1)*g, hi.w + k*g, 4*g); } W r; memcpy(&r, o, 256); return r; }
FN V self_hvx_rotate(V v, unsigned n) { V r; for (int k = 0; k < 128; ++k) r.b[k] = v.b[(k + n) & 127]; return r; }
FN V self_hvx_replicate_f16(V v, unsigned l) { return self_hvx_splat_f16_bits(v.u[l & 63]); }
FN float self_hvx_get_f32(V v, unsigned l) { return v.f[l & 31]; }
FN W self_hvx_convert_f16_f32(V v) { W r; F32 { r.lo.f[k] = v.h[k]; r.hi.f[k] = v.h[32+k]; } return r; }
FN W self_hvx_convert_f16_f32_rebias_compat(V v) { return self_hvx_convert_f16_f32(v); }
FN W self_hvx_unpack_pair_f16_f32(V v) { W r; F32 { r.lo.f[k] = v.h[2*k]; r.hi.f[k] = v.h[2*k+1]; } return r; }
FN V self_hvx_convert_f32_f16(V a, V b) { V r; F32 { r.h[k] = (_Float16)a.f[k]; r.h[32+k] = (_Float16)b.f[k]; } return r; }
FN V self_hvx_convert_f32_f16_vcvt(V a, V b) { return self_hvx_convert_f32_f16(a, b); }
FN float self_hvx_convert_scalar_f16_f32_compat(uint16_t x) { _Float16 h; memcpy(&h, &x, 2); return h; }
FN W self_hvx_mpyacc_f32_f16(W a, V x, V y) { F32 { a.lo.f[k] += (float)x.h[2*k] * (float)y.h[2*k]; a.hi.f[k] += (float)x.h[2*k+1] * (float)y.h[2*k+1]; } return a; }
FN V self_hvx_inverse_f32(V v) { F32 v.f[k] = 1.0f / v.f[k]; return v; }
FN int16_t mpy_rnd(int a, int b) { int x = (2 * a * b + 0x8000) >> 16; return x > 32767 ? 32767 : x < -32768 ? -32768 : x; }
FN V self_hvx_exp2_neg_fixed_f16(V x) {      /* the v79 branch of tune/lib/exp2-v79.patch, step by step */
    H64 {
        uint16_t z = x.u[k] & 0x7FFF, s; if (z > 0x4E40) z = 0x4E40;
        s = z + 0x2800; _Float16 y; memcpy(&y, &s, 2);
        int16_t t = (int16_t)(float)y, rho = t & 0x3FF, r15 = rho << 5, r = mpy_rnd(r15, -2645) + 15210; r = mpy_rnd(r, r15) - 12573;
        uint16_t b = (uint16_t)(0x6400 - t + mpy_rnd(r, rho)); memcpy(&y, &b, 2); x.h[k] = (_Float16)((double)y / 1024);
    }
    return x;
}
FN V self_hvx_exp2_f16(V x) { H64 x.h[k] = (_Float16)exp2((double)x.h[k]); return x; }
FN V self_hvx_insert_bytes(V d, V s, int lo, int hi) { for (int k = lo < 0 ? 0 : lo; k < hi && k < 128; ++k) d.b[k] = s.b[k]; return d; }
FN V self_hvx_reduce_max_f16x4(V a, V b, V c, V d) { V r, *p[4] = {&a, &b, &c, &d}; for (int j = 0; j < 4; ++j) { _Float16 m = p[j]->h[0]; H64 if (p[j]->h[k] > m) m = p[j]->h[k]; for (int k = j; k < 64; k += 4) r.h[k] = m; } return r; }
FN V self_hvx_lane_sum_add_qf32(V s, V v) { F32 s.f[k] += (float)v.h[2*k] + (float)v.h[2*k+1]; return s; }
FN V self_hvx_lane_sum_x4_qf32(V a, V b, V c, V d) { V r, *p[4] = {&a, &b, &c, &d}; for (int j = 0; j < 4; ++j) { float m = 0; F32 m += p[j]->f[k]; for (int k = j; k < 32; k += 4) r.f[k] = m; } return r; }
FN void self_hvx_scatter_diagonal_f16(void *dst, V v) { F32 ((uint16_t *)dst)[(k / 2) * 64 + 2 * k + (k & 1)] = v.u[k]; }
FN void self_hvx_fill_scales_f16(void *dst, uint16_t s) { uint16_t *p = dst; for (int k = 0; k < 64; ++k) p[k] = 0; for (int k = 0; k < 32; ++k) { p[2*k] = s; p[2*k+1] = 0; } memset(p + 64, 0, 128); }
/* added 2026-12-20 for tileweave/tw_gen */
FN V self_hvx_replicate_f32(V v, unsigned l) { return self_hvx_splat_f32(v.f[l & 31]); }
FN V self_hvx_reduce_max_f16(V a) { _Float16 m = a.h[0]; H64 if (a.h[k] > m) m = a.h[k]; H64 a.h[k] = m; return a; }
FN V self_hvx_sum_accumulate_f16(V s, V v) { return self_hvx_lane_sum_add_qf32(s, v); }
FN V self_hvx_sum_finish_f32(V a) { float m = 0; F32 m += a.f[k]; return self_hvx_splat_f32(m); }
/* added 2026-12-21 derive-allops2 for tileweave/tw_gen: float32 reductions and the float32 exp / log of the block language (hvx_vector_impl.h,
   hvx_math_ext.h).  The reduce trees rotate and add as the device code does (IEEE float adds); exp / log are libm in double, rounded once
   (the device polynomials differ by a few ulp: a stand-in, as for exp2) */
FN V self_hvx_ror_f32_(V v, unsigned bytes) { V r; for (int k = 0; k < 128; ++k) r.b[k] = v.b[(k + bytes) & 127]; return r; }
FN V self_hvx_reduce_sum_f32(V v) { for (unsigned b = 64; b >= 4; b >>= 1) v = self_hvx_add_f32(v, self_hvx_ror_f32_(v, b)); return v; }
FN V self_hvx_reduce_sum_f32_ascending(V v) { for (unsigned b = 4; b < 128; b <<= 1) v = self_hvx_add_f32(v, self_hvx_ror_f32_(v, b)); return v; }
FN V self_hvx_add_f32_qf32_round(V a, V b) { return self_hvx_add_f32(a, b); }
FN V self_hvx_materialize_f32(V v) { return v; }
FN V self_hvx_max_f32(V a, V b) { F32 if (b.f[k] > a.f[k] || a.f[k] != a.f[k]) a.f[k] = b.f[k]; return a; }
FN V self_hvx_min_f32(V a, V b) { F32 if (b.f[k] < a.f[k] || a.f[k] != a.f[k]) a.f[k] = b.f[k]; return a; }
FN V self_hvx_neg_f32(V a) { F32 a.f[k] = -a.f[k]; return a; }
FN V self_hvx_abs_f32(V a) { F32 a.f[k] = fabsf(a.f[k]); return a; }
FN V self_hvx_keep_f32(V v, unsigned n, V f) { F32 if (k >= (int)n) v.w[k] = f.w[k]; return v; }
FN V self_hvx_exp_f32(V v) { F32 v.f[k] = (float)exp((double)v.f[k]); return v; }
FN V self_hvx_exp_flush_f32(V v, int l) { v = self_hvx_exp_f32(v); F32 if (v.f[k] < ldexpf(1.0f, l)) v.f[k] = 0.0f; return v; }
FN V self_hvx_log_f32(V v) { F32 v.f[k] = (float)log((double)v.f[k]); return v; }
/* added 2026-12-22 derive-highlevel for tileweave/tw_gen: lane shift, 4-way float32 lane sum, float32 rows -> float16 tile register */
FN V self_hvx_align_bytes(V high, V low, unsigned n) { V r; for (int k = 0; k < 128; ++k) r.b[k] = k < (int)n ? low.b[128 - n + k] : high.b[k - n]; return r; }
FN V self_hvx_reduce_sum_f32x4(V a, V b, V c, V d) { V r, *p[4] = {&a, &b, &c, &d}; for (int j = 0; j < 4; ++j) { V s = self_hvx_reduce_sum_f32_ascending(*p[j]); for (int k = j; k < 32; k += 4) r.f[k] = s.f[0]; } return r; }
FN V self_hvx_convert_f32_f16_zip(V a, V b) { V r; F32 { r.h[2*k] = (_Float16)a.f[k]; r.h[2*k+1] = (_Float16)b.f[k]; } return r; }
/* the plain form of the rule lane_sum (switched off): 32 partial sums, each value pair added first (library/self/include/self/hvx_lane_sum.h) */
FN V self_hvx_lane_sum_add_plain(V s, V v) { F32 s.f[k] += (float)v.h[2*k] + (float)v.h[2*k+1]; return s; }
FN V self_hvx_lane_sum_x4_plain(V a, V b, V c, V d) { return self_hvx_reduce_sum_f32x4(a, b, c, d); }
#undef FN
#undef V
#undef W
#undef H64
#undef F32
