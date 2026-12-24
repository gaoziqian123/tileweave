/* host shim (tw_gen): self/hvx_qf32_chain.h with qf32 = IEEE float32 (the rule-disabled meaning, language doc 7.9) */
#pragma once
#include "self/hvx_vector.h"
static inline self_hvx_vec self_hvx_qf32_mul(self_hvx_vec a, self_hvx_vec b) { for (int k = 0; k < 32; ++k) a.f[k] *= b.f[k]; return a; }
static inline self_hvx_vec self_hvx_qf32_add(self_hvx_vec a, self_hvx_vec b) { for (int k = 0; k < 32; ++k) a.f[k] += b.f[k]; return a; }
static inline self_hvx_vec self_hvx_qf32_sub(self_hvx_vec a, self_hvx_vec b) { for (int k = 0; k < 32; ++k) a.f[k] -= b.f[k]; return a; }
static inline self_hvx_vec self_hvx_qf32_from_f32(self_hvx_vec a) { return a; }
static inline self_hvx_vec self_hvx_qf32_to_f32(self_hvx_vec q) { return q; }
static inline self_hvx_vec self_hvx_qf32_to_f16_zip(self_hvx_vec q0, self_hvx_vec q1) { self_hvx_vec r; for (int k = 0; k < 32; ++k) { r.h[2 * k] = (_Float16)q0.f[k]; r.h[2 * k + 1] = (_Float16)q1.f[k]; } return r; }
static inline self_hvx_vec self_hvx_qf32_to_f16(self_hvx_vec q0, self_hvx_vec q1) { self_hvx_vec r; for (int k = 0; k < 32; ++k) { r.h[k] = (_Float16)q0.f[k]; r.h[32 + k] = (_Float16)q1.f[k]; } return r; }
static inline self_hvx_vec_pair self_hvx_qf32_widen_pair(self_hvx_vec v) { self_hvx_vec_pair r; for (int k = 0; k < 32; ++k) { r.lo.f[k] = v.h[2 * k]; r.hi.f[k] = v.h[2 * k + 1]; } return r; }
static inline self_hvx_vec_pair self_hvx_qf32_widen_mul(self_hvx_vec a, self_hvx_vec b) { self_hvx_vec_pair r; for (int k = 0; k < 32; ++k) { r.lo.f[k] = (float)a.h[2 * k] * (float)b.h[2 * k]; r.hi.f[k] = (float)a.h[2 * k + 1] * (float)b.h[2 * k + 1]; } return r; }
