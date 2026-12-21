/* host shim (tw_gen): the primitives of self/hvx_math_ext.h that generated blocks use, in plain C */
#pragma once
#include "self/hvx_vector.h"
/* tile register (two rows interleaved) -> low = row 0 (even lanes), high = row 1 (odd lanes), float32, exact */
static inline self_hvx_vec_pair self_hvx_convert_f16_f32_unzip(self_hvx_vec v) { self_hvx_vec_pair r; for (int k = 0; k < 32; ++k) { r.lo.f[k] = v.h[2 * k]; r.hi.f[k] = v.h[2 * k + 1]; } return r; }
