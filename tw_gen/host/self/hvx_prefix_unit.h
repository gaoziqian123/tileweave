#pragma once
/* Host stand-in (2026-12-21 derive-allops3) of hexagon/library/self/include/self/hvx_prefix_unit.h: the FP16 register primitives of the lowering
   rules prefix_unit and clamp_minmax, every lane in plain C.  Both are exact selections; NaN / the sign of min(+0, -0) are unspecified there. */
#include "self/hvx_vector.h"
static inline self_hvx_vec self_hvx_min_f16(self_hvx_vec a, self_hvx_vec b) { for (int k = 0; k < 64; ++k) if (b.h[k] < a.h[k] || a.h[k] != a.h[k]) a.h[k] = b.h[k]; return a; }
static inline self_hvx_vec self_hvx_prefix_unit_f16(self_hvx_vec v, self_hvx_vec u, int n) { for (int k = 0; k < 64; ++k) if (k == n) v.u[k] = u.u[k]; else if (k > n) v.u[k] = 0; return v; }
