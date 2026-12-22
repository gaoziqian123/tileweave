"""FP64 token-by-token KDA oracle with ggml gdn_step_kda_f32 semantics.

Follows llama.cpp 5aeac37a3 ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c
:577-663 (CPU ggml-cpu/ops.cpp:11271-11340).  Per token t, head h, state row
j (value channel), with S stored [dv][dk] (key innermost):
  1. S[j, :] *= exp(g_t[:]);         sum_j = S[j, :] . k_t
  2. delta_j = beta_t * (v_t[j] - sum_j)
  3. S[j, :] += k_t * delta_j;       o_t[j] = S[j, :] . q_t
  4. o *= scale (1/sqrt(D)), applied to the output, not to q.
Inputs use the token-major ABI of kda_inputs.py.  Returns O [T][H][D] and
S1 [H][dv][dk], both float64.
"""

import math

import numpy as np


def kda_oracle(q, k, v, g, beta, S0, scale=None, snapshot_every=None):
    T, H, D = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    q, k, v, g = (np.asarray(x, dtype=np.float64) for x in (q, k, v, g))
    beta = np.asarray(beta, dtype=np.float64)
    S = np.array(S0, dtype=np.float64, copy=True)
    out = np.empty((T, H, S.shape[1]))
    snapshots = []
    for t in range(T):
        S *= np.exp(g[t])[:, None, :]
        s = np.einsum("hjc,hc->hj", S, k[t])
        delta = beta[t][:, None] * (v[t] - s)
        S += delta[:, :, None] * k[t][:, None, :]
        out[t] = np.einsum("hjc,hc->hj", S, q[t])
        if snapshot_every and (t + 1) % snapshot_every == 0:
            snapshots.append(S.copy())
    out *= scale
    result = dict(O=out, S1=S)
    if snapshot_every:
        result["snapshots"] = snapshots
    return result
