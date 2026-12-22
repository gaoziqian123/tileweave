"""FP64 token-by-token Mamba-2 SSD oracle with ggml GGML_OP_SSM_SCAN semantics.

Follows the Mamba-2 branch (A has ne[0] == 1) of
llama.cpp ggml/src/ggml-cpu/ops.cpp:10079-10300 (ggml_compute_forward_ssm_scan_f32),
with softplus from ggml/src/ggml-impl.h:107-108.  Per token t, head h,
group g = h // (H // G):
  dt_s = softplus(dt[t][h] + dt_bias[h])        softplus(u) = u > 20 ? u : log(1 + exp(u))
  a    = exp(dt_s * A[h])
  S[h][p][n] = S[h][p][n] * a + B[t][g][n] * (x[t][h][p] * dt_s)
  y[t][h][p] = sum_n S[h][p][n] * C[t][g][n]     (state after the update)
No D skip term, no z gate, no norm, no output scale.  dt_bias is an optional
extra input (ggml adds it as a separate op); all-zero dt_bias is exactly the
ggml operator.

Inputs use the token-major ABI of mamba2_inputs.py.  Returns y [T][H][P] and
S1 [H][P][N] (N innermost, ggml state layout), float64.

softplus_mode:
  "log1p"    (oracle default) fp64, u > 20 ? u : log1p(exp(u))
  "ggml_f32" ggml's float formula logf(1 + expf(u)) evaluated in float32 and
             then used in fp64 (to measure the softplus formula difference
             alone).
mamba2_scan_ggml_f32 is an informational float32 port of the ggml loop
(summation order differs from ggml SIMD), used to measure how far ggml's own
f32 arithmetic is from the fp64 oracle.
"""

import numpy as np

SOFTPLUS_THRESHOLD = 20.0


def softplus_f64(u):
    u = np.asarray(u, dtype=np.float64)
    with np.errstate(over="ignore"):
        return np.where(u > SOFTPLUS_THRESHOLD, u, np.log1p(np.exp(np.minimum(u, SOFTPLUS_THRESHOLD))))


def softplus_ggml_f32(u):
    u = np.asarray(u, dtype=np.float32)
    one = np.float32(1.0)
    with np.errstate(over="ignore"):
        sp = np.log(one + np.exp(np.minimum(u, np.float32(SOFTPLUS_THRESHOLD))))
    return np.where(u > np.float32(SOFTPLUS_THRESHOLD), u, sp).astype(np.float32)


def _group_index(H, G):
    if H % G != 0:
        raise ValueError(f"H={H} is not a multiple of G={G}")
    return np.arange(H) // (H // G)


def mamba2_oracle(x, dt, A, B, C, S0, dt_bias=None, softplus_mode="log1p", snapshot_every=None):
    T, H, P = x.shape
    G, N = B.shape[1], B.shape[2]
    gidx = _group_index(H, G)
    x, dt, B, C = (np.asarray(v, dtype=np.float64) for v in (x, dt, B, C))
    A = np.asarray(A, dtype=np.float64)
    bias = np.zeros(H) if dt_bias is None else np.asarray(dt_bias, dtype=np.float64)
    u = dt + bias[None, :]
    if softplus_mode == "log1p":
        dts = softplus_f64(u)
    elif softplus_mode == "ggml_f32":
        dts = softplus_ggml_f32(u).astype(np.float64)
    else:
        raise ValueError(f"unknown softplus_mode {softplus_mode!r}")
    decay = np.exp(dts * A[None, :])
    S = np.array(S0, dtype=np.float64, copy=True)
    if S.shape != (H, P, N):
        raise ValueError(f"S0 shape {S.shape} != {(H, P, N)}")
    y = np.empty((T, H, P))
    snapshots = []
    for t in range(T):
        Bh = B[t][gidx]                                   # [H, N]
        Ch = C[t][gidx]
        xd = x[t] * dts[t][:, None]                       # [H, P]
        S *= decay[t][:, None, None]
        S += xd[:, :, None] * Bh[:, None, :]
        y[t] = np.einsum("hpn,hn->hp", S, Ch)
        if snapshot_every and (t + 1) % snapshot_every == 0:
            snapshots.append(S.copy())
    result = dict(O=y, S1=S)
    if snapshot_every:
        result["snapshots"] = snapshots
    return result


def mamba2_scan_ggml_f32(x, dt, A, B, C, S0, dt_bias=None):
    """Informational float32 port of the ggml Mamba-2 loop (incl. logf(1+expf))."""
    T, H, P = x.shape
    G = B.shape[1]
    gidx = _group_index(H, G)
    f = lambda v: np.asarray(v, dtype=np.float32)
    x, dt, A, B, C = f(x), f(dt), f(A), f(B), f(C)
    bias = np.zeros(H, dtype=np.float32) if dt_bias is None else f(dt_bias)
    S = np.array(S0, dtype=np.float32, copy=True)
    y = np.empty((T, H, P), dtype=np.float32)
    for t in range(T):
        d = softplus_ggml_f32(dt[t] + bias)
        a = np.exp(d * A).astype(np.float32)
        xd = (x[t] * d[:, None]).astype(np.float32)
        S = (S * a[:, None, None] + B[t][gidx][:, None, :] * xd[:, :, None]).astype(np.float32)
        y[t] = np.einsum("hpn,hn->hp", S, C[t][gidx]).astype(np.float32)
    return dict(O=y.astype(np.float64), S1=S.astype(np.float64))
