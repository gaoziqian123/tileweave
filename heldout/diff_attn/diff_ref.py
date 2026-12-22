"""Differential attention prefill (held-out operator, the fallback after the mLSTM gate failed).

Operator boundary (this experiment's choice):
  inputs  Q1, Q2, K1, K2 [H, T, D]   float16, D = 128
          V              [H, T, DV]  float16, DV = 2 D = 256
          lam            runtime float32 scalar (lambda; one value per layer in the Diff Transformer)
  output  O              [H, T, DV]  float32
  O[h] = softmax(Q1 K1^T * s + causal) V - lam * softmax(Q2 K2^T * s + causal) V,  s = 1/sqrt(D) inside the operator
  (the per-head sub-layer RMSNorm and the (1 - lambda_init) factor of the Diff Transformer block are outside the
  operator; lambda's re-parameterisation exp(lq1.lk1) - exp(lq2.lk2) + lambda_init is also outside: lam is given).
"""
import numpy as np

D, DV = 128, 256


def f16(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


VARIANTS = {
    # name: (q/k std, v std, lam, q2/k2 correlation with q1/k1)
    "typical": (1.0, 1.0, 0.8, 0.0),
    "peaky": (1.6, 1.0, 0.8, 0.0),
    "sharp": (2.2, 1.0, 0.8, 0.0),
    "common": (1.3, 1.0, 0.8, 0.9),       # the two maps nearly equal: the subtraction cancels most of the output
    "lam_low": (1.3, 1.0, 0.2, 0.0),
    "v_x4": (1.3, 4.0, 0.8, 0.0),
}


def make_inputs(T, H, variant="typical", seed=1234):
    qs, vs, lam, rho = VARIANTS[variant]
    rng = np.random.default_rng(seed)
    n = lambda *s: rng.standard_normal(s).astype(np.float32)
    q1, k1 = n(H, T, D) * qs, n(H, T, D) * qs
    q2 = (rho * q1 + np.sqrt(1 - rho * rho) * n(H, T, D) * qs)
    k2 = (rho * k1 + np.sqrt(1 - rho * rho) * n(H, T, D) * qs)
    v = n(H, T, DV) * vs
    return dict(Q1=f16(q1), Q2=f16(q2), K1=f16(k1), K2=f16(k2), V=f16(v), lam=np.float32(lam))


def oracle(inp):
    T = inp["Q1"].shape[1]
    s = 1.0 / np.sqrt(D)
    causal = np.tril(np.ones((T, T), bool))
    def att(q, k, v):
        z = np.einsum("htd,hsd->hts", q.astype(np.float64), k.astype(np.float64)) * s
        z = np.where(causal, z, -np.inf)
        z = z - z.max(axis=2, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=2, keepdims=True)
        return np.einsum("hts,hsd->htd", p, v.astype(np.float64))
    return att(inp["Q1"], inp["K1"], inp["V"]) - float(inp["lam"]) * att(inp["Q2"], inp["K2"], inp["V"])


def fa_path(q, k, v, BC):
    """FP16 FlashAttention path of the project's fa_prefill worker bodies (one head, causal), emulated:
    base-2 logits from HMX in FP16, FP16 exp2 probabilities, per-block FP16 row sums accumulated in FP32,
    FP16 running output with FP16 rescale factors (HMX prefix product), FP16 1/l, FP16 normalised output."""
    T = q.shape[0]
    qk_scale = np.float16(np.float32(1.0 / np.sqrt(D)) * np.float32(1.4426950408889634)).astype(np.float32)
    m = np.full(T, -10000.0, np.float32)
    l = np.zeros(T, np.float32)
    O = np.zeros((T, v.shape[1]), np.float32)
    rows = np.arange(T)[:, None]
    for c in range(0, T, BC):
        cols = np.arange(c, min(T, c + BC))[None, :]
        S = f16((q @ k[c:c + BC].T) * qk_scale)
        S = np.where(cols <= rows, S, np.float32(np.float16(-65504)))
        bmax = S.max(axis=1)
        cur = np.maximum(f16(m), bmax)                         # fp16 values
        P = f16(np.exp2(f16(S - cur[:, None])))
        P = np.where(cols <= rows, P, 0.0)
        rs = f16(P.sum(axis=1, dtype=np.float32))
        fac = f16(np.exp2(f16(m - cur)))
        l = (l * fac + rs).astype(np.float32)
        m = cur.astype(np.float32)
        O = f16(fac[:, None] * O + P @ v[c:c + BC])
    inv = f16(1.0 / l)
    return f16(inv[:, None] * O)


def sim(inp, BC=64):
    H = inp["Q1"].shape[0]
    out = np.zeros(inp["V"].shape, np.float32)
    for h in range(H):
        o1 = fa_path(inp["Q1"][h], inp["K1"][h], inp["V"][h], BC)
        o2 = fa_path(inp["Q2"][h], inp["K2"][h], inp["V"][h], BC)
        out[h] = (o1 - inp["lam"] * o2).astype(np.float32)
    return out


def compare(out, ref, atol=0.002, rtol=0.02):
    out = np.asarray(out, np.float64)
    ref = np.asarray(ref, np.float64)
    err = np.abs(out - ref)
    lim = atol + rtol * np.abs(ref)
    bad = ~(err <= lim)
    scale = np.sqrt(np.mean(ref * ref)) or 1.0
    return dict(n=int(ref.size), fail=int(bad.sum()), nonfinite=int((~np.isfinite(out)).sum()),
                max_abs_err=float(np.nanmax(err)), max_ratio=float(np.nanmax(err / lim)),
                rms_rel=float(np.sqrt(np.nanmean(err * err)) / scale), ref_rms=float(scale),
                ref_max=float(np.max(np.abs(ref))))
