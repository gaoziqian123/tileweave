"""Seeded KDA prefill input generator (F32-from-FP16-origin ABI).

ABI (same precedent as compiler_run gdn_prefill F32 token-major):
  q, k, v, g : float32 [T][H][D]   q/k already L2-normalised, q NOT scaled
  beta       : float32 [T][H]      already sigmoid
  S0         : float32 [H][dv][dk] ggml state layout, key innermost
q/k/v/g/beta are rounded to FP16 and expanded back to F32 (values exactly
representable in FP16); S0 stays full F32.

All random draws happen in a fixed order from one numpy Generator, whatever
the requested variant, so q/k/v/beta are identical across gate/S0 variants.

Gate parameterisation (Kimi-Linear / FLA KDA gate, Mamba-style init):
  A_log[h]    = log(U(1, 16))
  dt[h, c]    = exp(U(log 1e-3, log 1e-1))
  dt_bias     = softplus^-1(dt) = dt + log(-expm1(-dt))
  x[t, h, c]  ~ N(0, 1)
  g           = -exp(A_log[h]) * softplus(x + dt_bias[h, c])
'stress' adds +STRESS_SHIFT to x on a random STRESS_FRACTION of (h, c)
channels and forces A = 16 on STRESS_HEADS heads, so part of the channels
reach chunk-local G < -60 inside 64 tokens and diagonal sub-block spans
exceed the midpoint limit (forcing the pairwise fallback).

'weak' (extra, informational): A = 1 and x - WEAK_SHIFT, i.e. almost no
decay, to expose long-memory error growth and a non-trivial (I + A_kk)^-1.

q/k variant 'iid' (required set): N(0, 1) then L2 norm.  'silu' (extra,
informational): SiLU(N(0, 1)) then L2 norm, giving correlated keys
(mean k_i.k_j ~ 0.5) that make (I + A_kk)^-1 non-trivial.
"""

import numpy as np

D_DEFAULT = 128
H_DEFAULT = 32
SEED = 1234
STRESS_SHIFT = 6.0
STRESS_FRACTION = 0.125
STRESS_HEADS = 4
S0_RANDOM_STD = 0.1
WEAK_SHIFT = 3.0


def fp16_roundtrip(x):
    return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float32)


def softplus(x):
    return np.logaddexp(0.0, x)


def make_inputs(T, H=H_DEFAULT, D=D_DEFAULT, seed=SEED, gate="kimi", s0="zero", qk="iid"):
    if qk not in ("iid", "silu"):
        raise ValueError(f"unknown q/k variant {qk!r}")
    if gate not in ("kimi", "stress", "weak"):
        raise ValueError(f"unknown gate variant {gate!r}")
    if s0 not in ("zero", "random"):
        raise ValueError(f"unknown S0 variant {s0!r}")
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((T, H, D))
    k = rng.standard_normal((T, H, D))
    v = rng.standard_normal((T, H, D))
    b = rng.standard_normal((T, H))
    a_log = np.log(rng.uniform(1.0, 16.0, H))
    dt = np.exp(rng.uniform(np.log(1e-3), np.log(1e-1), (H, D)))
    x = rng.standard_normal((T, H, D))
    stress_mask = rng.uniform(size=(H, D)) < STRESS_FRACTION
    stress_heads = rng.choice(H, size=min(STRESS_HEADS, H), replace=False)
    s0_random = rng.standard_normal((H, D, D)) * S0_RANDOM_STD

    if qk == "silu":
        # Extra (non-required) variant: post-SiLU activations as in Kimi-Linear
        # (short conv -> SiLU -> L2 norm); keys become strongly correlated.
        q = q / (1.0 + np.exp(-q))
        k = k / (1.0 + np.exp(-k))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    beta = 1.0 / (1.0 + np.exp(-b))
    dt_bias = dt + np.log(-np.expm1(-dt))
    big_a = np.exp(a_log)
    if gate == "stress":
        x = x + STRESS_SHIFT * stress_mask[None]
        big_a = big_a.copy()
        big_a[stress_heads] = 16.0
    elif gate == "weak":
        # Extra (non-required) variant: long memory, |g| ~ 1e-4..1e-3 per token.
        x = x - WEAK_SHIFT
        big_a = np.ones_like(big_a)
    g = -big_a[None, :, None] * softplus(x + dt_bias[None])

    inputs = dict(
        q=fp16_roundtrip(q), k=fp16_roundtrip(k), v=fp16_roundtrip(v),
        g=fp16_roundtrip(g), beta=fp16_roundtrip(beta),
        S0=(s0_random if s0 == "random" else np.zeros((H, D, D))).astype(np.float32),
    )
    meta = dict(T=T, H=H, D=D, seed=seed, gate=gate, s0=s0, qk=qk,
                stress_shift=STRESS_SHIFT, stress_fraction=STRESS_FRACTION,
                stress_heads=sorted(int(h) for h in stress_heads) if gate == "stress" else [],
                s0_random_std=S0_RANDOM_STD if s0 == "random" else 0.0,
                g_min=float(inputs["g"].min()), g_max=float(inputs["g"].max()),
                g_mean=float(inputs["g"].mean()))
    return inputs, meta


def chunk_gate_stats(g, C=64):
    """Chunk-local cumulative-gate statistics on the FP16-origin g."""
    T = g.shape[0]
    G = np.cumsum(g.reshape(T // C, C, *g.shape[1:]).astype(np.float64), axis=1)
    last = G[:, -1]
    return dict(chunk_G_last_min=float(last.min()),
                chunk_G_last_median=float(np.median(last)),
                frac_channels_G_last_below_m60=float(np.mean(last < -60.0)),
                frac_channels_G_last_below_m11=float(np.mean(last < -11.0)))
