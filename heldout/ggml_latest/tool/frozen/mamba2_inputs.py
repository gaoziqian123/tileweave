"""Seeded Mamba-2 SSD prefill input generator (F32-from-FP16-origin ABI).

ABI (token-major, float32):
  x       [T][H][P]
  dt      [T][H]     raw, BEFORE softplus
  A       [H]        A = -exp(A_log) < 0
  B, C    [T][G][N]
  dt_bias [H]        optional; zero unless dt_bias="split"
  S0      [H][P][N]  ggml state layout, N innermost, full F32 (not FP16 rounded)
x/dt/A/B/C/dt_bias are rounded to FP16 and expanded back to F32 (exactly
FP16-representable values); S0 stays full F32.  y is not scaled.

All random draws happen in one fixed order from one numpy Generator(seed),
whatever the variant, so the base x/B/C/noise arrays are identical across
variants of the same shape.

Variants (see run_mamba2_study.py for the shapes used):
  real        A = -U(1,16); dt0 = logU(1e-3,1e-1) per head;
              dt_raw = softplus^-1(dt0) + N(0, 0.5); x,B,C = SiLU(N(0,1));
              S0 = N(0, S0_SMALL_STD)
  dt_big      dt_raw = U(20, 40), A = -16
  a_zero_long A = -1e-4 (use a long T, e.g. 4096)
  weak_decay  A = U(-0.02, -0.005)  (llama.cpp tests/test-backend-ops.cpp:4676-4678)
  dt_switch   per chunk of CHUNK tokens: first half dt_raw = U(8,12)
              (dt ~ 10, dA = -8..-192), second half dt_raw = softplus^-1(1e-3) + N(0,0.5)
  mixed_heads heads (random permutation) cycle through 4 regimes inside one group:
              0: A=-16, dt_raw=U(8,12); 1: A=-1e-4, real dt;
              2: real A, real dt;       3: weak A, dt_raw=U(-25,-15)
  dt_tiny     dt_raw = U(-25, -15)  (dt ~ 1e-11..3e-7)
  bc_large    B = C = SiLU(N(0,1)) * U(4,8) per group (C's own draw unused)
  s0_big      S0 = N(0, S0_BIG_STD)
  cancel      x,B,C = N(0,1) (zero mean, no SiLU)
G > 1 is a shape choice (e.g. variant real with H=112, G=8), not a variant.
dt_bias="split": dt_bias = softplus^-1(dt0), dt_raw = dt_raw - softplus^-1(dt0)
(same pre-softplus sum up to FP16 rounding; exercises the dt_bias input).
"""

import numpy as np

SEED = 1234
CHUNK = 64
N_DEFAULT = 128
P_DEFAULT = 64
H_DEFAULT = 48
G_DEFAULT = 1
S0_SMALL_STD = 0.1
S0_BIG_STD = 100.0

VARIANTS = ("real", "dt_big", "a_zero_long", "weak_decay", "dt_switch", "mixed_heads",
            "dt_tiny", "bc_large", "s0_big", "cancel")


def fp16_roundtrip(x):
    return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float32)


def softplus(u):
    return np.logaddexp(0.0, u)


def softplus_inv(y):
    y = np.asarray(y, dtype=np.float64)
    return y + np.log(-np.expm1(-y))


def silu(v):
    return v / (1.0 + np.exp(-v))


def make_inputs(T, H=H_DEFAULT, G=G_DEFAULT, P=P_DEFAULT, N=N_DEFAULT, seed=SEED,
                variant="real", dt_bias="zero"):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if dt_bias not in ("zero", "split"):
        raise ValueError(f"unknown dt_bias mode {dt_bias!r}")
    if H % G != 0:
        raise ValueError(f"H={H} is not a multiple of G={G}")
    rng = np.random.default_rng(seed)
    # ---- fixed draw order (do not reorder; variants only select/transform)
    xn = rng.standard_normal((T, H, P))
    Bn = rng.standard_normal((T, G, N))
    Cn = rng.standard_normal((T, G, N))
    a_u = rng.uniform(1.0, 16.0, H)
    dt0 = np.exp(rng.uniform(np.log(1e-3), np.log(1e-1), H))
    dt_noise = rng.normal(0.0, 0.5, (T, H))
    s0n = rng.standard_normal((H, P, N))
    u_big = rng.uniform(20.0, 40.0, (T, H))
    a_weak = rng.uniform(-0.02, -0.005, H)
    u_hi = rng.uniform(8.0, 12.0, (T, H))
    regime = rng.permutation(H) % 4
    u_tiny = rng.uniform(-25.0, -15.0, (T, H))
    bc_scale = rng.uniform(4.0, 8.0, G)

    A = -a_u
    dt_real = softplus_inv(dt0)[None, :] + dt_noise
    x, Bm, Cm = silu(xn), silu(Bn), silu(Cn)
    S0 = s0n * S0_SMALL_STD
    dt = dt_real
    pos = np.arange(T) % CHUNK
    if variant == "dt_big":
        dt, A = u_big, np.full(H, -16.0)
    elif variant == "a_zero_long":
        A = np.full(H, -1e-4)
    elif variant == "weak_decay":
        A = a_weak
    elif variant == "dt_switch":
        lo = softplus_inv(1e-3) + dt_noise
        dt = np.where((pos < CHUNK // 2)[:, None], u_hi, lo)
    elif variant == "mixed_heads":
        A = np.select([regime == 0, regime == 1, regime == 3], [np.full(H, -16.0), np.full(H, -1e-4), a_weak], A)
        r = regime[None, :]
        dt = np.where(r == 0, u_hi, np.where(r == 3, u_tiny, dt_real))
    elif variant == "dt_tiny":
        dt = u_tiny
    elif variant == "bc_large":
        Bm = silu(Bn) * bc_scale[None, :, None]
        Cm = Bm
    elif variant == "s0_big":
        S0 = s0n * S0_BIG_STD
    elif variant == "cancel":
        x, Bm, Cm = xn, Bn, Cn

    bias = np.zeros(H)
    if dt_bias == "split":
        bias = softplus_inv(dt0)
        dt = dt - bias[None, :]

    inputs = dict(x=fp16_roundtrip(x), dt=fp16_roundtrip(dt), A=fp16_roundtrip(A),
                  B=fp16_roundtrip(Bm), C=fp16_roundtrip(Cm), dt_bias=fp16_roundtrip(bias),
                  S0=S0.astype(np.float32))
    u = inputs["dt"].astype(np.float64) + inputs["dt_bias"].astype(np.float64)[None, :]
    dts = softplus(u)
    dA = dts * inputs["A"].astype(np.float64)[None, :]
    meta = dict(T=T, H=H, G=G, P=P, N=N, seed=seed, variant=variant, dt_bias=dt_bias,
                s0_std=S0_BIG_STD if variant == "s0_big" else S0_SMALL_STD,
                A_min=float(inputs["A"].min()), A_max=float(inputs["A"].max()),
                dt_raw_min=float(inputs["dt"].min()), dt_raw_max=float(inputs["dt"].max()),
                dt_softplus_min=float(dts.min()), dt_softplus_max=float(dts.max()),
                dA_min=float(dA.min()), dA_max=float(dA.max()),
                x_max_abs=float(np.abs(inputs["x"]).max()),
                B_max_abs=float(np.abs(inputs["B"]).max()), C_max_abs=float(np.abs(inputs["C"]).max()),
                regime_counts=[int(np.count_nonzero(regime == k)) for k in range(4)] if variant == "mixed_heads" else [])
    return inputs, meta


def args_of(a):
    return a["x"], a["dt"], a["A"], a["B"], a["C"], a["S0"]


def chunk_decay_stats(a, L=CHUNK):
    """Chunk-local cumulative dA statistics (fp64, ggml softplus threshold)."""
    T = a["x"].shape[0]
    u = a["dt"].astype(np.float64) + a["dt_bias"].astype(np.float64)[None, :]
    dts = np.where(u > 20.0, u, np.log1p(np.exp(np.minimum(u, 20.0))))
    dA = dts * a["A"].astype(np.float64)[None, :]
    cum = np.cumsum(dA.reshape(T // L, L, -1), axis=1)
    end = cum[:, -1]
    return dict(cum_end_min=float(end.min()), cum_end_median=float(np.median(end)),
                max_abs_cum_end=float(np.abs(end).max()),
                frac_cum_end_below_m87=float(np.mean(end < -87.0)),
                frac_cum_end_below_m17=float(np.mean(end < -17.0)))
