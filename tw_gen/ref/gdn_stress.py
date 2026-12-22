"""dev-gdn-stress-20261220: stress inputs, FP64 / FP32 references and the ggml test-backend-ops check for GDN prefill.

Op (ggml_gated_delta_net, llama.cpp 03ab4fa02 ggml-cpu/ops.cpp:11297-11500, and our gdn_prefill ABI, ref_base.py):
  per token: S *= exp(g); delta = (v - k S) * beta; S += k^T delta; out = q S / sqrt(D).   value head h uses q/k head h % HK.
  The op definition allows any real g (log decay), any beta, any q/k/v; it does NOT L2-normalise k and does not clamp g.
  (Both HTP implementations clamp the in-chunk cumulative log decay to [-20, 0] internally - an implementation choice.)
Layout (token-major f32, FP16-representable except S0): Q/K [T,HK,D], V [T,HV,D], gates/betas [T,HV], S0/S1 [HV,D(v),D(k)].

Kinds (name = <base><state>; state z: S0 = 0, n: S0 = FP64 state after 256 warm-up tokens of the same distribution,
r: S0 ~ N(0, 10^2) f32).  q ~ N(0,1), k = L2-normalised N(0,1), v ~ N(0,1) unless stated.
  s1   strong decay: g ~ U[-20,-5] on all heads, beta ~ U[0.7,0.99]
  s2   mixed heads: value heads 0..15 g ~ U[-20,-5], heads 16..31 g ~ U[-1e-4,0]; beta = 0.99
  s3   in-chunk cumulative overflow: g = -1.5 (constant), beta ~ U[0.7,0.99]  (64-token cumsum reaches -96)
  s3j  as s3 with g ~ U[-1.6,-1.4] (the cumsum is not exactly representable in fp16)
  s4   no decay, long accumulation: g ~ U[-1e-4,0], beta = 1.0
  s5   large magnitudes: q ~ 2 N(0,1); k = unit direction * U[4,8]; v ~ 10 N(0,1) clipped to [-30,30];
       g ~ U[-0.15,-0.03]; beta = U[0.5,1.9] / |k_f16|^2 (so that beta |k|^2 <= 2: the delta-rule recurrence
       S(I - beta k k^T) is non-expansive only for 0 <= beta |k|^2 <= 2); states z and r (S0 std 10)
  s6   per-token switching: g = -10 on odd tokens, 0 on even tokens; beta ~ U[0.7,0.99]
  s5x  (host only, not run on the device) literal 'k norm 4-8 with beta 0.7..0.99': beta |k|^2 in 11..63, the exact
       recurrence diverges (|1 - beta |k|^2| up to 62 per token), the FP64 reference overflows -> outside the op's
       numerically meaningful domain, not judged.
"""
import math
import zlib

import numpy as np

D = 128
SEED = 20261220
NMSE_MAX = 5e-3       # ggml test-backend-ops GATED_DELTA_NET on HTP (max_nmse_err), rule of 2026-12-13
BASES = ('s1', 's2', 's3', 's3j', 's4', 's5', 's6')
KINDS = ('s1z', 's1n', 's2z', 's2n', 's3z', 's3n', 's3jz', 's3jn', 's4z', 's4n', 's5z', 's5r', 's6z', 's6n')


def f16(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def _draw(T, base, rng, HK, HV):
    q = rng.standard_normal((T, HK, D))
    k = rng.standard_normal((T, HK, D))
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = rng.standard_normal((T, HV, D))
    b = rng.uniform(0.7, 0.99, (T, HV))
    if base == 's1':
        g = rng.uniform(-20.0, -5.0, (T, HV))
    elif base == 's2':
        g = np.empty((T, HV))
        g[:, :HV // 2] = rng.uniform(-20.0, -5.0, (T, HV // 2))
        g[:, HV // 2:] = rng.uniform(-1e-4, 0.0, (T, HV - HV // 2))
        b = np.full((T, HV), 0.99)
    elif base == 's3':
        g = np.full((T, HV), -1.5)
    elif base == 's3j':
        g = rng.uniform(-1.6, -1.4, (T, HV))
    elif base == 's4':
        g = rng.uniform(-1e-4, 0.0, (T, HV))
        b = np.ones((T, HV))
    elif base in ('s5', 's5x'):
        q = 2.0 * q
        k = k * rng.uniform(4.0, 8.0, (T, HK, 1))
        v = np.clip(10.0 * v, -30.0, 30.0)
        g = rng.uniform(-0.15, -0.03, (T, HV))
        if base == 's5':
            kn2 = np.sum(f16(k).astype(np.float64) ** 2, axis=-1)          # [T, HK]
            b = rng.uniform(0.5, 1.9, (T, HV)) / kn2[:, np.arange(HV) % HK]
    elif base == 's6':
        g = np.where((np.arange(T) % 2 == 1)[:, None], -10.0, 0.0) * np.ones((1, HV))
    else:
        raise ValueError(base)
    return {n: f16(x) for n, x in dict(Q=q, K=k, V=v, gates=g, betas=b).items()}


def split(kind):
    return kind[:-1], kind[-1]


def inputs(T, kind, HK=16, HV=32, seed=SEED):
    base, st = split(kind)
    tag = zlib.crc32(base.encode())
    a = _draw(T, base, np.random.default_rng([seed, T, tag]), HK, HV)
    if st == 'z':
        a['S0'] = np.zeros((HV, D, D), np.float32)
    elif st == 'r':
        a['S0'] = (10.0 * np.random.default_rng([seed, T, tag, 7]).standard_normal((HV, D, D))).astype(np.float32)
    elif st == 'n':
        warm = _draw(256, base, np.random.default_rng([seed, 104729, tag]), HK, HV)
        warm['S0'] = np.zeros((HV, D, D), np.float32)
        a['S0'] = oracle(warm)['S1'].astype(np.float32)
    else:
        raise ValueError(kind)
    return {n: np.ascontiguousarray(x, np.float32) for n, x in a.items()}


def oracle(a, dt=np.float64):
    """Token-by-token recurrence in dtype dt (FP64 = the reference; FP32 = the 'fp32 reference' diagnostic)."""
    q, k, v = (a[x].astype(dt) for x in ('Q', 'K', 'V'))
    g, b = a['gates'].astype(dt), a['betas'].astype(dt)
    T, HV = v.shape[0], v.shape[1]
    hk = np.arange(HV) % q.shape[1]
    S = a['S0'].astype(dt).transpose(0, 2, 1).copy()     # -> [h][k][v]
    out = np.empty((T, HV, D), dt)
    eg = np.exp(g)
    with np.errstate(over='ignore', invalid='ignore'):
        for t in range(T):
            S *= eg[t][:, None, None]
            kt, qt = k[t, hk], q[t, hk]
            delta = (v[t] - np.einsum('hk,hkv->hv', kt, S)) * b[t][:, None]
            S += kt[:, :, None] * delta[:, None, :]
            out[t] = np.einsum('hk,hkv->hv', qt, S)
    return {'output': out / dt(math.sqrt(D)), 'S1': S.transpose(0, 2, 1)}


def nmse(out, ref):
    o = np.asarray(out, np.float64); r = np.asarray(ref, np.float64)
    return float(np.sum((o - r) ** 2) / np.sum(r ** 2))


def ggml_check(out, ref, axes):
    """ggml test-backend-ops forward check: no NaN; Inf only where the reference has Inf of the same sign; NMSE <= max."""
    o = np.asarray(out, np.float64); r = np.asarray(ref, np.float64)
    nan = int(np.isnan(o).sum())
    oi, ri = np.isinf(o), np.isinf(r)
    inf_mis = int(np.sum(oi != ri) + np.sum(oi & ri & (np.sign(o) != np.sign(r))))
    fin = np.isfinite(o) & np.isfinite(r)
    num = float(np.sum((o[fin] - r[fin]) ** 2)); den = float(np.sum(r[fin] ** 2))
    nm = num / den if den > 0 else float('nan')
    if not fin.any():
        nm = float('inf')
    res = dict(n=int(o.size), nan=nan, inf=int(oi.sum()), inf_mismatch=inf_mis, nmse=nm, n_finite_pairs=int(fin.sum()),
               ref_rms=float(np.sqrt(np.mean(r[fin] ** 2))) if fin.any() else None,
               ref_max=float(np.max(np.abs(r[fin]))) if fin.any() else None,
               max_abs_err=float(np.max(np.abs(o[fin] - r[fin]))) if fin.any() else None)
    res['pass'] = bool(nan == 0 and inf_mis == 0 and nm <= NMSE_MAX)
    # localisation: per-axis NMSE contributions (head axis and 64-token chunks / state rows)
    e2 = np.where(fin, (o - r) ** 2, 0.0); r2 = np.where(fin, r ** 2, 0.0)
    loc = {}
    for ax, name in enumerate(axes):
        oth = tuple(i for i in range(o.ndim) if i != ax)
        ee, rr = e2.sum(axis=oth), r2.sum(axis=oth)
        if name == 'token':     # 64-token chunks
            n = ee.size // 64
            ee, rr = ee[:n * 64].reshape(n, 64).sum(1), rr[:n * 64].reshape(n, 64).sum(1)
            name = 'chunk64'
        local = np.where(rr > 0, ee / np.maximum(rr, 1e-300), np.where(ee > 0, np.inf, 0.0))
        top = np.argsort(-local)[:6]
        loc[name] = dict(worst=[[int(i), float(local[i]), float(ee[i] / num) if num > 0 else 0.0] for i in top],
                         n_over=int(np.sum(local > NMSE_MAX)))
    nanpos = np.argwhere(np.isnan(o))
    if nanpos.size:
        loc['nan_first'] = nanpos[:5].tolist()
        loc['nan_per_axis'] = {axes[ax]: np.unique(nanpos[:, ax]).size for ax in range(o.ndim)}
    res['where'] = loc
    return res


AXES = {'output': ('token', 'head', 'd'), 'S1': ('head', 'v', 'k')}


def check(outs, a, ref64=None, ref32=None):
    ref64 = ref64 or oracle(a)
    res = {}
    for o in ('output', 'S1'):
        x = outs[o]
        c = ggml_check(x, ref64[o].reshape(x.shape), AXES[o])
        if ref32 is not None:
            c['nmse_vs_fp32_ref'] = nmse(np.nan_to_num(x), np.nan_to_num(ref32[o].reshape(x.shape)))
        res[o] = c
    res['pass'] = bool(res['output']['pass'] and res['S1']['pass'])
    return res
