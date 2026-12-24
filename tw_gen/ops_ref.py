"""COPY (2026-12-21) of hexagon-build/results/fa-v3/device-batch/tool-src/ref.py (sha256 cccac62a...): input kinds of the core correctness tables, used by check_ops.py.  Unchanged below."""
"""qfp-fix-full-rerun: real-magnitude inputs, FP64 oracles, FP16-path emulations and the comparison for
the six compiler_run entries (numpy only; dev host and build host).

Merged from tileweave/heldout/fa_check/fa_ref.py (FA prefill) and tileweave/heldout/fa_dec_gdn_check/ref.py (FA decode,
GDN prefill); head counts generalised (H, KVH for FA; HK, HV for GDN) so that the H32/KVH8 and HK16/HV32 draws are
byte-identical to those two tools.  New: GEMM prefill / decode kinds and GDN decode kinds.

Entry ABIs (compiler_run/prepare.py, examples/hexagon/*/kernel.py):
  gemm_prefill  X [M,K] f16, W [N,K] f16, Y [M,N] f32 = X W^T
  gemm_decode   X [K] f16,   W [N,K] f16, Y [N] f32
  fa_prefill    Q [H,S,D] f16, K/V [KVH,S,D] f16, mask [S,S] f16 additive, output [H,S,D] f32; head h -> KV head h//(H/KVH)
  fa_decode     Q [H,D] f16, K/V [KVH,KV,D] f16, mask [KV] f16, output [H,D] f32
  gdn_prefill   token-major f32 (FP16-representable except S0): Q/K [T,HK,D], V [T,HV,D], gates/betas [T,HV],
                S0/S1 [HV,D(v),D(k)]; output [T,HV,D] = q S_t / sqrt(D)
  gdn_decode    head-major: Q/K f16 [HK,1,D], V f16 [HV,1,D], gates/betas f16 [HV,1], S0/S1 f32 [HV,D(k),D(v)],
                output f16 [HV,1,D] = q S_t (NO 1/sqrt(D): the decode entry consumes caller-prescaled q)
GDN recurrence per token: S *= exp(g); delta = (v - k S) * beta; S += k^T delta.  Value head h uses q/k head h % HK.
"""
import math

import numpy as np

D = 128
SCALE = 0.0883883476
ATOL, RTOL = 0.002, 0.02
SEED = 20261210

KINDS = {
    'gemm_prefill': ('small', 'real', 'outl'),
    'gemm_decode': ('small', 'real', 'outl'),
    'fa_prefill': ('small', 'n1_inf', 'n1_big', 'n12_inf', 'spike_inf', 'spike3_inf', 'n1_zero'),
    'fa_decode': ('small', 'n1_inf', 'n1_big', 'n2_inf', 'n3_inf', 'spike_inf', 'n1_zero', 'xsafe', 'xmid'),
    'gdn_prefill': ('small',) + tuple(f'{b}{s}' for b in 'abcdef' for s in 'zn'),
    'gdn_decode': ('small',) + tuple(f'{b}{s}' for b in 'abcdef' for s in 'zn'),
}
GDN_DIST = {'a': ((-0.02, -0.001), (0.3, 0.7)), 'b': ((-0.15, -0.03), (0.3, 0.7)), 'c': ((-0.6, -0.2), (0.7, 0.99)),
            'd': ((-0.15, -0.03), (0.05, 0.3)), 'e': ((-0.02, -0.001), (0.7, 0.99)), 'f': ((-0.15, -0.03), (0.3, 0.7))}


def f16(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def prepare_draw(specs):
    """compiler_run/prepare.py's own seed-1234 draws (role order = specs order; outputs skipped but drawn)."""
    rng = np.random.default_rng(1234)
    out = {}
    for role, (shape, dt) in specs.items():
        x = rng.uniform(0.03, 0.12, shape) * rng.choice([-1, 1], shape)
        if role == 'gates':
            x = -np.abs(x)
        if role == 'betas':
            x = np.abs(x)
        if role == 'mask':
            x = -np.abs(x)
        if role in ('Y', 'output', 'S1'):
            continue
        out[role] = x.astype(dt)
    return out


# ------------------------------------------------------------------------------------------------ GEMM
def gemm_inputs(op, sh, kind, seed=SEED):
    M, N, K = sh.get('M', 1), sh['N'], sh['K']
    xs = [M, K] if op == 'gemm_prefill' else [K]
    if kind == 'small':
        return prepare_draw({'X': (xs, 'float16'), 'W': ([N, K], 'float16'), 'Y': (None, 'float32')})
    rng = np.random.default_rng(seed + 7 * M + 13 * N + 17 * K)
    x = rng.standard_normal(xs)
    if kind == 'real':     # activations N(0,1), weights N(0, 1/K): y ~ N(0,1)
        w = rng.standard_normal([N, K]) / math.sqrt(K)
    elif kind == 'outl':   # LLM-like: 1 % of the K channels are x30 outliers, weights N(0, 0.02^2)
        ch = rng.random(K) < 0.01
        x = x * np.where(ch, 30.0, 1.0)
        w = rng.standard_normal([N, K]) * 0.02
    else:
        raise ValueError(kind)
    return dict(X=x.astype(np.float16), W=w.astype(np.float16))


def gemm_oracle(a):
    return {'Y': a['X'].astype(np.float64) @ a['W'].astype(np.float64).T}


def gemm_emulate(a):
    return {'Y': (a['X'].astype(np.float32) @ a['W'].astype(np.float32).T).astype(np.float32)}


# ------------------------------------------------------------------------------------------------ FA prefill
def causal(S, masked):
    m = np.zeros([S, S], np.float16)
    m[np.triu_indices(S, 1)] = np.float16(masked)
    return m


def fa_prefill_inputs(sh, kind, seed=SEED):
    """fa_check/fa_ref.make_inputs with H / KVH from the shape (identical draws for H32 KVH8)."""
    S, H, KVH = sh['S'], sh['H'], sh['KVH']
    if kind == 'small':
        return prepare_draw({'Q': ([H, S, D], 'float16'), 'K': ([KVH, S, D], 'float16'), 'V': ([KVH, S, D], 'float16'),
                             'mask': ([S, S], 'float16')})
    rng = np.random.default_rng(seed)
    qs = 1.2 if kind.startswith('n12') else 1.0
    q = rng.standard_normal((H, S, D)) * qs
    k = rng.standard_normal((KVH, S, D)) * qs
    v = rng.standard_normal((KVH, S, D))
    if kind.startswith('spike'):
        k[:, ::29, :] *= 3.0 if kind.startswith('spike3') else 1.8
    if kind.endswith('_inf'):
        mask = causal(S, -np.inf)
    elif kind.endswith('_big'):
        mask = causal(S, -65504.0)
    else:
        mask = np.zeros([S, S], np.float16)
    return dict(Q=q.astype(np.float16), K=k.astype(np.float16), V=v.astype(np.float16), mask=mask)


def fa_oracle(a):
    """FP64 attention by definition (prepare.py's formula, GQA group = H / KVH); -inf mask entries give p = 0, a query row without any key gives 0."""
    q, k, v = (a[x].astype(np.float64) for x in ('Q', 'K', 'V'))
    mask = a['mask'].astype(np.float64)
    dec = q.ndim == 2
    if dec:
        q = q[:, None, :]
    g = q.shape[0] // k.shape[0]
    out = np.empty(q.shape)
    for h in range(q.shape[0]):
        s = q[h] @ k[h // g].T / math.sqrt(D) + mask
        top = s.max(axis=-1, keepdims=True)
        p = np.exp(s - np.where(np.isneginf(top), 0.0, top))
        p /= np.where(np.isneginf(top), 1.0, p.sum(axis=-1, keepdims=True))
        out[h] = p @ v[h // g]
    return {'output': out[:, 0, :] if dec else out}


def fa_prefill_emulate(a, BC):
    """FP16 path of fa_prefill (fa_check/fa_ref.emulate, GQA generalised)."""
    q, k, v = a['Q'].astype(np.float32), a['K'].astype(np.float32), a['V'].astype(np.float32)
    S = q.shape[1]
    mask = a['mask'].astype(np.float32)
    live = mask > -16.0
    madd = np.where(live, f16(mask * np.float32(np.float16(1.4426950408889634))), 0).astype(np.float32)
    qk = np.float32(np.float16(np.float32(SCALE) * np.float32(1.4426950408889634)))
    g = q.shape[0] // k.shape[0]
    out = np.empty(q.shape, np.float32)
    with np.errstate(over='ignore', invalid='ignore'):
        for h in range(q.shape[0]):
            m = np.full(S, -10000.0, np.float32)
            l = np.zeros(S, np.float32)
            O = np.zeros((S, D), np.float32)
            for c in range(0, S, BC):
                e = min(S, c + BC)
                s = f16(f16(q[h] @ k[h // g, c:e].T) * qk)
                s = np.where(live[:, c:e], f16(s + madd[:, c:e]), np.float32(-65504.0))
                cur = np.maximum(f16(m), s.max(axis=1))
                p = f16(np.exp2(f16(s - cur[:, None])))
                rs = f16(p.sum(axis=1, dtype=np.float32))
                fac = f16(np.exp2(f16(m - cur)))
                l = (l * fac + rs).astype(np.float32)
                m = np.maximum(m, cur).astype(np.float32)
                O = f16(fac[:, None] * O + p @ v[h // g, c:e])
            out[h] = f16(f16(1.0 / l)[:, None] * O)
    return {'output': out}


# ------------------------------------------------------------------------------------------------ FA decode
def fa_mask_positions(KV, rng):
    m = np.zeros(KV, bool)
    m[KV - KV // 8:] = True
    m |= rng.random(KV) < 0.15
    if KV >= 192:
        m[64:128] = True
    m[0] = False
    return m


def fa_decode_inputs(sh, kind, seed=SEED):
    """fa_dec_gdn_check/ref.fa_inputs with H / KVH from the shape (identical draws for H32 KVH8)."""
    KV, H, KVH = sh['KV'], sh['H'], sh['KVH']
    if kind in ('xsafe', 'xmid'):
        rng = np.random.default_rng(seed + KV + (1 if kind == 'xmid' else 2))
        ip = rng.integers(-6, 0, KV).astype(np.float64)
        if kind == 'xsafe':
            fr = np.where(rng.random(KV) < 0.5, rng.uniform(0.0, 0.12, KV), rng.uniform(0.88, 0.999, KV))
        else:
            fr = rng.uniform(0.40, 0.60, KV)
        x = ip + fr
        x[0] = 0.0
        d = x / 1.4426950408889634
        q = np.zeros((H, D)); q[:, 0] = 8.0
        k = np.zeros((KVH, KV, D)); k[:, :, 0] = d / (8.0 * SCALE)
        v = rng.standard_normal((KVH, KV, D))
        return dict(Q=q.astype(np.float16), K=k.astype(np.float16), V=v.astype(np.float16), mask=np.zeros(KV, np.float16))
    if kind == 'small':
        return prepare_draw({'Q': ([H, D], 'float16'), 'K': ([KVH, KV, D], 'float16'), 'V': ([KVH, KV, D], 'float16'),
                             'mask': ([KV], 'float16')})
    rng = np.random.default_rng(seed + KV)
    s = {'n1': 1.0, 'n2': math.sqrt(2.0), 'n3': math.sqrt(3.0), 'spike': 1.0}[kind.split('_')[0]]
    q = rng.standard_normal((H, D)) * s
    k = rng.standard_normal((KVH, KV, D)) * s
    v = rng.standard_normal((KVH, KV, D))
    pos = fa_mask_positions(KV, rng)
    if kind.startswith('spike'):
        k[:, 3::29, :] *= 3.0
    mask = np.zeros(KV, np.float16)
    if kind.endswith('_inf'):
        mask[pos] = -np.inf
    elif kind.endswith('_big'):
        mask[pos] = np.float16(-65504.0)
    return dict(Q=q.astype(np.float16), K=k.astype(np.float16), V=v.astype(np.float16), mask=mask)


def fa_decode_emulate(a):
    """FP16 path of fa_decode (fa_dec_gdn_check/ref.fa_emulate, GQA generalised)."""
    q, k, v = a['Q'].astype(np.float32), a['K'].astype(np.float32), a['V'].astype(np.float32)
    H, KVH, KV = q.shape[0], k.shape[0], k.shape[1]
    mv = a['mask'].astype(np.float32)
    mv = np.where(np.isneginf(mv), np.float32(-65504.0), mv)
    l2e = np.float32(np.frombuffer(np.uint16(0x3DC5).tobytes(), np.float16)[0])
    out = np.empty((H, D), np.float32)
    with np.errstate(over='ignore', invalid='ignore'):
        for h in range(H):
            kh = h // (H // KVH)
            m = np.float32(-10000.0)
            l = np.float32(0.0)
            acc = np.zeros(D, np.float32)
            for b in range(0, KV, 64):
                e = min(KV, b + 64)
                s = f16((k[kh, b:e] @ q[h]).astype(np.float32) * np.float32(SCALE))
                s = f16(s + mv[b:e])
                cur = max(m, np.float32(s.max()))
                alpha = f16(np.exp2(f16(f16(m - cur) * l2e)))
                p = f16(np.exp2(f16(f16(s - f16(cur)) * l2e)))
                l = np.float32(l * alpha + p.sum(dtype=np.float32))
                acc = (acc * alpha + p @ v[kh, b:e]).astype(np.float32)
                m = cur
            out[h] = acc * (np.float32(1.0) / l) if l != 0 else 0
    return {'output': out}


# ------------------------------------------------------------------------------------------------ GDN
def _gdn_draw(T, kind, rng, HK, HV):
    gr, br = GDN_DIST[kind[0]]
    q = rng.standard_normal((T, HK, D))
    if kind[0] == 'f':
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
    k = rng.standard_normal((T, HK, D))
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = rng.standard_normal((T, HV, D))
    g = rng.uniform(gr[0], gr[1], (T, HV))
    b = rng.uniform(br[0], br[1], (T, HV))
    return {n: f16(x) for n, x in dict(Q=q, K=k, V=v, gates=g, betas=b).items()}


def gdn_tm_inputs(T, kind, HK, HV, seed=SEED):
    """Token-major FP32 arrays (fa_dec_gdn_check/ref.gdn_inputs; identical draws for HK16 HV32).  S0 [HV][v][k]."""
    a = _gdn_draw(T, kind, np.random.default_rng(seed + 7919 * T + ord(kind[0])), HK, HV)
    if kind[1] == 'z':
        a['S0'] = np.zeros((HV, D, D), np.float32)
    else:
        warm = _gdn_draw(256, kind, np.random.default_rng(seed + 104729 + ord(kind[0])), HK, HV)
        warm['S0'] = np.zeros((HV, D, D), np.float32)
        a['S0'] = gdn_tm_oracle(warm)['S1'].astype(np.float32)
    return {n: np.ascontiguousarray(x, np.float32) for n, x in a.items()}


def gdn_tm_oracle(a):
    """FP64 by definition, token by token.  Token-major ABI; S0/S1 [h][v][k]; output / sqrt(D)."""
    q, k, v = (a[x].astype(np.float64) for x in ('Q', 'K', 'V'))
    g, b = a['gates'].astype(np.float64), a['betas'].astype(np.float64)
    T, HV = v.shape[0], v.shape[1]
    hk = np.arange(HV) % q.shape[1]
    S = a['S0'].astype(np.float64).transpose(0, 2, 1).copy()     # -> [h][k][v]
    out = np.empty((T, HV, D))
    for t in range(T):
        S *= np.exp(g[t])[:, None, None]
        kt, qt = k[t, hk], q[t, hk]
        delta = (v[t] - np.einsum('hk,hkv->hv', kt, S)) * b[t][:, None]
        S += kt[:, :, None] * delta[:, None, :]
        out[t] = np.einsum('hk,hkv->hv', qt, S)
    return {'output': out / math.sqrt(D), 'S1': S.transpose(0, 2, 1)}


def gdn_prefill_inputs(sh, kind, seed=SEED):
    T, HK, HV = sh['T'], sh['HK'], sh['HV']
    if kind == 'small':
        return prepare_draw({'Q': ([T, HK, D], 'float32'), 'K': ([T, HK, D], 'float32'), 'V': ([T, HV, D], 'float32'),
                             'gates': ([T, HV], 'float32'), 'betas': ([T, HV], 'float32'), 'S0': ([HV, D, D], 'float32')})
    return gdn_tm_inputs(T, kind, HK, HV, seed)


def gdn_prefill_emulate(a):
    """FP16/FP32 mixed path of gdn_prefill/kernel.py (chunk 64, WY form) = fa_dec_gdn_check/ref.gdn_emulate."""
    HV = a['V'].shape[1]
    hk = np.arange(HV) % a['Q'].shape[1]
    q, k, v = a['Q'].astype(np.float32), a['K'].astype(np.float32), a['V'].astype(np.float32)
    G, B = a['gates'].astype(np.float32), a['betas'].astype(np.float32)
    T = v.shape[0]
    St = a['S0'].astype(np.float32).transpose(0, 2, 1).copy()
    out = np.empty((T, HV, D), np.float32)
    l2e = np.float32(np.frombuffer(np.uint16(15813).tobytes(), np.float16)[0])
    tri_s = np.tril(np.ones((64, 64), bool), -1)
    with np.errstate(over='ignore', invalid='ignore'):
        for c in range(0, T, 64):
            g = G[c:c + 64].T
            beta = B[c:c + 64].T
            scan = np.cumsum(g, axis=1, dtype=np.float32)
            gamma = f16(scan)
            lam = np.exp(np.clip(scan, -20.0, 0.0)).astype(np.float32)
            lamh = f16(lam)
            kc = f16(k[c:c + 64, hk].transpose(1, 0, 2))
            qc = f16(q[c:c + 64, hk].transpose(1, 0, 2))
            vc = v[c:c + 64].transpose(1, 0, 2)
            kp = f16(kc * lamh[:, :, None])
            qp = f16(qc * lamh[:, :, None])
            st16 = f16(St)
            kk = f16(kc @ kc.transpose(0, 2, 1))
            vi = f16(kp @ st16)
            qk = f16(qc @ kc.transpose(0, 2, 1))
            oi = f16(qp @ st16)
            diff = f16(gamma[:, :, None] - gamma[:, None, :])
            diff = np.clip(diff, -20.0, 0.0)
            ev = f16(np.exp2(f16(diff * l2e)))
            decay = np.where(tri_s, ev, 0).astype(np.float32)
            decay_a = decay + np.eye(64, dtype=np.float32)
            L = f16(f16(kk * decay) * f16(beta)[:, :, None])
            Tinv = np.zeros((HV, 64, 64), np.float32)
            for blk in (0, 32):
                for t in range(32):
                    acc = np.zeros((HV, 32), np.float32)
                    for z in range(t):
                        acc = f16(acc - f16(L[:, blk + t, blk + z][:, None] * Tinv[:, blk + z, blk:blk + 32]))
                    acc[:, t] = 1.0
                    acc[:, t + 1:] = 0.0
                    Tinv[:, blk + t, blk:blk + 32] = acc
            prod = f16(L[:, 32:, :32] @ Tinv[:, :32, :32])
            Tinv[:, 32:, :32] = f16(f16(-Tinv[:, 32:, 32:]) @ prod)
            prime = f16((vc - vi) * beta[:, :, None])
            aa = f16(qk * decay_a)
            delta = f16(Tinv @ prime)
            dl = decay_a[:, 63, :]
            p2 = f16(delta * dl[:, :, None])
            su = f16(kc.transpose(0, 2, 1) @ p2)
            oa = f16(aa @ delta)
            out[c:c + 64] = ((oi + oa) * np.float32(0.08838834764831845)).transpose(1, 0, 2)
            St = (St * lam[:, 63][:, None, None] + su).astype(np.float32)
    return {'output': out, 'S1': St.transpose(0, 2, 1)}


def gdn_decode_inputs(sh, kind, seed=SEED):
    """Head-major decode ABI.  Real kinds: the GDN prefill distributions at T=1 (q of kind f L2-normalised, others
    N(0,1), k L2-normalised); suffix n: S0 = FP64 state after 256 warm-up tokens (as gdn_prefill), z: S0 = 0."""
    HK, HV = sh['HK'], sh['HV']
    if kind == 'small':
        return prepare_draw({'Q': ([HK, 1, D], 'float16'), 'K': ([HK, 1, D], 'float16'), 'V': ([HV, 1, D], 'float16'),
                             'gates': ([HV, 1], 'float16'), 'betas': ([HV, 1], 'float16'), 'S0': ([HV, D, D], 'float32')})
    tm = gdn_tm_inputs(1, kind, HK, HV, seed)
    return dict(Q=tm['Q'].transpose(1, 0, 2).astype(np.float16), K=tm['K'].transpose(1, 0, 2).astype(np.float16),
                V=tm['V'].transpose(1, 0, 2).astype(np.float16), gates=tm['gates'].T.astype(np.float16),
                betas=tm['betas'].T.astype(np.float16), S0=np.ascontiguousarray(tm['S0'].transpose(0, 2, 1)))


def gdn_decode_oracle(a):
    q, k, v = (a[x].astype(np.float64) for x in ('Q', 'K', 'V'))
    HK, HV = q.shape[0], v.shape[0]
    S = a['S0'].astype(np.float64).copy()                         # [h][k][v]
    out = np.empty((HV, 1, D))
    for h in range(HV):
        S[h] *= math.exp(float(a['gates'][h, 0]))
        delta = (v[h, 0] - k[h % HK, 0] @ S[h]) * float(a['betas'][h, 0])
        S[h] += np.outer(k[h % HK, 0], delta)
        out[h, 0] = q[h % HK, 0] @ S[h]
    return {'output': out, 'S1': S}


def gdn_decode_emulate(a):
    q, k, v = (a[x].astype(np.float32) for x in ('Q', 'K', 'V'))
    HK, HV = q.shape[0], v.shape[0]
    S = a['S0'].astype(np.float32).copy()
    out = np.empty((HV, 1, D), np.float32)
    for h in range(HV):
        S[h] *= np.float32(np.exp(np.float32(a['gates'][h, 0])))
        delta = (v[h, 0] - k[h % HK, 0] @ S[h]) * np.float32(a['betas'][h, 0])
        S[h] += np.outer(k[h % HK, 0], delta).astype(np.float32)
        out[h, 0] = q[h % HK, 0] @ S[h]
    return {'output': f16(out), 'S1': S}


# ------------------------------------------------------------------------------------------------ dispatch
OUTS = {'gemm_prefill': ('Y',), 'gemm_decode': ('Y',), 'fa_prefill': ('output',), 'fa_decode': ('output',),
        'gdn_prefill': ('output', 'S1'), 'gdn_decode': ('output', 'S1')}
ROLES = {'gemm_prefill': ('X', 'W'), 'gemm_decode': ('X', 'W'), 'fa_prefill': ('Q', 'K', 'V', 'mask'),
         'fa_decode': ('Q', 'K', 'V', 'mask'), 'gdn_prefill': ('Q', 'K', 'V', 'gates', 'betas', 'S0'),
         'gdn_decode': ('Q', 'K', 'V', 'gates', 'betas', 'S0')}


def inputs(op, sh, kind):
    if op.startswith('gemm'):
        return gemm_inputs(op, sh, kind)
    return dict(fa_prefill=fa_prefill_inputs, fa_decode=fa_decode_inputs, gdn_prefill=gdn_prefill_inputs,
                gdn_decode=gdn_decode_inputs)[op](sh, kind)


def oracle(op, a):
    if op.startswith('gemm'):
        return gemm_oracle(a)
    if op.startswith('fa'):
        return fa_oracle(a)
    return gdn_tm_oracle(a) if op == 'gdn_prefill' else gdn_decode_oracle(a)


def emulate(op, a, tiles=None):
    if op.startswith('gemm'):
        return gemm_emulate(a)
    if op == 'fa_prefill':
        return fa_prefill_emulate(a, (tiles or {}).get('BC', 320))
    if op == 'fa_decode':
        return fa_decode_emulate(a)
    return gdn_prefill_emulate(a) if op == 'gdn_prefill' else gdn_decode_emulate(a)


def compare(out, ref, atol=ATOL, rtol=RTOL):
    out = np.asarray(out, np.float64)
    ref = np.asarray(ref, np.float64)
    err = np.abs(out - ref)
    lim = atol + rtol * np.abs(ref)
    bad = ~(err <= lim)
    scale = float(np.sqrt(np.mean(ref * ref))) or 1.0
    fin = np.isfinite(err)
    return dict(n=int(ref.size), fail=int(bad.sum()), fail_frac=float(bad.mean()), nonfinite=int((~np.isfinite(out)).sum()),
                max_abs_err=float(np.max(err[fin])) if fin.any() else float('nan'),
                max_ratio=float(np.max((err / lim)[fin])) if fin.any() else float('inf'),
                rms_rel=float(np.sqrt(np.mean(err[fin] ** 2)) / scale) if fin.any() else float('inf'),
                ref_rms=scale, ref_max=float(np.max(np.abs(ref))),
                zero_pass_frac=float(np.mean(np.abs(ref) <= lim)))

# ------------------------------------------------------------------------------------------------ the kinds that whole kernels are checked on beside KINDS
FA_GAP = ('lpad', 'lpadz', 'slide', 'hole', 'norow')
GEMM_GAP = ('mact', 'prodovf', 'sumovf', 'yovf')
GDD_GAP = ('s5z', 's5r', 's3n', 's4n', 's7r')
GAP_SEED = 20261222


def fa_gap_visible(S, kind, rng):
    """visible[query, key]; every rule is causal (key <= query) and hides more; offsets are odd so that no edge is a tile edge."""
    i = np.arange(S)
    vis = i[None, :] <= i[:, None]
    diag = np.eye(S, dtype=bool)
    if kind in ('lpad', 'lpadz'):
        P = S // 4 + 5
        vis[:, :P] = False
        if kind == 'lpad':
            vis |= diag
    elif kind == 'slide':
        vis &= i[None, :] > i[:, None] - (S // 8 + 3)
    elif kind == 'hole':
        vis[:, S // 4 + 3:S // 2 + 7] = False
        vis[:, rng.random(S) < 0.10] = False
        vis |= diag
    elif kind == 'norow':
        a = S // 3 + 1
        vis[a:a + S // 3] = False
        vis[rng.choice(S, 9, replace=False)] = False
        vis[0] = False
        vis[S - 1] = False
    return vis


def fa_gap_inputs(sh, kind, seed=GAP_SEED):
    S, H, KVH = sh['S'], sh['H'], sh['KVH']
    rng = np.random.default_rng([seed, S, H, KVH, FA_GAP.index(kind)])
    vis = fa_gap_visible(S, kind, rng)
    q, k, v = rng.standard_normal((H, S, D)), rng.standard_normal((KVH, S, D)), rng.standard_normal((KVH, S, D))
    if kind in ('lpad', 'lpadz'):
        edge = [S // 4 + 4, S // 4 + 5]
    elif kind == 'hole':
        edge = [S // 4 + 2, S // 4 + 3, S // 2 + 6, S // 2 + 7]
    else:
        edge = []
    v[:, edge] *= 8.0                                                         # keys on both sides of a mask edge weigh more
    mask = np.where(vis, np.float16(0), np.float16(-np.inf)).astype(np.float16)
    return dict(Q=q.astype(np.float16), K=k.astype(np.float16), V=v.astype(np.float16), mask=mask)


def gemm_gap_inputs(op, sh, kind, seed=GAP_SEED):
    M, N, K = sh.get('M', 1), sh['N'], sh['K']
    rng = np.random.default_rng([seed, M, N, K, GEMM_GAP.index(kind)])
    x, w = rng.standard_normal((M, K)), rng.standard_normal((N, K)) / math.sqrt(K)
    ms, ns = rng.choice([-1.0, 1.0], (M, 1)), rng.choice([-1.0, 1.0], (N, 1))
    lo, hi = rng.permutation(K // 2), K // 2 + rng.permutation(K - K // 2)
    u = lambda n: rng.uniform(1.0, 1.1, (N, n))
    if kind == 'mact':                                                        # massive activations, ordinary weights
        w = rng.standard_normal((N, K)) * 0.02
        x[:, [lo[0], hi[0]]] = 8000.0 * rng.choice([-1.0, 1.0], (M, 2))
    elif kind == 'prodovf':                                                   # two pairs: a product of 8e4..8.8e4 (over 65504) and one of -0.8125 times that; the sum of a pair is 1.5e4..1.65e4
        for a, b in ((lo[0], hi[0]), (hi[1], lo[1])):
            x[:, [a, b]] = 400.0 * ms
            t = u(1) * 200.0 * ns
            w[:, [a]], w[:, [b]] = t, -0.8125 * t
    elif kind == 'sumovf':                                                    # 4 x +3e4 in the first half of K, 3 x -3e4 in the second
        x[:, np.r_[lo[:4], hi[:3]]] = 200.0 * ms
        w[:, lo[:4]], w[:, hi[:3]] = 150.0 * u(4) * ns, -150.0 * u(3) * ns
    elif kind == 'yovf':                                                      # 4 x +3e4: |y| about 1.26e5
        x[:, np.r_[lo[:2], hi[:2]]] = 200.0 * ms
        w[:, np.r_[lo[:2], hi[:2]]] = 150.0 * u(4) * ns
    x = x if op == 'gemm_prefill' else x[0]
    return dict(X=x.astype(np.float16), W=w.astype(np.float16))


def gdd_gap_inputs(sh, kind):
    import gdn_stress as ST
    if kind == 's7r':
        tm = ST.inputs(1, 's4z', sh['HK'], sh['HV'])
        tm['S0'] = (1000.0 * np.random.default_rng([GAP_SEED, 7]).standard_normal((sh['HV'], D, D))).astype(np.float32)
        tm['Q'] = np.clip(tm['Q'], -3.0, 3.0)
    else:
        tm = ST.inputs(1, kind, sh['HK'], sh['HV'])
    return dict(Q=tm['Q'].transpose(1, 0, 2).astype(np.float16), K=tm['K'].transpose(1, 0, 2).astype(np.float16),
                V=tm['V'].transpose(1, 0, 2).astype(np.float16), gates=tm['gates'].T.astype(np.float16),
                betas=tm['betas'].T.astype(np.float16), S0=np.ascontiguousarray(tm['S0'].transpose(0, 2, 1)))


def every_kind(op): return KINDS[op] + dict(fa_prefill=("n12", "spike3_big", *FA_GAP), gemm_prefill=GEMM_GAP, gemm_decode=GEMM_GAP, gdn_decode=GDD_GAP).get(op, ())


def inputs_of(op, sh, kind):
    """the inputs of a whole kernel, any kind of every_kind(op)"""
    if op == 'fa_prefill':
        return fa_gap_inputs(sh, kind) if kind in FA_GAP else fa_prefill_inputs(sh, kind)
    if op.startswith('gemm'):
        return (gemm_gap_inputs if kind in GEMM_GAP else gemm_inputs)(op, sh, kind)
    if op == 'gdn_decode':
        return gdd_gap_inputs(sh, kind) if kind in GDD_GAP else gdn_decode_inputs(sh, kind)
    return dict(fa_decode=fa_decode_inputs, gdn_prefill=gdn_prefill_inputs)[op](sh, kind)
