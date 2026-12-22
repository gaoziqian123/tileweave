"""FA decode / GDN prefill real-magnitude input check (dev-fadec-gdn-realinput-20261210): input generator, FP64
oracle, FP16 path emulation, comparison (numpy only; dev host and build host).

FA decode contract (tilelang/examples/hexagon/fa_decode/kernel.py, compiler_run/prepare.py):
  Q [32,128] f16, K/V [8,KV,128] f16, mask [KV] f16 additive, output [32,128] f32; query head h uses KV head h // 4;
  scale 1/sqrt(128) (specialized 0.0883883476).  -inf in the mask is replaced by -65504 inside the kernel.
GDN prefill contract (examples/hexagon/gdn_prefill/kernel.py; prepare.py oracle; ggml ops.cpp gated_delta_net):
  token-major FP32 ABI with FP16-origin values: Q/K [T,16,128], V [T,32,128], gates/betas [T,32], S0/S1 [32,128v,128k].
  Value head h reads key/query head h % 16.  gates = log decay (state *= exp(g)), betas = beta; both are INPUTS
  (no sigmoid / softplus in the operator).  The operator does NOT normalize q or k (the caller L2-normalizes them,
  as Qwen3-Next does); output = (q . S_t) / sqrt(128) (scale applied inside the operator).
  Recurrence per token: S *= exp(g); delta = (v - k S) * beta; S += k^T delta; o = q S / sqrt(128).
"""
import math

import numpy as np

D, H, KVH = 128, 32, 8
HK, HV = 16, 32
SCALE = 0.0883883476
ATOL, RTOL = 0.002, 0.02
SEED = 20261210

FA_KINDS = ('small', 'n1_inf', 'n1_big', 'n2_inf', 'n3_inf', 'spike_inf', 'n1_zero', 'n3_zero')
GDN_BASE = ('small', 'a', 'b', 'c', 'd', 'e', 'f')
GDN_KINDS = ('small',) + tuple(f'{b}{s}' for b in GDN_BASE[1:] for s in ('z', 'n'))
# a: gates near 1 (g in [-0.02,-0.001]), beta mid [0.3,0.7]      b: gates mid [-0.15,-0.03], beta mid
# c: gates fast [-0.6,-0.2], beta high [0.7,0.99]                 d: gates mid, beta low [0.05,0.3]
# e: gates near 1, beta high                                      f: as b but q L2-normalized (model convention)
# suffix z: S0 = 0; n: S0 = FP64 state after 256 warm-up tokens of the same distribution (seed differs)
GDN_DIST = {'a': ((-0.02, -0.001), (0.3, 0.7)), 'b': ((-0.15, -0.03), (0.3, 0.7)), 'c': ((-0.6, -0.2), (0.7, 0.99)),
            'd': ((-0.15, -0.03), (0.05, 0.3)), 'e': ((-0.02, -0.001), (0.7, 0.99)), 'f': ((-0.15, -0.03), (0.3, 0.7))}


def f16(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


# ----------------------------------------------------------------------------------------------- FA decode
def prepare_draw(specs):
    """compiler_run/prepare.py's own seed-1234 inputs for an entry (role order = specs order)."""
    rng = np.random.default_rng(1234)
    out = {}
    for role, (shape, dt) in specs.items():
        x = rng.uniform(0.03, 0.12, shape) * rng.choice([-1, 1], shape)
        if role == 'gates':
            x = -np.abs(x)
        if role in ('betas',):
            x = np.abs(x)
        if role == 'mask':
            x = -np.abs(x)
        if role in ('Y', 'output', 'S1'):
            continue
        out[role] = x.astype(dt)
        if dt == 'float32' and role != 'S0':
            out[role] = x.astype('float16').astype('float32')
    return out


def fa_mask_positions(KV, rng):
    """Masked key positions of the real-mask kinds: a padded tail (1/8 of KV), 15 % scattered keys (other sequences in
    the cache) and, for KV >= 192, the whole block [64,128) (a fully masked 64-key block).  Key 0 is never masked."""
    m = np.zeros(KV, bool)
    m[KV - KV // 8:] = True
    m |= rng.random(KV) < 0.15
    if KV >= 192:
        m[64:128] = True
    m[0] = False
    return m


def fa_inputs(KV, kind, seed=SEED):
    if kind in ('xsafe', 'xmid'):
        # Round-2 targeted kinds: every query head q = 8 e0, key j = (d_j / (8 * scale)) e0 + 0 elsewhere, so the
        # kernel's base-2 softmax argument x_j = (s_j - max) * log2e is ~ a chosen value.  Key 0 holds the maximum
        # (x = 0), so the running max never changes after block 0 (alpha = 0 then 1).  xsafe: frac(x_j) in
        # [0, 0.12] U [0.88, 1); xmid: frac(x_j) in [0.40, 0.60]; integer parts uniform in [-6, -1].  V ~ N(0,1),
        # mask all zero.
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
        return prepare_draw({'Q': ((H, D), 'float16'), 'K': ((KVH, KV, D), 'float16'), 'V': ((KVH, KV, D), 'float16'),
                             'mask': ((KV,), 'float16')})
    rng = np.random.default_rng(seed + KV)
    s = {'n1': 1.0, 'n2': math.sqrt(2.0), 'n3': math.sqrt(3.0), 'spike': 1.0}[kind.split('_')[0]]
    q = rng.standard_normal((H, D)) * s
    k = rng.standard_normal((KVH, KV, D)) * s
    v = rng.standard_normal((KVH, KV, D))
    pos = fa_mask_positions(KV, rng)
    if kind.startswith('spike'):
        k[:, 3::29, :] *= 3.0   # sink keys -> score std ~3 on those keys, peaked rows
    mask = np.zeros(KV, np.float16)
    if kind.endswith('_inf'):
        mask[pos] = -np.inf
    elif kind.endswith('_big'):
        mask[pos] = np.float16(-65504.0)
    return dict(Q=q.astype(np.float16), K=k.astype(np.float16), V=v.astype(np.float16), mask=mask)


def fa_oracle(a):
    q, k, v = (a[x].astype(np.float64) for x in ('Q', 'K', 'V'))
    mask = a['mask'].astype(np.float64)
    g = q.shape[0] // k.shape[0]
    out = np.empty((q.shape[0], D))
    for h in range(q.shape[0]):
        s = k[h // g] @ q[h] / math.sqrt(D) + mask
        s -= s.max()
        p = np.exp(s)
        out[h] = (p / p.sum()) @ v[h // g]
    return out


def fa_emulate(a):
    """FP16 path of fa_decode/kernel.py per 64-key block: scores fp16(scale * fp32 dot); + mask (-inf -> -65504) in fp16;
    block max; alpha = exp2(fp16(fp16(m_prev - m) * log2e16)); p = exp2(fp16(fp16(s - fp16(m)) * log2e16)) fp16;
    l = l*alpha + fp32 sum(p); acc = acc*alpha + sum p_j v_j (fp32); out = acc / l."""
    q, k, v = a['Q'].astype(np.float32), a['K'].astype(np.float32), a['V'].astype(np.float32)
    KV = k.shape[1]
    mv = a['mask'].astype(np.float32)
    mv = np.where(np.isneginf(mv), np.float32(-65504.0), mv)
    l2e = np.float32(np.float16(np.frombuffer(np.uint16(0x3DC5).tobytes(), np.float16)[0]))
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
    return out


# ----------------------------------------------------------------------------------------------- GDN prefill
def _gdn_draw(T, kind, rng):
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


def gdn_inputs(T, kind, seed=SEED):
    """Token-major FP32 arrays (FP16-representable except S0) in the entry ABI layout."""
    if kind == 'small':
        return prepare_draw({'Q': ((T, HK, D), 'float32'), 'K': ((T, HK, D), 'float32'), 'V': ((T, HV, D), 'float32'),
                             'gates': ((T, HV), 'float32'), 'betas': ((T, HV), 'float32'), 'S0': ((HV, D, D), 'float32')})
    a = _gdn_draw(T, kind, np.random.default_rng(seed + 7919 * T + ord(kind[0])))
    if kind[1] == 'z':
        a['S0'] = np.zeros((HV, D, D), np.float32)
    else:
        warm = _gdn_draw(256, kind, np.random.default_rng(seed + 104729 + ord(kind[0])))
        warm['S0'] = np.zeros((HV, D, D), np.float32)
        a['S0'] = gdn_oracle(warm)['S1'].astype(np.float32)
    return {n: np.ascontiguousarray(x, np.float32) for n, x in a.items()}


def gdn_oracle(a):
    """FP64 by definition, token by token, all 32 value heads at once.  State kept as S[h][k][v]."""
    q, k, v = (a[x].astype(np.float64) for x in ('Q', 'K', 'V'))
    g, b = a['gates'].astype(np.float64), a['betas'].astype(np.float64)
    T = v.shape[0]
    hk = np.arange(HV) % HK
    S = a['S0'].astype(np.float64).transpose(0, 2, 1).copy()     # ABI [h][v][k] -> [h][k][v]
    out = np.empty((T, HV, D))
    for t in range(T):
        S *= np.exp(g[t])[:, None, None]
        kt, qt = k[t, hk], q[t, hk]                                   # [HV, D]
        delta = (v[t] - np.einsum('hk,hkv->hv', kt, S)) * b[t][:, None]
        S += kt[:, :, None] * delta[:, None, :]
        out[t] = np.einsum('hk,hkv->hv', qt, S)
    return {'output': out / math.sqrt(D), 'S1': S.transpose(0, 2, 1)}


def gdn_emulate(a):
    """FP16/FP32 mixed path of gdn_prefill/kernel.py (chunk 64, WY form), vectorized over the 32 value heads.
    fp16 HMX operands with fp32 accumulation rounded to fp16 on store; fp32 state; see phase1a..phase6."""
    hk = np.arange(HV) % HK
    q, k, v = a['Q'].astype(np.float32), a['K'].astype(np.float32), a['V'].astype(np.float32)
    G, B = a['gates'].astype(np.float32), a['betas'].astype(np.float32)
    T = v.shape[0]
    St = a['S0'].astype(np.float32).transpose(0, 2, 1).copy()       # [h][k][v] fp32 (sr transposed)
    out = np.empty((T, HV, D), np.float32)
    l2e = np.float32(np.frombuffer(np.uint16(15813).tobytes(), np.float16)[0])
    tri_s = np.tril(np.ones((64, 64), bool), -1)
    with np.errstate(over='ignore', invalid='ignore'):
        for c in range(0, T, 64):
            g = G[c:c + 64].T                                            # [h,64]
            beta = B[c:c + 64].T
            scan = np.cumsum(g, axis=1, dtype=np.float32)
            gamma = f16(scan)
            lam = np.exp(np.clip(scan, -20.0, 0.0)).astype(np.float32)
            lamh = f16(lam)
            kc = f16(k[c:c + 64, hk].transpose(1, 0, 2))                 # [h,64,128]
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
            L = f16(f16(kk * decay) * f16(beta)[:, :, None])               # strictly lower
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
            dl = decay_a[:, 63, :]                                       # exp(gamma63 - gamma_t), 1 at t=63
            p2 = f16(delta * dl[:, :, None])
            su = f16(kc.transpose(0, 2, 1) @ p2)                         # [h][k][v]
            oa = f16(aa @ delta)
            out[c:c + 64] = ((oi + oa) * np.float32(0.08838834764831845)).transpose(1, 0, 2)
            St = (St * lam[:, 63][:, None, None] + su).astype(np.float32)
    return {'output': out, 'S1': St.transpose(0, 2, 1)}


# ----------------------------------------------------------------------------------------------- comparison
def compare(out, ref, atol=ATOL, rtol=RTOL):
    out = np.asarray(out, np.float64)
    ref = np.asarray(ref, np.float64)
    err = np.abs(out - ref)
    lim = atol + rtol * np.abs(ref)
    bad = ~(err <= lim)
    scale = float(np.sqrt(np.mean(ref * ref))) or 1.0
    return dict(n=int(ref.size), fail=int(bad.sum()), fail_frac=float(bad.mean()), nonfinite=int((~np.isfinite(out)).sum()),
                max_abs_err=float(np.nanmax(err)) if np.isfinite(err).any() else float('nan'),
                max_ratio=float(np.nanmax(err / lim)) if np.isfinite(err).any() else float('inf'),
                rms_rel=float(np.sqrt(np.nanmean(err * err)) / scale), ref_rms=scale, ref_max=float(np.max(np.abs(ref))),
                zero_pass_frac=float(np.mean(np.abs(ref) <= lim)))


def fail_where(out, ref, axes_names, atol=ATOL, rtol=RTOL):
    """Per-axis counts of failing elements -> compact location summary."""
    bad = ~(np.abs(np.asarray(out, np.float64) - ref) <= atol + rtol * np.abs(ref))
    res = {}
    for ax, name in enumerate(axes_names):
        other = tuple(i for i in range(bad.ndim) if i != ax)
        cnt = bad.sum(axis=other)
        nz = np.nonzero(cnt)[0]
        res[name] = dict(n_with_fail=int(nz.size), first=int(nz[0]) if nz.size else None,
                         last=int(nz[-1]) if nz.size else None, top=[[int(i), int(cnt[i])] for i in np.argsort(-cnt)[:6] if cnt[i]])
    return res
