"""FA prefill real-magnitude input check: input generator, FP64 oracle, FP16 path emulation (numpy only).

Contract (examples/hexagon/fa_prefill/kernel.py, compiler_run/prepare.py):
  Q [32, S, 128] f16, K/V [8, S, 128] f16, mask [S, S] f16 additive, output [32, S, 128] f32,
  GQA: query head h uses KV head h // 4, scale 1/sqrt(128).
Kinds (v ~ N(0,1) unless said otherwise):
  small      prepare.py's own input: uniform(0.03, 0.12) * random sign for Q/K/V, mask -|same| (dense, not causal)
  n1_inf     q,k ~ N(0,1) (scale*q.k std ~1.0), causal mask 0 / -inf (llama.cpp convention)
  n1_big     same tensors as n1_inf, causal mask 0 / -65504 (FP16 lowest, the finite big-negative convention)
  n12_inf    q,k ~ N(0, 1.2^2) (scale*q.k std ~1.44), causal -inf
  spike_inf  q,k ~ N(0,1); per KV head, every 29th key is a 'sink' scaled x1.8 -> peaked rows; causal -inf
  spike3_inf as spike_inf with sinks x3 (score std ~3 on those keys).  SECONDARY: a correct FP16 path already fails
             a few dozen elements here (host gate), so only device-vs-emulation agreement is read from it
  n1_zero    q,k ~ N(0,1), all-zero mask (non-causal: every block is fully live)
"""
import math

import numpy as np

D, H, KVH = 128, 32, 8
SCALE = 0.0883883476
KINDS = ('small', 'n1_inf', 'n1_big', 'n12_inf', 'spike_inf', 'spike3_inf', 'n1_zero')
PRIMARY = ('n1_inf', 'n1_big', 'n12_inf', 'spike_inf', 'n1_zero')


def f16(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def causal(S, masked):
    m = np.zeros([S, S], np.float16)
    m[np.triu_indices(S, 1)] = np.float16(masked)
    return m


def make_inputs(S, kind, seed=20261210):
    """Returns dict Q, K, V, mask (float16 arrays, kernel layout)."""
    if kind == 'small':   # replicate prepare.py's per-role draws (seed 1234, role order Q K V mask)
        rng = np.random.default_rng(1234)
        out = {}
        for role, shape in (('Q', (H, S, D)), ('K', (KVH, S, D)), ('V', (KVH, S, D)), ('mask', (S, S))):
            x = rng.uniform(0.03, 0.12, shape) * rng.choice([-1, 1], shape)
            if role == 'mask':
                x = -np.abs(x)
            out[role] = x.astype(np.float16)
        return out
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


def oracle(a):
    """FP64 attention by definition (same formula as prepare.py's oracle; -inf in the mask gives p = 0)."""
    q, k, v = (a[x].astype(np.float64) for x in ('Q', 'K', 'V'))
    mask = a['mask'].astype(np.float64)
    g = q.shape[0] // k.shape[0]
    out = np.empty_like(q)
    for h in range(q.shape[0]):
        s = q[h] @ k[h // g].T / math.sqrt(q.shape[-1]) + mask
        s -= s.max(axis=-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=-1, keepdims=True)
        out[h] = p @ v[h // g]
    return out


def emulate(a, BC=320):
    """FP16 path of fa_prefill (kernel.py softmax_body + HMX steps), per head:
    S = fp16(q.k * fp16(scale*log2e)) (HMX FP32 accumulate, FP16 out); mask m > -16: s + fp16(m*log2e), else -65504;
    block max (fp16) with fp16 seed of the previous FP32 max (init -10000); p = fp16(exp2(fp16(s - m)));
    row sum FP32 -> fp16; factor = fp16(exp2(fp16(prev - cur))); l = l*factor + rowsum (FP32);
    O = fp16(factor*O + P V) (HMX prefix product, FP16 tiles); out = fp16(fp16(1/l) * O)."""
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
    return out


def compare(out, ref, atol=0.002, rtol=0.02):
    out = np.asarray(out, np.float64)
    ref = np.asarray(ref, np.float64)
    err = np.abs(out - ref)
    lim = atol + rtol * np.abs(ref)
    bad = ~(err <= lim)
    scale = float(np.sqrt(np.mean(ref * ref))) or 1.0
    return dict(n=int(ref.size), fail=int(bad.sum()), nonfinite=int((~np.isfinite(out)).sum()),
                max_abs_err=float(np.nanmax(err)), max_ratio=float(np.nanmax(err / lim)),
                rms_rel=float(np.sqrt(np.nanmean(err * err)) / scale), ref_rms=scale,
                ref_max=float(np.max(np.abs(ref))))


def fail_map(out, ref, atol=0.002, rtol=0.02):
    """Per (head, token) count of failing elements -> compact location summary."""
    err = np.abs(np.asarray(out, np.float64) - ref)
    bad = ~(err <= atol + rtol * np.abs(ref))
    per_tok = bad.sum(axis=(0, 2))
    per_head = bad.sum(axis=(1, 2))
    toks = np.nonzero(per_tok)[0]
    return dict(tokens_with_fail=int(toks.size), first_tok=int(toks[0]) if toks.size else None,
                last_tok=int(toks[-1]) if toks.size else None, heads_with_fail=int(np.count_nonzero(per_head)),
                per_token_fail=per_tok.tolist())
