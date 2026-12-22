"""mLSTM prefill (held-out operator): operator contract, input variants, FP64 oracle, FP16/FP32 chunk simulation.

Operator boundary (this experiment's choice, see README of the results directory):
  inputs   q, k   [T, H, DK]  float32 holding FP16-representable values
           v      [T, H, DV]  float32 holding FP16-representable values
           logf   [T, H]      float32, log of the forget gate (<= 0, e.g. logsigmoid of the pre-activation)
           logi   [T, H]      float32, log of the exponential input gate (= the input-gate pre-activation)
           C0     [H, DV, DK] float32, n0 [H, DK] float32, m0 [H] float32 (stabilised state at the start)
  outputs  h      [T, H, DV]  float32
           C1, n1, m1         stabilised state after the last token
  the 1/sqrt(DK) key scale is applied inside the operator (k' = k / sqrt(DK); DK = 256 -> 1/16, exact)

per token (per head), stabilised form of  C_t = f C + i v k'^T, n_t = f n + i k', h = C q / max(|n.q|, 1):
  m_t = max(logf_t + m_{t-1}, logi_t)
  C_t = exp(logf_t + m_{t-1} - m_t) C_{t-1} + exp(logi_t - m_t) v_t k'_t^T          (n_t likewise with k'_t)
  h_t = C_t q_t / max(|n_t . q_t|, exp(-m_t))
"""
import numpy as np

L = 64  # chunk length


def f16(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def softcap(x, cap=15.0):
    return cap * np.tanh(x / cap)


def logsigmoid(x):
    return -np.logaddexp(0.0, -x)


VARIANTS = {
    # name: (q/k/v std, i_pre mean, i_pre std, f_pre mean, f_pre std)
    "typical": (1.0, 0.0, 2.0, 3.0, 1.5),
    "i_large": (1.0, 6.0, 3.0, 3.0, 1.5),
    "i_init": (1.0, -10.0, 1.0, 4.5, 1.0),      # input-gate bias at its usual initialisation (-10), slow forgetting
    "f_fast": (1.0, 0.0, 2.0, 0.0, 2.0),
    "f_slow": (1.0, 0.0, 2.0, 6.0, 1.0),
    "qkv_x4": (4.0, 0.0, 2.0, 3.0, 1.5),
    "qkv_x0.25": (0.25, 0.0, 2.0, 3.0, 1.5),
}


def make_inputs(T, H, DK, DV, variant="typical", seed=1234, state="zero", prefix=256):
    """Synthetic inputs with the magnitudes of the variant; state='zero' or 'carried' (the state after `prefix`
    tokens of the same distribution, computed with the FP64 oracle)."""
    sd, im, isd, fm, fsd = VARIANTS[variant]
    rng = np.random.default_rng(seed)
    n = T + (prefix if state == "carried" else 0)
    q = f16(rng.standard_normal((n, H, DK)) * sd)
    k = f16(rng.standard_normal((n, H, DK)) * sd)
    v = f16(rng.standard_normal((n, H, DV)) * sd)
    ipre = softcap(rng.normal(im, isd, (n, H)) + rng.normal(0, 0.5, (1, H)))
    fpre = softcap(rng.normal(fm, fsd, (n, H)) + rng.normal(0, 0.5, (1, H)))
    logi = ipre.astype(np.float32)
    logf = logsigmoid(fpre).astype(np.float32)
    C0 = np.zeros((H, DV, DK), np.float32)
    n0 = np.zeros((H, DK), np.float32)
    m0 = np.zeros((H,), np.float32)
    if state == "carried":
        pre = dict(q=q[:prefix], k=k[:prefix], v=v[:prefix], logf=logf[:prefix], logi=logi[:prefix], C0=C0, n0=n0, m0=m0)
        _, C1, n1, m1 = oracle(pre)
        C0, n0, m0 = C1.astype(np.float32), n1.astype(np.float32), m1.astype(np.float32)
        q, k, v, logf, logi = q[prefix:], k[prefix:], v[prefix:], logf[prefix:], logi[prefix:]
    return dict(q=np.ascontiguousarray(q), k=np.ascontiguousarray(k), v=np.ascontiguousarray(v),
                logf=np.ascontiguousarray(logf), logi=np.ascontiguousarray(logi), C0=C0, n0=n0, m0=m0)


def oracle(inp):
    """FP64, token by token (the definition above)."""
    q, k, v = (inp[x].astype(np.float64) for x in ("q", "k", "v"))
    logf, logi = inp["logf"].astype(np.float64), inp["logi"].astype(np.float64)
    T, H, DK = q.shape
    k = k / np.sqrt(DK)
    C = inp["C0"].astype(np.float64).copy()
    n = inp["n0"].astype(np.float64).copy()
    m = inp["m0"].astype(np.float64).copy()
    h = np.zeros(v.shape, np.float64)
    for t in range(T):
        mn = np.maximum(logf[t] + m, logi[t])
        a = np.exp(logf[t] + m - mn)
        b = np.exp(logi[t] - mn)
        C = C * a[:, None, None] + b[:, None, None] * v[t][:, :, None] * k[t][:, None, :]
        n = n * a[:, None] + b[:, None] * k[t]
        m = mn
        num = np.einsum("hvk,hk->hv", C, q[t])
        den = np.maximum(np.abs(np.einsum("hk,hk->h", n, q[t])), np.exp(-m))
        h[t] = num / den[:, None]
    return h, C, n, m


def chunk_scalars(logf_c, logi_c, m_prev):
    """One chunk (rows = tokens of the chunk, columns = heads), float32, the kernel's order of operations.
    b = inclusive cumsum of logf; u = logi - b; mu_t = max(m_prev, prefix max u); returns u, mu, a_t, m_t."""
    b = np.zeros_like(logf_c)
    acc = logf_c[0].copy()
    b[0] = acc
    for t in range(1, logf_c.shape[0]):
        acc = (acc + logf_c[t]).astype(np.float32)
        b[t] = acc
    u = (logi_c - b).astype(np.float32)
    mu = np.zeros_like(u)
    run = m_prev.astype(np.float32)
    for t in range(u.shape[0]):
        run = np.maximum(run, u[t])
        mu[t] = run
    a = np.exp((m_prev - mu).astype(np.float32)).astype(np.float32)
    m = (b + mu).astype(np.float32)
    return u, mu, a, m


def chunk_sim(inp, hmx_f16=True, state_f16=True, s_f16=True, den_exact=False, num_exact=False, out_f16=True):
    """Chunkwise form with the kernel's precisions: FP16 HMX operands and outputs (FP32 accumulation inside a
    product), FP32 scalars, FP32 state; per lane = one 64-wide block of DV.  hmx_f16/state_f16=False give the
    same algorithm in FP32 (to separate algorithm from precision)."""
    r = f16 if hmx_f16 else (lambda x: np.asarray(x, np.float32))
    rs = f16 if state_f16 else (lambda x: np.asarray(x, np.float32))
    ro = r if out_f16 else (lambda x: np.asarray(x, np.float32))   # rounding of the yd / yo / dC products
    q, k, v = inp["q"], inp["k"], inp["v"]
    T, H, DK = q.shape
    DV = v.shape[2]
    scale = np.float32(1.0 / np.sqrt(DK))
    kq = (k * scale).astype(np.float32)
    Ct = np.ascontiguousarray(np.transpose(inp["C0"], (0, 2, 1))).astype(np.float32)  # [H, DK, DV]  (C^T)
    n = inp["n0"].astype(np.float32).copy()
    m = inp["m0"].astype(np.float32).copy()
    h = np.zeros((T, H, DV), np.float32)
    for c0 in range(0, T, L):
        valid = min(L, T - c0)
        # padded chunk: f = 1, i = 0 (logi = -1e4 flushes to 0), q = k = v = 0 -> state and m unchanged
        lf = np.zeros((L, H), np.float32); lf[:valid] = inp["logf"][c0:c0 + valid]
        li = np.full((L, H), -1e4, np.float32); li[:valid] = inp["logi"][c0:c0 + valid]
        qc = np.zeros((L, H, DK), np.float32); qc[:valid] = q[c0:c0 + valid]
        kc = np.zeros((L, H, DK), np.float32); kc[:valid] = kq[c0:c0 + valid]
        vc = np.zeros((L, H, DV), np.float32); vc[:valid] = v[c0:c0 + valid]
        u, mu, a, mt = chunk_scalars(lf, li, m)
        for g in range(H):
            q16, k16 = r(qc[:, g]), r(kc[:, g])
            S = r(q16 @ k16.T) if s_f16 else (q16 @ k16.T).astype(np.float32)   # HMX, fp16 out
            S32 = (qc[:, g] @ kc[:, g].T).astype(np.float32)        # diagnostic only (den_exact / num_exact)
            D = np.exp(np.minimum(u[None, :, g] - mu[:, None, g], 0.0)).astype(np.float32)
            D = np.tril(D)
            M32 = (S * D).astype(np.float32)
            M16 = r(M32) if not num_exact else (S32 * D).astype(np.float32)
            rowsum = M32.sum(axis=1, dtype=np.float32) if not den_exact else (S32 * D).sum(axis=1, dtype=np.float32)
            qn = (qc[:, g] @ n[g]).astype(np.float32)               # q . n_prev, fp32
            den = np.maximum(np.abs(a[:, g] * qn + rowsum), np.exp(-mt[:, g])).astype(np.float32)
            inv = (1.0 / den).astype(np.float32)
            w = np.exp(u[:, g] - mu[L - 1, g]).astype(np.float32)   # weights of the state update
            a_end = a[L - 1, g]
            Cs = rs(Ct[g])                                          # fp16 copy of the state (HMX operand)
            yd = ro(M16 @ r(vc[:, g]))
            yo = ro(q16 @ Cs)
            dC = ro(k16.T @ r(vc[:, g] * w[:, None]))
            y = ((yd + yo * a[:, g][:, None]) * inv[:, None]).astype(np.float32)
            h[c0:c0 + valid, g] = y[:valid]
            Ct[g] = (Ct[g] * a_end + dC).astype(np.float32)
            n[g] = (n[g] * a_end + (w[:, None] * kc[:, g]).sum(axis=0, dtype=np.float32)).astype(np.float32)
        m = mt[L - 1].astype(np.float32)
    return h, np.transpose(Ct, (0, 2, 1)).copy(), n, m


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
