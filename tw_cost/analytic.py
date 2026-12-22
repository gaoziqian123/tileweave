"""Analytic cost model over the kernel-independent features.

Per loop-body execution (one record):
    t = max( sum_vector t_b , sum_matrix t_b ) + sum_coordinator t_b
    t_vector      = c[vector:op]      * ceil(work / threads) * size      (ceil term can be switched off: ablation)
    t_matrix      = c[matrix:op]      * work
    t_coordinator = c[coordinator:op] * work
    transfer blocks are asynchronous and not timed (their bytes are only learned-model features)
total = sum_records count * t.   Coefficients hang on (kind, op) keys, never on a kernel name.
Fit: relative-error least squares, non-negative coefficients (projected Adam from a non-negative additive init).
"""
import numpy as np

TIMED = ("vector", "matrix", "coordinator")

def coef_keys(feats_list):
    keys = set()
    for f in feats_list:
        for r in f["records"]:
            for b in r["blocks"]:
                if b["kind"] in TIMED: keys.add(f'{b["kind"]}:{b["op"]}')
    return sorted(keys)

def build(feats_list, keys, ceil=True):
    """Dense tensors: Av, Am, Ac of shape (N, R, P), counts (N, R)."""
    P = len(keys); idx = {k: i for i, k in enumerate(keys)}
    R = max(len(f["records"]) for f in feats_list)
    N = len(feats_list)
    Av, Am, Ac = (np.zeros((N, R, P)) for _ in range(3)); cnt = np.zeros((N, R))
    for n, f in enumerate(feats_list):
        for i, r in enumerate(f["records"]):
            cnt[n, i] = r["count"]
            for b in r["blocks"]:
                if b["kind"] not in TIMED: continue
                j = idx[f'{b["kind"]}:{b["op"]}']
                if b["kind"] == "vector":
                    w = b["ceil_work"] if ceil else b["work"] / b["threads"]
                    Av[n, i, j] += w * b["size"]
                elif b["kind"] == "matrix": Am[n, i, j] += b["work"]
                else: Ac[n, i, j] += b["work"]
    return dict(Av=Av, Am=Am, Ac=Ac, cnt=cnt, keys=keys)

def predict_parts(T, theta):
    v = T["Av"] @ theta; m = T["Am"] @ theta; c = T["Ac"] @ theta
    return v, m, c

def predict(T, theta):
    v, m, c = predict_parts(T, theta)
    return (T["cnt"] * (np.maximum(v, m) + c)).sum(1)

def _nnls(A, y, it=3000):
    x = np.maximum(np.linalg.lstsq(A, y, rcond=None)[0], 0); L = np.linalg.norm(A, 2) ** 2 + 1e-30
    for _ in range(it): x = np.maximum(x - A.T @ (A @ x - y) / L, 0)
    return x

def fit(T, y, steps=6000, lr=0.02, seed=0):
    """min_theta>=0 mean((pred/y - 1)^2)."""
    P = len(T["keys"]); y = np.asarray(y, float)
    # additive init (sum instead of max), relative weights
    Aadd = ((T["cnt"][:, :, None] * (T["Av"] + T["Am"] + T["Ac"])).sum(1)) / y[:, None]
    sc = Aadd.max(0); sc[sc == 0] = 1.0
    th0 = _nnls(Aadd / sc, np.ones(len(y))) / sc          # ~ coefficients if everything were serial
    scale = np.where(th0 > 0, th0, 1.0 / sc)              # per-parameter natural scale
    best, bl = None, 1e30
    rng = np.random.default_rng(seed)
    for restart in range(4):
        z = (th0 * (0.5 if restart else 1.0) * (1 + (0.3 * rng.standard_normal(P) if restart else 0))) / scale
        z = np.maximum(z, 0); mom = np.zeros(P); vel = np.zeros(P)
        for t in range(1, steps + 1):
            th = z * scale
            v, m, c = predict_parts(T, th)
            use_v = (v >= m)[:, :, None]
            G = T["cnt"][:, :, None] * (np.where(use_v, T["Av"], T["Am"]) + T["Ac"])        # d pred / d theta
            pred = (T["cnt"] * (np.maximum(v, m) + c)).sum(1)
            e = pred / y - 1
            g = (2 * e[:, None] / y[:, None] * G.sum(1)).mean(0) * scale
            mom = 0.9 * mom + 0.1 * g; vel = 0.999 * vel + 0.001 * g * g
            step = lr * (mom / (1 - 0.9 ** t)) / (np.sqrt(vel / (1 - 0.999 ** t)) + 1e-12)
            z = np.maximum(z - step * (0.1 if t > steps // 2 else 1.0), 0)
        th = z * scale; l = float(np.mean((predict(T, th) / y - 1) ** 2))
        if l < bl: best, bl = th, l
    return best
