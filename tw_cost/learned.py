"""Learned residual models on top of the analytic model.  Target r = log(measured / analytic).  Kernel-independent
features computed from the feature document + the analytic component times.  Only numpy (no sklearn on this host):
ridge regression (alpha picked by inner leave-one-shape-out) and a tiny gradient-boosted tree ensemble (depth 2)."""
import numpy as np
from . import analytic

FEATURE_NAMES = ["log_pred", "share_vec", "share_mat", "share_coord", "frac_vec_bound", "ceil_ratio", "log_iters",
                 "log_vec_work", "log_mat_work", "log_xfer_bytes", "onchip_frac", "mean_slots", "async_per_iter",
                 "overlap_pairs", "carried_deps", "log_async_total"]

def residual_features(feats_list, T, theta):
    v, m, c = analytic.predict_parts(T, theta); cnt = T["cnt"]
    pred = (cnt * (np.maximum(v, m) + c)).sum(1)
    tv, tm, tc = (cnt * v).sum(1), (cnt * m).sum(1), (cnt * c).sum(1); tot = tv + tm + tc + 1e-30
    rows = []
    for n, f in enumerate(feats_list):
        recs = f["records"]
        iters = sum(r["count"] for r in recs if any(b["kind"] in ("vector", "matrix") for b in r["blocks"]))
        vw = sum(r["count"] * b["work"] * b["size"] for r in recs for b in r["blocks"] if b["kind"] == "vector")
        vc = sum(r["count"] * b["ceil_work"] * b["size"] * b["threads"] for r in recs for b in r["blocks"] if b["kind"] == "vector")
        mw = sum(r["count"] * b["work"] for r in recs for b in r["blocks"] if b["kind"] == "matrix")
        xb = sum(r["count"] * b["bytes"] for r in recs for b in r["blocks"] if b["kind"] == "transfer")
        tb = sum(b["bytes"] * b["slots"] for b in f["buffers"] if b["onchip"]); tw = sum(b["bytes"] * b["slots"] * b["slots"] for b in f["buffers"] if b["onchip"])
        vb = float((cnt[n] * (v[n] >= m[n]) * (cnt[n] > 0)).sum() / max(cnt[n].sum(), 1))
        g = f["graph"]
        rows.append([np.log(pred[n]), tv[n] / tot[n], tm[n] / tot[n], tc[n] / tot[n], vb, vc / max(vw, 1), np.log(max(iters, 1)),
                     np.log1p(vw), np.log1p(mw), np.log1p(xb), f["onchip_total_bytes"] / 8388608.0, tw / max(tb, 1),
                     g["async_submits_per_iter"], g["overlap_pairs"], g["carried_deps"], np.log1p(g["async_submits_total"])])
    return np.array(rows), pred

class Ridge:
    def __init__(self, alpha=1.0): self.alpha = alpha
    def fit(self, X, r):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9; Z = (X - self.mu) / self.sd; self.b = r.mean()
        self.w = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(Z.shape[1]), Z.T @ (r - self.b)); return self
    def predict(self, X): return ((X - self.mu) / self.sd) @ self.w + self.b

def ridge_cv(X, r, groups, alphas=(0.1, 1, 3, 10, 30, 100, 300, 1000)):
    """pick alpha by inner leave-one-group-out (group = shape)."""
    best, be = alphas[-1], 1e30
    for a in alphas:
        errs = []
        for g in sorted(set(groups)):
            tr = np.array([x != g for x in groups]); te = ~tr
            if te.sum() == 0 or tr.sum() < 3: continue
            errs.append(np.mean((Ridge(a).fit(X[tr], r[tr]).predict(X[te]) - r[te]) ** 2))
        e = float(np.mean(errs)) if errs else 1e30
        if e < be: best, be = a, e
    return Ridge(best).fit(X, r), best

class Tree:
    def __init__(self, depth, min_leaf): self.depth, self.min_leaf = depth, min_leaf
    def fit(self, X, r, d=0):
        self.leaf = None
        if d >= self.depth or len(r) < 2 * self.min_leaf or np.ptp(r) == 0:
            self.leaf = float(r.mean()); return self
        best = (np.inf, None, None)
        for j in range(X.shape[1]):
            for t in np.unique(X[:, j])[:-1]:
                msk = X[:, j] <= t
                if msk.sum() < self.min_leaf or (~msk).sum() < self.min_leaf: continue
                s = ((r[msk] - r[msk].mean()) ** 2).sum() + ((r[~msk] - r[~msk].mean()) ** 2).sum()
                if s < best[0]: best = (s, j, (t + X[:, j][X[:, j] > t].min()) / 2)
        if best[1] is None: self.leaf = float(r.mean()); return self
        _, self.j, self.t = best; msk = X[:, self.j] <= self.t
        self.l = Tree(self.depth, self.min_leaf).fit(X[msk], r[msk], d + 1); self.r = Tree(self.depth, self.min_leaf).fit(X[~msk], r[~msk], d + 1)
        return self
    def predict(self, X):
        if self.leaf is not None: return np.full(len(X), self.leaf)
        out = np.empty(len(X)); m = X[:, self.j] <= self.t
        out[m] = self.l.predict(X[m]); out[~m] = self.r.predict(X[~m]); return out

class GBT:
    def __init__(self, n=40, lr=0.1, depth=2, min_leaf=4): self.n, self.lr, self.depth, self.min_leaf = n, lr, depth, min_leaf
    def fit(self, X, r):
        self.b = float(r.mean()); res = r - self.b; self.trees = []
        for _ in range(self.n):
            t = Tree(self.depth, self.min_leaf).fit(X, res); res = res - self.lr * t.predict(X); self.trees.append(t)
        return self
    def predict(self, X): return self.b + self.lr * sum(t.predict(X) for t in self.trees)
