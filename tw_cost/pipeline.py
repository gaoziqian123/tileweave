"""Pipelined-loop cost features, schema tw-kernel-desc.v2 (superset of v1; features.py / analytic.py keep serving v1 files).

What v2 adds over v1 (nothing here names a kernel):
  * transfers are a timed resource: one iteration of a pipelined loop takes max(vector, matrix, transfer) + coordinator;
  * a loop may name a `pipeline_root`: per execution of that ancestor the loop runs as a software pipeline of c iterations,
    time = (c - 1) * max(vector, matrix, transfer) + (vector + matrix + transfer) [the lead-in / drain of one iteration];
  * blocks may carry `when` (a condition on the scope), so kernel variants and switches are explicit in one description;
  * `domains` (candidate values of every tunable) and `constraints` (kernel / compiler conditions) live in the description.

A feature document is reduced at once to coefficient vectors: rows (count, V, M, T, C), each a vector over the coefficient keys.
`relaxed=True` evaluates the same description with real division instead of ceilings and T/tile iterations instead of
full + tail classes; solver.py uses it as a lower bound.
"""
import json
from pathlib import Path
import numpy as np

KINDS = ("vector", "matrix", "transfer", "coordinator")

def _cd(a, b): return -(-int(a) // int(b))
EXACT = {"__builtins__": {}, "ceildiv": _cd, "align_up": lambda a, m: _cd(a, m) * m, "min": min, "max": max}
RELAX = {"__builtins__": {}, "ceildiv": lambda a, b: a / b, "align_up": lambda a, m: a, "min": min, "max": max}


class Desc:
    """A description with all expressions compiled once."""
    def __init__(self, path):
        d = json.loads(Path(path).read_text()); assert d["schema"] == "tw-kernel-desc.v2", path
        self.raw, self.name, self.path = d, d["name"], str(path)
        c = lambda e: compile(str(e), "<desc>", "eval")
        self.derived = [(k, c(e)) for k, e in d.get("derived", {}).items()]
        self.threads, self.tunables = d.get("threads", {}), d["tunables"]
        self.domains = {k: (v if isinstance(v, list) else {x: c(y) for x, y in v.items()}) for k, v in d["domains"].items()}
        self.constraints = [(c(x["expr"]), x["reason"]) for x in d.get("constraints", [])]
        self.loops = [dict(l, total=c(l["total"]), tile=c(l["tile"]), let=[(k, c(e)) for k, e in l.get("let", {}).items()]) for l in d["loops"]]
        self.blocks = {}
        for b in d["blocks"]:
            self.blocks.setdefault(b["loop"], []).append(dict(key=f'{b["kind"]}:{b["op"]}', kind=KINDS.index(b["kind"]), work=c(b["work"]), size=c(b.get("size", 1)),
                threads=c(b.get("threads", 1)), when=c(b.get("when", 1))))
        self.children = {}
        for l in self.loops: self.children.setdefault(l.get("parent"), []).append(l)
        self.buffers = [(b["name"], c(b["bytes"]), c(b.get("when", 1))) for b in d["buffers"]]
        self.limit, self.slack, self.pool = d["onchip_bytes_limit"], d["onchip_slack_per_buffer"], d["onchip_fixed_bytes"]
        self.keys = sorted({b["key"] for bs in self.blocks.values() for b in bs}); self.kidx = {k: i for i, k in enumerate(self.keys)}
        self.context = d.get("context", {})

    def scope(self, shape, tiles, relaxed=False, override=None):
        s = {**self.threads, **self.context, **shape, **tiles}; env = RELAX if relaxed else EXACT
        for k, e in self.derived:
            s[k] = override[k] if override and k in override else eval(e, env, s)
        return s

    def onchip(self, shape, tiles):
        """Byte count of the lower compiler: every allocation + its alignment slack, plus the fixed pool."""
        s = self.scope(shape, tiles); bs = [int(eval(b, EXACT, s)) for _, b, w in self.buffers if eval(w, EXACT, s)]
        return sum(bs) + self.slack * len(bs) + self.pool

    def legal(self, shape, tiles):
        s = self.scope(shape, tiles)
        for e, why in self.constraints:
            if not eval(e, EXACT, s): return False, why
        ob = self.onchip(shape, tiles)
        return (True, "") if ob <= self.limit else (False, f"on-chip {ob} > {self.limit}")

    def domain(self, shape):
        out = {}; s = {**self.threads, **self.context, **shape}
        for k, v in self.domains.items():
            out[k] = list(v) if isinstance(v, list) else list(range(eval(v["min"], EXACT, s), eval(v["max"], EXACT, s) + 1, eval(v["step"], EXACT, s)))
        return out

    def rows(self, shape, tiles, relaxed=False, override=None, parts=None, thread_ceil=True):
        """-> array (R, 2 + 4 * P): count, serial flag, then V, M, T, C coefficient vectors.  parts: None | 'steady' | 'lead'.
        thread_ceil=False (ablation): work / threads without rounding up."""
        env = RELAX if relaxed else EXACT; P = len(self.keys); out = []
        base = self.scope(shape, tiles, relaxed, override)
        def vecs(loop, sc):
            A = np.zeros((4, P))
            for b in self.blocks.get(loop["name"], []):
                if not eval(b["when"], env, sc): continue
                w = eval(b["work"], env, sc); n = eval(b["threads"], env, sc)
                A[b["kind"], self.kidx[b["key"]]] += (w / n if relaxed or n == 1 or not thread_ceil else _cd(w, n)) * eval(b["size"], env, sc)
            return A
        def emit(cnt, serial, A):
            if cnt and A.any(): out.append(np.concatenate([[cnt, serial], A.ravel()]))
        def walk(loop, sc0, cnt, pending):
            tile, total = eval(loop["tile"], env, sc0), eval(loop["total"], env, sc0)
            classes = [(total / tile, tile)] if relaxed else [(n, x) for n, x in ((total // tile, tile), (1 if total % tile else 0, total % tile)) if n]
            for n, ext in classes:
                sc = dict(sc0); sc[loop["name"]] = ext
                for k, e in loop["let"]: sc[k] = eval(e, env, sc)
                c = cnt * n
                for l in self.loops:
                    if l.get("pipeline_root") == loop["name"]: pending[l["name"]] = c
                A = vecs(loop, sc); lead = pending.pop(loop["name"], 0)
                if parts != "lead": emit(c if parts == "steady" else c - lead, 0, A)
                if lead and parts != "steady": emit(lead, 1, A)
                for ch in self.children.get(loop["name"], []): walk(ch, sc, c, pending)
        for l in self.children[None]: walk(l, base, 1, {})
        return np.array(out) if out else np.zeros((0, 2 + 4 * P))


def stack(rows_list, P):
    """Pad per-point rows to dense (N, R, ...) arrays."""
    R = max(len(r) for r in rows_list); N = len(rows_list); X = np.zeros((N, R, 2 + 4 * P))
    for i, r in enumerate(rows_list): X[i, :len(r)] = r
    return dict(cnt=X[..., 0], ser=X[..., 1], A=X[..., 2:].reshape(N, R, 4, P))

def times(T, th): return np.einsum("nrkp,p->nrk", T["A"], th)

def predict(T, th):
    t = times(T, th); s = t[..., :3].sum(-1); m = t[..., :3].max(-1)
    return (T["cnt"] * (np.where(T["ser"] > 0, s, m) + t[..., 3])).sum(1)

def predict_rows(rows, th):
    P = len(th); t = rows[:, 2:].reshape(-1, 4, P) @ th
    return float((rows[:, 0] * (np.where(rows[:, 1] > 0, t[:, :3].sum(1), t[:, :3].max(1)) + t[:, 3])).sum())

def design(T, th):
    """d prediction / d theta with the active branch of every max fixed at th."""
    t = times(T, th); act = t[..., :3].argmax(-1)
    G = np.take_along_axis(T["A"], act[..., None, None], 2)[:, :, 0]
    G = np.where(T["ser"][..., None] > 0, T["A"][:, :, :3].sum(2), G) + T["A"][:, :, 3]
    return (T["cnt"][..., None] * G).sum(1)

def nnls(A, b):
    """Lawson-Hanson active set."""
    n = A.shape[1]; x = np.zeros(n); P = np.zeros(n, bool); w = A.T @ (b - A @ x)
    for _ in range(10 * n):
        if P.all() or w[~P].max() <= 1e-10 * (np.abs(A.T @ b).max() + 1e-30): break
        P[np.where(~P, w, -np.inf).argmax()] = True
        while True:
            z = np.zeros(n); z[P] = np.linalg.lstsq(A[:, P], b, rcond=None)[0]
            if z[P].min(initial=1) > 0: break
            bad = P & (z <= 0); a = (x[bad] / (x[bad] - z[bad] + 1e-300)).min(); x = x + a * (z - x); P &= x > 1e-14 * (abs(x).max() + 1e-300)
            if not P.any(): break
        x = z; w = A.T @ (b - A @ x)
    return x

def fit(T, y, prior=None, weight=None, ridge=0.02, iters=40, restarts=16):
    """min over theta >= 0 of sum (pred/y - 1)^2 + ridge^2 * N * sum_k (theta_k/prior_k - 1)^2 (only keys with a prior).
    The max terms are handled by fixing the active branch, solving an NNLS, and repeating (damped); best iterate kept.
    prior : vector, nan = no prior (those keys only get a tiny pull to zero so that unused keys stay finite)."""
    y = np.asarray(y, float); N, P = len(y), T["A"].shape[-1]; w = np.ones(N) if weight is None else np.sqrt(weight)
    prior = np.full(P, np.nan) if prior is None else np.asarray(prior, float); has = np.isfinite(prior) & (prior > 0)
    S = (T["cnt"][..., None] * T["A"].sum(2)).sum(1)                       # everything serial: natural scale of each key
    sc = np.where(S.max(0) > 0, 1 / np.maximum((S / y[:, None]).max(0), 1e-300), 1.0)
    def solve(G):
        A = G / y[:, None] * w[:, None] * sc; b = w.copy(); reg = np.zeros((P, P)); rb = np.zeros(P)
        for k in range(P):
            if has[k]: reg[k, k] = ridge * np.sqrt(N) * sc[k] / prior[k]; rb[k] = ridge * np.sqrt(N)
            else: reg[k, k] = 1e-4
        return nnls(np.vstack([A, reg]), np.concatenate([b, rb])) * sc
    def loss(th):
        e = (predict(T, th) / y - 1) * w; r = ((th[has] / prior[has] - 1) ** 2).sum() * ridge ** 2 * N
        return float((e * e).sum() + r)
    best, bl = None, np.inf; s0 = solve(S); rng = np.random.default_rng(0)
    # the active-branch iteration is only locally convergent: deterministic multi-start around the all-serial solution
    floor = np.where(s0 > 0, s0, 0.1 * sc)
    starts = [s0, 2 * s0, np.where(has, np.nan_to_num(prior), s0)] + [floor * np.exp(rng.normal(0, 1.0, P)) for _ in range(restarts)]
    for init in starts:
        th = init
        for i in range(iters):
            l = loss(th)
            if l < bl: best, bl = th, l
            new = solve(design(T, th)); th = th + (new - th) * (1.0 if i < 3 else 0.5 if i < 15 else 0.2)
    return best
