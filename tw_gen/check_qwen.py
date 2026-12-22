"""Host check of the Qwen3.5-0.8B small-operator blocks of qwen35-ops-a (2026-12-22): qw_rms1024, qw_rms256, qw_gnorm128, qw_l2n128, qw_add1024, qw_swiglu,
qw_sgate, qw_beta64, qw_gdec64.  Registered into check_ops (CASES / PROGRAM / RUN / OPERATOR / LIMIT) by the import at the end of check_ops.py; same machinery
(HexTile -> C -> gcc, host/run.c: guards, races between workers, inputs unchanged) and the pass rule of the ggml tests (test-backend-ops NMSE; float32 inputs and
outputs: the default limit 1e-7 of test_case::max_nmse_err, used by RMS_NORM, RMS_NORM_MUL, ADD, MUL, SIGMOID, SILU, SOFTPLUS, SWIGLU; no NaN; Inf places equal).

Every reference is float64 NumPy written from the OPERATOR definition (llama.cpp qwen35.cpp / ggml CPU ops; not from the block's equations and not from the
generated code), on the float32 inputs the block receives:
  rms      y = x / sqrt(mean(x^2) + eps) * w                      gnorm  y = rms(x) * w * z / (1 + e^-z)          l2  y = x / sqrt(sum(x^2) + eps)
  add      y = a + b                                              swiglu y = g / (1 + e^-g) * u                   sgate y = x / (1 + e^-g)
  beta     y = 1 / (1 + e^-b)                                     gdec   g = (v > 20 ? v : log1p(e^v)) * an, v = a + dt   (ggml_compute_softplus_f32 rule)
Inputs: normal kinds (Gaussian activations at several scales, outlier channels, realistic weights) and stress kinds (zero rows, huge / tiny magnitudes, rows of
mixed magnitude, saturating sigmoid / softplus arguments, the softplus switch at 20, cancellation); rows 64, 37 and 1 (decode); workers 1 and 6; seed 20261222."""
import zlib

import numpy as np

import check_host as CH

f32, d64 = np.float32, np.float64
EPS = 1e-6
ROWS = (64, 37, 1)
NORMAL = ("n_unit", "n_resid", "n_small", "n_outlier")
STRESS = ("s_zero_rows", "s_huge", "s_tiny", "s_mixed_rows", "s_const", "s_sparse", "s_saturate", "s_switch", "s_cancel")
WIDTH = {"qw_rms1024": 1024, "qw_rms256": 256, "qw_gnorm128": 128, "qw_l2n128": 128, "qw_add1024": 1024, "qw_swiglu": 3584, "qw_sgate": 2048,
         "qw_beta64": 64, "qw_gdec64": 64, "qw_rms128": 128, "qw_swiglu128": 128}


def _prog(alloc, call):
    return "\n\n@H.prim_func\ndef program(d: H.Tensor, rows: int, width: int, workers=6):\n    H.annotate_layout({d: ROW})\n" + "".join(f"    {l}\n" for l in alloc) + f"    {call}\n"


def _al(spec):
    """allocations in the order of the buffers that run() fills (check_host.Run: buffer 0 is d, then the allocations in program order)"""
    a = [f'{n} = H.alloc_vtcm({shape}, "float32")' for n, shape in spec]
    return a + ["H.annotate_layout({" + ", ".join(f"{n}: ROW" for n, _ in spec) + "})"]


R = lambda w: f"(64, {w})"
PROG = {
    "qw_rms1024": _prog(_al([("x", R(1024)), ("w", "(1024,)"), ("y", R(1024))]), "H.work_run(qw_rms1024, workers, x, w, y, rows)"),
    "qw_rms256": _prog(_al([("x", R(256)), ("w", "(256,)"), ("y", R(256))]), "H.work_run(qw_rms256, workers, x, w, y, rows)"),
    "qw_gnorm128": _prog(_al([("x", R(128)), ("z", R(128)), ("w", "(128,)"), ("y", R(128))]), "H.work_run(qw_gnorm128, workers, x, z, w, y, rows)"),
    "qw_l2n128": _prog(_al([("x", R(128)), ("y", R(128))]), "H.work_run(qw_l2n128, workers, x, y, rows)"),
    "qw_add1024": _prog(_al([("a", R(1024)), ("b", R(1024)), ("y", R(1024))]), "H.work_run(qw_add1024, workers, a, b, y, rows)"),
    "qw_swiglu": _prog(_al([("gate", R(3584)), ("up", R(3584)), ("y", R(3584))]), "H.work_run(qw_swiglu, workers, gate, up, y, rows)"),
    "qw_sgate": _prog(_al([("x", R(2048)), ("g", R(2048)), ("y", R(2048))]), "H.work_run(qw_sgate, workers, x, g, y, rows)"),
    "qw_rms128": _prog(_al([("x", R(128)), ("w", "(128,)"), ("y", R(128))]), "H.work_run(qw_rms128, workers, x, w, y, rows)"),
    "qw_swiglu128": _prog(_al([("gate", R(128)), ("up", R(128)), ("y", R(128))]), "H.work_run(qw_swiglu128, workers, gate, up, y, rows)"),
    "qw_beta64": _prog(_al([("b", R(64)), ("y", R(64))]), "H.work_run(qw_beta64, workers, b, y, rows)"),
    "qw_gdec64": _prog(_al([("a", R(64)), ("hw", "(2, 64)"), ("g", R(64))]), "H.work_run(qw_gdec64, workers, a, hw, g, rows)"),
}
# buffer order of the program = alloc order (check_host.Run: buffer 0 is d)
TYPES = {k: [f32] * n for k, n in (("qw_rms1024", 3), ("qw_rms256", 3), ("qw_gnorm128", 4), ("qw_l2n128", 2), ("qw_add1024", 3), ("qw_swiglu", 3),
                                    ("qw_sgate", 3), ("qw_beta64", 2), ("qw_gdec64", 3), ("qw_rms128", 3), ("qw_swiglu128", 3))}


def act(g, kind, shape, role="x"):
    """an activation tensor of the kind (float32)"""
    R, C = shape
    n = g.standard_normal(shape)
    if kind == "n_unit":
        x = n
    elif kind == "n_resid":
        x = n * 30.0
    elif kind == "n_small":
        x = n * 1e-3
    elif kind == "n_outlier":
        x = n.copy()
        x[:, g.choice(C, min(4, C), replace=False)] *= 200.0
    elif kind == "s_zero_rows":
        x = n.copy()
        x[::3] = 0.0
    elif kind == "s_huge":
        x = n * 1e4
    elif kind == "s_tiny":
        x = n * 1e-18
    elif kind == "s_mixed_rows":
        x = n * 10.0 ** g.uniform(-6, 4, (R, 1))
    elif kind == "s_const":
        x = np.full(shape, 3.25) * np.where(np.arange(R)[:, None] % 2, -1.0, 1.0)
    elif kind == "s_sparse":
        x = np.zeros(shape)
        x[np.arange(R), g.integers(0, C, R)] = g.choice([-1.0, 1.0], R) * 10.0 ** g.uniform(-3, 4, R)
    elif kind == "s_saturate":                                       # sigmoid / silu arguments far into both tails, and the clamp bound of the block
        x = g.choice([-1e4, -500.0, -100.0, -88.0, -80.0, -30.0, -5.0, 0.0, 5.0, 30.0, 80.0, 100.0, 1e4], shape) * (1 + 0.01 * n)
    elif kind == "s_switch":                                         # softplus switch at 20 (ggml rule) and its neighbourhood
        x = 20.0 + g.choice([-0.5, -1e-3, 0.0, 1e-3, 0.5], shape) + 0.0 * n
    elif kind == "s_cancel":                                         # a + b with b ~ -a (role b) / ordinary values
        x = n * 100.0
    else:
        raise KeyError(kind)
    return np.asarray(x, d64).astype(f32)


def weight(g, kind, C):
    w = 1.0 + 0.1 * g.standard_normal(C)                             # 1 + w_hf, pre-added (ggml convert)
    if kind in ("n_outlier", "s_mixed_rows"):
        w[g.choice(C, min(3, C), replace=False)] = [0.0, 25.0, -4.0][:min(3, C)]
    return w.astype(f32)


def sig(t):
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-t))


def rms(x, eps=EPS):
    return x / np.sqrt((x * x).mean(1, keepdims=True) + eps)


def run(problem, so, c, judge, limit):
    worst, bad, calls = {}, [], 0
    r = CH.Run(so, CH.al(64, f32), TYPES[problem])
    b, W = r.b, WIDTH[problem]
    seed = 20261222
    for kind in NORMAL + STRESS:
        g = np.random.default_rng([seed, zlib.crc32(problem.encode()), (NORMAL + STRESS).index(kind)])        # deterministic across processes
        for rows in ROWS:
            tag = f"{kind} rows {rows}"
            x = act(g, kind, (64, W))
            X = x.astype(d64)[:rows]
            if problem in ("qw_rms1024", "qw_rms256", "qw_rms128"):
                w = weight(g, kind, W)
                b[1][:], b[2][:], b[3][:] = x.reshape(-1), w, np.nan
                r.call(rows, 0, bad, tag, (1, 2))
                judge(worst, bad, tag, "y", b[3].reshape(64, W)[:rows], rms(X) * w.astype(d64), limit)
            elif problem == "qw_gnorm128":
                w = weight(g, kind, W)
                z = act(g, "s_saturate" if kind in ("s_saturate", "s_huge") else "n_unit", (64, W)) * f32(2.0 if kind.startswith("n") else 1.0)
                b[1][:], b[2][:], b[3][:], b[4][:] = x.reshape(-1), z.reshape(-1), w, np.nan
                r.call(rows, 0, bad, tag, (1, 2, 3))
                Z = z.astype(d64)[:rows]
                judge(worst, bad, tag, "y", b[4].reshape(64, W)[:rows], rms(X) * w.astype(d64) * (Z * sig(Z)), limit)
            elif problem == "qw_l2n128":
                b[1][:], b[2][:] = x.reshape(-1), np.nan
                r.call(rows, 0, bad, tag, (1,))
                judge(worst, bad, tag, "y", b[2].reshape(64, W)[:rows], X / np.sqrt((X * X).sum(1, keepdims=True) + EPS), limit)
            elif problem == "qw_add1024":
                y = (-x + act(g, "n_unit", (64, W)) * f32(1e-3)).astype(f32) if kind == "s_cancel" else act(g, kind, (64, W))
                b[1][:], b[2][:], b[3][:] = x.reshape(-1), y.reshape(-1), np.nan
                r.call(rows, 0, bad, tag, (1, 2))
                judge(worst, bad, tag, "y", b[3].reshape(64, W)[:rows], X + y.astype(d64)[:rows], limit)
            elif problem in ("qw_swiglu", "qw_sgate", "qw_swiglu128"):
                t = act(g, kind, (64, W)) * f32(3.0 if kind.startswith("n_") and kind != "n_small" else 1.0)     # gate argument
                o = act(g, "n_resid" if kind == "s_huge" else "n_unit", (64, W))                                   # the other operand
                b[1][:], b[2][:], b[3][:] = (t if problem != "qw_sgate" else o).reshape(-1), (o if problem != "qw_sgate" else t).reshape(-1), np.nan
                r.call(rows, 0, bad, tag, (1, 2))
                T, O = t.astype(d64)[:rows], o.astype(d64)[:rows]
                judge(worst, bad, tag, "y", b[3].reshape(64, W)[:rows], T * sig(T) * O if problem != "qw_sgate" else O * sig(T), limit)
            elif problem == "qw_beta64":
                t = x * f32(3.0 if kind in ("n_unit",) else 1.0)
                b[1][:], b[2][:] = t.reshape(-1), np.nan
                r.call(rows, 0, bad, tag, (1,))
                judge(worst, bad, tag, "y", b[2].reshape(64, W)[:rows], sig(t.astype(d64)[:rows]), limit)
            else:                                                    # qw_gdec64: a, hw (row 0 = ssm_a, row 1 = dt_bias; all 64 columns judged), g
                A_log = np.log(g.uniform(1.0, 16.0, W))                                     # Qwen3.5 init A ~ U(1, 16)
                an = (-np.exp(A_log)).astype(f32)
                dt = g.standard_normal(W).astype(f32)
                a = x if kind in ("s_switch", "s_saturate", "s_huge", "s_tiny", "s_mixed_rows") else (x * f32(2.0) if kind.startswith("n") else x)
                b[1][:], b[2][:], b[3][:] = a.reshape(-1), np.stack([an, dt]).reshape(-1), np.nan
                r.call(rows, 0, bad, tag, (1, 2))
                v = a.astype(d64)[:rows] + dt.astype(d64)[None]
                with np.errstate(over="ignore"):
                    sp = np.where(v > 20, v, np.log1p(np.exp(np.minimum(v, 700.0))))
                judge(worst, bad, tag, "g", b[3].reshape(64, W)[:rows], sp * an.astype(d64)[None], limit)
            calls += 1
    return worst, bad, calls


def register(CASES, PROGRAM, RUN, OPERATOR, LIMIT, judge):
    LIMIT["qwen"] = 1e-7                                             # ggml test-backend-ops test_case::max_nmse_err (float32)
    for k in PROG:
        CASES[k] = [dict(params=dict(workers=w)) for w in (1, 6)]
        PROGRAM[k] = (lambda k: lambda problem, text: text + PROG[k])(k)
        RUN[k] = (lambda k: lambda so, c: run(k, so, c, judge, LIMIT["qwen"]))(k)
        OPERATOR[k] = "qwen"
