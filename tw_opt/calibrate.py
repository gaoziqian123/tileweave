"""Coefficients of the event-level models, refitted on the same measured points as dev-t7-cost-solver (no new measurement).

The T7 coefficients were fitted with max(vector, matrix, transfer) + coordination; used in a model that also simulates waiting
they count some time twice.  Here the simulated time is fitted: it is piecewise linear in the coefficients, so each step takes
its gradient at the current point and solves a non-negative least-squares problem on relative errors, damped.
Coefficients the data cannot separate (matrix, transfer) get the same weak prior as in T7.
usage: python -m tw_opt.calibrate OUT.json"""
import json
import sys
import numpy as np
from tw_cost import pipeline as P
from . import joint as J, kernels as K

PRIOR = ("matrix:hmx_tile", "matrix:hmx_out", "transfer:dma_kib")


def points(op):
    inv = json.loads((K.T7 / "data-inventory.json").read_text())["fa_prefill" if op == "fa" else "gemm_prefill_packed"]["rows"]
    return [r for r in inv if r["use"] == "fit" and (op == "gemm" or r["ctx"].get("order") == 2)]


def used(op):
    if op == "gemm":
        return K.desc("gemm").keys
    return ["coordinator:call", "coordinator:cold_call", "coordinator:dispatch_stream", "coordinator:inverse_row", "matrix:hmx_out", "matrix:hmx_tile",
            "transfer:dma_kib", "vector:prepare_k_col", "vector:prepare_k_tile", "vector:prepare_q", "vector:prepare_q_pair", "vector:prepare_v",
            "vector:softmax_quad", "vector:softmax_row", "vector:softmax_tv", "vector:softmax_v4", "vector:store_ddr", "vector:store_vtcm"]


def model(op, r, keys, th, waits=True):
    K.USE[op] = {**K.t7_coefficients(op), **dict(zip(keys, th))}
    if not waits:
        K.USE[op]["transfer:dma_kib"] = 0.0
    if op == "fa":
        K.VERSION[0] = r["ctx"]["ver"]
    v = K.evaluate(op, r["shape"], r["tiles"])
    if op == "fa" and r["ctx"]["cold"]:
        v += K.USE[op]["coordinator:cold_call"]
    K.VERSION[0] = 5
    K.USE.pop(op)
    return v


def gradient(op, r, keys, th, scale, waits):
    """Forward difference with a small step: the simulated time is piecewise linear and homogeneous of degree one."""
    base = model(op, r, keys, th, waits)
    g = np.zeros(len(keys))
    for k in range(len(keys)):
        h = 1e-5 * scale[k]
        t = th.copy()
        t[k] += h
        g[k] = (model(op, r, keys, t, waits) - base) / h
    return base, g


def fit(op, rows, keys, waits=True, ridge=0.02, iters=14):
    y = np.array([r["us"] for r in rows])
    t7 = np.array([K.t7_coefficients(op)[k] for k in keys])
    has = np.array([k in PRIOR for k in keys])
    scale = np.where(t7 > 0, t7, 0.01)
    th, best, low = t7.copy(), None, np.inf
    for i in range(iters):
        rs = [gradient(op, r, keys, th, scale, waits) for r in rows]
        p, G = np.array([a for a, _ in rs]), np.array([b for _, b in rs])
        loss = float(((p / y - 1) ** 2).sum() + (((th / scale - 1) * ridge)[has] ** 2).sum() * len(y))
        if loss < low:
            best, low = th.copy(), loss
        A = G * scale / y[:, None]
        reg = np.diag(np.where(has, ridge * np.sqrt(len(y)), 1e-4))
        z = P.nnls(np.vstack([A, reg]), np.concatenate([np.ones(len(y)), np.where(has, ridge * np.sqrt(len(y)), 0)])) * scale
        th = th + (z - th) * (1.0 if i < 2 else 0.5 if i < 9 else 0.25)
    return best


def errors(op, rows, keys, th, waits=True):
    return np.array([model(op, r, keys, th, waits) / r["us"] - 1 for r in rows])


def main(out):
    res = {}
    for op in ("fa", "gemm"):
        rows, keys = points(op), list(used(op))
        th = fit(op, rows, keys)
        e = errors(op, rows, keys, th)
        cur = [i for i, r in enumerate(rows) if any(r["shape"] == s and r["tiles"] == t and (op == "gemm" or r["ctx"]["ver"] == 5) for _, s, t, _, _ in K.shapes(op))]
        held = np.zeros(len(rows))
        for key in sorted({r["key"] for r in rows}):
            m = [r["key"] != key for r in rows]
            t = fit(op, [r for r, q in zip(rows, m) if q], keys)
            for i, r in enumerate(rows):
                if not m[i]:
                    held[i] = model(op, r, keys, t) / r["us"] - 1
        f = lambda x: dict(mean=round(float(np.abs(x).mean()), 4), max=round(float(np.abs(x).max()), 4))
        d, t7 = K.desc(op), K.vector(op)
        q = np.array([P.predict_rows(d.rows(r["shape"], {**r["tiles"], **r["ctx"]}), t7) / r["us"] - 1 for r in rows])
        res[op] = dict(points=len(rows), coefficients_us=dict(zip(keys, map(float, th))), t7_coefficients_us={k: K.t7_coefficients(op)[k] for k in keys},
                       abs_error_fit=f(e), abs_error_left_out_shape=f(held), abs_error_points_in_use=f(e[cur]) if cur else None,
                       event_model_with_t7_coefficients=f(errors(op, rows, keys, np.array([K.t7_coefficients(op)[k] for k in keys]))),
                       t7_model_same_points=f(q))
        free = fit(op, rows, keys, waits=False)
        res[op]["transfers_take_no_time"] = f(errors(op, rows, keys, free, waits=False))
        print(op, json.dumps({k: v for k, v in res[op].items() if "coeff" not in k or k.startswith("event")}))
        for k in keys:
            print("   %-30s %.5f  (T7 %.5f)" % (k, res[op]["coefficients_us"][k], K.t7_coefficients(op)[k]))
    open(out, "w").write(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
