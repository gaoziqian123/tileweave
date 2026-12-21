"""Price of a variant: us = fixed + groups * (a + turns * b + single columns * c + short column * d + empty columns * e + not-full * f), fitted per variant on the FIT points only.
groups = groups of 64 rows of the busiest thread, columns = groups of 64 columns.  Non-negative least squares on relative errors."""
import json
import math
from pathlib import Path

import numpy as np

CORE, MATRIX, TICK, LIMIT = 2112000000, 1209600000, 19.2, 5e-4
cd = lambda a, b: -(-a // b)


def value(p):
    """(us per repetition, problems) of one line of cal_run; rules of criteria.json"""
    if p["rc"] or p["status"]:
        return None, [f"rc {p['rc']} status {p['status']}"]
    bad, c, r = [], p["clock"], np.array(p["runs"], float)
    if any(c[i] for i in (0, 2, 4, 6)) or [c[1], c[5]] != [CORE] * 2 or [c[3], c[7]] != [MATRIX] * 2:
        bad.append("clock")
    if p["cache_rc"]:
        bad.append("caches")
    if abs(np.median(r[:, 2] / r[:, 1]) / (CORE / 19.2e6) - 1) > .01:
        bad.append("cycles per tick")
    if not all(isinstance(x, float) and x <= LIMIT for x in p["nmse"]) or p["pad"] != 0 or p["hash"][:2] != p["hash"][2:]:
        bad.append("numbers")
    f, m, h = r[r[:, 0] == p["few"]], r[r[:, 0] == p["many"]], r[r[:, 0] == p["many"] / 2]
    n = min(len(f), len(m))
    us = float(np.median((m[:n, 1] - f[:n, 1]) / (p["many"] - p["few"]) / TICK)) if n >= 5 else 0
    if us <= 0:
        return None, bad + ["samples"]
    if len(h) and abs(np.median(h[:, 1]) / (np.median(f[:, 1]) + p["few"] * us * TICK) - 1) > .03:
        bad.append("not linear")
    return us, bad


def load(files):
    """{variant: {point: [us per valid measurement]}}, [problems]"""
    out, bad = {}, []
    for f in files:
        for l in Path(f).read_text().splitlines():
            p = json.loads(l)
            us, b = value(p)
            v, k = p["id"].split("@")
            if b:
                bad.append(dict(file=f"{Path(f).parts[-3]}/{Path(f).stem}", id=p["id"], problems=b, nmse=p.get("nmse"), us=us))
            else:
                out.setdefault(v, {}).setdefault(k, []).append((Path(f).parts[-3] + "/" + Path(f).stem, us))
    return out, bad


def work(U, rows, kv, BC):
    g, full, cols = cd(cd(rows, 64), 6), kv // 64, BC // 64
    return [1, g, g * (full // U), g * (full % U if U > 1 else 0), g * (kv % 64 > 0), g * (cols - cd(kv, 64)), g * (kv != BC)]


def nnls(A, y):
    """active set by enumeration is too much for 7 columns only if repeated often; plain Lawson-Hanson"""
    A, y = np.asarray(A, float), np.asarray(y, float)
    n, P, x = A.shape[1], np.zeros(A.shape[1], bool), np.zeros(A.shape[1])
    for _ in range(10 * n):
        w = A.T @ (y - A @ x)
        if P.all() or w[~P].max() < 1e-9:
            break
        P[np.argmax(np.where(P, -np.inf, w))] = True
        while True:
            s = np.zeros(n)
            s[P] = np.linalg.lstsq(A[:, P], y, rcond=None)[0]
            if s[P].min() > 0:
                x = s
                break
            q = P & (s <= 0)
            x = x + (x[q] / (x[q] - s[q])).min() * (s - x)
            P &= x > 1e-12
    return x


def fit(points, us, U):
    A, y = np.array([work(U, *p) for p in points], float), np.array(us)
    x = nnls(A / y[:, None], np.ones(len(y)))
    return x, float(np.abs(A @ x / y - 1).max())


predict = lambda x, U, p: float(np.dot(work(U, *p), x))
geo = lambda v: math.exp(sum(map(math.log, v)) / len(v))
