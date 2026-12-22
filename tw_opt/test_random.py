"""joint.solve against full enumeration (brute.c, written separately) on random small problems.
usage: python -m tw_opt.test_random COUNT SEED OUT.json [PROCESSES]"""
import ctypes
import json
import math
import random
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from . import joint as J


def problem(seed):
    R = random.Random(seed)
    n = R.choice((2, 3, 3, 4, 4))
    E = R.choice((2, 3))
    engine = [R.randrange(E) for _ in range(n)]
    deps = [(a, b, 0, 0) for a in range(n) for b in range(a + 1, n) if R.random() < 0.5]
    back = R.random() < 0.45
    if back:
        for _ in range(R.randint(1, 2)):
            b = R.randrange(n)
            a = R.randrange(b, n)
            deps.append((a, b, R.randint(1, 2), 0))
    if R.random() < 0.15 and n > 2:
        a = R.randrange(n)
        deps.append((a, (a + 1) % n, 1, 1))
    bufs = []
    for w in range(n):
        readers = sorted({b for a, b, d, o in deps if a == w and d == 0 and not o})
        if readers and len(bufs) < 3 and R.random() < 0.85:
            bufs.append((f"b{w}", w, readers + [w], R.choice((2, 3))))
    W, T = R.choice((2, 3, 6)), R.randint(2, 18)
    grain = [(R.choice((0, 1, 2, 5, 9)), R.randint(0, 4)) for _ in range(n)]        # time per round of W, time per call
    late = [R.choice((0, 0, 1)) for _ in range(n)]                                    # main-thread time of a submit
    first = [R.random() < 0.12 for _ in range(n)]                                     # block only in the first iteration
    size = [R.randint(1, 5) for _ in bufs]
    options, outer = [], R.choice((1, 1, 2, 3))
    for b in sorted(R.sample(range(1, T + 1), min(T, R.randint(1, 3)))):
        parts = [b] * (T // b) + ([T % b] if T % b else [])
        if len(parts) > 8:
            continue
        dur = np.array([[-1.0 if first[x] and i else float(grain[x][0] * math.ceil(q / W) + grain[x][1]) for i, q in enumerate(parts)] for x in range(n)])
        sub = np.array([[float(late[x] if engine[x] else 0)] * len(parts) for x in range(n)])
        phases = [(outer, dur, sub)]
        if R.random() < 0.3:          # a last outer tile with other durations
            phases.append((1, np.where(dur >= 0, np.ceil(dur / 2), dur), sub))
        options.append(J.Option(b, phases, [b * s for s in size], R.randint(0, 3), float(R.randint(0, 4))))
    if not options:
        return None
    low = min(o.fixed_bytes + sum(o.slot_bytes) for o in options)
    high = max(o.fixed_bytes + sum(s * b[3] for s, b in zip(o.slot_bytes, bufs)) for o in options)
    tight = R.random()
    cap = low + (high - low) * (0 if tight < 0.2 else R.random() * 0.5 if tight < 0.7 else 1) - (1 if tight > 0.97 else 0)
    p = J.Problem([f"x{i}" for i in range(n)], engine, deps, bufs, options, cap, max_lag=2 if n < 4 else R.choice((1, 2)))
    p.stats = dict(back=back, tight=tight < 0.7)
    return p


LIB = None


def brute(p):
    I, D, ip, dp = J.I, J.D, J.ip, J.dp_
    o = p.options
    P, Ns = I([len(x.phases) for x in o]), I([d.shape[1] for x in o for _, d, _ in x.phases])
    cnt = D([c for x in o for c, *_ in x.phases])
    dur, sub = (D(np.concatenate([q[k].ravel() for x in o for q in x.phases])) for k in (1, 2))
    by, fx, of = D([b for x in o for b in x.slot_bytes] or [0]), D([x.fixed_bytes for x in o]), D([x.offset for x in o])
    top, at = I([b[3] for b in p.bufs]), ctypes.c_int(0)
    v = LIB.brute(len(p.names), p.max_lag, ip(p.eng), len(p.deps), *(ip(d) for d in p.dep), len(p.bufs), ip(p.bw), ip(p.bs), ip(p.bu), ip(top),
                  len(o), ip(P), ip(Ns), dp(cnt), dp(dur), dp(sub), dp(by), dp(fx), dp(of), ctypes.c_double(p.capacity), ctypes.byref(at))
    return v, at.value


def one(seed):
    p = problem(seed)
    if p is None:
        return None
    v, _ = brute(p)
    s = J.solve(p)
    same = (math.isinf(v) and math.isinf(s["value"])) or abs(v - s["value"]) <= 1e-6
    bound_ok = math.isinf(v) or s["bound"] <= v + 1e-6
    again = True
    if not math.isinf(s["value"]):
        o = next(x for x in p.options if x.label == s["option"])
        t = o.offset + sum(c * J.simulate(p, d, q, s["seq"], s["lags"], s["vector"]) for c, d, q in o.phases)
        mem = o.fixed_bytes + sum(a * b for a, b in zip(s["vector"], o.slot_bytes))
        again = abs(t - s["value"]) <= 1e-6 and mem <= p.capacity + 1e-9
    return dict(seed=seed, same=same, bound_ok=bound_ok, replay=again, infeasible=math.isinf(v), brute=v, solver=s["value"],
                cert=s.get("certificate"), **p.stats)


def init():
    global LIB
    LIB = ctypes.CDLL(str(Path(J.tempfile.gettempdir()) / f"tw_opt-{J.os.getuid()}" / "brute.so"))
    LIB.brute.restype = ctypes.c_double


def main():
    count, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    so = Path(J.tempfile.gettempdir()) / f"tw_opt-{J.os.getuid()}" / "brute.so"
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(so), str(Path(__file__).with_name("brute.c")), "-lm"], check=True)
    t = time.time()
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 12, init) as pool:
        rows = [r for r in pool.imap_unordered(one, range(seed, seed + count), 20) if r]
    rows.sort(key=lambda r: r["seed"])
    n = lambda f: sum(1 for r in rows if f(r))
    res = dict(instances=len(rows), value_mismatches=n(lambda r: not r["same"]), bound_above_optimum=n(lambda r: not r["bound_ok"]),
               replay_or_memory_errors=n(lambda r: not r["replay"]), infeasible=n(lambda r: r["infeasible"]),
               with_carried_dependences=n(lambda r: r["back"]), capacity_tight=n(lambda r: r["tight"]),
               certificate={c: n(lambda r: r["cert"] == c) for c in ("bound met", "space exhausted")}, seconds=round(time.time() - t, 1),
               first_failures=[r for r in rows if not (r["same"] and r["bound_ok"] and r["replay"])][:5])
    Path(out).write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
