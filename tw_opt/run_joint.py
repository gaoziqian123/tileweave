"""Joint optimum, the block sizes in use, the rule default and the two-step choice, for every shape and several capacities.
usage: python -m tw_opt.run_joint OUT_DIR [t7]      (t7: with the T7 coefficients instead of the refitted ones)"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from tw_cost import pipeline as P
from . import joint as J, kernels as K

MIB = 1 << 20
TOL = 1e-3
SPACE = {}


def option(op, s, t, switches=()):
    return (K.fa_option if op == "fa" else K.gemm_option)(s, t, switches)


def load_bound(o):
    """Cheap bound: the whole work of the busiest engine."""
    eng = [0] * 3
    for c, d, q in o.phases:
        e = K.FA_ENGINE if len(d) == len(K.FA_ENGINE) else K.GEMM_ENGINE
        here = d >= 0
        for x in range(len(d)):
            eng[e[x]] += c * float(d[x][here[x]].sum())
            eng[0] += c * float((q[x] * here[x]).sum())
    return o.offset + max(eng)


def problem(op, s, t, o, capacity, smax, only=None):
    p = K.OPS[op]["problem"](s, [t], capacity, (), smax)[0] if (op, s.get("S"), K.cd(s["S"], t["BC"]) if op == "fa" else 0, smax) not in SPACE else None
    key = (op, s.get("S"), K.cd(s["S"], t["BC"]) if op == "fa" else 0, smax)
    if p is not None:
        J.schedules(p)
        SPACE[key] = p
    p = SPACE[key]
    p.options, p.capacity, p.only = [o], capacity, only
    return p


def best_schedule(op, s, cand, capacity, smax, start=np.inf, only=None):
    """Over all block sizes and schedules: (value, record, nothing is faster than, block sizes solved)."""
    val, rec, open_, n = start, None, np.inf, 0
    for lb, t, o in cand:
        if sum(o.slot_bytes) + o.fixed_bytes > capacity:
            continue
        if lb >= val * (1 - TOL):
            open_ = min(open_, lb)
            break
        r = J.solve(problem(op, s, t, o, capacity, smax, only), tol=TOL, start=val)
        n += 1
        open_ = min(open_, r.get("open", np.inf))
        if r["value"] < val:
            val, rec = r["value"], dict(r, tile=t)
    return val, rec, min(val, open_), n


def fixed_schedule(op, s, cand, capacity):
    """Two steps: the kernel's order and slots first, then the best block sizes for them."""
    now = K.OPS[op]["now"]
    val, tile = np.inf, None
    for lb, t, o in cand:
        if sum(a * b for a, b in zip(o.slot_bytes, now["slots"])) + o.fixed_bytes > capacity:
            continue
        if lb >= val:
            break
        p = problem(op, s, t, o, capacity, 3)
        v = o.offset + sum(c * J.simulate(p, d, q, now["seq"], now["lags"], now["slots"]) for c, d, q in o.phases)
        if v < val:
            val, tile = v, t
    return val, tile


def one(a):
    op, key, s, now, us, rule, caps = a
    t0 = time.time()
    cand = sorted(((load_bound(o), t, o) for t in K.legal_tiles(op, s, None) for o in [option(op, s, t)]
                   if sum(o.slot_bytes) + o.fixed_bytes <= max(caps)), key=lambda c: (c[0], tuple(c[1].values())))
    d, th = K.desc(op), K.vector(op)
    t7 = lambda t: float(P.predict_rows(d.rows(s, t), th))
    sched = K.OPS[op]["now"]["slots"]
    rows = []
    for cap in caps:
        fits = lambda t: t is not None and sum(x * y for x, y in zip(option(op, s, t).slot_bytes, sched)) + option(op, s, t).fixed_bytes <= cap
        r = dict(op=op, key=key, shape=s, capacity_mib=cap / MIB, measured_us=us, now=dict(tile=now, us=K.evaluate(op, s, now) if fits(now) else None, t7_us=t7(now)))
        if rule:
            r["rule"] = dict(tile=rule, us=K.evaluate(op, s, rule) if fits(rule) else None, t7_us=t7(rule))
        v, t = fixed_schedule(op, s, cand, cap)
        r["two_step"] = dict(tile=t, us=None if t is None else v, t7_us=t and t7(t))
        # slots first, as the criterion asks (2 for every buffer, which some order meets), then block sizes and order
        v2, rec2, _, _ = best_schedule(op, s, cand, cap, 3, only=[2] * len(sched))
        r["slots_first"] = None if rec2 is None else dict(tile=rec2["tile"], us=v2, order=rec2["order"], lag=rec2["lag"])
        v3, rec3, proven, n = best_schedule(op, s, cand, cap, 3)
        if rec3 is None:
            r["joint"] = None
        else:
            r["joint"] = dict(tile=rec3["tile"], us=v3, t7_us=t7(rec3["tile"]), order=rec3["order"], lag=rec3["lag"], seq=rec3["seq"],
                              lags=rec3["lags"], vector=rec3["vector"], nothing_faster_than=proven, open_gap=v3 / proven - 1, block_sizes_solved=n,
                              certificate="space exhausted" if v3 / proven - 1 < 1e-9 else "gap open (tolerance 0.1%)")
            o3 = next(o for _, t, o in cand if t == rec3["tile"])
            r["joint"]["slots"], size = J.fewest_slots(problem(op, s, rec3["tile"], o3, cap, 3), o3, rec3["seq"], rec3["lags"], list(rec3["needed_slots"].values()), v3)
            r["joint"]["onchip_bytes"] = size + o3.fixed_bytes
            r["joint"]["busiest_engine_us"] = load_bound(o3)
            # least value of the bound over all block sizes that fit with one slot each
            r["bound_us"] = min(o.offset + sum(c * J.phase_bounds(problem(op, s, t, o, cap, 3), dd, q)[0] for c, dd, q in o.phases)
                                for lb, t, o in cand if lb <= v3 and sum(o.slot_bytes) + o.fixed_bytes <= cap)
            if cap == max(caps):
                r["bound_for_tile_in_use_us"] = (lambda o: o.offset + sum(c * J.phase_bounds(problem(op, s, now, o, cap, 3), dd, q)[0] for c, dd, q in o.phases))(option(op, s, now))
        r["seconds"] = round(time.time() - t0, 1)
        rows.append(r)
    return rows


def use_refit(out):
    K.USE.update({op: {**K.t7_coefficients(op), **v["coefficients_us"]} for op, v in json.loads((out / "calibration.json").read_text()).items()})


def main():
    out, t7 = Path(sys.argv[1]), len(sys.argv) > 2
    if not t7:
        use_refit(out)
    caps = [x * MIB for x in (8, 7, 6, 5, 4, 3, 2, 1)]
    jobs = [(op, k, s, now, us, rule, caps) for op in ("fa", "gemm") for k, s, now, us, rule in K.shapes(op)]
    with Pool(21) as pool:
        rows = [r for rs in pool.imap(one, jobs, 1) for r in rs]
    (out / ("per-shape-t7.json" if t7 else "per-shape.json")).write_text(json.dumps(rows, indent=1, default=float) + "\n")
    f = lambda x: "-" if x is None else f"{x:.1f}"
    for r in rows:
        j, g = r["joint"], lambda k: r.get(k) and r[k]["us"]
        print(r["key"], r["capacity_mib"], "meas", r["measured_us"], "now", f(g("now")), "rule", f(g("rule")), "two-step", f(g("two_step")), list((r["two_step"]["tile"] or {}).values()),
              "slots-first", f(g("slots_first")), "| joint", j and (f(j["us"]), list(j["tile"].values()), list(j["slots"].values()), j["order"], list(j["lag"].values()), "open %.4f" % j["open_gap"], j["block_sizes_solved"]),
              "bound", f(r.get("bound_us")), r["seconds"])


if __name__ == "__main__":
    main()
