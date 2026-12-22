"""Where the model says time can be saved, per shape: engine shares, small order changes, what-if changes of the coordination, and
block sizes the existing kernels accept.  usage: python -m tw_opt.candidates OUT_DIR"""
import json
import sys
from pathlib import Path
import numpy as np
from tw_cost import pipeline as P
from . import joint as J, kernels as K, run_joint as R

MIB8 = 8 << 20
FA_FETCH_FIRST = K.fa_order("VPKSXFO", [2, 3, 1, 1, 2, 0, 3], [2] * 6)     # next K/V fetch queued before the finished head's store
GEMM_FETCH_FIRST = dict(K.GEMM_NOW, seq=[2, 0, 1, 3, 4], lags=[0, 2, 2, 3, 3])     # first two weight fetches queued before the activation is packed
SWITCH = dict(inverse_on_workers="build the normalisation diagonal in a vector dispatch (64-row groups over 6 threads) instead of on the main thread",
              merge_v_x="V layout and softmax of one unit in one dispatch", no_coordination="all coordination free (upper limit only)")


def parts(op, s, t, order=None, switches=()):
    """Main-thread time by purpose, engine loads, and waiting = model time - main-thread work."""
    o = K.OPS[op]["problem"](s, [t], MIB8, switches)[0].options[0]
    z = K.OPS[op]["problem"](s, [t], MIB8, tuple(switches) + ("no_coordination",))[0].options[0]
    name = dict(fa={"Kq": "Q layout", "K": "K layout", "V": "V layout", "X": "softmax", "O": "store"}, gemm={"A": "pack activation", "O": "store"})[op]
    items, eng = K.OPS[op]["items"], (K.FA_ENGINE if op == "fa" else K.GEMM_ENGINE)
    total, r = K.evaluate(op, s, t, order, switches), {}
    work = lambda o_, x, k=1: sum(c * float(np.where(ph[0][x] >= 0, ph[k - 1][x], 0).sum()) for c, *ph in o_.phases)
    for x, i in enumerate(items):
        if not eng[x]:
            r[name[i]] = work(z, x)
    vec = sum(r.values())
    main = o.offset + sum(c * J.main_work(K.OPS[op]["problem"](s, [t], MIB8, switches)[0], d, q) for c, d, q in o.phases)
    r["coordination"] = main - vec
    r["waiting"] = total - main
    load = dict(vector=vec, matrix=sum(work(o, x) for x in range(len(items)) if eng[x] == 1), transfer=sum(work(o, x) for x in range(len(items)) if eng[x] == 2),
                coordination=main - vec)
    return total, r, load


def main():
    out = Path(sys.argv[1])
    old = json.loads((K.T7 / "candidates.json").read_text())
    inv = json.loads((K.T7 / "data-inventory.json").read_text())
    per = {f: {(r["op"], r["key"]): r for r in json.loads((out / f).read_text()) if r["capacity_mib"] == 8} for f in ("per-shape.json", "per-shape-t7.json")}
    rows, shares, orders = [], [], []
    for op in ("fa", "gemm"):
        long = "fa_prefill" if op == "fa" else "gemm_prefill_packed"
        d, th = K.desc(op), K.vector(op)
        first = FA_FETCH_FIRST if op == "fa" else GEMM_FETCH_FIRST
        for key, s, now, us, rule in K.shapes(op):
            rec = dict(op=long, key=key, shape=s, measured_us=us, tile_in_use=now)
            sh, od = dict(rec), dict(rec)
            for tag in ("refit", "t7"):
                K.USE.clear()
                if tag == "refit":
                    R.use_refit(out)
                total, p, load = parts(op, s, now)
                low = {k: v for k, v in load.items() if k != "coordination"}
                o = K.OPS[op]["problem"](s, [now], MIB8)[0]
                sh[tag] = dict(model_us=total, engine_us=load, share_of_model_time={k: v / total for k, v in load.items()}, waiting_us=p["waiting"],
                               bound_us=o.options[0].offset + sum(c * J.phase_bounds(o, a, b)[0] for c, a, b in o.options[0].phases),
                               bound_if_coordination_overlaps_us=max(low.values()), speedup_limit_if_coordination_overlaps=total / max(low.values()))
                e = dict(kernel_order=total, fetch_first=K.evaluate(op, s, now, first))
                q = J.solve(R.problem(op, s, now, R.option(op, s, now), MIB8, 3), tol=1e-3)
                e["best_order_and_slots_same_tile"] = q["value"]
                for w in SWITCH:
                    if op == "fa" or w == "no_coordination":
                        e[w] = K.evaluate(op, s, now, None, (w,))
                od[tag] = dict(us=e, speedup={k: total / v for k, v in e.items() if k != "kernel_order"}, order=q["order"], lag=q["lag"])
            shares.append(sh)
            orders.append(od)
            # block sizes the kernel takes as they are
            K.USE.clear()
            R.use_refit(out)
            tiles = [t for t in K.legal_tiles(op, s, None) if d.legal(s, t)[0]]
            sched = K.OPS[op]["now"]["slots"]
            ev, t7 = {}, {}
            for t in tiles:
                k = tuple(t.values())
                t7[k] = float(P.predict_rows(d.rows(s, t), th))
                lb = R.load_bound(R.option(op, s, t))
                ev[k] = K.evaluate(op, s, t) if lb < 1.02 * K.evaluate(op, s, now) else np.inf
            here = tuple(now.values())
            pick = sorted(ev, key=lambda k: (round(ev[k], 6), k))[:2] + sorted(t7, key=lambda k: (round(t7[k], 6), k))[:1]
            mean = sorted((k for k in ev if np.isfinite(ev[k])), key=lambda k: ev[k] / ev[here] + t7[k] / t7[here])[:1]
            measured = {tuple(r["tiles"][n] for n in now) for r in inv[long]["rows"] if r["key"] == key and r["use"] != "v1 kernel (other activation / store code)"
                        and (op == "gemm" or (r["ctx"].get("ver") == 5))}
            base, pb, _ = parts(op, s, now)
            for k in dict.fromkeys(pick + mean):
                if k == here:
                    continue
                t = dict(zip(now, k))
                total, p, _ = parts(op, s, t)
                diff = {x: pb[x] - p[x] for x in p}
                top = max(diff, key=diff.get)
                prev = [c["id"] for c in old if c["op"] == long and c["key"] == key and tuple(c["tile"]) == k]
                rows.append(dict(rec, tile=t, predicted_us=total, predicted_speedup=base / total, t7_formula_us=t7[k], t7_formula_speedup=t7[here] / t7[k],
                                 both_models=min(base / total, t7[here] / t7[k]),
                                 measured_now_over_predicted=us / total, mainly_from=top, saved_us_by_part={x: round(v, 1) for x, v in diff.items()},
                                 in_t7_package=prev, already_measured=k in measured, tie_note=sum(abs(ev[x] - ev[k]) < 1e-6 * ev[k] for x in ev) - 1))
    K.USE.clear()
    rows.sort(key=lambda r: -r["both_models"])
    for n, r in enumerate(rows):
        low = min(r["both_models"], r["measured_now_over_predicted"])
        r["tier"] = "already measured" if r["already_measured"] else "run first" if low >= 1.02 else "below 2% (in one model, or against the measured time in use)"
    (out / "candidates.json").write_text(json.dumps(rows, indent=1, default=float) + "\n")
    (out / "engine-shares.json").write_text(json.dumps(shares, indent=1, default=float) + "\n")
    (out / "order-changes.json").write_text(json.dumps(dict(changes=SWITCH, fetch_first=dict(fa="queue the next K/V/mask fetch before the finished head's store",
                                                       gemm="queue the first two weight fetches before packing the activation"), rows=orders), indent=1, default=float) + "\n")
    print("candidates")
    for r in rows:
        print(r["op"][:4], r["key"], list(r["tile"].values()), "from", list(r["tile_in_use"].values()), "event %.0f %.3fx | T7 formula %.0f %.3fx" % (r["predicted_us"], r["predicted_speedup"], r["t7_formula_us"], r["t7_formula_speedup"]),
              r["mainly_from"], r["in_t7_package"], "vs measured %.3f" % r["measured_now_over_predicted"], r["tier"])
    print("shares")
    for r in shares:
        print(r["key"], *[tag + " " + " ".join(f"{k[:5]} {v:.2f}" for k, v in r[tag]["share_of_model_time"].items()) + " wait %.2f limit %.2fx |" % (r[tag]["waiting_us"] / r[tag]["model_us"], r[tag]["speedup_limit_if_coordination_overlaps"]) for tag in ("refit", "t7")])
    print("orders")
    for r in orders:
        print(r["key"], *[tag + " " + " ".join(f"{k} {v:.3f}" for k, v in r[tag]["speedup"].items()) + " |" for tag in ("refit", "t7")])


if __name__ == "__main__":
    main()
