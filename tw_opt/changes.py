"""Designs that need another order / delay / slot count in the kernel: the optimum of each coefficient set, evaluated under both.
A design is kept by its worse gain of the two.  usage: python -m tw_opt.changes OUT_DIR"""
import json
import sys
from pathlib import Path
import numpy as np
from . import joint as J, kernels as K, run_joint as R

CAP = 8 << 20


def value(op, s, t, seq, lags, slots):
    p = K.OPS[op]["problem"](s, [t], CAP)[0]
    o = p.options[0]
    return o.offset + sum(c * J.simulate(p, d, q, seq, lags, slots) for c, d, q in o.phases)


def main():
    out, rows = Path(sys.argv[1]), []
    per = {m: {(r["op"], r["key"]): r for r in json.loads((out / f).read_text()) if r["capacity_mib"] == 8}
           for m, f in (("refit", "per-shape.json"), ("t7", "per-shape-t7.json"))}

    def use(m):
        K.USE.clear()
        if m == "refit":
            R.use_refit(out)
    for key, a in per["refit"].items():
        op, s, now, n = key[0], a["shape"], a["now"]["tile"], K.OPS[key[0]]["now"]
        base = {}
        for m in per:
            use(m)
            base[m] = K.evaluate(op, s, now)
        best = None
        for src in per:
            j = per[src][key]["joint"]
            slots = list(j["slots"].values())
            g = {}
            for m in per:
                use(m)
                g[m] = dict(predicted_us=value(op, s, j["tile"], j["seq"], j["lags"], slots))
                g[m]["speedup"] = base[m] / g[m]["predicted_us"]
                g[m]["speedup_blocks_only_current_order_and_slots"] = base[m] / K.evaluate(op, s, j["tile"])     # ignores the memory limit
            sb, fixed = (K.fa_bytes if op == "fa" else K.gemm_bytes)(s, j["tile"])
            r = dict(op=op, key=key[1], optimum_of=src, tile_in_use=now, tile=j["tile"], order=j["order"], lag=j["lag"], slots=j["slots"], models=g, worse_speedup=min(x["speedup"] for x in g.values()), measured_now_over_predicted=a["measured_us"] / g["refit"]["predicted_us"],
                     bytes_with_current_slots=fixed + sum(x * y for x, y in zip(sb, n["slots"])), bytes=fixed + sum(x * y for x, y in zip(sb, slots)),
                     two_step_worse_speedup=min(base[m] / per[m][key]["two_step"]["us"] for m in per))
            r["current_slots_fit"] = r["bytes_with_current_slots"] <= CAP
            if best is None or r["worse_speedup"] > best["worse_speedup"]:
                best = r
        rows.append(best)
    K.USE.clear()
    rows.sort(key=lambda r: -r["worse_speedup"])
    (out / "kernel-change-candidates.json").write_text(json.dumps(rows, indent=1, default=float) + "\n")
    for r in rows:
        print(r["key"], list(r["tile_in_use"].values()), "->", list(r["tile"].values()), "opt of", r["optimum_of"], *[f"{m} {x['predicted_us']:.0f} {x['speedup']:.3f} (blocks only {x['speedup_blocks_only_current_order_and_slots']:.3f})" for m, x in r["models"].items()],
              "two-step %.3f" % r["two_step_worse_speedup"], "bytes %.2f->%.2f MiB" % (r["bytes_with_current_slots"] / 2**20, r["bytes"] / 2**20), list(r["slots"].values()), r["order"], list(r["lag"].values()))


if __name__ == "__main__":
    main()
