"""T7 evaluation: model + selection on two operators.  Run: cd tileweave && python -m tw_cost.evaluate_t7 <out dir>
Everything is offline arithmetic on existing measurements.  A pick without a measurement is reported as such; its prediction is
never put in a 'measured' column."""
import csv, json, math, sys, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
from . import pipeline as P, points, solver as S, zero

D = Path(__file__).resolve().parent / "descriptions"
NAMES = dict(fa_prefill="fa_prefill_v4.json", gemm_prefill_packed="gemm_prefill_packed_v2.json")
REGIMES = {  # measured candidate sets that differ only in block sizes / switches (one kernel version, one schedule, one protocol)
    "fa_v1": dict(op="fa_prefill", ctx=dict(ver=1, order=0, cold=1), fixed=dict(store=0, kn=0), label="FA v1 kernel, original protocol"),
    "fa_v3": dict(op="fa_prefill", ctx=dict(ver=3, order=2, cold=1), fixed=dict(store=1, kn=0), label="FA v3 kernel (order 2, sloop 0), original protocol"),
    "fa_v4": dict(op="fa_prefill", ctx=dict(ver=5, order=2, cold=0), fixed={}, label="FA v4 kernel (current), pre-run protocol"),
    "gemm": dict(op="gemm_prefill_packed", ctx={}, fixed={}, label="GEMM prefill packed v2 (current), original protocol")}
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v)) if len(v) else None
tup = lambda t: tuple(t.values())
fmt = lambda t: "/".join(f"{k}{v}" for k, v in t.items())

def divisor(n, cap): return max(d for d in range(32, min(n, cap) + 1, 32) if n % d == 0)
def rule_default(op, sh, regime, d):
    if op == "fa_prefill":    # sweeplib.tile_candidates: largest divisor of S <= 192 / <= 320
        t = dict(BR=divisor(sh["S"], 192), BC=divisor(sh["S"], 320)); return {**t, **(dict(store=1, kn=1) if regime == "fa_v4" else REGIMES[regime]["fixed"])}
    m32 = -(-sh["M"] // 32) * 32; best = None  # sweeplib.v2_tiles for the packed entry (out_stage on, two activation slots)
    for bc in (128, 96, 64, 32):
        ok = [br for br in range(32, m32 + 1, 32) if d.onchip(sh, dict(BR=br, BC=bc, out_stage=1, act_slots=2)) <= d.limit]
        if ok:
            p = -(-sh["M"] // max(ok)); key = (bc < 64, p, -bc)
            if best is None or key < best[0]: best = (key, p, bc)
    return dict(BR=-(-(-(-sh["M"] // best[1])) // 32) * 32, BC=best[2], out_stage=1, act_slots=2)

class Op:
    def __init__(self, name, pts):
        self.name, self.d = name, P.Desc(D / NAMES[name]); self.pts = [p for p in pts if p["use"] == "fit"]
        self.y = np.array([p["us"] for p in self.pts]); self.key = np.array([p["key"] for p in self.pts])
        self.shapes = OrderedDict((p["key"], p["shape"]) for p in sorted(self.pts, key=lambda p: (tuple(p["shape"].values()))))
        if name != "fa_prefill": self.shapes = OrderedDict(sorted(self.shapes.items(), key=lambda kv: int(kv[0][1:])))
        self.T, self.Tnc = (P.stack([self.d.rows(p["shape"], {**p["tiles"], **p["ctx"]}, thread_ceil=c) for p in self.pts], len(self.d.keys)) for c in (True, False))
    def fit(self, mask, prior=None, T=None):
        T = T or self.T; return P.fit({k: v[mask] for k, v in T.items()}, self.y[mask], prior=prior)
    def loso(self, prior=None, T=None):
        T = T or self.T; pred = np.zeros(len(self.y)); th = {}
        for s in self.shapes:
            m = self.key == s; th[s] = self.fit(~m, prior, T); pred[m] = P.predict({k: v[m] for k, v in T.items()}, th[s])
        return pred, th

def measured(op, regime, key):
    """tile tuple -> dict(us=median over repeats, n) for the regime."""
    R = REGIMES[regime]; m = {}
    for p in op.pts:
        if p["key"] == key and p["ctx"] == R["ctx"] and all(p["tiles"][k] == v for k, v in R["fixed"].items()): m.setdefault(tup(p["tiles"]), []).append(p["us"])
    return {t: dict(us=float(np.median(v)), n=len(v)) for t, v in m.items()}

def predict1(op, th, sh, t, ctx): return P.predict_rows(op.d.rows(sh, {**t, **ctx}), th)

def rank_measured(op, regime, thetas, names):
    """Model ranking restricted to the measured candidates of each shape (>= 2 distinct)."""
    out = OrderedDict(); R = REGIMES[regime]
    for s, sh in op.shapes.items():
        m = measured(op, regime, s)
        if len(m) < 2: continue
        ts = sorted(m, key=lambda t: (predict1(op, thetas[s], sh, dict(zip(names, t)), R["ctx"]), t)); b = min(v["us"] for v in m.values())
        de = tup(rule_default(op.name, sh, regime, op.d))
        out[s] = dict(n=len(m), best=dict(tile=min(m, key=lambda t: m[t]["us"]), us=b), top1=dict(tile=ts[0], us=m[ts[0]]["us"], gap=m[ts[0]]["us"] / b - 1),
                      top3_gap=min(m[t]["us"] for t in ts[:3]) / b - 1, random_pick_mean_gap=float(np.mean([v["us"] for v in m.values()]) / b - 1),
                      worst_gap=max(v["us"] for v in m.values()) / b - 1, rule_default=dict(tile=de, us=m[de]["us"] if de in m else None),
                      speedup_top1_over_rule_default=m[de]["us"] / m[ts[0]]["us"] if de in m else None, speedup_best_over_rule_default=m[de]["us"] / b if de in m else None)
    v = list(out.values()); r = [x["speedup_top1_over_rule_default"] for x in v if x["speedup_top1_over_rule_default"]]; rb = [x["speedup_best_over_rule_default"] for x in v if x["speedup_best_over_rule_default"]]
    return dict(per_shape=out, summary=dict(shapes=len(v), top1_gap_mean=float(np.mean([x["top1"]["gap"] for x in v])), top1_gap_max=max(x["top1"]["gap"] for x in v), top1_exact=sum(x["top1"]["gap"] == 0 for x in v),
        top3_gap_mean=float(np.mean([x["top3_gap"] for x in v])), top3_gap_max=max(x["top3_gap"] for x in v), random_pick_mean_gap=float(np.mean([x["random_pick_mean_gap"] for x in v])),
        geomean_top1_over_rule_default=gm(r), geomean_best_over_rule_default=gm(rb), shapes_with_measured_default=len(r)))

def pairs(op, regime, pred_of, names):
    """Pairwise check: log of predicted ratio vs log of measured ratio between two candidates of one shape."""
    e, hit, big = [], [], []
    for s, sh in op.shapes.items():
        m = measured(op, regime, s); ts = list(m); lp = [math.log(pred_of(s, sh, dict(zip(names, t)))) for t in ts]; lm = [math.log(m[t]["us"]) for t in ts]
        for i in range(len(ts)):
            for j in range(i):
                a, b = lp[i] - lp[j], lm[i] - lm[j]; e.append(a - b); hit.append(a * b > 0)
                if abs(a) > math.log(1.1): big.append(a * b > 0)
    return dict(pairs=len(e), sigma_log_ratio=float(np.sqrt(np.mean(np.square(e)))), direction_right=float(np.mean(hit)), pairs_predicted_over_10pct=len(big), direction_right_over_10pct=float(np.mean(big)) if big else None) if e else None

def full_space(op, regime, thetas, names, k=3, check=True):
    """enumeration and branch and bound over the whole legal space of every shape with the held-out model."""
    R = REGIMES[regime]; out = OrderedDict()
    for s, sh in op.shapes.items():
        th = thetas[s]; fx = R["fixed"]; d = op.d
        e, es, cand, val = S.enumerate_topk(d, th, sh, k, R["ctx"]); b, bs = S.bnb_topk(d, th, sh, k, R["ctx"])
        o = dict(space=es["space"], legal=es["legal"], enumerate_seconds=es["seconds"], bnb_seconds=bs["seconds"], bnb_evaluated=bs["evaluated"], bnb_bounds=bs["bounds"],
                 same_topk=[tup(t) for t, _ in e] == [tup(t) for t, _ in b], bound_violation=max(0.0, S.check_bound(d, th, sh, cand, val, R["ctx"])) if check else None)
        if fx:
            keep = [(t, v) for t, v in zip(cand, val) if all(t[a] == c for a, c in fx.items())]; keep.sort(key=lambda x: (x[1], tup(x[0]))); e = keep[:k]; o["legal_with_fixed_switches"] = len(keep)
        m = measured(op, regime, s); best = min((v["us"] for v in m.values()), default=None); cur = min(m, key=lambda t: m[t]["us"]) if m else None
        pc = predict1(op, th, sh, dict(zip(names, cur)), R["ctx"]) if cur else None
        o["current"] = dict(tile=cur, measured_us=best, predicted_us=pc); de = rule_default(op.name, sh, regime, d)
        o["rule_default"] = dict(tile=tup(de), measured_us=m[tup(de)]["us"] if tup(de) in m else None, predicted_us=predict1(op, th, sh, de, R["ctx"]), legal=d.legal(sh, de)[0])
        o["top"] = [dict(tile=tup(t), predicted_us=v, measured_us=m[tup(t)]["us"] if tup(t) in m else None, status="measured" if tup(t) in m else "未测",
                         measured_gap_to_best=m[tup(t)]["us"] / best - 1 if tup(t) in m else None, predicted_speedup_over_current=pc / v if pc else None) for t, v in e]
        out[s] = o
    return out

def main(out):
    t0 = time.time(); out = Path(out); out.mkdir(parents=True, exist_ok=True); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
    raw = dict(fa_prefill=points.fa_points(), gemm_prefill_packed=points.gemm_points()); fa, ge = Op("fa_prefill", raw["fa_prefill"]), Op("gemm_prefill_packed", raw["gemm_prefill_packed"])
    inv = {}
    for o, ps in raw.items():
        c = OrderedDict()
        for p in ps: c.setdefault((p["kernel"], p["protocol"], p["use"]), []).append(p["key"])
        inv[o] = dict(points=len(ps), used_for_fit=sum(p["use"] == "fit" for p in ps), groups=[dict(kernel=k[0], protocol=k[1], use=k[2], points=len(v), shapes=OrderedDict((s, v.count(s)) for s in dict.fromkeys(v))) for k, v in c.items()], rows=ps)
    (out / "data-inventory.json").write_text(json.dumps(inv, indent=1, ensure_ascii=False))
    res = dict(status="DEVELOPMENT RESULT, NOT AUDITED; offline, no device", models={})
    names = {o.name: o.d.tunables for o in (fa, ge)}
    g_all = ge.fit(np.ones(len(ge.y), bool)); gd = dict(zip(ge.d.keys, map(float, g_all)))
    pr = {k: gd[k] for k in ("matrix:hmx_tile", "matrix:hmx_out", "transfer:dma_kib")}; pr["coordinator:hmx_lead_tile"] = gd["matrix:hmx_tile"]
    fa_prior = np.array([pr.get(k, np.nan) for k in fa.d.keys]); fd = dict(zip(fa.d.keys, map(float, fa.fit(np.ones(len(fa.y), bool), fa_prior))))
    res["coefficients_all_data_us"] = dict(gemm=gd, fa=fd)
    thetas = {}
    for o, prior in ((ge, None), (fa, fa_prior)):
        for var, T in (("main", o.T), ("no_thread_rounding", o.Tnc)):
            pred, th = o.loso(prior, T); e = pred / o.y - 1; r = dict(all=dict(n=len(e), mean=float(abs(e).mean()), max=float(abs(e).max())))
            if o is fa:
                v = np.array([p["ctx"]["ver"] for p in o.pts])
                for k in sorted(set(v)): r[f"ver{k}"] = dict(n=int((v == k).sum()), mean=float(abs(e[v == k]).mean()), max=float(abs(e[v == k]).max()))
            res["models"].setdefault(o.name, {})[var] = dict(loso_error=r); say(o.name, var, r)
            if var == "main": thetas[o.name] = th
            else:
                class NC:  # ranking with the ablated model
                    pass
                for rg in [x for x, y in REGIMES.items() if y["op"] == o.name and x != "fa_v4"]:
                    R = REGIMES[rg]; g = []
                    for s, sh in o.shapes.items():
                        m = measured(o, rg, s)
                        if len(m) < 2: continue
                        ts = sorted(m, key=lambda t: (P.predict_rows(o.d.rows(sh, {**dict(zip(names[o.name], t)), **R["ctx"]}, thread_ceil=False), th[s]), t)); b = min(x["us"] for x in m.values())
                        g.append((m[ts[0]]["us"] / b - 1, min(m[t]["us"] for t in ts[:3]) / b - 1))
                    res["models"][o.name][var][f"rank_{rg}"] = dict(top1_gap_mean=float(np.mean([x[0] for x in g])), top1_gap_max=max(x[0] for x in g), top3_gap_mean=float(np.mean([x[1] for x in g])))
    res["selection"] = {}
    for rg, R in REGIMES.items():
        o = fa if R["op"] == "fa_prefill" else ge; th = thetas[o.name]; n = names[o.name]; d = dict(label=R["label"])
        if rg != "fa_v4":
            d["measured_candidates"] = rank_measured(o, rg, th, n); d["pairwise"] = pairs(o, rg, lambda s, sh, t: predict1(o, th[s], sh, t, R["ctx"]), n); say(rg, d["measured_candidates"]["summary"], d["pairwise"])
        d["full_space"] = full_space(o, rg, th, n); res["selection"][rg] = d
        say(rg, "same top-k", all(x["same_topk"] for x in d["full_space"].values()))
    # no timing of the target operator
    Z = res["no_target_measurement"] = dict(fa_prefill={}, gemm_prefill_packed={})
    for cpp in (1.0, 2.0, 4.0):
        th = {s: np.array(zero.fa_theta(fa.d.keys, gd, cpp)) for s in fa.shapes}; q = dict(cycles_per_packet=cpp)
        for rg in ("fa_v1", "fa_v3"): q[rg] = rank_measured(fa, rg, th, names["fa_prefill"]); q[rg]["pairwise"] = pairs(fa, rg, lambda s, sh, t: predict1(fa, th[s], sh, t, REGIMES[rg]["ctx"]), names["fa_prefill"])
        q["fa_v4"] = full_space(fa, "fa_v4", th, names["fa_prefill"], check=False)
        q["fa_v4_absolute_error_at_current"] = {s: x["current"]["predicted_us"] / x["current"]["measured_us"] - 1 for s, x in q["fa_v4"].items()}
        Z["fa_prefill"][f"cpp{cpp:g}"] = q; say("zero fa", cpp, q["fa_v1"]["summary"], q["fa_v3"]["summary"])
    for h in zero.HMX_CYCLES:
        th = {s: np.array(zero.gemm_theta(ge.d.keys, h, fd["coordinator:dispatch_stream"])) for s in ge.shapes}; q = dict(hmx_cycles_per_tile=h, **rank_measured(ge, "gemm", th, names[ge.name]))
        q["full_space"] = full_space(ge, "gemm", th, names[ge.name], check=False); Z["gemm_prefill_packed"][f"hmx{h}"] = q; say("zero gemm", h, q["summary"])
    # baselines that need no model: one fixed switch/BC choice
    b = {}
    for lab, f in (("rule default", lambda sh: rule_default(ge.name, sh, "gemm", ge.d)), ("rule default blocks + direct store", lambda sh: {**rule_default(ge.name, sh, "gemm", ge.d), "out_stage": 0}),
                   ("BC=64 + direct store, fewest passes", lambda sh: dict(BR=-(-(-(-sh["M"] // (-(-sh["M"] // max(br for br in range(32, sh["M"] + 1, 32) if ge.d.onchip(sh, dict(BR=br, BC=64, out_stage=0, act_slots=2)) <= ge.d.limit))))) // 32) * 32, BC=64, out_stage=0, act_slots=2))):
        g = {}
        for s, sh in ge.shapes.items():
            m = measured(ge, "gemm", s); t = tup(f(sh)); g[s] = m[t]["us"] / min(v["us"] for v in m.values()) - 1 if t in m else None
        ok = [x for x in g.values() if x is not None]; b[lab] = dict(per_shape_gap=g, mean_gap=float(np.mean(ok)), max_gap=max(ok), measured_shapes=len(ok))
    res["gemm_fixed_policies"] = b
    res["seconds"] = time.time() - t0
    (out / "evaluation.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    with (out / "per-shape.csv").open("w") as f:
        w = csv.writer(f); w.writerow("regime shape legal_points current_tile current_measured_us rule_default_tile rule_default_measured_us rank tile predicted_us measured_us status gap_to_measured_best predicted_speedup_over_current".split())
        for rg, dd in res["selection"].items():
            n = names[REGIMES[rg]["op"]]
            for s, x in dd["full_space"].items():
                for i, t in enumerate(x["top"]): w.writerow([rg, s, x["legal"], fmt(dict(zip(n, x["current"]["tile"]))) if x["current"]["tile"] else "", x["current"]["measured_us"], fmt(dict(zip(n, x["rule_default"]["tile"]))), x["rule_default"]["measured_us"], i + 1,
                    fmt(dict(zip(n, t["tile"]))), round(t["predicted_us"], 1), t["measured_us"], t["status"], t["measured_gap_to_best"], round(t["predicted_speedup_over_current"], 4) if t["predicted_speedup_over_current"] else ""])
    say("done")

if __name__ == "__main__": main(sys.argv[1])
