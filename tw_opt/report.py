"""Per-kernel certificates: criterion, violated cycles, fewest slots, and the distance to the bound for random durations.
usage: python -m tw_opt.report OUT_DIR"""
import json
import sys
from pathlib import Path
import numpy as np
from tw.ir import Event, Loop, LoopSchedule
from . import export as X, program, slots as S

SAMPLES = 2000
HAND = {"fa_prefill": {"kb": dict(k_raw=2, v_raw=2, k=2, v=2, S=2, mk=4, P=2, d=2)}, "gemm_prefill": {"chunk": dict(raw=1, B=2, C=2)},
        "gemm_prefill_packed": {"chunk": dict(B=3, C=2)}, "gemm_pack_weight": {"chunk": dict(raw=2, packed=2)},
        "gdn_prefill": {"c": {"b.qr": 2, "b.kr": 2, "b.vr": 2, "b.graw": 2, "b.braw": 2, "b.g": 2, "b.beta": 2}},
        "mamba2_prefill": {"st": {b: 3 for b in ("b.mt", "b.xct", "b.xwct", "b.sct", "b.ydt", "b.yot", "b.dst")}}}


def ratio(g, t):
    """Max cycle ratio for arrays of durations."""
    cyc, top = g.cycles(), 0.0
    seen = set()
    for nodes, tok in cyc:
        key = (frozenset(n for n in nodes if not g.nodes[n][2]), tok)
        if key in seen or not key[0]:
            continue
        seen.add(key)
        top = np.maximum(top, sum(t[n] for n in key[0]) / tok)
    return top, len(cyc)


def quantiles(r):
    q = np.quantile(r, [0, .5, .9, .99, 1])
    return dict(min=round(float(q[0]), 4), median=round(float(q[1]), 4), p90=round(float(q[2]), 4), p99=round(float(q[3]), 4), max=round(float(q[4]), 4),
                at_bound=round(float((r < 1 + 1e-9).mean()), 4), samples=len(r))


def level_schedule(loop, k):
    """Another legal schedule of the same blocks: every dependence that changes engine crosses one iteration boundary, all submits
    first.  Stage numbers as late as possible.  Meets the criterion whenever the loop carries nothing across engines."""
    g = X.algorithm_graph(k, loop)
    items, n = loop.items, len(loop.items)
    dep = [(u, v) for u, v, d, *_ in g.edges if d == 0]
    cross = lambda u, v: int(g.nodes[u][1] != g.nodes[v][1])
    stage = [0] * n
    for v in range(n):
        for a, b in dep:
            if b == v:
                stage[v] = max(stage[v], stage[a] + cross(a, v))
    for u in reversed(range(n)):
        after = [stage[b] - cross(u, b) for a, b in dep if a == u]
        if after:
            stage[u] = max(stage[u], min(after))
    top = max(stage)
    run = [(x, -stage[i]) for i, x in enumerate(items) if x.kind.sync]
    sub = sorted(((x, -stage[i]) for i, x in enumerate(items) if not x.kind.sync), key=lambda q: q[1])
    ev = [Event("submit", x, s) for x, s in sub] + [Event("run", x, s) for x, s in run]
    return LoopSchedule(loop, True, ev, {}, {}), {x.name: stage[i] for i, x in enumerate(items)}, top + 1


def loop_report(k, v, s, rng):
    loop = s.loop
    g, info = X.event_graph(k, s)
    bad = g.violations()
    alg = X.algorithm_graph(k, loop)
    inherent = alg.violations()
    r = dict(loop=v, trips=k["params"].trips(loop), contains_loop=any(isinstance(x, Loop) for x in loop.items),
             engines=sorted({e for _, e, z in g.nodes if not z}), criterion=bad == [], violated_cycles=len(bad),
             examples=[g.describe(q) for q in bad[:6]], algorithm_cycles_violated=len(inherent), algorithm_examples=[alg.describe(q) for q in inherent[:4]],
             criterion_if_submits_take_time=g.violations(stop_at_first=True, submits_cost=True) == [],
             unproved_orders=X.waits_cover(g, info["derived"]))
    now, inplace = S.weights(k, loop)
    cur = {b: k["deps"].buffers[b].slots for b in now}
    bound = S.any_order_bound(k, loop, now)
    fix = S.fixed_order(k, s, now)
    lat, _ = X.event_graph(k, s, with_waits=False)
    late_ok = lat.violations()
    r["slots"] = dict(bytes_per_slot=now, now=cur, hand_written=HAND.get(k["name"], {}).get(v), lower_bound_any_order=bound,
                      fewest_in_this_order=fix.get("slots"), this_order=fix["status"], why_not=fix.get("cycle"),
                      now_bytes=sum(now[b] * cur[b] for b in now), bound_bytes=sum(now[b] * bound[b] for b in now),
                      in_place_by_author=sorted(inplace), criterion_with_waits_moved_as_late_as_possible=late_ok == [])
    if not inherent and not r["contains_loop"]:
        lev, stage, K = level_schedule(loop, k)
        f = S.fixed_order(k, lev, now)
        w = None
        if f["status"] == "minimum":
            w = dict(order=[f"{e.op} {e.item.name}[c{e.shift:+d}]" for e in lev.events], stages=K, slots=f["slots"],
                     bytes=sum(now[b] * f["slots"][b] for b in now), meets_lower_bound=all(f["slots"][b] == bound[b] for b in now))
        r["slots"]["other_order"] = w or f
        # no search: one beat per engine change, slots = beats between the writer and its last reader + 1
        keep = {b: 1 + max([stage[q.name] - stage[p.name] for p, rs, x in X.accesses(k, loop) if x == b for q, _ in rs] or [0]) for b in now}
        r["slots"]["construction"] = dict(beats=K, slots=keep, bytes=sum(now[b] * keep[b] for b in now),
                                          criterion=X.event_graph(k, lev, slots=keep, with_waits=False)[0].violations() == [])
    t = [np.zeros(SAMPLES) if z else np.exp(rng.uniform(0, np.log(100), SAMPLES)) for _, _, z in g.nodes]
    by = {}
    for (label, e, z), x in zip(g.nodes, t):
        if not z:
            by[label] = x
    load = np.max(list(g.loads(t).values()), 0)
    try:
        period, cyc = ratio(g, t)
        fused = {}
        for (label, e, z), x in zip(g.nodes, t):
            fused[label] = x
        ta = []
        for (label, e, z) in alg.nodes:
            hit = next((x for l, x in fused.items() if l in (label, f"run {label}") or l.startswith(f"run {label}[") or l == f"loop {label.split(':')[-1]}"), None)
            ta.append(hit if hit is not None and not z else np.zeros(SAMPLES))
        rec, _ = ratio(alg, ta) if alg.edges else (0.0, 0)
        low = np.maximum(load, rec)
        r["random_durations"] = dict(simple_cycles=cyc, period_over_busiest_engine=quantiles(period / load), period_over_bound_with_recurrence=quantiles(period / low))
    except (OverflowError, RecursionError) as e:
        r["random_durations"] = dict(error=str(e))
    return r


def kernel_report(name, rng):
    k = X.load(name)
    out = dict(kernel=name, same_schedule_as_recorded=X.same_as_stage9(k), vtcm_bytes=k["capacity"]["vtcm_bytes"], loops=[])
    for v, s in k["schedules"].items():
        if s.loop.mode == "root":
            continue
        if any(not x.kind.sync for x in s.loop.items):
            out["loops"].append(loop_report(k, v, s, rng))
        else:
            out["loops"].append(dict(loop=v, trips=k["params"].trips(s.loop), engines=["main"], criterion=True, note="synchronous blocks only"))
    names = program.blocks(k)
    dur = {n: np.exp(rng.uniform(0, np.log(100), SAMPLES)) for n in names}
    total, work = program.execute(k, dur)
    path = program.dependence_path(k, dur)
    eng = np.max(list(work.values()), 0)
    out["opaque_workers"] = [i.name for i in k["prog"].insts if i.kind.name == "stream"]
    out["whole_kernel_random_durations"] = dict(over_busiest_engine=quantiles(total / eng))
    if not out["opaque_workers"]:          # blocks that stream into each other overlap: their dependence path is no bound
        out["whole_kernel_random_durations"]["over_engine_or_dependence_path"] = quantiles(total / np.maximum(eng, path))
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1])
    res = [kernel_report(n, np.random.default_rng(20261215)) for n in X.KERNELS]
    (out / "certificates.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")
    for r in res:
        print(r["kernel"], r["same_schedule_as_recorded"], "whole", r["whole_kernel_random_durations"])
        for l in r["loops"]:
            if "slots" in l:
                z = l["slots"]
                print("  ", l["loop"], "criterion", l["criterion"], "(submits cost:", l["criterion_if_submits_take_time"], ") viol", l["violated_cycles"], "alg", l["algorithm_cycles_violated"],
                      "\n      now", z["now"], z["now_bytes"], "\n      LB ", z["lower_bound_any_order"], z["bound_bytes"], "\n      fixed", z["fewest_in_this_order"], z["this_order"], "late waits ok", z["criterion_with_waits_moved_as_late_as_possible"],
                      "\n      other", z.get("other_order") and {q: z["other_order"].get(q) for q in ("slots", "bytes", "meets_lower_bound", "stages", "status")}, "\n      rnd", l["random_durations"], "unproved", l["unproved_orders"])
