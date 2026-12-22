"""usage: python -m tw_opt.summary OUT_DIR   -> summary.json from the result files next to it"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

COVERAGE = [
    ("block sizes (incl. number of blocks / 6 threads rounded up)", "modelled", "kernel parameters"),
    ("order on the main thread and on each queue", "modelled", "v4/v2 fix it in source: needs a kernel edit"),
    ("delay of every block", "modelled", "needs a kernel edit, except GEMM out_stage"),
    ("slots per buffer", "modelled", "needs a kernel edit; only GEMM act_slots is a parameter"),
    ("prefetch distance", "modelled as the delay of the fetch", "FA sloop=2 and the GEMM distance are fixed in the current variants"),
    ("where the main thread waits", "modelled: right before the event that needs it", "follows from the order; needs a kernel edit"),
    ("number of dispatches and submits", "dispatch cost has a fitted coefficient, submit cost has none (taken as 0)", "merging needs a kernel edit"),
    ("threads per vector stage", "evidence, no coefficient: every timing used 6 threads", "fewer threads can be written; the work ceil(units/6) is modelled only for 6"),
    ("two vector stages at once on disjoint threads", "not modelled", "cannot be expressed: one fork-join dispatch at a time on the pool"),
    ("coordination overlapping the vector threads", "upper limit only", "cannot be expressed: the main thread takes part in every dispatch; needs a runtime change"),
    ("HMX batch size (several products per submit)", "not modelled", "expressible (hmx_batch); no coefficient"),
    ("DMA descriptor shape / row cost", "fitted for GEMM output only", "follows from the block sizes"),
]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
gm = lambda x: float(np.exp(np.mean(np.log(x)))) if len(x) else None


def main():
    out, here = Path(sys.argv[1]), Path(__file__).parent
    rd = lambda f: json.loads((out / f).read_text())
    table = []
    for f, tag in (("per-shape.json", "refit"), ("per-shape-t7.json", "t7")):
        rows = rd(f)
        for op in ("fa", "gemm"):
            for cap in (8, 7, 6, 5, 4, 3, 2, 1):
                q = [r for r in rows if r["op"] == op and r["capacity_mib"] == cap]
                a = [r for r in q if r["joint"] and r["two_step"]["us"]]
                b = [r for r in q if r["joint"] and r["slots_first"]]
                j, k = [r["two_step"]["us"] / r["joint"]["us"] for r in a], [r["slots_first"]["us"] / r["joint"]["us"] for r in b]
                table.append(dict(coefficients=tag, op=op, capacity_mib=cap, shapes=len(q), joint_feasible=sum(bool(r["joint"]) for r in q), two_step_feasible=len(a),
                                  two_step_over_joint=dict(geomean=gm(j), max=max(j, default=None), shapes_over_1pct=sum(x > 1.01 for x in j)),
                                  slots_first_feasible=len(b), slots_first_over_joint=dict(geomean=gm(k), max=max(k, default=None), shapes_over_1pct=sum(x > 1.01 for x in k)),
                                  joint_over_bound=dict(geomean=gm([r["joint"]["us"] / r["bound_us"] for r in q if r["joint"]]), max=max(r["joint"]["us"] / r["bound_us"] for r in q if r["joint"])),
                                  largest_open_gap=max(r["joint"]["open_gap"] for r in q if r["joint"])))
    s = dict(status="development result, not audited; nothing here was timed on a device",
             evidence=dict(proved="theorem, construction and slot lower bounds (argument in the final report)", exhaustive="solver against brute force; counterexamples; joint optima up to the stated open gap, inside the stated space",
                           model="all predicted times, gains, engine shares", measured="only the existing timings used for calibration (2026-12-10/14 sessions)"),
             random_tests={f: rd(f) for f in ("random-test-a.json", "random-test-b.json", "random-test-c.json")}, criterion_tests=rd("criterion-tests.json"),
             kernels=[dict(kernel=k["kernel"], loops=[dict(loop=l["loop"], criterion=l["criterion"], slots=l.get("slots") and {x: l["slots"].get(x) for x in ("now", "hand_written", "fewest_in_this_order", "this_order", "lower_bound_any_order", "construction")},
                                                            violated=l.get("violated_cycles"), violated_by_the_algorithm=l.get("algorithm_cycles_violated")) for l in k["loops"]]) for k in rd("certificates.json")],
             capacity_table=table, adjustable_decisions=[dict(decision=a, model=b, kernel=c) for a, b, c in COVERAGE],
             slot_problem_solved="fewest slots that meet the criterion (any durations): exact for a given order and delays; global when the construction equals the lower bound. NOT the fewest slots for one set of durations with free start times (NP-complete).",
             not_done=["GDN / KDA / plain GEMM / Mamba2: no coefficients, no joint solve", "KDA / GDN: no search for a better order than the derived one", "no device run"],
             files={p.name: sha(p) for p in sorted(out.glob("*.json")) if p.name != "summary.json"}, sources={p.name: sha(p) for p in sorted(here.iterdir()) if p.suffix in (".py", ".c")})
    (out / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n")
    for t in table:
        if t["capacity_mib"] in (8, 4, 2, 1):
            print(t["coefficients"], t["op"], t["capacity_mib"], t["two_step_feasible"], t["slots_first_feasible"], t["two_step_over_joint"], t["slots_first_over_joint"], "%.5f" % t["largest_open_gap"])


if __name__ == "__main__":
    main()
