"""Session results -> price per unit of every implementation in a package.
usage: price.py <pack dir> <session> ...        all processes of the sessions together -> <pack dir>/price.json
       price.py --check <pack dir>              is the package complete and unchanged
Model: time of one run of the block = fork + join of the threads (from the calibration) + sum of price x work of the busiest thread, least squares on relative
errors over the points with role fit.  Rule: every point that was left out must be within 10 %."""
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np

CALIB = Path(__file__).resolve().parents[3] / "hexagon-build/results/dev-hw-calib-20261215"
sys.path.insert(0, str(CALIB / "scripts"))
from fit import process_value          # checks status, result hash, clocks (core 2112, HMX 1785.6), linearity; returns us per repetition

LIMIT = .10
FORK = json.loads((CALIB / "model/calib-H.json").read_text())["terms"]["sync:fork_join"]
# block -> forms in the order of preference: {basic operation: amount in points.json}
FORMS = {"find_range": [{"scan_64": "scan"}], "softmax_nomask": [{"softmax_nomask_group": "group", "softmax_nomask_cell": "cell"}], "norm_out": [{"norm_row_ddr": "row"}, {"norm_kib_ddr": "kib"}]}
MAIN = {"find_range"}                    # runs on the main thread: no fork and join
NOTE = {"norm_kib_ddr": "按行不是线性的，改成按 KiB：每行 max(cols * 4, 512) / 1024 个单位"}
OLD_FORM = .05                           # the first form stays if its fit points are within 5 %


def fit(points, form, fork=FORK):
    """prices, {point: relative error}"""
    use = [q for q in points if q["role"] == "fit"]
    y = np.array([q["us"] for q in use])
    A = np.array([[q["x"][k] for k in form.values()] for q in use], float)
    c = np.linalg.lstsq(A / y[:, None], (y - fork) / y, rcond=None)[0]
    return dict(zip(form, map(float, c))), {q["tag"]: float((fork + sum(p * q["x"][k] for p, k in zip(c, form.values()))) / q["us"] - 1) for q in points}


def main(pack, sessions):
    pts, gold = json.loads((pack / "points.json").read_text()), json.loads((pack / "golden.json").read_text())
    log, procs, trouble = "", [], []
    for s in sessions:
        d = pack / "sessions" / s
        t = (d / "logs/driver.log").read_text()
        done = (d / "device.done").read_text() if (d / "device.done").exists() else "no end marker"
        if not done.startswith("DONE STOP=0") or "CLOCK NOT HEALTHY" in t or t.count("clock gate g-") < 2:
            trouble.append(f"会话 {s} 没有正常结束或时钟检查没过：{done.strip()}")
        log += t
        for line in (d / "plan.txt").read_text().splitlines():
            if line.startswith("cal "):
                f = d / f"pulled/{line.split()[1]}.jsonl"
                rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
                procs.append({r["id"]: r for r in rows})
                if len(rows) < len(pts):
                    trouble.append(f"会话 {s} 的进程 {line.split()[1]} 只测了 {len(rows)} / {len(pts)} 个点（中途退出），单价只用了其余进程")
    for q in pts:
        val = [process_value(p[q["id"]], q, gold) if q["id"] in p else (None, ["没有数据"], {}) for p in procs]
        q["bad"] = sorted({x for _, b, _ in val for x in b})
        q["each"] = [None if b else u for u, b, _ in val]
    by = {q["id"]: q for q in pts}
    for q in pts:                                       # the fixed other work is taken off process by process
        m = by[q["minus"]]["each"] if q.get("minus") else [0.] * len(procs)
        v = [a - b for a, b in zip(q["each"], m) if a is not None and b is not None]
        q["us"] = float(np.mean(v)) if len(v) >= max(2, len(procs) // 2) else None
        q["spread"] = float((max(v) - min(v)) / np.mean(v)) if len(v) > 1 else None
    anchor = {q["id"]: round(q["us"] / q["known_us"], 3) if q["us"] else None for q in pts if q["role"] == "gate"}
    if None in anchor.values() or any(abs(r - 1) > .05 for r in anchor.values()):
        trouble.append(f"校准时测过的程序这次的用时与当时之比超出 1 ± 0.05：{anchor}")
    out = dict(status="DEVELOPMENT RESULT, NOT AUDITED", sessions=sessions, processes=len(procs), fork_join_us=FORK, rule=f"left-out points within {LIMIT:.0%}", known_programs_now_over_then=anchor, trouble=trouble, implementations={})
    for g in dict.fromkeys(q["impl"] for q in pts if q["role"] != "gate"):
        mine = [q for q in pts if q.get("impl") == g and q["role"] != "base"]
        block, lost = mine[0]["block"], {q["tag"]: q["bad"] for q in mine if q["us"] is None or q["us"] <= (0 if mine[0]["block"] in MAIN else FORK)}
        r = out["implementations"][g] = dict(block=block, us={q["tag"]: q["us"] and round(q["us"], 4) for q in mine}, spread={q["tag"]: q["spread"] and round(q["spread"], 3) for q in mine}, problems={q["id"]: q["bad"] for q in pts if q.get("impl") == g and q["bad"]})
        if lost:
            r.update(ok=False, price=None, why=f"测点没有有效值：{lost}")
            continue
        tries = []
        for form in FORMS[block]:
            price, err = fit(mine, form, 0. if block in MAIN else FORK)
            on = lambda role: max(abs(err[q["tag"]]) for q in mine if q["role"] == role)
            tries.append(dict(price={k: round(v, 5) for k, v in price.items()}, error={k: round(v, 4) for k, v in err.items()}, max_fit_error=round(on("fit"), 4), max_held_error=round(on("held"), 4)))
        # the form is chosen on the fit points only, the left-out points then judge it once
        best = tries[0] if tries[0]["max_fit_error"] <= OLD_FORM else min(tries, key=lambda t: t["max_fit_error"])
        r.update(best, ok=best["max_held_error"] <= LIMIT and min(best["price"].values()) > 0, forms_tried=tries, note=" ".join(NOTE[k] for k in best["price"] if k in NOTE))
        if block == "norm_out":
            r["us_per_row_by_width"] = {w: round(float(np.mean([(q["us"] - FORK) / q["x"]["row"] for q in mine if q["x"]["cols"] == w])), 5) for w in sorted({q["x"]["cols"] for q in mine})}
    for b in FORMS:                                     # which implementation is fastest, from the measured times
        same = {g: r for g, r in out["implementations"].items() if r["block"] == b and r["price"]}
        if same:
            mean = {g: float(np.exp(np.mean(np.log(list(r["us"].values()))))) for g, r in same.items()}
            for g in same:
                same[g]["time_over_fastest"] = round(mean[g] / min(mean.values()), 4)
    (pack / "price.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    for t in trouble:
        print("注意：", t)
    print(f"进程 {len(procs)} 个；校准程序 现在/当时 {anchor}")
    for g, r in out["implementations"].items():
        print(f"{g} {r['block']}: " + (f"{'合格' if r['ok'] else '不合格'} 单价 us {r['price']} 最大误差 拟合 {r['max_fit_error']:.1%} 留出 {r['max_held_error']:.1%} 用时/最快 {r['time_over_fastest']} {r['note']}" if r["price"] else f"没有单价，{r['why']}"))
    return not trouble and all(r["ok"] for r in out["implementations"].values())


def complete(pack):
    """local checks before a session"""
    e, sha = [], lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    pts, gold = json.loads((pack / "points.json").read_text()), json.loads((pack / "golden.json").read_text())
    blob, plan, s = (pack / "pkg/libcal-skel.so").read_bytes(), (pack / "plan.txt").read_text().splitlines(), json.loads((pack / "summary.json").read_text())
    e += [f"{q['id']} not in the DSP library" for q in pts if q["id"].encode() + b"\0" not in blob] + [f"generated C of {q['id']} changed" for q in pts if sha(pack / f"gen/src/{q['id']}.c") != q["c_sha256"]]
    e += [f"no result hash for {q['id']}" for q in pts if q["id"] not in gold] + [f"unknown gate point {i}" for i in (pack / "tool/gate.txt").read_text().strip().split(",") if i not in gold]
    e += [f"bad plan line {l}" for l in plan if not re.fullmatch(r"gate g-\w+|cal \w+ \d+ \d+", l)]
    if not (plan[0].startswith("gate ") and plan[-1].startswith("gate ")) or s["estimate"]["session_s"] > 240:
        e.append("no clock check at both ends, or session too long")
    if "SER=${DEVICE_SERIAL}" not in (pack / "tool/remote/device.sh").read_text():
        e.append("device.sh: wrong phone")
    print("package OK" if not e else "\n".join(e), f"{len(pts)} points, estimated session {s['estimate']['session_s']} s")
    return not e


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    sys.exit(not (complete(Path(a[1]).resolve()) if a[0] == "--check" else main(Path(a[0]).resolve(), a[1:])))
