"""Dry run of the phone session without a phone: the real session/run.sh, device.sh and price.py with stubs for ssh, adb and the device programs (session/mock), times made
from known prices plus noise.   usage: tilelang/.venv/bin/python -B selftest.py <pack dir> <new output dir>"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
pack, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
impl = {q["impl"]: q["block"] for q in json.loads((pack / "points.json").read_text()) if q["role"] != "gate"}
SOFT = [dict(group=1.13, cell=.81), dict(group=1.9, cell=.74), dict(group=.6, cell=1.3), dict(group=1.1, cell=1.), dict(group=2.5, cell=.9)]


def truth(norm):
    n = iter(range(99))
    return {g: SOFT[next(n) % 5] if b == "softmax_nomask" else dict(scan=.002 + .001 * next(n)) if b == "find_range" else norm(next(n)) for g, b in impl.items()}


rows, kib = lambda i: dict(row=.06 + .01 * i), lambda i: dict(kib=.12 + .01 * i)
first = next(iter(impl))
point = next(q["id"] for q in json.loads((pack / "points.json").read_text()) if q.get("impl") == first and q["role"] == "fit")
# name -> planted truth, should the session end well, should all prices be accepted
CASES = {"rows": (dict(prices=truth(rows), noise=.002), 0, True), "kib": (dict(prices=truth(kib), noise=.002), 0, True), "mixed-form": (dict(prices=truth(lambda i: dict(row=.06, kib=.12)), noise=.002), None, None),
         "low-clock": (dict(prices=truth(rows), noise=.002, low_clock=True), 6, False), "wrong-result": (dict(prices=truth(rows), noise=.002, wrong=[point]), 1, False), "crash": (dict(prices=truth(rows), noise=.002, crash="s2"), 1, False),
         "slow-phone": (dict(prices=truth(rows), noise=.002, gate=1.3), 1, False), "noisy": (dict(prices=truth(rows), noise=.03), None, None)}
out.mkdir(parents=True)
result, good = {}, True
for name, (t, code, accept) in CASES.items():
    d = out / name
    (d / "home/tmp-build").mkdir(parents=True)
    (d / "dev").mkdir()
    (d / "home/bin").mkdir()
    (d / "home/bin/devlock").write_text('#!/bin/bash\n[ "$1 $2 $4" = "run ${DEVICE_SERIAL} --" ] && shift 4 && exec "$@"\n')
    (d / "home/bin/devlock").chmod(0o755)
    (d / "user").mkdir()
    p = d / "pack"
    p.mkdir()
    for f in pack.iterdir():
        if f.name not in ("sessions", "price.json", "work"):
            (p / f.name).symlink_to(f)
    (d / "truth.json").write_text(json.dumps(dict(t, pack=str(pack))))
    env = {**os.environ, "MOCK": str(d), "MOCKBIN": str(HERE / "session/mock"), "PATH": f"{HERE}/session/mock:{os.environ['PATH']}", "ADBB": str(HERE / "session/mock/adb"), "HOME": str(d / "user"), "POLL": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.time()
    r = subprocess.run(["bash", str(HERE / "session/run.sh"), str(p), "go", "s1"], env=env, capture_output=True, text=True)
    (d / "run.log").write_text(r.stdout + r.stderr)
    res = dict(exit=r.returncode, seconds=round(time.time() - t0, 1), end=(p / "sessions/s1/device.done").read_text().strip() if (p / "sessions/s1/device.done").exists() else None,
               left_on_phone=[x.name for x in (d / "dev").iterdir()], left_on_buildhost=[x.name for x in (d / "home/tmp-build").iterdir()])
    if (p / "price.json").exists():
        price = json.loads((p / "price.json").read_text())
        res["trouble"], res["implementations"] = price["trouble"], {}
        for g, v in price["implementations"].items():
            want = t["prices"][g]
            got = [dict(zip(("softmax_nomask_group", "softmax_nomask_cell", "norm_row_ddr", "norm_kib_ddr", "scan_64"), ("group", "cell", "row", "kib", "scan")))[k] for k in v["price"] or {}]
            res["implementations"][g] = dict(ok=v["ok"], price=v["price"], planted=want, price_error={k: round(x / want[k] - 1, 4) for k, x in zip(got, (v["price"] or {}).values()) if k in want}, max_held_error=v.get("max_held_error"), why=v.get("why"))
        if accept:
            good &= all(v["ok"] and v["price_error"] and max(map(abs, v["price_error"].values())) < .06 for v in res["implementations"].values())
        elif accept is False:
            good &= bool(res["trouble"]) or not all(v["ok"] for v in res["implementations"].values())
    good &= (code is None or r.returncode == code) and not res["left_on_phone"] and not res["left_on_buildhost"]
    result[name] = res
    print(name, json.dumps({k: v for k, v in res.items() if k != "implementations"}, ensure_ascii=False))
    for g, v in res.get("implementations", {}).items():
        print("   ", g, v["ok"], v["price"], "价格误差", v["price_error"], "留出", v["max_held_error"], v["why"] or "")
    shutil.rmtree(d / "user")
(out / "selftest.json").write_text(json.dumps(dict(ok=good, cases=result), ensure_ascii=False, indent=1) + "\n")
print("SELFTEST OK" if good else "SELFTEST FAILED")
sys.exit(not good)
