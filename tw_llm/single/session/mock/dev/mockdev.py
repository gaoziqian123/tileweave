#!${PROJECT_ROOT}/tilelang/.venv/bin/python -B
"""dry-run stand-in for cal_run and the clock sampler: same arguments, same output formats, times from planted prices ($MOCK/truth.json).
truth.json: prices {implementation: {group, cell | row, kib | scan}}, noise (relative), low_clock, wrong [ids with another result hash], crash (name of a process that stops half way)"""
import json, os, random, sys
from pathlib import Path
M = Path(os.environ["MOCK"]); t = json.loads((M / "truth.json").read_text()); pack = Path(t["pack"]); exe, a, cwd = sys.argv[1], sys.argv[2:], Path.cwd()
for f in (exe, dict(compiler_run="libcompiler-run-v79.so", cal_run="libcal-skel.so")[exe]):
    if not (cwd / f).exists(): print("MOCK missing", cwd / f); sys.exit(99)
if "--clockpoll" in a:
    hz = 307200000 if t.get("low_clock") else 1785600000
    print(f"gap_clockpoll rc=0 samples=100 rc_errors=0 pairs=2\ngap_clock core_hz=1248000000 hmx_hz={hz} count=40 first_ms=0 last_ms=99\ngap_clock core_hz=2112000000 hmx_hz={hz} count=60 first_ms=50 last_ms=90"); sys.exit()
o = dict(zip(a[1::2], a[2::2])); ids = o["--ids"].split(",") if "--ids" in o else None; name = Path(a[0]).stem; g = random.Random(name); gold = json.loads((pack / "golden.json").read_text()); rows = []
for q in json.loads((pack / "points.json").read_text()):
    if ids and q["id"] not in ids: continue
    if q["role"] == "gate": us = q["known_us"] * t.get("gate", 1)
    else: us = 19.3 * (q["block"] == "norm_out") + (.30339 * (q["block"] != "find_range") + sum(p * q["x"][k] for k, p in t["prices"][q["impl"]].items()) if q["role"] != "base" else 0)
    us *= 1 + g.gauss(0, t["noise"]); few = max(q["walk"], round(400 / us / 4) // q["walk"] * q["walk"]); runs = []
    for k in range(int(o.get("--samples", 15))):
        for n in ([few, 4 * few], [4 * few, few])[k & 1] + [2 * few] * (k & 3 == 3): s = round((150 + n * us * (1 + g.gauss(0, t["noise"] / 4))) * 19.2); runs.append([n, s, s * 110])
    h = [gold[q["id"]][k] for k in "yz"]; h = ["0" * 16, h[1]] if q["id"] in t.get("wrong", ()) else h; c = [0, 2112000000, 0, 307200000 if t.get("low_clock") else 1785600000]
    rows.append(dict(id=q["id"], rc=0, status=0, hash=h + h, few=few, many=4 * few, chk=q["chk"], empty=[0, 30, 9], clock=c + c, cache_rc=0, y=[], span=sum(r[1] for r in runs), runs=runs))
crash = t.get("crash") == name; rows = rows[:len(rows) // 2] if crash else rows
print("cal_open error=0\ncal_power rc=0 votes=0,0,0,0,0\ncal_settle rc=0 ok=1 ms=10 reads=5 core_hz=2112000000 hmx_hz=1785600000"); Path(a[0]).write_text("\n".join(map(json.dumps, rows)) + "\n")
if crash: sys.exit(139)
print(f"cal_done points={len(rows)} bad=0")
