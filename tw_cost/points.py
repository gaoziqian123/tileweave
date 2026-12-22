"""Measured points of the cost-model study, one loader per operator.  Every point: op, key, shape, tiles, ctx (kernel version /
schedule / protocol as context values of the description), us, kernel, protocol, source, config, session, use ('fit' or the reason it is not used)."""
import csv, json
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "hexagon-build" / "results"
FA_KEY = lambda s: f'h{s["H"]}k{s["KVH"]}-s{s["S"]}'
ORIG = "original (no pre-run): fresh process, warmup 3 + 20 samples, median of 3 process medians"
SHORT = "original (no pre-run), short: median of 2 process medians"
PRERUN = "pre-run (COMPILER_GEN_PREWARM=1: one untimed call first), median of 3 process medians"

def fa_points():
    out = []
    f = R / "dev-fa-tile-tuning-20261208" / "search-grid.csv"
    for r in csv.DictReader(f.open()):
        if not r["ours_us"]: continue
        sh = dict(S=int(r["S"]), H=int(r["H"]), KVH=int(r["KVH"])); br, bc = int(r["BR"]), int(r["BC"])
        use = "fit" if r["fp64"] == "PASS" and bc % 64 == 0 else "numeric check FAIL" if r["fp64"] != "PASS" else "illegal: BC % 64 != 0"
        out.append(dict(op="fa_prefill", key=FA_KEY(sh), shape=sh, tiles=dict(BR=br, BC=bc, store=0, kn=0), ctx=dict(ver=1, order=0, cold=1), us=float(r["ours_us"]),
                        kernel="fa_prefill (v1)", protocol=SHORT, source=str(f.relative_to(R.parents[1])), config=r["selected"], session=r["session"], use=use))
    for d, sd in (("dev-fa-v2-20261210", "device-batch/sessions"), ("dev-fa-v3-20261210", "device-batch/sessions"), ("dev-fa-v4-20261214", "sessions")):
        cfg = {}
        for p in sorted((R / d).glob("device-batch/spec-*.json")) + sorted((R / d).glob("batch-*/matrix.json")):
            for c in json.loads(p.read_text())["configs"]: cfg.setdefault(c["id"], c)
        for p in sorted((R / d / sd).glob("*/result.json")):
            res = json.loads(p.read_text())
            for cid, v in res.get("perf", {}).items():
                if v.get("op") != "fa_prefill": continue
                c = cfg[cid]; q = c.get("params") or {}; sh = {k: c["shape"][k] for k in ("S", "H", "KVH")}; ses = p.parent.name
                g = v["variants"].get("genW") or v["variants"]["gen"]; src = str(c.get("dsl") or c.get("src")); v4 = d.startswith("dev-fa-v4")
                order, sloop = q.get("order", 1 if "v3" in src else 0), q.get("sloop", 0)
                kern = ("v4" if "/v4/" in src else "v3") if v4 else "v3" if "fa_prefill_v3" in src else "v2" if "fa_prefill_v2" in src else "v1 (canonical)"
                use = "fit"
                if c.get("diag"): use = "diagnostic switch set (nosm / *rep / patched C): not a kernel configuration"
                elif kern.startswith(("v1", "v2")): use = "v2-era experiments (fuse / mshare softmax variants, different softmax code per point)"
                elif q.get("fexp", 1) == 0 or q.get("quad", 1) == 0 or sloop == 1: use = "softmax variant with a single point"
                elif q.get("BC", 320) % 64: use = "illegal: BC % 64 != 0"
                elif g.get("median_of_medians_us") is None: use = "no timing"
                ver = 5 if kern == "v4" else 4 if sloop == 2 else 2 if ses in ("b1q", "b2p") else 3
                t = dict(BR=q.get("BR", 192), BC=q.get("BC", 320), store=q.get("store", 0), kn=q.get("kn", 0))
                x = dict(ver=ver, order=order, cold=0 if v4 else 1)
                if q.get("workers", 6) != 6: x["W"] = q["workers"]
                out.append(dict(op="fa_prefill", key=FA_KEY(sh), shape=sh, tiles=t, ctx=x, us=g.get("median_of_medians_us"), kernel=f"fa_prefill {kern}",
                                protocol=PRERUN if v4 else ORIG, source=str(p.relative_to(R.parents[1])), config=f"{cid} {json.dumps(q, sort_keys=True)}", session=ses, use=use))
    return out

def gemm_points():
    out = []; d = R / "dev-gemm-prefill-v2-20261210"
    for p in sorted((d / "sessions").glob("*/result.json")):
        res = json.loads(p.read_text())
        bad = {(n.rsplit("-", 1)[0], k) for n, x in res["runs"].items() for k, v in x.get("columns", {}).items() if not v.get("pass")}
        for cid, v in res["perf"].items():
            dims = v["dims"].split(",") if isinstance(v["dims"], str) else v["dims"]; sh = dict(zip("MNK", map(int, dims)))
            for col, x in v["columns"].items():
                if not col.startswith("gp-"): continue
                t = v["tiles"][col]; old = col == "gp-orig"
                out.append(dict(op="gemm_prefill_packed", key=cid, shape=sh, tiles=dict(BR=t["BR"], BC=t["BC"], out_stage=int(t.get("out_stage", False)), act_slots=int(t.get("act_slots", 1))),
                                ctx={}, us=x["median_of_medians_us"], kernel="gemm_prefill_packed (v1)" if old else "gemm_prefill_packed_v2", protocol=ORIG,
                                source=str(p.relative_to(R.parents[1])), config=col, session=p.parent.name,
                                use="v1 kernel (other activation / store code)" if old else "numeric check FAIL" if (cid, col) in bad else "repeat of the s3 points (kept for the noise estimate)" if p.parent.name == "g7" else "fit"))
    return out
