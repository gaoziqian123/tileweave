"""What was measured, one line per (block, variant, call, architecture, options): the data that a cost model can be fitted on (fields: data/FIELDS.md of the result folder, tw_pick/README.md).

    write(todo, arch, work, results, checks, not_built, file, jobs, bin_)"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import choice
import ops
import static


def cost(job):
    o, objdump, how, turns = job
    try:
        return static.count(o, objdump, how, turns) if Path(o).exists() else None
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {e}"[:200])


def write(todo, arch, work, results, checks, not_built, file, jobs, bin_):
    """todo: [(example, blocks of the plan, points)];  results: {point id: judged results of phone.py};  checks: {point id: what gcc said}, only of the points it was asked about"""
    import cases
    _, _, screen = choice._modules()
    lines, costs = [], []
    for example, x, pts in todo:
        b, P = choice.build(example, arch), choice.problems_of(example)
        for p in pts:
            q = x[p["block"]]
            c, f = q["calls"][p["call"]], q["forms"][p["variant"]]
            k, r, h = cases.Block(P[p["block"]], c), results.get(p["id"], []), checks.get(p["id"], dict(wrong=None, nmse={}))
            v = f["features"][p["call"]]
            turns = (max(1, v[3]), max(1, v[2] / max(1, v[3])))
            costs.append((str(work / f"o-{arch}" / f"{p['key']}.o"), str(bin_ / "hexagon-llvm-objdump"), c.how, turns))
            lines.append(dict(example=Path(p["example"]).stem, block=p["block"], formula=q["formula"], variant=p["variant"], order=list(q["forms"]).index(p["variant"]), arch=arch, options=list(b["options"]), off=list(b["off"]),
                              call=p["call"], function=c.fn, how=c.how, rows=k.rows, cols=k.cols, room=k.room, weight={s: w[p["call"]] for s, w in q["weights"].items()},
                              features=dict(zip(screen.FEATS, v)), memory=f["memory"], not_built=not_built.get(p["key"]), host_wrong=h["wrong"], host_nmse=max(h["nmse"].values(), default=None),
                              phone_wrong=sorted({w for y in r for w in y["wrong"]}), phone_nmse=max([y["nmse"] for y in r if "nmse" in y], default=None), us=[y["us"] for y in r if y["us"] and not y["noisy"]],
                              noisy=sorted({w for y in r for w in y["noisy"]})))
    with ProcessPoolExecutor(jobs) as e:
        for l, s in zip(lines, e.map(cost, costs, chunksize=16)):
            l["static"] = s
        for l, c in zip(lines, e.map(ops.count, [p["text"] for *_, pts in todo for p in pts], chunksize=16)):
            l["counts"] = c
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("".join(json.dumps(l).replace("Infinity", "1e999") + "\n" for l in lines))
    return lines
