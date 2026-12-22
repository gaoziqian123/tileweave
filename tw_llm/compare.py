"""Compare the block records of the LLM with the hand-written ones, item by item and by the plan the solver then picks .
usage: python compare.py blocks.json [--skeleton gemm_serial.py] [--out compare.json]      reference: reference/<kernel>.json; the plans of FA are compared with model/candidates/solver-H.json,
those of any other operator with the plans found from the reference records"""
import argparse
import json
from pathlib import Path
import common as C
import check
import to_solver as T

K = T.PR.K                                               # hand-written solver input of FA (calibrated copy)
RINGS = ["k_raw", "v_raw", "k_tiles", "v_tiles", "scores", "probs+rescale"]        # order of K.FA_BUFS


def worst(a, b):
    """Largest relative difference b / a - 1 over the sample points."""
    return max((y / x - 1 if x else (0.0 if y == x else float("inf")) for x, y in zip(a, b)), key=abs)


def blocks(sk, ref, llm, note):
    c, _ = T.calibration(sk=sk)
    mr, ml, pts, rows = T.Model(sk, ref), T.Model(sk, llm), list(check.samples(sk)), []
    tiles = [t[2] for t in sk.tiles]
    size = lambda p: ({k: p[k] for k in sk.shape}, {k: p[k] for k in tiles})
    grid = [sk.scope(s, dict(zip(tiles, (x, y)))) for s in T.shapes(sk) for x in range(32, s[sk.tiles[0][1]] + 1, 32) for y in range(32, s[sk.tiles[1][1]] + 1, 32)]
    for b in sk.blocks:
        add = lambda item, d, r, l: rows.append(dict(block=b, item=item, diff=d, reference=r, llm=l, note=note.get(f"{b}.{item}", "")))
        r, l = ref[b], llm[b]
        add("engine", 0.0 if r["engine"] == l["engine"] else None, r["engine"], l["engine"])
        show = lambda x: (f"{x['parallel']} 份, 每份 " if "parallel" in x else "") + "; ".join(f"{w['op']}: {w['amount']}" for w in x["work"])
        add("work (us)", worst(*[[m.work_us(b, c, *size(p), p) for p in pts] for m in (mr, ml)]), show(r), show(l))
        run = lambda e: [eval(e, C.ENV, p) for p in pts]
        for n in r["memory"]:
            add(f"memory.{n}", worst(run(r["memory"][n]), run(l["memory"][n])), r["memory"][n], l["memory"][n])
        if r["temps"] or l["temps"]:
            add("temps", worst(*[run(" + ".join(f"({e})" for e in x["temps"].values()) or "0") for x in (r, l)]), r["temps"], l["temps"])
        ok = [[all(eval(x["expr"], C.ENV, g) for x in y["limits"]) for g in grid] for y in (r, l)]
        if r["limits"] or l["limits"]:
            add("limits", sum(x != y for x, y in zip(*ok)) / len(grid), [x["expr"] for x in r["limits"]], [x["expr"] for x in l["limits"]])
    return rows


def plans_by_reference(sk, ref, llm):
    c, cont = T.calibration(sk=sk)
    mr, ml, out = T.Model(sk, ref), T.Model(sk, llm), []
    key = lambda p: [p[k] for k in ("tiles", "seq", "lags", "slots")]
    for s in T.shapes(sk):
        h, p = mr.solve(c, cont, s), ml.solve(c, cont, s)
        us = mr.predict(c, cont, s, p["tiles"], p)[0]
        out.append(dict(shape=s, llm=dict(p, us_hand_model=us), hand=h, same=key(h) == key(p), same_top3=[key(x) for x in h["top3"]] == [key(x) for x in p["top3"]], slower=us / h["us"] - 1, fits_v5_kernel=True))
    return out


def plans(sk, llm):
    c, cont = T.calibration()
    m, out = T.Model(sk, llm), []
    hand = json.loads((T.HW / "model/candidates/solver-H.json").read_text())["shapes"]
    for s in T.SHAPES:
        want = next(x for x in hand.values() if x["shape"] == s)["top"][0]
        p, t = m.solve(c, cont, s), {}
        t = dict(BR=p["tiles"]["BR"], BC=p["tiles"]["BC"], store=1, kn=int(s["S"] % p["tiles"]["BC"] == 0))
        letter = dict(zip(map(tuple, sk.notes["STEPS"]), "FKSVXPO"))
        plan = K.fa_order([letter[tuple(x["blocks"])] for x in p["steps"]], [x["delay"] for x in p["steps"]], [p["ring_slots"][r] for r in RINGS])
        us = T.PR.predict("fa", c, cont, s, t, plan)[0]
        slot, rest = K.fa_bytes(s, t)
        used = rest + sum(a * b for a, b in zip(slot, plan["slots"]))
        old = T.PR.decode(want)
        same = (want["BR"], want["BC"]) == (t["BR"], t["BC"]) and all(list(plan[k]) == list(old[k]) for k in ("seq", "lags", "slots"))
        out.append(dict(shape=s, llm=dict(tiles=p["tiles"], steps=p["steps"], slots=p["ring_slots"], us_own_model=p["us"], us_hand_model=us), same=same,
                        hand=dict(BR=want["BR"], BC=want["BC"], sseq=want["sseq"], slag=want["slag"], slots=want["slots"], us=want["us"]),
                        slower=us / want["us"] - 1, bytes_v5_kernel=used, fits_v5_kernel=used <= C.CAPACITY))
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("blocks")
    a.add_argument("--skeleton", default=C.HERE / "fa_serial.py")
    a.add_argument("--out")
    a = a.parse_args()
    sk = C.parse(a.skeleton)
    fa = Path(a.skeleton).stem == "fa_serial"
    ref = C.HERE / "reference" / (Path(a.skeleton).stem.replace("_serial", "_prefill") + ".json")
    rows = blocks(sk, C.load(ref), C.load(a.blocks), json.loads(ref.read_text())["expected_differences"])
    good = lambda r: r["diff"] is not None and abs(r["diff"]) < 1e-9
    for r in rows:
        d = "不同" if r["diff"] is None else "一致" if good(r) else f"{r['diff']:.1%} 的块大小判断不同" if r["item"] == "limits" else f"最大差 {r['diff']:+.1%}"
        print(f"{r['block']:12s} {r['item']:18s} {d}" + ("" if good(r) else f"\n      手写 {r['reference']}\n      LLM  {r['llm']}" + (f"\n      预期内：{r['note']}" if r["note"] else "")))
    print(f"一致 {sum(map(good, rows))} / {len(rows)} 项，预期内的差别 {sum(bool(r['note']) and not good(r) for r in rows)} 项\n")
    ps = plans(sk, C.load(a.blocks)) if fa else plans_by_reference(sk, C.load(ref), C.load(a.blocks))
    for p in ps:
        h = p["hand"]
        print(p["shape"], "方案相同" if p["same"] else "方案不同", f"块大小 {tuple(p['llm']['tiles'].values())}，手写 {(h['BR'], h['BC']) if fa else tuple(h['tiles'].values())}；用手写模型算 {p['llm']['us_hand_model']:.1f} us，手写方案 {h['us']:.1f} us（{p['slower']:+.2%}）"
              + ("" if p["fits_v5_kernel"] else f"；按 v5 kernel 的实际分配要 {p['bytes_v5_kernel']} 字节，超出 8 MiB"))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(items=rows, plans=ps), indent=1, ensure_ascii=False) + "\n")
