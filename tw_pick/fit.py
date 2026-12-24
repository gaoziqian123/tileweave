"""The time model of the screen, from the times measured on a phone.

    python -B tw_pick/fit.py <rows-<architecture>.jsonl> [--write <architecture>]       --write: tw_pick/weights-<architecture>.json for pick.py

Three models of the time of a call, all linear with weights >= 0, fitted on relative errors, every block with the same say:
  features   the numbers of the derivation (tw_derive/screen.py)
  counts     these and the operations counted in the HexTile text (ops.py); known before anything is compiled.  This is the one of the screen
  packets    the packets counted in the object file (static.py): known only after compiling, for comparison
Each is judged on blocks it has not seen: all rows with the equations of a block are left out, the model is fitted on the others and ranks the variants of that block.  Reported: the
place of the variant that is really fastest, and how much slower the best of the first n places is than it."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in ("tw_derive", "tw_gen", "tw_front")]
FEATS = ("ops", "latency", "iter", "bundle", "spill", "scalar_row", "lane_row", "fixed")
COUNTS = ("packets", "hvx", "stack")
FIRST, SAMPLE, SEED = (1, 2, 3, 5, 10, 20), 10, 20261223
geo = lambda v: math.exp(sum(map(math.log, v)) / len(v))


def usable(r): return bool(r["us"]) and not r["phone_wrong"] and not r["host_wrong"]


def vector(r, model):
    """{name: value}"""
    f, s = {k: r["features"][k] for k in FEATS}, r["static"] or {}
    if model == "features":
        return f
    if model == "counts":
        return dict(f, **{"@" + k: v for k, v in r["counts"].items()})
    return dict(packets=s.get("packets", 0.0) if s.get("seen") else 0.0, unseen=0.0 if s.get("seen") else f["ops"], fixed=1.0)       # unseen: vector work inside a library function


def matrix(rows, model):
    v = [vector(r, model) for r in rows]
    names = sorted({k for x in v for k in x})
    return names, np.array([[x.get(k, 0.0) for k in names] for x in v])


def fit(X, y, group):
    import screen
    _, at, n = np.unique(group, return_inverse=True, return_counts=True)
    w = n[at] ** -.5
    r = np.linalg.qr(np.c_[X / y[:, None] * w[:, None], w], mode="r")
    return screen.nnls(r[:, :-1], r[:, -1])


def blocks(rows):
    """[(example, block, formula, {variant: [rows, one per call]})], a block that is measured the same way in several examples once"""
    out, seen = {}, set()
    for r in rows:
        out.setdefault((r["example"], r["block"], r["formula"]), {}).setdefault(r["variant"], []).append(r)
    for (e, b, f), v in out.items():
        k = f, json.dumps(sorted({(r["call"], r["function"], r["rows"], r["cols"], json.dumps(sorted(r["weight"].values()))) for r in next(iter(v.values()))}))
        if k not in seen:
            seen.add(k)
            yield e, b, f, {n: sorted(x, key=lambda r: r["call"]) for n, x in v.items() if all(usable(r) for r in x)}


def time_of(rs, t):
    """geometric mean over the shapes; t: us per call"""
    return geo([max(sum(r["weight"][s] * u for r, u in zip(rs, t)), 1e-9) for s in rs[0]["weight"]])


def judge(rows, model):
    good, out, W = [r for r in rows if usable(r)], [], {}
    names, X = matrix(good, model)
    y, F, at = np.array([np.median(r["us"]) for r in good]), np.array([r["formula"] for r in good]), {id(r): k for k, r in enumerate(good)}
    for e, b, f, v in blocks(rows):
        if len(v) < 2:
            continue
        if f not in W:
            W[f] = fit(X[F != f], y[F != f], F[F != f])
        real = {n: time_of(rs, [float(np.median(r["us"])) for r in rs]) for n, rs in v.items()}
        said = {n: time_of(rs, [max(float(X[at[id(r)]] @ W[f]), 1e-9) for r in rs]) for n, rs in v.items()}
        order, best = sorted(said, key=lambda n: (said[n], v[n][0]["order"])), min(real, key=real.get)
        kept, rest = order[:20], order[20:]
        drawn = random.Random(f"{SEED} {e} {b}").sample(rest, min(SAMPLE, len(rest)))
        out.append(dict(example=e, block=b, variants=len(v), fastest=best, us=real[best], place=order.index(best) + 1,
                        place_in_noise=1 + min(order.index(n) for n in real if real[n] <= 1.02 * real[best]),
                        loss={n: min(real[x] for x in order[:n]) / real[best] for n in FIRST},
                        kept_over_drawn=min(real[x] for x in kept) / min(real[x] for x in drawn) if drawn else None, spread=max(real.values()) / real[best]))
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("rows")
    a.add_argument("--write")
    a.add_argument("--out")
    o = a.parse_args()
    rows, res = [json.loads(l) for l in open(o.rows)], {}
    for m in ("features", "counts", "packets"):
        res[m] = j = judge(rows, m)
        print(f"{m:9s} {len(j)} blocks   " + "   ".join(f"first {n}: x{geo([b['loss'][n] for b in j]):.3f} worst {max(b['loss'][n] for b in j):.3f}" for n in FIRST))
    print(f"\n{'block':38s} {'variants':>8s} {'fastest':>14s} {'slowest':>8s}   place of the fastest (one within 2 %)   loss of the first 5")
    for f, p, b in zip(res["features"], res["counts"], res["packets"]):
        print(f"{f['example'] + ' ' + f['block']:38s} {f['variants']:8d} {f['fastest']:>14s} {f['spread']:7.2f}x   " + "   ".join(f"{x['place']:3d} ({x['place_in_noise']:3d}) {x['loss'][5]:.3f}" for x in (f, p, b)))
    if o.out:
        Path(o.out).write_text(json.dumps(res, indent=1) + "\n")
    if o.write:
        good = [r for r in rows if usable(r)]
        names, X = matrix(good, "counts")
        w = fit(X, np.array([np.median(r["us"]) for r in good]), np.array([r["formula"] for r in good]))
        (HERE / f"weights-{o.write}.json").write_text(json.dumps(dict(note="written by tw_pick/fit.py; do not edit; us per unit of each feature (tw_derive/screen.py) and of each operation (@.., ops.py)", rows=len(good), weights={k: float(x) for k, x in zip(names, w)}), indent=1) + "\n")


if __name__ == "__main__":
    main()
