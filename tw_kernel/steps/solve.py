"""Solver for step serial programs: stage table x group interleave x form -> the best legal plans per shape.
usage: python3 solve.py <examples/case.py[:variant]> [--tokens 256 512 ...] [--top 5] [--max-stages 4] [--groups 1 2 3] [--forms resident stepjob] [--out plans.json]

Search: every chunk block gets (stage, offset); offset 1 = it runs for the next chunk (software pipelining).  A depth-first search in serial order
prunes with the dependences of one chunk (RAW, WAR of single / double slot buffers, the carried values of the chunk before), using the step
rule of program.py: the matrix blocks of a stage run in the next step, which belongs to the next group; with one group the vector reader has to
wait one more stage.  Survivors are ranked by the steady cost of one chunk, the best ones get the full model (program.time: prologue, every batch,
the last batch with fewer heads) and the full instance check (program.check) for 1 .. 5 chunks and two batches.  On-chip bytes must fit.
No block name, operator or shape appears here.
"""
import argparse
import itertools
import json
import sys
import time as clock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import program as P

CAPACITY = 8 << 20
RESOLUTION = 0.005                   # plans within 0.5 % of the fastest model time tie (as in lag.py); the tie goes to the largest slack()
SLACK = 64 << 10                     # scales, control cells, alignment


def space(pr, S, G):
    """Stage tables with S stages (local rules only)."""
    blocks = pr.compute
    ser = {b: i for i, b in enumerate(pr.order)}
    eng = pr.engine
    gap = 1 if G >= 2 else 2           # matrix -> vector: the reader's step must be at least this many stages later
    deps = []                          # (producer, reader, chunk distance): reader of chunk z reads the producer's chunk z - d
    for r in blocks:
        for w in pr.reads[r]:
            if not pr.live(w):
                continue
            for p in blocks:
                if p != r and w in pr.writes[p]:
                    d = pr.producer(r, w)
                    if d == 0 and ser[p] < ser[r]:
                        deps.append((p, r, 0))
                    elif d == -1:
                        deps.append((p, r, 1))
    war = []                           # (reader, writer, chunk distance): reader of chunk z - d must be over before the writer of chunk z
    for w, x in pr.buf.items():
        if not pr.live(w) or any(w in pr.writes[f] for f in pr.fetch):
            continue
        n = 2 if x.get("slot") == "chunk" else 1
        ws = [b for b in blocks if w in pr.writes[b]]
        for W in ws:
            for R in blocks:
                if w in pr.reads[R] and R != W:
                    d = pr.producer(R, w)
                    if d is None or d == "pre":
                        continue
                    # R of chunk z' reads version z' + d; the version before W's chunk z in the same slot is z - n: z' = z - n - d
                    war.append((R, W, n + d))

    def ok(t, a, b, need, order_ok):
        return t[a] + need <= t[b] if not order_ok else t[a] + need <= t[b] or (t[a] + need - 1 == t[b] and need == 0)

    def edge(t, p, r, dist, war_=False):
        tp, tr = t[p] - S * dist, t[r]
        ep, er = eng[p], eng[r]
        if ep == "vector" and er == "vector":
            return tp < tr or tp == tr and ser[p] < ser[r]
        if ep == "vector" and er == "matrix":
            return tp <= tr
        if ep == "matrix" and er == "vector":
            return tp + gap <= tr
        return tp < tr or tp == tr and ser[p] < ser[r]

    out, t, at = [], {}, {}
    choices = [(s, o) for o in (0, 1) for s in range(S)]

    def dfs(i):
        if i == len(blocks):
            used = {s for s, o in at.values()}
            if used == set(range(S)):
                out.append(dict(at))
            return
        b = blocks[i]
        for s, o in choices:
            t[b], at[b] = s - S * o, (s, o)
            good = all(edge(t, p, r, d) for p, r, d in deps if p in t and r in t and b in (p, r)) and \
                all(edge(t, R, W, d) for R, W, d in war if R in t and W in t and b in (R, W))
            if good:
                dfs(i + 1)
            del t[b], at[b]
    dfs(0)
    return out


def table(pr, S, at):
    st = [{"vector": [], "matrix": []} for _ in range(S)]
    for b in sorted(at, key=lambda b: (at[b][1], pr.order.index(b))):
        s, o = at[b]
        st[s][pr.engine[b]].append([b, o])
    return st


def steady(pr, S, G, form, st, prices):
    """µs of one chunk of one batch of full groups (coarse ranking)."""
    F = pr.m.FORM_PRICES
    V = [sum(prices[b] for b, _ in x["vector"]) for x in st]
    M = [pr.m.GROUP * sum(pr.matrix_us(b) for b, _ in x["matrix"]) for x in st]
    t = 0.0
    for s in range(S):
        for g in range(G):
            m = M[s - 1] if g == 0 else M[s]
            t += max(V[s], m) + F[form + "_step"]
    return t


def slack(pr, S, G, st, prices):
    """µs by which the matrix work of the tightest step is hidden behind the vector work beside it: plans with the same model time differ in how wrong a price may be"""
    V = [sum(prices[b] for b, _ in x["vector"]) for x in st]
    M = [pr.m.GROUP * sum(pr.matrix_us(b) for b, _ in x["matrix"]) for x in st]
    return min(V[s] - (M[s - 1] if g == 0 else M[s]) for s in range(S) for g in range(G))


def solve(path, tokens, top=5, max_stages=4, groups=(1, 2, 3), forms=("resident", "stepjob"), keep=300):
    pr = P.load(path)
    prices = pr.m.PRICES
    t0 = clock.time()
    cands = []
    seen = {}
    for S in range(1, max_stages + 1):
        for G in groups:
            if pr.footprint(G) + SLACK > CAPACITY:
                seen[f"S{S}G{G}"] = "does not fit on chip"
                continue
            tabs = space(pr, S, G)
            seen[f"S{S}G{G}"] = len(tabs)
            for at in tabs:
                st = table(pr, S, at)
                for f in forms:
                    cands.append((steady(pr, S, G, f, st, prices) / G, S, G, f, st))
    cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    search_s = clock.time() - t0
    out = []
    for T in tokens:
        best, checked, rejected = [], 0, 0
        timed = sorted(((pr.time(dict(stages=x[4], groups=x[2], form=x[3]), T), x[1], x[2], x[3], n) for n, x in enumerate(cands[:keep])))
        tie = lambda y: -round(slack(pr, y[1], y[2], cands[y[4]][4], prices), 3) if y[0] <= timed[0][0] * (1 + RESOLUTION) else float("inf")
        ranked = [cands[y[4]] for y in sorted(timed, key=lambda y: (tie(y), y))]
        for c in ranked:
            plan = dict(stages=c[4], groups=c[2], form=c[3])
            checked += 1
            err = [e for n in (1, 2, 3, 5) for e in pr.check(plan, n)]
            if err:
                rejected += 1
                continue
            best.append(dict(plan, us=round(pr.time(plan, T), 2), onchip_bytes=pr.footprint(c[2])))
            if len(best) >= top:
                break
        out.append(dict(tokens=T, best=best, checked=checked, rejected_by_full_check=rejected))
    return dict(status="model only, nothing built or measured", serial=str(path), tables=seen, candidates=len(cands), search_seconds=round(search_s, 2), results=out)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("serial")
    a.add_argument("--tokens", nargs="*", type=int)
    a.add_argument("--top", type=int, default=5)
    a.add_argument("--max-stages", type=int, default=4)
    a.add_argument("--groups", nargs="*", type=int, default=[1, 2, 3])
    a.add_argument("--forms", nargs="*", default=["resident", "stepjob"])
    a.add_argument("--out")
    x = a.parse_args()
    pr = P.load(x.serial)
    r = solve(x.serial, x.tokens or pr.m.SHAPES, x.top, x.max_stages, x.groups, x.forms)
    print("tables:", r["tables"], "candidates", r["candidates"], f"search {r['search_seconds']} s")
    for y in r["results"]:
        b = y["best"][0]
        print(f"T{y['tokens']}: {b['us']} us (model) G{b['groups']} {b['form']} S{len(b['stages'])}  checked {y['checked']} rejected {y['rejected_by_full_check']}")
        for s, z in enumerate(b["stages"]):
            print(f"   stage {s}: vector {z['vector']}  matrix-after {z['matrix']}")
    if x.out:
        Path(x.out).write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
