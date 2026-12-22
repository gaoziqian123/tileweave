"""Two ways to select tunables with a fitted model (pipeline.py):
  enumerate_topk : every legal point, predicted, sorted;
  bnb_topk       : best-first branch and bound over boxes of the ordered tunables (each with more than 2 values), one tree per
                   combination of the switches.  The model itself is the objective; there is no separate formulation.

Lower bound of a box [lo, hi]:   relaxed steady cost at the hi corner + relaxed lead-in cost, with
  * ceilings dropped (ceildiv(a, b) >= a / b) and T/tile iterations of full tiles instead of full + tail classes
    (a per-iteration cost a + b*extent with a, b >= 0, or a max of such costs, summed over tiles that add up to T, is at least
    T/tile times the cost of a full tile);
  * total work does not depend on the tile and per-iteration overheads fall with it, so the relaxed steady cost is
    non-increasing in every block size: its minimum over the box is the hi corner;
  * the lead-in term (one iteration's sum minus its max, once per pipeline execution) is non-negative and is left out.
Memory: bytes are non-decreasing in block sizes, so a box whose lo corner does not fit is empty, and hi is tightened to the
largest value that fits with the other tunables at lo.  Step-valued derived quantities listed in `relax_min` of the description
are replaced by their cheapest value.  check_bound() tests bound <= exact on every legal point of a shape.
"""
import heapq, itertools, time
import numpy as np
from . import pipeline as P


def enumerate_legal(d, shape):
    dom = d.domain(shape); names = list(dom)
    pts = [dict(zip(names, v)) for v in itertools.product(*dom.values())]
    return [t for t in pts if d.legal(shape, t)[0]], len(pts)

def enumerate_topk(d, th, shape, k=3, ctx=None):
    t0 = time.perf_counter(); cand, n = enumerate_legal(d, shape); t1 = time.perf_counter()
    v = [P.predict_rows(d.rows(shape, {**t, **(ctx or {})}), th) for t in cand]
    o = sorted(range(len(cand)), key=lambda i: (v[i], tuple(cand[i].values())))
    return [(cand[i], v[i]) for i in o[:k]], dict(space=n, legal=len(cand), evaluated=len(cand), seconds=time.perf_counter() - t0, legality_seconds=t1 - t0), cand, v

def lower_bound(d, th, shape, hi, ctx=None):
    alts = d.raw.get("relax_min", {}); best = np.inf
    for combo in itertools.product(*alts.values()):
        # an alternative may be an expression over the scope
        s = d.scope(shape, {**hi, **(ctx or {})}, relaxed=True)
        ov = {k: eval(str(e), P.RELAX, s) for k, e in zip(alts, combo)}
        best = min(best, P.predict_rows(d.rows(shape, {**hi, **(ctx or {})}, relaxed=True, override=ov, parts="steady"), th))
    return best

def bnb_topk(d, th, shape, k=3, ctx=None, tol=0.0):
    t0 = time.perf_counter(); dom = d.domain(shape)
    big = [n for n, v in dom.items() if len(v) > 2]; sw = [n for n in dom if n not in big]
    heap, inc, st, uid = [], [], dict(bounds=0, evaluated=0, pruned_memory=0, pruned_bound=0), itertools.count()
    worst = lambda: inc[-1][0] if len(inc) == k else np.inf
    at = lambda s, idx: {**{n: dom[n][i] for n, i in zip(big, idx)}, **s}
    def push(s, lo, hi):
        fits = lambda idx: d.onchip(shape, at(s, idx)) <= d.limit
        if not fits(lo): st["pruned_memory"] += 1; return
        hi = list(hi)
        for j in range(len(big)):                                       # tighten hi by bisection on the memory limit
            a, b = lo[j], hi[j]
            while a < b:
                m = (a + b + 1) // 2; a, b = (m, b) if fits([m if i == j else lo[i] for i in range(len(big))]) else (a, m - 1)
            hi[j] = a
        st["bounds"] += 1; lb = lower_bound(d, th, shape, at(s, hi), ctx)
        if lb > worst() * (1 - tol): st["pruned_bound"] += 1; return
        heapq.heappush(heap, (lb, next(uid), s, tuple(lo), tuple(hi)))
    for c in itertools.product(*(dom[n] for n in sw)): push(dict(zip(sw, c)), [0] * len(big), [len(dom[n]) - 1 for n in big])
    while heap:
        lb, _, s, lo, hi = heapq.heappop(heap)
        if lb > worst() * (1 - tol): st["pruned_bound"] += 1 + len(heap); break
        size = np.prod([h - l + 1 for l, h in zip(lo, hi)])
        if size <= 4:
            for idx in itertools.product(*(range(l, h + 1) for l, h in zip(lo, hi))):
                t = {n: at(s, idx)[n] for n in dom}
                if not d.legal(shape, t)[0]: continue
                st["evaluated"] += 1; v = P.predict_rows(d.rows(shape, {**t, **(ctx or {})}), th)
                inc.append((v, tuple(t.values()), t)); inc.sort(key=lambda x: x[:2]); del inc[k:]
            continue
        j = max(range(len(big)), key=lambda i: (dom[big[i]][hi[i]] / dom[big[i]][lo[i]], hi[i] - lo[i])); m = (lo[j] + hi[j]) // 2
        push(s, lo, [m if i == j else h for i, h in enumerate(hi)]); push(s, [m + 1 if i == j else l for i, l in enumerate(lo)], hi)
    st["seconds"] = time.perf_counter() - t0
    return [(t, v) for v, _, t in inc], st

def check_bound(d, th, shape, cand, vals, ctx=None):
    """max over legal points of bound / exact - 1 (must be <= 0): the bound of the one-point box."""
    return max(lower_bound(d, th, shape, t, ctx) / v - 1 for t, v in zip(cand, vals))
