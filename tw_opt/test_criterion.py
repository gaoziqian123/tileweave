"""The criterion and its limits, each on the smallest example, plus random checks.  usage: python -m tw_opt.test_criterion OUT.json"""
import json
import random
import sys
from fractions import Fraction as Fr
import numpy as np
from .graph import Graph
from . import joint as J


def ratio(g, t):
    return max(Fr(sum(t[n] for n in c), k) for c, k in g.cycles())


def graph(blocks, deps, reuse):
    """blocks [(name, engine, beat)], one chain per engine in the given order; data u -> v with distance d: k_v - k_u + d tokens;
    reuse (reader c, writer p, n slots): n - (k_c - k_p) tokens."""
    g, ids, beat = Graph("x"), {}, {}
    for n, e, k in blocks:
        ids[n], beat[n] = g.node(n, e), k
    for e in {e for _, e, _ in blocks}:
        g.chain([ids[n] for n, f, _ in blocks if f == e])
    for u, v, d in deps:
        g.edge(ids[u], ids[v], beat[v] - beat[u] + d, "data")
    for c, p, n in reuse:
        g.edge(ids[c], ids[p], n - (beat[c] - beat[p]), "slot")
    return g, ids


def held_buffer():
    """P(e1) -> Q(e3) -> C(e2); C also reads P's output: two slots are not enough although the buffer has one writer and two readers."""
    out = {}
    for n in (2, 3):
        g, _ = graph([("P", "e1", 0), ("Q", "e3", 1), ("C", "e2", 2)], [("P", "Q", 0), ("Q", "C", 0), ("P", "C", 0)], [("C", "P", n), ("Q", "P", n)])
        out[f"{n} slots"] = dict(criterion=g.criterion(), period=str(ratio(g, [1, 1, 1])), load=1)
    return out


def wait_on_main():
    """V is unrelated to D -> M.  Engines alone: every cycle is fine.  On the runtime the wait for D sits on the main thread in
    front of V, so D and V alternate; moving that wait one iteration later repairs it."""
    g = Graph("engines only")
    v, d, m = g.node("V", "main"), g.node("D", "dma"), g.node("M", "hmx")
    for x in (v, d, m):
        g.edge(x, x, 1, "chain")
    g.edge(d, m, 0, "data")
    g.edge(m, d, 2, "slot")
    out = dict(engines_only=dict(criterion=g.criterion(), period=str(ratio(g, [1, 1, 0]))))
    for late in (0, 1):
        h = Graph("runtime")
        v, d, m = h.node("V", "main"), h.node("D", "dma"), h.node("M", "hmx")
        sd, wd, sm = (h.node(x, "main", True) for x in ("submit D", "wait D", "submit M"))
        h.chain([sd, wd, sm, v] if not late else [wd, sm, sd, v])
        for x in (d, m):
            h.edge(x, x, 1, "chain")
        h.edge(sd, d, 0, "submit")
        h.edge(sm, m, 0, "submit")
        h.edge(d, wd, late, "wait")
        h.edge(m, sd, 2 - late, "slot")
        out["wait in the same iteration" if not late else "wait one iteration later"] = dict(criterion=h.criterion(), period=str(ratio(h, [1, 1, 0, 0, 0, 0])), load=1)
    return out


def submit_costs():
    """One transfer, one slot: wait for it, submit the next.  With a free submit the queue is never idle; if a submit takes 1 and
    the transfer 4, the period is 5, above both loads."""
    g = Graph("x")
    d, s = g.node("D", "dma"), g.node("submit D", "main", True)
    g.chain([s])
    g.edge(d, d, 1, "chain")
    g.edge(s, d, 0, "submit")
    g.edge(d, s, 1, "slot")
    return dict(free=dict(criterion=g.violations() == [], period=str(ratio(g, [4, 0]))), costs=dict(criterion=g.violations(submits_cost=True) == [], period=str(ratio(g, [4, 1])), load=4))


def changing_durations():
    """A (main) -> B (queue), criterion met.  Same work in both engines, but not in the same iterations: bursts of three."""
    out, N = {}, 240
    a = np.array([1, 1, 1, 0, 0, 0] * (N // 6), float)
    for n in (2, 3, 4, 5):
        p = J.Problem(["A", "B"], [0, 1], [(0, 1, 0, 0)], [("b", 0, [1, 0], n)], [], 0)
        t = J.simulate(p, np.array([a, 1 - a]), np.zeros((2, N)), [0, 1], [0, 0], [n])
        out[f"{n} slots"] = round(t / (N / 2), 3)
    return dict(makespan_over_busiest_engine=out, note="criterion holds from 2 slots on; it speaks about durations that repeat every iteration")


def outer_drain():
    """Three stages, inner loop of N, executed R times with a drain each time: the fill is paid R times."""
    out = {}
    for N, R in ((30, 1), (3, 10)):
        p = J.Problem(["D", "M", "V"], [2, 1, 0], [(0, 1, 0, 0), (1, 2, 0, 0)], [("a", 0, [1, 0], 3), ("b", 1, [2, 1], 3)], [], 0)
        t = R * J.simulate(p, np.ones((3, N)), np.zeros((3, N)), [0, 1, 2], [0, 1, 2], [3, 3])
        out[f"N={N}, repeated {R}x"] = dict(time=t, busiest_engine=N * R, bound_of_proposition_2=R * (N + 2))
    return out


def fallback(count=4000):
    """Every engine change crosses a beat, slots = beat difference + 1 (no carried dependences): criterion always holds, also with
    the main thread doing the submits, and N rounds end within (N + K - 1) * load."""
    R, bad, late, n_ = random.Random(3), 0, 0, 0
    more = 0
    for _ in range(count):
        n = R.randint(2, 6)
        eng = [R.randrange(3) for _ in range(n)]
        dep = [(a, b) for a in range(n) for b in range(a + 1, n) if R.random() < .45]
        k = [0] * n
        for b in range(n):
            for a, c in dep:
                if c == b:
                    k[b] = max(k[b], k[a] + (eng[a] != eng[b]))
        order = sorted([x for x in range(n) if eng[x]], key=lambda x: (-k[x], x)) + [x for x in range(n) if not eng[x]]
        bufs, slots = [], []
        for w in range(n):
            rd = [b for a, b in dep if a == w]
            if rd:
                slots.append(max(k[b] for b in rd) - k[w] + 1)
                bufs.append((f"b{w}", w, rd + [w], slots[-1]))
        g = Graph("f")
        job, main = {}, {}
        for x in order:
            main[x] = g.node(("submit " if eng[x] else "") + str(x), "main", bool(eng[x]))
        for x in order:
            job[x] = g.node(str(x), f"q{eng[x]}") if eng[x] else main[x]
            if eng[x]:
                g.edge(main[x], job[x], 0, "submit")
        g.chain([main[x] for x in order])
        for e in (1, 2):
            g.chain([job[x] for x in order if eng[x] == e])
        link = lambda a, b, t, kind: g.edge(job[a], job[b] if eng[a] and eng[a] == eng[b] else main[b], t, kind)
        for a, b in dep:
            link(a, b, k[b] - k[a], "data")
        for (name, w, users, _), s in zip(bufs, slots):
            for u in users:
                if u != w:
                    link(u, w, s - (k[u] - k[w]), "slot")
        n_ += 1
        bad += not g.criterion()
        N, t = R.randint(1, 12), [float(R.randint(0, 9)) for _ in range(n)]
        load = max(sum(x for x, e in zip(t, eng) if e == q) for q in range(3))
        p = J.Problem([str(x) for x in range(n)], eng, [(a, b, 0, 0) for a, b in dep], bufs, [], 0)
        m = J.simulate(p, np.array([[x] * N for x in t]), np.zeros((n, N)), order, k, slots or [1]) if bufs else 0
        late += m > (N + max(k)) * load + 1e-9
    return dict(instances=n_, criterion_fails=bad, makespan_above_proposition_2=late)


def tokens():
    """The exported graphs label edges with beats: data k_v - k_u + distance, reuse n - (k_reader - k_writer)."""
    from . import export as X
    n = bad = 0
    for name in X.KERNELS:
        k = X.load(name)
        for s in k["schedules"].values():
            if s.loop.mode == "root":
                continue
            g, info = X.event_graph(k, s)
            beat = {x: -sh for x, (_, sh) in info["start"].items()}
            node = {}
            for x, (u, _) in list(info["start"].items()) + list(info["job"].items()):
                node.setdefault(u, []).append(x)
            for w, readers, b in X.accesses(k, s.loop):
                for r, d in readers:
                    if w.name in beat and r.name in beat and beat[r.name] - beat[w.name] + d < 0:
                        bad += 1
            for u, v, t, kind, b, _ in info["derived"]:
                n += 1
                slots = X.ring(k, s.loop, b) or 1
                want = {beat[y] - beat[x] + d for x in node[u] for y in node[v] for d in (0, 1, X.carried_distance(k, s.loop))} if kind == "data" else \
                       {slots - (beat[x] - beat[y]) for x in node[u] for y in node[v]}
                bad += t not in want
    return dict(edges=n, not_matching=bad)


if __name__ == "__main__":
    r = dict(held_buffer=held_buffer(), wait_on_main_thread=wait_on_main(), submit_costs=submit_costs(), changing_durations=changing_durations(),
             outer_drain=outer_drain(), fallback_construction=fallback(), edge_tokens=tokens())
    open(sys.argv[1], "w").write(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
