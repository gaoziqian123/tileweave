"""Fewest buffer slots for which the criterion holds.

fixed order : the main thread's order and the delays stay; every dependence is a direct edge (a wait right before the block
              that needs it).  Each violated cycle gives  sum(slots on it) + const >= engines on it ; the weighted minimum
              over all such cuts is found exactly by branch and bound, and cuts are added until no cycle is violated.
any order   : a lower bound.  On the cycle writer -> ... -> reader -> (reuse) -> writer all shifts cancel, its tokens are
              slots + carried distances, so slots >= engines on that dependence path, whatever the order and the delays are.
"""
import itertools
from . import export as X


def cover(weights, lower, cuts):
    """min sum w_b n_b, n_b >= lower_b, every cut ({b: coefficient}, rhs): exact, depth first."""
    names = sorted(weights)
    best = [None, None]

    def go(n):
        cost = sum(weights[b] * n[b] for b in names)
        if best[0] is not None and cost >= best[0]:
            return
        bad = next(((c, r) for c, r in cuts if sum(k * n[b] for b, k in c.items()) < r), None)
        if bad is None:
            best[0], best[1] = cost, dict(n)
            return
        for b in sorted(bad[0], key=lambda b: weights[b]):
            go({**n, b: n[b] + 1})
    go(dict(lower))
    return best[1]


def zero_token_cycle(g):
    """Edge ids of a cycle with no token, or None."""
    adj = [[] for _ in g.nodes]
    for k, (u, v, d, *_) in enumerate(g.edges):
        if d <= 0:
            adj[u].append((v, k))
    state, path = [0] * len(g.nodes), []

    def go(u):
        state[u] = 1
        for v, k in adj[u]:
            if state[v] == 1:
                path.append(k)
                cycle = [k]
                for q in reversed(path[:-1]):
                    if g.edges[cycle[0]][0] == v:
                        break
                    cycle.insert(0, q)
                return cycle
            if state[v] == 0:
                path.append(k)
                c = go(v)
                if c:
                    return c
                path.pop()
        state[u] = 2
        return None
    for u in range(len(g.nodes)):
        if state[u] == 0:
            c = go(u)
            if c:
                return c
    return None


def weights(k, loop):
    """{buffer: bytes of one slot} of the buffers that may have several instances along this loop: everything written in the
    body whose value is not carried to a later iteration.  -> (ring buffers today, buffers the author keeps in place)"""
    now, inplace = {}, {}
    carried = {b for _, readers, b in X.accesses(k, loop) if any(d for _, d in readers)}
    import math
    from tw.ir import DTYPE_BYTES
    for _, _, b in X.accesses(k, loop):
        buf, p = k["deps"].buffers[b], k["params"]
        if buf.storage != "vtcm":
            continue
        is_ring = k["deps"].ring_loop(b) == loop.var
        size = math.prod(p.dim(d) for a, d in enumerate(buf.dims) if buf.axes.get(a, ("",))[0] != "ring") * DTYPE_BYTES[buf.dtype]
        if not buf.declared and not is_ring:
            continue
        if b in carried:
            continue
        (now if is_ring else inplace)[b] = size
    return now, inplace


def fixed_order(k, sched, free):
    """-> dict(status, slots, cuts).  free: {buffer: bytes per slot}; every other buffer keeps its slots."""
    lower = {b: 1 for b in free}
    cuts = []
    for _ in range(500):
        n = cover(free, lower, cuts)
        g, info = X.event_graph(k, sched, slots=n, with_waits=False)
        bad = [e for e in g.edges if e[2] < 0]
        new = []
        for u, v, d, kind, b in bad:
            if kind != "slot" or b not in free:
                return dict(status="order not executable", detail=f"{kind} {b}")
            lower[b] = max(lower[b], n[b] - d)
        if bad:
            continue
        cycle = zero_token_cycle(g)
        rows = [cycle] if cycle else [p for *_, p in g.violations()]
        for path in rows:
            used = {g.nodes[g.edges[e][0]][1] for e in path if not g.nodes[g.edges[e][0]][2]}
            coef, const = {}, 0
            for e in path:
                u, v, d, kind, b = g.edges[e]
                const += d
                if kind == "slot" and b in free:
                    coef[b] = coef.get(b, 0) + 1
                    const -= n[b]
            need = max(len(used), 1) - const
            if not coef:
                return dict(status="no slot count helps in this order", cycle=g.describe((len(used) - const, const, len(used), path)))
            new.append((coef, need))
        if not new:
            return dict(status="minimum", slots=n, cuts=len(cuts))
        cuts += new
    raise RuntimeError("cut loop did not end")


def any_order_bound(k, loop, free):
    """{buffer: lower bound on its slots for every order and delay}."""
    g = X.algorithm_graph(k, loop)
    ids = {label: i for i, (label, *_ ) in enumerate(g.nodes)}
    adj = g.adjacency()
    out = {b: 1 for b in free}
    best = {}

    def longest(s, t):
        """max over walks s -> t of (engines - tokens); dependence graphs of one iteration are acyclic at distance 0."""
        seen, stack, top = set(), [(s, frozenset() if g.nodes[s][2] else frozenset([g.nodes[s][1]]), 0)], None
        while stack:
            u, m, d = stack.pop()
            if (u, m, d) in seen or d > 3:
                continue
            seen.add((u, m, d))
            if u == t:
                top = max(top or 0, len(m) - d)
            for v, w, _ in adj[u]:
                stack.append((v, m if g.nodes[v][2] else m | {g.nodes[v][1]}, d + w))
        return top
    for w, readers, b in X.accesses(k, loop):
        if b in free:
            for r, d in readers:
                key = (w.name, r.name)
                if key not in best:
                    best[key] = longest(ids[w.name], ids[r.name])
                if best[key]:
                    out[b] = max(out[b], best[key])
    return out
