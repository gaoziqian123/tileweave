"""Whole kernel as TilePipe scheduled it, executed with the runtime's rules, and a lower bound for any schedule of its blocks.
Durations: {block name: array of samples}; coordinator lets, submits and waits take no time."""
import numpy as np
from tw import deps as deps_pass
from tw.ir import Fusion, Loop
from . import export as X


def blocks(k):
    """Blocks that can take time."""
    out = []
    for i in k["prog"].insts:
        if not X.is_zero(i):
            out.append(i.name)
    return out


def execute(k, dur):
    """-> (makespan, work per engine)."""
    zero = 0.0 * next(iter(dur.values()))
    st = dict(t=zero, hmx=zero, dma=zero)
    work = dict(main=zero, hmx=zero, dma=zero)

    def loop_run(loop):
        s = k["schedules"][loop.var]
        if s.condition is not None and not X.carried_distance(k, loop) > s.condition[1]:
            s = s.alternative
        trips = 1 if loop.mode == "root" else k["params"].trips(loop)
        steps = [(e.op, p, sh) for e in s.events for p, sh in (e.item.parts if isinstance(e.item, Fusion) else [(e.item, X.shift_of(s, e))])]
        shifts = [x[2] for x in steps]
        end = {}
        for c in range(-max(shifts + [0]), trips - min(shifts + [0])):
            for op, x, sh in steps:
                i = c + sh
                if not 0 <= i < trips:
                    continue
                if isinstance(x, Loop):
                    loop_run(x)
                elif op == "run":
                    if not X.is_zero(x):
                        st["t"] = st["t"] + dur[x.name]
                        work["main"] = work["main"] + dur[x.name]
                elif op == "submit":
                    e = X.engine_of(x)
                    st[e] = np.maximum(st[e], st["t"]) + dur[x.name]
                    work[e] = work[e] + dur[x.name]
                    end[x.name, i] = st[e]
                else:
                    st["t"] = np.maximum(st["t"], end[x.name, i])
    loop_run(k["prog"].root)
    return np.maximum(st["t"], np.maximum(st["hmx"], st["dma"])), work


def dependence_path(k, dur):
    """Longest chain of true dependences over the whole kernel (serial order of the source, unlimited engines and slots)."""
    edges, zero = {}, 0.0 * next(iter(dur.values()))
    for p, c, b, carried in k["deps"].edges:
        edges.setdefault(c, set()).add((p, carried))
    history, where, top = {}, {}, [zero]

    def find(p, c, carried):
        common = [a for a, b in zip(p.loop.chain(), c.loop.chain()) if a is b]
        want = {l.var: where[l.var] for l in common}
        if carried:
            if not common:
                return None
            l = common[-1]
            a, i = want[l.var]
            want[l.var] = (a, i - X.carried_distance(k, l))
        for at, f in reversed(history.get(p, [])[-400:]):
            if all(at[v] == w for v, w in want.items()):
                return f
        return None

    def go(loop):
        trips = 1 if loop.mode == "root" else k["params"].trips(loop)
        act = object()
        for i in range(trips):
            if loop.mode != "root":
                where[loop.var] = (act, i)
            for x in loop.items:
                if isinstance(x, Loop):
                    go(x)
                    continue
                s = zero
                for p, carried in edges.get(x, ()):
                    f = find(p, x, carried)
                    if f is not None:
                        s = np.maximum(s, f)
                f = s + (zero if X.is_zero(x) else dur[x.name])
                history.setdefault(x, []).append((dict((l.var, where[l.var]) for l in x.loop.chain()), f))
                top[0] = np.maximum(top[0], f)
    go(k["prog"].root)
    return top[0]
