"""Block size, order on every engine, delays and slots, chosen together.  Exact over a stated finite space, with a bound.

Problem  items (engine 0 = the serial main thread, others FIFO queues), dependences with distances, buffers with a writer,
         users and a slot limit; `options` are the block sizes, each with per-instance durations, bytes per slot and the number
         of times the pipelined loop is executed (it drains every time).
Decision one option; the cyclic order of the main thread's events (it fixes the order of every queue) and a delay per item;
         slots per buffer.  A wait sits right before the event that needs it.
Cost     offset + sum(count * makespan), makespan including the fill and drain of the pipeline, by exact simulation.

Bounds   engine e :  earliest start of any of its blocks + its whole work + shortest tail after any of its blocks
         path     :  longest dependence path
         buffer b :  with n slots at most n instances are alive at any time, so makespan >= sum of lifetimes / n
Search   options by bound; for each, only slot vectors that cannot be enlarged within the capacity (more slots never hurt);
         for each, every schedule, until the bound is met or the space is exhausted.
"""
import ctypes
import itertools
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

SRC = Path(__file__).with_name("sim.c")


def _library():
    out = Path(tempfile.gettempdir()) / f"tw_opt-{os.getuid()}" / f"sim-{int(SRC.stat().st_mtime)}.so"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}")
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(tmp), str(SRC), "-lm"], check=True)
        tmp.rename(out)
    lib = ctypes.CDLL(str(out))
    lib.best.restype = ctypes.c_long
    lib.run.restype = ctypes.c_double
    return lib


LIB = _library()
I = lambda a: np.ascontiguousarray(a, np.int32)
D = lambda a: np.ascontiguousarray(a, np.float64)
ip = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
dp_ = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


@dataclass
class Option:
    """One choice of block sizes.  phases: [(count, dur, sub)], arrays items x instances; dur < 0: absent."""
    label: object
    phases: list
    slot_bytes: list
    fixed_bytes: int = 0
    offset: float = 0.0


@dataclass
class Problem:
    names: list
    engine: list
    deps: list                 # (producer, consumer, distance, order_only)
    bufs: list                 # (name, writer, [users incl. the writer], max slots)
    options: list
    capacity: float
    max_lag: int = 2
    lag_box: list = None       # instead of max_lag: allowed delays per item, the first item written first with its only delay
    pins: list = field(default_factory=list)      # (a, b): b directly after a, same delay
    only: tuple = None         # one slot vector instead of a free choice
    space: tuple = None
    stats: dict = field(default_factory=dict)

    def __post_init__(self):
        self.eng = I(self.engine)
        self.dep = [I([d[k] for d in self.deps]) for k in range(4)]
        self.bw = I([b[1] for b in self.bufs])
        self.bs = I(np.cumsum([0] + [len(b[2]) for b in self.bufs]))
        self.bu = I([u for b in self.bufs for u in b[2]])


def groups(p):
    """Chains of pinned items (b directly after a), item 0 first; unpinned items are chains of one."""
    after, inner = dict(p.pins), {b for _, b in p.pins}
    assert len(after) == len(inner) == len(p.pins) and 0 not in inner, "pins must form chains and item 0 must start one"
    out = []
    for x in range(len(p.names)):
        if x not in inner:
            c = [x]
            while c[-1] in after:
                c.append(after[c[-1]])
            out.append(c)
    assert sum(map(len, out)) == len(p.names), "cyclic pins"
    return out


def schedules(p):
    """All schedules legal for every trip count: (orders, delays, slots each needs).  Rotations of one another are merged:
    the first item is written first with delay max_lag + 1, the others relative to it (an item moved from before it to the end
    of the body counts one less, so relative delays go from -max_lag - 1 to max_lag).
    Only those that can be written with delays 0 .. max_lag are kept."""
    if p.space is not None:
        return p.space
    n, L = len(p.names), p.max_lag
    chains = groups(p)
    if p.lag_box is not None:
        # one delay per chain of pinned items (the pins ask for equal delays), then spread over its items
        box = [sorted(set.intersection(*(set(p.lag_box[x]) for x in c))) for c in chains]
        g = np.array(list(itertools.product(*box)), np.int16).reshape(-1, len(chains))
        lags = np.zeros((len(g), n), np.int16)
        for k, c in enumerate(chains):
            lags[:, c] = g[:, [k]]
        lags = lags[np.lexsort(lags.T[::-1])]
    else:
        lags = np.array(list(itertools.product(range(2 * L + 2), repeat=n - 1)), np.int16).reshape(-1, n - 1)
        lags = np.concatenate([np.full((len(lags), 1), L + 1, np.int16), lags], 1)
    S, G, N = [], [], []
    smax = np.array([b[3] for b in p.bufs], np.int32)
    for seq in sorted(sum(r, chains[0]) for r in itertools.permutations(chains[1:])):
        pos = {x: k for k, x in enumerate(seq)}
        ok = np.ones(len(lags), bool)
        for a, x, d, _ in p.deps:
            gap = lags[:, x] - lags[:, a] + d
            ok &= gap >= (0 if pos[a] < pos[x] else 1)
        # writable with delays in 0..L: some rotation (the first r items moved to the end, their delay one less)
        fit = np.full(len(lags), p.lag_box is not None)
        for r in range(n if p.lag_box is None else 0):
            g = lags.copy()
            for x in seq[:r]:
                g[:, x] -= 1
            fit |= g.max(1) - g.min(1) <= L
        ok &= fit
        if not ok.any():
            continue
        g = lags[ok].astype(np.int32)
        need = np.ones((len(g), len(p.bufs)), np.int32)
        for b, (_, w, users, _m) in enumerate(p.bufs):
            for u in users:
                need[:, b] = np.maximum(need[:, b], g[:, u] - g[:, w] + (0 if pos[u] < pos[w] else 1))
        keep = (need <= smax).all(1) if len(p.bufs) else np.ones(len(g), bool)
        g, need = g[keep], need[keep]
        g = g - g.min(1, keepdims=True)
        S.append(np.tile(np.array(seq, np.int32), (len(g), 1)))
        G.append(g)
        N.append(need)
    cat = lambda a, w: np.concatenate(a) if a else np.zeros((0, w), np.int32)
    p.space = cat(S, n), cat(G, n), cat(N, len(p.bufs))
    # schedules that need few slots and little delay first: they tend to have the shortest fill and drain
    o = np.lexsort((p.space[1].sum(1), p.space[2].sum(1)))
    p.space = tuple(I(a[o]) for a in p.space)
    return p.space


def simulate(p, dur, sub, seq, lag, slots):
    """Makespan of one execution of the loop."""
    n, N = dur.shape
    s = [I(x) for x in (seq, lag, slots)]
    dur, sub = D(dur), D(sub)
    return LIB.run(n, ip(p.eng), N, dp_(dur), dp_(sub), len(p.deps), *(ip(d) for d in p.dep), len(p.bufs), ip(p.bw), ip(p.bs),
                   ip(p.bu), ip(s[2]), ip(s[0]), ip(s[1]), ctypes.c_double(np.inf), None)


def main_work(p, dur, sub):
    here = dur >= 0
    return float((sub * here).sum() + sum(np.where(here[x], dur[x], 0).sum() for x in range(len(p.names)) if p.engine[x] == 0))


def _hop(p, a, x, dur, sub):
    """Least time from the end of block a to the end of a block x that needs it.  In one queue x is submitted while a runs, so
    its submit time is not on the path; otherwise the main thread waits for a first."""
    return dur[x] if p.engine[a] and p.engine[a] == p.engine[x] else dur[x] + sub[x]


def paths(p, dur, sub):
    """head: least time from 0 to the start of the block itself (its submit done); tail: least time after its end."""
    n, N = dur.shape
    here = dur >= 0
    head, tail = np.where(here, sub, 0.0), np.zeros((n, N))
    data = [(a, x, d) for a, x, d, o in p.deps if not o and d < N]
    for _ in range(n * N + 2):
        changed = False
        for a, x, d in data:
            src, dst = slice(0, N - d), slice(d, N)
            both = here[a, src] & here[x, dst]
            hop = _hop(p, a, x, dur, sub)[dst]
            new = np.where(both, head[a, src] + dur[a, src] + hop - dur[x, dst], 0)
            if (new > head[x, dst] + 1e-12).any():
                head[x, dst] = np.maximum(head[x, dst], new)
                changed = True
            new = np.where(both, tail[x, dst] + hop, 0)
            if (new > tail[a, src] + 1e-12).any():
                tail[a, src] = np.maximum(tail[a, src], new)
                changed = True
        if not changed:
            return head, tail, here
    raise ValueError("cyclic dependences")


def longest_between(p, dur, sub, w, r):
    """Per instance i: least time from the moment w(i) may start until r(i) has ended, along same-instance dependences.
    A user in w's own queue holds the slot only from the start of w's job, any other one from the submit."""
    n, N = dur.shape
    here = dur >= 0
    own = p.engine[w] and p.engine[w] == p.engine[r]
    far = np.full((n, N), -np.inf)
    far[w] = np.where(here[w], dur[w] + (0 if own else sub[w]), -np.inf)
    for _ in range(n):
        for a, x, d, o in p.deps:
            if d == 0 and not o:
                far[x] = np.maximum(far[x], np.where(here[a] & here[x], far[a] + _hop(p, a, x, dur, sub), -np.inf))
    return np.where(here[r] & np.isfinite(far[r]), far[r], 0)


def phase_bounds(p, dur, sub):
    """(bound free of slots, {what: value}, lifetimes per buffer)."""
    head, tail, here = paths(p, dur, sub)
    out = {}
    if here.any():
        out["path"] = float((head + dur + tail)[here].max())
    for e in sorted(set(p.engine)):
        rows = [x for x in range(len(p.names)) if p.engine[x] == e and here[x].any()]
        if e == 0:      # submits take main-thread time too
            rows = [x for x in range(len(p.names)) if here[x].any() and (p.engine[x] == 0 or (sub[x][here[x]] > 0).any())]
            work = main_work(p, dur, sub)
            first = [(head[x] - sub[x])[here[x]].min() for x in rows]
            # head of a block behind one in its own queue does not say when its submit may start: no claim for those
            first = [0.0 if any(p.engine[a] and p.engine[a] == p.engine[x] for a, y, _, o in p.deps if y == x and not o) else f for f, x in zip(first, rows)]
            last = [(tail[x] + (dur[x] if p.engine[x] else 0))[here[x]].min() for x in rows]
        else:
            work = float(sum(dur[x][here[x]].sum() for x in rows))
            first = [head[x][here[x]].min() for x in rows]
            last = [tail[x][here[x]].min() for x in rows]
        out[f"engine {e}"] = float(work + (min(first) if first else 0) + (min(last) if last else 0))
    life = [max(float(longest_between(p, dur, sub, w, u).sum()) for u in users) for _, w, users, _m in p.bufs]
    return max(out.values(), default=0.0), out, life


def slot_vectors(p, o):
    """Slot vectors within capacity that cannot take one more slot."""
    room = p.capacity - o.fixed_bytes - sum(o.slot_bytes)
    if p.only is not None:
        return [tuple(p.only)] if sum((n - 1) * b for n, b in zip(p.only, o.slot_bytes)) <= room + 1e-9 else []
    if room < -1e-9:
        return []
    tops, out = [b[3] for b in p.bufs], []
    by = o.slot_bytes

    def go(b, left, n):
        if b == len(by):
            if all(n[k] == tops[k] or by[k] > left + 1e-9 for k in range(b)):
                out.append(tuple(n))
            return
        for s in range(1, tops[b] + 1):
            extra = (s - 1) * by[b]
            if extra > left + 1e-9:
                break
            go(b + 1, left - extra, n + [s])
    go(0, room, [])
    return out


def solve(p, tol=1e-9, options=None, bound_only=False, start=np.inf):
    """-> dict(value, option, order, lag, slots, bound, gap, certificate, stats)."""
    cand, st = [], dict(options=0, no_room=0, pruned_options=0, slot_vectors=0, pruned_vectors=0, schedules_run=0)
    for o in (options if options is not None else p.options):
        st["options"] += 1
        vecs = slot_vectors(p, o)
        if not vecs:
            st["no_room"] += 1
            continue
        ph = [(c, *phase_bounds(p, d, s)) for c, d, s in o.phases]
        free = o.offset + sum(c * b for c, b, *_ in ph)
        rows = []
        for v in vecs:
            lb = o.offset + sum(c * max([b] + [l / n for l, n in zip(life, v)]) for c, b, _, life in ph)
            rows.append((lb, v))
        rows.sort()
        cand.append((rows[0][0], free, len(cand), o, rows))
    if not cand:
        return dict(value=np.inf, status="infeasible", stats=st)
    cand.sort(key=lambda c: c[:3])
    bound = cand[0][0]
    if bound_only:
        return dict(bound=bound, option=cand[0][3].label, stats=st)
    S, G, N = schedules(p)
    st["schedule_space"] = len(S)
    inc, val, open_ = None, float(start), np.inf      # open_: least bound among the parts that were not searched to the end
    ran = ctypes.c_long(0)
    for lb, free, _, o, rows in cand:
        if lb >= val * (1 - tol):
            st["pruned_options"] += 1
            open_ = min(open_, lb)
            continue
        P = len(o.phases)
        Ns = I([d.shape[1] for _, d, _ in o.phases])
        cnt = D([c for c, *_ in o.phases])
        dur, sub = D(np.concatenate([d.ravel() for _, d, _ in o.phases])), D(np.concatenate([s.ravel() for _, _, s in o.phases]))
        rest = D([main_work(p, d, s) for _, d, s in o.phases])
        for vlb, v in rows:
            if vlb >= val * (1 - tol):
                st["pruned_vectors"] += 1
                open_ = min(open_, vlb)
                continue
            st["slot_vectors"] += 1
            best = ctypes.c_double(val - o.offset)
            at = LIB.best(ctypes.c_long(len(S)), len(p.names), ip(p.eng), P, ip(Ns), dp_(cnt), dp_(dur), dp_(sub), dp_(rest), len(p.deps),
                          *(ip(d) for d in p.dep), len(p.bufs), ip(p.bw), ip(p.bs), ip(p.bu), ip(I(v)), ip(S), ip(G), ip(N),
                          ctypes.byref(best), ctypes.c_double(vlb * (1 + tol) - o.offset), ctypes.byref(ran))
            if at >= 0 and best.value + o.offset <= vlb * (1 + tol) + 1e-12:
                open_ = min(open_, vlb)
            if at >= 0:
                val = best.value + o.offset
                inc = dict(option=o.label, order=[p.names[x] for x in S[at]], lag={p.names[x]: int(G[at][x]) for x in range(len(p.names))},
                           slots={b[0]: int(n) for b, n in zip(p.bufs, v)}, needed_slots={b[0]: int(n) for b, n in zip(p.bufs, N[at])},
                           option_bound=float(free), vector_bound=float(vlb), seq=S[at].tolist(), lags=G[at].tolist(), vector=list(v))
    st["schedules_run"] = ran.value
    if inc is None:
        return dict(value=np.inf, status="no schedule" if np.isinf(start) else "start not improved", bound=float(bound), open=float(min(open_, np.inf)), stats=st)
    gap = val / bound - 1 if bound else 0.0
    proven = max(bound, min(val, open_))            # nothing in the space is faster than this
    left = val / proven - 1 if proven else 0.0
    return dict(value=float(val), bound=float(bound), gap_to_bound=float(gap), open=float(open_), proven=float(proven), open_gap=float(left), **inc, stats=st,
                certificate="bound met" if gap <= 1e-9 else "space exhausted" if left <= 1e-9 else "gap open")


def fewest_slots(p, o, order, lags, need, value):
    """Least on-chip bytes (then least slots) with which this order still runs in `value`, for these durations."""
    best = None
    for v in itertools.product(*(range(n, b[3] + 1) for n, b in zip(need, p.bufs))):
        size = (sum(a * b for a, b in zip(v, o.slot_bytes)), sum(v))
        if size[0] + o.fixed_bytes > p.capacity or (best and size >= best[0]):
            continue
        if o.offset + sum(c * simulate(p, d, s, order, lags, v) for c, d, s in o.phases) <= value * (1 + 1e-9):
            best = (size, v)
    return {b[0]: n for b, n in zip(p.bufs, best[1])}, best[0][0]
