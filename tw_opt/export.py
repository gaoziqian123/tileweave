"""TilePipe's own schedule objects -> event graphs.  Nothing here names a kernel.

Engines: "main" (coordinator statements and fork-join vector blocks run on the same serial thread), "hmx" (one FIFO),
"dma" (the main thread's own queue, FIFO).  A worker that issues its own transfers drains its queue before it returns, so
it is one opaque node on the main thread.  No order is assumed between two engines: only a wait on the main thread gives one.
A nested loop drains every engine before it returns: in the parent's graph it is one `loop` node on the main thread.
"""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                     # repository root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tw import build, deps as deps_pass, params as params_pass, parse as parse_pass, schedule as schedule_pass, storage
from tw.ir import RULES, Fusion, Loop
from .graph import Graph

STAGE9 = ROOT / "data" / "stage9"                              # config.json and schedule.json of the generated kernels
KERNELS = ("gemm_prefill", "gemm_prefill_packed", "gemm_pack_weight", "gemm_decode", "fa_prefill", "fa_decode",
           "gdn_prefill", "gdn_decode", "kda_prefill", "mamba2_prefill", "dsa_indexer")


def load(kernel, config=None):
    """Passes 1-5 of tw.build.generate on the input and configuration that produced data/stage9."""
    config = copy.deepcopy(config) if config else json.loads((STAGE9 / kernel / "config.json").read_text())
    RULES.reset(config.get("off", ()))
    prog = parse_pass.parse(ROOT / "tw" / "examples_v1" / f"{kernel}.py")
    tensors = {k: ({"dtype": v} if isinstance(v, str) else v) for k, v in config.get("tensors", {}).items()}
    deps = deps_pass.analyze(prog, config["workers"]["name"], tensors)
    params = params_pass.Params(prog, config)
    schedules = schedule_pass.schedule(prog, deps, params)
    allocations = storage.plan(prog, deps, schedules)
    params.set_rings(deps.rings)
    capacity = params_pass.check(prog, deps, params, allocations)
    return dict(name=kernel, prog=prog, deps=deps, params=params, schedules=schedules, allocations=allocations, capacity=capacity)


def same_as_stage9(k):
    """The schedule rebuilt here is the one recorded with the generated kernel."""
    old = json.loads((STAGE9 / k["name"] / "schedule.json").read_text())
    describe = lambda e: dict(op=e.op, block=e.item.name, instance="c" + (f"+{e.lead}" if e.lead else "") + (f"{e.shift:+d}" if e.shift else ""))
    new = {(v or "<kernel body>"): [describe(e) for e in s.events] for v, s in k["schedules"].items()}
    return new == {v: s["steady_state"] for v, s in old.items()}


def engine_of(item):
    return {"hmx": "hmx", "hmx_thread": "hmx", "dma": "dma"}[item.kind.engine]


def shift_of(sched, e):
    return e.shift + (sched.lead[e.item.name][1] if e.lead else 0)


def carried_distance(k, loop):
    """Iterations between a write and the read of a value carried by `loop`: 1, or the step period of a step axis."""
    if loop.steps is None:
        return 1
    return -(-k["params"].value(loop.extent) // k["params"].size_value(loop.var))


def accesses(k, loop):
    """[(writer item, [(reader item, distance)], buffer)] for every on-chip buffer written by an item of this loop body.
    Region-aware: taken from the dependence pass, so two blocks touching disjoint parts are not related."""
    deps, items = k["deps"], loop.items
    out = []
    for w in items:
        for b in sorted(deps.written_by(w)):
            if b not in deps.buffers:
                continue
            readers = []
            for p, c, name, carried in deps.edges:
                if name != b or not deps_pass.covers(w, p):
                    continue
                r = next((x for x in items if deps_pass.covers(x, c)), None)
                if r is None or (r is w and not carried):
                    continue
                d = carried_distance(k, loop) if carried else 0
                if carried and r is w and isinstance(w, Loop):
                    continue            # carried inside the nested loop
                if (r, d) not in readers:
                    readers.append((r, d))
            out.append((w, readers, b))
    return out


def ring(k, loop, buffer):
    """Slots of a buffer along this loop; None: one instance used in place by the author's declaration."""
    b = k["deps"].buffers[buffer]
    if k["deps"].ring_loop(buffer) != loop.var:
        return None
    return b.slots


def is_zero(item):
    return getattr(item, "name", "").startswith("let:")


def event_graph(k, sched, slots=None, with_waits=True):
    """-> (graph, info).  with_waits: the waits exactly where TilePipe put them.  Otherwise they are left out and every
    dependence becomes a direct edge into the main-thread node that starts the dependent block (= a wait right before it)."""
    g, loop = Graph(f"{k['name']}:{sched.loop.var or 'body'}"), sched.loop
    main, start, job = [], {}, {}          # start[item] = (main node, shift)
    for e in sched.events:
        if isinstance(e.item, Fusion):
            n = g.node("+".join(f"{i.name}[c{s:+d}]" if s else i.name for i, s in e.item.parts), "main")
            main.append(n)
            for i, s in e.item.parts:
                start[i.name] = (n, s)
            continue
        s = shift_of(sched, e)
        label = f"{e.op} {e.item.name}" + (f"[c{s:+d}]" if s else "")
        if e.op == "run":
            n = g.node(label if not isinstance(e.item, Loop) else f"loop {e.item.var}", "main", is_zero(e.item))
            main.append(n)
            start[e.item.name] = (n, s)
        elif e.op == "submit":
            n = g.node(label, "main", True)
            main.append(n)
            start[e.item.name] = (n, s)
            job[e.item.name] = (g.node(e.item.name, engine_of(e.item)), s)
        elif with_waits:
            main.append(g.node(label, "main", True))
    g.chain(main, "main thread")
    for engine in ("hmx", "dma"):
        g.chain([job[e.item.name][0] for e in sched.events if e.op == "submit" and e.item.name in job and engine_of(e.item) == engine], f"{engine} queue")
    for name, (j, s) in job.items():
        g.edge(start[name][0], j, 0, "submit")
    if with_waits:
        at = 0
        for e in sched.events:
            if e.op == "wait" and e.item.name in job:
                j, s = job[e.item.name]
                g.edge(j, main[at], s - shift_of(sched, e), "wait")
            at += 1
    derived = []                           # (from node, to node, tokens, kind, buffer, same queue)

    def done(item):
        return job[item.name] if item.name in job else start[item.name]

    def link(p, x, d, kind, buffer):
        """x of instance i + d starts after p of instance i has ended."""
        if p.name not in start or x.name not in start:
            return
        (u, su), (v, sv) = done(p), start[x.name]
        if u == v and p is not x and su - sv + d == 0 and kind == "data":
            return                         # two parts of one fused dispatch, or of one statement: in order inside it
        same = p.name in job and x.name in job and engine_of(p) == engine_of(x)
        if same:
            v = job[x.name][0]
        derived.append((u, v, su - sv + d, kind, buffer, same))
    items = loop.items
    if sched.loop.mode != "root":
        for w, readers, b in accesses(k, loop):
            for r, d in readers:
                link(w, r, d, "data", b)
            n = ring(k, loop, b)
            carried = any(d for _, d in readers)
            n = (slots or {}).get(b, n if n is not None else 1)
            if carried and any(d > 1 for _, d in readers):
                continue                   # state of a step axis: one instance per period, its order is the data edge itself
            users = [(r, d) for r, d in readers if d == 0] + [(w, 0)]
            for r, d in users:
                if r is w and w.kind.sync and not isinstance(w, Loop):
                    continue               # write after write on the main thread: already in order
                link(r, w, n, "slot", b)
    if not with_waits:
        for u, v, d, kind, b, same in derived:
            g.edge(u, v, d, kind, b)
    return g, dict(main=main, start=start, job=job, derived=derived)


def waits_cover(g, derived):
    """Every data and reuse dependence follows from the waits that are in the kernel: shortest token path <= tokens."""
    adj = g.adjacency()
    missing = []
    import heapq
    for u, v, d, kind, b, _ in derived:
        dist, heap = {}, [(0, u)]
        for w, x, _k in adj[u]:
            heapq.heappush(heap, (x, w))
        heap = [(x, w) for w, x, _k in adj[u]]
        heapq.heapify(heap)
        while heap:
            x, n = heapq.heappop(heap)
            if n in dist:
                continue
            dist[n] = x
            for w, y, _k in adj[n]:
                if w not in dist:
                    heapq.heappush(heap, (x + y, w))
        if dist.get(v, 1 << 30) > d:
            missing.append((g.nodes[u][0], g.nodes[v][0], d, kind, b))
    return missing


def algorithm_graph(k, loop):
    """Blocks and true data dependences only: no engine order, no slots.  A violated cycle here is there for every schedule."""
    g, ids = Graph(f"{k['name']}:{loop.var}:algorithm"), {}
    for x in loop.items:
        ids[x.name] = g.node(x.name, "main" if x.kind.sync else engine_of(x), is_zero(x))
    for w, readers, b in accesses(k, loop):
        for r, d in readers:
            g.edge(ids[w.name], ids[r.name], d, "data", b)
    return g
