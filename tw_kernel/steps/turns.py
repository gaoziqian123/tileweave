"""The order of the steps of a ring program whose items use two engines (queue_generate.py): the vector threads with the calling thread, and the queue of the matrix engine.

An item is a chain of steps in serial order.  One turn of the generated loop runs every step once, each for the item `turn + shift`: a step with shift 1 works ahead,
one with shift -1 behind, so that the matrix engine and the DMA work for one item while the threads work for another one.
  order    [(node, shift)]: the nodes of a turn; a node is one matrix step, or vector steps that follow each other and pass values on
  slots    {buffer: copies}: item u uses copy u % slots (state buffers, updated in place: turn of the outer loop % slots); the least number that is right, or a wider one
  waits    {step: [(matrix step, r)]}: the step waits for that product of item u + r first
simulate() runs an order for a number of items and refuses it when a step finds another item's value in a buffer; a product is taken to read and to write its buffers
at any time between its start and the wait for it, so whoever touches one of them in between gets a wait.  Its clock is an event model of the thread, the DMA queue and the
queue of the matrix engine.  solve() tries every order with shifts -1, 0, 1 and takes the fastest; orders within RESOLUTION of it tie and the smallest footprint wins.
No block name, operator or shape appears here."""
import itertools

RESOLUTION = 0.005
SHIFTS = (0, 1, -1)
MOST = 3                              # copies of a buffer


class Wrong(Exception):
    """buffer: the one that needs more copies, or None: the order itself is not possible"""
    def __init__(s, why, buffer=None):
        super().__init__(why)
        s.buffer = buffer


def nodes_of(steps):
    """[[step numbers]] in serial order"""
    out = []
    for k, x in enumerate(steps):
        last = steps[out[-1][-1]] if out else None
        made = {b for q in out[-1] for b in steps[q]["writes"]} if out else set()
        if last and x["engine"] == last["engine"] == "cpu" and x["when"] == last["when"] and made & {b for b, _ in x["reads"]}:
            out[-1].append(k)
        else:
            out.append([k])
    return out


def simulate(steps, bufs, order, nodes, slots, depth, lead, outer, blocks, us):
    """steps: dict(engine "cpu" | "hmx", when "item" | "last", reads [(buffer, 0 | -1)], writes [buffer], us); bufs: {name: dict(kind "item" | "state" | "ring", dma us)};
    outer x blocks items -> (µs, waits)"""
    N = outer * blocks
    ahead, behind = max(0, *(a for _, a in order)), max(0, *(-a for _, a in order))
    held, jobs, waits, landed = {}, [], {}, {}
    now = dma = hmx = 0.0
    ranks = {b: [k for k, x in enumerate(steps) if b in x["writes"]] for b, d in bufs.items() if d["kind"] == "state"}
    ring = [b for b, d in bufs.items() if d["kind"] == "ring"]

    def fetch(z):
        nonlocal now, dma
        for b in ring:
            now += us["submit"]
            dma = landed[b, z] = max(now, dma) + bufs[b]["us"]
            held[b, z % depth] = z

    def place(b, i): return b, (i // blocks if bufs[b]["kind"] == "state" else i) % (depth if bufs[b]["kind"] == "ring" else slots[b])

    def expect(b, k, i, r):
        if bufs[b]["kind"] == "state":
            n = len(ranks[b])
            return i // blocks, (i % blocks) * n + sum(q < k for q in ranks[b])
        return i + r
    for z in range(min(lead, N)):
        fetch(z)
    for t in range(N + ahead + behind):
        for q, a in order:
            i = t - ahead + a
            for k in nodes[q]:
                x = steps[k]
                if not 0 <= i < N or x["when"] == "last" and i % blocks != blocks - 1:
                    continue
                touch = [(place(b, i + r), b, r) for b, r in x["reads"] if r == 0 or i % blocks]
                for p, b, r in touch:
                    if bufs[b]["kind"] == "ring" and (b, i) in landed:
                        now = max(now, landed[b, i])
                    want = expect(b, k, i, r)
                    if bufs[b]["kind"] == "state" and i % blocks == 0 and want[1] == 0:
                        continue                                                     # the start value, set in front of the step
                    if held.get(p) != want:
                        raise Wrong(f"step {k} of item {i} finds {held.get(p)} in {b}", None if bufs[b]["kind"] == "ring" else b)
                get, put = {p for p, _, _ in touch}, {place(b, i) for b in x["writes"]}
                if x["engine"] == "hmx":
                    if get & put:
                        raise Wrong(f"product {k} would write a buffer it reads", next(b for p, b, r in touch if p in put))
                    now += us["job"]
                    hmx = max(now, hmx) + x["us"]
                    jobs.append((k, i, get, put, hmx))
                else:
                    last = max((n for n, j in enumerate(jobs) if j[3] & (get | put) or j[2] & put), default=None)
                    if last is not None:
                        waits.setdefault(k, set()).add((jobs[last][0], jobs[last][1] - i))
                        now = max(now, jobs[last][4]) + us["wait"]
                        jobs = jobs[last + 1:]
                    now += x["us"]
                for b in x["writes"]:
                    held[place(b, i)] = (i // blocks, expect(b, k, i, 0)[1] + 1) if bufs[b]["kind"] == "state" else i
        z = t - ahead
        if 0 <= z and z + lead < N:
            fetch(z + lead)
    return max([now] + [j[4] for j in jobs]), {k: sorted(w) for k, w in waits.items()}


_RIGHT = {}


def right(steps, bufs, order, nodes, wide, depth, lead, us):
    """the least numbers of copies (at least `wide` for what a product touches) with which the order gives the serial result, and all waits; no time and no size matters here"""
    key = str(([(x["engine"], x["when"], x["reads"], x["writes"]) for x in steps], [(b, d["kind"]) for b, d in bufs.items()], order, wide, depth, lead))
    if key not in _RIGHT:
        _RIGHT[key] = _right(steps, bufs, order, nodes, wide, depth, lead, us)
    r = _RIGHT[key]
    return r and (dict(r[0]), dict(r[1]))


def _right(steps, bufs, order, nodes, wide, depth, lead, us):
    shared = {b for x in steps if x["engine"] == "hmx" for b in [b for b, _ in x["reads"]] + x["writes"]}
    slots = {b: wide if b in shared else 1 for b, d in bufs.items() if d["kind"] != "ring"}
    while True:
        waits = {}
        try:
            for outer, blocks in ((5, 1), (3, 2), (3, 3), (1, 5), (1, 1)):
                for k, w in simulate(steps, bufs, order, nodes, slots, depth, lead, outer, blocks, us)[1].items():
                    waits.setdefault(k, set()).update(w)
            return slots, {k: sorted(w) for k, w in waits.items()}
        except Wrong as x:
            if x.buffer is None or slots[x.buffer] >= MOST:
                return None
            slots[x.buffer] += 1


def orders(steps, nodes):
    """every order of the nodes that respects the values inside an item; the node with the most steps has shift 0"""
    ref = max(range(len(nodes)), key=lambda q: (len(nodes[q]), -q))
    makes = [{b for k in n for b in steps[k]["writes"]} for n in nodes]
    needs = [{b for k in n for b, r in steps[k]["reads"] if r == 0} for n in nodes]
    dep = [(p, q) for p in range(len(nodes)) for q in range(p + 1, len(nodes)) if makes[p] & needs[q]]
    for shifts in itertools.product(*[(0,) if q == ref else SHIFTS for q in range(len(nodes))]):
        if any(shifts[p] < shifts[q] for p, q in dep):
            continue
        same = [(p, q) for p, q in dep if shifts[p] == shifts[q]]
        for perm in itertools.permutations(range(len(nodes))):
            at = {q: n for n, q in enumerate(perm)}
            if all(at[p] < at[q] for p, q in same):
                yield [(q, shifts[q]) for q in perm]


def check(steps, bufs, order, depth, lead, us):
    """(slots, waits) of a given order, or None"""
    nodes = nodes_of(steps)
    if sorted(q for q, _ in order) != list(range(len(nodes))):
        return None
    return right(steps, bufs, order, nodes, 1, depth, lead, us)


def solve(steps, bufs, depth, lead, outer, blocks, us, room):
    """[dict(order, slots, waits, us, bytes)], the pick first; room: bytes for the buffers of the steps"""
    nodes, out = nodes_of(steps), []
    for order in orders(steps, nodes):
        seen = set()
        for wide in range(1, MOST + 1):
            r = right(steps, bufs, order, nodes, wide, depth, lead, us)
            if r is None or str(r[0]) in seen:
                continue
            seen.add(str(r[0]))
            size = sum(bufs[b]["bytes"] * n for b, n in r[0].items())
            if size <= room:
                t = simulate(steps, bufs, order, nodes, r[0], depth, lead, min(outer, 6), min(blocks, 6), us)[0]
                out.append(dict(order=order, slots=r[0], waits=r[1], us=round(t, 3), bytes=size))
    if not out:
        return []
    best = min(x["us"] for x in out) * (1 + RESOLUTION)
    n = lambda x: sum(map(len, x["waits"].values()))
    return sorted(out, key=lambda x: (x["us"] > best, x["bytes"] if x["us"] <= best else x["us"], n(x), x["us"], str(x["order"])))
