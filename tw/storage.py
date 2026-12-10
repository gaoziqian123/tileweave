"""Pass 4: storage planning (design 5.2) and the section 6.1 check.
Slot counts come from buffer lifetimes in the simulated event order."""
from __future__ import annotations

from .ir import RULES
from .schedule import simulate


class StorageError(ValueError):
    pass


def _lifetimes(sched, deps, trips):
    """{buffer: [(write start, write end, last read end)] per instance} for buffers of this loop."""
    order = simulate(sched, trips)
    at = {}
    for t, key in enumerate(order):
        at.setdefault(key, t)
    items = sched.loop.items
    final = len(order)

    def begin(item, i):
        return at[("run" if item.kind.sync else "submit", item.name, i)]

    def end(item, i):
        return at.get(("run" if item.kind.sync else "wait", item.name, i), final)

    result = {}
    for buffer in deps.buffers.values():
        if buffer.loop is not sched.loop or buffer.role == "scratch":
            continue
        writer = next((x for x in items if x is buffer.producer), None)
        if writer is None:
            continue
        readers = [x for x in items if any(p is writer for p in deps.producers(x, items))]
        previous = [x for x in items if deps.reads_previous(x, writer)]
        rows = []
        for i in range(trips):
            start, done = begin(writer, i), end(writer, i)
            last = done
            for r in readers:
                # 6.1: the writer has completed before any reader starts.  Two jobs of the
                # matrix engine run in submission order, so no wait is needed between them.
                queued = not writer.kind.sync and not r.kind.sync and writer.kind.engine == r.kind.engine == "hmx"
                if begin(r, i) < done and not queued:
                    raise StorageError(f"{r.name}[{i}] reads {buffer.name} before {writer.name}[{i}] completed")
                last = max(last, end(r, i))
            for r in previous:
                if i + 1 < trips:
                    queued = not writer.kind.sync and not r.kind.sync and writer.kind.engine == r.kind.engine == "hmx"
                    if begin(r, i + 1) < done and not queued:
                        raise StorageError(f"{r.name}[{i + 1}] reads {buffer.name} before {writer.name}[{i}] completed")
                    last = max(last, end(r, i + 1))
            rows.append((start, done, last))
        result[buffer.name] = rows
    return result, order


def _declared(sched, deps, trips, order):
    """Declared buffers in this body.  6.1: a block that depends on an async block through a buffer used in
    place starts after that block completed (queue semantics, design 6.3).  P7: a declared ring axis over
    this loop needs as many slots as instances are alive at once."""
    items, loop, final = sched.loop.items, sched.loop, len(order)
    at = {}
    for t, key in enumerate(order):
        at.setdefault(key, t)

    def begin(item, i):
        return at.get(("run" if item.kind.sync else "submit", item.name, i))

    def complete(item, i):
        if item.kind.sync:
            return at.get(("run", item.name, i), final)
        if ("wait", item.name, i) in at:
            return at[("wait", item.name, i)]
        # a later wait on the same engine for a job submitted after this one covers it
        mine = at.get(("submit", item.name, i))
        by_name = {x.name: x for x in items}
        for t in range(mine + 1 if mine is not None else final, final):
            op, name, j = order[t]
            other = by_name[name]
            if op == "wait" and other.kind.engine == item.kind.engine and at.get(("submit", name, j), -1) > mine:
                return t
        return final

    declared = {n for n, b in deps.buffers.items() if b.declared}
    for p in items:
        if p.kind.sync:
            continue
        for x in items:
            if x is p or not (deps.between(p, x) & declared) or p not in deps.producers(x, items):
                continue
            queued = not x.kind.sync and x.kind.engine == p.kind.engine
            for i in range(trips):
                if begin(p, i) is not None and begin(x, i) is not None and begin(x, i) < complete(p, i) and not queued:
                    raise StorageError(f"{x.name}[{i}] uses {sorted(deps.between(p, x) & declared)[0]} before {p.name}[{i}] completed")
    need = {}
    for name in sorted(declared):
        if deps.ring_loop(name) != loop.var:
            continue
        writers = [x for x in items if name in deps.written_by(x)]
        readers = [x for x in items if any(c_name == name and (c is x or deps_covers(x, c)) for _, c, c_name, carried in deps.edges if not carried)]
        rows = []
        for i in range(trips):
            starts = [begin(w, i) for w in writers if begin(w, i) is not None]
            if not starts:
                continue
            rows.append((min(starts), max([complete(w, i) for w in writers] + [complete(r, i) for r in readers if begin(r, i) is not None])))
        need[name] = max([sum(1 for s, e in rows if s <= t <= e) for t in range(final + 1)] or [1])
        deps.buffers[name].slots = need[name]
    if need:
        deps.rings[loop.var] = max(need.values())
        RULES.fire("P7")
        sched.notes.append(f"P7 ring of loop {loop.var}: {deps.rings[loop.var]} slot(s) "
                           f"({', '.join(f'{n.split(chr(46), 1)[1]}={v}' for n, v in need.items())})")


def deps_covers(item, inst):
    from .deps import covers
    return covers(item, inst)


def plan_loop(sched, deps, trips=8):
    if sched.loop.mode == "root":
        trips = 1
    lifetimes, order = _lifetimes(sched, deps, trips)
    _declared(sched, deps, trips, order)
    for name, rows in lifetimes.items():
        buffer = deps.buffers[name]
        # P1: slots = the largest number of instances alive at the same time
        slots = max(sum(1 for s, _, e in rows if s <= t <= e) for t in range(len(order) + 1))
        if slots > 1:
            RULES.fire("P1")
        lead = sched.lead.get(buffer.producer.name)
        buffer.slots = slots
        if lead:
            # the prefetch distance stays a parameter of the generated kernel
            extra = slots - lead[1]
            buffer.slot_expr = str(slots) if lead[0].isdigit() else lead[0] if extra == 0 else f"{lead[0]} + {extra}"
        elif slots > 1:
            buffer.slot_expr = str(slots)
        # 6.1: instance i and i+slots share storage; i must be dead before i+slots is written
        for i in range(len(rows) - slots):
            if rows[i][2] >= rows[i + slots][0]:
                raise StorageError(f"{name}: {slots} slots do not separate instances {i} and {i + slots}")
    return lifetimes, order


def plan(prog, deps, schedules):
    """Returns the allocation list: scratch then outputs, in program order."""
    for sched in schedules.values():
        plan_loop(sched, deps)
    ordered = [b for b in deps.buffers.values() if b.declared and b.storage == "vtcm"]
    for inst in prog.insts:
        for b in deps.buffers.values():
            if b.declared:
                continue
            first = b.producer if b.ring_loop is None else next(
                i for i in prog.insts if b.name in i.outs)
            if first is inst and b not in ordered:
                ordered.append(b)
    return ordered


def overlaps(sched, deps, trips=8):
    """For each async item: what runs between its submit and its wait (steady state)."""
    if sched.loop.mode == "root":
        trips = 1
    order = simulate(sched, trips)
    mid = trips // 2
    result = {}
    for x in sched.loop.items:
        if x.kind.sync or ("submit", x.name, mid) not in order or ("wait", x.name, mid) not in order:
            continue
        lo, hi = order.index(("submit", x.name, mid)), order.index(("wait", x.name, mid))
        result[x.name] = [dict(block=name, relative_instance=i - mid) for op, name, i in order[lo + 1:hi] if op == "run"]
    return result
