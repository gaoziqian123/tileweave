"""Pass 3: scheduling (design 5.1).  Async blocks: submit early, wait late.
Sync blocks: keep the written order.  The result is, per loop, a steady-state
event list; loop peeling (prologue / epilogue) follows from the event shifts."""
from __future__ import annotations

import re

from .ir import Event, Fusion, Loop, LoopSchedule, RULES


class ScheduleError(ValueError):
    pass


def schedule_loop(loop, deps, params, depth_cap=None):
    items = loop.items
    asyncs = [x for x in items if not x.kind.sync]
    if not asyncs:
        return LoopSchedule(loop, False, [Event("run", x) for x in items], {}, {})
    notes = []
    if getattr(params, "config", {}).get("sync_all"):
        # ablation: every async block is waited for right after its submit, written order, no overlap at all
        events = []
        for x in items:
            events.append(Event("run" if x.kind.sync else "submit", x, 0))
            if not x.kind.sync:
                events.append(Event("wait", x, 0))
        counted = any(i.loop is loop and form == "ring" for i, _, form in getattr(deps, "carried", []))   # ring slots need the tile index
        return LoopSchedule(loop, counted, events, {}, {x.name: 0 for x in items}, ["sync_all: submit and wait are adjacent"])
    iterates = loop.mode != "root"
    # only a tile loop is peeled (prologue / epilogue); a plain loop or a lane loop keeps every instance in its own iteration
    peeled = loop.mode == "tiles" and (not loop.lanes or loop.steps is not None)
    producers = {x.name: deps.producers(x, items) for x in items}
    key = lambda a: a.outs[0] if a.outs else a.name.split(":")[-1]
    written = lambda a: [n for n, _ in a.writes if n in deps.buffers]
    # S1 (5.1-2a): an async block that reads nothing produced in this body may run ahead.  Its destination
    # must hold one instance per iteration of this loop (a buffer used in place cannot be filled ahead).
    lead = {}
    for a in asyncs:
        if RULES.on("S1") and peeled and not producers[a.name] and written(a) and not deps.reads_previous(a, a) \
                and all(deps.ring_loop(n) == loop.var for n in written(a)):
            setting = params.prefetch.get(key(a), {})
            distance = setting.get("distance", 1)
            if distance:
                lead[a.name] = (setting.get("name", str(distance)), distance)
                notes.append(f"S1 {a.name}: reads nothing produced in this body -> prefetch, distance {lead[a.name][0]}")
    # S4 (5.1-4): a consumer of a dependent async block runs one iteration later, so that
    # it executes while the next instance of that block is in flight.  The configured
    # overlap depth bounds the delay (capacity, design 4.1); so does the storage: the buffers
    # carrying the dependency must hold one instance per iteration.
    depth = params.overlap(loop) if peeled and RULES.on("S4") else 0
    if depth_cap is not None:
        depth = min(depth, depth_cap)

    def delays(depth, notes):
        lag = {}
        for x in items:
            if x.name in lead:
                continue
            lag[x.name] = 0
            for p in producers[x.name]:
                if p.name in lead:
                    continue
                dependent_async = not p.kind.sync and bool(producers[p.name])
                if dependent_async and depth and any(deps.ring_loop(b) != loop.var for b in deps.between(p, x)):
                    notes.append(f"S4- {x.name}: not delayed behind {p.name}, a buffer between them is used in place")
                    dependent_async = False
                lag[x.name] = min(depth, max(lag[x.name], lag[p.name] + (1 if dependent_async else 0)))
            if lag[x.name]:
                notes.append(f"S4 {x.name}: consumes a dependent async block -> delayed {lag[x.name]} iteration(s)")
        return lag
    lag = delays(depth, notes)
    if peeled and RULES.on("S4") and depth == 0 and getattr(params, "outer_default", lambda _: False)(loop):
        # S17 took effect only if some block of this loop would have been delayed without it
        held = [n for n, v in delays(1, []).items() if v]
        if held:
            RULES.fire("S17")
            notes.append(f"S17- {held[0]}: not delayed, the loop contains a tile loop (outer loops are not overlapped by default)")
    if any(lag.values()) and any(isinstance(x, Loop) and x.mode == "tiles" for x in items):
        late = next(n for n, v in lag.items() if v)
        raise ScheduleError(f"loop {loop.var}: overlap depth {depth} would delay {late} across an inner tile loop; "
                            f"overlap of an outer loop is not supported (leave tiles.{loop.var}.overlap unset or 0)")
    # S16 (5.1-5): a delayed block must not be overtaken by a block that reads, in place, what its previous
    # instance wrote.  On a step axis a field both blocks touch only at the lanes of their own lane tile is
    # shared again one period later: the delay is then legal when the period exceeds it, decided at run time.
    condition = None
    for x in items:
        for y in items:
            if lag.get(x.name, 0) <= lag.get(y.name, 0) or y.name not in lag:
                continue
            carried = {b for b in deps.carried_between(x, y) if deps.ring_loop(b) != loop.var}
            if not carried or not RULES.on("S16"):
                continue
            if loop.steps is not None and all((x.name, b) in deps.spans and (y.name, b) in deps.spans for b in carried):
                condition = ("period_exceeds", max(lag[x.name], (condition or (None, 0))[1]))
                notes.append(f"S16 {x.name}: delayed past {y.name}, which reads its previous {sorted(carried)[0]} at the lanes of "
                             f"its own lane tile -> legal when the step period exceeds {lag[x.name]}; otherwise no delay")
            else:
                again = schedule_loop(loop, deps, params, depth_cap=0)
                again.notes.insert(0, f"S16 {x.name}: not delayed, {y.name} reads its previous {sorted(carried)[0]} in place")
                return again
    # S10: a sync block read only by async blocks of a later group is placed just before the
    # first of those submits (its own instance index is unchanged).  Its output is not needed
    # earlier, and the storage it rewrites stays with the consumer's earlier instance longer.
    late = {}
    for x in items:
        if x.name in lag and x.kind.sync and not isinstance(x, Loop):
            readers = [y for y in items if y.name in lag and x in producers[y.name]]
            # not when a block in between rewrites what x reads or writes (x would see or clobber the wrong version)
            names = {n for n, _ in list(getattr(x, "reads", [])) + list(getattr(x, "writes", []))}
            clash = [z for z in items if z is not x and z not in producers[x.name] and z not in readers
                     and (isinstance(z, Loop) or names & {n for n, _ in getattr(z, "writes", [])})]
            if not RULES.on("S10"):
                continue
            if readers and all(not y.kind.sync and lag[y.name] > lag[x.name] for y in readers) and clash:
                notes.append(f"S10 {x.name}: not moved, {clash[0].name} rewrites a buffer it uses")
            elif readers and all(not y.kind.sync and lag[y.name] > lag[x.name] for y in readers):
                late.setdefault(readers[0].name, []).append(x)
                notes.append(f"S10 {x.name}: read only by {readers[0].name} of a later group -> placed just before that submit")
    deferred = {x.name for xs in late.values() for x in xs}
    events, waited, implied = [], set(), {}
    for level in sorted(set(lag.values())):
        start = len(events)
        for x in items:
            if lag.get(x.name) != level or x.name in deferred:
                continue
            # S3 (5.1-3): wait immediately before the first reader of the output.
            pending = [p for p in producers[x.name] if not p.kind.sync and p.name not in waited]
            # S11 (6.3): an async reader on the same engine needs no wait, the queue keeps the order
            if not x.kind.sync and RULES.on("S11"):
                for p in [p for p in pending if p.kind.engine == x.kind.engine and p.name not in lead]:
                    implied.setdefault(p.name, x.name)
                    notes.append(f"S11 {x.name}: reads {p.name} on the same engine -> queue order, no wait")
                pending = [p for p in pending if not (p.kind.engine == x.kind.engine and p.name not in lead)]
            # S12 (6.3): of several outstanding jobs of one engine only the one submitted last is
            # waited for; everything submitted before it on that engine has completed by then
            def submitted(p):
                return next((i for i, e in enumerate(events) if e.item is p and e.op == "submit" and i >= start), None)
            for p in pending:
                later = [q for q in pending if q is not p and q.kind.engine == p.kind.engine and RULES.on("S12")
                         and submitted(p) is not None and submitted(q) is not None and submitted(q) > submitted(p)]
                if later:
                    waited.add(p.name)
                    notes.append(f"S12 {p.name}: completed once {later[0].name} is waited for")
                    continue
                waited.add(p.name)
                events.append(Event("wait", p, -level))
                RULES.fire("S3")
                if submitted(p) is not None and RULES.on("S12"):
                    for e in events[start:submitted(p)]:
                        if e.op == "submit" and e.item.kind.engine == p.kind.engine and e.item.name not in waited \
                                and e.item.name not in lead and e.shift == -level:
                            waited.add(e.item.name)
                            notes.append(f"S12 {e.item.name}: completed once {p.name} is waited for")
            # S2 (5.1-2b): a dependent async block is submitted right after its last producer
            # in this group, ahead of sync blocks written before it that it does not read:
            # the engine then works while those blocks run.
            event = Event("run" if x.kind.sync else "submit", x, -level)
            position = len(events)
            if not x.kind.sync and producers[x.name] and RULES.on("S2"):
                needed = [i for i, e in enumerate(events) if i >= start and e.item in producers[x.name]]
                position = max(needed) + 1 if needed else start
                # blocks submitted from the same point keep their written order
                while position < len(events) and events[position].op == "submit" and not events[position].lead \
                        and position >= start and events[position].item.kind.engine == x.kind.engine:
                    position += 1
                if position < len(events):
                    notes.append(f"S2 {x.name}: submitted ahead of {events[position].item.name}")
            block = []
            for d in late.get(x.name, []):
                for p in producers[d.name]:
                    if not p.kind.sync and p.name not in waited:
                        waited.add(p.name)
                        block.append(Event("wait", p, -lag[d.name]))
                block.append(Event("run", d, -lag[d.name]))
            events[position:position] = block + [event]
    # S8: an async block nobody in this body waits for.
    def covered(name, seen=()):
        """S11 chain: the job is complete once a later job of its engine that reads it is."""
        reader = implied.get(name)
        return reader is not None and reader not in seen and (reader in waited or covered(reader, seen + (name,)))
    for a in asyncs:
        if a.name in waited or a.name in lead or covered(a.name):
            continue
        if deps.reads_previous(a, a):
            notes.append(f"S5 {a.name}: reads its previous instance; same engine, queue order suffices, no wait in between")
        submit = next(i for i, e in enumerate(events) if e.item is a and e.op == "submit")
        if not iterates:
            events.append(Event("wait", a, 0))
            # a stream block is waited at the end of its scope by definition (S14); for any other block this is S8
            notes.append(f"{'S14' if a.kind.name == 'stream' else 'S8'} {a.name}: not read in this body -> waited at the end of the body")
            continue
        distance = params.drain(a) if peeled and RULES.on("S8") else 0
        if distance == 0:
            events.insert(submit + 1, Event("wait", a, events[submit].shift))
            if iterates and not peeled:
                notes.append(f"S8 {a.name}: not read in this body, the loop is not peeled -> waited right after the submit")
            continue
        # wait `distance` iterations later, just before the storage it reads is rewritten
        sources = [p for p in producers[a.name]]
        inplace = {n for n, _ in a.reads if n in deps.buffers and deps.ring_loop(n) != loop.var}
        if inplace:
            # a source used in place: before the first block of the body that rewrites it
            position = min([i for i, e in enumerate(events) if e.op in ("run", "submit") and i < submit
                            and inplace & deps.written_by(e.item)] or [submit])
        else:
            # (the last of its sources in body order: storage planning gives the earlier ones another slot)
            position = max([i for i, e in enumerate(events) if e.item in sources and e.op in ("run", "submit") and i < submit] or [submit])
        while position > 0 and events[position - 1].op == "wait" and events[position - 1].item in producers[events[position].item.name]:
            position -= 1
        events.insert(position, Event("wait", a, events[submit].shift - distance))
        notes.append(f"S8 {a.name}: output leaves the loop -> waited {distance} iteration(s) later, before its source is rewritten")
    # S1 continued: the prefetch of instance c+d is submitted right after the last read
    # in the body completes; the instance whose storage it takes over is dead by then.
    for a in asyncs:
        if a.name not in lead:
            continue
        last = None
        for position, e in enumerate(events):
            reader = any(p is a for p in producers[e.item.name])
            # a sync reader is done when it returns, an async reader when it has been waited for
            if reader and e.op == ("run" if e.item.kind.sync else "wait"):
                last = position
        if last is None:
            raise ScheduleError(f"{a.name}: fetched but never read in loop {loop.var}")
        # S15: a ring with more slots than the distance has a free slot as soon as the current instance has
        # arrived: the next prefetch is submitted right after that wait and overlaps the whole iteration
        capacity = min([c for c in (deps.ring_capacity(n, params, key(a)) for n in written(a)) if c is not None] or [0])
        arrived = next((i for i, e in enumerate(events) if e.item is a and e.op == "wait"), None)
        if capacity > lead[a.name][1] and arrived is not None and RULES.on("S15"):
            notes.append(f"S15 {a.name}: {capacity} slots for distance {lead[a.name][1]} -> next prefetch submitted right after the wait")
            last = arrived
        events.insert(last + 1, Event("submit", a, 0, lead[a.name][0]))
    # F1: on a step axis the vector block that ends one step and the one that starts the next run back to back;
    # when each writes only lane-private fields they are dispatched as one work_run (the ending block first).
    if RULES.on("F1") and loop.steps is not None and len(events) > 2 and events[0].op == events[-1].op == "run" and events[0].shift == 0 \
            and all(getattr(e.item.kind, "name", "") == "vector" for e in (events[0], events[-1])) and events[0].item is not events[-1].item:
        first, last = events[0].item, events[-1].item
        private = lambda inst: all((inst.name, n) in deps.spans or any(role == "lane" and var == loop.var
                                                                        for role, var in deps.buffers[n].axes.values())
                                   for n, _ in inst.writes if n in deps.buffers)
        if private(first) and private(last):
            fused = Fusion([(last, events[-1].shift - 1), (first, 0)])
            events = [Event("run", fused, 0)] + events[1:-1]
            notes.append(f"F1 {last.name}[{events[0].item.parts[0][1]:+d}] and {first.name}: lane-private vector blocks at the two ends of a step -> one dispatch")
    # F2: in a lane loop a vector block directly followed by a task group shares the group's dispatch on a full
    # lane tile (one work_run: the block, then the tasks, per lane); both must write lane-private fields only
    lane_loop = next((l for l in reversed(loop.chain()) if l.lanes), None) if loop.mode != "root" else None
    if lane_loop is not None and RULES.on("F2"):
        private = lambda inst: all((inst.name, n) in deps.spans or any(role == "lane" and var == lane_loop.var
                                                                        for role, var in deps.buffers[n].axes.values())
                                   for n, _ in inst.writes if n in deps.buffers)
        for n in range(len(events) - 1):
            a, b = events[n], events[n + 1]
            if a.op == b.op == "run" and a.shift == b.shift == 0 and not isinstance(a.item, (Loop, Fusion)) and getattr(b.item, "tasks", None) \
                    and a.item.kind.name == "vector" and a.item.callee is not None and private(a.item) and private(b.item):
                events[n:n + 2] = [Event("run", Fusion([(a.item, 0), (b.item, 0)]), 0)]
                notes.append(f"F2 {a.item.name} and {b.item.name}: adjacent lane-private vector block and task group -> one dispatch on a full lane tile")
                break
    for note in notes:
        if re.match(r"[A-Z]\d+[a-c]? ", note):
            RULES.fire(note.split()[0])
    pipelined = bool(lead) or any(s for _, _, s in atoms(LoopSchedule(loop, False, events, lead, lag)))
    result = LoopSchedule(loop, pipelined, events, lead, lag, notes)
    if condition is not None:
        result.condition, result.alternative = condition, schedule_loop(loop, deps, params, depth_cap=0)
    return result


def schedule(prog, deps, params):
    return {loop.var: schedule_loop(loop, deps, params) for loop in [prog.root] + prog.loops}


def numeric_shift(sched, e):
    return e.shift + (sched.lead[e.item.name][1] if e.lead else 0)


def atoms(sched):
    """(op, item name, shift) of every block instance the steady state touches; a fused dispatch is its parts."""
    found = []
    for e in sched.events:
        if isinstance(e.item, Fusion):
            found += [("run", inst.name, shift) for inst, shift in e.item.parts]
        else:
            found.append((e.op, e.item.name, numeric_shift(sched, e)))
    return found


def simulate(sched, trips):
    """Linear order of (op, item name, instance) for `trips` iterations, peeling included."""
    order = []
    steady = atoms(sched)
    shifts = [s for _, _, s in steady]
    for c in range(-max(shifts + [0]), trips - min(shifts + [0])):
        for op, name, s in steady:
            if 0 <= c + s < trips:
                order.append((op, name, c + s))
    return order
