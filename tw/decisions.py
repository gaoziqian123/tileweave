"""Who decided what (reporting only): the scheduling decisions of one kernel, each marked with its source.
Written to decisions.json by tw.build.  No ratios are reported: the counts by kind are the result.

Sources
  pass                 derived by a numbered rule (named in `how`)
  config distance, position by pass   a prefetch whose distance is a configuration value: the rule decides that it
                       is a prefetch and where its submits go, not how far ahead; counted on its own, not as derived
  author               written in the input
  author (translated)  written in the input and emitted where it was written (e.g. a submit that was not moved)
  config               a value of the configuration file
  convention           a fixed default (thread count = lane count or worker count), neither written nor derived

Kinds (one row = one thing a handwritten entry has to get right)
  prefetch     an asynchronous block issued ahead of its iteration: ONE row for the whole prefetch (the fact,
               the position, the instances before the loop); the distance value may come from the configuration
  submit       where another asynchronous block is submitted: "pass" only when a rule moved it from its written place
  placement    a synchronous block moved from its written place
  wait         a wait the schedule places (one per asynchronous item and loop)
  wait omitted a wait a queue rule proves unnecessary (listed on its own, not in the derived total)
  delay        a block run one or more iterations late (one row, including a run-time condition on it)
  peel         instances left for after the loop by a delay (one per delayed block)
  slots        a buffer that needs more than one instance (buffers with one instance are not decisions)
  call sites   a fused dispatch, a split dispatch, full / short tile sites
  threads      thread count of a dispatch
  tile size    size of a tile loop
  order, grouping, layout   what the kernel computes and on what storage; always the author's, not scheduling"""
from __future__ import annotations

import re

from .ir import Fusion, Loop

NOT_SCHEDULING = ("order", "grouping", "layout")
NOT_COUNTED = ("wait omitted",)      # listed on their own: a wait that is not there is not a decision a handwritten entry makes
SOURCES = ("pass", "config distance, position by pass", "author", "author (translated)", "config", "convention")


def export(prog, deps, schedules, params, allocations, fired, emitter=None):
    rows = []
    add = lambda kind, subject, source, how="": rows.append(dict(kind=kind, subject=subject, source=source, how=how))
    config = params.config
    # rule -> items, from the notes the scheduler left ("S4 name: ...", "F1 a and b: ...")
    noted = {}
    for sched in schedules.values():
        for note in getattr(sched, "notes", ()):
            match = re.match(r"([A-Z]\d+[a-c]?) (.*?): ", note)
            if match:
                for name in match.group(2).split(" and "):
                    noted.setdefault(re.sub(r"\[-?\d+\]$", "", name), set()).add(match.group(1))
    rules = lambda name, among: sorted(noted.get(name, set()) & set(among))
    leads = {name: (var, lead) for var, sched in schedules.items() for name, lead in sched.lead.items()}
    for inst in prog.insts:
        if inst.name.startswith("let:"):
            continue
        add("order", inst.name, "author", "position in the entry")
        if inst.grouping in ("batch", "group"):
            add("grouping", inst.name, "author", f"TW.{inst.grouping}")
        if not inst.kind.sync:
            if inst.name in leads:
                var, (label, distance) = leads[inst.name]
                given = any("distance" in v for k, v in params.prefetch.items() if k in inst.outs or k == inst.name.split(":")[-1])
                add("prefetch", f"{inst.name} in loop {var}", "config distance, position by pass" if given else "pass",
                    " + ".join(["S1"] + rules(inst.name, ["S15"]) + (["E15"] if "E15" in fired else []))
                    + f"; distance {distance}" + (" is a configuration value" if given else " is the default"))
            elif rules(inst.name, ["S2"]):
                add("submit", inst.name, "pass", "S2")
            else:
                add("submit", inst.name, "author (translated)", "submitted where it is written")
        elif rules(inst.name, ["S10"]):
            add("placement", inst.name, "pass", "S10")
        if inst.kind.name == "vector" and inst.callee is not None and not inst.callee.inline:
            written = "threads" in inst.kwargs or inst.callee.threads is not None
            add("threads", inst.name, "author" if written else "convention",
                "threads= in the input" if written else "lane count or worker count")
            if getattr(inst.callee, "tail", None) == "split":
                add("call sites", f"{inst.name}: full / short tile", "author", 'tail="split" (the sites are emitted by E6)')
    for var, sched in schedules.items():
        loop, seen = sched.loop, set()
        for e in sched.events:
            name = "+".join(i.name for i, _ in e.item.parts) if isinstance(e.item, Fusion) else e.item.name
            if e.op == "wait" and ("wait", name) not in seen:
                seen.add(("wait", name))
                add("wait", f"{name} in loop {var or 'body'}", "pass", " + ".join(rules(name, ["S8", "S14"]) or ["S3"]))
            if isinstance(e.item, Fusion) and ("fused", name) not in seen:
                seen.add(("fused", name))
                parts = [i.name for i, _ in e.item.parts]
                add("call sites", f"fused dispatch {name}", "pass",
                    " + ".join(sorted({r for p in parts for r in rules(p, ["F1", "F2"])}
                                      | ({"F1b"} if emitter is not None and any(set(parts) == set(k) for k, v in emitter.fusions.items() if v in emitter.hoisted) else set()))))
        for name in sorted(n for n, found in noted.items() if found & {"S5", "S11", "S12"}):
            if any(getattr(i, "name", None) == name for i in _items(sched.loop)):
                add("wait omitted", f"{name} in loop {var or 'body'}", "pass", " + ".join(rules(name, ["S5", "S11", "S12"])))
        for name, lag in sched.lag.items():
            if lag:
                conditional = getattr(sched, "alternative", None) is not None
                add("delay", f"{name} by {lag} iteration(s) in loop {var}", "pass",
                    " + ".join(["S4"] + rules(name, ["S16"]) + (["E17"] if conditional else [])))
                add("peel", f"last instance(s) of {name} after loop {var}", "pass",
                    "E17 (extra iterations of the run-time lag)" if conditional else "epilogue of the pipelined loop")
        if isinstance(loop, Loop) and loop.mode == "tiles":
            tile = config.get("tiles", {}).get(var, {})
            add("tile size", f"loop {var}", "config" if "size" in tile else "convention" if loop.lanes else "author",
                str(tile.get("size", "worker count" if loop.lanes else "written in the entry")))
    for inst in prog.insts:
        if inst.tasks and emitter is not None and inst.name in emitter.split:
            add("call sites", f"{inst.name}: split dispatch on a short lane tile", "pass", "T1")
    for buffer in deps.buffers.values():
        if buffer.role == "scratch":
            continue
        if buffer.declared:
            rings = [axis for axis, (role, _) in buffer.axes.items() if role == "ring"]
            if rings:
                literal = buffer.dims[rings[0]].size is not None and str(buffer.dims[rings[0]].size).isdigit()
                if literal:
                    add("slots", buffer.name, "author", "literal ring axis, checked by V4")
                elif (buffer.slots or 1) > 1:
                    add("slots", buffer.name, "pass", f"P7: {buffer.slots}")
            add("layout", buffer.name, "author", "declared in the buffer table")
        else:
            if buffer.loop is not None and buffer.loop.mode != "root" and (buffer.slots or 1) > 1:
                add("slots", buffer.name, "pass", f"P1: {buffer.slots}")
            own = buffer.producer is not None and buffer.producer.callee is not None
            add("layout", buffer.name, "author" if own else "convention",
                "declared by the producing block" if own else "row-major transfer / product default")
    by_kind = {}
    for row in rows:
        by_kind.setdefault(row["kind"], {s: 0 for s in SOURCES})[row["source"]] += 1
    scheduling = {k: v for k, v in by_kind.items() if k not in NOT_SCHEDULING}
    counted = {k: v for k, v in scheduling.items() if k not in NOT_COUNTED}
    return dict(derived_by_kind={k: v["pass"] for k, v in counted.items() if v["pass"]},
                derived=sum(v["pass"] for v in counted.values()),
                waits_omitted=sum(v["pass"] for k, v in scheduling.items() if k in NOT_COUNTED),
                prefetch_with_configured_distance=by_kind.get("prefetch", {}).get("config distance, position by pass", 0),
                scheduling_by_source={s: sum(v[s] for v in scheduling.values()) for s in SOURCES},
                by_kind=by_kind, decisions=rows)


def _items(loop):
    for x in loop.items:
        yield x
