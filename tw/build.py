"""Driver: run the six passes, write the generated H kernel and the analysis dumps.

    python -m tw.build generate INPUT.py --config CONFIG.json --out DIR [--set key=value ...]
    python -m tw.build compile  KERNEL.py --entry NAME --specs-from REFERENCE --out DIR [--set k=v ...]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

from . import assume, costdesc, decisions, deps as deps_pass, emit, features, params as params_pass, parse as parse_pass, schedule as schedule_pass, storage
from .ir import Loop, RULES


def _override(config, assignments):
    """--set tiles.mr.size=320 style overrides of the configuration."""
    config = copy.deepcopy(config)
    for assignment in assignments or []:
        path, value = assignment.split("=")
        node = config
        *parents, leaf = path.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = int(value)
    return config


def generate(source, config, out, slot_binding=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dump = lambda name, value: (out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    RULES.reset(config.get("off", ()))
    prog = parse_pass.parse(source)                                                # 1
    if slot_binding:
        config = dict(config, binding=slot_binding)
    tensors = {k: ({"dtype": v} if isinstance(v, str) else v) for k, v in config.get("tensors", {}).items()}
    deps = deps_pass.analyze(prog, config["workers"]["name"], tensors)             # 2
    params = params_pass.Params(prog, config)
    schedules = schedule_pass.schedule(prog, deps, params)                         # 3
    allocations = storage.plan(prog, deps, schedules)                              # 4
    params.set_rings(deps.rings)
    dump("deps.json", dict(
        blocks=[dict(block=i.name, kind=i.kind.name, loops=[l.var for l in i.loop.chain()],
                     reads=[n for n, _ in i.reads], writes=[n for n, _ in i.writes]) for i in prog.insts],
        data_edges=[dict(producer=p.name, consumer=c.name, buffer=b) for p, c, b, carried in deps.edges if not carried],
        carried_edges=[dict(producer=p.name, consumer=c.name, buffer=b) for p, c, b, carried in deps.edges if carried],
        carried=[dict(block=i.name, buffer=b, form=form) for i, b, form in deps.carried]))
    describe = lambda e: dict(op=e.op, block=e.item.name, instance="c" + (f"+{e.lead}" if e.lead else "")
                              + (f"{e.shift:+d}" if e.shift else ""))
    def schedule_entry(s):
        entry = dict(pipelined=s.pipelined, steady_state=[describe(e) for e in s.events],
                     lead={k: v[0] for k, v in s.lead.items()}, lag=s.lag, rules_fired=s.notes,
                     simulated_order=[f"{op} {name}[{i}]" for op, name, i in schedule_pass.simulate(s, 1 if s.loop.mode == 'root' else 4)])
        if getattr(s, "alternative", None) is not None:
            # E17: this schedule holds under the run-time condition; the other one otherwise
            entry["condition"] = list(s.condition)
            entry["otherwise"] = schedule_entry(s.alternative)
        return entry
    dump("schedule.json", {(var or "<kernel body>"): schedule_entry(s) for var, s in schedules.items()})
    try:
        capacity = params_pass.check(prog, deps, params, allocations)              # 5
    except params_pass.ParamError as error:
        dump("storage.json", dict(status="REJECTED", error=str(error)))
        raise
    dump("storage.json", dict(status="OK", **capacity))
    scans = {i.name: i.scan for i in prog.insts if getattr(i, "scan", None)}
    assumptions = assume.verify(prog, deps, params, scans)
    dump("assumptions.json", assumptions)
    refuted = [a for a in assumptions if a["status"] == "refuted"]
    if refuted:
        raise deps_pass.DepError(f"{refuted[0]['subject']}: {refuted[0]['detail']}")
    emitter = emit.Emitter(prog, deps, schedules, allocations, params, tensors)
    # T1 hands whole tasks to other threads only when their independence (A6) and their use of the thread's
    # scratch slot (A7) are proven; otherwise the group keeps the plain dispatch, one lane per thread
    for a in assumptions:
        if a["id"] in ("A6", "A7") and a["status"] != "verified":
            emitter.no_split.add(a["subject"].split(": ")[0])
            a["detail"] += "; the group is dispatched without splitting tasks across threads"
    dump("assumptions.json", assumptions)
    text = emitter.module()                                                                  # 6
    (out / "kernel.py").write_text(text)
    dump("features.json", features.export(prog, deps, schedules, params, tensors))
    dump("rules.json", dict(fired=sorted(RULES.fired), off=sorted(RULES.off)))
    dump("decisions.json", decisions.export(prog, deps, schedules, params, allocations, RULES.fired, emitter))
    dump("cost-description.json", costdesc.export(prog, deps, schedules, params, allocations, tensors, capacity))
    dump("config.json", config)
    return out / "kernel.py"


def compile_kernel(path, entry, reference, out, overrides, late=None):
    """Compile an H kernel file with the existing flow (host only, C generation)."""
    import importlib
    import importlib.util
    sys.dont_write_bytecode = True
    from examples.hexagon._shared import runner
    specs, reference_params = runner.case(reference, **overrides)
    if path is None:
        kernel = getattr(importlib.import_module(f"examples.hexagon.{reference}.kernel"), reference)
    else:
        spec = importlib.util.spec_from_file_location(f"tw_generated_{abs(hash(str(path)))}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        kernel = getattr(module, entry)
    # --param: tile parameters changed after the reference case fixed the tensor shapes (shapes with tail tiles,
    # which the reference case builder refuses although the kernels accept them)
    reference_params.update(late or {})
    accepted = kernel.signature.parameters
    result = kernel.compile(output_dir=out, tensor_specs=specs,
                            **{k: v for k, v in reference_params.items() if k in accepted})
    c = Path(out) / "generated.c"
    return hashlib.sha256(c.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("source")
    g.add_argument("--config", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--set", action="append")
    g.add_argument("--slot-binding", choices=("param", "slice"))
    g.add_argument("--off", help="comma-separated rule numbers to switch off (ablation)")
    c = sub.add_parser("compile")
    c.add_argument("kernel", nargs="?")
    c.add_argument("--entry")
    c.add_argument("--specs-from", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--set", action="append")
    c.add_argument("--param", action="append")
    args = parser.parse_args()
    if args.command == "generate":
        config = _override(json.loads(Path(args.config).read_text()), args.set)
        if args.off:
            config["off"] = args.off.split(",")
        try:
            print(generate(args.source, config, args.out, args.slot_binding))
            for a in json.loads((Path(args.out) / "assumptions.json").read_text()):
                if a["status"] == "unverified":
                    print(f"UNVERIFIED ASSUMPTION {a['id']} {a['subject']}: {a['detail']}")
        except (params_pass.ParamError, schedule_pass.ScheduleError, storage.StorageError, deps_pass.DepError, ValueError) as error:
            sys.exit(f"REJECTED: {error}")
    else:
        overrides = {k: int(v) for k, v in (s.split("=") for s in args.set or [])}
        late = {k: int(v) for k, v in (s.split("=") for s in args.param or [])}
        print(compile_kernel(args.kernel, args.entry or args.specs_from, args.specs_from, args.out, overrides, late))


if __name__ == "__main__":
    main()
