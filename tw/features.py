"""Per-block-instance features for the cost model (design 7.1)."""
from __future__ import annotations

import ast
import math

from .ir import DTYPE_BYTES, Slice
from .storage import overlaps


class FeatureError(ValueError):
    pass


def _dtype(tensors, name):
    """Element type of an external tensor: must be configured, a guess would make the byte counts wrong."""
    if "dtype" not in tensors.get(name, {}):
        raise FeatureError(f"tensor {name}: no element type configured (tensors.{name}); the feature export needs it for byte counts")
    return tensors[name]["dtype"]


def _region_bytes(region, params, tensors, name):
    if region.axes is None:
        return None
    n = 1
    for a in region.axes:
        try:
            n *= params.size_value(a.tile) if a.tile else params.value(a.hi) - (params.value(a.lo) if a.lo else 0)
        except Exception:
            return None
    return n * DTYPE_BYTES[_dtype(tensors, name)]      # the extent is known: the element type must be too


def export(prog, deps, schedules, params, tensors):
    blocks = []
    for inst in prog.insts:
        if inst.name.startswith("let:"):
            continue
        chain = inst.loop.chain()
        sched = schedules[inst.loop.var]
        threads = params.workers["value"] if inst.kind.name == "vector" else 1
        work = None
        try:
            if inst.callee is not None and inst.callee.work is not None:
                values = {a.arg: params.value(ast.unparse(inst.binding[a.arg][1])) for a in inst.callee.work.args.args}
                work = params.value(ast.unparse(inst.callee.work.body), values)
            elif inst.kind.name == "matrix" and len(inst.args) >= 2:   # 32x32 tile products
                lhs, rhs = (deps.buffers[a[1]] for a in inst.args[:2])
                work = math.prod(-(-params.dim(d) // 32) for d in (*lhs.dims, deps.buffers[inst.outs[0]].dims[1]))
            elif inst.calls:
                work = None
            elif inst.kind.name == "fetch":                             # bytes moved
                work = _region_bytes(inst.args[0][1], params, tensors, inst.args[0][1].tensor)
            elif inst.kind.name == "store":
                work = params.bytes(deps.buffers[inst.args[1][1]])
        except FeatureError:
            raise
        except Exception:
            work = None

        def access(entries):
            rows = []
            for name, region in entries:
                if isinstance(region, Slice):
                    rows.append(dict(buffer=name, where="external",
                                     bytes=_region_bytes(region, params, tensors, name)))
                else:
                    b = deps.buffers[name]
                    rows.append(dict(buffer=name, where="vtcm", bytes=params.bytes(b), slots=b.slots))
            return rows
        scratch = [dict(buffer=b.name, where="vtcm", bytes=params.bytes(b), slots=1, private=True)
                   for b in deps.buffers.values() if b.producer is inst and b.role == "scratch" and not b.declared]
        overlap = overlaps(sched, deps)
        if inst.kind.sync:
            # async instances in flight while this block runs
            during = [dict(block=name, relative_instance=-row["relative_instance"])
                      for name, rows in overlap.items() for row in rows if row["block"] == inst.name]
        else:
            during = overlap.get(inst.name, [])
        blocks.append(dict(
            block=inst.name, kind=inst.kind.name, engine=inst.kind.engine, synchronous=inst.kind.sync,
            source_line=inst.line,
            iteration_domain=[dict(loop=l.var, kind=l.mode, extent=l.extent, tile=params.tiles.get(l.var, {}).get("name"),
                                   tile_size=params.size_value(l.var) if l.mode == "tiles" else None, trips=params.trips(l)) for l in chain],
            executions=math.prod(params.trips(l) for l in chain),
            work_items_per_execution=work, threads=threads,
            work_items_per_thread_ceil=None if work is None else -(-work // threads),
            reads=access(inst.reads), writes=access(inst.writes), scratch=scratch,
            lead_iterations=sched.lead.get(inst.name, (None, 0))[1],
            lag_iterations=sched.lag.get(inst.name, 0),
            overlaps_with=during,
        ))
    loops = []
    for l in prog.loops:
        s = schedules[l.var]
        loops.append(dict(loop=l.var, kind=l.mode, pipelined=s.pipelined, trips=params.trips(l),
                          async_submits_per_iteration=sum(1 for e in s.events if e.op == "submit"),
                          carried_dependencies=sum(1 for i, _, _ in deps.carried if i.loop is l)))
    return dict(kernel=prog.name, parameters={k: v for k, v in params.env.items() if isinstance(v, (int, float))},
                blocks=blocks, loops=loops)
