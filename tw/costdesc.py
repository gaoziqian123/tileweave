"""Export a kernel in the cost model's description format (tw_cost/features.py, schema tw-kernel-desc.v1).

Everything is taken from the passes: loops and tile names from the parameters, work expressions from the
blocks' `work=` declarations, transfer bytes from the fetched regions, buffer bytes and slot counts from
storage planning, overlap pairs from the schedule.  Expressions are written over the kernel's own parameter
names, tile-size names, and loop names (a loop name stands for the extent of the current tile)."""
from __future__ import annotations

import ast
import copy
import re

from .ir import ALIGN_SLACK, DTYPE_BYTES, HMX_POOL_BYTES, VTCM_BYTES
from .storage import overlaps

FUNCS = {"ceildiv": lambda a, b: -(-a // b), "align_up": lambda a, m: -(-a // m) * m, "min": min, "max": max}


def export(prog, deps, schedules, params, allocations, tensors, capacity):
    h = prog.h
    tile_loops = {l.var for l in prog.loops if l.mode == "tiles"}

    def text(expr):
        """H scalar expression -> description expression."""
        expr = re.sub(r"\b(\w+)\.(valid|count)\b", r"\1", expr)
        expr = re.sub(r"\b(\w+)\.size\b", lambda m: params.size_name(m.group(1)), expr)
        return expr.replace(f"{h}.", "")

    def scalar(node, inst):
        """Scalar argument at a call site, with the entry's scalar lets kept by name."""
        return text(ast.unparse(node))

    lets = {}        # loop var ("" = kernel body) -> {name: expression}
    for inst in prog.insts:
        if inst.name.startswith("let:"):
            value = text(ast.unparse(inst.expr.value))
            names = {n.id for n in ast.walk(ast.parse(value, mode="eval")) if isinstance(n, ast.Name)}
            if not any(isinstance(n, ast.Attribute) for n in ast.walk(ast.parse(value, mode="eval"))) \
                    and all(not isinstance(n, ast.Call) or getattr(n.func, "id", None) in FUNCS
                            for n in ast.walk(ast.parse(value, mode="eval"))):
                lets.setdefault(inst.loop.var, {})[inst.name[4:]] = value
            del names
    tunables = [params.size_name(l.var) for l in prog.loops if l.mode == "tiles" and "name" in params.tiles[l.var]]
    worker = params.workers["name"]
    shape_params = [name for name, _, _, _ in prog.params if name not in tunables and name != worker
                    and isinstance(params.env.get(name), int)]

    def region_bytes(region, dtype):
        dims = tensors[region.tensor].get("shape") if isinstance(tensors[region.tensor], dict) else None
        parts = []
        for n, a in enumerate(region.axes or []):
            if a.tile:
                parts.append(a.tile)
            elif a.index is not None:
                continue
            elif a.lo is None and a.hi is None:
                parts.append(text(dims[n]) if dims else "?")
            else:
                parts.append(params.simplify(f"({text(a.hi)}) - ({text(a.lo or '0')})"))
        return " * ".join([f"({p})" for p in parts] + [str(DTYPE_BYTES[dtype])])

    scope = {**{k: v for k, v in params.env.items() if isinstance(v, (int, float))}, **FUNCS,
             **{l.var: params.size_value(l.var) if l.mode == "tiles" else 1 for l in prog.loops}}

    for names in lets.values():            # the scalar lets the description keeps by name
        for name, value in names.items():
            try:
                scope[name] = eval(value, {"__builtins__": {}}, dict(scope))
            except Exception:
                pass

    def usable(expr, fallback):
        """An exported expression must evaluate over parameters, tile sizes and loop names."""
        try:
            eval(expr, {"__builtins__": {}}, dict(scope))
            return expr
        except Exception:
            return fallback

    def plane(node):
        """(field buffer, [extent of each trailing axis that is not indexed away]) of a field operand."""
        items = []
        if isinstance(node, ast.Subscript):
            items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            node = node.value
        b = deps.buffers[f"{node.value.id}.{node.attr}"]
        dims = []
        for axis, d in enumerate(b.dims):
            if axis < len(items) and not isinstance(items[axis], ast.Slice):
                continue
            i = items[axis] if axis < len(items) else None
            if i is not None and isinstance(i.upper, ast.Constant):
                dims.append(i.upper.value - (i.lower.value if isinstance(i.lower, ast.Constant) else 0))
            else:
                dims.append(params.dim(d))
        return b, dims

    def lanes_of(inst, call):
        lane = next((l for l in reversed(inst.loop.chain()) if l.lanes), None)
        uses = any(isinstance(n, ast.Attribute) and n.attr == "lane" for n in ast.walk(call))
        return f" * {lane.var}" if lane is not None and uses else ""

    single = prog.root if not prog.loops else None     # a kernel without loops: its body is one trip
    blocks = []
    for inst in prog.insts:
        if inst.name.startswith("let:") or inst.name.startswith("state:"):
            continue
        row = dict(name=inst.name, kind=dict(vector="vector", matrix="matrix", fetch="transfer", store="transfer", stream="matrix")
                   .get(inst.kind.name, "coordinator"), op=inst.name.split(":")[0].split("#")[0], loop=inst.loop.var or None)
        if row["loop"] is None and single is not None:
            row["loop"] = "body"
        if row["loop"] is None:
            continue      # once-only blocks of the kernel body are outside the per-loop records
        if inst.calls:
            repeat = f" * ({text(ast.unparse(inst.over[1]))})" if inst.over else ""
            if inst.kind.engine == "hmx":        # 32x32 tile products of every member, per lane
                terms = []
                for call in inst.calls:
                    (_, out), (_, lhs) = plane(call.args[0]), plane(call.args[1])
                    tiles = -(-out[-2] // 32) * -(-out[-1] // 32) * -(-lhs[-1] // 32)
                    terms.append(f"{tiles}{lanes_of(inst, call)}")
                row.update(op="hmx_tile", work=usable(f"({' + '.join(terms)}){repeat}", "1"))
            else:
                terms = []
                for call in inst.calls:
                    b, dims = plane(call.args[0] if inst.kind.name == "fetch" else call.args[1])
                    terms.append(f"{__import__('math').prod(dims) * DTYPE_BYTES[b.dtype]}{lanes_of(inst, call)}")
                row.update(op="dma", bytes=usable(f"({' + '.join(terms)}){repeat}", "0"))
            row["async"] = True
            blocks.append(row)
            continue
        if inst.kind.name == "stream":
            row.update(op=inst.callee.name, work="1")
            row["async"] = True
            blocks.append(row)
            continue
        if inst.tasks:
            lane = next((l for l in reversed(inst.loop.chain()) if l.lanes), None)
            row.update(op=row["name"].split(":")[1], work=str(len(inst.tasks)), size="1", threads=lane.var if lane is not None else worker)
            blocks.append(row)
            continue
        if inst.kind.name == "vector":
            block = inst.callee
            row["op"] = block.name
            row["work"] = "1"
            if block.work is not None:
                bound = {a.arg: scalar(inst.binding[a.arg][1], inst) for a in block.work.args.args}

                class Bind(ast.NodeTransformer):
                    def visit_Name(self, n):
                        return ast.parse(f"({bound[n.id]})", mode="eval").body if n.id in bound else n
                row["work"] = text(ast.unparse(Bind().visit(copy.deepcopy(block.work.body))))
            lane = next((l for l in reversed(inst.loop.chain()) if l.lanes), None)
            threads = lane.var if lane is not None else worker          # a lane loop runs one thread per lane
            if "threads" in inst.kwargs:
                threads = text(ast.unparse(inst.kwargs["threads"])).replace(f"{prog.w}.threads", threads)
            row.update(size="1", threads=usable(threads, worker), work=usable(row["work"], "1"))
        elif inst.kind.name == "matrix":
            valid = [text(ast.unparse(inst.kwargs[k])) for k in ("valid_m", "valid_n", "valid_k") if k in inst.kwargs]
            row.update(op="hmx_tile", work=" * ".join(f"max(1, ceildiv({v}, 32))" for v in valid) or "1")
            row["async"] = True
        elif inst.kind.name in ("fetch", "store"):
            arg = inst.args[0][1]
            row.update(op="dma", bytes=region_bytes(arg, tensors[arg.tensor]["dtype"]))
            row["async"] = True
        else:
            row.update(work="1")
        blocks.append(row)
    loops = [dict(name="body", total="1", tile="1")] if single is not None else []
    for l in prog.loops:
        row = dict(name=l.var, total=usable(text(l.extent), str(params.trips(l) * (params.size_value(l.var) if l.mode == "tiles" else 1))),
                   tile=text(params.size_name(l.var)) if l.mode == "tiles" else "1")
        if l.parent is not None and l.parent.mode != "root":
            row["parent"] = l.parent.var
        if lets.get(l.var):
            row["let"] = {k: v for k, v in lets[l.var].items() if usable(v, None)}
        loops.append(row)
    buffers = [dict(name=b.name, bytes=str(params.bytes(b)) if b.declared else
                    " * ".join([f"({text(params.dim_expr(d))})" for d in b.dims] + [str(DTYPE_BYTES[b.dtype])]),
                    onchip=True, slots=1 if b.declared else b.slots) for b in allocations]
    buffers += [dict(name=b.name, bytes=str(params.bytes(b)), onchip=False, slots=1)
                for b in deps.buffers.values() if b.declared and b.storage != "vtcm"]
    pairs = []
    for l in prog.loops:
        for name, rows in overlaps(schedules[l.var], deps).items():
            for r in rows:
                if [r["block"], name] not in pairs:
                    pairs.append([r["block"], name])
    extra = capacity["alignment_slack"] + capacity["hmx_pool"] + capacity.get("reserved", 0)
    return dict(
        schema="tw-kernel-desc.v1", name=prog.name, source=f"exported by tw.costdesc from {prog.path.split('/')[-1]}",
        shape_params=shape_params, derived={k: v for k, v in lets.get("", {}).items() if usable(v, None)}, tunables=tunables,
        threads={worker: params.workers["value"]},
        tile_multiples={t: 32 for t in tunables},
        onchip_bytes_limit=VTCM_BYTES,
        onchip_extra_bytes=dict(value=extra, note=f"compiler bound: {ALIGN_SLACK} bytes of alignment slack per allocation"
                                                  f" ({len(allocations)} allocations) + HMX scale pool {HMX_POOL_BYTES}+{ALIGN_SLACK} when products are submitted"),
        loops=loops, blocks=blocks, buffers=buffers,
        graph=dict(overlap=pairs, carried=sorted({b for _, b, _ in deps.carried})))
