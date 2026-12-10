"""Pass 5: parameters.  Tile sizes, worker count, prefetch distances and overlap depth
come from the configuration; this pass checks legality and capacity (design 5.2, 7)."""
from __future__ import annotations

import math
import re
from types import SimpleNamespace

from .ir import ALIGN_SLACK, DDR_ALIGN_SLACK, HMX_JOB_POOL_BYTES, DTYPE_BYTES, HMX_POOL_BYTES, Loop, RULES, VTCM_BYTES


class ParamError(ValueError):
    pass


class _HShim:
    min, max = staticmethod(min), staticmethod(max)

    @staticmethod
    def ceildiv(a, b):
        return -(-a // b)

    @staticmethod
    def align_up(a, m):
        return -(-a // m) * m


class Params:
    def __init__(self, prog, config):
        self.config = config
        self.tiles = config.get("tiles", {})           # loop var -> {name, size, overlap?}
        self.workers = config["workers"]               # {name, value}
        self.prefetch = config.get("prefetch", {})     # buffer -> {name, distance, ticket_capacity?}
        self.drains = config.get("drain", {})          # async block without reader -> iterations
        self.binding = config.get("binding", "param")  # how slotted buffers reach workers
        self.env = {name: default for name, _, default, _ in prog.params if default is not None}
        self.env.update({t["name"]: t["size"] for t in self.tiles.values() if "name" in t})
        self.env[self.workers["name"]] = self.workers["value"]
        self.env.update({p["name"]: p["distance"] for p in self.prefetch.values() if "name" in p})
        self.env[prog.h] = _HShim
        for name, source in prog.consts:                  # module constants with a literal value
            try:
                self.env.setdefault(name, __import__("ast").literal_eval(source.split("=", 1)[1].strip()))
            except (ValueError, SyntaxError):
                pass
        for l in prog.loops:
            if l.mode == "tiles":
                if l.steps is not None:              # a step is one lane tile: its size is the thread count
                    self.tiles.setdefault(l.var, {"size": self.workers["name"]})
                if l.var not in self.tiles:
                    raise ParamError(f"no tile size configured for loop {l.var}")
                size = self.tiles[l.var]["size"]
                size = self.value(size) if isinstance(size, str) else size      # a pinned size may be an expression
                self.env[l.var] = SimpleNamespace(start=0, valid=size, size=size, count=size, lanes=size, slots=1, index=0, slot=0)
            else:
                self.env[l.var] = 0
        self.prog = prog
        # scalar statements of the kernel body, evaluated for the steady state
        for inst in prog.insts:
            if inst.name.startswith("let:"):
                try:
                    self.env[inst.name[4:]] = self.value(__import__("ast").unparse(inst.expr.value))
                except Exception:
                    pass

    def size_name(self, var):
        """Name of the tile-size parameter; a tile size without a name is pinned and written inline."""
        return self.tiles[var].get("name", str(self.tiles[var]["size"]))

    def size_value(self, var):
        return self.env[var].size

    def set_rings(self, rings):
        for var, slots in rings.items():
            self.env[var].slots = slots

    def overlap(self, loop):
        # S17: unless the configuration says otherwise, only an innermost tile loop is overlapped.  Delaying
        # a block of an outer loop keeps a second copy of an outer-tile-sized buffer for one whole inner pass.
        if self.outer_default(loop):
            return 0            # S17 is recorded by the scheduler, when a block would otherwise have been delayed
        return self.tiles.get(loop.var, {}).get("overlap", 1)

    def outer_default(self, loop):
        nested = any(isinstance(x, Loop) and x.mode == "tiles" for x in loop.items)
        return nested and "overlap" not in self.tiles.get(loop.var, {}) and RULES.on("S17")

    def drain(self, inst):
        return self.drains.get(inst.name, 1)

    def value(self, expr, extra=None):
        return eval(expr, {"__builtins__": {}}, {**self.env, **(extra or {})})

    def static(self, expr):
        """`t.size` is the tile-size parameter of loop t."""
        return re.sub(r"\b(\w+)\.size\b", lambda m: self.size_name(m.group(1)) if m.group(1) in self.tiles else m.group(0), expr)

    def simplify(self, text):
        """a + n - a -> n for the one pattern slices produce."""
        m = re.fullmatch(r"\((.+) \+ (\w+)\) - \((.+)\)", text)
        return m.group(2) if m and m.group(1) == m.group(3) else text

    def dim(self, d):
        return self.size_value(d.tile) if d.tile else self.value(d.size)

    def dim_expr(self, d):
        return self.size_name(d.tile) if d.tile else self.static(d.size)

    def bytes(self, buffer):
        return math.prod(self.dim(d) for d in buffer.dims) * DTYPE_BYTES[buffer.dtype]

    def trips(self, loop):
        if loop.mode == "each":
            return self.value(loop.extent)
        trips = -(-self.value(loop.extent) // self.size_value(loop.var))
        return trips * self.value(loop.steps) if loop.steps is not None else trips


def check(prog, deps, params, allocations):
    report = dict(buffers=[], vtcm_bytes=0, vtcm_limit=VTCM_BYTES)
    dynamic = {name for name, _, _, is_dynamic in prog.params if is_dynamic}
    for loop in prog.loops:
        if loop.mode != "tiles":
            continue
        size = params.size_value(loop.var)
        # V1: a static extent is covered by whole tiles unless the blocks take `.valid`
        if not loop.lanes and (loop.exact or loop.extent not in dynamic):
            RULES.fire("V1")
        if not loop.lanes and (loop.exact or loop.extent not in dynamic) and params.value(loop.extent) % size:
            raise ParamError(f"{loop.extent}={params.value(loop.extent)} is not a multiple of tile size {size}")
    for buffer in deps.buffers.values():
        # V4: an axis of a declared buffer the author sized by hand holds what the schedule needs
        for axis, (role, var) in buffer.axes.items():
            have = params.dim(buffer.dims[axis])
            RULES.fire("V4")
            need = params.env[var].slots if role == "ring" else params.env[var].lanes
            if have < need:
                raise ParamError(f"{buffer.name}: axis {axis} has {have} {'slots' if role == 'ring' else 'lanes'}, "
                                 f"loop {var} needs {need}")
    if prog.tables:      # DDR side of the compiler bound: declared DDR fields, and the HMX job pool when products are submitted
        report["ddr_bytes"] = sum(params.bytes(b) + DDR_ALIGN_SLACK for b in deps.buffers.values() if b.declared and b.storage == "ddr") \
            + ((HMX_JOB_POOL_BYTES + DDR_ALIGN_SLACK) if any(i.kind.engine == "hmx" for i in prog.insts) else 0)
    for buffer in allocations:
        shape = [params.dim(d) for d in buffer.dims]
        # V2: every tile-following axis of an HMX tile buffer is a whole number of 32x32 tiles
        constructor = prog.layouts.get(buffer.layout, buffer.layout) or ""
        if (buffer.declared and buffer.tile is not None) or "tile32" in constructor:
            RULES.fire("V2")
        if buffer.declared and buffer.tile is not None and any(params.dim(d) % 32 for d in buffer.dims[-2:]):
            raise ParamError(f"{buffer.name}: tile plane {shape[-2:]} is not a multiple of 32")
        if "tile32" in constructor and any(params.dim(d) % 32 for d in buffer.dims if d.tile):
            raise ParamError(f"{buffer.name}: shape {shape} is not a multiple of 32 on a tiled axis")
        total = params.bytes(buffer) * (1 if buffer.declared else buffer.slots)     # a declared shape includes its ring axis
        report["buffers"].append(dict(name=buffer.name, role=buffer.role, dtype=buffer.dtype, layout=buffer.layout,
                                      shape=shape, slots=buffer.slots, slot_axis=buffer.slot_expr, bytes=total))
        report["vtcm_bytes"] += total
    RULES.fire("V3")
    # V3: capacity, with the compiler's own bound: alignment slack per allocation, and the
    # persistent HMX scale pool when the kernel submits products
    report["payload_bytes"] = report["vtcm_bytes"]
    report["alignment_slack"] = ALIGN_SLACK * len(allocations)
    report["hmx_pool"] = (HMX_POOL_BYTES + ALIGN_SLACK) if any(i.kind.engine == "hmx" for i in prog.insts) else 0
    report["reserved"] = params.value(prog.reserve) if prog.reserve else 0
    report["vtcm_bytes"] += report["alignment_slack"] + report["hmx_pool"] + report["reserved"]
    if report["vtcm_bytes"] > VTCM_BYTES:
        raise ParamError(f"VTCM capacity exceeded: {report['vtcm_bytes']} > {VTCM_BYTES} "
                         f"({', '.join(f'{b['name']}={b['bytes']}' for b in report['buffers'])})")
    return report
