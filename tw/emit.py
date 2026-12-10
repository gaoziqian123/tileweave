"""Pass 6: emit an ordinary H kernel from the scheduled, storage-planned program."""
from __future__ import annotations

import ast
import re
import copy

from . import layout as tile_layouts
from .ir import DTYPE_BYTES, Fusion, Loop, MATMUL_OUT_LAYOUT, ROW_LAYOUT, RULES, Slice
from .schedule import atoms

GENERATED_LAYOUTS = {ROW_LAYOUT: "TW_ROW", MATMUL_OUT_LAYOUT: "TW_PRODUCT"}
FETCH_OPTIONS = ("shape", "pad", "fill", "clip", "optional")
MATMUL_OPTIONS = ("shape", "out_layout")


class Index:
    """Instance index: sum of symbols plus a constant, printed the way a person writes it."""

    def __init__(self, symbols=(), const=0, below=None):
        self.symbols, self.const, self.below = tuple(symbols), const, below

    def plus(self, const=0):
        return Index(self.symbols, self.const + const, self.below if not const else None)

    def without(self, symbol):
        return Index([s for s in self.symbols if s != symbol], self.const, self.below)

    @property
    def atom(self):
        return len(self.symbols) == 1 and self.const == 0

    def __str__(self):
        if not self.symbols:
            return str(self.const)
        text = " + ".join(self.symbols) or "0"
        return text if not self.const else f"{text} {'+' if self.const > 0 else '-'} {abs(self.const)}"

    def times(self, factor):
        if not self.symbols:
            return "0" if not self.const else f"{self.const} * {factor}"
        return f"{self} * {factor}" if self.atom else f"({self}) * {factor}"


class Frame:
    """How one tile loop is addressed at the point being emitted."""

    def __init__(self, loop, size, index=None, steady=False, used=None, full=False):
        self.loop, self.size, self.index, self.steady, self.full = loop, size, index, steady, full
        self.used = set() if used is None else used

    def whole(self):
        return Frame(self.loop, self.size, self.index, self.steady, self.used, True)

    @property
    def current(self):
        return self.index is None or (self.steady and self.index.atom and self.index.symbols[0] == self.loop.var)

    def start(self):
        if self.index is None:
            return self.loop.var
        if self.current:
            self.used.add("start")
            return f"{self.loop.var}_start"
        return self.index.times(self.size)

    def end(self, clip=False):
        if clip and not self.full:
            return f"{self.start()} + {self.valid()}"
        if self.index is None:
            return f"{self.loop.var} + {self.size}"
        return self.index.plus(1).times(self.size)

    def number(self):
        """Tile index of the addressed instance."""
        if self.index is None:
            return f"{self.loop.var} // {self.size}"
        return self.loop.var if self.current else str(self.index)

    def has_next(self):
        if self.index is None:
            return f"{self.loop.var} + {self.size} < {self.loop.extent}"
        return f"{self.number()} + 1 < {self.loop.var}s"

    def valid(self):
        if self.full or self.loop.exact:
            return self.size
        if self.current:
            self.used.add("valid")
            return f"{self.loop.var}_valid"
        return f"H.min({self.size}, {self.loop.extent} - {self.start()})"


class StepFrame(Frame):
    """A step axis: step i is lane tile i % period of outer iteration i // period."""

    def whole(self):
        return self

    def outer(self):
        if self.current:
            self.used.add("outer")
            return f"{self.loop.var}_outer"
        return f"({self.index}) // {self.loop.var}_period"

    def start(self):
        if self.current:
            self.used.add("start")
            return f"{self.loop.var}_start"
        return f"({self.index}) % {self.loop.var}_period * {self.size}"

    def valid(self):
        if self.current:
            self.used |= {"start", "valid"}
            return f"{self.loop.var}_valid"
        return f"H.min({self.size}, {self.loop.extent} - {self.start()})"

    def has_next(self):
        return f"{self.number()} + 1 < {self.loop.var}s"


def submits_dma(item, functions):
    """True when the worker code of a vector block (or of any part of a fused dispatch) submits a
    transfer itself, directly or through an H function it calls."""
    parts = [inst for inst, _ in item.parts] if hasattr(item, "parts") else [item]
    seen, todo = set(), [p.callee.node for p in parts if getattr(p, "callee", None) is not None]
    while todo:
        node = todo.pop()
        for n in ast.walk(node):
            if isinstance(n, ast.Attribute) and n.attr == "dma_submit":
                return True
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in functions and n.func.id not in seen:
                seen.add(n.func.id)
                todo.append(functions[n.func.id])
    return False


def prologue_position(events, n, text, written, functions=None):
    """E15: index in `events` (a parent body) before which the first prefetches of the child loop
    at events[n] may be placed.  Moving stops at: another loop, a transfer this body submitted (it
    is needed first), the binding of a scalar the prefetch uses, a block writing a tensor it reads,
    a block that reads or writes a buffer the prefetch overwrites, and a dispatch whose worker
    submits transfers itself: the entry drains its own transfers before such a dispatch (design 6.3),
    so a prefetch moved above it would be waited for there instead of overlapping later work."""
    words = set(re.findall(r"\w+", text))
    at = n
    while at > 0:
        before = events[at - 1].item
        if isinstance(before, Loop) or events[at - 1].op == "submit" or (before.name.startswith("let:") and before.name[4:] in words) \
                or any(name in words for name, region in before.writes if isinstance(region, Slice)) \
                or any(name in written for name, _ in list(before.reads) + list(before.writes)) \
                or (functions is not None and getattr(before, "kind", None) is not None and before.kind.engine == "workers"
                    and submits_dma(before, functions)):
            break
        at -= 1
    return at


class Emitter:
    def __init__(self, prog, deps, schedules, allocations, params, tensors):
        self.no_split = set()      # task groups whose independence is not proven (set by the build)
        self.hoisted = set()       # fused workers in which F1b moved a transfer ahead (for the decision record)
        self.split = set()         # task groups for which T1 emitted a split dispatch
        self.prog, self.deps, self.schedules = prog, deps, schedules
        self.allocations, self.params, self.tensors = allocations, params, tensors
        self.slot_binding = params.binding
        self.h = prog.h
        self.workers = params.workers["name"]
        self.rings = {}      # slot count expression -> index variable
        for b in allocations:
            if b.slot_expr and b.slot_expr not in self.rings:
                literal = b.slot_expr.isdigit()
                taken = sum(1 for k in self.rings if k.isdigit())
                self.rings[b.slot_expr] = (f"slot{taken or ''}" if literal
                                           else b.slot_expr.removesuffix("s") if b.slot_expr.isidentifier()
                                           else f"{b.name}_slot")
        for var, count in deps.rings.items():      # declared ring axes: one index per loop
            if count > 1 and str(count) not in self.rings:
                self.rings[str(count)] = f"slot{sum(1 for k in self.rings if k.isdigit()) or ''}"
        self.loops = {l.var: l for l in prog.loops}
        self.tickets = {i.name: f"{(i.outs[0] if i.outs else i.args[0][1].tensor if i.args else i.name.split(':')[1].replace('#', '_'))}_ticket"
                        for i in prog.insts if not i.kind.sync and i.kind.name != "stream"}
        # a destination-form item whose submit and wait address different iterations keeps one ticket per instance in flight
        self.ticket_rings = {}
        for i in prog.insts:
            if i.calls:
                sched = schedules[i.loop.var]
                shifts = [e.shift + (sched.lead[i.name][1] if e.lead else 0) for e in sched.events if e.item is i]
                if max(shifts) != min(shifts):
                    self.ticket_rings[i.name] = str(max(shifts) - min(shifts) + 1)
                    self.rings.setdefault(self.ticket_rings[i.name], f"slot{sum(1 for k in self.rings if k.isdigit()) or ''}")
        self.counted = {l.var: l.mode == "tiles" and (l.steps is not None or not l.lanes and (schedules[l.var].pipelined or self.uses_index(l)))
                        for l in prog.loops}
        self.fusions = {}       # (block names) -> worker name, in first-use order
        self.lets = None
        self.used_layouts = set()

    # ---- expressions -------------------------------------------------
    def uses_index(self, loop):
        """E2: a loop whose body names the tile index (index, ring slot, has_next) counts tiles."""
        def nodes(item):
            if isinstance(item, Loop):
                for x in item.items:
                    yield from nodes(x)
                return
            yield from [a[1] for a in item.args if a[0] == "scalar"] + list(item.kwargs.values()) + item.calls
            if item.name.startswith("let:"):
                yield item.expr.value
        return any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == loop.var
                   and n.attr in ("index", "slot", "has_next") for node in nodes(loop) if isinstance(node, ast.AST) for n in ast.walk(node))

    def lane_loop(self, inst):
        return next((l for l in reversed(inst.loop.chain()) if l.lanes), None)

    def slot(self, buffer, frames, delta=0):
        """Slot index of the instance of `buffer` addressed by `frames` (+delta iterations)."""
        return self.ring_slot(buffer.slot_expr, frames[buffer.loop.var], delta)

    def ring_slot(self, count, frame, delta=0):
        if count == "1":
            return "0"
        variable = self.rings[count]
        index = frame.index.plus(delta).without(count)          # (i + n * count) % count == i % count
        if frame.steady and index.atom and index.symbols[0] == frame.loop.var:
            frame.used.add(count)
            return variable
        if not index.symbols and count.isdigit():
            return str(index.const % int(count))
        below, digits = index.below, str(index.below).isdigit() and count.isdigit()
        if index.atom and below is not None and (below == count or (digits and int(below) <= int(count))):   # 0 <= i < count
            return str(index)
        expr = f"({index}) % {count}"
        if frame.steady and self.lets is not None:              # bound once per guarded group
            name = f"{variable}_back{-index.const}" if index.const < 0 else f"{variable}_ahead{index.const}"
            return self.lets.setdefault(expr, name)
        return expr

    def view(self, buffer, frames, delta=0, inner=None):
        axes = [self.slot(buffer, frames, delta)] if buffer.slot_expr else []
        if inner is None and not axes:
            return buffer.name
        axes += [inner] if inner is not None else [":"] * len(buffer.dims)
        return f"{buffer.name}[{', '.join(axes)}]"

    def read(self, inst, arg, frames):
        """Text of a buffer argument of `inst` (the previous instance for a carried read)."""
        buffer = self.deps.buffers[arg[1]]
        delta = -1 if self.deps.reads_previous(inst, buffer.producer) and buffer.ring_loop is not None \
            and inst.loop is buffer.ring_loop and not self.after_producer(inst, buffer) else 0
        inner = None
        if arg[0] == "view":
            items = arg[2].elts if isinstance(arg[2], ast.Tuple) else [arg[2]]
            inner = ", ".join(self.scalar(i, frames) for i in items)
        return self.view(buffer, frames, delta, inner)

    def after_producer(self, inst, buffer):
        order = self.prog.insts
        return inst is not buffer.producer and order.index(inst) > order.index(buffer.producer)

    def region(self, region, frames, clip=False):
        if region.axes is None:
            return region.tensor
        axes = []
        for a in region.axes:
            if a.tile:
                axes.append(f"{frames[a.tile].start()}:{frames[a.tile].end(clip)}")
            elif a.index:
                axes.append(self.scalar(ast.parse(a.index, mode="eval").body, frames))
            else:
                lo, hi = (self.scalar(ast.parse(x, mode="eval").body, frames) if x else "" for x in (a.lo, a.hi))
                axes.append(f"{lo}:{hi}")
        return f"{region.tensor}[{', '.join(axes)}]"

    def scalar(self, node, frames, lane=None, threads=None):
        params, buffers, emitter = self.params, self.deps.buffers, self

        class Tiles(ast.NodeTransformer):
            def visit_Attribute(self, n):
                if isinstance(n.value, ast.Name) and n.attr == "layout" and n.value.id in buffers:
                    return ast.Name(f"{n.value.id}_layout" if buffers[n.value.id].tile else buffers[n.value.id].layout)
                if isinstance(n.value, ast.Name) and n.value.id == emitter.prog.w and n.attr in ("lane", "threads"):
                    text = lane if n.attr == "lane" else threads
                    if text is None:
                        raise ValueError(f"{emitter.prog.w}.{n.attr} used outside a lane loop statement")
                    return ast.parse(text, mode="eval").body
                if isinstance(n.value, ast.Name) and n.value.id in params.tiles \
                        and n.attr in ("start", "valid", "size", "count", "index", "slot", "slots", "lanes", "has_next", "outer"):
                    var = n.value.id
                    if n.attr == "size":
                        text = frames[var].size if var in frames else params.size_name(var)
                    elif n.attr in ("slots", "lanes"):
                        text = str(getattr(params.env[var], n.attr))
                    elif var not in frames:
                        raise ValueError(f"{var}.{n.attr} used outside loop {var}")
                    elif n.attr == "index":
                        text = frames[var].number()
                    elif n.attr == "outer":
                        text = frames[var].outer()
                    elif n.attr == "has_next":
                        text = frames[var].has_next()
                    elif n.attr == "slot":
                        text = emitter.ring_slot(str(emitter.deps.rings.get(var, 1)), frames[var])
                    elif n.attr == "count":
                        text = frames[var].valid()
                    elif var not in frames:
                        raise ValueError(f"{var}.{n.attr} used outside loop {var}")
                    else:
                        text = frames[var].start() if n.attr == "start" else frames[var].valid()
                    return ast.parse(text, mode="eval").body
                return self.generic_visit(n)
        return ast.unparse(Tiles().visit(copy.deepcopy(node)))

    def valid_of(self, dim, frames):
        return frames[dim.tile].valid() if dim.tile else self.params.static(dim.size)

    def ticket_buffer(self, inst):
        return self.deps.buffers[inst.outs[0] if inst.outs else inst.args[1][1]]

    def ticket(self, inst, frames):
        if inst.calls:
            ring = self.ticket_rings.get(inst.name)
            return f"{self.tickets[inst.name]}[{self.ring_slot(ring, frames[inst.loop.var])}]" if ring else self.tickets[inst.name]
        buffer, name = self.ticket_buffer(inst), self.tickets[inst.name]
        return f"{name}[{self.slot(buffer, frames)}]" if buffer.slot_expr else name

    def transport(self, region, buffer, frames, external):
        """Explicit DMA descriptor for a tensor whose layout is not row-major: a slice of
        leading-axis tiles is one contiguous run of rows * row_elements elements."""
        if self.tensors[region.tensor].get("layout", ROW_LAYOUT) == ROW_LAYOUT:
            return self.row_transport(region, buffer, frames, external)
        first, rest = region.axes[0], region.axes[1:]
        row = " * ".join(a.hi for a in rest)
        size = DTYPE_BYTES[buffer.dtype]
        rows = self.params.size_name(first.tile) if first.tile else first.dim().size
        start = frames[first.tile].start() if first.tile else (first.lo or "0")
        inner = f"{self.slot(buffer, frames)} * {rows} * {row} * {size}" if buffer.slot_expr else "0"
        outer = f"{start} * {row} * {size}"
        src, dst = (outer, inner) if external == "src" else (inner, outer)
        return [f"src_offset={src}", f"dst_offset={dst}", f"row_elements={row}", f"rows={rows}",
                f"src_stride={row} * {size}", f"dst_stride={row} * {size}"]

    def row_transport(self, region, buffer, frames, external):
        """E7b: descriptor of a slice of a row-major tensor whose shape is configured.  The
        first sliced axis counts rows; the axes after it are one row (the last axis whole)."""
        shape = self.tensors[region.tensor].get("shape")
        if not shape or external != "src":
            return []
        RULES.fire("E7b")
        size = DTYPE_BYTES[buffer.dtype]
        axes = region.axes
        row_axis = next(i for i, a in enumerate(axes) if not a.index)

        def lo(a):
            return frames[a.tile].start() if a.tile else self.scalar(ast.parse(a.index or a.lo or "0", mode="eval").body, frames)

        def length(a, i):
            if a.tile:
                return frames[a.tile].valid()
            if a.hi is None:
                return str(shape[i])
            hi = self.scalar(ast.parse(a.hi, mode="eval").body, frames)
            return hi if lo(a) == "0" else self.params.simplify(f"({hi}) - ({lo(a)})")
        inner = [str(d) for d in shape[row_axis + 1:]]
        step = " * ".join(inner) or "1"                           # elements per step of the row axis
        offset = []
        for i, a in enumerate(axes):
            if lo(a) != "0":
                below = " * ".join(str(d) for d in shape[i + 1:])
                offset.append(f"{tile_layouts._atom(lo(a))} * {below}" if below else lo(a))
        row_elements = " * ".join(tile_layouts._atom(length(a, row_axis + 1 + j)) for j, a in enumerate(axes[row_axis + 1:])) or "1"
        dims = [self.params.dim_expr(d) for d in buffer.dims]
        kept = [i for i, a in enumerate(axes) if not a.index]     # buffer axes follow the kept tensor axes
        dst_step = " * ".join(tile_layouts._atom(d) for d in dims[1:]) or "1"
        plane = " * ".join(tile_layouts._atom(d) for d in dims)
        dst_offset = f"{self.slot(buffer, frames)} * {plane} * {size}" if buffer.slot_expr else "0"
        return [f"rows={length(axes[row_axis], row_axis)}", f"row_elements={row_elements}",
                f"src_offset=({' + '.join(offset) or '0'}) * {size}", f"dst_offset={dst_offset}",
                f"src_stride={step} * {size}", f"dst_stride={dst_step} * {size}"]

    # ---- statements --------------------------------------------------
    def arguments(self, inst, frames):
        buffers, args = self.deps.buffers, []
        param = self.slot_binding == "param" and not inst.callee.inline
        for formal in (self.worker_formals(inst.callee) if not inst.callee.inline else inst.callee.formals):
            if formal not in inst.binding:                  # slot parameter added by worker()
                owner = next(f for f in inst.callee.formals if self.slot_formal(inst.callee, f) == formal)
                args.append(self.slot(buffers[inst.binding[owner][1]], frames))
                continue
            arg = inst.binding[formal]
            if arg[0] == "scalar":
                lanes = self.lane_loop(inst)
                args.append(self.scalar(arg[1], frames, threads=frames[lanes.var].valid() if lanes else self.workers))
            elif arg[0] == "table":
                args.append(arg[1])
            elif arg[0] == "scratch":
                args.append(arg[1])
            elif arg[0] == "slice":
                # E4: in "param" binding external tensors are passed whole
                args.append(arg[1].tensor if param and RULES.fire("E4") else self.region(arg[1], frames, clip=True))
            elif arg[0] == "buf" and param:
                args.append(arg[1])
            else:
                text, producer = self.read(inst, arg, frames), buffers[arg[1]].producer
                if producer.kind.name == "fetch" and "optional" in producer.kwargs:
                    text = f"{self.h}.optional_region({producer.args[0][1].tensor}, {text})"
                args.append(text)
        return args

    def call(self, inst, frames, out, pad):
        block, h = inst.callee, self.h
        if block.inline:
            out.append(f"{pad}{block.name}({', '.join(self.arguments(inst, frames))})")
            return
        lanes = self.lane_loop(inst)
        threads = frames[lanes.var].valid() if lanes else self.workers
        if "threads" in inst.kwargs:           # the call site names its own thread count
            threads = self.scalar(inst.kwargs["threads"], frames, threads=threads)
        if block.threads is not None:
            bound = {a.arg: (self.workers if a.arg == "nworkers" else self.scalar(inst.binding[a.arg][1], frames))
                     for a in block.threads.args.args}

            class Bind(ast.NodeTransformer):
                def visit_Name(self, n):
                    return ast.parse(bound[n.id], mode="eval").body if n.id in bound else n
            threads = ast.unparse(Bind().visit(copy.deepcopy(block.threads.body)))
        # E12 (5.3): a block whose inputs do not change with the enclosing loop, and whose
        # outputs all stay in their slots, runs only in the first iteration of that loop.
        outer = inst.loop.parent
        outs = [self.deps.buffers[o] for o in inst.outs]
        if (self.params.config.get("hoist_invariant", True) and RULES.on("E12") and outer is not None and outer.mode == "tiles"
                and outer.var in frames and frames[outer.var].index is None and outer.var not in inst.depvars
                and outs and not block.updates and all(b.loop is inst.loop for b in outs)
                and self.schedules[inst.loop.var].pipelined and RULES.fire("E12")):
            keep = max(b.slots for b in outs)
            out.append(f"{pad}if {outer.var} == 0 or {inst.loop.var}s > {keep}:")
            pad += "    "

        pads = self.pads(inst, frames)

        def emit(fr, p, short=()):
            # E11: the part of the output a short tile does not write must read as zero
            for formal, triggers, hoisted in pads:
                if any(v in triggers and v not in hoisted for v in short) and RULES.on("E11") and RULES.fire("E11"):
                    out.append(f"{p}{h}.fill({self.pad_target(inst, formal, self.read(inst, inst.binding[formal], fr), fr)}, 0)")
            out.append(f"{p}{h}.work_run({block.name}, {', '.join([threads] + self.arguments(inst, fr))})")
        # E6 (5.3): with tail="split", the full tile and the short tile get separate call
        # sites, so that the compiler can specialise the full one on constants.
        split = self.split_vars(inst, frames)

        def branch(fr, remaining, p, short=()):
            if not remaining:
                return emit(fr, p, short)
            var = remaining[0]
            f = fr[var]
            if (type(f) is Frame and f.steady and f.index is not None and f.index.symbols == (var,)
                    and f.index.const < 0 and RULES.on("E6b") and RULES.fire("E6b")):
                # E6b: an instance behind the current one is never the last tile, so it is whole
                return branch({**fr, var: f.whole()}, remaining[1:], p, short)
            RULES.fire("E6")
            out.append(f"{p}if {f.valid()} == {f.size}:")
            branch({**fr, var: f.whole()}, remaining[1:], p + "    ", short)
            out.append(f"{p}else:")
            branch(fr, remaining[1:], p + "    ", short + (var,))
        if self.params.config.get("split_tails", True) and RULES.on("E6"):
            return branch(frames, split, pad)
        # one shared call site; the zero fill of a short tile (E11) stays
        for formal, triggers, hoisted in pads:
            local = [v for v in split if v in triggers and v not in hoisted]
            if local and RULES.on("E11") and RULES.fire("E11"):
                out.append(f"{pad}if {' or '.join(f'{frames[v].valid()} < {frames[v].size}' for v in local)}:")
                out.append(f"{pad}    {h}.fill({self.pad_target(inst, formal, self.read(inst, inst.binding[formal], frames), frames)}, 0)")
        emit(frames, pad)

    def split_vars(self, inst, frames, formal=None):
        """Tile loops whose short last tile gives a tail="split" block a second call site
        (with `formal`: only the loops behind that one scalar argument)."""
        split = []
        if getattr(inst.callee, "tail", None) == "split":
            scalars = [inst.binding[formal]] if formal else [a for a in inst.args if a[0] == "scalar"]
            text = " ".join(ast.unparse(a[1]) for a in scalars if a[0] == "scalar")
            regions = [] if formal else [a[1] for a in inst.args if a[0] == "slice" and a[1].axes]
            for var, frame in frames.items():
                uses = f"{var}.valid" in text or any(ax.tile == var for r in regions for ax in r.axes)
                if uses and frame.loop.mode == "tiles" and not frame.loop.exact and not frame.full:
                    split.append(var)
        return split

    def pads(self, inst, frames):
        """(formal, loops whose short tile needs the zero fill, loops for which it is hoisted) per padded output.
        "out@arg" in pad_tail limits the fill to a short tile behind scalar argument `arg`."""
        found = []
        for entry in getattr(inst.callee, "pad_tail", ()):
            formal, _, on = entry.partition("@")
            found.append((formal, self.split_vars(inst, frames, on or None), self.pad_hoisted(inst, formal)))
        return found

    def pad_hoisted(self, inst, formal):
        """E11b: enclosing tile loops whose short tile is zero-filled once, before the loop of
        `inst`.  Legal when the padded output lives in that loop (nothing outside rewrites
        it) and `inst` is its only writer: what a short outer tile leaves unwritten is the
        same part in every iteration, so one fill per slot covers all of them."""
        loop = inst.loop
        if loop is None or loop.parent is None or loop.parent.mode != "tiles" or not RULES.on("E11b"):
            return ()
        arg = inst.binding[formal]
        buffer = self.deps.buffers.get(arg[1]) if arg[0] == "buf" else None
        if buffer is None or buffer.loop is not loop or buffer.declared or buffer.producer is not inst:
            return ()
        return (loop.parent.var,)

    def pad_target(self, inst, formal, text, frames):
        """E11c: when every reader of the padded output is a product that takes it as left operand with a
        stated valid_m, nothing beyond those rows is ever read: the fill covers only rows [:valid_m]."""
        arg = inst.binding[formal]
        buffer = self.deps.buffers.get(arg[1]) if arg[0] == "buf" else None
        if buffer is None or buffer.declared or not buffer.dims or not RULES.on("E11c"):
            return text
        readers = [c for _, c, name, _ in self.deps.edges if name == buffer.name]
        bounds = {ast.unparse(c.kwargs["valid_m"]) for c in readers
                  if c.kind.name == "matrix" and c.args and c.args[0][:2] == ("buf", buffer.name) and "valid_m" in c.kwargs}
        if not readers or len(bounds) != 1 or any(c.kind.name != "matrix" or "valid_m" not in c.kwargs
                                                  or c.args[0][:2] != ("buf", buffer.name) for c in readers):
            return text
        bound = next(c for c in readers).kwargs["valid_m"]
        names = {n.id for n in ast.walk(bound) if isinstance(n, ast.Name)}
        inner = {l.var for l in self.prog.loops} - set(frames)
        if names & inner or any(isinstance(n, ast.Attribute) for n in ast.walk(bound)) or any(v not in frames for v in names & {l.var for l in self.prog.loops}):
            return text
        RULES.fire("E11c")
        rows = self.scalar(bound, frames)
        rest = ", ".join([":"] * (len(buffer.dims) - 1))
        head = text[:text.index("[")] if "[" in text else text
        slot = text[text.index("[") + 1:].split(",")[0] + ", " if buffer.slot_expr and "[" in text else ""
        return f"{head}[{slot}:{rows}{', ' + rest if rest else ''}]"

    def pad_prologue(self, loop, outer, sched, out, pad):
        insts = []
        for e in sched.events:
            for inst in ([i for i, _ in e.item.parts] if isinstance(e.item, Fusion) else [e.item]):
                if not isinstance(inst, Loop) and inst.kind.name == "vector" and inst.callee is not None and inst not in insts:
                    insts.append(inst)
        for inst in insts:
            frames = {**outer, loop.var: Frame(loop, self.params.size_name(loop.var))}
            for formal, triggers, hoisted in self.pads(inst, frames):
                for var in hoisted:
                    if var in triggers and var in outer and RULES.on("E11") and RULES.fire("E11b"):
                        buffer = self.deps.buffers[inst.binding[formal][1]]
                        out.append(f"{pad}if {outer[var].valid()} < {outer[var].size}:")
                        if buffer.slot_expr:
                            index = f"{buffer.name}_slot"
                            out.append(f"{pad}    for {index} in {self.h}.serial({buffer.slot_expr}):")
                            target = self.pad_target(inst, formal, f"{buffer.name}[{index}, {', '.join([':'] * len(buffer.dims))}]", outer)
                            out.append(f"{pad}        {self.h}.fill({target}, 0)")
                        else:
                            out.append(f"{pad}    {self.h}.fill({self.pad_target(inst, formal, buffer.name, outer)}, 0)")

    def event(self, e, frames, out, indent):
        pad, h, inst = "    " * indent, self.h, e.item
        if isinstance(inst, Loop):
            return self.loop(inst, frames, out, indent)
        if isinstance(inst, Fusion):
            return self.fused(inst, lambda shift: frames, out, pad, ["1"] * len(inst.parts))
        buffers, kind = self.deps.buffers, inst.kind.name
        if kind == "fetch" and "optional" in inst.kwargs:
            # an optional external tensor: its transfer exists only when the tensor is present
            out.append(f"{pad}if {h}.present({inst.args[0][1].tensor}):")
            pad += "    "
        if kind == "stream":
            if e.op == "wait":
                out.append(f"{pad}{h}.wait_hmx_run()")
            else:
                extra = [f"{k}={self.scalar(v, frames)}" for k, v in inst.kwargs.items()]
                out.append(f"{pad}{h}.hmx_run({inst.callee.name}, {', '.join(self.arguments(inst, frames) + extra)})")
        elif e.op == "wait":
            out.append(f"{pad}{h}.{inst.kind.wait}({self.ticket(inst, frames)})")
        elif inst.calls:
            self.submits(inst, frames, out, pad)
        elif inst.tasks:
            self.tasks_call(inst, frames, out, pad)
        elif inst.name.startswith("let:"):
            targets = ", ".join(ast.unparse(t) for t in inst.expr.targets)
            out.append(f"{pad}{targets} = {self.scalar(inst.expr.value, frames)}")
        elif inst.name.startswith("state:"):
            buffer = buffers[inst.outs[0]]
            if buffer.init is not None:
                # the initial value is instance -1 of a carried buffer
                first = [str(int(buffer.slot_expr) - 1) if buffer.slot_expr.isdigit() else f"{buffer.slot_expr} - 1"] \
                    + [":"] * len(buffer.dims) if buffer.slot_expr else None
                target = f"{buffer.name}[{', '.join(first)}]" if first else buffer.name
                out.append(f"{pad}{h}.fill({target}, {buffer.init})")
        elif inst.callee is not None:
            self.call(inst, frames, out, pad)
        elif kind == "fetch":
            buffer, region = buffers[inst.outs[0]], inst.args[0][1]
            clip = "clip" in inst.kwargs
            dst = self.view(buffer, frames)
            if "pad" in inst.kwargs:
                dst = self.view(buffer, frames, inner=", ".join(f":{a.hi}" for a in region.axes))
            elif clip:      # move only the valid part of a short tile
                dst = self.view(buffer, frames, inner=", ".join(
                    f":{frames[a.tile].valid()}" if a.tile else ":" for a in region.axes if not a.index))
            if buffer.init is not None:
                short = [f"{frames[a.tile].valid()} < {frames[a.tile].size}" for a in region.axes
                         if a.tile and not frames[a.tile].loop.exact] if clip else []
                if short:      # only a short tile leaves part of the buffer unwritten
                    out.append(f"{pad}if {' or '.join(short)}:")
                    out.append(f"{pad}    {h}.fill({self.view(buffer, frames)}, {buffer.init})")
                else:
                    out.append(f"{pad}{h}.fill({self.view(buffer, frames)}, {buffer.init})")
            extra = self.transport(region, buffer, frames, "src") if region.axes else []
            extra += [f"{k}={self.scalar(v, frames)}" for k, v in inst.kwargs.items() if k not in FETCH_OPTIONS]
            src = self.region(region, frames, clip)
            body = f"dst={dst}, src={src}, {', '.join(extra)}" if extra else f"{dst}, {src}"
            out.append(f"{pad}{self.ticket(inst, frames)} = {h}.dma_submit({body})")
        elif kind == "store":
            buffer, region = buffers[inst.args[1][1]], inst.args[0][1]
            extra = self.transport(region, buffer, frames, "dst")
            extra += [f"{k}={self.scalar(v, frames)}" for k, v in inst.kwargs.items()]
            out.append(f"{pad}{self.ticket(inst, frames)} = {h}.dma_submit("
                       f"{', '.join([f'dst={self.region(region, frames)}', f'src={self.read(inst, inst.args[1], frames)}'] + extra)})")
        elif kind == "matrix":
            fields = [f"dst={self.view(buffers[inst.outs[0]], frames)}"]
            if inst.args:
                fields += [f"lhs={self.read(inst, inst.args[0], frames)}", f"rhs={self.read(inst, inst.args[1], frames)}"]
            for key, value in inst.kwargs.items():
                if key == "prefix":
                    parts = [self.read(inst, ("view", x.value.id, x.slice) if isinstance(x, ast.Subscript) else ("buf", x.id), frames)
                             for x in value.elts]
                    fields.append(f"prefix=({', '.join(parts)})")
                elif key not in MATMUL_OPTIONS:
                    fields.append(f"{key}={self.scalar(value, frames)}")
            if inst.args and all(a[0] == "buf" for a in inst.args[:2]):
                # E5: valid extents follow the operand axes (hardware rule), unless given
                lhs, rhs = (buffers[a[1]] for a in inst.args[:2])
                transposed = "transpose_rhs" in inst.kwargs and ast.literal_eval(inst.kwargs["transpose_rhs"])
                derived = dict(valid_m=lhs.dims[0], valid_n=rhs.dims[0 if transposed else 1], valid_k=lhs.dims[1])
                fields += [f"{k}={self.valid_of(d, frames)}" for k, d in derived.items() if k not in inst.kwargs and RULES.fire("E5")]
            fields += self.tile_arguments(inst, fields, frames)
            out.append(f"{pad}{self.ticket(inst, frames)} = {h}.hmx_submit({', '.join(fields)})")
        else:
            raise NotImplementedError(f"no emission for kind {kind}")

    def submits(self, inst, frames, out, pad):
        """Destination-form submits of one item: an HMX batch, a ticket group, or a submit repeated over an
        index.  A submit that names the lane is repeated per lane of the enclosing lane loop."""
        h, calls = self.h, inst.calls
        lanes = self.lane_loop(inst)
        count = frames[lanes.var].valid() if lanes else None
        hmx = inst.kind.engine == "hmx"
        uses_lane = lambda call: any(isinstance(n, ast.Attribute) and n.attr == "lane" and ast.unparse(n.value) == self.prog.w
                                     for n in ast.walk(call))

        def line(call, lane):
            names = ("dst", "lhs", "rhs") if hmx else ("dst", "src")
            fields = [f"{k}={self.scalar(a, frames, lane)}" for k, a in zip(names, call.args)]
            given = {k.arg for k in call.keywords}
            if not hmx:
                fields += [f for f in self.descriptor(inst, call, frames, lane) if f.split("=")[0] not in given]
            fields += [f"{k.arg}={self.scalar(k.value, frames, lane)}" for k in call.keywords]
            return f"{self.ticket(inst, frames)} = {h}.{'hmx_submit' if hmx else 'dma_submit'}({', '.join(fields)})"
        if inst.over:
            var, extent = inst.over
            out.append(f"{pad}for {var} in {h}.serial({self.scalar(extent, frames)}):")
            out += [f"{pad}    {line(c, None)}" for c in calls]
            return
        if hmx and inst.per_lane:        # one batch per lane: the lane's jobs are adjacent in the queue
            out.append(f"{pad}for lane in {h}.serial({count}):")
            out.append(f"{pad}    with {h}.hmx_batch():")
            out += [f"{pad}        {line(c, 'lane')}" for c in calls]
            return
        if hmx:
            out.append(f"{pad}with {h}.hmx_batch():")
            pad += "    "
        position = 0
        while position < len(calls):
            if uses_lane(calls[position]):
                out.append(f"{pad}for lane in {h}.serial({count}):")
                while position < len(calls) and uses_lane(calls[position]):
                    out.append(f"{pad}    {line(calls[position], 'lane')}")
                    position += 1
            else:
                out.append(f"{pad}{line(calls[position], None)}")
                position += 1

    def descriptor(self, inst, call, frames, lane):
        """E7c: a transfer between a tensor region and a field region whose rows differ in length (a column
        range of the tensor, a narrower row of the field) needs an explicit descriptor; it follows from the two
        slices, the configured tensor shape and the field's declared shape."""
        tensor_side, field_side = (call.args[1], call.args[0]) if inst.kind.name == "fetch" else (call.args[0], call.args[1])
        if not isinstance(tensor_side, ast.Subscript):
            return []

        items = tensor_side.slice.elts if isinstance(tensor_side.slice, ast.Tuple) else [tensor_side.slice]
        last = items[-1]
        if not (isinstance(last, ast.Slice) and (last.lower is not None or last.upper is not None)):
            return []        # whole rows: the plain form
        shape = self.tensors.get(tensor_side.value.id, {}).get("shape")
        if not shape or len(shape) != len(items):
            raise ValueError(f"{inst.name}: a column range of {tensor_side.value.id} needs its shape in the configuration")
        text = lambda n: self.scalar(n, frames, lane) if n is not None else "0"
        atom = tile_layouts._atom
        base = field_side
        indices = []
        if isinstance(base, ast.Subscript):
            indices = base.slice.elts if isinstance(base.slice, ast.Tuple) else [base.slice]
            base = base.value
        buffer = self.deps.buffers[f"{base.value.id}.{base.attr}"]
        size = DTYPE_BYTES[buffer.dtype]
        dims = [self.params.dim(d) for d in buffer.dims]
        sliced = [i for i in items if isinstance(i, ast.Slice)]
        if len(sliced) != 2 or len(dims) - len(indices) != 2:
            raise ValueError(f"{inst.name}: descriptor derivation handles a rows x columns region")
        rows, columns = (self.params.simplify(f"({text(i.upper)}) - ({text(i.lower)})") for i in sliced)
        offset = []
        for axis, i in enumerate(items):
            lo = text(i.lower) if isinstance(i, ast.Slice) else text(i)
            below = " * ".join(str(d) for d in shape[axis + 1:])
            if lo != "0":
                offset.append(f"{atom(lo)} * {below}" if below else lo)
        import math
        inner = []
        for axis, i in enumerate(indices):
            plane = math.prod(dims[axis + 1:]) * size
            inner.append(f"{atom(text(i))} * {plane}")
        tensor_fields = (f"({' + '.join(offset) or '0'}) * {size}", f"{' * '.join(str(d) for d in shape[len(items) - 1:])} * {size}")
        field_fields = (" + ".join(inner) or "0", str(dims[-1] * size))
        (src_offset, src_stride), (dst_offset, dst_stride) = (tensor_fields, field_fields) if inst.kind.name == "fetch" else (field_fields, tensor_fields)
        RULES.fire("E7c")
        return [f"src_offset={src_offset}", f"dst_offset={dst_offset}", f"rows={rows}", f"row_elements={columns}",
                f"src_stride={src_stride}", f"dst_stride={dst_stride}"]

    # ---- task groups (T1) ----------------------------------------------
    def task_plan(self, inst):
        """Worker name, formals and per-task argument texts of a task group.  A task argument is the lane, the
        scratch lane, a literal, or an entry expression (passed to the worker as a formal)."""
        formals, tasks = {}, []       # entry expression text -> formal name
        for call in inst.tasks:
            args = []
            for a in call.args:
                text = ast.unparse(a)
                if text in (f"{self.prog.w}.lane", f"{self.prog.w}.scratch"):
                    args.append(text.split(".")[1])
                elif isinstance(a, ast.Constant):
                    args.append(text)
                else:
                    args.append(formals.setdefault(text, a.id if isinstance(a, ast.Name) else f"a{len(formals)}"))
            tasks.append((ast.unparse(call.func), args))
        name = inst.name.split(":")[1]          # the group's worker carries the group's name, unless a function has it already
        return (name if name not in self.prog.functions else f"{name}_tasks"), formals, tasks

    def task_workers(self, inst, inline):
        """T1: the full-tile worker runs every task of lane `tid`; the split worker gives whole tasks to idle
        threads: thread j runs task j // lanes of lane j % lanes, and the tasks of that lane no thread is left
        for.  Each thread uses its own index as scratch lane.  The split worker is dispatched only when two whole
        waves of threads exist (tasks_call), so only the waves after the first can be short."""
        h = self.h
        name, formals, tasks = self.task_plan(inst)
        text = lambda task, lane, scratch: f"{task[0]}({', '.join(lane if a == 'lane' else scratch if a == 'scratch' else a for a in task[1])})"
        head = ", ".join(["tid", "nworkers"] + list(formals.values()))
        full = [f"@{h}.inline" if inline else f"@{h}.worker", f"def {name}({head}):"] + [f"    {text(t, 'tid', 'tid')}" for t in tasks]
        split = [f"@{h}.worker", f"def {name}_split({', '.join(['tid', 'nworkers', 'lanes'] + list(formals.values()))}):",
                 "    lane = tid % lanes", "    wave = tid // lanes"]
        for w, task in enumerate(tasks):
            last = w == len(tasks) - 1
            split.append(f"    {'if' if w == 0 else 'elif'} wave == {w}:" if not last else "    else:")
            split.append(f"        {text(task, 'lane', 'tid')}")
            if not last and w >= 1:        # the dispatch condition guarantees two whole waves of threads
                split.append(f"        if {w + 1} * lanes + lane >= nworkers:")
                split += [f"            {text(t, 'lane', 'tid')}" for t in tasks[w + 1:]]
        return full, split

    def callee_name(self, inst):
        return self.task_plan(inst)[0] if inst.tasks else inst.callee.name

    def callee_formals(self, inst):
        return list(self.task_plan(inst)[1].values()) if inst.tasks else self.worker_formals(inst.callee)

    def call_arguments(self, inst, frames):
        if inst.tasks:
            return [self.scalar(ast.parse(text, mode="eval").body, frames) for text in self.task_plan(inst)[1]]
        return self.arguments(inst, frames)

    def tasks_call(self, inst, frames, out, pad, together=None):
        """A task group in a lane loop: on a short lane tile with room for a whole second wave of tasks the split
        worker is dispatched; otherwise (`together`: the fused dispatch it belongs to, or its own worker)."""
        h, lanes = self.h, self.lane_loop(inst)
        name, _, tasks = self.task_plan(inst)
        args = self.call_arguments(inst, frames)
        plain = together or (lambda target, p: target.append(f"{p}{h}.work_run({name}, {frames[lanes.var].valid() if lanes else self.workers}, {', '.join(args)})"))
        if lanes is None or len(tasks) < 2 or not RULES.on("T1") or inst.name in self.no_split:
            return plain(out, pad)
        RULES.fire("T1")
        self.split.add(inst.name)
        count, size = frames[lanes.var].valid(), frames[lanes.var].size
        out.append(f"{pad}if 2 * {count} <= {size}:")
        if together:
            for other, _ in together.parts:
                if other is not inst:
                    self.call(other, frames, out, pad + "    ")
        out.append(f"{pad}    {h}.work_run({name}_split, {h}.min({size}, {len(tasks)} * {count}), {', '.join([count] + args)})")
        out.append(f"{pad}else:")
        plain(out, pad + "    ")

    def fused(self, fusion, frames_of, out, pad, flags):
        """One dispatch for the parts of a fusion.  flags: per part "1", "0" or a condition.  A part that is off
        gets the arguments of a part that is on (any valid instance)."""
        name = self.fusions.setdefault(tuple(inst.name for inst, _ in fusion.parts), "__".join(self.callee_name(inst) for inst, _ in fusion.parts))
        group = next((inst for inst, _ in fusion.parts if inst.tasks), None)
        if group is not None and not getattr(fusion, "emitting", False):
            # F2: the fused dispatch is the full-tile branch of the task group
            RULES.fire("F2")
            def together(target, p):
                fusion.emitting = True
                self.fused(fusion, frames_of, target, p, flags)
                fusion.emitting = False
            together.parts = fusion.parts
            return self.tasks_call(group, frames_of(0), out, pad, together)
        if group is None:
            RULES.fire("F1")
        live = next((n for n, flag in enumerate(flags) if flag == "1"), None)
        args, counts = [], []
        for n, (inst, shift) in enumerate(fusion.parts):
            frames = frames_of(fusion.parts[live if flags[n] == "0" else n][1])
            lanes = self.lane_loop(inst)
            count = frames[lanes.var].valid() if lanes else self.workers
            if flags[n] != "0":
                counts.append(count)
            args += [flags[n], count] + self.call_arguments(inst, frames)
        counts = list(dict.fromkeys(counts))
        threads = counts[0] if len(counts) == 1 else f"{self.h}.max({', '.join(counts)})"
        out.append(f"{pad}{self.h}.work_run({name}, {', '.join([threads] + args)})")

    def fused_steady(self, fusion, loop, outer, out, indent, used):
        """Steady state: one call site.  A part of an earlier instance is on once the loop has run that many
        steps; until then its instance index is clamped to a valid one."""
        pad, var, size = "    " * indent, loop.var, self.params.size_name(loop.var)
        frames, flags = {}, []
        for inst, shift in fusion.parts:
            if shift < 0:
                name = f"{var}_back{-shift}"
                out.append(f"{pad}{name} = {self.h}.max({var} - {-shift}, 0)")
                frames[shift] = {**outer, var: self.frame(loop, size, Index([name]))}
                flags.append(f"{var} > {-shift - 1}")
            else:
                frames[shift] = {**outer, var: self.frame(loop, size, Index([var], shift), True, used)}
                flags.append("1")
        self.fused(fusion, lambda shift: frames[shift], out, pad, flags)

    def strides_of(self, buffer):
        rows, cols = (self.params.dim_expr(d) for d in buffer.dims[-2:])
        return tile_layouts.strides(buffer.tile["order"], rows, cols)

    def tile_arguments(self, inst, fields, frames):
        """E13: tile counts and strides of a product follow from the generated layouts of
        its operands (design 5.2); nothing is emitted for plain layout constants."""
        buffers = self.deps.buffers
        dst = buffers[inst.outs[0]]
        if dst.tile is None:
            return []
        RULES.fire("E13")
        given = {f.split("=")[0]: f.split("=", 1)[1] for f in fields}
        count = lambda text: str(int(text) // 32 + (int(text) % 32 > 0)) if text.isdigit() else f"{self.h}.ceildiv({text}, 32)"
        extra = [f"{k}_tiles={count(given[f'valid_{k}'])}" for k in "mnk" if f"valid_{k}" in given and f"{k}_tiles" not in given]
        if inst.args:
            lhs, rhs = (buffers[a[1]] for a in inst.args[:2])
            transposed = "transpose_rhs" in inst.kwargs and ast.literal_eval(inst.kwargs["transpose_rhs"])
            extra += [f"lhs_row_stride={self.strides_of(lhs)[0]}", f"rhs_col_stride={self.strides_of(rhs)[0 if transposed else 1]}"]
        else:
            extra += ["lhs_row_stride=0", "rhs_col_stride=0"]
        row, column, _ = self.strides_of(dst)
        extra += [f"layout={dst.name}_layout", f"dst_row_stride={row}", f"dst_col_stride={column}"]
        if "prefix" in inst.kwargs:
            scale, carry = (buffers[x.value.id if isinstance(x, ast.Subscript) else x.id] for x in inst.kwargs["prefix"].elts)
            left = self.strides_of(scale)[0] if scale.tile else tile_layouts.TILE_BYTES   # a stack of single tiles
            extra += [f"prefix_lhs_row_stride={left}", f"prefix_rhs_row_stride={self.strides_of(carry)[0]}",
                      f"prefix_rhs_col_stride={self.strides_of(carry)[1]}"]
        return [e for e in extra if e.split("=")[0] not in given]

    def mark(self, e, out, indent):
        """E18: with @kernel(marks=...), every scheduled event is followed by a numbered profile mark."""
        if self.prog.marks is None or (e is not None and (isinstance(e.item, Loop) or
                                                          (not isinstance(e.item, Fusion) and e.item.kind.name == "coord"))):
            return
        RULES.fire("E18")
        pad = "    " * indent
        out += [f"{pad}if {self.prog.marks}:", f"{pad}    {self.h}.profile_mark({self.marks})"]
        self.marks += 1

    def guarded(self, events, frames_for, out, indent, guard_of, fused=None):
        """Emit events; consecutive events under the same guard share one `if`."""
        position = 0
        while position < len(events):
            guard = guard_of(events[position])
            group = [events[position]]
            while position + len(group) < len(events) and guard_of(events[position + len(group)]) == guard:
                group.append(events[position + len(group)])
            position += len(group)
            body, self.lets = [], {}
            for e in group:
                if isinstance(e.item, Fusion):
                    fused(e.item, body, indent + (1 if guard else 0))
                else:
                    self.event(e, frames_for(e), body, indent + (1 if guard else 0))
                self.mark(e, body, indent + (1 if guard else 0))
            pad = "    " * indent
            if guard:
                out.append(f"{pad}if {guard}:")
                pad += "    "
            out += [f"{pad}{name} = {expr}" for expr, name in self.lets.items()] + body
            self.lets = None

    def sequence(self, events, frames, out, indent):
        """Events of a body that is not pipelined; a finished child loop leaves its last
        instance addressable (carried buffers read after the loop)."""
        frames = dict(frames)
        chunks = []
        for n, e in enumerate(events):
            chunk = []
            if isinstance(e.item, Loop):
                # E15: the first prefetches of a child loop go to the earliest point of this body
                # where their operands exist: after the last scalar they use is bound and after
                # the last block that writes a tensor they read.
                prologue = []
                self.loop(e.item, frames, chunk, indent, prologue)
                child = self.schedules[e.item.var]
                written = {name for ev in child.events if ev.lead for name, region in ev.item.writes if not isinstance(region, Slice)}
                at = prologue_position(events, n, "\n".join(prologue), written, self.prog.functions) \
                    if prologue and self.params.config.get("early_prologue", True) and RULES.on("E15") else n
                if at < n:
                    RULES.fire("E15")
                (chunks[at] if at < n else chunk)[0:0] = prologue
            else:
                self.event(e, frames, chunk, indent)
                self.mark(e, chunk, indent)
            chunks.append(chunk)
            if isinstance(e.item, Loop) and self.counted[e.item.var]:
                frames[e.item.var] = self.frame(e.item, self.params.size_name(e.item.var), Index([f"{e.item.var}s"], -1))
        for chunk in chunks:
            out += chunk

    def frame(self, loop, size, index=None, steady=False, used=None):
        return (StepFrame if loop.steps is not None else Frame)(loop, size, index, steady, used)

    def loop(self, loop, outer, out, indent, prologue=None, sched=None):
        top = sched is None
        sched = sched or self.schedules[loop.var]
        pad, h = "    " * indent, self.h
        first = out if prologue is None else prologue
        var = loop.var
        if loop.mode == "each":
            if sched.pipelined:
                raise NotImplementedError(f"loop {var}: overlap across a plain loop")
            out.append(f"{pad}for {var} in {h}.serial(0, {loop.extent}):")
            return self.sequence(sched.events, outer, out, indent + 1)
        size = self.params.size_name(var)
        if not self.counted[var]:
            if sched.pipelined:
                raise NotImplementedError(f"loop {var}: overlap across a lane loop")
            # E1: a loop without overlap steps by the tile size
            dynamic = not (size.isdigit() or size.isidentifier())
            RULES.fire("E16" if dynamic else "E1")
            frame = Frame(loop, f"{var}_size" if dynamic else size)
            body = []
            self.sequence(sched.events, {**outer, var: frame}, body, indent + 1)
            if dynamic:
                # E16: a tile size known only at run time cannot be a loop step: counted loop
                out += [f"{pad}{var}_size = {size}", f'{pad}{var} = {h}.scalar("int32", 0)', f"{pad}while {var} < {loop.extent}:"]
                if "valid" in frame.used:
                    out.append(f"{pad}    {var}_valid = {h}.min({loop.extent} - {var}, {var}_size)")
                out += body + [f"{pad}    {var} = {var} + {var}_size"]
                return
            out.append(f"{pad}for {var} in {h}.serial(0, {loop.extent}, {size}):")
            if "valid" in frame.used:
                out.append(f"{pad}    {var}_valid = {h}.min({size}, {loop.extent} - {var})")
            out += body
            return
        # E2: a pipelined loop counts tiles, so that slot = index % slots
        count = f"{var}s"
        RULES.fire("E2")
        if top and not self.trip_at_entry(loop):
            first.append(self.trip_count(loop, pad))
        if top:
            self.pad_prologue(loop, outer, sched, first, pad)
        if top and sched.alternative is not None and self.params.config.get("merge_conditional", True) and RULES.on("E17") \
                and self.merged(loop, outer, out, indent, sched):
            RULES.fire("E17")
            return
        if top and sched.alternative is not None:
            # E17: the delayed schedule is legal only under a run-time condition; the schedule without delay is the other branch
            kind, bound = sched.condition
            out.append(f"{pad}if {var}_period > {bound}:")
            self.loop(loop, outer, out, indent + 1, sched=sched)
            out.append(f"{pad}else:")
            self.loop(loop, outer, out, indent + 1, sched=sched.alternative)
            return
        leads = list(dict.fromkeys(e.lead for e in sched.events if e.lead))
        # prologue: instances that the steady-state body submits ahead
        for lead in leads:
            head = "initial"
            first.append(f"{pad}for {head} in {h}.serial(0, {h}.min({lead}, {count})):")
            for e in sched.events:
                if e.lead == lead:
                    frames = {**outer, var: self.frame(loop, size, Index([head], e.shift, below=lead if not e.shift else None))}
                    self.event(e, frames, first, indent + 1)
        used = set()

        def frames_for(e):
            return {**outer, var: self.frame(loop, size, Index([var] + ([e.lead] if e.lead else []), e.shift), True, used)}

        # E19: a delayed block with tail="split" would get its call sites a second time after the loop, and the
        # compiler makes one worker copy per call site.  The loop index is then counted from that block: it runs at
        # the current instance, the blocks written before it run `base` instances ahead (guarded by that instance
        # existing), and the part of their first iteration that the loop no longer covers is emitted before the loop.
        base = max([-e.shift for e in sched.events if not isinstance(e.item, (Loop, Fusion)) and not e.lead and e.op == "run"
                    and e.shift < 0 and getattr(e.item.callee, "tail", None) == "split"] + [0])
        if base and (any(isinstance(e.item, Fusion) for e in sched.events) or not RULES.on("E19")):
            base = 0
        if base:
            RULES.fire("E19")
            for back in range(base, 0, -1):         # the iterations before the first one: instances that already exist
                for e in sched.events:
                    instance = e.shift + base - back
                    if instance < 0 and not e.lead:
                        continue
                    if e.lead:
                        index = Index([e.lead], instance)
                        out.append(f"{pad}if {index} < {count}:")
                    else:
                        index = Index([], instance)
                        if instance:
                            out.append(f"{pad}if {count} > {instance}:")
                    self.event(e, {**outer, var: self.frame(loop, size, index)}, out, indent + (1 if e.lead or instance else 0))
        frames_for = lambda e: {**outer, var: self.frame(loop, size, Index([var] + ([e.lead] if e.lead else []), e.shift + base), True, used)}

        def guard_of(e):
            shift = e.shift + base
            if e.lead:
                return f"{Index([var, e.lead], shift)} < {count}"
            if shift > 0:
                return f"{var} + {shift} < {count}"
            return f"{var} > {-shift - 1}" if shift < 0 else None
        body = []
        self.guarded(sched.events, frames_for, body, indent + 1, guard_of,
                     lambda fusion, target, level: self.fused_steady(fusion, loop, outer, target, level, used))
        out.append(f"{pad}for {var} in {h}.serial(0, {count}):")
        out += self.header(loop, used, pad + "    ") + body
        # epilogue: instances the steady-state body left behind
        for extra in range(max([-shift - base for _, _, shift in atoms(sched) if shift + base < 0] + [0])):
            for e in sched.events:
                if isinstance(e.item, Fusion):
                    live = ["1" if shift <= -(extra + 1) else "0" for _, shift in e.item.parts]
                    if "1" in live:
                        back = max(-(extra + shift) for (_, shift), on in zip(e.item.parts, live) if on == "1")
                        if back > 1:
                            out.append(f"{pad}if {count} > {back - 1}:")
                        self.fused(e.item, lambda shift: {**outer, var: self.frame(loop, size, Index([count], -(-(extra + shift))))},
                                   out, pad + ("    " if back > 1 else ""), live)
                elif not e.lead and e.shift + base <= -(extra + 1):
                    back = -(extra + e.shift + base)       # instance count - back; exists when count >= back
                    frames = {**outer, var: self.frame(loop, size, Index([count], -back))}
                    if back > 1:
                        out.append(f"{pad}if {count} > {back - 1}:")
                    self.event(e, frames, out, indent + (1 if back > 1 else 0))

    def header(self, loop, used, inner):
        """Bindings at the top of a counted loop body: only what the body uses."""
        var, size, h, out = loop.var, self.params.size_name(loop.var), self.h, []
        out += [f"{inner}{self.rings[k]} = {var} % {k}" for k in self.rings if k.isdigit() and k in used]
        if loop.steps is not None:
            if "outer" in used:
                out.append(f"{inner}{var}_outer = {var} // {var}_period")
            if "start" in used:
                out.append(f"{inner}{var}_start = {var} % {var}_period * {size}")
        elif used & {"start", "valid"}:
            out.append(f"{inner}{var}_start = {var} * {size}")
        if "valid" in used:
            # E20: when the body has full-tile / short-tile call sites, the valid length is written over the loop index
            # itself: the compiler's range analysis then decides `valid == size` where it can and drops the dead site
            split = any(not isinstance(x, Loop) and getattr(x.callee, "tail", None) == "split" for x in loop.items)
            start = f"{var}_start" if loop.steps is not None or not split or not RULES.on("E20") else f"{var} * {size}"
            if start != f"{var}_start":
                RULES.fire("E20")
            out.append(f"{inner}{var}_valid = {h}.min({size}, {loop.extent} - {start})")
        out += [f"{inner}{self.rings[k]} = {var} % {k}" for k in self.rings if not k.isdigit() and k in used]
        return out

    def merged(self, loop, outer, out, indent, sched):
        """E17: a delay that is legal only under a run-time condition becomes a run-time lag.  The schedule with
        the delay and the one without must be the same events in the same order, each delayed by k or k + 1
        iterations; then one loop of `count + lag` iterations runs event e at instance `i - delay(e)`, guarded
        by that instance existing.  Returns False when the two schedules do not line up (two loops are emitted)."""
        alt, var, h, pad = sched.alternative, loop.var, self.h, "    " * indent
        size, count, lag = self.params.size_name(var), f"{var}s", f"{var}_lag"
        parts = lambda e: [(i.name, s) for i, s in e.item.parts] if isinstance(e.item, Fusion) else [(e.item.name, e.shift)]
        if len(sched.events) != len(alt.events):
            return False
        delays = []
        for a, b in zip(sched.events, alt.events):
            pa, pb = parts(a), parts(b)
            if a.op != b.op or a.lead or b.lead or [n for n, _ in pa] != [n for n, _ in pb]:
                return False
            delays.append([(-s0, s0 - s1) for (_, s1), (_, s0) in zip(pa, pb)])
        flat = [d for row in delays for d in row]
        conditional = [k0 for k0, k1 in flat if k1]
        if any(k0 < 0 or k1 not in (0, 1) for k0, k1 in flat) or not conditional \
                or max(k0 for k0, _ in flat) > max(conditional):
            return False
        top = max(conditional)

        def delay(k0, k1):
            if not k1:
                return str(k0) if k0 else None
            return lag if k0 == top else f"{lag} - {top - k0}"
        kind, bound = sched.condition
        out += [f"{pad}{lag} = {top}", f"{pad}if {var}_period > {bound}:", f"{pad}    {lag} = {top + 1}"]
        used, body, inner = set(), [], pad + "    "
        names = {}
        for e, row in zip(sched.events, delays):
            if isinstance(e.item, Fusion):
                frames, flags, clamped = {}, [], []
                for (inst, shift), d in zip(e.item.parts, [delay(*x) for x in row]):
                    if d is None:
                        # the current instance stops existing in the last `lag` iterations: its index is clamped, the part is off
                        name = f"{var}_cur"
                        clamped.append((name, f"{h}.min({var}, {count} - 1)", f"{var} >= {count}"))
                        flags.append(f"{var} < {count}")
                    else:
                        name = names.setdefault(d, f"{var}_back{len(names) + 1}")
                        clamped.append((name, f"{h}.max({var} - {d if d.isidentifier() or d.isdigit() else f'({d})'}, 0)", f"{var} < {d}"))
                        flags.append(f"{var} >= {d}")
                    frames[shift] = {**outer, var: self.frame(loop, size, Index([name]))}
                body += [f"{inner}{name} = {index}" for name, index, _ in clamped]
                if len(clamped) > 1 and RULES.on("E17b"):
                    # E17b: a part that is off takes the instance of another part of the dispatch.  Its own clamped
                    # instance may name a slot whose products are in flight; the borrowed one names only storage the
                    # dispatch uses anyway, so the off part adds no conflict (and no thread) to it.
                    RULES.fire("E17b")
                    for n, (name, _, off) in enumerate(clamped):
                        body += [f"{inner}if {off}:", f"{inner}    {name} = {clamped[(n + 1) % len(clamped)][1]}"]
                self.fused(e.item, lambda shift: frames[shift], body, inner, flags)
            else:
                d = delay(*row[0])
                if d is None:
                    body.append(f"{inner}if {var} < {count}:")
                    frames = {**outer, var: self.frame(loop, size, Index([var], 0), True, used)}
                else:
                    name = names.setdefault(d, f"{var}_back{len(names) + 1}")
                    text = d if d.isidentifier() or d.isdigit() else f"({d})"
                    body += [f"{inner}if {var} >= {d} and {var} - {text} < {count}:", f"{inner}    {name} = {var} - {text}"]
                    frames = {**outer, var: self.frame(loop, size, Index([name]))}
                self.lets = {}
                chunk = []
                self.event(e, frames, chunk, indent + 2)
                body += [f"{inner}    {n} = {x}" for x, n in self.lets.items()] + chunk
                self.lets = None
            self.mark(e, body, indent + 1)
        out.append(f"{pad}for {var} in {h}.serial(0, {count} + {lag}):")
        out += self.header(loop, used, inner) + body
        return True

    # ---- workers -----------------------------------------------------
    def ring_formals(self, block):
        """{formal: buffer} for formals bound to a buffer with a slot axis."""
        found = {}
        for inst in self.prog.insts:
            if inst.callee is block:
                for formal, arg in inst.binding.items():
                    if arg[0] == "buf" and self.deps.buffers[arg[1]].slot_expr:
                        found[formal] = self.deps.buffers[arg[1]]
        return found

    def slot_formal(self, block, formal):
        if self.slot_binding != "param" or block.inline:
            return None
        ring = self.ring_formals(block)
        return self.rings[ring[formal].slot_expr] if formal in ring else None

    def worker_formals(self, block):
        """E3: slot parameters go after the last buffer formal."""
        storage = [f for f in block.formals
                   if f in block.out or f in block.scratch
                   or any(i.callee is block and i.binding.get(f, ("",))[0] in ("buf", "view", "slice") for i in self.prog.insts)]
        last = max(block.formals.index(f) for f in storage) if storage else -1
        slots = list(dict.fromkeys(s for s in (self.slot_formal(block, f) for f in block.formals) if s))
        if slots:
            RULES.fire("E3")
        return block.formals[:last + 1] + slots + block.formals[last + 1:]

    def early_submit(self, inst, earlier):
        """F1b: a part of a fused worker may start with a transfer from an external tensor into a field of its
        own.  When no earlier part touches that field or that tensor, the submit is moved ahead of the earlier
        parts, so the transfer runs while they compute.  Returns (statements up to the submit, ticket name,
        remaining statements), or None when the body does not start that way or the move is not safe."""
        block, h = inst.callee, self.h
        if block is None or inst.tasks or not self.params.config.get("early_part_submit", True) or not RULES.on("F1b"):
            return None
        tables = {formal for formal, arg in inst.binding.items() if arg[0] == "table"}
        prefix = []
        for position, st in enumerate(block.node.body):
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and ast.unparse(st.value.func) == f"{h}.stack_budget":
                prefix.append(st)
                continue
            if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
                return None
            value = st.value
            if isinstance(value, ast.Call) and ast.unparse(value.func) == f"{h}.dma_submit":
                kw = {k.arg: k.value for k in value.keywords}
                dst, src = kw.get("dst"), kw.get("src")
                if value.args or dst is None or src is None:
                    return None
                while isinstance(dst, ast.Subscript):
                    dst = dst.value
                while isinstance(src, ast.Subscript):
                    src = src.value
                if not (isinstance(dst, ast.Attribute) and isinstance(dst.value, ast.Name) and dst.value.id in tables
                        and isinstance(src, ast.Name) and src.id in inst.binding and inst.binding[src.id][0] != "table"):
                    return None
                field = f"{inst.binding[dst.value.id][1]}.{dst.attr}"
                tensor = ast.unparse(inst.binding[src.id][1]) if inst.binding[src.id][0] == "scalar" else str(inst.binding[src.id][1])
                for other in earlier:
                    touched = {n for n, _ in other.reads + other.writes}
                    passed = {ast.unparse(a[1]) if a[0] == "scalar" else str(a[1]) for a in other.binding.values() if a[0] != "table"}
                    if field in touched or tensor in passed:
                        return None
                rest = block.node.body[position + 1:]
                ticket = st.targets[0].id
                if not any(isinstance(n, ast.Name) and n.id == ticket for r in rest for n in ast.walk(r)):
                    return None
                return prefix + [st], ticket, rest
            if any(isinstance(n, (ast.Call, ast.Subscript, ast.Attribute)) for n in ast.walk(value)):
                return None             # only plain scalar arithmetic may precede the submit
            prefix.append(st)
        return None

    def fused_worker(self, name, insts):
        """F1: the worker of a fused dispatch runs each enabled part on the threads that have a lane in it."""
        h, formals, early, body, defs = self.h, [], [], [], []
        inline = ast.parse(f"{h}.inline", mode="eval").body
        for n, inst in enumerate(insts):
            mine = [f"p{n}_{f}" for f in self.callee_formals(inst)]
            formals += [f"p{n}_on", f"p{n}_lanes"] + mine
            callee = self.inline_names.get(self.callee_name(inst), self.callee_name(inst))
            arguments = ["tid", "nworkers"] + mine
            split = self.early_submit(inst, insts[:n]) if n else None
            if split:
                RULES.fire("F1b")
                self.hoisted.add(name)
                prefix, ticket, rest = split
                node = inst.callee.node
                head = ast.FunctionDef(name=f"{node.name}_submit", args=node.args, decorator_list=[inline], type_params=[],
                                       body=prefix + [ast.Return(ast.Name(ticket))])
                scalars = [st for st in prefix[:-1] if isinstance(st, ast.Assign)]
                more = copy.deepcopy(node.args)
                more.args.append(ast.arg(ticket))
                tail = ast.FunctionDef(name=f"{node.name}_finish", args=more, decorator_list=[inline], type_params=[], body=scalars + rest)
                defs += [ast.unparse(ast.fix_missing_locations(head)), "", "", ast.unparse(ast.fix_missing_locations(tail)), "", ""]
                early += [f'    p{n}_ticket = {h}.scalar("int64", -2)', f"    if p{n}_on > 0:", f"        if tid < p{n}_lanes:",
                          f"            p{n}_ticket = {node.name}_submit({', '.join(arguments)})"]
                callee, arguments = f"{node.name}_finish", arguments + [f"p{n}_ticket"]
            body += [f"    if p{n}_on > 0:", f"        if tid < p{n}_lanes:", f"            {callee}({', '.join(arguments)})"]
        return defs + [f"@{h}.worker", f"def {name}({', '.join(['tid', 'nworkers'] + formals)}):"] + early + body

    def worker(self, block, inline=False):
        """E3: a formal bound to a slotted buffer is addressed as formal[slot, ...]."""
        node = copy.deepcopy(block.node)
        if inline:
            node.decorator_list = [ast.parse(f"{self.h}.inline", mode="eval").body]
            return ast.unparse(node)
        if block.inline:
            node.decorator_list = [ast.parse(f"{self.h}.inline", mode="eval").body]
            return ast.unparse(node)
        ring = self.ring_formals(block) if self.slot_binding == "param" else {}
        emitter = self

        class Slots(ast.NodeTransformer):
            def visit_Subscript(self, n):
                if isinstance(n.value, ast.Name) and n.value.id in ring:
                    items = n.slice.elts if isinstance(n.slice, ast.Tuple) else [n.slice]
                    items = [self.visit(i) for i in items]
                    slot = ast.Name(emitter.rings[ring[n.value.id].slot_expr])
                    return ast.Subscript(n.value, ast.Tuple([slot] + items), n.ctx)
                return self.generic_visit(n)

            def visit_Name(self, n):
                if n.id in ring:
                    b = ring[n.id]
                    return ast.Subscript(n, ast.Tuple([ast.Name(emitter.rings[b.slot_expr])]
                                                      + [ast.Slice() for _ in b.dims]), ast.Load())
                return n
        node.decorator_list = [ast.parse(f"{self.h}.worker", mode="eval").body]
        node.body = [Slots().visit(s) for s in node.body]
        node.args.args = [ast.arg(a) for a in ["tid", "nworkers"] + self.worker_formals(block)]
        return ast.unparse(ast.fix_missing_locations(node))

    # ---- module ------------------------------------------------------
    def layout(self, text):
        if text in GENERATED_LAYOUTS:
            self.used_layouts.add(text)
            return GENERATED_LAYOUTS[text]
        return text

    def module(self):
        prog, h, p = self.prog, self.h, self.params
        pad = "    "
        body = [f"{pad}{h}.annotate_layout({{{', '.join(f'{t}: {self.layout(self.tensors.get(t, {}).get('layout', ROW_LAYOUT))}' for t in prog.tensors)}}})"]
        events = list(self.schedules[""].events)
        # scalar statements written before the first block come first: buffer shapes and
        # layouts may use them
        while events and not isinstance(events[0].item, Loop) and events[0].item.name.startswith("let:"):
            self.event(events.pop(0), {}, body, 1)
        for b in self.allocations:
            if b.tile is not None and not b.declared:
                rows, cols = (p.dim_expr(d) for d in b.dims[-2:])
                body.append(f"{pad}{b.name}_layout = {tile_layouts.constructor(h, b.tile, rows, cols)}")
        if prog.reserve:
            body.append(f"{pad}{h}.reserve_vtcm({prog.reserve})")
        # entry tables: one H.record per table; one annotate statement per layout.  The physical layout of a
        # tile field follows from its last two axes and is shared by the fields of that shape.
        self.table_layouts = {}
        for table, fields in prog.tables.items():
            allocs, groups = [], {}
            for name, (dtype, layout, shape, storage) in fields.items():
                b = self.deps.buffers[f"{table}.{name}"]
                dims = [self.scalar(e, {}) for e in shape.elts]
                allocs.append(f'{name}={h}.alloc_{storage}(({", ".join(dims)}{"," if len(dims) == 1 else ""}), "{dtype}")')
                if storage != "vtcm":
                    continue
                if b.tile is not None:
                    text = tile_layouts.constructor(h, b.tile, dims[-2], dims[-1])
                    constant = self.table_layouts.setdefault(text, f"TW_T{len(self.table_layouts)}")
                else:
                    constant = b.layout
                groups.setdefault(constant, []).append(f"{b.name}: {constant}")
            body.append(f"{pad}{table} = {h}.record({', '.join(allocs)})")
            ordered = [g for c, g in groups.items() if c not in self.table_layouts.values()] \
                + [g for c, g in groups.items() if c in self.table_layouts.values()]
            body += [f"{pad}{h}.annotate_layout({{{', '.join(group)}}})" for group in ordered]
        records = {}
        for b in self.allocations:
            if b.declared:
                continue
            shape = ([b.slot_expr] if b.slot_expr else []) + [p.dim_expr(d) for d in b.dims]
            alloc = f'{h}.alloc_vtcm(({", ".join(shape)}{"," if len(shape) == 1 else ""}), "{b.dtype}")'
            if b.record:
                records.setdefault(b.record, []).append(f"{b.name.split('.')[1]}={alloc}")
            else:
                body.append(f"{pad}{b.name} = {alloc}")
        body += [f"{pad}{name} = {h}.record({', '.join(fields)})" for name, fields in records.items()]
        own = [b for b in self.allocations if not b.declared]
        if own:
            body.append(f"{pad}{h}.annotate_layout({{{', '.join(f'{b.name}: {self.layout(b.layout)}' for b in own)}}})")
        body += [f"{pad}{h}.fill({b.name}, {b.init})" for b in self.allocations
                 if b.init is not None and b.producer.callee is not None and b.ring_loop is None]
        for inst in prog.insts:
            if inst.name in self.ticket_rings:
                body.append(f'{pad}{self.tickets[inst.name]} = {h}.alloc_ticket_array({self.ticket_rings[inst.name]}, engine="{inst.kind.engine}")')
            elif not inst.kind.sync and not inst.calls and inst.kind.name != "stream" and self.ticket_buffer(inst).slot_expr:
                buffer = self.ticket_buffer(inst)
                # P4: one ticket per slot, unless the configuration reserves more
                RULES.fire("P4")
                capacity = p.prefetch.get(buffer.name, {}).get("ticket_capacity", buffer.slot_expr)
                body.append(f'{pad}{self.tickets[inst.name]} = {h}.alloc_ticket_array({capacity}, engine="{inst.kind.engine}")')
        for loop in prog.loops:
            if self.counted[loop.var] and self.trip_at_entry(loop):
                body.append(self.trip_count(loop, pad))
        self.marks = 0
        self.mark(None, body, 1)
        self.sequence(events, {}, body, 1)
        # E14: the closing drain is needed only when some DMA was submitted (by the entry or inside a worker)
        if any(i.kind.engine == "dma" for i in prog.insts) or any(
                isinstance(n, ast.Attribute) and n.attr == "dma_submit"
                for b in prog.functions.values() for n in ast.walk(b)) or not RULES.on("E14"):
            body.append(f"{pad}{h}.drain()")
        else:
            RULES.fire("E14")
        out = [f'"""Generated by TileWeave from {prog.path.split("/")[-1]}; do not edit."""'] + prog.imports + [""]
        out += [source for _, source in prog.consts]
        out += [f"{name} = {expr.replace('H.', h + '.')}" for expr, name in GENERATED_LAYOUTS.items() if expr in self.used_layouts]
        out += [f"{name} = {text}" for text, name in self.table_layouts.items()]
        fused_only = {inst.callee for names in self.fusions for inst in prog.insts if inst.name in names and not inst.tasks}
        every = list(self.schedules.values()) + [x.alternative for x in self.schedules.values() if x.alternative]
        alone = {e.item.callee for sched in every for e in sched.events if not isinstance(e.item, (Loop, Fusion)) and e.item.callee is not None}
        # a block fused with a task group is also dispatched alone, in the split branch
        alone |= {inst.callee for sched in every for e in sched.events if isinstance(e.item, Fusion) and any(i.tasks for i, _ in e.item.parts)
                  for inst, _ in e.item.parts if not inst.tasks}
        self.inline_names = {}
        for block in prog.blocks.values():
            if block in fused_only and block not in alone:
                out += ["", "", self.worker(block, inline=True)]      # dispatched only as part of a fused worker
            else:
                out += ["", "", self.worker(block)]
                if block in fused_only:                               # dispatched alone and as a part: an inline copy for the part
                    self.inline_names[block.name] = f"{block.name}_part"
                    out += ["", "", self.worker(block, inline=True).replace(f"def {block.name}(", f"def {block.name}_part(", 1)]
        for helper in prog.helpers:
            out += ["", "", helper]
        for inst in prog.insts:
            if inst.tasks:
                full, split = self.task_workers(inst, inline=any(inst.name in names for names in self.fusions))
                out += ["", ""] + full + (["", ""] + split if len(inst.tasks) > 1 and self.lane_loop(inst) and RULES.on("T1") and inst.name not in self.no_split else [])
        for names, worker in self.fusions.items():
            out += ["", ""] + self.fused_worker(worker, [next(i for i in prog.insts if i.name == n) for n in names])
        signature = [source for _, source, _, _ in prog.params]
        signature += [f"{t['name']}={t['size']}" for t in p.tiles.values() if "name" in t]
        if self.workers not in [name for name, _, _, _ in prog.params]:
            signature.append(f"{self.workers}={p.workers['value']}")
        signature += [f"{s['name']}={s['distance']}" for s in p.prefetch.values()
                      if "name" in s and any(b.slot_expr and s["name"] in b.slot_expr for b in self.allocations)]
        out += ["", "", f"@{h}.prim_func", f"def {prog.name}({', '.join(signature)}):"] + body
        return "\n".join(out) + "\n"

    def trip_at_entry(self, loop):
        """The trip count is bound at the top of the entry when the extent is made of parameters only."""
        names = {n.id for n in ast.walk(ast.parse(loop.extent, mode="eval")) if isinstance(n, ast.Name)}
        return names <= {name for name, _, _, _ in self.prog.params}

    def trip_count(self, loop, pad):
        size = self.params.size_name(loop.var)
        if loop.steps is not None:
            return (f"{pad}{loop.var}_period = {self.h}.ceildiv({loop.extent}, {size})\n"
                    f"{pad}{loop.var}s = {tile_layouts._atom(loop.steps)} * {loop.var}_period")
        text = f"{loop.extent} // {size}" if loop.exact else f"{self.h}.ceildiv({loop.extent}, {size})"
        return f"{pad}{loop.var}s = {text}"
