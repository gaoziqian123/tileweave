"""Pass 2: read/write sets, buffers, data dependencies, loop-carried dependencies."""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field

from .ir import Buffer, BufDecl, Dim, Loop, MATMUL_OUT_LAYOUT, Part, ROW_LAYOUT, RULES, Slice, regions_overlap


class DepError(ValueError):
    pass


@dataclass
class Deps:
    buffers: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)      # (producer, consumer, buffer, carried)
    carried: list = field(default_factory=list)    # (inst, buffer, "ring" | "inplace")
    tensor_reads: dict = field(default_factory=dict)
    tensor_writes: dict = field(default_factory=dict)
    rings: dict = field(default_factory=dict)      # loop var -> slots of the declared ring axes over it (storage planning)
    spans: set = field(default_factory=set)        # (inst name, buffer): the block touches only the lanes of its own lane tile

    def producers(self, item, within):
        """Items of loop body `within` whose output `item` reads in the same iteration."""
        found = []
        for x in within:
            if not isinstance(x, Loop) and x.kind.name == "stream":
                RULES.fire("S14")
                continue        # S14: a stream block runs alongside the blocks after it; waited at the end of its scope
            if x is not item and any(not carried and covers(item, c) and covers(x, p) for p, c, _, carried in self.edges):
                found.append(x)
        return found

    def between(self, producer, item):
        """Buffers carrying the same-iteration dependencies of `item` on `producer`."""
        return {b for p, c, b, carried in self.edges if not carried and covers(item, c) and covers(producer, p)}

    def carried_between(self, producer, item):
        """Buffers through which `item` reads what `producer` wrote one iteration earlier."""
        return {b for p, c, b, carried in self.edges if carried and covers(item, c) and covers(producer, p)}

    def written_by(self, item):
        """Names of the buffers an item (a nested loop: any block inside it) writes."""
        if isinstance(item, Loop):
            return set().union(*[self.written_by(x) for x in item.items]) if item.items else set()
        return {n for n, _ in item.writes}

    def ring_capacity(self, name, params, key):
        """Slots the ring of a prefetched buffer may use, when stated: the author's literal extent of a declared
        ring axis, or the configured `prefetch.<buffer>.slots`.  None: the smallest ring the schedule needs."""
        b = self.buffers[name]
        if b.declared:
            axis = next((a for a, (role, _) in b.axes.items() if role == "ring"), None)
            return int(b.dims[axis].size) if axis is not None and b.dims[axis].size.isdigit() else None
        return params.prefetch.get(key, {}).get("slots")

    def ring_loop(self, name):
        """Loop variable whose iterations each own one instance of the buffer (None: one instance, used in place)."""
        b = self.buffers[name]
        if not b.declared:
            return b.loop.var if b.loop is not None else None
        return next((var for role, var in b.axes.values() if role == "ring"), None)

    def reads_previous(self, item, producer):
        """True when `item` reads the instance `producer` wrote one iteration earlier."""
        return any(carried and p is producer and c is item for p, c, _, carried in self.edges)


def covers(item, inst):
    """A nested loop stands for every instance inside it."""
    if item is inst:
        return True
    loop = inst.loop
    while isinstance(item, Loop) and loop is not None:
        if loop is item:
            return True
        loop = loop.parent
    return False


def _dims_of(arg, buffers):
    if arg[0] == "buf":
        return buffers[arg[1]].dims
    if arg[0] == "slice" and arg[1].axes is not None:
        return [a.dim() for a in arg[1].axes]
    raise DepError("shape refers to an argument without a known shape")


def _tuple_dims(node):
    return [Dim(ast.unparse(e)) for e in node.elts]


def _shape(decl, inst, workers, buffers):
    """Evaluate a shape lambda symbolically over the call's bindings."""
    bound = {}
    for a in decl.shape.args.args:
        if a.arg == "nworkers":
            bound[a.arg] = ("scalar", ast.Name(workers))
        elif a.arg in inst.binding:
            bound[a.arg] = inst.binding[a.arg]
        else:
            raise DepError(f"{inst.name}: shape of {decl.formal} refers to unbound formal {a.arg}")

    def element(node):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
            return _dims_of(bound[node.value.value.id], buffers)[node.slice.value]
        node = copy.deepcopy(node)

        class Substitute(ast.NodeTransformer):
            def visit_Name(self, n):
                if n.id in bound:
                    if bound[n.id][0] != "scalar":
                        raise DepError(f"{inst.name}: use {n.id}.shape in a shape, not the buffer itself")
                    return copy.deepcopy(bound[n.id][1])
                return n
        return Dim(ast.unparse(Substitute().visit(node)))

    body = decl.shape.body
    if isinstance(body, ast.Attribute) and body.attr == "shape":
        return list(_dims_of(bound[body.value.id], buffers))
    if isinstance(body, ast.Tuple):
        return [element(e) for e in body.elts]
    raise DepError(f"{inst.name}: shape lambda must return x.shape or a tuple")


def _operand(node):
    return node.value.id if isinstance(node, ast.Subscript) else node.id


def _loop_names(node, loopvars, lets):
    """Loop variables an expression depends on, through scalar statements."""
    found = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            found |= {n.id} & loopvars
            found |= lets.get(n.id, set())
    return found


def analyze(prog, workers, tensors):
    """tensors: {name: {"dtype", "layout"?, "shape"?}}"""
    deps = Deps()
    loopvars, lets, buffer_vars = {l.var for l in prog.loops}, {}, {}

    def tile_spec(text):
        """(layout text, generated-layout spec) for `W.tile_layout(...)`."""
        node = ast.parse(text, mode="eval").body
        if isinstance(node, ast.Call) and ast.unparse(node.func) == f"{prog.w}.tile_layout":
            spec = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
            if node.args:
                spec["order"] = node.args[0].value
            spec.setdefault("order", "row")
            return None, spec
        return text, None
    buffers = deps.buffers
    # D5: a name assigned by more than one statement is a carried value: the first
    # statement initialises it, the one inside the loop produces one instance per iteration.
    writers = {}
    for inst in prog.insts:
        for name in inst.outs:
            writers.setdefault(name, []).append(inst)
    for name, insts in writers.items():
        if len(insts) == 2:
            RULES.fire("D5")
        if len(insts) > 2 or (len(insts) == 2 and not insts[0].name.startswith("state:")):
            raise DepError(f"{name}: a carried value is one state declaration plus one producer")
    defined_at = {}
    # entry tables: one declared buffer per field (D6); several blocks write it in place
    for table, fields in prog.tables.items():
        RULES.fire("D6")
        for name, (dtype, layout, shape, storage) in fields.items():
            text, spec = tile_spec(ast.unparse(layout))
            buffers[f"{table}.{name}"] = Buffer(f"{table}.{name}", None, dtype, text, [Dim(ast.unparse(e)) for e in shape.elts], None,
                                                 owner=prog.root, tile=spec, declared=True, storage=storage, record=table)
            for axis, e in enumerate(shape.elts):       # an axis the generator sizes: `loop.slots`, `loop.lanes`
                if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id in loopvars and e.attr in ("slots", "lanes"):
                    buffers[f"{table}.{name}"].axes[axis] = ("ring" if e.attr == "slots" else "lane", e.value.id)
    primary = next(iter(prog.tables), None)
    touched = {}        # declared buffer -> [(inst, "r" | "w" | "p", region)] in program order
    lane_of = lambda inst: next((l.var for l in reversed(inst.loop.chain()) if l.lanes), None)

    def access(node, inst):
        """`table.field[...]` or `tensor[...]` -> (name, region); notes ring and lane axes of a field."""
        items = []
        if isinstance(node, ast.Subscript):
            items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            node = node.value
        if isinstance(node, ast.Name):
            if node.id not in prog.tensors:
                raise DepError(f"line {inst.line}: {node.id} is neither a table field nor a tensor")
            return node.id, Slice(node.id, None)
        name = f"{node.value.id}.{node.attr}"
        if name not in buffers:
            raise DepError(f"line {inst.line}: {name} is not a field of a buffer table")
        intervals = []
        for axis, i in enumerate(items):
            if isinstance(i, ast.Slice):
                lo = i.lower.value if isinstance(i.lower, ast.Constant) else (0 if i.lower is None else None)
                intervals.append((lo, i.upper.value if isinstance(i.upper, ast.Constant) else None))
            elif isinstance(i, ast.Attribute) and isinstance(i.value, ast.Name) and i.attr == "slot" and i.value.id in loopvars:
                role(buffers[name], axis, ("ring", i.value.id), inst)
            elif any(isinstance(n, ast.Attribute) and n.attr == "lane" and ast.unparse(n.value) == prog.w for n in ast.walk(i)):
                role(buffers[name], axis, ("lane", lane_of(inst)), inst)
        return name, (Part(intervals) if intervals else None)

    def role(buffer, axis, value, inst):
        if buffer.axes.setdefault(axis, value) != value:
            raise DepError(f"{inst.name}: axis {axis} of {buffer.name} is used as {value} and as {buffer.axes[axis]}")

    def field_spec(text, inst):
        if text.endswith("@lanes"):
            # the block states that it touches only the lanes of its own lane tile of this field
            text = text[:-len("@lanes")]
            deps.spans.add((inst.name, text if "." in text else f"{primary}.{text}"))
        node = ast.parse(text if "." in text.split("[")[0] else f"{primary}.{text}", mode="eval").body
        return access(node, inst)

    def new(name, inst, dtype, layout, dims, **extra):
        if len(writers.get(name, [])) == 2 and inst is writers[name][1]:
            first = buffers[name]              # keep the declared buffer, the loop statement produces it
            first.producer, first.loop, first.ring_loop = inst, inst.loop, inst.loop
            return first
        layout, spec = tile_spec(layout)
        buffers[name] = Buffer(name, inst, dtype, layout or f"{name}_layout", dims, inst.loop, owner=inst.loop, tile=spec, **extra)
        return buffers[name]

    for inst in prog.insts:
        reads, writes = [], []
        kind = inst.kind.name
        if inst.name.startswith("let:"):
            pass
        elif inst.name.startswith("state:"):
            call = inst.expr
            kw = {k.arg: k.value for k in call.keywords}
            new(inst.outs[0], inst, call.args[1].value, ast.unparse(kw["layout"]) if "layout" in kw else ROW_LAYOUT,
                _tuple_dims(call.args[0]), init=ast.unparse(kw["init"]) if "init" in kw else None)
            writes.append((inst.outs[0], None))
        elif inst.calls:
            # destination-form submits: the first operand is written, the others are read
            for call in inst.calls:
                (dst, *sources) = [access(a, inst) for a in call.args]
                writes.append(dst)
                reads += sources
        elif inst.tasks:
            declared = {key: [field_spec(t, inst) for t in inst.fields.get(key, ())] for key in ("reads", "writes", "updates")}
            reads += declared["reads"] + declared["updates"]
            writes += declared["writes"] + declared["updates"]
            uses = []
            for call in inst.tasks:
                helper = prog.functions[ast.unparse(call.func)]
                tables = {a.arg: actual.id for a, actual in zip(helper.args.args, call.args)
                          if isinstance(actual, ast.Name) and actual.id in prog.tables}
                uses += scan_body(prog, helper, tables)
            inst.scan = uses
            inst.peeks = check_uses(prog, inst.name, uses, declared, (), buffers)
        elif inst.callee is not None and any(a[0] == "table" for a in inst.args):
            block = inst.callee
            free = list(block.formals)
            if len(free) != len(inst.args):
                raise DepError(f"line {inst.line}: {block.name} takes {free}, got {len(inst.args)} arguments")
            inst.binding = dict(zip(free, inst.args))
            declared = {key: [field_spec(t, inst) for t in names]
                        for key, names in (("reads", block.fields["reads"]), ("writes", block.writes), ("updates", block.updates))}
            reads += declared["reads"] + declared["updates"]
            writes += declared["writes"] + declared["updates"]
            reads += [(a[1].tensor, a[1]) for a in inst.args if a[0] == "slice"]
            inst.peeks = check_fields(prog, inst, declared, buffers, role, lane_of(inst))
        elif inst.callee is not None:
            block = inst.callee
            free = [f for f in block.formals if f not in block.out and f not in block.scratch]
            if len(free) != len(inst.args):
                raise DepError(f"line {inst.line}: {block.name} takes {free}, got {len(inst.args)} arguments")
            inst.binding = dict(zip(free, inst.args))
            for formal, arg in inst.binding.items():
                if arg[0] in ("buf", "view"):
                    reads.append((arg[1], None))
                    if formal in block.updates:
                        writes.append((arg[1], None))
                elif arg[0] == "slice":
                    (writes if formal in block.writes else reads).append((arg[1].tensor, arg[1]))
            if len(block.out) != len(inst.outs):
                raise DepError(f"line {inst.line}: {block.name} produces {len(block.out)} buffers")
            for formal, decl in block.scratch.items():
                fields = {formal: decl} if isinstance(decl, BufDecl) else {f"{formal}.{k}": d for k, d in decl.items()}
                for name, d in fields.items():
                    if name not in buffers:
                        buffers[name] = Buffer(name, inst, d.dtype, d.layout, _shape(d, inst, workers, buffers), inst.loop,
                                               role="scratch", init=d.init, owner=inst.loop,
                                               record=None if isinstance(decl, BufDecl) else formal)
                inst.binding[formal] = ("scratch", formal)
            for (formal, decl), name in zip(block.out.items(), inst.outs):
                new(name, inst, decl.dtype, decl.layout, _shape(decl, inst, workers, buffers), init=decl.init)
                inst.binding[formal] = ("buf", name)
                writes.append((name, None))
        elif kind == "fetch":
            src = inst.args[0][1]
            reads.append((src.tensor, src))
            given = inst.kwargs.get("shape") or inst.kwargs.get("pad")
            dims = _tuple_dims(given) if given is not None else _dims_of(inst.args[0], buffers)
            new(inst.outs[0], inst, tensors[src.tensor]["dtype"], tensors[src.tensor].get("layout", ROW_LAYOUT), dims,
                init=ast.unparse(inst.kwargs["fill"]) if "fill" in inst.kwargs else None)
            writes.append((inst.outs[0], None))
        elif kind == "store":
            reads.append((inst.args[1][1], None))
            writes.append((inst.args[0][1].tensor, inst.args[0][1]))
        elif kind == "matrix":   # operand roles and the output shape follow the hardware rule
            operands = [a[1] for a in inst.args]
            prefix = [_operand(e) for e in inst.kwargs["prefix"].elts] if "prefix" in inst.kwargs else []
            reads += [(name, None) for name in operands + prefix]
            if "shape" in inst.kwargs:
                dims, dtype = _tuple_dims(inst.kwargs["shape"]), "float16"
            else:
                lhs, rhs = (buffers[n] for n in operands[:2])
                transposed = "transpose_rhs" in inst.kwargs and ast.literal_eval(inst.kwargs["transpose_rhs"])
                dims, dtype = [lhs.dims[0], rhs.dims[0 if transposed else 1]], lhs.dtype
            layout = ast.unparse(inst.kwargs["out_layout"]) if "out_layout" in inst.kwargs else MATMUL_OUT_LAYOUT
            new(inst.outs[0], inst, dtype, layout, dims)
            writes.append((inst.outs[0], None))
        inst.reads, inst.writes = reads, writes
        # loop variables the inputs depend on (for blocks whose work does not change with an outer loop)
        depend = set()
        if inst.name.startswith("let:"):
            depend = _loop_names(inst.expr.value, loopvars, lets)
            for t in inst.expr.targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        lets[n.id] = depend
        for arg in inst.args:
            if arg[0] == "scalar":
                depend |= _loop_names(arg[1], loopvars, lets)
            elif arg[0] == "slice" and arg[1].axes:
                for a in arg[1].axes:
                    depend |= {a.tile} if a.tile else set()
                    for text in (a.lo, a.hi, a.index):
                        if text:
                            depend |= _loop_names(ast.parse(text, mode="eval").body, loopvars, lets)
            elif arg[0] in ("buf", "view"):
                depend |= buffer_vars.get(arg[1], set())
        inst.depvars = depend
        for name in inst.outs:
            buffer_vars[name] = depend
        for name, region in reads + [(n, r) for n, r in getattr(inst, "peeks", [])]:
            if name in buffers and buffers[name].declared:
                peek = (name, region) not in reads
                if not peek:
                    if any(mode == "w" and x is not inst and regions_overlap(part, region) for x, mode, part in touched.get(name, [])):
                        RULES.fire("D8")
                    # D8: every earlier writer of an overlapping region is a producer (no instance replaces another)
                    deps.edges += [(x, inst, name, False) for x, mode, part in touched.get(name, [])
                                   if mode == "w" and x is not inst and regions_overlap(part, region)]
                    buffers[name].readers.append(inst)
                touched.setdefault(name, []).append((inst, "p" if peek else "r", region))
        for name, region in reads:
            if name in buffers and buffers[name].declared:
                continue
            if name in prog.tensors:
                deps.tensor_reads.setdefault(name, []).append(inst)
                continue
            if name not in buffers:
                raise DepError(f"line {inst.line}: {name} is read before any statement defines it")
            ring = writers.get(name, [None, None])[1] if len(writers.get(name, [])) == 2 else None
            if ring is not None and covers(ring.loop, inst) and name not in defined_in_iteration(defined_at, name, ring):
                # read inside the ring loop before this iteration's producer ran: previous instance
                deps.edges.append((ring, inst, name, True))
                if not any(i is inst and b == name for i, b, _ in deps.carried):
                    deps.carried.append((inst, name, "ring"))
                if name in defined_at:      # and it needs the initial value to exist
                    deps.edges.append((defined_at[name], inst, name, False))
                continue
            buffers[name].readers.append(inst)
            deps.edges.append((defined_at[name], inst, name, False))
        for name, region in writes:
            if name in buffers and buffers[name].declared:
                # D9: a write in place stays behind every earlier block that reads, writes or inspects the region
                if any(x is not inst and regions_overlap(part, region) for x, mode, part in touched.get(name, [])):
                    RULES.fire("D9")
                deps.edges += [(x, inst, name, False) for x, mode, part in touched.get(name, [])
                               if x is not inst and regions_overlap(part, region)]
                touched.setdefault(name, []).append((inst, "w", region))
                buffers[name].writers.append((inst, region))
                continue
            if name in prog.tensors:
                deps.tensor_writes.setdefault(name, []).append(inst)
                continue
            if name in inst.outs or inst.name.startswith("state:"):
                defined_at[name] = inst
            else:                           # in-place update of a state
                if buffers[name].producer.loop is not inst.loop:
                    deps.carried.append((inst, name, "inplace"))
                defined_at[name] = inst
    # D10: a declared buffer read at or before its writer in program order, inside a common loop, sees the
    # previous iteration's content
    order = {inst: n for n, inst in enumerate(prog.insts)}
    for name, entries in touched.items():
        for reader, mode, region in entries:
            if mode != "r":
                continue
            for writer, wmode, part in entries:
                if wmode == "w" and order[writer] >= order[reader] and regions_overlap(part, region) \
                        and set(writer.loop.chain()) & set(reader.loop.chain()):
                    deps.edges.append((writer, reader, name, True))
                    RULES.fire("D10")
    check_streams(prog, deps)
    return deps


WRITTEN_OPERANDS = {"store_vector": (0,), "fill": (0,), "hmx_scales": (0,), "pack_f32_row_tiles": (1, 2, 3), "gather_vector": (1,),
                    "copy": (1,), "convert_layout": (1,), "scatter_diagonal": (0,), "zip_store": (0,), "atomic_store": (0,)}


def dispatch_call(n, h, prog):
    return ast.unparse(n.func) in (f"{h}.work_run", f"{h}.hmx_run") and n.args and isinstance(n.args[0], ast.Name) \
        and n.args[0].id in prog.functions


def scan_body(prog, node, tables):
    """How a worker body (with the helpers it calls) uses table fields.  tables: {local name: table name}.
    Returns [(field name, "read" | "write" | "peek" | "pass", subscript items)] in source order.  The operand
    roles are those of the H operations (written operand positions; `dst=` is always written)."""
    h, found = prog.h, []

    def root(n):
        items = []
        while True:
            if isinstance(n, ast.Subscript):
                items = n.slice.elts if isinstance(n.slice, ast.Tuple) else [n.slice]
                n = n.value
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("transpose", "reshape"):
                n = n.func.value
            else:
                break
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in tables:
            return f"{tables[n.value.id]}.{n.attr}", items
        return None, items

    def operand(n, mode):
        name, items = root(n)
        if name is None:
            return visit(n, "read" if mode != "peek" else "peek")
        found.append((name, mode, items))
        for i in items:
            visit(i, "read")

    def visit(n, mode="read"):
        if isinstance(n, ast.Call):
            callee = ast.unparse(n.func)
            if callee.startswith(f"{h}.") and not dispatch_call(n, h, prog):
                op = callee[len(h) + 1:]
                peek = op == "trace_buffer"
                for position, a in enumerate(n.args):
                    operand(a, "peek" if peek else "write" if position in WRITTEN_OPERANDS.get(op, ()) else "read")
                for k in n.keywords:
                    operand(k.value, "peek" if peek else "write" if k.arg == "dst" else "read")
                return
            dispatch = callee in (f"{h}.work_run", f"{h}.hmx_run") and n.args and isinstance(n.args[0], ast.Name) \
                and n.args[0].id in prog.functions
            if callee in prog.functions or dispatch:
                # a helper (or a worker the body dispatches) is part of the body
                helper = prog.functions[n.args[0].id if dispatch else callee]
                formals = [a.arg for a in helper.args.args][2 if dispatch else 0:]
                actuals = n.args[(2 if callee.endswith("work_run") else 1) if dispatch else 0:]
                inner = {}
                for formal, a in zip(formals, actuals):
                    if isinstance(a, ast.Name) and a.id in tables:
                        inner[formal] = tables[a.id]
                    else:
                        operand(a, "pass")
                if inner:
                    found.extend(scan_body(prog, helper, inner))
                return
        if isinstance(n, (ast.Assign, ast.AugAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                if root(t)[0]:
                    operand(t, "write")
            if isinstance(n, ast.Assign) and isinstance(n.value, (ast.Attribute, ast.Subscript)) and root(n.value)[0] \
                    and not (isinstance(n.value, ast.Attribute) and n.value.attr == "shape"):
                found.append((root(n.value)[0], "alias", root(n.value)[1]))     # a local name now stands for the field
            return visit(n.value, mode)
        if isinstance(n, ast.Attribute) and n.attr == "shape" and root(n.value)[0]:
            return          # the shape of a field is not an access
        name, _ = root(n)
        if name is not None and isinstance(n, (ast.Attribute, ast.Subscript, ast.Call)):
            return operand(n, mode)
        for child in ast.iter_child_nodes(n):
            visit(child, mode)

    for statement in node.body:
        visit(statement)
    return found


def check_fields(prog, inst, declared, buffers, role, lane):
    """D7: the fields a block declares are the fields its body uses, in the declared direction.  Returns the
    fields the body only inspects (H.trace_buffer): not data reads, but a later write must not overtake them."""
    block = inst.callee
    tables = {formal: arg[1] for formal, arg in inst.binding.items() if arg[0] == "table"}
    uses = scan_body(prog, block.node, tables)
    inst.scan = uses
    peeks = check_uses(prog, block.name, uses, declared, block.fields["protocol"], buffers)
    # axis roles seen in the body: `tid` indexes a lane axis, a formal bound to `loop.slot` a ring axis
    slots = {formal: arg[1].value.id for formal, arg in inst.binding.items()
             if arg[0] == "scalar" and isinstance(arg[1], ast.Attribute) and arg[1].attr == "slot" and isinstance(arg[1].value, ast.Name)}
    for n, mode, items in uses:
        if n in buffers and block.engine != "hmx_thread":
            for axis, i in enumerate(items):
                if isinstance(i, ast.Name) and i.id == "tid" and lane and not block.inline:
                    buffers[n].axes.setdefault(axis, ("lane", lane))
                elif isinstance(i, ast.Name) and i.id in slots:
                    buffers[n].axes.setdefault(axis, ("ring", slots[i.id]))
    return peeks


def check_uses(prog, label, uses, declared, protocol, buffers):
    RULES.fire("D7")
    block = type("Named", (), {"name": label})
    primary = next(iter(prog.tables))
    names = lambda key: {n for n, _ in declared[key]}
    listed = names("reads") | names("writes") | names("updates")
    mine = lambda n: n.startswith(primary + ".")
    used = {n for n, mode, _ in uses if mode != "peek" and mine(n)}
    short = lambda xs: sorted(x.split(".", 1)[1] for x in xs)
    if used - listed:
        raise DepError(f"{block.name}: body uses undeclared fields {short(used - listed)}")
    if {n for n in listed if mine(n)} - used:
        raise DepError(f"{block.name}: declares fields the body never uses {short({n for n in listed if mine(n)} - used)}")
    first = {}
    for n, mode, _ in uses:
        if mode != "peek":
            first.setdefault(n, mode)
    written = {n for n, mode, _ in uses if mode in ("write", "pass")}
    surely_written = {n for n, mode, _ in uses if mode == "write"}
    wrong = sorted(n for n in surely_written if n in names("reads") and n not in names("writes") | names("updates"))
    if wrong:
        raise DepError(f"{block.name}: body writes {short(wrong)}, declared as read only")
    wrong = sorted(n for n in (names("writes") | names("updates")) if mine(n) and n not in written)
    if wrong:
        raise DepError(f"{block.name}: declares writes of {short(wrong)}, the body only reads them")
    return sorted({(n, None) for n, mode, _ in uses if mode == "peek" and n in buffers})


def check_streams(prog, deps):
    """S14 is sound only if the blocks after a stream block do not depend on what it writes, unless both
    declare the field as synchronised by their own protocol; a kernel cannot mix stream blocks and products."""
    streams = [i for i in prog.insts if i.kind.name == "stream"]
    if streams and any(i.kind.engine == "hmx" for i in prog.insts):
        raise DepError("a kernel with a block on the matrix thread cannot also submit matrix products")
    primary = next(iter(prog.tables), None)
    for s in streams:
        mine = {n for n, _ in s.writes}
        shared = {f"{primary}.{t}" for t in s.callee.fields["protocol"]}
        for other in prog.insts[prog.insts.index(s) + 1:]:
            if other.callee is None:
                continue
            clash = {n for n, _ in other.reads + other.writes} & (mine | {n for n, _ in s.reads} & {n for n, _ in other.writes})
            theirs = {f"{primary}.{t}" for t in other.callee.fields.get("protocol", ())}
            if clash - (shared & theirs):
                raise DepError(f"{other.name} runs alongside stream block {s.name} and shares "
                               f"{sorted(clash - (shared & theirs))} with it; neither block declares them in protocol=")


def defined_in_iteration(defined_at, name, ring):
    """{name} once the ring producer has run in the current iteration (program order)."""
    return {name} if defined_at.get(name) is ring else set()
