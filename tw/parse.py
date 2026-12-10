"""Pass 1: source -> loop tree and block instances (kind identified from the spelling)."""
from __future__ import annotations

import ast
from pathlib import Path

from .ir import RULES, Axis, BlockDef, BufDecl, Inst, KINDS, Loop, Program, Slice


class ParseError(ValueError):
    pass


def _call_name(node):
    return ast.unparse(node.func) if isinstance(node, ast.Call) else None


def _decorator(fn, prefix):
    for d in fn.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        if ast.unparse(target) == prefix:
            return d
    return None


def _buf(formal, value, w, where):
    if _call_name(value) != f"{w}.buf" or len(value.args) != 2:
        raise ParseError(f"{where}: expected {w}.buf(dtype, layout, shape=lambda ...)")
    kw = {k.arg: k.value for k in value.keywords}
    if not isinstance(kw.get("shape"), ast.Lambda):
        raise ParseError(f"{where}: shape= must be a lambda over the block's formals")
    return BufDecl(formal, value.args[0].value, ast.unparse(value.args[1]), kw["shape"],
                   ast.unparse(kw["init"]) if "init" in kw else None)


def _buf_decls(node, w, where):
    if node is None:
        return {}
    if not isinstance(node, ast.Dict):
        raise ParseError(f"{where}: expected a dict {{formal: {w}.buf(...)}}")
    decls = {}
    for key, value in zip(node.keys, node.values):
        if _call_name(value) == f"{w}.record":
            decls[key.value] = {k.arg: _buf(k.arg, k.value, w, where) for k in value.keywords}
        else:
            decls[key.value] = _buf(key.value, value, w, where)
    return decls


def parse(path):
    path = Path(path)
    tree = ast.parse(path.read_text(), filename=str(path))
    h = w = None
    imports = []
    for n in tree.body:
        if isinstance(n, ast.ImportFrom):
            alias = n.names[0].asname or n.names[0].name
            if n.module == "tilelang.hexagon":
                h = alias
            elif n.module and n.module.split(".")[-1] == "tw":
                w = alias
                continue
            imports.append(ast.unparse(n))
    if not h or not w:
        raise ParseError("input must import the H language and the tw language")
    prog = Program(str(path), h, w, imports, [], {}, [], {})
    kernel = None
    for n in tree.body:
        if isinstance(n, ast.Assign):
            name = n.targets[0].id
            prog.consts.append((name, ast.unparse(n)))
            if _call_name(n.value) and _call_name(n.value).startswith(f"{h}.layout."):
                prog.layouts[name] = n.value.func.attr
        elif isinstance(n, ast.FunctionDef):
            block = _decorator(n, f"{w}.block") or _decorator(n, f"{w}.fragment")
            if block is not None:
                inline = _decorator(n, f"{w}.fragment") is not None
                kw = {k.arg: k.value for k in block.keywords} if isinstance(block, ast.Call) else {}
                formals = [a.arg for a in n.args.args]
                if not inline:
                    if formals[:2] != ["tid", "nworkers"]:
                        raise ParseError(f"{n.name}: a block is an H worker; formals start with (tid, nworkers)")
                    formals = formals[2:]
                names = lambda key: tuple(e.value for e in kw[key].elts) if key in kw else ()
                prog.blocks[n.name] = BlockDef(
                    n.name, n, formals, _buf_decls(kw.get("out"), w, n.name), _buf_decls(kw.get("scratch"), w, n.name),
                    names("writes"), kw.get("work"), names("updates"), kw.get("threads"),
                    kw["tail"].value if "tail" in kw else "shared", inline, names("pad_tail"),
                    dict(reads=names("reads"), protocol=names("protocol")),
                    kw["engine"].value if "engine" in kw else "workers")
            elif _decorator(n, f"{w}.kernel") is not None:
                kernel = n
            else:
                prog.helpers.append(ast.unparse(n))
            prog.functions[n.name] = n
    if kernel is None:
        raise ParseError(f"no @{w}.kernel entry")
    prog.name = kernel.name
    args = kernel.args.args
    defaults = [None] * (len(args) - len(kernel.args.defaults)) + list(kernel.args.defaults)
    for a, d in zip(args, defaults):
        annotation = ast.unparse(a.annotation) if a.annotation else ""
        if annotation.startswith(f"{h}.Tensor"):
            prog.tensors.append(a.arg)
        default = ast.literal_eval(d) if d is not None else None
        prog.params.append((a.arg, ast.unparse(a) + ("" if d is None else f" = {ast.unparse(d)}" if a.annotation
                                                       else f"={ast.unparse(d)}"),
                            default, annotation.startswith(f"{h}.Dynamic")))
    decorator = _decorator(kernel, f"{w}.kernel")
    if isinstance(decorator, ast.Call):
        for k in decorator.keywords:
            if k.arg != "marks" or not isinstance(k.value, ast.Constant) or k.value.value not in [a.arg for a in args]:
                raise ParseError(f"@{w}.kernel: the only option is marks=\"<entry parameter>\"")
            prog.marks = k.value.value
    prog.root = Loop("", "1", mode="root")
    body = _Body(prog, kernel)
    body.statements(kernel.body, prog.root, prog.root.items)
    return prog


class _Body:
    def __init__(self, prog, kernel):
        self.prog = prog
        w = prog.w
        # Every name a block statement assigns is a buffer, wherever it is read (a read
        # before the definition is the value of the previous iteration).
        self.buffers = set()
        self.tables = {s.targets[0].id for s in ast.walk(kernel)
                       if isinstance(s, ast.Assign) and _call_name(s.value) == f"{w}.record"}
        for s in ast.walk(kernel):
            if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call):
                name = _call_name(s.value)
                if name in prog.blocks or name in (f"{w}.fetch", f"{w}.matmul", f"{w}.state"):
                    target = s.targets[0]
                    self.buffers.update(e.id for e in target.elts) if isinstance(target, ast.Tuple) \
                        else self.buffers.add(target.id)

    def statements(self, stmts, loop, out):
        w = self.prog.w
        for s in stmts:
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                continue
            if isinstance(s, ast.Assign) and _call_name(s.value) == f"{w}.record":
                # entry buffer table: storage declared once, reached by the blocks as table.field
                table = self.prog.tables.setdefault(s.targets[0].id, {})
                for k in s.value.keywords:
                    if _call_name(k.value) != f"{w}.buf" or len(k.value.args) != 3:
                        raise ParseError(f"line {s.lineno}: table field {k.arg}: expected {w}.buf(dtype, layout, shape)")
                    dtype, layout, shape = k.value.args
                    storage = next((x.value.value for x in k.value.keywords if x.arg == "storage"), "vtcm")
                    table[k.arg] = (dtype.value, layout, shape, storage)
                continue
            if isinstance(s, ast.For) and _call_name(s.iter) == f"{w}.each" and s.body and all(
                    isinstance(x, ast.Expr) and self.submit(x.value) for x in s.body):
                # the same submit repeated over a plain index is one async item (S13)
                RULES.fire("S13")
                calls = [x.value for x in s.body]
                kind = self.submit(calls[0])
                out.append(self.item(f"{kind}:{self.field(calls[0].args[0])}", "matrix" if kind == "batch" else "fetch", loop, s.lineno,
                                     calls, "repeat", over=(s.target.id, s.iter.args[0])))
                continue
            if isinstance(s, ast.With) and _call_name(s.items[0].context_expr) == f"{w}.tasks":
                head = s.items[0].context_expr
                calls = [x.value for x in s.body if isinstance(x, ast.Expr) and isinstance(x.value, ast.Call)]
                if len(calls) != len(s.body) or not all(_call_name(c) in self.prog.functions for c in calls):
                    raise ParseError(f"line {s.lineno}: `with {w}.tasks(name)` holds calls of H functions")
                inst = Inst(f"tasks:{head.args[0].value}", KINDS["vector"], None, [], {}, [], loop, s.lineno, tasks=calls,
                            fields={k.arg: tuple(e.value for e in k.value.elts) for k in head.keywords})
                self.prog.insts.append(inst)
                out.append(inst)
                continue
            if isinstance(s, ast.With):
                head = s.items[0].context_expr
                kw = {k.arg: ast.literal_eval(k.value) for k in head.keywords}
                calls = [x.value for x in s.body if isinstance(x, ast.Expr)]
                if _call_name(head) not in (f"{w}.group", f"{w}.batch") or len(calls) != len(s.body) or not all(self.submit(c) for c in calls):
                    raise ParseError(f"line {s.lineno}: expected `with {w}.group(name)` / `with {w}.batch(name)` around submits")
                batch = _call_name(head) == f"{w}.batch"
                out.append(self.item(f"{'batch' if batch else 'fetch'}:{head.args[0].value}", "matrix" if batch else "fetch", loop, s.lineno,
                                     calls, "batch" if batch else "group", per_lane=kw.get("per_lane", False)))
                continue
            if isinstance(s, ast.Expr) and self.submit(s.value) and _call_name(s.value) != f"{w}.matmul":
                call = s.value
                if _call_name(call) == f"{w}.store":
                    out.append(self.item(f"store:{call.args[0].value.id}", "store", loop, s.lineno, [call], None))
                else:
                    out.append(self.item(f"fetch:{self.field(call.args[0])}", "fetch", loop, s.lineno, [call], "group"))
                continue
            if isinstance(s, ast.For) and _call_name(s.iter) == f"{w}.steps":
                # one step per (outer index, lane tile): `for st in W.steps(count, lanes=extent)`
                lanes = next(k.value for k in s.iter.keywords if k.arg == "lanes")
                child = Loop(s.target.id, ast.unparse(lanes), parent=loop, mode="tiles", lanes=True, steps=ast.unparse(s.iter.args[0]))
                self.prog.loops.append(child)
                out.append(child)
                self.statements(s.body, child, child.items)
                continue
            if isinstance(s, ast.For) and _call_name(s.iter) in (f"{w}.tiles", f"{w}.each"):
                kw = {k.arg: ast.literal_eval(k.value) for k in s.iter.keywords}
                child = Loop(s.target.id, ast.unparse(s.iter.args[0]), parent=loop,
                             mode=s.iter.func.attr, exact=kw.get("exact", False), lanes=kw.get("lanes", False))
                self.prog.loops.append(child)
                out.append(child)
                self.statements(s.body, child, child.items)
                continue
            if isinstance(s, ast.Expr) and _call_name(s.value) == f"{w}.reserve_vtcm" and loop.mode == "root":
                self.prog.reserve = ast.unparse(s.value.args[0])   # resource statement, passed through
                continue
            call, outs = None, []
            if isinstance(s, ast.Assign):
                target = s.targets[0]
                outs = [e.id for e in target.elts] if isinstance(target, ast.Tuple) else [target.id]
                name = _call_name(s.value)
                if name in self.prog.blocks or (name or "").startswith(f"{w}."):
                    call = s.value
                else:   # coordinator scalar statement, copied through
                    inst = Inst(f"let:{outs[0]}", KINDS["coord"], None, [], {}, [], loop, s.lineno, expr=s)
                    self.prog.insts.append(inst)
                    out.append(inst)
                    continue
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
                call = s.value
            if call is None:
                raise ParseError(f"line {s.lineno}: unsupported statement; wrap it in a @{w}.fragment")
            out.append(self.instance(call, outs, loop, s.lineno))

    def is_field(self, node):
        while isinstance(node, ast.Subscript):
            node = node.value
        return isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in self.tables

    def field(self, node):
        while isinstance(node, ast.Subscript):
            node = node.value
        return node.attr

    def submit(self, call):
        """Destination form of a submit, `W.matmul(dst, lhs, rhs)` / `W.fetch(dst, src)` / `W.store(dst, src)` over
        table fields: "batch" | "fetch" | "store", else None."""
        name, w = _call_name(call), self.prog.w
        if name == f"{w}.matmul" and len(call.args) == 3 and self.is_field(call.args[0]):
            return "batch"
        if name == f"{w}.fetch" and len(call.args) == 2 and self.is_field(call.args[0]):
            return "fetch"
        if name == f"{w}.store" and len(call.args) == 2 and self.is_field(call.args[1]):
            return "store"
        return None

    def item(self, label, kind, loop, line, calls, grouping, over=None, per_lane=False):
        taken = sum(1 for i in self.prog.insts if i.name.split("#")[0] == label)
        inst = Inst(label if not taken else f"{label}#{taken + 1}", KINDS[kind], None, [], {}, [], loop, line,
                    calls=calls, grouping=grouping, over=over, per_lane=per_lane)
        self.prog.insts.append(inst)
        return inst

    def instance(self, call, outs, loop, line):
        w, name = self.prog.w, _call_name(call)
        loops = {l.var for l in loop.chain() if l.mode == "tiles"}
        args = [self.arg(a, loops) for a in call.args]
        kwargs = {k.arg: k.value for k in call.keywords}
        callee = None
        if name == f"{w}.fetch":
            kind, label = KINDS["fetch"], f"fetch:{outs[0]}"
        elif name == f"{w}.store":
            kind, label = KINDS["store"], f"store:{args[0][1].tensor}"
        elif name == f"{w}.matmul":
            kind, label = KINDS["matrix"], f"matmul:{outs[0]}"
        elif name == f"{w}.state":
            kind, label = KINDS["coord"], f"state:{outs[0]}"
            args = []
        elif name in self.prog.blocks:
            callee = self.prog.blocks[name]
            kind, label = KINDS["coord" if callee.inline else "stream" if callee.engine == "hmx_thread" else "vector"], name
        else:
            raise ParseError(f"line {line}: {name} is neither a {w}.* element nor a @{w}.block")
        taken = sum(1 for i in self.prog.insts if i.name.split("#")[0] == label)
        inst = Inst(label if not taken else f"{label}#{taken + 1}", kind, callee, args, kwargs, outs, loop, line,
                    expr=call if name == f"{w}.state" else None)
        self.prog.insts.append(inst)
        return inst

    def arg(self, node, loops):
        tensors = self.prog.tensors
        if isinstance(node, ast.Name) and node.id in self.tables:
            return ("table", node.id)
        if isinstance(node, ast.Name) and node.id in self.buffers:
            return ("buf", node.id)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in self.buffers:
            return ("view", node.value.id, node.slice)
        base = node.value if isinstance(node, ast.Subscript) else node
        if isinstance(base, ast.Name) and base.id in tensors:
            if isinstance(node, ast.Name):
                return ("slice", Slice(node.id, None))       # the whole tensor
            items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            axes = []
            for item in items:
                if isinstance(item, ast.Name) and item.id in loops:
                    axes.append(Axis(tile=item.id))
                elif isinstance(item, ast.Slice):
                    axes.append(Axis(lo=ast.unparse(item.lower) if item.lower else None,
                                     hi=ast.unparse(item.upper) if item.upper else None))
                else:
                    axes.append(Axis(index=ast.unparse(item)))
            return ("slice", Slice(node.value.id, axes))
        return ("scalar", node)
