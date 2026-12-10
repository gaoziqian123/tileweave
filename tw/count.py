"""Uniform counting for the report (not part of the generator).

usage: python3 -m tw.count RESULT_ROOT [KERNEL=HANDWRITTEN_KERNEL.py ...]

Unit: source lines that are neither blank nor a comment.  The same code counts all 11 kernels.

  author side (the TileWeave input)
    entry      body of the @TW.kernel function (buffer-table lines included)
    decl       lines of @TW.block / @TW.fragment decorators
    fragment   bodies of @TW.fragment functions
    config     leaf values of tw/configs/<kernel>.json
    total      the sum of the four
  handwritten side
    entry      body of the entry function
    helpers    bodies of the functions the entry calls by name, transitively (not the workers it dispatches)
    total      the sum of the two
  not counted on either side: worker bodies (both versions contain the same ones, including the two protocol
  workers of dsa_indexer), module-level layout constants (listed separately), the compile case files
  (configs/<kernel>.case.json: the shapes both versions are compiled with).

  generated entry, statement by statement (AST statement nodes)
    verbatim     text equal to a statement of the input entry
    translated   stands for one author statement: a block dispatch, a product, a transfer, a loop, the buffer
                 table.  Per kind at most as many as the author wrote; further copies of the same author
                 statement (prologue, epilogue, full/short tile sites) count as added
    added        everything else: waits, tickets, slot and index bindings, guards, zero fills, lane loops,
                 allocations of derived buffers, layout annotations, marks, drain
  handwritten scheduling statements: the statements of entry + helpers that are not a dispatch, an allocation,
  a layout annotation or a plain scalar the input also has -- i.e. submits, waits, tickets, bindings, guards, loops.
"""
from __future__ import annotations

import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(os.environ.get("TILELANG_ROOT", "../tilelang"), "examples/hexagon")
KERNELS = ["gemm_prefill", "gemm_prefill_packed", "gemm_pack_weight", "gemm_decode", "fa_decode", "fa_prefill",
           "gdn_decode", "gdn_prefill", "kda_prefill", "mamba2_prefill", "dsa_indexer"]
ENTRY = {"dsa_indexer": "dsa_indexer_prefill"}


def statements(node):
    return sum(isinstance(n, ast.stmt) for n in ast.walk(node)) - isinstance(node, ast.stmt)


def code_lines(source, first, last):
    """Lines first..last (1-based, inclusive) that are neither blank nor a comment."""
    return sum(1 for line in source.splitlines()[first - 1:last] if line.strip() and not line.strip().startswith("#"))


def code_tokens(source, first, last):
    """Tokens on lines first..last that carry meaning: names, numbers, strings, operators (no comments, no layout)."""
    import io
    import tokenize
    keep = (tokenize.NAME, tokenize.NUMBER, tokenize.STRING, tokenize.OP)
    return sum(1 for t in tokenize.generate_tokens(io.StringIO(source).readline) if t.type in keep and first <= t.start[0] <= last)


def body_start(fn):
    doc = isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant) and isinstance(fn.body[0].value.value, str)
    return fn.body[0].end_lineno + 1 if doc else fn.body[0].lineno


def body_tokens(source, fn):
    return code_tokens(source, body_start(fn), fn.end_lineno)


def closure(fns, roots):
    """The functions `roots` and every module function they call, directly or not."""
    seen, todo = [], list(roots)
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.append(f)
        for n in ast.walk(f):
            for name in ([n.func.id] if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) else []) + \
                    ([a.id for a in n.args if isinstance(a, ast.Name)] if isinstance(n, ast.Call) else []):
                if name in fns and fns[name] not in seen:
                    todo.append(fns[name])
    return seen


def body_lines(source, fn):
    start = fn.body[0].lineno
    if isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant) and isinstance(fn.body[0].value.value, str):
        start = fn.body[0].end_lineno + 1        # a docstring is a comment
    return code_lines(source, start, fn.end_lineno)


def decorator_names(fn):
    return [ast.unparse(d.func if isinstance(d, ast.Call) else d) for d in fn.decorator_list]


def functions(tree):
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def leaves(node):
    return sum(leaves(v) for v in (node.values() if isinstance(node, dict) else node)) if isinstance(node, (dict, list)) else 1


def layout_constants(tree):
    """Module-level assignments whose value builds a layout."""
    return sum(n.end_lineno - n.lineno + 1 for n in tree.body if isinstance(n, ast.Assign) and "layout" in ast.unparse(n.value))


def kind(st, h="H", w="TW"):
    """Coarse kind of one entry statement."""
    if isinstance(st, (ast.For, ast.While)):
        return "loop"
    if isinstance(st, ast.If):
        return "guard"
    if isinstance(st, ast.With):
        return "with"
    call = st.value if isinstance(st, (ast.Expr, ast.Assign)) and isinstance(st.value, ast.Call) else None
    name = ast.unparse(call.func) if call is not None else ""
    last = name.split(".")[-1]
    if last in ("work_run", "hmx_run"):
        return "dispatch"
    if last in ("hmx_submit", "matmul"):
        return "product"
    if last in ("dma_submit", "fetch", "store"):
        return "transfer"
    if last.startswith("wait"):
        return "wait"
    if last == "alloc_ticket_array":
        return "ticket"
    if last in ("record", "alloc_vtcm", "alloc_ddr", "state", "reserve_vtcm"):
        return "alloc"
    if last in ("annotate_layout", "fill", "drain", "profile_mark", "trace_buffer"):
        return last
    if call is not None and isinstance(st, ast.Expr) and "." not in name:
        return "dispatch"                    # a block or fragment called by name
    if call is not None and isinstance(st, ast.Assign) and "." not in name:
        return "dispatch"
    return "binding" if isinstance(st, (ast.Assign, ast.AugAssign)) else "other"


def kinds(fns, w="TW"):
    found = {}
    for fn in fns:
        for st in ast.walk(fn):
            if isinstance(st, ast.stmt) and st is not fn:
                k = kind(st)
                found[k] = found.get(k, 0) + 1
    return found


def author(kernel):
    path = f"{HERE}/examples/{kernel}.py"
    source = open(path).read()
    tree = ast.parse(source)
    fns = functions(tree)
    entry = next(f for f in fns.values() if "TW.kernel" in decorator_names(f))
    decl, fragment, fragments = 0, 0, []
    for f in fns.values():
        for d in f.decorator_list:
            if ast.unparse(d.func if isinstance(d, ast.Call) else d) in ("TW.block", "TW.fragment"):
                decl += code_lines(source, d.lineno, d.end_lineno)
        if "TW.fragment" in decorator_names(f):
            fragment += body_lines(source, f)
            fragments.append(f)
    config = leaves(json.load(open(f"{HERE}/configs/{kernel}.json")))
    case = f"{HERE}/configs/{kernel}.case.json"
    fields = sum(isinstance(n, ast.Call) and ast.unparse(n.func) == "TW.buf"
                 for s in entry.body for n in ast.walk(s)
                 if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call) and ast.unparse(s.value.func) == "TW.record")
    lines = dict(entry=body_lines(source, entry), decl=decl, fragment=fragment, config=config)
    tokens = body_tokens(source, entry) + sum(body_tokens(source, f) for f in fragments) + sum(
        code_tokens(source, d.lineno, d.end_lineno) for f in fns.values() for d in f.decorator_list
        if ast.unparse(d.func if isinstance(d, ast.Call) else d) in ("TW.block", "TW.fragment"))
    # workers that implement a hand-written protocol (protocol= in the declaration), with the helpers they call
    stream = [f for f in fns.values() for d in f.decorator_list if isinstance(d, ast.Call) and any(k.arg == "protocol" for k in d.keywords)]
    protocol = closure(fns, stream) if stream else []
    return dict(lines, total=sum(lines.values()), tokens=tokens, fields=fields, statements=statements(entry),
                protocol_workers=sorted(f.name for f in stream),
                protocol=dict(lines=sum(body_lines(source, f) for f in protocol), tokens=sum(body_tokens(source, f) for f in protocol),
                              functions=sorted(f.name for f in protocol)),
                case_leaves=leaves(json.load(open(case))) if os.path.exists(case) else 0, layout_constants=layout_constants(tree),
                kinds=kinds([entry]), fragment_statements=sum(statements(f) for f in fragments),
                texts={ast.unparse(s) for s in ast.walk(entry) if isinstance(s, ast.stmt)})


def handwritten(kernel, path, workers=()):
    source = open(path).read()
    tree = ast.parse(source)
    fns = functions(tree)
    entry = fns[ENTRY.get(kernel, kernel)]
    seen, todo = [], [entry]
    while todo:
        f = todo.pop()
        for n in ast.walk(f):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in fns:
                g = fns[n.func.id]
                if g is not entry and g not in seen:
                    seen.append(g)
                    todo.append(g)
    found = kinds([entry] + seen)
    scheduling = sum(v for k, v in found.items() if k not in ("dispatch", "alloc", "annotate_layout", "other", "trace_buffer", "profile_mark"))
    lines = dict(entry=body_lines(source, entry), helpers=sum(body_lines(source, g) for g in seen))
    protocol = closure(fns, [fns[n] for n in workers if n in fns]) if workers else []
    protocol = [f for f in protocol if f is not entry and f not in seen]
    return dict(lines, total=sum(lines.values()), tokens=body_tokens(source, entry) + sum(body_tokens(source, g) for g in seen),
                protocol=dict(lines=sum(body_lines(source, f) for f in protocol), tokens=sum(body_tokens(source, f) for f in protocol),
                              functions=sorted(f.name for f in protocol)), statements=statements(entry) + sum(statements(g) for g in seen),
                helper_names=sorted(g.name for g in seen), layout_constants=layout_constants(tree), kinds=found, scheduling=scheduling)


def generated(kernel, root, a):
    path = f"{root}/{kernel}/kernel.py"
    if not os.path.exists(path):
        return None
    source = open(path).read()
    fns = functions(ast.parse(source))
    entry = fns[ENTRY.get(kernel, kernel)]
    nodes = [s for s in ast.walk(entry) if isinstance(s, ast.stmt) and s is not entry]
    verbatim = [s for s in nodes if ast.unparse(s) in a["texts"]]
    rest = [s for s in nodes if ast.unparse(s) not in a["texts"]]
    found = {}
    for s in rest:
        found[kind(s)] = found.get(kind(s), 0) + 1
    wrote = a["kinds"]
    translated = sum(min(found.get(k, 0), wrote.get(k, 0)) for k in ("dispatch", "product", "transfer", "loop")) \
        + min(found.get("alloc", 0), wrote.get("alloc", 0))
    added = len(rest) - translated
    return dict(lines=body_lines(source, entry), statements=len(nodes), verbatim=len(verbatim), translated=translated, added=added, kinds=found)


def main():
    root = sys.argv[1]
    paths = dict(a.split("=", 1) for a in sys.argv[2:])
    rows = {}
    for k in KERNELS:
        a = author(k)
        h = handwritten(k, paths.get(k, f"{T}/{k}/kernel.py"), a["protocol_workers"])
        g = generated(k, root, a)
        a.pop("texts")
        if g:
            g["added_over_handwritten_scheduling"] = round(g["added"] / max(h["scheduling"], 1), 2)
        rows[k] = dict(author=a, handwritten=h, generated=g)
        print(f"{k}: author {a['entry']}+{a['decl']}+{a['fragment']}+{a['config']}={a['total']} (fields {a['fields']}, layouts {a['layout_constants']}, case {a['case_leaves']}) | "
              f"handwritten {h['entry']}+{h['helpers']}={h['total']} (layouts {h['layout_constants']}, scheduling stmts {h['scheduling']}) | "
              f"generated stmts {g['statements']}: verbatim {g['verbatim']} translated {g['translated']} added {g['added']} "
              f"(added / handwritten scheduling = {g['added_over_handwritten_scheduling']})")
        print(f"    tokens: author {a['tokens']} (+ {a['config']} configuration values) | handwritten {h['tokens']}"
              + (f" | with the protocol workers ({', '.join(a['protocol_workers'])} and their helpers): author lines {a['total'] + a['protocol']['lines']} "
                 f"tokens {a['tokens'] + a['protocol']['tokens']}, handwritten lines {h['total'] + h['protocol']['lines']} tokens {h['tokens'] + h['protocol']['tokens']}"
                 if a["protocol_workers"] else ""))
    json.dump(rows, open(f"{root}/counts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
