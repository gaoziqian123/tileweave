"""Declarations the generator relies on: checked against the worker bodies where a static check exists,
listed as unverified assumptions where it does not.

The analysis is a small symbolic evaluation of the first index of every table-field access: locals assigned
once to sums and differences of formals are followed, calls of helper functions are entered with the
actual arguments substituted.  Anything else (products of variables, reassigned locals, loop variables)
is an unknown, and a check that meets an unknown reports "unverified" instead of guessing.

Checked here
  A1  "field@lanes": every access of the field in the block has first index  <lane tile start> + tid
  A2  a table axis indexed by `tid` alone (per-thread scratch) is at least as long as the configured
      worker count, and every dispatch that reaches it is bounded by the worker count
Never checkable statically (always listed)
  A3  protocol=(...): fields a stream block shares with other blocks under a hand-written protocol
  A4  a field bound to a local name, or passed to a function the scan cannot enter: writes through
      the alias are not seen by the direction check (D7)
  A5  the entry's worker-count parameter does not exceed the configured value at run time
"""
from __future__ import annotations

import ast

UNKNOWN = "?"


def linear(node, env, scope):
    """{symbol: coefficient} (constant under key 1) of an index expression, or None if not linear."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return {1: node.value} if node.value else {}
    if isinstance(node, ast.Name):
        return dict(env[node.id]) if node.id in env and env[node.id] is not None else (None if node.id in env else {f"{scope}{node.id}": 1})
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return {ast.unparse(node): 1}
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        a, b = linear(node.left, env, scope), linear(node.right, env, scope)
        if a is None or b is None:
            return None
        sign = 1 if isinstance(node.op, ast.Add) else -1
        for k, v in b.items():
            a[k] = a.get(k, 0) + sign * v
        return {k: v for k, v in a.items() if v}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        a, b = linear(node.left, env, scope), linear(node.right, env, scope)
        if a is None or b is None:
            return None
        for x, y in ((a, b), (b, a)):
            if set(x) <= {1}:
                return {k: v * x.get(1, 0) for k, v in y.items() if v * x.get(1, 0)}
        return None
    return None


def index_forms(node, env):
    """Per axis of a subscript: ("at", form) for a point, ("range", lo form, hi form) for a slice; None: unknown."""
    items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    found = []
    for i in items:
        if isinstance(i, ast.Slice):
            lo = linear(i.lower, env, "") if i.lower is not None else {}
            hi = linear(i.upper, env, "") if i.upper is not None else None
            found.append(("range", lo, hi) if lo is not None and hi is not None and i.step is None else None)
        else:
            form = linear(i, env, "")
            found.append(("at", form) if form is not None else None)
    return found


def widen(form, upper):
    """Replace loop variables by the end of their interval that makes the bound safe."""
    out = {k: v for k, v in form.items() if k not in RANGES}
    for k, v in form.items():
        if k in RANGES:
            lo, hi = RANGES[k]
            out[1] = out.get(1, 0) + v * (hi if (v > 0) == upper else lo)
    return out


def disjoint(a, b):
    """Two index tuples of one field provably address different elements: on some axis both are intervals
    with the same symbolic part and constant offsets that do not meet."""
    for x, y in zip(a, b):
        if x is None or y is None:
            continue
        ends = []
        for item in (x, y):
            lo = item[1]
            hi = item[2] if item[0] == "range" else {**lo, 1: lo.get(1, 0) + 1}
            ends.append((widen(lo, False), widen(hi, True)))
        symbolic = lambda f: {k: v for k, v in f.items() if k != 1}
        parts = [symbolic(f) for pair in ends for f in pair]
        if all(p == parts[0] for p in parts):
            (alo, ahi), (blo, bhi) = [(lo.get(1, 0), hi.get(1, 0)) for lo, hi in ends]
            if ahi <= blo or bhi <= alo:
                return True
    return False


RANGES = {}     # loop-variable symbol -> (smallest value, largest value)


def live(node, env):
    """Nodes of a function body, skipping the branch of an `if` whose test is decided by known constants."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.If) and isinstance(child.test, ast.Compare) and len(child.test.ops) == 1:
            a, b = linear(child.test.left, env, ""), linear(child.test.comparators[0], env, "")
            if a is not None and b is not None and set(a) <= {1} and set(b) <= {1}:
                x, y, op = a.get(1, 0), b.get(1, 0), child.test.ops[0]
                taken = {ast.Eq: x == y, ast.NotEq: x != y, ast.Lt: x < y, ast.LtE: x <= y, ast.Gt: x > y, ast.GtE: x >= y}.get(type(op))
                if taken is not None:
                    for st in (child.body if taken else child.orelse):
                        yield st
                        yield from live(st, env)
                    continue
        yield child
        yield from live(child, env)


def accesses(prog, fn, tables, env, depth=0):
    """[(field, linear form of the first index or None, function name)] for every subscripted use of a table field
    in `fn` and the helpers it calls.  env: formal or local name -> linear form (None: unknown)."""
    found = []
    env = dict(env)
    assigned = {}
    for n in ast.walk(fn):
        targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, (ast.AugAssign, ast.For)) else []
        for t in targets:
            for name in [x.id for x in ast.walk(t) if isinstance(x, ast.Name)]:
                assigned[name] = assigned.get(name, 0) + (1 if isinstance(n, ast.Assign) and isinstance(t, ast.Name) else 2)
    for name, count in assigned.items():
        if count != 1:
            env[name] = None            # loop variable, tuple target or reassigned local: unknown
    # a loop variable with constant bounds is an unknown inside a known interval (the union over all its loops)
    loops = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.For) and isinstance(n.target, ast.Name):
            loops.setdefault(n.target.id, []).append(n)
    for name, nodes in loops.items():
        spans = []
        for n in nodes:
            ok = isinstance(n.iter, ast.Call) and ast.unparse(n.iter.func).split(".")[-1] in ("serial", "unroll")
            bounds = [linear(a, {k: v for k, v in env.items() if k not in loops}, "") for a in n.iter.args] if ok else [None]
            if not bounds or any(b is None or not set(b) <= {1} for b in bounds):
                spans = None
                break
            values = [b.get(1, 0) for b in bounds]
            lo, hi, step = (0, values[0], 1) if len(values) == 1 else (values[0], values[1], values[2] if len(values) > 2 else 1)
            if hi <= lo or step <= 0:
                spans = None
                break
            spans.append((lo, lo + (hi - lo - 1) // step * step))
        if spans and assigned.get(name) == 2 * len(nodes):
            symbol = f"~{fn.name}.{name}.{depth}.{len(RANGES)}"
            RANGES[symbol] = (min(lo for lo, _ in spans), max(hi for _, hi in spans))
            env[name] = {symbol: 1}
    for n in sorted((x for x in ast.walk(fn) if isinstance(x, ast.Assign) and len(x.targets) == 1
                     and isinstance(x.targets[0], ast.Name) and assigned.get(x.targets[0].id) == 1), key=lambda x: x.lineno):
        env[n.targets[0].id] = linear(n.value, env, "")
    for n in live(fn, env):
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute) and isinstance(n.value.value, ast.Name) \
                and n.value.value.id in tables:
            first = n.slice.elts[0] if isinstance(n.slice, ast.Tuple) else n.slice
            form = None if isinstance(first, ast.Slice) else linear(first, env, "")
            found.append((f"{tables[n.value.value.id]}.{n.value.attr}", form, fn.name, index_forms(n, env)))
        if isinstance(n, ast.Call) and depth < 8:
            callee = ast.unparse(n.func)
            helper, actuals = None, n.args
            if callee in prog.functions:
                helper, formals = prog.functions[callee], [a.arg for a in prog.functions[callee].args.args]
            elif callee.endswith((".work_run", ".hmx_run")) and n.args and isinstance(n.args[0], ast.Name) and n.args[0].id in prog.functions:
                helper = prog.functions[n.args[0].id]
                skip = 2 if callee.endswith("work_run") else 1
                formals, actuals = [a.arg for a in helper.args.args][2:], n.args[skip:]
                # a nested dispatch renumbers its threads: `tid` inside is not the caller's `tid`
            if helper is not None:
                inner_tables = {f: tables[a.id] for f, a in zip(formals, actuals) if isinstance(a, ast.Name) and a.id in tables}
                inner_env = {f: linear(a, env, "") for f, a in zip(formals, actuals)
                             if not (isinstance(a, ast.Name) and a.id in tables)}
                if callee not in prog.functions:
                    inner_env.pop("tid", None)
                    inner_env["tid"] = None
                if inner_tables:
                    found += accesses(prog, helper, inner_tables, inner_env, depth + 1)
    return found


def block_accesses(prog, inst):
    """Accesses of one block instance, indices expressed over `tid` and the call site's own symbols."""
    block = inst.callee
    tables = {formal: arg[1] for formal, arg in inst.binding.items() if arg[0] == "table"}
    env = {"tid": {"tid": 1}, "nworkers": None}
    for formal, arg in inst.binding.items():
        if arg[0] == "scalar":
            env[formal] = linear(arg[1], {}, "")
        elif arg[0] != "table":
            env[formal] = None
    return accesses(prog, block.node, tables, env)


def bounded_by_workers(inst, workers):
    """A dispatch never uses more threads than the worker count: default thread count, or min(..., workers)."""
    node = inst.kwargs.get("threads") if inst.callee.threads is None else inst.callee.threads.body
    if node is None:
        return True
    names = {"workers", "nworkers", workers}
    if isinstance(node, ast.Name):
        return node.id in names
    return isinstance(node, ast.Call) and ast.unparse(node.func).endswith(".min") and any(
        isinstance(a, ast.Name) and a.id in names for a in node.args)


def scratch_order(prog, deps, params, inst, fields):
    """A7, second half: inside every task, each read of a scratch field is preceded on every path by a write of
    at least that region (so no task reads what another task, or an earlier dispatch, left in the thread's slot).
    Returns [(field, function, line)] for the reads this cannot prove.

    Proof rules.  Statements are followed in order; index bounds are linear forms.  A write counts for the reads
    after it in the same statement list and below.  Writes under `if` count after the `if` when both branches make
    them, and in a later `if` with the same test whose names were not assigned in between.  Regions that meet end
    to end are merged.  For `for v in H.serial(lo, hi, step)` with constant bounds, a region [v + a, v + a + step)
    written in every iteration covers [lo + a, hi + a) after the loop, and [lo + a, v + a) at the start of each
    iteration (earlier iterations).  A read is proven when one written region contains it for every value of the
    enclosing loop variables (their bounds may be forms of outer variables)."""
    from .deps import scan_body
    unproven, ranges = [], {}      # loop symbol -> (smallest value, largest value), as forms
    ALL = "all"
    add = lambda x, y, sign=1: {k: v for k, v in {**x, **{k: x.get(k, 0) + sign * v for k, v in y.items()}}.items() if v}

    def not_above(x, y):
        """x <= y for every value of the loop variables."""
        d = add(y, x, -1)
        for _ in range(16):
            symbols = sorted((k for k in d if k in ranges), key=lambda k: -list(ranges).index(k))
            if not symbols:
                break
            k = symbols[0]
            c = d.pop(k)
            bound = ranges[k][0 if c > 0 else 1]
            d = add(d, {n: c * v for n, v in bound.items()})
        return set(d) <= {1} and d.get(1, 0) >= 0

    def dims_of(field):
        out = []
        for d in deps.buffers[field].dims[1:]:
            try:
                out.append(params.dim(d))
            except Exception:
                out.append(None)
        return out

    def box(field, items, env, write):
        """Per axis after the scratch index: ALL or (lo form, hi form); None: a write that cannot be used."""
        out = []
        for axis, size in enumerate(dims_of(field)):
            item = items[axis + 1] if axis + 1 < len(items) else None
            if item is None or (isinstance(item, ast.Slice) and item.lower is None and item.upper is None and item.step is None):
                out.append(ALL)
            elif isinstance(item, ast.Slice):
                lo = linear(item.lower, env, "") if item.lower is not None else {}
                hi = linear(item.upper, env, "") if item.upper is not None else ({1: size} if size is not None else None)
                out.append((None if write else ALL) if item.step is not None or lo is None or hi is None else (lo, hi))
            else:
                form = linear(item, env, "")
                out.append((None if write else ALL) if form is None else (form, add(form, {1: 1})))
        return None if any(x is None for x in out) else out

    def axis_covers(w, r, size):
        if w == ALL or (size is not None and not_above(w[0], {}) and not_above({1: size}, w[1])):
            return True
        return r != ALL and not_above(w[0], r[0]) and not_above(r[1], w[1])

    def is_covered(field, region, covered):
        return any(all(axis_covers(w, r, size) for w, r, size in zip(written, region, dims_of(field)))
                   for written in covered.get(field, []))

    def merged(regions):
        """Regions equal on all axes but one, where they meet end to end, become one."""
        regions, changed = list(regions), True
        while changed:
            changed = False
            for i, x in enumerate(regions):
                for j, y in enumerate(regions):
                    differ = [n for n, (p, q) in enumerate(zip(x, y)) if p != q]
                    if i != j and len(differ) == 1 and ALL not in (x[differ[0]], y[differ[0]]) and x[differ[0]][1] == y[differ[0]][0]:
                        n = differ[0]
                        regions[i] = x[:n] + [(x[n][0], y[n][1])] + x[n + 1:]
                        del regions[j]
                        changed = True
                        break
                if changed:
                    break
        return regions

    def assigned_names(nodes):
        return {x.id for n in nodes for m in ast.walk(n)
                for t in (m.targets if isinstance(m, ast.Assign) else [m.target] if isinstance(m, (ast.AugAssign, ast.For)) else [])
                for x in ast.walk(t) if isinstance(x, ast.Name)}

    def forget(names, env, guards):
        for name in names:
            env[name] = None
        for stale in [t for t in guards if names & guards[t][0]]:
            del guards[stale]

    def helper_calls(node):
        return [n for n in ast.walk(node) if isinstance(n, ast.Call) and (
            ast.unparse(n.func) in prog.functions
            or (ast.unparse(n.func).split(".")[-1] in ("work_run", "hmx_run") and n.args and isinstance(n.args[0], ast.Name) and n.args[0].id in prog.functions))]

    def modelled(st):
        """The one form of helper call that is followed with its arguments substituted: an expression statement,
        positional arguments only, one per formal, no helper call among them, no early return in the helper."""
        call = st.value if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) else None
        helper = prog.functions.get(ast.unparse(call.func)) if call is not None else None
        if helper is None or call.keywords or any(isinstance(x, ast.Starred) for x in call.args) or len(helper_calls(st)) != 1:
            return None
        spec = helper.args
        if len(call.args) != len(spec.args) or spec.vararg or spec.kwarg or spec.kwonlyargs or spec.defaults or spec.posonlyargs:
            return None
        if any(isinstance(n, ast.Return) for n in ast.walk(helper)):
            return None
        return helper

    def chained(node, tables):
        """Fields subscripted more than once (b.f[i][j]): the scan keeps one subscript only, the region is not known."""
        found = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Subscript):
                inner, depth_ = n, 0
                while True:
                    if isinstance(inner, ast.Subscript):
                        inner, depth_ = inner.value, depth_ + 1
                    elif isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
                        inner = inner.func.value
                    else:
                        break
                if depth_ > 1 and isinstance(inner, ast.Attribute) and isinstance(inner.value, ast.Name) and inner.value.id in tables:
                    found.add(f"{tables[inner.value.id]}.{inner.attr}")
        return found

    def simple(node, fn, tables, env, covered):
        class Body:
            body = [node]
        found = [(f, mode, items) for f, mode, items in scan_body(prog, Body, tables) if f in fields]
        # forms that are not modelled: nothing is concluded from them.  Their reads count as unproven, their writes
        # cover nothing: a helper call that is not followed (the scan lists the helper's accesses in the helper's own
        # names), a field subscripted twice, a field bound to a local name or passed on
        opaque = set(fields) if helper_calls(node) else chained(node, tables)
        opaque |= {f for f, mode, _ in found if mode in ("alias", "pass")}
        for f, mode, items in found:
            if f in opaque:
                if mode != "write":
                    unproven.append((f, fn.name, getattr(node, "lineno", 0)))
            elif mode != "write" and not is_covered(f, box(f, items, env, False), covered):
                unproven.append((f, fn.name, getattr(node, "lineno", 0)))
        for f, mode, items in found:
            region = box(f, items, env, True) if mode == "write" and f not in opaque else None
            if region is not None:
                covered.setdefault(f, []).append(region)

    def uses(region, symbol):
        return any(axis != ALL and (symbol in axis[0] or symbol in axis[1]) for axis in region)

    def loop(st, fn, tables, env, covered, guards, depth):
        simple(ast.Expr(st.iter), fn, tables, env, covered)
        names = assigned_names([st])
        call, bounds, constant = st.iter, None, False
        if isinstance(st.target, ast.Name) and isinstance(call, ast.Call) and ast.unparse(call.func).split(".")[-1] in ("serial", "unroll") \
                and not call.keywords:
            values = [linear(x, env, "") for x in call.args]
            step = values[2].get(1, 0) if len(values) > 2 and values[2] is not None and set(values[2]) <= {1} else 1 if len(values) < 3 else 0
            if values and all(v is not None for v in values) and step > 0:
                lo, hi = ({}, values[0]) if len(values) == 1 else (values[0], values[1])
                bounds = (lo, hi, step)
                constant = set(lo) <= {1} and set(hi) <= {1} and hi.get(1, 0) > lo.get(1, 0) and (hi.get(1, 0) - lo.get(1, 0)) % step == 0
        symbol = f"~order.{fn.name}.{st.lineno}.{len(ranges)}"
        inner_env = {**env, **{name: None for name in names}}
        jumps = any(isinstance(n, (ast.Break, ast.Continue, ast.Return)) for n in ast.walk(st))
        constant = constant and not jumps      # an iteration that can be cut short does not make every write
        if bounds:
            # largest value of the variable: hi - step only when the steps end exactly at hi, hi - 1 otherwise
            ranges[symbol] = (bounds[0], add(bounds[1], {1: bounds[2] if constant else 1}, -1))
            inner_env[st.target.id] = {symbol: 1}
        inner_guards = dict(guards)
        forget(names, {}, inner_guards)        # a test over a name the loop assigns is not the same test inside it

        def body(prefix):
            inner = {f: list(v) for f, v in covered.items()}
            for f, regions in prefix.items():
                inner.setdefault(f, []).extend(regions)
            before = {f: len(v) for f, v in inner.items()}
            walk(st.body, fn, tables, dict(inner_env), inner, dict(inner_guards), depth)
            return {f: merged(v[before.get(f, 0):]) for f, v in inner.items()}

        def tiles(written):
            """(field, region, axis) of the regions that advance with the loop variable by exactly one step."""
            for f, regions in written.items():
                for region in regions:
                    moving = [n for n, axis in enumerate(region) if axis != ALL and (symbol in axis[0] or symbol in axis[1])]
                    if len(moving) == 1:
                        lo, hi = region[moving[0]]
                        if lo.get(symbol) == 1 and add(hi, lo, -1) == {1: bounds[2]}:
                            yield f, region, moving[0]
        prefix = {}
        if constant:
            mark = len(unproven)
            first = body({})
            del unproven[mark:]            # the first pass only collects what every iteration writes
            for f, region, n in tiles(first):
                start = add({k: v for k, v in region[n][0].items() if k != symbol}, bounds[0])
                prefix.setdefault(f, []).append(region[:n] + [(start, region[n][0])] + region[n + 1:])
        written = body(prefix)
        if constant:
            for f, region, n in tiles(written):
                rest = {k: v for k, v in region[n][0].items() if k != symbol}
                covered.setdefault(f, []).append(region[:n] + [(add(rest, bounds[0]), add(rest, bounds[1]))] + region[n + 1:])
        ranges.pop(symbol, None)
        forget(names, env, guards)

    def walk(statements, fn, tables, env, covered, guards, depth=0):
        for st in statements:
            if isinstance(st, ast.For):
                loop(st, fn, tables, env, covered, guards, depth)
            elif isinstance(st, ast.If):
                simple(ast.Expr(st.test), fn, tables, env, covered)
                test, branches = ast.unparse(st.test), []
                for body in (st.body, st.orelse):
                    branch = {f: list(v) for f, v in covered.items()}
                    for f, regions in (guards.get(test, ((), {}))[1].items() if body is st.body else ()):
                        branch.setdefault(f, []).extend(regions)
                    base = {f: len(v) for f, v in branch.items()}
                    walk(body, fn, tables, dict(env), branch, dict(guards), depth)
                    branches.append({f: merged(v[base.get(f, 0):]) for f, v in branch.items()})
                names = assigned_names(st.body + st.orelse)
                forget(names, env, guards)
                for f, regions in branches[0].items():
                    covered.setdefault(f, []).extend(r for r in regions if r in branches[1].get(f, []))
                tested = {n.id for n in ast.walk(st.test) if isinstance(n, ast.Name)}
                if not names & tested:
                    kept = guards.setdefault(test, (tested, {}))[1]
                    for f, regions in branches[0].items():
                        kept.setdefault(f, []).extend(r for r in regions if not any(uses(r, k) for k in ranges))
            elif isinstance(st, (ast.While, ast.With, ast.Try)):
                names = assigned_names([st])
                forget(names, env, guards)
                walk(st.body, fn, tables, {**env, **{name: None for name in names}}, {f: list(v) for f, v in covered.items()}, dict(guards), depth)
            else:
                helper = modelled(st) if depth < 8 else None
                call = st.value if helper is not None else None
                if helper is not None:
                    formals = [x.arg for x in helper.args.args]
                    inner_tables = {f: tables[x.id] for f, x in zip(formals, call.args) if isinstance(x, ast.Name) and x.id in tables}
                    inner_env = {f: linear(x, env, "") for f, x in zip(formals, call.args) if f not in inner_tables}
                    walk(helper.body, helper, inner_tables, inner_env, covered, {}, depth + 1)
                    continue
                simple(st, fn, tables, env, covered)
                if isinstance(st, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    names = assigned_names([st])
                    single = isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                    value = linear(st.value, env, "") if single else None
                    forget(names, env, guards)
                    if single:
                        env[st.targets[0].id] = value

    for call in inst.tasks:
        helper = prog.functions[ast.unparse(call.func)]
        formals = [x.arg for x in helper.args.args]
        if call.keywords or len(call.args) != len(formals) or helper.args.defaults or any(isinstance(x, ast.Starred) for x in call.args):
            unproven += [(f, helper.name, call.lineno) for f in fields]      # the binding of the task's arguments is not modelled
            continue
        tables = {f: x.id for f, x in zip(formals, call.args) if isinstance(x, ast.Name) and x.id in prog.tables}
        env = {f: linear(x, {}, "") for f, x in zip(formals, call.args) if f not in tables}
        walk(helper.body, helper, tables, env, {}, {})
    return sorted(set(unproven))


def verify(prog, deps, params, scans):
    """Returns the list of records {id, subject, status: "verified" | "unverified" | "refuted", detail}.
    scans: {inst name: [(field, mode, items)]} from the dependency pass (for A4)."""
    RANGES.clear()
    records = []
    add = lambda id, subject, status, detail: records.append(dict(id=id, subject=subject, status=status, detail=detail))
    blocks = [i for i in prog.insts if i.callee is not None and any(a[0] == "table" for a in i.args)]
    uses = {i.name: block_accesses(prog, i) for i in blocks}
    # A1
    for name, buffer in sorted(deps.spans):
        inst = next(i for i in prog.insts if i.name == name)
        lanes = next((l for l in inst.loop.chain() if l.lanes), None)
        want = {"tid": 1, f"{lanes.var}.start": 1} if lanes is not None else None
        forms = [form for field, form, *_ in uses.get(name, []) if field == buffer]
        field = buffer.split(".", 1)[1]
        if want is None or not forms or any(f is None for f in forms):
            add("A1", f"{name}: {field}@lanes", "unverified", "an index of the field could not be reduced to a sum of formals")
        elif all(f == want for f in forms):
            add("A1", f"{name}: {field}@lanes", "verified", f"all {len(forms)} accesses index the first axis with {lanes.var}.start + tid")
        else:
            bad = next(f for f in forms if f != want)
            add("A1", f"{name}: {field}@lanes", "refuted", f"an access indexes the first axis with {bad}, not {lanes.var}.start + tid")
    # A2
    workers = params.workers["value"]
    by_field = {}
    for name, found in uses.items():
        for field, form, *_ in found:
            by_field.setdefault(field, []).append((name, form))
    for field, found in sorted(by_field.items()):
        buffer = deps.buffers.get(field)
        if buffer is None or 0 in getattr(buffer, "axes", {}) or not all(form == {"tid": 1} for _, form in found):
            continue
        users = sorted({name for name, _ in found})
        size = None
        if buffer.dims and buffer.dims[0].tile is None:
            # a literal or a module constant; an axis that depends on an entry parameter is not a generation-time constant
            constants = {}
            for name, source in prog.consts:
                value = ast.parse(source).body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, int):
                    constants[name] = value.value
            try:
                size = eval(buffer.dims[0].size, {"__builtins__": {}}, constants)
            except Exception:
                size = None
        loose = [n for n in users if not bounded_by_workers(next(i for i in prog.insts if i.name == n), params.workers["name"])]
        label = f"{field.split('.', 1)[1]}: first axis indexed by tid in {', '.join(users)}"
        if not isinstance(size, int):
            add("A2", label, "unverified", f"axis length {buffer.dims[0].size} is not a constant at generation time")
        elif loose:
            add("A2", label, "unverified", f"thread count of {loose[0]} is not of the form min(..., workers)")
        elif size < workers:
            add("A2", label, "refuted", f"axis length {size} is smaller than the worker count {workers}")
        else:
            add("A2", label, "verified", f"axis length {size} >= worker count {workers}; every dispatch is bounded by the worker count")
    # A6, A7: the tasks of a group
    for inst in prog.insts:
        if not inst.tasks:
            continue
        written = {n for n, _ in inst.writes}
        per_task, scratch_fields = [], set()
        for call in inst.tasks:
            helper = prog.functions[ast.unparse(call.func)]
            env, tables = {}, {}
            for formal, actual in zip([a.arg for a in helper.args.args], call.args):
                text = ast.unparse(actual)
                if isinstance(actual, ast.Name) and actual.id in prog.tables:
                    tables[formal] = actual.id
                elif text == f"{prog.w}.lane":
                    env[formal] = {"lane": 1}
                elif text == f"{prog.w}.scratch":
                    env[formal] = {"scratch": 1}
                else:
                    env[formal] = linear(actual, {}, "")
            found = accesses(prog, helper, tables, env)
            scratch_fields |= {field for field, form, *_ in found if form == {"scratch": 1}}
            per_task.append((ast.unparse(call), found))
        unproven, mixed = [], sorted(f for f in scratch_fields
                                     if any(field == f and form != {"scratch": 1} for _, found in per_task for field, form, *_ in found))
        for i, (ta, fa) in enumerate(per_task):
            for tb, fb in per_task[i + 1:]:
                for field in sorted(written - scratch_fields):
                    xs = [idx for f, _, _, idx in fa if f == field]
                    ys = [idx for f, _, _, idx in fb if f == field]
                    if xs and ys and not all(disjoint(x, y) for x in xs for y in ys):
                        unproven.append((field.split(".", 1)[1], ta, tb))
        if unproven:
            fields = sorted({f for f, _, _ in unproven})
            add("A6", f"{inst.name}: tasks are independent", "unverified",
                f"{len(fields)} written field(s) are touched by two tasks at regions not proven disjoint: {', '.join(fields)} "
                f"(first: {unproven[0][0]} in {unproven[0][1]} and {unproven[0][2]})")
        else:
            add("A6", f"{inst.name}: tasks are independent", "verified",
                f"every written field is touched by one task only, or by several at provably disjoint regions ({len(per_task)} tasks)")
        if scratch_fields:
            names = sorted(f.split(".", 1)[1] for f in scratch_fields)
            outside = sorted({n.split(".", 1)[1] for other in prog.insts if other is not inst
                              for n, _ in other.reads + other.writes if n in scratch_fields})
            short = [n for n in names if not (deps.buffers[f"{next(iter(prog.tables))}.{n}"].dims
                                              and 0 in deps.buffers[f"{next(iter(prog.tables))}.{n}"].axes)]
            if mixed or outside:
                bad = (mixed or [None])[0]
                add("A7", f"{inst.name}: scratch slot per thread", "refuted" if mixed else "unverified",
                    f"{bad.split('.', 1)[1]} is indexed both by the scratch slot and otherwise" if mixed else
                    f"scratch fields {', '.join(outside)} are also used by other blocks: their content after a split dispatch sits in thread slots, not lane slots")
            else:
                early = scratch_order(prog, deps, params, inst, scratch_fields)
                if early:
                    add("A7", f"{inst.name}: scratch slot per thread", "unverified",
                        f"{len({f for f, _, _ in early})} scratch field(s) may be read before the task has written that region "
                        f"({', '.join(f'{f.split(chr(46), 1)[1]} in {fn} line {line}' for f, fn, line in early[:4])}"
                        f"{', ...' if len(early) > 4 else ''}): the read would see what the thread's slot held before")
                else:
                    add("A7", f"{inst.name}: scratch slot per thread", "verified",
                        f"{len(names)} field(s) are indexed only by the scratch slot, used only inside the group, and written in every "
                        f"task before they are read ({', '.join(names)}); a split dispatch gives each thread its own slot")
    # A3
    for inst in prog.insts:
        shared = inst.callee.fields.get("protocol", ()) if inst.callee is not None and inst.callee.fields else ()
        if shared:
            add("A3", f"{inst.name}: protocol={tuple(shared)}", "unverified",
                "accesses to these fields are ordered by the hand-written protocol in the worker bodies, not by the schedule")
    # A4
    for name, found in sorted(scans.items()):
        for mode, text in (("alias", "is bound to a local name"), ("pass", "is passed to a function the scan does not enter")):
            fields = sorted({f.split(".", 1)[1] for f, m, _ in found if m == mode})
            if fields:
                add("A4", f"{name}: {', '.join(fields)}", "unverified", f"the field {text}; a write through it is not seen by the direction check")
    # A5
    if any(p[0] == params.workers["name"] for p in prog.params) and prog.tables:
        add("A5", f"entry parameter {params.workers['name']}", "unverified",
            f"lane and per-thread axes are sized for {workers} workers; a caller passing more overruns them")
    return records
