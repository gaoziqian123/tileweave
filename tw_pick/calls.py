"""How the outer code of a kernel calls its blocks: sizes, who calls, how often.  The kernel text (whole.py) is run as Python with buffers that have a shape and no content:
loops, indices and barriers are followed, nothing is computed, no operator is known here.

    calls(kernel text, {function of a block: block}) -> {Call: number of calls of the busiest thread}
Call  block  function that is called   how: "team" (the threads share one call: work_run) | "own" (every thread makes its own calls) | "split" (every thread computes its part of one call) | "main" (the calling thread)
      workers   args: one per argument, ("buf", shape, dtype, layout, memory) | ("num", value) | ("none",) | ("layout", expression)
memory: vtcm | ddr (a tensor of the kernel) | local (a buffer of a thread outside VTCM)"""
import ast
import collections
import contextlib
import math
import re
from types import SimpleNamespace

Call = collections.namedtuple("Call", "block fn how workers args")


class Layout:
    def __init__(s, text): s.text = text


class Always:
    """a counter that has always reached the value somebody waits for, and a flag that nobody has raised"""
    __ge__ = lambda s, x: True
    __eq__ = lambda s, x: True
    __ne__ = lambda s, x: False
    __hash__ = None


class Buf:
    """a buffer or a part of it: the shape, no content"""
    def __init__(s, shape, dtype, mem, root=None):
        s.shape, s.dtype, s.mem, s.root, s.cells = tuple(int(x) for x in shape), dtype, mem, root, {}
        s.layout = "ROW"

    def base(s): return s.root or s

    def __getitem__(s, ix):
        ix = ix if isinstance(ix, tuple) else (ix,)
        if Ellipsis in [x for x in ix if x is Ellipsis]:
            raise ValueError("...")
        out = []
        for n, d in enumerate(s.shape):
            if n >= len(ix):
                out.append(d)
            elif isinstance(ix[n], slice):
                a, b, _ = ix[n].indices(max(d, 1 << 40) if not isinstance(ix[n].stop, int) and False else d)
                out.append(max(0, b - a))
            else:
                if not 0 <= int(ix[n]) < d:
                    raise IndexError(f"index {ix[n]} of {s.shape}")
        if not out and not s.shape == ():
            k = tuple(int(x) for x in ix)
            return s.base().cells.get(k, 0) if len(k) == len(s.base().shape) else 0
        return Buf(out, s.dtype, s.mem, s.base())

    def __setitem__(s, ix, v):
        ix = ix if isinstance(ix, tuple) else (ix,)
        if all(not isinstance(x, slice) for x in ix) and len(ix) == len(s.base().shape):
            s.base().cells[tuple(int(x) for x in ix)] = v

    def reshape(s, *d): return Buf(d, s.dtype, s.mem, s.base())


class Machine:
    """the primitives that outer code uses"""
    def __init__(s):
        s.count, s.where, s.claims = collections.Counter(), ("main", 1, 0), False
        s.layout = SimpleNamespace(row_major=lambda: Layout("ROW"),
                                   tile32=lambda **k: Layout("H.layout.tile32(" + ", ".join(f"{a}={v!r}" for a, v in k.items()) + ")"),
                                   physical_tile32=lambda **k: Layout("H.layout.physical_tile32(" + ", ".join(f"{a}={v!r}" for a, v in k.items()) + ")"))
    Tensor = None
    Dynamic = staticmethod(lambda **k: None)
    prim_func = inline = staticmethod(lambda *a, **k: a[0] if a else (lambda f: f))
    worker = prim_func
    serial, min, max = staticmethod(lambda *a: range(*(int(x) for x in a))), staticmethod(min), staticmethod(max)
    ceildiv, align_up = staticmethod(lambda a, b: -(-a // b)), staticmethod(lambda a, b: -(-a // b) * b)
    select_scalar = staticmethod(lambda c, a, b: a if c else b)
    clamp = staticmethod(lambda x, a, b: min(max(x, a), b))
    present = staticmethod(lambda x: x is not None)
    outline = hmx_sequence = staticmethod(contextlib.nullcontext)
    record = staticmethod(lambda **k: SimpleNamespace(**k))
    alloc_ticket_array = staticmethod(lambda n, engine=None: [None] * int(n) if not isinstance(n, tuple) else Buf(n, "ticket", "local"))

    def scalar(s, *a, **k): return next((x for x in a if not isinstance(x, str)), 0)
    def scalar_cast(s, v, *a, **k): return v
    def alloc_vtcm(s, shape, dtype, **k): return Buf(shape, dtype, "vtcm")
    def alloc_local(s, shape, dtype, **k): return Buf(shape, dtype, "local")
    alloc_ddr = alloc_local

    def annotate_layout(s, d):
        for b, l in d:
            b.base().layout = l.text

    def _nothing(s, *a, **k): return None
    fill = copy = hmx_scales = stack_budget = dma_submit = wait_dma = hmx_submit = wait_hmx = hmx_run = wait_hmx_run = drain = pause = dma_lean_queue = hmx_product = atomic_store = _nothing
    atomic_load = staticmethod(lambda x: Always())

    def atomic_fetch_add(s, x, v): return 0

    def work_run(s, f, n, *a):
        if getattr(f, "block", None):                                    # the threads share one call of a block
            s.note(f, "team", int(n), a)
            return
        for tid in range(int(n)):
            s.where = ("own", int(n), tid)
            f(tid, int(n), *a)
        s.where = ("main", 1, 0)

    def note(s, f, how, n, a):
        args = tuple(("none",) if x is None else ("layout", x.text) if isinstance(x, Layout) else ("buf", x.shape, x.dtype, x.base().layout, x.mem) if isinstance(x, Buf)
                     else ("num", x.item() if hasattr(x, "item") else x) for x in a)
        s.count[Call(f.block, f.fn, how, n, args), s.where[2]] += 1


def stub(H, fn, block, names, team):
    assert names[:2] == ["tid", "nworkers"] or fn.endswith(("_span", "_any")), fn
    def f(*a):
        if not team:                                                     # fn_w1(tid, nworkers, ..) inside a thread or on the calling thread
            who, n, tid = H.where
            if names[:2] != ["tid", "nworkers"]:
                a = (0, 1, *a)
            how = who if tuple(a[:2]) == (0, 1) else "split" if tuple(a[:2]) == (tid, n) and who == "own" else None
            if how is None:
                raise ValueError(f"{fn}: called for thread {a[0]} of {a[1]} by thread {tid} of {n}")
            H.note(f, how, n, a[2:])
        if fn.endswith("_span"):                                         # it returns a range: all columns
            a = a[len(a) - len(names):]
            sp = a[names.index("span")]
            sp[0], sp[1] = 0, a[-1]
    f.block, f.fn = block, fn
    return f


def calls(text, blocks, tensors, params):
    """blocks: {function of a block's code: @block} (whole.functions);  tensors: {name: dict(shape, dtype)};  params: sizes given to the kernel"""
    tree = ast.parse(text)
    owner = blocks.get
    inner = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and owner(n.name)}
    keep, H = [], Machine()
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in inner or isinstance(n, (ast.Import, ast.ImportFrom)) or isinstance(n, ast.Expr):
            continue
        if isinstance(n, ast.FunctionDef):
            for a in n.args.args:
                a.annotation = None
        for x in ast.walk(n):                                             # a buffer is no key of a dictionary here
            if isinstance(x, ast.Call) and ast.unparse(x.func) == "H.annotate_layout":
                x.args = [ast.List([ast.Tuple([k, v], ast.Load()) for k, v in zip(x.args[0].keys, x.args[0].values)], ast.Load())]
        keep.append(n)
    env = dict(H=H, range=range, min=min, max=max, math=math)
    for f, n in inner.items():
        team = any(re.match(r"H\.worker", ast.unparse(d)) for d in n.decorator_list)
        env[f] = stub(H, f, owner(f), [a.arg for a in n.args.args], team)
    exec(compile(ast.fix_missing_locations(ast.Module(keep, [])), "kernel", "exec"), env)
    entry = next(n for n in keep if isinstance(n, ast.FunctionDef) and any("prim_func" in ast.unparse(d) for d in n.decorator_list))
    names = [a.arg for a in entry.args.args]
    given = {n: Buf(t["shape"], t["dtype"], "ddr") for n, t in tensors.items()}
    kw = {k: v for k, v in params.items() if k in names}
    if "workers" in names and "workers" not in kw and len(names) - len(entry.args.defaults) > names.index("workers"):
        kw["workers"] = 6
    env[entry.name](**given, **kw)
    per = collections.defaultdict(collections.Counter)
    for (c, tid), n in H.count.items():
        per[c][tid] += n
    return {c: max(v.values()) for c, v in per.items()}
