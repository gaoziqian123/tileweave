"""Whole kernels made by tw_kernel/steps/ring_generate.py.

  meaning   the generated outer code is run (Python, one worker after the other) with the equations in place of the derived code of the blocks and compared
            with the serial program of the example run as formulas (tw_gen/formulas.py): the two decode examples, two programs that are no operators
            (tests/ring_programs), every legal plan.  A DMA here is the worst one: the target is garbage from the submit to the wait, a store reads its source at
            the wait; all buffers start as NaN, so a missing wait, a wrong slot, an early fetch or a missing padding gives a wrong result
  edits     a change of a loop, of the order of the calls or of the slice of a transfer in the example changes the generated code with the meaning of the
            changed program, or is refused
  refused   programs without a rule raise GenError
usage: python -B tests/test_ring_kernel.py          exit 0 when everything passes"""
import ast
import itertools
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("tests", "tw_kernel/steps", "tw_kernel", "tw_gen", "tw_derive", "tw_front")]
import problems  # noqa: E402
import ring  # noqa: E402
import ring_generate as G  # noqa: E402
import formulas as TF  # noqa: E402
import choice  # noqa: E402


class Late:
    """a DMA: the bytes move when it is waited for"""
    def __init__(s, dst, src, store):
        assert dst.shape == src.shape, (dst.shape, src.shape)
        s.dst, s.src, s.done = dst, src if store else src.copy(), False
        if not store:
            dst[...] = np.nan

    def wait(s):
        if not s.done:
            s.dst[...] = s.src
        s.done = True


class Fake:
    """the primitives the outer code uses, on numpy arrays"""
    def __init__(s, tensors): s.tensors, s.open = tensors, []
    Tensor, layout = None, type("L", (), dict(row_major=staticmethod(lambda: None)))
    worker = prim_func = inline = staticmethod(lambda f: f)
    serial = staticmethod(lambda *a: range(*a))
    min, max = staticmethod(min), staticmethod(max)
    ceildiv, align_up = staticmethod(lambda a, b: -(-a // b)), staticmethod(lambda a, b: -(-a // b) * b)
    alloc_vtcm = alloc_local = staticmethod(lambda shape, dtype: np.full(shape, np.nan))
    alloc_ticket_array = staticmethod(lambda n, engine: [None] * n)
    scalar_cast = staticmethod(lambda v, d, numeric: v)
    fill = staticmethod(lambda b, v: b.__setitem__(..., v))

    def copy(s, dst, src):
        assert dst.shape == src.shape, (dst.shape, src.shape)
        dst[...] = src

    def dma_submit(s, dst, src):
        s.open.append(Late(dst, src, any(np.shares_memory(dst, t) for t in s.tensors)))
        return s.open[-1]

    def wait_dma(s, t): t.wait()

    def work_run(s, f, n, *a):
        for tid in range(n):
            f(tid, n, *a)
        assert all(t.done for t in s.open), "a DMA that nobody waited for"

    def drain(s): pass


def stand_in(g, name):
    """the function of a block with its equations in place of its code"""
    p, fn = g.P[name], g.defs[name][1]
    order = re.search(r"def \w+\((.*)\):", p["signature"])[1].split(", ")
    prog = TF.Program.__new__(TF.Program)
    i, j = p["axes"].get("i"), p["axes"].get("j")
    results = G.derived.outputs(p)

    def run(*a):
        v = dict(zip(order, a))
        n = lambda x: int(x) if x.isdigit() else v[x]
        rows, cols = n(i[0]), n(j[0]) if j else 1
        env = dict(TF.MATH, i=np.arange(rows)[:, None], j=np.arange(cols)[None])
        for q in [x.arg for x in fn.args.args]:
            t, x = p["tensors"][q], v[p["tensors"][q].param]
            if t.fmt == "vec":
                env[q] = x[:rows].reshape(-1, 1).copy() if t.index == ("i",) else x[0]
            else:
                x = x if t.index == ("i",) else x[None]
                assert x.shape[1] >= (n(j[1]) if not j[1].isdigit() else -(-cols // 64) * 64), f"{name}: {q} has no room for whole registers"
                if t.pad_j is not None:
                    assert (x[:, cols:] == t.pad_j).all(), f"{name}: the columns of {q} behind the length do not hold {t.pad_j}"
                env[q] = x[:rows, :cols].copy()
            assert not np.isnan(np.asarray(env[q])).any(), f"{name}: {q} holds values nobody wrote"
        problems.lang.premises(p, env.get)
        for st in fn.body:
            e = st.value.left if isinstance(st.value, ast.BinOp) and isinstance(st.value.op, ast.RShift) else st.value
            env[st.targets[0].id] = TF.value(e, env)
        for r in results:
            t, y = p["tensors"][r], v[p["tensors"][r].param]
            if t.fmt == "vec":
                y[:] = 1e30                                              # a whole register is written
                y[:rows] = np.broadcast_to(env[r], (rows, 1))[:, 0]
            else:
                m = rows if t.index == ("i",) else 1
                (y if t.index == ("i",) else y[None])[:m, :cols] = np.broadcast_to(env[r], (m, cols))
    return run


def execute(g, text, params, tensors):
    """the outer code of the kernel on numpy tensors (changed in place)"""
    tree = ast.parse(text)
    blocks = {re.search(r"def (\w+)", t)[1]: n for n, (_, t) in g.source.items()}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name not in blocks]
    for f in tree.body:
        for a in f.args.args:
            a.annotation = None
        f.body = [x for x in f.body if "annotate_layout" not in ast.unparse(x)]          # an array is no dictionary key
    H = Fake(list(tensors.values()))
    env = dict(H=H, ROW=None, range=range, **{f: stand_in(g, n) for f, n in blocks.items()})
    exec(compile(ast.fix_missing_locations(tree), "generated", "exec"), env)
    env[g.kernel.name](*tensors.values(), **params["specializations"])


def example(case, text=None, folder=None):
    """the path of an example, or of a changed copy of it (the schedule data go by the name of the file)"""
    p = ROOT / "examples" / f"{case}.py"
    if text is None:
        return p
    q = Path(folder) / "examples" / f"{case}.py"
    q.parent.mkdir(exist_ok=True)
    q.write_text(text)
    return q


def generated(path, plan, shape, data=None):
    g = G.Gen(path, plan, "v79", data)
    g.default = shape
    text = g.run()
    return g, text, dict(specializations=dict({x: shape[x] for x in g.sizes}, workers=g.workers))


def serial(path, tensors, loops, sizes):
    """the serial program itself, as formulas"""
    old, TF.EX = TF.EX, Path(path).parent
    try:
        return TF.Program(Path(path).stem, tensors, loops, **sizes).run()
    finally:
        TF.EX = old


def tensors_of(g, shape, seed):
    r, out = np.random.default_rng(seed), {}
    for n, t in g.tensors.items():
        d = [int(shape.get(x[0], x[0])) for x in t.dims]
        out[n] = np.full(d, np.nan) if t.name in g.written else r.standard_normal(d)
    return out


def loops_of(g, shape, order=None):
    """the loops of the serial program and the place of a result that is a tensor"""
    out, N, kinds = {}, lambda x: int(shape.get(x, x)), g.loop_kinds
    for n in ast.walk(g.kernel):
        if isinstance(n, ast.For):
            v = n.target.id
            if kinds[id(n)] == "items":
                R = g.item["R"]
                out[v] = [slice(x, min(x + R, N(g.item["extent"]))) for x in range(0, N(g.item["extent"]), R)] if R else range(N(g.item["extent"]))
            else:
                out[v] = range(N(ast.unparse(n.iter.args[0])))
    names = [n.target.id for n in ast.walk(g.kernel) if isinstance(n, ast.For)]

    def store(T, o, y, loc):
        z = T[o].__getitem__(tuple(loc[v] for v in names))
        T[o][tuple(loc[v] for v in names)] = np.asarray(y).reshape(z.shape)
    out["store"] = store
    return out


def same(path, plan, shape, data=None, seed=1):
    """largest relative error of the generated outer code against the serial program"""
    g, text, params = generated(path, plan, shape, data)
    a = tensors_of(g, shape, seed)
    b = {k: v.copy() for k, v in a.items()}
    execute(g, text, params, a)
    serial(path, b, loops_of(g, shape), shape)
    worst = 0.0
    for k in a:
        assert not np.isnan(a[k]).any(), f"{k}: places nobody wrote"
        worst = max(worst, float(np.abs(a[k] - b[k]).max() / max(1e-30, np.abs(b[k]).max())))
    return worst, text


def plans(stores, params):
    for D, L, st in itertools.product((1, 2, 3), range(4), stores):
        for v in params:
            p = dict(depth=D, lead=L, store=st, **v)
            if L <= D and not [e for n in range(1, 7) for e in ring.check(p, n, SAME)]:
                yield p


def outer(text): return text[text.index("@H.worker\ndef item_worker"):]


def main():
    global SAME
    bad = []

    def report(name, ok, note=""):
        print(f"{name:58s} {'ok' if ok else 'BAD'} {note}", flush=True)
        if not ok:
            bad.append(name)
    TESTS = ROOT / "tests/ring_programs"
    f32 = ("f32", "M", 64)
    BLEND = lambda temps, share: dict(tensors=dict(A=("f16", "NA", 128), m=("f16", 128), C=("f16", "NA", 128), total=("f32", "NA")), workers=4, temps=temps,
                                      **(dict(shares=dict(NA=("NA", 4))) if share else {}))
    WALK = lambda temps: dict(tensors=dict(P=f32, d=("f32", "U", 64), w=("f16", "MW", "U"), Q=f32, seen=("f16", "M", "U", 64), size=("f32", "M", "U")), workers=3, temps=temps)
    # -- meaning
    jobs = [("gemm_decode", example("gemm_decode"), ("sync",), [dict(rows=r) for r in (4, 8, 32)], False, [dict(N=n, K=k) for n, k in ((70, 100), (2, 64), (193, 130), (12, 64))], None),
            ("gdn_decode", example("gdn_decode"), ("sync", "async"), [{}], True, [dict(T=t, HK=k, HV=v) for t, k, v in ((1, 4, 8), (3, 2, 14), (2, 5, 5))], None)]
    for temps in ("local", "vtcm"):
        jobs.append((f"blend {temps}", TESTS / "blend.py", ("sync", "async"), [dict(rows=r) for r in (4, 12)], False, [dict(NA=n) for n in (50, 3, 96)], BLEND(temps, temps == "vtcm")))
        jobs.append((f"walk {temps}", TESTS / "walk.py", ("sync", "async"), [{}], True, [dict(M=m, U=u, MW=w) for m, u, w in ((7, 3, 2), (1, 1, 1), (12, 2, 12))], WALK(temps)))
    for name, path, stores, params, SAME, shapes, data in jobs:
        n, worst = 0, 0.0
        for p in plans(stores, params):
            for sh in shapes:
                w, _ = same(path, p, sh, data)
                n, worst = n + 1, max(worst, w)
        report(f"meaning {name}", n > 0 and worst < 1e-12, f"{n} plan x shape, largest relative error {worst:.1e}")
    # -- edits of the examples
    SG, PG = dict(N=70, K=100), dict(depth=2, lead=2, store="sync", rows=8)
    SD, PD = dict(T=2, HK=4, HV=8), dict(depth=3, lead=2, store="async")
    edits = [("gemm_decode", "loop: a length that is not the one of W", [('steps(N, "rows")', 'steps(K, "rows")')], "refused"),
             ("gemm_decode", "order: the block in front of its fetch", [("        w = fetch_w(W)\n        Y = gd_dot(w, x)", "        Y = gd_dot(w, x)\n        w = fetch_w(W)")], "refused"),
             ("gemm_decode", "slice: always the same row", [("w = W[g]", "w = W[0]")], "refused"),
             ("gemm_decode", "formula: another equation", [("sum_j(w * x) ", "sum_j(w * x * x) ")], "changes"),
             ("gdn_decode", "loop: twice the steps", [("for t in each(T):", "for t in each(HK):")], "refused"),
             ("gdn_decode", "loop: the store in the token loop", [("        S1 = store_state(S)", "            S1 = store_state(S)")], "refused"),
             ("gdn_decode", "order: projection in front of q . k", [("            qk = gdd_dot(qr, kr)\n            sk, oq = gdd_proj(S, kr, qr)\n",
                                                                     "            sk, oq = gdd_proj(S, kr, qr)\n            qk = gdd_dot(qr, kr)\n")], "changes"),
             ("gdn_decode", "order: update in front of the projection", [("            S = gdd_update(S, a, kr, ub)\n", ""), ("            qk = gdd_dot(qr, kr)\n", "            qk = gdd_dot(qr, kr)\n            S = gdd_update(S, a, kr, qr)\n")], "changes"),
             ("gdn_decode", "order: the output in front of its inputs", [("            ub, o = gdd_out(vr, sk, oq, a, b, qk)\n", ""), ("            qk = gdd_dot(qr, kr)\n", "            ub, o = gdd_out(vr, sk, oq, a, b, qk)\n            qk = gdd_dot(qr, kr)\n")], "refused"),
             ("gdn_decode", "slice: the state of another head", [("S = S0[hv]", "S = S0[hv % HV]")], "changes"),
             ("gdn_decode", "slice: an index outside", [("S = S0[hv]", "S = S0[hv % HK]")], "refused"),
             ("gdn_decode", "slice: all heads store to one place", [("S1[hv] = S", "S1[0] = S")], "refused"),
             ("gdn_decode", "composition: q and k change places", [("gdd_wide(q[hv % HK, t]), gdd_wide(k[hv % HK, t])", "gdd_wide(k[hv % HK, t]), gdd_wide(q[hv % HK, t])")], "changes"),
             ("gdn_decode", "in place result under another name", [("S = gdd_update(S, a, kr, ub)", "S2 = gdd_update(S, a, kr, ub)")], "refused")]
    with tempfile.TemporaryDirectory() as tmp:
        for case, what, change, want in edits:
            sh, pl, SAME = (SG, PG, False) if case == "gemm_decode" else (SD, PD, True)
            t = (ROOT / f"examples/{case}.py").read_text()
            before = generated(example(case), pl, sh)[1]
            for a, b in change:
                assert t.count(a) == 1, (what, a)
                t = t.replace(a, b)
            q = example(case, t, tmp)
            try:
                w, after = same(q, pl, sh)
                got = "changes" if after != before and w < 1e-12 else f"same code {after == before}, error {w:.1e}"
                note = ""
            except G.F.SerialError as x:
                got, note = "refused", str(x).split(".py:", 1)[-1][:110]
            report(f"edit {case}: {what}", got == want, f"{got} {note}")
        # -- no rule
        base = (TESTS / "walk.py").read_text()
        refuse = [("a value handed to the next step in a new buffer", '@block(names=dict(x="x", z="x"))', "@block"),
                  ("a loop kind without a rule", "for u in each(U)", "for u in steps(U, 4)"),
                  ("arithmetic in a composition", "x = move(x, d[u], w[p % MW, u])", "x = move(x, d[u] + d[u], w[p % MW, u])"),
                  ("a step made by hand", "x = move(x, d[u], w[p % MW, u])", 'x = handwritten("tw_gen/gen.py")(move(x, d[u], w[p % MW, u]))'),
                  ("another length", "x: Row[f32, None], y: Row[f32, None]):\n    e", "x: Row[f32, None], y: Row[f16, None]):\n    e"),
                  ("a matrix step", "@vector\ndef step", "@matrix\ndef step")]
        for what, a, b in refuse:
            assert base.count(a) == 1, a
            q = Path(tmp) / "walk.py"
            q.write_text(base.replace(a, b).replace("import Row,", "import matrix, Row,"))
            try:
                generated(q, dict(depth=2, lead=1, store="sync"), dict(M=4, U=2, MW=2), WALK("local"))
                report(f"refused: {what}", False, "accepted")
            except (G.F.SerialError, problems.lang.BlockError) as x:
                report(f"refused: {what}", True, str(x).split(".py:", 1)[-1][:110])
        for what, plan in (("a plan that is not legal", dict(depth=1, lead=1, store="async")), ("a lead beyond the depth", dict(depth=2, lead=3, store="sync"))):
            try:
                generated(example("gdn_decode"), plan, SD)
                report(f"refused: {what}", False, "accepted")
            except G.F.SerialError as x:
                report(f"refused: {what}", True, str(x)[:110])
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    with choice.any_variant():                       # the outer code does not depend on them
        sys.exit(main())
