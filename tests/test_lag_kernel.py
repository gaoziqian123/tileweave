"""Whole kernels made by tw_kernel/steps/lag_generate.py, checked as in test_ring_kernel.py: the generated outer code runs on numpy arrays with the equations in place of the
code of the blocks and is compared with the serial program of the example run as formulas, for many plans, worker counts and sizes.  A DMA is the worst one; the job of
the matrix engine runs either at its start or at its end; the threads of a team (sync = team) run one at a time and change at random at every counter, DMA and block; every buffer starts as NaN and what a block writes behind the length of a row is NaN too.
  programs  the two linear-attention examples, the DSA indexer (one loop, no value for the next turn), tests/lag_programs/drift.py (no operator: a value used on both sides of a product, a value carried in tiles)
  edits     a changed loop, order of calls or slice in the example changes the code with the meaning of the changed program, or is refused
  refused   programs and plans without a rule
usage: python -B tests/test_lag_kernel.py          exit 0 when everything passes"""
import ast
import contextlib
import re
import sys
import tempfile
import threading
import types
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tw_gen")]
import formulas as TF  # noqa: E402
import test_ring_kernel as TR  # noqa: E402
from test_ring_kernel import ROOT, example  # noqa: E402
import lag  # noqa: E402
import lag_generate as G  # noqa: E402


class Turns:
    """threads that run one at a time; change() hands over to one drawn at random"""
    def __init__(s, jobs, seed):
        s.r, s.cv, s.alive, s.now, s.error, s.asleep = np.random.default_rng(seed), threading.Condition(), set(range(len(jobs))), None, None, set()
        s.me, s.version = threading.local(), 0
        # some threads are slow: an unfair draw shows more orders than a fair one
        s.weight = s.r.choice([1.0, .02], len(jobs))
        ts = [threading.Thread(target=s.run, args=(n, f)) for n, f in enumerate(jobs)]
        with s.cv:
            s.draw()
        for x in ts:
            x.start()
        for x in ts:
            x.join()
        if s.error:
            raise s.error

    def draw(s):
        ids = sorted(s.alive - s.asleep)
        if s.alive and not ids:
            s.error, s.asleep, ids = s.error or AssertionError("every thread waits for a counter"), set(), sorted(s.alive)
        s.now = int(s.r.choice(ids, p=s.weight[ids] / s.weight[ids].sum())) if ids else None
        s.cv.notify_all()

    def run(s, n, f):
        s.me.n, s.me.seen = n, None
        with s.cv:
            s.cv.wait_for(lambda: s.now == n)
        try:
            with np.errstate(all="ignore"):
                f()
        except BaseException as x:
            s.error = s.error or x
        with s.cv:
            s.alive.discard(n)
            s.asleep = s.asleep if not s.error else set()
            s.draw()

    def change(s, sleep=False):
        """sleep: a thread that polls a counter is not drawn before one has changed"""
        if s.error:
            raise AssertionError("another thread has failed")
        with s.cv:
            if sleep:                                                 # not when a counter has changed since the first load of this round
                s.asleep |= {s.me.n} if s.me.seen == s.version else set()
                s.me.seen = None
            s.draw()
            s.cv.wait_for(lambda: s.now == s.me.n)
        if s.error:
            raise AssertionError("another thread has failed")


class Fake(TR.Fake):
    def __init__(s, tensors, late):
        super().__init__(tensors)
        s.late, s.job, s.made, s.team, s.seed = late, None, list(tensors), None, 0

    def change(s, sleep=False):
        if s.team:
            s.team.change(sleep)

    def atomic_load(s, x):
        if s.team and s.team.me.seen is None:
            s.team.me.seen = s.team.version
        s.change()
        return x

    def store(s, cells, at, x):
        s.change()
        cells[at] = x
        if s.team:
            s.team.asleep, s.team.version = set(), s.team.version + 1

    def pause(s): s.change(True)
    select_scalar = staticmethod(lambda c, a, b: a if c else b)

    def work_run(s, f, n, *a):
        if f.__name__ != "team_worker":
            return super().work_run(f, n, *a)
        job, s.job, s.seed = s.job, (lambda: None), s.seed + 1
        s.team = Turns.__new__(Turns)
        s.team.__init__([job, *((lambda t: lambda: f(t, n, *a))(t) for t in range(n))], s.seed + 10 * s.late)
        s.team = None
        assert all(x.done for x in s.open), "a DMA that nobody waited for"

    layout = type("L", (), dict(row_major=staticmethod(lambda: None), physical_tile32=staticmethod(lambda **k: None), tile32=staticmethod(lambda **k: None)))
    stack_budget = hmx_scales = staticmethod(lambda *a: None)
    hmx_sequence = outline = staticmethod(contextlib.nullcontext)

    def alloc_vtcm(s, shape, dtype):
        s.made.append(np.full(shape, np.nan))
        return s.made[-1]

    alloc_ddr = alloc_vtcm

    def dma_submit(s, dst, src, src_offset=None, dst_offset=None, rows=None, row_elements=None, src_stride=None, dst_stride=None):
        if rows is not None:                                             # the numbers of a transfer with gaps say the same as the two slices
            for x, off, stride in ((src, src_offset, src_stride), (dst, dst_offset, dst_stride)):
                own = next(m for m in s.made if np.shares_memory(m, x))
                assert (x.__array_interface__["data"][0] - own.__array_interface__["data"][0]) // 8 * 4 == off, "offset of a column"
                assert x.shape == (rows, row_elements) and x.strides[0] // 8 * 4 == stride, "stride of a column"
        s.change()
        return super().dma_submit(dst, src)

    def hmx_product(s, dst, lhs, rhs, scales, store=None):
        assert not np.shares_memory(dst, lhs) and not np.shares_memory(dst, rhs)
        s.change()
        dst[...] = np.maximum(lhs @ rhs, 0) if store == "relu" else lhs @ rhs

    def hmx_run(s, f, *a, cancel):
        assert s.job is None, "two jobs of the matrix engine at a time"
        s.job = lambda: f(0, 1, *a)
        if not s.late and f.__name__ != "team_matrix_worker":
            s.job()
            s.job = lambda: None

    def wait_hmx_run(s):
        s.job()
        s.job = None


def stand_in(g, name):
    p, fn = g.P[name], g.defs[name][1]
    order = re.search(r"def \w+\((.*)\):", p["signature"])[1].split(", ")
    i, j, wide = p["axes"].get("i"), p["axes"].get("j"), p.get("cols") or {}
    results = G.R.derived.outputs(p)

    def run(*a):
        v = dict(zip(order, a))
        rows, cols = (int(x) if x.isdigit() else v[x] for x in (i[0], "1" if j is None else j[0] if j[0].isdigit() or j[0] in v else j[1]))
        env = dict(TF.MATH, i=np.arange(rows)[:, None], j=np.arange(cols)[None], I=np.eye(rows))
        for q in [x.arg for x in fn.args.args]:
            t = p["tensors"][q]
            x = v[t.param].T if t.view else v[t.param]
            n = t.index[0] if t.index else None
            first = 0 if n in (None, "i") else int(n.split()[-1])
            if t.fmt == "vec":
                x = x[:, v[t.index[1]]] if len(t.index) == 2 else x                                  # one column of a matrix
                env[q] = x[first:first + rows].reshape(-1, 1).copy() if n is not None and "i" in n else x[first]
            else:
                x = x[None] if n is None else x[first:first + (rows if "i" in n else 1)]
                assert len(x) == (rows if n is not None and "i" in n else 1) and x.shape[1] >= int(wide.get(q, cols)), f"{name}: {q} is too small"
                env[q] = x[:, :int(wide.get(q, cols))].copy()
        TR.problems.lang.premises(p, env.get)
        for st in fn.body:
            e = st.value.left if isinstance(st.value, ast.BinOp) and isinstance(st.value.op, ast.RShift) else st.value
            env[st.targets[0].id] = TF.value(e, env)
        for r in results:
            t, y = p["tensors"][r], v[p["tensors"][r].param]
            if t.fmt == "vec":
                y[:rows] = np.broadcast_to(env[r], (rows, 1))[:, 0]
            else:
                m = rows if t.index == ("i",) else 1
                (y if t.index == ("i",) else y[None])[:m, :cols] = np.broadcast_to(env[r], (m, cols))
    return run


def step(H, f):
    def run(*a):
        H.change()
        f(*a)
    return run


def execute(g, text, params, tensors, workers, late):
    tree = ast.parse(text)
    blocks = {re.search(r"def (\w+)", t)[1]: n for n, (_, t) in g.source.items()}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name not in blocks]
    for f in tree.body:
        for a in f.args.args:
            a.annotation = None
        f.body = [x for x in f.body if "annotate_layout" not in ast.unparse(x)]
    for x in ast.walk(tree):                                                # H.atomic_store(cells[at], x) gives H the place, not the value in it
        if isinstance(x, ast.Call) and ast.unparse(x.func) == "H.atomic_store":
            x.func.attr, x.args = "store", [x.args[0].value, x.args[0].slice, x.args[1]]
    H = Fake(list(tensors.values()), late)
    env = dict(H=H, ROW=None, range=range, **{f: step(H, stand_in(g, n)) for f, n in blocks.items()})
    exec(compile(ast.fix_missing_locations(tree), "generated", "exec"), env)
    with np.errstate(all="ignore"):
        env[g.kernel.name](*tensors.values(), workers=workers, **params["specializations"])


NEGATIVE = {"kda_prefill": {"G"}, "mamba2_prefill": {"A_diag"}}                   # inputs that keep the premise falling= of a block: log decays <= 0


def small(g, shape, seed):
    r, out = np.random.default_rng(seed), {}
    for n, t in g.tensors.items():
        d = [int(shape.get(x[0], x[0])) for x in t.dims]
        out[n] = np.full(d, np.nan) if t.name in g.written else r.standard_normal(d) * .05          # exponents stay small
        if n in NEGATIVE.get(g.kernel.name, ()):
            out[n] = -np.abs(out[n])
    return out


def generated(path, plan, shape, data=None):
    g, text = G.build(path, plan, shape, "v79", data)
    return g, text, G.generate(path, plan, shape, "v79", data)[1]                                   # generate() also checks the plan


def same(path, plan, shape, data=None, workers=6, late=False, seed=1):
    g, text, params = generated(path, plan, shape, data)
    a = small(g, shape, seed)
    b = {k: v.copy() for k, v in a.items()}
    execute(g, text, params, a, workers, late)
    N = lambda x: int(shape.get(x, x))
    loops = {}
    for c in g.p["calls"]:
        for l in c["loops"]:
            loops[l["var"]] = (range(1) if l["kind"] == "windows" else [slice(x, x + g.chunk) for x in range(0, N(g.length), g.chunk)] if l["kind"] == "chunks"
                               else range(N(l["args"][0])))
    TR.serial(path, b, loops, shape)
    worst = 0.0
    for k in a:
        assert not np.isnan(a[k]).any(), f"{k}: places nobody wrote, or garbage"
        worst = max(worst, float(np.abs(a[k] - b[k]).max() / max(1e-30, np.abs(b[k]).max())))
    return worst, text


def legal_plans(path, shape, data, count, seed, only=lambda p: True):
    """plans of the solver's kind, at random, that are legal for all worker counts"""
    m = lag.tables(path)
    g = G.LagGen(path, {}, "v79", data)
    m.HEADS, m.LENGTH, m.CHUNK, m.WORKERS, m.CAPACITY = g.heads, g.length, g.chunk, g.workers, 10 ** 9
    every = [p for p in lag.plans(m, shape, lambda s, p: p["window"]) if only(p)]
    r, out, tried = np.random.default_rng(seed), [], 0
    for q in r.permutation(len(every)):
        p = dict(every[q], window=int(r.integers(1, every[q]["window"] + 1)))
        tried += 1
        if not any(lag.check(m, p, b, w) for b in set(lag.batches(shape, m, p)) for w in range(1, m.WORKERS + 1)):
            out.append(p)
        if len(out) == count:
            break
    return out, tried


DRIFT = dict(tensors=dict(X=("f32", "L", "n", 64), U=("f32", "L", "n"), M=("f32", "L", "kinds", 64), Z0=("f32", "n", 64, 64), Y=("f32", "L", "n", 64), Z1=("f32", "n", 64, 64)), workers=4)


def main():
    bad = []

    def report(name, ok, note=""):
        print(f"{name:62s} {'ok' if ok else 'BAD'} {note}", flush=True)
        if not ok:
            bad.append(name)
    drift = ROOT / "tests/lag_programs/drift.py"
    data = dict(DRIFT)
    jobs = [("kda_prefill", example("kda_prefill"), None, [dict(T=t, n_heads=h) for t, h in ((64, 7), (320, 3), (256, 13))], 5),
            ("mamba2_prefill", example("mamba2_prefill"), None, [dict(T=t, n_heads=h, n_groups=k) for t, h, k in ((64, 32, 1), (320, 6, 3), (256, 40, 4))], 6),
            ("dsa_indexer", example("dsa_indexer"), None, [dict(T=t, S=s, n_heads=h, D=d) for t, s, h, d in ((7, 96, 32, 64), (33, 160, 96, 192), (15, 2080, 64, 64))], 6),
            ("drift", drift, data, [dict(L=t, n=h, kinds=k) for t, h, k in ((64, 4, 2), (384, 5, 5), (256, 12, 3))], 8)]
    for name, path, d, shapes, count in jobs:
        n, worst, first, tries, cuts, teams = 0, 0.0, None, 0, set(), 0
        for q, sh in enumerate(shapes):
            ps, tried = legal_plans(path, sh, d, count, q)
            more, again = legal_plans(path, sh, d, count, q, lambda p: "sync" in p)
            ps, tries = ps + more, tries + tried + again
            cuts |= {p["cut"] for p in ps}
            teams += sum("sync" in p for p in ps)
            for k, p in enumerate(ps):
                try:
                    w, _ = same(path, p, sh, d, workers=(4 if d else 6) if k % 2 else 1 + k % 5, late=bool(k // 2 % 2))
                except AssertionError as x:
                    w = float("inf")
                    first = first or f"{sh} {p}: {x}"
                n, worst = n + 1, max(worst, w)
        report(f"meaning {name}", len(cuts) == 2 and teams and worst < 1e-9, f"{n} plan x shape ({teams} with one team, {tries} drawn), largest relative error {worst:.1e} {first or ''}")
    p = dict(off=dict(A=0, H1=1, B=2, H2=3, C=4, H3=5, D=6), after=dict(H1=False, H2=False, H3=False), order=["A", "B", "C", "D"], stride=1, slots=2, hpw=1, cut="run", team=6, resident=13, window=4)
    try:
        generated(example("kda_prefill"), p, dict(T=256, n_heads=13))
        report("refused: a plan that is not legal", False, "accepted")
    except G.GenError as x:
        report("refused: a plan that is not legal", True, str(x)[-90:])
    for no in (("team",), ("cut",), ("cut", "team")):
        try:
            generated(example("kda_prefill"), {k: v for k, v in p.items() if k not in no}, dict(T=256, n_heads=13))
            report(f"refused: an old plan without {' and '.join(no)}", False, "accepted")
        except G.GenError as x:
            report(f"refused: an old plan without {' and '.join(no)}", all(n in str(x) for n in no), str(x)[:110])
    # one team: two workers have a whole step between them, not only a later step; and no block behind a step
    m = types.SimpleNamespace(ORDER=("make", "mix", "take"), ENGINE=dict(make="vector", mix="matrix", take="vector"), WRITES=dict(make=("x",), mix=("y",), take=("s",)),
                              READS=dict(make=(), mix=("x",), take=("y", "s@prev")), BUFFERS=dict(x="slot", y="slot", s="head"))
    q = dict(off=dict(make=0, mix=1, take=2), after=dict(mix=False), order=["take", "make"], stride=1, slots=2, hpw=1, cut="run", team=4, resident=5, window=4)
    for what, plan, heads, legal in (("a head goes to another worker, fork and join", q, 5, True), ("a head goes to another worker, one team", dict(q, sync="team"), 5, False),
                                     ("the same with two steps between the items", dict(q, sync="team", stride=2), 5, True),
                                     ("a head stays with its worker, one team", dict(q, sync="team", cut="chunk"), 5, True), ("one team, a block behind a step", dict(q, sync="team", after=dict(mix=True)), 5, False)):
        e = lag.check(m, plan, heads, 4)
        report(f"order: {what}", (not e) == legal, e[0] if e else "legal")
    P = dict(off=dict(A=0, H=1, B=2), after=dict(H=False), order=["B", "A"], stride=1, slots=2, hpw=2, cut="chunk", team=6, resident=40, window=2)
    SM, SK = dict(T=256, n_heads=40, n_groups=4), dict(T=192, n_heads=13)
    PK = dict(p, stride=4, slots=2, order=["D", "C", "B", "A"], window=3)
    edits = [("mamba2_prefill", "loop: one group for every head", [("            for b in each(n_groups):", "            for b in each(n_heads):")], "refused"),
             ("mamba2_prefill", "loop: the window part per head", [("            for b in each(n_groups):", "            for b in steps(n_groups, 2):")], "refused"),
             ("mamba2_prefill", "slice: another head of X", [("m_x(X[c, hg], ", "m_x(X[c, 0], ")], "refused"),
             ("mamba2_prefill", "slice: every head writes to one place", [("Y[c, hg] = ", "Y[c, 0] = ")], "refused"),
             ("mamba2_prefill", "slice: the group of the heads", [("yot = ct[hg * n_groups // n_heads]", "yot = ct[0]")], "refused"),
             ("mamba2_prefill", "slice: an index that can be outside", [("yot = ct[hg * n_groups // n_heads]", "yot = ct[hg * n_heads // n_groups]")], "refused"),
             ("mamba2_prefill", "order: B in front of H", [("                mt, xct, xwct, sct = A(X, cb32, cumT, dtsT, prev(state))\n                ydt, yot, dst = H(mt, xct, sct, xwct, ct, btt)\n",
                                                          "                ydt, yot, dst = H(mt, xct, sct, xwct, ct, btt)\n                mt, xct, xwct, sct = A(X, cb32, cumT, dtsT, prev(state))\n")], "refused"),
             ("mamba2_prefill", "matrix: another product", [("ydt = mt @ xct ", "ydt = mt @ xwct ")], "changes"),
             ("mamba2_prefill", "matrix: the factors change places", [("dst = btt[hg * n_groups // n_heads] @ xwct", "dst = xwct @ btt[hg * n_groups // n_heads]")], "refused"),
             ("kda_prefill", "order: S^T is packed before S is decayed", [("    s = kda_s(s, kda_dec(g), ds_t)\n    scol = tr_kn(row_half(s))", "    scol = tr_kn(row_half(s))\n    s = kda_s(s, kda_dec(g), ds_t)")], "changes"),
             ("kda_prefill", "slice: another piece of A_qk", [("aqk_t[32:64, 0:32] = lq_t @ rk_ct", "aqk_t[0:32, 32:64] = lq_t @ rk_ct")], "changes"),
             ("kda_prefill", "prev() forgotten", [("bkg_t, qg_t, prev(scol),", "bkg_t, qg_t, scol,")], "refused"),
             ("kda_prefill", "loop: chunks inside heads", [("    for c in steps(T, 64):\n        for hg in each(n_heads):", "    for hg in each(n_heads):\n        for c in steps(T, 64):")], "refused")]
    with tempfile.TemporaryDirectory() as tmp:
        for case, what, change, want in edits:
            pl, sz = (P, SM) if case == "mamba2_prefill" else (PK, SK)
            t = (ROOT / f"examples/{case}.py").read_text()
            before = generated(example(case), pl, sz)[1]
            for a, b in change:
                assert t.count(a) == 1, (what, a)
                t = t.replace(a, b)
            q = example(case, t, tmp)
            try:
                w, after = same(q, pl, sz)
                got, note = "changes" if after != before and w < 1e-9 else f"same code {after == before}, error {w:.1e}", ""
            except G.F.SerialError as x:
                got, note = "refused", str(x).split(".py:", 1)[-1][:110]
            except AssertionError as x:
                got, note = "wrong", str(x)[:110]
            report(f"edit {case}: {what}", got == want, f"{got} {note}")
        base = drift.read_text()
        for what, a, b in [("a sum in a matrix block", "q = z @ p", "q = z @ p + p"), ("arithmetic in a composition", "z = tiles(rows_of(q))", "z = tiles(rows_of(q) + x)"),
                           ("a value of the program that is a piece of another one", "z = tiles(Z0[h])", "z = tiles(Z0[h])[0:32]"),
                           ("a tensor read and written", "Z1[h] = rows_of(z)", "Z0[h] = rows_of(z)"), ("a matrix block per head in front of the loop", "@vector\ndef first", "@matrix\ndef first")]:
            assert base.count(a) == 1, a
            q = Path(tmp) / "drift.py"
            q.write_text(base.replace(a, b).replace("Z1 = last", "Z0 = last" if "Z0[h] = " in b else "Z1 = last"))
            try:
                generated(q, dict(off=dict(left=0, mix=1, right=2), after=dict(mix=False), order=["left", "right"], stride=2, slots=1, hpw=1, cut="run", team=4, resident=8, window=1), dict(L=64, n=8, kinds=2), data)
                report(f"refused: {what}", False, "accepted")
            except G.F.SerialError as x:
                report(f"refused: {what}", True, str(x).split(".py:", 1)[-1][:110])
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    with TR.choice.any_variant():                    # the outer code does not depend on them
        sys.exit(main())
