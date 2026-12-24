"""Whole kernels made by tw_kernel/steps/generate.py (one job of the workers and one of the matrix engine that meet at every step): the generated code runs on numpy arrays, the
equations in place of the code of the blocks, and is compared with the serial program of the example run as formulas.  Every worker and the matrix job is a thread; one runs at a
time and who goes on after a transfer, a barrier or a block is drawn at random.  A DMA is the worst one, every buffer starts as NaN.
  programs  GDN prefill, tests/step_programs/tide.py (no operator: other heads, workers, sizes, blocks); both forms of the code, plans drawn from the solver's space
  edits     a changed formula call, order or slice of an example changes the code with the meaning of the changed program, or is refused
  refused   programs without a rule
usage: python -B tests/test_step_kernel.py          exit 0 when everything passes"""
import ast
import re
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tw_gen")]
import formulas as TF  # noqa: E402
import test_lag_kernel as TL  # noqa: E402
import test_ring_kernel as TR  # noqa: E402
from test_ring_kernel import ROOT, example  # noqa: E402
import generate as G  # noqa: E402
import program as P  # noqa: E402
import serial_front as F  # noqa: E402
import solve as S  # noqa: E402

HERE = ROOT / "tests/step_programs"
schedules = F.schedule_of
F.schedule_of = lambda path: HERE / "schedules" / Path(path).name if (HERE / "schedules" / Path(path).name).exists() else schedules(path)


class Team:
    """threads, one of which runs"""
    def __init__(s, rng):
        s.rng, s.ready, s.waiting, s.error, s.now, s.me = rng, [], [], None, 0, threading.local()
        s.me.it = s.enter()

    def enter(s):
        x = SimpleNamespace(go=threading.Semaphore(0), done=False, seen=-1)
        s.ready.append(x)
        return x

    def start(s, f, *a):
        x = s.enter()

        def run():
            s.me.it = x
            x.go.acquire()
            try:
                if not s.error:
                    f(*a)
            except BaseException as e:                                           # noqa: BLE001
                s.error = s.error or e
            x.done = True
            s.ready.remove(x)
            s.changed()
            s.next().go.release()
        threading.Thread(target=run, daemon=True).start()
        return x

    def next(s):
        if not s.ready:
            s.error = s.error or AssertionError("everybody waits")
            s.changed()
        return s.ready[int(s.rng.integers(len(s.ready)))]

    def turn(s):
        me, x = s.me.it, s.next()
        if x is not me:
            x.go.release()
            me.go.acquire()
        if s.error:
            raise s.error

    def changed(s): s.ready, s.waiting, s.now = s.ready + s.waiting, [], s.now + 1

    def wait(s):
        """until somebody writes a cell or ends; at once when that happened since the last time (what was read may be old)"""
        me = s.me.it
        if me.seen != s.now:
            me.seen = s.now
            return s.turn()
        s.ready.remove(me)
        s.waiting.append(me)
        x = s.next()
        if x is not me:
            x.go.release()
            me.go.acquire()
        if s.error:
            raise s.error

    def join(s, team):
        while not all(x.done for x in team):
            s.wait()


class Fake(TL.Fake):
    def __init__(s, tensors, rng):
        super().__init__(tensors, True)
        s.team = Team(rng)

    record = staticmethod(lambda **k: SimpleNamespace(**k))
    worker = staticmethod(lambda *a, **k: (lambda f: f) if not a else a[0])
    dma_lean_queue = staticmethod(lambda: None)
    select_scalar = staticmethod(lambda c, a, b: a if c else b)

    def change(s, sleep=False): pass                                     # the calls below hand over themselves

    def pause(s): s.team.wait()

    def atomic_load(s, cell):
        s.team.turn()
        return cell[0][cell[1]]

    def atomic_store(s, cell, v):
        cell[0][cell[1]] = v
        s.team.changed()

    def atomic_fetch_add(s, cell, v):
        cell[0][cell[1]] += v
        s.team.changed()
        s.team.turn()

    def dma_submit(s, dst, src, **k):
        if "row_elements" in k:                                          # the last group of heads fills a part of the columns of its buffer
            dst = dst[:, :k["row_elements"]]
        t = super().dma_submit(dst, src, **k)
        t.by = s.team.me.it
        s.team.turn()
        return t

    def wait_dma(s, t):
        """the transfers of one thread end in order; a place without a transfer is done (data that is not there yet is NaN)"""
        for x in s.open[:s.open.index(t) + 1] if t is not None else ():
            if x.by is t.by and not x.done:
                x.wait()

    def hmx_product(s, *a, **k):
        super().hmx_product(*a, **k)
        s.team.turn()

    def work_run(s, f, n, *a):
        s.team.join([s.team.start(f, tid, n, *a) for tid in range(n)])

    def hmx_run(s, f, *a, cancel):
        assert s.job is None, "two jobs of the matrix engine at a time"
        s.job = s.team.start(f, 0, 1, *a)

    def wait_hmx_run(s):
        s.team.join([s.job])
        s.job = None

    def drain(s): assert all(t.done for t in s.open), "a DMA that nobody waited for"


class Cells(ast.NodeTransformer):
    """the cell of an atomic operation as (array, place)"""
    def visit_Call(s, n):
        s.generic_visit(n)
        if isinstance(n.func, ast.Attribute) and n.func.attr.startswith("atomic_"):
            n.args[0] = ast.Tuple([n.args[0].value, n.args[0].slice], ast.Load())
        return n


def execute(pr, text, tensors, sizes, seed):
    g, tree = pr.m.STEP, Cells().visit(ast.parse(text))
    blocks = {re.search(r"def (\w+)", t)[1]: n for n, (_, t) in g.source.items()}
    keep = lambda n: isinstance(n, ast.FunctionDef) and n.name not in blocks or isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
    tree.body = [n for n in tree.body if keep(n)]
    H = Fake(list(tensors.values()), np.random.default_rng(seed))

    def stand(n):
        f = TL.stand_in(g, n)
        return lambda *a: (f(*a), H.team.turn())[0]
    for f in tree.body:
        if isinstance(f, ast.FunctionDef):
            for a in f.args.args:
                a.annotation = None
            f.args.defaults = [ast.Constant(0) for _ in f.args.defaults]
            f.body = [x for x in f.body if "annotate_layout" not in ast.unparse(x)]
    env = dict(H=H, **{f: stand(n) for f, n in blocks.items()})
    exec(compile(ast.fix_missing_locations(tree), "generated", "exec"), env)
    inverse = TF.MATH["inverse"]                                         # a worker without a head in the last group works on values nobody wrote; those of a head reach the output
    TF.MATH["inverse"] = lambda m: np.full_like(m, np.nan) if np.isnan(m).any() else inverse(m)
    try:
        with np.errstate(all="ignore"):
            env[pr.m.ENTRY](*tensors.values(), **sizes)
    finally:
        TF.MATH["inverse"] = inverse


class Column:
    """a tensor whose last dimension runs over the heads: x = W[c, h] is column h, and the block that takes it, Vec[.., i, h], names the column again"""
    def __init__(s, x): s.x = x
    def __getitem__(s, k): return np.repeat(s.x[k][:, None], s.x.shape[1], 1)


def load(path, data=None, two=None): return P.load(path, "v79", data, two)


def same(pr, path, plan, sizes, seed=1):
    text, g = G.Gen(pr, plan).kernel("test"), pr.m.STEP
    a = TL.small(g, sizes, seed)
    b = {k: v.copy() for k, v in a.items()}
    execute(pr, text, a, sizes, seed)
    chunks = [slice(x, x + g.chunk) for x in range(0, sizes[g.length], g.chunk)]
    loops = {l["var"]: chunks if l["kind"] == "chunks" else range(int(l["args"][0])) for c in g.p["calls"] for l in c["loops"]}
    TR.serial(path, {k: Column(v) if g.tensors[k].dims[-1][0] == g.heads else v for k, v in b.items()}, loops, sizes)
    worst = 0.0
    for k in a:
        assert not np.isnan(a[k]).any(), f"{k}: places nobody wrote, or garbage"
        worst = max(worst, float(np.abs(a[k] - b[k]).max() / max(1e-30, np.abs(b[k]).max())))
    return worst, text


def legal(pr, count, seed):
    """plans of the solver's space, at random, that the full check accepts"""
    r, out = np.random.default_rng(seed), []
    every = [(n, k, S.table(pr, n, at)) for n in range(1, 5) for k in (1, 2, 3) for at in S.space(pr, n, k)]
    for q in r.permutation(len(every)):
        n, k, st = every[q]
        plan = dict(stages=st, groups=k, form="resident" if len(out) % 3 else "stepjob")
        if not any(pr.check(plan, m) for m in (1, 2, 3, 5)):
            out.append(plan)
        if len(out) == count:
            break
    return out, len(every)


def main():
    bad = []

    def report(name, ok, note=""):
        print(f"{name:66s} {'ok' if ok else 'BAD'} {note}", flush=True)
        if not ok:
            bad.append(name)
    tide, gdn = HERE / "tide.py", example("gdn_prefill")
    for name, path, size, count in (("tide", tide, "length", 24), ("gdn_prefill", gdn, "tokens", 14)):
        pr, worst, first = load(path), 0.0, None
        plans, every = legal(pr, count, 3)
        for k, plan in enumerate(plans):
            sizes = {size: 64 * (1, 2, 3, 5, 6)[k % 5]}
            try:
                w = same(pr, path, plan, sizes, k)[0]
            except AssertionError as x:
                w, first = float("inf"), first or f"{sizes} {plan}: {x}"
            worst = max(worst, w)
        report(f"meaning {name}", worst < 1e-9, f"{len(plans)} plans of {every}, largest relative error {worst:.1e} {first or ''}")
    plan = lambda case, pr: legal(pr, 2, 5)[0][1]
    edits = [("gdn_prefill", "formula: the output adds twice", "out = gdn_o5(oi, oa)", "out = gdn_o5(oa, oa)", "changes"),
             ("gdn_prefill", "matrix: another product", "qk = q @ ktw", "qk = qp @ ktw", "changes"),
             ("gdn_prefill", "matrix: the pieces overlap", "oi[:, 0:32] = qp @ state[:, 0:32]", "oi[:, 0:64] = qp @ state[:, 0:64]", "refused"),
             ("gdn_prefill", "matrix: the pieces cut elsewhere", ("oi[:, 0:32] = qp @ state[:, 0:32]", "oi[:, 32:128] = qp @ state[:, 32:128]"),
              ("oi[:, 0:64] = qp @ state[:, 0:64]", "oi[:, 64:128] = qp @ state[:, 64:128]"), "changes"),
             ("gdn_prefill", "slice: the decay of another row", "gdn_d4(delta, decay_a[63])", "gdn_d4(delta, decay_a[62])", "changes"),
             ("gdn_prefill", "slice: another piece of L", "l[32:64, 0:32] @ inv", "l[0:32, 0:32] @ inv", "changes"),
             ("gdn_prefill", "slice: another head of V", "V[c, h]", "V[c, h % 16]", "refused"),
             ("gdn_prefill", "slice: another tensor", "= Q[c, h % 16], K[c, h % 16]", "= K[c, h % 16], Q[c, h % 16]", "changes"),
             ("gdn_prefill", "slice: every head writes to one place", "output[c, h] = out", "output[c, 0] = out", "refused"),
             ("gdn_prefill", "order: concat the other way round", "concat(qr, kr)", "concat(kr, qr)", "changes"),
             ("gdn_prefill", "prev() forgotten", "mul_state(kp, prev(state), q", "mul_state(kp, state, q", "refused"),
             ("gdn_prefill", "a block of dependent columns on more columns", "a = gdn_decay(qk, decay_a)", "a = gdn_inv(qk)", "refused"),
             ("tide", "formula: the weight of another row", "Vec[f32, 9]", "Vec[f32, 8]", "changes"),
             ("tide", "matrix: the factors change places", "r = xt @ xs", "r = xs @ xt", "changes"),
             ("tide", "slice: another head of X", "X[c, h]", "X[c, 7 - h]", "refused"),
             ("tide", "a tensor read and written", "Z1[h] = zr", "Z0[h] = zr", "refused"),
             ("tide", "arithmetic in a composition", "z = turned(zh)\n\n\ni =", "z = turned(zh + zh)\n\n\ni =", "refused")]
    with tempfile.TemporaryDirectory() as tmp:
        for case, what, old, new, want in edits:
            path = gdn if case == "gdn_prefill" else tide
            t, size = path.read_text(), {"tokens" if case == "gdn_prefill" else "length": 192}
            for a, b in zip(*((x,) if isinstance(x, str) else x for x in (old, new))):
                assert t.count(a) == 1, (what, a)
                t = t.replace(a, b)
            q = example(case, t, tmp)
            pr = load(path)
            pl = plan(case, pr)
            before = G.Gen(pr, pl).kernel("test")
            try:
                w, after = same(load(q), q, pl, size)
                got, note = "changes" if after != before and w < 1e-9 else f"same code {after == before}, error {w:.1e}", ""
            except (F.SerialError, SystemExit, AssertionError) as x:
                got, note = "refused" if not isinstance(x, AssertionError) or "plan" in str(x) else "wrong", str(x).split(".py:", 1)[-1][:110].replace("\n", " ")
            report(f"edit {case}: {what}", got == want, f"{got} {note}")
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    with TR.choice.any_variant():                    # the outer code does not depend on them
        sys.exit(main())
