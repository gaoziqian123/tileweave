"""Whole kernels made by tw_kernel/steps/queue_generate.py, checked as in test_ring_kernel.py: the generated outer code runs on numpy arrays with the equations in place of the
code of the blocks and is compared with the serial program of the example run as formulas, for many plans, orders of the steps and sizes.  A DMA is the worst one; a product of
the queue runs either when it is submitted or when somebody waits for it (then with what its buffers hold at that time); every buffer starts as NaN and what a block may leave
behind its lengths is NaN.
  meaning   FA decode, and two programs that are no operators (tests/queue_programs)
  edits     a changed loop, order of calls, slice or product in the example changes the code with the meaning of the changed program, or is refused
  refused   programs, plans and orders without a rule
usage: python -B tests/test_queue_kernel.py          exit 0 when everything passes"""
import ast
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tw_gen")]
import formulas as TF  # noqa: E402
import test_ring_kernel as TR  # noqa: E402
from test_ring_kernel import ROOT, example  # noqa: E402
import queue_generate as G  # noqa: E402
import ring  # noqa: E402
import turns  # noqa: E402


class Fake(TR.Fake):
    layout = type("L", (), dict(row_major=staticmethod(lambda: None), physical_tile32=staticmethod(lambda **k: None)))
    stack_budget = staticmethod(lambda *a: None)
    scalar = staticmethod(lambda d, v: v)

    def __init__(s, tensors, late, reverse):
        super().__init__(tensors)
        s.late, s.reverse, s.jobs, s.done = late, reverse, [], 0

    def work_run(s, f, n, *a):
        assert n >= 1
        for tid in (reversed(range(n)) if s.reverse else range(n)):
            f(tid, n, *a)

    def hmx_submit(s, dst, lhs, rhs, valid_m, valid_n, valid_k, slot, m_tiles, n_tiles, k_tiles, lhs_row_stride, rhs_col_stride, dst_row_stride, dst_col_stride, completion,
                   scale=1.0, prefix=None, prefix_lhs_row_stride=None, prefix_rhs_row_stride=None, prefix_rhs_col_stride=None):
        assert lhs.shape[1] == rhs.shape[0] and lhs_row_stride == lhs.shape[1] * 64 and rhs_col_stride == rhs.shape[0] * 64, "strides of the factors"
        assert (dst_row_stride, dst_col_stride) == (dst.shape[1] * 64, 2048) or dst.shape[0] == 32, "strides of the result"
        assert m_tiles * 32 <= min(dst.shape[0], lhs.shape[0]) and n_tiles * 32 <= min(dst.shape[1], rhs.shape[1]) and k_tiles * 32 <= lhs.shape[1]
        assert -(-valid_m // 32) == m_tiles and -(-valid_n // 32) == n_tiles and -(-valid_k // 32) == k_tiles
        assert not any(np.shares_memory(dst, x) for x in (lhs, rhs, *(prefix or ())))
        m, n, k = m_tiles * 32, n_tiles * 32, k_tiles * 32

        def job():
            z = lhs[:m, :k] @ rhs[:k, :n] * scale
            if prefix:
                d, x = prefix
                for t in range(m_tiles):
                    z[t * 32:t * 32 + 32] += d[t] @ x[t * 32:t * 32 + 32, :n]
            dst[:m, :n] = z
        s.jobs.append(job)
        if not s.late:
            s.wait_hmx(len(s.jobs))
        return len(s.jobs)

    def wait_hmx(s, t):
        assert t is not None and t <= len(s.jobs), "a wait for a product that was not submitted"
        while s.done < t:
            s.jobs[s.done]()
            s.done += 1

    def drain(s):
        assert s.done == len(s.jobs), "a product that nobody waited for"
        assert all(t.done for t in s.open), "a DMA that nobody waited for"


def stand_in(g, name):
    p, fn = g.P[name], g.defs[name][1]
    order = re.search(r"def \w+\((.*)\):", p["signature"])[1].split(", ")
    i, j = p["axes"].get("i"), p["axes"].get("j")
    results = G.R.derived.outputs(p)
    own = re.search(r"^    for \w+ in H\.serial\(tid, (.*), nworkers\):$", g.source[name][1], re.M)

    def run(tid, nworkers, *a):
        v = dict(zip(order, (tid, nworkers, *a)))
        n = lambda x: int(x) if x.isdigit() else v[x]
        rows, cols = n(i[0]), n(j[0])
        room = n(j[1]) if j[1] is not None else -(-cols // 64) * 64
        env = dict(TF.MATH, i=np.arange(rows)[:, None], j=np.arange(cols)[None])
        for q in [x.arg for x in fn.args.args]:
            t = p["tensors"][q]
            x = v[t.param].T if t.view else v[t.param]
            if t.fmt == "vec":
                env[q] = x[:rows].reshape(-1, 1).copy() if t.index == ("i",) else x[0]
            else:
                x = x if t.index == ("i",) else x[None] if t.index == () else x[int(t.index[0]):][:1]
                assert len(x) >= (rows if t.index == ("i",) else 1) and x.shape[1] >= cols, f"{name}: {q} is too small"
                env[q] = x[:rows, :cols].copy()
        for st in fn.body:
            e = st.value.left if isinstance(st.value, ast.BinOp) and isinstance(st.value.op, ast.RShift) else st.value
            env[st.targets[0].id] = TF.value(e, env)
        if nworkers > 1:                                              # the block's own loop over groups: this thread's groups along the axis it shares out
            ax = 0 if re.search(rf"\b{i[0]}\b", own[1]) and not i[0].isdigit() else 1
            groups = eval(own[1], dict(H=Fake([], 0, 0), **v))
            size = -(-(rows, cols)[ax] // groups) if groups else 1
            size = -(-size // 32) * 32 if any(p["tensors"][r].fmt == "tile" for r in results) else size
            mine = np.arange((rows, cols)[ax]) // size % nworkers == tid
        for r in results:
            t, y = p["tensors"][r], v[p["tensors"][r].param]
            if t.fmt == "diag":
                k = np.arange(-(-rows // 32) * 32)                   # a 32 x 32 tile per 32 rows
                y[k // 32, k % 32, k % 32] = 7.0                     # behind the length: any number
                y[k[:rows] // 32, k[:rows] % 32, k[:rows] % 32] = np.broadcast_to(env[r], (rows, 1))[:, 0]
            elif t.fmt == "vec":
                y[:] = np.nan
                y[:rows] = np.broadcast_to(env[r], (rows, 1))[:, 0]
            else:
                y = y if t.index == ("i",) else y[None]
                m = rows if t.index == ("i",) else 1
                z = np.full(y.shape, np.nan)
                tall = -(-m // 32) * 32 if t.fmt == "tile" else m
                z[m:tall] = 5.0 if t.pad_i == "kept" else 0 if t.pad_i == 0 else np.nan          # kept: finite, any number
                z[:m, cols:] = 0 if t.pad_j == 0 else np.nan
                z[:m, :cols] = np.broadcast_to(env[r], (m, cols))
                if nworkers > 1:
                    pick = np.zeros(y.shape, bool)
                    pick[(slice(0, tall),) if ax == 0 else (slice(0, tall), slice(0, room))] = True
                    k = np.arange(y.shape[ax]) // size % nworkers == tid
                    pick &= k[:, None] if ax == 0 else k[None]
                    y[pick] = z[pick]
                else:
                    y[:tall, :max(room, cols)] = z[:tall, :max(room, cols)]
    return run


def execute(g, text, params, tensors, late, reverse):
    tree = ast.parse(text)
    blocks = {re.search(r"def (\w+)", t)[1]: n for n, (_, t) in g.source.items()}
    names = [n.targets[0].id for n in tree.body if isinstance(n, ast.Assign)]
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name not in blocks]
    for f in tree.body:
        for a in f.args.args:
            a.annotation = None
        f.body = [x for x in f.body if "annotate_layout" not in ast.unparse(x)]
    H = Fake(list(tensors.values()), late, reverse)
    env = dict(H=H, range=range, **{n: None for n in names}, **{f: stand_in(g, n) for f, n in blocks.items()})
    exec(compile(ast.fix_missing_locations(tree), "generated", "exec"), env)
    with np.errstate(all="ignore"):
        env[g.kernel.name](*tensors.values(), **params)


def inputs(g, seed):
    r, out = np.random.default_rng(seed), {}
    for n, t in g.tensors.items():
        d = [int(eval(x[0], {}, dict(g.default))) for x in t.dims]
        out[n] = np.full(d, np.nan) if t.name in g.written else r.standard_normal(d)
        if n == "mask":                                                                       # some columns are left out, never all of them
            out[n] = np.where(r.random(d) < .3, -np.inf, out[n])
            out[n].flat[0] = 0.0
    return out


def same(path, plan, shape, data=None, late=True, reverse=False, workers=6, seed=1):
    """largest relative error of the generated outer code against the serial program"""
    g, text = G.build(path, plan, shape, "v79", data)
    a = inputs(g, seed)
    b = {k: v.copy() for k, v in a.items()}
    execute(g, text, dict({x: g.default[x] for x in g.sizes}, workers=workers), a, late, reverse)
    N = lambda x: int(g.default.get(x, x))
    loops = {l["var"]: TF.pieces(N(l["extent"]), g.piece) if l["count"] else range(N(l["extent"])) for l in g.loops}

    def store(T, o, y, loc):
        z = T[o]
        for l in g.loops if not g.outer else g.loops[:1]:
            z = z.reshape(-1, len(z) // N(l["extent"]), *z.shape[1:])[loc[l["var"]]] if not l["count"] else z[loc[l["var"]]]
        z[...] = np.asarray(y).reshape(z.shape)
    TR.serial(path, b, dict(loops, store=store), g.default)
    worst = 0.0
    for k in a:
        m = np.isfinite(b[k])
        assert (np.isfinite(a[k]) == m).all(), f"{k}: places nobody wrote, or garbage"
        worst = max(worst, float(np.abs(a[k][m] - b[k][m]).max() / max(1e-30, np.abs(b[k][m]).max())))
    return worst, text


SPREAD = dict(tensors=dict(U=("f16", "M * R", 64), A=("f16", "M", "N", 64), out=("f32", "M * R", 64)), sizes=dict(R=("rows", "M")), workers=4)
PLAIN = dict(tensors=dict(A=("f16", "N", 64), W=("f16", 64, 64), bias=("f16", 64), C=("f32", "N", 64)), workers=5)


def orders_of(path, plan, shape, data, count, seed):
    """legal orders of the steps, at random: [[first step, shift], ..]"""
    g, _ = G.build(path, plan, shape, "v79", data)
    every = [o for o in turns.orders(g.steps, g.nodes)]
    r, out = np.random.default_rng(seed), []
    for k in r.permutation(len(every)):
        if turns.check(g.steps, g.bufs, every[k], plan["depth"], plan["lead"], dict(submit=0, wait=0, job=0)):
            out.append([[g.nodes[q][0], a] for q, a in every[k]])
        if len(out) == count:
            break
    return out


def main():
    bad = []

    def report(name, ok, note=""):
        print(f"{name:62s} {'ok' if ok else 'BAD'} {note}", flush=True)
        if not ok:
            bad.append(name)
    spread, plain, fa = ROOT / "tests/queue_programs/spread.py", ROOT / "tests/queue_programs/plain.py", example("fa_decode")
    spread_, plain_ = dict(SPREAD), dict(PLAIN)
    jobs = [("fa_decode", fa, "BC", None, [dict(KV=a, H=b, KVH=c) for a, b, c in ((64, 8, 2), (200, 12, 4), (448, 6, 1), (330, 99, 3))]),
            ("spread", spread, "B", spread_, [dict(N=a, M=b, rows=c) for a, b, c in ((64, 5, 5), (300, 2, 14), (200, 1, 20))]),
            ("plain", plain, "B", plain_, [dict(N=a) for a in (64, 200, 390)])]
    for name, path, par, data, shapes in jobs if "--quick" not in sys.argv else ():
        n, worst, first, seen = 0, 0.0, None, set()
        for q, sh in enumerate(shapes):
            for D, lead in ((1, 1), (2, 1), (2, 2), (3, 2), (3, 3), (1, 0)):
                for B in (64, 128):
                    plan = dict(depth=D, lead=lead, store="sync", **{par: B})
                    try:
                        some = orders_of(path, plan, sh, data, 3, n)
                    except G.GenError as x:
                        if "no order" in str(x):
                            continue
                        raise
                    for k, o in enumerate([None] + some):
                        p = dict(plan, order=o) if o else plan
                        seen.add(str(o))
                        try:
                            w = max(same(path, p, sh, data, late=late, reverse=late, workers=1 + (n + k) % 6, seed=n)[0] for late in (True, False))
                        except AssertionError as x:
                            w = float("inf")
                            first = first or f"{sh} {p}: {x}"
                        n, worst = n + 1, max(worst, w)
        report(f"meaning {name}", n > 20 and worst < 1e-9, f"{n} plan x shape, {len(seen)} orders, largest relative error {worst:.1e} {first or ''}")
    sh, pl = dict(KV=300, H=12, KVH=3), dict(depth=2, lead=2, store="sync", BC=64)
    K = "            k_raw, v_raw, m = fetch_kv(K, V, mask)\n"
    edits = [("loop: a length that is not the one of K", [('steps(KV, "BC")', 'steps(KVH, "BC")')], "refused"),
             ("loop: every K/V head twice", [("each(KVH)", "each(KV)")], "refused"),
             ("order: V in front of K", [("            v_tiles = layout_v(v_raw)\n            k_t = tr_kn(k_raw)\n", "            k_t = tr_kn(k_raw)\n            v_tiles = layout_v(v_raw)\n")], "changes"),
             ("order: exp in front of the merged maximum", [("            mrow, maxima, fac, sums = csm_max(pm, maxima, sums)\n            p, ps = fad_exp(cs, mrow)\n", "            p, ps = fad_exp(cs, mrow)\n            mrow, maxima, fac, sums = csm_max(pm, maxima, sums)\n")], "refused"),
             ("order: the product in front of its factor", [("            rescale = fac_diag(fac)\n            acc = multiply_pv(p, v_tiles, rescale, acc)\n", "            acc = multiply_pv(p, v_tiles, rescale, acc)\n            rescale = fac_diag(fac)\n")], "refused"),
             ("order: sums added in front of their scaling", [("            mrow, maxima, fac, sums = csm_max(pm, maxima, sums)\n            p, ps = fad_exp(cs, mrow)\n            sums = csm_sum(ps, sums)\n",
                                                              "            mrow, maxima, fac, sums = csm_max(pm, maxima, sums)\n            p, ps = fad_exp(cs, mrow)\n            sums = csm_sum(ps, sums)\n            total = 0\n")], "refused"),
             ("slice: V of another head", [("V[kh, blk]", "V[0, blk]")], "refused"),
             ("slice: K and V change places", [("K[kh, blk], V[kh, blk]", "V[kh, blk], K[kh, blk]")], "changes"),
             ("slice: another group of Q", [("Q[kh * G:(kh + 1) * G]", "Q[kh * G:(kh + 2) * G]")], "refused"),
             ("slice: blocks outside the mask", [("mask[blk]", "mask[kh]")], "refused"),
             ("product: another scale", [("(log2e / sqrt(128))", "(log2e / sqrt(64))")], "changes"),
             ("product: the old sum without its factors", [("acc = rescale @ acc + p @ v_tiles", "acc = p @ v_tiles")], "changes"),
             ("product: the factors change places", [("+ p @ v_tiles", "+ v_tiles @ p")], "refused"),
             ("start value of the maximum", [("-10000, 0, 0", "-3, 0, 0")], "changes"),
             ("start value of the sum of products", [("-10000, 0, 0", "-10000, 0, 1")], "refused"),
             ("merge: the maximum of the parts taken as their sum", [("rm   = max_i(pm)", "rm   = sum_i(pm)")], "refused"),
             ("in place result under another name", [("            sums = csm_sum(ps, sums)", "            sums2 = csm_sum(ps, sums)")], "refused"),
             ("formula: another equation", [("where(s > 0, a / s, 0)", "where(s > 0, a / s, 1)")], "changes")]
    before = G.build(fa, pl, sh, "v79")[1]
    with tempfile.TemporaryDirectory() as tmp:
        for what, change, want in edits:
            t = fa.read_text()
            for a, b in change:
                assert t.count(a) == 1, (what, a)
                t = t.replace(a, b)
            q = example("fa_decode", t, tmp)
            try:
                w, after = same(q, pl, sh)
                got, note = "changes" if after != before and w < 1e-9 else f"same code {after == before}, error {w:.1e}", ""
            except (G.F.SerialError, TR.problems.lang.BlockError, SystemExit) as x:
                got, note = "refused", str(x).split(".py:", 1)[-1][:120]
            except AssertionError as x:
                got, note = "wrong", str(x)[:110]
            report(f"edit fa_decode: {what}", got == want, f"{got} {note}")
        base = spread.read_text()
        P = dict(depth=2, lead=2, store="sync", B=64)
        for what, a, b in [("a value with a start value that is a tile sum of another name", "acc = keep @ acc + sq @ up", "acc = keep @ sq + sq @ up"), ("a factor without zeros behind its length", ">> Tile[f16].pad(rows=\"kept\", cols=0)", ">> Tile[f16].pad(rows=\"kept\")"),
                           ("rows of any value under a diagonal", ">> Tile[f16].pad(rows=\"kept\", cols=0)", ">> Tile[f16].pad(cols=0)"), ("two products in one block", "+ sq @ up", "+ sq @ up + sq @ up"),
                           ("rows behind an inner length that are only finite", "Tile[f16].pad(rows=0)", "Tile[f16].pad(rows=\"kept\")"),
                           ("a scale that is a value", "turned / 4", "turned / N"), ("a composition", "@matrix\ndef against", "@vector\ndef against"), ("a sum of the columns that is not only a sum", "tot = sum_j(pos) ", "tot = sum_j(pos) + 1 ")]:
            assert base.count(a) == 1, a
            q = Path(tmp) / "spread.py"
            q.write_text(base.replace(a, b).replace("import Diag,", "import vector, Diag,"))
            try:
                G.build(q, P, dict(N=100, M=2, rows=6), "v79", dict(SPREAD))
                report(f"refused: {what}", False, "accepted")
            except (G.F.SerialError, TR.problems.lang.BlockError, SystemExit) as x:
                report(f"refused: {what}", True, str(x).split(".py:", 1)[-1][:120])
        for what, more in (("a lead beyond the depth", dict(lead=3)), ("an order that reads a value before it is made", dict(order=[[8, 0], [3, 0], [0, 0], [1, 0], [2, 0], [9, 0]])), ("pieces that are no whole registers", dict(BC=96))):
            try:
                G.build(fa, dict(pl, **more), sh, "v79")
                report(f"refused: {what}", False, "accepted")
            except G.GenError as x:
                report(f"refused: {what}", True, str(x)[-110:])
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    with TR.choice.any_variant():                    # the outer code does not depend on them
        sys.exit(main())
