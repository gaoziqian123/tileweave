"""Whole kernels of the prefill generator (tw_kernel/records.py -> to_solver.py -> outer/generate.py) for a program that is no operator
(tests/outer_programs/quadratic.py), checked as in test_ring_kernel.py: the generated outer code runs on numpy arrays with the equations in place of the code of the
blocks and is compared with NumPy.  Every buffer starts as NaN.  The DMA and the matrix queue run their jobs in order, all as early (at the submission) or all as
late (at the wait) as they can: a missing wait, a slot that is filled again too early, a wrong slice, stride or padding gives another result.
  plans     the best plans of the solver for block sizes with and without a short last block
  edits     a changed formula or slice of the program changes the result of the kernel the same way
  refused   forms without a rule, and a plan that is not legal
  compile   the kernel text of one plan goes through HexTile
usage: python -B tests/test_outer_kernel.py          exit 0 when everything passes.  Needs TILELANG_ROOT"""
import ast
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("tests", "tw_kernel/outer", "tw_kernel", "tw_kernel/steps", "tw_gen", "tw_derive", "tw_front")]
import common as C  # noqa: E402
import derived  # noqa: E402
import generate as G  # noqa: E402
import records  # noqa: E402
import formulas as TF  # noqa: E402
import to_solver as S  # noqa: E402

PROGRAMS, SIZE = ROOT / "tests/outer_programs", dict(float16=2, float32=4)


class Queue:
    """jobs run in the order of submission; late: when somebody waits for this one or a later one"""
    def __init__(s, late): s.late, s.jobs, s.done = late, [], 0

    def submit(s, job):
        s.jobs.append(job)
        if not s.late:
            s.upto(len(s.jobs))
        return len(s.jobs)

    def upto(s, n):
        while s.done < n:
            s.done += 1
            s.jobs[s.done - 1]()


class Fake:
    """the primitives of the outer code on numpy arrays"""
    def __init__(s, tensors, late):
        s.size, s.dma, s.hmx = {}, Queue(late), Queue(late)
        s.known = [(x, SIZE[t]) for x, t in tensors]
    Tensor = None
    prim_func = inline = staticmethod(lambda f: f)
    serial, min, max = staticmethod(lambda *a: range(*a)), staticmethod(min), staticmethod(max)
    ceildiv, align_up = staticmethod(lambda a, b: -(-a // b)), staticmethod(lambda a, b: -(-a // b) * b)
    fill = staticmethod(lambda b, v: b.__setitem__(..., v))
    alloc_ticket_array = staticmethod(lambda n, engine: [None] * n)

    def alloc_vtcm(s, shape, dtype):
        s.known.append((np.full(shape, np.nan), SIZE[dtype]))
        return s.known[-1][0]

    def place(s, x, offset, stride, rows, row_elements):
        """the numbers of the transfer say the same as the slice"""
        own, size = next((m, z) for m, z in s.known if np.shares_memory(m, x))
        assert x.size == rows * row_elements, f"{x.shape}: {rows} rows of {row_elements}"
        assert (x.__array_interface__["data"][0] - own.__array_interface__["data"][0]) // 8 * size == offset, "offset of a transfer"
        assert rows == 1 or x.strides[0] // 8 * size == stride, "stride of a transfer"

    def dma_submit(s, dst, src, rows, row_elements, src_offset, src_stride, dst_offset, dst_stride):
        assert dst.shape == src.shape, (dst.shape, src.shape)
        s.place(src, src_offset, src_stride, rows, row_elements)
        s.place(dst, dst_offset, dst_stride, rows, row_elements)
        if s.dma.late:
            keep = src.copy() if any(np.shares_memory(src, t) for t, _ in s.known[:4]) else None
            if keep is not None:
                dst[...] = np.nan
        return s.dma.submit(lambda: dst.__setitem__(..., src))

    def hmx_submit(s, dst, valid_m, valid_n, lhs=None, rhs=None, valid_k=None, transpose_rhs=False, scale=1.0, prefix=None):
        def job():
            y = np.zeros((valid_m, valid_n))
            if lhs is not None:
                y = y + scale * lhs[:valid_m, :valid_k] @ (rhs[:valid_n, :valid_k].T if transpose_rhs else rhs[:valid_k, :valid_n])
            if prefix is not None:
                y = y + diagonal(prefix[0], valid_m)[:, None] * prefix[1][:valid_m, :valid_n]
            dst[:valid_m, :valid_n] = y
        return s.hmx.submit(job)

    def wait_dma(s, t): s.dma.upto(t)
    def wait_hmx(s, t): s.hmx.upto(t)

    def work_run(s, f, n, *a):
        for tid in range(n):
            f(tid, n, *a)

    def drain(s):
        s.dma.upto(len(s.dma.jobs))
        s.hmx.upto(len(s.hmx.jobs))


def diagonal(d, m):
    """the tiles [m / 32, 32, 32] of a diagonal matrix -> its values"""
    return d[np.arange(m) // 32, np.arange(m) % 32, np.arange(m) % 32]


def stand_in(p, fn):
    """the function of a block with its equations in place of its code; thread 0 does all of it"""
    order = re.search(r"def \w+\((.*)\):", p["signature"])[1].split(", ")
    results = [n for n in derived.outputs(p) if n not in p["state"].values()] + list(p["state"].values())

    def run(tid, nworkers, *a):
        if tid:
            return
        v = dict(zip(order, (tid, nworkers, *a)))
        (rows, _, _), (cols, room, _) = p["axes"]["i"], p["axes"]["j"]
        n = lambda x: None if x is None else int(x) if x.isdigit() else v[x]
        rows, cols, room = n(rows), n(cols), n(room)
        env = dict(TF.MATH, i=np.arange(rows)[:, None], j=np.arange(cols)[None])
        for q in [x.arg for x in fn.args.args]:
            t, x = p["tensors"][q], v[p["tensors"][q].param]
            x = x.T if t.view else x
            env[q] = x[:rows].reshape(-1, 1).copy() if t.fmt == "vec" else x[:rows, :cols].copy()
        for st in fn.body:
            e = st.value.left if isinstance(st.value, ast.BinOp) and isinstance(st.value.op, ast.RShift) else st.value
            env[st.targets[0].id] = TF.value(e, env)
        for r in results:
            t = p["tensors"][r]
            y = v[t.param]
            if t.fmt == "vec":
                y[:rows] = np.broadcast_to(env[r], (rows, 1))[:, 0]
            elif t.fmt == "diag":
                y[np.arange(rows) // 32, np.arange(rows) % 32, np.arange(rows) % 32] = np.broadcast_to(env[r], (rows, 1))[:, 0]
            else:
                full = -(-rows // 32) * 32 if t.fmt == "tile" else rows
                if t.pad_i == 0:
                    y[rows:full] = 0
                if t.pad_j == 0:
                    y[:rows, cols:room or None] = 0
                y[:rows, :cols] = np.broadcast_to(env[r], (rows, cols))
    return run


def execute(example, text, tensors, late, shape):
    sk, P = C.parse(example), derived.problems_of(example)
    defs = {n.name: n for n in ast.parse(Path(example).read_text()).body if isinstance(n, ast.FunctionDef)}
    env = {}
    for n, p in P.items():
        f = re.search(r"def (\w+)", p["signature"])[1]
        env[f] = env[f + "_w1"] = stand_in(p, defs[n])
    kernel, = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == sk.kernel]
    for a in kernel.args.args:
        a.annotation = None
    kernel.body = [x for x in kernel.body if "annotate_layout" not in ast.unparse(x)]
    kernel.decorator_list = []
    env.update(H=Fake([(tensors[n], sk.types[n][0]) for n in sk.tensors], late), range=range, min=min, **dict.fromkeys(("ROWS", "TILE_ROWS", "TILE_COLS", "TILE_ROWS_T")))
    exec(compile(ast.fix_missing_locations(ast.Module([kernel], [])), "generated", "exec"), env)
    with np.errstate(all="ignore"):
        env[sk.kernel](*(tensors[n] for n in sk.tensors))


def plans(example, data, shape, tiles, count, folder):
    sk = C.parse(example)
    f = folder / "blocks.json"
    f.write_text(json.dumps(data))
    m = S.Model(sk, C.load(f), None)
    c, _ = S.calibration(None, sk)
    (_, _, q), (_, _, k) = sk.tiles
    return [{**m.show(x), "shape": shape} for t in tiles for x in m.top(c, shape, [{q: t[0], k: t[1]}])[:count]], f


def quadratic(x, w, v, square=True):
    s = x @ w.T
    q = s * s if square else np.abs(s)
    return (q / np.maximum(1, q.max(1, keepdims=True))) @ v


def main():
    bad = []

    def report(name, ok, note=""):
        print(f"{name:60s} {'ok ' if ok else 'BAD'} {note}", flush=True)
        bad.extend([] if ok else [name])

    def kernels(example, shape, tiles, count, folder, arch="v79"):
        shutil.rmtree(folder / "code", ignore_errors=True)
        (folder / "code").mkdir()
        for b, x in derived.code(example, arch).items():
            (folder / f"code/{b}.py").write_text(x["source"])
        ps, f = plans(example, records.records(example, arch), shape, tiles, count, folder)
        for n, p in enumerate(ps):
            G.generate(example, f, p, folder / "code", folder / f"kernel{n}.py")
            yield p, (folder / f"kernel{n}.py")

    def tensors(M, N):
        g = np.random.default_rng(M + N)
        return dict(X=g.standard_normal((M, 64)) * 0.2, W=g.standard_normal((N, 64)), V=g.standard_normal((N, 64)), out=np.full((M, 64), np.nan))

    base = PROGRAMS / "quadratic.py"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for M, N, tiles in ((128, 256, [(64, 64), (128, 128), (128, 256)]), (77, 200, [(64, 64), (96, 128)])):
            for p, f in kernels(base, dict(M=M, N=N), tiles, 6, tmp):
                worst = 0
                for late in (False, True):
                    t = tensors(M, N)
                    execute(base, f.read_text(), t, late, p["shape"])
                    worst = max(worst, TF.nmse(t["out"], quadratic(t["X"], t["W"], t["V"])))
                report(f"M {M} N {N} {p['tiles']} slots {list(p['ring_slots'].values())} delays {[s['delay'] for s in p['steps']]}", worst < 1e-24, f"NMSE {worst:.1e}")
        # -- edits
        (tmp / "schedules").mkdir()
        shutil.copy(PROGRAMS / "schedules/quadratic.py", tmp / "schedules")
        text, edited = base.read_text(), tmp / "quadratic.py"
        edits = [("another weight", "q  = s * s", "q  = max(s, -s)", lambda x, w, v: quadratic(x, w, v, False)),
                 ("a scaled product", "s = x_tiles @ w_tiles", "s = x_tiles @ w_tiles * (1 / sqrt(D))", lambda x, w, v: quadratic(x / 8, w, v)),
                 ("the keys take the place of the values", "(V, on):\n    v_raw = V[on]", "(W, on):\n    v_raw = W[on]", lambda x, w, v: quadratic(x, w, w))]
        for what, a, b, want in edits:
            assert text.count(a) == 1, a
            edited.write_text(text.replace(a, b).replace("v_raw = fetch_v(V, on)", "v_raw = fetch_v(W, on)" if "W[on]" in b else "v_raw = fetch_v(V, on)"))
            try:
                p, f = next(iter(kernels(edited, dict(M=77, N=200), [(64, 128)], 1, tmp)))
                t = tensors(77, 200)
                execute(edited, f.read_text(), t, True, p["shape"])
                e = TF.nmse(t["out"], want(t["X"], t["W"], t["V"]))
                report(f"edit: {what}", e < 1e-24, f"NMSE {e:.1e}")
            except (SystemExit, Exception) as x:
                report(f"edit: {what}", False, f"{type(x).__name__} {str(x)[:200]}")
        # -- refused
        refuse = [("a tensor that the call does not name", "v_raw = V[on]", "v_raw = W[on]"),
                  ("a row maximum of a float32 value", "max_j(f16(q))", "max_j(q)"),
                  ("a product of three", "s = x_tiles @ w_tiles", "s = x_tiles @ w_tiles @ x_tiles"), ("a sum in a transfer", "v_raw = V[on]", "v_raw = V[on] + V[on]"),
                  ("a formula outside a @block", "@transfer\ndef fetch_v(V, on):\n    v_raw = V[on]", "@vector\ndef fetch_v(V, on):\n    v_raw = V + V"),
                  ("a value nobody makes", "w_tiles = layout_w(w_raw, on)", "w_tiles = layout_w(w_new, on)"), ("a scale that is no constant", "s = x_tiles @ w_tiles", "s = x_tiles @ w_tiles * at")]
        for what, a, b in refuse:
            assert text.count(a) == 1, a
            edited.write_text(text.replace(a, b))
            try:
                next(iter(kernels(edited, dict(M=77, N=200), [(64, 128)], 1, tmp)))
                report(f"refused: {what}", False, "accepted")
            except (SystemExit, AssertionError, C._serial_front().SerialError) as x:
                report(f"refused: {what}", True, str(x).split(".py:", 1)[-1][:110])
        ps, f = plans(base, records.records(base, "v79"), dict(M=77, N=200), [(64, 64)], 1, tmp)
        for b, x in derived.code(base, "v79").items():
            (tmp / f"code/{b}.py").write_text(x["source"])
        wrong = dict(ps[0], steps=[dict(s, delay=0 if "gather" in s["blocks"] else s["delay"] + 1) for s in ps[0]["steps"]])
        try:
            G.generate(base, f, wrong, tmp / "code", tmp / "wrong.py")
            report("refused: a product before its operands", False, "accepted")
        except SystemExit as x:
            report("refused: a product before its operands", True, str(x)[:110])
        # -- HexTile
        q, f = next(iter(kernels(base, dict(M=128, N=256), [(64, 64)], 1, tmp)))
        import os
        TL = os.environ["TILELANG_ROOT"]
        r = subprocess.run([sys.executable, "-B", str(ROOT / "tw_kernel/outer/build.py"), str(f), str(tmp / "gen")], capture_output=True, text=True, cwd=TL,
                           env={**os.environ, "PYTHONPATH": f"{TL}:{TL}/3rdparty/tvm/python", "TVM_LIBRARY_PATH": f"{TL}/build/lib"})
        report("HexTile compiles the kernel", r.returncode == 0 and (tmp / "gen/generated.c").exists(), r.stderr[-200:] if r.returncode else "")
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    with derived.choice.any_variant():                    # the outer code does not depend on them
        sys.exit(main())
