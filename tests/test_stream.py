"""The rules `stream` (tw_kernel/derived.py) and `fuse` (tw_kernel/common.py) on formulas that belong to no operator (stream_blocks.py): HexTile -> C -> gcc, compared with
float64 NumPy.  Every variant, several lengths (also ones that no group size divides), the two extreme timings of the DMA (host/run.c dma_late), places behind the last row of a row
output untouched.  Two broken loops (no wait; the next transfer started before the block has run) must be found.  Then what has to be refused.
usage: python -B tests/test_stream.py        exit 0 when everything holds.  Needs TILELANG_ROOT and gcc."""
import ctypes
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("tw_front", "tw_gen", "tw_derive", "tw_kernel", "tests")]
import check_high as K  # noqa: E402
import common  # noqa: E402
import derived  # noqa: E402
import lang  # noqa: E402
from test_high import sources  # noqa: E402

CH, d, f16, f32 = K.CH, np.float64, np.float16, np.float32
TOP, FIRST, LENGTHS = 96, 3, (1, 2, 7, 45, 61, 64, 93)
WANT = {"s_poly": lambda x: x * x + 0.5 * x - 1, "s_exp": lambda x: np.exp2(np.clip(x, -20, 0)), "s_affine": lambda x: 3 * x + 1,
        "s_center": lambda x: x - x.sum(1, keepdims=True), "s_square": lambda x: np.maximum(x, 0) * 0.25, "s_halfwide": lambda x: x}
LIMIT = {"s_poly": 1e-12, "s_affine": 1e-12, "s_center": 1e-9, "s_exp": 1e-5, "s_square": 1e-6, "s_halfwide": 0}


def blocks():
    s = importlib.util.spec_from_file_location("stream_blocks", ROOT / "tests/stream_blocks.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return {k: lang.translate(b) for k, b in vars(m).items() if isinstance(b, lang.Block)}


def check(job):
    name, variant, depth, broken = job
    p = blocks()[name]
    text, n = derived.stream(p, variant, depth), int(p["axes"]["j"][1])
    if broken == "no wait":
        text = text.replace("        H.wait_dma(tickets[b])\n", "")
    if broken == "early refill":                               # the call of the block after the next transfer into its place
        a = re.search(r"\n(        \w+_w1\(0, 1, ring.*)\n", text)
        text = text.replace(a[0], "\n") + a[1] + "\n"
    R = int(re.match(r"[a-z]*[A-Z]+b(\d+)", variant)[1])
    x, y = p["tensors"]["x"], p["tensors"]["y"]
    c = dict(alloc=[("x", (TOP + FIRST, n), x.dtype, "ROW"), ("ring", (6, depth, R, n), x.dtype, "ROW"), ("y", (TOP, n), y.dtype, K.RT if y.fmt == "tile" else "ROW")],
             args=["x", "ring", "y", str(FIRST), "rows"])
    prog = K.program(name, c).replace("@FN@", f"{name}_stream")
    bad = []
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        try:
            f = CH.compile_source(CH.HEAD + text + prog, {}, t, (64,))
        except Exception as e:
            return job, [f"HexTile: {str(e)[-200:]}"], 0
        q = subprocess.run(["gcc", "-O2", "-march=native", "-ffp-contract=off", "-w", "-shared", "-fPIC", f"-I{ROOT}/tw_gen/host", f'-DGENERATED="{f}"', "-o", t / "k.so",
                            ROOT / "tw_gen/host/run.c", "-lm"], capture_output=True, text=True)
        if q.returncode:
            return job, ["gcc: " + q.stderr[:300]], 0
        r = CH.Run(t / "k.so", CH.al(64, f32), [np.dtype(a[2]) for a in c["alloc"]])
        late, jobs = (ctypes.c_int.in_dll(r.l, v) for v in ("dma_late", "dma_jobs"))
        g, runs = np.random.default_rng(3), 0
        for rows in LENGTHS:
            for late.value in (0, 1):
                a = (g.standard_normal((TOP + FIRST, n)) * 2).astype(x.dtype)
                a[FIRST + rows:] = np.nan                          # nobody may fetch what is behind the last row
                a[:FIRST] = np.nan
                r.b[1][:], r.b[2][:], r.b[3][:] = a.reshape(-1), 0, np.nan
                jobs.value, runs, tag = 0, runs + 1, f"rows {rows} {'late' if late.value else 'early'}"
                r.call(rows, n, bad, tag, [1])
                if jobs.value != -(-rows // R):
                    bad.append(f"{tag}: {jobs.value} transfers")
                got, want = (CH.untile(r.b[3], TOP, n) if y.fmt == "tile" else r.b[3].reshape(TOP, n)).astype(d), WANT[name](a[FIRST:FIRST + rows].astype(d))
                e = got[:rows] - want
                if not np.isfinite(e).all() or (e ** 2).sum() > LIMIT[name] * (want ** 2).sum():
                    bad.append(f"{tag}: wrong values")
                if y.fmt == "row" and not np.isnan(got[rows:]).all():
                    bad.append(f"{tag}: written behind the last row")
    return job, bad, runs


def refused(p):
    try:
        derived.stream(p, None, 2)                 # refused before the variant is looked at
    except SystemExit as e:
        return str(e).split("needs: ")[-1]
    return None


def fuse_cases():
    """(what, expected to pass, blocks of a serial program in order: (name, reads, writes, place), engines, states)"""
    base = [("get", ["A"], ["r"], "pre"), ("work", ["r"], ["t"], "pre"), ("mul", ["t"], ["z"], "unit")]
    eng = dict(get="transfer", work="vector", mul="matrix")
    yield "transfer, vector", True, base, eng, ()
    yield "vector, transfer", True, [("work", ["z"], ["r"], "unit"), ("get", ["r"], ["B"], "unit")], dict(eng), ()
    yield "another reader of the buffer", False, base[:2] + [("mul", ["t", "r"], ["z"], "unit")], eng, ()
    yield "another writer of the buffer", False, base[:2] + [("mul", ["t"], ["r"], "unit")], eng, ()
    yield "a block between the two", False, [base[0], ("mul", ["q"], ["z"], "pre"), base[1]], eng, ()
    yield "two different loops", False, [base[0], ("work", ["r"], ["t"], "unit")], eng, ()
    yield "two vector blocks", False, base, dict(eng, get="vector"), ()
    yield "the buffer is a state", False, base, eng, ("r",)
    yield "the first block writes one more buffer", False, [("get", ["A"], ["r", "s"], "pre"), base[1]], eng, ()


def main():
    bad, P = [], blocks()
    jobs = [(k, v, dp, None) for k in WANT for v in sources(P[k]) for dp in (2, 3)]
    jobs += [(k, next(v for v in sources(P[k])), 2, b) for k in WANT for b in ("no wait", "early refill")]
    with ProcessPoolExecutor(int(os.environ.get("TW_JOBS", 8))) as ex:
        for (k, v, dp, broken), b, n in ex.map(check, jobs):
            ok = bool(b) and not b[0].startswith(("HexTile", "gcc")) if broken else not b
            print(f"{k:11s} {v:12s} depth {dp} {broken or '':13s} {'ok ' if ok else 'BAD'} {n} runs" + (f"  found: {b[0]}" if broken and b else f"  {b[:2]}" if b else ""))
            bad += [] if ok else [f"{k}.{v}.{dp}.{broken}"]
    for k in P:
        if k.startswith("r_"):
            w = refused(P[k])
            print(f"{k:13s} {'refused: ' + w if w else 'NOT REFUSED'}")
            bad += [] if w else [k]
    for what, good, bs, eng, states in fuse_cases():
        B = {}
        for n, r, w, place in bs:
            B[n] = common.Block(n, r, w)
            B[n].place = place
        first, second = [n for n, *_ in bs if n in ("get", "work")]
        try:
            sk = common.fuse(SimpleNamespace(blocks=B, states=set(states)), {"one": [first, second]}, eng)
            done = [n for n in sk.blocks if n in ("get", "work")] == [] and "one" in sk.blocks
        except AssertionError:
            done = False
        print(f"fuse, {what}: {'fused' if done else 'refused'}{'' if done == good else '   WRONG'}")
        bad += [] if done == good else [what]
    print(f"{len(jobs)} jobs: {'PASS' if not bad else 'FAIL ' + str(bad)}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
