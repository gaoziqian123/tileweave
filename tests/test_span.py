"""The rule `span` of tw_kernel/derived.py (the range of the columns that a derived block marks, only the 64-column groups that are needed) on conditions that belong to no
operator (span_blocks.py): HexTile -> C -> gcc, every variant, against NumPy.  Widths that are no multiple of 64 with values behind the width that would be marked.
usage: python -B tests/test_span.py        exit 0 when everything holds.  Needs TILELANG_ROOT and gcc."""
import importlib.util
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("tw_front", "tw_gen", "tw_derive", "tw_kernel", "tests")]
import check_high as K  # noqa: E402
import derived  # noqa: E402
import lang  # noqa: E402
from test_high import sources  # noqa: E402

CH, d, f16, f32, TOP, FULL = K.CH, np.float64, np.float16, np.float32, 40, 384
# inputs for the wanted columns `on` (rows, FULL): the condition holds there and nowhere else
DATA = {"c_energy": lambda g, on, n: dict(x=np.where(on, 5, 0.1)), "c_weighted": lambda g, on, n: dict(x=np.where(on, 3, 0) * np.ones((TOP, 1)), w=np.full(TOP, 1.0)),
        "c_ahead": lambda g, on, n: (lambda y: dict(x=y + np.where(on & (np.arange(TOP)[:, None] == n - 1), 1, -1), y=y))(g.integers(-8, 8, (TOP, FULL)).astype(d)),
        "c_limit": lambda g, on, n: dict(x=g.integers(-8, 8, (TOP, FULL)).astype(d), t=np.where(on, 9, -9))}
CONDITION = {"c_energy": lambda x: (x ** 2).sum(0) > 10, "c_weighted": lambda x, w: (w[:, None] * x).sum(0) > 2, "c_ahead": lambda x, y: (x - y).max(0) > 0,
             "c_limit": lambda x, t: t > x.max(0)}


def blocks():
    s = importlib.util.spec_from_file_location("span_blocks", ROOT / "tests/span_blocks.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return {k: lang.translate(b) for k, b in vars(m).items() if isinstance(b, lang.Block)}


def check(job):
    name, variant = job
    p = blocks()[name]
    ins = [(k, t) for k, t in p["tensors"].items() if k != "mark"]
    shape = {k: (TOP,) if t.fmt == "vec" else (FULL,) if t.index == () else (TOP, FULL) for k, t in ins}
    shape = {k: (64,) if s == (TOP,) else s for k, s in shape.items()}
    text = derived.span(p, variant, "width")
    names = ", ".join(k for k, _ in ins)
    text += f"\n\n@H.worker\ndef ask(tid, nworkers, {names}, flags, found, back, rows, width):\n    H.stack_budget(65536)\n    rows = H.scalar_cast(rows, \"int32\")\n    width = H.scalar_cast(width, \"int32\")\n"
    text += f"    if tid == 0:\n        {name}_span({names}, rows, flags, found, width)\n        for n in H.serial(2):\n            back[n] = H.scalar_cast(found[n], \"float32\")\n"
    alloc = [(k, shape[k], t.dtype, "ROW") for k, t in ins] + [("flags", (64,), "float16", "ROW"), ("found", (32,), "int32", "ROW"), ("back", (64,), "float32", "ROW")]
    prog = K.program(name, dict(alloc=alloc, args=[x[0] for x in alloc] + ["rows", "width"])).replace("@FN@", "ask")
    bad, runs = [], 0
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        try:
            f = CH.compile_source(CH.HEAD + text + prog, {}, t, (64,))
        except Exception as e:
            return job, [f"HexTile: {str(e)[-300:]}"], 0
        q = subprocess.run(["gcc", "-O2", "-march=native", "-ffp-contract=off", "-w", "-shared", "-fPIC", f"-I{ROOT}/tw_gen/host", f'-DGENERATED="{f}"', "-o", t / "k.so",
                            ROOT / "tw_gen/host/run.c", "-lm"], capture_output=True, text=True)
        if q.returncode:
            return job, ["gcc: " + q.stderr[:300]], 0
        r = CH.Run(t / "k.so", CH.al(64, f32), [np.dtype(a[2]) for a in alloc])
        g = np.random.default_rng(5)
        for n in (1, 5, 33):
            for width in (1, 64, 70, 200, 384):
                for kind, cols in dict(none=[], all=range(width), first=[0], last=[width - 1], middle=[width // 2], ends=[0, width - 1], some=g.integers(0, width, 3)).items():
                    on = np.zeros(FULL, bool)
                    on[list(cols)] = True
                    on[width:] = True                              # must not count
                    data = DATA[name](g, on, n)
                    for b, (k, x) in zip(r.b[1:], ins):
                        v = np.full(shape[k], np.nan)
                        y = np.broadcast_to(data[k], (TOP, FULL) if len(shape[k]) == 2 else data[k].shape)
                        v[tuple(slice(0, z) for z in y.shape)] = y
                        if len(shape[k]) == 2 or x.fmt == "vec":
                            v[n:] = np.nan                         # rows that are not there
                        b[:] = v.astype(x.dtype).reshape(-1)
                    have = np.where(CONDITION[name](*[(np.broadcast_to(data[k], (TOP, FULL))[:n] if len(shape[k]) == 2 else data[k][:n] if x.fmt == "vec" else data[k]) for k, x in ins])[:width])[0]
                    want = (have[0] // 64 * 64, min(have[-1] // 64 * 64 + 64, width)) if len(have) else (0, 0)
                    assert set(have) == set(cols) or name in ("c_energy", "c_weighted"), (name, kind, n, width)
                    runs, tag = runs + 1, f"{kind}, rows {n}, width {width}"
                    r.call(n, width, bad, tag, list(range(1, len(ins) + 1)))
                    got = tuple(int(z) for z in r.b[-1][:2])
                    bad += [f"{tag}: {got}, not {want}"] if got != want else []
    return job, bad, runs


def main():
    bad, P = [], blocks()
    jobs = [(k, v) for k in DATA for v in sources(P[k])]
    with ProcessPoolExecutor(int(os.environ.get("TW_JOBS", 8))) as ex:
        for (k, v), b, n in ex.map(check, jobs):
            print(f"{k:12s} {v:10s} {'ok ' if not b else 'BAD'} {n} runs  {b[:2] if b else ''}")
            bad += [f"{k}.{v}"] if b else []
    for k in P:
        if k.startswith("r_"):
            try:
                derived.span(P[k], None, "width")          # refused before the variant is looked at
                print(f"{k}: NOT REFUSED")
                bad.append(k)
            except SystemExit as e:
                print(f"{k:16s} refused: {str(e).split('needs: ')[-1]}")
    print(f"{len(jobs)} jobs: {'PASS' if not bad and jobs else 'FAIL ' + str(bad)}")
    sys.exit(bool(bad) or not jobs)


if __name__ == "__main__":
    main()
