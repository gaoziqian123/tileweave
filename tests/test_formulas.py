"""Every example, run as formulas (tw_gen/formulas.py), agrees with the independent float64 references of tw_gen/ref.  Every @block of an example must have been used.
usage: python -B tests/test_formulas.py [--ex=dir] [example ..]          exit 0 when every example agrees"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tw_gen"))
import formulas as TF  # noqa: E402

LIMIT = 1e-14


def broken_premises():
    """[message]: inputs that break falling= / le= are refused: by the check itself, and in the whole KDA program (a gate above 0 makes the running log decay rise)"""
    down, up = np.array([[3.0], [1.0], [1.0]]), np.array([[1.0], [2.0], [0.0]])
    cases = [("falling, falls", dict(falling=("a",)), down, None, False), ("falling, rises once", dict(falling=("a",)), up, None, True),
             ("falling, NaN", dict(falling=("a",)), down * np.nan, None, True), ("le, holds", dict(order=(("a", "b"),)), down, down, False),
             ("le, one place above", dict(order=(("a", "b"),)), down, up, True)]
    bad = []
    for what, p, a, b, want in cases:
        try:
            TF.lang.premises(p, dict(a=a, b=b).get)
            got = False
        except TF.lang.PremiseError:
            got = True
        bad += [] if got == want else [what]
    import kda_inputs as I
    keep = I.make_inputs
    I.make_inputs = lambda *x, **k: (lambda r: ({**r[0], "g": -r[0]["g"]}, *r[1:]))(keep(*x, **k))
    try:
        next(TF.kda_prefill())
        bad.append("KDA with a positive gate is not refused")
    except TF.lang.PremiseError as x:
        print(f"broken premises: refused, KDA: {x}")
    finally:
        I.make_inputs = keep
    return bad


def main():
    bad = []
    if len(sys.argv) > 1 and sys.argv[1].startswith("--ex="):          # --ex=<dir>: other example files
        TF.EX = Path(sys.argv.pop(1)[5:])
    for n, f in TF.CASES.items():
        if [a for a in sys.argv[1:] if a != "-v"] and n not in sys.argv[1:]:
            continue
        try:
            for kind, r in f():
                ok = all(v <= LIMIT for v in r.values())
                print(f"{n:20s} {kind:16s} {'ok ' if ok else 'BAD'} {({k: float('%.2g' % v) for k, v in r.items()})}", flush=True)
                bad += [] if ok else [f"{n} {kind}"]
        except Exception as x:
            if "-v" in sys.argv: raise
            print(f"{n:20s} ERROR {type(x).__name__}: {x}", flush=True)
            bad.append(n)
    bad += broken_premises()
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
