"""Which variant a block uses is looked up, never assumed (tw_kernel/choice.py, tw_pick/pick.py).
  records   every block of every example that has a kernel generator has a valid record for v81, and for v79 when picks/v79.json is there; without that file every
            example is refused for v79 with the command to run
  misses    a changed equation, another architecture, other options, another serial program, changed rules, a shape outside the range: refused, with the command to run
  choose    the fastest over all shapes; among those within the noise the one with the least memory, then the first derived; the same input gives the same answer
  inputs    a block is tried on calls without, with some and with only masked values, and the same for zero rows
  whole     of the whole kernels tried at the end a wrong one is never taken
  package   a command line of hexagon-clang without the options of the record, or with others, is refused
usage: python -B tests/test_choice.py [--no-records]          exit 0 when everything passes"""
import ast
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("tw_pick", "tw_kernel")]
import choice  # noqa: E402
import cases  # noqa: E402
import final  # noqa: E402
import pick  # noqa: E402
import whole  # noqa: E402


def main():
    bad = []

    def report(name, ok, note=""):
        print(f"{name:70s} {'ok' if ok else 'BAD'} {note}", flush=True)
        if not ok:
            bad.append(name)

    def refused(why, f, *a):
        try:
            f(*a)
        except choice.ChoiceError as e:
            return why in str(e) and "tw_pick/pick.py" in str(e), str(e)[:150]
        return False, "accepted"
    if "--no-records" not in sys.argv:
        for e in sorted((ROOT / "examples").glob("*.py")):
            f = whole.F.schedule_of(e)
            if not f.exists() or {ast.unparse(n.targets[0]) for n in ast.parse(f.read_text()).body if isinstance(n, ast.Assign)} <= {"BLOCK_ABI"}:      # input only: no kernel is generated
                continue
            for arch in ("v79", "v81"):
                if arch != "v81" and not (choice.PICKS / f"{arch}.json").exists():                      # nothing delivered for it: refused, never a default
                    report(f"no records for {arch}: {e.stem}", *refused("never been measured", choice.names, e, arch))
                    continue
                try:
                    n = choice.names(e, arch)
                    for s in whole.shapes_of(e):
                        choice.check_shape(e, arch, s)
                    report(f"records {e.stem} {arch}", True, f"{len(n)} blocks")
                except SystemExit as x:
                    report(f"records {e.stem} {arch}", False, str(x)[:200])
    old, e = choice.PICKS, ROOT / "examples/gemm_decode.py"
    P = choice.problems_of(e)
    q, p = next(iter(P.items()))
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        choice.PICKS = t / "picks"
        fs = choice.forms(p)
        v = fs[1][0]
        try:
            report("miss: nothing measured", *refused("never been measured", choice.names, e, "v81"))
            pick.record(e, "v81", [dict(N=64, K=64), dict(N=512, K=256)], dict(formula=choice.formula(p), print=choice.forms_print(p)), v, {v: 2.0, fs[0][0]: 1.99}, dict(example=e.stem, block=q, date="-"))
            report("found", choice.names(e, "v81") == {q: v})
            choice.check_shape(e, "v81", dict(N=100, K=256))
            report("miss: a longer shape", *refused("outside", choice.check_shape, e, "v81", dict(N=513, K=64)))
            report("miss: another architecture", *refused("never been measured", choice.names, e, "v79"))
            report("miss: other options", *refused("not compiled as here", choice.record, e, q, "v81", p, dict(build=dict(v81=("-x",)))))
            text = e.read_text()
            (t / "examples").mkdir()
            for what, a, b, why in (("another equation", "sum_j(w * x)", "sum_j(w * x * x)", "never been measured"), ("another serial program", 'steps(N, "rows")', "steps(N, 8)", "another serial program")):
                assert text.count(a) == 1, a
                f = t / "examples/gemm_decode.py"
                f.write_text(text.replace(a, b))
                report(f"miss: {what}", *refused(why, choice.names, f, "v81"))
            f = choice.PICKS / "v81.json"
            d = json.loads(f.read_text())
            d["rules"] = "0"                                                  # the rule files differ, what they derive does not
            f.write_text(json.dumps(d))
            report("rules changed, the same variants", choice.names(e, "v81") == {q: v})
            next(iter(next(iter(next(iter(d["blocks"].values())).values())).values()))["forms"] = "0"
            f.write_text(json.dumps(d) + " ")
            choice._load.cache_clear()
            report("miss: rules changed, other variants", *refused("the record is old", choice.names, e, "v81"))
        finally:
            choice.PICKS = old
    x = dict(forms=dict(a=dict(memory=512), b=dict(memory=0), c=dict(memory=0), d=dict(memory=0)), weights=dict(s=[1, 2], l=[10, 0]))
    us = dict(a=[1.0, 1.0], b=[1.01, 1.0], c=[1.005, 1.0], d=[1.2, 1.0])
    report("choose: least memory, then the first, inside the noise", pick.choose(x, "q", us, .02)[0] == "b")
    report("choose: the order of the measurements does not matter", pick.choose(x, "q", dict(reversed(us.items())), .02)[0] == "b")
    report("choose: faster beyond the noise", pick.choose(x, "q", dict(us, d=[.5, .5]), .02)[0] == "d")
    call = lambda *m: ("inf", dict(mask=np.array(m, float)))
    xs = [call(-np.inf, -np.inf)] * 40 + [call(0, -np.inf)] + [call(0, 0)] * 2
    report("inputs: every case of masked values is among the inputs", all({cases.special(x) for x in cases.chosen(xs, n)} == {((k, 0),) for k in (0, 1, 2)} for n in (1, 2, 6)))
    row = lambda *r: ("zero", dict(q=np.array(r, float)))
    xs = [row([1, 2], [3, 4])] * 40 + [row([1, 2], [0, 0])] + [row([0, 0], [0, 0])] * 2
    report("inputs: calls without, with some and with only zero rows", all({cases.special(x) for x in cases.chosen(xs, n)} == {((0, k),) for k in (0, 1, 2)} for n in (1, 2, 6)))
    # the last step: the whole kernel with the choice on the phone
    us, size = dict(q=dict(a=1.0, b=1.05, c=1.2), r=dict(d=2.0, e=2.1)), dict(a=8, b=4, c=0, d=8, e=8)
    cs = final.candidates(dict(q="a", r="d"), us, lambda q, v: size[v], ("-x",))
    report("whole kernel: candidates", cs == [(dict(q="a", r="d"), ("-x",)), (dict(q="b", r="d"), ("-x",)), (dict(q="a", r="d"), ("-x", final.QFP)), (dict(q="b", r="d"), ("-x", final.QFP))])
    report("whole kernel: an option of the package is not tried twice", len(final.candidates(dict(q="a", r="d"), us, lambda q, v: 0, (final.QFP,))) == 1)
    report("whole kernel: a wrong one is never taken, the first within the noise is", [final.best(cs, g, .02) for g in ([None, 9., 5., 4.99], [5.05, 9., 5., 7.], [None] * 4)] == [2, 0, None])
    # the package: a command line that does not have the options of the record is refused
    for e in (ROOT / "examples" / f"{n}.py" for n in ("gdn_prefill", "kda_prefill")):
        o = choice.options(e, "v81")
        line = " ".join(["clang -mllvm -enable-xqf-gen=true", *(f"-mllvm {x}" for x in o), "-c k.c"])
        report(f"package: {Path(e).stem} compiled as recorded", choice.compiled_wrong(e, "v81", line) == "")
        report(f"miss: package: {Path(e).stem} compiled otherwise", choice.compiled_wrong(e, "v81", line + " -mllvm -other") != "" and (not o or choice.compiled_wrong(e, "v81", "clang -c k.c") != ""))
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
