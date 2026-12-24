"""A variant that is only known to compile right with an option of hexagon-clang (tw_derive/device_hexagon.py NEEDS_OPTIONS) is refused by the generators when the schedule file
does not say that the package is compiled with it (KERNEL build / BUILD).  The rule looks at a field of the variant and at the architecture, so every example with a variant of
that form is tried, whatever it is called.
usage: python -B tests/test_build_options.py          exit 0 when everything passes"""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("tw_derive", "tw_gen", "tw_kernel", "tw_kernel/steps")]
import choice  # noqa: E402
import derive  # noqa: E402
import derived  # noqa: E402
import gen  # noqa: E402
import problems  # noqa: E402
import ring_generate as R  # noqa: E402
import serial_front as F  # noqa: E402
import step_blocks as SB  # noqa: E402
from device_hexagon import NEEDS_OPTIONS  # noqa: E402


def variants(p):
    """{name: descriptor} of a problem"""
    out = {}
    for d in derive.derive_variants(p)[0]:
        try:
            v = gen.from_desc(d, p)
        except AssertionError:
            continue
        out[gen.name(v)] = v
    return out


def main():
    bad, seen = [], 0

    def report(name, ok, note=""):
        print(f"{name:80s} {'ok' if ok else 'BAD'} {note}", flush=True)
        if not ok:
            bad.append(name)

    def refused(f, *a):
        try:
            f(*a)
        except (R.GenError, SystemExit) as x:
            return "only right when" in str(x)
        return False
    (field, value), need = next(iter(NEEDS_OPTIONS["v79"].items()))
    for path in sorted((ROOT / "examples").glob("*.py")):
        for q, b in problems.blocks_of(path).items():
            p = problems.lang.translate(b)
            if "inverse" not in p["eqs"]:                              # the only operation with this form; keeps the test short
                continue
            all_ = variants(p)
            risky, plain = [n for n, v in all_.items() if v.get(field) == value], [n for n, v in all_.items() if v.get(field) != value]
            seen += len(risky)
            got = [refused(derived.options, p, n, a, o, q) for n in risky for a, o in (("v79", ()), ("v79", need), ("v81", ()))]
            report(f"{path.stem} {q}: {len(risky)} of {len(all_)} variants need the option", got == [True, False, False] * len(risky) and not any(refused(derived.options, p, n, "v79", (), q) for n in plain))
            if not risky or path.stem not in ("gdn_prefill", "kda_prefill"):
                continue
            data = copy.deepcopy(R.literal(F.schedule_of(path), "KERNEL"))
            names = {n: choice.first(path, x, "v81") for n, x in choice.problems_of(path).items()} | {q: risky[0]}
            build = (lambda a, d: SB.StepBlocks(str(path), a, d)) if path.stem == "gdn_prefill" else (lambda a, d: R.Gen(path, {}, a, d))

            def make(a, d):
                with choice.given(names):
                    build(a, d)
            off, on = {k: v for k, v in data.items() if k != "build"}, {**data, "build": {"v79": need}}
            report(f"{path.stem} {q} {risky[0]}: the whole kernel", [refused(make, *x) for x in (("v79", off), ("v79", on), ("v81", off), ("v79", {**data, "build": {"v81": need}}))] == [True, False, False, True])
    report("such variants exist", seen > 0, str(seen))
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
