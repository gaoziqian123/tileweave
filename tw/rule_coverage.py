"""Which numbered rules fire in the unit tests, split by the input of the generation that fired them.

usage: python3 -m tw.rule_coverage OUT.json

"kernel": the generation started from one of the kernels in tw/examples (test helpers `run`, `variant`).
"constructed": it started from an input written for the tests (tw/tests/inputs via `toy`, or the small table
kernels built inside the tests via `_table_kernel`).  Firing is not the same as being asserted on."""
import json
import sys

sys.dont_write_bytecode = True
from tw import ir
from tw.tests import test_passes as t


def main(path):
    acc, by = set(), {"kernel": set(), "constructed": set()}
    fire = ir.Rules.fire

    def recording(self, rule):
        acc.add(rule)
        return fire(self, rule)
    ir.Rules.fire = recording

    def wrap(fn, kind):
        def inner(*args, **kwargs):
            acc.clear()
            try:
                return fn(*args, **kwargs)
            finally:
                by[kind] |= acc
        return inner
    for name in ("run", "variant"):
        setattr(t, name, wrap(getattr(t, name), "kernel"))
    for name in ("toy", "_table_kernel"):
        setattr(t, name, wrap(getattr(t, name), "constructed"))
    tests = [name for name, fn in vars(t).items() if name.startswith("test_") and callable(fn)]
    for name in tests:
        getattr(t, name)()
    result = dict(tests=len(tests), constructed=sorted(by["constructed"]), kernel=sorted(by["kernel"]),
                  kernel_only=sorted(by["kernel"] - by["constructed"]))
    with open(path, "w") as out:
        json.dump(result, out, indent=1)
    print(f"{len(tests)} tests; {len(result['constructed'])} rules fire on constructed inputs; on kernel inputs only: {' '.join(result['kernel_only']) or '-'}")


if __name__ == "__main__":
    main(sys.argv[1])
