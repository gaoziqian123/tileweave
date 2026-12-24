"""The index of a tensor stands at the dimension it runs over: examples with two indices changed over, or a slice cut elsewhere, are refused; the examples as they are, are not.
Two checks: tw_kernel/steps/serial_front.py check_lengths (all programs: a loop variable against the length of the dimension) and tw_kernel/records.py (FA / GEMM prefill programs:
the lengths of a value against those of the slice it goes to and of the other operands; this one sees a square tensor).
usage: python -B tests/test_lengths.py          exit 0 when everything passes"""
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tw_kernel"), str(ROOT / "tw_kernel/steps")]
import records  # noqa: E402
import serial_front as F  # noqa: E402

BLOCKS = ("gemm_prefill_packed", "fa_prefill_range")       # read by records.py as well
EDITS = [("gemm_prefill_packed", "Y[rows, cols] =", "Y[cols, rows] ="), ("gemm_prefill_packed", "= X[rows]", "= X[:, rows]"), ("gemm_prefill_packed", "= Wp[cols]", "= Wp[:, cols]"),
         ("fa_prefill_range", "K[h, kv_rows]", "K[kv_rows, h]"), ("fa_prefill_range", "K[h, kv_rows]", "K[h, q_rows]"),
         ("fa_prefill_range", "* G, q_rows] = out", "* G, kv_rows] = out"), ("fa_prefill_range", "mask[q_rows, :]", "mask[:, q_rows]"),
         ("kda_prefill", "O[c, hg]", "O[hg, c]"), ("mamba2_prefill", "Y[c, hg]", "Y[hg, c]"), ("dsa_indexer", "res[t]", "res[:, t]"), ("fa_decode", "K[kh, blk]", "K[blk, kh]"),
         ("gdn_decode", "g[hv, t]", "g[t, hv]"), ("gdn_decode", "q[hv % HK, t]", "q[hv % HV, t]"), ("gdn_prefill", "output[c, h]", "output[h, c]"), ("gemm_decode", "W[g]", "W[:, g]")]


def read(path):
    records.records(path) if path.stem in BLOCKS else F.parse(path)


def main():
    bad = []

    def report(name, ok, note=""):
        print(f"{name:70s} {'ok' if ok else 'BAD'} {note}")
        if not ok:
            bad.append(name)
    for p in sorted((ROOT / "examples").glob("*.py")):
        try:
            read(p)
            report(f"{p.stem} as it is", True)
        except (F.SerialError, SystemExit) as x:
            report(f"{p.stem} as it is", False, str(x))
    with tempfile.TemporaryDirectory() as tmp:
        for n, (case, a, b) in enumerate(EDITS):
            src = ROOT / f"examples/{case}.py"
            t, d = src.read_text(), Path(tmp) / str(n)
            assert t.count(a) == 1, (case, a)
            (d / "schedules").mkdir(parents=True)
            shutil.copy(F.schedule_of(src), d / "schedules")
            (d / src.name).write_text(t.replace(a, b))
            try:
                read(d / src.name)
                report(f"refused: {case}: {b}", False, "accepted")
            except (F.SerialError, SystemExit) as x:
                report(f"refused: {case}: {b}", True, str(x).split(".py:", 1)[-1][:120])
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
