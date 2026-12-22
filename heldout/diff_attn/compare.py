"""Compare device outputs with the FP64 oracle (atol 0.002 + rtol 0.02 per element) and with each other bitwise.
usage: python compare.py INPUT_DIR OUT.json NAME=OUTFILE:CASE ..."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from diff_ref import compare


def main(indir, out, *items):
    rows = {}
    for item in items:
        name, rest = item.split("=")
        path, case = rest.split(":")
        meta = json.loads((Path(indir) / f"{case}.json").read_text())
        ref = np.fromfile(Path(indir) / f"{case}.oracle.f64", np.float64).reshape(12, meta["T"], 256)
        got = np.fromfile(path, np.float32)
        r = compare(got.reshape(ref.shape), ref) if got.size == ref.size else dict(error=f"size {got.size} != {ref.size}")
        r.update(case=case, file=path, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
        rows[name] = r
        print(name, case, {k: r.get(k) for k in ("fail", "n", "nonfinite", "rms_rel", "max_ratio")}, r["sha256"][:16], flush=True)
    Path(out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
