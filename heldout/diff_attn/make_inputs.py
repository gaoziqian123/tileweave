"""Write the device input files (Q1 Q2 K1 K2 V mask as raw fp16, diff_wire.h order) and their FP64 oracle outputs.
usage: python make_inputs.py OUT_DIR T:VARIANT ...      -> OUT_DIR/T<T>_<variant>.{bin,oracle.f64,json}"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from diff_ref import make_inputs, oracle


def main(out, *cases):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        T, variant = case.split(":")
        T = int(T)
        inp = make_inputs(T, 12, variant)
        mask = np.where(np.tril(np.ones((T, T), bool)), np.float16(0), np.float16(-np.inf)).astype(np.float16)
        blob = b"".join(inp[k].astype(np.float16).tobytes() for k in ("Q1", "Q2", "K1", "K2", "V")) + mask.tobytes()
        name = f"T{T}_{variant}"
        (out / f"{name}.bin").write_bytes(blob)
        oracle(inp).astype(np.float64).tofile(out / f"{name}.oracle.f64")
        meta = dict(T=T, H=12, variant=variant, seed=1234, lam=float(inp["lam"]), bytes=len(blob),
                    sha256=hashlib.sha256(blob).hexdigest())
        (out / f"{name}.json").write_text(json.dumps(meta) + "\n")
        print(name, meta["lam"], meta["sha256"][:16], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
