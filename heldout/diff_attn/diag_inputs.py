"""Diagnostic inputs (not part of the measured set): the same Q/K/V as make_inputs.py but an all-zero mask, with the
non-causal FP64 oracle.  Used to separate the masked softmax path from the rest of the kernel.
usage: python diag_inputs.py OUT_DIR T:VARIANT ...      -> OUT_DIR/T<T>_<variant>_nomask.{bin,oracle.f64,json}"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from diff_ref import make_inputs


def att(q, k, v, scale):
    s = np.einsum("htd,hsd->hts", q.astype(np.float64), k.astype(np.float64)) * scale
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.einsum("hts,hsd->htd", p, v.astype(np.float64))


def main(out, *cases):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        T, variant = case.split(":")
        T = int(T)
        inp = make_inputs(T, 12, variant)
        mask = np.zeros((T, T), np.float16)
        blob = b"".join(inp[k].astype(np.float16).tobytes() for k in ("Q1", "Q2", "K1", "K2", "V")) + mask.tobytes()
        name = f"T{T}_{variant}_nomask"
        (out / f"{name}.bin").write_bytes(blob)
        scale = 1 / np.sqrt(128)
        ref = att(inp["Q1"], inp["K1"], inp["V"], scale) - float(inp["lam"]) * att(inp["Q2"], inp["K2"], inp["V"], scale)
        ref.astype(np.float64).tofile(out / f"{name}.oracle.f64")
        meta = dict(T=T, H=12, variant=variant, mask="zero", seed=1234, lam=float(inp["lam"]), bytes=len(blob),
                    sha256=hashlib.sha256(blob).hexdigest())
        (out / f"{name}.json").write_text(json.dumps(meta) + "\n")
        print(name, meta["lam"], meta["sha256"][:16], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
