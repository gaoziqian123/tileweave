"""Gate diagnosis: which FP16 rounding causes the per-element failures (T960, H8, DK256, DV512, seed 1234).
usage: python diag.py OUT.json"""
import json
import sys

import numpy as np

from mlstm_ref import chunk_sim, compare, make_inputs, oracle

CASES = (("kernel (all FP16 HMX, FP32 den from FP16 S)", {}),
         ("S product in FP32", dict(s_f16=False)),
         ("den from exact FP32 q.k", dict(den_exact=True)),
         ("den exact + M FP32", dict(den_exact=True, num_exact=True)),
         ("state operand FP32", dict(state_f16=False)),
         ("den exact + HMX outputs FP32", dict(den_exact=True, out_f16=False)),
         ("den exact + HMX outputs FP32 + M FP32", dict(den_exact=True, num_exact=True, out_f16=False)))


def main(out):
    rows = []
    for var in ("typical", "i_large", "f_fast"):
        inp = make_inputs(960, 8, 256, 512, var)
        h = oracle(inp)[0]
        rown = np.sqrt((h * h).mean(axis=2, keepdims=True))
        for tag, kw in CASES:
            hs = chunk_sim(inp, **kw)[0]
            c = compare(hs, h)
            err = np.abs(hs - h)
            bad = err > 0.002 + 0.02 * np.abs(h)
            c.update(variant=var, case=tag,
                     failing_err_over_row_rms_max=float((err / rown)[bad].max()) if bad.any() else 0.0,
                     failing_err_over_row_rms_median=float(np.median((err / rown)[bad])) if bad.any() else 0.0,
                     failing_abs_h_over_row_rms_median=float(np.median((np.abs(h) / rown)[bad])) if bad.any() else 0.0)
            rows.append(c)
            print(f"{var:8s} {tag:42s} fail {c['fail']:6d} rms_rel {c['rms_rel']:.2e} max_ratio {c['max_ratio']:.1f}"
                  f"  failing: |h|/rowrms med {c['failing_abs_h_over_row_rms_median']:.1e} err/rowrms med"
                  f" {c['failing_err_over_row_rms_median']:.1e} max {c['failing_err_over_row_rms_max']:.1e}", flush=True)
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
