"""Numeric gate: FP64 oracle vs the chunk simulation (FP32 algorithm check, then the kernel's FP16/FP32 mix).
usage: python gate.py OUT.json [T ...]"""
import json
import sys
import time

import numpy as np

from mlstm_ref import VARIANTS, chunk_sim, compare, make_inputs, oracle

H, DK, DV = 8, 256, 512


def main(out, *ts):
    ts = [int(t) for t in ts] or [960, 200]
    rows = []
    for T in ts:
        for variant in VARIANTS:
            for state in ("zero", "carried"):
                t0 = time.time()
                inp = make_inputs(T, H, DK, DV, variant, state=state)
                h, C, n, m = oracle(inp)
                rec = dict(T=T, variant=variant, state=state)
                for tag, kw in (("fp32", dict(hmx_f16=False, state_f16=False)), ("mixed", {})):
                    hs, Cs, ns, ms = chunk_sim(inp, **kw)
                    rec[tag] = dict(h=compare(hs, h), C1=compare(Cs, C), n1=compare(ns, n), m1=compare(ms, m))
                rec["den_floor_fraction"] = None
                rec["seconds"] = round(time.time() - t0, 1)
                rows.append(rec)
                mx = rec["mixed"]
                print(f"T{T} {variant:9s} {state:7s} fp32 h fail {rec['fp32']['h']['fail']:6d}  mixed: h fail {mx['h']['fail']:6d}"
                      f"/{mx['h']['n']} rms_rel {mx['h']['rms_rel']:.2e} max_ratio {mx['h']['max_ratio']:.2f} |"
                      f" C1 fail {mx['C1']['fail']} rms {mx['C1']['rms_rel']:.1e} n1 fail {mx['n1']['fail']} m1 fail {mx['m1']['fail']}"
                      f"  ref_rms {mx['h']['ref_rms']:.2f} ref_max {mx['h']['ref_max']:.1f}", flush=True)
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
