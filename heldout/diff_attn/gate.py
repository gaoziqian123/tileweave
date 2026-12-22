"""Numeric gate of differential attention: FP64 oracle vs the emulated FP16 FlashAttention path (two maps, FP32 combine).
usage: python gate.py OUT.json"""
import json
import sys

from diff_ref import VARIANTS, compare, make_inputs, oracle, sim


def main(out):
    rows = []
    for T, H in ((960, 12), (200, 12)):
        for variant in VARIANTS:
            inp = make_inputs(T, H, variant)
            ref = oracle(inp)
            for BC in (64, 320):
                c = compare(sim(inp, BC), ref)
                c.update(T=T, H=H, variant=variant, BC=BC)
                rows.append(c)
                print(f"T{T} H{H} {variant:8s} BC{BC:3d} fail {c['fail']:5d}/{c['n']} rms_rel {c['rms_rel']:.2e} max_ratio {c['max_ratio']:.2f}"
                      f" ref_rms {c['ref_rms']:.3f} ref_max {c['ref_max']:.2f}", flush=True)
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
