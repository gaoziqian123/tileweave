"""Host gate: does a correct FP16 FA path (fa_ref.emulate) pass the FP64 criterion on each input kind?
usage: python host_gate.py OUT.json [S ...]"""
import json
import os
import sys

import numpy as np

import fa_ref as R


def main(out, *lens):
    lens = [int(x) for x in lens] or [192, 256, 300, 320, 384, 640, 960]
    rows = []
    for S in lens:
        for kind in (os.environ['KINDS'].split(',') if os.environ.get('KINDS') else R.KINDS):
            a = R.make_inputs(S, kind)
            ref = R.oracle(a)
            for BC in sorted({320, 256, 384} if S in (256, 384, 640) else {320}):
                c = R.compare(R.emulate(a, BC), ref)
                c.update(S=S, kind=kind, BC=BC)
                rows.append(c)
                print(f"S{S:4d} {kind:9s} BC{BC} fail {c['fail']:6d}/{c['n']} rms_rel {c['rms_rel']:.2e} "
                      f"max_ratio {c['max_ratio']:.2f} ref_rms {c['ref_rms']:.3f} ref_max {c['ref_max']:.2f}", flush=True)
    json.dump(rows, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:])
