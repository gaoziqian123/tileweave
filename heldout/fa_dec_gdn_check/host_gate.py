"""Host gate: does a correct FP16 path (ref.fa_emulate / ref.gdn_emulate) pass the FP64 criterion on each input?
usage: python host_gate.py OUT.json fa|gdn [len ...]"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import ref as R

FA_LENS = (64, 192, 256, 257, 300, 320, 640, 960, 1024)
GDN_LENS = (64, 192, 256, 320, 960)


def one(job):
    op, n, kind = job
    if op == 'fa':
        a = R.fa_inputs(n, kind)
        c = R.compare(R.fa_emulate(a), R.fa_oracle(a))
        rows = [dict(op=op, len=n, kind=kind, role='output', **c)]
    else:
        a = R.gdn_inputs(n, kind)
        o, e = R.gdn_oracle(a), R.gdn_emulate(a)
        rows = [dict(op=op, len=n, kind=kind, role=r, **R.compare(e[r], o[r])) for r in ('output', 'S1')]
    return rows


def main(out, op, *lens):
    lens = [int(x) for x in lens] or (FA_LENS if op == 'fa' else GDN_LENS)
    kinds = R.FA_KINDS if op == 'fa' else R.GDN_KINDS
    jobs = [(op, n, k) for n in lens for k in kinds]
    rows = []
    with ProcessPoolExecutor(8) as ex:
        for rr in ex.map(one, jobs):
            for c in rr:
                rows.append(c)
                print(f"{c['op']} L{c['len']:5d} {c['kind']:10s} {c['role']:6s} fail {c['fail']:7d}/{c['n']} rms_rel {c['rms_rel']:.2e} "
                      f"max_ratio {c['max_ratio']:.2f} ref_rms {c['ref_rms']:.4f} zero_pass {c['zero_pass_frac']:.3f}", flush=True)
    json.dump(rows, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:])
