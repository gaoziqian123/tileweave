"""Zero-output pass fraction of the original validation inputs of KDA / Mamba2 / DSA (dev-qfp-fix-full-rerun-20261210).

usage: PYTHONDONTWRITEBYTECODE=1 python -B newops_zp.py OUT.json
Imports the frozen generators and FP64 oracles read-only (kernel/kda/prefill/tests, kernel/mamba2/prefill/tests,
kernel/dsa_indexer/tests); writes nothing into those directories.  Fraction of elements an all-zero output would pass
under |err| <= 0.002 + 0.02|ref| (DSA: unmasked elements only; masked ones must be exactly -inf), plus ref RMS / max.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

H = '${PROJECT_ROOT}/hexagon'
for d in ('kernel/kda/prefill/tests', 'kernel/mamba2/prefill/tests', 'kernel/dsa_indexer/tests'):
    sys.path.insert(0, f'{H}/{d}')
sys.dont_write_bytecode = True


def zp(ref, valid=None):
    ref = np.asarray(ref, np.float64)
    if valid is not None:
        ref = ref[valid]
    lim = 0.002 + 0.02 * np.abs(ref)
    return dict(zero_pass_frac=float(np.mean(np.abs(ref) <= lim)), ref_rms=float(np.sqrt(np.mean(ref * ref))),
                ref_max=float(np.max(np.abs(ref))), n=int(ref.size))


def kda(T, Hh, gate, s0):
    from kda_inputs import make_inputs
    from kda_oracle import kda_oracle
    x, _ = make_inputs(T, H=Hh, gate=gate, s0=s0)
    r = kda_oracle(x['q'], x['k'], x['v'], x['g'], x['beta'], x['S0'])
    return {k: zp(r[k]) for k in ('O', 'S1')}


def m2(T, Hh, G, variant):
    from mamba2_inputs import make_inputs, args_of
    from mamba2_oracle import mamba2_oracle
    a, _ = make_inputs(T, H=Hh, G=G, variant=variant)
    r = mamba2_oracle(*args_of(a), dt_bias=a['dt_bias'])
    return {k: zp(r[k]) for k in ('O', 'S1')}


def dsa(T, S, Hh, D, variant):
    from dsa_indexer_inputs import make_variant, oracle
    a = make_variant(variant, T, S, Hh, D)
    r = oracle(a['q'], a['k'], a['w'], a['mask'])
    return {'res': zp(r, np.isfinite(r))}


JOBS = ([('kda', (t, h, g, s)) for t, h in ((960, 32), (64, 32), (192, 32), (256, 32), (2048, 32), (1024, 16), (1024, 64))
         for g, s in (('kimi', 'random'), ('kimi', 'zero'), ('stress', 'random'), ('weak', 'random'))]
        + [('m2', (t, h, g, v)) for t, h, g in ((960, 48, 1), (64, 48, 1), (256, 112, 8), (256, 32, 1), (2048, 64, 1), (1024, 128, 8))
           for v in ('real', 'dt_big', 'a_zero_long', 'weak_decay', 'dt_switch', 'mixed_heads', 'dt_tiny', 'bc_large', 's0_big', 'cancel')]
        + [('dsa', (t, s, h, d, v)) for t, s, h, d in ((64, 96, 64, 128), (960, 4096, 64, 128), (128, 1024, 64, 128), (960, 1024, 64, 128))
           for v in ('synth', 'all_negative', 'masked_rows', 'mask_finite', 'w_tiny', 'q_x16', 'q_x4096')])


def one(job):
    t0 = time.time()
    op, a = job
    r = dict(kda=kda, m2=m2, dsa=dsa)[op](*a)
    return op, a, r, round(time.time() - t0, 1)


def main(out):
    res = []
    with ProcessPoolExecutor(24) as ex:
        for op, a, r, s in ex.map(one, JOBS):
            res.append(dict(op=op, args=a, outputs=r, seconds=s))
            print(op, a, {k: round(v['zero_pass_frac'], 4) for k, v in r.items()}, s, 's', flush=True)
    open(out, 'w').write(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main(sys.argv[1])
