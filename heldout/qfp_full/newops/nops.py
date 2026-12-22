"""dev-qfp-fix-full-rerun-20261210: inputs and checks for KDA / Mamba2 SSD / DSA indexer (runs on buildhost; numpy only).

The frozen generators / oracles / IO packers are imported READ-ONLY from the uploaded source snapshot
<work>/src/hexagon (a copy; nothing is written into the frozen directories of the dev host):
  KDA     kernel/kda/prefill/tests/{kda_inputs,kda_oracle}.py, probes/kda-ggml-ref/prefill/tools/kda_io.py
  Mamba2  kernel/mamba2/prefill/tests/{mamba2_inputs,mamba2_oracle}.py, probes/mamba2-ggml-ref/prefill/tools/mamba2_io.py
  DSA     kernel/dsa_indexer/tests/{dsa_indexer_inputs,dsa_indexer_oracle}.py, probes/dsa-indexer-ref/tools/dsa_io.py
Input kinds (new = generator of this batch, i.e. a frozen draw transformed by a power-of-two scale, FP16-exact):
  KDA     kimi | stress | weak            frozen make_inputs(gate, s0=random), unchanged
          kimi_v8 | stress_v8 | weak_v8   same draw, v x8 and S0 x8 (O, S1 linear in (v, S0)): zero-output pass
                                          fraction of O 1.3-15 % -> 0.5-1.9 % (T960 H32)
  Mamba2  real | dt_big | a_zero_long | weak_decay | dt_switch | mixed_heads | dt_tiny | bc_large | s0_big | cancel
                                          frozen make_inputs(variant), unchanged
          real_x8 | cancel_x8             same draw, x x8 and S0 x8 (y, S1 linear in (x, S0)): S1 zero-pass 17.6 % -> 2.3 %
  DSA     synth | all_negative | masked_rows | mask_finite | w_tiny | q_x16 | q_x4096   frozen make_variant, unchanged
usage: nops.py mkin <work> <op> <kind> <shape dir> <out dir>          inputs.bin + inputs.json
       nops.py check <work> <op> <kind> <shape dir> <in dir> <out json> <entry>=<dir> ...
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ATOL, RTOL = 0.002, 0.02
SCALED = {'kimi_v8': ('kimi', 8), 'stress_v8': ('stress', 8), 'weak_v8': ('weak', 8), 'real_x8': ('real', 8), 'cancel_x8': ('cancel', 8)}


def paths(W):
    H = Path(W) / 'no/src/hexagon'  # newops snapshot (no-src.tar); the core src.tar lacks the probe tools dirs
    for d in ('kernel/kda/prefill/tests', 'probes/kda-ggml-ref/prefill/tools', 'kernel/mamba2/prefill/tests',
              'probes/mamba2-ggml-ref/prefill/tools', 'kernel/dsa_indexer/tests', 'probes/dsa-indexer-ref/tools'):
        sys.path.insert(0, str(H / d))
    sys.dont_write_bytecode = True


def shape(op, d):
    v = {k[0]: int(k[1:]) for k in d.split('_')}
    return v


def sha(b):
    return hashlib.sha256(b).hexdigest()


def make(op, kind, d):
    s = shape(op, d)
    if op == 'kda':
        from kda_inputs import make_inputs
        import kda_io
        base, f = SCALED.get(kind, (kind, 1))
        x, meta = make_inputs(s['T'], H=s['H'], gate=base, s0='random')
        if f != 1:
            x = dict(x); x['v'] = x['v'] * np.float32(f); x['S0'] = x['S0'] * np.float32(f)
        return x, kda_io.pack_inputs(x, s['T'], s['H']), dict(tokens=s['T'], heads=s['H'], gate=base, s0='random', scale=f)
    if op == 'ssd':
        from mamba2_inputs import make_inputs
        import mamba2_io
        base, f = SCALED.get(kind, (kind, 1))
        x, meta = make_inputs(s['T'], H=s['H'], G=s['G'], variant=base)
        if f != 1:
            x = dict(x); x['x'] = x['x'] * np.float32(f); x['S0'] = x['S0'] * np.float32(f)
        return x, mamba2_io.pack_inputs(x, s['T'], s['H'], s['G']), dict(tokens=s['T'], heads=s['H'], groups=s['G'], variant=base, scale=f, dt_bias='zero')
    from dsa_indexer_inputs import make_variant
    import dsa_io
    x = make_variant(kind, s['T'], s['S'], s['H'], s['D'])
    return x, dsa_io.pack_inputs(x, s['T'], s['S'], s['H'], s['D']), dict(tokens=s['T'], keys=s['S'], heads=s['H'], dim=s['D'], variant=kind)


def mkin(W, op, kind, d, out):
    paths(W)
    x, blob, info = make(op, kind, d)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out / 'inputs.bin').write_bytes(blob)
    info.update(kind=kind, shape=d, bytes=len(blob), sha256=sha(blob))
    (out / 'inputs.json').write_text(json.dumps(info, indent=1) + '\n')
    print(kind, d, info['sha256'][:16], len(blob))


def oracle(op, x):
    if op == 'kda':
        from kda_oracle import kda_oracle
        r = kda_oracle(x['q'], x['k'], x['v'], x['g'], x['beta'], x['S0'])
        return {'O': r['O'], 'S1': r['S1']}
    if op == 'ssd':
        from mamba2_inputs import args_of
        from mamba2_oracle import mamba2_oracle
        r = mamba2_oracle(*args_of(x), dt_bias=x['dt_bias'])
        return {'y': r['O'], 'S1': r['S1']}
    from dsa_indexer_inputs import oracle as dsa_oracle
    return {'res': dsa_oracle(x['q'], x['k'], x['w'], x['mask'])}


def cmp(out, ref):
    out = np.asarray(out, np.float64).reshape(ref.shape)
    masked = np.isneginf(ref)
    fin = np.isfinite(ref)
    err = np.abs(out - ref)
    lim = ATOL + RTOL * np.abs(ref)
    bad = np.zeros(ref.shape, bool)
    bad[fin] = ~(err[fin] <= lim[fin])
    bad[masked] = ~np.isneginf(out[masked])
    nonfinite = int(np.count_nonzero(fin & ~np.isfinite(out)))
    r = ref[fin]; e = err[fin & np.isfinite(out)]
    scale = float(np.sqrt(np.mean(r * r))) or 1.0
    return dict(n=int(ref.size), fail=int(bad.sum()), fail_frac=float(bad.mean()), nonfinite=nonfinite, masked_wrong=int(bad[masked].sum()),
                max_ratio=float(np.max(err[fin & np.isfinite(out)] / lim[fin & np.isfinite(out)])) if e.size else float('inf'),
                rms_rel=float(np.sqrt(np.mean(e * e)) / scale) if e.size else float('inf'), ref_rms=scale,
                zero_pass_frac=float(np.mean(np.abs(r) <= ATOL + RTOL * np.abs(r))) if r.size else 1.0,
                pass_fp64=bool(bad.sum() == 0 and nonfinite == 0))


OUTS = {'kda': ('O', 'S1'), 'ssd': ('y', 'S1'), 'dsa': ('res',)}


def check(W, op, kind, d, indir, outjson, *ents):
    paths(W)
    x, blob, info = make(op, kind, d)
    ind = Path(indir)
    res = dict(op=op, kind=kind, shape=d, inputs_sha256=sha(blob),
               inputs_match_device_file=(ind / 'inputs.bin').exists() and sha((ind / 'inputs.bin').read_bytes()) == sha(blob))
    ref = oracle(op, x)
    s = shape(op, d)
    arrs, res['entries'] = {}, {}
    for spec in ents:
        name, dd = spec.split('=', 1)
        e, _, fname = name.partition(':')
        fname = fname or e
        r = {}
        ok = True
        for o in OUTS[op]:
            f = Path(dd) / f'{fname}.{o}.f32'
            if not f.exists():
                r[o] = dict(status='NO_OUTPUT'); ok = False; continue
            a = np.frombuffer(f.read_bytes(), np.float32)
            if a.size != ref[o].size:
                r[o] = dict(status=f'BAD_SIZE {a.size} != {ref[o].size}'); ok = False; continue
            arrs[(e, o)] = a
            r[o] = cmp(a, ref[o]); r[o]['output_sha256'] = sha(a.tobytes())
            ok = ok and r[o]['pass_fp64']
        r['pass'] = ok
        res['entries'][e] = r
    names = [n.split('=')[0].partition(':')[0] for n in ents]
    res['bitwise'] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if all((a, o) in arrs and (b, o) in arrs for o in OUTS[op]):
                res['bitwise'][f'{a}=={b}'] = {o: int(np.count_nonzero(arrs[(a, o)].view(np.uint32) != arrs[(b, o)].view(np.uint32))) for o in OUTS[op]}
    res['zero_pass_frac'] = max(float(np.mean(np.abs(r[np.isfinite(r)]) <= ATOL + RTOL * np.abs(r[np.isfinite(r)]))) for r in ref.values())
    Path(outjson).write_text(json.dumps(res, indent=1) + '\n')
    print(op, d, kind, ' | '.join(f"{e} " + ' '.join(f"{o}:{v[o].get('fail', v[o].get('status'))}" for o in OUTS[op]) for e, v in res['entries'].items()),
          '| bitwise', {k: sum(v.values()) for k, v in res['bitwise'].items()}, '| zp %.4f' % res['zero_pass_frac'], flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'mkin':
        mkin(*sys.argv[2:7])
    elif cmd == 'check':
        check(*sys.argv[2:])
