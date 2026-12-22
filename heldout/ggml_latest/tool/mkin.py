"""dev-ggml-latest-baseline-20261210: inputs (raw <role>.bin for ggml_op_bench) and FP64 checks (runs on buildhost; numpy).

Generators (all imported read-only from copies staged next to this file):
  core ops   ref.py   = tileweave/heldout/qfp_full/ref.py (real-magnitude kinds + 'small' = compiler_run/prepare.py draw)
  kda        frozen/kda_inputs.py, kda_oracle.py      (hexagon/kernel/kda/prefill/tests, frozen)
  ssd        frozen/mamba2_inputs.py, mamba2_oracle.py (hexagon/kernel/mamba2/prefill/tests, frozen; dt_bias='zero')
  dsa        frozen/dsa_indexer_inputs.py, dsa_indexer_oracle.py (hexagon/kernel/dsa_indexer/tests, frozen)
Layout conversion to the ggml tensors = qfp_full/remote/session.py ggml_convert / sweeplib.ggml_views (core ops) and,
for the new ops, the same byte layouts as the frozen io packers (kda_io / mamba2_io / dsa_io) except that DSA q and w
are given to ggml as f32 (ggml_lightning_indexer asserts q, w F32; the values are the FP16 draws, exactly representable).

usage: mkin.py gen   <op> <dims> <kind> <outdir>
       mkin.py check <op> <dims> <kind> <indir> <out.bin> <result.json>
dims: gemm_prefill M,N,K | gemm_decode 1,N,K | fa_prefill S,S,H,KVH,D | fa_decode KV,1,H,KVH,D | gdn_* T,HK,HV,D |
      kda T,H,D | ssd T,H,G,P,N | dsa T,S,H,D
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'frozen'))
sys.dont_write_bytecode = True
import ref as R  # noqa: E402

ATOL, RTOL = 0.002, 0.02
# qfp_full/newops/nops.py: same frozen draw, v (KDA) / x (Mamba2) and S0 scaled by 8 (outputs linear in them)
SCALED = {'kimi_v8': ('kimi', 8), 'stress_v8': ('stress', 8), 'real_x8': ('real', 8)}


def dims_of(s):
    return [int(x) for x in s.split(',')]


def shape(op, d):
    if op == 'gemm_prefill': return dict(M=d[0], N=d[1], K=d[2])
    if op == 'gemm_decode': return dict(M=1, N=d[1], K=d[2])
    if op == 'fa_prefill': return dict(S=d[0], H=d[2], KVH=d[3], D=d[4])
    if op == 'fa_decode': return dict(KV=d[0], H=d[2], KVH=d[3], D=d[4])
    if op.startswith('gdn'): return dict(T=d[0], HK=d[1], HV=d[2], D=d[3])
    raise ValueError(op)


def ggml_convert(entry, arrays):
    """qfp_full/remote/session.py ggml_convert (unchanged semantics)."""
    res = {}
    for role in R.ROLES[entry]:
        a = arrays[role]
        if entry == 'gdn_decode':
            a = np.ascontiguousarray(a.transpose(0, 2, 1)) if role == 'S0' else a.astype(np.float32)
        res[role] = np.ascontiguousarray(a)
    return res


def make(op, d, kind):
    """-> (arrays for the oracle, {role: ggml bytes})"""
    if op in R.ROLES:
        a = R.inputs(op, shape(op, d), kind)
        return a, {r: x.tobytes() for r, x in ggml_convert(op, a).items()}
    if op == 'kda':
        from kda_inputs import make_inputs
        T, H, D = d
        base, f = SCALED.get(kind, (kind, 1))
        a, _ = make_inputs(T, H=H, D=D, gate=base, s0='random')
        a = {k: np.ascontiguousarray(v, np.float32) for k, v in a.items() if k in ('q', 'k', 'v', 'g', 'beta', 'S0')}
        if f != 1:
            a['v'] = a['v'] * np.float32(f); a['S0'] = a['S0'] * np.float32(f)
        return a, {r: a[r].tobytes() for r in ('q', 'k', 'v', 'g', 'beta', 'S0')}
    if op == 'ssd':
        from mamba2_inputs import make_inputs
        T, H, G, P, N = d
        base, f = SCALED.get(kind, (kind, 1))
        a, _ = make_inputs(T, H=H, G=G, P=P, N=N, variant=base)
        assert not np.any(a['dt_bias']), 'dt_bias must be zero (ggml SSM_SCAN has no dt_bias input)'
        a = {k: np.ascontiguousarray(v, np.float32) for k, v in a.items()}
        if f != 1:
            a['x'] = a['x'] * np.float32(f); a['S0'] = a['S0'] * np.float32(f)
        return a, {r: a[r].tobytes() for r in ('S0', 'x', 'dt', 'A', 'B', 'C')}
    if op == 'dsa':
        from dsa_indexer_inputs import make_variant
        T, S, H, D = d
        a = make_variant(kind, T, S, H, D)
        g = dict(q=a['q'].astype(np.float32), k=a['k'], w=a['w'].astype(np.float32), mask=a['mask'])
        return a, {r: np.ascontiguousarray(x).tobytes() for r, x in g.items()}
    raise ValueError(op)


def gen(op, ds, kind, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    _, blobs = make(op, dims_of(ds), kind)
    meta = dict(op=op, dims=ds, kind=kind, roles={})
    for r, b in blobs.items():
        (out / f'{r}.bin').write_bytes(b)
        meta['roles'][r] = dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
    (out / 'inputs.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(op, ds, kind, sum(v['bytes'] for v in meta['roles'].values()))


def views(op, d, raw):
    f = np.frombuffer(raw, dtype=np.float32)
    if op in R.ROLES:
        import sweeplib as L
        c = dict(op=op, shape=shape(op, d))
        return L.ggml_views(c, raw)
    if op == 'kda':
        T, H, D = d
        assert f.size == T * H * D + H * D * D
        return {'O': f[:T * H * D].reshape(T, H, D), 'S1': f[T * H * D:].reshape(H, D, D)}
    if op == 'ssd':
        T, H, G, P, N = d
        assert f.size == T * H * P + H * P * N
        return {'O': f[:T * H * P].reshape(T, H, P), 'S1': f[T * H * P:].reshape(H, P, N)}
    T, S, H, D = d
    return {'res': f.reshape(T, S)}


def oracle(op, a):
    if op in R.ROLES:
        return R.oracle(op, a)
    if op == 'kda':
        from kda_oracle import kda_oracle
        return kda_oracle(a['q'], a['k'], a['v'], a['g'], a['beta'], a['S0'])
    if op == 'ssd':
        from mamba2_oracle import mamba2_oracle
        r = mamba2_oracle(a['x'], a['dt'], a['A'], a['B'], a['C'], a['S0'], dt_bias=a['dt_bias'])
        return {'O': r['O'], 'S1': r['S1']}
    from dsa_indexer_oracle import oracle as dsa_oracle
    return {'res': dsa_oracle(a['q'], a['k'], a['w'], a['mask'])}


def check(op, ds, kind, indir, outbin, rj):
    d = dims_of(ds)
    a, blobs = make(op, d, kind)
    meta = json.loads((Path(indir) / 'inputs.json').read_text()) if (Path(indir) / 'inputs.json').exists() else None
    same = None if meta is None else all(hashlib.sha256(b).hexdigest() == meta['roles'][r]['sha256'] for r, b in blobs.items())
    raw = Path(outbin).read_bytes()
    got = views(op, d, raw)
    ref = oracle(op, a)
    res = dict(op=op, dims=ds, kind=kind, inputs_regenerated_equal_pushed=same, out_sha256=hashlib.sha256(raw).hexdigest(),
               atol=ATOL, rtol=RTOL, outputs={})
    for k, g in got.items():
        r = np.asarray(ref[k], np.float64)
        if op == 'dsa':
            from dsa_indexer_inputs import compare as dsa_compare
            c = dsa_compare(g, r)
            fin = np.isfinite(r)
            lim = ATOL + RTOL * np.abs(r[fin])
            c['zero_pass_frac'] = float(np.mean(np.abs(r[fin]) <= lim))
            c['fail'] = c['tolerance_violations'] + c['unmasked_nonfinite'] + c['masked_not_neg_inf']
        else:
            c = R.compare(g, r)
            c['pass'] = c['fail'] == 0 and c['nonfinite'] == 0
        c['valid_input'] = c['zero_pass_frac'] < 0.05
        res['outputs'][k] = c
    res['pass'] = all(c['pass'] for c in res['outputs'].values())
    Path(rj).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(dict(op=op, dims=ds, kind=kind, pass_=res['pass'],
                          **{k: dict(fail=v['fail'], zp=round(v['zero_pass_frac'], 4), rms_rel=v.get('rms_rel', v.get('rms_rel_err')))
                             for k, v in res['outputs'].items()})))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'gen':
        gen(*sys.argv[2:6])
    elif cmd == 'check':
        check(*sys.argv[2:8])
    else:
        raise SystemExit(__doc__)
