"""Shared helpers of the workload-sweep bench tool (numpy only; runs on the dev host and on the build host).

Common CSV schema (sweep.csv), one row per (config, column):
  op, config_id, shape, source_model, ours_us, baseline_name, baseline_us, speedup (= baseline_us / ours_us),
  correctness, samples, session_id, notes
"""
import hashlib
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

ENTRIES = ('gemm_prefill', 'gemm_decode', 'fa_prefill', 'fa_decode', 'gdn_prefill', 'gdn_decode')
VTCM = 8 * 1024 * 1024
ATOL, RTOL = 0.002, 0.02          # same criterion as compiler_run/compare.py
FA_SCALE = 0.0883883476
CSV_FIELDS = ['op', 'config_id', 'shape', 'source_model', 'ours_us', 'baseline_name', 'baseline_us', 'speedup',
              'correctness', 'samples', 'session_id', 'notes']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_matrix(path):
    m = json.loads(Path(path).read_text())
    ids = [c['config_id'] for c in m['configs']]
    assert len(ids) == len(set(ids)), 'duplicate config ids'
    assert all(c['op'] in ENTRIES for c in m['configs'])
    return m


def shape_str(c):
    return ' '.join(f'{k}{v}' for k, v in c['shape'].items())


def divisors32(n):
    return [d for d in range(32, n + 1, 32) if n % d == 0]


def tile_candidates(c):
    """Tile-size candidates (DSL parameters BR/BC), best first.  A fixed rule of the tool, not a per-shape table:
    gemm_prefill: maximise BR*BC over BR | M, BC | N, BC <= 128 whose estimated VTCM footprint fits 8 MiB
                  (ties: larger BC); this reproduces the headline BR480/BC128 at M960 K4096.
    fa_prefill:   BR = largest divisor of S <= 192, BC = largest divisor of S <= 320 (headline BR192/BC320 at S960).
    Later candidates are only used when the compiler / preflight rejects an earlier one (workspace)."""
    if c.get('tiles'):   # explicit tile variant (tuning rows of the matrix)
        return [dict(c['tiles'])]
    s = c['shape']
    if c['op'] == 'gemm_prefill':
        m, n, k = s['M'], s['N'], s['K']
        cand = []
        for bc in (128, 64, 32):
            if n % bc:
                continue
            for br in divisors32(m):
                est = 12 * k * 2 + br * k * 2 + 3 * bc * k * 2 + 2 * br * bc * 2
                if est <= VTCM - 262144:
                    cand.append((br * bc, bc, br))
        return [dict(BR=br, BC=bc) for _, bc, br in sorted(cand, reverse=True)]
    if c['op'] == 'fa_prefill':
        d = divisors32(s['S'])
        brs = [x for x in reversed(d) if x <= 192]
        bcs = [x for x in reversed(d) if x <= 320]
        return [dict(BR=br, BC=bc) for br in brs[:2] for bc in bcs[:2]]
    return [dict()]


def specs_params(c, tiles=None):
    """config -> (entry, tensor_specs, DSL parameters).  Same roles / dtypes as examples/hexagon/_shared/cases.py."""
    f16 = lambda shape: dict(shape=list(shape), dtype='float16')
    f32 = lambda shape: dict(shape=list(shape), dtype='float32')
    s, op, t = c['shape'], c['op'], dict(tiles or {})
    if op == 'gemm_prefill':
        m, n, k = s['M'], s['N'], s['K']
        return op, dict(X=f16([m, k]), W=f16([n, k]), Y=f32([m, n])), dict(M=m, N=n, K=k, workers=6, raw_slots=1, **t)
    if op == 'gemm_decode':
        n, k = s['N'], s['K']
        return op, dict(X=f16([k]), W=f16([n, k]), Y=f32([n])), dict(N=n, K=k, workers=6)
    if op == 'fa_prefill':
        q, h, kh, d = s['S'], s['H'], s['KVH'], s['D']
        p = dict(seq=q, workers=6, scale=FA_SCALE, **t)
        return op, dict(Q=f16([h, q, d]), K=f16([kh, q, d]), V=f16([kh, q, d]), mask=f16([q, q]), output=f32([h, q, d])), p
    if op == 'fa_decode':
        kv, h, kh, d = s['KV'], s['H'], s['KVH'], s['D']
        return op, dict(Q=f16([h, d]), K=f16([kh, kv, d]), V=f16([kh, kv, d]), mask=f16([kv]), output=f32([h, d])), \
            dict(KV=kv, heads=h, kv_heads=kh, workers=6, scale=FA_SCALE)
    if op == 'gdn_prefill':
        t_, hk, hv, d = s['T'], s['HK'], s['HV'], s['D']
        return op, dict(Q=f32([t_, hk, d]), K=f32([t_, hk, d]), V=f32([t_, hv, d]), gates=f32([t_, hv]), betas=f32([t_, hv]),
                        S0=f32([hv, d, d]), S1=f32([hv, d, d]), output=f32([t_, hv, d])), dict(tokens=t_, workers=6)
    t_, hk, hv, d = s['T'], s['HK'], s['HV'], s['D']
    return op, dict(Q=f16([hk, t_, d]), K=f16([hk, t_, d]), V=f16([hv, t_, d]), gates=f16([hv, t_]), betas=f16([hv, t_]),
                    S0=f32([hv, d, d]), S1=f32([hv, d, d]), output=f16([hv, t_, d])), dict(tokens=t_, k_heads=hk, v_heads=hv, workers=6)


def unsupported_reason(c):
    """Shapes the DSL kernels cannot express (recorded, not worked around in the compiler)."""
    s = c['shape']
    if s.get('D', 128) != 128:
        return 'head dim != 128: the FA/GDN DSL kernels are written for D=128'
    if c['op'] == 'gdn_prefill' and (s['HK'], s['HV']) != (16, 32):
        return 'gdn_prefill DSL hard-codes 16 key / 32 value heads'
    if c['op'] == 'gdn_prefill' and s['T'] % 64:
        return 'gdn_prefill DSL processes 64-token chunks'
    if c['op'] == 'fa_prefill' and (s['H'], s['KVH']) != (32, 8) and not c.get('dsl'):
        return 'canonical fa_prefill DSL hard-codes KVH=8, GQA=4'
    if c['op'] == 'fa_prefill' and (s['H'] // s['KVH']) % 2:
        return 'fa_prefill DSL packs two GQA heads of one token per zip2 row pair: odd GQA (H/KVH) cannot be expressed'
    return None


def load_prepare(prepare_py, handoff_dir):
    sys.path.insert(0, str(handoff_dir))
    spec = importlib.util.spec_from_file_location('sweep_prepare_mod', prepare_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fa_oracle(a):
    """FP64 flash-attention reference: compiler_run/prepare.py's formula with the GQA group size generalised from the
    literal 4 to heads // kv_heads (identical for the 32/8 configs)."""
    q, k, v = (a[x].astype(np.float64) for x in ('Q', 'K', 'V'))
    if q.ndim == 2:
        q = q[:, None, :]
    g = q.shape[0] // k.shape[0]
    mask = a['mask'].astype(np.float64)
    out = np.empty_like(q)
    for h in range(q.shape[0]):
        scores = q[h] @ k[h // g].T / math.sqrt(q.shape[-1]) + mask
        scores -= scores.max(axis=-1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(axis=-1, keepdims=True)
        out[h] = p @ v[h // g]
    return {'output': out.reshape(a['output'].shape)}


def general_oracle(prep):
    """FP64 oracle = compiler_run/prepare.py oracle, FA through fa_oracle (general GQA)."""
    base = prep.oracle
    return lambda name, a: fa_oracle(a) if name.startswith('fa') else base(name, a)


def causal_mask(seq, masked):
    """[seq, seq] FP16 additive causal mask: 0 where key <= query, `masked` (-inf as llama.cpp, or a finite value) above."""
    m = np.zeros([seq, seq], np.float16)
    m[np.triu_indices(seq, 1)] = np.float16(masked)
    return m


def run_prepare(prepare_py, handoff_dir, generated_dir, bindings, output, wanted, with_oracle):
    """Six-entry preflight + registry + requests by compiler_run/prepare.py itself (unmodified file).  In-process
    overrides: the local v79 CMake build at the end is skipped (v81 packages are built on the build host), the FA oracle
    uses general_oracle, and no oracle is computed for entries that are only padding in this package."""
    prep = load_prepare(prepare_py, handoff_dir)
    orc = general_oracle(prep)
    prep.oracle = (lambda name, a: orc(name, a) if (with_oracle and name in wanted) else {})
    prep.subprocess = types.SimpleNamespace(run=lambda *a, **k: None)   # module-local stub; the real subprocess module is untouched
    prep.finish = lambda *a, **k: None
    argv = sys.argv
    sys.argv = ['prepare.py', '--generated-dir', str(generated_dir), '--bindings', str(bindings), '--output', str(output),
                '--power-profile', 'C', '--vtcm-bytes', '8388608', '--sdk', '/unused', '--ndk', '/unused', '--tools', '/unused',
                '--vendor-lib', '/unused', '--arch', 'v81']
    try:
        prep.main()
    finally:
        sys.argv = argv
    return prep


def fp64_check(actual, ref):
    actual = np.asarray(actual).astype(np.float64)
    err = np.abs(actual - ref)
    bound = ATOL + RTOL * np.abs(ref)
    nonfinite = int(np.count_nonzero(~np.isfinite(actual)))
    ratio = float(np.nanmax(err / bound)) if actual.size and nonfinite < actual.size else float('inf')
    return dict(pass_fp64=bool(nonfinite == 0 and ratio <= 1.0), max_err_over_bound=ratio,
                max_abs_err=float(np.nanmax(err)) if nonfinite < actual.size else float('nan'), nonfinite=nonfinite, n=int(actual.size))


def ggml_dims(c):
    s = c['shape']
    if c['op'] == 'gemm_prefill': return [s['M'], s['N'], s['K']]
    if c['op'] == 'gemm_decode': return [1, s['N'], s['K']]
    if c['op'] == 'fa_prefill': return [s['S'], s['S'], s['H'], s['KVH'], s['D']]
    if c['op'] == 'fa_decode': return [s['KV'], 1, s['H'], s['KVH'], s['D']]
    return [s['T'], s['HK'], s['HV'], s['D']]


def ggml_views(c, raw):
    """ggml output layout -> the generated entry's layout (see probes/ggml-native-prefill/tools/compare.py)."""
    f = np.frombuffer(raw, dtype=np.float32)
    s, op = c['shape'], c['op']
    if op == 'gemm_prefill': return {'Y': f.reshape(s['M'], s['N'])}
    if op == 'gemm_decode': return {'Y': f.reshape(s['N'])}
    if op == 'fa_prefill': return {'output': f.reshape(s['S'], s['H'], s['D']).transpose(1, 0, 2)}
    if op == 'fa_decode': return {'output': f.reshape(s['H'], s['D'])}
    t, hv, d = s['T'], s['HV'], s['D']
    assert f.size == t * hv * d + hv * d * d
    attn, st = f[:t * hv * d], f[t * hv * d:].reshape(hv, d, d)
    if op == 'gdn_prefill': return {'output': attn.reshape(t, hv, d), 'S1': st}
    return {'output': attn.reshape(hv, 1, d), 'S1': st.transpose(0, 2, 1)}


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None
