"""dev-ggml-latest-baseline-20261210: input lists and device plans (dev host).

Shapes = the paper sweeps: core ops from tileweave/heldout/qfp_full/matrix.json (one ggml run per unique
(op, shape), same as the 12-08 sweep / 12-09 rerun: gemm_prefill G0-G16, gemm_decode GD0-GD8, fa_prefill FA0-FA7, FA9,
fa_decode FD0-FD12, gdn_prefill GDN0-GDN4, gdn_decode GDND0-GDND2); newops from qfp_full/newops/noplan.py (KDA 10,
Mamba2 22, DSA 18).
Variants: N = new ggml (llama.cpp 03ab4fa02, ggml_op_bench), O = old ggml (5aeac37a3; core ops with the unchanged 12-09
driver ggml_native_op_shapes, KDA with ggml_op_bench -DGGML_OLD_API).  gemm_prefill: T = tiled column (W in a
WEIGHTS-usage buffer), W = plain column (--w-plain).
Per block: push inputs, clock gate (the first variant's timing process under the concurrent clock poll, not used in
the medians), 3 rounds x every variant (order rotated per round; each process = warmup 3 + 20 samples), drop inputs.
usage: python3 plan.py <outdir>       writes inputs-<ses>.txt and plan-<ses>.txt for ses in gemm attn newops corr
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = json.loads((HERE.parent / 'qfp_full/matrix.json').read_text())
CFG = {c['id']: c for c in M['configs']}

GEMM_P = [f'G{i}' for i in range(17)]
GEMM_D = [f'GD{i}' for i in range(9)]
FA_P = ['FA0', 'FA1', 'FA2', 'FA3', 'FA4', 'FA5', 'FA6', 'FA7', 'FA9']
FA_D = [f'FD{i}' for i in range(13)]
GDN_P = [f'GDN{i}' for i in range(5)]
GDN_D = ['GDND0', 'GDND1', 'GDND2']
KDA = [('T256_H32', 256, 32), ('T512_H32', 512, 32), ('T960_H32', 960, 32), ('T1024_H32', 1024, 32), ('T2048_H32', 2048, 32),
       ('T4096_H32', 4096, 32), ('T1024_H16', 1024, 16), ('T1024_H64', 1024, 64), ('T64_H32', 64, 32), ('T192_H32', 192, 32)]
SSD = [(f'T{t}_H{h}_G1', t, h, 1) for h in (32, 64, 80) for t in (256, 512, 1024, 2048, 4096)] + \
      [(f'T{t}_H48_G1', t, 48, 1) for t in (192, 960, 1024, 2048, 4096)] + [('T64_H48_G1', 64, 48, 1), ('T256_H112_G8', 256, 112, 8)]
DSA = ['T960_S4096_H64_D128', 'T960_S960_H64_D128', 'T960_S4096_H32_D128', 'T64_S96_H64_D128', 'T7_S32_H32_D64',
       'T33_S160_H96_D192', 'T64_S320_H64_D128', 'T64_S512_H64_D128',
       'T128_S1024_H64_D128', 'T128_S4096_H64_D128', 'T128_S8192_H64_D128', 'T512_S2048_H64_D128', 'T512_S4096_H64_D128',
       'T512_S8192_H64_D128', 'T960_S1024_H64_D128', 'T960_S2048_H64_D128', 'T960_S8192_H64_D128']
# anchors: same session, old ggml
ANCHOR = {'G4', 'G7', 'GD6', 'FA2', 'FA4', 'FD1', 'FD4', 'GDN2', 'GDND0', 'kda:T960_H32'}


def core_dims(c):
    s = c['shape']; op = c['op']
    if op == 'gemm_prefill': return f"{s['M']},{s['N']},{s['K']}"
    if op == 'gemm_decode': return f"1,{s['N']},{s['K']}"
    if op == 'fa_prefill': return f"{s['S']},{s['S']},{s['H']},{s['KVH']},{s['D']}"
    if op == 'fa_decode': return f"{s['KV']},1,{s['H']},{s['KVH']},{s['D']}"
    return f"{s['T']},{s['HK']},{s['HV']},{s['D']}"


def dsa_dims(d):
    v = {k[0]: int(k[1:]) for k in d.split('_')}
    return f"{v['T']},{v['S']},{v['H']},{v['D']}"


def block(lines, inputs, cid, op, dims, kind, variants, ms=8000):
    """variants: list of (tag, pkg, exe, extra)"""
    name = f'{cid}-{kind}'
    inputs.append(f'{name} {op} {dims} {kind}')
    lines.append(f'push {name}')
    g = variants[0]
    lines.append(f'gate {ms} g-{cid}-{g[0]} {g[1]} {g[2]} {op} {name} {dims} {g[3]}'.rstrip())
    tags = [v[0] for v in variants]
    for r in (1, 2, 3):
        order = tags if r == 1 else tags[::-1] if r == 2 else tags[1:] + tags[:1]
        for t in order:
            v = next(x for x in variants if x[0] == t)
            lines.append(f't r{r}-{cid}-{t} {v[1]} {v[2]} {op} {name} {dims} {v[3]}'.rstrip())
    lines.append(f'drop {name}')


NEW = ('N', 'new', 'ggml_op_bench', '')
OLD = ('O', 'old', 'ggml_native_op_shapes', '')


def gemm():
    L, I = [], []
    for cid in GEMM_P:
        c = CFG[cid]
        v = [('NT', 'new', 'ggml_op_bench', ''), ('NW', 'new', 'ggml_op_bench', '--w-plain')]
        if cid in ANCHOR:
            v += [('OT', 'old', 'ggml_native_op_shapes', ''), ('OW', 'old', 'ggml_native_op_shapes', '--w-plain')]
        block(L, I, cid, 'gemm_prefill', core_dims(c), 'small', v)
    for cid in GEMM_D:
        c = CFG[cid]
        v = [('NT',) + NEW[1:]] + ([('OT',) + OLD[1:]] if cid in ANCHOR else [])
        block(L, I, cid, 'gemm_decode', core_dims(c), 'small', v)
    return L, I


def attn():
    L, I = [], []
    for ids, op in ((FA_P, 'fa_prefill'), (FA_D, 'fa_decode'), (GDN_P, 'gdn_prefill'), (GDN_D, 'gdn_decode')):
        for cid in ids:
            c = CFG[cid]
            v = [NEW] + ([OLD] if cid in ANCHOR else [])
            block(L, I, cid, op, core_dims(c), 'small', v, ms=12000 if cid in ('FA4', 'FA5') else 8000)
    return L, I


def newops():
    L, I = [], []
    for d, t, h in KDA:
        v = [NEW] + ([('O', 'old', 'ggml_op_bench', '')] if f'kda:{d}' in ANCHOR else [])
        block(L, I, f'kda_{d}', 'kda', f'{t},{h},128', 'kimi', v, ms=15000 if t >= 2048 or h >= 64 else 8000)
    for d, t, h, g in SSD:
        block(L, I, f'ssd_{d}', 'ssd', f'{t},{h},{g},64,128', 'real', [NEW], ms=10000 if t >= 2048 else 8000)
    for d in DSA:
        block(L, I, f'dsa_{d}', 'dsa', dsa_dims(d), 'synth', [NEW])
    # old ggml: support probe only (no timing)
    I.append('ssd_T960_H48_G1-real ssd 960,48,1,64,128 real')   # already listed; dedup in mkinputs
    L += ['push ssd_T960_H48_G1-real', 'u u-old-ssd old ggml_op_bench ssd ssd_T960_H48_G1-real 960,48,1,64,128', 'drop ssd_T960_H48_G1-real',
          'push dsa_T960_S4096_H64_D128-synth', 'u u-old-dsa old ggml_op_bench dsa dsa_T960_S4096_H64_D128-synth 960,4096,64,128',
          'drop dsa_T960_S4096_H64_D128-synth']
    return L, I


CORR = [  # (cid, op, dims, kinds, variants)
    ('G7', 'gemm_prefill', None, ('real', 'outl'), ('', '--w-plain')),
    ('GD6', 'gemm_decode', None, ('real', 'outl'), ('',)),
    ('FA2', 'fa_prefill', None, ('n1_inf', 'spike_inf', 'n1_zero'), ('',)),
    ('FA4', 'fa_prefill', None, ('n1_inf',), ('',)),
    ('FD1', 'fa_decode', None, ('n1_inf', 'spike_inf', 'xmid'), ('',)),
    ('FD4', 'fa_decode', None, ('n1_inf', 'spike_inf'), ('',)),
    ('FD8', 'fa_decode', None, ('spike_inf',), ('',)),
    ('GDN2', 'gdn_prefill', None, ('bn', 'cn'), ('',)),
    ('GDND0', 'gdn_decode', None, ('bn', 'cn'), ('',)),
    ('kda_T960_H32', 'kda', '960,32,128', ('kimi', 'kimi_v8', 'stress'), ('',)),
    ('ssd_T960_H48_G1', 'ssd', '960,48,1,64,128', ('real', 'real_x8', 'dt_big'), ('',)),
    ('dsa_T960_S4096_H64_D128', 'dsa', '960,4096,64,128', ('synth', 'masked_rows', 'mask_finite'), ('',)),
]


def corr():
    L, I = [], []
    for cid, op, dims, kinds, vs in CORR:
        dims = dims or core_dims(CFG[cid])
        for k in kinds:
            name = f'{cid}-{k}'
            I.append(f'{name} {op} {dims} {k}')
            L.append(f'push {name}')
            for x in vs:
                tag = f'c-{name}' + ('-W' if x else '')
                L.append(f'c {tag} new ggml_op_bench {op} {name} {dims} {k} {x}'.rstrip())
            L.append(f'drop {name}')
    return L, I


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for ses, fn in (('gemm', gemm), ('attn', attn), ('newops', newops), ('corr', corr)):
        L, I = fn()
        seen = []
        for x in I:
            if x not in seen:
                seen.append(x)
        L.append('endgate')
        (out / f'plan-{ses}.txt').write_text('\n'.join(L) + '\n')
        (out / f'inputs-{ses}.txt').write_text('\n'.join(seen) + '\n')
        print(ses, 'plan lines', len(L), 'timing processes', sum(l.startswith(('t ', 'gate ')) for l in L),
              'correctness', sum(l.startswith('c ') for l in L), 'inputs', len(seen))
