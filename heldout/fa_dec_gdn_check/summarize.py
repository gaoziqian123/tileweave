"""Summary + three-way table from session result.json files and the host gate (dev host).
usage: python summarize.py <results dir> <session id> [...]"""
import json
import sys
from pathlib import Path

import ref as R

FA_SECONDARY = {'n3_inf', 'n3_zero'}     # host gate: a correct FP16 path already fails a few elements
GDN_SECONDARY = {'cz', 'cn'}            # host gate: fp16 gamma of the fast-decay scan fails a few dozen elements


def cell(x, o='output'):
    if x is None:
        return '-'
    if 'status' in x:
        return x['status']
    if o not in x:
        return x.get('status', '?')
    c = x[o]
    return f"{c['fail']:5d} {c['fail_frac']*100:5.1f}% {c['rms_rel']:.1e}" + ('' if not c['nonfinite'] else f" nf{c['nonfinite']}")


def main(rdir, *ses):
    rdir = Path(rdir)
    res = {}
    for s in ses:
        res.update(json.loads((rdir / 'sessions' / s / 'result.json').read_text()))
    gate = {}
    for op in ('fa', 'gdn'):
        for r in json.loads((rdir / f'host/host-gate-{op}.json').read_text()):
            gate[(op, r['len'], r['kind'], r['role'])] = r
    lines, summ = [], dict(fa_decode=[], gdn_prefill=[])
    lines.append('FA decode (fa_decode, Q 32x128, K/V 8xKVx128, GQA 4).  cell = failing elements (count, % of n) over atol 0.002 + rtol 0.02 vs FP64 oracle, rms relative error; emu = failing elements of the host FP16 emulation')
    lines.append('gate: P = primary (host FP16 emulation passes), S = secondary (emulation already fails), C = control (prepare.py small input)')
    hdr = f"{'KV':>5} {'kind':10} gate | {'gen static':>22} | {'gen dynamic':>22} | {'self':>22} | {'ggml':>22} | gen_s=self gen_d=gen_s | emu"
    lines.append(hdr); lines.append('-' * len(hdr))
    for kv in (64, 192, 256, 257, 300, 320, 640, 960, 1024):
        for kind in R.FA_KINDS:
            s = res.get(f's{kv}-fa_decode-{kind}'); d = res.get(f'd{kv}-fa_decode-{kind}')
            if not s and not d:
                continue
            g = gate[('fa', kv, kind, 'output')]
            gt = 'C' if kind == 'small' else ('S' if kind in FA_SECONDARY else 'P')
            bw = s.get('gen_vs_self_bitwise', {}).get('output') if s else None
            ds = None
            if s and d and 'output' in s['gen'] and 'output' in d['gen']:
                ds = s['gen']['output']['output_sha256'] == d['gen']['output']['output_sha256']
            lines.append(f"{kv:5d} {kind:10} {gt:4} | {cell(s and s['gen']):>22} | {cell(d and d['gen']):>22} | {cell(s and s['self']):>22} | "
                         f"{cell(s and s.get('ggml')):>22} | {str(bw):>9} {str(ds):>9} | {g['fail']:4d}")
            summ['fa_decode'].append(dict(KV=kv, kind=kind, gate=gt, emulation=dict(fail=g['fail'], rms_rel=g['rms_rel'], max_ratio=g['max_ratio']),
                                          gen_static=s and s['gen'], gen_dynamic=d and d['gen'], self=s and s['self'], ggml=s and s.get('ggml'),
                                          gen_static_vs_self_bitwise=bw, gen_dynamic_vs_static_bitwise=ds,
                                          inputs_match=all(x['inputs_match_mkreq'] for x in (s, d) if x)))
    lines.append('')
    lines.append('GDN prefill (gdn_prefill, Q/K 16 heads, V 32 heads, D 128, chunk 64).  O = output, S1 = final state')
    hdr = f"{'T':>5} {'kind':6} gate | {'gen O':>22} | {'gen S1':>22} | {'self O':>22} | {'self S1':>22} | {'ggml O':>22} | {'ggml S1':>22} | gen=self O/S1 | emu O/S1"
    lines.append(hdr); lines.append('-' * len(hdr))
    for T in (64, 192, 256, 320, 960):
        for kind in R.GDN_KINDS:
            s = res.get(f's{T}-gdn_prefill-{kind}')
            if not s:
                continue
            go, gs = gate[('gdn', T, kind, 'output')], gate[('gdn', T, kind, 'S1')]
            gt = 'C' if kind == 'small' else ('S' if kind in GDN_SECONDARY else 'P')
            bw = s.get('gen_vs_self_bitwise') or {}
            lines.append(f"{T:5d} {kind:6} {gt:4} | {cell(s['gen']):>22} | {cell(s['gen'], 'S1'):>22} | {cell(s['self']):>22} | {cell(s['self'], 'S1'):>22} | "
                         f"{cell(s.get('ggml')):>22} | {cell(s.get('ggml'), 'S1'):>22} | {str(bw.get('output')):>5}/{str(bw.get('S1')):5} | "
                         f"{go['fail']}/{gs['fail']}")
            summ['gdn_prefill'].append(dict(T=T, kind=kind, gate=gt, emulation=dict(output=dict(fail=go['fail'], rms_rel=go['rms_rel']), S1=dict(fail=gs['fail'], rms_rel=gs['rms_rel'])),
                                            gen=s['gen'], self=s['self'], ggml=s.get('ggml'), gen_vs_self_bitwise=bw, inputs_match=s['inputs_match_mkreq']))
    if (rdir / 'sessions/r2/result.json').exists():
        r2 = json.loads((rdir / 'sessions/r2/result.json').read_text())
        g2 = {(r['len'], r['kind']): r for r in json.loads((rdir / 'host/host-gate-fa-r2.json').read_text())}
        lines.append('')
        lines.append('FA decode round 2 (targeted): q = 8 e0, keys on e0 so that x_j = (s_j - max) * log2e has a chosen fractional part;')
        lines.append('xsafe: frac(x) in [0,0.12] U [0.88,1);  xmid: frac(x) in [0.40,0.60];  n1_inf: repeat of round 1 (same inputs)')
        hdr = f"{'KV':>5} {'kind':10} | {'gen static':>22} | {'gen dynamic':>22} | {'self':>22} | {'ggml':>22} | gen_s=self gen_d=gen_s | emu"
        lines.append(hdr); lines.append('-' * len(hdr))
        summ['fa_decode_round2'] = []
        for kv in (64, 257, 960):
            for kind in ('xsafe', 'xmid', 'n1_inf'):
                s = r2.get(f's{kv}-fa_decode-{kind}'); d = r2.get(f'd{kv}-fa_decode-{kind}')
                bw = s.get('gen_vs_self_bitwise', {}).get('output') if s else None
                ds = (s['gen']['output']['output_sha256'] == d['gen']['output']['output_sha256']) if (s and d) else None
                e = g2.get((kv, kind))
                lines.append(f"{kv:5d} {kind:10} | {cell(s and s['gen']):>22} | {cell(d and d['gen']):>22} | {cell(s and s['self']):>22} | "
                             f"{cell(s and s.get('ggml')):>22} | {str(bw):>9} {str(ds):>9} | " + (f"{e['fail']:4d}" if e else '(r1)'))
                summ['fa_decode_round2'].append(dict(KV=kv, kind=kind, gen_static=s and s['gen'], gen_dynamic=d and d['gen'], self=s and s['self'],
                                                     ggml=s and s.get('ggml'), gen_static_vs_self_bitwise=bw, gen_dynamic_vs_static_bitwise=ds))
    (rdir / 'table.txt').write_text('\n'.join(lines) + '\n')
    (rdir / 'rows.json').write_text(json.dumps(summ, indent=1) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(*sys.argv[1:])
