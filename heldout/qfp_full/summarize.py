"""dev-qfp-fix-full-rerun-20261210 summary of the core sessions (dev host).

usage: python3 summarize.py <results dir R>      reads R/core/sessions/*/result.json, R/core/host-gate/gate.json,
                                                  writes R/core/correctness-core.json, R/core/correctness-table-core.txt,
                                                  R/core/perf-core.json, R/core/perf-table-core.txt
Gate class per row: host gate (ref.emulate FP16-path emulation passes the FP64 criterion and the zero-output pass fraction
< 5 %) -> PRIMARY; emulation fails -> SECONDARY; emulation passes, zero-pass >= 5 % -> CONTROL.
"""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1])
C = R / 'core'
gate = json.loads((C / 'host-gate/gate.json').read_text())
matrix = json.loads((Path(__file__).resolve().parent / 'matrix.json').read_text())
cfg = {c['id']: c for c in matrix['configs']}


def gkey(c, kind):
    k = dict(op=c['op'], shape=c['shape'], kind=kind)
    if c['op'] == 'fa_prefill':
        k['BC'] = c['tiles']['BC'] if c.get('tiles') else None
    return json.dumps(k, sort_keys=True)


runs, perf, sessions = {}, {}, {}
for f in sorted((C / 'sessions').glob('*/result.json')):
    r = json.loads(f.read_text())
    sessions[f.parent.name] = dict(marker=r.get('marker'), clock_gates=r.get('clock_gates'), clock_stops=r.get('clock_stops'),
                                   hangs=r.get('hangs'), cleanup=r.get('cleanup'), missing_runs=r.get('missing_runs'),
                                   planned_runs=r.get('planned_runs'), mismatch=r.get('mismatch'), lock=r.get('lock'))
    for n, x in r.get('runs', {}).items():
        x['session'] = f.parent.name
        runs[n] = x
    for cid, x in r.get('perf', {}).items():
        x['session'] = f.parent.name
        perf[cid] = x


def outs(x):
    return [o for o in ('Y', 'output', 'S1') if o in x]


def frac(b):
    if not isinstance(b, dict) or 'status' in b:
        return (b or {}).get('status', '-') if isinstance(b, dict) else '-'
    os_ = outs(b)
    if not os_:
        return 'PASS' if b.get('pass') else 'FAIL'
    return '/'.join('%.2e' % b[o]['fail_frac'] if b[o]['fail'] else '0' for o in os_)


def rms(b):
    if not isinstance(b, dict) or 'status' in b or not outs(b):
        return '-'
    return '/'.join('%.1e' % b[o]['rms_rel'] for o in outs(b))


rows, fails = [], []
for n, x in sorted(runs.items(), key=lambda kv: (kv[1].get('entry', ''), kv[0])):
    if 'error' in x:
        rows.append(dict(name=n, error=x['error'])); fails.append(dict(name=n, why='check error ' + x['error'])); continue
    c = cfg[x['cid']]
    g = gate.get(gkey(c, x['kind']), {})
    cls = g.get('cls', '?')
    br = x['branches']
    row = dict(name=n, op=('gemm_prefill_packed' if x['type'] == 'gp' else x['entry']), cid=x['cid'], shape=x['shape'], kind=x['kind'], cls=cls,
               zero_pass=x.get('zero_pass_frac'), host_emulation_pass=g.get('emulation_pass'), session=x['session'],
               gen=br.get('gen', br.get('gpA')), genO=br.get('genO'), self=br.get('self'), ggml=br.get('ggml'), pack=br.get('gpPK'),
               gen_eq_self=x.get('gen_vs_self_bitwise'), gen_eq_genO=x.get('gen_vs_genO_bitwise'),
               gen_vs_self_max_abs=x.get('gen_vs_self_max_abs'), inputs_match=x.get('inputs_match_mkreq', x.get('inputs_match_mkgp')),
               small_request_equals_generator=x.get('small_request_equals_generator'))
    rows.append(row)
    passes = lambda b: isinstance(b, dict) and b.get('pass') is True
    if not passes(row['gen']):
        fails.append(dict(name=n, cls=cls, branch='gen(final config)', detail=frac(row['gen'])))
    if row['self'] is not None and not passes(row['self']):
        fails.append(dict(name=n, cls=cls, branch='self', detail=frac(row['self'])))
    if row['genO'] is not None and not passes(row['genO']):
        fails.append(dict(name=n, cls=cls, branch='gen(OLD policy)', detail=frac(row['genO'])))
    if row['ggml'] is not None and not passes(row['ggml']):
        fails.append(dict(name=n, cls=cls, branch='ggml', detail=frac(row['ggml'])))
    if row['pack'] is not None and not passes(row['pack']):
        fails.append(dict(name=n, cls=cls, branch='pack_weight', detail='packed bits differ'))
    for b in ('gen', 'genO', 'self'):
        v = row[b]
        if isinstance(v, dict) and (v.get('canary_bad') or v.get('inputs_unchanged') is False):
            fails.append(dict(name=n, branch=b, detail=f"canary_bad {v.get('canary_bad')} inputs_unchanged {v.get('inputs_unchanged')}"))
    if row['inputs_match'] is False or row['small_request_equals_generator'] is False:
        fails.append(dict(name=n, detail='input reconstruction mismatch'))
(C / 'correctness-core.json').write_text(json.dumps(dict(sessions=sessions, rows=rows, failing=fails), indent=1, default=str) + '\n')

hdr = f"{'kernel':20} {'cfg':10} {'shape':28} {'input':11} {'class':9} {'zero_pass':>9}  {'gen fail':>17} {'gen rms':>15} {'self fail':>17} {'ggml fail':>17} {'genOLD fail':>17}  gen==self gen==genOLD"
lines = ['dev-qfp-fix-full-rerun-20261210 core correctness (开发期结果，未经审计). fail = failing-element fraction (outputs Y | output | output/S1),',
         'criterion |err| <= 0.002 + 0.02|ref| vs FP64 oracle; class from the host gate (FP16-path emulation + zero-pass < 5 %).', hdr]
for r in rows:
    if 'error' in r:
        lines.append(f"{r['name']} CHECK ERROR {r['error']}"); continue
    sh = ','.join(f'{k}{v}' for k, v in r['shape'].items())
    lines.append(f"{r['op']:20} {r['cid']:10} {sh:28} {r['kind']:11} {r['cls']:9} {r['zero_pass']:9.4f}  {frac(r['gen']):>17} {rms(r['gen']):>15} "
                 f"{frac(r['self']) if r['self'] is not None else 'n/a':>17} {frac(r['ggml']) if r['ggml'] is not None else '-':>17} "
                 f"{frac(r['genO']) if r['genO'] is not None else '-':>17}  {str(r['gen_eq_self']):9} {str(r['gen_eq_genO'])}"
                 + (f"  pack:{'PASS' if r['pack'].get('pass') else 'FAIL'}" if r['pack'] else ''))
(C / 'correctness-table-core.txt').write_text('\n'.join(lines) + '\n')

# ---- perf
pl = ['dev-qfp-fix-full-rerun-20261210 core performance (开发期结果，未经审计). us = median of 3 process medians (20 samples each, warmup 3); min = min sample.',
      'gen = generated, FINAL configuration (frozen generated_policy.cmake + -mllvm -disable-handle-qfp on fa_prefill / fa_decode only; pkg-N = pkg-F);'
      'genOLD = generated, OLD configuration (frozen policy for every entry), same session; self = hand-written baseline (compiler_run ab, pkg-N);',
      'ggml = upstream ggml-hexagon (gemm_prefill: tiled weights; GW plain W); A / PK = gemm_prefill_packed / gemm_pack_weight probe.',
      f"{'cfg':10} {'kernel':12} {'shape':28} {'gen us':>9} {'min':>8} {'genOLD us':>9} {'min':>8} {'new/old':>8} {'self us':>9} {'ggml us':>9} {'ggml/gen':>8} {'self/gen':>8}  extra"]
pj = {}
for cid, x in sorted(perf.items(), key=lambda kv: (kv[1]['op'], kv[0])):
    v = x['variants']
    g = lambda k, f='median_of_medians_us': (v.get(k) or {}).get(f)
    gen, old, slf, gg = g('gen'), g('genO'), g('self') if x['self'] else None, g('G')
    d = dict(op=x['op'], shape=cfg[cid]['shape'], gen_us=gen, gen_min_us=g('gen', 'min_us'), genO_us=old, genO_min_us=g('genO', 'min_us'),
             new_over_old=(gen / old) if gen and old else None, self_us=slf, ggml_us=gg, ggml_over_gen=(gg / gen) if gg and gen else None,
             self_over_gen=(slf / gen) if slf and gen else None, GW_us=g('GW'), A_us=g('A'), PK_us=g('PK'), self_in_O_us=g('self_inO'),
             process_medians={k: (v[k] or {}).get('process_medians_us') for k in v}, session=x['session'])
    pj[cid] = d
    f = lambda z, p='%.1f': (p % z) if z is not None else '-'
    sh = ','.join(f'{k}{w}' for k, w in cfg[cid]['shape'].items())
    ex = ' '.join(f'{k}={f(d[k + "_us"])}' for k in ('GW', 'A', 'PK') if d[k + '_us'] is not None)
    pl.append(f"{cid:10} {x['op']:12} {sh:28} {f(gen):>9} {f(d['gen_min_us'], '%.0f'):>8} {f(old):>9} {f(d['genO_min_us'], '%.0f'):>8} {f(d['new_over_old'], '%.4f'):>8} "
              f"{f(slf):>9} {f(gg):>9} {f(d['ggml_over_gen'], '%.3f'):>8} {f(d['self_over_gen'], '%.3f'):>8}  {ex}")
(C / 'perf-core.json').write_text(json.dumps(pj, indent=1) + '\n')
(C / 'perf-table-core.txt').write_text('\n'.join(pl) + '\n')
print(len(rows), 'rows,', len(fails), 'failing entries;', len(pj), 'perf configs; sessions', {k: v['marker'] for k, v in sessions.items()})
