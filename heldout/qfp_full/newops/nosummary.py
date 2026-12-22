"""dev-qfp-fix-full-rerun-20261210 newops summary (dev host).
usage: python3 nosummary.py <results dir R>   reads R/newops/sessions/<ses>/{res/*.json,logs/*.stdout,logs/driver.log}
writes R/newops/correctness-newops.json, correctness-table-newops.txt, perf-newops.json, perf-table-newops.txt
Class per input: PRIMARY = frozen gate input (the frozen ref/self freeze lists it as a gate case or it is a scaled copy of
one) and zero-output pass fraction < 5 %; SECONDARY = frozen known-limit input (Mamba2 bc_large / s0_big / cancel and its
x8 copy; DSA q_x16 / q_x4096); CONTROL = gate input with zero-pass >= 5 %.  (No FP16-path emulation for these ops; the
frozen ref / self classification stands in for it.)
"""
import json
import re
import statistics
import sys
from pathlib import Path

R = Path(sys.argv[1]) / 'newops'
LIMIT = {'ssd': {'bc_large', 's0_big', 'cancel', 'cancel_x8'}, 'dsa': {'q_x16', 'q_x4096'}, 'kda': set()}
OUTS = {'kda': ('O', 'S1'), 'ssd': ('y', 'S1'), 'dsa': ('res',)}
rows, fails, perf, ses_info = [], [], {}, {}
for S in sorted((R / 'sessions').glob('*')):
    ses = S.name
    drv = (S / 'logs/driver.log').read_text() if (S / 'logs/driver.log').exists() else ''
    ses_info[ses] = dict(marker=(S / 'device.done').read_text().strip() if (S / 'device.done').exists() else 'NO_MARKER',
                         clock_gates=re.findall(r'clock gate [^\n]*', drv), clock_stops=re.findall(r'CLOCK NOT[^\n]*', drv),
                         hangs=re.findall(r'HANG[^\n]*', drv), lock=re.findall(r'lock [A-Z][^\n]*', drv),
                         cleanup=re.findall(r'device dir removed[^\n]*', drv), mismatch=re.findall(r'[^\n]*MISMATCH[^\n]*', drv))
    plan = (S / 'plan.txt').read_text().splitlines() if (S / 'plan.txt').exists() else []
    planned = [l.split()[4] for l in plan if l.startswith('chk ')]
    got = set()
    for f in sorted((S / 'res').glob('*.json')):
        x = json.loads(f.read_text()); got.add(f.stem)
        op = x['op']
        cls = 'SECONDARY' if x['kind'] in LIMIT[op] else ('PRIMARY' if x['zero_pass_frac'] < 0.05 else 'CONTROL')
        row = dict(session=ses, op=op, shape=x['shape'], kind=x['kind'], cls=cls, zero_pass=x['zero_pass_frac'],
                   inputs_match_device_file=x['inputs_match_device_file'], entries={}, bitwise=x['bitwise'])
        for e, v in x['entries'].items():
            row['entries'][e] = dict(pass_=v['pass'], **{o: ({k: v[o].get(k) for k in ('fail', 'fail_frac', 'nonfinite', 'rms_rel', 'max_ratio', 'output_sha256', 'status')}) for o in OUTS[op]})
            if not v['pass']:
                fails.append(dict(session=ses, op=op, shape=x['shape'], kind=x['kind'], cls=cls, entry=e,
                                  detail={o: v[o].get('fail', v[o].get('status')) for o in OUTS[op]}))
        if not x['inputs_match_device_file']:
            fails.append(dict(session=ses, op=op, shape=x['shape'], kind=x['kind'], detail='device input file != regenerated input'))
        rows.append(row)
    for n in planned:
        if n not in got:
            fails.append(dict(session=ses, name=n, detail='NO RESULT (check missing)'))
    # perf: prun lines r{r}-{shape}-{tag}
    seen = {}
    for l in plan:
        if not l.startswith('prun '):
            continue
        n = l.split()[1]
        m = re.match(r'r(\d)-(.+)-(G|GO|S|H)$', n)
        r, shape, tag = int(m.group(1)), m.group(2), m.group(3)
        f = S / 'logs' / f'{n}.stdout'
        t = f.read_text(errors='replace') if f.exists() else ''
        sm = [float(v) for v in re.findall(r'^SAMPLE .*dsp_us=([\d.]+)', t, re.M)]
        b = re.search(r'BENCH (?:entry|variant)=\S+ median_us=([\d.]+) min_us=([\d.]+)', t)
        ck = re.search(r'CHECK [^\n]*', t)
        ex = re.search(r'EXIT=(\d+)', t)
        osh = sorted(set(re.findall(r'OUTSHA (\w+)\s+\S+\.(?:O|S1|y|res)\.f32', t)))
        seen[(shape, tag)] = seen.get((shape, tag), 0) + 1   # DSA: the frozen and sweep sets share T960_S4096_H64_D128
        key = f'{ses}:{shape}' + ('#2' if seen[(shape, tag)] > 3 else '')
        p = perf.setdefault(key, dict(op=ses, shape=shape + ('#2' if seen[(shape, tag)] > 3 else ''), procs={}))
        p['procs'].setdefault(tag, []).append(dict(run=n, exit=int(ex.group(1)) if ex else None, median=float(b.group(1)) if b else None,
                                                   min=float(b.group(2)) if b else None, n_samples=len(sm), check=ck.group(0) if ck else None,
                                                   out_sha=osh))
for k, p in perf.items():
    p['value'] = {}
    for tag, procs in p['procs'].items():
        good = [q for q in procs if q['median'] is not None and q['exit'] == 0]
        p['value'][tag] = dict(median_of_medians_us=statistics.median(q['median'] for q in good) if len(good) == 3 else None,
                               min_us=min(q['min'] for q in good) if good else None, n_good=len(good),
                               process_medians=[q['median'] for q in procs])
(R / 'correctness-newops.json').write_text(json.dumps(dict(sessions=ses_info, rows=rows, failing=fails), indent=1) + '\n')
(R / 'perf-newops.json').write_text(json.dumps(perf, indent=1) + '\n')
L = ['dev-qfp-fix-full-rerun-20261210 newops correctness (开发期结果，未经审计). fail = failing elements per output; criterion |err| <= 0.002 + 0.02|ref| vs frozen FP64 oracle',
     'entries: gen = generated built with -mllvm -disable-handle-qfp (NEW flag; NOT the final config for KDA/Mamba2/DSA, whose final config = OLD flag = frozen policy), genO = generated (OLD flag), self = frozen self kernel, hvx = ggml HVX port (frozen ref binary). bitwise = differing elements.',
     f"{'op':4} {'shape':22} {'input':12} {'class':9} {'zero_pass':>9}  {'gen':>14} {'gen rms':>16} {'self':>14} {'hvx':>14} {'genOLD':>14}  bitwise gen==self / gen==genOLD"]
fmt = lambda e, op: '-' if e is None else ('PASS' if e['pass_'] else '/'.join(str(e[o]['fail'] if e[o]['fail'] is not None else e[o]['status']) for o in OUTS[op]))
for r in rows:
    en = r['entries']
    bw = lambda a, b: '/'.join(str(v) for v in r['bitwise'].get(f'{a}=={b}', {}).values()) or '-'
    rm = '/'.join('%.1e' % en['gen'][o]['rms_rel'] for o in OUTS[r['op']] if en.get('gen') and en['gen'][o].get('rms_rel') is not None) or '-'
    L.append(f"{r['op']:4} {r['shape']:22} {r['kind']:12} {r['cls']:9} {r['zero_pass']:9.4f}  {fmt(en.get('gen'), r['op']):>14} {rm:>16} "
             f"{fmt(en.get('self'), r['op']):>14} {fmt(en.get('hvx'), r['op']):>14} {fmt(en.get('genO'), r['op']):>14}  {bw('gen', 'self')} / {bw('gen', 'genO')}")
(R / 'correctness-table-newops.txt').write_text('\n'.join(L) + '\n')
P = ['dev-qfp-fix-full-rerun-20261210 newops performance (开发期结果，未经审计). us = median of 3 process medians (warmup 3 + 20 samples); W6; standard inputs (KDA kimi, Mamba2 real, DSA synth)',
     f"{'op':4} {'shape':22} {'gen us':>9} {'min':>8} {'genOLD us':>9} {'min':>8} {'new/old':>8} {'self us':>9} {'hvx us':>9} {'self/gen':>8} {'hvx/gen':>8}"]
for k, p in sorted(perf.items()):
    v = p['value']; g = lambda t, f='median_of_medians_us': (v.get(t) or {}).get(f)
    f = lambda z, q='%.1f': (q % z) if z is not None else '-'
    gen, old, s, h = g('G'), g('GO'), g('S'), g('H')
    p['new_over_old'] = gen / old if gen and old else None
    P.append(f"{p['op']:4} {p['shape']:22} {f(gen):>9} {f(g('G', 'min_us'), '%.0f'):>8} {f(old):>9} {f(g('GO', 'min_us'), '%.0f'):>8} {f(p['new_over_old'], '%.4f'):>8} "
             f"{f(s):>9} {f(h):>9} {f(s / gen if s and gen else None, '%.3f'):>8} {f(h / gen if h and gen else None, '%.3f'):>8}")
(R / 'perf-newops.json').write_text(json.dumps(perf, indent=1) + '\n')
(R / 'perf-table-newops.txt').write_text('\n'.join(P) + '\n')
print(len(rows), 'rows', len(fails), 'failing', len(perf), 'perf shapes', {k: v['marker'] for k, v in ses_info.items()})
