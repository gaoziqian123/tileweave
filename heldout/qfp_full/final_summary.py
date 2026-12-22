"""dev-qfp-fix-full-rerun-20261210 final summary (dev host; 开发期结果，未经审计).
usage: python3 -B final_summary.py <results dir R>
reads  R/core/{correctness-core.json,perf-core.json,sessions/*/logs/driver.log}, R/newops/{correctness-newops.json,perf-newops.json},
       R/scan/*.txt, R/freeze-after-restore/*.txt
writes R/summary.json (failures / unfinished first), R/correctness-table.txt, R/perf-table.txt, R/decision-table.txt
Column naming: core gen = FINAL configuration (fa_* with -mllvm -disable-handle-qfp, others frozen policy), genO = OLD (frozen policy
for every entry).  newops gen = NEW flag (-disable-handle-qfp) build, genO = OLD flag build = FINAL for KDA / Mamba2 / DSA.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

R = Path(sys.argv[1])
core = json.loads((R / 'core/correctness-core.json').read_text())
cperf = json.loads((R / 'core/perf-core.json').read_text()) if (R / 'core/perf-core.json').exists() else {}
nops = json.loads((R / 'newops/correctness-newops.json').read_text())
nperf = json.loads((R / 'newops/perf-newops.json').read_text())

# device status of every core branch run (self may reject a shape: status != 0, no output written)
status = {}
for f in (R / 'core/sessions').glob('*/logs/driver.log'):
    for m in re.finditer(r'done (\S+)\.(gen|genO|self) rc=\S+ .*?status=(\d+)', f.read_text()):
        status[(m[1], m[2])] = int(m[3])

def cpass(row, col):
    e = row.get(col)
    if not isinstance(e, dict) or 'pass' not in e:
        return None
    if col in ('gen', 'genO', 'self') and status.get((row['name'], col), 0) != 0:
        return f'REJECTED(status={status[(row["name"], col)]})'
    return 'PASS' if e['pass'] else 'FAIL'

# ---------------------------------------------------------------- core correctness aggregation
agg = defaultdict(Counter)
core_fail = []
for r in core['rows']:
    for col in ('gen', 'genO', 'self', 'ggml'):
        v = cpass(r, col)
        if v is None:
            continue
        agg[(r['op'], col)][(r['cls'], v.split('(')[0])] += 1
        if v != 'PASS' and r['cls'] != 'SECONDARY' and col in ('gen',):
            core_fail.append(dict(row=r['name'], op=r['op'], cls=r['cls'], col=col, result=v))
    if r.get('pack') and not r['pack'].get('pass'):
        core_fail.append(dict(row=r['name'], op='gemm_pack_weight', cls=r['cls'], col='pack', result='FAIL'))

nagg = defaultdict(Counter)
nfail = []
for r in nops['rows']:
    # newops have no FP16-path emulation: an input on which the frozen self kernel itself fails the fixed criterion is
    # reference-limited (class REFLIM, counted with SECONDARY in the decision table), whatever its zero-output pass fraction
    cls = r['cls']
    if cls in ('PRIMARY', 'CONTROL') and (r['entries'].get('self') or {}).get('pass_') is False:
        cls = 'REFLIM'
    r['cls2'] = cls
    for col, e in r['entries'].items():
        p = e.get('pass_')
        if p is None:
            continue
        nagg[(r['op'], col)][(cls, 'PASS' if p else 'FAIL')] += 1

# per-output view (newops): each output of each row is classed on its own -- PRIMARY when its zero-output pass fraction
# < 5 % and the frozen self kernel passes that output; REFLIM when self fails it; CONTROL when zero-pass >= 5 %;
# SECONDARY for the frozen known-limit inputs.  (E.g. KDA: O is primary on the v x8 inputs, S1 on kimi.)
LIMIT = {'ssd': {'bc_large', 's0_big', 'cancel', 'cancel_x8'}, 'dsa': {'q_x16', 'q_x4096'}, 'kda': set()}
oagg = defaultdict(Counter)
ofail = []
for f in sorted((R / 'newops/sessions').glob('*/res/*.json')):
    x = json.loads(f.read_text()); op = x['op']; S = x['entries'].get('self', {})
    for col, e in x['entries'].items():
        for o, v in e.items():
            if not isinstance(v, dict) or 'fail' not in v:
                continue
            zp = v.get('zero_pass_frac') or 0.0
            if x['kind'] in LIMIT.get(op, ()):
                cls = 'SECONDARY'
            elif zp >= 0.05:
                cls = 'CONTROL'
            elif (S.get(o) or {}).get('fail', 0) > 0:
                cls = 'REFLIM'
            else:
                cls = 'PRIMARY'
            ok = v['fail'] == 0
            oagg[(op, col, o)][(cls, 'PASS' if ok else 'FAIL')] += 1
            if cls == 'PRIMARY' and not ok and col in ('genO',):
                ofail.append(dict(op=op, shape=x['shape'], kind=x['kind'], col=col, out=o, fail=v['fail']))

# ---------------------------------------------------------------- decision table (user rule 2026-12-10)
def med(d, k):
    return (d.get(k) or {}).get('median_of_medians_us') if isinstance(d.get(k), dict) else d.get(k)

dec = []
OPS = ['gemm_prefill', 'gemm_prefill_packed', 'gemm_decode', 'fa_prefill', 'fa_decode', 'gdn_prefill', 'gdn_decode']
def corr(op, col, aggm):
    c = aggm.get((op, col), Counter())
    prim, sec = Counter(), Counter()
    for k, v in c.items():
        (prim if k[0] in ('PRIMARY', 'CONTROL') else sec)[k[1]] += v
    return dict(prim), dict(sec)
for op in OPS:
    pg, sg = corr(op, 'gen', agg); po, so = corr(op, 'genO', agg)
    ratios = [x['new_over_old'] for x in cperf.values() if x['op'] == op and x.get('new_over_old')]
    dec.append(dict(kernel=op, final_option=('-mllvm -disable-handle-qfp' if op in ('fa_prefill', 'fa_decode') else 'frozen policy (OLD)'),
                    final_primary_control=pg, final_secondary=sg, old_primary_control=po, old_secondary=so,
                    perf_final_over_old=(min(ratios), max(ratios)) if ratios else None,
                    same_object_code=op not in ('fa_prefill', 'fa_decode')))
for op, ses in (('kda', 'kda'), ('mamba2', 'ssd'), ('dsa', 'dsa')):
    pg, sg = corr(ses, 'gen', nagg); po, so = corr(ses, 'genO', nagg)
    ratios = []
    for k, p in nperf.items():
        if p['op'] != ses:
            continue
        if p.get('new_over_old'):
            ratios.append(p['new_over_old'])
    dec.append(dict(kernel=op, final_option='frozen policy (OLD)', new_flag_primary_control=pg, new_flag_secondary=sg,
                    old_primary_control=po, old_secondary=so, perf_new_over_old=(min(ratios), max(ratios)) if ratios else None,
                    same_object_code=(op == 'dsa')))

# ---------------------------------------------------------------- scans and freeze checks
scan = {}
for f in sorted((R / 'scan').glob('*.txt')):
    n = Counter()
    for l in f.read_text().splitlines():
        p = l.split()
        if not p:
            continue
        tag = re.match(r'\./([A-Za-z]+)', p[0])[1] if re.match(r'\./([A-Za-z]+)', p[0]) else '?'
        tag = p[0].split('/')[1].split('-')[0] if '/' in p[0] else tag
        mixed = int(p[2].split('=')[1]) + int(p[3].split('=')[1]) > 0
        n[(tag, 'mixed' if mixed else 'clean')] += 1
    scan[f.name] = {f'{a}:{b}': v for (a, b), v in sorted(n.items())}
freeze = {}
for f in sorted((R / 'freeze-after-restore').glob('*.txt')):
    t = f.read_text(); m = re.search(r'"result":\s*"(\w+)"', t)
    freeze[f.stem] = m[1] if m else 'n/a'

summary = dict(
    label='开发期结果，未经审计',
    failures_and_unfinished=dict(core_final_config_nonsecondary_failures=core_fail,
                                 newops_failing_entries=len(nops['failing'])),
    decision=dec, core_correctness={f'{k[0]}/{k[1]}': {f'{a}:{b}': v for (a, b), v in c.items()} for k, c in sorted(agg.items())},
    newops_per_output={f'{k[0]}/{k[1]}/{k[2]}': {f'{a}:{b}': v for (a, b), v in c.items()} for k, c in sorted(oagg.items())},
    newops_final_primary_output_failures=ofail,
    newops_correctness={f'{k[0]}/{k[1]}': {f'{a}:{b}': v for (a, b), v in c.items()} for k, c in sorted(nagg.items())},
    scan=scan, freeze_checks_after_restore=freeze,
    core_sessions=core['sessions'], newops_sessions=nops['sessions'])
(R / 'summary.json').write_text(json.dumps(summary, indent=1, default=str) + '\n')

L = ['dev-qfp-fix-full-rerun-20261210 correctness (开发期结果，未经审计). Aggregate per kernel x column x input class (PASS / FAIL / REJECTED).',
     'core: gen = FINAL config, genO = OLD config.  newops: gen = NEW flag build (rejected option for KDA), genO = OLD flag = FINAL.', '']
for k, c in sorted(agg.items()):
    L.append(f'{k[0]:20} {k[1]:5} ' + '  '.join(f'{a}:{b}={v}' for (a, b), v in sorted(c.items())))
for k, c in sorted(nagg.items()):
    L.append(f'{k[0]:20} {k[1]:5} ' + '  '.join(f'{a}:{b}={v}' for (a, b), v in sorted(c.items())))
L += ['', 'newops per-output classification (PRIMARY = zero-pass < 5 % and frozen self passes that output):']
for k, c in sorted(oagg.items()):
    L.append(f'{k[0]:6} {k[1]:5} {k[2]:4} ' + '  '.join(f'{a}:{b}={v}' for (a, b), v in sorted(c.items())))
L += ['', '---- per-row tables', '']
L += (R / 'core/correctness-table-core.txt').read_text().splitlines() + [''] + (R / 'newops/correctness-table-newops.txt').read_text().splitlines()
(R / 'correctness-table.txt').write_text('\n'.join(L) + '\n')
P = []
if (R / 'core/perf-table-core.txt').exists():
    P += (R / 'core/perf-table-core.txt').read_text().splitlines() + ['']
P += (R / 'newops/perf-table-newops.txt').read_text().splitlines()
(R / 'perf-table.txt').write_text('\n'.join(P) + '\n')
D = ['decision table (开发期结果，未经审计): per generated kernel, correctness counts (PRIMARY+CONTROL rows; SECONDARY separately) and perf ratio', '']
for d in dec:
    D.append(json.dumps(d, ensure_ascii=False, default=str))
(R / 'decision-table.txt').write_text('\n'.join(D) + '\n')
print('core rows', len(core['rows']), 'final-config non-secondary failures', len(core_fail), '; freeze', freeze)
