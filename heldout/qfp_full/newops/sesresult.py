"""dev-qfp-fix-full-rerun-20261210: per-session result.json for a newops session (dev host).
usage: sesresult.py <session dir> <out result.json>
Per shape x input: for each entry (gen = NEW policy, genO = OLD policy, self, hvx) and output: nonfinite count, fail count/fraction,
pass_fp64; plus determinism of the timing runs (per variant: set of (nonfinite, output hashes) printed by the 3 x 20-sample processes
and the 1-sample correctness process with the standard input)."""
import json, re, sys
from pathlib import Path
S = Path(sys.argv[1]); out = {'session': S.name, 'label': '开发期结果，未经审计', 'rows': [], 'determinism': {}}
for f in sorted((S / 'res').glob('*.json')):
    x = json.loads(f.read_text())
    row = {'shape': x['shape'], 'input': x['kind'], 'zero_pass': None, 'entries': {}}
    for e, v in x['entries'].items():
        row['entries'][e] = {o: {k: v[o][k] for k in ('n', 'fail', 'fail_frac', 'nonfinite', 'pass_fp64', 'output_sha256') if k in v[o]}
                             for o in v if isinstance(v[o], dict)}
        row['entries'][e]['pass'] = v.get('pass')
        zp = [v[o].get('zero_pass_frac') for o in v if isinstance(v[o], dict)]
        row['zero_pass'] = zp
    out['rows'].append(row)
drv = (S / 'logs/driver.log').read_text()
for m in re.finditer(r'done ((?:c|r\d)-(T\S+?)-(?:(\w+)-)?(G|GO|S|H)) rc=\S+ BENCH (?:entry|variant)=(\S+) .*?CHECK (.*?) RESULT (\S+).*?EXIT=\d+\s+(.*)$', drv, re.M):
    lab, shp, inp, var, entry, chk, res, hashes = m.groups()
    key = f'{shp}/{var}'
    if inp not in (None, 'kimi', 'real', 'synth') and not lab.startswith('r'):
        continue
    out['determinism'].setdefault(key, set()).add((re.sub(r'canary=\d+ inputs_unchanged=\d+ |calls=\d+ ', '', chk), res, hashes.strip()))
out['determinism'] = {k: {'distinct_outcomes': len(v), 'outcomes': sorted(v)} for k, v in out['determinism'].items()}
Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
nd = {k: v['distinct_outcomes'] for k, v in out['determinism'].items()}
print(len(out['rows']), 'rows;', 'determinism keys', len(nd), 'non-deterministic', [k for k, v in nd.items() if v > 1])
