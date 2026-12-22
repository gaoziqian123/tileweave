"""Host gate of dev-qfp-fix-full-rerun-20261210: for every (config shape, input kind) of matrix.json, does a correct
FP16 path (ref.emulate) pass the FP64 criterion, and what fraction of elements would an all-zero output pass?
usage: python host_gate.py <matrix.json> OUT.json [op ...]
Unique keys: (op, shape, kind[, BC for fa_prefill]).  An input kind is PRIMARY for a config when the emulation passes
(0 failing elements, finite) and the zero-output pass fraction is < 5 %; SECONDARY when the emulation already fails;
CONTROL when the emulation passes but an all-zero output would pass >= 5 % of the elements (weak input)."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ref as R


def key(c, kind):
    k = dict(op=c['op'], shape=c['shape'], kind=kind)
    if c['op'] == 'fa_prefill':
        k['BC'] = c['tiles']['BC'] if c.get('tiles') else None
    return json.dumps(k, sort_keys=True)


def one(k):
    t0 = time.time()
    d = json.loads(k)
    a = R.inputs(d['op'], d['shape'], d['kind'])
    ref = R.oracle(d['op'], a)
    rows = {}
    if d['op'] == 'fa_prefill' and d.get('BC') is None:   # dynamic artifact: tile unknown here -> gate with BC 320 (rule)
        d['BC'] = 320
    emu = R.emulate(d['op'], a, dict(BC=d.get('BC')))
    for o in R.OUTS[d['op']]:
        c = R.compare(emu[o], ref[o].reshape(emu[o].shape))
        rows[o] = {x: c[x] for x in ('n', 'fail', 'nonfinite', 'max_ratio', 'rms_rel', 'ref_rms', 'ref_max', 'zero_pass_frac')}
    emu_pass = all(r['fail'] == 0 and r['nonfinite'] == 0 for r in rows.values())
    zp = max(r['zero_pass_frac'] for r in rows.values())
    cls = 'SECONDARY' if not emu_pass else ('PRIMARY' if zp < 0.05 else 'CONTROL')
    return k, dict(outputs=rows, emulation_pass=emu_pass, zero_pass_max=zp, cls=cls, seconds=round(time.time() - t0, 1))


def main(matrix, out, *ops):
    m = json.loads(Path(matrix).read_text())
    keys = []
    for c in m['configs']:
        if ops and c['op'] not in ops:
            continue
        for kind in R.KINDS[c['op']]:
            k = key(c, kind)
            if k not in keys:
                keys.append(k)
    keys.sort(key=lambda k: -len(k) if 'fa_prefill' in k else 0)
    old = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    todo = [k for k in keys if k not in old]
    print(len(keys), 'keys,', len(todo), 'to compute', flush=True)
    with ProcessPoolExecutor(40) as ex:
        for k, r in ex.map(one, todo):
            old[k] = r
            d = json.loads(k)
            print(d['op'], d['shape'], d['kind'], d.get('BC', ''), r['cls'], 'emu_fail',
                  {o: x['fail'] for o, x in r['outputs'].items()}, 'zero_pass %.3f' % r['zero_pass_max'], r['seconds'], 's', flush=True)
            Path(out).write_text(json.dumps(old, indent=1) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
