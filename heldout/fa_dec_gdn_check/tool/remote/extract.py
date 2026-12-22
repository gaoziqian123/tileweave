"""Post-session extraction on buildhost (no device): fa_decode output arrays of every branch -> <ses>/extract/fa_outputs.npz,
and gdn_prefill bitwise comparison of ggml vs generated / self (output and S1) -> <ses>/extract/gdn_bitwise.json.
usage: extract.py <work> <ses>"""
import json
import sys
from pathlib import Path

import numpy as np

W, ses = Path(sys.argv[1]), sys.argv[2]
S = W / f'ses-{ses}'
X = S / 'extract'
X.mkdir(exist_ok=True)


def view(buf, ent, role):
    spec = ent['specs'][role]
    n = int(np.prod(spec['shape'])) * np.dtype(spec['dtype']).itemsize
    return np.frombuffer(buf[ent['offsets'][role]:ent['offsets'][role] + n], dtype=spec['dtype']).reshape(spec['shape'])


fa, gdn = {}, {}
for mf in sorted((S / 'meta').glob('*.json')):
    m = json.loads(mf.read_text()); name = mf.stem; ent = m['entry_layout']
    outs = {}
    for br in ('gen', 'self'):
        f = S / 'pulled' / f'{name}.{br}.output'
        if f.exists() and f.stat().st_size == ent['scratch_offset']:
            buf = f.read_bytes()
            outs[br] = {o: view(buf, ent, o) for o in (('output',) if m['entry'] == 'fa_decode' else ('output', 'S1'))}
    g = S / 'pulled' / f'{name}.ggml.out.bin'
    if g.exists():
        a = np.frombuffer(g.read_bytes(), np.float32)
        if m['entry'] == 'fa_decode':
            outs['ggml'] = {'output': a.reshape(32, 128)}
        else:
            n = m['n'] * 4096
            outs['ggml'] = {'output': a[:n].reshape(m['n'], 32, 128), 'S1': a[n:].reshape(32, 128, 128)}
    if m['entry'] == 'fa_decode':
        for br, d in outs.items():
            fa[f'{name}.{br}'] = d['output']
    else:
        r = {}
        for x, y in (('ggml', 'gen'), ('ggml', 'self'), ('gen', 'self')):
            if x in outs and y in outs:
                r[f'{x}_vs_{y}'] = {o: bool(np.array_equal(outs[x][o].view(np.uint32), outs[y][o].view(np.uint32))) for o in outs[x]}
        gdn[name] = r
np.savez_compressed(X / 'fa_outputs.npz', **fa)
(X / 'gdn_bitwise.json').write_text(json.dumps(gdn, indent=1) + '\n')
print('fa arrays', len(fa), 'gdn', len(gdn), 'all gdn three-way bitwise:',
      all(all(all(v.values()) for v in r.values()) and len(r) == 3 for r in gdn.values()))
