"""breakdown of core correctness rows: per op x class x column pass/fail counts (dev host)."""
import json, sys
from collections import Counter
d = json.load(open(sys.argv[1]))
c = Counter(); fails = []
for r in d['rows']:
    for col in ('gen', 'genO', 'self', 'ggml'):
        e = r.get(col)
        if not e or not isinstance(e, dict) or 'pass' not in e: continue
        c[(r['op'], r['cls'], col, 'PASS' if e['pass'] else 'FAIL')] += 1
        if col == 'gen' and not e['pass']: fails.append((r['op'], r['cid'], r['kind'], r['cls']))
for k in sorted(c): print(*k, c[k])
print('gen failing rows:'); [print(' ', *f) for f in fails]
