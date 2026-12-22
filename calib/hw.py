"""Hardware description: load and check.   usage: hw.py hw/<name>.json ...
check: every engine, memory, path and synchronisation refers to something that exists; every memory level except the outermost has a capacity; every
pair of memories that a block needs is connected by a path; every cost term named by a synchronisation is listed in cost_terms."""
import json, sys
from pathlib import Path
KEYS = ('format', 'name', 'status', 'cores', 'clocks', 'engines', 'memories', 'paths', 'synchronisation', 'cost_terms', 'contention')
def check(d):
    e = [f'missing {k}' for k in KEYS if k not in d]
    if e: return e
    E, M = d['engines'], d['memories']; outer = [m for m, v in M.items() if v['level'] == 0]
    if d['format'] != 'hw-description/1': e.append('unknown format')
    if d['cores']['count'] < 1: e.append('no core')
    if len(outer) != 1: e.append(f'outermost memories {outer}')
    for n, v in E.items():
        if v.get('parallel', 0) < 1 or 'queue' not in v or v['queue'].get('depth', 0) < 1: e.append(f'engine {n}: parallel width and queue rule / depth needed')
        if v.get('driven_by') and v['driven_by'] not in E: e.append(f'engine {n}: driven by unknown {v["driven_by"]}')
    for n, v in M.items():
        if v['level'] and not v.get('capacity_bytes'): e.append(f'memory {n}: capacity needed')
        e += [f'memory {n}: unknown engine {x}' for x in v.get('reachable_by', []) if x not in E]
    for p in d['paths']:
        if p['engine'] not in E: e.append(f"path {p['name']}: unknown engine")
        for x in (p['src'], p['dst']):
            if x not in M: e.append(f"path {p['name']}: unknown memory {x}")
            elif M[x]['level'] and p['engine'] not in M[x].get('reachable_by', []): e.append(f"path {p['name']}: {p['engine']} cannot reach {x}")
    reach = set(outer); n = -1
    while len(reach) != n: n = len(reach); reach |= {p['dst'] for p in d['paths'] if p['src'] in reach}
    inside = {m for m in M for _ in [0] if m in reach}; produced = {m for m, v in M.items() if any(x in E and E[x]['kind'].startswith(('tile', 'vector')) for x in v.get('reachable_by', []))}
    e += [f'memory {m}: no way in, by a path or as a result' for m in M if m not in inside and m not in produced]
    for n, v in d['synchronisation'].items():
        e += [f'synchronisation {n}: unknown engine {x}' for x in (*v['between'], v['paid_by']) if x not in E]
        if v['cost_term'] not in d['cost_terms']: e.append(f"synchronisation {n}: cost term {v['cost_term']} not listed")
    return e + [f'contention: unknown engine {x}' for p in d['contention']['pairs'] for x in p if x not in E]
def load(path):
    d = json.loads(Path(path).read_text()); e = check(d)
    if e: raise SystemExit(f'{path}: ' + '; '.join(e))
    return d
if __name__ == '__main__':
    for f in sys.argv[1:]:
        d = load(f); print(f, 'ok:', d['cores']['count'], 'core(s),', len(d['engines']), 'engines,', len(d['memories']), 'memories on', len({m['level'] for m in d['memories'].values()}), 'levels,', len(d['paths']), 'paths,', len(d['cost_terms']), 'cost terms')
