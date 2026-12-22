"""Six-entry packages for the sweep (dev host and build host; numpy only).

  sweep_pack.py plan <matrix> <gen dir> <packages.json>
      Package j holds the j-th generated config of every op (the compiler_run registry is a fixed six-entry table).
      An op with fewer configs is padded with its first config; padding entries are built but never run.
  sweep_pack.py prepare <packages.json> <gen dir> <j> <out dir> --prepare PREPARE_PY --handoff DIR [--requests] [--oracle]
      compiler_run/prepare.py preflight (ABI tail, bindings == manifest specs, workspace <= 8 MiB VTCM / 64 MiB DDR,
      per-worker slices), registry, and optionally seed-1234 requests + FP64 expected outputs of the non-padding
      entries.  Adds registry/historical_<op>_<phase>.c: an empty baseline branch for the runner's A/B mode (the
      hand-written self kernels do not accept every sweep shape, e.g. gdn_prefill tokens > 960); with
      -DCURRENT_SELF_BASELINE=OFF the unmodified runner times the generated entry with warmup 3 + 20 samples.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweeplib as L

STUB = '''/* workload sweep: empty baseline branch (the self kernels do not accept every sweep shape).  The runner's A/B loop
 * then alternates the generated entry with this no-op; only the generated timings are used. */
#include "registry.h"
self_status baseline_%s(self_buffer *b, self_runtime *rt, void *ddr, size_t bytes) {
    (void)b; (void)rt; (void)ddr; (void)bytes;
    return SELF_OK;
}
'''


def plan(matrix, gen, out):
    status = json.loads((gen / 'gen-status.json').read_text())['configs']
    by_op = {e: [c['config_id'] for c in matrix['configs'] if c['op'] == e and status[c['config_id']]['status'] == 'GENERATED'] for e in L.ENTRIES}
    n = max(len(v) for v in by_op.values())
    pkgs = []
    for j in range(n):
        entries = {e: (by_op[e][j] if j < len(by_op[e]) else by_op[e][0]) for e in L.ENTRIES}
        pkgs.append(dict(pkg=j, entries=entries, wanted=[e for e in L.ENTRIES if j < len(by_op[e])]))
    out.write_text(json.dumps(dict(packages=pkgs, unsupported={k: v.get('reason') for k, v in status.items() if v['status'] != 'GENERATED'}), indent=1) + '\n')
    print(len(pkgs), 'packages')


def prepare(a):
    pkg = json.loads(a.packages.read_text())['packages'][a.j]
    out = a.out.resolve()
    six = out.parent / (out.name + '-six')
    if six.exists():
        shutil.rmtree(six)
    six.mkdir(parents=True)
    bindings = {}
    for e, cid in pkg['entries'].items():
        (six / e).mkdir()
        for f in ('generated.c', 'lowering-manifest.json'):
            shutil.copy2(a.gen / cid / e / f, six / e / f)
        man = json.loads((six / e / 'lowering-manifest.json').read_text())
        bindings[e] = dict(tensor_specs=man['tensor_specs'], config_id=cid)
    (six / 'actual-bindings.json').write_text(json.dumps(dict(kernels=bindings), indent=1) + '\n')
    wanted = set(pkg['wanted']) if a.requests else set()
    L.run_prepare(a.prepare, a.handoff, six, six / 'actual-bindings.json', out, wanted, a.oracle)
    for e in L.ENTRIES:
        op, phase = e.split('_')
        (out / 'registry' / f'historical_{op}_{phase}.c').write_text(STUB % e)
        for p in (out / 'package' / f'{e}.request', *(() if e in wanted else (out / 'package/requests' / f'{e}.request',))):
            p.unlink(missing_ok=True)
        if e not in wanted or not a.oracle:
            (out / f'{e}.expected.npz').unlink(missing_ok=True)
    shutil.rmtree(six)
    reg = {p.name: L.sha(p) for p in sorted((out / 'registry').iterdir()) if p.name != 'sources.cmake'}
    (out / 'registry-sha256.json').write_text(json.dumps(reg, indent=1) + '\n')
    man = json.loads((out / 'manifest.json').read_text())
    print(f'pkg {a.j} preflight PASS', {e: man[e]['workspace']['bound'] for e in L.ENTRIES}, 'wanted', sorted(pkg['wanted']), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('plan'); q.add_argument('matrix', type=Path); q.add_argument('gen', type=Path); q.add_argument('out', type=Path)
    q = sub.add_parser('prepare'); q.add_argument('packages', type=Path); q.add_argument('gen', type=Path); q.add_argument('j', type=int)
    q.add_argument('out', type=Path); q.add_argument('--prepare', type=Path, required=True); q.add_argument('--handoff', type=Path, required=True)
    q.add_argument('--requests', action='store_true'); q.add_argument('--oracle', action='store_true')
    a = p.parse_args()
    if a.cmd == 'plan':
        plan(L.load_matrix(a.matrix), a.gen, a.out)
    else:
        prepare(a)


if __name__ == '__main__':
    main()
