"""Six-entry compiler_run registry + seed-1234 base requests of one package through the UNMODIFIED compiler_run/prepare.py
(in-process: local cmake build and oracle skipped; numpy only; dev host and build host).

usage: pack.py <matrix.json> <gen dir> <package id> <out dir> --prepare PREPARE_PY --handoff DIR
Package j holds the j-th config of every op (padding = first config of the op, built, never run).  Self: an entry whose
config has self=false gets registry/historical_<op>_<phase>.c (an empty baseline, never run); the package is built with
-DCURRENT_SELF_BASELINE=OFF, so every other entry's baseline branch is the hand-written self kernel (baseline_<op>.c).
--baseline-fa-br/bc and --baseline-gemm-br/bc = the config's self tiles (defaults 192/320 and 480/128 when self is off).
Keeps package/requests/<op>.request of the wanted entries (base the session overwrites input regions in)."""
import argparse
import json
import shutil
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweeplib as L

STUB = '''/* dev-qfp-fix-full-rerun-20261210: empty baseline branch for an entry whose self kernel is not compared (head
 * configuration / shape outside the self kernel, or a dynamic-ABI entry).  Never run by the session. */
#include "registry.h"
self_status baseline_%s(self_buffer *b, self_runtime *rt, void *ddr, size_t bytes) {
    (void)b; (void)rt; (void)ddr; (void)bytes;
    return SELF_OK;
}
'''


def main():
    p = argparse.ArgumentParser()
    p.add_argument('matrix', type=Path); p.add_argument('gen', type=Path); p.add_argument('pid'); p.add_argument('out', type=Path)
    p.add_argument('--prepare', type=Path, required=True); p.add_argument('--handoff', type=Path, required=True)
    a = p.parse_args()
    m = json.loads(a.matrix.read_text())
    cfg = {c['id']: c for c in m['configs']}
    pkg = {x['pkg']: x for x in m['packages']}[a.pid]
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
        bindings[e] = dict(tensor_specs=json.loads((a.gen / cid / 'specs.json').read_text()), config_id=cid)
    (six / 'actual-bindings.json').write_text(json.dumps(dict(kernels=bindings), indent=1) + '\n')
    prep = L.load_prepare(a.prepare, a.handoff)
    prep.oracle = lambda name, arr: {}
    prep.subprocess = types.SimpleNamespace(run=lambda *x, **k: None)   # module-local stub; prepare.py file unmodified
    prep.finish = lambda *x, **k: None
    fa, gp = cfg[pkg['entries']['fa_prefill']], cfg[pkg['entries']['gemm_prefill']]
    fbr, fbc = (fa['self_tiles']['BR'], fa['self_tiles']['BC']) if fa['self'] else (192, 320)
    gbr, gbc = (gp['self_tiles']['BR'], gp['self_tiles']['BC']) if gp['self'] else (480, 128)
    argv = sys.argv
    sys.argv = ['prepare.py', '--generated-dir', str(six), '--bindings', str(six / 'actual-bindings.json'), '--output', str(out),
                '--power-profile', 'C', '--vtcm-bytes', '8388608', '--sdk', '/unused', '--ndk', '/unused', '--tools', '/unused',
                '--vendor-lib', '/unused', '--arch', 'v81', '--baseline-fa-br', str(fbr), '--baseline-fa-bc', str(fbc),
                '--baseline-gemm-br', str(gbr), '--baseline-gemm-bc', str(gbc)]
    try:
        prep.main()
    finally:
        sys.argv = argv
    for e in L.ENTRIES:
        (out / 'package' / f'{e}.request').unlink(missing_ok=True)
        if e not in pkg['wanted']:
            (out / 'package/requests' / f'{e}.request').unlink(missing_ok=True)
        (out / f'{e}.expected.npz').unlink(missing_ok=True)
    shutil.rmtree(six)
    stubs = []
    for e, cid in pkg['entries'].items():
        if not cfg[cid]['self']:
            (out / 'registry' / f'historical_{e}.c').write_text(STUB % e)
            stubs.append(e)
    reg = {q.name: L.sha(q) for q in sorted((out / 'registry').iterdir()) if q.name != 'sources.cmake'}
    (out / 'registry-sha256.json').write_text(json.dumps(reg, indent=1) + '\n')
    (out / 'self.json').write_text(json.dumps(dict(stubs=stubs, fa_self_tiles=[fbr, fbc], gemm_self_tiles=[gbr, gbc]), indent=1) + '\n')
    man = json.loads((out / 'manifest.json').read_text())
    print(f'{a.pid} preflight PASS', {e: man[e]['workspace']['bound'] for e in pkg['wanted']}, 'stubs', stubs, flush=True)


if __name__ == '__main__':
    main()
