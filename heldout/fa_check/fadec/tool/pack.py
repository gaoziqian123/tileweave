"""Six-entry compiler_run registry + seed-1234 base requests through the UNMODIFIED compiler_run/prepare.py
(in-process: local cmake build skipped, oracle skipped; numpy only; dev host and build host).
usage: pack.py <matrix.json> <gen dir> <package id> <out dir> --prepare PREPARE_PY --handoff DIR
Keeps package/requests/fa_decode.request (and gdn_prefill.request when the package tests gdn_prefill); these are
prepare.py's own seed-1234 requests and are the base the session overwrites input regions in.  Self baseline:
-DCURRENT_SELF_BASELINE=ON (kernel/fa/decode, kernel/gdn/prefill)."""
import argparse
import json
import shutil
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweeplib as L


def main():
    p = argparse.ArgumentParser()
    p.add_argument('matrix', type=Path); p.add_argument('gen', type=Path); p.add_argument('pid'); p.add_argument('out', type=Path)
    p.add_argument('--prepare', type=Path, required=True); p.add_argument('--handoff', type=Path, required=True)
    a = p.parse_args()
    cfg = {c['id']: c for c in json.loads(a.matrix.read_text())['configs']}[a.pid]
    out = a.out.resolve()
    six = out.parent / (out.name + '-six')
    if six.exists():
        shutil.rmtree(six)
    six.mkdir(parents=True)
    for e in L.ENTRIES:
        (six / e).mkdir()
        for f in ('generated.c', 'lowering-manifest.json'):
            shutil.copy2(a.gen / a.pid / e / f, six / e / f)
    shutil.copy2(a.gen / a.pid / 'bindings.json', six / 'actual-bindings.json')
    prep = L.load_prepare(a.prepare, a.handoff)
    prep.oracle = lambda name, arr: {}
    prep.subprocess = types.SimpleNamespace(run=lambda *x, **k: None)   # module-local stub; prepare.py file unmodified
    prep.finish = lambda *x, **k: None
    argv = sys.argv
    sys.argv = ['prepare.py', '--generated-dir', str(six), '--bindings', str(six / 'actual-bindings.json'), '--output', str(out),
                '--power-profile', 'C', '--vtcm-bytes', '8388608', '--sdk', '/unused', '--ndk', '/unused', '--tools', '/unused',
                '--vendor-lib', '/unused', '--arch', 'v81', '--baseline-fa-br', '192', '--baseline-fa-bc', '320',
                '--baseline-gemm-br', '480', '--baseline-gemm-bc', '128']
    try:
        prep.main()
    finally:
        sys.argv = argv
    keep = {'fa_decode'} | ({'gdn_prefill'} if cfg.get('gdn') else set())
    if cfg.get('perf'):   # r4: timing-only packages also keep the gemm_prefill / fa_prefill seed-1234 requests
        keep |= {'gemm_prefill', 'fa_prefill'}
    for e in L.ENTRIES:
        (out / 'package' / f'{e}.request').unlink(missing_ok=True)
        if e not in keep:
            (out / 'package/requests' / f'{e}.request').unlink(missing_ok=True)
        (out / f'{e}.expected.npz').unlink(missing_ok=True)
    shutil.rmtree(six)
    reg = {q.name: L.sha(q) for q in sorted((out / 'registry').iterdir()) if q.name != 'sources.cmake'}
    (out / 'registry-sha256.json').write_text(json.dumps(reg, indent=1) + '\n')
    man = json.loads((out / 'manifest.json').read_text())
    print(f'{a.pid} preflight PASS', {e: man[e]['workspace']['bound'] for e in sorted(keep)}, flush=True)


if __name__ == '__main__':
    main()
