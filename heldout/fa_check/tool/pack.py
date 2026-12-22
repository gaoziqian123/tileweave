"""Six-entry compiler_run registry + seed-1234 fa_prefill request through the UNMODIFIED compiler_run/prepare.py
(in-process: local cmake build skipped, oracle skipped; numpy only; dev host and build host).
usage: pack.py <matrix.json> <gen dir> <config id> <out dir> --prepare PREPARE_PY --handoff DIR
The self baseline (CURRENT_SELF_BASELINE=ON at build time) uses --baseline-fa-br/bc from the config ('self'); configs
without a self column get 192/320 (the self branch is then simply not run)."""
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
    p.add_argument('matrix', type=Path); p.add_argument('gen', type=Path); p.add_argument('cid'); p.add_argument('out', type=Path)
    p.add_argument('--prepare', type=Path, required=True); p.add_argument('--handoff', type=Path, required=True)
    a = p.parse_args()
    cfg = {c['id']: c for c in json.loads(a.matrix.read_text())['configs']}[a.cid]
    out = a.out.resolve()
    six = out.parent / (out.name + '-six')
    if six.exists():
        shutil.rmtree(six)
    six.mkdir(parents=True)
    bindings = {}
    for e in L.ENTRIES:
        (six / e).mkdir()
        for f in ('generated.c', 'lowering-manifest.json'):
            shutil.copy2(a.gen / a.cid / e / f, six / e / f)
        bindings[e] = dict(tensor_specs=json.loads((six / e / 'lowering-manifest.json').read_text())['tensor_specs'])
    (six / 'actual-bindings.json').write_text(json.dumps(dict(kernels=bindings), indent=1) + '\n')
    prep = L.load_prepare(a.prepare, a.handoff)
    prep.oracle = lambda name, arr: {}
    prep.subprocess = types.SimpleNamespace(run=lambda *x, **k: None)   # module-local stub; prepare.py file unmodified
    prep.finish = lambda *x, **k: None
    br, bc = cfg['self'] or (192, 320)
    argv = sys.argv
    sys.argv = ['prepare.py', '--generated-dir', str(six), '--bindings', str(six / 'actual-bindings.json'), '--output', str(out),
                '--power-profile', 'C', '--vtcm-bytes', '8388608', '--sdk', '/unused', '--ndk', '/unused', '--tools', '/unused',
                '--vendor-lib', '/unused', '--arch', 'v81', '--baseline-fa-br', str(br), '--baseline-fa-bc', str(bc),
                '--baseline-gemm-br', '480', '--baseline-gemm-bc', '128']
    try:
        prep.main()
    finally:
        sys.argv = argv
    for e in L.ENTRIES:
        (out / 'package' / f'{e}.request').unlink(missing_ok=True)
        if e != 'fa_prefill':
            (out / 'package/requests' / f'{e}.request').unlink(missing_ok=True)
        (out / f'{e}.expected.npz').unlink(missing_ok=True)
    shutil.rmtree(six)
    if cfg.get('self_deep'):
        # DIAGNOSTIC (not a deliverable): the runner's existing historical-baseline hook (built with
        # -DCURRENT_SELF_BASELINE=OFF) replaces baseline_fa_prefill.c by this copy, identical except .deep=true, so the
        # hand-written self FA kernel runs its own deep-HMX option (kernel/fa/prefill/dsp/main.c: a->deep).
        hx = a.prepare.resolve().parents[1]
        text = (hx / 'compiler_run/dsp/baseline_fa_prefill.c').read_text()
        assert text.count('.deep=false') == 1 and text.count('#include "baseline.h"') == 1
        text = text.replace('.deep=false', '.deep=true')
        text = text.replace('#include "baseline.h"', f'#include "{hx}/compiler_run/dsp/baseline.h"')
        text = text.replace('#include "../../kernel/fa/prefill/dsp/fa_kernel.h"', f'#include "{hx}/kernel/fa/prefill/dsp/fa_kernel.h"')
        (out / 'registry/historical_fa_prefill.c').write_text('/* DIAGNOSTIC dev-fa-realinput-20261210: baseline_fa_prefill.c with .deep=true */\n' + text)
    reg = {q.name: L.sha(q) for q in sorted((out / 'registry').iterdir()) if q.name != 'sources.cmake'}
    (out / 'registry-sha256.json').write_text(json.dumps(reg, indent=1) + '\n')
    man = json.loads((out / 'manifest.json').read_text())
    print(f'{a.cid} preflight PASS fa_prefill workspace', man['fa_prefill']['workspace']['bound'], 'self BR/BC', br, bc, flush=True)


if __name__ == '__main__':
    main()
