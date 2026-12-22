"""DSL -> generated C for every fa_prefill config of matrix.json (dev host, TileLang source environment).
usage: (cd tilelang && PYTHONPATH=$PWD:$PWD/3rdparty/tvm/python TVM_LIBRARY_PATH=$PWD/build/lib \
        .venv/bin/python gen.py <matrix.json> <out gen dir> <sweep gen dir>)
Writes <out>/<id>/fa_prefill/... and copies the five padding entries from the workload-sweep gen dir (read only)."""
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweeplib as L

assert not os.environ.get('TILELANG_HEXAGON_OPTIN_DISABLE'), 'ablation switch must be unset'


def main(matrix, out, sweep_gen):
    m = json.loads(Path(matrix).read_text())
    out, sweep_gen = Path(out), Path(sweep_gen)
    out.mkdir(parents=True, exist_ok=True)
    mod0 = importlib.import_module('examples.hexagon.fa_prefill.kernel')
    status = {}
    for c in m['configs']:
        mod = mod0
        if c.get('dsl'):   # diagnostic DSL copy (relative to matrix.json)

            path = (Path(matrix).resolve().parent / c['dsl']).resolve()
            spec = importlib.util.spec_from_file_location('fa_check_dsl_' + c['id'], path)
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        src = Path(mod.__file__)
        if c.get('gen_from'):   # same generated C as another config (self-deep diagnostic packages)
            for e in ['fa_prefill', *m['other_entries']]:
                dst = out / c['id'] / e
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(out / c['gen_from'] / e, dst)
            status[c['id']] = dict(status='COPIED', gen_from=c['gen_from'], generated_c_sha256=L.sha(out / c['id'] / 'fa_prefill/generated.c'))
            print(c['id'], 'COPIED from', c['gen_from'], flush=True)
            continue
        d = out / c['id'] / 'fa_prefill'
        if d.exists():
            shutil.rmtree(d)
        cfg = dict(op='fa_prefill', shape=dict(S=c['S'], H=32, KVH=8, D=128))
        _, specs, params = L.specs_params(cfg, dict(BR=c['BR'], BC=c['BC']))
        try:
            mod.fa_prefill.compile(output_dir=d, tensor_specs=specs, **params)
            man = json.loads((d / 'lowering-manifest.json').read_text())
            assert not man['lowering']['disabled']
            ws = man['workspace']['fa_prefill']['conservative_workspace_bytes']
            (d / 'generation-parameters.json').write_text(json.dumps(dict(entry='fa_prefill', source=str(src), source_sha256=L.sha(src),
                tensor_specs=specs, specializations=params, disabled_lowering_rules=[]), indent=1) + '\n')
            status[c['id']] = dict(status='GENERATED', workspace=ws, rules=man['lowering'].get('rules'),
                                   generated_c_sha256=L.sha(d / 'generated.c'), params=params)
        except Exception as exc:
            status[c['id']] = dict(status='FAILED', error=f'{type(exc).__name__}: {str(exc)[:600]}')
        for e, cid in m['other_entries'].items():
            dst = out / c['id'] / e
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True)
            for f in ('generated.c', 'lowering-manifest.json'):
                shutil.copy2(sweep_gen / cid / e / f, dst / f)
        print(c['id'], status[c['id']].get('status'), status[c['id']].get('generated_c_sha256', status[c['id']].get('error')), flush=True)
    src = Path(mod0.__file__); tl = src.parents[3]
    compiler = {str(p.relative_to(tl)): L.sha(p) for p in sorted((tl / 'tilelang/hexagon').rglob('*.py'))}
    (out / 'gen-status.json').write_text(json.dumps(dict(configs=status, dsl=str(src), dsl_sha256=L.sha(src),
        compiler_files=len(compiler), compiler_sha256_of_file_list=hashlib.sha256(json.dumps(compiler, sort_keys=True).encode()).hexdigest(),
        compiler_file_sha256=compiler), indent=1) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
