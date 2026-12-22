"""DSL -> generated C for every config of matrix.json (dev host, TileLang source environment, UNMODIFIED compiler and
canonical DSLs; head-config FA prefill rows use ./dsl copies).

usage: (cd tilelang && PYTHONPATH=$PWD:$PWD/3rdparty/tvm/python TVM_LIBRARY_PATH=$PWD/build/lib \
        .venv/bin/python -B gen.py <matrix.json> <out gen dir> <dyn dir>)
Writes <out>/<cid>/<op>/{generated.c,lowering-manifest.json,*.tir,generation-parameters.json} (+ gemm_pack_weight /
gemm_prefill_packed for packed GEMM configs) and <out>/<cid>/specs.json (actual tensor specs of the binding).
Dynamic configs copy the ABI2 artifact of <dyn dir>/<entry> (one generated.c, bound per config).
"""
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweeplib as L

assert not os.environ.get('TILELANG_HEXAGON_OPTIN_DISABLE'), 'ablation switch must be unset'
HERE = Path(__file__).resolve().parent


def kernel_of(entry, dsl):
    if dsl:
        path = (HERE / dsl).resolve()
        name = 'qfp_dsl_' + hashlib.sha256(str(path).encode()).hexdigest()[:8]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return getattr(mod, entry), path
    mod = importlib.import_module(f'examples.hexagon.{entry}.kernel')
    return getattr(mod, entry), Path(mod.__file__)


def compile_one(kernel, src, entry, specs, params, out):
    if out.exists():
        shutil.rmtree(out)
    kernel.compile(output_dir=out, tensor_specs=specs, **params)
    man = json.loads((out / 'lowering-manifest.json').read_text())
    if man['lowering']['disabled']:
        raise RuntimeError('lowering rules disabled')
    ws = man['workspace'][entry]['conservative_workspace_bytes']
    (out / 'generation-parameters.json').write_text(json.dumps(dict(entry=entry, source=str(src), source_sha256=L.sha(src),
        tensor_specs=specs, specializations=params, seed=1234, disabled_lowering_rules=[]), indent=1, default=str) + '\n')
    return dict(workspace=ws, rules=man['lowering']['rules'], generated_c_sha256=L.sha(out / 'generated.c'))


def binding_specs(c):
    _, specs, _ = L.specs_params(dict(op=c['op'], shape=c['shape']), c.get('tiles'))
    return specs


def work(arg):
    c, out, dyn = arg
    out, dyn = Path(out), Path(dyn)
    root = out / c['id']
    root.mkdir(parents=True, exist_ok=True)
    res = dict(id=c['id'], op=c['op'])
    try:
        specs = binding_specs(c)
        if c.get('dyn'):
            d = root / c['op']
            if d.exists():
                shutil.rmtree(d)
            d.mkdir()
            for f in ('generated.c', 'lowering-manifest.json', 'logical.tir', 'optimized.tir'):
                shutil.copy2(dyn / c['dyn'] / f, d / f)
            res.update(status='COPIED_DYNAMIC', generated_c_sha256=L.sha(d / 'generated.c'),
                       abi=json.loads((d / 'lowering-manifest.json').read_text())['abi_version'])
        else:
            kernel, src = kernel_of(c['op'], c.get('dsl'))
            _, specs, params = L.specs_params(dict(op=c['op'], shape=c['shape']), c.get('tiles'))
            res.update(status='GENERATED', dsl=str(src), dsl_sha256=L.sha(src), params=params,
                       **compile_one(kernel, src, c['op'], specs, params, root / c['op']))
            if c.get('packed'):
                from examples.hexagon._shared import extra_cases
                s, t = c['shape'], c['tiles']
                res['packed'] = {}
                for name, ov in (('gemm_pack_weight', dict(N=s['N'], K=s['K'], BC=t['BC'])),
                                 ('gemm_prefill_packed', dict(M=s['M'], N=s['N'], K=s['K'], BR=t['BR'], BC=t['BC']))):
                    sp, pr = extra_cases.case(name, **ov)
                    k2, src2 = kernel_of(name, None)
                    res['packed'][name] = dict(tensor_specs=sp, specializations=pr, **compile_one(k2, src2, name, sp, pr, root / name))
        (root / 'specs.json').write_text(json.dumps(specs, indent=1) + '\n')
    except Exception as exc:
        res.update(status='FAILED', error=f'{type(exc).__name__}: {str(exc)[:600]}', trace=traceback.format_exc()[-800:])
    return res


def main(matrix, out, dyn):
    m = json.loads(Path(matrix).read_text())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in m['configs'] if not sys.argv[4:] or c['id'] in sys.argv[4:]]
    with Pool(16) as pool:
        results = pool.map(work, [(c, str(out), dyn) for c in todo], chunksize=1)
    path = out / 'gen-status.json'
    old = json.loads(path.read_text())['configs'] if path.exists() else {}
    old.update({r['id']: r for r in results})
    tl = Path(importlib.import_module('tilelang').__file__).resolve().parents[1]
    compiler = {str(p.relative_to(tl)): L.sha(p) for p in sorted((tl / 'tilelang/hexagon').rglob('*.py'))}
    path.write_text(json.dumps(dict(configs=old, compiler_files=len(compiler),
                                    compiler_sha256_of_file_list=hashlib.sha256(json.dumps(compiler, sort_keys=True).encode()).hexdigest(),
                                    compiler_file_sha256=compiler), indent=1, default=str) + '\n')
    for r in results:
        print(r['id'], r['status'], r.get('generated_c_sha256', r.get('error', ''))[:100],
              {k: v['generated_c_sha256'][:12] for k, v in r.get('packed', {}).items()}, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
