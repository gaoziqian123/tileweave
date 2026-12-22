"""DSL -> generated C for the FA decode / GDN prefill real-input check (dev host, TileLang source environment,
UNMODIFIED compiler and kernels).
usage: (cd tilelang && PYTHONPATH=$PWD:$PWD/3rdparty/tvm/python TVM_LIBRARY_PATH=$PWD/build/lib \
        .venv/bin/python gen.py <matrix.json> <out gen dir> <sweep gen dir>)
Per package <id>: <out>/<id>/<entry>/{generated.c,lowering-manifest.json} for all six entries + <out>/<id>/bindings.json.
  fa_decode static : examples/hexagon/fa_decode/kernel.py compiled with KV=<n> (static specialization)
  fa_decode dynamic: the same kernel compiled ONCE with dynamic_bindings KV = DynamicDim(kv, 1..1024) (ABI 2); every
                     d<n> package carries that same generated.c, bound to KV=<n> in bindings.json
  gdn_prefill      : examples/hexagon/gdn_prefill/kernel.py compiled with tokens=<T> (static)
Entries not under test are copies of the workload-sweep headline artifacts (built, never run)."""
import hashlib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweeplib as L

assert not os.environ.get('TILELANG_HEXAGON_OPTIN_DISABLE'), 'ablation switch must be unset'


def fd_specs(kv):
    return {'Q': dict(shape=[32, 128], dtype='float16'), 'K': dict(shape=[8, kv, 128], dtype='float16'),
            'V': dict(shape=[8, kv, 128], dtype='float16'), 'mask': dict(shape=[kv], dtype='float16'),
            'output': dict(shape=[32, 128], dtype='float32')}


def compile_into(kernel, d, specs, **kw):
    if d.exists():
        shutil.rmtree(d)
    kernel.compile(output_dir=d, tensor_specs=specs, **kw)
    man = json.loads((d / 'lowering-manifest.json').read_text())
    assert not man['lowering']['disabled']
    return man


def main(matrix, out, sweep_gen):
    m = json.loads(Path(matrix).read_text())
    out, sweep_gen = Path(out), Path(sweep_gen)
    out.mkdir(parents=True, exist_ok=True)
    fd = importlib.import_module('examples.hexagon.fa_decode.kernel')
    gdn = importlib.import_module('examples.hexagon.gdn_prefill.kernel')
    from tilelang import language as T
    from tilelang.hexagon.language import DynamicDim
    status = {}
    # one dynamic fa_decode artifact
    dyn = out / '_dynamic' / 'fa_decode'
    dim = DynamicDim(T.dynamic('kv', 'int64'), min=1, max=1024, multiple_of=1)
    sp = fd_specs(960)
    for role, idx in {'K': [1], 'V': [1], 'mask': [0]}.items():
        for i in idx:
            sp[role]['shape'][i] = dim.var
    man = compile_into(fd.fa_decode, dyn, sp, dynamic_bindings={'KV': dim}, heads=32, kv_heads=8, workers=6, scale=L.FA_SCALE)
    status['_dynamic'] = dict(abi_version=man['abi_version'], generated_c_sha256=L.sha(dyn / 'generated.c'),
                              workspace=man['workspace']['fa_decode']['conservative_workspace_bytes'], rules=man['lowering']['rules'])
    print('dynamic fa_decode', status['_dynamic'], flush=True)
    for c in m['configs']:
        pid = c['id']
        root = out / pid
        root.mkdir(exist_ok=True)
        bind, st = {}, dict(fa_decode=c['fd'], kv=c['kv'], gdn=c.get('gdn'))
        try:
            d = root / 'fa_decode'
            if c['fd'] == 'static':
                man = compile_into(fd.fa_decode, d, fd_specs(c['kv']), KV=c['kv'], heads=32, kv_heads=8, workers=6, scale=L.FA_SCALE)
                st['fa_decode_workspace'] = man['workspace']['fa_decode']['conservative_workspace_bytes']
            else:
                if d.exists():
                    shutil.rmtree(d)
                d.mkdir()
                for f in ('generated.c', 'lowering-manifest.json'):
                    shutil.copy2(dyn / f, d / f)
            st['fa_decode_c_sha256'] = L.sha(d / 'generated.c')
            bind['fa_decode'] = dict(tensor_specs=fd_specs(c['kv']))
            d = root / 'gdn_prefill'
            if c.get('gdn'):
                _, specs, params = L.specs_params(dict(op='gdn_prefill', shape=dict(T=c['gdn'], HK=16, HV=32, D=128)))
                man = compile_into(gdn.gdn_prefill, d, specs, **params)
                st['gdn_prefill_workspace'] = man['workspace']['gdn_prefill']['conservative_workspace_bytes']
                st['gdn_prefill_c_sha256'] = L.sha(d / 'generated.c')
            else:
                if d.exists():
                    shutil.rmtree(d)
                d.mkdir()
                for f in ('generated.c', 'lowering-manifest.json'):
                    shutil.copy2(sweep_gen / m['other_entries']['gdn_prefill'] / 'gdn_prefill' / f, d / f)
            for e, cid in m['other_entries'].items():
                if e in ('fa_decode', 'gdn_prefill'):
                    continue
                dst = root / e
                if dst.exists():
                    shutil.rmtree(dst)
                dst.mkdir()
                for f in ('generated.c', 'lowering-manifest.json'):
                    shutil.copy2(sweep_gen / cid / e / f, dst / f)
            for e in L.ENTRIES:
                if e not in bind:
                    bind[e] = dict(tensor_specs=json.loads((root / e / 'lowering-manifest.json').read_text())['tensor_specs'])
            (root / 'bindings.json').write_text(json.dumps(dict(kernels=bind), indent=1) + '\n')
            st['status'] = 'GENERATED'
        except Exception as exc:
            st.update(status='FAILED', error=f'{type(exc).__name__}: {str(exc)[:800]}')
        status[pid] = st
        print(pid, st['status'], st.get('fa_decode_c_sha256', st.get('error')), st.get('gdn_prefill_c_sha256', ''), flush=True)
    tl = Path(fd.__file__).parents[3]
    compiler = {str(p.relative_to(tl)): L.sha(p) for p in sorted((tl / 'tilelang/hexagon').rglob('*.py'))}
    (out / 'gen-status.json').write_text(json.dumps(dict(
        configs=status, dsl={'fa_decode': L.sha(fd.__file__), 'gdn_prefill': L.sha(gdn.__file__)},
        compiler_files=len(compiler), compiler_sha256_of_file_list=hashlib.sha256(json.dumps(compiler, sort_keys=True).encode()).hexdigest(),
        compiler_file_sha256=compiler), indent=1) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
