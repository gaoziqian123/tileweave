"""dev-fa-realinput-20261210 session driver (runs on buildhost; numpy only).

usage: session.py data  <work> <ses> [--cfgs ID ...] [--kinds K ...]   requests + oracle + ggml inputs + plan.txt (no device)
       session.py check <work> <ses>                                    compare pulled outputs, write <ses>/result.json
Request of kind 'small' = compiler_run/prepare.py's own seed-1234 request (unmodified); every other kind is the same file
with the Q/K/V/mask regions overwritten by fa_ref.make_inputs (canaries, scratch and output NaN poison untouched).
Checks per output: FP64 criterion |err| <= 0.002 + 0.02|ref| (finite), rms relative error, per-token / per-head fail
counts; ours additionally: inputs unchanged, 0xa5 canaries; generated vs self bitwise; ggml vs FP64.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import fa_ref as R

DDR = 64 * 1024 * 1024


def sha(b):
    return hashlib.sha256(b).hexdigest()


def layout(req_path, ent):
    size = req_path.stat().st_size
    return size - (ent['scratch_offset'] + DDR)   # slab start in the request file


def region(buf, ent, role):
    spec = ent['specs'][role]
    n = int(np.prod(spec['shape'])) * np.dtype(spec['dtype']).itemsize
    return buf[ent['offsets'][role]:ent['offsets'][role] + n]


def view(buf, ent, role):
    spec = ent['specs'][role]
    return np.frombuffer(bytes(region(buf, ent, role)), dtype=spec['dtype']).reshape(spec['shape'])


def data(a):
    W = a.work.resolve(); T = W / 'tool'
    import os; m = json.loads((T / os.environ.get('MATRIX', 'matrix.json')).read_text())
    S = W / f'ses-{a.ses}'
    S.mkdir(parents=True, exist_ok=False)
    for d in ('req', 'gin', 'exp', 'pulled', 'logs'):
        (S / d).mkdir()
    plan, meta = [], {}
    ggml_done = set()
    for c in m['configs']:
        cid = c['id']
        if a.cfgs and cid not in a.cfgs:
            continue
        if not (W / f'pkg-{cid}.sha256').exists():
            print('no package', cid); continue
        man = json.loads((W / 'reg' / cid / 'manifest.json').read_text())
        ent = man['fa_prefill']
        base = W / 'reg' / cid / 'package/requests/fa_prefill.request'
        plan.append(f'pkg {cid}')
        for kind in (a.kinds or R.KINDS):
            name = f'{cid}-{kind}'
            req = S / 'req' / f'{name}.request'
            shutil.copy2(base, req)
            raw = bytearray(req.read_bytes())
            off = layout(req, ent)
            slab = memoryview(raw)[off:]
            if kind == 'small':
                inp = {r: view(slab, ent, r) for r in ('Q', 'K', 'V', 'mask')}
                ref_inp = R.make_inputs(c['S'], 'small')
                same_as_generator = all(np.array_equal(inp[r], ref_inp[r]) for r in inp)
            else:
                inp = R.make_inputs(c['S'], kind)
                for r in ('Q', 'K', 'V', 'mask'):
                    b = inp[r].astype(ent['specs'][r]['dtype']).tobytes()
                    assert len(b) == len(region(slab, ent, r))
                    raw[off + ent['offsets'][r]:off + ent['offsets'][r] + len(b)] = b
                req.write_bytes(raw)
                same_as_generator = None
            slab = memoryview(raw)[off:]
            chk = {r: view(slab, ent, r) for r in ('Q', 'K', 'V', 'mask')}
            assert all(np.array_equal(chk[r], inp[r]) for r in chk)
            assert np.isnan(view(slab, ent, 'output')).all()
            ref = R.oracle(chk)
            np.save(S / 'exp' / f'{name}.npy', ref)
            ggml = c['S'] not in ggml_done and not a.no_ggml
            if ggml:
                gd = S / 'gin' / name; gd.mkdir()
                for r in ('Q', 'K', 'V', 'mask'):
                    (gd / f'{r}.bin').write_bytes(np.ascontiguousarray(chk[r]).tobytes())
            meta[name] = dict(cfg=cid, kind=kind, S=c['S'], BR=c['BR'], BC=c['BC'], self=bool(c['self']), ggml=ggml,
                              request_sha256=sha(bytes(raw)), input_sha256={r: sha(chk[r].tobytes()) for r in chk},
                              small_request_equals_generator=same_as_generator, entry=ent)
            plan.append(f'run {cid} {name} {int(bool(c["self"]))} {int(ggml)} {c["S"]}')
            del raw, slab, chk, ref
            print('data', name, 'ggml' if ggml else '', flush=True)
        ggml_done.add(c['S'])
    for i in range(3 if a.perf else 0):   # timing (diagnostic): unmodified seed-1234 request of each package, --mode ab
        for cid in a.perf:
            name = f'{cid}-perf{i + 1}'
            shutil.copy2(W / 'reg' / cid / 'package/requests/fa_prefill.request', S / 'req' / f'{name}.request')
            plan += [f'pkg {cid}', f'perf {cid} {name}']
    (S / 'plan.txt').write_text('\n'.join(plan) + '\n')
    (S / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    print('plan lines', len(plan))


def fp64(actual, ref):
    c = R.compare(actual, ref)
    fm = R.fail_map(actual, ref)
    per_tok = np.array(fm.pop('per_token_fail'))
    c.update(fm)
    c['pass_fp64'] = bool(c['nonfinite'] == 0 and c['fail'] == 0)
    if c['fail']:
        S = per_tok.size
        c['fail_by_q_block_192'] = [int(per_tok[i:i + 192].sum()) for i in range(0, S, 192)]
        c['fail_by_token_tail'] = {int(t): int(per_tok[t]) for t in np.nonzero(per_tok)[0][:12]}
    return c


def check(a):
    W = a.work.resolve(); S = W / f'ses-{a.ses}'
    meta = json.loads((S / 'meta.json').read_text())
    res = {}
    for name, m in meta.items():
        ent = m['entry']; r = dict(cfg=m['cfg'], kind=m['kind'], S=m['S'], BR=m['BR'], BC=m['BC'])
        ref = np.load(S / 'exp' / f'{name}.npy')
        raw = (S / 'req' / f'{name}.request').read_bytes()
        init = memoryview(raw)[len(raw) - (ent['scratch_offset'] + DDR):][:ent['scratch_offset']]
        outs = {}
        for br in ('gen', 'self'):
            f = S / 'pulled' / f'{name}.{br}.output'
            if not f.exists() or f.stat().st_size != ent['scratch_offset']:
                r[br] = dict(status='NO_OUTPUT' if (br == 'gen' or m['self']) else 'NOT_RUN')
                continue
            buf = memoryview(f.read_bytes())
            o = view(buf, ent, 'output')
            outs[br] = o
            mask = np.ones(ent['scratch_offset'], bool)
            for role in ent['roles']:
                mask[ent['offsets'][role]:ent['offsets'][role] + len(region(buf, ent, role))] = False
            ck = fp64(o, ref)
            ck['inputs_unchanged'] = all(bytes(region(buf, ent, x)) == bytes(region(init, ent, x)) for x in ('Q', 'K', 'V', 'mask'))
            ck['canary_bad'] = int(np.count_nonzero(np.frombuffer(bytes(buf), np.uint8)[mask] != 0xa5))
            ck['output_sha256'] = sha(o.tobytes())
            r[br] = ck
        if 'gen' in outs and 'self' in outs:
            r['gen_vs_self_bitwise'] = bool(np.array_equal(outs['gen'].view(np.uint32), outs['self'].view(np.uint32)))
            r['gen_vs_self_max_abs'] = float(np.nanmax(np.abs(outs['gen'].astype(np.float64) - outs['self'])))
        f = S / 'pulled' / f'{name}.ggml.out.bin'
        if m['ggml']:
            if f.exists() and f.stat().st_size == ref.size * 4:
                g = np.frombuffer(f.read_bytes(), np.float32).reshape(m['S'], 32, 128).transpose(1, 0, 2)
                r['ggml'] = fp64(g, ref)
                r['ggml']['output_sha256'] = sha(np.ascontiguousarray(g).tobytes())
            else:
                r['ggml'] = dict(status='NO_OUTPUT')
        res[name] = r
        def s(x):
            return x.get('status') or f"fail {x['fail']} rms {x['rms_rel']:.2e} mr {x['max_ratio']:.2f}"
        print(name, '| gen', s(r['gen']), '| self', s(r['self']), '| ggml', s(r['ggml']) if 'ggml' in r else '-',
              '| bitwise', r.get('gen_vs_self_bitwise'), flush=True)
    (S / 'result.json').write_text(json.dumps(res, indent=1) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=('data', 'check')); p.add_argument('work', type=Path); p.add_argument('ses')
    p.add_argument('--cfgs', nargs='*'); p.add_argument('--kinds', nargs='*')
    p.add_argument('--no-ggml', action='store_true')  # round 3: ggml already verified in r1/r2
    p.add_argument('--perf', nargs='*', default=[])  # cfg ids timed with --mode ab (3 alternating processes each)
    a = p.parse_args()
    data(a) if a.cmd == 'data' else check(a)


if __name__ == '__main__':
    main()
