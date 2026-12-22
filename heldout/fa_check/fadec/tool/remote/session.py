"""dev-fa-realinput-20261210 r4 fadec session driver (copy of fa_dec_gdn_check session.py + --perf-rounds timing plan).

usage: session.py plan  <work> <ses> [--pkgs ID ...] [--fa-kinds K ...] [--gdn-kinds K ...]   plan.txt (no data)
       session.py mkreq <work> <ses> <name>    request (+ ggml inputs) of one run into <ses>/req, <ses>/gin/<name>
       session.py check <work> <ses>           compare pulled outputs, write <ses>/result.json
Request of kind 'small' = compiler_run/prepare.py's own seed-1234 request (unmodified); every other kind is the same
file with the input regions overwritten by ref.fa_inputs / ref.gdn_inputs (canaries, scratch and output NaN poison
untouched).  Requests are built just before their push and deleted after the run; check rebuilds the inputs from the
same deterministic generator and verifies them against the sha256 recorded by mkreq.
Checks per output: FP64 criterion |err| <= 0.002 + 0.02|ref| (finite), rms relative error, failure locations;
compiler_run branches additionally: inputs unchanged, 0xa5 canaries; generated vs self bitwise; ggml vs FP64.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ref as R

DDR = 64 * 1024 * 1024
PERF_ENTRIES = ['gemm_prefill', 'fa_prefill', 'fa_decode', 'gdn_prefill']
ROLES = {'fa_decode': ('Q', 'K', 'V', 'mask'), 'gdn_prefill': ('Q', 'K', 'V', 'gates', 'betas', 'S0')}
OUTS = {'fa_decode': ('output',), 'gdn_prefill': ('output', 'S1')}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def region(buf, ent, role):
    spec = ent['specs'][role]
    n = int(np.prod(spec['shape'])) * np.dtype(spec['dtype']).itemsize
    return buf[ent['offsets'][role]:ent['offsets'][role] + n]


def view(buf, ent, role):
    spec = ent['specs'][role]
    return np.frombuffer(bytes(region(buf, ent, role)), dtype=spec['dtype']).reshape(spec['shape'])


def matrix(W):
    return {c['id']: c for c in json.loads((W / 'tool/matrix.json').read_text())['configs']}


def inputs(entry, n, kind):
    return R.fa_inputs(n, kind) if entry == 'fa_decode' else R.gdn_inputs(n, kind)


def build_request(W, pid, entry, kind, n):
    ent = json.loads((W / 'reg' / pid / 'manifest.json').read_text())[entry]
    raw = bytearray((W / 'reg' / pid / 'package/requests' / f'{entry}.request').read_bytes())
    off = len(raw) - (ent['scratch_offset'] + DDR)
    slab = memoryview(raw)[off:]
    gen = inputs(entry, n, kind)
    if kind == 'small':
        inp = {r: view(slab, ent, r) for r in ROLES[entry]}
        same = all(np.array_equal(inp[r], gen[r].astype(ent['specs'][r]['dtype'])) for r in inp)
    else:
        for r in ROLES[entry]:
            b = np.ascontiguousarray(gen[r].astype(ent['specs'][r]['dtype'])).tobytes()
            assert len(b) == len(region(slab, ent, r)), (r, len(b))
            raw[off + ent['offsets'][r]:off + ent['offsets'][r] + len(b)] = b
        same = None
    slab = memoryview(raw)[off:]
    chk = {r: view(slab, ent, r) for r in ROLES[entry]}
    if kind != 'small':
        assert all(np.array_equal(chk[r], gen[r].astype(ent['specs'][r]['dtype'])) for r in chk)
    for o in OUTS[entry]:
        assert np.isnan(view(slab, ent, o)).all()
    return raw, off, ent, chk, same


def plan(a):
    W = a.work.resolve(); S = W / f'ses-{a.ses}'
    S.mkdir(parents=True, exist_ok=False)
    for d in ('req', 'gin', 'pulled', 'logs', 'meta'):
        (S / d).mkdir()
    lines, ggml_done = [], set()
    for pid, c in matrix(W).items():
        if a.pkgs and pid not in a.pkgs:
            continue
        if not (W / f'pkg-{pid}.sha256').exists():
            print('no package', pid); continue
        lines.append(f'pkg {pid}')
        for entry, n, kinds in (('fa_decode', c['kv'], a.fa_kinds or R.FA_KINDS),
                                ('gdn_prefill', c.get('gdn'), a.gdn_kinds or R.GDN_KINDS)):
            if not n or kinds == ['none']:
                continue
            for kind in kinds:
                name = f'{pid}-{entry}-{kind}'
                gkey = (entry, n, kind)
                gg = int(gkey not in ggml_done); ggml_done.add(gkey)
                dims = f'{n},1,32,8,128' if entry == 'fa_decode' else f'{n},16,32,128'
                lines.append(f'run {pid} {name} {entry} {c["self"]} {gg} {dims}')
    # r4: same-session timing (default-flag vs -disable-handle-qfp packages), clock-poll gate before and after
    perf = [pid for pid, c in matrix(W).items() if c.get('perf') and (W / f'pkg-{pid}.sha256').exists()]
    if a.perf_rounds and perf:
        lines += [f'pkg {perf[0]}', 'cpgate cp-start fa_prefill']
        for r in range(1, a.perf_rounds + 1):
            order = perf if r % 2 else perf[::-1]
            for pid in order:
                lines.append(f'pkg {pid}')
                ents = PERF_ENTRIES if r % 2 else PERF_ENTRIES[::-1]
                lines += [f'perf {pid} {e} r{r}-{pid}-{e}' for e in ents]
        lines.append('cpgate cp-end fa_prefill')
    (S / 'plan.txt').write_text('\n'.join(lines) + '\n')
    print('plan lines', len(lines))


def mkreq(a):
    W = a.work.resolve(); S = W / f'ses-{a.ses}'
    pid, entry, kind = a.name.split('-', 2)
    c = matrix(W)[pid]
    n = c['kv'] if entry == 'fa_decode' else c['gdn']
    raw, off, ent, chk, same = build_request(W, pid, entry, kind, n)
    (S / 'req' / f'{a.name}.request').write_bytes(raw)
    gd = S / 'gin' / a.name
    gd.mkdir(exist_ok=True)
    for r in ROLES[entry]:
        (gd / f'{r}.bin').write_bytes(np.ascontiguousarray(chk[r]).tobytes())
    meta = dict(pid=pid, entry=entry, kind=kind, n=n, fd=c['fd'], self=bool(c['self']), request_sha256=sha(bytes(raw)),
                input_sha256={r: sha(chk[r].tobytes()) for r in chk}, small_request_equals_generator=same, entry_layout=ent)
    (S / 'meta' / f'{a.name}.json').write_text(json.dumps(meta, indent=1) + '\n')


def fp64(actual, ref, axes):
    c = R.compare(actual, ref)
    c['pass_fp64'] = bool(c['nonfinite'] == 0 and c['fail'] == 0)
    if c['fail'] or c['nonfinite']:
        c['where'] = R.fail_where(actual, ref, axes)
    return c


AXES = {('fa_decode', 'output'): ('head', 'col'), ('gdn_prefill', 'output'): ('token', 'head', 'col'),
        ('gdn_prefill', 'S1'): ('head', 'v_row', 'k_col')}


def check(a):
    W = a.work.resolve(); S = W / f'ses-{a.ses}'
    res = {}
    for mf in sorted((S / 'meta').glob('*.json')):
        m = json.loads(mf.read_text()); name = mf.stem; entry = m['entry']
        raw, off, ent, chk, same = build_request(W, m['pid'], entry, m['kind'], m['n'])
        r = dict(pid=m['pid'], entry=entry, kind=m['kind'], n=m['n'], fd=m['fd'],
                 inputs_match_mkreq=bool({k: sha(v.tobytes()) for k, v in chk.items()} == m['input_sha256'] and sha(bytes(raw)) == m['request_sha256']),
                 small_request_equals_generator=same)
        arr = {k: v for k, v in chk.items()}
        ref = {'output': R.fa_oracle(arr)} if entry == 'fa_decode' else R.gdn_oracle(arr)
        init = memoryview(raw)[off:][:ent['scratch_offset']]
        outs = {}
        for br in ('gen', 'self'):
            f = S / 'pulled' / f'{name}.{br}.output'
            if not f.exists() or f.stat().st_size != ent['scratch_offset']:
                r[br] = dict(status='NO_OUTPUT' if (br == 'gen' or m['self']) else 'NOT_RUN')
                continue
            buf = memoryview(f.read_bytes())
            mask = np.ones(ent['scratch_offset'], bool)
            for role in ent['roles']:
                mask[ent['offsets'][role]:ent['offsets'][role] + len(region(buf, ent, role))] = False
            ck = {}
            for o in OUTS[entry]:
                x = view(buf, ent, o)
                outs[(br, o)] = x
                ck[o] = fp64(x, ref[o].reshape(x.shape), AXES[(entry, o)])
                ck[o]['output_sha256'] = sha(x.tobytes())
            ck['inputs_unchanged'] = all(bytes(region(buf, ent, x)) == bytes(region(init, ent, x)) for x in ROLES[entry])
            ck['canary_bad'] = int(np.count_nonzero(np.frombuffer(bytes(buf), np.uint8)[mask] != 0xa5))
            r[br] = ck
        if any(k[0] == 'self' for k in outs) and any(k[0] == 'gen' for k in outs):
            r['gen_vs_self_bitwise'] = {o: bool(np.array_equal(outs[('gen', o)].view(np.uint32), outs[('self', o)].view(np.uint32)))
                                        for o in OUTS[entry]}
            r['gen_vs_self_max_abs'] = {o: float(np.nanmax(np.abs(outs[('gen', o)].astype(np.float64) - outs[('self', o)])))
                                        for o in OUTS[entry]}
        f = S / 'pulled' / f'{name}.ggml.out.bin'
        if f.exists():
            g = np.frombuffer(f.read_bytes(), np.float32)
            gc = {}
            if entry == 'fa_decode' and g.size == 32 * 128:
                gc['output'] = fp64(g.reshape(32, 128), ref['output'], AXES[(entry, 'output')])
            elif entry == 'gdn_prefill' and g.size == m['n'] * 32 * 128 + 32 * 128 * 128:
                gc['output'] = fp64(g[:m['n'] * 4096].reshape(m['n'], 32, 128), ref['output'], AXES[(entry, 'output')])
                st = g[m['n'] * 4096:].reshape(32, 128, 128)
                gc['S1'] = fp64(st, ref['S1'], AXES[(entry, 'S1')])
                gc['S1_if_transposed'] = R.compare(st.transpose(0, 2, 1), ref['S1'])
            else:
                gc['status'] = f'BAD_SIZE {g.size}'
            r['ggml'] = gc
        res[name] = r

        def s(x):
            if 'status' in x:
                return x['status']
            return ' '.join(f"{o}:fail {x[o]['fail']} rms {x[o]['rms_rel']:.1e}" for o in OUTS[entry] if o in x)
        print(name, '| gen', s(r['gen']), '| self', s(r['self']), '| ggml', s(r['ggml']) if 'ggml' in r else '-',
              '| bitwise', r.get('gen_vs_self_bitwise'), '| in', r['inputs_match_mkreq'], flush=True)
    (S / 'result.json').write_text(json.dumps(res, indent=1) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=('plan', 'mkreq', 'check')); p.add_argument('work', type=Path); p.add_argument('ses')
    p.add_argument('name', nargs='?')
    p.add_argument('--pkgs', nargs='*'); p.add_argument('--fa-kinds', nargs='*'); p.add_argument('--gdn-kinds', nargs='*')
    p.add_argument('--perf-rounds', type=int, default=0)
    a = p.parse_args()
    dict(plan=plan, mkreq=mkreq, check=check)[a.cmd](a)


if __name__ == '__main__':
    main()
