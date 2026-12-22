"""dev-qfp-fix-full-rerun-20261210 session driver for the six compiler_run entries + gemm-packed probe (runs on buildhost;
numpy only).  Derived from tileweave/heldout/fa_dec_gdn_check/tool/remote/session.py (correctness) and
dev-workload-sweep-core-20261208/scripts/remote/remote_session.py (timing parse).

usage: session.py planc <work> <ses> [--pkgs pJ ...] [--ops OP ...] [--kinds K ...]   correctness plan (plan.txt)
       session.py planp <work> <ses> [--pkgs pJ ...]                                 performance plan (plan.txt)
       session.py mkreq <work> <ses> <name>     request (+ ggml inputs) of one correctness run -> <ses>/req, <ses>/gin
       session.py mkgp  <work> <ses> <name>     gemm-packed pack / gemm requests of one correctness run -> <ses>/reqp
       session.py mkbase <work> <ses> <cid>     base request (prepare.py seed-1234 'small') + ggml inputs of a perf config
       session.py check1 <work> <ses> <name>    compare the pulled outputs of one run, write <ses>/res/<name>.json, delete outputs
       session.py collect <work> <ses>          merge res/*.json (+ timing of a perf session) -> <ses>/result.json
Branches of a correctness run (same request): gen = generated entry, NEW generated-C policy (pkg-N, -disable-handle-qfp);
genO = generated entry, OLD policy (pkg-O, -DHEXAGON_GENERATED_C_FLAGS="-O3 -fno-lto -fno-strict-aliasing
-ffp-contract=off"); self = hand-written self kernel (baseline branch of pkg-N, only where the config has self);
ggml = upstream ggml-hexagon (once per (op, shape, kind)); gpA / gpPK = gemm_prefill_packed / gemm_pack_weight of the
gemm-packed probe (new policy).  Inputs: ref.inputs(op, shape, kind); 'small' = prepare.py's own request, unmodified.
Checks: FP64 criterion |err| <= 0.002 + 0.02|ref| (finite), rms relative error, zero-output pass fraction, inputs
unchanged, 0xa5 canaries; bitwise gen == self, gen == genO, gpA == gen; packed W bits == host pack_b32.
"""
import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ref as R
import sweeplib as L

DDR = 64 * 1024 * 1024
VTCM = 8 * 1024 * 1024
AXES = {'Y': ('row', 'col'), 'output': ('a', 'b', 'c'), 'S1': ('head', 'r', 'c')}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(W):
    m = json.loads((W / 'tool/matrix.json').read_text())
    return {c['id']: c for c in m['configs']}, {p['pkg']: p for p in m['packages']}, m


def ent_of(W, pid, entry):
    return json.loads((W / 'reg' / pid / 'manifest.json').read_text())[entry]


def region(buf, ent, role):
    spec = ent['specs'][role]
    n = int(np.prod(spec['shape'])) * np.dtype(spec['dtype']).itemsize
    return buf[ent['offsets'][role]:ent['offsets'][role] + n]


def view(buf, ent, role):
    spec = ent['specs'][role]
    return np.frombuffer(bytes(region(buf, ent, role)), dtype=spec['dtype']).reshape(spec['shape'])


def build_request(W, pid, cid, entry, kind, cfg):
    ent = ent_of(W, pid, entry)
    raw = bytearray((W / 'reg' / pid / 'package/requests' / f'{entry}.request').read_bytes())
    off = len(raw) - (ent['scratch_offset'] + DDR)
    gen = R.inputs(entry, cfg['shape'], kind)
    roles = R.ROLES[entry]
    if kind == 'small':
        slab = memoryview(raw)[off:]
        same = all(np.array_equal(view(slab, ent, r), gen[r].astype(ent['specs'][r]['dtype'])) for r in roles)
    else:
        for r in roles:
            b = np.ascontiguousarray(gen[r].astype(ent['specs'][r]['dtype'])).tobytes()
            assert len(b) == len(region(memoryview(raw)[off:], ent, r)), (r, len(b))
            raw[off + ent['offsets'][r]:off + ent['offsets'][r] + len(b)] = b
        same = None
    slab = memoryview(raw)[off:]
    chk = {r: view(slab, ent, r) for r in roles}
    assert all(np.array_equal(chk[r], gen[r].astype(ent['specs'][r]['dtype'])) for r in roles) or kind == 'small'
    for o in R.OUTS[entry]:
        assert np.isnan(view(slab, ent, o).astype(np.float32)).all()
    return raw, off, ent, chk, same


def ggml_convert(entry, arrays):
    res = {}
    for role in R.ROLES[entry]:
        a = arrays[role]
        if entry == 'gdn_decode':
            a = np.ascontiguousarray(a.transpose(0, 2, 1)) if role == 'S0' else a.astype(np.float32)
        res[role] = np.ascontiguousarray(a)
    return res


# ------------------------------------------------------------------------------------------------ plans
def ggml_owner(m):
    """(op, shape, kind) -> first config (matrix order) that runs ggml for it."""
    own = {}
    for c in m['configs']:
        for kind in R.KINDS[c['op']]:
            own.setdefault((c['op'], json.dumps(c['shape'], sort_keys=True), kind), c['id'])
    return own


def planc(a):
    W = a.work.resolve(); S = W / f'ses-{a.ses}'
    S.mkdir(parents=True, exist_ok=False)
    for d in ('req', 'reqp', 'gin', 'pulled', 'logs', 'meta', 'res'):
        (S / d).mkdir()
    cfg, pk, m = load(W)
    own = ggml_owner(m)
    lines = []
    for pid, p in pk.items():
        if a.pkgs and pid not in a.pkgs:
            continue
        if not ((W / f'pkg-N-{pid}.sha256').exists() and (W / f'pkg-O-{pid}.sha256').exists()):
            print('no package', pid); continue
        lines.append(f'pkg {pid}')
        for e in p['wanted']:
            if a.ops and e not in a.ops:
                continue
            cid = p['entries'][e]; c = cfg[cid]
            kinds = [k for k in R.KINDS[e] if not a.kinds or k in a.kinds]
            for kind in kinds:
                gg = int(own[(e, json.dumps(c['shape'], sort_keys=True), kind)] == cid)
                lines.append(f'run {pid} {cid}-{kind} {e} {int(c["self"])} {gg} {",".join(map(str, L.ggml_dims(c)))}')
            if c.get('packed') and (W / f'pkg-gp-{cid}.sha256').exists():
                lines.append(f'gpkg {cid}')
                lines += [f'gprun {cid} {cid}-{kind}-gp' for kind in kinds]
    (S / 'plan.txt').write_text('\n'.join(lines) + '\n')
    (S / 'meta/plan-args.json').write_text(json.dumps(vars(a), default=str) + '\n')
    print('plan lines', len(lines), 'runs', sum(l.startswith(('run', 'gprun')) for l in lines))


def planp(a):
    """Per package block: deploy pkg-N/pkg-O + base requests of its perf configs, clock gate, 3 timing rounds
    (variant order rotated per round), clean.  Variants: N = ab on pkg-N (generated new policy + self), O = ab on pkg-O
    (generated old policy + self), G = ggml (gemm_prefill: GT tiled weights; + GW plain W), A / PK = gemm-packed
    probe (gemm_prefill_packed / gemm_pack_weight) for headline packed configs."""
    W = a.work.resolve(); S = W / f'ses-{a.ses}'
    S.mkdir(parents=True, exist_ok=False)
    for d in ('req', 'reqp', 'gin', 'pulled', 'logs', 'meta', 'res'):
        (S / d).mkdir()
    cfg, pk, m = load(W)
    lines, meta = [], {}
    for pid, p in pk.items():
        if a.pkgs and pid not in a.pkgs:
            continue
        cids = [p['entries'][e] for e in p['wanted'] if cfg[p['entries'][e]]['perf']]
        if not cids or not (W / f'pkg-N-{pid}.sha256').exists():
            continue
        lines.append(f'pkg {pid}')
        for cid in cids:
            c = cfg[cid]
            vs = ['N', 'O', 'G']
            if c['op'] == 'gemm_prefill':
                vs.append('GW')
                if c.get('packed') and c['headline'] and (W / f'pkg-gp-{cid}.sha256').exists():
                    vs += ['A', 'PK']
            meta[cid] = dict(pid=pid, op=c['op'], variants=vs, dims=','.join(map(str, L.ggml_dims(c))), self=c['self'])
            lines.append(f'base {cid}')
            if 'A' in vs:
                lines.append(f'gpkg {cid}')
        lines.append(f'gate g-{pid} {cids[0]}')
        for r in (1, 2, 3):
            for cid in cids:
                vs = meta[cid]['variants']
                vs = vs if r == 1 else vs[::-1] if r == 2 else vs[1:] + vs[:1]
                for v in vs:
                    n = f'r{r}-{cid}-{v}'
                    if v == 'N': lines.append(f'ab {n} n {cid}')
                    elif v == 'O': lines.append(f'ab {n} o {cid}')
                    elif v == 'G': lines.append(f'ggml {n} {meta[cid]["op"]} {cid} {meta[cid]["dims"]}')
                    elif v == 'GW': lines.append(f'ggml {n} {meta[cid]["op"]} {cid} {meta[cid]["dims"]} --w-plain')
                    elif v == 'A': lines.append(f'gp {n} {cid}-gemm')
                    elif v == 'PK': lines.append(f'gp {n} {cid}-pack')
        lines.append('endpkg')
    if lines:   # end gate inside the last block (its package and base requests are still deployed)
        last = max(i for i, l in enumerate(lines) if l.startswith('gate '))
        lines.insert(len(lines) - 1, 'gate g-end ' + lines[last].split()[2])
    (S / 'plan.txt').write_text('\n'.join(lines) + '\n')
    (S / 'meta/perf.json').write_text(json.dumps(meta, indent=1) + '\n')
    print('plan lines', len(lines), 'configs', len(meta))


# ------------------------------------------------------------------------------------------------ requests
def mkreq(a):
    W = a.work.resolve(); S = W / f'ses-{a.ses}'
    cfg, pk, _ = load(W)
    cid, kind = a.name.split('-', 1)
    c = cfg[cid]; e = c['op']
    pid = next(p for p, x in pk.items() if x['entries'][e] == cid and e in x['wanted'])
    raw, off, ent, chk, same = build_request(W, pid, cid, e, kind, c)
    (S / 'req' / f'{a.name}.request').write_bytes(raw)
    gd = S / 'gin' / a.name
    gd.mkdir(exist_ok=True)
    for r, arr in ggml_convert(e, chk).items():
        (gd / f'{r}.bin').write_bytes(arr.tobytes())
    meta = dict(type='six', pid=pid, cid=cid, entry=e, kind=kind, shape=c['shape'], self=bool(c['self']), request_sha256=sha(bytes(raw)),
                input_sha256={r: sha(np.ascontiguousarray(chk[r]).tobytes()) for r in chk}, small_request_equals_generator=same)
    (S / 'meta' / f'{a.name}.json').write_text(json.dumps(meta, indent=1) + '\n')


def gp_requests(W, cid, x, w, outdir, stem):
    sys.path.insert(0, str(W / 'src/hexagon/probes/gemm-packed/tools'))
    import make_requests
    from pack_ref import pack_b32
    art = W / 'tool/gen' / cid
    if not (art / 'static').exists():
        (art / 'static').symlink_to('.')
    st = json.loads((W / 'tool/gen/gen-status.json').read_text())['configs'][cid]['packed']
    b = {k: dict(tensor_specs=v['tensor_specs']) for k, v in st.items()}
    pre = {k: make_requests.admit(art, k, 'static', b, VTCM)['workspace_bound'] for k in b}
    wp = pack_b32(w).reshape(w.shape)
    rq = dict(pack=make_requests.write_request(outdir / f'{stem}-pack.request', 6, [('W', w), ('Wp', np.full(w.shape, np.nan, 'float16'))], VTCM),
              gemm=make_requests.write_request(outdir / f'{stem}-gemm.request', 7,
                                               [('X', x), ('Wp', wp), ('Y', np.full([x.shape[0], w.shape[0]], np.nan, 'float32'))], VTCM))
    return rq, pre, sha(wp.tobytes())


def mkgp(a):
    W = a.work.resolve(); S = W / f'ses-{a.ses}'
    cfg, _, _ = load(W)
    cid, kind, _ = a.name.split('-')
    c = cfg[cid]
    arr = R.inputs('gemm_prefill', c['shape'], kind)
    x, w = arr['X'].astype(np.float16), arr['W'].astype(np.float16)
    rq, pre, wpsha = gp_requests(W, cid, x, w, S / 'reqp', a.name)
    meta = dict(type='gp', cid=cid, entry='gemm_prefill', kind=kind, shape=c['shape'], requests=rq, preflight=pre, wp_sha256=wpsha,
                input_sha256={'X': sha(x.tobytes()), 'W': sha(w.tobytes())})
    (S / 'meta' / f'{a.name}.json').write_text(json.dumps(meta, indent=1) + '\n')


def mkbase(a):
    """perf: base request of config <cid> (prepare.py's seed-1234 request, unmodified) -> req/<cid>.request, gin/<cid>,
    and for packed headline configs the gemm-packed requests reqp/<cid>-{pack,gemm}.request with the same X, W."""
    W = a.work.resolve(); S = W / f'ses-{a.ses}'
    cfg, pk, _ = load(W)
    cid = a.name; c = cfg[cid]; e = c['op']
    pid = next(p for p, x in pk.items() if x['entries'][e] == cid and e in x['wanted'])
    raw, off, ent, chk, same = build_request(W, pid, cid, e, 'small', c)
    (S / 'req' / f'{cid}.request').write_bytes(raw)
    gd = S / 'gin' / cid
    gd.mkdir(exist_ok=True)
    for r, arr in ggml_convert(e, chk).items():
        (gd / f'{r}.bin').write_bytes(arr.tobytes())
    meta = dict(type='base', pid=pid, cid=cid, entry=e, request_sha256=sha(bytes(raw)), small_request_equals_generator=same)
    if c.get('packed') and c['headline'] and (W / f'pkg-gp-{cid}.sha256').exists():
        meta['gp'], meta['gp_preflight'], _ = gp_requests(W, cid, np.ascontiguousarray(chk['X']), np.ascontiguousarray(chk['W']), S / 'reqp', cid)
    (S / 'meta' / f'base-{cid}.json').write_text(json.dumps(meta, indent=1) + '\n')


# ------------------------------------------------------------------------------------------------ checks
def fp64(actual, ref, axes):
    c = R.compare(actual, ref)
    c['pass_fp64'] = bool(c['nonfinite'] == 0 and c['fail'] == 0)
    if c['fail'] or c['nonfinite']:
        bad = ~(np.abs(np.asarray(actual, np.float64) - ref) <= R.ATOL + R.RTOL * np.abs(ref))
        loc = {}
        for ax in range(min(bad.ndim, len(axes))):
            cnt = bad.sum(axis=tuple(i for i in range(bad.ndim) if i != ax))
            nz = np.nonzero(cnt)[0]
            loc[f'{axes[ax]}{ax}'] = dict(n_with_fail=int(nz.size), first=int(nz[0]) if nz.size else None,
                                          last=int(nz[-1]) if nz.size else None, top=[[int(i), int(cnt[i])] for i in np.argsort(-cnt)[:5] if cnt[i]])
        c['where'] = loc
    return c


def check_six(W, S, name, m, cfg):
    c = cfg[m['cid']]; e = m['entry']
    raw, off, ent, chk, same = build_request(W, m['pid'], m['cid'], e, m['kind'], c)
    r = dict(type='six', cid=m['cid'], pid=m['pid'], entry=e, kind=m['kind'], shape=m['shape'], self_enabled=m['self'],
             inputs_match_mkreq=bool({k: sha(np.ascontiguousarray(v).tobytes()) for k, v in chk.items()} == m['input_sha256']
                                     and sha(bytes(raw)) == m['request_sha256']),
             small_request_equals_generator=same, branches={})
    arr = {k: np.asarray(v) for k, v in chk.items()}
    ref = R.oracle(e, arr)
    init = memoryview(raw)[off:][:ent['scratch_offset']]
    outs = {}
    for br in ('gen', 'genO', 'self'):
        f = S / 'pulled' / f'{name}.{br}.output'
        if br == 'self' and not m['self']:
            continue
        if not f.exists() or f.stat().st_size != ent['scratch_offset']:
            r['branches'][br] = dict(status='NO_OUTPUT', size=f.stat().st_size if f.exists() else None)
            continue
        buf = memoryview(f.read_bytes())
        mask = np.ones(ent['scratch_offset'], bool)
        for role in ent['roles']:
            mask[ent['offsets'][role]:ent['offsets'][role] + len(region(buf, ent, role))] = False
        ck = {}
        for o in R.OUTS[e]:
            x = view(buf, ent, o)
            outs[(br, o)] = x
            ck[o] = fp64(x, ref[o].reshape(x.shape), AXES[o])
            ck[o]['output_sha256'] = sha(x.tobytes())
        ck['inputs_unchanged'] = all(bytes(region(buf, ent, x)) == bytes(region(init, ent, x)) for x in R.ROLES[e])
        ck['canary_bad'] = int(np.count_nonzero(np.frombuffer(bytes(buf), np.uint8)[mask] != 0xa5))
        ck['pass'] = bool(all(ck[o]['pass_fp64'] for o in R.OUTS[e]) and ck['inputs_unchanged'] and not ck['canary_bad'])
        r['branches'][br] = ck
    for other in ('self', 'genO'):
        if all(('gen', o) in outs and (other, o) in outs for o in R.OUTS[e]):
            r[f'gen_vs_{other}_bitwise'] = all(bool(np.array_equal(outs[('gen', o)].view(np.uint8), outs[(other, o)].view(np.uint8))) for o in R.OUTS[e])
            r[f'gen_vs_{other}_max_abs'] = max(float(np.nanmax(np.abs(outs[('gen', o)].astype(np.float64) - outs[(other, o)]))) for o in R.OUTS[e])
    f = S / 'pulled' / f'{name}.ggml.out.bin'
    if f.exists():
        try:
            g = L.ggml_views(c, f.read_bytes())
            gc = {}
            for o, x in g.items():
                rr = ref[o].reshape(x.shape) / (math.sqrt(128) if (e == 'gdn_decode' and o == 'output') else 1.0)
                gc[o] = fp64(x, rr, AXES[o])
            gc['pass'] = all(gc[o]['pass_fp64'] for o in g)
            r['branches']['ggml'] = gc
        except Exception as exc:
            r['branches']['ggml'] = dict(status=f'BAD_OUTPUT {type(exc).__name__}: {exc}', size=f.stat().st_size, **{'pass': False})
    r['zero_pass_frac'] = max(R.compare(np.zeros_like(ref[o]), ref[o])['zero_pass_frac'] for o in R.OUTS[e])
    return r, outs


def check_gp(W, S, name, m, cfg):
    sys.path.insert(0, str(W / 'src/hexagon/probes/gemm-packed/tools'))
    from pack_ref import pack_b32
    c = cfg[m['cid']]
    arr = R.inputs('gemm_prefill', c['shape'], m['kind'])
    x, w = arr['X'].astype(np.float16), arr['W'].astype(np.float16)
    ref = R.oracle('gemm_prefill', dict(X=x, W=w))['Y']
    r = dict(type='gp', cid=m['cid'], entry='gemm_prefill', kind=m['kind'], shape=m['shape'], branches={},
             inputs_match_mkgp=bool(sha(x.tobytes()) == m['input_sha256']['X'] and sha(w.tobytes()) == m['input_sha256']['W']))
    pk, gm = m['requests']['pack'], m['requests']['gemm']
    f = S / 'pulled' / f'{name}.gpA.output'
    if f.exists() and f.stat().st_size == gm['scratch_offset']:
        o = f.read_bytes()
        y = np.frombuffer(o[gm['offsets']['Y']:gm['offsets']['Y'] + gm['bytes']['Y']], np.float32).reshape(ref.shape)
        ck = dict(Y=fp64(y, ref, AXES['Y']))
        ck['Y']['output_sha256'] = sha(y.tobytes())
        ck['pass'] = ck['Y']['pass_fp64']
        r['branches']['gpA'] = ck
        r['gpA_Y_sha256'] = ck['Y']['output_sha256']
    else:
        r['branches']['gpA'] = dict(status='NO_OUTPUT', **{'pass': False})
    f = S / 'pulled' / f'{name}.gpPK.output'
    if f.exists() and f.stat().st_size == pk['scratch_offset']:
        o = f.read_bytes()
        wp = np.frombuffer(o[pk['offsets']['Wp']:pk['offsets']['Wp'] + pk['bytes']['Wp']], np.uint16)
        r['branches']['gpPK'] = {'pass': bool(np.array_equal(wp, pack_b32(w).view(np.uint16).ravel())), 'packed_sha256': sha(wp.tobytes())}
    else:
        r['branches']['gpPK'] = dict(status='NO_OUTPUT', **{'pass': False})
    r['zero_pass_frac'] = R.compare(np.zeros_like(ref), ref)['zero_pass_frac']
    return r


def check1(a):
    W = a.work.resolve(); S = W / f'ses-{a.ses}'
    cfg, _, _ = load(W)
    name = a.name
    m = json.loads((S / 'meta' / f'{name}.json').read_text())
    try:
        if m['type'] == 'six':
            r, _ = check_six(W, S, name, m, cfg)
        else:
            r = check_gp(W, S, name, m, cfg)
    except Exception as exc:
        import traceback
        r = dict(type=m['type'], cid=m['cid'], kind=m['kind'], error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc()[-1500:])
    for f in (S / 'pulled').glob(f'{name}.*'):
        if f.suffix in ('.output', '.bin'):
            f.unlink()
    (S / 'res' / f'{name}.json').write_text(json.dumps(r, indent=1) + '\n')

    def s(x):
        if 'status' in x:
            return x['status']
        return ' '.join(f"{o}:fail {x[o]['fail']} rms {x[o]['rms_rel']:.1e}" for o in ('Y', 'output', 'S1') if o in x) or str(x.get('pass'))
    print(name, ' | '.join(f'{b} {s(x)}' for b, x in r.get('branches', {}).items()), '| bitwise self', r.get('gen_vs_self_bitwise'),
          'genO', r.get('gen_vs_genO_bitwise'), '| zp %.3f' % r.get('zero_pass_frac', -1), r.get('error', ''), flush=True)


# ------------------------------------------------------------------------------------------------ collect
def out_txt(S, n):
    f = S / 'logs' / f'{n}.stdout'
    return f.read_text(errors='replace') if f.exists() else ''


def perf_collect(S):
    meta = json.loads((S / 'meta/perf.json').read_text())
    res = {}
    for cid, m in meta.items():
        rc = dict(op=m['op'], pid=m['pid'], self=m['self'], variants={})
        cols = {}
        for v in m['variants']:
            for r in (1, 2, 3):
                n = f'r{r}-{cid}-{v}'; t = out_txt(S, n)
                ex = re.search(r'EXIT=(\d+)', t)
                sh = re.search(r'OUTSHA (\w+)', t)
                if v in ('N', 'O'):
                    try:
                        tj = json.loads((S / 'pulled' / f'{n}.timing.json').read_text())
                        for br, col in (('generated', 'gen' if v == 'N' else 'genO'), ('baseline', 'self' if v == 'N' else 'self_inO')):
                            cols.setdefault(col, []).append(dict(run=n, samples=tj[br]['times_us'], median=tj[br]['median_us'],
                                                                 exit=int(ex.group(1)) if ex else None, out_sha=sh.group(1) if sh else None))
                    except Exception as exc:
                        for col in (('gen', 'self') if v == 'N' else ('genO', 'self_inO')):
                            cols.setdefault(col, []).append(dict(run=n, samples=[], median=None, exit=int(ex.group(1)) if ex else None,
                                                                 err=f'{type(exc).__name__}', status=' | '.join(l for l in t.splitlines() if 'status=' in l)[:300]))
                elif v in ('A', 'PK'):
                    try:
                        tj = json.loads((S / 'pulled' / f'{n}.timing.json').read_text())
                        cols.setdefault(v, []).append(dict(run=n, samples=tj['times_us'], median=tj['median_us'], clock=tj.get('clock'),
                                                           exit=int(ex.group(1)) if ex else None))
                    except Exception as exc:
                        cols.setdefault(v, []).append(dict(run=n, samples=[], median=None, err=f'{type(exc).__name__}'))
                else:
                    sm = [float(x) for x in re.findall(r'^SAMPLE .* op_us=(\d+)', t, re.M)]
                    rr = re.search(r'^RESULT .*', t, re.M)
                    ok = bool(rr and ' rc=0 ' in rr.group(0)) and 'TEARDOWN_DONE rc=0' in t
                    cols.setdefault(v, []).append(dict(run=n, samples=sm, median=statistics.median(sm) if (sm and ok) else None,
                                                       result_rc0=bool(rr and ' rc=0 ' in rr.group(0)), teardown_done='TEARDOWN_DONE rc=0' in t,
                                                       supported=(re.search(r'supported=(\d)', t) or [None, None])[1],
                                                       out_sha=sh.group(1) if sh else None))
        for col, procs in cols.items():
            good = [p for p in procs if p['median'] is not None and len(p['samples']) == 20]
            rc['variants'][col] = dict(processes=procs, n_good=len(good),
                                       median_of_medians_us=statistics.median(p['median'] for p in good) if len(good) == 3 else None,
                                       min_us=min(min(p['samples']) for p in good) if good else None,
                                       process_medians_us=[p['median'] for p in procs])
        res[cid] = rc
    return res


def collect(a):
    W = a.work.resolve(); S = W / f'ses-{a.ses}'
    drv = (S / 'logs/driver.log').read_text() if (S / 'logs/driver.log').exists() else ''
    marker = (S / 'device.done').read_text().strip() if (S / 'device.done').exists() else 'NO_MARKER'
    out = dict(session=a.ses, marker=marker, clock_gates=re.findall(r'clock gate [^\n]*', drv), clock_stops=re.findall(r'CLOCK[^\n]*', drv),
               hangs=re.findall(r'HANG[^\n]*', drv), lock=re.findall(r'\[[^\]]*\] lock[^\n]*', drv), cleanup=re.findall(r'device dir removed[^\n]*', drv),
               mismatch=re.findall(r'[^\n]*MISMATCH[^\n]*', drv), runs={})
    for f in sorted((S / 'res').glob('*.json')):
        out['runs'][f.stem] = json.loads(f.read_text())
    if (S / 'meta/perf.json').exists():
        out['perf'] = perf_collect(S)
    planned = [l.split()[2] if l.startswith('run') else l.split()[2] for l in (S / 'plan.txt').read_text().splitlines() if l.startswith(('run ', 'gprun '))]
    out['planned_runs'] = len(planned)
    out['missing_runs'] = [n for n in planned if n not in out['runs']]
    (S / 'result.json').write_text(json.dumps(out, indent=1) + '\n')
    print('collected', len(out['runs']), 'runs; missing', len(out['missing_runs']), 'marker', marker)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=('planc', 'planp', 'mkreq', 'mkgp', 'mkbase', 'check1', 'collect'))
    p.add_argument('work', type=Path); p.add_argument('ses'); p.add_argument('name', nargs='?')
    p.add_argument('--pkgs', nargs='*'); p.add_argument('--ops', nargs='*'); p.add_argument('--kinds', nargs='*')
    a = p.parse_args()
    dict(planc=planc, planp=planp, mkreq=mkreq, mkgp=mkgp, mkbase=mkbase, check1=check1, collect=collect)[a.cmd](a)


if __name__ == '__main__':
    main()
