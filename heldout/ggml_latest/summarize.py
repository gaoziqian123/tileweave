"""dev-ggml-latest-baseline-20261210: build summary.json + baseline-table.txt from the session logs (dev host).

new ggml us   = median over the 3 timing processes (r1..r3) of each process's op_median_us (DSP qtimer, sum of the
                profile-op lines of one graph_compute; warmup 3 + 20 samples); the gate process is reported apart
old ggml us   = existing values: 12-08 sweep (dev-workload-sweep-core-20261208/sweep.csv) and 12-09 evening rerun
                (dev-qfp-fix-full-rerun-20261210/perf-table.txt); the source is named per row.  KDA / Mamba2 "old" =
                the 12-09 hvx column (KDA: ggml HTP KDA code in the frozen ref probe; Mamba2: our HVX port of the ggml
                CPU loop) - NOT ggml-hexagon itself; DSA had no ggml baseline
anchor us     = old ggml (5aeac37a3) re-measured in the same session (same method)
ours us       = existing records only (no re-measurement): 12-10 perf-table where present, else 12-08 sweep.csv (GEMM,
                GDN timings stay valid per docs/measurement-record-20261210-zh.md section 7)
ratio         = new ggml us / ours us (> 1: ours faster), same convention as sweep.csv "speedup"
usage: python3 summarize.py <results dir>
"""
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan as PL  # noqa: E402

RES = Path(sys.argv[1])
BR = RES.parent
SWEEP = BR / 'dev-workload-sweep-core-20261208/sweep.csv'
PERF = BR / 'dev-qfp-fix-full-rerun-20261210/perf-table.txt'
RX = re.compile(r'RESULT tag=(\S+) op=(\S+) rc=(-?\d+) .*?samples=(\d+) wall_median_us=(\S+) .*?op_median_us=(\S+) op_min_us=(\S+) '
                r'batch_median_us=(\S+) op_samples=(\d+) mhz_median=(\S+)(?: mhz_min=(\S+) n_ops_min=(\d+) n_ops_max=(\d+))?.*?nonfinite=(\d+) inputs_unchanged=(\d)')


def gm(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


# Sessions that enter the table (2026-12-11).  Excluded: smoke/clock probes (no timing batch), c-attn and c-gemm (session-id
# collision, data not clean; rerun as d-attn / d-gemm), c-newops2-fail (gate sampler failure).  b-newops entries whose tag
# also appears in a later listed session are superseded by the later one (the T2048 gate).
SESSIONS = ['b-newops', 'c-newops2b', 'd-attn', 'd-gemm', 'c-corr']


def gate_healthy(lines):
    cnt = [re.search(r'samples (\d+); core 2112 MHz samples (\d+), of them HMX 1785.6 MHz (\d+)', x) for x in lines]
    cnt = [tuple(map(int, m.groups())) for m in cnt if m]
    if not cnt:
        return False
    a, c, g = cnt[0]
    if a > 0 and c > 0 and c == g:
        return True
    return c > 0 and g > 0 and any('POWER-UP RAMP' in x for x in lines)    # rule ramp50 (logged in driver.log)


def parse_sessions():
    procs = {}
    files = []
    for ses in SESSIONS:
        for f in sorted(RES.glob(f'sessions/{ses}/logs/*.stdout')):
            if '.try1.' in f.name:
                continue
            files.append(f)
    latest = {}
    for f in files:
        latest[f.stem] = f.parts[-3]
    files = [f for f in files if latest[f.stem] == f.parts[-3]]
    for f in files:
        txt = f.read_text(errors='replace')
        m = RX.search(txt)
        tag = f.stem
        rec = dict(session=f.parts[-3], file=str(f.relative_to(RES)), exit=None, supported=None, kernel=None)
        e = re.search(r'EXIT=(\d+)', txt) or re.search(r'WORK_EXIT=(\d+)', txt)
        rec['exit'] = int(e.group(1)) if e else None
        s = re.search(r'SUPPORTS_OP op=\S+ ggml_op=(\S+) supported=(\d)', txt)
        if s:
            rec['ggml_op'] = s.group(1); rec['supported'] = int(s.group(2))
        k = re.search(r'^KERNEL (.*)$', txt, re.M)
        if k:
            rec['kernel'] = k.group(1).strip()
        else:
            p = re.search(r'^PROFILE_LINE .*profile-op (.*?)\|usec', txt, re.M)
            if p:
                rec['kernel'] = p.group(1).strip()
        if m:
            rec.update(rc=int(m.group(3)), samples=int(m.group(4)), wall_median_us=float(m.group(5)), op_median_us=float(m.group(6)),
                       op_min_us=float(m.group(7)), batch_median_us=float(m.group(8)), mhz_median=float(m.group(10)),
                       mhz_min=float(m.group(11)) if m.group(11) else None,
                       n_ops=(int(m.group(12)), int(m.group(13))) if m.group(12) else None,
                       nonfinite=int(m.group(14)), inputs_unchanged=int(m.group(15)))
        g = re.findall(r'clock gate [^\n]*', (f.parent / 'driver.log').read_text()) if (f.parent / 'driver.log').exists() else []
        rec['clock'] = [x for x in g if f' {tag}:' in x]
        if tag.startswith('g-') or tag.startswith('end-g-'):
            rec['clock_ok'] = gate_healthy(rec['clock'])
        procs.setdefault(tag, []).append(rec)
    return procs


def old_values():
    old = {}
    with open(SWEEP) as fh:
        for r in csv.DictReader(fh):
            cid, op = r['config_id'], r['op']
            if not r['baseline_us']:
                continue
            col = 'W' if 'plain W' in r['baseline_name'] else 'T'
            key = (cid, col if op.startswith('gemm_prefill') else 'T')
            old.setdefault(key, {})['1208'] = float(r['baseline_us'])
            old[key]['ours_1208'] = float(r['ours_us'])
    sec = None
    for l in PERF.read_text().splitlines():
        p = l.split()
        if l.startswith('dev-qfp-fix-full-rerun-20261210 core'):
            sec = 'core'
        elif l.startswith('dev-qfp-fix-full-rerun-20261210 newops'):
            sec = 'new'
        if not p or p[0] in ('cfg', 'op'):
            continue
        if sec == 'core' and len(p) >= 10 and p[1] in PL.__dict__.get('OPS', ('fa_decode', 'fa_prefill', 'gemm_prefill', 'gemm_decode', 'gdn_prefill', 'gdn_decode')):
            cid = p[0]
            old.setdefault((cid, 'T'), {})['ours_1210'] = float(p[3])
            if p[9] != '-':
                old[(cid, 'T')]['1209'] = float(p[9])
            gw = re.search(r'GW=(\S+)', l)
            if gw:
                old.setdefault((cid, 'W'), {})['1209'] = float(gw.group(1))
                old[(cid, 'W')]['ours_1210'] = float(p[3])
            a = re.search(r' A=(\S+)', l)
            if a:
                old[(cid, 'T')]['ours_1210_packed'] = float(a.group(1))
        elif sec == 'new' and len(p) >= 9 and p[0] in ('kda', 'ssd', 'dsa'):
            cid = f'{p[0]}_{p[1]}'
            if cid.endswith('#2'):
                continue
            gen = p[2] if p[2] != '-' else p[4]          # KDA final configuration = genOLD column (old flags)
            d = old.setdefault((cid, 'T'), {})
            d['ours_1210'] = float(gen)
            d['ours_1210_col'] = 'gen' if p[2] != '-' else 'genOLD(=final config for KDA)'
            if p[8] != '-':
                d['hvx_1209'] = float(p[8])
    return old


TUNED = {'FA0': 'FT256', 'FA1': 'FT512', 'FA2': 'FT960', 'FA3': 'FAT2', 'FA4': 'FT2048', 'FA5': 'FT4096', 'FA6': 'FTH16S512',
         'FA7': 'FTH16S1024', 'FA9': 'FTH12S1024'}


def main():
    procs = parse_sessions()
    old = old_values()

    def med(prefix_cid, v):
        xs = [r for t, rr in procs.items() for r in rr if re.fullmatch(rf'r[123]-{re.escape(prefix_cid)}-{v}', t)]
        ok = [r for r in xs if r.get('rc') == 0 and r.get('op_median_us') and not math.isnan(r['op_median_us'])]
        return (statistics.median([r['op_median_us'] for r in ok]) if ok else None), xs

    rows = []
    blocks = [('gemm_prefill', c, PL.core_dims(PL.CFG[c])) for c in PL.GEMM_P] + [('gemm_decode', c, PL.core_dims(PL.CFG[c])) for c in PL.GEMM_D] + \
             [('fa_prefill', c, PL.core_dims(PL.CFG[c])) for c in PL.FA_P] + [('fa_decode', c, PL.core_dims(PL.CFG[c])) for c in PL.FA_D] + \
             [('gdn_prefill', c, PL.core_dims(PL.CFG[c])) for c in PL.GDN_P] + [('gdn_decode', c, PL.core_dims(PL.CFG[c])) for c in PL.GDN_D] + \
             [('kda', f'kda_{d}', f'{t},{h},128') for d, t, h in PL.KDA] + [('ssd', f'ssd_{d}', f'{t},{h},{g},64,128') for d, t, h, g in PL.SSD] + \
             [('dsa', f'dsa_{d}', PL.dsa_dims(d)) for d in PL.DSA]
    for op, cid, dims in blocks:
        cols = [('T', 'NT', 'OT'), ('W', 'NW', 'OW')] if op == 'gemm_prefill' else [('T', 'NT' if op == 'gemm_decode' else 'N', 'OT' if op == 'gemm_decode' else 'O')]
        for col, nv, ov in cols:
            new, xs = med(cid, nv)
            anc, axs = med(cid, ov)
            gate = [r for t, rr in procs.items() for r in rr if t in (f'g-{cid}-{nv}', f'g-{cid}-{"NT" if op == "gemm_prefill" else nv}', f'g-{cid}-N')]
            gate_ok = bool(gate) and all(r.get('clock_ok') for r in gate)
            if not gate_ok:
                new = None; anc = None
            o = old.get((cid, col), {})
            ours, ours_src = None, None
            if op == 'gemm_prefill':
                if col == 'W':
                    ours, ours_src = (o.get('ours_1210'), '12-10 perf-table (runtime W)') if o.get('ours_1210') else (o.get('ours_1208'), '12-08 sweep (runtime W)')
                else:
                    ot = old.get((cid, 'T'), {})
                    ours, ours_src = (ot.get('ours_1210_packed'), '12-10 perf-table (prepacked, A=)') if ot.get('ours_1210_packed') else (ot.get('ours_1208'), '12-08 sweep (prepacked W)')
            elif o.get('ours_1210'):
                ours, ours_src = o['ours_1210'], '12-10 perf-table' + (f" ({o['ours_1210_col']})" if 'ours_1210_col' in o else '')
            elif o.get('ours_1208'):
                ours, ours_src = o['ours_1208'], '12-08 sweep'
            oldv, oldsrc = (o.get('1209'), '12-09 perf-table') if o.get('1209') else ((o.get('1208'), '12-08 sweep.csv') if o.get('1208') else (o.get('hvx_1209'), '12-09 hvx column (not ggml-hexagon)' if o.get('hvx_1209') else None))
            row = dict(op=op, cid=cid, col=col, dims=dims, new_ggml_us=new, new_procs=[r.get('op_median_us') for r in xs],
                       new_kernel=sorted({r.get('kernel') for r in xs if r.get('kernel')}), new_mhz=[r.get('mhz_median') for r in xs],
                       new_n_ops=sorted({str(r.get('n_ops')) for r in xs}), new_exit=sorted({r.get('exit') for r in xs}, key=str),
                       new_supported=sorted({r.get('supported') for r in xs}, key=str),
                       gate_ok=gate_ok, gemm_kind=('hmx-flat' if any('hmx-flat' in k for r in xs for k in [r.get('kernel') or ''])
                                                   else 'hmx-tiled' if any('hmx-tiled' in k for r in xs for k in [r.get('kernel') or ''])
                                                   else None) if op == 'gemm_prefill' else None,
                       gate_us=[r.get('op_median_us') for r in gate], gate_clock=[c for r in gate for c in r['clock']],
                       anchor_old_us=anc, anchor_procs=[r.get('op_median_us') for r in axs], anchor_kernel=sorted({r.get('kernel') for r in axs if r.get('kernel')}),
                       old_us=oldv, old_src=oldsrc, old_1208=o.get('1208'), old_1209=o.get('1209'), old_hvx_1209=o.get('hvx_1209'),
                       ours_us=ours, ours_src=ours_src)
            row['new_over_old'] = new / oldv if new and oldv else None
            row['anchor_new_over_old_same_session'] = new / anc if new and anc else None
            row['ratio_new'] = new / ours if new and ours else None
            row['ratio_old'] = oldv / ours if oldv and ours else None
            if op == 'fa_prefill':
                t = old.get((TUNED[cid], 'T'), {}).get('ours_1210')
                row['ours_tuned_us'] = t; row['ours_tuned_cfg'] = TUNED[cid]
                row['ratio_new_tuned'] = new / t if new and t else None
            if op == 'gemm_prefill':
                row['gemm_profile_ok'] = (row['gemm_kind'] == ('hmx-flat' if col == 'W' else 'hmx-tiled')) if new else None
            rows.append(row)

    def stats(key, sel):
        xs = [(r['cid'], r[key]) for r in rows if sel(r) and r.get(key)]
        if not xs:
            return None
        v = [x for _, x in xs]
        return dict(n=len(v), geomean=gm(v), worst=min(xs, key=lambda x: x[1]), best=max(xs, key=lambda x: x[1]),
                    ours_slower=sum(x < 1 for x in v), ours_slower_cfgs=[c for c, x in xs if x < 1])
    groups = [('gemm_prefill runtime W vs ggml plain W', lambda r: r['op'] == 'gemm_prefill' and r['col'] == 'W', 'ratio'),
              ('gemm_prefill prepacked W vs ggml tiled W', lambda r: r['op'] == 'gemm_prefill' and r['col'] == 'T', 'ratio'),
              ('gemm_decode', lambda r: r['op'] == 'gemm_decode', 'ratio'),
              ('fa_prefill (per-shape tile choice)', lambda r: r['op'] == 'fa_prefill', 'ratio_tuned'),
              ('fa_prefill (fixed tile rule)', lambda r: r['op'] == 'fa_prefill', 'ratio'),
              ('fa_decode', lambda r: r['op'] == 'fa_decode', 'ratio'),
              ('gdn_prefill', lambda r: r['op'] == 'gdn_prefill', 'ratio'),
              ('gdn_decode', lambda r: r['op'] == 'gdn_decode', 'ratio'),
              ('kda', lambda r: r['op'] == 'kda', 'ratio'),
              ('mamba2 ssd', lambda r: r['op'] == 'ssd', 'ratio'),
              ('dsa indexer', lambda r: r['op'] == 'dsa', 'ratio')]
    st = {}
    for name, sel, k in groups:
        st[name] = dict(vs_new=stats('ratio_new_tuned' if k == 'ratio_tuned' else 'ratio_new', sel),
                        vs_old=stats('ratio_old' if k == 'ratio' else None, sel) if k == 'ratio' else None,
                        new_over_old=stats('new_over_old', sel))
        if k == 'ratio_tuned':
            for r in rows:
                if sel(r):
                    t = r.get('ours_tuned_us'); r['ratio_old_tuned'] = r['old_us'] / t if r.get('old_us') and t else None
            st[name]['vs_old'] = stats('ratio_old_tuned', sel)
    corr = []
    for f in sorted(RES.glob('sessions/*/res/*.json')):
        j = json.loads(f.read_text())
        corr.append(dict(tag=f.stem, op=j['op'], dims=j['dims'], kind=j['kind'], pass_=j['pass'], regen_equal=j['inputs_regenerated_equal_pushed'],
                         outputs={k: dict(fail=v['fail'], n=v.get('n', v.get('elements')), nonfinite=v.get('nonfinite', v.get('unmasked_nonfinite')),
                                          max_ratio=v.get('max_ratio', v.get('max_err_over_tol')), rms_rel=v.get('rms_rel', v.get('rms_rel_err')),
                                          zero_pass_frac=v['zero_pass_frac'], valid_input=v['valid_input']) for k, v in j['outputs'].items()}))
    unsup = {t: dict(exit=rr[0].get('exit'), supported=rr[0].get('supported'), ggml_op=rr[0].get('ggml_op')) for t, rr in procs.items() if t.startswith('u-')}
    clocks = sorted({c for rr in procs.values() for r in rr for c in r['clock']})
    out = dict(label='dev-ggml-latest-baseline-20261210 (开发期结果，未经审计)', rows=rows, stats=st, correctness=corr, old_support_probes=unsup,
               clock_gates=clocks, n_processes=sum(len(v) for v in procs.values()))
    (RES / 'summary.json').write_text(json.dumps(out, indent=1, default=str) + '\n')

    f = lambda x, n=1: '-' if x is None else (f'{x:.{n}f}' if isinstance(x, float) else str(x))
    L = ['dev-ggml-latest-baseline-20261210 baseline table (开发期结果，未经审计).',
         'new = llama.cpp 03ab4fa02 ggml-hexagon (2026-12-10), anchor = 5aeac37a3 re-measured in the same session, old = existing value (source column);',
         'us = DSP op time (GGML_HEXAGON_PROFILE=1), median of 3 process medians (warmup 3 + 20 samples), NHVX=6; ratio = ggml us / ours us (>1: ours faster).',
         'gemm_prefill col W = ggml plain W (COMPUTE buffer, untiled) vs ours runtime-W gemm_prefill; col T = ggml tiled W (WEIGHTS buffer) vs ours prepacked.',
         'fa_prefill: ours = fixed tile rule (FA*); ours_tuned = per-shape tile choice (FT*/FAT2). KDA/Mamba2 old = 12-09 hvx column (not ggml-hexagon).', '']
    hdr = f"{'cid':24} {'col':3} {'dims':22} {'new':>10} {'anchor':>9} {'old':>9} {'old src':16} {'new/old':>7} {'new/anc':>7} {'ours':>9} {'new/ours':>8} {'r_old':>6}  kernel(new)"
    L.append(hdr)
    for r in rows:
        src = {'12-09 perf-table': '12-09', '12-08 sweep.csv': '12-08', '12-09 hvx column (not ggml-hexagon)': '12-09 hvx*'}.get(r['old_src'], '-')
        extra = ''
        if r['op'] == 'fa_prefill':
            extra = f"  tuned={f(r.get('ours_tuned_us'))} r_tuned={f(r.get('ratio_new_tuned'), 3)}"
        L.append(f"{r['cid']:24} {r['col']:3} {r['dims']:22} {f(r['new_ggml_us']):>10} {f(r['anchor_old_us']):>9} {f(r['old_us']):>9} {src:16} "
                 f"{f(r['new_over_old'], 3):>7} {f(r['anchor_new_over_old_same_session'], 3):>7} {f(r['ours_us']):>9} {f(r['ratio_new'], 3):>8} {f(r['ratio_old'], 3):>6}  "
                 f"{'; '.join(r['new_kernel'])[:150]}{extra}{'' if r['gate_ok'] else '  NO-GATE'}{'  PROFILE-MISMATCH(' + str(r['gemm_kind']) + ')' if r.get('gemm_profile_ok') is False else ''}")
    L += ['', 'Per-op statistics (ratio = ggml / ours):']
    for name, s in st.items():
        for k in ('vs_new', 'vs_old', 'new_over_old'):
            v = s.get(k)
            if v:
                L.append(f"  {name:45} {k:12} n={v['n']:2} geomean={v['geomean']:.3f} worst={v['worst'][0]} {v['worst'][1]:.3f} best={v['best'][0]} {v['best'][1]:.3f} below1={v['ours_slower']}")
    (RES / 'baseline-table.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[-40:]))


if __name__ == '__main__':
    main()
