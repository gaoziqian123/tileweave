"""Device plans of dev-qfp-fix-full-rerun-20261210 for KDA / Mamba2 SSD / DSA (dev host; writes <out>/<ses>.plan).

Per shape block: deploy gen N / gen O packages; correctness processes (warmup 0, 1 sample, outputs pulled) for every
input kind: G = gen N, GO = gen O, S = frozen self, H = ggml HVX port of the frozen ref binary (KDA ggml_hvx_kda,
Mamba2 ggml_hvx_ssm; DSA has none), each followed by a background check (nops.py check); then a clock gate and 3 timing
rounds (warmup 3 + 20 samples per process, variant order rotated) on the standard input (KDA kimi, Mamba2 real, DSA
synth = the inputs of the previous measurements).  A final clock gate ends the session.
Placeholders resolved on the device host: @P device dir, @PUL pulled dir, @IN local input dir.
usage: python3 noplan.py <out dir>
"""
import sys
from pathlib import Path

KDA = [('T256_H32', 256, 32), ('T512_H32', 512, 32), ('T960_H32', 960, 32), ('T1024_H32', 1024, 32), ('T2048_H32', 2048, 32),
       ('T4096_H32', 4096, 32), ('T1024_H16', 1024, 16), ('T1024_H64', 1024, 64), ('T64_H32', 64, 32), ('T192_H32', 192, 32)]
SSD = [(f'T{t}_H{h}_G1', t, h, 1) for h in (32, 64, 80) for t in (256, 512, 1024, 2048, 4096)] + \
      [(f'T{t}_H48_G1', t, 48, 1) for t in (192, 960, 1024, 2048, 4096)] + [('T64_H48_G1', 64, 48, 1), ('T256_H112_G8', 256, 112, 8)]
DSA_FROZEN = ['T960_S4096_H64_D128', 'T960_S960_H64_D128', 'T960_S4096_H32_D128', 'T64_S96_H64_D128', 'T7_S32_H32_D64',
              'T33_S160_H96_D192', 'T64_S320_H64_D128', 'T64_S512_H64_D128']
DSA_SWEEP = ['T128_S1024_H64_D128', 'T128_S4096_H64_D128', 'T128_S8192_H64_D128', 'T512_S2048_H64_D128', 'T512_S4096_H64_D128',
             'T512_S8192_H64_D128', 'T960_S1024_H64_D128', 'T960_S2048_H64_D128', 'T960_S4096_H64_D128', 'T960_S8192_H64_D128']
SSD_FULL = {'T960_H48_G1', 'T64_H48_G1', 'T256_H112_G8'}
DSA_FULL = {'T960_S4096_H64_D128', 'T64_S96_H64_D128'}


def block(lines, op, d, variants, kinds, std, args, gate_v):
    """variants: list of (tag, devdir, exe, extra args, check spec 'name:file')."""
    for tag, dev, src in [(v[0], v[1], v[5]) for v in variants if v[5]]:
        lines.append(f'dep {dev} {src}')
    for kind in kinds:
        name = f'{d}-{kind}'
        lines.append(f'mkin {op} {kind} {d} {name}')
        specs = []
        for tag, dev, exe, extra, spec, _ in variants:
            t = f'c-{name}-{tag}'
            lines.append(f'crun {t} {dev} {exe} {extra} {args} --input @P/in/{name}.bin --workers 6')
            specs.append(f'{spec.split(":")[0]}:{spec.split(":")[1]}=@PUL/{t}')
        lines.append(f'chk {op} {kind} {d} {name} ' + ' '.join(specs))
        if kind != std:
            lines.append(f'drop {name}')
    name = f'{d}-{std}'
    g = next(v for v in variants if v[0] == gate_v)
    lines.append(f'gate g-{d} {g[1]} {g[2]} {g[3]} {args} --input @P/in/{name}.bin --workers 6')
    tags = [v[0] for v in variants]
    for r in (1, 2, 3):
        order = tags if r == 1 else tags[::-1] if r == 2 else tags[1:] + tags[:1]
        for tag in order:
            v = next(x for x in variants if x[0] == tag)
            lines.append(f'prun r{r}-{d}-{tag} {v[1]} {v[2]} {v[3]} {args} --input @P/in/{name}.bin --workers 6')
    lines.append(f'drop {name}')
    for tag, dev, src in [(v[0], v[1], v[5]) for v in variants if v[5]]:
        lines.append(f'undep {dev}')


def kda():
    lines = ['dep kS bin/kda-self', 'dep kR bin/kda-ref']
    for d, t, h in KDA:
        v = [('G', 'g', 'kda_gen_run', '', 'gen:kda_gen', f'pkg-kda-N-{d}'),
             ('GO', 'go', 'kda_gen_run', '', 'genO:kda_gen', f'pkg-kda-O-{d}'),
             ('S', 'kS', 'kda_self_run', '', 'self:kda_self', None),
             ('H', 'kR', 'kda_ref_run', '--entry ggml_hvx_kda', 'hvx:ggml_hvx_kda', None)]
        block(lines, 'kda', d, v, ['kimi', 'kimi_v8', 'stress_v8', 'weak_v8'], 'kimi', f'--tokens {t} --heads {h}', 'G')
    return lines


def ssd():
    lines = ['dep mS pkg-m2self', 'dep mR pkg-m2ref']
    for d, t, h, g in SSD:
        v = [('G', 'g', 'mamba2_gen_run', '', 'gen:gen_mamba2', f'pkg-ssd-N-{d}'),
             ('GO', 'go', 'mamba2_gen_run', '', 'genO:gen_mamba2', f'pkg-ssd-O-{d}'),
             ('S', 'mS', 'mamba2_self_run', '', 'self:self_mamba2', None),
             ('H', 'mR', 'mamba2_ref_run', '--entry ggml_hvx_ssm', 'hvx:ggml_hvx_ssm', None)]
        kinds = ['real', 'real_x8']
        if d in SSD_FULL:
            kinds += ['dt_big', 'a_zero_long', 'weak_decay', 'dt_switch', 'dt_tiny', 'mixed_heads', 'bc_large', 's0_big', 'cancel', 'cancel_x8']
        block(lines, 'ssd', d, v, kinds, 'real', f'--tokens {t} --heads {h} --groups {g}', 'G')
    return lines


def dsa():
    lines = ['dep dS bin/dsa-self']
    for st, shapes in (('frozen', DSA_FROZEN), ('sweep', DSA_SWEEP)):
        lines += [f'dep g pkg-dsa-N-{st}', f'dep go pkg-dsa-O-{st}']
        for d in shapes:
            s = {k[0]: int(k[1:]) for k in d.split('_')}
            v = [('G', 'g', 'dsa_gen_run', '--entry dsa_gen', 'gen:dsa_gen', None),
                 ('GO', 'go', 'dsa_gen_run', '--entry dsa_gen', 'genO:dsa_gen', None),
                 ('S', 'dS', 'dsa_self_run', '--entry dsa_self', 'self:dsa_self', None)]
            kinds = ['synth', 'masked_rows', 'mask_finite']
            if d in DSA_FULL:
                kinds += ['all_negative', 'w_tiny', 'q_x16', 'q_x4096']
            block(lines, 'dsa', d, v, kinds, 'synth', f'--tokens {s["T"]} --keys {s["S"]} --heads {s["H"]} --dim {s["D"]}', 'G')
        lines += ['undep g', 'undep go']
    return lines


def kdaw():
    """Correctness-only supplement (added after the kda session): the frozen unscaled 'weak' and 'stress' inputs
    (zero-output pass fraction of O 3.95 % / 15 % at T960; weak is primary on both outputs), G / GO / S / H."""
    lines = ['dep kS bin/kda-self', 'dep kR bin/kda-ref']
    for d, t, h in KDA:
        v = [('G', 'g', 'kda_gen_run', '', 'gen:kda_gen', f'pkg-kda-N-{d}'),
             ('GO', 'go', 'kda_gen_run', '', 'genO:kda_gen', f'pkg-kda-O-{d}'),
             ('S', 'kS', 'kda_self_run', '', 'self:kda_self', None),
             ('H', 'kR', 'kda_ref_run', '--entry ggml_hvx_kda', 'hvx:ggml_hvx_kda', None)]
        for tag, dev, src in [(x[0], x[1], x[5]) for x in v if x[5]]:
            lines.append(f'dep {dev} {src}')
        for kind in ('weak', 'stress'):
            name = f'{d}-{kind}'
            lines.append(f'mkin kda {kind} {d} {name}')
            specs = []
            for tag, dev, exe, extra, spec, _ in v:
                tt = f'c-{name}-{tag}'
                lines.append(f'crun {tt} {dev} {exe} {extra} --tokens {t} --heads {h} --input @P/in/{name}.bin --workers 6')
                specs.append(f'{spec}=@PUL/{tt}')
            lines.append(f'chk kda {kind} {d} {name} ' + ' '.join(specs))
            lines.append(f'drop {name}')
        for tag, dev, src in [(x[0], x[1], x[5]) for x in v if x[5]]:
            lines.append(f'undep {dev}')
    return lines


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for ses, f in (('kda', kda), ('ssd', ssd), ('dsa', dsa)):
        lines = f()
        gi = max(i for i, l in enumerate(lines) if l.startswith('gate '))
        di = next(i for i in range(gi, len(lines)) if lines[i].startswith('drop '))
        g = lines[gi].split(' ', 2)
        lines.insert(di, f'gate g-end-{ses} {g[2]}')   # end gate: last block's gate workload, before its input is dropped
        (out / f'{ses}.plan').write_text('\n'.join(lines) + '\n')
        print(ses, len(lines), 'lines', sum(l.startswith('crun') for l in lines), 'correctness processes',
              sum(l.startswith('prun') for l in lines), 'timing processes', sum(l.startswith('chk') for l in lines), 'inputs')
    (out / 'kdaw.plan').write_text('\n'.join(kdaw()) + '\n')
    (out / 'kda.list').write_text(''.join(f'{d} {t} {h}\n' for d, t, h in KDA))
    (out / 'ssd.list').write_text(''.join(f'{d} {t} {h} {g}\n' for d, t, h, g in SSD))


if __name__ == '__main__':
    main(sys.argv[1])
