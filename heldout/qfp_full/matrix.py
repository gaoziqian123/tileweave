"""Shape matrix of dev-qfp-fix-full-rerun-20261210 (core six compiler_run entries + gemm-packed probe).

usage: python3 matrix.py OUT.json

Sources of the shape list (the shapes the paper uses):
  hexagon-build/results/dev-workload-sweep-core-20261208/shape-matrix.json + gen/gen-status.json (tiles of the rule rows,
      audited: audit-workload-sweeps-20261208): G0-G16, GD0-GD8, FD0-FD12, FA0-FA7, FA9, FAT0-FAT2, GDN0-GDN4, GDND0-GDND2.
      FAC0-FAC3 are the generated.c of FA1-FA4 with a causal mask -> covered by FA1-FA4 with the causal input kinds.
      FA8 (H24, odd GQA) is UNSUPPORTED by the DSL (recorded, not run).
  hexagon-build/results/dev-fa-tile-tuning-20261208 (final-big-table "FA prefill tuned block sizes", 9 shapes): best BR/BC
      per shape -> configs FT*; S1024 256/512 is FAT2 (not duplicated).
  dynamic ABI2 artifacts (dev-unify-lowering-b3 gen/final/dyn, regenerated in gen/after/dyn): fa_prefill (seq 1..1024),
      fa_decode (kv 1..1024), gemm_prefill (m 1..1024, N=K=4096), each bound to several lengths (configs *DYN*).
Head-config FA prefill rows use the GQA/KVH DSL copies of dev-fa-tile-tuning-20261208/dsl (copied to ./dsl, count-
asserted literal replacement of the canonical DSL).
'self': hand-written kernel through compiler_run's baseline branch (CURRENT_SELF_BASELINE semantics per entry: an entry
without self gets an empty historical_<op>.c stub, never run).  self is enabled where the canonical head configuration
is used and the self kernel accepts the shape (GDN prefill self: tokens <= 960, sweep_pack.py note).
'perf': timed in the performance session (paper headline shapes + every FA prefill / FA decode paper shape).
"""
import json
import sys

ENTRIES = ('gemm_prefill', 'gemm_decode', 'fa_prefill', 'fa_decode', 'gdn_prefill', 'gdn_decode')
HEADLINE = {'G7', 'GD6', 'FA2', 'FD1', 'GDN2', 'GDND0', 'FT960'}


def configs():
    cs = []
    gp = [(128, 2048, 2048, 128, 128), (512, 2048, 2048, 512, 128), (960, 2048, 2048, 960, 128), (2048, 2048, 2048, 1024, 128),
          (128, 4096, 4096, 128, 128), (256, 4096, 4096, 256, 128), (512, 4096, 4096, 512, 128), (960, 4096, 4096, 480, 128),
          (2048, 4096, 4096, 512, 128), (128, 9728, 2560, 128, 128), (512, 9728, 2560, 512, 128), (960, 9728, 2560, 960, 128),
          (2048, 9728, 2560, 1024, 128), (128, 2560, 9728, 128, 64), (512, 2560, 9728, 128, 64), (960, 2560, 9728, 192, 64),
          (2048, 2560, 9728, 128, 64)]
    for i, (m, n, k, br, bc) in enumerate(gp):
        cs.append(dict(id=f'G{i}', op='gemm_prefill', shape=dict(M=m, N=n, K=k), tiles=dict(BR=br, BC=bc), packed=True,
                       self=True, self_tiles=dict(BR=br, BC=bc), src='core-sweep'))
    for m in (32, 481, 960, 1024):
        cs.append(dict(id=f'GDYN{m}', op='gemm_prefill', shape=dict(M=m, N=4096, K=4096), dyn='gemm_prefill', self=False,
                       src='dynamic ABI2 (m 1..1024)'))
    gd = [(2048, 2048), (6144, 2048), (2048, 6144), (4096, 2560), (9728, 2560), (2560, 9728), (4096, 4096), (12288, 4096),
          (8960, 1536)]
    for i, (n, k) in enumerate(gd):
        cs.append(dict(id=f'GD{i}', op='gemm_decode', shape=dict(M=1, N=n, K=k), self=True, src='core-sweep'))
    fd = [(512, 32, 8), (960, 32, 8), (1024, 32, 8), (2048, 32, 8), (4096, 32, 8), (512, 16, 8), (1024, 16, 8), (2048, 16, 8),
          (4096, 16, 8), (1024, 24, 8), (4096, 24, 8), (1024, 12, 2), (4096, 12, 2)]
    for i, (kv, h, kh) in enumerate(fd):
        cs.append(dict(id=f'FD{i}', op='fa_decode', shape=dict(KV=kv, H=h, KVH=kh, D=128), self=(h, kh) == (32, 8),
                       src='core-sweep'))
    for kv in (64, 257, 960, 1024):
        cs.append(dict(id=f'FDDYN{kv}', op='fa_decode', shape=dict(KV=kv, H=32, KVH=8, D=128), dyn='fa_decode', self=False,
                       src='dynamic ABI2 (kv 1..1024)'))
    g2, g6 = 'dsl/fa_prefill_g2_kvh8/kernel.py', 'dsl/fa_prefill_g6_kvh2/kernel.py'
    fa = [('FA0', 256, 32, 8, 128, 256, None), ('FA1', 512, 32, 8, 128, 256, None), ('FA2', 960, 32, 8, 192, 320, None),
          ('FA3', 1024, 32, 8, 128, 256, None), ('FA4', 2048, 32, 8, 128, 256, None), ('FA5', 4096, 32, 8, 128, 256, None),
          ('FA6', 512, 16, 8, 128, 256, g2), ('FA7', 1024, 16, 8, 128, 256, g2), ('FA9', 1024, 12, 2, 128, 256, g6),
          ('FAT0', 1024, 32, 8, 256, 256, None), ('FAT1', 1024, 32, 8, 128, 512, None), ('FAT2', 1024, 32, 8, 256, 512, None),
          ('FT256', 256, 32, 8, 256, 256, None), ('FT512', 512, 32, 8, 256, 512, None), ('FT960', 960, 32, 8, 384, 320, None),
          ('FT2048', 2048, 32, 8, 192, 704, None), ('FT4096', 4096, 32, 8, 192, 704, None),
          ('FTH16S512', 512, 16, 8, 512, 448, g2), ('FTH16S1024', 1024, 16, 8, 512, 448, g2),
          ('FTH12S1024', 1024, 12, 2, 192, 512, g6)]
    for cid, s, h, kh, br, bc, dsl in fa:
        c = dict(id=cid, op='fa_prefill', shape=dict(S=s, H=h, KVH=kh, D=128), tiles=dict(BR=br, BC=bc),
                 self=(h, kh) == (32, 8) and bc % 64 == 0, self_tiles=dict(BR=br, BC=bc),
                 src='fa-tile-tuning best (paper table)' if cid.startswith('FT') else 'core-sweep')
        if dsl:
            c['dsl'] = dsl
        cs.append(c)
    for s in (200, 640, 960, 1024):
        cs.append(dict(id=f'FADYN{s}', op='fa_prefill', shape=dict(S=s, H=32, KVH=8, D=128), dyn='fa_prefill', self=False,
                       src='dynamic ABI2 (seq 1..1024)'))
    for i, t in enumerate((256, 512, 960, 1024, 2048)):
        cs.append(dict(id=f'GDN{i}', op='gdn_prefill', shape=dict(T=t, HK=16, HV=32, D=128), self=t <= 960, src='core-sweep'))
    for i, (hk, hv) in enumerate(((16, 32), (8, 16), (32, 64))):
        cs.append(dict(id=f'GDND{i}', op='gdn_decode', shape=dict(T=1, HK=hk, HV=hv, D=128), self=True, src='core-sweep'))
    for c in cs:
        c['perf'] = c['id'] in HEADLINE or (c['op'] in ('fa_prefill', 'fa_decode') and not c.get('dyn'))
        c['headline'] = c['id'] in HEADLINE
    return cs


def packages(cs):
    by = {e: [c['id'] for c in cs if c['op'] == e] for e in ENTRIES}
    n = max(len(v) for v in by.values())
    pk = []
    for j in range(n):
        ent = {e: (by[e][j] if j < len(by[e]) else by[e][0]) for e in ENTRIES}
        pk.append(dict(pkg=f'p{j}', entries=ent, wanted=[e for e in ENTRIES if j < len(by[e])]))
    return pk


def main(out):
    cs = configs()
    ids = [c['id'] for c in cs]
    assert len(ids) == len(set(ids))
    m = dict(note=__doc__, configs=cs, packages=packages(cs),
             unsupported={'FA8': 'fa_prefill S1024 H24 KVH8: odd GQA (3) cannot be expressed by the DSL (zip2 row pairs)'},
             covered_by={'FAC0': 'FA1 (causal kinds n1_inf/n1_big/n12_inf/spike_inf)', 'FAC1': 'FA2', 'FAC2': 'FA3', 'FAC3': 'FA4'})
    open(out, 'w').write(json.dumps(m, indent=1) + '\n')
    print(len(cs), 'configs', len(m['packages']), 'packages', {e: sum(c['op'] == e for c in cs) for e in ENTRIES})


if __name__ == '__main__':
    main(sys.argv[1])
