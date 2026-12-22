"""Scan hexagon-llvm-objdump -d output for mixed qf multiplies  vD.qf16 = vmpy(vA.qf16,vB.hf) / vD.qf32 = vmpy(vA.qf32,vB.sf)
and classify the hf/sf operand by its nearest preceding definition in the same function:
  SPILL_RELOAD  vB = vmem(rX+#..) with rX = r29/r30 or rX = add(r29|r30,#..)     (the defect pattern)
  other         anything else (a real IEEE value: conversion result, ordinary load, etc.)
usage: mixscan.py <objdump.txt> [label]   prints one summary line + per-function suspects"""
import re, sys, collections
lines = open(sys.argv[1], errors='replace').read().split('\n')
label = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]
fn = '?'; body = []; per = collections.Counter(); sus = collections.Counter(); total = 0; spill = 0
mix = re.compile(r'v\d+\.(qf16|qf32) = vmpy\(v\d+\.(qf16|qf32),(v\d+)\.(hf|sf)\)')
for ln in lines:
    m = re.match(r'^[0-9a-f]+ <(.+)>:', ln)
    if m: fn = m.group(1); body = []; continue
    body.append(ln)
    for mm in mix.finditer(ln):
        total += 1; per[fn] += 1; reg = mm.group(3)
        kind = 'other'
        spregs = {'r29', 'r30'}
        for prev in reversed(body[:-1][-200:]):
            if re.search(rf'\b{reg}(\.\w+)?\s*=', prev) or re.search(rf'\b{reg}\.(cur|tmp)\s*=', prev):
                lm = re.search(r'=\s*vmem\((r\d+)\+#', prev)
                if lm:
                    base = lm.group(1)
                    if base in spregs: kind = 'SPILL_RELOAD'
                    else:
                        for p2 in reversed(body[:-1][-200:]):
                            am = re.search(rf'\b{base}\s*=\s*add\((r29|r30),#', p2)
                            if am: kind = 'SPILL_RELOAD'; break
                            if re.search(rf'\b{base}\s*=', p2): break
                break
        if kind == 'SPILL_RELOAD': spill += 1; sus[fn] += 1
print(f'{label}: mixed_vmpy={total} spill_reload_operand={spill} functions_with_mixed={len(per)}')
for f, n in sus.most_common(): print(f'   SUSPECT {f}: {n} (of {per[f]})')
