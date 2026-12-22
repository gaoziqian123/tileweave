"""MANUALLY_PATCHED_GENERATED_EXPERIMENT (diagnostic only): copy generated.c, insert clang loop
pragmas before selected loops inside one function.  usage: patch.py src dst func mode
modes: rowloop-nounroll | gather-novec | gather-nounroll | baseloop-nounroll"""
import re, sys
src, dst, func, mode = sys.argv[1:5]
lines = open(src).read().split('\n')
start = next(i for i, l in enumerate(lines) if l.startswith(f'static self_status {func}('))
end = next(i for i in range(start + 1, len(lines)) if lines[i] == '}')
pr = {'rowloop-nounroll': ('for (int32_t off_', '#pragma clang loop unroll(disable)'),
      'baseloop-nounroll': ('for (int32_t base_', '#pragma clang loop unroll(disable)'),
      'gather-novec': ('for (int32_t hx_gather_', '#pragma clang loop vectorize(disable) interleave(disable)'),
      'gather-nounroll': ('for (int32_t hx_gather_', '#pragma clang loop unroll(disable)')}[mode]
n = 0
for i in range(end, start, -1):
    if lines[i].lstrip().startswith(pr[0]):
        lines.insert(i, pr[1]); n += 1
open(dst, 'w').write('/* MANUALLY_PATCHED_GENERATED_EXPERIMENT: ' + mode + ' */\n' + '\n'.join(lines))
print('inserted', n)
