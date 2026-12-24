"""Contention model of the calibration (copied from the calibration kit, scripts/predict.py; the library part only).
Used by tw_kernel/to_solver.py (scaled, slow, ones, KINDS, part, kind) and tw_kernel/single.  The verdict run of the kit (main(): FA and GEMM predictions
against device measurements) needs the kit's measurement data and is not included.
The kit's --patched model (tw_opt with the hardware terms of kernels-hw-terms.patch) is tw_opt itself in this repository: with a coefficient set
without those terms tw_opt/kernels.py gives the old sums bit for bit."""
import json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import numpy as np
from tw_opt import joint as J, kernels as K
CAP = 8 << 20
class Strict(dict):
    """a coefficient that is not there is an error, also through .get: nothing falls back to 0 or to another set"""
    def __missing__(s, k): raise KeyError(f'coefficient {k} is not in the calibration result')
    def get(s, k, d=None): return s[k]
    def __or__(s, o): return Strict({**s, **o})
def need(op, patched=False):
    x = dict(fa='coordinator:call coordinator:dispatch_stream coordinator:hmx_submit coordinator:dma_submit coordinator:hmx_wait coordinator:dma_wait coordinator:unit coordinator:qblock coordinator:fill_row coordinator:inverse_row coordinator:tail_kib matrix:hmx_tile matrix:hmx_out matrix:job transfer:dma_kib transfer:job vector:prepare_q_pair vector:prepare_k_col vector:prepare_k_tile vector:prepare_v vector:softmax_row vector:softmax_v4 vector:store_vtcm vector:store_ddr',
             gemm='coordinator:call coordinator:dispatch matrix:hmx_tile matrix:hmx_out transfer:dma_kib transfer:dma_row vector:pack_act1 vector:pack_act2 vector:unpack_vtcm vector:unpack_ddr')
    p = dict(fa='matrix:prefix matrix:norm coordinator:inverse_copy coordinator:inverse_row_known', gemm='coordinator:fork_join coordinator:hmx_submit coordinator:hmx_wait coordinator:dma_submit coordinator:dma_wait coordinator:flush_row coordinator:flush_kib coordinator:pass matrix:job transfer:job transfer:out_kib transfer:out_row transfer:grain_kib pack:fill1 pack:kib1 pack:pair1 pack:fill2 pack:kib2 vector:unpack_ddr_kib')
    return (x[op] + (' ' + p[op] if patched else '')).split()
def use(op, c):
    miss = [k for k in need(op) if k not in c]
    if miss: raise SystemExit(f'{op}: coefficients missing: {miss}')
    K.USE[op] = Strict(c); K.VERSION[0] = 5
def decode(p):
    if p['order'] == 2: return K.FA_NOW
    l = dict(zip('1234567', 'FKSVXPO')); return K.fa_order([l[x] for x in str(p['sseq'])], [int(x) for x in str(p['slag']).zfill(7)], [int(x) for x in str(p['slots'])])
def one(op, c, s, t, order=None, legacy=False):
    use(op, c); K.LEGACY[0] = legacy
    try: return K.evaluate(op, s, t, order)
    finally: K.LEGACY[0] = False; K.USE.pop(op)
# kind of a vector block -> which measured vector|matrix factor it takes.  Measured: softmax, layout (V layout) next to the short products of FA; unpack (into on-chip memory), pack (two
# slots, its own transfers included) next to the long products of GEMM.  Not measured: the block takes the factor of the measured block of the SAME OPERATOR (same products next to it)
# that moves data in the same way: Q and K layout and the output conversion of FA -> layout; GEMM's output conversion straight to DDR -> unpack; the pack with one slot -> pack
KINDS = ('softmax', 'layout', 'unpack', 'pack')
def kind(key):
    n = key.split(':')[1]
    if key.startswith('pack:') or n.startswith('pack_'): return 'pack'
    if n.startswith('unpack_'): return 'unpack'
    if n.startswith('softmax'): return 'softmax'
    if n.startswith(('prepare_', 'store_')): return 'layout'
    raise KeyError(key)
SIZES = ('transfer:grain_kib',)                            # a size, not a time: never scaled
part = lambda key: kind(key) if key.startswith(('vector:', 'pack:')) else key.split(':')[0]
ones = lambda: {e: 1.0 for e in (*KINDS, 'matrix', 'transfer')}
def busy(op, c, s, t):
    """busy time of each kind of vector block, of matrix and of transfer in one call"""
    out = {}
    for n in KINDS:
        use(op, {k: (x if k in SIZES or k.startswith(('vector:', 'pack:')) and kind(k) == n else 0.0) for k, x in c.items()}); out[n] = sum(n_ * np.where(d > 0, d, 0).sum() for n_, d, _ in K.OPS[op]['problem'](s, [t], CAP)[0].options[0].phases)
    use(op, c); p = K.OPS[op]['problem'](s, [t], CAP)[0]; K.USE.pop(op)
    for e, name in ((1, 'matrix'), (2, 'transfer')): out[name] = float(sum(n * np.where(d[np.array(p.engine) == e] > 0, d[np.array(p.engine) == e], 0).sum() for n, d, _ in p.options[0].phases))
    return {k: float(x) for k, x in out.items()}
def slow(cont, share):
    """slowdown of every part: product over the other engines of 1 + (factor - 1) x busy share; the vector engine's share is split into its kinds of blocks, which never overlap"""
    vt, mt = cont['vector|transfer'], cont['matrix|transfer']; vm = {n: cont[f'vector|matrix:{n}'] for n in KINDS}; g = lambda f, x: 1 + (f - 1) * x
    return {**{n: g(vm[n]['vector'], share['matrix']) * g(vt['vector'], share['transfer']) for n in KINDS}, 'matrix': (1 + sum((vm[n]['matrix'] - 1) * share[n] for n in KINDS)) * g(mt['matrix'], share['transfer']),
            'transfer': g(vt['transfer'], min(1.0, sum(share[n] for n in KINDS))) * g(mt['transfer'], share['matrix'])}
def full(cont, op):
    """every engine busy all the time: the largest slowdown among the kinds the operator has"""
    a = ('softmax', 'layout') if op == 'fa' else ('unpack', 'pack'); x = [slow(cont, {**{n: float(n == m) for n in KINDS}, 'matrix': 1.0, 'transfer': 1.0}) for m in a]; return {k: max(1.0, *(y[k] for y in x)) for k in x[0]}
def scaled(c, mult): return {k: x if k in SIZES else x * mult.get(part(k), 1.0) for k, x in c.items()}
# GEMM after session h5 (contention_gemm): the same formula with more kinds, because each was measured next to long products: the output conversion straight to DDR and the pack with one
# slot have their own entries, and transfers are split into reading the weight and writing the output
KINDS5, MOVES5 = ('unpack', 'unpack_ddr', 'pack', 'pack1'), ('in', 'out')
def part5(key):
    e, n = key.split(':')
    if e == 'pack' or n.startswith('pack_'): return 'pack1' if n.endswith('1') else 'pack'
    if n.startswith('unpack_'): return 'unpack_ddr' if n.startswith('unpack_ddr') else 'unpack'
    if e == 'transfer': return 'out' if n in ('out_kib', 'out_row', 'dma_row') else 'in'
    return e
ones5 = lambda: {e: 1.0 for e in (*KINDS5, *MOVES5, 'matrix')}
def scaled5(c, mult): return {k: x if k in SIZES else x * mult.get(part5(k), 1.0) for k, x in c.items()}
def busy5(c, s, t):
    out = {}; total = lambda p, row: float(sum(n * np.where(d[row] > 0, d[row], 0).sum() for n, d, _ in p.options[0].phases))
    for k in KINDS5: use('gemm', {a: (x if a in SIZES or a.startswith(('vector:', 'pack:')) and part5(a) == k else 0.0) for a, x in c.items()}); out[k] = total(K.OPS['gemm']['problem'](s, [t], CAP)[0], [1, 3])
    use('gemm', c); p = K.OPS['gemm']['problem'](s, [t], CAP)[0]; K.USE.pop('gemm'); return {**out, 'in': total(p, [0]), 'out': total(p, [4]), 'matrix': total(p, [2])}      # items: D weight, A pack, M product, O conversion, W output
def slow5(cont, share):
    g = lambda f, x: 1 + (f - 1) * x; vm = {n: cont[f"vector|matrix:{n}"] for n in KINDS5}; vt = {n: cont.get(f'vector|transfer:{n}', cont['vector|transfer']) for n in KINDS5}; mt = {d: cont[f'matrix|transfer:{d}'] for d in MOVES5}; moving = min(1.0, sum(share[d] for d in MOVES5))
    return {**{n: g(vm[n]['vector'], share['matrix']) * g(vt[n]['vector'], moving) for n in KINDS5}, 'matrix': (1 + sum((vm[n]['matrix'] - 1) * share[n] for n in KINDS5)) * (1 + sum((mt[d]['matrix'] - 1) * share[d] for d in MOVES5)),
            **{d: (1 + sum((vt[n]['transfer'] - 1) * share[n] for n in KINDS5)) * g(mt[d]['transfer'], share['matrix']) for d in MOVES5}}
def full5(cont):
    x = [slow5(cont, {**{n: float(n == k) for n in KINDS5}, **{m: float(m == d) for m in MOVES5}, 'matrix': 1.0}) for k in KINDS5 for d in MOVES5]; return {k: max(1.0, *(y[k] for y in x)) for k in x[0]}
def predict5(c, cont, s, t, mode='primary'):
    mult = ones5(); us = one('gemm', c, s, t)
    if mode == 'none' or mode == 'primary' and max(x for v in cont.values() for x in v.values()) <= 1.03: return us, None, mult
    if mode == 'full': mult = full5(cont); return one('gemm', scaled5(c, mult), s, t), None, mult
    for _ in range(3): b = busy5(scaled5(c, mult), s, t); share = {e: min(1.0, b[e] / us) for e in mult}; mult = slow5(cont, share); us = one('gemm', scaled5(c, mult), s, t)
    return us, share, mult
def pack_apart(cont):
    """the same entries without any between a pack and the products: in the kernel and in the time line of kernels.py the pack of a pass starts after the last product of the pass before
    and ends before its own first product, so the two never run at the same time; the formula with busy shares cannot see that.  Reported next to the prediction"""
    return {k: dict(vector=1.0, matrix=1.0) if k in ('vector|matrix:pack', 'vector|matrix:pack1') else v for k, v in cont.items()}
def predict(op, c, cont, s, t, order=None, legacy=False, mode='primary'):
    """(us, busy shares, multipliers).  mode: none | primary (shares) | full (factors at full overlap)"""
    mult = ones(); us = one(op, c, s, t, order, legacy)
    if mode == 'none' or mode == 'primary' and max(x for v in cont.values() for k, x in v.items() if k in ('vector', 'matrix', 'transfer')) <= 1.03: return us, None, mult
    if mode == 'full': mult = full(cont, op); return one(op, scaled(c, mult), s, t, order, legacy), None, mult
    share = None
    for _ in range(3):
        b = busy(op, scaled(c, mult), s, t); share = {e: min(1.0, b[e] / us) for e in mult}; mult = slow(cont, share); us = one(op, scaled(c, mult), s, t, order, legacy)
    return us, share, mult
def stat(e): a = np.abs(list(e.values())); return dict(points=len(a), mean_abs=float(a.mean()), max_abs=float(a.max()), worst=max(e, key=lambda k: abs(e[k])), mean_signed=float(np.mean(list(e.values()))))

def zero_patch(g):
    """the extra terms of the patch at the values that give back the unpatched model"""
    return {'coordinator:fork_join': g['coordinator:dispatch'], **{k: 0.0 for k in ('coordinator:hmx_submit', 'coordinator:hmx_wait', 'coordinator:dma_submit', 'coordinator:dma_wait', 'coordinator:flush_row', 'coordinator:flush_kib', 'coordinator:pass', 'transfer:grain_kib', 'matrix:job', 'transfer:job')}, 'transfer:out_kib': g['transfer:dma_kib'], 'transfer:out_row': g['transfer:dma_row']}
