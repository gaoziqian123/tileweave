"""Copied from the calibration kit (scripts/fit.py); here process_value() is used by tw_kernel/single/price.py.
Calibration data -> coefficients.   usage: fit.py <cal-*.jsonl ...> [--out model/calib-H.json] [--golden model/golden.json]
Rules: model/analysis-plan.json.  Nothing is ever filled in from another coefficient set: a coefficient that the programs do not determine ends the
program with exit code 3 and a list, and no coefficient file is written (the report with all points still is, as <out>.report.json)."""
import argparse, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import os
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import hw
R = Path(os.environ.get('TW_CALIB_KIT', HERE))     # calibration kit with model/points.json, golden.json, analysis-plan.json (not in this repository); only the fit itself (main) needs it
HW = hw.load(HERE / 'hw/hexagon-v81.json'); TICK = HW['clocks']['timer_hz'] / 1e6; CORE, MATRIX = HW['clocks']['main_hz'], HW['clocks']['matrix_hz']
GRAIN = HW['engines']['transfer']['write_grain_bytes']
med = lambda v: float(np.median(v))
def process_value(p, q, gold):
    """(us per repetition, problems, details) of one line of cal_run"""
    bad = []
    if p['rc'] or p['status']: return None, [f"rc {p['rc']} status {p['status']}"], {}
    g = gold.get(p['id'])
    if not g: bad.append('no golden value')
    elif p['hash'][:2] != [g['y'], g['z']]: bad.append('wrong result')
    elif p['hash'][2:] != [g['y'], g['z']]: bad.append('wrong result after the timed runs')
    c = p['clock']
    if any(c[i] for i in (0, 2, 4, 6)) or [c[1], c[5]] != [CORE] * 2 or [c[3], c[7]] != [MATRIX] * 2: bad.append(f'clock {c}')
    if p.get('cache_rc'): bad.append(f"caches not reset ({p['cache_rc']})")
    r = np.array(p['runs'], float); cyc = med(r[:, 2] / r[:, 1])
    if abs(cyc / (CORE / HW['clocks']['timer_hz']) - 1) > .01: bad.append(f'cycles per tick {cyc:.2f}')
    if q['group'].startswith('call_') and p['few'] == p['many']:      # h0 only: one call per timed run
        v = (r[:, 1] - p['empty'][1] / 1000) / TICK; return med(v), bad, dict(iqr=float(np.subtract(*np.percentile(v, [75, 25]))) / med(v), n=len(v))
    f, m = r[r[:, 0] == p['few']], r[r[:, 0] == p['many']]; h = r[(r[:, 0] != p['few']) & (r[:, 0] != p['many'])]; n = min(len(f), len(m))
    if n < 5: return None, bad + ['too few pairs'], {}
    v = (m[:n, 1] - f[:n, 1]) / (p['many'] - p['few']) / TICK; us = med(v)
    if us <= 0: return None, bad + ['no positive slope'], {}
    d = dict(iqr=float(np.subtract(*np.percentile(v, [75, 25]))) / us, n=n, few=p['few'], many=p['many'], many_us=med(m[:, 1]) / TICK)
    if len(h): line = med(f[:, 1]) + (h[0, 0] - p['few']) * us * TICK; d['linear'] = med(h[:, 1]) / line - 1; (bad.append(f"not linear in the repetitions {d['linear']:+.3f}") if abs(d['linear']) > .03 else None)
    return us, bad, d
def load(files, gold):
    pts = {q['id']: dict(q, us=None) for q in json.loads((R / 'model/points.json').read_text())['points']}; procs = []
    for f in files: procs.append({(d := json.loads(x))['id']: d for x in Path(f).read_text().splitlines() if x.strip()})
    for i, q in pts.items():
        v = {n: process_value(p[i], q, gold) for n, p in enumerate(procs) if i in p}; q['valid'] = {n: (u, d) for n, (u, b, d) in v.items() if not b and u is not None}; q['problems'] = sorted({b for _, x, _ in v.values() for b in x}) or ([] if v else ['not measured']); q['measured'] = len(v)
    for i, q in pts.items():
        # x.minus: the program contains a fixed amount of other work; the program with nothing but that work is taken off, process by process
        base = pts[q['x']['minus']]['valid'] if q['x'].get('minus') else None; ok = [(u - base[n][0] if base else u, d) for n, (u, d) in q['valid'].items() if base is None or n in base]; q['processes'] = [u for u, _ in ok]
        # the mean over the processes, not the median: some programs run in one of two speeds per start (model/deviations.json), the model needs the expected time
        if len(ok) >= 2 and 2 * len(ok) >= q['measured']:
            m = float(np.mean(q['processes'])); q['spread'] = 0.0 if m < .01 else (max(q['processes']) - min(q['processes'])) / m; q['detail'] = ok[0][1]
            if m > 0: q['us'] = m
            else: q['problems'].append('nothing left after the fixed work is taken off')
        elif ok: q['problems'].append(f"only {len(ok)} of {q['measured']} processes valid")
    return pts
class Fit:
    def __init__(s, pts): s.p, s.why, s.rep, s.val, s.se = pts, {}, {}, {}, {}
    def rows(s, g, role='fit', sel=lambda q: True): return [q for q in s.p.values() if q['group'] == g and q['role'] == role and sel(q)]
    def const(s, name, ids):
        v = [s.p[i]['us'] for i in ids if s.p[i]['us'] is not None]
        if len(v) < len(ids): s.why[name] = f'points without a valid value: {[(i, s.p[i]["problems"]) for i in ids if s.p[i]["us"] is None]}'; return
        s.val[name] = float(np.mean(v)); s.se[name] = float(np.std(v) / math.sqrt(len(v))); s.rep[name] = dict(points=ids, range=[min(v), max(v)])
    def line(s, g, terms, fixed=None, sel=lambda q: True, label=None):
        """us = fixed(q) + sum value * amount(q) on relative errors.  terms: {coefficient: amount(q)}"""
        lab = label or g; need = [fixed_n for fixed_n in (fixed or {})]; miss = [n for n in need if n not in s.val]; names = list(terms)
        if miss: [s.why.setdefault(n, f'{lab}: needs {miss}') for n in names]; return
        al = s.rows(g, sel=sel); q = [x for x in al if x['us'] is not None]; base = np.array([sum(s.val[n] * f(x) for n, f in (fixed or {}).items()) for x in q]); y = np.array([x['us'] for x in q]); A = np.array([[f(x) for f in terms.values()] for x in q], float).reshape(len(q), len(names))
        lost = [(x['id'], x['problems']) for x in al if x['us'] is None]
        if len(q) < len(names) + 2: [s.why.setdefault(n, f'{lab}: {len(q)} valid fit points for {len(names)} unknowns; lost {lost[:4]}') for n in names]; return
        Aw, yw = A / y[:, None], (y - base) / y; sc = np.linalg.norm(Aw, axis=0); keep = [k for k in range(len(names)) if sc[k] > 0]
        for k in range(len(names)):
            if sc[k] == 0: s.why.setdefault(names[k], f'{lab}: no fit point contains it')
        zero = []
        while True:
            B = Aw[:, keep] / sc[keep]
            if np.linalg.matrix_rank(B, tol=1e-6) < len(keep): [s.why.setdefault(names[k], f'{lab}: the programs cannot separate {[names[j] for j in keep]}') for k in keep]; return
            x = np.linalg.lstsq(B, yw, rcond=None)[0]; r = yw - B @ x; s2 = float(r @ r) / max(1, len(q) - len(keep)); se = np.sqrt(np.diag(np.linalg.inv(B.T @ B)) * s2) / sc[keep]; x = x / sc[keep]
            neg = [j for j in range(len(keep)) if x[j] < 0]
            if not neg: break
            j = min(neg, key=lambda j: x[j] * sc[keep[j]]); k = keep[j]; share = float(np.max(abs(x[j]) * Aw[:, k]))
            if share >= .05 or x[j] + 2 * se[j] < 0 and share > .01: s.why[names[k]] = f'{lab}: fitted below zero ({x[j]:.4g} us, up to {share:.1%} of a point)'
            zero.append(names[k]); keep.pop(j)
            if not keep: break
        for j, k in enumerate(keep):
            share = float(np.max(x[j] * Aw[:, k])); s.val[names[k]] = float(x[j]); s.se[names[k]] = float(se[j])
            if 2 * se[j] > .5 * x[j] and share > .05: s.why[names[k]] = f'{lab}: {x[j]:.4g} +- {2 * se[j]:.2g} us although up to {share:.0%} of a point'
        for n in zero: s.val[n] = 0.0; s.se[n] = float('nan')
        full = lambda t: sum(s.val[n] * f(t) for n, f in (fixed or {}).items()) + sum(s.val.get(n, 0) * f(t) for n, f in terms.items())
        err = {role: {t['id']: full(t) / t['us'] - 1 for t in s.rows(g, role, sel) if t['us']} for role in ('fit', 'held')}; mean = {k: float(np.mean(np.abs(list(v.values())))) if v else None for k, v in err.items()}
        # the same with a free intercept, for the report only
        C = np.c_[np.ones(len(q)), A] / y[:, None]; fr = np.linalg.lstsq(C, np.ones(len(q)), rcond=None)[0] if len(q) > C.shape[1] else None
        s.rep[lab] = dict(points=len(q), lost=lost, terms={n: dict(us=s.val.get(n), two_se=2 * s.se[n] if n in s.se else None) for n in names}, fixed=need, set_to_zero=zero, errors=err, mean_abs=mean, max_abs={k: max(map(abs, v.values())) if v else None for k, v in err.items()}, free_intercept=fr.tolist() if fr is not None else None,
                          note='POOR FORM' if (mean['held'] or 0) > .10 else 'ok' if mean['held'] is not None else 'NO HELD-OUT POINT')
    def either(s, g, first, second, known):
        """us = max(sum first * amount, sum second * amount) on relative errors: two limits that work side by side.  Every point belongs to the larger one; starting from
        many divisions, each limit is fitted on its own points until no point changes sides; the division with the smallest error counts.  Same undetermined rule as line().
        known(q): a third limit that other programs have measured (submitting and waiting); points where it is the largest say nothing about the two others"""
        if known(None) is None: [s.why.setdefault(n, f'{g}: needs the submit and wait costs') for n in (*first, *second)]; return
        q = [x for x in s.rows(g) if x['us'] is not None]; lost = [(x['id'], x['problems']) for x in s.rows(g) if x['us'] is None]
        if len(q) < len(first) + len(second) + 4: [s.why.setdefault(n, f'{g}: {len(q)} valid points') for n in (*first, *second)]; return
        y = np.array([x['us'] for x in q]); A = [np.array([[f(x) for f in t.values()] for x in q], float).reshape(len(q), -1) / y[:, None] for t in (first, second)]; K = np.array([known(x) for x in q]) / y; best = None; names = [list(first), list(second)]
        def solve(B, n):                                   # least squares without negative values
            keep = [k for k in range(B.shape[1]) if np.any(B[:, k] > 0)]; x = np.zeros(B.shape[1])
            while keep:
                sc = np.linalg.norm(B[:, keep], axis=0); v = np.linalg.lstsq(B[:, keep] / sc, np.ones(len(B)), rcond=None)[0] / sc
                if (v >= 0).all(): x[keep] = v; break
                keep.pop(int(np.argmin(v * sc)))
            return x
        for seed in range(80):
            m = np.random.default_rng(seed).integers(0, 2, len(q)); m[K > .9] = 2; x = None
            for _ in range(100):
                if min((m == 0).sum(), (m == 1).sum()) < 3: break
                x = solve(A[0][m == 0], names[0]), solve(A[1][m == 1], names[1]); t = np.argmax([A[0] @ x[0], A[1] @ x[1], K], axis=0)
                if (t == m).all(): break
                m = t
            if x is None: continue
            w = np.array([A[0] @ x[0], A[1] @ x[1], K]); e = w.max(0) - 1; c = float(e @ e)
            if best is None or c < best[0] - 1e-12: best = c, x, np.argmax(w, axis=0)
        _, x, m = best
        hidden = [x['id'] for x, k in zip(q, m) if k == 2]
        for k, side in ((0, m == 0), (1, m == 1)):
            B = A[k][side]; on = [j for j in range(len(names[k])) if np.any(B[:, j] > 0)]
            for j, n in enumerate(names[k]):
                if j not in on: s.why[n] = f'{g}: no point on this side contains it'
            if len(B) < len(on) + 2: [s.why.setdefault(names[k][j], f'{g}: {len(B)} points on this side for {len(on)} unknowns') for j in on]; continue
            sc = np.linalg.norm(B[:, on], axis=0); C = B[:, on] / sc
            if np.linalg.matrix_rank(C, tol=1e-6) < len(on): [s.why.setdefault(names[k][j], f'{g}: the programs cannot separate {[names[k][i] for i in on]}') for j in on]; continue
            e = C @ (x[k][on] * sc) - 1; se = np.sqrt(np.diag(np.linalg.inv(C.T @ C)) * float(e @ e) / max(1, len(B) - len(on))) / sc
            for a, j in enumerate(on):
                n, share = names[k][j], float(np.max(x[k][j] * B[:, j])); s.val[n] = float(x[k][j]); s.se[n] = float(se[a])
                if 2 * se[a] > .5 * x[k][j] and (share > .05 or x[k][j] == 0 and 2 * se[a] * float(np.max(B[:, j])) > .05): s.why[n] = f'{g}: {x[k][j]:.4g} +- {2 * se[a]:.2g} us although up to {max(share, 2 * se[a] * float(np.max(B[:, j]))):.0%} of a point'
        both = lambda t: [sum(s.val.get(n, 0) * f(t) for n, f in u.items()) for u in (first, second)]; pts = {role: [t for t in s.rows(g, role) if t['us']] for role in ('fit', 'held')}
        err = {k: {t['id']: max(*both(t), known(t)) / t['us'] - 1 for t in v} for k, v in pts.items()}; mean = {k: float(np.mean(np.abs(list(v.values())))) if v else None for k, v in err.items()}
        s.rep[g] = dict(points=len(q), lost=lost, behind_the_submission=hidden, limits=names, first_limit=[t['id'] for v in pts.values() for t in v if both(t)[0] > both(t)[1]], errors=err, mean_abs=mean, max_abs={k: max(map(abs, v.values())) if v else None for k, v in err.items()}, note='POOR FORM' if (mean['held'] or 0) > .10 else 'ok' if mean['held'] is not None else 'NO HELD-OUT POINT')
def replay(vec, d, h, c, sy):
    """Time of one repetition of cal_pair: submit h products, submit d transfers, vector block, wait for the transfers, wait for the products.
    vec us; d = (jobs, engine us in total), h the same; c[e, f] = slowdown of e while f is busy.  Engines advance at 1 / (product of the slowdowns)."""
    ev = dict(m=sy['hs'], t=h[0] * sy['hs'] + sy['ds'], v=h[0] * sy['hs'] + d[0] * sy['ds']); left = dict(v=vec, t=d[1] if d[0] else 0., m=h[1] if h[0] else 0.); t = 0.; end = {}; prog = {e: [(0., 0.)] for e in left}; tot = dict(left)
    while any(x > 1e-9 for x in left.values()):
        act = [e for e in left if left[e] > 1e-9 and ev[e] <= t + 1e-12]; nxt = [ev[e] - t for e in left if left[e] > 1e-9 and ev[e] > t + 1e-12]
        rate = {e: 1 / math.prod(c.get((e, f), 1.) for f in act if f != e) for e in act}; dt = min([left[e] / rate[e] for e in act] + nxt)
        t += dt
        for e in act: left[e] -= dt * rate[e]; prog[e].append((t, tot[e] - max(left[e], 0)))
        for e in left:
            if e not in act: prog[e].append((t, tot[e] - left[e]))
    when = lambda e, x: float(np.interp(x, [w for _, w in prog[e]], [u for u, _ in prog[e]])) if x < tot[e] - 1e-9 else min(u for u, w in prog[e] if w >= tot[e] - 1e-8)
    now = max(ev['v'], when('v', vec)) if vec else ev['v']
    for e, (n, total), w in (('t', d, sy['dw']), ('m', h, sy['hw'])):
        for k in range(n): now = max(now, when(e, total * (k + 1) / n)) + w
    return now
def sized(F, sy):
    """vector | matrix pairs at other block sizes, also GEMM's long products: (vector alone, no transfers, (products, engine time), both, id, config)"""
    P = [q for q in F.p.values() if q['role'] == 'pairsize' and q['us']]; get = lambda c, v, h: next((q['us'] for q in P if q['x']['config'] == c and bool(q['x']['vec']) == v and q['x']['products'] == h), None); out = []
    for q in P:
        x = q['x']; V, M = get(x['config'], True, 0), get(x['config'], False, x['products'])
        if x['vec'] and x['products'] and None not in (V, M): out.append((V, (0, 0.), (x['products'], M - sy['hs'] - sy['hw']), q['us'], q['id'], x['config']))
    return out
KIND_OF_CONFIG = {('fa', '1'): 'softmax', ('fa', '2'): 'layout', ('gemm', '1'): 'unpack', ('gemm', '2'): 'pack'}
def contention(F):
    v = F.val; us = lambda vec, nv, d, h: (F.p.get(f'p_v{vec}n{nv}d{d}h{h}') or {}).get('us'); out = {}; sy = dict(hs=v['sync:submit_matrix'], hw=v['sync:wait_matrix'], ds=v['sync:submit_transfer'], dw=v['sync:wait_transfer'])
    alone = {}                                             # time of the engine itself: the measured time without the first submit and the last wait
    for d in (2, 4, 6, 8, 12, 16, 24): x = us(0, 0, d, 0); alone['t', d] = x and x - sy['ds'] - sy['dw']
    for h in (1, 2, 3, 4, 6, 8, 12): x = us(0, 0, 0, h); alone['m', h] = x and x - sy['hs'] - sy['hw']
    alone['t', 0] = alone['m', 0] = 0.
    def pairs(series):
        S = []
        for vec, nv, d, h in series:
            both, V = us(vec, nv, d, h), us(vec, nv, 0, 0) if vec else 0.
            if None not in (both, V, alone['t', d], alone['m', h]): S.append((V, (d, alone['t', d]), (h, alone['m', h]), both, f'p_v{vec}n{nv}d{d}h{h}'))
        return S
    def solve(S, A, B, common):
        """least squares on relative errors of replay(): a slowdown for each of the two engines, or one for both"""
        C = lambda p: {(A, B): p[0], (B, A): p[-1]}; err = lambda p: np.array([replay(V, d, h, C(p), sy) / t - 1 for V, d, h, t, *_ in S]); n = 1 if common else 2; x = np.full(n, 1.05); step = np.eye(n) * 1e-3; jac = lambda x, e: np.stack([(err(x + u) - e) / 1e-3 for u in step], axis=1)
        for _ in range(30):                                # Gauss-Newton with numerical derivatives, factors kept in [0.9, 8]
            e = err(x); st = np.linalg.lstsq(jac(x, e), -e, rcond=None)[0]; k = 1.
            while k > 1e-3 and np.sum(err(np.clip(x + k * st, .9, 8)) ** 2) > np.sum(e ** 2): k /= 2
            y = np.clip(x + k * st, .9, 8)
            if np.abs(y - x).max() < 1e-5: break
            x = y
        e = err(x); J = jac(x, e); H = J.T @ J; s2 = float(e @ e) / max(1, len(S) - n); se = np.sqrt(np.diag(np.linalg.inv(H)) * s2) if np.linalg.cond(H) < 1e8 else np.full(n, 9.)
        return x, se, e, err(np.ones(n))
    def entry(key, S, a, b):
        """two factors; if the points cannot tell them apart, one common factor (stated in the report); if that is loose too: undetermined"""
        A, B = a[0], b[0]
        if len(S) < 3: F.why[f'contention {key}'] = f'{len(S)} valid pair points'; return None
        for common in (False, True) if len(S) >= 4 else (True,):
            x, se, e, e0 = solve(S, A, B, common)
            if 2 * max(se) <= .15: break
        else: F.why[f'contention {key}'] = f'factor {x[0]:.2f} +- {2 * se[0]:.2f}'
        return {a: float(x[0]), b: float(x[-1]), 'one_factor_for_both': common, 'range': {a: [float(x[0] - 2 * se[0]), float(x[0] + 2 * se[0])], b: [float(x[-1] - 2 * se[-1]), float(x[-1] + 2 * se[-1])]}, 'errors': dict(zip([q[4] for q in S], map(float, e))), 'mean_abs': float(np.mean(np.abs(e))), 'no_contention_errors_mean_abs': float(np.mean(np.abs(e0)))}
    for a, b, series in (('vector', 'transfer', [(1, 1, d, 0) for d in (2, 4, 6, 8, 12, 16, 24)] + [(2, 8, d, 0) for d in (2, 4, 8, 16, 24)]), ('matrix', 'transfer', [(0, 0, d, 4) for d in (2, 4, 6, 8, 12, 16, 24)])):
        r = entry(f'{a}|{b}', pairs(series), a, b)
        if r: out[f'{a}|{b}'] = r
    # vector | matrix: one entry per kind of vector block, next to the products of its own operator
    Z = sized(F, sy); kinds = dict(softmax=pairs([(1, 1, 0, h) for h in (1, 2, 3, 4, 6, 8, 12)]), layout=pairs([(2, 8, 0, h) for h in (1, 2, 4, 6, 8, 12)]), unpack=[], pack=[])
    for x in Z: kinds[KIND_OF_CONFIG[F.p[x[4]]['x']['kernel'], F.p[x[4]]['x']['config'][-1]]].append(x)
    for n, S in kinds.items():
        r = entry(f'vector|matrix:{n}', S, 'vector', 'matrix')
        if r: out[f'vector|matrix:{n}'] = r
    F.sizes = {}
    for V, d, h, t, i, conf in Z:                          # how much the factor changes with the size: one factor for both engines that gives the measured time of this pair
        k = out.get(f"vector|matrix:{KIND_OF_CONFIG[F.p[i]['x']['kernel'], conf[-1]]}")
        if not k: continue
        c = {('v', 'm'): k['vector'], ('m', 'v'): k['matrix']}; f = lambda z: replay(V, d, h, {('v', 'm'): z, ('m', 'v'): z}, sy) / t - 1; lo, hi = .8, 4.
        for _ in range(40): mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        F.sizes.setdefault(conf, {})[i] = dict(us=t, vector_alone=V, matrix_alone=h[1], error=replay(V, d, h, c, sy) / t - 1, error_without_contention=f(1.), factor_of_this_pair=mid)
    # check, not a fit: three engines at once with the pairwise factors
    two = lambda kind: {(a[0], b[0]): out[k][a] for k in ('vector|transfer', 'matrix|transfer', f'vector|matrix:{kind}') if k in out for a, b in (k.split(':')[0].split('|'), k.split(':')[0].split('|')[::-1])}; F.triple = {}
    for i, q in F.p.items():
        if q['role'] == 'triple' and q['us'] and len(out) == 6:
            X = q['x']; c = two({1: 'softmax', 2: 'layout'}[X['vec']]); V, d, h = us(X['vec'], X['nv'], 0, 0), X['transfers'], X['products']
            if None not in (V, alone['t', d], alone['m', h]): F.triple[i] = dict(us=q['us'], replay=(p := replay(V, (d, alone['t', d]), (h, alone['m', h]), c, sy)), error=p / q['us'] - 1)
    return out
def engine_time(V, short=0., long=0., outs=0., prefix=0.): return short * V['matrix:tile_short'] + long * V['matrix:tile_long'] + outs * V['matrix:output'] + prefix * V['matrix:prefix']
def start_time(V, jobs, short=0., outs=0., prefix=0., norm=0.): return V['_matrix_idle'] + (jobs - 1) * V['matrix:start_queued'] + short * V['matrix:issue_tile'] + outs * V['matrix:issue_output'] + prefix * V['matrix:issue_prefix'] + norm * V['matrix:issue_norm']
def coverage(F, cont):
    """Points of role cover (softmax and products in the kernel's own buffers, block sizes with many rows): measured against the fitted forms, never in a fit.
    softmax, products: alone, against the coefficients; together: against the two-engine time line from the measured single values"""
    V, out = F.val, {}; need = ['sync:fork_join', 'block:softmax_row', 'block:softmax_v4', '_matrix_idle', 'matrix:start_queued', 'matrix:output', 'matrix:tile_short', 'matrix:prefix', 'matrix:issue_tile', 'matrix:issue_output', 'matrix:issue_prefix', 'matrix:issue_norm', 'matrix:tile_long', 'sync:submit_matrix', 'sync:wait_matrix', 'sync:submit_transfer', 'sync:wait_transfer']
    if set(need) - set(V): return dict(missing=sorted(set(need) - set(V)))
    sy = dict(hs=V['sync:submit_matrix'], hw=V['sync:wait_matrix'], ds=V['sync:submit_transfer'], dw=V['sync:wait_transfer']); k = cont.get('vector|matrix:softmax'); c = {('v', 'm'): k['vector'], ('m', 'v'): k['matrix']} if k else {}; P = [q for q in F.p.values() if q['role'] == 'cover']
    for q in P:
        x = q['x']; r = out.setdefault(x['config'], {}); us = q['us']
        if us is None: r[q['id']] = q['problems']; continue
        if x['vec'] and not x['products']: f = V['sync:fork_join'] + x['rounds'] * V['block:softmax_row'] + x['cols64'] * V['block:softmax_v4']; n = 'softmax'
        elif not x['vec']: w = dict(short=x['tiles_short'], outs=x['outs'], prefix=x['prefix']); f = max(start_time(V, x['products'], **w), engine_time(V, **w)); n = f"products_{q['params']['nq']}{q['params']['np']}"
        else:
            v, h = (next((p['us'] for p in P if p['x']['config'] == x['config'] and p['x']['vec'] == a and p['x']['products'] == b and (not b or p['params']['nq'])), None) for a, b in ((1, 0), (0, x['products'])))
            if None in (v, h): r[q['id']] = 'a single value is missing'; continue
            f = replay(v, (0, 0.), (x['products'], h - sy['hs'] - sy['hw']), c, sy); n = 'together'
        r[n] = dict(us=us, expected=f, error=f / us - 1)
    return out
def run(files, golden, quiet=False):
    F = Fit(load(files, json.loads(Path(golden).read_text()))); x = lambda n: (lambda q: q['x'].get(n, 0)); one = lambda q: 1; V = F.val
    # 1 synchronisation
    F.const('sync:fork_join', ['fork6'])
    F.line('dma_hidden', {'_dma_hidden_base': one, '_dma_pair': x('submits'), 'sync:wait_transfer': lambda q: q['x']['waits'] - q['x']['submits']})
    F.line('hmx_hidden', {'_hmx_hidden_base': one, '_hmx_pair': x('submits'), 'sync:wait_matrix': lambda q: q['x']['waits'] - q['x']['submits']})
    for e, n in (('dma', 'transfer'), ('hmx', 'matrix')):
        if f'_{e}_pair' in V and f'sync:wait_{n}' in V and not {f'_{e}_pair', f'sync:wait_{n}'} & set(F.why):
            V[f'sync:submit_{n}'] = V[f'_{e}_pair'] - V[f'sync:wait_{n}']; F.se[f'sync:submit_{n}'] = math.hypot(F.se[f'_{e}_pair'], F.se[f'sync:wait_{n}'])
            if V[f'sync:submit_{n}'] <= 0: F.why[f'sync:submit_{n}'] = 'not positive'
        else: F.why[f'sync:submit_{n}'] = F.why.get(f'sync:wait_{n}') or F.why.get(f'_{e}_pair') or 'hidden programs gave nothing'
    # 2 engines alone; a chain of d jobs costs: idle start once + (d - 1) x queued start + the work
    M = 1 << 20; chain = lambda q: q['x']['depth'] - 1; per = lambda n: (lambda q: q['x'][n] * q['x']['depth'])
    # the matrix engine works behind the thread that feeds it: a chain takes the longer of (start + handing over the instructions) and (the engine's own work).
    # A long-reduction instruction carries 32 tiles, handing it over costs nothing measurable
    F.either('hmx', {'_matrix_idle': one, 'matrix:start_queued': chain, 'matrix:issue_output': per('outs'), 'matrix:issue_tile': per('tiles_short'), 'matrix:issue_prefix': per('prefix'), 'matrix:issue_norm': per('norm')},
             {'matrix:tile_short': per('tiles_short'), 'matrix:tile_long': per('tiles_deep'), 'matrix:output': per('outs'), 'matrix:prefix': per('prefix')},      # the normalisation never shows this limit (4 to 48 tile rows, 1 to 16 jobs): it costs its handing over, matrix:issue_norm
             lambda q: None if {'sync:submit_matrix', 'sync:wait_matrix'} - set(V) else 0. if q is None else q['x']['depth'] * (V['sync:submit_matrix'] + V['sync:wait_matrix']))
    for lab, sel in (('near', lambda q: q['x']['window'] <= 8 * M and q['x']['pattern'] != 'wide'), ('far', lambda q: q['x']['window'] > 8 * M)):
        F.line('dma_in', {f'_in_idle_{lab}': one, f'transfer:start_queued_{lab}': chain, f'transfer:kib_in_{lab}': per('kib'), f'transfer:row_in_{lab}': per('rows')}, sel=sel, label=f'dma_in_{lab}')
    F.line('dma_out', {'_out_idle': one, 'transfer:start_queued_out': chain, 'transfer:kib_out': lambda q: max(q['x']['kib'], q['x']['rows'] * GRAIN / 1024) * q['x']['depth'], 'transfer:row_out': per('rows'), 'transfer:flush_row': per('flush_rows'), 'transfer:flush_kib': lambda q: q['x']['kib'] * q['x']['depth'] * bool(q['x']['flush_rows'])})      # a row shorter than the write grain takes the time of a whole grain
    # a start of zero is possible (then submit + wait already hold everything): same rule as for fitted terms, plan 'fit'
    for new, idle, n in (('matrix:start', '_matrix_idle', 'matrix'), ('transfer:start_near', '_in_idle_near', 'transfer'), ('transfer:start_far', '_in_idle_far', 'transfer')):
        a = [idle, f'sync:submit_{n}', f'sync:wait_{n}']
        if all(k in V for k in a) and not set(a) & set(F.why): V[new] = V[a[0]] - V[a[1]] - V[a[2]]; F.se[new] = math.sqrt(sum(F.se[k] ** 2 for k in a)); small = min(q['us'] for q in F.rows('hmx' if n == 'matrix' else 'dma_in') if q['us']); (None if V[new] > 0 else V.update({new: 0.}) if -V[new] <= 2 * F.se[new] and -V[new] < .05 * small else F.why.setdefault(new, f'below zero ({V[new]:.3g} us +- {2 * F.se[new]:.2g})'))
        else: F.why[new] = 'needs ' + ', '.join(k for k in a if k not in V or k in F.why)
    # the jobs of the hidden programs must have been finished when the filler ended, otherwise their slope is not submit + wait
    for base, idle, q, n, name in (('_dma_hidden_base', '_in_idle_near', 'transfer:start_queued_near', 8, 'transfer'), ('_hmx_hidden_base', '_matrix_idle', 'matrix:start_queued', 4, 'matrix')):
        if all(k in V for k in (base, idle, q)):
            F.rep[f'hidden_{name}'] = dict(filler_us=V[base], jobs_need_us=V[idle] + (n - 1) * V[q])
            if V[base] < 1.2 * (V[idle] + (n - 1) * V[q]): F.why[f'sync:submit_{name}'] = f'filler of {V[base]:.1f} us too short to hide {n} jobs ({V[idle] + (n - 1) * V[q]:.1f} us)'
    # 3 blocks: fork-join fixed, then the form of the model
    for g in ('prepare_q_pair', 'prepare_k_col', 'prepare_k_tile', 'prepare_v', 'store_vtcm', 'store_ddr', 'pack_act1', 'pack_act2', 'unpack_vtcm', 'unpack_ddr'): F.line(g, {f'block:{g}': x('rounds')}, {'sync:fork_join': one})
    # the activation pack is bound by its transfers: a part per KiB and filling / draining the chain once; with one staging slot also a part per
    # row pair, because a thread cannot fetch while it packs; the transfers are the same, so the part per KiB is that of two slots
    F.line('pack_act2', {'pack:fill2': one, 'pack:kib2': x('kib')}, {'sync:fork_join': one}, label='pack_act2_parts'); F.line('pack_act1', {'pack:fill1': one, 'pack:pair1': x('pairs')}, {'sync:fork_join': one, 'pack:kib2': x('kib')}, label='pack_act1_parts')
    F.line('unpack_ddr', {'block:unpack_ddr_kib': lambda q: max(q['x']['kib'], q['params']['BR'] * GRAIN / 1024)}, {'sync:fork_join': one}, label='unpack_ddr_grain')      # bound by the write-back: a row of 256 bytes takes the time of 512
    F.line('softmax', {'block:softmax_row': x('rounds'), 'block:softmax_v4': x('cols64')}, {'sync:fork_join': one})
    # 4 main thread
    F.line('clear', {'main:clear_kib': x('kib')}); F.line('inverse_known', {'main:inverse_row_known': x('rows')}); copied = lambda q: q['x']['rows'] * q['x']['copies']; F.line('inverse', {'main:inverse_copy': copied}, {'main:inverse_row_known': x('rows')}); F.line('fill_heads', {'main:fill_row': x('rows')})
    # the kernel's main thread with empty vector blocks: what is left after the counted fork-joins, submits, waits, inverse and fill
    calls = {'sync:fork_join': x('forks'), 'sync:submit_matrix': x('submit_matrix'), 'sync:wait_matrix': x('wait_matrix'), 'sync:submit_transfer': x('submit_transfer'), 'sync:wait_transfer': x('wait_transfer')}
    F.line('stream_fa', {'main:unit': x('units')}, {**calls, 'main:fill_row': x('rows'), 'main:inverse_row_known': x('rows'), 'main:inverse_copy': copied})
    F.line('stream_gemm', {'main:gemm_pass': x('passes')}, {**calls, 'transfer:flush_row': x('flush_rows'), 'transfer:flush_kib': x('flush_kib')})
    F.const('main:call_fa', ['callfa_192x320', 'callfa_256x256']); F.const('main:call_gemm', ['callge_480x128x4096', 'callge_512x64x2048'])
    need = {'sync:submit_transfer', 'sync:wait_transfer', 'sync:submit_matrix', 'sync:wait_matrix'}
    cont = contention(F) if need <= set(V) and not need & set(F.why) else F.why.setdefault('contention', 'needs submit and wait costs') and {}
    rep = dict(status='DEVELOPMENT RESULT, NOT AUDITED', files=[str(f) for f in files], terms={k: dict(us=v, two_se=2 * F.se[k] if k in F.se else None) for k, v in sorted(V.items())}, groups=F.rep, contention=cont, undetermined=F.why, points={i: dict(us=q['us'], processes=q['processes'], spread=q.get('spread'), problems=q['problems'], detail=q.get('detail')) for i, q in F.p.items()})
    # 5 reported only
    u = lambda i: F.p.get(i, {}).get('us'); rep['idle_gap_us'] = {e: {b: dict(gap=u(f'gapn_{b}'), start_after_gap=u(f'gap{e[0]}_{b}') - u(f'gapn_{b}')) for b in (250, 1000, 4000, 16000, 64000) if u(f'gap{e[0]}_{b}') and u(f'gapn_{b}')} for e in ('hmx', 'dma')}
    b0 = u('gapn_4000'); sy = {k: V.get(k) for k in ('sync:submit_matrix', 'sync:wait_matrix', 'matrix:tile_long', 'matrix:output')}
    if b0 and None not in sy.values(): rep['wait_returns_early_us'] = {i: sy['sync:submit_matrix'] + sy['sync:wait_matrix'] + q['x']['tiles'] * sy['matrix:tile_long'] + q['x']['outs'] * sy['matrix:output'] - (q['us'] - b0) for i, q in F.p.items() if i.startswith('gaph_') and 'tiles' in q['x'] and q['us']}
    rep['inverse_next_to_products'] = {i: q['us'] / q['x']['blocks'] for i, q in F.p.items() if q['group'] == 'inverse_busy' and q['us']} | ({'alone': u('invr_192s960g4') / 5} if u('invr_192s960g4') else {})
    rep['stores_without_a_pause'] = {i: dict(us=q['us'], with_pause=u(i[0] + 'd' + i[2:])) for i, q in F.p.items() if q['group'].endswith('back_to_back') and q['us']}; rep['contention_by_size'] = getattr(F, 'sizes', {})
    rep['softmax_value_dependence'] = {t: u(f'sm_192x320g4{t}') / u('sm_192x320g4') - 1 for t in ('zero', 'inf', 'int') if u(f'sm_192x320g4{t}') and u('sm_192x320g4')}
    rep['three_engines'] = getattr(F, 'triple', {}); rep['coverage'] = coverage(F, cont)
    return F, rep
def mapping(V):
    """hardware and block terms -> the coefficient names of tw_opt/kernels.py (rules: analysis-plan.json, 'mapping')"""
    f, b = V['sync:fork_join'], {k[6:]: v for k, v in V.items() if k.startswith('block:')}; pair = lambda n: V[f'sync:submit_{n}'] + V[f'sync:wait_{n}']
    fa = {'matrix:hmx_tile': V['matrix:tile_short'], 'matrix:hmx_out': V['matrix:output'], 'matrix:job': V['matrix:start'], 'transfer:dma_kib': V['transfer:kib_in_near'] + 4 * V['transfer:row_in_near'], 'transfer:job': V['transfer:start_near'],
          'coordinator:call': V['main:call_fa'], 'coordinator:dispatch_stream': f, 'coordinator:hmx_submit': V['sync:submit_matrix'], 'coordinator:dma_submit': V['sync:submit_transfer'], 'coordinator:hmx_wait': V['sync:wait_matrix'], 'coordinator:dma_wait': V['sync:wait_transfer'],
          'coordinator:unit': V['main:unit'], 'coordinator:qblock': 0.0, 'coordinator:fill_row': V['main:fill_row'], 'coordinator:inverse_row': V['main:inverse_row_known'] + V['main:inverse_copy'],      # qblock: part of unit; the unpatched model has one number for the inverse, the form with one call per step
          'coordinator:tail_kib': V['main:clear_kib'],
          **{f'vector:{k}': b[k] for k in ('prepare_q_pair', 'prepare_k_col', 'prepare_k_tile', 'prepare_v', 'softmax_row', 'softmax_v4', 'store_vtcm', 'store_ddr')}}
    fa_x = {'matrix:prefix': V['matrix:prefix'], 'matrix:norm': V['matrix:issue_norm'], 'coordinator:inverse_copy': V['main:inverse_copy'], 'coordinator:inverse_row_known': V['main:inverse_row_known']}
    kib = V['transfer:kib_in_far'] + V['transfer:row_in_far'] / 8
    ge = {'coordinator:call': V['main:call_gemm'], 'coordinator:dispatch': f + pair('matrix') + 2 * pair('transfer'), 'matrix:hmx_tile': V['matrix:tile_long'], 'matrix:hmx_out': V['matrix:output'], 'transfer:dma_kib': kib, 'transfer:dma_row': V['transfer:row_out'] + V['transfer:flush_row'] + V['transfer:flush_kib'] / 2,      # rows of 128 columns = 512 bytes
          **{f'vector:{k}': b[k] for k in ('pack_act1', 'pack_act2', 'unpack_vtcm', 'unpack_ddr')}}
    # extra keys, used only by patches/kernels-hw-terms.patch
    ge_x = {'coordinator:fork_join': f, 'coordinator:hmx_submit': V['sync:submit_matrix'], 'coordinator:hmx_wait': V['sync:wait_matrix'], 'coordinator:dma_submit': V['sync:submit_transfer'], 'coordinator:dma_wait': V['sync:wait_transfer'], 'coordinator:flush_row': V['transfer:flush_row'], 'coordinator:flush_kib': V['transfer:flush_kib'], 'coordinator:pass': V['main:gemm_pass'], 'transfer:grain_kib': GRAIN / 1024, 'vector:unpack_ddr_kib': V['block:unpack_ddr_kib'], 'pack:fill1': V['pack:fill1'], 'pack:kib1': V['pack:kib2'], 'pack:pair1': V['pack:pair1'], 'pack:fill2': V['pack:fill2'], 'pack:kib2': V['pack:kib2'], 'matrix:job': 0.0,      # these products are bound by the engine: the start of a queued one lies under the one before
            'transfer:job': V['transfer:start_queued_far'], 'transfer:out_kib': V['transfer:kib_out'], 'transfer:out_row': V['transfer:row_out']}
    return dict(fa=fa, gemm=ge, fa_patch_terms=fa_x, gemm_patch_terms=ge_x)
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('files', nargs='+'); a.add_argument('--out', default=str(R / 'model/calib-H.json')); a.add_argument('--golden', default=str(R / 'model/golden.json')); a = a.parse_args(); out = Path(a.out); out.unlink(missing_ok=True)
    plan = R / 'model/analysis-plan.json'; assert hashlib.sha256(plan.read_bytes()).hexdigest() == Path(str(plan) + '.sha256').read_text().split()[0], 'analysis plan changed'
    F, rep = run(a.files, a.golden); Path(str(out) + '.report.json').write_text(json.dumps(rep, indent=1) + '\n')
    bad = {i: q['problems'] for i, q in F.p.items() if q['us'] is None}; print(len(F.p) - len(bad), 'of', len(F.p), 'points valid;', 'largest spread between processes', max([(round(q['spread'], 4), i) for i, q in F.p.items() if q.get('spread') is not None], default=None)); [print('  no value:', i, b) for i, b in list(bad.items())[:20]]
    for k, v in sorted(F.val.items()): print(f'  {k:32s} {v:11.5f} us  +- {2 * F.se.get(k, float("nan")):.5f}')
    for g, r in F.rep.items():
        if 'mean_abs' in r: print(f"  {g:16s} {r['points']:3d} points  mean error fit {r['mean_abs']['fit']:.3f}  held out {r['mean_abs']['held'] if r['mean_abs']['held'] is None else round(r['mean_abs']['held'], 4)}  {r['note']}")
    for k, c in rep['contention'].items(): print('  contention', k, {n: round(x, 3) for n, x in c.items() if isinstance(x, float)}, c['range'])
    for k, c in rep['coverage'].items(): print('  coverage', k, {n: round(x['error'], 4) if isinstance(x, dict) else x for n, x in c.items()} if isinstance(c, dict) else c)
    for k, c in rep['contention_by_size'].items(): print('  vector|matrix at', k, {i: f"{x['error']:+.3f} (without {x['error_without_contention']:+.3f}, own factor {x['factor_of_this_pair']:.3f})" for i, x in c.items()})
    for k in ('wait_returns_early_us', 'inverse_next_to_products', 'stores_without_a_pause'): print('  ' + k, json.dumps(rep.get(k)))
    print('  three engines', {k: round(x['error'], 4) for k, x in rep['three_engines'].items()})
    print('  idle gap', json.dumps(rep['idle_gap_us'])); print('  softmax by values', rep['softmax_value_dependence'])
    if F.why:
        print('\nUNDETERMINED, no coefficient file written:'); [print('  ', k, '--', w) for k, w in F.why.items()]; sys.exit(3)
    out.write_text(json.dumps(dict(status='DEVELOPMENT RESULT, NOT AUDITED', hardware=HW['name'], source=[str(f) for f in a.files], analysis_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(), **mapping(F.val), contention={k: {n: x for n, x in c.items() if n in ('vector', 'matrix', 'transfer')} for k, c in rep['contention'].items()}, terms=F.val), indent=1) + '\n'); print('wrote', out)
