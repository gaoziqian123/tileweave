"""Token-resident programs (2026-12-21, batch B of sched-allops): one persistent matrix job walks the tokens in order (product of token t needs the
packed input of t, the input ring slot t % QR and the output ring slot t % OR free); W persistent vector workers own the tokens statically
(token t -> worker t % W, no atomic claiming): they PACK the input of token t (into ring slot t % QR, after the matrix job is done with t - QR)
and FINISH the output of token t (after the matrix job is done with t; frees the output slot).
A plan: the lead L = how many token positions the packing of token t runs before the finishing of token t; every worker takes its events in
position order (pack of t at position t - L, finish of t at position t; at equal positions the pack first).
check(): an exact simulation of the waits for small T / W / ring sizes: every event must be reachable (no deadlock), ring slots never overwritten
before they are consumed.  time(): the same simulation with prices.  No block name, operator or shape appears here.
usage: python3 tokens.py <examples/case.py> [--out solve.json]"""
import json
import sys
import time as clock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serial_front  # noqa: E402


def load(path):
    """path: examples/<case>.py; the tables of its serial program and its cost model (schedules/<case>.py)"""
    return serial_front.load(path, "tokens")


def simulate(T, W, QR, OR, L, pack=1.0, finish=1.0, matrix=1.0, k_us=0.0):
    """event simulation; returns (end time, None) or (None, reason).  Workers: own events sorted by position; matrix: tokens in order."""
    ev = {w: [] for w in range(W)}
    for t in range(T):
        ev[t % W] += [(t - L, 0, "pack", t), (t, 1, "finish", t)]
    for w in ev:
        ev[w].sort()
    nxt = {w: 0 for w in range(W)}
    clock_w = {w: k_us for w in range(W)}
    packed, finished, mdone = {}, {}, {}          # token -> time
    m_t, m_clock = 0, k_us
    progress = True
    while progress:
        progress = False
        if m_t < T and m_t in packed and (m_t - OR < 0 or (m_t - OR) in finished):
            start = max(m_clock, packed[m_t], finished.get(m_t - OR, 0.0))
            m_clock = mdone[m_t] = start + matrix
            m_t += 1
            progress = True
        for w in range(W):
            while nxt[w] < len(ev[w]):
                _, _, kind, t = ev[w][nxt[w]]
                if kind == "pack":
                    if t - QR >= 0 and (t - QR) not in mdone:
                        break
                    start = max(clock_w[w], mdone.get(t - QR, 0.0))
                    clock_w[w] = packed[t] = start + pack
                else:
                    if t not in mdone:
                        break
                    start = max(clock_w[w], mdone[t])
                    clock_w[w] = finished[t] = start + finish
                nxt[w] += 1
                progress = True
    if len(finished) < T:
        stuck = [w for w in range(W) if nxt[w] < len(ev[w])]
        return None, f"deadlock: {len(finished)} of {T} tokens finished; workers waiting {stuck[:3]}, matrix at token {m_t}"
    return max(max(finished.values()), m_clock), None


def check(plan, W, QR, OR):
    errs = []
    for T in (1, 2, 3, W, W + 1, 2 * W + 3, QR + OR + 2 * W):
        _, e = simulate(T, W, QR, OR, plan["lead"])
        if e:
            errs.append(f"T={T}: {e}")
    return errs


def solve(path):
    m = load(path)
    out = []
    for s in m.SHAPES:
        t0 = clock.time()
        QR, OR, W = m.RINGS(s)["qr"], m.RINGS(s)["o_ring"], m.WORKERS
        cands, illegal = [], []
        for L in range(0, QR + 2):                     # QR + 1 on purpose: the check decides
            p = dict(lead=L, assignment="static round robin")
            e = check(p, W, QR, OR)
            if e:
                illegal.append(dict(p, why=e[0]))
                continue
            t, _ = simulate(s["T"], W, QR, OR, L, m.PACK_US(s), m.FINISH_US(s), m.MATRIX_US(s), m.KPACK_US(s))
            cands.append((round(t + m.FIXED_US(s), 3), L, p))
        cands.sort(key=lambda c: (c[0], -c[1]))
        best = cands[0]
        ties = [c for c in cands if c[0] <= best[0] * 1.005]
        pick = max(ties, key=lambda c: c[1])           # within the model's resolution: the largest lead (most slack against price errors)
        out.append(dict(shape=s, rings=dict(qr=QR, o_ring=OR), enumerated=len(cands) + len(illegal), legal=len(cands), illegal=illegal,
                        pick=pick[2], pick_us=pick[0], all=[dict(c[2], us=c[0]) for c in cands],
                        core="dynamic claiming by atomics (not a static plan; excluded by the batch rule)", seconds=round(clock.time() - t0, 3)))
    return dict(status="model only, nothing built or measured", program=str(path), results=out)


def main():
    a = sys.argv[1:]
    r = solve(a[0])
    for x in r["results"]:
        print(x["shape"], f"{x['enumerated']} leads, {x['legal']} legal; pick lead {x['pick']['lead']} {x['pick_us']} us; rejected {[i['lead'] for i in x['illegal']]}")
    if "--out" in a:
        Path(a[a.index("--out") + 1]).write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
