"""Ring serial programs (2026-12-21, batch B of sched-allops): a loop over independent work items, split over the workers (or run by the coordinator
alone), each item = fetch (DMA) -> compute blocks -> store (DMA).  Decode-type operators: GEMM decode (item = a group of weight rows), GDN decode
(item = one value head with its state), FA decode (item = one KV block of all heads).

A plan:  depth D  slots of every fetched buffer (item z uses slot z % D)
         lead L   fetch of item z + L is issued right after the compute of item z (0 = no prefetch: fetch, wait, compute)
         store    "sync" (issue + join right after the compute) or "async" (issued after the compute, joined before the next writer of its slot,
                  D slots for the stored buffers too)
         + the item-size parameters of the program (PARAMS), e.g. rows per item, KV block length
check() enumerates the actions of one worker for 1..6 items in program order and tests every RAW / WAR on the slots and that every issue is joined.
time() is an event model of one worker: one DMA queue per worker (FIFO), one compute engine; DMA time = job latency + KiB x per-KiB price x
the number of workers streaming at once (they share the DDR bandwidth); compute = the prices of the program's blocks.  The calibration is the one
of tw_llm/to_solver.py (dev-hw-calib-20261215 calib-H: transfer:dma_kib, transfer:job, coordinator:dma_submit, coordinator:dma_wait).
solve() enumerates every (D, L, store, params) that fits on chip and is legal, ranks by the model; plans within RESOLUTION of the fastest tie and
the tie goes to the smallest on-chip footprint.  No block name, operator or shape appears here.
usage: python3 ring.py <examples/case.py> [--out solve.json]
"""
import itertools
import json
import math
import sys
import time as clock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serial_front  # noqa: E402

CAL = json.loads((Path(__file__).resolve().parents[2] / "calib/calib-H.json").read_text())["fa"]
DMA_KIB, DMA_JOB, SUBMIT, WAIT = CAL["transfer:dma_kib"], CAL["transfer:job"], CAL["coordinator:dma_submit"], CAL["coordinator:dma_wait"]
CAPACITY = 8 << 20
RESOLUTION = 0.005                   # plans within 0.5 % of the fastest model time tie; the tie goes to the smallest footprint


def load(path):
    """path: examples/<case>.py; the tables of its serial program and its cost model (schedules/<case>.py)"""
    return serial_front.load(path, "ring")


def plans(m, shape):
    keys = sorted(m.PARAMS)
    for D in m.DEPTHS:
        for L in range(0, D + 2):                      # L = D + 1 is enumerated on purpose: check() must reject it
            for st in (m.STORES if hasattr(m, "STORES") else ("sync", "async")):
                for vals in itertools.product(*(m.PARAMS[k](shape) if callable(m.PARAMS[k]) else m.PARAMS[k] for k in keys)):
                    yield dict(depth=D, lead=L, store=st, **dict(zip(keys, vals)))


# ---- legality: actions of one worker, in program order ----
def actions(plan, n, same=False):
    """same: the stored buffer is the fetched slot; an async store of item z - D is joined right before the fetch of item z into that slot"""
    D, L, st = plan["depth"], plan["lead"], plan["store"]
    out, joined = [], set()

    def fetch(z):
        if same and st == "async" and z - D >= 0 and z - D not in joined:
            out.append(("join_s", z - D)); joined.add(z - D)
        out.append(("issue_f", z))
    if L > 0:
        for z in range(min(L, n)):
            fetch(z)
    for z in range(n):
        if L == 0:
            fetch(z)
        out.append(("join_f", z))
        if st == "async" and z - D >= 0 and z - D not in joined:
            out.append(("join_s", z - D)); joined.add(z - D)
        out.append(("compute", z))
        if L > 0 and z + L < n:
            fetch(z + L)
        out.append(("issue_s", z))
        if st == "sync":
            out.append(("join_s", z)); joined.add(z)
    if st == "async":
        out += [("join_s", z) for z in range(n) if z not in joined]
    return out


def check(plan, n, same=False):
    """violations (texts) of the serial order: item z reads slot z % D of the fetched buffers and writes slot z % Ds of the stored ones;
    same = the stored buffer IS the fetched slot (state updated in place): the next fetch into the slot must also wait for the store"""
    D = plan["depth"]
    Ds = D if plan["store"] == "async" else 1
    acts = actions(plan, n, same)
    pos = {a: i for i, a in enumerate(acts)}
    err = []
    for z in range(n):
        f, j, c, s = pos.get(("issue_f", z)), pos.get(("join_f", z)), pos.get(("compute", z)), pos.get(("issue_s", z))
        if None in (f, j, c, s) or ("join_s", z) not in pos:
            err.append(f"item {z}: an action is missing (issued and never joined)")
            continue
        if not f < j < c < s < pos[("join_s", z)]:
            err.append(f"RAW item {z}: fetch / join / compute / store out of order")
        p = z - D                                                     # the item before in the same fetch slot
        if p >= 0 and not pos[("compute", p)] < f:
            err.append(f"WAR fetch slot {z % D}: fetch of item {z} before the compute of item {p}")
        if same and p >= 0 and not pos[("join_s", p)] < f:
            err.append(f"WAR fetch slot {z % D}: fetch of item {z} before the store of item {p} (same slot) is over")
        q = z - (D if same else Ds)                                                   # the item before in the same store slot
        if q >= 0 and not pos[("join_s", q)] < c:
            err.append(f"WAR store slot {z % Ds}: compute of item {z} before the store of item {q} is over")
    return err


# ---- model ----
def dma_us(kib, streams):
    return DMA_JOB + kib * DMA_KIB * streams if kib > 0 else 0.0


def time(m, shape, plan):
    """µs of the model for one call: the slowest worker (or the coordinator)"""
    items = m.ITEMS(shape, plan)                       # items of the busiest worker
    streams = m.STREAMS(shape, plan)                   # workers that stream from DDR at the same time
    fk, sk, cu = m.FETCH_KIB(shape, plan), m.STORE_KIB(shape, plan), m.COMPUTE_US(shape, plan)
    D, L, st = plan["depth"], plan["lead"], plan["store"]
    t_dma = t_cpu = 0.0
    fend, cend, send = {}, {}, {}
    issue_at = {}
    for a, z in actions(plan, items, getattr(m, "STORE_FROM_FETCH", False)):
        if a == "issue_f":
            t_cpu += SUBMIT
            start = max(t_cpu, t_dma)
            t_dma = fend[z] = start + dma_us(fk, streams)
        elif a == "join_f":
            t_cpu = max(t_cpu, fend[z]) + WAIT
        elif a == "compute":
            t_cpu = cend[z] = t_cpu + cu
        elif a == "issue_s":
            if sk > 0:
                t_cpu += SUBMIT
                start = max(t_cpu, t_dma)
                t_dma = send[z] = start + dma_us(sk, streams)
            else:
                send[z] = t_cpu
        elif a == "join_s":
            t_cpu = max(t_cpu, send[z]) + (WAIT if sk > 0 else 0.0)
    return m.FIXED_US(shape, plan) + t_cpu


def footprint(m, shape, plan):
    return m.ONCHIP(shape, plan)


def solve(path, shapes=None):
    m = load(path)
    out = []
    for shape in (shapes or m.SHAPES):
        t0 = clock.time()
        cands, illegal, too_big = [], 0, 0
        for p in plans(m, shape):
            if footprint(m, shape, p) > CAPACITY:
                too_big += 1
                continue
            err = [e for n in range(1, 7) for e in check(p, n, getattr(m, "STORE_FROM_FETCH", False))]
            if err:
                illegal += 1
                continue
            cands.append((round(time(m, shape, p), 3), footprint(m, shape, p), json.dumps(p, sort_keys=True), p))
        cands.sort(key=lambda x: (x[0], x[1], x[2]))
        core = m.CORE(shape)
        core_err = [e for n in range(1, 7) for e in check(core, n, getattr(m, "STORE_FROM_FETCH", False))]
        core_t = round(time(m, shape, core), 3)
        ties = [c for c in cands if c[0] <= cands[0][0] * (1 + RESOLUTION)]
        best = min(ties, key=lambda c: (c[1], c[0], c[2]))[3]          # within the model's resolution: the smallest footprint
        ties = [c[3] for c in ties]
        out.append(dict(shape=shape, enumerated=len(cands) + illegal + too_big, legal_fitting=len(cands), illegal=illegal, too_big=too_big,
                        pick=best, pick_us=round(time(m, shape, best), 3), pick_onchip=footprint(m, shape, best), fastest_us=cands[0][0], top5=[dict(c[3], us=c[0], onchip=c[1]) for c in cands[:5]],
                        core=core, core_us=core_t, core_legal=not core_err, core_rank=1 + sum(c[0] < core_t for c in cands),
                        core_is_pick=core == best, core_within_0_5pct=any(core == x for x in ties), seconds=round(clock.time() - t0, 3)))
    return dict(status="model only, nothing built or measured", program=str(path), calibration="dev-hw-calib-20261215 calib-H (fa)", results=out)


def main():
    a = sys.argv[1:]
    r = solve(a[0])
    for x in r["results"]:
        print(f"{x['shape']}: {x['enumerated']} plans, {x['legal_fitting']} legal+fit; pick {x['pick']} {x['pick_us']} us; core {x['core_us']} us rank {x['core_rank']}"
              f" {'= pick' if x['core_is_pick'] else ''}")
    if "--out" in a:
        Path(a[a.index("--out") + 1]).write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
