"""Lag-pipeline serial programs (2026-12-21, batch C of sched-allops): a loop over items (item i = (chunk w, head group k), i = w * P + k, P items per
chunk), every item runs the same chain of blocks: vector blocks (one worker per head of the item, HPW heads per worker), matrix blocks (all heads
of the item on the matrix engine), and a carried value per head (a "head" buffer, written by item i, read as "@prev" by item i + P = the same heads,
next chunk).  Per window of chunks, window blocks run once before the item loop (their buffers are read only by the items).

Code form ("stepjob with lag", the Mamba2 v2 outer): per step k
    [hmx_run(the matrix blocks at position 2k)]  work_run(the vector blocks at position 2k)  [wait_hmx_run]  [hmx_run + wait (position 2k + 1)]
A plan:  off    block -> step offset: block b of item i runs in step i + off[b]
         after  matrix blocks: False = concurrent with the work_run of its step (position 2 (i + off)), True = after it (position 2 (i + off) + 1)
         order  the vector blocks of one step in job order (every worker: for each of its heads: the blocks in this order)
         slots  S: "slot" buffers of item i live in slot i % S
         hpw    heads per worker per step (an item = workers * hpw heads)
         window chunks per window (only the footprint and the per-window cost; the item loop drains at the end of every window)
check() enumerates the block instances of N items (N = 1 .. several rounds of P) and tests, per head index, every RAW and WAR of the serial order
against the happens-before of the form: a smaller position is earlier; at equal positions two vector blocks are ordered by the job order (same
worker: same head index), two matrix blocks by the serial order (one matrix job); a vector and a matrix block at the same position are unordered.
DMA of the vector blocks is part of the block (fetch joined before the use, stores joined at the end of the job: the runtime flushes a worker's DMA
when its job ends).  time() sums the steps: max(vector work of the busiest worker, concurrent matrix work) + the price of one step, plus the window
blocks and the fixed part.  No block name, operator or shape appears here.
usage: python3 lag.py <examples/case.py> [--out solve.json]
"""
import itertools
import json
import math
import sys
import time as clock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serial_front  # noqa: E402

RESOLUTION = 0.005                   # plans within 0.5 % of the fastest model time tie; the tie goes to the smallest footprint, then to the plan
                                     # with the fewest fields changed from the core plan


def load(path):
    """path: examples/<case>.py; the tables of its serial program and its cost model (schedules/<case>.py)"""
    return serial_front.load(path, "lag")


def name(r):
    return r.split("@")[0]


def pos(plan, b, i, m):
    """position of block b of item i: step R i + off[b] (R = plan "stride", default 1); a matrix block "after" its step's work_run: + 1"""
    o = plan["off"][b]
    return 2 * (plan.get("stride", 1) * i + o) + (1 if m.ENGINE[b] == "matrix" and plan["after"].get(b, False) else 0)


def hb(plan, m, x, y):
    """x = (block, item), y = (block, item), same head index: does x happen before y?"""
    px, py = pos(plan, x[0], x[1], m), pos(plan, y[0], y[1], m)
    if px != py:
        return px < py
    ex, ey = m.ENGINE[x[0]], m.ENGINE[y[0]]
    if ex == "vector" and ey == "vector":
        ox, oy = plan["order"].index(x[0]), plan["order"].index(y[0])
        return (ox, x[1]) < (oy, y[1]) if ox != oy else x[1] < y[1]
    if ex == "matrix" and ey == "matrix":                # one matrix job per position: items in order, blocks in serial order
        return (x[1], m.ORDER.index(x[0])) < (y[1], m.ORDER.index(y[0]))
    return False


def check(m, plan, n, P):
    """violations (texts) for n items, P items per chunk (carried distance); [] = legal"""
    err = []
    S = plan["slots"]
    blocks = m.ORDER
    if sorted(plan["order"]) != sorted(b for b in blocks if m.ENGINE[b] == "vector"):
        return ["plan: the job order must list every vector block once"]
    if set(plan["off"]) != set(blocks):
        return ["plan: every item block needs an offset"]
    if min(plan["off"].values()) < 0:
        return ["plan: negative offset"]
    # versions: (buffer, item) written by block
    for b in blocks:
        for r in m.READS[b]:
            w, prev = name(r), r.endswith("@prev")
            kind = m.BUFFERS[w]
            if kind not in ("slot", "head"):
                continue
            writers = [x for x in blocks if w in m.WRITES[x]]
            for i in range(n):
                v = i - P if prev else i                      # the version this read wants
                if v < 0:
                    continue                                   # the initial value (before the loop)
                for x in writers:
                    if x == b and not prev:
                        continue                               # the block's own write (read-modify-write of a region)
                    if not prev and blocks.index(x) > blocks.index(b):
                        continue                               # a later writer of the same item is not the producer
                    if not hb(plan, m, (x, v), (b, i)):
                        err.append(f"RAW {w}: {x}(item {v}) -> {b}(item {i})")
    for w, kind in m.BUFFERS.items():
        if kind not in ("slot", "head"):
            continue
        writers = [x for x in blocks if w in m.WRITES[x]]
        readers = [(b, name(r), r.endswith("@prev")) for b in blocks for r in m.READS[b] if name(r) == w]
        step = S if kind == "slot" else P                     # the next writer of the same storage: item i + S (slot) / i + P (head)
        for i in range(n):
            j = i + step
            if j >= n:
                continue
            for x in writers:
                # every reader of version i (and readers of the same item that read the old value) must be over before x(j) overwrites it
                for b, _, prev in readers:
                    ri = i + P if prev else i
                    if kind == "slot" and prev:
                        continue
                    if ri >= n or (b, ri) == (x, j):
                        continue
                    if kind == "head" and prev and ri == j:
                        if b == x:
                            continue                           # read-modify-write in one block
                        if not hb(plan, m, (b, ri), (x, j)):
                            err.append(f"WAR {w}: {b}(item {ri}) reads the old value after {x}(item {j}) wrote it")
                        continue
                    if not hb(plan, m, (b, ri), (x, j)):
                        err.append(f"WAR {w}: {b}(item {ri}) -> {x}(item {j}) (slot reuse)" if kind == "slot" else f"WAR {w}: {b}(item {ri}) -> {x}(item {j})")
    return sorted(set(err))


def legal(m, plan, P0=1):
    """violations for every carried distance P >= P0 that a runtime worker count <= the maximum can give (P0, P0 + 1, 2 P0, 3 P0)"""
    out = []
    Ps = sorted({P0, P0 + 1, 2 * P0, 3 * P0})
    for P in Ps:
        for n in sorted({1, 2, P, P + 1, 2 * P + 1, 3 * P + 2}):
            out += [f"P={P} n={n}: {e}" for e in check(m, plan, n, P)]
    return out


# ---- model ----
def items(m, shape, plan, nb):
    """heads of every item of one chunk round"""
    W = min(m.WORKERS, nb)
    per = W * plan["hpw"]
    return [min(per, nb - k * per) for k in range(math.ceil(nb / per))]


def worker_heads(m, nh, plan, nb):
    """heads of the busiest worker in an item of nh heads (head j -> worker j % W)"""
    W = min(m.WORKERS, nb)
    return math.ceil(nh / W)


def time(m, shape, plan, prices=None):
    """µs of the model for one call.  Batches of resident heads one after the other (m.RESIDENT(shape[, plan])); per batch the windows, per
    window the steps.  Vector work of a step: the busiest worker (m.VECTOR_US(block, heads of the item, workers, plan, prices) if the program
    defines it, else ceil(heads / workers) x price)."""
    p = {**m.PRICES, **(prices or {})}
    try:
        nb_full = m.RESIDENT(shape, plan)
    except TypeError:
        nb_full = m.RESIDENT(shape)
    nchunks = m.CHUNKS(shape)
    R = plan.get("stride", 1)
    total = p["fixed"]
    span = max(plan["off"].values()) + 1
    for h0 in range(0, m.HEADS(shape), nb_full):
        nb = min(nb_full, m.HEADS(shape) - h0)
        sizes = items(m, shape, plan, nb)
        P = len(sizes)
        if hasattr(m, "BATCH_STRIDE"):                   # dev-ssd-kda (2026-12-22): a batch with fewer items per chunk may need a larger stride
            R = m.BATCH_STRIDE(shape, plan, P)
        total += p.get("batch_fixed", 0.0)
        for c0 in range(0, nchunks, plan["window"]):
            nwc = min(plan["window"], nchunks - c0)
            total += m.WINDOW_US(shape, plan, nwc, p)
            n = nwc * P
            at = {}
            for b in m.ORDER:
                for i in range(n):
                    at.setdefault(R * i + plan["off"][b], []).append((b, i))
            for k in range(R * (n - 1) + span):
                v = mc = ma = ms = 0.0
                hv = hm = False
                for b, i in at.get(k, []):
                    nh = sizes[i % P]
                    hv |= m.ENGINE[b] == "vector"
                    hm |= m.ENGINE[b] == "matrix" and plan["after"].get(b, False)
                    if m.ENGINE[b] == "vector":
                        v += m.VECTOR_US(b, nh, min(m.WORKERS, nb), plan, p) if hasattr(m, "VECTOR_US") else worker_heads(m, nh, plan, nb) * p[b]
                    elif m.ENGINE[b] == "matrix":
                        x = p["matrix_job"] + nh * p[b]
                        ser = nh * p.get(b + "_serial", 0.0)      # part paid by the coordinator before the step's work_run starts (cannot overlap)
                        if plan["after"].get(b, False):
                            ma += x + ser
                        else:
                            mc += x
                            ms += ser
                if hv or at.get(k):
                    total += ms + max(v, mc) + (p["step"] if hv else 0.0) + (ma + p["matrix_wait"] if hm else 0.0)
    return total


def solve(path, shapes=None):
    m = load(path)
    out = []
    for shape in (shapes or m.SHAPES):
        t0 = clock.time()
        cands, illegal, too_big, seen = [], 0, 0, {}
        cal = getattr(m, "CALIBRATED", None)   # dev-allops-fix2 (2026-12-22): optional {plan field: values the prices were fitted on}; plans outside it are not picked
        for plan in m.PLANS(shape):
            if cal and any(plan.get(k) not in v for k, v in cal.items()):
                continue
            key = json.dumps({k: plan.get(k) for k in ("off", "after", "order", "slots", "stride")}, sort_keys=True) + str(m.P(shape, plan))
            if key not in seen:
                seen[key] = not legal(m, plan, m.P(shape, plan))
            if not seen[key]:
                illegal += 1
                continue
            fp = m.ONCHIP(shape, plan)
            if fp > m.CAPACITY:
                too_big += 1
                continue
            cands.append((round(time(m, shape, plan), 3), fp, json.dumps(plan, sort_keys=True), plan))
        cands.sort(key=lambda x: (x[0], x[1], x[2]))
        core = m.CORE(shape)
        core_err = legal(m, core, m.P(shape, core))
        core_t = round(time(m, shape, core), 3)
        ties = [c for c in cands if c[0] <= cands[0][0] * (1 + RESOLUTION)]
        near = lambda q: sum(json.dumps(q[k], sort_keys=True) != json.dumps(core[k], sort_keys=True) for k in core)   # fields that differ from the core plan
        best = min(ties, key=lambda c: (c[1], near(c[3]), c[0], c[2]))[3]
        out.append(dict(shape=m.TAG(shape), enumerated=len(cands) + illegal + too_big, legal_fitting=len(cands), illegal=illegal, too_big=too_big,
                        distinct_orders_checked=len(seen), pick=best, pick_us=round(time(m, shape, best), 3), pick_onchip=m.ONCHIP(shape, best),
                        fastest_us=cands[0][0], top5=[dict(c[3], us=c[0], onchip=c[1]) for c in cands[:5]],
                        core=core, core_us=core_t, core_legal=not core_err, core_onchip=m.ONCHIP(shape, core),
                        core_rank=1 + sum(c[0] < core_t for c in cands), core_is_pick=json.dumps(core, sort_keys=True) == json.dumps(best, sort_keys=True),
                        model_core_over_pick=round(core_t / time(m, shape, best), 4), seconds=round(clock.time() - t0, 3)))
    return dict(status="model only, nothing built or measured", program=str(path), results=out)


def main():
    a = sys.argv[1:]
    r = solve(a[0])
    for x in r["results"]:
        print(f"{x['shape']}: {x['enumerated']} plans, {x['legal_fitting']} legal+fit; pick {json.dumps(x['pick'], sort_keys=True)} {x['pick_us']} us;"
              f" core {x['core_us']} us rank {x['core_rank']} {'= pick' if x['core_is_pick'] else ''}")
    if "--out" in a:
        Path(a[a.index("--out") + 1]).write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
