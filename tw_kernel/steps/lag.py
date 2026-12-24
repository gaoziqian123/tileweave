"""Schedules of a lag program: a chain of blocks per (chunk, head), a value per head that goes from chunk to chunk (prev), optionally blocks per window of chunks.

The pairs (chunk, head) of a window are counted head by head, chunk after chunk, and cut into items of W * hpw pairs (W workers, team of them at most).  Step k of the kernel (lag_generate.py) is
    [hmx_run(the matrix blocks beside the step)]  work_run(the vector blocks of the step)  [wait]  [hmx_run(the matrix blocks behind it) + wait]
A plan:  off       block -> step offset: block b of item i runs in step stride * i + off[b]
         after     matrix block: False = beside the work_run of its step, True = behind it
         order     the vector blocks of one step in job order (every worker: for each of its pairs: the blocks in this order)
         cut       "run": the cut does not stop at the end of a chunk, only the last item can be a short one, a head goes from worker to worker;
                   "chunk": every chunk starts a new item, its last item can be short, a head stays with its worker
         team      workers that share an item: fewer than all of them when the buffers of an item are large
         slots     the buffers of item i live in slot i % slots          hpw       pairs per worker and item          stride    steps between two items
         sync      absent: the steps are fork and join as above.  "team": one vector job and one matrix job for all steps of a window; the matrix job starts step k when every worker
                   has finished step k - 1, a worker starts step k when the matrix job has finished step k - 1; workers do not wait for each other.  Only without blocks behind a step
         window    chunks per window                                      resident  heads that are on the chip at a time (batches of heads one after the other)
plans() enumerates them; check() enumerates the block instances and tests every read after write and write after read of the serial order against the order that the
steps give: an earlier position is earlier (sync = team: between two workers only with a whole step between them); at one position two vector blocks are ordered only on the same worker, two matrix blocks by their place in the job, a vector
and a matrix block not at all.  footprint: the buffers of the generated kernel (lag_generate.py).  time() sums the steps: max(vector work of the busiest worker, matrix
work beside it) + matrix work behind it + the price of a step, plus the window blocks and the fixed part; with sync = team the price of a step is `sync` and the two jobs start once.  No block name, operator or shape appears here.

A program without a chunk loop is one chunk.
Cost data in schedules/<case>.py: SHAPES, TAG(shape), CAPACITY, PRICES (a table or a function of the shape, us: every vector block per pair, every matrix block per pair, step, matrix_job, matrix_wait, fixed,
optional batch_fixed, optional sync: a step of sync = team, without this price the plans have no such form, optional fetch: a block that is the first one of a job waits for its own DMA, the DMA of a later one is hidden behind the
blocks in front of it), optional WINDOW_US(shape, plan, chunks, prices).
usage: python3 lag.py <examples/case.py> [--out solve.json]"""
import itertools
import json
import math
import sys
import time as clock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serial_front  # noqa: E402

RESOLUTION = 0.005                   # plans within 0.5 % of the fastest model time tie; the tie goes to the smallest footprint


def load(path):
    """path: examples/<case>.py; the tables of its serial program and its cost model (schedules/<case>.py)"""
    return serial_front.load(path, "lag")


def tables(path):
    """the tables of the serial program alone"""
    import types
    m = types.SimpleNamespace(**serial_front.lag_tables(serial_front.parse(path)))
    return m


FIELDS = ("off", "after", "order", "stride", "slots", "hpw", "cut", "team", "resident", "window")
OLD = "plans kept before 2026-12-23 have no cut and no team, they mean cut = run and team = all workers: write that into the plan"


def missing(plan):
    """text about the fields that a plan does not have, or None; nothing is filled in silently"""
    no = [x for x in FIELDS if x not in plan]
    return f"the plan has no {', '.join(no)}{f' ({OLD})' if {'cut', 'team'} & set(no) else ''}" if no else None


def name(r): return r.split("@")[0]


def length(m, shape): return int(shape.get(m.LENGTH, m.LENGTH))


def used_workers(W, nb, plan): return max(1, min(W, plan["team"], nb // plan["hpw"] if plan["cut"] == "run" else nb))


def row(plan, nb, per):
    """pairs from a chunk to the next one; from nb on they are empty"""
    return nb if plan["cut"] == "run" else -(-nb // per) * per


def check(m, plan, nb, workers, rounds=2):
    """violations (texts) with nb resident heads and that many workers; [] = legal"""
    if missing(plan):
        return [missing(plan)]
    if sorted(plan["order"]) != sorted(b for b in m.ORDER if m.ENGINE[b] == "vector"):
        return ["the job order must list every vector block once"]
    if set(plan["off"]) != set(m.ORDER) or min(plan["off"].values()) < 0:
        return ["every block needs an offset"]
    if plan.get("sync") == "team" and any(plan["after"].values()):
        return ["sync = team has no blocks behind a step"]
    W, hpw, ST = used_workers(workers, nb, plan), plan["hpw"], plan["stride"]
    per = W * hpw
    R = row(plan, nb, per)
    if per > R:
        return [f"{hpw} pairs per worker, {nb} heads: one item would hold a head twice"]
    ORDER, vec, mat = m.ORDER, [m.ENGINE[b] != "matrix" for b in m.ORDER], [m.ENGINE[b] == "matrix" for b in m.ORDER]
    at = {b: 2 * plan["off"][b] + bool(mat[k] and plan["after"].get(b)) for k, b in enumerate(ORDER)}
    rank = {b: plan["order"].index(b) if vec[k] else (-plan["off"][b], k) for k, b in enumerate(ORDER)}

    def before(x, u, y, v):
        """block x of pair u before block y of pair v?"""
        p, q = 2 * ST * (u // per) + at[x], 2 * ST * (v // per) + at[y]
        j, k = u % per, v % per
        if p != q:
            two = plan.get("sync") == "team" and m.ENGINE[x] != "matrix" and m.ENGINE[y] != "matrix" and j % W != k % W
            return p + 2 * two < q
        if m.ENGINE[x] == "matrix":
            return m.ENGINE[y] == "matrix" and (rank[x], j) < (rank[y], k)
        return m.ENGINE[y] != "matrix" and j % W == k % W and (j // W, rank[x]) < (k // W, rank[y])
    err = set()
    N = rounds * R + (plan["slots"] + 1) * per
    reads = [(b, name(r), r.endswith("@prev")) for b in ORDER for r in m.READS[b]]
    for w, kind in m.BUFFERS.items():
        if kind not in ("slot", "head"):
            continue
        writers, readers = [b for b in ORDER if w in m.WRITES[b]], [(b, prev) for b, r, prev in reads if r == w]
        step = plan["slots"] * per if kind == "slot" else R                           # the pair that uses the same buffer next
        for u in (u for u in range(N) if u % R < nb):
            for b, prev in readers:                                                   # the value this read wants is there
                v = u - R if prev else u
                for x in writers if v >= 0 else []:
                    if (prev or ORDER.index(x) < ORDER.index(b)) and not before(x, v, b, u):
                        err.add(f"{w}: {b} reads before {x} has written")
            v = u + step
            for x in writers if v < N and v % R < nb else []:                         # and nobody needs it any more when the buffer is written again
                for b, prev in readers:
                    r = u + R if prev else u
                    if r >= N or (b, r) == (x, v) or kind == "slot" and prev:
                        continue
                    if not before(b, r, x, v):
                        err.add(f"{w}: {x} writes before {b} has read")
                for b in writers:
                    if (b, u) != (x, v) and not before(b, u, x, v):
                        err.add(f"{w}: {x} writes before {b} has written")
    return sorted(err)


def plans(m, shape, footprint):
    """offsets: every matrix block behind the step of the block in front of it, or beside the next step; the vector blocks between two matrix blocks in one step.
    job orders: late offsets first (what goes on from one step to the next is hidden behind the older pairs), or as in the program"""
    H, chunks = int(shape[m.HEADS]), length(m, shape) // m.CHUNK
    prices = getattr(m, "PRICES", dict(sync=0))                                   # sync = team is in the search only for a program whose cost data has a price for it
    teams = "sync" in (prices(shape) if callable(prices) else prices)
    mats, vecs = [b for b in m.ORDER if m.ENGINE[b] == "matrix"], [b for b in m.ORDER if m.ENGINE[b] != "matrix"]
    for beside in itertools.product((False, True), repeat=len(mats)):
        off, t, last = {}, 0, None
        for b in m.ORDER:
            if m.ENGINE[b] == "matrix":
                t += beside[mats.index(b)] or last == "matrix"
            elif last == "matrix":
                t += 1
            off[b], last = t, m.ENGINE[b]
        after = {b: not x for b, x in zip(mats, beside)}
        late = sorted(vecs, key=lambda b: -off[b])
        for order in (vecs, late) if late != vecs else (vecs,):
            for stride, slots, hpw in itertools.product(range(1, max(off.values()) + 2), (1, 2, 3, 4), (1, 2, 3, 4, 6, 8)):
                for cut, team, part in itertools.product(("run", "chunk"), (m.WORKERS, m.WORKERS // 2), (1, 2, 3, 4)):
                    res = math.ceil(H / part)
                    if res < team * hpw and part > 1 or team < m.WORKERS and hpw > 1:
                        continue
                    p = dict(off=off, after=after, order=order, stride=stride, slots=slots, hpw=hpw, cut=cut, team=team, resident=res, window=chunks)
                    if any(k == "window" for k in m.BUFFERS.values()):
                        a, b = footprint(shape, dict(p, window=0)), footprint(shape, dict(p, window=1))
                        p["window"] = min(chunks, int((m.CAPACITY - a) // (b - a)))
                    if p["window"] < 1:
                        continue
                    if hpw <= 3:
                        yield p
                    if teams and not any(after.values()):
                        yield dict(p, sync="team")


def batches(shape, m, plan):
    H = int(shape[m.HEADS])
    return [min(plan["resident"], H - h) for h in range(0, H, plan["resident"])]


def time(m, shape, plan, prices=None):
    """us of the model for one call"""
    if missing(plan):
        raise ValueError(missing(plan))
    p = {**(m.PRICES(shape) if callable(m.PRICES) else m.PRICES), **(prices or {})}
    chunks, ST, total = length(m, shape) // m.CHUNK, plan["stride"], p["fixed"]
    span, team = max(plan["off"].values()) + 1, plan.get("sync") == "team"
    for nb in batches(shape, m, plan):
        W = used_workers(m.WORKERS, nb, plan)
        per = W * plan["hpw"]
        R = row(plan, nb, per)
        total += p.get("batch_fixed", 0.0)
        for c0 in range(0, chunks, plan["window"]):
            nwc = min(plan["window"], chunks - c0)
            total += m.WINDOW_US(shape, plan, nwc, p) if hasattr(m, "WINDOW_US") else 0.0
            n = math.ceil(nwc * R / per)
            total += (p["step"] + p["matrix_job"] + p["matrix_wait"]) * team
            for k in range(ST * (n - 1) + span):
                v = beside = behind = 0.0
                hv = hm = False
                first = None
                for b in m.ORDER:
                    o = k - plan["off"][b]
                    if o < 0 or o % ST or o // ST >= n:
                        continue
                    nh = min(per, nwc * nb - o // ST * per if plan["cut"] == "run" else nb - o // ST * per % R)
                    if m.ENGINE[b] != "matrix":
                        hv, v = True, v + math.ceil(nh / W) * p[b]
                        q = plan["order"].index(b)
                        first = min(first or (q, b, nh), (q, b, nh))
                    elif plan["after"][b]:
                        hm, behind = True, behind + nh * p[b]
                    else:
                        beside += p["matrix_job"] * (beside == 0 and not team) + nh * p[b]
                if first and first[1] in getattr(m, "FETCHES", ()):
                    v += math.ceil(first[2] / W) * p.get("fetch", 0.0)
                total += max(v, beside) + (p["sync"] if team else p["step"] * hv) + (behind + p["matrix_job"] + p["matrix_wait"]) * hm
    return total


def solve(path, shapes=None):
    import lag_generate
    m = load(path)
    g = lag_generate.LagGen(path, dict(slots=1, hpw=1, cut="run", team=1, stride=1, window=1, resident=1, off={b: 0 for b in m.ORDER}, after={}, order=[b for b in m.ORDER if m.ENGINE[b] != "matrix"]), "v81")
    g.default = (shapes or m.SHAPES)[0]
    g.run()
    m.HEADS, m.LENGTH, m.CHUNK, m.WORKERS = g.heads, g.length, g.chunk, g.workers
    m.FETCHES = {c["block"] for c in g.item if g.fetches_of.get(c["n"])}
    out, seen = [], {}
    for shape in (shapes or m.SHAPES):
        t0 = clock.time()
        cands, illegal, too_big = [], 0, 0
        for plan in plans(m, shape, g.footprint):
            size = g.footprint(shape, plan)
            if size > m.CAPACITY:
                too_big += 1
                continue
            cands.append((round(time(m, shape, plan), 3), size, json.dumps(plan, sort_keys=True), plan))
        cands.sort(key=lambda x: (x[0], x[1], x[2]))
        good, best = [], None
        for c in cands:                                                          # in the order of the model time, until the plans that tie with the fastest legal one are checked
            if good and c[0] > good[0][0] * (1 + RESOLUTION):
                break
            key = [json.dumps({k: c[3][k] for k in ("off", "after", "order", "slots", "hpw", "cut", "team", "stride", "sync") if k in c[3]}, sort_keys=True) + str(n) for n in set(batches(shape, m, c[3]))]
            for k, n in zip(key, set(batches(shape, m, c[3]))):
                if k not in seen:
                    seen[k] = not check(m, c[3], n, m.WORKERS)
            if all(seen[k] for k in key):
                good.append(c)
            else:
                illegal += 1
        if not good:
            raise SystemExit(f"{path}: no legal plan that fits for {shape}")
        best = min(good, key=lambda c: (c[1], c[0], c[2]))
        out.append(dict(shape=m.TAG(shape), enumerated=len(cands) + too_big, too_big=too_big, illegal_seen=illegal, pick=best[3], pick_us=best[0], pick_onchip=best[1],
                        fastest_us=good[0][0], ties=len(good), seconds=round(clock.time() - t0, 3)))
    return dict(status="model only, nothing built or measured", program=str(path), results=out)


def main():
    a = sys.argv[1:]
    r = solve(a[0])
    for x in r["results"]:
        print(f"{x['shape']}: {x['enumerated']} plans, {x['too_big']} too big; pick {json.dumps(x['pick'], sort_keys=True)} {x['pick_us']} us, {x['pick_onchip']} bytes")
    if "--out" in a:
        Path(a[a.index("--out") + 1]).write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
