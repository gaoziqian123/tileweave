"""Step serial programs: a chunk recurrence over independent heads, split into blocks for the vector workers (one head each), the matrix engine
(all heads of a group, one after the other) and DMA.  A plan puts the chunk blocks into stages of a step loop; heads are processed in batches of
`groups` groups that take turns (group interleave), so the matrix work of one group runs beside the vector work of another.

One step = one barrier of all workers.  In step k the workers run the vector blocks of one (stage, group); the matrix engine runs the matrix blocks
that follow the step before (k - 1).  Two forms of code have exactly these steps (generate.py):
  resident  one persistent work_run of the workers + one persistent hmx_run job as step master (barrier through atomic cells), DMA in the workers
  stepjob   per step one hmx_run job (the matrix blocks) + one work_run (the vector blocks), then wait_hmx_run
so a plan is legal for one form iff it is legal for the other.

Rules that are not plan choices:
  * chunk fetches move together, right after the anchor = the vector block that reads a chunk-fetched buffer last (in step order) for its chunk z;
    they fetch chunk z + 2 into the slot z % 2 that has just become free.
  * chunks no anchor instance covers are fetched at the earliest point where their slot is free: the start of the batch, or right after the pre
    block that reads the value of a pre fetch sharing the slot (the pre value is chunk -1, slot 1).
  * next batch: at the anchor of the last chunk the next batch's start-of-batch fetches are issued (one per block, their slots are free then).
  * a fetch is joined right before the first reader of its data; data that worker 0 fetches for the whole group is joined by worker 0 in the
    group's step before.  A store is issued right after the block that wrote its source and joined right before the next writer of the source.
check() enumerates every instance of every block, DMA issue and join of two batches and tests every RAW and WAR of the serial program against
the happens-before of the step form.  No block name, operator or shape appears in this file.
"""
from dataclasses import dataclass, field
from pathlib import Path

import serial_front


def length(path):
    """the name of the length that a step program runs over"""
    p = serial_front.parse(path)
    return next(x["args"][0] for c in p["calls"] for x in c["loops"] if x["kind"] == "chunks")


def load(path, arch="v81", data=None, two=None):
    """path: examples/<case>.py[:variant] (serial_front.load); the code of the blocks, their buffers and the work of the matrix blocks: step_blocks.py"""
    import step_blocks
    m = serial_front.load(path, "step")
    m.STEP = step_blocks.StepBlocks(str(path).partition(":")[0] if not Path(path).exists() else path, arch, data, two)
    m.BUFFERS = m.STEP.buffers
    for b in m.BLOCKS:
        b.update(m.STEP.calls[b["name"]])
    return Prog(m, Path(__file__).resolve().parent)


@dataclass
class Act:
    kind: str            # call | issue | join | hmx
    block: str
    off: int             # chunk of the instance = loop chunk + off (the start step and the prologue have loop chunk -1)
    who: str = "head"    # head: every worker for its own head;  tid0: worker 0 for the whole group
    when: str = "in"     # in: 0 <= chunk < nch;  pre: always;  prev: an earlier instance exists;  last: chunk == nch - 1;  base0: first batch only
    nxt: bool = False    # of the next batch: issued when loop chunk + off == nch - 1, instance = (next batch, fixed)
    fixed: int = None


@dataclass
class Layout:
    S: int
    G: int
    pro: list
    where: dict
    hmx: dict
    start: list = field(default_factory=list)
    stage: dict = field(default_factory=dict)      # (stage, "steady" | "pro") -> acts of one group's step
    tail: bool = False
    anchor: tuple = None
    end: list = field(default_factory=list)       # after the last batch, all groups: joins of the stores

    def steps(self, nch):
        return 1 + len(self.pro) * self.G + nch * self.S * self.G + int(self.tail)

    def sequence(self, nch):
        """[(kind, stage, group, loop chunk)] of one batch, in order."""
        out = [("start", None, None, -1)]
        out += [("pro", s, g, -1) for s in self.pro for g in range(self.G)]
        out += [("steady", s, g, c) for c in range(nch) for s in range(self.S) for g in range(self.G)]
        return out + [("tail", None, None, nch)] * self.tail


class Prog:
    def __init__(self, m, home):
        self.m, self.home = m, home
        self.blocks = {b["name"]: dict(b) for b in m.BLOCKS}
        self.order = [b["name"] for b in m.BLOCKS]
        self.buf = m.BUFFERS
        B = self.blocks
        self.engine = {b: x["engine"] for b, x in B.items()}
        self.place = {b: x["place"] for b, x in B.items()}
        name = lambda r: r.split("@")[0]
        self.reads = {b: [name(r) for r in x["reads"]] for b, x in B.items()}
        self.prev = {b: {name(r) for r in x["reads"] if r.endswith("@prev")} for b, x in B.items()}
        self.writes = {b: list(x["writes"]) for b, x in B.items()}
        live = lambda w: w in self.buf and not self.buf[w].get("temp")
        self.fetch = [b for b in self.order if self.engine[b] == "transfer" and any(map(live, self.writes[b]))]
        self.store = [b for b in self.order if self.engine[b] == "transfer" and b not in self.fetch]
        self.chunk_fetch = [b for b in self.fetch if self.place[b] == "chunk"]
        self.pre_fetch = [b for b in self.fetch if self.place[b] == "pre"]
        self.shared = {b for b in self.fetch if any(self.buf[w].get("shared") for w in self.writes[b])}
        for b in self.fetch:
            assert all(self.buf[w].get("shared", False) == (b in self.shared) for w in self.writes[b]), f"{b}: shared and own buffers together"
            assert all(self.engine[r] == "vector" for r in self.order if set(self.reads[r]) & set(self.writes[b])), f"{b}: read by a non-vector block"
        self.compute = [b for b in self.order if self.engine[b] != "transfer" and self.place[b] == "chunk"]
        self.pre = [b for b in self.order if self.engine[b] == "vector" and self.place[b] == "pre"]
        assert not [b for b in self.order if self.engine[b] == "matrix" and self.place[b] != "chunk"], "matrix blocks only in the chunk loop"
        self.src = {}
        for d in self.store:
            s, = [w for w in self.reads[d] if live(w)]
            self.src[d] = s
        self.live = live

    # ---- data flow of the serial program ----
    def producer(self, b, w):
        """Version b reads of buffer w, relative to its own chunk: 0 = this chunk, -1 = the chunk before, "pre" = the value before the loop."""
        mine, P = self.order.index(b), self.place
        chunk = [x for x in self.order if P[x] == "chunk" and w in self.writes[x]]
        pre = [x for x in self.order if P[x] == "pre" and w in self.writes[x]]
        if P[b] == "post":
            return 0 if chunk else "pre"
        if P[b] == "pre":
            return "pre" if [x for x in pre if self.order.index(x) < mine] else None
        if w in self.prev[b]:
            return -1 if chunk else "pre"
        if [x for x in chunk if self.order.index(x) < mine]:
            return 0
        return "pre" if pre else None

    # ---- the plan -> step layout ----
    def layout(self, plan):
        st = plan["stages"]
        S, G = len(st), plan["groups"]
        where = {}
        for s, x in enumerate(st):
            for e in ("vector", "matrix"):
                for b, o in x.get(e, []):
                    assert b not in where and self.engine.get(b) == e and o in (0, 1), f"plan: {b} {e} {o}"
                    where[b] = (s, o)
        missing = set(self.compute) - set(where)
        assert not missing and set(where) <= set(self.compute), f"plan must place every chunk block once: {sorted(missing)}"
        first = min((s for s, x in enumerate(st) for b, o in x.get("vector", []) if o == 1), default=None)
        L = Layout(S, G, list(range(first, S)) if first is not None else [0], where, {s: [tuple(y) for y in x.get("matrix", [])] for s, x in enumerate(st)})
        L.tail = any(o == 0 for _, o in L.hmx[S - 1])
        pos = lambda b: (where[b][0] - S * where[b][1], self.order.index(b))     # place of the instance of chunk z, in step order
        fed = {w for f in self.chunk_fetch for w in self.writes[f]}
        rd = [b for b in where if self.engine[b] == "vector" and set(self.reads[b]) & fed]
        if self.chunk_fetch:
            a = max(rd, key=pos)
            L.anchor = (a, where[a][1])
        self.first = {f: min((b for b in where if set(self.reads[b]) & set(self.writes[f])), key=pos) for f in self.chunk_fetch}
        self._fill(L, st)
        return L

    def _who(self, f): return "tid0" if f in self.shared else "head"

    def _fill(self, L, st):
        S = L.S
        early = {s: [] for s in range(S)}                     # worker-0 joins of shared fetches, one step of the group before the first reader
        start_join = []
        for f in self.chunk_fetch:
            if f in self.shared:
                s, o = L.where[self.first[f]]
                ps, dc = (s - 1, 0) if s > 0 else (S - 1, -1)
                early[ps].append(Act("join", f, o - dc, "tid0"))
                if o == 1 and not (dc == 0 and ps in L.pro):  # chunk 0's reader is in the first prologue step: join in the start step
                    start_join.append(Act("join", f, 1, "tid0"))
        for s in range(S):
            acts = []
            for b, o in st[s].get("vector", []):
                acts += [Act("join", f, o) for f in self.chunk_fetch if self.first[f] == b and f not in self.shared]
                acts += [Act("join", d, o - 1, when="prev") for d in self.store if self.place[d] == "chunk" and self.src[d] in self.writes[b]]
                acts.append(Act("call", b, o))
                for d in self.store:
                    if self.src[d] in self.writes[b]:
                        lastw = [x for x in self.order if self.place[x] == "chunk" and self.src[d] in self.writes[x]][-1]
                        if self.place[d] == "chunk":
                            acts.append(Act("issue", d, o))
                        elif b == lastw:
                            acts.append(Act("issue", d, o, when="last"))
                if L.anchor == (b, o):
                    acts += [Act("issue", f, o + 2, self._who(f)) for f in self.chunk_fetch]
                    if o == 0:
                        acts += [Act("issue", f, o, self._who(f), nxt=True, fixed=-1) for f in self.pre_fetch]
                        acts += [Act("issue", f, o, self._who(f), nxt=True, fixed=0) for f in self.chunk_fetch]
            L.stage[s, "steady"] = acts + early[s]
        nxt = bool(L.anchor and L.anchor[1] == 0)
        lead = (L.anchor[1] + 2) if L.anchor else 0
        covered = {lead - 1} if L.anchor and L.anchor[1] == 1 else set()   # the prologue instance of an offset-1 anchor fetches chunk lead - 1
        head, late, start = [], [], []
        for b in self.pre:
            head += [Act("join", f, 0, self._who(f), when="pre") for f in self.pre_fetch if set(self.reads[b]) & set(self.writes[f])]
            head += [Act("join", d, 0, when="prev") for d in self.store if self.src[d] in self.writes[b]]
            head.append(Act("call", b, 0, when="pre"))
        start += [Act("issue", f, 0, self._who(f), when="base0" if nxt else "pre") for f in self.pre_fetch]
        for f in self.chunk_fetch:
            for z in range(lead):
                if z in covered:
                    continue
                alias = [p for p in self.pre_fetch if set(self.writes[p]) & set(self.writes[f])] if z % 2 == 1 else []
                if alias:
                    late.append(Act("issue", f, z + 1, self._who(f)))
                else:
                    start.append(Act("issue", f, z + 1, self._who(f), when="base0" if nxt and z == 0 else "in"))
        L.start = start + start_join
        L.end = [Act("join", d, 0, when="pre") for d in self.store]
        for s in L.pro:                                       # loop chunk -1: what can happen there at all (cond() decides the rest)
            L.stage[s, "pro"] = [a for a in L.stage[s, "steady"] if not a.nxt and -1 + a.off + (a.when == "prev") >= 0]
        L.stage[L.pro[0], "pro"] = head + late + L.stage[L.pro[0], "pro"]

    # ---- instances of one or more batches ----
    def cond(self, a, c, nch, bt, batches):
        z = a.fixed if a.fixed is not None else c + a.off
        if a.nxt:
            return c + a.off == nch - 1 and bt + 1 < batches
        return {"in": 0 <= z < nch, "pre": True, "prev": (z >= 0 or bt > 0) and z < nch, "last": z == nch - 1, "base0": bt == 0 and z < nch}[a.when]

    def instances(self, L, nch, batches=2):
        """[(step, position, actor, group, Act, chunk, batch)] in program order; actor: w0 / w1 (worker 0 and another worker of the group) / hmx."""
        out, k, seq = [], 0, L.sequence(nch)
        for bt in range(batches):
            for i, (kind, s, g, c) in enumerate(seq):
                pos = 0
                acts = L.start if kind == "start" else [] if kind == "tail" else L.stage[s, kind]
                for gg in (range(L.G) if kind == "start" else [] if kind == "tail" else [g]):
                    for a in acts:
                        if not self.cond(a, c, nch, bt, batches):
                            continue
                        z = a.fixed if a.fixed is not None else c + a.off
                        for actor in (["w0"] if a.who == "tid0" else ["w0", "w1"]):
                            out.append((k, pos, actor, gg, a, z, bt + a.nxt))
                            pos += 1
                p = seq[i - 1] if i else None
                if p and p[0] not in ("start",):
                    for b, o in L.hmx[p[1]]:
                        z = p[3] + o
                        if 0 <= z < nch:
                            out.append((k, pos, "hmx", p[2], Act("hmx", b, o), z, bt))
                            pos += 1
                k += 1
        for gg in range(L.G):
            for a in L.end:
                out.append((k, gg, "w0", gg, a, None, batches - 1))
                out.append((k, gg, "w1", gg, a, None, batches - 1))
        return out

    def check(self, plan, nch, batches=2):
        """Violations of the serial order (texts); [] = legal."""
        L = self.layout(plan)
        ins = self.instances(L, nch, batches)
        err, ev = [], []          # ev: (index, group, buffer, owner, version, type); type r / w (compute), W (DMA takes the slot), D (DMA data there), F (store: source free)
        owners = lambda w, actor: ["s"] if self.buf[w].get("shared") else ["w0", "w1"] if actor == "hmx" else [actor]
        joins = {}
        for i, (k, p, actor, g, a, z, bt) in enumerate(ins):
            if a.kind == "join":
                joins.setdefault((a.block, g, actor) + ((z, bt) if a.block in self.fetch else ()), []).append(i)
        for i, (k, p, actor, g, a, z, bt) in enumerate(ins):
            b = a.block
            if a.kind in ("call", "hmx"):
                for w in self.reads[b]:
                    if self.live(w):
                        d = self.producer(b, w)
                        if d is not None:
                            v = -1 if d == "pre" else z + d if z + d >= -1 else -1
                            ev += [(i, g, w, o, (bt, v), "r") for o in owners(w, actor)]
                for w in self.writes[b]:
                    if self.live(w):
                        ev += [(i, g, w, o, (bt, z), "w") for o in owners(w, actor)]
            elif a.kind == "issue":
                j = [x for x in joins.get((b, g, actor) + ((z, bt) if b in self.fetch else ()), []) if x > i]
                if not j:
                    err.append(f"{b} chunk {z} batch {bt} ({actor}): issued and never joined")
                    continue
                later = [x for x in range(i + 1, j[0]) if ins[x][4].kind == "issue" and ins[x][4].block == b and ins[x][3] == g and ins[x][2] == actor
                         and ins[x][5] % 2 == z % 2]
                if later and b in self.fetch:
                    err.append(f"{b}: ticket of chunk {z} reissued before its join")
                if b in self.fetch:
                    for w in self.writes[b]:
                        if self.live(w):
                            ev += [(i, g, w, o, (bt, z), "W") for o in owners(w, actor)]
                            ev += [(j[0], g, w, o, (bt, z), "D") for o in owners(w, actor)]
                else:
                    w = self.src[b]
                    ev += [(i, g, w, o, (bt, z), "r") for o in owners(w, actor)]
                    ev += [(j[0], g, w, o, (bt, z), "F") for o in owners(w, actor)]
        hb = lambda x, y: (x[0], x[1]) < (y[0], y[1]) if x[2] == y[2] else x[0] < y[0]
        by = {}
        for e in ev:
            by.setdefault(e[1:4], []).append(e)
        say = lambda e: f"{ins[e[0]][4].kind} {ins[e[0]][4].block}(chunk {ins[e[0]][5]}, batch {ins[e[0]][6]}, step {ins[e[0]][0]}, {ins[e[0]][2]})"
        for key, es in by.items():
            w = key[1]
            n = 2 if self.buf[w].get("slot") == "chunk" else 1
            gl = lambda v: v[0] * 1000 + v[1]
            for r in (e for e in es if e[5] == "r"):
                ws = [e for e in es if e[4] == r[4] and e[5] in ("w", "D") and e[0] != r[0]]
                for x in ws:
                    if not hb(ins[x[0]], ins[r[0]]):
                        err.append(f"RAW {w}: {say(x)} -> {say(r)}")
                if not ws and r[4][1] >= 0:
                    err.append(f"RAW {w}: {say(r)} reads chunk {r[4][1]}, nobody writes it")
            for x in (e for e in es if e[5] in ("w", "W")):
                if x[5] == "w" and any(e[5] == "W" and e[4] == x[4] for e in es):
                    continue
                # the version before x in the same slot: its reads (and store sources) must be over
                older = sorted({e[4] for e in es if gl(e[4]) < gl(x[4]) and (n == 1 or e[4][1] % n == x[4][1] % n)}, key=gl)
                if not older:
                    continue
                for r in (e for e in es if e[4] == older[-1] and e[5] in ("r", "F") and e[0] != x[0]):
                    if r[5] == "r" and any(e[5] == "F" and e[4] == r[4] and e[0] > r[0] for e in es if ins[e[0]][4].block == ins[r[0]][4].block):
                        continue
                    if not hb(ins[r[0]], ins[x[0]]):
                        err.append(f"WAR {w}: {say(r)} -> {say(x)}")
        return sorted(set(err))

    # ---- model ----
    def heads(self, G, total):
        """heads of each group, per batch"""
        out, per = [], G * self.m.GROUP
        for base in range(0, total, per):
            c = min(per, total - base)
            out.append([(c + G - 1 - g) // G for g in range(G)])
        return out

    def matrix_us(self, b):
        x = self.blocks[b]["work"]
        return x["tile_mul"] * 0.00249 + x["tile_out"] * 0.00036            # calib-H: matrix:hmx_tile, matrix:hmx_out

    def time(self, plan, tokens, prices=None):
        """µs of the model: per step max(vector work of one head, matrix work of the group) + the price of one step of the form."""
        m, L = self.m, self.layout(plan)
        P, F, form = {**m.PRICES, **(prices or {})}, m.FORM_PRICES, plan.get("form", "resident")
        nch = tokens // m.CHUNK
        ins = self.instances(L, nch, batches=1)
        steps = {}
        for k, p, actor, g, a, z, bt in ins:
            x = steps.setdefault(k, {"v": 0.0, "m": [], "d": 0})
            if actor == "w0" and a.kind == "call":
                x["v"] += P[a.block]
            elif actor == "hmx":
                x["m"].append((g, a.block))
            elif a.kind == "issue" and actor == "w0":
                x["d"] += 1
        total = F["call"]
        for ns in self.heads(L.G, int(eval(m.HEADS))):
            for k in range(L.steps(nch)):
                x = steps.get(k, {"v": 0.0, "m": [], "d": 0})
                dma = x["d"] * F["dma_submit"] * (m.GROUP if form == "stepjob" else 1)          # stepjob: the main thread submits for every head
                total += max(x["v"] + (0 if form == "stepjob" else dma), sum(ns[g] * self.matrix_us(b) for g, b in x["m"])) + F[form + "_step"] + (dma if form == "stepjob" else 0)
        return total

    def footprint(self, G):
        """bytes of the record on chip"""
        size = {"float32": 4, "float16": 2, "int32": 4}
        n = 0
        for x in self.buf.values():
            e = size[x["dtype"]]
            for d in eval(x["shape"], {"G": G, "GROUP": self.m.GROUP}):
                e *= d
            n += e
        return n
